#include "../OwnerPlanning.h"
#include "intentdsl/levels/structured/shared/analysis/OwnerUniformity.h"
#include "../../analysis/CyclicAxis.h"
#include "../../transforms/GroupReads.h"
#include "intentdsl/levels/execution/block/ir/OwnerChoice.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/Analysis/Access.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/Grid.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringSet.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/PanelBounds.h"
#include "intentdsl/levels/execution/block/ir/SharedReads.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;
using namespace intentdsl::compiler;
using intentdsl::iblock::OwnerChoiceAttr;
using intentdsl::iblock::OwnerMode;

namespace intentdsl::block {
int64_t ownerCount(Operation *space, const CallFacts &facts) {
  auto fn = space->getParentOfType<func::FuncOp>();
  if (!fn->hasAttr("kir.iteration"))
    return shared::activeOwnerCount(space, facts);
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  int64_t owners = 1;
  for (auto [view, axis] : llvm::zip_equal(space->getOperands(), axes.asArrayRef())) {
    auto arg = cast<BlockArgument>(view);
    auto shape = projectedLayout(fn, arg.getArgNumber(), facts, true, true);
    if (!shape || axis < 0 || size_t(axis) >= shape.size() ||
        __builtin_mul_overflow(owners, shape[axis], &owners))
      return -1;
  }
  return owners;
}

static StructuralCandidate columnCandidate(Builder &b, int64_t w, int64_t h,
                                           int64_t rows) {
  auto d = OwnerChoiceAttr::get(b.getContext(), OwnerMode::SplitColumn,
                                b.getI64IntegerAttr(w), b.getI64IntegerAttr(h),
                                {}, {}, {}, {});
  return {(h == rows ? "columns-" : "partial-") + std::to_string(h) + "x" +
              std::to_string(w),
          h == rows ? "resident-column-fold" : "split-column-fold", d,
          {"disjoint-owners", "reassociable-fold"}};
}

static bool validColumnChoice(Operation *o, const TargetProfile &p,
                              OwnerChoiceAttr d) {
  if (!d || d.getMode() != OwnerMode::SplitColumn)
    return false;
  auto h = d.getHeight(), w = d.getWidth();
  auto plan = ownerColumnFold(*o, *p.services.get<CallFacts>());
  return h && w && plan &&
         fitsColumnFold(*plan, *p.services.get<OwnerMachine>(), w.getInt(),
                        h.getInt());
}
static bool validSplitRhsChoice(Operation *o, const TargetProfile &p,
                                OwnerChoiceAttr d) {
  if (!d || d.getMode() != OwnerMode::SplitRhs)
    return false;
  auto w = d.getWidth(), h = d.getHeight(), sp = d.getSpan(),
       sk = d.getSplit();
  return w && h && sp && sk &&
         validSplitMappedTile(*o, p, w.getInt(), h.getInt(), sp.getInt(),
                              sk.getInt());
}
static bool legalWidth(IntegerAttr width, int64_t owners, int64_t maxW);
static bool validTiledMapChoiceAttr(Operation *o, const TargetProfile &p,
                                    OwnerChoiceAttr d, int64_t owners) {
  if (!d || d.getMode() != OwnerMode::TiledMap)
    return false;
  auto w = d.getWidth(), sp = d.getSpan();
  return w && sp && owners >= 0 && legalWidth(w, owners, 64) &&
         validTiledMapChoice(*o, p, w.getInt(), sp.getInt());
}
static bool isLargeScalarOwnerSpace(Operation *space, const TargetProfile &p,
                                    int64_t owners, int64_t unroll = 1) {
  auto caps = p.services.get<OwnerMachine>();
  if (!caps || caps->parallelMembers < 128 || owners < 65536 ||
      unroll < 1 || (unroll > 1 && unroll > caps->maxGroupReads))
    return false;
  auto constIdx = [](Value v) -> std::optional<int64_t> {
    while (auto cast = v.getDefiningOp<arith::IndexCastOp>())
      v = cast.getIn();
    if (auto c = v.getDefiningOp<arith::ConstantOp>())
      if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
          ia && (ia.getType().isIndex() ||
                 (ia.getType().isIntOrFloat() &&
                  ia.getType().getIntOrFloatBitWidth() <= 64)))
        return ia.getInt();
    return std::nullopt;
  };
  return !space
              ->walk([&](Operation *inst) {
                auto n = inst->getName().stripDialect();
                if (n == "slice_read" || n == "slice_write" ||
                    n == "lane_sum" || n == "lane_splat")
                  return WalkResult::interrupt();
                if (auto loop = dyn_cast<scf::ForOp>(inst)) {
                  auto lb = constIdx(loop.getLowerBound());
                  auto ub = constIdx(loop.getUpperBound());
                  auto st = constIdx(loop.getStep());
                  int64_t span;
                  if (!lb || !ub || !st || *st <= 0 || *ub < *lb ||
                      llvm::SubOverflow(*ub, *lb, span) ||
                      llvm::divideCeil(llvm::divideCeil(span, *st), unroll) >
                          caps->fullUnrollTrips)
                    return WalkResult::interrupt();
                  for (Type rt : loop.getResultTypes())
                    if (isa<ShapedType>(rt))
                      return WalkResult::interrupt();
                }
                return WalkResult::advance();
              })
              .wasInterrupted();
}
// Consecutive complete rows can share one memory issue when both
// varying axes occur in natural order. A broadcast from an outer
// coordinate is invariant across the entire packet.
static int64_t packedRowWidth(Operation *space, func::FuncOp fn, const CallFacts &facts,
                              const OwnerMachine &machine, int64_t width) {
  auto &body = space->getRegion(0).front();
  unsigned rank = body.getNumArguments();
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  if (rank < 2 || rank > 5 || width < 1 || width > 512 || !llvm::isPowerOf2_64(width))
    return 0;
  auto rows = orderedArgDim(fn, &facts, space->getOperand(rank - 2), axes[rank - 2]);
  if (!rows || *rows <= 1 || *rows > INT32_MAX / width)
    return 0;
  Value x = body.getArgument(rank - 1), y = body.getArgument(rank - 2);
  bool store = false;
  int64_t fields = 0, bytes = 1;
  for (auto &op : body.without_terminator()) {
    if (op.getNumRegions())
      return 0;
    if (!llvm::is_contained(op.getOperands(), x) && !llvm::is_contained(op.getOperands(), y))
      continue;
    bool write = isa<memref::StoreOp>(op);
    if ((!write && !isa<memref::LoadOp>(op)) ||
        !llvm::equal(op.getOperands().drop_front(write ? 2 : 1), body.getArguments()))
      return 0;
    auto view = dyn_cast<BlockArgument>(op.getOperand(write ? 1 : 0));
    if (!view || view.getOwner() != &fn.front() || view.getArgNumber() >= facts.arguments.size())
      return 0;
    auto *binding = facts.arguments[view.getArgNumber()].getAsObject();
    auto *strides = binding ? binding->getArray("strides") : nullptr;
    Type elem = getElementTypeOrSelf(view);
    if (!strides || strides->size() != rank || strides->back().getAsInteger() != 1 ||
        (*strides)[rank - 2].getAsInteger() != width ||
        !(elem.isF32() || elem.isF16() || elem.isBF16()))
      return 0;
    bytes = std::max<int64_t>(bytes, elem.getIntOrFloatBitWidth() / 8);
    ++fields;
    store |= write;
  }
  if (!store)
    return 0;
  int64_t span = width * *rows;
  int64_t issue = std::min<int64_t>(256, 2 * machine.parallelMembers) * (16 / bytes);
  int64_t limit = std::min<int64_t>(issue, machine.residentRegisters / (2 * fields));
  return std::min<int64_t>(span & -span, llvm::bit_floor<uint64_t>(limit));
}

// When every use of the innermost owner is the final unit-stride
// coordinate of a load or store, a warp can issue a complete vector
// transaction even if another coordinate came from an index array.
// Preserve the original owner mapping: no group may cross a row end.
static int64_t contiguousOwnerWidth(Operation *space, const TargetProfile &p) {
  auto *machine = p.services.get<OwnerMachine>();
  auto *facts = p.services.get<CallFacts>();
  auto fn = space->getParentOfType<func::FuncOp>();
  if (!machine || !facts || machine->residentRegisters < 1 ||
      !p.features.count("register-segments") || fn->hasAttr("kir.iteration"))
    return 0;
  auto &body = space->getRegion(0).front();
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  unsigned rank = body.getNumArguments();
  if (!rank || !axes || axes.size() != rank || space->getNumOperands() != rank)
    return 0;
  auto extent = orderedArgDim(fn, facts, space->getOperand(rank - 1), axes[rank - 1]);
  if (!extent)
    return 0;
  if (*extent <= 512)
    return packedRowWidth(space, fn, *facts, *machine, *extent);
  auto lane = body.getArgument(rank - 1);
  int64_t alignment = *extent & -*extent;
  DenseSet<Operation *> translations, translatedLoads;
  for (auto read : body.getOps<memref::LoadOp>()) {
    if (read.getIndices().empty())
      continue;
    auto shift = cyclicAxis(read.getIndices().back(), lane, *extent);
    if (!shift || !shift->translation->getResult(0).hasOneUse())
      continue;
    if (shift->offset)
      alignment = std::min(alignment, shift->offset & -shift->offset);
    translations.insert(shift->translation);
    translatedLoads.insert(read.getOperation());
  }
  int64_t words = 0, bytes = 1;
  bool store = false;
  if (lane.use_empty() || space->walk([&](Operation *op) {
        if (isa<scf::ForOp, scf::WhileOp>(op))
          return WalkResult::interrupt();
        if (translations.contains(op))
          return WalkResult::advance();
        if (!translatedLoads.contains(op)) {
          if (!llvm::is_contained(op->getOperands(), lane))
            return WalkResult::advance();
          if (!isa<memref::LoadOp, memref::StoreOp>(op) ||
              op->getOperands().back() != lane ||
              llvm::count(op->getOperands(), lane) != 1)
            return WalkResult::interrupt();
        } else if (llvm::is_contained(op->getOperands(), lane))
          return WalkResult::interrupt();
        bool write = isa<memref::StoreOp>(op);
        auto arg = dyn_cast<BlockArgument>(op->getOperand(write ? 1 : 0));
        if (!arg || arg.getOwner() != &fn.front() ||
            arg.getArgNumber() >= facts->arguments.size())
          return WalkResult::interrupt();
        auto *binding = facts->arguments[arg.getArgNumber()].getAsObject();
        auto *strides = binding ? binding->getArray("strides") : nullptr;
        auto type = cast<MemRefType>(arg.getType());
        int64_t element = llvm::divideCeil(type.getElementTypeBitWidth(), 8);
        if (!(type.getElementType().isF16() || type.getElementType().isBF16() ||
              type.getElementType().isF32()) ||
            !strides || strides->empty() || strides->size() != size_t(type.getRank()) ||
            strides->back().getAsInteger() != 1 || !llvm::isPowerOf2_64(element) ||
            element > 16 || llvm::any_of(llvm::drop_end(*strides), [&](auto &step) {
              auto pitch = step.getAsInteger();
              return !pitch || *pitch < 0 || *pitch % (16 / element);
            }))
          return WalkResult::interrupt();
        words += llvm::divideCeil(element, 4);
        bytes = std::max(bytes, element);
        store |= write;
        return WalkResult::advance();
      }).wasInterrupted() || !store)
    return 0;
  // Two issue groups, one 128-bit payload per lane. Reserve as much
  // space for intermediate values as for the memory operands themselves.
  int64_t limit = std::min<int64_t>(2 * machine->parallelMembers * (16 / bytes),
                                    machine->residentRegisters / (2 * words));
  return std::min<int64_t>(llvm::bit_floor<uint64_t>(limit), alignment);
}
static int64_t directWidth(Operation *space, const TargetProfile &p, int64_t count) {
  // Bound replicated private tensors by the resident register allowance.
  // At an update the previous value may still be read after the next one
  // is formed. Different loops reuse the same registers.
  if (const auto *caps = p.services.get<OwnerMachine>()) {
    int64_t live = 0;
    space->walk([&](scf::ForOp loop) {
      int64_t words = 0;
      for (auto value : loop.getInitArgs())
        if (auto n = kir::privateMemberCount(value))
          words += llvm::PowerOf2Ceil(n);
      live = std::max(live, words);
    });
    if (live)
      return std::clamp<int64_t>(caps->residentRegisters / (2 * live), 1, 128);
  }
  if (auto window = space->getAttrOfType<DenseI64ArrayAttr>("block.window_shape"))
    return window[0];
  if (space->hasAttr("block.mapped_panel") && p.services.get<OwnerMachine>() &&
      p.services.get<OwnerMachine>()->mappedPanelProducts)
    if (auto product = mappedProductShape(*space, p.services.get<CallFacts>()))
      for (int64_t width : {8192, 4096, 2048, 1024, 512, 256})
        if (product->tile(width, p.services.get<OwnerMachine>()).first) return width;
  if (auto stream = orderedStream(space, p))
    return std::max<int64_t>(128, stream->maxWidth(1));
  if (!isLargeScalarOwnerSpace(space, p, count))
    return 128;
  return std::max<int64_t>(512, contiguousOwnerWidth(space, p));
}
// After unrolling, the ordinary owner verifier checks the realized
// scalar loop, which no longer has a single induction-variable access.
// Respect its independent code-size limit before generating the choice.
static int64_t groupedLimit(Operation *o, const TargetProfile &p, int64_t count,
                            int64_t group) {
  return isLargeScalarOwnerSpace(o, p, count, group) ? 512 : 128;
}
static int64_t groupedWidth(Operation *o, const TargetProfile &p, int64_t count,
                            IntegerAttr group) {
  auto caps = p.services.get<OwnerMachine>();
  if (group && caps && group.getInt() > 0 && group.getInt() <= caps->maxGroupReads)
    if (auto stream = orderedStream(o, p))
      return std::clamp<int64_t>(stream->maxWidth(group.getInt()), 32,
                                 groupedLimit(o, p, count, group.getInt()));
  return 32;
}
static bool legalWidth(IntegerAttr width, int64_t owners, int64_t maxW = 128) {
  return width && width.getInt() > 0 && width.getInt() <= maxW &&
         llvm::isPowerOf2_64(width.getInt()) &&
         width.getInt() <= std::max<int64_t>(1, llvm::PowerOf2Ceil(owners));
}
static std::optional<int64_t> rectangleAxis(Operation *op, func::FuncOp fn) {
  auto kind = op->getName().stripDialect();
  if (kind != "slice_read" && kind != "slice_write")
    return std::nullopt;
  auto &space = fn.front().front();
  auto pair = space.getAttrOfType<IntegerAttr>("block.pair_axis");
  if (!pair || space.hasAttr("block.matrix_rows") ||
      op->getParentOp() != &space)
    return std::nullopt;
  auto &bb = space.getRegion(0).front();
  auto coords = op->getOperands().drop_front(kind == "slice_write" ? 2 : 1);
  if (coords.empty() ||
      op->getAttrOfType<IntegerAttr>("axis").getInt() != int64_t(coords.size()))
    return std::nullopt;
  Value pairArg = bb.getArgument(pair.getInt());
  int64_t pairPos = -1;
  llvm::SmallDenseSet<Value, 4> seen;
  for (auto [idx, v] : llvm::enumerate(coords)) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &bb || !seen.insert(v).second)
      return std::nullopt;
    if (v == pairArg)
      pairPos = idx;
  }
  if (pairPos < 0)
    return std::nullopt;
  auto view =
      cast<BlockArgument>(op->getOperand(kind == "slice_write" ? 1 : 0));
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                      "block.shape");
  auto ownerTile =
      space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  if (!shape || shape.size() != coords.size() + 1 || ownerTile <= 0 ||
      shape[pairPos] < ownerTile || shape.asArrayRef().back() <= 0 ||
      !llvm::isPowerOf2_64(shape.asArrayRef().back()))
    return std::nullopt;
  auto tailProof = intentdsl::compiler::proveTailAccess(op);
  if (!tailProof.proven ||
      tailProof.kind != intentdsl::compiler::TailKind::ExactInBounds)
    return std::nullopt;
  return pairPos;
}

static LogicalResult planOwnerAccess(func::FuncOp fn, const OwnerMachine &caps,
                                     bool install) {
  auto &space = fn.front().front();
  Builder b(fn.getContext());
  auto bind = [&](Operation &op, StringRef key, Attribute value) {
    if (install && value)
      op.setAttr(key, value);
    return op.getAttr(key) == value;
  };
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  IntegerAttr height;
  if (tile && space.hasAttr("block.pair_axis") &&
      tile.getInt() < caps.minimumMatrixRows)
    height = b.getI64IntegerAttr(caps.minimumMatrixRows);
  if (!bind(space, "block.matrix_rows", height))
    return space.emitError("invalid matrix fragment height");
  DenseI64ArrayAttr panel;
  if (auto existing =
          space.getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
      existing && existing.size() == 4) {
    panel = existing;
  } else if (caps.mappedPanelProducts && tile &&
             space.hasAttr("block.mapped_panel")) {
    if (auto product = mappedProductShape(space, nullptr)) {
      auto [rows, cols] = product->tile(tile.getInt(), &caps);
      if (rows)
        panel = b.getDenseI64ArrayAttr({rows, cols, product->depth(rows, cols, &caps)});
    }
  }
  if (!bind(space, "block.product_tile", panel))
    return space.emitError("invalid mapped product tile");
  auto result = space.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "owner_atomic") {
      auto kind = op->getAttrOfType<StringAttr>("kind");
      if (!kind)
        return op->emitError("missing atomic operation"),
               WalkResult::interrupt();
      auto method = kind == "load"    ? b.getStringAttr("add")
                    : kind == "store" ? b.getStringAttr("exchange")
                                      : kind;
      if (!bind(*op, "block.atomic_method", method) ||
          !bind(*op, "block.zero_update",
                kind == "load" ? b.getUnitAttr() : UnitAttr{}) ||
          !bind(*op, "block.scalar_cas",
                caps.scalarizeMaskedCAS && kind == "compare_exchange"
                    ? b.getUnitAttr()
                    : UnitAttr{}))
        return op->emitError("invalid atomic instruction or predication"),
               WalkResult::interrupt();
    }
    IntegerAttr projection;
    if (caps.minimumMatrixRows)
      if (auto axis = rectangleAxis(op, fn))
        projection = b.getI64IntegerAttr(*axis);
    if (!bind(*op, "block.owner_rectangle", projection)) {
      op->emitError("invalid rectangular owner projection");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}
LogicalResult verifyOwnerMap(func::FuncOp fn, const TargetProfile &p,
                             StringRef dialect, StringRef phase) {
  if (auto dm = fn->getAttr("denormal-fp-math")) {
    auto s = dyn_cast<StringAttr>(dm);
    if (!s || !intentdsl::kir::validDenormalMode(s.getValue()))
      return fn.emitError("invalid denormal-fp-math mode");
  }
  if (auto options =
          fn->getAttrOfType<ArrayAttr>("block.owner_native_options")) {
    auto *caps = p.services.get<intentdsl::RowCapacity>();
    if (!caps || (phase == "formed" || phase == "decided") ||
        llvm::any_of(options, [&](Attribute a) {
          auto str = dyn_cast<StringAttr>(a);
          return !str || !llvm::any_of(caps->rows, [&](const auto &r) {
            return r.rows == 1 && str.getValue() == r.payload;
          });
        }))
      return fn.emitError("owner launch options must come from the target");
  }
  if (fn.front().front().getName().getDialectNamespace() != dialect)
    return fn.emitError("owner space belongs to the wrong lowering stage");
  if (failed(kir::verifyOwners(fn)) || failed(verifyOwnerStrips(fn, p)))
    return failure();
  auto &space = fn.front().front();
  auto facts = p.services.get<CallFacts>();
  if (!facts)
    return fn.emitError("missing native argument layout");
  if (failed(kir::verifyProjectedOwners(space, *facts)))
    return failure();
  if (failed(verifySharedReads(&space, *facts)))
    return failure();
  auto span = space.getAttrOfType<IntegerAttr>("block.token_span");
  auto pairAxis = space.getAttrOfType<IntegerAttr>("block.pair_axis");
  auto validPair = [&](IntegerAttr width, IntegerAttr s, IntegerAttr axis) {
    if (!width || !s || !axis)
      return false;
    auto result = issueAxis(&space, p, width.getInt(), s.getInt());
    return result && *result == axis.getInt();
  };
  if (pairAxis &&
      !validPair(space.getAttrOfType<IntegerAttr>("block.owner_tile"), span,
                 pairAxis))
    return space.emitError("invalid projection for cooperative fold");
  if (space.hasAttr("block.retain_dense_scores")) {
    auto *machine = p.services.get<OwnerMachine>();
    if (!machine || !retainedOperandsFit(space, *machine, *facts))
      return space.emitError("retained reduction operands exceed the panel budget");
  }
  if (span &&
      (!hasParallelFold(&space, p, span.getInt(), bool(pairAxis)) || phase == "formed" ||
       phase == "decided" ||
       (!pairAxis && space.getAttr("block.owner_tile") !=
                         Builder(fn.getContext()).getI64IntegerAttr(1))))
    return space.emitError("invalid fold contribution panel");
  if (space
          .walk([&](Operation *v) {
            bool required = span &&
                            v->getBlock() == &space.getRegion(0).front() &&
                            isa<scf::ForOp>(v) && analyzeFold(cast<scf::ForOp>(v), bool(pairAxis));
            if (pairAxis && required) {
              auto loop = cast<scf::ForOp>(v);
              auto w =
                  space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
              if (v->hasAttr("block.uniform_tokens") !=
                  sharedBounds(loop, pairAxis.getInt(), w))
                return WalkResult::interrupt();
              if(v->hasAttr("block.full_panels")!=(v->hasAttr("block.uniform_tokens") && fullFoldPanels(loop,*facts,span.getInt())))
                return WalkResult::interrupt();
              if(v->hasAttr("block.counted_panels")!=countedPanel(v,*facts))return WalkResult::interrupt();
              bool replay =
                  !v->hasAttr("block.uniform_tokens") &&
                  llvm::any_of(
                      loop.getBody()->getTerminator()->getOperands(),
                      [](Value y) {
                        return isa<ShapedType>(y.getType()) &&
                               (!y.getDefiningOp() ||
                                !intentdsl::kir::hasFastMath(
                                    y.getDefiningOp(),
                                    arith::FastMathFlags::afn));
                      });
              if (v->hasAttr("block.repair_masked_nan") != replay)
                return WalkResult::interrupt();
            } else if (v->hasAttr("block.counted_panels") || v->hasAttr("block.full_panels") || v->hasAttr("block.uniform_tokens") ||
                       v->hasAttr("block.repair_masked_nan"))
              return WalkResult::interrupt();
            auto loop = v->getParentOfType<scf::ForOp>();
            int64_t page =
                span && loop && loop->hasAttr("block.contribution_width") &&
                        v->getBlock() == loop.getBody()
                    ? alignedPageExtent(dyn_cast<kir::OwnerSlice>(v), loop, *facts, span.getInt())
                    : 0;
            if (v->getAttr("block.page_extent") !=
                (page ? Attribute(
                            Builder(fn.getContext()).getI64IntegerAttr(page))
                      : Attribute()))
              return WalkResult::interrupt();
            bool pair = pairAxis && loop &&
                        loop->hasAttr("block.contribution_width") &&
                        v->getBlock() == loop.getBody();
            if (v->hasAttr("block.rectangular_tokens") !=
                bool(span && loop &&
                     loop->hasAttr("block.contribution_width") &&
                     v->getBlock() == loop.getBody() &&
                     rectangularTokenLoad(dyn_cast<kir::OwnerSlice>(v), loop)))
              return WalkResult::interrupt();
            auto shifted = pair && span
                ? shiftedTokenAxis(dyn_cast<kir::OwnerSlice>(v), loop, *facts, span.getInt())
                : std::nullopt;
            if (v->getAttr("block.shifted_token_axis") !=
                (shifted ? Attribute(Builder(fn.getContext()).getI64IntegerAttr(*shifted))
                         : Attribute()))
              return WalkResult::interrupt();
            if (v->hasAttr("block.pair_dot") != bool(pair && tileDot(dyn_cast<kir::OwnerLaneSum>(v), loop)))
              return WalkResult::interrupt();
            bool update = pair && isa<arith::AddFOp>(v) &&
                          isa<RankedTensorType>(v->getResult(0).getType()) &&
                          llvm::is_contained(
                              loop.getBody()->getTerminator()->getOperands(),
                              v->getResult(0));
            if (v->hasAttr("block.masked_dot_update") != update)
              return WalkResult::interrupt();
            return v->getAttr("block.contribution_width") !=
                           (required ? Attribute(span) : Attribute())
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted())
    return space.emitError("fold panel differs from owner decision");
  auto owners = ownerCount(&space, *facts);
  if (owners < 0)
    return space.emitError("owner space exceeds signed index range");
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto choice = space.getAttrOfType<OwnerChoiceAttr>("block.owner_choice");
  if (phase == "formed")
    return success(!tile && !choice && !space.hasAttr("block.fold_split") &&
                   !space.hasAttr("block.map_strip") &&
                   !space.hasAttr("block.column_fold"));
  int64_t maxDirectWidth =
      directWidth(&space, p, owners);
  if (phase == "decided")
    return success(
        !tile && choice && !space.hasAttr("block.fold_split") &&
        !space.hasAttr("block.map_strip") &&
        !space.hasAttr("block.column_fold") &&
        (validSplitRhsChoice(&space, p, choice) ||
         validTiledMapChoiceAttr(&space, p, choice, owners) ||
         (legalWidth(choice.getWidth(), owners,
                     choice.getMode() == OwnerMode::Direct
                         ? maxDirectWidth
                         : choice.getMode() == OwnerMode::Prefetch
                               ? groupedWidth(&space, p, owners, choice.getPrefetch())
                               : 128) &&
          (choice.getMode() == OwnerMode::Direct ||
           validColumnChoice(&space, p, choice) ||
           (choice.getMode() == OwnerMode::ScatterFold &&
            choice.getSplit() &&
            canSplitAtomicFold(&space, choice.getSplit().getInt())) ||
           (choice.getMode() == OwnerMode::MatrixFold &&
            validPair(choice.getWidth(),
                      choice.getSpan(),
                      choice.getAxis())) ||
           (choice.getMode() == OwnerMode::Token &&
            choice.getSpan() &&
            choice.getWidth().getInt() == 1 &&
            hasParallelFold(&space, p, choice.getSpan().getInt())) ||
           (choice.getMode() == OwnerMode::Shared &&
            legalSharedReads(&space, p, choice)) ||
           (choice.getMode() == OwnerMode::Forward &&
            canForwardOwners(&space, p)) ||
           (choice.getMode() == OwnerMode::Prefetch &&
            choice.getPrefetch() &&
            llvm::isUInt<32>(choice.getPrefetch().getInt()) &&
            canGroupReads(&space, p,
                          choice.getPrefetch().getInt()))))));
  if (auto ms = space.getAttrOfType<IntegerAttr>("block.map_strip")) {
    auto info = tiledMapInfo(space, p);
    if (!tile || !info || !legalWidth(tile, owners, 64) ||
        !validTiledMapChoice(space, p, tile.getInt(), ms.getInt()))
      return space.emitError("invalid tiled owner map");
    int64_t expectedSplit = llvm::divideCeil(info->extent, ms.getInt());
    auto fs = space.getAttrOfType<IntegerAttr>("block.fold_split");
    if ((expectedSplit >= 2) != bool(fs) ||
        (fs && fs.getInt() != expectedSplit))
      return space.emitError("invalid tiled owner map split");
  } else if (auto fs = space.getAttrOfType<IntegerAttr>("block.fold_split")) {
    if (!tile || !canSplitAtomicFold(&space, fs.getInt()))
      return space.emitError("invalid associative scatter fold split");
  }
  if (choice || !legalWidth(tile, owners, maxDirectWidth) ||
      space.getAttr("block.owners") !=
          Builder(fn.getContext()).getI64IntegerAttr(owners))
    return space.emitError("unrealized or invalid owner tile");
  if (auto pt = space.getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
      pt && pt.size() == 4) {
    if (tile.getInt() != 1 ||
        !validSplitMappedTile(space, p, pt[0], pt[1], pt[2], pt[3]))
      return space.emitError("invalid split mapped product tile");
  }
  if (auto geometry =
          space.getAttrOfType<DenseI64ArrayAttr>("block.column_fold")) {
    auto plan = ownerColumnFold(space, *facts);
    if (!plan || geometry.size() != 4 || geometry[0] != plan->rows ||
        geometry[1] != owners || geometry[3] != tile.getInt() ||
        !fitsColumnFold(*plan, *p.services.get<OwnerMachine>(), geometry[3],
                        geometry[2]))
      return space.emitError("invalid split column fold");
  }
  bool projected = fn->hasAttr("kir.iteration");
  for (auto arg : fn.getArguments())
    if (isa<MemRefType>(arg.getType())) {
      auto source = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "kir.source");
      auto *layout = facts->arguments[projected && source ? source.getInt()
                                                          : arg.getArgNumber()].getAsObject();
      for (auto key : {"shape", "strides"}) {
        auto attr = fn.getArgAttrOfType<DenseI64ArrayAttr>(
            arg.getArgNumber(), std::string("block.") + key);
        if (projected) {
          auto expected = projectedLayout(fn, arg.getArgNumber(), *facts,
                                          StringRef(key) == "shape", true);
          if (!expected || attr != expected)
            return fn.emitError("projected owner layout differs from the call");
          continue;
        }
        auto *values = layout ? layout->getArray(key) : nullptr;
        if (!values || !attr || attr.size() != values->size())
          return fn.emitError("missing specialized owner layout");
        for (auto [a, v] : llvm::zip(attr.asArrayRef(), *values))
          if (v.getAsInteger() != a)
            return fn.emitError("owner layout differs from the call");
      }
      auto expectedAlias =
          layout ? layout->getInteger("alias_group") : std::nullopt;
      auto actualAlias =
          fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "block.alias_group");
      if (expectedAlias.has_value() != bool(actualAlias) ||
          (expectedAlias && actualAlias.getInt() != *expectedAlias))
        return fn.emitError("owner alias group differs from the call");
    }
  auto machine = p.services.get<OwnerMachine>();
  if (!machine)
    return fn.emitError("missing owner machine capabilities");
  return planOwnerAccess(fn, *machine, false);
}

// A single owner cannot hide a large row reduction behind neighboring
// CTAs. Allow more workers when a conventional 256-thread team would
// process at least 32 values per thread across independent rows. Tall
// column projections have different lane reuse and keep their budget.
bool needsWideOwnerTeam(Operation &entry) {
  if (entry.hasAttr("block.update_panel"))
    return true;
  auto panel = entry.getAttrOfType<DenseI64ArrayAttr>("block.reduction_panel");
  auto count = entry.getAttrOfType<IntegerAttr>("block.owners");
  return panel && panel.size() == 2 && count && count.getInt() == 1 &&
         panel[0] >= 16 && panel[1] >= 128 &&
         panel[0] >= int64_t(llvm::divideCeil(256 * 32, panel[1]));
}

llvm::Error emitOwnerArtifact(func::FuncOp fn, StringRef src,
                              ArrayRef<llvm::json::Object> natives,
                              unsigned version, llvm::raw_pwrite_stream &out) {
  auto &sp = fn.front().front();
  auto tile = sp.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  auto count = sp.getAttrOfType<IntegerAttr>("block.owners").getInt();
  int64_t grid = llvm::divideCeil(count, tile);
  if (sp.hasAttr("block.product_extents")) {
    auto blocks = projectedGrid(sp);
    if (!blocks)
      return llvm::createStringError("invalid projected product grid");
    grid = *blocks;
  }
  if (auto pair = sp.getAttrOfType<IntegerAttr>("block.pair_axis")) {
    auto slot = cast<BlockArgument>(sp.getOperand(pair.getInt())).getArgNumber();
    auto axes = sp.getAttrOfType<DenseI64ArrayAttr>("axes");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto extent = shape[axes[pair.getInt()]];
    if (auto group = sp.getAttrOfType<IntegerAttr>("block.group_rows")) {
      if (group.getInt() <= 0 || extent % group.getInt())
        return llvm::createStringError("invalid row group in paired owner space");
      extent = group.getInt();
    }
    grid = (count / extent) * llvm::divideCeil(extent, tile);
  }
  int64_t foldSplit = 1;
  if (auto fs = sp.getAttrOfType<IntegerAttr>("block.fold_split"))
    foldSplit = std::max<int64_t>(1, fs.getInt());
  // Keep logical owner and strip ids intact throughout address analysis.
  // The native grid and both pid instructions must apply the same bijection.
  if (sp.hasAttr("block.columns_first")) {
    if (grid <= 0 || grid > 65535 || foldSplit <= 1 ||
        !sp.hasAttr("block.map_strip") || sp.hasAttr("block.pair_axis"))
      return llvm::createStringError("invalid column-first owner grid");
    std::swap(grid, foldSplit);
  }
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  llvm::json::Array rows;
  for (auto [idx, cfg] : llvm::enumerate(natives))
    rows.push_back(llvm::json::Object{{"id", int64_t(idx)},
                                      {"rows", tile},
                                      {"width", 1},
                                      {"native", llvm::json::Object(cfg)}});
  llvm::json::Object pkg{
      {"source", src.str()},
      {"entry", "kernel"},
      {"version", version},
      {"abi", std::move(*abi)},
      {"domain", publishDomain(fn)},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"grid",
       llvm::json::Array{grid, foldSplit, 1}},
      {"direct_views", true},
      {"rows", std::move(rows)}};
  if (auto views = fn->getAttrOfType<DictionaryAttr>("block.native_views")) {
    llvm::json::Object aliases;
    for (auto item : views) {
      llvm::json::Array sizes;
      for (auto dim : cast<DenseI64ArrayAttr>(item.getValue()).asArrayRef())
        sizes.push_back(dim);
      aliases[item.getName().strref()] = std::move(sizes);
    }
    pkg["native_views"] = std::move(aliases);
  }
  if (auto pre = fn->getAttrOfType<StringAttr>("block.pre_stage")) {
    auto value = llvm::json::parse(pre.str());
    if (!value)
      return value.takeError();
    pkg["pre_stage"] = std::move(*value);
  }
  if (auto size = fn->getAttrOfType<IntegerAttr>("block.owner_scratch")) {
    auto *slots = pkg.getArray("abi");
    if (!slots || slots->size() + 1 != fn.getNumArguments() ||
        pkg.getObject("pre_stage") || size.getInt() <= 0 || grid != 1 ||
        tile != 1 || foldSplit != 1)
      return llvm::createStringError("invalid private workspace layout");
    auto view = dyn_cast<MemRefType>(fn.getArgument(slots->size()).getType());
    if (!view || view.getRank() != 1 ||
        (!view.getElementType().isF32() && !view.getElementType().isF64()))
      return llvm::createStringError("invalid private workspace element");
    pkg["owner_scratch"] = llvm::json::Object{
        {"shape", llvm::json::Array{size.getInt()}},
        {"dtype", view.getElementType().isF64() ? "f64" : "f32"}};
  }
  out << llvm::json::Value(std::move(pkg));
  return llvm::Error::success();
}
llvm::Error emitOwnerArtifact(func::FuncOp fn, StringRef src,
                              llvm::json::Object native, unsigned version,
                              llvm::raw_pwrite_stream &out) {
  if (native.empty())
    if (auto choices =
            fn->getAttrOfType<ArrayAttr>("block.owner_native_options")) {
      SmallVector<llvm::json::Object> options;
      for (auto choice : choices) {
        auto text = dyn_cast<StringAttr>(choice);
        if (!text)
          return llvm::createStringError("invalid owner launch options");
        auto cfg = llvm::json::parse(text.getValue());
        if (!cfg)
          return cfg.takeError();
        if (!cfg->getAsObject())
          return llvm::createStringError("invalid owner launch options");
        options.emplace_back(*cfg->getAsObject());
      }
      if (!options.empty())
        return emitOwnerArtifact(fn, src, options, version, out);
    }
  return emitOwnerArtifact(fn, src, ArrayRef<llvm::json::Object>{native},
                           version, out);
}
} // namespace intentdsl::block
namespace intentdsl::block_pipeline {
void registerOrdered(Pipeline &u) {
  using namespace intentdsl;
  DecisionFamily f;
  f.name = "ordered-owners";
  f.applies = [](Operation *o) {
    return o->getName().getStringRef() == "block.owner_space" &&
           !o->hasAttr("block.owner_tile");
  };
  f.read = [](Operation *o) { return o->getAttr("block.owner_choice"); };
  f.write = [](Operation *o, Attribute a) {
    o->setAttr("block.owner_choice", a);
    for (StringRef attr : {"block.forward_candidate",
                           "block.prefetch_widths", "block.paired_tiles"})
      o->removeAttr(attr);
    return llvm::Error::success();
  };
  f.verify = [](Operation *o, Attribute a,
                const TargetProfile &p) -> llvm::Error {
    auto count = block::ownerCount(o, *p.services.get<CallFacts>());
    auto d = dyn_cast<OwnerChoiceAttr>(a);
    // Search can bind every ranked structure, not only the model's first
    // choice. Reject grids the exit cannot launch before ranking. A paired
    // fold pads its row groups independently, so flattening first can
    // underestimate the number of blocks. Column-first maps swap only
    // axes bounded by 65535.
    if (auto *machine = p.services.get<block::OwnerMachine>();
        machine && count > machine->maxGridX && d && d.getWidth() &&
        d.getWidth().getInt() > 0) {
      auto width = d.getMode() == OwnerMode::SplitRhs ? 1 : d.getWidth().getInt();
      if (d.getMode() == OwnerMode::Direct && o->hasAttr("block.projected_product"))
        if (auto shape = block::mappedProductShape(*o, p.services.get<CallFacts>())) {
          auto [rows, cols] = shape->tile(width, machine);
          if (rows && shape->blocks(rows, cols) > machine->maxGridX)
            return llvm::createStringError("projected grid exceeds target x-axis limit");
        }
      int64_t extent = count;
      if (d.getMode() == OwnerMode::MatrixFold && d.getAxis()) {
        auto i = d.getAxis().getInt();
        auto axes = o->getAttrOfType<DenseI64ArrayAttr>("axes");
        if (i < 0 || size_t(i) >= o->getNumOperands() || !axes || i >= axes.size())
          return llvm::createStringError("invalid paired owner grid axis");
        auto rows = block::orderedArgDim(o->getParentOfType<func::FuncOp>(),
                                         p.services.get<CallFacts>(), o->getOperand(i), axes[i]);
        if (!rows || *rows <= 0 || count % *rows)
          return llvm::createStringError("invalid paired owner grid extent");
        extent = *rows;
      }
      if (llvm::divideCeil(extent, width) > uint64_t(machine->maxGridX / (count / extent)))
        return llvm::createStringError("owner grid exceeds target x-axis limit");
    }
    if (block::validColumnChoice(o, p, d) ||
        block::validSplitRhsChoice(o, p, d) ||
        block::validTiledMapChoiceAttr(o, p, d, count))
      return llvm::Error::success();
    if (d && d.getMode() == OwnerMode::MatrixFold) {
      auto w = d.getWidth(), s = d.getSpan(),
           ax = d.getAxis();
      if (w && s && ax) {
        auto allowed = block::issueAxis(o, p, w.getInt(), s.getInt());
        if (allowed && *allowed == ax.getInt())
          return llvm::Error::success();
      }
    }
    if (d && d.getMode() == OwnerMode::Token &&
        d.getWidth() &&
        d.getWidth().getInt() == 1 &&
        d.getSpan() &&
        block::hasParallelFold(o, p, d.getSpan().getInt()))
      return llvm::Error::success();
    if (d && d.getMode() == OwnerMode::ScatterFold &&
        count >= 0 && block::legalWidth(d.getWidth(), count) &&
        d.getSplit() &&
        block::canSplitAtomicFold(o, d.getSplit().getInt()))
      return llvm::Error::success();
    int64_t maxDirectW =
        block::directWidth(o, p, count);
    if (count < 0 || !d ||
        !block::legalWidth(d.getWidth(), count,
                           d.getMode() == OwnerMode::Direct
                               ? maxDirectW
                               : d.getMode() == OwnerMode::Prefetch
                                     ? block::groupedWidth(o, p, count, d.getPrefetch())
                                     : 128) ||
        !(d.getMode() == OwnerMode::Direct ||
          (d.getMode() == OwnerMode::Shared &&
           block::legalSharedReads(o, p, d)) ||
          (d.getMode() == OwnerMode::Forward &&
           block::canForwardOwners(o, p)) ||
          (d.getMode() == OwnerMode::Prefetch &&
           d.getPrefetch() &&
           llvm::isUInt<32>(d.getPrefetch().getInt()) &&
           block::canGroupReads(o, p,
                                d.getPrefetch().getInt()))))
      return llvm::createStringError("invalid owner geometry or storage");
    return llvm::Error::success();
  };
  f.verifyCandidate = [](Operation *op, const StructuralCandidate &c,
                         const TargetProfile &profile) -> llvm::Error {
    auto d = dyn_cast<OwnerChoiceAttr>(c.value);
    if (!d)
      return llvm::createStringError("expected a typed block owner choice");
    auto w = d.getWidth();
    if (d.getMode() == OwnerMode::SplitColumn) {
      auto h = d.getHeight();
      if (block::validColumnChoice(op, profile, d)) {
        auto plan = block::ownerColumnFold(*op, *profile.services.get<CallFacts>());
        Builder b(op->getContext());
        auto expected = block::columnCandidate(b, w.getInt(), h.getInt(), plan->rows);
        if (c.topology == expected.topology && c.id == expected.id &&
            c.preconditions == expected.preconditions)
          return llvm::Error::success();
      }
      return llvm::createStringError("invalid split column candidate");
    }
    if (d.getMode() == OwnerMode::SplitRhs) {
      if (!block::validSplitRhsChoice(op, profile, d))
        return llvm::createStringError("invalid split mapped RHS choice");
      auto h = d.getHeight(), span = d.getSpan(), sk = d.getSplit();
      bool isLib = sk.getInt() == 2;
      std::string expectedId =
          isLib ? "split-rhs-library"
                : ("split-rhs-" + std::to_string(w.getInt()) + "x" +
                   std::to_string(h.getInt()) + "x" +
                   std::to_string(span.getInt()));
      std::string expectedTop =
          isLib ? "split-dequant-library" : "split-dequant-contraction";
      if (c.id == expectedId && c.topology == expectedTop &&
          c.preconditions ==
              std::vector<std::string>{"disjoint-owners",
                                       "split-grouped-rhs-workspace"})
        return llvm::Error::success();
      return llvm::createStringError("invalid split mapped RHS candidate");
    }
    if (d.getMode() == OwnerMode::MatrixFold) {
      auto span = d.getSpan();
      if (w && span && c.topology == "fold-matrix-issue" &&
          c.id == "pair-" + std::to_string(w.getInt()) + "x" +
                      std::to_string(span.getInt()) &&
          c.preconditions == std::vector<std::string>{"disjoint-owners"})
        return llvm::Error::success();
      return llvm::createStringError("invalid cooperative fold candidate");
    }
    if (d.getMode() == OwnerMode::Token) {
      auto span = d.getSpan();
      if (w && w.getInt() == 1 && span &&
          c.topology == "parallel-fold-contributions" &&
          c.id == "tokens-" + std::to_string(span.getInt()) &&
          c.preconditions == std::vector<std::string>{"disjoint-owners"})
        return llvm::Error::success();
      return llvm::createStringError("invalid fold candidate");
    }
    if (d.getMode() == OwnerMode::ScatterFold) {
      auto split = d.getSplit();
      if (w && split && c.topology == "parallel-scatter-fold" &&
          c.id == "scatter-" + std::to_string(w.getInt()) + "x" +
                      std::to_string(split.getInt()) &&
          c.preconditions ==
              std::vector<std::string>{"disjoint-owners",
                                       "reassociable-scatter"})
        return llvm::Error::success();
      return llvm::createStringError("invalid scatter fold candidate");
    }
    if (d.getMode() == OwnerMode::TiledMap) {
      auto span = d.getSpan();
      auto count = block::ownerCount(op, *profile.services.get<CallFacts>());
      if (block::validTiledMapChoiceAttr(op, profile, d, count) &&
          c.topology == "tiled-owner-map" &&
          c.id == "tiled-" + std::to_string(w.getInt()) + "x" +
                      std::to_string(span.getInt()) &&
          c.preconditions == std::vector<std::string>{"disjoint-owners"})
        return llvm::Error::success();
      return llvm::createStringError("invalid tiled map candidate");
    }
    bool forward = d.getMode() == OwnerMode::Forward;
    bool shared = d.getMode() == OwnerMode::Shared;
    auto fetch = d.getPrefetch();
    if (!w ||
        c.topology != (fetch     ? "grouped-reads"
                       : shared  ? "shared-owner-reads"
                       : forward ? "resident-owner-slab"
                                 : "ordered-owner-tile") ||
        c.id != (fetch     ? "prefetch" + std::to_string(fetch.getInt()) + "-"
                 : shared  ? "shared-"
                 : forward ? "resident-"
                           : "owners-") +
                    std::to_string(w.getInt()) ||
        c.preconditions != std::vector<std::string>{"disjoint-owners"})
      return llvm::createStringError("invalid owner candidate");
    return llvm::Error::success();
  };
  u.families.push_back({std::move(f), "block@decided", "block@realized"});
  Strategy s;
  s.name = "owner-widths";
  s.family = u.qualify("ordered-owners");
  s.enumerate = [](Operation *o, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    auto count = block::ownerCount(o, *p.services.get<CallFacts>());
    std::vector<StructuralCandidate> cs;
    bool eligible = o->hasAttr("block.forward_candidate");
    auto b = Builder(o->getContext());
    if (auto plan = block::ownerColumnFold(*o, *p.services.get<CallFacts>())) {
      auto &machine = *p.services.get<block::OwnerMachine>();
      if (plan->flat)
        for (int64_t h : {256, 512, 1024, 2048, 4096, 8192})
          if (block::fitsColumnFold(*plan, machine, 1, h))
            cs.push_back(block::columnCandidate(b, 1, h, plan->rows));
      // When issue times tie, prefer the smallest panel covering a full
      // sector. It avoids redundant transactions without retaining extra rows.
      auto *rows = p.services.get<RowCapacity>();
      int64_t full = rows ? rows->storeSectorBytes / plan->narrowestMatrixElement : 0;
      if (block::fitsColumnFold(*plan, machine, full, plan->rows))
        cs.push_back(block::columnCandidate(b, full, plan->rows, plan->rows));
      for (int64_t w : {2, 4, 8, 16, 32, 64, 128})
        if (w != full && block::fitsColumnFold(*plan, machine, w, plan->rows))
          cs.push_back(block::columnCandidate(b, w, plan->rows, plan->rows));
      for (int64_t h : {32, 64, 128, 256, 512})
        for (int64_t w : {16, 32, 64, 128})
          if (h != plan->rows && block::fitsColumnFold(*plan, machine, w, h))
            cs.push_back(block::columnCandidate(b, w, h, plan->rows));
    }
    if (auto mapInfo = block::tiledMapInfo(*o, p)) {
      for (int64_t rows = mapInfo->packedRows ? 1 : 8; rows <= 64; rows *= 2) {
        auto a = b.getI64IntegerAttr(rows);
        if (!block::legalWidth(a, count, 64))
          continue;
        for (int64_t stripW = 16; stripW <= (mapInfo->packedRows ? 4096 : 64); stripW *= 2) {
          if (!block::validTiledMapChoice(*o, p, rows, stripW))
            continue;
          auto d =
              OwnerChoiceAttr::get(b.getContext(), OwnerMode::TiledMap, a, {},
                                   {}, b.getI64IntegerAttr(stripW), {}, {});
          cs.push_back(
              {"tiled-" + std::to_string(rows) + "x" + std::to_string(stripW),
               "tiled-owner-map",
               d,
               {"disjoint-owners"}});
        }
      }
    }
    int64_t maxDirectW =
        block::directWidth(o, p, count);
    // Pick the member strip before grouping independent owners. Narrowing
    // the strip for more owners makes each owner wait on additional carries.
    auto stream = block::orderedStream(o, p);
    auto memberWidth = block::projectedRowStripWidth(*o, 0, p);
    for (int w : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
      auto a = b.getI64IntegerAttr(w);
      if (!block::legalWidth(a, count, maxDirectW) || (w == 2 && !memberWidth))
        continue;
      if (memberWidth && block::projectedRowStripWidth(*o, w, p) != memberWidth)
        continue;
      if (auto groups = o->getAttrOfType<DenseI64ArrayAttr>("block.prefetch_widths"))
        for (auto group : groups.asArrayRef()) {
          if (w > 32 && (!stream || w > stream->maxWidth(group) ||
                         w > block::groupedLimit(o, p, count, group)))
            continue;
          auto d = OwnerChoiceAttr::get(b.getContext(), OwnerMode::Prefetch,
                                        a, {}, {}, {}, {},
                                        b.getI64IntegerAttr(group));
          cs.push_back(
              {"prefetch" + std::to_string(group) + "-" + std::to_string(w),
               "grouped-reads",
               d,
               {"disjoint-owners"}});
        }
      for (bool local : {false, true}) {
        if (local && (!eligible || w > 8))
          continue;
        auto mode = local ? OwnerMode::Forward : OwnerMode::Direct;
        auto d = OwnerChoiceAttr::get(b.getContext(), mode, a,
                                      {}, {}, {}, {}, {});
        cs.push_back({(local ? "resident-" : "owners-") + std::to_string(w),
                      local ? "resident-owner-slab" : "ordered-owner-tile",
                      d,
                      {"disjoint-owners"}});
      }
      if (w >= 32 && w <= 128) {
        for (int64_t split : {16, 64, 256, 512, 1024, 2048}) {
          if (!block::canSplitAtomicFold(o, split))
            continue;
          auto sd = OwnerChoiceAttr::get(b.getContext(), OwnerMode::ScatterFold,
                                         a, {}, {}, {}, b.getI64IntegerAttr(split), {});
          cs.push_back(
              {"scatter-" + std::to_string(w) + "x" + std::to_string(split),
               "parallel-scatter-fold",
               sd,
               {"disjoint-owners", "reassociable-scatter"}});
        }
      }
    }
    if (auto caps = p.services.get<block::MatrixTarget>();
        caps && block::splitMappedProductInfo(*o, p)) {
      std::vector<std::string> contractImpls;
      if (auto it = caps->implementations.find("contract");
          it != caps->implementations.end())
        contractImpls = it->second;
      llvm::StringSet<> seenSplit;
      for (const auto &t : caps->tiles) {
        if (!block::validSplitMappedTile(*o, p, t.m, t.n, t.k, 1))
          continue;
        std::string id = "split-rhs-" + std::to_string(t.m) + "x" +
                         std::to_string(t.n) + "x" + std::to_string(t.k);
        if (!seenSplit.insert(id).second)
          continue;
        auto d = OwnerChoiceAttr::get(
            b.getContext(), OwnerMode::SplitRhs, b.getI64IntegerAttr(t.m),
            b.getI64IntegerAttr(t.n), {}, b.getI64IntegerAttr(t.k),
            b.getI64IntegerAttr(1), {});
        cs.push_back({std::move(id),
                      "split-dequant-contraction",
                      d,
                      {"disjoint-owners", "split-grouped-rhs-workspace"},
                      contractImpls});
      }
      if (block::validSplitMappedTile(*o, p, 1, 1, 1, 2)) {
        auto d = OwnerChoiceAttr::get(
            b.getContext(), OwnerMode::SplitRhs, b.getI64IntegerAttr(1),
            b.getI64IntegerAttr(1), {}, b.getI64IntegerAttr(1),
            b.getI64IntegerAttr(2), {});
        cs.push_back({"split-rhs-library",
                      "split-dequant-library",
                      d,
                      {"disjoint-owners", "split-grouped-rhs-workspace"},
                      {caps->libraryGemmImpl}});
      }
    }
    return cs;
  };
  u.strategies.push_back(std::move(s));
  Realizer r;
  r.name = "map-owner-tile";
  r.family = u.qualify("ordered-owners");
  r.apply = applyOwnerTile;
  u.realizers.push_back(std::move(r));
}

llvm::Error applyOwnerTile(Operation *o, Attribute a, const TargetProfile &p,
                           RewriterBase &b) {
  using namespace intentdsl;
  auto f = p.services.get<CallFacts>();
  auto fn = o->getParentOfType<func::FuncOp>();
  bool projected = fn->hasAttr("kir.iteration");
  for (auto arg : fn.getArguments())
    if (isa<MemRefType>(arg.getType())) {
      auto source = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "kir.source");
      int64_t slot = projected && source ? source.getInt() : int64_t(arg.getArgNumber());
      auto *obj = slot >= 0 && size_t(slot) < f->arguments.size()
                      ? f->arguments[slot].getAsObject()
                      : nullptr;
      if (!obj)
        return llvm::createStringError("missing owner view at argument %lld",
                                       static_cast<long long>(slot));
      for (auto key : {"shape", "strides"}) {
        std::string attr = std::string("block.") + key;
        if (projected) {
          auto layout = projectedLayout(fn, arg.getArgNumber(), *f,
                                        StringRef(key) == "shape", true);
          if (!layout)
            return llvm::createStringError("missing projected owner layout");
          fn.setArgAttr(arg.getArgNumber(), attr, layout);
          continue;
        }
        auto *layout = obj->getArray(key);
        if (!layout || layout->size() != size_t(cast<MemRefType>(arg.getType()).getRank()))
          return llvm::createStringError("invalid owner %s rank at argument %lld", key,
                                         static_cast<long long>(slot));
        SmallVector<int64_t> ds;
        for (auto &v : *layout) {
          auto n = v.getAsInteger();
          if (!n || (StringRef(key) == "shape" && *n < 0))
            return llvm::createStringError("invalid owner %s at argument %lld", key,
                                           static_cast<long long>(slot));
          ds.push_back(*n);
        }
        fn.setArgAttr(arg.getArgNumber(), attr, b.getDenseI64ArrayAttr(ds));
      }
      if (auto ag = obj->getInteger("alias_group"))
        fn.setArgAttr(arg.getArgNumber(), "block.alias_group",
                      b.getI64IntegerAttr(*ag));
    }
  auto d = cast<OwnerChoiceAttr>(a);
  bool isSplitRhs = d.getMode() == OwnerMode::SplitRhs;
  o->removeAttr("block.owner_choice");
  o->setAttr("block.owner_tile",
             isSplitRhs ? b.getI64IntegerAttr(1) : d.getWidth());
  o->setAttr("block.owners", b.getI64IntegerAttr(block::ownerCount(o, *f)));
  if (isSplitRhs)
    o->setAttr("block.product_tile",
               b.getDenseI64ArrayAttr({d.getWidth().getInt(),
                                       d.getHeight().getInt(),
                                       d.getSpan().getInt(),
                                       d.getSplit().getInt()}));
  // A scalar owner that sweeps members can use the launch alternatives
  // registered by the target for that single-row width. Target-specific
  // panel/atomic choices still take priority in artifact emission.
  if (!isSplitRhs)
    if (const auto *rows = p.services.get<intentdsl::RowCapacity>()) {
    llvm::SmallSet<int64_t, 8> widths;
    o->walk([&](scf::ForOp loop) {
      if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
          !matchPattern(loop.getStep(), m_One()))
        return;
      APInt n;
      if (matchPattern(loop.getUpperBound(), m_ConstantInt(&n)) &&
          n.isStrictlyPositive())
        widths.insert(n.getSExtValue());
    });
    llvm::SmallSet<StringRef, 8> seen;
    SmallVector<Attribute> configs;
    bool tiledMap = d.getMode() == OwnerMode::TiledMap;
    for (const auto &row : rows->rows) {
      bool match =
          tiledMap ? (row.rows == d.getWidth().getInt() &&
                      row.width == d.getSpan().getInt())
                   : (row.rows == 1 && widths.contains(row.width));
      if (match && seen.insert(row.payload).second)
        configs.push_back(b.getStringAttr(row.payload));
    }
    if (!configs.empty())
      fn->setAttr("block.owner_native_options", b.getArrayAttr(configs));
  }
  if (d.getMode() == OwnerMode::TiledMap) {
    auto info = block::tiledMapInfo(*o, p);
    o->setAttr("block.map_strip", d.getSpan());
    int64_t split = llvm::divideCeil(info->extent, d.getSpan().getInt());
    if (split >= 2)
      o->setAttr("block.fold_split", b.getI64IntegerAttr(split));
    auto owners = o->getAttrOfType<IntegerAttr>("block.owners");
    // Consecutive CTAs should also follow contiguous columns when the
    // same independent row supplies several displaced input strips.
    // Keep indirect row lookups on their original owner traversal.
    bool denseStrips = info->packedRows && !info->indexedRows && !info->broadcastBytes;
    if ((denseStrips || (info->rowBytes && info->broadcastBytes)) && split > 1 && owners &&
        owners.getInt() > 0 && llvm::divideCeil(owners.getInt(), d.getWidth().getInt()) <= 65535)
      o->setAttr("block.columns_first", b.getUnitAttr());
  }
  if (d.getMode() == OwnerMode::SplitColumn) {
    auto plan = block::ownerColumnFold(*o, *f);
    o->setAttr(
        "block.column_fold",
        b.getDenseI64ArrayAttr({plan->rows, plan->columns,
                                d.getHeight().getInt(),
                                d.getWidth().getInt()}));
  }
  if (d.getMode() == OwnerMode::ScatterFold)
    o->setAttr("block.fold_split", d.getSplit());
  if (d.getMode() == OwnerMode::MatrixFold)
    o->setAttr("block.pair_axis", d.getAxis());
  if (d.getMode() == OwnerMode::Token ||
      d.getMode() == OwnerMode::MatrixFold) {
    o->setAttr("block.token_span", d.getSpan());
    if(o->hasAttr("block.pair_axis"))
      block::partitionOwnerFolds(o,d.getAxis().getInt(),d.getWidth().getInt(),d.getSpan().getInt());
    for (auto loop : o->getRegion(0).front().getOps<scf::ForOp>())
      if (auto fold = block::analyzeFold(loop, o->hasAttr("block.pair_axis"))) {
        loop->setAttr("block.contribution_width", d.getSpan());
        for (auto &op : loop.getBody()->without_terminator()) {
          if (block::rectangularTokenLoad(dyn_cast<kir::OwnerSlice>(&op), loop))
            op.setAttr("block.rectangular_tokens", b.getUnitAttr());
          if (o->hasAttr("block.pair_axis"))
            if (auto axis = block::shiftedTokenAxis(dyn_cast<kir::OwnerSlice>(&op),
                                                    loop, *f, d.getSpan().getInt()))
              op.setAttr("block.shifted_token_axis", b.getI64IntegerAttr(*axis));
          if (auto page = block::alignedPageExtent(
                  dyn_cast<kir::OwnerSlice>(&op), loop, *f,
                  d.getSpan().getInt()))
            op.setAttr("block.page_extent", b.getI64IntegerAttr(page));
        }
        if (o->hasAttr("block.pair_axis")) {
          if (block::countedPanel(loop, *f))
            loop->setAttr("block.counted_panels", b.getUnitAttr());
          if (block::sharedBounds(loop, d.getAxis().getInt(),
                                  d.getWidth().getInt())) {
            loop->setAttr("block.uniform_tokens", b.getUnitAttr());
            if (block::fullFoldPanels(
                    loop, *f, d.getSpan().getInt()))
              loop->setAttr("block.full_panels", b.getUnitAttr());
          } else if (llvm::any_of(
                       loop.getBody()->getTerminator()->getOperands(),
                       [](Value y) {
                         return isa<ShapedType>(y.getType()) &&
                                (!y.getDefiningOp() ||
                                 !intentdsl::kir::hasFastMath(
                                     y.getDefiningOp(),
                                     arith::FastMathFlags::afn));
                       }))
            loop->setAttr("block.repair_masked_nan", b.getUnitAttr());
          for (auto &op : loop.getBody()->without_terminator())
            if (block::tileDot(dyn_cast<kir::OwnerLaneSum>(&op), loop))
              op.setAttr("block.pair_dot", b.getUnitAttr());
          for (auto [combine, term] : fold->carries)
            if (isa<ShapedType>(term.getType()))
              combine->setAttr("block.masked_dot_update", b.getUnitAttr());
        }
      }
  }
  if (d.getMode() == OwnerMode::Shared) {
    auto reads = block::sharedReads(o, *f);
    o->setAttr("block.group_axis", d.getAxis());
    for (auto *s : reads->slices)
      s->setAttr("block.broadcast_read", b.getUnitAttr());
  }
  if (d.getMode() == OwnerMode::Forward) {
    o->setAttr("block.forward_slab", b.getUnitAttr());
    if (failed(block::forwardOwners(fn)))
      return llvm::createStringError("invalid forward owner plan");
  }
  if (auto group = d.getPrefetch())
    if (failed(block::groupReads(fn, group.getInt(), p)))
      return llvm::createStringError("cannot unroll selected read group");
  auto machine = p.services.get<block::OwnerMachine>();
  if (!machine || failed(block::planOwnerAccess(fn, *machine, true)))
    return llvm::createStringError("invalid realized owner access");
  return llvm::Error::success();
}

} // namespace intentdsl::block_pipeline
