#include "GroupReads.h"
#include "IndexedCarries.h"
#include "intentdsl/Analysis/ProjectedIndices.h"
#include "OwnerPredication.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/IRMapping.h"
using namespace mlir;
namespace intentdsl::block {
int64_t OrderedStream::maxWidth(int64_t group) const {
  if (group <= 0 || group > steps || steps % group)
    return 0;
  // Count the resident carry, its successor and the full prefetch, with
  // room for an equally sized set of arithmetic and address temporaries.
  int64_t available = registerBudget / 2 - group * commonWords;
  if (available <= 0)
    return 0;
  int64_t fit = available / (2 * carryWords + group * updateWords);
  // Prefetch holds several simultaneous payloads. Limit it to one
  // vector per issuing lane, versus two for a single live input step.
  int64_t issue = group == 1 ? transferLanes : transferLanes / 2;
  return std::min({fit, issue, extent & -extent});
}

std::optional<OrderedStream>
orderedStream(Operation *space, const compiler::TargetProfile &target) {
  auto caps = target.services.get<OwnerMachine>();
  auto facts = target.services.get<CallFacts>();
  auto fn = space->getParentOfType<func::FuncOp>();
  if (!caps || !facts || caps->residentRegisters <= 0 || caps->parallelMembers <= 1 ||
      fn->hasAttr("kir.iteration") || !target.features.count("register-segments"))
    return {};
  auto &body = space->getRegion(0).front();
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  unsigned rank = body.getNumArguments();
  auto loops = body.getOps<scf::ForOp>();
  if (!axes || !rank || axes.size() != rank || space->getNumOperands() != rank ||
      !llvm::hasSingleElement(loops))
    return {};
  auto lane = body.getArgument(rank - 1);
  auto loop = *loops.begin();
  auto extent = orderedArgDim(fn, facts, space->getOperand(rank - 1), axes[rank - 1]);
  auto steps = orderedStaticLoopExtent(loop, fn, facts);
  if (!extent || *extent <= 0 || !steps || *steps <= 0 ||
      !caps->fullUnrollTrips || caps->maxGroupReads < 1 ||
      llvm::divideCeil(*steps, caps->maxGroupReads) > caps->fullUnrollTrips ||
      loop->hasAttr("kir.reassociate") ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) || lane.use_empty())
    return {};
  OrderedStream s;
  s.extent = *extent;
  s.steps = *steps;
  s.registerBudget = caps->residentRegisters;
  for (Type t : loop.getResultTypes()) {
    if (!t.isIntOrFloat() || t.getIntOrFloatBitWidth() > 64)
      return {};
    s.carryWords += llvm::divideCeil(t.getIntOrFloatBitWidth(), 32);
  }
  if (!s.carryWords)
    return {};
  // Owner-independent scalars may use clamped metadata projections.
  // A lane or a carried value must never reach a shared address. Keep
  // contiguous transfers restricted to direct projections as before.
  compiler::ProjectedIndices projections;
  projections.bind(loop.getInductionVar(), s.steps);
  for (auto [i, axis] : llvm::enumerate(axes.asArrayRef().drop_back()))
    if (auto size = orderedArgDim(fn, facts, space->getOperand(i), axis))
      projections.bind(body.getArgument(i), *size);
  auto addBytes = [](int64_t &total, int64_t visits, int64_t bytes) {
    int64_t amount;
    return !llvm::MulOverflow(visits, bytes, amount) &&
           !llvm::AddOverflow(total, amount, total);
  };
  auto result = space->walk([&](Operation *op) {
    if (op == space || op == loop.getOperation() || op == body.getTerminator())
      return WalkResult::advance();
    if (op->getNumRegions() || llvm::any_of(op->getResultTypes(), [](Type t) {
          return isa<ShapedType>(t);
        }))
      return WalkResult::interrupt();
    auto load = dyn_cast<memref::LoadOp>(op);
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!load && !store) {
      if (llvm::is_contained(op->getOperands(), lane) || !isMemoryEffectFree(op))
        return WalkResult::interrupt();
      projections.observe(*op);
      return WalkResult::advance();
    }
    Value base = load ? load.getMemRef() : store.getMemRef();
    ValueRange indices = load ? load.getIndices() : store.getIndices();
    auto arg = dyn_cast<BlockArgument>(base);
    if (!arg || arg.getOwner() != &fn.front() || indices.empty())
      return WalkResult::interrupt();
    auto type = cast<MemRefType>(base.getType());
    auto bits = type.getElementTypeBitWidth();
    if (bits != 16 && bits != 32 && bits != 64)
      return WalkResult::interrupt();
    bool step = op->getBlock() == loop.getBody();
    int64_t visits = step ? s.steps : 1;
    if (!llvm::is_contained(indices, lane)) {
      if (!load || !addBytes(s.uniformBytes, visits, bits / 8))
        return WalkResult::interrupt();
      for (auto [i, index] : llvm::enumerate(indices)) {
        auto size = orderedArgDim(fn, facts, base, i);
        if (!size || !projections.contains(index, *size))
          return WalkResult::interrupt();
      }
      s.commonWords += llvm::divideCeil(bits, 32);
      return WalkResult::advance();
    }
    if (indices.back() != lane || llvm::count(op->getOperands(), lane) != 1 ||
        llvm::any_of(indices, [&](Value v) {
          return v != loop.getInductionVar() && !llvm::is_contained(body.getArguments(), v);
        }))
      return WalkResult::interrupt();
    auto last = type.getRank() - 1;
    auto stride = facts->axisStride(space, arg.getArgNumber(), last);
    if (!stride) {
      llvm::consumeError(stride.takeError());
      return WalkResult::interrupt();
    }
    if (*stride != 1 || orderedArgDim(fn, facts, base, last) != extent)
      return WalkResult::interrupt();
    s.laneBytes = std::max<int64_t>(s.laneBytes, bits / 8);
    if (!addBytes(load ? s.readBytes : s.writeBytes, visits, bits / 8))
      return WalkResult::interrupt();
    if (load && step)
      s.updateWords += llvm::divideCeil(bits, 32);
    return WalkResult::advance();
  });
  if (result.wasInterrupted() || !s.updateWords || !s.writeBytes)
    return {};
  s.transferLanes = 2 * caps->parallelMembers * (16 / s.laneBytes);
  return s;
}

bool canGroupReads(Operation *o, const intentdsl::compiler::TargetProfile &p,
                   unsigned width) {
  auto machine = p.services.get<OwnerMachine>();
  if (!machine || machine->parallelMembers <= 1 || width < 4 ||
      !llvm::isPowerOf2_64(width) || int64_t(width) > machine->maxGroupReads)
    return false;
  // Replay and enumeration require the same full-stream proof for
  // group widths outside the general panel schedules.
  if (width != 4 && width != 16) {
    auto stream = orderedStream(o, p);
    if (!stream || stream->steps != width || !stream->maxWidth(width))
      return false;
  }
  auto fn = o->getParentOfType<func::FuncOp>();
  auto abi = llvm::cantFail(
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi")));
  if (llvm::any_of(*abi.getAsArray(), [](auto &s) {
        return s.getAsObject()->getString("direction") == "InOut";
      }))
    return false;
  auto loops = o->getRegion(0).front().getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return false;
  auto loop = *loops.begin();
  // Grouping unrolls the carry into a serial chain. A reassociable fold
  // requires the yielded combiner to consume its own region iter argument.
  if (loop->hasAttr("kir.reassociate") || preferMemberCountStrip(loop, *machine))
    return false;
  // One resident prefix strip already reads every contribution together.
  // Unrolling for prefetched reads would destroy the prefix and serialize
  // its combine chain without bringing any additional reads into flight.
  if (coversPrefixWithOneStrip(loop, *o, p))
    return false;
  // A stable selection carries both value and position. Serial unrolling
  // obscures that pair before strip formation, losing the value collective
  // and the tie-breaking index reduction. Keep the original SSA relation
  // when the target can already process a warp of members together.
  if (loop.getNumResults() >= 2 && stableExtreme(loop))
    if (auto strip = classifyMemberStrip(fn, *o, 1, loop, p, p.services.get<CallFacts>());
        strip && strip->reduction && strip->width >= machine->warpSize)
      return false;
  // Integer sums do not need a floating reassociation grant. When a
  // complete column fits one legal member strip, serially extracting the
  // prefetched rows would lose the native collective. Keep the same
  // dependence and overflow checks as strip formation.
  if (loop.getNumResults() == 1 && loop.getResult(0).getType().isInteger(32) &&
      llvm::hasSingleElement(loop.getBody()->getOps<memref::LoadOp>())) {
    auto load = *loop.getBody()->getOps<memref::LoadOp>().begin();
    auto extent = getConstantIntValue(loop.getUpperBound());
    bool column = load.getIndices().size() == 2 &&
                  load.getIndices().front() == loop.getInductionVar() &&
                  loop.isDefinedOutsideOfLoop(load.getIndices().back());
    bool contiguous = false;
    if (load.getIndices().size() == 1) {
      auto add = load.getIndices().front().getDefiningOp<arith::AddIOp>();
      contiguous = add && add.getRhs() == loop.getInductionVar() &&
                   loop.isDefinedOutsideOfLoop(add.getLhs());
    }
    if (extent && *extent >= machine->warpSize && (column || contiguous))
      if (auto strip = classifyMemberStrip(fn, *o, 1, loop, p, p.services.get<CallFacts>());
          strip && strip->reduction && strip->width >= *extent)
        return false;
  }
  auto d = loop.getUpperBound().getDefiningOp<memref::DimOp>();
  if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      loop.getNumRegionIterArgs() == 0 ||
      llvm::any_of(*loop.getBody(),
                   [](Operation &o) { return o.getNumRegions() != 0; }))
    return false;
  bool hasRead = false;
  for (auto &op : loop.getBody()->without_terminator()) {
    Value base;
    if (auto load = dyn_cast<memref::LoadOp>(op))
      base = load.getMemRef();
    else if (op.getName().stripDialect() == "slice_read")
      base = op.getOperand(0);
    if (base) {
      auto arg = dyn_cast<BlockArgument>(base);
      if (!arg || arg.getOwner() != &fn.front() ||
          arg.getArgNumber() >= abi.getAsArray()->size() ||
          (*abi.getAsArray())[arg.getArgNumber()].getAsObject()->getString("direction") != "In")
        return false;
      hasRead = true;
    }
  }
  if (!hasRead)
    return false;
  std::optional<int64_t> n;
  APInt constant;
  if (matchPattern(loop.getUpperBound(), m_ConstantInt(&constant)))
    n = constant.getSExtValue();
  else if (d && d.getConstantIndex()) {
    auto *facts = p.services.get<CallFacts>();
    auto *shape = facts ? facts->shapeOf(d.getSource()) : nullptr;
    if (shape && *d.getConstantIndex() < shape->size())
      n = (*shape)[*d.getConstantIndex()].getAsInteger();
  }
  return n && *n >= width && *n % width == 0;
}
static void issueIndependentReads(scf::ForOp loop);

LogicalResult groupReads(func::FuncOp fn, unsigned width, const compiler::TargetProfile &p) {
  auto &space = fn.front().front();
  auto loop = *space.getRegion(0).front().getOps<scf::ForOp>().begin();
  auto extent = orderedStaticLoopExtent(loop, fn, p.services.get<CallFacts>());
  if (!extent || *extent < width || *extent % width)
    return failure();
  OpBuilder b(loop);
  if (!getConstantIntValue(loop.getUpperBound()))
    loop.setUpperBound(b.create<arith::ConstantIndexOp>(loop.getLoc(), *extent));
  auto stream = orderedStream(&space, p);
  if (stream)
    if (auto lanes = space.getAttrOfType<IntegerAttr>("block.owner_tile");
        lanes && lanes.getInt() > 0 && lanes.getInt() <= stream->maxWidth(width))
      fn->setAttr("block.stream_live_words",
                  b.getI64IntegerAttr(stream->liveWords(lanes.getInt(), width)));
  if (*extent == width && stream) {
    // SCF promotes a fully unrolled loop immediately. Keep the common
    // induction variable until the panel projection has proved the
    // transfer coordinates. Thread every yield into the next step in
    // order, including carries that are forwarded unchanged.
    auto loc = loop.getLoc();
    Value stride = b.create<arith::ConstantIndexOp>(loc, width);
    loop.setStep(stride);
    auto *body = loop.getBody();
    auto *yield = body->getTerminator();
    SmallVector<Operation *> step;
    for (auto &op : body->without_terminator())
      step.push_back(&op);
    SmallVector<Value> carry(yield->getOperands());
    b.setInsertionPoint(yield);
    for (unsigned j = 1; j < width; ++j) {
      IRMapping mapping;
      Value offset = b.create<arith::ConstantIndexOp>(loc, j);
      mapping.map(loop.getInductionVar(), b.create<arith::AddIOp>(loc, loop.getInductionVar(), offset));
      mapping.map(loop.getRegionIterArgs(), carry);
      for (Operation *op : step)
        b.clone(*op, mapping);
      for (auto [i, v] : llvm::enumerate(yield->getOperands()))
        carry[i] = mapping.lookupOrDefault(v);
    }
    yield->setOperands(carry);
    issueIndependentReads(loop);
    return success();
  }
  auto unrolled = loopUnrollByFactor(loop, width);
  if (failed(unrolled))
    return failure();
  if (!unrolled->mainLoopOp)
    return success();
  loop = *unrolled->mainLoopOp;
  issueIndependentReads(loop);
  return success();
}

static void issueIndependentReads(scf::ForOp loop) {
  auto *body = loop.getBody();
  // Issue carry-independent reads before the serial chain consumes them.
  // Ordered publication and any reads of writable views stay in source order.
  BackwardSliceOptions options;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) { return op->getBlock() == body; };
  DenseMap<Value, bool> stableViews;
  llvm::SmallPtrSet<Operation *, 32> prefetch;
  auto independent = [&](Operation *op) {
    return llvm::none_of(op->getOperands(), [&](Value operand) {
      auto arg = dyn_cast<BlockArgument>(operand);
      return arg && arg.getOwner() == body && arg != loop.getInductionVar();
    });
  };
  for (Operation &op : body->without_terminator()) {
    Value view;
    if (auto load = dyn_cast<memref::LoadOp>(op))
      view = load.getMemRef();
    else if (op.getName().getStringRef() == "block.tile_read" && op.getNumOperands() == 2)
      view = op.getOperand(0);
    else if (auto slice = dyn_cast<kir::OwnerSlice>(op);
             slice && !slice.getStoredMember())
      view = slice.getOwnerView();
    if (!view || !independent(&op))
      continue;
    auto [it, inserted] = stableViews.try_emplace(view, false);
    if (inserted)
      it->second = readOnlyInLoop(view, loop);
    if (!it->second)
      continue;
    llvm::SetVector<Operation *> address;
    getBackwardSlice(&op, &address, options);
    if (!llvm::all_of(address, [&](Operation *def) {
          return !def->getNumRegions() && isPure(def) && independent(def);
        }))
      continue;
    prefetch.insert(address.begin(), address.end());
    prefetch.insert(&op);
  }
  auto first = body->begin();
  for (Operation &op : llvm::make_early_inc_range(body->without_terminator())) {
    if (!prefetch.contains(&op))
      continue;
    if (&op == &*first)
      ++first;
    else
      op.moveBefore(body, first);
  }
}

void overlapMemberReads(scf::ForOp loop, int64_t registerWords) {
  // A single full, unguarded input rectangle per step. The second read
  // may be issued before the first update. Never interleave two update
  // chains or move a load across a publication.
  auto lo = getConstantIntValue(loop.getLowerBound());
  auto hi = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!lo || *lo != 0 || !hi || *hi <= 0 || !step || *step <= 0 ||
      *hi % *step || *hi / *step < 4 || (*hi / *step) % 2)
    return;
  Operation *input = nullptr;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions())
      return;
    if (op.getName().getStringRef() == "block.tile_read") {
      if (input || op.getNumOperands() != 2)
        return;
      input = &op;
    } else if (!isMemoryEffectFree(&op))
      return;
  }
  if (!input || !readOnlyInLoop(input->getOperand(0), loop))
    return;
  auto tile = dyn_cast<RankedTensorType>(input->getResult(0).getType());
  if (!tile || !tile.hasStaticShape() || tile.getNumElements() != *step ||
      tile.getElementTypeBitWidth() > 16 || *step > INT32_MAX)
    return;
  // Reserve two sets of live state, both narrow inputs and a working
  // FP32 register for each lane. Uniform counts use no incoming tile.
  int64_t cost = *step + llvm::divideCeil(2 * *step * tile.getElementTypeBitWidth(), 32);
  for (Value state : loop.getRegionIterArgs()) {
    if (state.use_empty())
      continue;
    auto type = dyn_cast<RankedTensorType>(state.getType());
    if (!type || !type.hasStaticShape())
      return;
    if (type.getNumElements() > *step || !type.getElementType().isIntOrFloat())
      return;
    cost += 2 * llvm::divideCeil(type.getNumElements() * type.getElementTypeBitWidth(), 32);
  }
  if (cost > registerWords)
    return;
  auto paired = loopUnrollByFactor(loop, 2);
  if (succeeded(paired) && paired->mainLoopOp)
    issueIndependentReads(*paired->mainLoopOp);
}

bool readOnlyInLoop(Value view, scf::ForOp loop) {
  return readOnlyInRegion(view, loop.getRegion());
}

bool readOnlyInRegion(Value view, Region &region) {
  auto fn = region.getParentOp()->getParentOfType<func::FuncOp>();
  auto arg = dyn_cast<BlockArgument>(view);
  auto signature = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!signature || !arg || arg.getOwner() != &fn.front())
    return false;
  auto abi = llvm::json::parse(signature);
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return false;
  }
  // Companion stages append private workspace arguments to the entry
  // point. They have no user-visible ABI slot and cannot be classified
  // as immutable inputs from the public signature.
  auto *slots = abi->getAsArray();
  if (!slots || arg.getArgNumber() >= slots->size())
    return false;
  auto *slot = (*slots)[arg.getArgNumber()].getAsObject();
  if (!slot || slot->getString("direction") != "In")
    return false;
  // Account for writes through a different view or effects with no known
  // location. A read-only ABI slot alone does not rule out aliases.
  return !region
              .walk([&](Operation *op) {
                if (op == region.front().getTerminator() &&
                    op->getName().stripDialect() == "end" &&
                    isa<kir::OwnerRegion>(region.getParentOp()))
                  return WalkResult::advance();
                if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
                    isMemoryEffectFree(op))
                  return WalkResult::advance();
                auto memory = dyn_cast<MemoryEffectOpInterface>(op);
                if (!memory)
                  return WalkResult::interrupt();
                SmallVector<MemoryEffects::EffectInstance> effects;
                memory.getEffects(effects);
                for (auto &effect : effects)
                  if (!isa<MemoryEffects::Read>(effect.getEffect()) &&
                      (!effect.getValue() ||
                       !orderedViewsDisjoint(fn, nullptr, view,
                                             effect.getValue())))
                    return WalkResult::interrupt();
                return WalkResult::advance();
              })
              .wasInterrupted();
}

std::optional<PanelRead> panelRead(Operation &op, scf::ForOp loop,
                                   unsigned width, bool unrolled) {
  if (op.getBlock() != loop.getBody())
    return {};
  // Before unrolling, use the guarded address to assess the panel shape.
  // Unrolling keeps each guard and its load together. Grouped access after
  // unrolling still requires an unguarded load.
  Operation *effect =
      unrolled ? nullptr : guardedOwnerEffect(dyn_cast<scf::IfOp>(&op));
  auto load = dyn_cast<memref::LoadOp>(effect ? effect : &op);
  auto slice = dyn_cast<kir::OwnerSlice>(effect ? effect : &op);
  if (!load && (!slice || slice.getStoredMember()))
    return {};
  auto view = load ? load.getMemRef() : slice.getOwnerView();
  auto fn = loop->getParentOfType<func::FuncOp>();
  auto rank = cast<MemRefType>(view.getType()).getRank();
  PanelRead read{view, SmallVector<Value>(rank), -1,
                 slice ? slice.getMemberAxis() : -1,
                 0, 0};
  Value iv = loop.getInductionVar();
  const auto end = getConstantIntValue(loop.getUpperBound());
  if (!end || *end < width || *end % width ||
      getConstantIntValue(loop.getLowerBound()) != 0)
    return {};
  ValueRange indices = load ? ValueRange(load.getIndices()) : slice.getOwnerIndices();
  unsigned pos = 0;
  auto offsetOf = [](Value value) {
    // SCF unrolling materializes each offset as iteration times old step.
    if (auto scaled = value.getDefiningOp<arith::MulIOp>()) {
      if (getConstantIntValue(scaled.getLhs()) == 1)
        return getConstantIntValue(scaled.getRhs());
      if (getConstantIntValue(scaled.getRhs()) == 1)
        return getConstantIntValue(scaled.getLhs());
    }
    return getConstantIntValue(value);
  };
  for (int64_t d = 0; d < rank; ++d) {
    if (d == read.sliceAxis) {
      read.sliceWidth = orderedArgDim(fn, nullptr, view, d).value_or(0);
      if (!llvm::isPowerOf2_64(read.sliceWidth))
        return {};
      continue;
    }
    Value coord = indices[pos++];
    if (loop.isDefinedOutsideOfLoop(coord)) {
      read.coords[d] = coord;
      continue;
    }
    auto offset = coord == iv ? std::optional<int64_t>(0) : std::nullopt;
    if (unrolled)
      if (auto add = coord.getDefiningOp<arith::AddIOp>()) {
        if (add.getLhs() == iv)
          offset = offsetOf(add.getRhs());
        else if (add.getRhs() == iv)
          offset = offsetOf(add.getLhs());
      }
    auto extent = orderedArgDim(fn, nullptr, view, d);
    if (!offset || *offset < 0 || *offset >= width || read.panelAxis >= 0 ||
        !extent || *extent < *end || *extent % width)
      return {};
    read.panelAxis = d;
    read.offset = *offset;
  }
  if (read.panelAxis < 0)
    return {};
  return read;
}

namespace {
// An owner that publishes one scalar at a time may fold the published
// prefix with any ordered combiner. Keep each earlier publication in SSA
// instead of synchronizing global memory before every prefix read. Clone
// the original order and keep every store, including the zero-trip seed.
void forwardOrderedPrefix(Operation &space, const OwnerMachine &machine) {
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  auto lanes = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (body.getNumArguments() != 1 || !llvm::hasSingleElement(loops) ||
      !lanes || lanes.getInt() <= 0)
    return;
  auto outer = *loops.begin();
  auto nested = outer.getBody()->getOps<scf::ForOp>();
  auto stores = outer.getBody()->getOps<memref::StoreOp>();
  auto count = getConstantIntValue(outer.getUpperBound());
  if (!llvm::hasSingleElement(nested) || !llvm::hasSingleElement(stores) ||
      !count || *count < 2 || uint64_t(*count) > machine.fullUnrollTrips ||
      outer.getNumResults() || !outer.getInductionVar().getType().isIndex() ||
      getConstantIntValue(outer.getLowerBound()) != 0 ||
      getConstantIntValue(outer.getStep()) != 1)
    return;
  auto inner = *nested.begin();
  auto store = *stores.begin();
  auto view = dyn_cast<BlockArgument>(store.getMemRef());
  auto fn = space.getParentOfType<func::FuncOp>();
  auto owner = body.getArgument(0);
  auto row = outer.getInductionVar();
  auto col = inner.getInductionVar();
  auto element = store.getValue().getType();
  if (!view || view.getOwner() != &fn.front() || !element.isIntOrFloat() ||
      !injectiveSliceLayout(fn, view) || store.getIndices().size() != 2 ||
      store.getIndices()[0] != owner || store.getIndices()[1] != row ||
      orderedArgDim(fn, nullptr, view, 1).value_or(-1) < *count ||
      !inner->isBeforeInBlock(store) || !inner.getNumResults() ||
      inner.getUpperBound() != row || getConstantIntValue(inner.getLowerBound()) != 0 ||
      getConstantIntValue(inner.getStep()) != 1 ||
      llvm::any_of(inner.getResultTypes(), [](Type t) { return !t.isIntOrFloat(); }))
    return;
  auto words = llvm::divideCeil(element.getIntOrFloatBitWidth(), 32);
  if (*count * int64_t(words) > machine.residentRegisters / lanes.getInt() / 4)
    return;
  // Bound expanded work by the ordinary unroll budget. No unknown effects,
  // cross-owner access, or potentially overlapping second view may write
  // through the resident values.
  int64_t ops = 0;
  bool reused = false;
  for (Block *block : {outer.getBody(), inner.getBody()}) {
    for (auto &op : block->without_terminator()) {
      if (&op == inner || &op == store)
        continue;
      ops += block == outer.getBody() ? *count : *count * (*count - 1) / 2;
      if (ops > int64_t(machine.fullUnrollBodyOps) * machine.fullUnrollTrips)
        return;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (load.getMemRef() != view) {
          if (!orderedViewsDisjoint(fn, nullptr, view, load.getMemRef()))
            return;
          continue;
        }
        if (load.getIndices().size() != 2 || load.getIndices()[0] != owner ||
            load.getIndices()[1] != (block == inner.getBody() ? col : row))
          return;
        if (block == outer.getBody() && !load->isBeforeInBlock(store))
          return;
        reused |= block == inner.getBody();
      } else if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
                 !llvm::all_of(op.getResultTypes(), [](Type t) {
                   return t.isIntOrIndexOrFloat();
                 }))
        return;
    }
  }
  if (!reused)
    return;
  OpBuilder b(outer);
  SmallVector<Value> prefix, indices;
  for (int64_t r = 0; r < *count; ++r) {
    IRMapping map;
    indices.push_back(b.create<arith::ConstantIndexOp>(outer.getLoc(), r));
    map.map(row, indices.back());
    for (auto &op : outer.getBody()->without_terminator()) {
      if (&op == store)
        continue;
      if (&op != inner) {
        b.clone(op, map);
        continue;
      }
      SmallVector<Value> carry;
      for (Value init : inner.getInitArgs())
        carry.push_back(map.lookupOrDefault(init));
      for (int64_t c = 0; c < r; ++c) {
        map.map(col, indices[c]);
        map.map(inner.getRegionIterArgs(), carry);
        for (auto &step : inner.getBody()->without_terminator()) {
          auto load = dyn_cast<memref::LoadOp>(step);
          if (load && load.getMemRef() == view)
            map.map(load.getResult(), prefix[c]);
          else
            b.clone(step, map);
        }
        carry.clear();
        for (Value next : inner.getYieldedValues())
          carry.push_back(map.lookupOrDefault(next));
      }
      map.map(inner.getResults(), carry);
    }
    prefix.push_back(map.lookupOrDefault(store.getValue()));
  }
  // All initial inputs are independent of the forwarded prefix. Delaying
  // publication until all reads have issued removes inter-row barriers.
  for (auto [i, v] : llvm::enumerate(prefix)) {
    IRMapping map;
    map.map(row, indices[i]);
    map.map(store.getValue(), v);
    b.clone(*store, map);
  }
  outer.erase();
}

// Within a forward scan, a position selected from the previous position
// and the current IV cannot be later than the next IV. Prove the fact on
// the loop, before replication hides the induction behind a select chain.
void foldPriorPositions(scf::ForOp loop, PatternRewriter &rw) {
  auto iv = loop.getInductionVar();
  auto begin = getConstantIntValue(loop.getLowerBound());
  if (!begin || *begin < 0 || !matchPattern(loop.getStep(), m_One()))
    return;
  for (auto [init, prior, next] :
       llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(), loop.getYieldedValues())) {
    if (prior.getType() != iv.getType())
      continue;
    auto choose = next.getDefiningOp<arith::SelectOp>();
    if (!choose || !((choose.getTrueValue() == prior && choose.getFalseValue() == iv) ||
                     (choose.getFalseValue() == prior && choose.getTrueValue() == iv)))
      continue;
    auto start = getConstantIntValue(init);
    if (!start || *start < 0 || *start > *begin)
      continue;
    for (auto &use : llvm::make_early_inc_range(prior.getUses())) {
      auto cmp = dyn_cast<arith::CmpIOp>(use.getOwner());
      if (!cmp || cmp.getLhs() != prior || cmp.getRhs() != iv)
        continue;
      using P = arith::CmpIPredicate;
      auto pred = cmp.getPredicate();
      bool strict = pred == P::slt || pred == P::ult;
      if (strict ? *start == *begin : pred != P::sle && pred != P::ule)
        continue;
      rw.setInsertionPoint(cmp);
      rw.replaceOpWithNewOp<arith::ConstantIntOp>(cmp, 1, 1);
    }
  }
}

struct UnrollOwnerLoop : OpRewritePattern<scf::ForOp> {
  UnrollOwnerLoop(MLIRContext *ctx, const OwnerMachine &machine, unsigned group)
      : OpRewritePattern(ctx), machine(machine), group(group) {}

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &rewriter) const override {
    if (memberStrip(loop) ||
        loop->hasAttr("block.selection_capacity") ||
        loop->hasAttr("block.contribution_width") ||
        getConstantIntValue(loop.getStep()) != 1)
      return failure();
    // A reduction seeded from its first member starts at the next member.
    // Bound replication by the remaining trip count. Keep the original IV
    // for address specialization and preserve the order of all carry updates.
    auto begin = getConstantIntValue(loop.getLowerBound());
    auto end = getConstantIntValue(loop.getUpperBound());
    if (!begin || !end || *begin < 0 || *end <= *begin)
      return failure();
    int64_t trips = *end - *begin;
    unsigned ops = 0;
    if (loop.getRegion().walk([&](Operation *op) {
          return ++ops > machine.fullUnrollBodyOps || isa<scf::ForOp>(op)
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }).wasInterrupted())
      return failure();
    if (group && *begin == 0 && trips % group == 0 &&
        llvm::any_of(loop.getBody()->without_terminator(), [&](Operation &op) {
          auto read = panelRead(op, loop, group, false);
          return read && readOnlyInLoop(read->view, loop);
        }))
      return success(succeeded(loopUnrollByFactor(loop, group)));
    if (uint64_t(trips) > machine.fullUnrollTrips ||
        llvm::any_of(loop.getInitArgs(),
                     [](Value v) { return isa<ShapedType>(v.getType()); }))
      return failure();
    if (loop.getRegion().walk([&](Operation *op) {
          if (auto slice = dyn_cast<kir::OwnerSlice>(op))
            return slice.getStoredMember() ? WalkResult::interrupt()
                                           : WalkResult::advance();
          if (isMemoryEffectFree(op) ||
              op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
            return WalkResult::advance();
          auto memory = dyn_cast<MemoryEffectOpInterface>(op);
          SmallVector<MemoryEffects::EffectInstance> effects;
          if (memory)
            memory.getEffects(effects);
          return memory && llvm::all_of(effects, [](auto &effect) {
                   return isa<MemoryEffects::Read>(effect.getEffect());
                 }) ? WalkResult::advance() : WalkResult::interrupt();
        }).wasInterrupted())
      return failure();
    // Only the serial chain below visits every IV in increasing order.
    // A planned member strip may compare positions from separate lanes
    // and must retain its original tie breaker and entire combiner.
    if (!loop->hasAttr("kir.reassociate") && !loop->hasAttr("kir.permutable_reduction")) {
      OpBuilder::InsertionGuard insertion(rewriter);
      foldPriorPositions(loop, rewriter);
    }
    // MLIR 20 has loopUnrollFull for affine.for only. The SCF utility
    // promotes the one-trip loop left by unrolling by its exact trip count.
    if (trips == 1)
      return loop.promoteIfSingleIteration(rewriter);
    return success(succeeded(loopUnrollByFactor(loop, trips)));
  }

  const OwnerMachine &machine;
  unsigned group;
};
} // namespace

void prepareOwnerLoops(Operation &scope, const OwnerMachine &machine,
                       unsigned group) {
  if (scope.hasAttr("block.reuse_member_reads"))
    forwardOrderedPrefix(scope, machine);
  // SCF's unroll utility manages its own rewriter and can erase the loop.
  // Use postorder so any cloned child has already been visited.
  UnrollOwnerLoop unroll(scope.getContext(), machine, group);
  PatternRewriter rw(scope.getContext());
  scope.walk([&](scf::ForOp loop) {
    rw.setInsertionPoint(loop);
    (void)unroll.matchAndRewrite(loop, rw);
  });
}
} // namespace intentdsl::block
