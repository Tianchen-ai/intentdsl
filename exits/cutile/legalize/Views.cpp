#include "intentdsl/levels/execution/block/decisions/Cuda.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Transforms/CSE.h"
#include "intentdsl/levels/execution/block/ir/TileControl.h"
#include "intentdsl/levels/execution/block/ir/TileQuotient.h"
#include "../capabilities/Index.h"
#include "../transforms/NarrowAddress.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"

#include "intentdsl/levels/algorithm/kir/ir/ApproximateExp.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/Analysis/Access.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/KeyReduction.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Grid.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OrderedPanel.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "intentdsl/levels/execution/block/ir/CheckedPrefix.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <set>

#include "Dialect.h.inc"
namespace intentdsl::cutile_pipeline {
void registerOwnerFragments(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
using namespace mlir;
using namespace intentdsl::compiler;
void registerIR(DialectRegistry &);
void specializeIndexedRange(func::FuncOp);
void groupUnitCounts(func::FuncOp);
void reduceConstantIndexDivisions(func::FuncOp);
void orderProductLoads(func::FuncOp);
void scheduleIndirectPanels(func::FuncOp, int64_t registerWords);
void issuePrefixReads(func::FuncOp, int64_t capacity);
void predicateCheckedRanges(func::FuncOp, unsigned);
void specializeContiguousRows(func::FuncOp, int64_t);
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &);
llvm::Error describeArtifact(ModuleOp, llvm::raw_pwrite_stream &);
TerminalPrinter cutilePrinter();
void registerContracts(Pipeline &);
LogicalResult verifyArrayGeometry(func::FuncOp,const TargetProfile &);
bool completeStripWrite(func::FuncOp, Operation *, const TargetProfile &);
void foldMaskedFills(func::FuncOp, const TargetProfile &);
bool validMaskedFill(func::FuncOp, Operation *, FloatAttr, const TargetProfile &);
intentdsl::block::OwnerAccess
nativeOwnerViews(const intentdsl::block::OwnerMachine *);
namespace {
// A value check can be a separate summary launch or a CTA-local
// prologue. The latter has no bounds workspace. Identify both product
// arms structurally: TileIR 1.6 can stall at the asynchronous barriers
// of mutually exclusive matrix loops on SM90. Keep transfers outside
// the dispatch, and ordinary single-path products, eligible for TMA.
llvm::SmallPtrSet<Operation *, 8>
guardedProductReads(func::FuncOp fn, const TargetProfile &profile) {
  llvm::SmallPtrSet<Operation *, 8> reads;
  auto &entry = fn.front().front();
  bool summary = entry.hasAttr("block.value_bounds");
  // Retained scores expose all the rectangular inputs at once. TileIR
  // may prefetch those reads together, without a loop stage boundary.
  // Require room for the complete set before permitting asynchronous
  // staging. Ordinary ct.load still preserves the rectangular accesses.
  if (!summary && entry.hasAttr("block.token_span") &&
      entry.hasAttr("block.pair_axis") && entry.getNumRegions() == 1) {
    auto machine = profile.services.get<intentdsl::block::OwnerMachine>();
    int64_t left = machine ? machine->panelBytes : 0;
    SmallVector<Operation *> planes;
    for (auto &read : entry.getRegion(0).front()) {
      if (read.getName().getStringRef() != "ct_src.rect_read")
        continue;
      planes.push_back(&read);
      auto type = cast<RankedTensorType>(read.getResult(0).getType());
      int64_t bytes = llvm::divideCeil(type.getElementTypeBitWidth(), 8);
      if (!bytes || !type.hasStaticShape() || type.getNumElements() > left / bytes)
        left = -1;
      else
        left -= type.getNumElements() * bytes;
    }
    if (left < 0)
      reads.insert(planes.begin(), planes.end());
  }
  // The comparison keeps the checked loop bounds and pre-stage intact.
  // Disable only the transfer permission on the streamed rectangles.
  if (summary && entry.hasAttr("block.pair_axis") &&
      profile.features.count("disable-checked-loop-tma"))
    entry.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "ct_src.rect_read" &&
          op->getParentOfType<scf::ForOp>())
        reads.insert(op);
    });
  if (!summary && (!entry.hasAttr("block.pair_axis") ||
                   !profile.features.count("avoid-conditional-tma")))
    return reads;
  auto product = [](Region &arm) {
    return arm.walk([](Operation *op) {
      return op->getName().getStringRef() == "ct_src.tile_dot"
                 ? WalkResult::interrupt() : WalkResult::advance();
    }).wasInterrupted();
  };
  entry.walk([&](scf::IfOp branch) {
    if (!summary && (!product(branch.getThenRegion()) || !product(branch.getElseRegion())))
      return;
    branch.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "ct_src.rect_read")
        reads.insert(op);
    });
  });
  return reads;
}

bool hasGuardedRows(Operation &entry) {
  return entry.hasAttr("block.pair_axis") && entry.walk([](Operation *op) {
    return op->getName().getStringRef() == "ct_src.tile_read" && op->hasAttr("ct_src.in_bounds")
               ? WalkResult::interrupt() : WalkResult::advance();
  }).wasInterrupted();
}

// At the highest offered CTA residency a panel must coexist with its
// dot operands, its accumulator and loop-carried tiles. Count subword
// elements packed into register words and count each SSA tile once.
bool offerWidePanel(Operation &entry, const intentdsl::block::OwnerMachine *machine) {
  if (!machine || machine->residentRegisters <= 0)
    return false;
  bool panel = entry.hasAttr("block.panel_solve") || entry.hasAttr("block.panel_carry") ||
               hasGuardedRows(entry) ||
               (entry.hasAttr("block.value_bounds") && entry.hasAttr("block.pair_axis"));
  constexpr int64_t maxBlocks = 4;
  return entry.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    bool reduce = name == "ct_src.summary_reduce";
    bool collect = reduce || name == "ct_src.summary_collect";
    if (!collect && (!panel || op->getName().getStringRef() != "ct_src.tile_dot" ||
                     op->getNumResults() != 1))
      return WalkResult::advance();
    auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!collect && (!result || !result.getElementType().isF32()))
      return WalkResult::advance();
    int64_t words = 0;
    llvm::SmallDenseSet<Value, 8> seen;
    auto count = [&](Value value) {
      auto t = dyn_cast<RankedTensorType>(value.getType());
      if (t && t.hasStaticShape() && t.getRank() == 2 &&
          t.getElementType().isIntOrFloat() && seen.insert(value).second)
        words += llvm::divideCeil(t.getNumElements() * t.getElementTypeBitWidth(), 32);
    };
    if (!collect)
      count(op->getResult(0));
    if (reduce) {
      // The direct reduction first expands each masked sample to the same
      // (i32, f32, f32) record consumed by the partial reduction's collect.
      auto tile = cast<RankedTensorType>(op->getOperand(0).getType());
      if (tile.hasStaticShape())
        words += 3 * tile.getNumElements();
    } else {
      for (auto arg : op->getOperands())
        count(arg);
    }
    // The centered difference is still live after producing the mean
    // correction. Reserve its FP32 lanes alongside the three incoming
    // fields, independent of where the horizontal merge is placed.
    if (collect) {
      auto tile = cast<RankedTensorType>(op->getOperand(0).getType());
      if (tile.hasStaticShape())
        words += tile.getNumElements();
    }
    for (auto loop = op->getParentOfType<scf::ForOp>(); loop;
         loop = loop->getParentOfType<scf::ForOp>())
      for (auto value : loop.getRegionIterArgs())
        count(value);
    return words >= llvm::divideCeil(machine->residentRegisters, maxBlocks)
               ? WalkResult::interrupt() : WalkResult::advance();
  }).wasInterrupted();
}

int64_t carryWorkers(Operation &entry, const intentdsl::compiler::TargetProfile &profile) {
  auto *issue = profile.services.get<intentdsl::block::OrderedPanelIssue>();
  auto tile = entry.getAttrOfType<DenseI64ArrayAttr>("block.ordered_panels");
  if (issue && tile && tile.size() == 3 && tile[0] == issue->rows &&
      tile[1] == issue->columns && tile[2] == issue->depth)
    return issue->workerWarps;
  // A single ordered owner cannot overlap a second CTA. A full-width
  // panel reduction inside its recurrence also keeps private vectors
  // live across the tile. Distribute the issue packet over its native
  // worker team instead of reserving space for a second, unused CTA.
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  auto *limits = profile.services.get<intentdsl::RowCapacity>();
  auto owners = entry.getAttrOfType<IntegerAttr>("block.owners");
  if (!tile && machine && limits && owners && owners.getInt() == 1 &&
      entry.getParentOfType<func::FuncOp>()->hasAttr("block.owner_scratch") &&
      machine->ownerVectorBytes && machine->warpSize > 0 &&
      limits->mapIssueBytes == 8 * machine->warpSize * machine->ownerVectorBytes) {
    bool fullPanel = entry.walk([&](Operation *op) {
      if (op->getName().getStringRef() != "ct_src.tile_reduce")
        return WalkResult::advance();
      auto type = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto loop = op->getParentOfType<scf::ForOp>();
      return type && type.hasStaticShape() && type.getRank() == 2 &&
                     type.getDimSize(0) > 1 && type.getElementType().isF32() &&
                     type.getNumElements() * 4 >= limits->mapIssueBytes &&
                     loop && loop->getParentOfType<scf::ForOp>()
                 ? WalkResult::interrupt() : WalkResult::advance();
    }).wasInterrupted();
    if (fullPanel)
      return 8;
  }
  return 0;
}

bool offerWideCarry(Operation &entry, const intentdsl::compiler::TargetProfile &profile) {
  if (!profile.features.count("auto-packed-workers") &&
      !profile.features.count("wide-group-workers"))
    return false;
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  if (!machine || machine->residentRegisters <= 0 || !entry.hasAttr("block.ordered_panels"))
    return false;
  // An ordered matrix update keeps the incoming narrow result until
  // the complete dot has been scaled. A second staged operand pair
  // competes with that live update in a pipelined issue group.
  return entry.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "ct_src.tile_dot" || op->getNumOperands() < 2 ||
        op->getNumResults() != 1)
      return WalkResult::advance();
    auto words = [](Value v) -> int64_t {
      auto t = dyn_cast<RankedTensorType>(v.getType());
      return t && t.hasStaticShape() && t.getElementType().isIntOrFloat()
                 ? llvm::divideCeil(t.getNumElements() * t.getElementTypeBitWidth(), 32)
                 : 0;
    };
    int64_t operands = words(op->getOperand(0)) + words(op->getOperand(1));
    return 2 * operands + 3 * words(op->getResult(0)) > machine->residentRegisters
               ? WalkResult::interrupt() : WalkResult::advance();
  }).wasInterrupted();
}

// Require a complete, fixed row projection. In particular, a partial
// column tile crossing the physical width still needs its own predicate.
static std::optional<int64_t> indexedRowCount(func::FuncOp f, Operation *read,
                                               const TargetProfile &profile) {
  if (!profile.features.count("fixed-indexed-views") || read->getNumOperands() < 2 ||
      f->hasAttr("ct_src.native_views"))
    return {};
  auto arg = dyn_cast<BlockArgument>(read->getOperand(0));
  auto *address = read->getOperand(1).getDefiningOp();
  if (!arg || arg.getOwner() != &f.front() || f.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
      !address || address->getName().getStringRef() != "ct_src.tile_address" ||
      address->getNumOperands() != 3 || address->getOperand(0) != arg)
    return {};
  auto projection = address->getAttrOfType<DenseI64ArrayAttr>("projection");
  auto shape = f.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  auto *facts = profile.services.get<intentdsl::CallFacts>();
  auto *bound = facts ? facts->shapeOf(arg) : nullptr;
  if (!projection || projection.asArrayRef() != ArrayRef<int64_t>{0, 1} ||
      !shape || shape.size() != 2 || !bound || bound->size() != 2 ||
      f.getArgAttr(arg.getArgNumber(), "block.strides") != address->getAttr("strides"))
    return {};
  for (unsigned i : {0u, 1u})
    if (shape[i] <= 0 || shape[i] > INT32_MAX || (*bound)[i].getAsInteger() != shape[i])
      return {};
  Value column = address->getOperand(2);
  if (auto add = column.getDefiningOp<arith::AddIOp>(); add && integerSplat(add.getLhs()) == 0)
    column = add.getRhs();
  auto *axis = column.getDefiningOp();
  auto dim = dyn_cast<RankedTensorType>(column.getType());
  if (!axis || axis->getName().getStringRef() != "ct_src.tile_axis" ||
      !dim || dim.getRank() != 1 || !dim.hasStaticShape() || dim.getDimSize(0) > shape[1])
    return {};
  return shape[0];
}

bool guardedRowAddress(func::FuncOp f, Operation *read, const TargetProfile &profile) {
  auto count = indexedRowCount(f, read, profile);
  if (!count)
    return false;
  auto *addr = read->getOperand(1).getDefiningOp();
  return guardedRowLimit(addr->getOperand(1).getDefiningOp<arith::SelectOp>()) == count;
}

// The SDK would check every feature independently. Validate once per
// row instead. A masked-out id cannot read even a safe row of the table.
// The i64 negative-index normalization precedes both comparisons.
static void predicateWideRows(func::FuncOp f, const TargetProfile &profile) {
  auto &program = f.front().front();
  if (!program.hasAttr("block.map_strip") || !profile.features.count("fixed-indexed-views") ||
      intentdsl::cutile::indexBits(f, profile) != 32)
    return;
  f.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "ct_src.tile_read" || op->getNumOperands() != 2)
      return;
    auto count = indexedRowCount(f, op, profile);
    if (!count)
      return;
    auto *addr = op->getOperand(1).getDefiningOp();
    auto row = addr->getOperand(1).getDefiningOp<arith::SelectOp>();
    auto tile = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!addr->hasOneUse() || !row || !tile || tile.getRank() != 2 || !tile.hasStaticShape() ||
        !getElementTypeOrSelf(row.getType()).isInteger(64))
      return;
    auto negative = row.getCondition().getDefiningOp<arith::CmpIOp>();
    auto wrap = row.getTrueValue().getDefiningOp<arith::AddIOp>();
    if (!negative || !wrap || negative.getPredicate() != arith::CmpIPredicate::slt ||
        negative.getLhs() != row.getFalseValue() || wrap.getLhs() != row.getFalseValue() ||
        integerSplat(negative.getRhs()) != 0 || integerSplat(wrap.getRhs()) != count)
      return;
    OpBuilder b(addr);
    auto loc = op->getLoc();
    Value zero = negative.getRhs();
    Value ge = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, row, zero);
    Value lt = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, row, wrap.getRhs());
    Value valid = b.create<arith::AndIOp>(loc, ge, lt);
    Value safe = b.create<arith::SelectOp>(loc, valid, row, zero);
    addr->setOperand(1, safe);
    OperationState spread(loc, "ct_src.tile_broadcast");
    spread.addOperands(valid);
    spread.addAttribute("axis", b.getI64IntegerAttr(0));
    spread.addTypes(tile.clone(b.getI1Type()));
    op->insertOperands(2, b.create(spread)->getResult(0));
  });
}

bool rectangularSlab(Operation *op,func::FuncOp fn){
  auto arg=dyn_cast<BlockArgument>(op->getOperand(0));
  auto owner=fn->getAttrOfType<IntegerAttr>("kir.owner_axis");
  if(!owner || owner.getInt()>1 || !arg || arg.getOwner()!=&fn.front())return false;
  if(op->getNumOperands()<3)return false;
  auto *r=op->getOperand(1).getDefiningOp(),*c=op->getOperand(2).getDefiningOp();
  if(!r || r->getName().stripDialect()!="rows" || !c || c->getName().stripDialect()!="columns")return false;
  auto shape=fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),"ct_src.shape");
  return shape && shape.size()==3 && llvm::isPowerOf2_64(shape[2]) &&
    llvm::all_of(fn->getAttrOfType<ArrayAttr>("block.configs"),[](Attribute row){
      return llvm::isPowerOf2_64(cast<DictionaryAttr>(row).getAs<IntegerAttr>("width").getInt());
    });
}
bool usesCutileFtzAttr(Operation *op) {
  StringRef full = op->getName().getStringRef();
  return full == "ct_src.div" || full == "arith.divf" || full == "math.exp2" ||
         (full == "math.exp" &&
          intentdsl::kir::hasFastMath(op, arith::FastMathFlags::afn));
}
void bindCutileFtz(Operation *op) {
  if (usesCutileFtzAttr(op) && intentdsl::kir::allowsSignedFtz(op))
    op->setAttr("ct_src.ftz", UnitAttr::get(op->getContext()));
  else
    op->removeAttr("ct_src.ftz");
}
// Unroll a short chain of independent input projections into a single
// register tile. Only the address and operand broadcasts become static;
// the multiply/add order and the accumulator type stay unchanged.
static bool shortOuterProduct(scf::ForOp loop, int64_t steps) {
  if (loop.getNumResults() != 1 || steps < 2 || steps > 32) return false;
  auto ty = dyn_cast<RankedTensorType>(loop.getResult(0).getType());
  if (!ty || ty.getRank() != 2 || !ty.hasStaticShape() ||
      !ty.getElementType().isF32() || ty.getNumElements() > 2048)
    return false;
  auto add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!add || add.getLhs() != loop.getRegionIterArgs()[0]) return false;
  auto mul = add.getRhs().getDefiningOp<arith::MulFOp>();
  if (!mul || !mul->hasOneUse()) return false;
  for (auto [i, v] : llvm::enumerate(mul->getOperands())) {
    auto *broadcast = v.getDefiningOp();
    if (!broadcast || broadcast->getName().getStringRef() != "ct_src.tile_broadcast")
      return false;
    auto axis = broadcast->getAttrOfType<IntegerAttr>("axis");
    auto *load = broadcast->getOperand(0).getDefiningOp();
    if (!axis || axis.getInt() != int64_t(i) || !load ||
        load->getName().getStringRef() != "ct_src.tile_read" ||
        load->getBlock() != loop.getBody()) return false;
  }
  // Bound code growth before the downstream tile compiler sees the body.
  return int64_t(loop.getBody()->getOperations().size()) * steps <= 6144;
}

void computeCutileLoopAttrs(scf::ForOp loop, StringAttr &kindOut,
                            ArrayAttr &boundsOut) {
  Builder b(loop.getContext());
  auto constInt = [](Value v) -> std::optional<int64_t> {
    auto cst = v.getDefiningOp<arith::ConstantOp>();
    if (!cst)
      return std::nullopt;
    auto ia = dyn_cast<IntegerAttr>(cst.getValue());
    if (!ia || ia.getValue().getSignificantBits() > 64)
      return std::nullopt;
    return ia.getInt();
  };
  auto constI32 = [](Value v) -> std::optional<int64_t> {
    auto cst = v.getDefiningOp<arith::ConstantOp>();
    if (!cst)
      return std::nullopt;
    auto ia = dyn_cast<IntegerAttr>(cst.getValue());
    if (!ia || !ia.getValue().isSignedIntN(32))
      return std::nullopt;
    return ia.getInt();
  };
  Value ops[3] = {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()};
  bool hasNestedLoop =
      loop.getBody()
          ->walk([](scf::ForOp) { return WalkResult::interrupt(); })
          .wasInterrupted();
  int64_t carriedWords = 0;
  for (Type rt : loop.getResultTypes()) {
    if (auto st = dyn_cast<ShapedType>(rt); st && st.hasStaticShape())
      carriedWords +=
          st.getNumElements() *
          std::max<int64_t>(1, llvm::divideCeil(st.getElementTypeBitWidth(), 32));
  }
  bool dynamicBounds = !constInt(ops[0]) || !constInt(ops[1]);
  if (loop.getInductionVar().getType().isInteger(32) &&
      !(hasNestedLoop && dynamicBounds && carriedWords >= 16384)) {
    kindOut = b.getStringAttr("range_i32");
    SmallVector<Attribute, 3> bounds;
    for (Value v : ops) {
      if (auto c = constInt(v))
        bounds.push_back(b.getI64IntegerAttr(*c));
      else
        bounds.push_back(b.getUnitAttr());
    }
    boundsOut = b.getArrayAttr(bounds);
    return;
  }
  auto lb = constI32(ops[0]), ub = constI32(ops[1]), st = constI32(ops[2]);
  if (lb && ub && st) {
    bool expand = !hasNestedLoop && *lb == 0 && *st == 1 && shortOuterProduct(loop, *ub);
    kindOut = b.getStringAttr(expand ? "static_iter" : "range_const");
    boundsOut = b.getArrayAttr({b.getI64IntegerAttr(*lb),
                                b.getI64IntegerAttr(*ub),
                                b.getI64IntegerAttr(*st)});
    return;
  }
  kindOut = b.getStringAttr("while");
  boundsOut = {};
}
ArrayAttr computeCutileExtraParams(func::FuncOp fn) {
  Builder b(fn.getContext());
  SmallVector<Attribute> extra;
  auto convention =
      fn.front().front().getAttrOfType<StringAttr>("calling_convention");
  bool matrix = convention && convention.getValue() == "matrix";
  bool direct = convention || intentdsl::kir::orderedOwners(fn);
  if (!direct) {
    int rank = cast<MemRefType>(
                   fn.getArgument(intentdsl::domainSlot(fn)).getType())
                   .getRank();
    if (rank > 2)
      for (int i = 0; i < rank - 1; ++i)
        extra.push_back(
            b.getStringAttr("D" + std::to_string(i) + ":ct.Constant[int]"));
    if (fn->getAttr("block.grid") == intentdsl::block::grid(b, true))
      extra.push_back(b.getStringAttr("COLUMN_TILES:ct.Constant[int]"));
  }
  extra.push_back(b.getStringAttr(matrix   ? "BM:ct.Constant[int]"
                                  : direct ? "ROWS:ct.Constant[int]"
                                           : "R:ct.Constant[int]"));
  extra.push_back(b.getStringAttr(matrix   ? "BN:ct.Constant[int]"
                                  : direct ? "WIDTH:ct.Constant[int]"
                                           : "W:ct.Constant[int]"));
  return b.getArrayAttr(extra);
}
bool broadcastInner(Value viewArg, func::FuncOp fn) {
  auto arg = dyn_cast<BlockArgument>(viewArg);
  if (!arg || arg.getOwner() != &fn.front())
    return false;
  auto strides =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "ct_src.strides");
  auto shape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "ct_src.shape");
  return strides && shape && !strides.empty() &&
         strides.size() == shape.size() && strides.asArrayRef().back() == 0 &&
         shape.asArrayRef().back() > 0;
}
bool alignedProjectedView(Value viewArg, func::FuncOp fn,
                          const intentdsl::CallFacts &facts, bool permitTma) {
  if (!permitTma)
    return false;
  auto arg = dyn_cast<BlockArgument>(viewArg);
  if (!arg || arg.getOwner() != &fn.front())
    return false;
  auto view = cast<MemRefType>(arg.getType());
  int64_t elemBytes = llvm::divideCeil(view.getElementTypeBitWidth(), 8);
  unsigned slot = arg.getArgNumber();
  if (auto map = fn.getArgAttrOfType<AffineMapAttr>(slot, "kir.indexing")) {
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "ct_src.strides");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "ct_src.shape");
    auto src = fn.getArgAttrOfType<IntegerAttr>(slot, "kir.source");
    if (!strides || !shape || strides.size() != size_t(view.getRank()) ||
        shape.size() != strides.size() || strides.empty() ||
        strides.asArrayRef().back() != 1 || !src || src.getInt() < 0 ||
        size_t(src.getInt()) >= facts.arguments.size())
      return false;
    for (int64_t st : strides.asArrayRef().drop_back())
      if (st <= 0 || (st * elemBytes) % 16 != 0)
        return false;
    auto *srcObj = facts.arguments[src.getInt()].getAsObject();
    auto *srcStrides = srcObj ? srcObj->getArray("strides") : nullptr;
    if (!srcStrides || srcStrides->size() != map.getValue().getNumResults())
      return false;
    int64_t offsetElems = 0;
    for (auto [i, expr] : llvm::enumerate(map.getValue().getResults())) {
      SmallVector<int64_t> factors(map.getValue().getNumDims() + 1, 0);
      auto st = (*srcStrides)[i].getAsInteger();
      if (!st || !intentdsl::coefficients(expr, factors))
        return false;
      int64_t term = 0;
      if (__builtin_mul_overflow(factors.back(), *st, &term) ||
          __builtin_add_overflow(offsetElems, term, &offsetElems))
        return false;
    }
    return offsetElems >= 0 && (offsetElems * elemBytes) % 16 == 0;
  }
  if (slot >= facts.arguments.size())
    return false;
  auto *obj = facts.arguments[slot].getAsObject();
  auto *strides = obj ? obj->getArray("strides") : nullptr;
  if (!strides || strides->size() != size_t(view.getRank()) || strides->empty())
    return false;
  if ((*strides)[strides->size() - 1].getAsInteger() != 1)
    return false;
  for (size_t i = 0; i + 1 < strides->size(); ++i) {
    auto st = (*strides)[i].getAsInteger();
    if (!st || *st <= 0 || (*st * elemBytes) % 16 != 0)
      return false;
  }
  return true;
}
// Whole independent matrix states are read and published outside the
// recurrence. There is no pending pipelined tile transfer at the store.
static bool completeStateTile(Operation *op, func::FuncOp fn,
                              const intentdsl::CallFacts &facts, bool tma) {
  auto &space = fn.front().front();
  if (op->getParentOp() != &space || !space.hasAttr("block.ordered_map") ||
      !alignedProjectedView(op->getOperand(0), fn, facts, tma))
    return false;
  auto tile = dyn_cast<RankedTensorType>(op->getNumResults()
      ? op->getResult(0).getType() : op->getOperand(1).getType());
  auto *shape = facts.shapeOf(op->getOperand(0));
  if (!tile || !tile.hasStaticShape() || tile.getRank() != 3 || !shape ||
      shape->size() != 3 || !tile.getElementType().isF32() ||
      tile.getDimSize(0) <= 0 || tile.getDimSize(2) % 4 ||
      llvm::any_of(tile.getShape(), [](int64_t n) { return n > 256; }))
    return false;
  auto count = (*shape)[0].getAsInteger();
  return count && *count > 0 && *count % tile.getDimSize(0) == 0 &&
         (*shape)[1].getAsInteger() == tile.getDimSize(1) &&
         (*shape)[2].getAsInteger() == tile.getDimSize(2);
}

bool panelPermitsTma(Operation *op, func::FuncOp fn,
                     const intentdsl::CallFacts &facts, bool permitTma) {
  bool shifted = op->hasAttr("block.shifted_token_axis");
  if (!shifted && !op->hasAttr("block.rectangular_tokens"))
    return false;
  auto *parent = op->getParentOp();
  auto span =
      parent ? parent->getAttrOfType<IntegerAttr>("block.contribution_width")
             : IntegerAttr();
  if (!span || span.getInt() <= 0 ||
      !alignedProjectedView(op->getOperand(0), fn, facts, permitTma))
    return false;
  auto view = cast<MemRefType>(op->getOperand(0).getType());
  int64_t elemBytes = llvm::divideCeil(view.getElementTypeBitWidth(), 8);
  auto arg = cast<BlockArgument>(op->getOperand(0));
  auto shape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  if (!shape || shape.empty())
    return false;
  int64_t depth = shape.asArrayRef().back();
  return depth > 0 && llvm::isPowerOf2_64(depth) &&
         span.getInt() * depth * elemBytes <= 16384;
}
bool ownerRectPermitsTma(Operation *op, func::FuncOp fn,
                         const intentdsl::CallFacts &facts, bool permitTma) {
  if (op->getName().stripDialect() != "slice_read" ||
      !op->hasAttr("block.owner_rectangle") ||
      !alignedProjectedView(op->getOperand(0), fn, facts, permitTma))
    return false;
  auto rows = fn.front().front().getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!rows || rows.getInt() < 32)
    return false;
  auto view = cast<MemRefType>(op->getOperand(0).getType());
  int64_t elemBytes = llvm::divideCeil(view.getElementTypeBitWidth(), 8);
  auto arg = cast<BlockArgument>(op->getOperand(0));
  auto shape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  if (!shape || shape.empty())
    return false;
  int64_t depth = shape.asArrayRef().back();
  return depth > 0 && llvm::isPowerOf2_64(depth) &&
         rows.getInt() * depth * elemBytes <= 16384;
}
bool tileLoadStorePermitsTma(Value viewArg, func::FuncOp fn,
                             const intentdsl::CallFacts &facts,
                             bool permitTma) {
  if (!permitTma)
    return false;
  auto arg = dyn_cast<BlockArgument>(viewArg);
  if (!arg || arg.getOwner() != &fn.front())
    return false;
  int rank = cast<MemRefType>(arg.getType()).getRank();
  auto configs = fn->getAttrOfType<ArrayAttr>("block.configs");
  if (rank <= 2 && configs && !configs.empty() &&
      llvm::all_of(configs, [](Attribute row) {
        return cast<DictionaryAttr>(row).getAs<IntegerAttr>("rows").getInt() ==
               1;
      }))
    return false;
  unsigned slot = arg.getArgNumber();
  if (rank <= 2 && !fn.getArgAttr(slot, "kir.indexing"))
    return true;
  if (!alignedProjectedView(viewArg, fn, facts, permitTma))
    return false;
  if (rank > 2) {
    std::optional<int64_t> rowDim;
    if (auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "ct_src.shape");
        shape && shape.size() == size_t(rank))
      rowDim = shape[rank - 2];
    else if (auto *sh = facts.shapeOf(arg); sh && sh->size() == size_t(rank))
      rowDim = (*sh)[rank - 2].getAsInteger();
    auto configs = fn->getAttrOfType<ArrayAttr>("block.configs");
    if (!rowDim || *rowDim <= 0 || !configs)
      return false;
    OpBuilder b(&fn.front().front());
    Location loc = fn.getLoc();
    auto buf = b.create<memref::AllocOp>(
        loc, MemRefType::get({*rowDim}, b.getI8Type()));
    Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
    Value cHi = b.create<arith::ConstantIndexOp>(loc, *rowDim);
    bool allExact = true;
    for (Attribute row : configs) {
      int64_t r =
          cast<DictionaryAttr>(row).getAs<IntegerAttr>("rows").getInt();
      if (r <= 0 || *rowDim < r) {
        allExact = false;
        break;
      }
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointAfter(cHi.getDefiningOp());
      Value cStep = b.create<arith::ConstantIndexOp>(loc, r);
      auto loop = b.create<scf::ForOp>(loc, c0, cHi, cStep);
      b.setInsertionPointToStart(loop.getBody());
      auto sub = b.create<memref::SubViewOp>(
          loc, buf, ArrayRef<OpFoldResult>{loop.getInductionVar()},
          ArrayRef<OpFoldResult>{b.getIndexAttr(r)},
          ArrayRef<OpFoldResult>{b.getIndexAttr(1)});
      auto tp = intentdsl::compiler::proveTailAccess(sub.getOperation());
      loop.erase();
      cStep.getDefiningOp()->erase();
      if (!tp.proven || tp.kind != intentdsl::compiler::TailKind::ExactInBounds) {
        allExact = false;
        break;
      }
    }
    cHi.getDefiningOp()->erase();
    c0.getDefiningOp()->erase();
    buf.erase();
    if (!allExact)
      return false;
  }
  return true;
}
struct Lower : PassWrapper<Lower, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lower)
  bool tma;
  intentdsl::CallFacts facts;
  Lower(const intentdsl::cutile::ArrayIndices &indices,
        const intentdsl::CallFacts &f)
      : tma(indices.permitTma), facts(f) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::cutile::TileSource, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    auto fn = cast<func::FuncOp>(getOperation().getBody()->back());
    if (tma)
      for (auto f : getOperation().getOps<func::FuncOp>())
        f->setAttr("ct_src.tma", UnitAttr::get(fn.getContext()));
    if (fn.front().front().getName().getStringRef() == "block.tile_program") {
      getOperation().walk(bindCutileFtz);
      return;
    }
    if(failed(intentdsl::specializeProjectedLayout(fn,facts,"ct_src",true))){signalPassFailure();return;}
    getOperation().walk<WalkOrder::PostOrder>([&](Operation *op) {
      if (op->getName().getDialectNamespace() != "block" ||
          op->getName().getStringRef() == "block.philox_uniform")
        return;
      OpBuilder b(op);
      OperationState s(op->getLoc(), ("ct_src." + op->getName().stripDialect()).str());
      s.addAttributes(op->getAttrs());
      if (op->hasAttr("block.page_extent") &&
          alignedProjectedView(op->getOperand(0), fn, facts, tma))
        s.addAttribute("ct_src.page_tma", b.getUnitAttr());
      if (panelPermitsTma(op, fn, facts, tma))
        s.addAttribute("ct_src.panel_tma", b.getUnitAttr());
      if (ownerRectPermitsTma(op, fn, facts, tma))
        s.addAttribute("ct_src.owner_tma", b.getUnitAttr());
      s.addOperands(op->getOperands());
      s.addTypes(op->getResultTypes());
      for (auto &region : op->getRegions())
        s.addRegion()->takeBody(region);
      auto *lowered=b.create(s);
      op->replaceAllUsesWith(lowered);
      op->erase();
    });
    fn.walk(bindCutileFtz);
  }
};
// cuTile 1.6 fuses two equal rounding modes even when RN is explicit.
// Preserve the representation of an independently rounded product at its use.
static void preserveProductRounding(func::FuncOp f) {
  SmallVector<Operation *> products;
  f.walk([&](Operation *mul) {
    auto name = mul->getName().getStringRef();
    if (name != "ct_src.mul" && !isa<arith::MulFOp>(mul))
      return;
    auto elem = getElementTypeOrSelf(mul->getResult(0).getType());
    if (!elem.isF16() && !elem.isBF16() && !elem.isF32())
      return;
    for (auto *use : mul->getUsers()) {
      auto n = use->getName().getStringRef();
      if ((n == "ct_src.add" || n == "ct_src.sub" || isa<arith::AddFOp, arith::SubFOp>(use)) &&
          (mul->hasAttr("ct_src.round_nearest") || use->hasAttr("ct_src.round_nearest") ||
           mul->hasAttr("block.round_nearest") || use->hasAttr("block.round_nearest") ||
           !intentdsl::compiler::hasFastMath(mul, arith::FastMathFlags::contract) ||
           !intentdsl::compiler::hasFastMath(use, arith::FastMathFlags::contract))) {
        products.push_back(mul);
        break;
      }
    }
  });
  for (auto *mul : products) {
    OpBuilder b(mul);
    auto result = mul->getResult(0).getType();
    // cuda.tile's fuse_mul_addsub matches an immediate floating multiply.
    // Materialize the rounded bits at the declared width before addition.
    b.setInsertionPointAfter(mul);
    Type bits =
        b.getIntegerType(getElementTypeOrSelf(result).getIntOrFloatBitWidth());
    if (auto shape = dyn_cast<ShapedType>(result))
      bits = shape.clone(bits);
    auto raw =
        b.create<arith::BitcastOp>(mul->getLoc(), bits, mul->getResult(0));
    auto rounded = b.create<arith::BitcastOp>(mul->getLoc(), result, raw);
    mul->getResult(0).replaceAllUsesExcept(rounded, raw);
  }
}

// Recover the scalar base of a contiguous vector of column coordinates.
static Value rowSegmentStart(Value coord, int64_t width) {
  auto add = coord.getDefiningOp<arith::AddIOp>();
  if (!add)
    return {};
  for (unsigned i : {0u, 1u}) {
    auto *bc = add->getOperand(i).getDefiningOp();
    auto *axis = add->getOperand(1 - i).getDefiningOp();
    if (bc && axis && bc->getName().getStringRef() == "ct_src.tile_broadcast" &&
        bc->getAttrOfType<IntegerAttr>("axis").getInt() == -1 &&
        !isa<ShapedType>(bc->getOperand(0).getType()) &&
        axis->getName().getStringRef() == "ct_src.tile_axis" &&
        cast<RankedTensorType>(axis->getResult(0).getType()).getDimSize(0) ==
            width)
      return bc->getOperand(0);
  }
  return {};
}

// For a scalar binary32 divisor d, share a split reciprocal over the row.
// A single rounded binary64 reciprocal can displace a binary32 subnormal
// midpoint. Keep 29 bits of the inverse and subtract one unit of that
// precision from its magnitude. Both parts have the sign of the inverse,
// including when d is a power of two. For finite nonzero x,d:
//
//   x*hi and d*hi are exact (24+29 <= 53), as is 1-d*hi by Sterbenz.
//   0 < 1-d*hi < 2^-26. The two rounded low products and the inverse
//   contribute < 2^-76 relative to x/d before the final binary64 add.
//
// Every exact binary32 midpoint therefore rounds to itself in binary64.
// Otherwise the minimum distance to a midpoint is 1/(2*significand(d))
// binary32 ulps or greater, well above the final binary64 error. This
// applies at the subnormal boundary too. All finite products fit in the
// normal binary64 range. Same-sign scales preserve signed zero and infinity.
static Value splitRowQuotient(arith::DivFOp div, Operation *broadcast) {
  OpBuilder b(div);
  auto loc = div.getLoc();
  auto tile = cast<RankedTensorType>(div.getType());
  auto wide = tile.clone(b.getF64Type());
  auto divisor = broadcast->getOperand(0);
  auto like = [&](Type scalar) -> Type {
    auto shape = dyn_cast<RankedTensorType>(divisor.getType());
    return shape ? Type(shape.clone(scalar)) : scalar;
  };
  auto fp = like(b.getF64Type());
  auto bitsTy = like(b.getI64Type());
  auto integer = [&](int64_t n) -> Value {
    if (auto shape = dyn_cast<RankedTensorType>(bitsTy))
      return b.create<arith::ConstantOp>(loc, DenseElementsAttr::get(shape, n));
    return b.create<arith::ConstantIntOp>(loc, n, 64);
  };
  auto scale = [&](Value s) -> Value {
    auto *copy = b.clone(*broadcast);
    copy->setOperand(0, s);
    copy->getResult(0).setType(wide);
    return copy->getResult(0);
  };
  Value one = b.create<arith::ConstantOp>(loc, b.getOneAttr(fp));
  Value d = b.create<arith::ExtFOp>(loc, fp, divisor);
  Value r = b.create<arith::DivFOp>(loc, one, d);
  Value bits = b.create<arith::BitcastOp>(loc, bitsTy, r);
  Value mask = integer(0x7ff0000000000000LL);
  Value exponent = b.create<arith::AndIOp>(loc, bits, mask);
  auto ne = arith::CmpIPredicate::ne;
  Value normal = b.create<arith::AndIOp>(
      loc, b.create<arith::CmpIOp>(loc, ne, exponent, integer(0)),
      b.create<arith::CmpIOp>(loc, ne, exponent, mask));
  // For a zero, infinite or NaN divisor use the original reciprocal twice.
  // Guard the integer subtraction even for the bit pattern of -0.0.
  constexpr int64_t unit = int64_t(1) << 24;
  Value safe = b.create<arith::SelectOp>(loc, normal, bits, integer(0));
  Value top = b.create<arith::AndIOp>(loc, safe, integer(-unit));
  Value biased = b.create<arith::SubIOp>(loc, top, integer(unit));
  Value hi = b.create<arith::BitcastOp>(loc, fp, biased);
  hi = b.create<arith::SelectOp>(loc, normal, hi, r);
  Value rem = b.create<arith::SubFOp>(loc, one, b.create<arith::MulFOp>(loc, d, hi));
  Value lo = b.create<arith::SelectOp>(loc, normal, b.create<arith::MulFOp>(loc, r, rem), r);
  Value x = b.create<arith::ExtFOp>(loc, wide, div.getLhs());
  Value main = b.create<arith::MulFOp>(loc, x, scale(hi));
  Value correction = b.create<arith::MulFOp>(loc, x, scale(lo));
  return b.create<arith::TruncFOp>(loc, tile, b.create<arith::AddFOp>(loc, main, correction));
}

// A complete input tile can use the bulk path when it would occupy
// at least half of the resident registers and fits in shared memory.
static bool stageResidentInput(Operation *read, const intentdsl::block::OwnerMachine &owner) {
  auto tile = cast<RankedTensorType>(read->getResult(0).getType());
  int64_t bytes = tile.hasStaticShape()
                      ? llvm::divideCeil(tile.getNumElements() * tile.getElementTypeBitWidth(), 8)
                      : 0;
  return owner.residentRegisters > 0 && bytes >= 2 * owner.residentRegisters &&
         bytes <= owner.panelBytes;
}

// A single straight-line row can stage both streams if the shared
// memory budget covers them together. Exclude pipelined loops, multiple
// publications and narrow rows which do not warrant a bulk transfer.
static bool stagedRowStore(Operation *write, func::FuncOp fn,
                           const intentdsl::CallFacts &facts,
                           const TargetProfile &profile, bool tma) {
  auto &space = fn.front().front();
  auto *owner = profile.services.get<intentdsl::block::OwnerMachine>();
  if (!owner || !space.hasAttr("block.resident_row") ||
      !space.hasAttr("ct_src.contiguous_rows") || write->getParentOp() != &space ||
      write->getNumOperands() != 4 || !alignedProjectedView(write->getOperand(0), fn, facts, tma))
    return false;
  auto tile = dyn_cast<RankedTensorType>(write->getOperand(1).getType());
  auto *shape = facts.shapeOf(write->getOperand(0));
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  if (!tile || !tile.hasStaticShape() || tile.getRank() != 2 || tile.getDimSize(0) != 1 ||
      !shape || shape->size() != 2 || !owners || (*shape)[0].getAsInteger() != owners.getInt() ||
      (*shape)[1].getAsInteger() != tile.getDimSize(1))
    return false;
  Operation *input = nullptr;
  for (auto &op : space.getRegion(0).front().without_terminator()) {
    auto name = op.getName().getStringRef();
    if (op.getNumRegions() || name == "ct_src.tile_write" ||
        (&op != write && name == "ct_src.rect_write"))
      return false;
    if (name != "ct_src.rect_read")
      continue;
    auto bulk = op.getAttrOfType<BoolAttr>("allow_tma");
    if (input || !op.isBeforeInBlock(write) || op.getResult(0).getType() != tile ||
        !bulk || !bulk.getValue() || !op.hasAttr("block.complete_rectangle"))
      return false;
    input = &op;
  }
  int64_t elementBytes = llvm::divideCeil(tile.getElementTypeBitWidth(), 8);
  return input && elementBytes > 0 && stageResidentInput(input, *owner) &&
         tile.getNumElements() <= owner->panelBytes / (2 * elementBytes);
}

static void widenFinalDivisions(func::FuncOp fn, int64_t registers, bool staged) {
  auto &entry = fn.front().front();
  if (!entry.hasAttr("block.resident_row") || !entry.hasAttr("ct_src.contiguous_rows") ||
      fn->hasAttr("kir.strict_numerics") || registers <= 0)
    return;
  fn.walk([&](arith::DivFOp div) {
    auto tile = dyn_cast<RankedTensorType>(div.getType());
    if (!tile || !tile.hasStaticShape() || !tile.getElementType().isF32() ||
        !div->hasOneUse() || div.getFastmath() != arith::FastMathFlags::none ||
        intentdsl::compiler::effectiveDenormalMode(div) != llvm::DenormalMode::getIEEE())
      return;
    auto narrow = dyn_cast<arith::TruncFOp>(*div->user_begin());
    auto *broadcast = div.getRhs().getDefiningOp();
    // Independent scalar records already carry a whole-row register
    // budget. A final use can stream the high and low products without
    // a second live copy of the source or an additional tile load.
    if (!broadcast || broadcast->getName().getStringRef() != "ct_src.tile_broadcast")
      return;
    Value divisor = broadcast->getOperand(0);
    auto row = dyn_cast<RankedTensorType>(divisor.getType());
    bool scalar = entry.hasAttr("block.token_span") && divisor.getType().isF32() &&
                  tile.getRank() == 1;
    // When a full packed row is staged, the final quotient can consume
    // the input in place. BF16 has binary32's exponent range, so the
    // single reciprocal used below for binary16 is not sufficient.
    bool packed = staged && tile.getRank() == 2 && tile.getDimSize(0) == 1 &&
                  row && row.hasStaticShape() && row.getNumElements() == 1 &&
                  row.getElementType().isF32() && narrow &&
                  getElementTypeOrSelf(narrow.getType()).isBF16() &&
                  !narrow.getRoundingmodeAttr() &&
                  intentdsl::compiler::effectiveDenormalMode(narrow) == llvm::DenormalMode::getIEEE();
    if ((scalar || packed) && tile.getNumElements() >= 32 &&
        tile.getNumElements() <= registers) {
      div.replaceAllUsesWith(splitRowQuotient(div, broadcast));
      div.erase();
      if (broadcast->use_empty())
        broadcast->erase();
      return;
    }
    intentdsl::block::widenHalfQuotient(div, registers);
  });
}

// Compute an allowed reciprocal before the loop at the unbroadcast width.
static void hoistTileReciprocals(func::FuncOp fn) {
  if (fn->hasAttr("kir.strict_numerics"))
    return;
  fn.walk([&](arith::DivFOp div) {
    if (!intentdsl::compiler::hasFastMath(div, arith::FastMathFlags::arcp) ||
        intentdsl::compiler::effectiveDenormalMode(div) !=
            llvm::DenormalMode::getIEEE())
      return;
    auto *broadcast = div.getRhs().getDefiningOp();
    auto loop = div->getParentOfType<scf::ForOp>();
    if (!loop || !broadcast ||
        broadcast->getName().getStringRef() != "ct_src.tile_broadcast")
      return;
    Value divisor = broadcast->getOperand(0);
    auto output = dyn_cast<RankedTensorType>(div.getType());
    auto input = dyn_cast<RankedTensorType>(divisor.getType());
    if (!output || !output.hasStaticShape() ||
        !output.getElementType().isF32() ||
        !getElementTypeOrSelf(divisor).isF32() ||
        (input && (!input.hasStaticShape() ||
                   input.getNumElements() >= output.getNumElements())) ||
        !loop.isDefinedOutsideOfLoop(divisor))
      return;
    OpBuilder b(loop);
    auto loc = div.getLoc();
    auto one =
        b.create<arith::ConstantOp>(loc, b.getOneAttr(divisor.getType()));
    auto inverse =
        b.create<arith::DivFOp>(loc, one, divisor, div.getFastmathAttr());
    b.setInsertionPoint(div);
    Operation *scale = b.clone(*broadcast);
    scale->setOperand(0, inverse);
    auto product = b.create<arith::MulFOp>(
        loc, div.getLhs(), scale->getResult(0), div.getFastmathAttr());
    // Both replacement ops inherit the original division's denormal mode,
    // including an explicit IEEE override inside an FTZ scope.
    for (Operation *op : {inverse.getOperation(), product.getOperation()})
      if (intentdsl::compiler::effectiveDenormalMode(op) != llvm::DenormalMode::getIEEE())
        intentdsl::compiler::setDenormalMode(op, llvm::DenormalMode::getIEEE());
    div.replaceAllUsesWith(product.getResult());
    div.erase();
    if (broadcast->use_empty())
      broadcast->erase();
  });
}

// Pack independent row reductions whose input producers can all be made
// available at the first reduction. No load, branch, previous reduction or
// effect may move. Dependence on an earlier result rejects the whole group.
static void groupRowSums(func::FuncOp fn, const intentdsl::block::OwnerMachine &machine) {
  auto &entry = fn.front().front();
  if (!entry.hasAttr("block.joint_moment") || fn->hasAttr("kir.strict_numerics") ||
      machine.residentRegisters <= 0)
    return;
  SmallVector<SmallVector<Operation *>> groups;
  DenseMap<Block *, unsigned> current;
  entry.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "ct_src.tile_reduce" ||
        op->getAttrOfType<StringAttr>("algebra") != "sum" ||
        op->getAttrOfType<IntegerAttr>("axis").getInt() != 1)
      return;
    auto tile = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!tile || !tile.hasStaticShape() || tile.getRank() != 2 ||
        !tile.getElementType().isF32())
      return;
    auto [it, fresh] = current.try_emplace(op->getBlock(), groups.size());
    // Fill one independent product of row sums at a time. Appending an
    // observable beyond the live-input limit must not dismantle every
    // earlier collective. A remaining single field stays a scalar sum.
    if (!fresh) {
      auto &batch = groups[it->second];
      if (batch.front()->getOperand(0).getType() != tile ||
          tile.getNumElements() > machine.residentRegisters / int64_t(batch.size() + 1))
        it->second = groups.size();
    }
    if (it->second == groups.size())
      groups.emplace_back();
    groups[it->second].push_back(op);
  });
  for (auto &sums : groups) {
    Operation *anchor = sums.front();
    auto type = cast<RankedTensorType>(anchor->getOperand(0).getType());
    if (sums.size() < 2 || type.getNumElements() > machine.residentRegisters / int64_t(sums.size()))
      continue;
    DenseSet<Operation *> seen;
    SmallVector<Operation *> move;
    auto available = [&](auto &self, Value value) -> bool {
      auto *op = value.getDefiningOp();
      if (!op || op->getBlock() != anchor->getBlock() || op->isBeforeInBlock(anchor))
        return true;
      if (op->getNumRegions() || !isPure(op) ||
          op->getName().getStringRef() == "ct_src.tile_reduce" ||
          op->getName().getStringRef() == "ct_src.tile_dot")
        return false;
      if (!seen.insert(op).second)
        return true;
      for (auto operand : op->getOperands())
        if (!self(self, operand))
          return false;
      move.push_back(op);
      return true;
    };
    if (!llvm::all_of(sums, [&](Operation *op) {
          return op->getOperand(0).getType() == type && available(available, op->getOperand(0));
        }))
      continue;
    for (auto *op : move)
      op->moveBefore(anchor);
    OpBuilder b(anchor);
    OperationState state(anchor->getLoc(), "ct_src.row_sums");
    for (auto *op : sums) {
      state.addOperands(op->getOperand(0));
      state.addTypes(op->getResult(0).getType());
    }
    auto *group = b.create(state);
    for (auto [op, result] : llvm::zip_equal(sums, group->getResults())) {
      op->getResult(0).replaceAllUsesWith(result);
      op->erase();
    }
  }
}

static DenseI64ArrayAttr sumArities(func::FuncOp fn) {
  std::set<int64_t> counts;
  fn.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "ct_src.row_sums")
      counts.insert(op->getNumResults());
  });
  if (counts.empty())
    return {};
  return Builder(fn.getContext()).getDenseI64ArrayAttr(SmallVector<int64_t>(counts.begin(), counts.end()));
}

// Native ct.sum chooses a reduction tree from the producer layout. A different
// orientation of the same local MMA must not also change a sibling row sum.
// The segmented planner has already proved that this local additive reduction
// can be regrouped. Pair adjacent members without crossing a row or interval.
static void fixLocalSumOrder(scf::ForOp loop, int64_t rows, int64_t width) {
  if (width < 2 || !llvm::isPowerOf2_64(width))
    return;
  for (auto &op : llvm::make_early_inc_range(loop.getBody()->without_terminator())) {
    if (op.getName().getStringRef() != "ct_src.tile_reduce" ||
        op.getAttrOfType<StringAttr>("algebra") != "sum")
      continue;
    OpBuilder b(&op);
    if (op.getAttrOfType<IntegerAttr>("axis") != b.getI64IntegerAttr(1))
      continue;
    Value tile = op.getOperand(0);
    auto f32 = b.getF32Type();
    if (tile.getType() != RankedTensorType::get({rows, width}, f32) ||
        op.getResult(0).getType() != RankedTensorType::get({rows}, f32))
      continue;
    auto reshape = [&](Value value, ArrayRef<int64_t> dims) {
      OperationState state(op.getLoc(), "ct_src.reshape");
      state.addOperands(value);
      state.addTypes(RankedTensorType::get(dims, f32));
      return b.create(state)->getResult(0);
    };
    for (int64_t n = width / 2; n; n /= 2) {
      Value pairs = reshape(tile, {rows * n, 2});
      auto column = [&](int64_t side) {
        OperationState state(op.getLoc(), "ct_src.tile_half");
        state.addOperands(pairs);
        state.addTypes(RankedTensorType::get({rows * n, 1}, f32));
        state.addAttribute("side", b.getI64IntegerAttr(side));
        state.addAttribute("width", b.getI64IntegerAttr(1));
        return b.create(state)->getResult(0);
      };
      Value lhs = column(0), rhs = column(1);
      tile = b.create<arith::AddFOp>(op.getLoc(), lhs, rhs);
    }
    op.getResult(0).replaceAllUsesWith(reshape(tile, {rows}));
    op.erase();
  }
}

// A wide panel used first transposed and later directly can require two
// layouts and a wide accumulator to coexist. Compute the transposed local
// products instead. This leaves each contracted axis, accumulator type
// and position of every rounding operation unchanged. Apply the same
// orientation to sibling score contributions to keep a common layout.
static void orientSharedProducts(func::FuncOp fn,
                                 const intentdsl::block::OwnerMachine &machine,
                                 bool rotate, bool wideWorkers) {
  if (fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      fn->getAttrOfType<StringAttr>("kir.fp_contract") == "off")
    return;
  fn.walk([&](scf::ForOp loop) {
    DenseSet<Value> panels;
    SmallVector<Operation *> products;
    int64_t sharedRows = 0, members = 0;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (op.getName().getStringRef() != "ct_src.tile_dot")
        continue;
      auto type = dyn_cast<RankedTensorType>(op.getResult(0).getType());
      auto x = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
      auto y = dyn_cast<RankedTensorType>(op.getOperand(1).getType());
      if (!type || !x || !y || type.getRank() != 2 || x.getRank() != 2 || y.getRank() != 2 ||
          !(x.getElementType().isF16() || x.getElementType().isBF16()) ||
          x.getElementType() != y.getElementType() || !type.getElementType().isF32() ||
          (op.getNumOperands() == 3 && op.getOperand(2).getType() != type) ||
          op.hasAttr("block.exact_acc") || op.hasAttr("ct_src.exact_acc"))
        return;
      auto m = type.getDimSize(0), n = type.getDimSize(1);
      if (m < 16 || n < 16 || m > machine.warpSize || m % 16 || n % 16)
        return;
      bool rhsT = op.getAttrOfType<BoolAttr>("transpose_rhs").getValue();
      if (rhsT && y.getDimSize(1) > machine.residentElements)
        panels.insert(op.getOperand(1));
      if (!rhsT && panels.contains(op.getOperand(1))) {
        sharedRows = m;
        members = y.getDimSize(0);
      }
      products.push_back(&op);
    }
    if (!sharedRows)
      return;
    if (wideWorkers && members > machine.warpSize && fn.front().front().hasAttr("block.joint_moment"))
      fn.front().front().setAttr("ct_src.shared_product_layout", UnitAttr::get(fn.getContext()));
    if (fn.front().front().hasAttr("block.joint_moment") &&
        fn->getAttrOfType<StringAttr>("kir.normalization") == "online-eligible")
      fixLocalSumOrder(loop, sharedRows, members);
    if (!rotate)
      return;
    for (auto *op : products) {
      auto result = op->getResult(0);
      auto type = cast<RankedTensorType>(result.getType());
      if (type.getDimSize(0) != sharedRows)
        continue;
      OpBuilder b(op);
      auto flipped = [](RankedTensorType matrix) {
        return RankedTensorType::get({matrix.getDimSize(1), matrix.getDimSize(0)},
                                     matrix.getElementType());
      };
      auto transpose = [&](Value matrix) {
        OperationState tr(op->getLoc(), "ct_src.transpose");
        tr.addOperands(matrix);
        tr.addTypes(flipped(cast<RankedTensorType>(matrix.getType())));
        return b.create(tr)->getResult(0);
      };
      auto lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (!op->getAttrOfType<BoolAttr>("transpose_rhs").getValue())
        rhs = transpose(rhs);
      op->setOperand(0, rhs);
      op->setOperand(1, lhs);
      op->setAttr("transpose_rhs", b.getBoolAttr(true));
      if (op->getNumOperands() == 3)
        op->setOperand(2, transpose(op->getOperand(2)));
      result.setType(flipped(type));
      b.setInsertionPointAfter(op);
      Value original = transpose(result);
      result.replaceAllUsesExcept(original, original.getDefiningOp());
    }
  });
}

// Irregular projected panels do not require an array descriptor per
// logical axis. If all accesses to a dense view are indexed transfers,
// bind the same storage as a vector and calculate a single offset. A
// rectangle using this slot (or an unknown use) precludes the collapse.
static void linearizePanelViews(func::FuncOp fn, Operation &entry) {
  if (!entry.hasAttr("block.product_tile") ||
      entry.getAttrOfType<StringAttr>("calling_convention") != "owners")
    return;
  NamedAttrList views;
  if (auto existing = fn->getAttrOfType<DictionaryAttr>("block.native_views"))
    views.append(existing.getValue());
  Builder b(fn.getContext());
  bool changed = false;
  for (auto arg : fn.getArguments()) {
    auto slot = arg.getArgNumber();
    auto key = std::to_string(slot);
    if (views.get(key)) continue;
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
    if (!shape || shape.size() < 3 || !stride || shape.size() != stride.size())
      continue;
    int64_t elements = 1;
    for (int axis = int(shape.size()) - 1; axis >= 0; --axis) {
      if (shape[axis] <= 0 || stride[axis] != elements || shape[axis] > INT32_MAX / elements) {
        elements = 0;
        break;
      }
      elements *= shape[axis];
    }
    if (!elements) continue;
    SmallVector<Operation *> addresses;
    if (!llvm::all_of(arg.getUsers(), [&](Operation *op) {
          if (op == &entry) return true;
          auto name = op->getName().getStringRef();
          if (name == "ct_src.tile_read" || name == "ct_src.tile_write")
            return op->getOperand(0) == arg;
          if (name != "ct_src.tile_address" || op->getAttr("strides") != stride)
            return false;
          addresses.push_back(op);
          return true;
        }) || addresses.empty())
      continue;
    for (Operation *op : addresses)
      op->setAttr("ct_src.linear_offset", b.getUnitAttr());
    views.set(key, b.getDenseI64ArrayAttr({elements}));
    changed = true;
  }
  if (!changed) return;
  auto dict = views.getDictionary(fn.getContext());
  fn->setAttr("block.native_views", dict);
  llvm::json::Object metadata;
  for (auto view : dict) {
    llvm::json::Array dims;
    for (auto extent : cast<DenseI64ArrayAttr>(view.getValue()).asArrayRef())
      dims.push_back(extent);
    metadata[view.getName().strref()] = std::move(dims);
  }
  fn->setAttr("ct_src.native_views", b.getStringAttr(
      llvm::formatv("{0}", llvm::json::Value(std::move(metadata))).str()));
}

struct Signature : PassWrapper<Signature, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Signature)
  TargetProfile profile;
  explicit Signature(const TargetProfile &p) : profile(p) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::cutile::TileSource, arith::ArithDialect,
                    scf::SCFDialect, math::MathDialect>();
  }

  void runOnOperation() final {
    auto fn = cast<func::FuncOp>(getOperation().getBody()->back());
    Builder b(&getContext());
    auto *cap = profile.services.get<intentdsl::cutile::ArrayIndices>();
    auto *toolchain = profile.services.get<intentdsl::cutile::TileIRToolchain>();
    if (auto views = fn->getAttrOfType<DictionaryAttr>("block.native_views")) {
      llvm::json::Object metadata;
      for (auto view : views) {
        llvm::json::Array shape;
        for (auto extent : cast<DenseI64ArrayAttr>(view.getValue()).asArrayRef())
          shape.push_back(extent);
        metadata[view.getName().strref()] = std::move(shape);
      }
      fn->setAttr("ct_src.native_views", b.getStringAttr(
          llvm::formatv("{0}", llvm::json::Value(std::move(metadata))).str()));
    }
    if (const auto *om = profile.services.get<intentdsl::block::OwnerMachine>();
        om && om->residentRegisters > 0) {
      std::function<std::optional<std::pair<int64_t, int64_t>>(Value, unsigned)>
          smallRange = [&](Value v, unsigned depth)
          -> std::optional<std::pair<int64_t, int64_t>> {
        if (!v || depth > 12)
          return std::nullopt;
        Operation *d = v.getDefiningOp();
        if (!d)
          return std::nullopt;
        if (auto c = dyn_cast<arith::ConstantOp>(d)) {
          if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
              ia && ia.getValue().getSignificantBits() <= 32) {
            int64_t x = ia.getInt();
            return std::pair{x, x};
          }
          if (auto da = dyn_cast<DenseIntElementsAttr>(c.getValue());
              da && da.isSplat() &&
              da.getElementType().getIntOrFloatBitWidth() <= 32) {
            int64_t x = da.getSplatValue<APInt>().getSExtValue();
            return std::pair{x, x};
          }
          return std::nullopt;
        }
        StringRef dn = d->getName().getStringRef();
        if (dn == "ct_src.tile_broadcast" || dn == "ct_src.reshape")
          return smallRange(d->getOperand(0), depth + 1);
        if (auto andOp = dyn_cast<arith::AndIOp>(d)) {
          if (auto r = smallRange(andOp.getRhs(), depth + 1);
              r && r->first >= 0 && r->first == r->second && r->second <= 4096)
            return std::pair{int64_t(0), r->second};
        }
        if (auto subOp = dyn_cast<arith::SubIOp>(d)) {
          auto l = smallRange(subOp.getLhs(), depth + 1),
               r = smallRange(subOp.getRhs(), depth + 1);
          if (l && r)
            return std::pair{l->first - r->second, l->second - r->first};
        }
        if (auto addOp = dyn_cast<arith::AddIOp>(d)) {
          auto l = smallRange(addOp.getLhs(), depth + 1),
               r = smallRange(addOp.getRhs(), depth + 1);
          if (l && r)
            return std::pair{l->first + r->first, l->second + r->second};
        }
        return std::nullopt;
      };
      SmallVector<arith::TruncFOp> truncs;
      fn.walk([&](arith::TruncFOp tr) { truncs.push_back(tr); });
      for (arith::TruncFOp tr : truncs) {
        auto outTy = dyn_cast<RankedTensorType>(tr.getType());
        if (!outTy ||
            (!outTy.getElementType().isF16() &&
             !outTy.getElementType().isBF16()) ||
            outTy.getNumElements() * 2 <= om->residentRegisters)
          continue;
        auto mul = tr.getIn().getDefiningOp<arith::MulFOp>();
        if (!mul || !mul->hasOneUse())
          continue;
        int64_t maxExact = outTy.getElementType().isF16() ? 2048 : 128;
        arith::SIToFPOp i2f;
        Value other;
        for (int side : {0, 1}) {
          if (auto cand = mul->getOperand(side).getDefiningOp<arith::SIToFPOp>();
              cand && cand->hasOneUse()) {
            if (auto r = smallRange(cand.getIn(), 0);
                r && r->first >= -maxExact && r->second <= maxExact) {
              i2f = cand;
              other = mul->getOperand(1 - side);
              break;
            }
          }
        }
        if (!i2f)
          continue;
        Value halfScale;
        OpBuilder nb(tr);
        if (auto ext = other.getDefiningOp<arith::ExtFOp>();
            ext && ext.getIn().getType() == outTy) {
          halfScale = ext.getIn();
        } else if (Operation *bc = other.getDefiningOp();
                   bc &&
                   bc->getName().getStringRef() == "ct_src.tile_broadcast") {
          if (auto ext = bc->getOperand(0).getDefiningOp<arith::ExtFOp>();
              ext && getElementTypeOrSelf(ext.getIn().getType()) ==
                         outTy.getElementType()) {
            OperationState bs(tr.getLoc(), "ct_src.tile_broadcast");
            bs.addOperands(ext.getIn());
            bs.addAttributes(bc->getAttrs());
            bs.addTypes(outTy);
            halfScale = nb.create(bs)->getResult(0);
          }
        }
        if (!halfScale)
          continue;
        Value wHalf =
            nb.create<arith::SIToFPOp>(tr.getLoc(), outTy, i2f.getIn());
        auto newMul = nb.create<arith::MulFOp>(tr.getLoc(), wHalf, halfScale,
                                               mul.getFastmathAttr());
        tr.replaceAllUsesWith(newMul.getResult());
        tr.erase();
        if (mul->use_empty())
          mul.erase();
        if (Operation *od = other.getDefiningOp();
            od && isMemoryEffectFree(od) && od->use_empty()) {
          Value inner = od->getNumOperands() ? od->getOperand(0) : Value();
          od->erase();
          if (inner)
            if (Operation *id = inner.getDefiningOp();
                id && isMemoryEffectFree(id) && id->use_empty())
              id->erase();
        }
        if (i2f->use_empty())
          i2f.erase();
      }
    }
    // Fold static integer tile bounds before floor division is expanded into
    // its signed quotient/remainder sequence.
    fn.walk([&](Operation *op) {
      if (op->getName().getDialectNamespace() != "arith" ||
          !op->getNumOperands() || op->getNumResults() != 1 ||
          !op->getResult(0).getType().isIntOrIndex() ||
          !llvm::all_of(op->getOperands(), [](Value v) {
            return v.getType().isIntOrIndex() && v.getDefiningOp<arith::ConstantOp>();
          }))
        return;
      Value result = op->getResult(0);
      if (toolchain && toolchain->expandsNestedLiteralBounds &&
          llvm::any_of(result.getUsers(), [&](Operation *user) {
            auto loop = dyn_cast<scf::ForOp>(user);
            return loop && (loop->hasAttr("ct_src.runtime_range") ||
                            loop->hasAttr("block.runtime_range")) &&
                   (result == loop.getLowerBound() || result == loop.getUpperBound()) &&
                   loop.getBody()
                       ->walk([](scf::ForOp) { return WalkResult::interrupt(); })
                       .wasInterrupted();
          }))
        return;
      OpBuilder b(op);
      SmallVector<Value> folded;
      if (succeeded(b.tryFold(op, folded)) && folded.size() == 1 &&
          folded.front() != op->getResult(0)) {
        op->getResult(0).replaceAllUsesWith(folded.front());
        op->erase();
      }
    });
    llvm::SmallPtrSet<Operation *, 2> split;
    if (profile.features.count("checked_prefix"))
      for (auto fn : getOperation().getOps<func::FuncOp>())
        if (intentdsl::block::splitCheckedPrefix(fn))
          split.insert(fn);
    const auto *facts = profile.services.get<intentdsl::CallFacts>();
    auto regular = [](func::FuncOp f) {
      return !f->hasAttr("ct_src.native_views") &&
             llvm::all_of(f.getArguments(), [&](BlockArgument arg) {
        auto view = dyn_cast<MemRefType>(arg.getType());
        if (!view) return true;
        auto slot = arg.getArgNumber();
        auto shape = f.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
        auto strides = f.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
        return !f.getArgAttr(slot, "kir.indexing") && shape && strides &&
               shape.size() == view.getRank() && shape.size() == strides.size() &&
               llvm::all_of(shape.asArrayRef(), [](int64_t n) { return n > 0; }) &&
               llvm::all_of(strides.asArrayRef(), [](int64_t pitch) { return pitch > 0; });
      });
    };
    auto fixedSegment = [&](func::FuncOp fn) {
      auto &entry = fn.front().front();
      if (entry.hasAttr("block.group_rows"))
        return bool(profile.features.count("fixed-indexed-views"));
      if (entry.hasAttr("block.window_group") || entry.hasAttr("block.window_panel") ||
          entry.hasAttr("block.ordered_map"))
        return profile.features.count("contiguous-owner-rows") && regular(fn);
      // The checked reduction and its bounds workspace share one launch
      // layout. Expose that layout without changing the data-dependent
      // guard or allowing conditional TMA loads in either arm.
      if (entry.hasAttr("block.value_bounds"))
        return regular(fn) && (profile.features.count("auto-segment-views") ||
                               profile.features.count("fixed-segment-views"));
      // A rectangular segment is specialized to actual shapes and
      // strides at launch. Do not apply this to remapped or packed views.
      auto products = entry.getAttrOfType<IntegerAttr>("block.segment_products");
      bool multiple = products && products.getInt() > 2 && entry.hasAttr("block.prefix_bound") &&
                      profile.features.count("auto-segment-views");
      if (!facts || (!multiple && !profile.features.count("fixed-segment-views")) ||
          !entry.hasAttr("block.segment_transfers") || fn->hasAttr("ct_src.native_views"))
        return false;
      return llvm::all_of(fn.getArguments(), [&](BlockArgument arg) {
        auto view = dyn_cast<MemRefType>(arg.getType());
        if (!view)
          return true;
        auto slot = arg.getArgNumber();
        auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
        return !fn.getArgAttr(slot, "kir.indexing") && shape &&
               shape.size() == view.getRank() &&
               llvm::all_of(shape.asArrayRef(), [](int64_t n) { return n > 0; }) &&
               alignedProjectedView(arg, fn, *facts, true);
      });
    };
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      groupUnitCounts(fn);
      // Use the exact owner dispatch while its unsigned interval guards
      // are still visible. Rectangles keep the original view rank.
      if (profile.features.count("contiguous-owner-rows") &&
          fn.front().front().hasAttr("block.parallel_map_sizes"))
        specializeContiguousRows(fn, 0);
      bool fixed = fixedSegment(fn);
      if (fixed)
        fn->setAttr("ct_src.fixed_projection", UnitAttr::get(fn.getContext()));
      // A proven constant divisor does not require a fixed view.
      reduceConstantIndexDivisions(fn);
    }
    intentdsl::kir::legalizeArithmetic(getOperation(),intentdsl::kir::MathTarget::CuTile);
    auto finalizeFunc = [&](func::FuncOp f) {
      hoistTileReciprocals(f);
      if (profile.features.count("indexed-range-i32"))
        specializeIndexedRange(f);
      if (profile.features.count("contiguous-owner-rows")) {
        auto *owner = profile.services.get<intentdsl::block::OwnerMachine>();
        if (!f.front().front().hasAttr("block.parallel_map_sizes"))
          specializeContiguousRows(f, owner ? owner->residentRegisters : 0);
        if (owner && profile.features.count("native-binary64-math") &&
            profile.features.count("wide-broadcast-division")) {
          bool staged = false;
          if (cap && cap->permitTma && facts && f.front().front().hasAttr("block.resident_row"))
            for (auto &op : f.front().front().getRegion(0).front())
              if (op.getName().getStringRef() == "ct_src.rect_read" &&
                  stageResidentInput(&op, *owner) &&
                  alignedProjectedView(op.getOperand(0), f, *facts, true))
                staged = true;
          widenFinalDivisions(f, owner->residentRegisters, staged);
        }
      }
      if (cap && cap->permitTma)
        f->setAttr("ct_src.tma", b.getUnitAttr());
      if (facts && profile.features.count("checked-ranges"))
        predicateCheckedRanges(f, facts->arguments.size());
      predicateWideRows(f, profile);
      auto guardedReads = guardedProductReads(f, profile);
      auto *rowLimits = profile.services.get<intentdsl::RowCapacity>();
      auto summaryPacket = [&](Operation *op, scf::ForOp loop) {
        if (!loop || !loop.getNumResults() || !rowLimits || !rowLimits->summaryPacketBytes ||
            !op->hasAttr("block.complete_rectangle") || op->getParentOp() != loop)
          return false;
        auto tile = cast<RankedTensorType>(op->getResult(0).getType());
        if (!tile.hasStaticShape() || tile.getElementTypeBitWidth() != 16 ||
            tile.getNumElements() * 2 != rowLimits->summaryPacketBytes ||
            tile.getShape().back() != tile.getNumElements())
          return false;
        // The horizontal operation may be in the loop or consume its
        // results. Use the same input transfer in both schedules.
        return llvm::any_of(loop.getBody()->without_terminator(), [](Operation &inst) {
                 return inst.getName().getStringRef() == "ct_src.summary_reduce";
               }) || llvm::any_of(loop->getUsers(), [](Operation *user) {
                 return user->getName().getStringRef() == "ct_src.summary_collect";
               });
      };
      f.walk([&](Operation *op) {
        auto code = op->getName().getStringRef();
        if (code == "ct_src.rect_write" && facts && cap &&
            (completeStateTile(op, f, *facts, cap->permitTma) ||
             stagedRowStore(op, f, *facts, profile, cap->permitTma)))
          op->setAttr("ct_src.bulk_store", b.getUnitAttr());
        if (code == "ct_src.rect_read" && facts && cap) {
          auto loop = op->getParentOfType<scf::ForOp>();
          auto *scope = loop ? loop->getParentOp() : op->getParentOp();
          bool guarded = guardedReads.contains(op);
          auto transfers = scope->getAttrOfType<BoolAttr>("block.segment_transfers");
          auto pipeline = scope->getAttrOfType<BoolAttr>("block.segment_pipeline");
          bool chain = f.front().front().hasAttr("block.panel_chain") &&
                       cast<RankedTensorType>(op->getResult(0).getType()).getNumElements() >= 1024;
          if (loop && pipeline)
            op->setAttr("latency", b.getI32IntegerAttr(pipeline.getValue() ? 4 : 1));
          bool aligned = alignedProjectedView(op->getOperand(0), f, *facts, cap->permitTma);
          // A full epilogue vector is shared by every row and read only
          // once per CTA. Reserve staging space for the primary stream.
          bool companion = !loop && scope->hasAttr("ct_src.contiguous_rows") &&
                           !scope->hasAttr("block.resident_row") &&
                           op->hasAttr("block.complete_rectangle") &&
                           cast<RankedTensorType>(op->getResult(0).getType()).getRank() == 1;
          // A single complete packet has neither a following iteration
          // nor a second transfer to overlap. Bulk staging would force the
          // first reduction to wait on a shared-memory barrier.
          bool singlePacket = loop && !pipeline && !chain &&
                              scope->hasAttr("block.token_span") &&
                              op->hasAttr("block.complete_rectangle") &&
                              getConstantIntValue(loop.getLowerBound()) == 0 &&
                              getConstantIntValue(loop.getStep()).value_or(0) > 0 &&
                              getConstantIntValue(loop.getUpperBound()) ==
                                  getConstantIntValue(loop.getStep());
          bool immediate = !loop && scope->hasAttr("block.token_span") &&
                           op->hasAttr("block.complete_rectangle") &&
                           !scope->hasAttr("block.resident_row");
          if (guarded || !aligned || companion || singlePacket || immediate)
            op->setAttr("allow_tma", b.getBoolAttr(false));
          else if (completeStateTile(op, f, *facts, cap->permitTma)) {
            // The first reduction waits for this read, with no preceding
            // matrix work to hide a bulk transfer. Publication has no such
            // dependency and keeps its independent store policy.
            auto tile = cast<RankedTensorType>(op->getResult(0).getType());
            int64_t direct = rowLimits ? rowLimits->directStateWords : 0;
            op->setAttr("allow_tma", b.getBoolAttr(tile.getNumElements() > direct));
          } else if (summaryPacket(op, loop))
            op->setAttr("allow_tma", b.getBoolAttr(true));
          else if (!loop && scope->hasAttr("block.resident_row")) {
            // There is no next iteration to pipeline. Permit bulk input
            // staging only when a single large read would itself occupy
            // at least half the resident register budget. The output stays
            // direct unless both streams fit together.
            auto *owner = profile.services.get<intentdsl::block::OwnerMachine>();
            bool stage = owner && stageResidentInput(op, *owner);
            op->setAttr("allow_tma", b.getBoolAttr(stage));
          } else if ((chain || scope->hasAttr("block.token_span") || scope->hasAttr("block.panel_carry")) &&
                     (!transfers || transfers.getValue())) {
            op->setAttr("allow_tma", b.getBoolAttr(true));
            if (loop && !pipeline)
              op->setAttr("latency", b.getI32IntegerAttr(4));
          }
        }
        if (code == "ct_src.tile_read") {
          if (guardedRowAddress(f, op, profile))
            op->setAttr("ct_src.in_bounds", b.getUnitAttr());
          auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
          auto *addr = op->getOperand(1).getDefiningOp();
          if (loop && addr &&
              addr->getName().getStringRef() == "ct_src.tile_address") {
            auto span = loop->getParentOp()->getAttrOfType<IntegerAttr>(
                "block.token_span");
            auto strides = addr->getAttrOfType<DenseI64ArrayAttr>("strides");
            // A regular streaming gather can overlap with the arithmetic on
            // other panels. A dependent stream is considered separately.
            if (span && strides && !strides.empty() &&
                strides.asArrayRef().back() == 1 &&
                rowSegmentStart(addr->getOperands().back(), span.getInt()) ==
                    loop.getInductionVar())
              op->setAttr("ct_src.latency", b.getI32IntegerAttr(4));
          }
        }
        if (code == "ct_src.tile_write" && completeStripWrite(f, op, profile))
          op->setAttr("ct_src.in_bounds", b.getUnitAttr());
        if (code == "ct_src.div" || isa<arith::DivFOp>(op)) {
          bool approx = !f->hasAttr("kir.strict_numerics") &&
                        getElementTypeOrSelf(op->getResult(0).getType()).isF32() &&
                        intentdsl::compiler::hasFastMath(op, arith::FastMathFlags::arcp);
          op->setAttr("ct_src.division", b.getStringAttr(approx ? "approx" : "rn"));
        }
        if (llvm::is_contained(ArrayRef<StringRef>{"ct_src.add", "ct_src.sub", "ct_src.mul",
                                                    "arith.addf", "arith.subf", "arith.mulf"}, code) &&
            isa<FloatType>(getElementTypeOrSelf(op->getResult(0).getType())) &&
            !intentdsl::compiler::hasFastMath(op, arith::FastMathFlags::contract))
          op->setAttr("ct_src.round_nearest", b.getUnitAttr());
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
          StringAttr kind;
          ArrayAttr bounds;
          computeCutileLoopAttrs(loop, kind, bounds);
          loop->setAttr("ct_src.loop_kind", kind);
          if (bounds)
            loop->setAttr("ct_src.range_bounds", bounds);
          else
            loop->removeAttr("ct_src.range_bounds");
        }
        bindCutileFtz(op);
      });
      preserveProductRounding(f);
      // CUDA core warps share the register file with the asynchronous
      // producer. A normalization update can need both the old and new
      // accumulator and the score and its transformed tile at once. Size
      // workers from these shapes on both sides of a fusion comparison.
      auto &entry = f.front().front();
      // A single ordered owner launches exactly one CTA along the
      // owner axis. Fold its id after transfer planning so a repeated
      // panel update does not carry an opaque predicate on every cell.
      auto convention = entry.getAttrOfType<StringAttr>("calling_convention");
      auto count = entry.getAttrOfType<IntegerAttr>("block.owners");
      if (convention && convention.getValue() == "owners" && count && count.getInt() == 1 &&
          !entry.hasAttr("block.product_extents") && !entry.hasAttr("block.pair_axis") &&
          !entry.hasAttr("block.columns_first") && !entry.hasAttr("block.fold_split")) {
        IRRewriter rw(f.getContext());
        entry.walk([&](Operation *op) {
          if (op->getName().getStringRef() == "ct_src.tile_pid" &&
              op->getAttrOfType<IntegerAttr>("axis").getInt() == 0) {
            rw.setInsertionPoint(op);
            rw.replaceOpWithNewOp<arith::ConstantIntOp>(op, 0, 64);
          }
        });
      }
      // The physical axes of a verified complete strip
      // are part of the bound plan. Specialize both sizes and strides at
      // launch so address arithmetic uses the same constants as the plan.
      if (entry.hasAttr("block.resident_row") && entry.hasAttr("ct_src.contiguous_rows")) {
        // Only after projection are the load and publication addresses
        // expressed in the same rectangular coordinates.
        IRRewriter rewriter(f.getContext());
        DominanceInfo dominance(&entry);
        eliminateCommonSubExpressions(rewriter, dominance, &entry);
      }
      if (entry.hasAttr("block.complete_strip"))
        f->setAttr("ct_src.fixed_projection", b.getUnitAttr());
      if ((entry.hasAttr("block.complete_strip") || entry.hasAttr("ct_src.contiguous_rows")) &&
          profile.features.count("wide-group-workers"))
        entry.walk([&](Operation *op) {
          if (op->getName().getStringRef() == "ct_src.rect_read" &&
              (op->hasAttr("block.complete_rectangle") || entry.hasAttr("ct_src.contiguous_rows")) &&
              cast<RankedTensorType>(op->getResult(0).getType()).getNumElements() >= 1024)
            entry.setAttr("ct_src.wide_workers", b.getUnitAttr());
          if (op->getName().getStringRef() == "ct_src.rect_write" &&
              entry.hasAttr("block.map_strip") && entry.hasAttr("ct_src.contiguous_rows") &&
              cast<RankedTensorType>(op->getOperand(1).getType()).getNumElements() >= 1024)
            entry.setAttr("ct_src.wide_workers", b.getUnitAttr());
        });
      auto *owners = profile.services.get<intentdsl::block::OwnerMachine>();
      if (owners && owners->warpSize == 32 && profile.features.count("auto-packed-workers") &&
          entry.hasAttr("block.resident_row") && entry.hasAttr("ct_src.contiguous_rows")) {
        // After commoning the row reads, price a widened input and a
        // live map value per element. Extra streams may outlive a fold.
        int loads = 0;
        int64_t members = 0;
        entry.walk([&](Operation *op) {
          if (op->getName().getStringRef() != "ct_src.rect_read")
            return;
          ++loads;
          auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
          if (type && type.hasStaticShape() && type.getElementTypeBitWidth() <= 32)
            members = type.getNumElements();
        });
        if (loads == 1 && members > 0 && members <= owners->residentRegisters / 4) {
          int64_t ctas = members <= owners->residentRegisters / 8 ? 4 : 2;
          entry.setAttr("ct_src.row_residency", b.getI64IntegerAttr(ctas));
        }
      }
      // A long contiguous member axis can require several vector loads
      // per lane with four warps. Also offer the wider issue group when
      // eight warps can distribute that work. Keep the manual switch.
      if (owners && owners->warpSize > 0 && entry.hasAttr("block.map_strip") &&
          entry.hasAttr("ct_src.contiguous_rows") && profile.features.count("auto-packed-workers"))
        entry.walk([&](Operation *op) {
          // For a row selected by a key, only the key load is a rectangle.
          // Its small footprint does not describe the contiguous publication.
          // Count 128-bit transfers of the complete output plane as well.
          if (op->getName().getStringRef() == "ct_src.rect_write") {
            auto type = cast<RankedTensorType>(op->getOperand(1).getType());
            auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
            auto width = entry.getAttrOfType<IntegerAttr>("block.map_strip");
            if (rows && width && type.hasStaticShape() && type.getRank() >= 2 &&
                type.getShape().back() == width.getInt() &&
                type.getNumElements() == rows.getInt() * width.getInt() &&
                type.getNumElements() * type.getElementTypeBitWidth() > 4 * owners->warpSize * 128)
              entry.setAttr("ct_src.wide_workers", b.getUnitAttr());
            return;
          }
          if (op->getName().getStringRef() != "ct_src.rect_read" ||
              !op->hasAttr("block.complete_rectangle"))
            return;
          auto type = cast<RankedTensorType>(op->getResult(0).getType());
          if (!type.hasStaticShape() || !type.getRank())
            return;
          // An outer product loads one shared column strip but issues
          // one independent result strip per owner. Estimate the number
          // of 128-bit transfers in the full rectangle.
          auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
          auto width = entry.getAttrOfType<IntegerAttr>("block.map_strip");
          int64_t span = type.getShape().back();
          if (rows && width && entry.hasAttr("block.columns_first") &&
              width.getInt() == span && rows.getInt() > 1 && rows.getInt() <= 64)
            span *= rows.getInt();
          if (span * type.getElementTypeBitWidth() > 4 * owners->warpSize * 128)
            entry.setAttr("ct_src.wide_workers", b.getUnitAttr());
        });
      // Panel loops revisit each captured view many times. Bind their
      // original extent and pitch at launch, so a complete tile needs no
      // dynamic shape tests. Keep packed and remapped arrays on their own
      // addressing contract.
      bool panels = entry.hasAttr("block.ordered_panels") || entry.hasAttr("block.atomic_panels") ||
                    entry.hasAttr("block.panel_carry") || entry.hasAttr("block.panel_solve") ||
                    entry.hasAttr("block.reduction_panel") || entry.hasAttr("block.panel_chain") ||
                    entry.walk([](Operation *op) {
                      return op->getName().getStringRef() == "ct_src.panel_extract"
                                 ? WalkResult::interrupt()
                                 : WalkResult::advance();
                    }).wasInterrupted();
      if (!panels && !entry.hasAttr("block.pair_axis") && !entry.hasAttr("block.token_span") &&
          (entry.hasAttr("block.output_tile") || entry.hasAttr("block.owner_tile"))) {
        // Grouped contractions read a fixed batch/window and member as
        // well as the two panel axes. Keep their non-trivial pitches
        // visible to the native load even for transposed input views.
        panels = entry.walk([](scf::ForOp loop) {
          bool grouped = false, matrix = false;
          for (auto &op : loop.getBody()->without_terminator()) {
            auto name = op.getName().getStringRef();
            matrix |= name == "ct_src.tile_dot";
            grouped |= name == "ct_src.rect_read" &&
                       cast<RankedTensorType>(op.getResult(0).getType()).getRank() >= 4;
          }
          return matrix && grouped ? WalkResult::interrupt() : WalkResult::advance();
        }).wasInterrupted();
      }
      if ((panels || hasGuardedRows(entry)) && regular(f))
        f->setAttr("ct_src.fixed_projection", b.getUnitAttr());
      if (owners && owners->residentRegisters > 0 &&
          entry.hasAttr("block.ordered_panels")) {
        // An ordered update carries the narrow destination across an
        // inner dot. Its final scaling and value conversion overlap the
        // live accumulator. Use packed input words and actual result sizes,
        // rather than the depth alone, to bound launch residency.
        entry.walk([&](Operation *op) {
          if (op->getName().getStringRef() != "ct_src.tile_dot")
            return;
          auto words = [](Value v) {
            auto type = cast<RankedTensorType>(v.getType());
            return llvm::divideCeil(type.getNumElements() * type.getElementTypeBitWidth(), 32);
          };
          auto live = words(op->getOperand(0)) + words(op->getOperand(1)) +
                      3 * words(op->getResult(0));
          if (2 * live >= uint64_t(owners->residentRegisters))
            entry.setAttr("ct_src.live_update", b.getUnitAttr());
        });
      }
      if (owners && owners->residentRegisters > 0 &&
          entry.hasAttr("block.pair_axis") && entry.hasAttr("block.token_span")) {
        auto words = [](Type type) -> int64_t {
          auto t = dyn_cast<RankedTensorType>(type);
          return t && t.hasStaticShape() && t.getRank() == 2 && t.getElementType().isF32()
                     ? t.getNumElements() : 0;
        };
        entry.walk([&](scf::ForOp loop) {
          int64_t state = 0, scores = 0;
          int64_t vectors = 0;
          // A rotated score replaces the current score after its final
          // use. It is yielded to the next iteration, not carried through
          // the next contraction as an independent accumulator. Charge the
          // score below once, keeping the same row reduction geometry.
          for (Value next : loop.getYieldedValues()) {
            auto *producer = next.getDefiningOp();
            if (entry.hasAttr("block.segment_score_lookahead") && producer &&
                producer->getName().getStringRef() == "ct_src.tile_dot" &&
                producer->getAttrOfType<BoolAttr>("transpose_rhs") == b.getBoolAttr(true))
              continue;
            state += words(next.getType());
            auto t = dyn_cast<RankedTensorType>(next.getType());
            if (t && t.hasStaticShape() && t.getRank() == 1 && t.getElementType().isF32())
              vectors += t.getNumElements();
          }
          int64_t weights = 0;
          for (auto &op : loop.getBody()->without_terminator()) {
            if (op.getName().getStringRef() != "ct_src.tile_dot")
              continue;
            if (op.getAttrOfType<BoolAttr>("transpose_rhs") == b.getBoolAttr(true)) {
              scores = std::max(scores, words(op.getResult(0).getType()));
            } else {
              auto t = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
              if (t && t.hasStaticShape() && t.getRank() == 2 && t.getElementTypeBitWidth() == 16)
                weights += (t.getNumElements() + 1) / 2;
            }
          }
          if (!state || !scores || 2 * (state + scores) < owners->residentRegisters)
            return;
          entry.setAttr("ct_src.wide_workers", b.getUnitAttr());
          // A single native row group can reduce several row fields without
          // exchanging partials between groups. Keep the wider alternative
          // too. Budget the state before and after update, the score, the
          // narrow weight panel and two copies of all FP32 row fields.
          auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
          auto span = entry.getAttrOfType<IntegerAttr>("block.token_span");
          if (weights && rows && span && rows.getInt() == owners->operandGroupRows &&
              span.getInt() > rows.getInt() &&
              vectors > 2 * rows.getInt() && entry.hasAttr("block.prefix_split") &&
              !entry.hasAttr("block.value_bounds") &&
              2 * (state + vectors) + scores + weights <= owners->residentRegisters)
            entry.setAttr("ct_src.single_group_candidate", b.getUnitAttr());
        });
      }
      if (profile.features.count("ordered_product_loads") &&
          (!profile.features.count("order-split-only") || split.contains(f)))
        orderProductLoads(f);
      if (owners && profile.features.count("parallel-panel-reads")) {
        issuePrefixReads(f, owners->panelBytes);
        scheduleIndirectPanels(f, owners->residentRegisters);
      }
      if (owners)
        orientSharedProducts(f, *owners, profile.features.count("transpose-shared-products"),
                             profile.features.count("wide-shared-workers"));
      if (offerWidePanel(entry, owners))
        entry.setAttr("ct_src.offer_wide_panel", b.getUnitAttr());
      if (auto warps = carryWorkers(entry, profile))
        entry.setAttr("ct_src.carry_workers", b.getI64IntegerAttr(warps));
      else if (offerWideCarry(entry, profile))
        entry.setAttr("ct_src.offer_carry_workers", b.getUnitAttr());
      auto entryAttr = f->getAttrOfType<StringAttr>("block.entry");
      f->setAttr("ct_src.entry",
                 entryAttr ? entryAttr : b.getStringAttr("kernel"));
      // The callable ABI follows the target. Arithmetic starts at full width.
      f->setAttr("ct_src.index_bits", b.getI32IntegerAttr(intentdsl::cutile::indexBits(f, profile)));
      f->setAttr("ct_src.extra_params", computeCutileExtraParams(f));
      foldMaskedFills(f, profile);
      linearizePanelViews(f, entry);
      if (owners && profile.features.count("joint-row-sums"))
        groupRowSums(f, *owners);
      if (auto arities = sumArities(f))
        f->setAttr("ct_src.sum_arities", arities);
      intentdsl::block::stampCarryIds(f, "ct_src");
      f.walk([&](Operation *op) {
        if (op->getName().getDialectNamespace() != "ct_src")
          return;
        auto n = op->getName().stripDialect();
        auto id = llvm::StringSwitch<StringRef>(n)
                      .Case("summary_collect", "moments-collection")
                      .Case("erf", "math-erf")
                      .Case("erfc", "math-erfc")
                      .Case("lgamma", "math-lgamma")
                      .Case("i0", "math-i0")
                      .Case("row_sums", "joint-row-sums")
                      .Case("stable_row_pick", "stable-row-pick")
                      .Case("summary_reduce", "moments-reduction")
                      .Case("scan_sum", "inclusive-scan")
                      .Default("");
        if (!id.empty())
          op->setAttr("intent.implementation",
                      b.getStringAttr(("exits/cutile::" + id).str()));
      });
    };
    for (auto f : getOperation().getOps<func::FuncOp>())
      finalizeFunc(f);
    std::set<std::string> seenResources;
    SmallVector<std::string> runtimeImpls;
    getOperation().walk([&](Operation *op) {
      if (auto attr = op->getAttrOfType<StringAttr>("intent.implementation")) {
        auto key = attr.getValue().str();
        auto it = profile.implementations.find(key);
        if (it != profile.implementations.end() &&
            it->second.source == ImplementationSource::Runtime &&
            seenResources.insert(it->second.resource).second)
          runtimeImpls.push_back(key);
      }
    });
    auto firstFn = *getOperation().getOps<func::FuncOp>().begin();
    OpBuilder mb(firstFn);
    for (auto &impl : runtimeImpls) {
      OperationState st(firstFn.getLoc(), "ct_src.runtime_source");
      st.addAttribute("implementation",
                      FlatSymbolRefAttr::get(mb.getContext(), impl));
      mb.create(st);
    }
    SmallVector<char> data;llvm::raw_svector_ostream os(data);
    if(auto err=describeArtifact(getOperation(),os)){fn.emitError()<<llvm::toString(std::move(err));signalPassFailure();return;}
    getOperation()->setAttr("ct_src.package",b.getStringAttr(os.str()));
  }
};
LogicalResult verify(ModuleOp module, const TargetProfile &profile,
                     bool callable) {
  SmallVector<func::FuncOp, 2> fns(module.getOps<func::FuncOp>());
  if (fns.empty())
    return failure();
  for (auto f : fns) {
    if (f.empty() || f.front().empty())
      return failure();
    // CUDA Tile binds Python floats as f32; ScalarAnnotation supports integer
    // widths only. Array descriptors carry their own element dtype.
    if (llvm::any_of(f.getArgumentTypes(), [](Type t) { return t.isF64(); }))
      return f.emitError("cuTile does not support a binary64 scalar launch parameter");
  }
  bool isSplitModule = fns.size() > 1;
  auto matrix = fns.back();
  bool blockTiles = !callable &&
                    matrix.front().front().getName().getStringRef() == "block.tile_program";
  if (isSplitModule &&
      failed(intentdsl::block::verifyCompanionStages(
          fns, matrix, blockTiles ? "block.entry" : "ct_src.entry",
          blockTiles ? "block.tile_program" : "ct_src.tile_program")))
    return failure();
  if (!callable) {
    if (std::distance(module.getBody()->begin(), module.getBody()->end()) !=
        static_cast<ptrdiff_t>(fns.size()))
      return failure();
  } else {
    auto attached=module->getAttrOfType<StringAttr>("ct_src.package");
    if(!attached)return matrix.emitError("missing cuTile callable package");
    if (&module.getBody()->back() != matrix.getOperation())
      return matrix.emitError("expected function after runtime_source declarations");
    std::set<std::string> declaredResources;
    bool seenFunc = false;
    for (auto &top : module.getBody()->without_terminator()) {
      if (isa<func::FuncOp>(top)) {
        seenFunc = true;
        continue;
      }
      if (seenFunc || top.getName().getStringRef() != "ct_src.runtime_source")
        return top.emitError("unexpected module-level operation");
      auto impl = top.getAttrOfType<FlatSymbolRefAttr>("implementation");
      if (!impl)
        return top.emitError("missing runtime_source implementation");
      if (auto err = profile.checkImplementation(impl.getValue()))
        return top.emitError() << llvm::toString(std::move(err));
      auto &c = profile.implementations.at(impl.getValue().str());
      if (c.source != ImplementationSource::Runtime ||
          !declaredResources.insert(c.resource).second)
        return top.emitError("invalid or duplicate runtime_source");
    }
    std::set<std::string> usedResources;
    module.walk([&](Operation *op) {
      if (auto attr = op->getAttrOfType<StringAttr>("intent.implementation")) {
        auto it = profile.implementations.find(attr.getValue().str());
        if (it != profile.implementations.end() &&
            it->second.source == ImplementationSource::Runtime)
          usedResources.insert(it->second.resource);
      }
    });
    if (declaredResources != usedResources)
      return matrix.emitError("runtime_source declarations disagree with bound operations");
  }
  auto arrayCap=profile.services.get<intentdsl::cutile::ArrayIndices>();
  for (auto f : fns) {
    if (callable && f->getAttr("ct_src.index_bits") !=
        Builder(f.getContext()).getI32IntegerAttr(intentdsl::cutile::indexBits(f, profile)))
      return f.emitError("callable index ABI disagrees with target");
    if(!arrayCap || f->hasAttr("ct_src.tma")!=arrayCap->permitTma)return f.emitError("invalid array transfer capability");
    auto guardedReads = guardedProductReads(f, profile);
    auto commonWalk = f.walk([&](Operation *op) {
      if (op->hasAttr("ct_src.bulk_store")) {
        auto *facts = profile.services.get<intentdsl::CallFacts>();
        if (!facts || op->getName().getStringRef() != "ct_src.rect_write" ||
            !op->hasAttrOfType<UnitAttr>("ct_src.bulk_store") ||
            !(completeStateTile(op, f, *facts, arrayCap->permitTma) ||
              stagedRowStore(op, f, *facts, profile, arrayCap->permitTma))) {
          op->emitError("bulk store requires a complete aligned state or a staged resident row");
          return WalkResult::interrupt();
        }
      }
      if (callable && op->getName().getStringRef() == "ct_src.rect_read" &&
          op->getAttrOfType<BoolAttr>("allow_tma").getValue()) {
        auto *facts = profile.services.get<intentdsl::CallFacts>();
        if (!facts || !alignedProjectedView(op->getOperand(0), f, *facts, arrayCap->permitTma)) {
          op->emitError("TMA requires an aligned base, pitch and projection");
          return WalkResult::interrupt();
        }
      }
      if (callable && op->getName().getStringRef() == "ct_src.rect_atomic_add") {
        auto *facts = profile.services.get<intentdsl::CallFacts>();
        if (!facts || !alignedProjectedView(op->getOperand(0), f, *facts, arrayCap->permitTma)) {
          op->emitError("rectangular atomic publication requires an aligned output");
          return WalkResult::interrupt();
        }
      }
      if (callable && guardedReads.contains(op)) {
        auto tma = op->getAttrOfType<BoolAttr>("allow_tma");
        if (!tma || tma.getValue()) {
          op->emitError("conditional matrix transfer cannot use TMA");
          return WalkResult::interrupt();
        }
      }
      if (op->getName().getStringRef() == "ct_src.tile_write" &&
          op->hasAttr("ct_src.in_bounds") &&
          (!callable || !op->hasAttrOfType<UnitAttr>("ct_src.in_bounds") ||
           !completeStripWrite(f, op, profile))) {
        op->emitError("unproved cuTile scatter transfer bounds");
        return WalkResult::interrupt();
      }
      if (op->getName().getStringRef() == "ct_src.tile_read") {
        if (op->hasAttr("ct_src.padding") &&
            (!callable || !validMaskedFill(f, op, op->getAttrOfType<FloatAttr>("ct_src.padding"), profile))) {
          op->emitError("unproved cuTile masked fill");
          return WalkResult::interrupt();
        }
        if (op->hasAttr("ct_src.in_bounds") &&
            (!callable || !op->hasAttrOfType<UnitAttr>("ct_src.in_bounds") ||
             !guardedRowAddress(f, op, profile))) {
          op->emitError("unproved cuTile indexed transfer bounds");
          return WalkResult::interrupt();
        }
        if (auto attr = op->getAttr("ct_src.latency")) {
          auto latency = dyn_cast<IntegerAttr>(attr);
          if (!latency || !latency.getType().isInteger(32) ||
              latency.getInt() < 1 || latency.getInt() > 10)
            return op->emitError("gather latency must be an integer in [1,10]"),
                   WalkResult::interrupt();
        }
      }
      if (op->hasAttr("ct_src.ftz") != (usesCutileFtzAttr(op) && intentdsl::kir::allowsSignedFtz(op))) {
        op->emitError("ct_src.ftz disagrees with operation denormal-fp-math mode");
        return WalkResult::interrupt();
      }
      if (callable) {
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
          StringAttr expectedKind;
          ArrayAttr expectedBounds;
          computeCutileLoopAttrs(loop, expectedKind, expectedBounds);
          if (loop->getAttr("ct_src.loop_kind") != expectedKind ||
              loop->getAttr("ct_src.range_bounds") != expectedBounds) {
            loop.emitError(
                "missing or mismatched cuTile scf.for lowering decision");
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::advance();
    });
    if (commonWalk.wasInterrupted())
      return failure();
    if (callable) {
      if (f.front().front().hasAttr("ct_src.offer_wide_panel") !=
          offerWidePanel(f.front().front(), profile.services.get<intentdsl::block::OwnerMachine>()))
        return f.emitError("wide worker offer disagrees with the panel register budget");
      auto &entry = f.front().front();
      auto workers = carryWorkers(entry, profile);
      auto required = entry.getAttrOfType<IntegerAttr>("ct_src.carry_workers");
      if ((workers && (!required || required.getInt() != workers)) ||
          (!workers && entry.hasAttr("ct_src.carry_workers")))
        return f.emitError("ordered panel carry worker count violates the register budget");
      if (entry.hasAttr("ct_src.offer_carry_workers") !=
          (!workers && offerWideCarry(entry, profile)))
        return f.emitError("carry worker offer disagrees with the grouped register budget");
      if (f->getAttr("ct_src.sum_arities") != sumArities(f) ||
          (f->hasAttr("ct_src.sum_arities") &&
           (!profile.features.count("joint-row-sums") || f->hasAttr("kir.strict_numerics") ||
            !f.front().front().hasAttr("block.joint_moment"))))
        return f.emitError("invalid cuTile reduction group");
      if (f->getAttr("ct_src.extra_params") != computeCutileExtraParams(f))
        return f.emitError("missing or mismatched ct_src.extra_params");
      if (failed(intentdsl::block::verifyCarryIds(f, "ct_src")))
        return failure();
    }
  }
  auto verifyCutileTileProgram = [&](func::FuncOp tf) -> LogicalResult {
    return intentdsl::block::verifyTileProgram(tf, profile, [&](Operation &op) {
      return intentdsl::cutile::indexBits(tf, profile) == 32 &&
             canNarrowCutileAddress(op);
    });
  };
  if (blockTiles) {
    for (auto f : fns)
      if (failed(intentdsl::block::verifyTileProgram(f, profile, {})))
        return failure();
    return success();
  }
  if (isSplitModule) {
    for (auto f : fns) {
      if (failed(verifyArrayGeometry(f, profile)) ||
          failed(verifyCutileTileProgram(f)))
        return failure();
    }
    return success();
  }
  if(matrix.front().front().getName().getStringRef()=="ct_src.tile_program"){
    if(!callable || failed(verifyArrayGeometry(matrix,profile)))return failure();
    return verifyCutileTileProgram(matrix);
  }
  if (intentdsl::kir::orderedOwners(matrix)) {
    const auto *facts = profile.services.get<intentdsl::CallFacts>();
    if (!facts ||
        failed(intentdsl::specializeProjectedLayout(matrix, *facts, "ct_src",
                                                    false)) ||
        failed(intentdsl::block::verifyOwnerMap(matrix, profile, "ct_src",
                                                "realized")))
      return failure();
    auto result = matrix.walk([&](Operation *op) {
      auto cap = profile.services.get<intentdsl::cutile::ArrayIndices>();
      if (op->hasAttr("ct_src.panel_tma") !=
          panelPermitsTma(op, matrix, *facts, cap->permitTma)) {
        op->emitError(
            "rectangular transfer requires a compatible array layout");
        return WalkResult::interrupt();
      }
      if (op->hasAttr("ct_src.page_tma") !=
          (op->hasAttr("block.page_extent") &&
           alignedProjectedView(op->getOperand(0), matrix, *facts, cap->permitTma))) {
        op->emitError("page transfer requires bounded page coordinates and a "
                      "compatible array layout");
        return WalkResult::interrupt();
      }
      if (op->hasAttr("ct_src.owner_tma") !=
          ownerRectPermitsTma(op, matrix, *facts, cap->permitTma)) {
        op->emitError("owner rectangle requires an aligned full group and "
                      "contiguous logical axes");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return success(!result.wasInterrupted());
  }
  return matrix.emitError("expected an owner, tile, or matrix program");
}
} // namespace
void matrixIssues(Pipeline &);
void bind(Pipeline &unit) {
  intentdsl::kir::registerApproximateExp(unit, "cutile@fragments");
  for (auto format : {"bf16", "f16", "fp8"})
    intentdsl::kir::registerDotSemantics(
        unit, "cutile", format, "NVIDIA PTX matrix multiply-accumulate",
        "unspecified",
        "PTX ISA, Warp Level Matrix Multiply-Accumulate Instructions, mma "
        "Precision and rounding: accumulation order and handling of subnormal "
        "inputs unspecified; CUDA Tile mma use_fast_acc is a separate "
        "accumulation option.");
  registerNarrowAddress(unit);
  matrixIssues(unit);
  registerContracts(unit);
  unit.dialects = registerIR;
  for (StringRef phase : {"legal", "fragments", "callable"}) {
    if (phase == "fragments") {
      DialectGate gate;
      registerOwnerFragments(unit, gate);
      unit.boundaries.push_back(
          {"fragments",
            [](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
              auto *om = p.services.get<intentdsl::block::OwnerMachine>();
              intentdsl::block::expandOwnerPrograms(pm, "exits/cutile",
                                                    nativeOwnerViews(om), p);
              return llvm::Error::success();
            },
            intentdsl::block::verifyOwnerFragments, std::move(gate)});
      continue;
    }
    bool callable = phase == "callable";
    unit.boundaries.push_back(
        {callable ? "callable" : "legal",
          [callable](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
            if (callable) {
              auto indices = p.services.get<intentdsl::cutile::ArrayIndices>();
              if (!indices)
                return llvm::createStringError(
                    "cuTile needs bound device options");
              pm.addPass(std::make_unique<Signature>(p));

            } else {
              auto indices = p.services.get<intentdsl::cutile::ArrayIndices>();
              if (!indices)
                return llvm::createStringError("missing array profile");
              intentdsl::block::legalizeBlockMath(
                  pm, intentdsl::kir::MathTarget::CuTile, p);
              pm.addPass(std::make_unique<Lower>(*indices,*p.services.get<intentdsl::CallFacts>()));
            }
            return llvm::Error::success();
          },
          [callable](ModuleOp m, const TargetProfile &p) {
            return verify(m, p, callable);
          }});
  }
  ExitImplementation exit;exit.capabilities=capabilities;exit.terminal=cutilePrinter();
  unit.exit=std::move(exit);
}
} // namespace intentdsl::cutile_pipeline
