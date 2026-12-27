#include "../decisions/OwnerPlanning.h"
#include "GroupedExtrema.h"
#include "IndexedCarries.h"
#include "OwnerPredication.h"
#include "ValueBounds.h"
#include "StripProjection.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/Compiler/OptimizationOverrides.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/ir/PanelBounds.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Dialect.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::block_pipeline {
using namespace mlir;
using FnTransform = LogicalResult (*)(func::FuncOp, const intentdsl::compiler::TargetProfile &);
LogicalResult reuseSlidingWindows(func::FuncOp, const intentdsl::compiler::TargetProfile &);
LogicalResult shareSuffixFolds(func::FuncOp, const intentdsl::compiler::TargetProfile &);

struct TransformFunction : PassWrapper<TransformFunction, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TransformFunction)
  FnTransform transform;
  intentdsl::compiler::TargetProfile profile;
  TransformFunction(FnTransform transform, const intentdsl::compiler::TargetProfile &profile)
      : transform(transform), profile(profile) {}
  void runOnOperation() final {
    if (failed(transform(getOperation(), profile))) signalPassFailure();
  }
};

// Clone one bounded SSA chain in exact induction order. The caller proves
// the trip count, the read-only body and a single accumulator. No combining
// tree, new floating-point flags, or cross-step operand motion is introduced.
static void exposeChain(scf::ForOp dot, int64_t depth, Operation *anchor) {
  OpBuilder constants(anchor), body(dot);
  Value value = dot.getInitArgs().front();
  for (int64_t lane = 0; lane < depth; ++lane) {
    IRMapping map;
    map.map(dot.getInductionVar(),
            constants.create<arith::ConstantIndexOp>(dot.getLoc(), lane));
    map.map(dot.getRegionIterArgs().front(), value);
    for (auto &op : dot.getBody()->without_terminator())
      body.clone(op, map);
    value = map.lookupOrDefault(dot.getYieldedValues().front());
  }
  dot.getResult(0).replaceAllUsesWith(value);
  dot.erase();
}

// A reshape can obscure a whole trailing-axis product during initial
// projection. After coordinate simplification recognize a contiguous
// vector and independent rows. Do not collapse a two-axis matrix panel
// into a sequence of scalar-output products.
static LogicalResult exposeRowProducts(
    func::FuncOp fn, const intentdsl::compiler::TargetProfile &profile) {
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  auto *facts = profile.services.get<intentdsl::CallFacts>();
  if (!machine || !facts || machine->warpSize <= 0 ||
      !intentdsl::kir::orderedOwners(fn) || fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
    return success();
  auto &body = fn.front().front().getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  auto stores = body.getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(loops) || !llvm::hasSingleElement(stores))
    return success();
  auto loop = *loops.begin();
  auto store = *stores.begin();
  auto depth = getConstantIntValue(loop.getUpperBound());
  if (!loop->hasAttr("block.native_product") || loop.getNumResults() != 1 ||
      !loop.getResult(0).getType().isF32() || !depth ||
      *depth < machine->warpSize || *depth > machine->residentRegisters / 4 ||
      !llvm::isPowerOf2_64(*depth) ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()))
    return success();
  auto add = loop.getYieldedValues()[0].getDefiningOp<arith::AddFOp>();
  if (!add || add.getLhs() != loop.getRegionIterArgs()[0] ||
      !arith::bitEnumContainsAll(add.getFastmath(), arith::FastMathFlags::reassoc))
    return success();
  auto mul = add.getRhs().getDefiningOp<arith::MulFOp>();
  if (!mul || !arith::bitEnumContainsAll(mul.getFastmath(), arith::FastMathFlags::reassoc) ||
      !llvm::all_of(loop.getBody()->without_terminator(), [&](Operation &op) {
        return &op == add.getOperation() || &op == mul.getOperation() ||
               isa<memref::LoadOp>(op);
      }))
    return success();
  SmallVector<memref::LoadOp> loads;
  unsigned varying = 0;
  for (auto v : mul->getOperands()) {
    auto load = v.getDefiningOp<memref::LoadOp>();
    if (!load || load->getBlock() != loop.getBody())
      return success();
    auto ix = load.getIndices();
    auto base = dyn_cast<BlockArgument>(load.getMemRef());
    if (!base || base.getOwner() != &fn.front() || ix.empty() ||
        ix.back() != loop.getInductionVar() ||
        fn.getArgAttr(base.getArgNumber(), "kir.indexing") ||
        !intentdsl::block::orderedViewsDisjoint(fn, facts, base, store.getMemRef()))
      return success();
    auto *shape = facts->shapeOf(base);
    if (!shape || shape->size() != ix.size() || shape->back().getAsInteger() != *depth)
      return success();
    bool byOwner = false;
    for (auto id : ix.drop_back()) {
      if (auto arg = dyn_cast<BlockArgument>(id); arg && arg.getOwner() == &body)
        byOwner = true;
      else if (!getConstantIntValue(id))
        return success();
    }
    varying += byOwner;
    loads.push_back(load);
  }
  if (varying != 1)
    return success();
  OpBuilder b(loop);
  auto type = RankedTensorType::get({ShapedType::kDynamic}, b.getF32Type());
  SmallVector<Value> inputs;
  for (auto ld : loads)
    inputs.push_back(b.create<intentdsl::iblock::OrderedSliceRead>(
        ld.getLoc(), type, ld.getMemRef(), ld.getIndices().drop_back(),
        ld.getIndices().size() - 1));
  auto product = b.create<arith::MulFOp>(mul.getLoc(), inputs[0], inputs[1]);
  product.setFastmathAttr(mul.getFastmathAttr());
  auto sum = b.create<intentdsl::iblock::OrderedLaneSum>(loop.getLoc(), b.getF32Type(), product);
  sum->setAttr("fastmath", add.getFastmathAttr());
  loop.getResult(0).replaceAllUsesWith(sum.getResult());
  loop.erase();
  return success();
}

// A short reduction along K fits in the scalar body of an independent
// column strip. Expose its original SSA chain *before* classifying row
// owners. Otherwise a nested loop makes the whole column loop appear
// serial and later unrolling can only expose one column at a time.
static LogicalResult exposeShortProducts(
    func::FuncOp fn, const intentdsl::compiler::TargetProfile &profile) {
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  if (!machine || !intentdsl::kir::orderedOwners(fn) ||
      !profile.features.count("register-segments"))
    return success();
  auto &space = fn.front().front();
  for (auto sweep : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (sweep.getNumResults() || !llvm::hasSingleElement(
            sweep.getBody()->getOps<memref::StoreOp>()))
      continue;
    auto inner = sweep.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(inner))
      continue;
    auto dot = *inner.begin();
    auto depth = getConstantIntValue(dot.getUpperBound());
    if (!dot->hasAttr("block.native_product") || !depth || *depth < 1 ||
        *depth > machine->maxGroupReads || dot.getNumResults() != 1 ||
        !dot.getResult(0).getType().isF32() ||
        getConstantIntValue(dot.getLowerBound()) != 0 ||
        getConstantIntValue(dot.getStep()) != 1)
      continue;
    // Never hoist a read or move the update across a predicate. Only
    // constant lane IDs move out of the column loop. Effects, masks,
    // indexed accesses and arbitrary loop bodies keep the general path.
    Value k = dot.getInductionVar(), j = sweep.getInductionVar();
    unsigned inputs = 0, projected = 0;
    bool eligible = llvm::all_of(dot.getBody()->without_terminator(),
                                 [&](Operation &term) {
      if (auto read = dyn_cast<memref::LoadOp>(term)) {
        auto indices = read.getIndices();
        if (llvm::count(indices, k) != 1 ||
            !llvm::all_of(indices, [&](Value x) {
              return x == k || x == j || sweep.isDefinedOutsideOfLoop(x);
            }))
          return false;
        ++inputs;
        projected += indices.back() == j;
        return true;
      }
      return isa<arith::ExtFOp, arith::MulFOp, arith::AddFOp>(term);
    });
    if (!eligible || inputs != 2 || projected != 1)
      continue;
    exposeChain(dot, *depth, sweep);
  }
  return success();
}

// Publish an interval label by destination. A scalar loop originally
// visits labels in increasing order, so the last matching label wins even
// when windows overlap. Uncovered destinations remain untouched. This is
// valid for arbitrary dynamic endpoints.
static LogicalResult projectIntervalLabels(func::FuncOp fn,
                                           const intentdsl::compiler::TargetProfile &p) {
  auto *machine = p.services.get<intentdsl::block::OwnerMachine>();
  auto *facts = p.services.get<intentdsl::CallFacts>();
  if (!machine || !facts || !p.features.count("register-segments") ||
      !intentdsl::kir::orderedOwners(fn))
    return success();
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (space.getNumOperands() != 1 || !axes || axes.size() != 1 || axes[0] != 0 ||
      body.getNumArguments() != 1 || space.getAttrs().size() != 1 ||
      !llvm::hasSingleElement(body.getOps<scf::IfOp>()))
    return success();
  auto *old = facts->shapeOf(space.getOperand(0));
  auto owner = body.getArgument(0);
  auto leader = *body.getOps<scf::IfOp>().begin();
  auto eq = leader.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!old || old->empty() || old->front().getAsInteger().value_or(0) <= 0 ||
      !eq || eq.getPredicate() != arith::CmpIPredicate::eq || eq.getLhs() != owner ||
      getConstantIntValue(eq.getRhs()) != 0 || !owner.hasOneUse() ||
      !leader.getElseRegion().empty() || leader.getNumResults() ||
      !llvm::hasSingleElement(leader.thenBlock()->getOps<scf::ForOp>()))
    return success();
  for (auto &op : body.without_terminator())
    if (&op != leader && &op != eq && !isa<arith::ConstantOp>(op)) return success();
  auto outer = *leader.thenBlock()->getOps<scf::ForOp>().begin();
  for (auto &op : leader.thenBlock()->without_terminator())
    if (&op != outer && !isa<arith::ConstantOp>(op)) return success();
  auto labels = getConstantIntValue(outer.getUpperBound());
  if (!labels || *labels < 16 || *labels > 4096 || outer.getNumResults() ||
      getConstantIntValue(outer.getLowerBound()) != 0 ||
      getConstantIntValue(outer.getStep()) != 1 || outer->hasAttr("kir.sequential_state") ||
      !llvm::hasSingleElement(outer.getBody()->getOps<scf::ForOp>()))
    return success();
  auto fill = *outer.getBody()->getOps<scf::ForOp>().begin();
  if (fill.getNumResults() || getConstantIntValue(fill.getLowerBound()) != 0 ||
      getConstantIntValue(fill.getStep()) != 1 || fill->hasAttr("kir.sequential_state") ||
      !llvm::hasSingleElement(fill.getBody()->getOps<memref::StoreOp>()))
    return success();
  auto store = *fill.getBody()->getOps<memref::StoreOp>().begin();
  auto dst = dyn_cast<BlockArgument>(store.getMemRef());
  auto label = store.getValue().getDefiningOp<arith::IndexCastOp>();
  if (!dst || dst.getOwner() != &fn.front() || store.getIndices().size() != 1 ||
      !label || label.getIn() != outer.getInductionVar() ||
      !label.getType().isInteger(32) || label->getBlock() != outer.getBody() ||
      fn.getArgAttr(dst.getArgNumber(), "kir.indexing"))
    return success();
  auto at = store.getIndices().front().getDefiningOp<arith::AddIOp>();
  if (!at || at.getLhs() != fill.getInductionVar() || !fill.isDefinedOutsideOfLoop(at.getRhs()))
    return success();
  for (auto &op : fill.getBody()->without_terminator())
    if (&op != store && &op != at) return success();
  auto *shape = facts->shapeOf(dst);
  auto *spec = shape ? facts->arguments[dst.getArgNumber()].getAsObject() : nullptr;
  auto *strides = spec ? spec->getArray("strides") : nullptr;
  if (!shape || shape->size() != 1 || !strides || strides->size() != 1 ||
      strides->front().getAsInteger() != 1 || spec->getInteger("alias_group").value_or(-1) < 0)
    return success();
  int64_t extent = shape->front().getAsInteger().value_or(0);
  if (extent < 1 || extent > machine->residentRegisters / *labels) return success();
  for (Operation &op : outer.getBody()->without_terminator()) {
    if (&op == fill) continue;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto src = dyn_cast<BlockArgument>(load.getMemRef());
      auto *view = src && src.getArgNumber() < facts->arguments.size()
                       ? facts->arguments[src.getArgNumber()].getAsObject() : nullptr;
      if (!view || view->getInteger("alias_group").value_or(-1) < 0 ||
          !intentdsl::block::orderedViewsDisjoint(fn, facts, dst, src)) return success();
    } else if (op.getNumRegions() || !isPure(&op) ||
               (!isa<arith::ConstantOp>(op) && !op.hasTrait<OpTrait::Elementwise>()))
      return success();
  }

  OpBuilder b(leader);
  Location loc = leader.getLoc();
  IRMapping map;
  for (auto &op : leader.thenBlock()->without_terminator())
    if (&op != outer) b.clone(op, map);
  auto empty = b.create<arith::ConstantIntOp>(loc, -1, 32);
  auto select = b.create<scf::ForOp>(loc, map.lookupOrDefault(outer.getLowerBound()),
      map.lookupOrDefault(outer.getUpperBound()), map.lookupOrDefault(outer.getStep()), ValueRange{empty});
  b.setInsertionPointToStart(select.getBody());
  map.map(outer.getInductionVar(), select.getInductionVar());
  for (Operation &op : outer.getBody()->without_terminator())
    if (&op != fill) b.clone(op, map);
  Value rel = b.create<arith::SubIOp>(loc, owner, map.lookupOrDefault(at.getRhs()));
  Value lower = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, rel, select.getLowerBound());
  Value upper = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, rel,
                                       map.lookupOrDefault(fill.getUpperBound()));
  Value valid = b.create<arith::AndIOp>(loc, lower, upper);
  Value candidate = b.create<arith::SelectOp>(loc, valid, map.lookup(store.getValue()), empty);
  Value rank = b.create<arith::MaxSIOp>(loc, select.getRegionIterArgs().front(), candidate);
  b.create<scf::YieldOp>(loc, rank);
  b.setInsertionPointAfter(select);
  Value present = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, select.getResult(0), empty);
  auto publish = b.create<scf::IfOp>(loc, present, false);
  b.setInsertionPointToStart(publish.thenBlock());
  b.create<memref::StoreOp>(loc, select.getResult(0), dst, ValueRange{owner});
  leader.erase();
  eq.erase();
  space.setOperand(0, dst);
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dst.getArgNumber()));
  return success();
}

// V1 arranged a channel window over the two physically dense axes. In
// structured code the same rectangle can be hidden behind several owner
// loops. Expose one of those coordinates to the existing transposed-map
// planner. It still verifies every member access, mask and publication.
static LogicalResult exposePlane(func::FuncOp fn,
                                 const intentdsl::compiler::TargetProfile &profile) {
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  auto *facts = profile.services.get<intentdsl::CallFacts>();
  if (!machine || !facts || !intentdsl::kir::orderedOwners(fn) ||
      !profile.features.count("register-segments"))
    return success();
  Operation &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  auto rank = body.getNumArguments();
  auto stores = body.getOps<memref::StoreOp>();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (rank < 2 || !axes || axes.size() != rank || space.getNumOperands() != rank ||
      !llvm::hasSingleElement(stores) || space.getAttrs().size() != 1)
    return success();
  auto store = *stores.begin();
  auto dst = dyn_cast<BlockArgument>(store.getMemRef());
  if (!dst || dst.getOwner() != &fn.front() ||
      !llvm::equal(store.getIndices(), body.getArguments()) ||
      !kir::independentOwnerStorage(fn, dst, rank, facts))
    return success();
  auto stride = [&](Value arg, unsigned axis) {
    auto view = dyn_cast<BlockArgument>(arg);
    if (!view || view.getOwner() != &fn.front() ||
        view.getArgNumber() >= facts->arguments.size()) return int64_t(0);
    auto *desc = facts->arguments[view.getArgNumber()].getAsObject();
    auto *s = desc ? desc->getArray("strides") : nullptr;
    return s && axis < s->size() ? (*s)[axis].getAsInteger().value_or(0) : 0;
  };
  auto *sizes = facts->shapeOf(dst);
  if (!sizes || sizes->size() != rank || stride(dst, rank - 1) != 1)
    return success();
  auto n = (*sizes)[rank - 1].getAsInteger().value_or(0);
  if (n < machine->warpSize)
    return success();
  // All owners must survive on their original output axes. In particular
  // a dynamic interval, an indirect publication or an InOut recurrence is
  // not a free axis just because the shapes happen to agree.
  for (unsigned i = 0; i < rank; ++i) {
    auto *source = facts->shapeOf(space.getOperand(i));
    if (!source || axes[i] < 0 || size_t(axes[i]) >= source->size() ||
        (*source)[axes[i]] != (*sizes)[i])
      return success();
  }
  int chosen = -1;
  bool readingOutput = false, unsupported = false;
  unsigned loops = 0;
  body.walk([&](Operation *op) {
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      if (read.getMemRef() == dst)
        readingOutput = true;
      if (read.getIndices().size() != rank)
        return;
      for (unsigned j = 0; j + 1 < rank; ++j) {
        // Determine the dense axis from the actual address projection.
        // A dense source may permute logical indices explicitly, or the
        // same permutation can already be present in its physical strides.
        auto indices = read.getIndices();
        auto coord = llvm::find(indices, body.getArgument(j));
        if (coord == indices.end() || llvm::count(indices, body.getArgument(j)) != 1 ||
            stride(read.getMemRef(), coord - indices.begin()) != 1 || stride(dst, j) <= 1 ||
            (*sizes)[j].getAsInteger().value_or(0) < machine->warpSize)
          continue;
        if (chosen != -1 && chosen != int(j))
          unsupported = true;
        chosen = j;
      }
      return;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      auto depth = getConstantIntValue(loop.getUpperBound());
      if (++loops > 1 || loop->getBlock() != &body ||
          getConstantIntValue(loop.getLowerBound()) != 0 ||
          getConstantIntValue(loop.getStep()) != 1 ||
          !depth || *depth <= 0 || *depth > machine->maxGroupReads ||
          loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32())
        unsupported = true;
      return;
    }
    if (op != store && !isa<scf::IfOp, scf::YieldOp>(op) &&
        !op->hasTrait<OpTrait::IsTerminator>() &&
        (op->getNumRegions() || !isMemoryEffectFree(op)))
      unsupported = true;
  });
  if (readingOutput || unsupported || chosen < 0)
    return success();
  OpBuilder b(&space);
  auto *candidate = b.clone(space);
  auto &target = candidate->getRegion(0).front();
  auto loc = fn.getLoc();
  auto *first = &target.front();
  b.setInsertionPoint(first);
  auto constant = [&](int64_t value) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, value);
  };
  auto sweep = b.create<scf::ForOp>(loc, constant(0),
      constant(*(*sizes)[chosen].getAsInteger()), constant(1));
  auto *points = sweep.getBody();
  target.getArgument(chosen).replaceAllUsesWith(sweep.getInductionVar());
  target.eraseArgument(chosen);
  candidate->eraseOperands(chosen);
  SmallVector<int64_t> projected(axes.asArrayRef());
  projected.erase(projected.begin() + chosen);
  candidate->setAttr("axes", b.getDenseI64ArrayAttr(projected));
  points->getOperations().splice(points->begin(), target.getOperations(),
                                first->getIterator(), target.getTerminator()->getIterator());
  // A bounded read-only inner loop is unrolled in increasing source
  // order. Each step sees its exact predecessor and the original guard.
  if (loops) {
    auto dot = *points->getOps<scf::ForOp>().begin();
    auto depth = *getConstantIntValue(dot.getUpperBound());
    exposeChain(dot, depth, sweep);
  }
  for (auto &op : llvm::make_early_inc_range(points->without_terminator()))
    if (!op.getNumRegions() && isPure(&op) &&
        llvm::all_of(op.getOperands(), [&](Value x) { return sweep.isDefinedOutsideOfLoop(x); }))
      op.moveBefore(sweep);
  // Owner predication's load guard supplies +0 for an absent value.
  // Reuse it only for that exact typed branch, including its two yields.
  for (auto branch : points->getOps<scf::IfOp>()) {
    // The source may compute a window offset in the true arm. Only move
    // operations that are safe to speculate on masked lanes, never a load.
    for (auto &op : llvm::make_early_inc_range(branch.thenBlock()->without_terminator()))
      if (!op.getNumRegions() && isPure(&op) &&
          llvm::all_of(op.getOperands(), [&](Value x) { return sweep.isDefinedOutsideOfLoop(x); }))
        op.moveBefore(sweep);
    if (branch.getNumResults() != 1 || branch.getElseRegion().empty() ||
        !llvm::hasSingleElement(branch.thenBlock()->without_terminator()) ||
        !llvm::hasSingleElement(branch.elseBlock()->without_terminator()))
      continue;
    auto load = dyn_cast<memref::LoadOp>(branch.thenBlock()->front());
    auto fallback = dyn_cast<arith::ConstantOp>(branch.elseBlock()->front());
    if (load && fallback &&
        branch.thenYield().getOperand(0) == load.getResult() &&
        branch.elseYield().getOperand(0) == fallback.getResult() &&
        matchPattern(fallback.getResult(), m_PosZeroFloat()))
      branch->setAttr(block::ownerEffectGuard, b.getUnitAttr());
  }
  auto layout = intentdsl::block::tiledMapInfo(*candidate, profile);
  if (!layout || layout->packedRows)
    candidate->erase();
  else
    space.erase();
  return success();
}

// A producer can project a key interval as [0, width) with every load
// indexed by base + iv. Give the contribution loop its actual coordinates
// so the same rectangular transfer and matrix legality proofs apply as
// on an unsplit interval. Never translate a local index or a ragged range.
static LogicalResult exposeContiguousIntervals(
    func::FuncOp fn, const intentdsl::compiler::TargetProfile &profile) {
  auto *facts = profile.services.get<intentdsl::CallFacts>();
  if (!facts || !intentdsl::kir::orderedOwners(fn))
    return success();
  auto &space = fn.front().front();
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    auto n = getConstantIntValue(loop.getUpperBound());
    if (!n || *n < 1 || *n > INT32_MAX || !loop->hasAttr("kir.reassociate") ||
        !loop->hasAttr("kir.permutable_reduction") ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      continue;
    Value iv = loop.getInductionVar(), base;
    SmallVector<arith::AddIOp> indices;
    if (iv.use_empty() || !llvm::all_of(iv.getUsers(), [&](Operation *user) {
          auto add = dyn_cast<arith::AddIOp>(user);
          if (!add || user->getBlock() != loop.getBody())
            return false;
          auto offset = add.getLhs() == iv ? add.getRhs() : add.getLhs();
          if (!loop.isDefinedOutsideOfLoop(offset) || (base && base != offset))
            return false;
          base = offset;
          indices.push_back(add);
          return llvm::all_of(add->getUsers(), [&](Operation *op) {
            auto slice = dyn_cast<intentdsl::kir::OwnerSlice>(op);
            if (!slice || slice.getStoredMember() || slice.getOwnerIndices().empty() ||
                slice.getOwnerIndices().back() != add.getResult())
              return false;
            return llvm::all_of(slice.getOwnerIndices().drop_back(),
                                [&](Value v) { return loop.isDefinedOutsideOfLoop(v); });
          });
        }))
      continue;
    auto limits = intentdsl::block::panelRange(base, space, *facts);
    if (!limits || limits->lo < 0 || limits->hi > INT32_MAX - *n)
      continue;
    OpBuilder b(loop);
    Value end = b.create<arith::AddIOp>(loop.getLoc(), base, loop.getUpperBound());
    loop.getLowerBoundMutable().assign(base);
    loop.getUpperBoundMutable().assign(end);
    for (auto add : indices) {
      add.replaceAllUsesWith(iv);
      add.erase();
    }
  }
  return success();
}

// Predication of an entire gathered row is independent of its features.
// Speculate a read only from a nonempty, disjoint input, clamping the
// *address* before the read, and preserve the exact typed fill afterwards.
// A nested address computation, feature mask or branch effect stays put.
static LogicalResult exposeGuardedRowReads(
    func::FuncOp fn, const intentdsl::compiler::TargetProfile &profile) {
  auto *facts = profile.services.get<intentdsl::CallFacts>();
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  // Predicated panels require a consumer for the entire selected row.
  // A scalar or DMA-only owner keeps the original control dependence.
  if (!machine || !machine->mappedPanelProducts || !facts ||
      !fn->hasAttrOfType<StringAttr>("kir.abi") || !intentdsl::kir::orderedOwners(fn) ||
      fn->hasAttr("kir.strict_numerics"))
    return success();
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return success();
  }
  auto *args = abi->getAsArray();
  auto &space = fn.front().front();
  bool changed = false;
  SmallVector<scf::ForOp> loops;
  space.walk([&](scf::ForOp loop) { loops.push_back(loop); });
  for (auto loop : loops) {
    if (!loop->hasAttr("kir.permutable_reduction"))
      continue;
    for (auto op : llvm::make_early_inc_range(loop.getBody()->getOps<scf::IfOp>())) {
      if (op.getNumResults() != 1 || !op.elseBlock() ||
          !llvm::hasSingleElement(op.thenBlock()->without_terminator()) ||
          op.elseBlock()->without_terminator().empty())
        continue;
      auto &readOp = op.thenBlock()->front(), &fillOp = *op.elseYield()->getPrevNode();
      if (!llvm::all_of(op.elseBlock()->without_terminator(), [&](Operation &other) {
            return &other == &fillOp || isa<arith::ConstantOp>(other);
          }))
        continue;
      auto read = dyn_cast<intentdsl::kir::OwnerSlice>(&readOp);
      auto fill = dyn_cast<intentdsl::kir::OwnerLaneSplat>(&fillOp);
      if (!read || read.getStoredMember() || !fill || read.getOwnerIndices().empty() ||
          op.thenYield().getOperand(0) != readOp.getResult(0) ||
          op.elseYield().getOperand(0) != fillOp.getResult(0))
        continue;
      auto source = dyn_cast<BlockArgument>(read.getOwnerView());
      if (!source || source.getOwner() != &fn.front() || !args ||
          source.getArgNumber() >= args->size() ||
          (*args)[source.getArgNumber()].getAsObject()->getString("direction") != "In" ||
          !intentdsl::kir::independentOwnerStorage(
              fn, source, read.getOwnerIndices().size() + 1, facts))
        continue;
      OpBuilder b(op);
      auto loc = op.getLoc();
      Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
      for (auto [i, index] : llvm::enumerate(read.getOwnerIndices()))
        readOp.setOperand(i + 1, b.create<arith::SelectOp>(loc, op.getCondition(), index, zero));
      readOp.moveBefore(op);
      for (auto &def : llvm::make_early_inc_range(op.elseBlock()->without_terminator()))
        def.moveBefore(op);
      auto selected = b.create<arith::SelectOp>(loc, op.getCondition(), readOp.getResult(0),
                                                fillOp.getResult(0));
      op.getResult(0).replaceAllUsesWith(selected);
      op.erase();
      changed = true;
    }
  }
  if (changed) {
    // Sibling sums may now share both the load and the complete
    // score expression. Respect effects when merging reads.
    IRRewriter rw(fn.getContext());
    DominanceInfo dom(fn);
    eliminateCommonSubExpressions(rw, dom, &space);
  }
  return success();
}

void registerRowTransforms(intentdsl::compiler::Pipeline &u) {
  intentdsl::block::registerIndexedCarries(u);
  auto add = [&](StringRef name, StringRef stage, FnTransform transform, std::vector<std::string> after) {
    u.contributions.push_back({name.str(), stage.str(),
        [transform](OpPassManager &pm, const intentdsl::compiler::TargetProfile &p) {
          pm.addNestedPass<func::FuncOp>(std::make_unique<TransformFunction>(transform, p));
          return llvm::Error::success();
        }, {}, std::move(after), true});
  };
  add("expose-fold-arithmetic", "block@formed", [](func::FuncOp fn, const intentdsl::compiler::TargetProfile &) {
    if (!intentdsl::kir::orderedOwners(fn)) return success();
    auto loops = fn.front().front().getRegion(0).front().getOps<scf::ForOp>();
    if (!llvm::any_of(loops, [](scf::ForOp l) { return l->hasAttr("kir.reassociate"); })) return success();
    fn.walk([](Operation *op) {
      if (op->getNumResults() != 1 || op->getNumOperands() == 0 ||
          op->getName().getDialectNamespace() != "arith" ||
          !op->getResult(0).getType().isIntOrIndexOrFloat()) return;
      OpBuilder b(op);
      if (auto cvt = dyn_cast<arith::UIToFPOp>(op); cvt && cvt.getIn().getType().isInteger(1)) {
        auto one = b.create<arith::ConstantOp>(op->getLoc(), b.getOneAttr(cvt.getType()));
        auto zero = b.create<arith::ConstantOp>(op->getLoc(), b.getZeroAttr(cvt.getType()));
        cvt.replaceAllUsesWith(b.create<arith::SelectOp>(op->getLoc(), cvt.getIn(), one, zero).getResult());
        cvt.erase();
      } else {
        SmallVector<Value> folded;
        if (succeeded(b.tryFold(op, folded)) && folded.size() == 1 && folded.front() != op->getResult(0)) {
          op->getResult(0).replaceAllUsesWith(folded.front());
          op->erase();
        }
      }
    });
    return success();
  }, {});
  add("expose-short-products", "block@formed", exposeShortProducts,
      {u.qualify("expose-fold-arithmetic")});
  add("expose-row-products", "block@formed", exposeRowProducts,
      {u.qualify("expose-fold-arithmetic")});
  add("share-broadcast-folds", "block@formed", shareSuffixFolds,
      {u.qualify("expose-fold-arithmetic")});
  add("interval-labels", "block@formed", projectIntervalLabels,
      {u.qualify("expose-fold-arithmetic")});
  add("expose-strided-planes", "block@formed", exposePlane,
      {u.qualify("expose-short-products")});
  add("expose-contiguous-intervals", "block@formed", exposeContiguousIntervals,
      {u.qualify("expose-fold-arithmetic")});
  add("expose-guarded-row-reads", "block@formed", exposeGuardedRowReads,
      {u.qualify("expose-fold-arithmetic")});
  add("reuse-sliding-windows", "block@formed", reuseSlidingWindows,
      {u.qualify("expose-fold-arithmetic")});
  add("form-atomic-folds", "block@formed", [](func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
    return intentdsl::block::formAtomicFolds(fn, p, true);
  }, {u.qualify("expose-fold-arithmetic")});
  add("project-grouped-extrema", "block@decided", intentdsl::block::projectGroupedExtrema, {});
  add("native-e4m3-encoding", "block@decided", intentdsl::block::selectNativeE4M3,
      {u.qualify("project-grouped-extrema")});
  add("simplify-constant-divisions", "block@decided", intentdsl::block::simplifyConstantDivisions,
      {u.qualify("project-grouped-extrema")});
  add("plan-selection-strips", "block@formed",
      [](func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
        if (auto *machine = p.services.get<intentdsl::block::OwnerMachine>();
            machine && intentdsl::kir::orderedOwners(fn))
          intentdsl::block::planSelectionStrips(fn.front().front(), *machine);
        return success();
      }, {u.qualify("plan-indexed-carries")});
  add("plan-indexed-carries", "block@formed", [](func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
    intentdsl::block::planIndexedCarries(fn, p);
    return success();
  }, {u.qualify("expand-recurrence-carries")});
  add("expand-recurrence-carries", "block@formed", [](func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
    intentdsl::block::expandRecurrenceCarries(fn, p);
    return success();
  }, {u.qualify("form-atomic-folds")});
  add("shared-input", "block@formed", [](func::FuncOp fn,
      const intentdsl::compiler::TargetProfile &) {
    fn.walk([](iblock::MatrixCombine pair) {
      pair->setAttr("block.shared_input", UnitAttr::get(pair.getContext()));
    });
    return success();
  }, {});
  add("partial-moments", "block@formed", [](func::FuncOp fn,
      const intentdsl::compiler::TargetProfile &p) {
    if (fn->hasAttr("kir.strict_numerics") ||
        !(p.features.count("register-segments") || p.features.count("resident-moment-panels")))
      return success();
    fn.walk([](scf::ForOp loop) {
      if (!loop->hasAttr("block.moments") || loop.getNumResults() != 3 ||
          !llvm::all_of(loop.getInitArgs(), [](Value v) {
            return matchPattern(v, m_Zero()) || matchPattern(v, m_PosZeroFloat());
          }))
        return;
      loop->setAttr("block.partial_moments", UnitAttr::get(loop.getContext()));
    });
    return success();
  }, {u.qualify("expand-recurrence-carries")});
  add("project-disjoint-rows", "block@formed", [](func::FuncOp fn,
        const intentdsl::compiler::TargetProfile &p) {
    intentdsl::block::projectDisjointRows(fn, p);
    return success();
  }, {u.qualify("expand-recurrence-carries")});
  add("member-read-overlap", "block@formed", [](func::FuncOp fn,
      const intentdsl::compiler::TargetProfile &p) {
    auto *options = p.services.get<intentdsl::compiler::OptimizationOverrides>();
    bool requested = options && options->names.count("levels/execution/block::member-read-overlap");
    if ((requested || p.features.count("overlap-member-reads")) &&
        p.features.count("register-segments") && intentdsl::kir::orderedOwners(fn))
      fn.front().front().setAttr("block.overlap_member_reads", UnitAttr::get(fn.getContext()));
    return success();
  }, {u.qualify("expand-recurrence-carries")});
  add("form-memory-atomics", "block@normalized", [](func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
    return intentdsl::block::formAtomicFolds(fn, p, false);
  }, {u.qualify("promote-indexed-carries")});
  add("online-reduction", "block@normalized", markOnlineReduction, {});
  add("place-value-bounds", "block@normalized", placeValueBounds,
      {u.qualify("online-reduction")});
}

LogicalResult markOnlineReduction(func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
  if (intentdsl::kir::orderedOwners(fn)) {
    auto &space = fn.front().front();
    auto *facts = p.services.get<intentdsl::CallFacts>();
    if (facts && fn->getAttrOfType<StringAttr>("kir.normalization") == "online-eligible" &&
        !space.hasAttr("block.fold_split")) {
      auto hasOnlinePeer = [](scf::ForOp loop) {
        for (bool next : {true, false}) {
          Operation *peer = next ? loop->getNextNode() : loop->getPrevNode();
          while (peer && !isa<scf::ForOp>(peer) && isPure(peer) &&
                 !peer->getNumRegions() &&
                 !peer->hasTrait<OpTrait::IsTerminator>())
            peer = next ? peer->getNextNode() : peer->getPrevNode();
          if (auto other = dyn_cast_or_null<scf::ForOp>(peer);
              other && other->hasAttr("kir.reassociate") &&
              other->hasAttr("block.contribution_width"))
            return true;
        }
        return false;
      };
      for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
        auto span = loop->getAttrOfType<IntegerAttr>("block.contribution_width");
        if (!span || !loop->hasAttr("kir.reassociate") || !hasOnlinePeer(loop))
          continue;
        auto lo = intentdsl::block::panelRange(loop.getLowerBound(), space, *facts);
        auto hi = intentdsl::block::panelRange(loop.getUpperBound(), space, *facts);
        if (lo && hi && (__int128(hi->hi) - lo->lo) > span.getInt())
          loop->setAttr("block.online_normalization", UnitAttr::get(fn.getContext()));
        else if (!lo || !hi)
          intentdsl::block::planCheckedOnlinePair(loop, space);
      }
    }
  }
  return success();
}

LogicalResult placeValueBounds(func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
  if (intentdsl::kir::orderedOwners(fn)) {
    auto &space = fn.front().front();
    if (intentdsl::block::needsValueBounds(space))
      if (auto plan = intentdsl::block::valueBounds(fn, space);
          plan && plan->limit >= 0 &&
          intentdsl::block::readOnlyInRegion(fn.getArgument(plan->slot),
                                             space.getRegion(0)) &&
          llvm::all_of(plan->slots,
                       [&](unsigned s) {
                         return intentdsl::block::readOnlyInRegion(
                             fn.getArgument(s), space.getRegion(0));
                       }) &&
          llvm::all_of(plan->keySlots, [&](unsigned s) {
            return intentdsl::block::readOnlyInRegion(fn.getArgument(s),
                                                      space.getRegion(0));
          }))
        intentdsl::block::chooseValueBounds(space, *plan, p);
    // A separate bias, initial state or scalar predicate can prevent
    // online rebasing. Sharing a complete read-only score still requires
    // no change to the numerical recurrence.
    if (auto *machine = p.services.get<intentdsl::block::OwnerMachine>();
        machine && !space.hasAttr("block.value_bounds_placement") &&
        intentdsl::block::repeatedPanelLength(space, *machine))
      space.setAttr("block.retain_dense_scores", UnitAttr::get(fn.getContext()));
  }
  return success();
}

} // namespace intentdsl::block_pipeline
