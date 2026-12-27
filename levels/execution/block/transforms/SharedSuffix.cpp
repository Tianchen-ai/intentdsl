#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <algorithm>

namespace intentdsl::block_pipeline {
using namespace mlir;
namespace {
// Identify a reduction over an entire output suffix. This analysis does
// not change the reduction tree or the precision of any intermediate.
static bool reductionDomain(scf::ForOp loop, SmallVectorImpl<int64_t> &dims) {
  while (loop) {
    auto upper = getConstantIntValue(loop.getUpperBound());
    auto nested = loop.getBody()->getOps<scf::ForOp>();
    bool product = llvm::hasSingleElement(nested) &&
                   (*nested.begin())->hasAttr("block.native_product");
    if (!upper || *upper < 1 || *upper > INT32_MAX ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
        loop->hasAttr("kir.sequential_state") ||
        (!product && !loop->hasAttr("kir.propagating_max") &&
         !loop->hasAttr("block.native_product") &&
         (!loop->hasAttr("kir.permutable_reduction") || !loop->hasAttr("kir.reassociate"))))
      return false;
    dims.push_back(*upper);
    if (nested.empty()) {
      // Row projection may already have made the innermost fold a
      // lane collective. Include that implicit extent in the domain.
      if (!loop.getBody()->getOps<kir::OwnerLaneSum>().empty()) {
        std::optional<int64_t> width;
        for (auto slice : loop.getBody()->getOps<kir::OwnerSlice>()) {
          auto type = dyn_cast<MemRefType>(slice.getOwnerView().getType());
          auto axis = slice.getMemberAxis();
          if (!type || axis < 0 || axis >= type.getRank() || type.isDynamicDim(axis) ||
              (width && *width != type.getDimSize(axis)))
            return false;
          width = type.getDimSize(axis);
        }
        if (width && *width > 0)
          dims.push_back(*width);
      }
      break;
    }
    if (!llvm::hasSingleElement(nested))
      return false;
    loop = *nested.begin();
  }
  return true;
}
} // namespace

// A tensor expression can use a reduction as a broadcast operand. A
// pointwise launch would then repeat the fold for every output element.
// Keep invariant definitions in their original lexical order, moving
// only the pointwise DAG into a disjoint publication loop.
LogicalResult shareSuffixFolds(func::FuncOp fn, const compiler::TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  auto *machine = profile.services.get<block::OwnerMachine>();
  if (!facts || !machine || machine->parallelMembers <= 1 ||
      !kir::orderedOwners(fn) || fn->hasAttr("kir.strict_numerics") ||
      fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
    return success();
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  auto rank = body.getNumArguments();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto stores = body.getOps<memref::StoreOp>();
  auto loops = body.getOps<scf::ForOp>();
  if (space.hasAttr("block.row_projection") || rank < 2 || !axes ||
      axes.size() != rank || space.getNumOperands() != rank ||
      !llvm::hasSingleElement(stores) || loops.empty())
    return success();
  auto store = *stores.begin();
  auto dst = store.getMemRef();
  if (!llvm::equal(store.getIndices(), body.getArguments()) ||
      store->getNextNode() != body.getTerminator() ||
      !kir::independentOwnerStorage(fn, dst, rank, facts))
    return success();
  for (auto [i, a] : llvm::enumerate(axes.asArrayRef()))
    if (a != int64_t(i) || space.getOperand(i) != dst)
      return success();
  // An inner contraction may compute one point of the source of an
  // outer fold. Its depth need not equal any publication dimension.
  // A reshape can instead fold extra leading group coordinates. In both
  // cases a matching span is only a candidate: prove independence from
  // every removed publication coordinate below.
  SmallVector<int64_t> dims;
  DenseMap<Operation *, SmallVector<int64_t>> folds;
  for (auto loop : loops) {
    SmallVector<int64_t> domain;
    if (!reductionDomain(loop, domain))
      return success();
    if (loop->hasAttr("block.native_product"))
      continue;
    folds[loop] = domain;
    for (size_t n = dims.size() + 1; n < rank && n <= domain.size(); ++n) {
      for (size_t j = 0; j + n <= domain.size(); ++j) {
        bool same = true;
        for (size_t i = 0; i < n; ++i)
          same &= block::orderedArgDim(fn, facts, dst, rank - n + i) == domain[j + i];
        if (same) {
          dims.assign(domain.begin() + j, domain.begin() + j + n);
          break;
        }
      }
    }
  }
  if (dims.empty() || dims.back() < machine->warpSize)
    return success();
  unsigned prefix = rank - dims.size();
  bool reused = false;
  DenseSet<Value> varying;
  for (auto iv : body.getArguments().drop_front(prefix))
    varying.insert(iv);
  SmallVector<Operation *> move;
  for (auto &op : body.without_terminator()) {
    bool depends = false, reads = false;
    auto result = op.walk([&](Operation *inst) {
      depends |= llvm::any_of(inst->getOperands(), [&](Value x) { return varying.contains(x); });
      auto read = dyn_cast<memref::LoadOp>(inst);
      auto slice = dyn_cast<kir::OwnerSlice>(inst);
      if (read || (slice && !slice.getStoredMember())) {
        auto base = dyn_cast<BlockArgument>(read ? read.getMemRef() : slice.getOwnerView());
        if (!base || base.getOwner() != &fn.front() || base == dst ||
            fn.getArgAttr(base.getArgNumber(), "kir.indexing"))
          return WalkResult::interrupt();
        reads = true;
      } else if (inst != store.getOperation() && !isa<scf::ForOp, scf::YieldOp>(inst) &&
                 (inst->getNumRegions() || !isPure(inst))) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return success();
    if (isa<scf::ForOp>(op)) {
      if (!reads)
        return success();
      if (!depends) {
        auto it = folds.find(&op);
        if (it != folds.end() &&
            std::search(it->second.begin(), it->second.end(), dims.begin(), dims.end()) !=
                it->second.end())
          reused = true;
        continue;
      }
    }
    if (depends) {
      move.push_back(&op);
      for (auto value : op.getResults())
        varying.insert(value);
    }
  }
  if (!reused || move.empty() || move.back() != store.getOperation())
    return success();
  OpBuilder b(store);
  Location loc = store.getLoc();
  IRMapping mapping;
  auto zero = b.create<arith::ConstantIndexOp>(loc, 0);
  auto one = b.create<arith::ConstantIndexOp>(loc, 1);
  for (auto [i, size] : llvm::enumerate(dims)) {
    auto n = b.create<arith::ConstantIndexOp>(loc, size);
    auto publish = b.create<scf::ForOp>(loc, zero, n, one);
    mapping.map(body.getArgument(prefix + i), publish.getInductionVar());
    b.setInsertionPointToStart(publish.getBody());
  }
  for (auto *inst : move)
    b.clone(*inst, mapping);
  for (auto *inst : llvm::reverse(move))
    inst->erase();
  while (body.getNumArguments() > prefix)
    body.eraseArgument(body.getNumArguments() - 1);
  space.eraseOperands(prefix, dims.size());
  space.setAttr("axes", b.getDenseI64ArrayAttr(axes.asArrayRef().take_front(prefix)));
  // A nested product grants no extra permutation to its enclosing
  // reduction. Only mark canonical scalar folds for row strip planning.
  if (dims.size() == 1 && llvm::all_of(folds, [](const auto &fold) {
        return fold.second.size() == 1;
      }))
    space.setAttr("block.row_projection", b.getI64IntegerAttr(dims.front()));
  return success();
}

// Collapse a rectangular nest of independently permutable FP32 sums
// into one member domain. Nonlinear operations remain in the innermost
// expression. Ordered carries, different identities and side effects
// must not acquire a new traversal.
namespace {
struct RectangularNest {
  SmallVector<scf::ForOp> loops;
  SmallVector<int64_t> dims;
  int64_t cells = 1;
  memref::StoreOp output;
};

// Keep small, local reductions inside each point. Unroll only a
// bounded read-only expression and preserve its original arithmetic.
static void expandLocalSums(scf::ForOp outer) {
  SmallVector<scf::ForOp> leaves;
  unsigned cost = 0;
  auto collect = [&](auto &self, scf::ForOp loop, unsigned copies) -> bool {
    auto n = getConstantIntValue(loop.getUpperBound());
    if (!n || *n < 2 || *n > 8 / copies ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
        !loop->hasAttr("kir.permutable_reduction") || !loop->hasAttr("kir.reassociate") ||
        loop->hasAttr("kir.sequential_state"))
      return false;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (auto inner = dyn_cast<scf::ForOp>(op)) {
        if (!self(self, inner, copies * *n))
          return false;
      } else if ((cost += copies * *n) > 96 ||
                 (!isa<memref::LoadOp>(op) && (op.getNumRegions() || !isPure(&op)))) {
        return false;
      }
    }
    leaves.push_back(loop);
    return true;
  };
  for (auto loop : outer.getBody()->getOps<scf::ForOp>())
    if (!collect(collect, loop, 1))
      return;
  for (auto loop : leaves)
    if (failed(loopUnrollByFactor(loop, *getConstantIntValue(loop.getUpperBound()))))
      return;
}

static std::optional<RectangularNest> rectangularNest(scf::ForOp root) {
  RectangularNest p;
  bool sum = root.getNumResults() != 0;
  for (auto loop = root;;) {
    auto extent = getConstantIntValue(loop.getUpperBound());
    if (getConstantIntValue(loop.getLowerBound()) != 0 || !extent || *extent < 2 ||
        getConstantIntValue(loop.getStep()) != 1 || *extent > INT32_MAX / p.cells ||
        loop->hasAttr("kir.sequential_state") || loop->hasAttr("block.member_strip") ||
        loop->hasAttr("block.native_product") || loop.getNumResults() != unsigned(sum))
      return std::nullopt;
    auto *body = loop.getBody();
    auto inner = body->getOps<scf::ForOp>();
    arith::AddFOp merge;
    if (sum) {
      FloatAttr zero;
      if (!loop->hasAttr("kir.reassociate") || !loop->hasAttr("kir.permutable_reduction") ||
          !loop.getResult(0).getType().isF32() ||
          !matchPattern(loop.getInitArgs()[0], m_Constant(&zero)) ||
          !zero.getValue().isZero() || zero.getValue().isNegative())
        return std::nullopt;
      merge = body->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
      Value acc = loop.getRegionIterArgs().front();
      if (!merge || merge->getNextNode() != body->getTerminator() ||
          !acc.hasOneUse() || (merge.getLhs() != acc && merge.getRhs() != acc))
        return std::nullopt;
    }
    p.loops.push_back(loop);
    p.dims.push_back(*extent);
    p.cells *= *extent;
    if (sum && p.dims.size() > 1 && p.cells >= 512 &&
        !inner.empty() && !llvm::hasSingleElement(inner))
      expandLocalSums(loop);
    inner = body->getOps<scf::ForOp>();
    if (inner.empty()) {
      for (Operation &op : body->without_terminator()) {
        if (isa<memref::LoadOp>(op))
          continue;
        if (auto write = dyn_cast<memref::StoreOp>(op); !sum && !p.output && write) {
          p.output = write;
          continue;
        }
        if (op.getNumRegions() || !isPure(&op) || op.getNumResults() != 1 ||
            (!isa<arith::ConstantOp>(op) && !op.hasTrait<OpTrait::Elementwise>()))
          return std::nullopt;
      }
      if (p.cells < 512 || p.dims.size() < 2 || (!sum && !p.output))
        return std::nullopt;
      return p;
    }
    if (!llvm::hasSingleElement(inner))
      return std::nullopt;
    auto next = *inner.begin();
    if (sum) {
      if (next.getNumResults() != 1 || !next.getResult(0).hasOneUse() ||
          (merge.getLhs() != next.getResult(0) && merge.getRhs() != next.getResult(0)))
        return std::nullopt;
    }
    for (auto &op : body->without_terminator())
      if (&op != next && &op != merge &&
          (op.getNumRegions() || !isPure(&op) || !isSpeculatable(&op) ||
           !op.isBeforeInBlock(next)))
        return std::nullopt;
    loop = next;
  }
}

static void flatten(RectangularNest &p) {
  auto outer = p.loops.front();
  OpBuilder b(outer);
  auto loc = outer.getLoc();
  auto n = b.create<arith::ConstantIndexOp>(loc, p.cells);
  auto lowered = b.create<scf::ForOp>(loc, outer.getLowerBound(), n, outer.getStep(),
      outer.getInitArgs(), [&](OpBuilder &at, Location where, Value index, ValueRange carried) {
        SmallVector<Value> coords(p.loops.size());
        for (size_t i = p.loops.size() - 1; i; --i) {
          auto d = at.create<arith::ConstantIndexOp>(where, p.dims[i]);
          coords[i] = at.create<arith::RemUIOp>(where, index, d);
          index = at.create<arith::DivUIOp>(where, index, d);
        }
        coords[0] = index;
        IRMapping mapping;
        for (auto [i, loop] : llvm::enumerate(p.loops)) {
          mapping.map(loop.getInductionVar(), coords[i]);
          if (i + 1 == p.loops.size()) {
            mapping.map(loop.getRegionIterArgs(), carried);
            for (auto &op : *loop.getBody())
              at.clone(op, mapping);
          } else {
            for (auto &op : loop.getBody()->without_terminator()) {
              if (&op == p.loops[i + 1])
                break;
              at.clone(op, mapping);
            }
          }
        }
      });
  if (outer.getNumResults()) {
    lowered->setAttr("kir.reassociate", b.getUnitAttr());
    lowered->setAttr("kir.permutable_reduction", b.getUnitAttr());
    outer->replaceAllUsesWith(lowered.getResults());
  }
  outer.erase();
}
} // namespace

void collapseMemberSums(func::FuncOp fn, Operation &space, const CallFacts &facts) {
  if (space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      space.hasAttr("block.row_projection") || space.hasAttr("block.window_panel") ||
      fn->hasAttr("block.pre_stage") || fn->hasAttr("kir.strict_numerics") ||
      fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
    return;
  auto &body = space.getRegion(0).front();
  SmallVector<RectangularNest, 3> plans;
  int64_t largest = 0;
  for (auto loop : body.getOps<scf::ForOp>()) {
    auto plan = rectangularNest(loop);
    if (!plan)
      return;
    if (!plan->output)
      largest = std::max(largest, plan->cells);
    else {
      auto indices = plan->output.getIndices();
      auto dest = plan->output.getMemRef();
      size_t prefix = body.getNumArguments();
      if (indices.size() != prefix + plan->loops.size() ||
          !llvm::equal(indices.take_front(prefix), body.getArguments()) ||
          !kir::independentOwnerStorage(fn, dest, indices.size(), &facts))
        return;
      for (auto [i, sub] : llvm::enumerate(plan->loops))
        if (indices[prefix + i] != sub.getInductionVar() ||
            block::orderedArgDim(fn, &facts, dest, prefix + i) != plan->dims[i])
          return;
    }
    plans.push_back(std::move(*plan));
  }
  if (!largest)
    return;
  for (auto &p : plans)
    flatten(p);
  space.setAttr("block.row_projection", IntegerAttr::get(IntegerType::get(fn.getContext(), 64),
                                                         largest));
  space.removeAttr("block.reuse_member_reads");
  space.removeAttr("block.overlap_member_reads");
}
} // namespace intentdsl::block_pipeline
