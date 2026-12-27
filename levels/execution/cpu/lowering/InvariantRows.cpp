#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
void deduplicateReadOnlyPrefix(Block &blk, Operation *stopBefore) {
  auto sameAttrs = [](Operation *a, Operation *b) {
    auto filter = [](Operation *op) {
      SmallVector<NamedAttribute, 4> out;
      for (NamedAttribute na : op->getAttrs())
        if (na.getName() != "cpu.owner_common")
          out.push_back(na);
      return out;
    };
    return filter(a) == filter(b);
  };
  SmallVector<Operation *> seen;
  for (Operation &op : llvm::make_early_inc_range(blk)) {
    if (&op == stopBefore)
      break;
    if (op.getNumRegions() != 0 || op.getNumResults() == 0 ||
        (!isMemoryEffectFree(&op) && !isa<memref::LoadOp>(&op) &&
         op.getName().stripDialect() != "slice_read"))
      continue;
    Operation *match = nullptr;
    for (Operation *prev : seen) {
      if (prev->getName() == op.getName() &&
          prev->getResultTypes() == op.getResultTypes() &&
          prev->getOperands() == op.getOperands() && sameAttrs(prev, &op)) {
        match = prev;
        break;
      }
    }
    if (match) {
      if (!op.hasAttr("cpu.owner_common"))
        match->removeAttr("cpu.owner_common");
      op.replaceAllUsesWith(match);
      op.erase();
    } else {
      seen.push_back(&op);
    }
  }
}

// Projecting two publications independently can duplicate the reduction of
// a scalar component of a larger tuple. Check the entire dependency slice of
// the yielded component, including every address, cast and numeric attribute.
// There is no permutation of members and no assumption about the combiner.
static bool repeatsComponent(scf::ForOp prior, unsigned slot, scf::ForOp later) {
  if (prior.getLowerBound() != later.getLowerBound() ||
      prior.getUpperBound() != later.getUpperBound() ||
      prior.getStep() != later.getStep() ||
      prior.getInitArgs()[slot] != later.getInitArgs()[0] ||
      prior->getAttrDictionary() != later->getAttrDictionary())
    return false;
  IRMapping mapped;
  mapped.map(later.getInductionVar(), prior.getInductionVar());
  mapped.map(later.getRegionIterArgs()[0], prior.getRegionIterArgs()[slot]);
  auto same = [&](auto &self, Value lhs, Value rhs) -> LogicalResult {
    if (lhs == rhs)
      return success();
    if (auto value = mapped.lookupOrNull(lhs))
      return success(value == rhs);
    auto *a = lhs.getDefiningOp(), *b = rhs.getDefiningOp();
    if (!a || !b || a->getBlock() != later.getBody() ||
        b->getBlock() != prior.getBody() || a->getNumResults() != 1 ||
        b->getNumResults() != 1 || a->getNumRegions() || b->getNumRegions())
      return failure();
    if (!OperationEquivalence::isEquivalentTo(
            a, b, [&](Value x, Value y) { return self(self, x, y); },
            nullptr, OperationEquivalence::IgnoreLocations))
      return failure();
    mapped.map(lhs, rhs);
    return success();
  };
  return succeeded(same(same, later.getBody()->getTerminator()->getOperand(0),
                        prior.getBody()->getTerminator()->getOperand(slot)));
}

void reusePublishedComponents(func::FuncOp fn, const CallFacts &facts,
                              const RowMachine &machine) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  Block &body = space.getRegion(0).front();
  if (llvm::hasSingleElement(body.getOps<scf::ForOp>()) ||
      !llvm::any_of(body.getOps<scf::ForOp>(), [](scf::ForOp loop) {
        return loop.getNumResults() > 1;
      }))
    return;
  auto reuse = sharedInterval(&space, facts, machine);
  if (!reuse || !reuse->disjointPublications)
    return;
  // Only cross publications disjoint from every input. In particular a
  // local state update or a nested write cannot be commoned across loops.
  if (body.walk([&](Operation *op) {
        if (isa<scf::ForOp, memref::LoadOp>(op) ||
            op->getName().getStringRef() == "kir.slice_read" ||
            op->hasTrait<OpTrait::IsTerminator>() ||
            (!op->getNumRegions() && isMemoryEffectFree(op)))
          return WalkResult::advance();
        return op->getBlock() == &body &&
                       (isa<memref::StoreOp>(op) ||
                        op->getName().getStringRef() == "kir.slice_write")
                   ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return;
  deduplicateReadOnlyPrefix(body, body.getTerminator());
  SmallVector<scf::ForOp> seen;
  for (auto loop : llvm::make_early_inc_range(body.getOps<scf::ForOp>())) {
    Value previous;
    if (loop.getNumResults() == 1 && loop.getResult(0).getType().isIntOrFloat()) {
      for (auto prior : seen) {
        for (unsigned slot = 0; slot < prior.getNumResults(); ++slot)
          if (repeatsComponent(prior, slot, loop)) {
            previous = prior.getResult(slot);
            break;
          }
        if (previous)
          break;
      }
    }
    if (!previous) {
      seen.push_back(loop);
      continue;
    }
    loop.getResult(0).replaceAllUsesWith(previous);
    loop.erase();
  }
}

void fuseSiblingReassociateFolds(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  Block &body = space.getRegion(0).front();

  auto aliasGroup = [&](Value view) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return std::nullopt;
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    auto g = desc ? desc->getInteger("alias_group") : std::nullopt;
    return (g && *g >= 0) ? g : std::nullopt;
  };

  auto sameBound = [](Value a, Value b) {
    if (a == b)
      return true;
    auto ca = getConstantIntValue(a), cb = getConstantIntValue(b);
    if (ca && cb)
      return *ca == *cb;
    auto da = a.getDefiningOp<memref::DimOp>(),
         db = b.getDefiningOp<memref::DimOp>();
    return da && db && da.getSource() == db.getSource() &&
           da.getConstantIndex() &&
           da.getConstantIndex() == db.getConstantIndex();
  };

  auto isReassociateVectorSum = [](scf::ForOp loop) {
    if (!loop->hasAttr("kir.reassociate") || loop.getNumResults() == 0 ||
        !matchPattern(loop.getStep(), m_One()))
      return false;
    auto yieldOp = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    for (auto [init, iterArg, yielded] :
         llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                   yieldOp.getOperands())) {
      if (!isa<RankedTensorType>(init.getType()))
        return false;
      auto *initOp = init.getDefiningOp();
      auto add = yielded.getDefiningOp<arith::AddFOp>();
      if (!initOp || initOp->getName().stripDialect() != "lane_splat" ||
          !matchPattern(initOp->getOperand(0), m_PosZeroFloat()) || !add ||
          !kir::hasFastMath(add, arith::FastMathFlags::reassoc) ||
          (add.getLhs() != iterArg && add.getRhs() != iterArg))
        return false;
    }
    return true;
  };

  auto collectBodyReads = [&](Block &blk, DenseSet<int64_t> &reads) {
    for (Operation &op : blk.without_terminator()) {
      if (op.getNumRegions() != 0)
        return false;
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        auto g = aliasGroup(ld.getMemref());
        if (!g)
          return false;
        reads.insert(*g);
      } else if (op.getName().stripDialect() == "slice_read") {
        auto g = aliasGroup(op.getOperand(0));
        if (!g)
          return false;
        reads.insert(*g);
      } else if (!isMemoryEffectFree(&op)) {
        return false;
      }
    }
    return true;
  };

  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<scf::ForOp, 4> loops;
    for (auto loop : body.getOps<scf::ForOp>())
      loops.push_back(loop);
    for (size_t idx = 0; idx + 1 < loops.size() && !changed; ++idx) {
      scf::ForOp first = loops[idx], second = loops[idx + 1];
      if (!isReassociateVectorSum(first) || !isReassociateVectorSum(second) ||
          !sameBound(first.getLowerBound(), second.getLowerBound()) ||
          !sameBound(first.getUpperBound(), second.getUpperBound()))
        continue;

      DenseSet<int64_t> firstReads, secondReads, hoistedReads, writtenBetween;
      if (!collectBodyReads(*first.getBody(), firstReads) ||
          !collectBodyReads(*second.getBody(), secondReads))
        continue;

      DenseSet<Operation *> dependsOnFirst{first.getOperation()};
      SmallVector<Operation *> hoistBeforeFirst;
      bool validMid = true;
      for (Operation *cur = first->getNextNode();
           cur && cur != second.getOperation(); cur = cur->getNextNode()) {
        if (cur->getNumRegions() != 0) {
          validMid = false;
          break;
        }
        bool usesFirst = llvm::any_of(cur->getOperands(), [&](Value v) {
          Operation *def = v.getDefiningOp();
          return def && dependsOnFirst.contains(def);
        });
        if (usesFirst) {
          if (cur->getName().stripDialect() == "slice_write") {
            auto g = aliasGroup(cur->getOperand(1));
            if (!g) {
              validMid = false;
              break;
            }
            writtenBetween.insert(*g);
          } else if (auto ld = dyn_cast<memref::LoadOp>(cur)) {
            if (!aliasGroup(ld.getMemref())) {
              validMid = false;
              break;
            }
          } else if (cur->getName().stripDialect() == "slice_read") {
            if (!aliasGroup(cur->getOperand(0))) {
              validMid = false;
              break;
            }
          } else if (!isMemoryEffectFree(cur)) {
            validMid = false;
            break;
          }
          dependsOnFirst.insert(cur);
        } else {
          if (auto ld = dyn_cast<memref::LoadOp>(cur)) {
            auto g = aliasGroup(ld.getMemref());
            if (!g) {
              validMid = false;
              break;
            }
            hoistedReads.insert(*g);
          } else if (cur->getName().stripDialect() == "slice_read") {
            auto g = aliasGroup(cur->getOperand(0));
            if (!g) {
              validMid = false;
              break;
            }
            hoistedReads.insert(*g);
          } else if (!isMemoryEffectFree(cur)) {
            validMid = false;
            break;
          }
          hoistBeforeFirst.push_back(cur);
        }
      }
      if (!validMid)
        continue;

      bool secondDepends = llvm::any_of(second->getOperands(), [&](Value v) {
        Operation *def = v.getDefiningOp();
        return def && dependsOnFirst.contains(def);
      });
      if (!secondDepends) {
        secondDepends = second.getBody()
                            ->walk([&](Operation *op) {
                              for (Value v : op->getOperands())
                                if (Operation *def = v.getDefiningOp();
                                    def && dependsOnFirst.contains(def))
                                  return WalkResult::interrupt();
                              return WalkResult::advance();
                            })
                            .wasInterrupted();
      }
      if (secondDepends)
        continue;

      bool aliasConflict = llvm::any_of(writtenBetween, [&](int64_t g) {
        return firstReads.contains(g) || secondReads.contains(g) ||
               hoistedReads.contains(g);
      });
      if (aliasConflict)
        continue;

      for (Operation *op : hoistBeforeFirst)
        op->moveBefore(first);
      deduplicateReadOnlyPrefix(body, first.getOperation());

      OpBuilder b(first);
      SmallVector<Value> inits(first.getInitArgs());
      llvm::append_range(inits, second.getInitArgs());
      unsigned n1 = first.getNumResults(), n2 = second.getNumResults();
      auto fused = b.create<scf::ForOp>(
          first.getLoc(), first.getLowerBound(), first.getUpperBound(),
          first.getStep(), inits,
          [&](OpBuilder &nb, Location nloc, Value iv, ValueRange args) {
            IRMapping map1, map2;
            map1.map(first.getInductionVar(), iv);
            for (unsigned i = 0; i < n1; ++i)
              map1.map(first.getRegionIterArgs()[i], args[i]);
            map2.map(second.getInductionVar(), iv);
            for (unsigned i = 0; i < n2; ++i)
              map2.map(second.getRegionIterArgs()[i], args[n1 + i]);
            for (Operation &op : first.getBody()->without_terminator())
              nb.clone(op, map1);
            for (Operation &op : second.getBody()->without_terminator())
              nb.clone(op, map2);
            SmallVector<Value> yielded;
            for (Value y : first.getBody()->getTerminator()->getOperands())
              yielded.push_back(map1.lookupOrDefault(y));
            for (Value y : second.getBody()->getTerminator()->getOperands())
              yielded.push_back(map2.lookupOrDefault(y));
            nb.create<scf::YieldOp>(nloc, yielded);
          });
      fused->setAttr("kir.reassociate", b.getUnitAttr());
      if (first->hasAttr("kir.permutable_reduction") && second->hasAttr("kir.permutable_reduction"))
        fused->setAttr("kir.permutable_reduction", b.getUnitAttr());
      deduplicateReadOnlyPrefix(*fused.getBody(),
                                fused.getBody()->getTerminator());
      for (unsigned i = 0; i < n1; ++i)
        first.getResult(i).replaceAllUsesWith(fused.getResult(i));
      for (unsigned i = 0; i < n2; ++i)
        second.getResult(i).replaceAllUsesWith(fused.getResult(n1 + i));
      second.erase();
      first.erase();
      changed = true;
    }
  }
}
// A computed matrix column can be packed before traversing independent
// output rows. Keep the conversion in the pack and the original multiply,
// accumulator type and evaluation order in the consumer.
void packInvariantColumn(func::FuncOp fn, const CallFacts &facts,
                         const RowMachine &machine) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 2)
    return;
  auto stores = body.getOps<memref::StoreOp>();
  auto folds = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(stores) || !llvm::hasSingleElement(folds))
    return;
  auto write = *stores.begin();
  auto fold = *folds.begin();
  Value m = body.getArgument(0), k = fold.getInductionVar();
  if (!llvm::equal(write.getIndices(), body.getArguments()) ||
      !matchPattern(fold.getLowerBound(), m_Zero()) ||
      !matchPattern(fold.getStep(), m_One()) || fold.getNumResults() != 1)
    return;
  auto shape = facts.shapeOf(write.getMemref());
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || !llvm::equal(axes.asArrayRef(), ArrayRef<int64_t>{0, 1}) ||
      space.getOperand(0) != write.getMemref() || space.getOperand(1) != write.getMemref())
    return;
  APInt depth;
  if (!shape || shape->size() != 2 ||
      (*shape)[1].getAsInteger().value_or(0) < facts.participants ||
      (*shape)[0].getAsInteger().value_or(0) < 2 ||
      !matchPattern(fold.getUpperBound(), m_ConstantInt(&depth)) ||
      !depth.isStrictlyPositive())
    return;
  auto group = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  };
  auto dst = group(write.getMemref());
  if (!dst || *dst < 0 ||
      body.walk([&](Operation *op) {
        if (auto read = dyn_cast<memref::LoadOp>(op)) {
          auto g = group(read.getMemref());
          return g && *g >= 0 && g != dst ? WalkResult::advance() : WalkResult::interrupt();
        }
        return op == write || op == fold || op->hasTrait<OpTrait::IsTerminator>() ||
                       (!op->getNumRegions() && isMemoryEffectFree(op))
                   ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return;
  auto sum = fold.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!sum || !llvm::is_contained(sum.getOperands(), fold.getRegionIterArgs()[0]))
    return;
  auto product = sum.getOperand(sum.getLhs() == fold.getRegionIterArgs()[0] ? 1 : 0)
                     .getDefiningOp<arith::MulFOp>();
  if (!product)
    return;
  for (unsigned side : {0u, 1u}) {
    Value activation = product.getOperand(side);
    if (auto cv = activation.getDefiningOp<arith::ExtFOp>())
      activation = cv.getIn();
    auto lhs = activation.getDefiningOp<memref::LoadOp>();
    if (!lhs || !llvm::equal(lhs.getIndices(), SmallVector<Value>{m, k}))
      continue;
    Value rhs = product.getOperand(1 - side);
    auto widen = rhs.getDefiningOp<arith::ExtFOp>();
    if (widen && widen->getBlock() == fold.getBody())
      rhs = widen.getIn();
    else
      widen = nullptr;
    DenseSet<Operation *> slice;
    unsigned loads = 0;
    auto collect = [&](auto &&self, Value v) -> bool {
      if (v == m || v == fold.getRegionIterArgs()[0]) return false;
      auto *def = v.getDefiningOp();
      if (!def || !slice.insert(def).second) return true;
      loads += isa<memref::LoadOp>(def);
      return !def->getNumRegions() && llvm::all_of(def->getOperands(),
            [&](Value input) { return self(self, input); });
    };
    if (!collect(collect, rhs) || loads < 2)
      continue;
    auto width = rhs.getType().getIntOrFloatBitWidth() / 8;
    int64_t budget = machine.l1CacheBytes;
    if (machine.ownerStackBytes)
      budget = std::min(budget, machine.ownerStackBytes);
    if (!width || budget <= 0 || depth.getZExtValue() > uint64_t(budget / width))
      return;
    Location loc = fold.getLoc();
    int64_t depthVal = depth.getSExtValue();
    int64_t allocElems = depthVal;
    if ((allocElems * width) % 2048 == 0 && 64 % width == 0)
      allocElems += 64 / width;
    int64_t l1Budget = machine.l1CacheBytes ? (machine.l1CacheBytes * 3) / 4
                                            : budget;
    if (machine.ownerStackBytes)
      l1Budget = std::min(l1Budget, machine.ownerStackBytes);
    int64_t maxCols = std::min<int64_t>(
        std::max<int64_t>(1, machine.packedOwners),
        std::max<int64_t>(1, l1Budget / (allocElems * width)));
    int64_t colBatch = llvm::bit_floor(static_cast<uint64_t>(maxCols));
    int64_t totalRows = *(*shape)[0].getAsInteger();
    Operation *cvOp = activation != product.getOperand(side)
                          ? product.getOperand(side).getDefiningOp()
                          : nullptr;
    bool exactDotBody = llvm::all_of(
        fold.getBody()->without_terminator(), [&](Operation &op) {
          return slice.contains(&op) || &op == lhs.getOperation() ||
                 &op == cvOp || &op == widen.getOperation() ||
                 &op == product.getOperation() || &op == sum.getOperation();
        });
    int64_t rowTile = 1;
    if (exactDotBody && machine.ownerRegisters > 0) {
      for (int64_t cand : {4, 2}) {
        if (cand <= totalRows &&
            cand * colBatch + cand + colBatch + 2 <= machine.ownerRegisters) {
          rowTile = cand;
          break;
        }
      }
    }

    SmallVector<Operation *> original;
    for (auto &op : body.without_terminator()) original.push_back(&op);
    OpBuilder b(body.getTerminator());
    auto buffer = b.create<memref::AllocaOp>(loc, MemRefType::get(
        {allocElems}, rhs.getType()));
    buffer->setAttr("cpu.packed_column", b.getUnitAttr());
    auto zero = b.create<arith::ConstantIndexOp>(loc, 0);
    auto one = b.create<arith::ConstantIndexOp>(loc, 1);
    auto end = b.create<arith::ConstantIndexOp>(loc, depthVal);
    auto pack = b.create<scf::ForOp>(loc, zero, end, one);
    IRMapping map;
    map.map(k, pack.getInductionVar());
    for (auto *op : original)
      if (slice.contains(op)) op->moveBefore(pack);
    b.setInsertionPoint(pack.getBody()->getTerminator());
    for (auto &op : fold.getBody()->without_terminator())
      if (slice.contains(&op)) b.clone(op, map);
    b.create<memref::StoreOp>(loc, map.lookupOrDefault(rhs), buffer,
                             ValueRange{pack.getInductionVar()});
    b.setInsertionPointAfter(pack);
    if (rowTile == 1) {
      auto rows = b.create<arith::ConstantIndexOp>(loc, totalRows);
      auto consume = b.create<scf::ForOp>(loc, zero, rows, one);
      for (auto *op : original)
        if (!slice.contains(op)) op->moveBefore(consume.getBody()->getTerminator());
      Operation *consumer = widen ? widen.getOperation() : product.getOperation();
      b.setInsertionPoint(consumer);
      Value packed = b.create<memref::LoadOp>(loc, buffer, ValueRange{k});
      consumer->setOperand(widen ? 0 : 1 - side, packed);
      SmallVector<Operation *> packedOps;
      for (auto &op : fold.getBody()->without_terminator())
        if (slice.contains(&op)) packedOps.push_back(&op);
      for (auto *op : llvm::reverse(packedOps))
        if (op->use_empty()) op->erase();
      m.replaceAllUsesWith(consume.getInductionVar());
    } else {
      SmallVector<Operation *> preFold, postFold;
      bool seenFold = false;
      for (auto *op : original) {
        if (slice.contains(op))
          continue;
        if (op == fold.getOperation()) {
          seenFold = true;
          continue;
        }
        (seenFold ? postFold : preFold).push_back(op);
      }
      Value carryArg = fold.getRegionIterArgs()[0];
      Value otherTerm = sum.getLhs() == carryArg ? sum.getRhs() : sum.getLhs();
      auto emitConsume = [&](Value lb, Value ub, int64_t tile) {
        OpBuilder::InsertionGuard guard(b);
        auto stepVal = b.create<arith::ConstantIndexOp>(loc, tile);
        auto consume = b.create<scf::ForOp>(loc, lb, ub, stepVal);
        b.setInsertionPoint(consume.getBody()->getTerminator());
        SmallVector<Value, 4> rowCoords{consume.getInductionVar()};
        for (int64_t r = 1; r < tile; ++r)
          rowCoords.push_back(b.create<arith::AddIOp>(
              loc, consume.getInductionVar(),
              b.create<arith::ConstantIndexOp>(loc, r)));
        SmallVector<IRMapping, 4> rowMaps(tile);
        SmallVector<Value, 4> inits;
        for (int64_t r = 0; r < tile; ++r) {
          rowMaps[r].map(m, rowCoords[r]);
          for (Operation *op : preFold)
            b.clone(*op, rowMaps[r]);
          inits.push_back(rowMaps[r].lookupOrDefault(fold.getInitArgs()[0]));
        }
        auto tiledFold = b.create<scf::ForOp>(
            loc, rowMaps[0].lookupOrDefault(fold.getLowerBound()),
            rowMaps[0].lookupOrDefault(fold.getUpperBound()),
            rowMaps[0].lookupOrDefault(fold.getStep()), inits,
            [&](OpBuilder &fb, Location, Value iv, ValueRange iterArgs) {
              Value packedVal =
                  fb.create<memref::LoadOp>(loc, buffer, ValueRange{iv});
              if (widen) {
                IRMapping wm;
                wm.map(widen.getIn(), packedVal);
                packedVal = fb.clone(*widen, wm)->getResult(0);
              }
              SmallVector<Value, 4> yields;
              for (int64_t r = 0; r < tile; ++r) {
                IRMapping fm = rowMaps[r];
                fm.map(k, iv);
                fm.map(carryArg, iterArgs[r]);
                Value lhsVal = fb.clone(*lhs.getOperation(), fm)->getResult(0);
                fm.map(lhs.getResult(), lhsVal);
                Value actVal = lhsVal;
                if (cvOp) {
                  actVal = fb.clone(*cvOp, fm)->getResult(0);
                  fm.map(cvOp->getResult(0), actVal);
                }
                fm.map(product.getOperand(side), actVal);
                fm.map(product.getOperand(1 - side), packedVal);
                Value prodVal =
                    fb.clone(*product.getOperation(), fm)->getResult(0);
                fm.map(otherTerm, prodVal);
                Value sumVal = fb.clone(*sum.getOperation(), fm)->getResult(0);
                yields.push_back(sumVal);
              }
              fb.create<scf::YieldOp>(loc, yields);
            });
        tiledFold->setAttrs(fold->getAttrs());
        for (int64_t r = 0; r < tile; ++r) {
          rowMaps[r].map(fold.getResult(0), tiledFold.getResult(r));
          for (Operation *op : postFold)
            b.clone(*op, rowMaps[r]);
        }
      };
      int64_t fullRows = (totalRows / rowTile) * rowTile;
      if (fullRows > 0)
        emitConsume(zero, b.create<arith::ConstantIndexOp>(loc, fullRows),
                    rowTile);
      if (fullRows < totalRows)
        emitConsume(b.create<arith::ConstantIndexOp>(loc, fullRows),
                    b.create<arith::ConstantIndexOp>(loc, totalRows), 1);
      for (Operation *op : llvm::reverse(postFold))
        op->erase();
      fold.erase();
      for (Operation *op : llvm::reverse(preFold))
        if (op->use_empty())
          op->erase();
    }
    body.eraseArgument(0);
    space.eraseOperand(0);
    space.setAttr("axes", b.getDenseI64ArrayAttr(axes.asArrayRef().drop_front()));
    return;
  }
}
std::optional<int64_t> aliasClass(func::FuncOp fn, const CallFacts &facts, Value v) {
  auto a = dyn_cast<BlockArgument>(v);
  if (!a || a.getOwner() != &fn.front() || a.getArgNumber() >= facts.arguments.size())
    return {};
  auto *desc = facts.arguments[a.getArgNumber()].getAsObject();
  auto id = desc ? desc->getInteger("alias_group") : std::nullopt;
  return id && *id >= 0 ? id : std::nullopt;
}

// A slice [i*w, (i+1)*w) has a fixed extent even when shape lowering
// materializes max(0, end-start). Do not apply this to clipped slices.
void recoverWidths(Operation &space) {
  IRRewriter rw(space.getContext());
  space.walk([&](arith::MaxSIOp limit) {
    if (!limit.getType().isIndex() || !matchPattern(limit.getRhs(), m_Zero()))
      return;
    auto span = limit.getLhs().getDefiningOp<arith::SubIOp>();
    if (!span)
      return;
    auto first = span.getRhs().getDefiningOp<arith::MulIOp>();
    auto last = span.getLhs().getDefiningOp<arith::MulIOp>();
    if (!first || !last || first.getRhs() != last.getRhs())
      return;
    auto next = last.getLhs().getDefiningOp<arith::AddIOp>();
    auto width = getConstantIntValue(first.getRhs());
    if (!next || next.getLhs() != first.getLhs() ||
        !matchPattern(next.getRhs(), m_One()) || !width || *width < 1)
      return;
    rw.replaceOp(limit, first.getRhs());
  });
}

// A shared reduction destination may force a parallel nest onto a single
// owner. Keep its serial dimension in the original order, and distribute
// only a different axis recoverable by integer division on every write.
bool distributeTiledAxis(func::FuncOp fn, const CallFacts &facts, Operation &space,
                         scf::IfOp guard, scf::ForOp serial, Value owner) {
  auto loops = serial.getBody()->getOps<scf::ForOp>();
  if (!serial->hasAttr("kir.parallel_axis") || !llvm::hasSingleElement(loops) ||
      !llvm::hasSingleElement(serial.getBody()->without_terminator()))
    return false;
  auto group = *loops.begin();
  auto origin = group->getAttrOfType<DenseI64ArrayAttr>("kir.parallel_axis");
  auto count = getConstantIntValue(group.getUpperBound());
  if (!origin || origin.size() != 2 || origin[0] < 0 || origin[1] < 0 ||
      size_t(origin[0]) >= fn.getNumArguments() || !count || *count <= 1 ||
      *count > INT32_MAX || group.getNumResults() || group->hasAttr("kir.sequential_state") ||
      !matchPattern(group.getStep(), m_One()) || !matchPattern(group.getLowerBound(), m_Zero()))
    return false;
  Value base = fn.getArgument(origin[0]);
  auto *shape = facts.shapeOf(base);
  if (!shape || size_t(origin[1]) >= shape->size() || (*shape)[origin[1]].getAsInteger() != count)
    return false;
  DenseMap<int64_t, memref::StoreOp> writes;
  SmallVector<memref::LoadOp> reads;
  SmallVector<arith::AddIOp> reversed;
  auto tiled = [&](memref::StoreOp store) {
    auto arg = cast<BlockArgument>(store.getMemRef());
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    auto *dims = info->getArray("shape"), *steps = info->getArray("strides");
    if (!dims || !steps || dims->size() != store.getIndices().size() ||
        dims->size() != steps->size() || fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      return false;
    int64_t pitch = 1;
    bool proved = false;
    for (size_t i = dims->size(); i-- > 0;) {
      auto n = (*dims)[i].getAsInteger().value_or(0);
      if (n <= 0 || (*steps)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, n, &pitch))
        return false;
      auto add = store.getIndices()[i].getDefiningOp<arith::AddIOp>();
      if (!add || n % *count)
        continue;
      for (unsigned side : {0u, 1u}) {
        auto product = add->getOperand(side).getDefiningOp<arith::MulIOp>();
        auto lane = dyn_cast<BlockArgument>(add->getOperand(1-side));
        if (!product || product.getLhs() != group.getInductionVar() || !lane ||
            getConstantIntValue(product.getRhs()) != n / *count)
          continue;
        auto range = dyn_cast<scf::ForOp>(lane.getOwner()->getParentOp());
        if (!range || lane != range.getInductionVar() ||
            !matchPattern(range.getLowerBound(), m_Zero()) ||
            !matchPattern(range.getStep(), m_One()) ||
            getConstantIntValue(range.getUpperBound()) != n / *count)
          continue;
        if (side)
          reversed.push_back(add);
        proved = true;
      }
    }
    return proved;
  };
  if (group.walk([&](Operation *op) {
        if (auto write = dyn_cast<memref::StoreOp>(op)) {
          auto id = aliasClass(fn, facts, write.getMemRef());
          if (!id || !writes.try_emplace(*id, write).second || !tiled(write))
            return WalkResult::interrupt();
        } else if (auto read = dyn_cast<memref::LoadOp>(op))
          reads.push_back(read);
        else if (!isa<scf::ForOp, scf::YieldOp>(op) &&
                 (op->getNumRegions() || !isMemoryEffectFree(op)))
          return WalkResult::interrupt();
        return WalkResult::advance();
      }).wasInterrupted() || writes.empty())
    return false;
  for (auto read : reads) {
    auto id = aliasClass(fn, facts, read.getMemRef());
    if (!id)
      return false;
    if (auto write = writes.lookup(*id);
        write && (write.getMemRef() != read.getMemRef() ||
                  !llvm::equal(read.getIndices(), write.getIndices())))
      return false;
  }
  for (auto add : reversed)
    add->setOperands(ValueRange{add.getRhs(), add.getLhs()});
  group.getInductionVar().replaceAllUsesWith(owner);
  for (auto &op : llvm::make_early_inc_range(group.getBody()->without_terminator()))
    op.moveBefore(group);
  group.erase();
  auto cmp = guard.getCondition().getDefiningOp<arith::CmpIOp>();
  for (auto &op : llvm::make_early_inc_range(guard.thenBlock()->without_terminator()))
    op.moveBefore(guard);
  guard.erase();
  cmp.erase();
  Builder b(fn.getContext());
  space.setOperand(0, base);
  space.setAttr("axes", b.getDenseI64ArrayAttr({origin[1]}));
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(origin[0]));
  return true;
}

// A full-domain store can arrive as a single guarded owner executing
// every row. Recover the independent row basis without changing the
// sequence of any operations within a row.
void distributeRows(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 1 || space.hasAttr("cpu.explicit_owner_group") ||
      space.hasAttr("cpu.resident_columns") || space.hasAttr("cpu.grain"))
    return;
  Value owner = body.getArgument(0);
  auto guards = body.getOps<scf::IfOp>();
  if (!owner.hasOneUse() || !llvm::hasSingleElement(guards))
    return;
  auto guard = *guards.begin();
  auto cmp = guard.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp || !guard.getCondition().hasOneUse() || guard.getNumResults() ||
      !guard.getElseRegion().empty() || cmp.getPredicate() != arith::CmpIPredicate::eq ||
      cmp.getLhs() != owner || !matchPattern(cmp.getRhs(), m_Zero()))
    return;
  for (auto &op : body.without_terminator())
    if (&op != guard && &op != cmp && !isa<arith::ConstantOp>(op))
      return;
  auto rows = guard.thenBlock()->getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(rows))
    return;
  auto loop = *rows.begin();
  auto n = getConstantIntValue(loop.getUpperBound());
  if (!n || *n < 2 || *n > INT32_MAX || kir::ownerCount(&space, facts) <= 0 ||
      !matchPattern(loop.getStep(), m_One()) || !matchPattern(loop.getLowerBound(), m_Zero()) ||
      loop.getNumResults() || loop->hasAttr("kir.sequential_state"))
    return;
  for (auto &op : guard.thenBlock()->without_terminator())
    if (&op != loop && !isa<arith::ConstantOp>(op))
      return;
  if (distributeTiledAxis(fn, facts, space, guard, loop, owner))
    return;
  // Both a row reduction and a whole rectangular map may have a single
  // guarded owner. Never move a second publication, a partially covered
  // dimension, or an aliased read across the recovered row boundary.
  memref::StoreOp store;
  if (loop.walk([&](memref::StoreOp op) {
        if (store)
          return WalkResult::interrupt();
        store = op;
        return WalkResult::advance();
      }).wasInterrupted() || !store)
    return;
  auto dst = store.getMemRef();
  auto id = aliasClass(fn, facts, dst);
  auto indices = store.getIndices();
  if (!id || indices.empty() || indices.size() > 2 ||
      indices[0] != loop.getInductionVar() ||
      fn.getArgAttr(cast<BlockArgument>(dst).getArgNumber(), "kir.indexing"))
    return;
  auto *meta = facts.arguments[cast<BlockArgument>(dst).getArgNumber()].getAsObject();
  auto *shape = meta->getArray("shape"), *strides = meta->getArray("strides");
  if (!shape || shape->size() != indices.size() || (*shape)[0].getAsInteger() != *n ||
      !strides || strides->size() != indices.size() || strides->back().getAsInteger() != 1)
    return;
  if (indices.size() == 1) {
    if (store->getBlock() != loop.getBody())
      return;
  } else {
    auto cols = dyn_cast<scf::ForOp>(store->getParentOp());
    auto width = (*shape)[1].getAsInteger().value_or(0);
    auto pitch = (*strides)[0].getAsInteger().value_or(0);
    if (!cols || cols->getBlock() != loop.getBody() || indices[1] != cols.getInductionVar() ||
        cols.getNumResults() || cols->hasAttr("kir.sequential_state") ||
        !matchPattern(cols.getLowerBound(), m_Zero()) || !matchPattern(cols.getStep(), m_One()) ||
        getConstantIntValue(cols.getUpperBound()) != width ||
        width <= 0 || pitch < width || pitch > INT64_MAX / *n)
      return;
  }
  if (loop.walk([&](Operation *op) {
        if (auto read = dyn_cast<memref::LoadOp>(op)) {
          auto src = aliasClass(fn, facts, read.getMemRef());
          return src && src != id ? WalkResult::advance() : WalkResult::interrupt();
        }
        return op == store || isa<scf::ForOp, scf::YieldOp>(op) ||
                       (!op->getNumRegions() && isMemoryEffectFree(op))
                   ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return;
  loop.getInductionVar().replaceAllUsesWith(owner);
  for (auto &op : llvm::make_early_inc_range(guard.thenBlock()->without_terminator())) {
    if (&op != loop)
      op.moveBefore(guard);
    else
      for (auto &rowOp : llvm::make_early_inc_range(loop.getBody()->without_terminator()))
        rowOp.moveBefore(guard);
  }
  guard.erase();
  cmp.erase();
  // The placeholder grid may have been chosen from the contracted
  // dimension. Bind the recovered domain to the proved free axis.
  Builder attrs(fn.getContext());
  space.setOperand(0, dst);
  space.setAttr("axes", attrs.getDenseI64ArrayAttr({0}));
  fn->setAttr("kir.domain_arg", attrs.getI64IntegerAttr(cast<BlockArgument>(dst).getArgNumber()));
}

// Reuse a uniform indirect row address across adjacent output elements.
// A read of the destination must be the same point, never a neighbor
// or a second aliased view. A nontrivial write guard remains intact.
void groupDisjointColumns(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  IRRewriter rw(fn.getContext());
  space.walk<WalkOrder::PostOrder>([&](scf::IfOp guard) {
    if (!guard.getElseRegion().empty() || guard.getNumResults() ||
        !matchPattern(guard.getCondition(), m_One()))
      return;
    auto stores = guard.thenBlock()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(stores) || !(*stores.begin())->hasAttr("kir.disjoint_write"))
      return;
    rw.eraseOp(guard.thenBlock()->getTerminator());
    rw.inlineBlockBefore(guard.thenBlock(), guard);
    rw.eraseOp(guard);
  });
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || axes.size() != body.getNumArguments() || axes.size() < 2 ||
      space.hasAttr("cpu.grain") || space.hasAttr("cpu.explicit_owner_group") ||
      space.hasAttr("cpu.resident_columns"))
    return;
  unsigned last = axes.size() - 1;
  auto *shape = facts.shapeOf(space.getOperand(last));
  if (!shape || axes[last] < 0 || size_t(axes[last]) >= shape->size())
    return;
  int64_t extent = (*shape)[axes[last]].getAsInteger().value_or(0);
  if (extent <= 1 || kir::ownerCount(&space, facts) / extent < facts.participants)
    return;
  Value col = body.getArgument(last);
  auto stores = body.getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores))
    return;
  auto store = *stores.begin();
  auto dst = aliasClass(fn, facts, store.getMemRef());
  if (!dst || store.getIndices().empty() || store.getIndices().back() != col)
    return;
  // A short trailing axis can still form a useful rectangle with its
  // neighbor. Keep at least a worker's worth of independent outer owners.
  bool rectangle = extent < 16;
  int64_t height = 1;
  if (rectangle && (last < 2 || store->hasAttr("kir.disjoint_write")))
    return;
  if (!store->hasAttrOfType<UnitAttr>("kir.disjoint_write")) {
    // Whole-domain assignments use ordinary stores. A dense destination
    // indexed by the free coordinates in order witnesses injectivity even
    // without the explicit scatter promise. Broadcast *reads* are checked
    // separately below and may be reused for the whole row.
    auto arg = cast<BlockArgument>(store.getMemRef());
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    auto *dims = info->getArray("shape"), *steps = info->getArray("strides");
    if (!dims || !steps || dims->size() != axes.size() || steps->size() != axes.size() ||
        !llvm::equal(store.getIndices(), body.getArguments()) ||
        fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      return;
    int64_t pitch = 1;
    for (size_t i = dims->size(); i-- > 0;) {
      auto n = (*dims)[i].getAsInteger().value_or(0);
      auto *origin = facts.shapeOf(space.getOperand(i));
      if (!origin || axes[i] < 0 || size_t(axes[i]) >= origin->size() ||
          (*origin)[axes[i]].getAsInteger() != n || n <= 0 ||
          (*steps)[i].getAsInteger() != pitch || __builtin_mul_overflow(pitch, n, &pitch))
        return;
      if (rectangle && i == last - 1) {
        height = n;
        if (height < 2 || pitch < 16 || pitch > 256 ||
            kir::ownerCount(&space, facts) / pitch < facts.participants)
          return;
      }
    }
  }
  DenseSet<Value> varying{col};
  DenseSet<Value> rowValues;
  if (rectangle)
    rowValues.insert(body.getArgument(last - 1));
  SmallVector<Operation *> points, rows;
  bool invariantRead = false;
  for (auto &op : body.without_terminator()) {
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto src = aliasClass(fn, facts, read.getMemRef());
      if (!src || (src == dst && (read.getMemRef() != store.getMemRef() ||
                                 !llvm::equal(read.getIndices(), store.getIndices()))))
        return;
    } else if (&op != store && (op.getNumRegions() || !isMemoryEffectFree(&op)))
      return;
    if (llvm::any_of(op.getOperands(), [&](Value v) { return varying.contains(v); })) {
      varying.insert(op.getResults().begin(), op.getResults().end());
      points.push_back(&op);
    } else if (rectangle && llvm::any_of(op.getOperands(), [&](Value v) { return rowValues.contains(v); })) {
      rowValues.insert(op.getResults().begin(), op.getResults().end());
      rows.push_back(&op);
    } else if (isa<memref::LoadOp>(op))
      invariantRead = true;
  }
  if ((rectangle && !invariantRead) ||
      llvm::any_of(store.getIndices().drop_back(), [&](Value v) { return varying.contains(v); }))
    return;
  rw.setInsertionPoint(body.getTerminator());
  auto loc = store.getLoc();
  auto lower = rw.create<arith::ConstantIndexOp>(loc, 0);
  auto upper = rw.create<arith::ConstantIndexOp>(loc, extent);
  auto step = rw.create<arith::ConstantIndexOp>(loc, 1);
  if (rectangle) {
    auto count = rw.create<arith::ConstantIndexOp>(loc, height);
    auto outer = rw.create<scf::ForOp>(loc, lower, count, step);
    body.getArgument(last - 1).replaceAllUsesWith(outer.getInductionVar());
    for (auto *op : rows)
      op->moveBefore(outer.getBody()->getTerminator());
    rw.setInsertionPoint(outer.getBody()->getTerminator());
  }
  auto loop = rw.create<scf::ForOp>(loc, lower, upper, step);
  col.replaceAllUsesWith(loop.getInductionVar());
  for (auto *op : points)
    op->moveBefore(loop.getBody()->getTerminator());
  unsigned removed = rectangle ? 2 : 1;
  body.eraseArguments(last + 1 - removed, removed);
  space.eraseOperands(last + 1 - removed, removed);
  space.setAttr("axes", rw.getDenseI64ArrayAttr(axes.asArrayRef().drop_back(removed)));
}

// Scalar owner formation can rematerialize a whole reduction for each
// element in its epilogue. Distribute rows to workers and run only the
// dependent scalar epilogue in the member loop. No reduction is reordered.
void shareReductions(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() < 2)
    return;
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  unsigned last = body.getNumArguments() - 1;
  auto *shape = facts.shapeOf(space.getOperand(last));
  if (!axes || !shape || axes[last] < 0 || size_t(axes[last]) >= shape->size())
    return;
  int64_t members = (*shape)[axes[last]].getAsInteger().value_or(0);
  if (members < 2 ||
      kir::ownerCount(&space, facts) / members < facts.participants)
    return;

  llvm::DenseSet<int64_t> reads, writes;
  auto record = [&](Value view, llvm::DenseSet<int64_t> &groups) {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return false;
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = desc ? desc->getInteger("alias_group") : std::nullopt;
    if (!group || *group < 0)
      return false;
    groups.insert(*group);
    return true;
  };
  DenseSet<Value> varying{body.getArgument(last)};
  SmallVector<Operation *> epilogue;
  bool reduction = false;
  for (auto &op : body.without_terminator()) {
    bool varies = false;
    if (op.walk([&](Operation *inner) {
            varies |= llvm::any_of(inner->getOperands(), [&](Value v) {
              return varying.contains(v);
            });
            bool safe;
            if (auto read = dyn_cast<memref::LoadOp>(inner))
              safe = record(read.getMemref(), reads);
            else if (auto store = dyn_cast<memref::StoreOp>(inner))
              safe = inner == &op && record(store.getMemref(), writes) &&
                     llvm::is_contained(store.getIndices(),
                                        body.getArgument(last));
            else
              safe = isa<scf::ForOp, scf::YieldOp>(inner) ||
                     (!inner->getNumRegions() && isMemoryEffectFree(inner));
            return safe ? WalkResult::advance() : WalkResult::interrupt();
          }).wasInterrupted())
      return;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (varies)
        return;
      reduction |= loop.getNumRegionIterArgs() != 0;
    }
    if (varies) {
      varying.insert(op.getResults().begin(), op.getResults().end());
      epilogue.push_back(&op);
    }
  }
  if (!reduction || writes.empty() ||
      llvm::any_of(reads, [&](int64_t g) { return writes.contains(g); }))
    return;

  OpBuilder b(body.getTerminator());
  auto loc = space.getLoc();
  auto constant = [&](int64_t i) {
    return b.create<arith::ConstantIndexOp>(loc, i);
  };
  Value zero = constant(0), upper = constant(members), one = constant(1);
  auto loop = b.create<scf::ForOp>(loc, zero, upper, one);
  body.getArgument(last).replaceAllUsesWith(loop.getInductionVar());
  for (auto *op : epilogue)
    op->moveBefore(loop.getBody()->getTerminator());
  body.eraseArgument(last);
  space.eraseOperand(last);
  space.setAttr("axes", b.getDenseI64ArrayAttr(axes.asArrayRef().drop_back()));
}

// If a whole coordinate reuses expensive scalar maps, keep the guard
// around the computation and move only the varying pointwise operations
// into a local loop. Require a disjoint publication and independent inputs.
void shareInvariantMaps(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || axes.size() != body.getNumArguments() || axes.size() < 2 ||
      body.without_terminator().empty())
    return;
  auto guard = dyn_cast<scf::IfOp>(body.getTerminator()->getPrevNode());
  if (!guard || guard.getNumResults() || !guard.getElseRegion().empty())
    return;
  auto &points = *guard.thenBlock();
  auto stores = points.getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores))
    return;
  auto store = *stores.begin();
  if (!store->hasAttrOfType<UnitAttr>("kir.disjoint_write"))
    return;
  auto group = [&](Value view) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  };
  auto written = group(store.getMemRef());
  if (!written || *written < 0)
    return;
  auto independent = [&](Operation &op) {
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto input = group(read.getMemRef());
      return input && *input >= 0 && *input != *written;
    }
    return !op.getNumRegions() && isMemoryEffectFree(&op);
  };
  for (auto &op : body.without_terminator())
    if (&op != guard.getOperation() && !independent(op))
      return;
  for (auto &op : points.without_terminator())
    if (&op != store.getOperation() && !independent(op))
      return;

  // Leave the unit-stride owner axis available for contiguous transfers.
  for (unsigned axis = 0; axis + 1 < axes.size(); ++axis) {
    auto iv = body.getArgument(axis);
    if (llvm::any_of(iv.getUsers(), [&](Operation *use) { return use->getBlock() != &points; }))
      continue;
    auto *shape = facts.shapeOf(space.getOperand(axis));
    if (!shape || axes[axis] < 0 || size_t(axes[axis]) >= shape->size())
      continue;
    auto count = (*shape)[axes[axis]].getAsInteger().value_or(0);
    if (count < 2 || kir::ownerCount(&space, facts) / count < facts.participants)
      continue;
    DenseSet<Value> varying{iv};
    SmallVector<Operation *> dependent;
    bool expensive = false;
    for (auto &op : points.without_terminator()) {
      if (llvm::any_of(op.getOperands(), [&](Value v) { return varying.contains(v); })) {
        varying.insert(op.getResults().begin(), op.getResults().end());
        dependent.push_back(&op);
      } else if (op.getName().getStringRef() == "kir.map") {
        auto code = op.getAttrOfType<StringAttr>("opcode");
        expensive |= code == "pow" || code == "cos" || code == "sin" ||
                     code == "exp" || code == "log";
      }
    }
    if (!expensive || !llvm::is_contained(dependent, store.getOperation()) ||
        !llvm::any_of(store.getIndices(), [&](Value v) { return varying.contains(v); }))
      continue;
    OpBuilder b(points.getTerminator());
    auto loc = guard.getLoc();
    auto zero = b.create<arith::ConstantIndexOp>(loc, 0);
    auto extent = b.create<arith::ConstantIndexOp>(loc, count);
    auto one = b.create<arith::ConstantIndexOp>(loc, 1);
    auto loop = b.create<scf::ForOp>(loc, zero, extent, one);
    iv.replaceAllUsesWith(loop.getInductionVar());
    for (auto *op : dependent)
      op->moveBefore(loop.getBody()->getTerminator());
    SmallVector<int64_t> remaining(axes.asArrayRef());
    remaining.erase(remaining.begin() + axis);
    body.eraseArgument(axis);
    space.eraseOperand(axis);
    space.setAttr("axes", b.getDenseI64ArrayAttr(remaining));
    return;
  }
}

struct InvariantRowsPass
    : PassWrapper<InvariantRowsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InvariantRowsPass)
  const CallFacts *facts;
  const RowMachine *machine;
  InvariantRowsPass(const CallFacts *facts, const RowMachine *machine) : facts(facts), machine(machine) {}
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (kir::orderedOwners(fn))
        recoverWidths(fn.front().front());
      if (machine)
        reusePublishedComponents(fn, *facts, *machine);
      fuseSiblingReassociateFolds(fn, *facts);
      distributeRows(fn, *facts);
      shareReductions(fn, *facts);
      shareInvariantMaps(fn, *facts);
      groupDisjointColumns(fn, *facts);
      if (machine) packInvariantColumn(fn, *facts, *machine);
    }
  }
};
} // namespace

void addInvariantRowsPass(OpPassManager &pm, const CallFacts *facts, const RowMachine *machine) {
  pm.addPass(std::make_unique<InvariantRowsPass>(facts, machine));
}
} // namespace intentdsl::cpu
