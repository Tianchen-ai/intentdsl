#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include <algorithm>
#include <optional>

namespace intentdsl::cpu {
using namespace mlir;

namespace {
void eraseDeadInBlock(Block &bb, RewriterBase &rw) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> candidates;
    for (Operation &op : bb.without_terminator())
      candidates.push_back(&op);
    for (Operation *op : llvm::reverse(candidates)) {
      if (!op->use_empty() || op->getNumRegions() != 0)
        continue;
      if (isMemoryEffectFree(op) || isa<memref::LoadOp, memref::DimOp>(op) ||
          op->getName().stripDialect() == "slice_read") {
        rw.eraseOp(op);
        changed = true;
      }
    }
  }
}

// Collapse a pure quantified comparison over an index progression. Signed
// inequalities are monotone on the closed hull. Equality instead tests
// membership, including the stride, and universality requires a singleton.
// Preserve the incoming truth value even for an empty interval.
void foldOrdinalPredicate(scf::ForOp loop, IRRewriter &rw) {
  if (loop.getNumResults() != 1 || !loop.getResult(0).getType().isInteger(1) ||
      !loop.getInductionVar().getType().isIndex())
    return;
  Value iv = loop.getInductionVar();
  int64_t offset = 0;
  auto *op = &loop.getBody()->front();
  if (auto add = dyn_cast<arith::AddIOp>(op)) {
    if (add.getLhs() != iv && add.getRhs() != iv)
      return;
    auto shift = getConstantIntValue(add.getLhs() == iv ? add.getRhs() : add.getLhs());
    if (!shift)
      return;
    offset = *shift;
    iv = add.getResult();
    op = op->getNextNode();
  }
  auto cmp = dyn_cast<arith::CmpIOp>(op);
  Operation *combine = loop.getYieldedValues()[0].getDefiningOp();
  if (!cmp || !combine || combine != cmp->getNextNode() ||
      combine->getNextNode() != loop.getBody()->getTerminator() ||
      !isa<arith::AndIOp, arith::OrIOp>(combine))
    return;
  Value carry = loop.getRegionIterArgs()[0];
  if (!((combine->getOperand(0) == carry && combine->getOperand(1) == cmp) ||
        (combine->getOperand(1) == carry && combine->getOperand(0) == cmp)))
    return;
  bool left = cmp.getLhs() == iv;
  Value bound = left ? cmp.getRhs() : cmp.getLhs();
  if ((!left && cmp.getRhs() != iv) || !loop.isDefinedOutsideOfLoop(bound))
    return;
  auto lo = getConstantIntValue(loop.getLowerBound());
  auto hi = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!lo || !hi || !step || *step <= 0)
    return;
  Value initial = loop.getInitArgs()[0];
  if (*lo >= *hi)
    return rw.replaceOp(loop, initial);
  int64_t last = *hi - 1 - ((__int128(*hi) - 1 - *lo) % *step);
  int64_t first;
  if (__builtin_add_overflow(*lo, offset, &first) ||
      __builtin_add_overflow(last, offset, &last))
    return;
  bool any = isa<arith::OrIOp>(combine);
  using P = arith::CmpIPredicate;
  auto pred = cmp.getPredicate();
  auto loc = cmp.getLoc();
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPoint(loop);
  auto test = [&](P p, Value a, Value b) -> Value {
    return rw.createOrFold<arith::CmpIOp>(loc, p, a, b);
  };
  auto bit = [&](bool x) -> Value { return rw.create<arith::ConstantIntOp>(loc, x, 1); };
  auto join = [&](Value a, Value b) -> Value {
    if (any)
      return rw.createOrFold<arith::OrIOp>(loc, a, b);
    return rw.createOrFold<arith::AndIOp>(loc, a, b);
  };
  Value result;
  if (pred == P::eq || pred == P::ne) {
    bool exists = any == (pred == P::eq);
    Value hit;
    if (!exists && last != first)
      hit = bit(false);
    else if (auto b = getConstantIntValue(bound))
      hit = bit(first <= *b && *b <= last && (__int128(*b) - first) % *step == 0);
    else if (last == first)
      hit = test(P::eq, bound, rw.create<arith::ConstantIndexOp>(loc, first));
    else if (*step == 1)
      hit = rw.createOrFold<arith::AndIOp>(loc,
          test(P::sge, bound, rw.create<arith::ConstantIndexOp>(loc, first)),
          test(P::sle, bound, rw.create<arith::ConstantIndexOp>(loc, last)));
    else
      return;
    result = pred == P::eq ? hit : rw.createOrFold<arith::XOrIOp>(loc, hit, bit(true));
  } else {
    if (pred != P::slt && pred != P::sle && pred != P::sgt && pred != P::sge)
      return;
    bool decreasing = left == (pred == P::slt || pred == P::sle);
    Value endpoint = rw.create<arith::ConstantIndexOp>(loc, any == decreasing ? first : last);
    result = left ? test(pred, endpoint, bound) : test(pred, bound, endpoint);
  }
  rw.replaceOp(loop, join(initial, result));
}

// The maximum of binary32 magnitudes is an integer maximum up to +inf.
// Above that code there are 2^23-1 positive i32 keys. As in the block
// projection of widened magnitudes, assign the largest key to the earliest
// NaN. Full FP32 inputs have no free payload bits, so replay just that one
// read in the exceptional arm. Never permute a floating first-NaN combiner.
void rankMagnitude(scf::ForOp loop, func::FuncOp fn, IRRewriter &rw) {
  auto n = getConstantIntValue(loop.getUpperBound());
  if (!n || *n < 16 || *n > 0x7fffff || loop.getNumResults() != 1 ||
      !loop.getResult(0).getType().isF32() ||
      !matchPattern(loop.getInitArgs().front(), m_NegInfFloat()) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      loop->hasAttr("kir.sequential_state") ||
      (loop->hasAttr("kir.reassociate") &&
       !loop->hasAttrOfType<UnitAttr>("kir.permutable_reduction")))
    return;
  auto isMap = [](Value v, StringRef op, unsigned arity) {
    Operation *d = v.getDefiningOp();
    return d && d->getName().getStringRef() == "kir.map" &&
           d->getNumOperands() == arity && d->getAttrOfType<StringAttr>("opcode") == op;
  };
  auto keepsNaN = [&](arith::SelectOp s, Value v) {
    return s && s.getTrueValue() == v && isMap(s.getCondition(), "isnan", 1) &&
           s.getCondition().getDefiningOp()->getOperand(0) == v;
  };
  auto *body = loop.getBody();
  Value old = loop.getRegionIterArgs().front();
  auto lhs = body->getTerminator()->getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!keepsNaN(lhs, old))
    return;
  auto rhs = lhs.getFalseValue().getDefiningOp<arith::SelectOp>();
  if (!rhs || !keepsNaN(rhs, rhs.getTrueValue()) ||
      !isMap(rhs.getFalseValue(), "maximum", 2))
    return;
  auto *peak = rhs.getFalseValue().getDefiningOp();
  Value term = rhs.getTrueValue();
  if (peak->getOperand(0) != old || peak->getOperand(1) != term ||
      !isMap(term, "abs", 1) || term.getDefiningOp()->getBlock() != body)
    return;
  // Replay must be deterministic, with the same input and no side effects.
  Value x = term.getDefiningOp()->getOperand(0);
  if (isMap(x, "cast", 1))
    x = x.getDefiningOp()->getOperand(0);
  auto load = x.getDefiningOp<memref::LoadOp>();
  if (!load || load->getBlock() != body || load.getIndices().empty() ||
      !isa<Float32Type, Float16Type, BFloat16Type>(x.getType()))
    return;
  auto arg = dyn_cast<BlockArgument>(load.getMemRef());
  if (!arg || arg.getOwner() != &fn.front())
    return;
  auto stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "cpu.strides");
  if (!stride || stride.size() != load.getIndices().size() || stride.asArrayRef().back() != 1)
    return;
  Value iv = loop.getInductionVar(), col = load.getIndices().back();
  auto add = col.getDefiningOp<arith::AddIOp>();
  if (col != iv && !(add && ((add.getLhs() == iv && loop.isDefinedOutsideOfLoop(add.getRhs())) ||
                             (add.getRhs() == iv && loop.isDefinedOutsideOfLoop(add.getLhs())))))
    return;
  if (!llvm::all_of(load.getIndices().drop_back(), [&](Value v) {
        return loop.isDefinedOutsideOfLoop(v);
      }))
    return;
  for (Operation &op : body->without_terminator()) {
    if (op.getNumRegions() || (&op != load && !isMemoryEffectFree(&op)) ||
        (!term.getDefiningOp()->isBeforeInBlock(&op) && llvm::is_contained(op.getOperands(), old)))
      return;
  }
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPoint(loop);
  auto loc = loop.getLoc();
  Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
  Value infinity = rw.create<arith::ConstantIntOp>(loc, 0x7f800000, 32);
  Value highest = rw.create<arith::ConstantIntOp>(loc, 0x7fffffff, 32);
  auto keys = rw.create<scf::ForOp>(loc, loop.getLowerBound(), loop.getUpperBound(),
                                    loop.getStep(), ValueRange{zero});
  keys->setAttr("cpu.magnitude_key", rw.getUnitAttr());
  auto sample = [&](Value index) {
    IRMapping map;
    map.map(iv, index);
    for (Operation &op : body->without_terminator()) {
      rw.clone(op, map);
      if (&op == term.getDefiningOp())
        break;
    }
    return map.lookup(term);
  };
  rw.setInsertionPointToStart(keys.getBody());
  Value value = sample(keys.getInductionVar());
  Value bits = rw.create<arith::BitcastOp>(loc, rw.getI32Type(), value);
  auto aboveInf = [&](Value word) {
    return rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, word, infinity);
  };
  Value pos = rw.create<arith::IndexCastOp>(loc, rw.getI32Type(), keys.getInductionVar());
  Value rank = rw.create<arith::SubIOp>(loc, highest, pos);
  Value key = rw.create<arith::SelectOp>(loc, aboveInf(bits), rank, bits);
  Value best = rw.create<arith::MaxSIOp>(loc, keys.getRegionIterArgs().front(), key);
  rw.create<scf::YieldOp>(loc, best);
  rw.setInsertionPointAfter(keys);
  Value winner = keys.getResult(0);
  auto recover = rw.create<scf::IfOp>(loc, TypeRange{rw.getF32Type()}, aboveInf(winner), true);
  rw.setInsertionPointToStart(recover.thenBlock());
  Value index = rw.create<arith::SubIOp>(loc, highest, winner);
  Value replay = sample(rw.create<arith::IndexCastOp>(loc, rw.getIndexType(), index));
  rw.create<scf::YieldOp>(loc, replay);
  rw.setInsertionPointToStart(recover.elseBlock());
  Value number = rw.create<arith::BitcastOp>(loc, rw.getF32Type(), winner);
  rw.create<scf::YieldOp>(loc, number);
  rw.replaceOp(loop, recover.getResults());
}

void canonicalizeOwnerSpace(Operation &space) {
  IRRewriter rw(space.getContext());
  space.walk([&](scf::ForOp loop) { foldOrdinalPredicate(loop, rw); });
  auto fn = space.getParentOfType<func::FuncOp>();
  Block &body = space.getRegion(0).front();
  auto cached = space.getAttrOfType<IntegerAttr>("cpu.score_cache");
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto batchAttr = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");

  auto staticIntRange =
      [&](auto &self, Value v,
          unsigned depth) -> std::optional<std::pair<int64_t, int64_t>> {
    if (!depth || !v || !v.getType().isIntOrIndex())
      return std::nullopt;
    if (auto c = getConstantIntValue(v))
      return std::pair<int64_t, int64_t>{*c, *c};
    if (auto ba = dyn_cast<BlockArgument>(v)) {
      if (ba.getOwner() == &body && fn) {
        auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
        if (axes && ba.getArgNumber() < axes.size() &&
            axes[ba.getArgNumber()] >= 0 &&
            ba.getArgNumber() < space.getNumOperands()) {
          if (auto view =
                  dyn_cast<BlockArgument>(space.getOperand(ba.getArgNumber()));
              view && view.getOwner() == &fn.front()) {
            if (auto sh = fn.getArgAttrOfType<DenseI64ArrayAttr>(
                    view.getArgNumber(), "cpu.shape");
                sh && size_t(axes[ba.getArgNumber()]) < sh.size()) {
              int64_t ext = sh[axes[ba.getArgNumber()]];
              if (innerAttr && int64_t(ba.getArgNumber()) == innerAttr.getInt())
                if (auto pitch =
                        space.getAttrOfType<IntegerAttr>("cpu.owner_pitch"))
                  ext = std::max(ext, pitch.getInt());
              if (ext > 0)
                return std::pair<int64_t, int64_t>{0, ext - 1};
            }
          }
        }
      } else if (auto lp = dyn_cast_or_null<scf::ForOp>(
                     ba.getOwner() ? ba.getOwner()->getParentOp() : nullptr);
                 lp && v == lp.getInductionVar()) {
        auto st = getConstantIntValue(lp.getStep());
        auto lo = self(self, lp.getLowerBound(), depth - 1);
        auto hi = self(self, lp.getUpperBound(), depth - 1);
        if (st && *st > 0 && lo && hi && lo->first < hi->second)
          return std::pair<int64_t, int64_t>{
              lo->first, std::max(lo->first, hi->second - 1)};
      }
      return std::nullopt;
    }
    Operation *def = v.getDefiningOp();
    if (!def)
      return std::nullopt;
    if (isa<arith::IndexCastOp, arith::ExtSIOp>(def)) {
      auto r = self(self, def->getOperand(0), depth - 1);
      if (!v.getType().isIndex() && r &&
          (!llvm::isIntN(v.getType().getIntOrFloatBitWidth(), r->first) ||
           !llvm::isIntN(v.getType().getIntOrFloatBitWidth(), r->second)))
        return std::nullopt;
      return r;
    }
    if (v.getType().isIndex() && isa<arith::AddIOp, arith::MulIOp>(def)) {
      auto a = self(self, def->getOperand(0), depth - 1);
      auto b = self(self, def->getOperand(1), depth - 1);
      if (!a || !b || a->first < 0 || b->first < 0)
        return std::nullopt;
      int64_t lo, hi;
      if (isa<arith::AddIOp>(def) ?
          llvm::AddOverflow(a->first, b->first, lo) || llvm::AddOverflow(a->second, b->second, hi) :
          llvm::MulOverflow(a->first, b->first, lo) || llvm::MulOverflow(a->second, b->second, hi))
        return std::nullopt;
      return std::pair<int64_t, int64_t>{lo, hi};
    }
    if (auto dim = dyn_cast<memref::DimOp>(def); dim && fn) {
      if (auto ax = dim.getConstantIndex())
        if (auto view = dyn_cast<BlockArgument>(dim.getSource());
            view && view.getOwner() == &fn.front())
          if (auto sh = fn.getArgAttrOfType<DenseI64ArrayAttr>(
                  view.getArgNumber(), "cpu.shape");
              sh && *ax >= 0 && size_t(*ax) < sh.size() && sh[*ax] >= 0)
            return std::pair<int64_t, int64_t>{sh[*ax], sh[*ax]};
    }
    if (auto sel = dyn_cast<arith::SelectOp>(def)) {
      auto a = self(self, sel.getTrueValue(), depth - 1);
      auto b = self(self, sel.getFalseValue(), depth - 1);
      if (a && b)
        return std::pair<int64_t, int64_t>{std::min(a->first, b->first),
                                           std::max(a->second, b->second)};
    }
    if (auto mn = dyn_cast<arith::MinSIOp>(def)) {
      auto a = self(self, mn.getLhs(), depth - 1);
      auto b = self(self, mn.getRhs(), depth - 1);
      if (a && b)
        return std::pair<int64_t, int64_t>{std::min(a->first, b->first),
                                           std::min(a->second, b->second)};
    }
    return std::nullopt;
  };
  // An entire owner interval can be in bounds even when the author
  // guarded each member. An incomplete final group retains both guards.
  space.walk<WalkOrder::PostOrder>([&](scf::IfOp branch) {
    auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        !cmp.getLhs().getType().isIndex())
      return;
    auto limit = getConstantIntValue(cmp.getRhs());
    auto span = staticIntRange(staticIntRange, cmp.getLhs(), 8);
    if (!limit || !span || span->second >= *limit)
      return;
    Block *taken = branch.thenBlock();
    auto *yield = taken->getTerminator();
    SmallVector<Value> results(yield->getOperands());
    rw.eraseOp(yield);
    rw.inlineBlockBefore(taken, branch);
    rw.replaceOp(branch, results);
  });
  if (fn && !fn->hasAttr("kir.strict_numerics") &&
      (!batchAttr || batchAttr.getInt() == 1) && !cached && !window)
    space.walk<WalkOrder::PostOrder>([&](scf::ForOp loop) {
      rankMagnitude(loop, fn, rw);
    });
  auto fitsExactF32Half = [&](Value v) -> bool {
    constexpr int64_t kExactHalf = 1LL << 23;
    auto r = staticIntRange(staticIntRange, v, 6);
    return r && r->first >= -kExactHalf && r->second <= kExactHalf;
  };

  auto isCommonVal = [&](Value v) -> bool {
    if (!batchAttr || batchAttr.getInt() <= 1)
      return false;
    if (auto ba = dyn_cast<BlockArgument>(v)) {
      if (ba.getOwner() == &body)
        return !innerAttr || int64_t(ba.getArgNumber()) != innerAttr.getInt();
      if (auto lp = dyn_cast<scf::ForOp>(ba.getOwner()->getParentOp()))
        return v == lp.getInductionVar();
      return true;
    }
    auto *def = v.getDefiningOp();
    return def && def->hasAttr("cpu.owner_common");
  };

  if (!cached && !window) {
    bool simplified = true;
    while (simplified) {
      simplified = false;
      space.walk([&](arith::SelectOp sel) {
        if (sel.getTrueValue() == sel.getFalseValue()) {
          rw.replaceOp(sel, sel.getTrueValue());
          simplified = true;
        }
      });
      SmallVector<scf::IfOp, 8> ifs;
      space.walk<WalkOrder::PostOrder>([&](scf::IfOp ifOp) {
        if (!ifOp.getElseRegion().empty() && ifOp.getNumResults() > 0)
          ifs.push_back(ifOp);
      });
      for (scf::IfOp ifOp : ifs) {
        auto *tTerm = ifOp.thenBlock()->getTerminator();
        auto *eTerm = ifOp.elseBlock()->getTerminator();
        SmallVector<unsigned, 8> keep;
        for (unsigned k = 0; k < ifOp.getNumResults(); ++k) {
          if (ifOp.getResult(k).use_empty()) {
            simplified = true;
            continue;
          }
          if (tTerm->getOperand(k) == eTerm->getOperand(k)) {
            ifOp.getResult(k).replaceAllUsesWith(tTerm->getOperand(k));
            simplified = true;
            continue;
          }
          keep.push_back(k);
        }
        if (keep.size() == ifOp.getNumResults())
          continue;
        SmallVector<Type, 4> newTys;
        SmallVector<Value, 4> tYields, eYields;
        for (unsigned k : keep) {
          newTys.push_back(ifOp.getResult(k).getType());
          tYields.push_back(tTerm->getOperand(k));
          eYields.push_back(eTerm->getOperand(k));
        }
        rw.setInsertionPoint(ifOp);
        auto newIf = rw.create<scf::IfOp>(ifOp.getLoc(), newTys,
                                          ifOp.getCondition(), true);
        newIf->setDiscardableAttrs(ifOp->getDiscardableAttrDictionary());
        auto moveBody = [&](Block *src, Block *dst, ArrayRef<Value> yVals) {
          if (dst->mightHaveTerminator())
            rw.eraseOp(dst->getTerminator());
          for (Operation &sub :
               llvm::make_early_inc_range(src->without_terminator()))
            sub.moveBefore(dst, dst->end());
          rw.setInsertionPointToEnd(dst);
          rw.create<scf::YieldOp>(ifOp.getLoc(), yVals);
        };
        moveBody(ifOp.thenBlock(), newIf.thenBlock(), tYields);
        moveBody(ifOp.elseBlock(), newIf.elseBlock(), eYields);
        for (auto [idx, k] : llvm::enumerate(keep))
          ifOp.getResult(k).replaceAllUsesWith(newIf.getResult(idx));
        rw.eraseOp(ifOp);
      }
      SmallVector<scf::ForOp, 8> loops;
      space.walk<WalkOrder::PostOrder>([&](scf::ForOp lp) {
        if (lp.getNumRegionIterArgs() > 0)
          loops.push_back(lp);
      });
      for (scf::ForOp lp : loops) {
        auto *term = lp.getBody()->getTerminator();
        SmallVector<unsigned, 8> keep;
        for (unsigned k = 0; k < lp.getNumRegionIterArgs(); ++k) {
          Value rArg = lp.getRegionIterArgs()[k];
          Value initV = lp.getInitArgs()[k];
          Value yVal = term->getOperand(k);
          if ((yVal == rArg && rArg.hasOneUse()) ||
              (yVal == initV && rArg.use_empty())) {
            lp.getResult(k).replaceAllUsesWith(initV);
            simplified = true;
            continue;
          }
          if (lp.getResult(k).use_empty() && rArg.use_empty()) {
            simplified = true;
            continue;
          }
          keep.push_back(k);
        }
        if (keep.size() == lp.getNumRegionIterArgs())
          continue;
        SmallVector<Value, 4> newInits, newYields;
        for (unsigned k : keep)
          newInits.push_back(lp.getInitArgs()[k]);
        rw.setInsertionPoint(lp);
        auto newLp = rw.create<scf::ForOp>(lp.getLoc(), lp.getLowerBound(),
                                           lp.getUpperBound(), lp.getStep(),
                                           newInits);
        newLp->setDiscardableAttrs(lp->getDiscardableAttrDictionary());
        Block *srcBb = lp.getBody();
        Block *dstBb = newLp.getBody();
        if (dstBb->mightHaveTerminator())
          rw.eraseOp(dstBb->getTerminator());
        lp.getInductionVar().replaceAllUsesWith(newLp.getInductionVar());
        for (auto [idx, k] : llvm::enumerate(keep))
          lp.getRegionIterArgs()[k].replaceAllUsesWith(
              newLp.getRegionIterArgs()[idx]);
        for (unsigned k : keep)
          newYields.push_back(term->getOperand(k));
        for (Operation &sub :
             llvm::make_early_inc_range(srcBb->without_terminator()))
          sub.moveBefore(dstBb, dstBb->end());
        rw.setInsertionPointToEnd(dstBb);
        rw.create<scf::YieldOp>(lp.getLoc(), newYields);
        for (auto [idx, k] : llvm::enumerate(keep))
          lp.getResult(k).replaceAllUsesWith(newLp.getResult(idx));
        rw.eraseOp(lp);
      }
    }

    auto isIvPlusZero = [](Value v, Value iv) {
      if (v == iv)
        return true;
      auto add = v.getDefiningOp<arith::AddIOp>();
      if (!add)
        return false;
      return (add.getLhs() == iv && getConstantIntValue(add.getRhs()) == 0) ||
             (add.getRhs() == iv && getConstantIntValue(add.getLhs()) == 0);
    };
    auto matchEqIvConst = [&](Value cond, Value iv, int64_t expected) {
      auto cmp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
        return false;
      return (isIvPlusZero(cmp.getLhs(), iv) &&
              getConstantIntValue(cmp.getRhs()) == expected) ||
             (isIvPlusZero(cmp.getRhs(), iv) &&
              getConstantIntValue(cmp.getLhs()) == expected);
    };
    space.walk<WalkOrder::PostOrder>([&](Block *blk) {
      bool changedBlk = true;
      while (changedBlk) {
        changedBlk = false;
        for (Operation &op : *blk) {
          auto prod = dyn_cast<scf::ForOp>(op);
          if (!prod)
            continue;
          auto cons = dyn_cast_or_null<scf::ForOp>(prod->getNextNode());
          if (!cons)
            continue;
          auto kOpt = getConstantIntValue(prod.getUpperBound());
          if (!kOpt || *kOpt < 1 ||
              getConstantIntValue(prod.getLowerBound()) != 0 ||
              getConstantIntValue(prod.getStep()) != 1 ||
              int64_t(prod.getNumRegionIterArgs()) != *kOpt ||
              getConstantIntValue(cons.getLowerBound()) != 0 ||
              getConstantIntValue(cons.getStep()) != 1 ||
              getConstantIntValue(cons.getUpperBound()) != *kOpt ||
              cons.getNumRegionIterArgs() != 1)
            continue;
          int64_t K = *kOpt;
          if (llvm::any_of(prod.getResults(), [&](Value r) {
                return llvm::any_of(r.getUsers(), [&](Operation *u) {
                  return !cons->isProperAncestor(u);
                });
              }))
            continue;
          bool hasSideEffect = prod.walk([](Operation *inner) {
                                     if (isa<memref::StoreOp>(inner) ||
                                         inner->getName().stripDialect() ==
                                             "slice_write" ||
                                         inner->getName().stripDialect() ==
                                             "owner_atomic")
                                       return WalkResult::interrupt();
                                     return WalkResult::advance();
                                   })
                                   .wasInterrupted();
          if (hasSideEffect)
            continue;
          auto *prodTerm = prod.getBody()->getTerminator();
          Value elemVal;
          llvm::SmallPtrSet<Operation *, 8> slotWrites;
          bool slotsOk = true;
          for (int64_t r = 0; r < K; ++r) {
            Value iterR = prod.getRegionIterArgs()[r];
            auto sel = prodTerm->getOperand(r).getDefiningOp<arith::SelectOp>();
            if (!iterR.hasOneUse() || !sel || !sel->hasOneUse() ||
                sel->getBlock() != prod.getBody() ||
                sel.getFalseValue() != iterR ||
                !matchEqIvConst(sel.getCondition(), prod.getInductionVar(), r)) {
              slotsOk = false;
              break;
            }
            slotWrites.insert(sel);
            if (r == 0)
              elemVal = sel.getTrueValue();
            else if (sel.getTrueValue() != elemVal) {
              slotsOk = false;
              break;
            }
          }
          if (!slotsOk || !elemVal ||
              llvm::is_contained(prod.getRegionIterArgs(), elemVal))
            continue;

          if (!llvm::all_of(cons.getBody()->without_terminator(),
                            [](Operation &bop) {
                              return isMemoryEffectFree(&bop) &&
                                     bop.getNumRegions() == 0;
                            }))
            continue;
          Value consIter = cons.getRegionIterArgs()[0];
          Operation *redOp =
              cons.getBody()->getTerminator()->getOperand(0).getDefiningOp();
          if (!consIter.hasOneUse() || !redOp ||
              redOp->getBlock() != cons.getBody())
            continue;
          Value muxVal;
          if (auto af = dyn_cast<arith::AddFOp>(redOp)) {
            muxVal = af.getLhs() == consIter
                         ? af.getRhs()
                         : (af.getRhs() == consIter ? af.getLhs() : Value{});
          } else if (auto ai = dyn_cast<arith::AddIOp>(redOp);
                     ai &&
                     ai.getOverflowFlags() ==
                         arith::IntegerOverflowFlags::none) {
            muxVal = ai.getLhs() == consIter
                         ? ai.getRhs()
                         : (ai.getRhs() == consIter ? ai.getLhs() : Value{});
          } else if (redOp->getName().getStringRef() == "kir.map" &&
                     redOp->getNumOperands() == 2 &&
                     redOp->getAttrOfType<StringAttr>("opcode") == "add") {
            muxVal = redOp->getOperand(0) == consIter
                         ? redOp->getOperand(1)
                         : (redOp->getOperand(1) == consIter
                                ? redOp->getOperand(0)
                                : Value{});
          }
          if (!muxVal)
            continue;
          Value selected = muxVal;
          bool muxOk = true;
          for (int64_t r = K - 1; r >= 1; --r) {
            auto sel = muxVal.getDefiningOp<arith::SelectOp>();
            if (!sel || sel->getBlock() != cons.getBody() ||
                sel.getTrueValue() != prod.getResult(r) ||
                !matchEqIvConst(sel.getCondition(), cons.getInductionVar(), r)) {
              muxOk = false;
              break;
            }
            muxVal = sel.getFalseValue();
          }
          if (!muxOk || muxVal != prod.getResult(0))
            continue;

          rw.setInsertionPoint(cons);
          auto fused = rw.create<scf::ForOp>(
              prod.getLoc(), prod.getLowerBound(), prod.getUpperBound(),
              prod.getStep(), ValueRange{cons.getInitArgs()[0]});
          fused->setDiscardableAttrs(cons->getDiscardableAttrDictionary());
          Block *fBb = fused.getBody();
          if (fBb->mightHaveTerminator())
            rw.eraseOp(fBb->getTerminator());
          rw.setInsertionPointToEnd(fBb);
          IRMapping mapping;
          mapping.map(prod.getInductionVar(), fused.getInductionVar());
          for (Operation &sub : prod.getBody()->without_terminator())
            if (!slotWrites.contains(&sub))
              rw.clone(sub, mapping);
          mapping.map(consIter, fused.getRegionIterArgs()[0]);
          mapping.map(selected, mapping.lookupOrDefault(elemVal));
          Value nextAcc = rw.clone(*redOp, mapping)->getResult(0);
          rw.create<scf::YieldOp>(prod.getLoc(), ValueRange{nextAcc});
          cons.getResult(0).replaceAllUsesWith(fused.getResult(0));
          rw.eraseOp(cons);
          rw.eraseOp(prod);
          eraseDeadInBlock(*fBb, rw);
          changedBlk = true;
          break;
        }
      }
      eraseDeadInBlock(*blk, rw);
    });
  }

  for (auto loop : body.getOps<scf::ForOp>()) {
    SmallVector<scf::IfOp, 4> candIfs;
    for (auto ifOp : loop.getBody()->getOps<scf::IfOp>()) {
      if (ifOp.getElseRegion().empty() || ifOp.getNumResults() == 0)
        continue;
      if (!llvm::all_of(ifOp.getResultTypes(), [](Type t) {
            return isa<FloatType, IntegerType, IndexType>(t);
          }))
        continue;
      auto safeRegion = [](Region &reg) {
        for (Operation &op : reg.front().without_terminator()) {
          if (op.getNumRegions() != 0 || !isPure(&op))
            return false;
        }
        return true;
      };
      if (safeRegion(ifOp.getThenRegion()) && safeRegion(ifOp.getElseRegion()))
        candIfs.push_back(ifOp);
    }
    for (scf::IfOp ifOp : candIfs) {
      for (Region *reg : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
        SmallVector<Operation *, 8> toMove;
        for (Operation &op : reg->front().without_terminator())
          toMove.push_back(&op);
        for (Operation *op : toMove)
          op->moveBefore(ifOp);
      }
      rw.setInsertionPoint(ifOp);
      auto *tTerm = ifOp.getThenRegion().front().getTerminator();
      auto *eTerm = ifOp.getElseRegion().front().getTerminator();
      SmallVector<Value, 4> selects;
      for (unsigned k = 0; k < ifOp.getNumResults(); ++k) {
        Value tVal = tTerm->getOperand(k), eVal = eTerm->getOperand(k);
        auto sel = rw.create<arith::SelectOp>(ifOp.getLoc(),
                                              ifOp.getCondition(), tVal, eVal);
        if (isCommonVal(ifOp.getCondition()) && isCommonVal(tVal) &&
            isCommonVal(eVal))
          sel->setAttr("cpu.owner_common", rw.getUnitAttr());
        selects.push_back(sel.getResult());
      }
      rw.replaceOp(ifOp, selects);
    }
  }

  SmallVector<scf::ForOp, 8> allLoops;
  space.walk([&](scf::ForOp lp) { allLoops.push_back(lp); });
  for (scf::ForOp loop : allLoops) {
    auto castExactF32 = [&](OpBuilder &b, Location loc, Value v) -> Value {
      bool common = isCommonVal(v);
      if (auto ic = v.getDefiningOp<arith::IndexCastOp>();
          ic && loop.isDefinedOutsideOfLoop(ic.getIn()) ==
                    loop.isDefinedOutsideOfLoop(v)) {
        v = ic.getIn();
        common |= isCommonVal(v);
      }
      Type ty = v.getType();
      Value i32Val = v;
      if (ty.isIndex()) {
        auto castOp = b.create<arith::IndexCastOp>(loc, b.getI32Type(), v);
        if (common)
          castOp->setAttr("cpu.owner_common", b.getUnitAttr());
        i32Val = castOp.getResult();
      } else if (ty.isSignlessInteger() && ty.getIntOrFloatBitWidth() > 32) {
        auto truncOp = b.create<arith::TruncIOp>(loc, b.getI32Type(), v);
        if (common)
          truncOp->setAttr("cpu.owner_common", b.getUnitAttr());
        i32Val = truncOp.getResult();
      } else if (ty.isSignlessInteger() && ty.getIntOrFloatBitWidth() < 32) {
        auto extOp = b.create<arith::ExtSIOp>(loc, b.getI32Type(), v);
        if (common)
          extOp->setAttr("cpu.owner_common", b.getUnitAttr());
        i32Val = extOp.getResult();
      }
      auto fpOp = b.create<arith::SIToFPOp>(loc, b.getF32Type(), i32Val);
      if (common)
        fpOp->setAttr("cpu.owner_common", b.getUnitAttr());
      return fpOp.getResult();
    };

    SmallVector<arith::SIToFPOp, 8> casts;
    for (Operation &op : loop.getBody()->without_terminator())
      if (auto sfp = dyn_cast<arith::SIToFPOp>(op);
          sfp && sfp.getType().isF32())
        casts.push_back(sfp);

    for (arith::SIToFPOp sfp : casts) {
      Value src = sfp.getIn();
      if (auto ic = src.getDefiningOp<arith::IndexCastOp>();
          ic && ic->getBlock() == loop.getBody())
        src = ic.getIn();
      Operation *bin = src.getDefiningOp();
      if (bin && bin->getBlock() == loop.getBody() &&
          isa<arith::AddIOp, arith::SubIOp>(bin)) {
        Value lhs = bin->getOperand(0), rhs = bin->getOperand(1);
        bool lhsOut = loop.isDefinedOutsideOfLoop(lhs);
        bool rhsOut = loop.isDefinedOutsideOfLoop(rhs);
        if (lhsOut != rhsOut && fitsExactF32Half(lhs) && fitsExactF32Half(rhs)) {
          Location loc = sfp.getLoc();
          auto emitSide = [&](Value side, bool outside) {
            if (outside)
              rw.setInsertionPoint(loop);
            else
              rw.setInsertionPoint(sfp);
            return castExactF32(rw, loc, side);
          };
          Value lhsF = emitSide(lhs, lhsOut);
          Value rhsF = emitSide(rhs, rhsOut);
          rw.setInsertionPoint(sfp);
          Operation *comb =
              isa<arith::SubIOp>(bin)
                  ? rw.create<arith::SubFOp>(loc, lhsF, rhsF).getOperation()
                  : rw.create<arith::AddFOp>(loc, lhsF, rhsF).getOperation();
          if (isCommonVal(lhsF) && isCommonVal(rhsF))
            comb->setAttr("cpu.owner_common", rw.getUnitAttr());
          rw.replaceOp(sfp, comb->getResults());
          continue;
        }
      }
      if (auto ic = sfp.getIn().getDefiningOp<arith::IndexCastOp>();
          ic && ic.getType().isSignlessInteger(64) &&
          fitsExactF32Half(ic.getIn())) {
        rw.setInsertionPoint(sfp);
        Value repl = castExactF32(rw, sfp.getLoc(), ic.getIn());
        rw.replaceOp(sfp, repl);
      }
    }

    for (Operation &op :
         llvm::make_early_inc_range(loop.getBody()->without_terminator())) {
      if (!isa<arith::IndexCastOp, arith::SIToFPOp, arith::UIToFPOp,
               arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::ExtFOp,
               arith::TruncFOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
               arith::AddFOp, arith::SubFOp, arith::MulFOp>(op))
        continue;
      if (llvm::all_of(op.getOperands(), [&](Value v) {
            return loop.isDefinedOutsideOfLoop(v);
          }))
        op.moveBefore(loop);
    }
    eraseDeadInBlock(*loop.getBody(), rw);
  }
}

struct OwnerCanonicalizePass
    : PassWrapper<OwnerCanonicalizePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnerCanonicalizePass)
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || fn.front().empty())
        continue;
      Operation &task = fn.front().front();
      if (task.getName().getStringRef() != "cpu.owner_task")
        continue;
      canonicalizeOwnerSpace(task.getRegion(0).front().front());
    }
  }
};
} // namespace

void addOwnerCanonicalizePass(OpPassManager &pm) {
  pm.addPass(std::make_unique<OwnerCanonicalizePass>());
}

} // namespace intentdsl::cpu
