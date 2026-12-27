#include "intentdsl/levels/execution/block/ir/TileQuotient.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cutile_pipeline {
using namespace mlir;

namespace {
// Track the actual alternatives of an integer selection, including the lane
// chosen by an ordered reduction. Never infer a bound from the tile's width
// for a loaded value or from a mask that might be false on some lanes.
std::optional<int64_t> laneMaximum(Value x) {
  SmallVector<Value> pending{x};
  llvm::SmallDenseSet<Value, 16> seen;
  int64_t maximum = 0;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
      pending.push_back(sel.getTrueValue());
      pending.push_back(sel.getFalseValue());
      continue;
    }
    if (auto *def = v.getDefiningOp();
        def && def->getName().getStringRef() == "ct_src.tile_broadcast" &&
        def->getOperand(0).getType() == getElementTypeOrSelf(v)) {
      pending.push_back(def->getOperand(0));
      continue;
    }
    auto n = getConstantIntValue(v);
    if (!n || *n < 0 || *n > INT32_MAX)
      return std::nullopt;
    maximum = std::max(maximum, *n);
  }
  return maximum;
}

} // namespace

// cuTile PID arithmetic uses i64 and the launch axis has at most INT32_MAX
// blocks. The verifier independently reconstructs the same row quotient.
std::optional<std::pair<int64_t, int64_t>> gridScale(int64_t groups) {
  return intentdsl::block::boundedQuotientScale(INT32_MAX, groups, 64);
}

// Reduce constant indexing before legalization expands division
// into magnitude, quotient correction and signed remainder operations.
void reduceConstantIndexDivisions(func::FuncOp fn) {
  // The rectangular-view recognizer still needs the original address
  // expressions on owner maps. A shift is equivalent as arithmetic but
  // would hide the quotient/remainder pair that proves contiguity.
  llvm::SmallPtrSet<Operation *, 32> addresses;
  if (!fn->hasAttr("ct_src.fixed_projection") &&
      fn.front().front().getAttrOfType<StringAttr>("calling_convention") != "matrix") {
    SmallVector<Operation *> pending;
    fn.walk([&](Operation *op) {
      // A complete strip already has a fixed physical partition. Its PID
      // quotient can stay a shift, whose bounds the scatter verifier checks.
      if (op->getName().getStringRef() == "ct_src.tile_address" &&
          !op->hasAttr("block.complete_strip"))
        pending.push_back(op);
    });
    while (!pending.empty()) {
      auto *op = pending.pop_back_val();
      if (!addresses.insert(op).second)
        continue;
      for (Value operand : op->getOperands())
        if (auto *producer = operand.getDefiningOp())
          pending.push_back(producer);
    }
  }
  fn.walk([&](Operation *op) {
    if (!isa<arith::DivUIOp, arith::RemUIOp, arith::FloorDivSIOp,
             arith::DivSIOp, arith::RemSIOp, arith::CeilDivSIOp>(op) ||
        addresses.contains(op))
      return;
    Value x = op->getOperand(0), y = op->getOperand(1);
    Type elem = getElementTypeOrSelf(x);
    if (!x.getType().isIndex() && !elem.isInteger(64) && !elem.isInteger(32))
      return;
    auto *broadcast = y.getDefiningOp();
    if (isa<RankedTensorType>(x.getType())) {
      if (!broadcast || broadcast->getName().getStringRef() != "ct_src.tile_broadcast" ||
          broadcast->getOperand(0).getType() != elem)
        return;
      y = broadcast->getOperand(0);
    }
    auto divisor = getConstantIntValue(y);
    if (!divisor || *divisor <= 0)
      return;
    OpBuilder b(op);
    auto loc = op->getLoc();
    auto literal = [&](int64_t n) -> Value {
      Value c = b.create<arith::ConstantOp>(loc, b.getIntegerAttr(elem, n));
      if (!isa<RankedTensorType>(x.getType()))
        return c;
      IRMapping mapping;
      mapping.map(y, c);
      return b.clone(*broadcast, mapping)->getResult(0);
    };
    Value result;
    if (!llvm::isPowerOf2_64(*divisor)) {
      auto *id = x.getDefiningOp();
      if (isa<arith::DivUIOp>(op) && x.getType().isInteger(64) && id &&
          id->getName().getStringRef() == "ct_src.tile_pid" &&
          fn.front().front().hasAttr("block.complete_strip")) {
        if (auto scale = gridScale(*divisor)) {
          Value product = b.create<arith::MulIOp>(loc, x, literal(scale->first));
          result = b.create<arith::ShRUIOp>(loc, product, literal(scale->second));
          op->getResult(0).replaceAllUsesWith(result);
          op->erase();
        }
        return;
      }
      auto ty = dyn_cast<RankedTensorType>(x.getType());
      if (!ty || isa<arith::CeilDivSIOp>(op))
        return;
      auto maximum = laneMaximum(x);
      if (!maximum)
        return;
      bool rem = isa<arith::RemSIOp, arith::RemUIOp>(op);
      if (*maximum < *divisor) {
        result = rem ? x : literal(0);
      } else {
        auto scale = intentdsl::block::boundedQuotientScale(*maximum, *divisor);
        if (!scale)
          return;
        auto narrow = [&](Value v) -> Value {
          if (elem.isInteger(32))
            return v;
          return b.create<arith::TruncIOp>(loc, ty.clone(b.getI32Type()), v);
        };
        auto [m, shift] = *scale;
        Value dividend = narrow(x);
        Value product = b.create<arith::MulIOp>(loc, dividend, narrow(literal(m)));
        result = b.create<arith::ShRUIOp>(loc, product, narrow(literal(shift)));
        if (rem) {
          Value multiple = b.create<arith::MulIOp>(loc, result, narrow(literal(*divisor)));
          result = b.create<arith::SubIOp>(loc, dividend, multiple);
        }
        if (!elem.isInteger(32))
          result = b.create<arith::ExtUIOp>(loc, ty, result);
      }
    } else if (*divisor == 1) {
      result = isa<arith::RemUIOp, arith::RemSIOp>(op) ? literal(0) : x;
    } else if (isa<arith::RemUIOp>(op)) {
      result = b.create<arith::AndIOp>(loc, x, literal(*divisor - 1));
    } else {
      Value shift = literal(llvm::Log2_64(*divisor));
      if (isa<arith::DivUIOp>(op)) {
        result = b.create<arith::ShRUIOp>(loc, x, shift);
      } else if (isa<arith::FloorDivSIOp>(op)) {
        result = b.create<arith::ShRSIOp>(loc, x, shift);
      } else {
        // An arithmetic right shift rounds down. Bias negative dividends
        // for truncation, or increment the floor for a nonzero ceiling
        // remainder. Adding the bias to x only when x < 0 avoids signed
        // overflow at both extrema, including INT_MIN.
        Value zero = literal(0), mask = literal(*divisor - 1);
        if (isa<arith::CeilDivSIOp>(op)) {
          Value floor = b.create<arith::ShRSIOp>(loc, x, shift);
          Value low = b.create<arith::AndIOp>(loc, x, mask);
          Value adjust = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, low, zero);
          Value carry = b.create<arith::SelectOp>(loc, adjust, literal(1), zero);
          result = b.create<arith::AddIOp>(loc, floor, carry);
        } else {
          Value negative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x, zero);
          Value bias = b.create<arith::SelectOp>(loc, negative, mask, zero);
          Value adjusted = b.create<arith::AddIOp>(loc, x, bias);
          result = b.create<arith::ShRSIOp>(loc, adjusted, shift);
          if (isa<arith::RemSIOp>(op)) {
            Value multiple = b.create<arith::ShLIOp>(loc, result, shift);
            result = b.create<arith::SubIOp>(loc, x, multiple);
          }
        }
      }
    }
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
  });
}

// Dynamic owner groups may traverse repeated physical indices. Capacity
// alone cannot bound their iteration count. Use a native counted loop only
// if the real endpoint and the final step both fit, widening the induction
// value before the original address, mask and reduction expressions.
void specializeIndexedRange(func::FuncOp fn) {
  auto &entry = fn.front().front();
  if (entry.getName().getStringRef() != "ct_src.tile_program" ||
      !entry.hasAttr("block.group_rows"))
    return;
  for (auto loop : entry.getRegion(0).front().getOps<scf::ForOp>()) {
    auto step = getConstantIntValue(loop.getStep());
    if (!loop->hasAttr("block.runtime_range") || !loop.getNumResults() ||
        !loop.getInductionVar().getType().isInteger(64) ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getUpperBound()) || !step ||
        *step <= 0 || *step > INT32_MAX)
      continue;
    auto loc = loop.getLoc();
    OpBuilder b(loop);
    Value limit = b.create<arith::ConstantIntOp>(loc, INT32_MAX - *step, 64);
    Value nonnegative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                               loop.getUpperBound(), loop.getLowerBound());
    Value bounded = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                           loop.getUpperBound(), limit);
    Value fits = b.create<arith::AndIOp>(loc, nonnegative, bounded);
    auto branch = b.create<scf::IfOp>(loc, loop.getResultTypes(), fits, true);
    loop->replaceAllUsesWith(branch.getResults());
    b.setInsertionPointToStart(branch.thenBlock());
    auto lo = b.create<arith::ConstantIntOp>(loc, 0, 32);
    auto hi = b.create<arith::TruncIOp>(loc, b.getI32Type(), loop.getUpperBound());
    auto stride = b.create<arith::ConstantIntOp>(loc, *step, 32);
    auto counted = b.create<scf::ForOp>(
        loc, lo, hi, stride, loop.getInitArgs(),
        [&](OpBuilder &body, Location l, Value iv, ValueRange args) {
          IRMapping mapping;
          mapping.map(loop.getInductionVar(), body.create<arith::ExtSIOp>(l, body.getI64Type(), iv));
          mapping.map(loop.getRegionIterArgs(), args);
          for (Operation &op : *loop.getBody())
            body.clone(op, mapping);
        });
    counted->setAttr("block.runtime_range", b.getUnitAttr());
    b.create<scf::YieldOp>(loc, counted.getResults());
    loop->moveBefore(branch.elseBlock(), branch.elseBlock()->begin());
    b.setInsertionPointToEnd(branch.elseBlock());
    b.create<scf::YieldOp>(loc, loop.getResults());
    return;
  }
}
} // namespace intentdsl::cutile_pipeline
