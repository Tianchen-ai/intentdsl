#include "intentdsl/levels/structured/shared/ir/Moments.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::shared {
using namespace mlir;

MomentWeights momentWeights(
    OpBuilder &b, Location loc, Value an, Value bn, Type floatRow,
    llvm::function_ref<Value(Value, Type)> like) {
  Type count = an.getType();
  // When every lane has observed the same number of samples, compute the
  // ratio once, then broadcast it. Never approximate the FP32 division.
  auto values = dyn_cast<ShapedType>(floatRow);
  bool uniform = isa<IntegerType>(count) && values;
  Type ratio = uniform ? values.getElementType() : floatRow;
  auto expand = [&](Value value) { return uniform ? like(value, floatRow) : value; };
  Value n = b.create<arith::AddIOp>(loc, an, bn);
  Value divisor = b.create<arith::MaxSIOp>(
      loc, n, like(b.create<arith::ConstantIntOp>(loc, 1, 32), count));
  Value fraction = expand(b.create<arith::DivFOp>(
      loc, b.create<arith::SIToFPOp>(loc, ratio, bn),
      b.create<arith::SIToFPOp>(loc, ratio, divisor)));
  return {n, expand(b.create<arith::SIToFPOp>(loc, ratio, an)), fraction};
}

Moments mergePopulated(OpBuilder &b, Location loc, MomentWeights weights,
                       Value am, Value av, Value bm, Value bv) {
  Value delta = b.create<arith::SubFOp>(loc, bm, am);
  Value correction = b.create<arith::MulFOp>(loc, delta, weights.rightFraction);
  Value central = b.create<arith::MulFOp>(loc, delta, weights.leftCount);
  auto add = [&](Value x, Value y) -> Value {
    return b.create<arith::AddFOp>(loc, x, y);
  };
  Value spread = add(add(av, bv), b.create<arith::MulFOp>(loc, central, correction));
  return {weights.count, add(am, correction), spread};
}

Moments mergeMoments(
    OpBuilder &b, Location loc, Moments left, Moments right,
    llvm::function_ref<Value(Value, Type)> like,
    llvm::function_ref<Value(Value, Value, Value)> select) {
  auto [an, am, av] = left;
  auto [bn, bm, bv] = right;
  Type count = an.getType(), floatRow = am.getType();
  auto weights = momentWeights(b, loc, an, bn, floatRow, like);
  auto candidate = mergePopulated(b, loc, weights, am, av, bm, bv);
  auto values = dyn_cast<ShapedType>(floatRow);
  Value zero = like(b.create<arith::ConstantIntOp>(loc, 0, 32), count);
  Value leftEmpty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, an, zero);
  Value rightEmpty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, bn, zero);
  if (isa<IntegerType>(count) && values) {
    auto mask = values.clone(b.getI1Type());
    leftEmpty = like(leftEmpty, mask);
    rightEmpty = like(rightEmpty, mask);
  }
  return {weights.count, select(leftEmpty, bm, select(rightEmpty, am, candidate[1])),
          select(leftEmpty, bv, select(rightEmpty, av, candidate[2]))};
}
} // namespace intentdsl::shared
