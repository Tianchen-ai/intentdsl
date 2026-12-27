#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

namespace intentdsl::kir {
// floor_mod pairs with floor division. KIR rem and arith.remsi truncate
// toward zero, so only a nonzero remainder of the wrong sign needs adjustment.
inline mlir::Value floorRemainder(mlir::OpBuilder &b, mlir::Location loc,
                                mlir::Value x, mlir::Value y,
                                bool nonnegative = false) {
  using namespace mlir;
  APInt divisor;
  if (matchPattern(y, m_ConstantInt(&divisor)) && divisor.isStrictlyPositive()) {
    if (nonnegative)
      return b.createOrFold<arith::RemSIOp>(loc, x, y);
    if (divisor.isPowerOf2()) {
      auto mask = b.create<arith::ConstantOp>(
          loc, b.getIntegerAttr(x.getType(), divisor - 1));
      return b.createOrFold<arith::AndIOp>(loc, x, mask);
    }
  }
  auto r = b.createOrFold<arith::RemSIOp>(loc, x, y);
  auto zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(x.getType()));
  auto signs = b.createOrFold<arith::XOrIOp>(loc, r, y);
  auto opposite = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, signs, zero);
  auto nonzero = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, r, zero);
  auto adjust = b.createOrFold<arith::AndIOp>(loc, opposite, nonzero);
  auto addend = b.createOrFold<arith::SelectOp>(loc, adjust, y, zero);
  return b.createOrFold<arith::AddIOp>(loc, r, addend);
}

// Arith carries signedness on the instruction; canonical KIR carries it on
// each input type. Select the instruction before losing that information.
inline mlir::Value integerMap(mlir::OpBuilder &b, mlir::Operation *src,
                              mlir::ValueRange args) {
  using namespace mlir;
  Type in = getElementTypeOrSelf(src->getOperand(0)),
       out = getElementTypeOrSelf(src->getResult(0));
  if (!isa<IntegerType>(in) || !isa<IntegerType>(out))
    return {};
  auto x = args.front();
  if (!x.getType().isSignlessInteger())
    return {};
  auto l = src->getLoc();
  auto k = src->getAttrOfType<StringAttr>("opcode").getValue();
  auto t = b.getIntegerType(out.getIntOrFloatBitWidth());
  bool u = in.isUnsignedInteger() || in.isInteger(1);
  if (k == "cast" || k == "bitcast") {
    if (t == x.getType())
      return x;
    if (t.isInteger(1))
      return b.create<arith::CmpIOp>(
          l, arith::CmpIPredicate::ne, x,
          b.create<arith::ConstantOp>(l, b.getZeroAttr(x.getType())));
    if (t.getWidth() < in.getIntOrFloatBitWidth())
      return b.create<arith::TruncIOp>(l, t, x);
    return u ? Value(b.create<arith::ExtUIOp>(l, t, x))
             : Value(b.create<arith::ExtSIOp>(l, t, x));
  }
  if (args.size() != 2 || x.getType() != args[1].getType())
    return {};
  Value y = args[1];
  if (k == "floor_mod" && !u)
    return floorRemainder(b, l, x, y);
  if (k == "rem" || k == "floor_mod")
    return u ? Value(b.create<arith::RemUIOp>(l, x, y))
             : Value(b.create<arith::RemSIOp>(l, x, y));
  if (k == "floordiv")
    return u ? Value(b.create<arith::DivUIOp>(l, x, y))
             : Value(b.create<arith::FloorDivSIOp>(l, x, y));
  if (k == "ceildiv")
    return u ? Value(b.create<arith::CeilDivUIOp>(l, x, y))
             : Value(b.create<arith::CeilDivSIOp>(l, x, y));
  if (!u)
    return {};
  if (k == "shr")
    return b.create<arith::ShRUIOp>(l, x, y);
  using P = arith::CmpIPredicate;
  auto p = llvm::StringSwitch<std::optional<P>>(k)
               .Case("lt", P::ult)
               .Case("gt", P::ugt)
               .Case("le", P::ule)
               .Case("ge", P::uge)
               .Default({});
  return p ? Value(b.create<arith::CmpIOp>(l, *p, x, y)) : Value{};
}
} // namespace intentdsl::kir
