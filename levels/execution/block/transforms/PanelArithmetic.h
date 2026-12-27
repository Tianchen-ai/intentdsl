#pragma once
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "llvm/ADT/StringSwitch.h"

namespace intentdsl::block {
// Pointwise operations after the caller has established the exact register
// projection and broadcast axes. Keep casts and signed comparisons visible.
inline Value applyPanelMap(Tiles &t, Operation *op, StringRef code, ArrayRef<Value> args) {
  auto &b = t.b;
  auto loc = t.loc;
  Value lhs = args.front();
  Value rhs = args.size() > 1 ? args[1] : Value();
  if (code == "exp")
    return b.create<math::ExpOp>(loc, lhs);
  if (code == "exp2")
    return b.create<math::Exp2Op>(loc, lhs);
  if (code == "tanh")
    return b.create<math::TanhOp>(loc, lhs);
  if (code == "abs")
    return b.create<math::AbsFOp>(loc, lhs);
  if (code == "log")
    return b.create<math::LogOp>(loc, lhs);
  if (code == "log2")
    return b.create<math::Log2Op>(loc, lhs);
  if (code == "cast") {
    auto out = getElementTypeOrSelf(op->getResult(0));
    auto in = getElementTypeOrSelf(lhs);
    if (out.isIndex())
      out = b.getI64Type();
    if (in == out)
      return lhs;
    Type target = out;
    if (auto shaped = dyn_cast<RankedTensorType>(lhs.getType()))
      target = shaped.clone(out);
    if (in.isInteger(1) && isa<FloatType>(out)) {
      auto yes = b.create<arith::ConstantOp>(loc, b.getOneAttr(out));
      auto no = b.create<arith::ConstantOp>(loc, b.getZeroAttr(out));
      return b.create<arith::SelectOp>(loc, lhs, t.like(yes, target), t.like(no, target));
    }
    if (in.isSignlessInteger() && out.isSignlessInteger()) {
      if (in.getIntOrFloatBitWidth() > out.getIntOrFloatBitWidth())
        return b.create<arith::TruncIOp>(loc, target, lhs);
      if (in.isInteger(1))
        return b.create<arith::ExtUIOp>(loc, target, lhs);
      return b.create<arith::ExtSIOp>(loc, target, lhs);
    }
    if (!isa<FloatType>(in) || !isa<FloatType>(out) || in.getIntOrFloatBitWidth() == out.getIntOrFloatBitWidth())
      return {};
    if (in.getIntOrFloatBitWidth() > out.getIntOrFloatBitWidth())
      return b.create<arith::TruncFOp>(loc, target, lhs);
    return b.create<arith::ExtFOp>(loc, target, lhs);
  }
  if (code == "negate" && isa<IntegerType>(getElementTypeOrSelf(lhs))) {
    auto zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(lhs.getType()));
    return b.createOrFold<arith::SubIOp>(loc, zero, lhs);
  }
  if (code == "negate")
    return b.createOrFold<arith::NegFOp>(loc, lhs);
  if (code == "select")
    return b.create<arith::SelectOp>(loc, lhs, rhs, args[2]);
  if (!rhs || lhs.getType() != rhs.getType())
    return {};
  if (code == "logical_or" || code == "bit_or")
    return b.create<arith::OrIOp>(loc, lhs, rhs);
  if (code == "logical_and" || code == "bit_and")
    return b.create<arith::AndIOp>(loc, lhs, rhs);
  using F = arith::CmpFPredicate;
  using I = arith::CmpIPredicate;
  if (isa<FloatType>(getElementTypeOrSelf(lhs))) {
    if (code == "add")
      return b.create<arith::AddFOp>(loc, lhs, rhs);
    if (code == "sub")
      return b.create<arith::SubFOp>(loc, lhs, rhs);
    if (code == "mul")
      return b.create<arith::MulFOp>(loc, lhs, rhs);
    if (code == "fdiv")
      return b.create<arith::DivFOp>(loc, lhs, rhs);
    if (code == "maximum")
      return b.create<arith::MaximumFOp>(loc, lhs, rhs);
    if (code == "maximum_num")
      return b.create<arith::MaxNumFOp>(loc, lhs, rhs);
    if (code == "minimum")
      return b.create<arith::MinimumFOp>(loc, lhs, rhs);
    auto pred = llvm::StringSwitch<std::optional<F>>(code)
        .Case("lt", F::OLT).Case("le", F::OLE).Case("gt", F::OGT)
        .Case("ge", F::OGE).Case("eq", F::OEQ).Case("ne", F::UNE)
        .Default(std::nullopt);
    return pred ? Value(b.create<arith::CmpFOp>(loc, *pred, lhs, rhs)) : Value();
  }
  if (code == "add")
    return b.create<arith::AddIOp>(loc, lhs, rhs);
  if (code == "sub")
    return b.create<arith::SubIOp>(loc, lhs, rhs);
  if (code == "mul")
    return b.create<arith::MulIOp>(loc, lhs, rhs);
  if (code == "minimum")
    return b.create<arith::MinSIOp>(loc, lhs, rhs);
  if (code == "maximum")
    return b.create<arith::MaxSIOp>(loc, lhs, rhs);
  if (code == "floordiv")
    return b.create<arith::DivUIOp>(loc, lhs, rhs);
  if (code == "rem")
    return b.create<arith::RemUIOp>(loc, lhs, rhs);
  auto pred = llvm::StringSwitch<std::optional<I>>(code)
      .Case("lt", I::slt).Case("le", I::sle).Case("gt", I::sgt)
      .Case("ge", I::sge).Case("eq", I::eq).Case("ne", I::ne)
      .Default(std::nullopt);
  return pred ? Value(b.create<arith::CmpIOp>(loc, *pred, lhs, rhs)) : Value();
}
} // namespace intentdsl::block
