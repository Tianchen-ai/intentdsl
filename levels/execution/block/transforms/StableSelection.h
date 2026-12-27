#pragma once
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"

namespace intentdsl::block {
// Map IEEE sign-magnitude encodings to signed ranks. Opposite signed
// zeroes tie, every NaN outranks every number, and no valid rank equals
// INT32_MIN. Keep the original bits for the selected payload.
inline std::pair<Value, Value> rankedBits(Tiles &t, Value x, bool maximum) {
  auto input = cast<RankedTensorType>(x.getType());
  bool half = input.getElementType().isF16();
  assert(half || input.getElementType().isF32());
  auto word = input.clone(t.b.getI32Type());
  auto constant = [&](int32_t n) {
    return t.like(t.b.create<arith::ConstantIntOp>(t.loc, n, 32), word);
  };
  Value bits = t.b.create<arith::BitcastOp>(
      t.loc, input.clone(t.b.getIntegerType(half ? 16 : 32)), x);
  if (half)
    bits = t.b.create<arith::ExtSIOp>(t.loc, word, bits);
  Value zero = constant(0);
  Value mag = t.b.create<arith::AndIOp>(t.loc, bits, constant(half ? 0x7fff : INT32_MAX));
  auto negative = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::slt, bits, zero);
  Value reverse = t.b.create<arith::SubIOp>(t.loc, zero, mag);
  Value ordered = t.b.create<arith::SelectOp>(t.loc, negative,
                                              maximum ? reverse : mag,
                                              maximum ? mag : reverse);
  auto nan = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::sgt, mag,
                                      constant(half ? 0x7c00 : 0x7f800000));
  Value ranks = t.b.create<arith::SelectOp>(t.loc, nan, constant(INT32_MAX), ordered);
  return {ranks, bits};
}

// Compare payloads, then reduce original logical positions. A NaN wins
// over every number and the earliest position wins equality, including
// +0 against -0. The caller can recover the exact payload by this position.
inline Value stablePosition(Tiles &t, Value x, Value positions, bool maximum,
                            unsigned axis, Value live = {}) {
  auto element = cast<FloatType>(t.elem(x.getType()));
  auto mask = [&](Value v) -> Value {
    if (!live)
      return v;
    return t.b.create<arith::AndIOp>(t.loc, live, v);
  };
  auto where = [&](Value c, Value y, Value n) -> Value {
    return t.b.create<arith::SelectOp>(t.loc, c, y, n);
  };
  auto expand = [&](Value v, Type type) {
    return t.like(v, type, isa<ShapedType>(v.getType()) ? 0 : -1);
  };
  if (element.isF32()) {
    Value ranks = rankedBits(t, x, maximum).first;
    Type word = ranks.getType();
    if (live) {
      auto pad = t.b.create<arith::ConstantIntOp>(t.loc, INT32_MIN, 32);
      ranks = where(live, ranks, t.like(pad, word));
    }
    auto winner = t.reduce(ranks, "max", axis);
    auto equal = mask(t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq,
                                                ranks, expand(winner, word)));
    return t.reduce(where(equal, positions, t.like(t.integer(INT64_MAX), positions.getType())),
                    "min", axis);
  }
  Value nan = t.b.create<arith::CmpFOp>(t.loc, arith::CmpFPredicate::UNO, x, x);
  Value neutral = t.b.create<arith::ConstantOp>(
      t.loc, t.b.getFloatAttr(element, APFloat::getInf(element.getFloatSemantics(), maximum)));
  auto padding = t.like(neutral, x.getType());
  Value clean = where(nan, padding, x);
  if (live)
    clean = where(live, clean, padding);
  Value peak = t.reduce(clean, maximum ? "max" : "min", axis);
  Value equal = mask(t.b.create<arith::CmpFOp>(
      t.loc, arith::CmpFPredicate::OEQ, x, expand(peak, x.getType())));
  Value invalid = mask(nan);
  Value anyNan = t.reduce(invalid, "max", axis);
  Value eligible = where(expand(anyNan, invalid.getType()), invalid, equal);
  return t.reduce(where(eligible, positions,
                        t.like(t.integer(INT64_MAX), positions.getType())), "min", axis);
}
} // namespace intentdsl::block
