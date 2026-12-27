// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::bangc_pipeline {
// Maximum, unlike maxnum, propagates either NaN. Match both guards and
// require positive zero, including the promoted binary16 representation.
inline bool isPositiveOrNan(mlir::Value output, mlir::Value input) {
  using namespace mlir;
  auto skipNanArm = [](Value value, Value operand) -> Value {
    auto sel = value.getDefiningOp<arith::SelectOp>();
    if (!sel || sel.getTrueValue() != operand)
      return {};
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpFOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpFPredicate::UNE ||
        cmp.getLhs() != operand || cmp.getRhs() != operand)
      return {};
    return sel.getFalseValue();
  };
  if (input.getType() != output.getType())
    return false;
  const bool promoted = input.getType().isF16();
  if (promoted) {
    auto narrow = output.getDefiningOp<arith::TruncFOp>();
    if (!narrow || !narrow.getIn().getType().isF32())
      return false;
    output = narrow.getIn();
  } else if (!input.getType().isF32()) {
    return false;
  }
  auto first = output.getDefiningOp<arith::SelectOp>();
  if (!first)
    return false;
  Value x = first.getTrueValue();
  Value rest = skipNanArm(output, x);
  auto second = rest ? rest.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
  if (!second)
    return false;
  Value zero = second.getTrueValue();
  Value value = skipNanArm(rest, zero);
  auto max = value ? value.getDefiningOp<arith::MaxNumFOp>() : arith::MaxNumFOp();
  if (!max || max.getLhs() != x || max.getRhs() != zero)
    return false;
  if (promoted) {
    auto extend = x.getDefiningOp<arith::ExtFOp>();
    auto constant = zero.getDefiningOp<arith::ExtFOp>();
    return extend && extend.getIn() == input && constant &&
           matchPattern(constant.getIn(), m_PosZeroFloat());
  }
  return x == input && matchPattern(zero, m_PosZeroFloat());
}
} // namespace intentdsl::bangc_pipeline
