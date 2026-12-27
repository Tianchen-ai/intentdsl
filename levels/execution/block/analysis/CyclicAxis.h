// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include <optional>

namespace intentdsl::block {
struct CyclicAxis {
  mlir::Operation *translation;
  int64_t offset;
};

// A translated, normalized index in the very same owner axis. Preserve the
// distinction between signed remainder and modulo, including backward shifts.
inline std::optional<CyclicAxis> cyclicAxis(mlir::Value index, mlir::Value lane,
                                            int64_t extent) {
  using namespace mlir;
  if (!index.getType().isIndex() || extent <= 0 || extent > INT64_MAX / 2)
    return std::nullopt;
  auto constant = [](Value v) { return getConstantIntValue(v); };
  auto adjust = index.getDefiningOp<arith::SelectOp>();
  Value remainder = adjust ? adjust.getFalseValue() : index;
  auto rem = remainder.getDefiningOp<arith::RemSIOp>();
  if (!rem || constant(rem.getRhs()) != extent)
    return std::nullopt;
  if (adjust) {
    auto test = adjust.getCondition().getDefiningOp<arith::CmpIOp>();
    auto positive = adjust.getTrueValue().getDefiningOp<arith::AddIOp>();
    if (!test || test.getPredicate() != arith::CmpIPredicate::slt ||
        test.getLhs() != remainder || constant(test.getRhs()) != 0 ||
        !positive || positive.getLhs() != remainder ||
        constant(positive.getRhs()) != extent)
      return std::nullopt;
  }
  auto translated = rem.getLhs();
  std::optional<int64_t> delta;
  if (auto add = translated.getDefiningOp<arith::AddIOp>()) {
    if (add.getLhs() == lane)
      delta = constant(add.getRhs());
    else if (add.getRhs() == lane)
      delta = constant(add.getLhs());
  } else if (auto sub = translated.getDefiningOp<arith::SubIOp>()) {
    auto offset = constant(sub.getRhs());
    if (sub.getLhs() == lane && offset && *offset != INT64_MIN)
      delta = -*offset;
  }
  if (!delta || (!adjust && *delta < 0) || *delta > INT64_MAX - (extent - 1))
    return std::nullopt;
  int64_t offset = *delta % extent;
  return CyclicAxis{translated.getDefiningOp(), offset < 0 ? offset + extent : offset};
}
} // namespace intentdsl::block
