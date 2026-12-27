// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::shared {
// Logical access i = position * stride + tap * dilation - before. Both
// coefficients are positive. Out-of-range samples must yield positive zero.
struct WindowAxis {
  int64_t input, output, taps, before;
  int64_t stride = 1, dilation = 1;

  int64_t lastSample() const {
    return (output - 1) * stride + (taps - 1) * dilation - before;
  }
};

struct WindowProduct {
  mlir::Value source, weights, bias, output;
  mlir::arith::MulFOp product;
  mlir::Operation *shift = nullptr;
  int64_t batches, channels, filters;
  llvm::SmallVector<WindowAxis, 2> axes;

  int64_t depth() const {
    int64_t k = channels;
    for (auto axis : axes)
      k *= axis.taps;
    return k;
  }
};

std::optional<WindowProduct> analyzeWindowProduct(mlir::Operation &space,
                                                const CallFacts &facts);
} // namespace intentdsl::shared
