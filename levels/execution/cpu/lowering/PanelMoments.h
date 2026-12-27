// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace intentdsl::cpu::moments {
// Combine independent member packets before crossing lanes. Only the
// max_num and permitted additive summaries use this tree. The segment
// state and the order of each matrix accumulation stay unchanged.
inline mlir::Value horizontal(mlir::OpBuilder &b, mlir::Location loc,
                              llvm::ArrayRef<mlir::Value> values, mlir::Value init,
                              mlir::vector::CombiningKind kind) {
  using namespace mlir;
  SmallVector<Value> work(values);
  bool maximum = kind == vector::CombiningKind::MAXNUMF;
  auto flags = arith::FastMathFlags::reassoc;
  while (work.size() > 1) {
    SmallVector<Value> level;
    for (size_t i = 0; i < work.size(); i += 2) {
      if (i + 1 == work.size())
        level.push_back(work[i]);
      else if (maximum)
        level.push_back(b.create<arith::MaxNumFOp>(loc, work[i], work[i + 1]));
      else
        level.push_back(b.create<arith::AddFOp>(loc, work[i], work[i + 1], flags));
    }
    work = std::move(level);
  }
  return b.create<vector::ReductionOp>(loc, kind, work.front(), init,
      maximum ? arith::FastMathFlags::none : flags);
}

// The caller proves full packets, permutable reductions and disjoint
// score rows. A missing length denotes a wholly visible strip. Only the
// value product sees the author's narrow weights, never the denominator.
template <class Exp>
std::pair<mlir::Value, mlir::Value> normalize(
    mlir::OpBuilder &b, mlir::Location loc, mlir::Value scores, mlir::Value base,
    int64_t width, int64_t lanes, mlir::Type storage, mlir::Value scale,
    mlir::Value seed, mlir::Value neg, mlir::Value zero, mlir::Value visible,
    Exp exponential) {
  using namespace mlir;
  assert(lanes > 0 && width > 0 && width % lanes == 0);
  auto f32 = VectorType::get({lanes}, b.getF32Type());
  auto low = VectorType::get({lanes}, storage);
  auto splat = [&](Value v) { return b.create<vector::BroadcastOp>(loc, f32, v); };
  SmallVector<Value> values, masks, offsets;
  for (int64_t j = 0; j < width; j += lanes) {
    Value index = b.create<arith::ConstantIndexOp>(loc, j);
    Value at = b.create<arith::AddIOp>(loc, base, index);
    offsets.push_back(at);
    Value data = b.create<vector::TransferReadOp>(
        loc, f32, scores, ValueRange{at}, ArrayRef<bool>{true});
    Value x = b.create<arith::MulFOp>(loc, data, splat(scale));
    if (visible) {
      Value len = b.create<arith::SubIOp>(loc, visible, index);
      Value mask = b.create<vector::CreateMaskOp>(
          loc, VectorType::get({lanes}, b.getI1Type()), ValueRange{len});
      masks.push_back(mask);
      x = b.create<arith::SelectOp>(loc, mask, x, splat(neg));
    }
    values.push_back(x);
  }
  Value center = horizontal(b, loc, values, seed, vector::CombiningKind::MAXNUMF);
  for (auto [j, x] : llvm::enumerate(values)) {
    Value delta = b.create<arith::SubFOp>(loc, x, splat(center));
    Value weight = exponential(delta);
    if (visible)
      weight = b.create<arith::SelectOp>(loc, masks[j], weight, splat(zero));
    values[j] = weight;
    Value narrow = b.create<arith::TruncFOp>(loc, low, weight);
    Value rounded = b.create<arith::ExtFOp>(loc, f32, narrow);
    b.create<vector::TransferWriteOp>(loc, rounded, scores, ValueRange{offsets[j]},
                                      ArrayRef<bool>{true});
  }
  return {center, horizontal(b, loc, values, zero, vector::CombiningKind::ADD)};
}
} // namespace intentdsl::cpu::moments
