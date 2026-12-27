#pragma once

#include "mlir/IR/Builders.h"

#include <array>

namespace intentdsl::shared {
// A summary is (count, mean, M2). Shaped values use one summary per lane.
using Moments = std::array<mlir::Value, 3>;
// Summaries of equal-size partitions can share the exact count ratio.
struct MomentWeights {
  mlir::Value count, leftCount, rightFraction;
};

MomentWeights momentWeights(
    mlir::OpBuilder &b, mlir::Location loc, mlir::Value left, mlir::Value right,
    mlir::Type fieldType, llvm::function_ref<mlir::Value(mlir::Value, mlir::Type)> like);

// Both summaries must be nonempty. The caller proves the weights apply
// to each pair of fields and that their counts sum without i32 overflow.
Moments mergePopulated(
    mlir::OpBuilder &b, mlir::Location loc, MomentWeights weights,
    mlir::Value leftMean, mlir::Value leftM2, mlir::Value rightMean, mlir::Value rightM2);

Moments mergeMoments(
    mlir::OpBuilder &b, mlir::Location loc, Moments left, Moments right,
    llvm::function_ref<mlir::Value(mlir::Value, mlir::Type)> like,
    llvm::function_ref<mlir::Value(mlir::Value, mlir::Value, mlir::Value)> select);
} // namespace intentdsl::shared
