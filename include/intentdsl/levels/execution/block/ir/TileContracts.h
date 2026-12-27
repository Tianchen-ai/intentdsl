#pragma once
#include "intentdsl/Analysis/Contract.h"
#include "mlir/IR/BuiltinTypes.h"
namespace intentdsl::block {
struct MatrixOperands {
  int64_t minDotExtent;
  bool transposedRightScale, mixedMX;
  // A target may implement narrow FP32 output strips with scalar FMAs.
  // Retain the regular contracted-axis and row minima.
  int64_t minIeeeF32Columns = 0;
  mlir::LogicalResult verify(mlir::Operation *) const;
};
intentdsl::compiler::TypedContract matrixTileContract(bool scaled);
intentdsl::compiler::TypedContract collectiveTileContract();
bool validMomentTuple(mlir::Type, llvm::ArrayRef<int64_t> expectedRow = {});
bool validReducedShape(mlir::RankedTensorType, int64_t axis, mlir::Type result);
bool validCollectiveElement(mlir::Type);
} // namespace intentdsl::block
