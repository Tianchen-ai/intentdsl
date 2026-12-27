#pragma once
#include "mlir/IR/BuiltinTypes.h"
namespace intentdsl::triton_pipeline {
inline llvm::ArrayRef<int64_t> shape(mlir::Type t) {
  auto s = mlir::dyn_cast<mlir::RankedTensorType>(t);
  return s ? s.getShape() : llvm::ArrayRef<int64_t>{};
}
} // namespace intentdsl::triton_pipeline
