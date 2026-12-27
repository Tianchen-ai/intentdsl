// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::shared {
llvm::Error bindProductSharing(compiler::TargetProfile &, const llvm::json::Object &);

// A product with a pointwise consumer followed by a row or full fold.
// Only the two reads of the product may be symmetric. The consumer keeps
// its original argument order on both triangles.
struct ReducedProduct {
  mlir::Value row, column, term;
  mlir::scf::ForOp dot;
  mlir::memref::LoadOp a, b;
  llvm::SmallVector<mlir::memref::LoadOp> sides;
  mlir::memref::StoreOp store;
  int64_t m, n, k;
  bool full, transpose, symmetric;
};

bool isScalarProjection(mlir::Operation *op);
// Arithmetic common to targets that consume a panel before scalar maps
// have been legalized and targets that consume it afterwards.
enum class ProjectionMath { Identity, Add, Sub, Mul, Abs };
std::optional<ProjectionMath> projectionMath(mlir::Operation *op);
std::optional<ReducedProduct> analyzeReducedProduct(
    mlir::Operation &space, int64_t owners,
    llvm::function_ref<bool(mlir::memref::LoadOp)> readOnly,
    llvm::function_ref<bool(mlir::Operation *)> pointwise,
    llvm::StringRef nativeProduct = {});

// Direct dense views with an independently bound destination. The consumer
// supplies its own set of lowerable operations and register/storage limits.
std::optional<ReducedProduct> denseReducedProduct(
    mlir::Operation &space, const CallFacts &facts,
    llvm::function_ref<bool(mlir::Operation *)> pointwise,
    llvm::StringRef nativeProduct = {});
} // namespace intentdsl::shared
