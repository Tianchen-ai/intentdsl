// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mlir/IR/Builders.h"

namespace intentdsl::kir {
// Scalar index and predicate semantics shared by member and panel projections.
// An empty value leaves the original typed map to the normal legalizer.
mlir::Value projectIndex(mlir::OpBuilder &, mlir::Location, llvm::StringRef,
                         mlir::Type, mlir::ValueRange, mlir::DenseSet<mlir::Value> &);
} // namespace intentdsl::kir
