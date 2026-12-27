#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/IR/Builders.h"

namespace intentdsl::kir {
// Bind a proven fold step to the ordinary segment loop. The callback sees
// the projected segment sources, captures, and the unmodified incoming record.
using FoldUpdate = llvm::function_ref<mlir::Value(
    mlir::OpBuilder &, mlir::ValueRange, mlir::Value)>;
mlir::LogicalResult projectFold(mlir::Operation &fold, int64_t width,
                                const CallFacts &, bool bounded, FoldUpdate);
} // namespace intentdsl::kir
