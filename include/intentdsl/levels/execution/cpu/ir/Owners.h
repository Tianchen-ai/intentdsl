#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
namespace intentdsl::cpu {
bool ownerTask(mlir::func::FuncOp);
mlir::LogicalResult verifyOwnerTask(mlir::func::FuncOp,
                                    const intentdsl::compiler::TargetProfile &,
                                    llvm::StringRef storage);
mlir::LogicalResult verifyOwnerBuffers(
    mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &,
    llvm::StringRef realization = "private-values");
llvm::Error materializeOwnerBuffers(
    mlir::func::FuncOp, mlir::RewriterBase &, const intentdsl::compiler::TargetProfile &,
    llvm::StringRef realization = "private-values");
void addRankedInsertions(mlir::RewritePatternSet &, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyOwnerGrain(mlir::func::FuncOp, mlir::Operation &,
                                     const intentdsl::compiler::TargetProfile &);
} // namespace intentdsl::cpu
