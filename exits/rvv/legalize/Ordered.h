#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::rvv_pipeline {
bool supportsNativeSimdPanel(const intentdsl::compiler::TargetProfile &, int64_t rows,
                             int64_t columns, int64_t depth);
int64_t packedScoreDepth(const intentdsl::compiler::TargetProfile &, int64_t rows,
                         int64_t columns, int64_t depth, int64_t registerDepth);
mlir::LogicalResult bindRVVMemberStores(mlir::Operation &task, bool rvv,
                                         bool assign);
void registerOwnerTaskPatterns(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
mlir::LogicalResult convertRVVControlTypes(mlir::Operation &);
mlir::LogicalResult fuseRVVPackedContractions(
    mlir::Operation &, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult realizeOrderedContractions(
    mlir::Operation &, const intentdsl::compiler::TargetProfile &);
void scanInvocationValues(mlir::Operation &owners, mlir::Operation &call,
                          mlir::Value source, mlir::FloatType element,
                          int64_t elements);
bool hasRVVOwnerProgram(mlir::ModuleOp m);
llvm::Error describeRVVOrderedPackage(mlir::func::FuncOp fn,
                                       mlir::Operation &prog,
                                       llvm::raw_ostream &os);
mlir::LogicalResult verifyRVVOrdered(mlir::ModuleOp m,
                                      const intentdsl::compiler::TargetProfile &p,
                                      bool callable);
} // namespace intentdsl::rvv_pipeline
