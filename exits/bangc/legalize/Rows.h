#pragma once

#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/Analysis/Access.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::bangc_pipeline {
using intentdsl::dsa::emitLocalMap;
using intentdsl::dsa::emitPanelContract;
using intentdsl::dsa::emitPanelMemberFold;
using intentdsl::dsa::emitPanelReduction;
void rowContracts(intentdsl::compiler::Pipeline &);
void addressOptimization(intentdsl::compiler::Pipeline &);
void localMapPatterns(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
void panelContractPatterns(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
void ownerSchedulePatterns(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
void scalarOwnerPatterns(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
mlir::FailureOr<mlir::StringAttr>
orderedPackage(mlir::func::FuncOp, int64_t owners, int64_t tile,
               int64_t participants, int64_t ownerBytes, int64_t sumSlot = -1);
void panelReducePatterns(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
// A fused implementation must ship the same exact slow path as the two
// unfused operations. The verifier checks their resources on IR restart.
inline llvm::ArrayRef<llvm::StringRef> rowPrerequisites(llvm::StringRef key) {
  static const llvm::StringRef quotient[] = {"exits/bangc::ieee-div-rn-vs",
                                             "exits/bangc::ieee-half-rn"};
  if (key == "exits/bangc::ieee-div-half-rn")
    return quotient;
  return {};
}

void bindPatternRuntimeSource(mlir::RewriterBase &, mlir::Operation &,
                              const intentdsl::compiler::TargetProfile &, llvm::StringRef);
mlir::Value emitSignedFloorDiv(mlir::OpBuilder &, mlir::Location,
                               mlir::Value lhs, mlir::Value rhs);
void legalizeAddressing(mlir::OpPassManager &);
bool canNarrowAddress(mlir::Operation &, mlir::func::FuncOp,
                      const intentdsl::compiler::IntegerRangeContext *ranges = nullptr);
void stampScfCarryIds(mlir::ModuleOp);
int64_t nextScfCarryId(mlir::Operation &);
void stampScfCarryId(mlir::Operation &, int64_t);
mlir::LogicalResult verifyScfCarryIds(mlir::ModuleOp);
mlir::LogicalResult lowerLibraryToCallable(mlir::ModuleOp);
mlir::LogicalResult verifyCallableRows(mlir::ModuleOp,
                                       const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyCallableMatrix(mlir::ModuleOp,
                                         const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyCallableOrdered(mlir::ModuleOp,
                                          const intentdsl::compiler::TargetProfile &);
llvm::Error describeRowArtifact(mlir::func::FuncOp, llvm::raw_pwrite_stream &);
intentdsl::compiler::TerminalPrinter rowPrinter();
} // namespace intentdsl::bangc_pipeline
