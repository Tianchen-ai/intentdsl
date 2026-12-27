#pragma once

#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::dsa {

bool independentReadOnlyInput(mlir::func::FuncOp fn, mlir::BlockArgument arg);

mlir::LogicalResult stageScalarReadWindows(
    mlir::func::FuncOp fn, mlir::scf::ForOp jobs, mlir::ValueRange coordinates,
    llvm::ArrayRef<int64_t> extents, const compiler::TargetProfile &profile);

mlir::LogicalResult optimizeScheduledOwnerTransfers(
    mlir::func::FuncOp fn, mlir::Operation *scheduleOp, mlir::Value vectorPool,
    const LocalSupply &caps);

} // namespace intentdsl::dsa
