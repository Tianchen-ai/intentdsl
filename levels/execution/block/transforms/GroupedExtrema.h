#pragma once

#include "intentdsl/levels/execution/block/ir/Owners.h"

namespace intentdsl::block {
mlir::LogicalResult projectGroupedExtrema(mlir::func::FuncOp, const compiler::TargetProfile &);
mlir::LogicalResult selectNativeE4M3(mlir::func::FuncOp, const compiler::TargetProfile &);
mlir::LogicalResult simplifyConstantDivisions(mlir::func::FuncOp, const compiler::TargetProfile &);
mlir::Value groupedMemberBase(mlir::func::FuncOp, mlir::Operation &, mlir::scf::ForOp,
                              const CallFacts *);
} // namespace intentdsl::block
