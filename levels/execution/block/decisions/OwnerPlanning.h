#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"

namespace intentdsl::block_pipeline {
llvm::Error applyOwnerTile(mlir::Operation *, mlir::Attribute, const compiler::TargetProfile &,
                           mlir::RewriterBase &);
mlir::LogicalResult markOnlineReduction(mlir::func::FuncOp, const compiler::TargetProfile &);
mlir::LogicalResult placeValueBounds(mlir::func::FuncOp, const compiler::TargetProfile &);
} // namespace intentdsl::block_pipeline
