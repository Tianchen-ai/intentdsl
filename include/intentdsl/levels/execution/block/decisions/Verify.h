#pragma once
#include "intentdsl/Compiler/Pipeline.h"
namespace intentdsl {
llvm::Error verifyRows(mlir::Operation *anchor, mlir::ArrayAttr rows, mlir::StringAttr topology,
                       mlir::DenseI64ArrayAttr guard,const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyMapping(mlir::ModuleOp,const intentdsl::compiler::TargetProfile &,llvm::StringRef dialect);
}
