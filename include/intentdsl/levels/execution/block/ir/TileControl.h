#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <string>

namespace intentdsl::compiler {
struct TerminalPrinter;
}
namespace intentdsl::block {
void stepDescriptorLoops(mlir::func::FuncOp, llvm::StringRef readOp);
void stampCarryIds(mlir::func::FuncOp, llvm::StringRef dialect);
mlir::LogicalResult verifyCarryIds(mlir::func::FuncOp, llvm::StringRef dialect);
void registerPythonTileControl(intentdsl::compiler::TerminalPrinter &,
                               std::string carryAttr,
                               std::string (*castI64)(llvm::StringRef));
} // namespace intentdsl::block
