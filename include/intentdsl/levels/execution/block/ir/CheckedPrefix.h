#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::block {
// Split a proven causal prefix in the checked product. Return the unmasked
// loop so a target can isolate its empty edge before native pipelining.
mlir::scf::ForOp splitCheckedPrefix(mlir::func::FuncOp fn);
} // namespace intentdsl::block
