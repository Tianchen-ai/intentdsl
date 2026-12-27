#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/SetVector.h"
#include <array>
#include <optional>

namespace intentdsl::block {
// The operands used by native transfers are scalar integer expressions
// over loop invariants and the current induction variable.
bool collectPanelIndex(mlir::Value, mlir::scf::ForOp, llvm::SetVector<mlir::Operation *> &);

// The exit supplies its concrete transfer and hardware legality check.
// Only the order within one iteration may change.
using PanelReads = std::array<mlir::Operation *, 2>;
std::optional<PanelReads> issuePanelReads(mlir::scf::ForOp, int64_t availableBytes,
    llvm::StringRef transfer, llvm::function_ref<bool(mlir::Operation *)> eligible);
} // namespace intentdsl::block
