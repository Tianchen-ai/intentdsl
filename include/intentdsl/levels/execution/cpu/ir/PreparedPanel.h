// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <cstdint>
#include <vector>

namespace intentdsl::cpu {
// Larger fixed-width products supported by an exit. Each row/packet
// pair keeps one live accumulator in addition to the RHS and temporaries.
struct RegisterPanelTiles {
  struct Tile { int64_t rows, packets; };
  std::vector<Tile> choices;
  int64_t scratchRegisters = 0;
  int64_t minimumDepth = 1;
  // A requested register tile must cover every inline site without a
  // differently shaped cleanup kernel.
  bool exact = false;
};

// A host can prepare one reusable plan for the worker. The execution level
// owns packing and the surrounding recurrence. Every use of one plan must
// agree on overwrite versus adding to the unscaled private FP32 accumulator.
struct PreparedPanel {
  llvm::StringRef implementation;
  bool (*accepts)(int64_t m, int64_t n, int64_t k);
  bool supportsAccumulation = false;
  // add_C applies the incoming accumulator after a fresh K reduction.
  // Keeping C live across each individual FMA is a different operation.
  bool canAddPartial(mlir::Operation *op) const {
    auto fn = op->getParentOfType<mlir::func::FuncOp>();
    return supportsAccumulation && op->hasAttrOfType<mlir::UnitAttr>("cpu.reassoc_dot") &&
           fn && !fn->hasAttr("kir.strict_numerics") && !op->hasAttr("cpu.separate_product") &&
           fn->getAttrOfType<mlir::StringAttr>("kir.fp_contract") == "on" &&
           fn->getAttrOfType<mlir::StringAttr>("kir.normalization") != "source";
  }
};
} // namespace intentdsl::cpu
