// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"
#include <optional>

namespace intentdsl::shared {
// For each ordered step p, a scalar publication at (r, p) precedes a
// pointwise update of (r, c), r > p and c > p. A read can also use row p.
// The proof concerns storage and iteration order, independent of the formula.
struct PrivateSweep {
  mlir::scf::ForOp columns;
  mlir::Value buffer, update;
  int64_t pitch, reads;

  // An optional straight-line FP32 subgraph. A load has a row base,
  // a lane-wise operation uses SSA operands. The store terminates the map.
  struct Step {
    mlir::Operation *op;
    mlir::Value base;
  };
  llvm::SmallVector<Step> map;
};

// A complete two-dimensional view traversed in private storage order.
struct PrivateCopy {
  mlir::scf::ForOp rows, columns;
  mlir::Value view, buffer, rowBase;
  int64_t height, width;
  bool toPrivate;
};

bool isLocalArithmetic(mlir::Operation &);
std::optional<PrivateCopy> analyzePrivateCopy(mlir::scf::ForOp rows);
std::optional<PrivateSweep> analyzePrivateSweep(mlir::scf::ForOp rows);
} // namespace intentdsl::shared
