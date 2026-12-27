#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::shared {
// A contiguous row interval of a view. The other outer coordinates come
// from the surrounding independent owners in order. The last dimension,
// when present, is an entire feature axis.
struct PanelWindow {
  int64_t axis, length, rows, columns, alias;
  static std::optional<PanelWindow> analyze(mlir::Operation *, mlir::Value step,
                                            int64_t count,
                                            mlir::ValueRange owners,
                                            llvm::ArrayRef<int64_t> extents,
                                            const CallFacts &);
};

// Independent output columns of an ordered matrix recurrence. The left
// factors are common to every column. All other matrix values, including
// the carried state, can be restricted to any contiguous column interval.
struct PanelCarry {
  struct Shape {
    int64_t rows, columns;
    bool split;
    bool operator==(const Shape &) const = default;
  };
  mlir::func::FuncOp function;
  mlir::scf::ForOp loop;
  mlir::Value destination;
  llvm::SmallVector<int64_t> outer;
  int64_t steps, rows, columns;
  llvm::DenseMap<mlir::Value, Shape> shapes;
  llvm::DenseMap<mlir::Operation *, PanelWindow> windows;
  llvm::SmallVector<mlir::Operation *> body;
  static std::optional<PanelCarry> analyze(mlir::func::FuncOp,
                                           const CallFacts &);
};
} // namespace intentdsl::shared
