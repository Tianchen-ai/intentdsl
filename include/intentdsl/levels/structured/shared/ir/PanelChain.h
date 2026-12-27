#pragma once
#include "intentdsl/levels/structured/shared/ir/PanelCarry.h"
#include "llvm/ADT/MapVector.h"

namespace intentdsl::shared {
// Parallel row slabs of one or more outer products. A private expression
// builds each panel of the left operand from pairwise inner products, maps,
// vector broadcasts and index predicates. The head loop (when present)
// is a separate reduction and retains its own floating-point boundary.
struct PanelChain {
  static constexpr int64_t Row = -1, Member = -2;
  struct Shape {
    int64_t m, n;
    bool operator==(const Shape &) const = default;
    Shape tile(int64_t rows, int64_t members) const {
      auto size = [&](int64_t v) {
        return v == Row ? rows : v == Member ? members : v;
      };
      return {size(m), size(n)};
    }
  };
  struct Read {
    mlir::Value base;
    int64_t divisor;
    bool groupedStep;
  };
  struct Output {
    mlir::Value lhs, rhs, destination, scale;
    mlir::Operation *dot;
    int64_t columns;
  };
  mlir::func::FuncOp function;
  llvm::SmallVector<int64_t> outer;
  int64_t rows = 0, members = 0, group = 1;
  llvm::MapVector<mlir::Value, Shape> shapes;
  llvm::DenseMap<mlir::Value, Read> reads;
  llvm::SmallVector<Output> outputs;
  static std::optional<PanelChain> analyze(mlir::func::FuncOp,
                                           const CallFacts &);
};
} // namespace intentdsl::shared
