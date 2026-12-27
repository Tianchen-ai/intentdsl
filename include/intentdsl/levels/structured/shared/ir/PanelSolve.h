#pragma once
#include "intentdsl/levels/structured/shared/ir/PanelCarry.h"

namespace intentdsl::shared {
// A batched, private matrix expression. Optional solves consume square FP32
// matrices and read only entries below the diagonal. Independent complete
// slabs may instead feed a DAG of ordinary products. Both use the author's
// KIR for the surrounding expressions, including all rounding boundaries.
struct PanelSolve {
  struct Shape {
    int64_t rows = 0, columns = 0;
    int64_t elements() const {
      return rows ? rows * (columns ? columns : 1) : 1;
    }
    bool operator==(const Shape &) const = default;
  };
  mlir::func::FuncOp function;
  mlir::Value destination;
  llvm::SmallVector<int64_t> outer;
  // A disjoint slab inside a view. A component is a constant, an owner
  // coordinate (optionally grouped), a lane, or owner * width + lane.
  struct Coordinate {
    int64_t owner = -1, divisor = 1, width = 1, lane = -1, offset = 0;
  };
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Coordinate, 5>> views;
  llvm::SmallVector<mlir::Value> domainViews;
  llvm::SmallVector<int64_t> domainAxes;
  llvm::SmallVector<mlir::Operation *> body;
  llvm::DenseMap<mlir::Value, Shape> shapes;
  llvm::DenseMap<mlir::Operation *, PanelWindow> windows;
  llvm::DenseMap<mlir::Operation *, mlir::Value> lower;
  bool reassociate = true;
  bool sourceDot = false;
  static std::optional<PanelSolve> analyze(mlir::func::FuncOp,
                                           const CallFacts &);
  static std::optional<PanelSolve> analyzeProducts(mlir::func::FuncOp,
                                                  const CallFacts &);
};
namespace panel {
// The projection describes the original logical view. Consumers choose
// private tiles independently and must still verify strides and aliases.
struct RectangularView {
  mlir::Value data;
  PanelSolve::Shape shape;
  llvm::SmallVector<PanelSolve::Coordinate, 5> axes;
};
std::optional<RectangularView>
rectangularView(mlir::Operation *, llvm::ArrayRef<mlir::Value> owners,
                llvm::ArrayRef<int64_t> extents, const CallFacts &facts);
std::optional<int64_t> integer(mlir::Value, const CallFacts &);
bool coord(mlir::Value, mlir::Value, const CallFacts &);
} // namespace panel
} // namespace intentdsl::shared
