#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::compiler {
struct TargetProfile;
struct Pipeline;
}
namespace mlir {
class ModuleOp;
class OpPassManager;
}
namespace intentdsl::block {
void registerMappedProduct(intentdsl::compiler::Pipeline &);
mlir::LogicalResult verifyCompanionStages(llvm::ArrayRef<mlir::func::FuncOp> stages,
                                         mlir::func::FuncOp main,
                                         llvm::StringRef entryAttr,
                                         llvm::StringRef tileOp);
mlir::LogicalResult
verifyTileProgram(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &,
                  llvm::function_ref<bool(mlir::Operation &)> provesNarrow);
struct Tiles;
struct OwnerMachine;
// A worker handles consecutive samples of one column. Independent
// workers cover a bounded time interval and the contiguous column axis.
struct WindowPanel {
  int64_t columns, steps, maxElements;
};
struct UniformBranchCost {
  unsigned control = 0;
  unsigned unpackOperand = 0;
  unsigned repackResult = 0;
};
struct OwnerAccess {
  // Return false when elementwise coordinates must be retained.
  bool (*rectangle)(Tiles &, mlir::Operation &, llvm::ArrayRef<mlir::Value>,
                    int64_t rows, mlir::Value stored,
                    mlir::Value &result) = nullptr;
  mlir::Value (*panel)(Tiles &, mlir::Operation &, llvm::ArrayRef<mlir::Value>,
                       mlir::Value start, int64_t span,
                       int64_t width) = nullptr;
  bool scalarBroadcastRead = false;
  bool nativeTileGather = false;
  bool nativeTileHistogram = false;
  int64_t minMmaRows = 0;
  bool (*groupedPanel)(Tiles &, mlir::Value view,
                       llvm::ArrayRef<mlir::Value> coords, int64_t panelAxis,
                       mlir::Value panelBase, int64_t panelSpan,
                       int64_t sliceAxis, int64_t sliceWidth, int64_t rows,
                       llvm::SmallVectorImpl<mlir::Value> &slices) = nullptr;
  int64_t scatterPanelWidth = 0;
  mlir::Value (*sortKeys)(Tiles &, mlir::Value) = nullptr;
  mlir::Value (*extractColumn)(Tiles &, mlir::Value tile,
                               mlir::Value uniformIndex) = nullptr;
  UniformBranchCost uniformBranch;
  bool (*countStrip)(int64_t bins, int64_t points) = nullptr;
  // Largest source row on which native gather is preferred for a
  // single dynamic element. Zero leaves the native path unrestricted.
  int64_t scalarGatherWidth = 0;
  // Complete rows of signed ranks and opaque i32 payloads. Return the
  // payload at the first maximum and its zero-based member coordinate.
  std::pair<mlir::Value, mlir::Value> (*stableRowPick)(
      Tiles &, mlir::Value ranks, mlir::Value payload) = nullptr;
};
void expandOwnerPrograms(mlir::OpPassManager &, llvm::StringRef unit,
                         OwnerAccess access, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyOwnerFragments(mlir::ModuleOp,
                                         const intentdsl::compiler::TargetProfile &);
} // namespace intentdsl::block
