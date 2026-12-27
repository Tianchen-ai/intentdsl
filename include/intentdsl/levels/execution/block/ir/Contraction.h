#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/ContractionShape.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"

namespace intentdsl::block {
// Complete microarchitecture-specific rows are contributed by the exit.
struct MatrixTile {
  int64_t m, n, k;
  std::string native;
  mlir::DictionaryAttr parameters(mlir::MLIRContext *) const;
  std::string operation = {};
  int64_t maxOperandBytes = 0;
  bool (*accepts)(mlir::Operation *domain, int64_t depth,
                  const CallFacts &facts) = nullptr;
  // Explicit residency requested from a native asynchronous tile scheduler.
  unsigned pipelineResidentCTAs = 0;
};
bool simtF32Contract(mlir::Operation *domain, int64_t depth, const CallFacts &facts);
// Direct row-major half-width inputs, optionally with one leading batch.
bool directHalfPanels(mlir::Operation &dot, const CallFacts &facts, int64_t rank);
struct MatrixTarget {
  // A target may consume packed groups directly, or require two complete
  // rectangular arrays. Native MX units can require matching operand formats.
  enum class ScaledAccess { None, MaskedTiles, CompleteArrays };
  ScaledAccess scaledAccess = ScaledAccess::None;
  bool nativeScaledDot = false, mixedScaledDot = false;
  int64_t simtTileFmas = 0;
  int64_t simtFoldFmas = 0;
  // Free-axis issue width with a resident FP32 triangular inverse.
  int64_t simtSolveColumns = 0;
  std::vector<MatrixTile> tiles;
  std::string estimate;
  std::map<std::string, std::vector<std::string>> implementations;
  bool flatRecordBitPlanes = false;
  bool supportsSplitGroupedRhs = false;
  kir::MatrixFeatures structured;
  int64_t sparseFilterChannels = 0;
  bool flatSplitDequant = false;
  double splitDequantWriteScale = 1.0;
  int64_t l2CacheBytes = 0;
  double smMmaOpsPerNs = 0.0;
  // Some devices issue individual warp matrix instructions with both
  // fragments in registers. A zero warp count carries no such estimate.
  struct RegisterFragments {
    int64_t rows = 0, columns = 0, warps = 0;
    bool splitZeroLeft = false;
    // Independent K loops can use this many buffered operand pairs.
    int64_t streamStages = 0;
  };
  RegisterFragments fragments;
  std::string libraryGemmImpl;
  double librarySmMmaOpsPerNs = 0.0;
  enum class GlobalTransfer { None, Descriptor, Rectangular };
  GlobalTransfer globalTransfer = GlobalTransfer::None;
  // A target opts in only if it can issue a complete independent sweep
  // followed by a second launch reading the same FP32 workspace.
  llvm::json::Object segmentPartialLaunch;
  bool allowTensorMemory = false;
  // Per-SM output area of the ordinary team before widening the
  // accumulator. With zero, a single matrix needs a cache-fit proof to
  // share the batch wave estimate.
  int64_t denseWaveElements = 0;
  // Projection estimates must use the same layout and transfer predicate
  // as target legalization. An absent predicate supplies no such proof.
  bool (*panelTransfer)(mlir::Operation *, mlir::func::FuncOp, bool) = nullptr;
};
const MatrixTile *findMatrixTile(mlir::Operation *, llvm::ArrayRef<int64_t>,
                                 const intentdsl::compiler::TargetProfile &,
                                 mlir::DictionaryAttr native = {});
bool supportsMatrixTile(mlir::Operation *, mlir::Attribute,
                        const intentdsl::compiler::TargetProfile &);

llvm::Expected<kir::ContractionShape> matrixShape(mlir::Operation *domain,
                                                  const CallFacts &);
using VerifyPanelSetup =
    llvm::function_ref<mlir::LogicalResult(mlir::Operation &)>;
mlir::LogicalResult verifyTiledMatrix(mlir::func::FuncOp,
                                      const intentdsl::compiler::TargetProfile &,
                                      llvm::StringRef dialect);
mlir::LogicalResult verifyTiledMatrix(mlir::func::FuncOp,
                                      const intentdsl::compiler::TargetProfile &,
                                      llvm::StringRef dialect,
                                      VerifyPanelSetup);
llvm::Error emitMatrixPackage(mlir::func::FuncOp, llvm::StringRef source,
                              llvm::raw_pwrite_stream &, unsigned version,
                              llvm::json::Object nativeViews = {});
} // namespace intentdsl::block
