#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
namespace intentdsl::cpu {
// Owner exits execute their launch and implicit barrier in a synchronous host
// program. A join on the completed launch has no remaining work to schedule.
struct JoinSynchronousTask : mlir::RewritePattern {
  explicit JoinSynchronousTask(mlir::MLIRContext *context)
      : RewritePattern("cpu.join", 1, context) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op, mlir::PatternRewriter &rw) const override {
    auto *completion = op->getOperand(0).getDefiningOp();
    if (!completion || !completion->hasAttr("cpu.synchronous_completion"))
      return rw.notifyMatchFailure(op, "task's synchronous launch is not materialized");
    rw.eraseOp(op);
    return mlir::success();
  }
};

inline bool isTaskPrivateBuffer(mlir::Value value) {
  auto *def = value.getDefiningOp();
  return def && def->hasAttr("cpu.task_private");
}

inline mlir::Operation *taskSetupEnd(mlir::Block &body) {
  mlir::Operation *end = &body.front();
  // Consumers bind the interval before cloning [first, end). Never give
  // them a reversed range when a task contains no other setup operations.
  if (end->getName().getStringRef() == "cpu.task_interval")
    end = end->getNextNode();
  for (auto &op : body)
    if (op.hasAttr("cpu.task_setup"))
      end = op.getNextNode();
  return end;
}

inline mlir::Operation *taskInterval(mlir::Block &body) {
  auto &first = body.front();
  return first.getName().getStringRef() == "cpu.task_interval" ? &first
                                                            : nullptr;
}

void registerPrivatePanelContract(compiler::Pipeline &, llvm::StringRef estimator);

struct RowMachine {
  // Expose supported scalar instructions before analyzing loop vectorization.
  void (*legalizeScalars)(mlir::OpPassManager &) = nullptr;
  int64_t vectorBits, workers;
  unsigned packedOwners = 0;
  // Maximum number of distinct outputs retaining one packed activation.
  unsigned packedRecordColumns = 0;
  bool partialMoments = true;
  llvm::StringRef recordTree;
  llvm::StringRef maximumTree, minimumTree;
  bool relaxedFloatAdd = false;
  llvm::StringRef panelProduct, orderedPanelProduct, indexedPanelProduct, panelMoment;
  // A scalable target binds a physical register group after CPU scheduling.
  // Fixed-width exits consume the same panel as explicit vector SSA.
  int64_t panelRegisterGroup = 0;
  // Independent FP32 exponential maps. This width never authorizes a
  // reduction tree, a different accumulation order or a denormal flush.
  int64_t expPacketLanes = 0;
  unsigned repeatedScoreOwners = 0;
  unsigned orderedMatrixOwners = 0;
  // Local implementations are supplied by the terminal target. An empty
  // slot means that only the generic vector path is available for this type.
  llvm::StringRef scoreF16, scoreBF16, scoreF32;
  llvm::StringRef foldF16, foldBF16;
  // Two adjacent BF16 elements in each input contribute to one FP32 lane.
  llvm::StringRef bf16ReductionPairs;
  llvm::StringRef scoreKernel(mlir::Type t) const {
    if (t.isF16()) return scoreF16;
    if (t.isBF16()) return scoreBF16;
    return t.isF32() ? scoreF32 : llvm::StringRef{};
  }
  llvm::StringRef foldKernel(bool bf16) const {
    return bf16 ? foldBF16 : foldF16;
  }
  bool workerOutputFtz = false;
  unsigned f16DotRows = 1, bf16DotRows = 1;
  bool separateValueProjection = false;
  // Static cyclic worksharing can repeatedly assign the longest rows of a
  // triangular fold to the same worker on each independent plane.
  bool powerOfTwoFoldAccumulator = false;
  bool staticCyclicFoldTasks = false;
  unsigned orderedValueMinColumns = 1, orderedValueColumnMultiple = 1;
  // Width of a downstream score contraction. Zero covers the complete key
  // panel.
  unsigned orderedDotTokens = 0;
  // Score and value panels accept partial member vectors and odd dot pairs.
  bool handlesPanelTails = false;
  int64_t ownerStackBytes = 0, ownerRegisters = 0;
  // Storage for an addressable private tile is a selection budget,
  // separate from a hard limit on the worker's entire stack frame.
  int64_t privateTileBytes = 0;
  int64_t l1CacheBytes = 0, l2CacheBytes = 0, l3CacheBytes = 0;
  int64_t pageBytes = 0;
  unsigned maxVectorElements = 0;
  static constexpr unsigned streamedDotTokens = 16;
  // Flat owner-vector primitives advertised by the target.
  unsigned ownerVectorLanes = 0, narrowOwnerVectorLanes = 0;
  int64_t ownerStreamGrainLimit = 0;
  bool rankOneOwnerSlices = false, unsignedOwnerCompare = false;
  bool unorderedOwnerNE = false, ieeeOwnerExtrema = false;
  bool sharedOwnerSlices = false;
  bool clampOwnerPrefixes = false;
  unsigned windowUnrollBudget = 0;
  bool panelRowSweeps = false; // Runtime panels with bounded private scratch.
  bool materializeMatrixScores = false;
  bool vectorPrivateTransfers = false;
  // Per-lane minimum and exponential have the scalar error bound, NaN
  // propagation and subnormal behavior. No approximate-math opt-in needed.
  bool uniformPanelMath = false;
  // Per-worker allowance for widened right panels shared across row blocks.
  int64_t privatePanelBytes = 0;
  // Optional storage outside the worker stack, scoped to one task.
  int64_t taskWorkspaceBytes = 0;
  bool maskedContiguousLoads = false;
  bool scalarizesMaskedReads = false;
  int64_t sharedFoldRowBytes = 0;
  bool boundWidening = false;
  bool integerNarrowCarry = false;
  int64_t wideningPanel =
      0; // Fixed-width panels supported for mixed-width live values.
};
mlir::LogicalResult verifyTask(mlir::ModuleOp,
                               const intentdsl::compiler::TargetProfile &,
                               llvm::StringRef storage);
llvm::Error realizeLocalValues(mlir::Operation *, mlir::Attribute,
                               const intentdsl::compiler::TargetProfile &,
                               mlir::RewriterBase &,
                               llvm::StringRef realization = "private-values");
} // namespace intentdsl::cpu
