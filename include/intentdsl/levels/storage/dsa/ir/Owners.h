#pragma once
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace intentdsl::dsa {
// Shared native lane operations for independent maps and ordered updates.
bool canStepVectorize(mlir::Operation &, const llvm::DenseSet<mlir::Value> &);
bool hasDisjointOwnerOffsets(llvm::ArrayRef<int64_t>, llvm::ArrayRef<int64_t>);
mlir::LogicalResult bindProductTile(mlir::func::FuncOp fn,
                                    const intentdsl::compiler::TargetProfile &profile,
                                    bool install);
mlir::LogicalResult verifyOwners(mlir::func::FuncOp,
                                 const intentdsl::compiler::TargetProfile &,
                                 bool supplied);

mlir::LogicalResult ownerVectors(mlir::func::FuncOp, bool assign,
                                 int64_t budget);
mlir::LogicalResult scheduleStreams(mlir::func::FuncOp,
                                    const intentdsl::compiler::TargetProfile &,
                                    int64_t privateBytes, bool install);
class OwnerChoiceAttr;
struct OwnerBatch {
  struct View {
    mlir::Value value;
    int64_t width;
    bool invariant, output;
  };
  llvm::SmallVector<View> views;
  int64_t owners = 0, vectorWork = 0, scalarWork = 0, workspace = 0;
  int64_t batch = 1, depth = 1, scalarOffset = 0;
  // The unbatched stream path can keep a separate widened input row.
  // A complete prefix chain already contains that row in its live panel.
  int64_t widenedRowBytes = 0;
  bool shared = false;
  // An identity transfer publishes the current input bank directly.
  bool forwardInput = false;
  // Incoming rows alternate banks. A complete widening chain can drain
  // the previous output during computation, fencing before narrowing
  // writes the single output bank. Other streams drain at the loop head.
  int64_t banks(const View &v) const {
    if (forwardInput && v.output)
      return 0;
    return v.output || (v.invariant && shared) ? 1 : depth;
  }
  int64_t stagedBytes() const;
  int64_t workspaceFor(int64_t savedLanes) const {
    return workspace - (savedLanes > 0 ? widenedRowBytes : 0);
  }
};
// Vector lane operations avoided per owner by reusing complete prefixes.
int64_t batchPrefixSavings(mlir::Block &, const OwnerBatch &);
// Byte offset at which scalar results can safely follow a reused FP32 panel.
int64_t batchScalarOffset(mlir::Block &, const OwnerBatch &, int64_t available);
std::optional<OwnerBatch>
ownerBatchFacts(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult bindOwnerBatch(mlir::func::FuncOp,
                                   const intentdsl::compiler::TargetProfile &,
                                   mlir::DictionaryAttr);
mlir::LogicalResult bindOwnerBatch(mlir::func::FuncOp,
                                   const intentdsl::compiler::TargetProfile &,
                                   OwnerChoiceAttr, bool install);
std::optional<OwnerBatch> readOwnerBatch(mlir::Operation &space);
bool ownerValueDependsOn(mlir::Value v, mlir::Value target);

struct PrivateRows {
  llvm::SmallVector<mlir::Value> views;
  llvm::DenseSet<mlir::Value> writes;
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> prefixes;
  struct WindowFold {
    mlir::scf::ForOp loop;
    mlir::Value samples, weights;
    int64_t taps;
  };
  std::optional<WindowFold> windowFold;
  mlir::Operation *pointwise = nullptr;
  llvm::SmallVector<mlir::Value> inputs, temporaries;
  int64_t workArrays = 0;
  int64_t lanes = 1;
  int64_t bytes = 0;
};
std::optional<PrivateRows> privateRows(mlir::func::FuncOp,
                                       const intentdsl::compiler::TargetProfile &);
mlir::Block &createKeyFilter(mlir::OpBuilder &b, mlir::Location loc);
llvm::SmallVector<mlir::Operation *, 1> keyFilters(mlir::Block &block);
mlir::LogicalResult scheduleOwners(mlir::func::FuncOp,
                                   const intentdsl::compiler::TargetProfile &,
                                   bool install);
mlir::LogicalResult bindKeyedIterations(mlir::func::FuncOp,
                                        const intentdsl::compiler::TargetProfile &,
                                        int64_t &launchTile, bool install);

struct StreamTransfer {
  mlir::Operation *access;
  int64_t offset, axis, steps, width;
};

struct OwnerStreams {
  llvm::SmallVector<StreamTransfer, 8> transfers;
  int64_t bytes = 0;
};

// Global reads shared by a carry panel and SIMD-column accesses that
// remain private to each logical owner, per step.
struct RecurrenceTraffic {
  int64_t columns, depth, steps;
  double sharedBytes, columnBytes, requests;
  int64_t stripBytes = 0;
};
std::optional<RecurrenceTraffic>
recurrenceTraffic(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);

mlir::LogicalResult scheduleStrip(mlir::func::FuncOp, mlir::scf::ForOp,
                                  unsigned ownerAxis, bool install);
inline mlir::Value panelSource(mlir::Value v) {
  while (auto *op = v.getDefiningOp()) {
    if (op->hasAttr("dsa.member_offsets"))
      break;
    auto name = op->getName().getStringRef();
    if (name != "arith.extf" && op->getName().stripDialect() != "lane_splat")
      break;
    v = op->getOperand(0);
  }
  return v;
}
struct PanelFoldSupply {
  mlir::Type element;
  unsigned rowAxis = 0;
  int64_t rows = 0;
  int64_t span = 0;
  int64_t wramBytes = 0;
  int64_t localBytes = 0;
  int64_t ownerTransferSites = 0;
  int64_t ownerTransferBytes = 0;
  int64_t stripTransferSites = 0;
  int64_t stripTransferBytes = 0;
  llvm::SmallVector<int64_t, 3> scratchOffsets;
  llvm::DenseMap<mlir::Operation *, int64_t> memberWidths;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Type, 2>> residentTypes;
  llvm::DenseSet<mlir::Operation *> ownerUniform;
  llvm::DenseSet<mlir::Operation *> prefixRestricted;
  llvm::DenseMap<mlir::Operation *, int64_t> pagedReads;
  mlir::Operation *onlinePeak = nullptr, *onlineMass = nullptr;
  mlir::Operation *retainedPanel = nullptr;
  mlir::Operation *cacheProducer = nullptr, *cacheConsumer = nullptr;
  mlir::Operation *cacheRead = nullptr;
  unsigned onlineResult = 0;
  mlir::DictionaryAttr onlineMath;
  bool needsStripIndices = false;
  int64_t divisionGroupRows = 1;
  llvm::SmallVector<int64_t> paddedWidths; // logical width, local row pitch
};

OwnerStreams ownerStreams(mlir::func::FuncOp,
                          const intentdsl::compiler::TargetProfile &);

std::optional<PanelFoldSupply> panelFoldSupply(
    mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &,
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<int64_t>> *opOffsets =
        nullptr);
// Bind the SSA sites as well as the chosen extents: replay never enumerates
// candidate batch sizes or repeats capacity-dependent private-row selection.
mlir::LogicalResult bindOwnerAccesses(mlir::func::FuncOp,
                                      const std::optional<PrivateRows> &,
                                      bool install);
std::optional<PrivateRows> readPrivateRows(mlir::func::FuncOp);
struct OwnerTicketBatch {
  mlir::Value keys, counters, member;
  mlir::Operation *read, *fetch;
  int64_t rows, width, bins, bytes;
};
std::optional<OwnerTicketBatch> ownerTicketBatch(
    mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
} // namespace intentdsl::dsa
