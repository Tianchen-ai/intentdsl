#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"

namespace intentdsl::dsa {
struct OwnerBatch;
struct StreamBuffers {
  mlir::Value pool, rawCache, f32Cache, philoxCache, shiftCache;
  int64_t cachedPitch;
  int64_t scratchOffset, scalarOffset;
  const llvm::DenseMap<mlir::Value, mlir::Value> &batchRows;
  int64_t halfQuotientScratchBytesPerLane = 0;
};

mlir::LogicalResult materializeStreamStrip(mlir::scf::ForOp loop,
                                           const StreamBuffers &buffers,
                                           mlir::RewriterBase &rewriter);
// Use the already placed pool only when every fold consumes a prefix of
// the next map chain. Failure leaves the ordinary single-owner path intact.
using BatchViews = llvm::DenseMap<mlir::Value, mlir::Value>;
bool emitBatchStreams(mlir::OpBuilder &, mlir::Block &, const OwnerBatch &,
                      const StreamBuffers &, llvm::function_ref<BatchViews()> views,
                      llvm::function_ref<void()> drainPrevious);
void emitStreamBatches(
    mlir::OpBuilder &, mlir::Location, const OwnerBatch &,
    mlir::Value participant, mlir::Value end, mlir::Value stride,
    const llvm::DenseMap<mlir::Value, mlir::Value> &storage,
    mlir::Block &source, const StreamBuffers &,
    llvm::function_ref<void(mlir::OpBuilder &, mlir::Value,
                            const llvm::DenseMap<mlir::Value, mlir::Value> &)>);
} // namespace intentdsl::dsa
