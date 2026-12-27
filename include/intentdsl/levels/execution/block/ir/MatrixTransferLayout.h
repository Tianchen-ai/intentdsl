#pragma once

#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::block {
// A descriptor pipeline can reuse the read buffers for the final output.
// The exit supplies its stage count and the concurrency at which to model
// saturated panel service. Neither is a constraint on legal launch rows.
struct StagedMatrixTransfer {
  int64_t overlap;
  int64_t (*stages)(mlir::DictionaryAttr);
  // A user-pinned transfer must not be changed by the owner scheduler.
  bool chooseTransfers = false;
};

// The exit can bind the original, strided outer axes of a window directly.
// Report the peak simultaneously live shared bytes per CTA, not the sum
// of allocations whose lifetimes end at the last panel.
struct WindowDescriptorPipeline {
  int64_t sharedPerSM, overlap;
  int64_t (*sharedBytes)(int64_t m, int64_t n, int64_t k, int64_t resultBytes,
                         mlir::DictionaryAttr native);
};

inline bool amortizesMatrixDescriptor(int64_t depth, llvm::ArrayRef<int64_t> tile) {
  if (depth <= 0 || tile.size() != 3 || tile[2] <= 0)
    return false;
  int64_t panels = llvm::divideCeil(depth, tile[2]);
  return panels >= 8 || (tile[0] * tile[1] >= 4096 && panels >= 4);
}

bool matrixDescriptorCompatible(llvm::ArrayRef<int64_t> shape,
                                llvm::ArrayRef<int64_t> strides,
                                llvm::ArrayRef<int64_t> tile, int64_t bytes);
} // namespace intentdsl::block
