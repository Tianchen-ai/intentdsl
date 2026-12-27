#pragma once
#include "llvm/Support/MathExtras.h"
#include <cstdint>

namespace intentdsl::block {
// Plan only the launch width. Iteration counts always come from the actual
// runtime endpoints, even for empty segments and a single long segment.
inline int64_t segmentWorkers(int64_t m, int64_t n, int64_t batches,
                              int64_t tm, int64_t tn, int64_t participants) {
  if (m <= 0 || n <= 0 || batches <= 1 || tm <= 0 || tn <= 0 || participants <= 0)
    return 0;
  int64_t rows = llvm::divideCeil(m, tm), columns = llvm::divideCeil(n, tn);
  // A skewed offset table can leave just one long segment. Reserve two
  // waves in that segment, so its tail can hide the final partial wave.
  int64_t workers = llvm::divideCeil(rows, batches);
  uint64_t waveRows = llvm::divideCeil(uint64_t(participants) * 2, uint64_t(columns));
  if (rows <= 1 || uint64_t(workers) < waveRows)
    return 0;
  return workers;
}
} // namespace intentdsl::block
