#pragma once
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include <algorithm>

namespace intentdsl::block_pipeline {
// Register-fed matrix multiplies replicate A along the warp-column axis
// and B along warp rows. Minimize duplicate fragments over legal layouts
// of the target worker team for one complete packed operand panel.
inline int64_t duplicateFragmentWords(const block::MatrixTarget &target,
                                      int64_t rows, int64_t cols, int64_t depth,
                                      int64_t operandBits = 16, int64_t workers = 0) {
  auto layout = target.fragments;
  if (workers && layout.warps)
    layout.warps = workers;
  if (layout.warps < 2 || layout.rows < 1 || layout.columns < 1)
    return 0;
  int64_t best = INT64_MAX;
  for (int64_t m = 1; m <= layout.warps; ++m) {
    int64_t n = layout.warps / m;
    if (m * n != layout.warps || rows % (m * layout.rows) ||
        cols % (n * layout.columns))
      continue;
    int64_t extra = ((n - 1) * rows + (m - 1) * cols) * (depth * operandBits / 32);
    best = std::min(best, extra);
  }
  return best == INT64_MAX ? 0 : best;
}
} // namespace intentdsl::block_pipeline
