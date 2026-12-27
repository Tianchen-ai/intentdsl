#pragma once
#include <cstdint>

namespace intentdsl::block {
struct MatrixTarget;
struct OwnerMachine;

// Native rectangular issue for a full contraction inside an ordered
// 16-bit update. The incoming tile survives the FP32 partial reduction.
struct OrderedPanelIssue {
  int64_t rows, columns, depth, operandBits;
  // Nonzero means the tile requires this team, including at replay.
  // Do not make the larger register budget visible to other programs.
  int64_t workerWarps = 0;
  bool fits(const MatrixTarget &, const OwnerMachine &) const;
};

// An unobserved relaxed reduction may assign different update slices to
// independent workers. An issue owns its dot, never the destination.
struct AtomicPanelIssue {
  int64_t rows, columns, depthBytes, warps, occupancy;
  int64_t stages, overheadBytes;
  int64_t depth(int64_t bits) const { return depthBytes * 8 / bits; }
  bool fits(const MatrixTarget &, const OwnerMachine &, int64_t bits) const;
};
} // namespace intentdsl::block
