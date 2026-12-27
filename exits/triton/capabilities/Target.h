#pragma once
#include "intentdsl/levels/execution/block/ir/TileContracts.h"

namespace intentdsl::itsrc {
inline constexpr block::MatrixOperands matrixOperands{16, true, true, /*minIeeeF32Columns=*/8};
struct TritonTarget {
  bool permitTma = false;
  bool hostDescriptors = false;
  bool hostMatrixDescriptors = false;
  bool hostWindowDescriptors = false;
  bool hostPrefixDescriptors = false;
  bool hostWarpDescriptors = false;
  // Storage per CTA for a complete, offset member interval. Zero keeps
  // the direct addressing path (including a missing host descriptor ABI).
  int64_t shiftedPanelBytes = 0;
  bool scaledMma = false;
  unsigned expandedReductionOps = 0;
  unsigned maxWarps = 0;
  int64_t warpPanelWords = 0;
};
} // namespace intentdsl::itsrc
