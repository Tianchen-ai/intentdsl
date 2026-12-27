// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"

namespace intentdsl::cpu {
// One physical row group can span consecutive outer owners. Padding, when
// present, is part of the work, but never part of the logical result.
struct SegmentLayout {
  int64_t rows, members, paddedOwners, privateBytes;
  bool matrix;
};
std::optional<SegmentLayout> planSegmentLayout(
    const shared::SegmentProducts &, mlir::Operation &, const RowMachine &,
    int64_t grain, bool automaticWidth, int64_t owners,
    mlir::IntegerAttr axis, int64_t batch, int64_t fieldCount);

} // namespace intentdsl::cpu
