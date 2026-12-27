#pragma once
#include "intentdsl/levels/storage/dsa/ir/Supply.h"

namespace intentdsl::dsa {
// The ordinary budget leaves space for implementations that introduce
// unplanned local scratch. A program whose allocations are all explicit
// needs only the backend's stack reserve. Rechecked at dsa@supplied.
struct ExplicitStorage {
  int64_t stackReserve;
  static int64_t budget(const compiler::TargetProfile &profile) {
    auto caps = profile.services.get<LocalSupply>();
    if (!caps)
      return 0;
    auto limit = profile.services.get<ExplicitStorage>();
    if (!limit || limit->stackReserve < 0)
      return std::min(caps->capacity, caps->budget);
    return std::max<int64_t>(0, caps->capacity - limit->stackReserve);
  }
};
} // namespace intentdsl::dsa
