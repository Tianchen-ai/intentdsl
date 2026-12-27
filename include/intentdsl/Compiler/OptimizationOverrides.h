#pragma once

#include "llvm/ADT/StringSet.h"

namespace intentdsl::compiler {
// A disabled contribution and one left at its default can have identical
// intermediate IR. Keep explicit choices visible to later auto-placement
// and cost policies, with the same exit precedence as the driver.
struct OptimizationOverrides {
  llvm::StringSet<> names;
  llvm::StringSet<> disabled;
};
} // namespace intentdsl::compiler
