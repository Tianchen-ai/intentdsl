#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/Support/MathExtras.h"
#include <optional>
#include <utility>

namespace intentdsl::block {
// For x in [0, maximum], choose m = ceil(2^s / d).  The extra fraction
// x * (m*d - 2^s) / (2^s*d) must be strictly below 1/d.  Then no residue
// can round into the next quotient. Require a nonoverflowing product.
inline std::optional<std::pair<int64_t, int64_t>>
boundedQuotientScale(int64_t maximum, int64_t d, unsigned bits = 32) {
  if ((bits != 32 && bits != 64) || d <= 0 || d > INT32_MAX ||
      maximum < 0 || maximum > INT32_MAX)
    return std::nullopt;
  int64_t limit = bits == 32 ? INT32_MAX : INT64_MAX;
  for (int64_t s = 1; s <= bits - 2; ++s) {
    int64_t unit = int64_t(1) << s;
    int64_t m = llvm::divideCeil(unit, d);
    if (maximum > limit / m)
      break;
    if (maximum * (m * d - unit) < unit)
      return std::pair{m, s};
  }
  return std::nullopt;
}

// The caller has proved the RHS operation is a lane broadcast in the
// current tile dialect and its target supports native binary64 math.
bool widenHalfQuotient(mlir::arith::DivFOp div, int64_t registerWords);
} // namespace intentdsl::block
