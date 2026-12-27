// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/execution/cpu/ir/SegmentLayout.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedDot.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

namespace intentdsl::cpu {
using namespace mlir;
namespace {
std::optional<SegmentLayout> planPrefixPanel(
    const shared::SegmentProducts &p, Operation &space, const RowMachine &machine,
    int64_t grain, bool automaticWidth, int64_t owners, IntegerAttr axis,
    int64_t batch, int64_t fieldCount) {
  if ((!p.memberValidity && !p.fields && !p.groups) || (p.memberValidity && p.fields) ||
      (p.joined && !p.bounded) ||
      p.memberCount <= 0 || p.width < 4 || p.width > 256 ||
      p.rowCount < 4 || p.depth < 4 || p.columns < 4 ||
      p.depth > 1024 || p.columns > 1024)
    return std::nullopt;
  // Private FP32 packing is useful when the complete K/V buffer alone
  // approaches L1 size. Admit the larger cache only when both inputs and
  // the output can use aligned packets. Keep the scalar tail path separate.
  int64_t width = machine.vectorBits / 32;
  bool packets = (p.memberValidity || p.groups) && machine.vectorPrivateTransfers &&
                 !machine.panelProduct.empty() && width >= 4 && width <= 16 &&
                 llvm::isPowerOf2_64(width) && p.width % width == 0 &&
                 !cast<MemRefType>(p.rows.getType()).getElementType().isF32() &&
                 p.depth % width == 0 && p.columns % width == 0 &&
                 (p.width <= 4 * width || 2 * (p.width / width) + 8 <= machine.ownerRegisters);
  if (!p.joined && (!packets || p.fields || !machine.privatePanelBytes))
    return std::nullopt;
  int64_t limit = packets ? std::max(machine.l1CacheBytes, machine.privatePanelBytes)
                          : machine.l1CacheBytes;
  if (machine.ownerStackBytes)
    limit = limit ? std::min(limit, machine.ownerStackBytes) : machine.ownerStackBytes;
  if (limit <= 0)
    return std::nullopt;
  if (p.groups) {
    // A selected outer group may include several heads only if adjacent
    // row-major tiles map to one physical K/V instance. Do not extend a
    // candidate that requested independent heads across that quotient.
    auto rank = space.getRegion(0).front().getNumArguments();
    if (!packets || p.fields || p.bounded || p.joined || p.memberCount % p.width ||
        p.rowCount > 64 || p.rowCount < 8 || !batch || rank < 2 || p.groups.size() + 1 != rank)
      return std::nullopt;
    int64_t heads = axis ? batch : 1;
    if (heads <= 0 || heads > 256 / p.rowCount ||
        (axis && (axis.getInt() != int64_t(rank) - 2 || p.groups[rank - 2] % heads)))
      return std::nullopt;
    int64_t m = heads * p.rowCount;
    int64_t bytes = 4 * (m * (p.depth + 2 * p.columns + p.width + 5) +
                         p.width * std::max(p.depth, p.columns));
    if (grain % m || !owners || owners % m || bytes > limit - 1024)
      return std::nullopt;
    return SegmentLayout{m, p.width, 0, bytes, true};
  }
  // Only the normalized joint update admits a wider score origin. Keep
  // the logical cut and the explicit experimental width unchanged. Model
  // the FP32 K/V slot and a narrow input stream against the private L1.
  int64_t strip = p.width;
  if (automaticWidth && packets && p.joined && p.memberValidity && p.bounded &&
      machine.privatePanelBytes && p.rowCount % p.width == 0) {
    int64_t pitch = std::max(p.depth, p.columns);
    int64_t capacity = machine.l1CacheBytes / (6 * pitch);
    while (strip < 256 && 2 * strip <= capacity && 2 * strip <= p.rowCount &&
           4 * (strip / width) + 8 <= machine.ownerRegisters &&
           p.memberCount % (2 * strip) == 0)
      strip *= 2;
  }
  // Two row panels, one shared K/V buffer and one score panel. Leave
  // room for the peak, mass, previous-state factors and stack alignment.
  for (int64_t m : {32, 16, 8, 4}) {
    // Share a packed strip across whole logical query groups. On the
    // diagonal the value projection must still respect each group's
    // last present segment. Only fixed-width panels expose row slices.
    const bool sliced = m > p.width && strip > p.width && strip % m == 0 &&
                        m % p.width == 0 && p.rowCount % m == 0 &&
                        !machine.panelRegisterGroup;
    if (grain % m || (!sliced && p.width % m) || p.rowCount < m)
      continue;
    int64_t paddedOwners = 0;
    if (p.rowCount % m) {
      if (!owners || owners % p.rowCount ||
          p.rowCount > std::numeric_limits<int64_t>::max() - m ||
          llvm::MulOverflow(owners / p.rowCount,
                            int64_t(llvm::alignTo(p.rowCount, m)), paddedOwners))
        continue;
    }
    int64_t bytes = 4 * (m * (p.depth + p.columns + strip + 3) +
                         strip * std::max(p.depth, p.columns));
    if (p.fields)
      bytes += 4 * m * (p.columns + fieldCount);
    if (!p.joined)
      bytes += 4 * m * (p.columns + 1);
    if (bytes > limit - 1024)
      continue;
    return SegmentLayout{m, strip, paddedOwners, bytes, true};
  }
  return std::nullopt;
}

int64_t segmentVectorRows(const shared::SegmentProducts &p, const RowMachine &machine,
                          int64_t rank, int64_t grain, IntegerAttr inner, int64_t batch) {
  const int64_t last = rank - 1;
  int64_t axis = inner ? inner.getInt() : last;
  int64_t m = batch;
  if (m < 1 || axis < 0 || axis > last ||
      (p.groups && int64_t(p.groups.size()) != last))
    return 0;
  if (axis != last && (!p.groups || p.groups[axis] % m))
    return 0;
  int64_t parts = p.columns / (machine.vectorBits / 32);
  auto fits = [&](int64_t r) {
    return (!machine.ownerStackBytes ||
            r * p.width <= machine.ownerStackBytes / 4) &&
           r * p.width <= scoreSlotLimit(machine) && grain % r == 0 &&
           (axis != last || p.rowCount % r == 0);
  };
  // Preserve an explicitly scheduled head group. For independent queries
  // packetize adjacent rows only inside a complete owner interval.
  if (m == 1 && !p.groups && !inner) {
    for (int64_t candidate : {4, 2}) {
      if (fits(candidate) &&
          candidate * parts + candidate + 2 <= machine.ownerRegisters) {
        m = candidate;
        break;
      }
    }
  }
  if (!fits(m) || m > 8)
    return 0;
  return m;
}
} // namespace

std::optional<SegmentLayout> planSegmentLayout(
    const shared::SegmentProducts &p, Operation &space, const RowMachine &machine,
    int64_t grain, bool automaticWidth, int64_t owners, IntegerAttr axis,
    int64_t batch, int64_t fieldCount) {
  int64_t lanes = machine.vectorBits / 32;
  if (machine.ownerRegisters < 8 || !lanes || grain <= 0 || batch <= 0 ||
      p.depth % lanes || p.columns % lanes || p.width > scoreSlotLimit(machine) ||
      space.hasAttr("cpu.owner_pitch") || space.hasAttr("cpu.batch_score_window") ||
      space.hasAttr("cpu.explicit_owner_group"))
    return std::nullopt;
  if (auto panel = planPrefixPanel(p, space, machine, grain, automaticWidth,
                                   owners, axis, batch, fieldCount))
    return panel;
  if (p.prefixGroups || !cast<MemRefType>(p.rows.getType()).getElementType().isF16())
    return std::nullopt;
  int64_t m = segmentVectorRows(p, machine, space.getRegion(0).front().getNumArguments(),
                                grain, axis, batch);
  if (!m)
    return std::nullopt;
  return SegmentLayout{m, p.width, 0, 4 * m * p.width, false};
}
} // namespace intentdsl::cpu
