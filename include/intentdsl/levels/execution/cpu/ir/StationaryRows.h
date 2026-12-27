// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/execution/cpu/ir/Task.h"

namespace intentdsl::cpu {
constexpr int64_t minimumStationaryPackets = 4;

// A column packet represents simultaneous owners. Use the private layout
// only if the original widened strips would occupy the register file, and
// enough packets fit to amortize transposition over independent updates.
inline int64_t stationaryPackets(const RowMachine &machine, int64_t owners,
                                 int64_t grain, int64_t batch, int64_t features,
                                 int64_t steps, int64_t fields, int64_t terms) {
  int64_t lanes = machine.vectorBits / 32;
  if (!machine.vectorPrivateTransfers || lanes < 2 || !llvm::isPowerOf2_64(lanes) ||
      machine.ownerRegisters < 2 || batch < 2 || features < 2 * lanes ||
      features % lanes || steps < 2 * lanes || !fields || !terms ||
      features / lanes < int64_t(llvm::divideCeil(machine.ownerRegisters, batch)))
    return 0;
  // One common value plus two partial sums, carry fields and pointwise
  // terms per packet. Reserve half of L1 for other operands and outputs.
  int64_t regs = fields + 2 + terms;
  auto limit = std::min(machine.privatePanelBytes, machine.l1CacheBytes / 2);
  if (machine.ownerStackBytes) limit = std::min(limit, machine.ownerStackBytes);
  int64_t groups = 1;
  while (2 * groups * regs + 1 <= machine.ownerRegisters &&
         2 * groups * lanes <= limit / int64_t(sizeof(float)) / features &&
         grain % (2 * groups * lanes) == 0 && owners % (2 * groups * lanes) == 0)
    groups *= 2;
  return groups >= minimumStationaryPackets ? groups : 0;
}

bool projectStationaryRows(mlir::Operation &, const RowMachine &, const CallFacts &,
                           int64_t owners, int64_t grain, int64_t batch);
} // namespace intentdsl::cpu
