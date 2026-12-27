// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cpu {
// The leading dimension passed to the local product is in FP32 elements.
// A zero pitch denotes a private tile whose live width is set at dispatch.
inline int64_t independentResultPitch(mlir::func::FuncOp fn, mlir::Value dst,
                                      const CallFacts *facts, int64_t m, int64_t n) {
  auto view = mlir::dyn_cast<mlir::MemRefType>(dst.getType());
  if (!view || view.getRank() != 2 || !view.getElementType().isF32() ||
      !kir::independentOwnerStorage(fn, dst, 2, facts))
    return 0;
  auto arg = mlir::cast<mlir::BlockArgument>(dst);
  auto *shape = facts->shapeOf(dst);
  auto *strides = facts->arguments[arg.getArgNumber()].getAsObject()->getArray("strides");
  if ((*shape)[0].getAsInteger() != m || (*shape)[1].getAsInteger() != n ||
      (*strides)[1].getAsInteger() != 1)
    return 0;
  int64_t pitch = (*strides)[0].getAsInteger().value_or(0);
  return pitch >= n && pitch <= INT32_MAX ? pitch : 0;
}

// Keep a packed right panel on one worker for its entire row sweep.
// Splitting rows would replicate the same B panel across private caches.
// Only replace the 2-D grid if full columns divide the team evenly.
inline int64_t stationaryColumnTeam(mlir::Operation &dot, const kir::ContractionShape &shape,
                                    const RowMachine &machine, int64_t mr, int64_t nr) {
  if (dot.getName().stripDialect() != "contract" || shape.grouped || shape.routed ||
      shape.batches != 1 || shape.k <= 0 || shape.m <= 0 || shape.n <= 0 ||
      mr <= 0 || nr <= 0 || machine.workers <= 1 || machine.l2CacheBytes <= 0 ||
      !mlir::getElementTypeOrSelf(dot.getOperand(0)).isF32() ||
      !mlir::getElementTypeOrSelf(dot.getOperand(1)).isF32() ||
      llvm::divideCeil(shape.m, mr) < 8 || shape.n / nr < 8 || shape.n % nr ||
      (shape.n / nr) % machine.workers)
    return 0;
  __int128 live = ((__int128(nr) + mr) * shape.k + __int128(mr) * nr) * sizeof(float);
  return live <= machine.l2CacheBytes / 8 * 7 ? machine.workers : 0;
}

// Copy complete BF16 words into contiguous reduction rows. A transposed
// operand can use the same paired product contract as a dense operand only
// after this physical preparation has been selected and verified.
inline bool transposeLeftWords(mlir::Operation &dot, const kir::ContractionShape &shape,
                               const CallFacts &facts) {
  if (dot.getName().stripDialect() != "contract" || shape.grouped || shape.routed ||
      shape.k <= 0 || shape.m <= 0 || shape.batches <= 0 ||
      !mlir::getElementTypeOrSelf(dot.getOperand(0)).isBF16())
    return false;
  auto k = dot.getAttrOfType<mlir::IntegerAttr>("lhs_k");
  auto batch = dot.getAttrOfType<mlir::IntegerAttr>("lhs_batch");
  if (!k || !batch || shape.lhs >= facts.arguments.size())
    return false;
  auto *arg = facts.arguments[shape.lhs].getAsObject();
  auto *st = arg ? arg->getArray("strides") : nullptr;
  int64_t row = 0;
  while (row == k.getInt() || row == batch.getInt())
    ++row;
  int64_t banks = batch.getInt() < 0 ? 1 : shape.batches;
  return st && k.getInt() >= 0 && size_t(k.getInt()) < st->size() &&
         size_t(row) < st->size() && (*st)[row].getAsInteger() == 1 &&
         (*st)[k.getInt()].getAsInteger().value_or(0) >= std::max<int64_t>(2, shape.m) &&
         shape.m <= INT64_MAX / 2 / banks / shape.k;
}

// The host assigns a contiguous interval of column panels to each
// worker. It widens A again for each group within that interval.
struct StreamedPanels {
  int64_t group = 0, columnsPerWorker = 0, sweeps = 0;
  double workspaceBytes = 0;
};

inline StreamedPanels streamingPanels(mlir::Operation &dot,
                                     const kir::ContractionShape &shape,
                                     const CallFacts &facts, const RowMachine &machine,
                                     int64_t mr, int64_t nr) {
  if (dot.getName().stripDialect() != "contract" || shape.routed ||
      (!shape.grouped && shape.batches != 1) || shape.batches <= 0 ||
      shape.n <= 0 || shape.k <= 0 || shape.m <= 0 ||
      shape.k > INT64_MAX - 16 || mr <= 0 || nr <= 0 || machine.workers <= 0 ||
      __int128(shape.m) * shape.k < 262144)
    return {};
  auto lhs = mlir::dyn_cast<mlir::BlockArgument>(dot.getOperand(0));
  auto axis = dot.getAttrOfType<mlir::IntegerAttr>("lhs_k");
  if (!lhs || !axis || lhs.getArgNumber() >= facts.arguments.size()) return {};
  auto *arg = facts.arguments[lhs.getArgNumber()].getAsObject();
  auto *strides = arg ? arg->getArray("strides") : nullptr;
  auto elem = mlir::getElementTypeOrSelf(lhs);
  if ((!elem.isF16() && !elem.isBF16()) || !strides || axis.getInt() < 0 ||
      size_t(axis.getInt()) >= strides->size() || (*strides)[axis.getInt()].getAsInteger() != 1)
    return {};

  int64_t columns = llvm::divideCeil(shape.n, nr);
  if (columns < machine.workers) return {};
  // A ragged interval selects a slice of a shared left matrix and one
  // right bank. Indexed routing and independently batched left matrices
  // have a different source coordinate and cannot use this stream.
  if (shape.grouped) {
    auto aBatch = dot.getAttrOfType<mlir::IntegerAttr>("lhs_batch");
    auto bBatch = dot.getAttrOfType<mlir::IntegerAttr>("rhs_batch");
    if (!aBatch || aBatch.getInt() != -1 || !bBatch || bBatch.getInt() < 0 ||
        !kir::contractOffsets(dot) || shape.batches > INT64_MAX / columns ||
        machine.l2CacheBytes <= 0)
      return {};
  }
  int64_t interval = llvm::divideCeil(columns, machine.workers);
  const __int128 left = __int128(mr) * paddedLhsPanelStride(shape.k) * 4;
  const __int128 right = __int128(nr) * shape.k * 4;
  int64_t group = 1;
  // Reserve the same one-eighth of L2 as the other packed schedules.
  // Without a cache probe use a pair and make no cache residency claim.
  auto capacity = machine.l2CacheBytes / 8 * 7;
  for (int64_t n = 2; n <= std::min<int64_t>(4, interval); ++n)
    if (capacity > 0 ? left + n * right <= capacity : n <= 2)
      group = n;
  return {group, interval, int64_t(llvm::divideCeil(interval, group)),
          double(left + group * right)};
}
} // namespace intentdsl::cpu
