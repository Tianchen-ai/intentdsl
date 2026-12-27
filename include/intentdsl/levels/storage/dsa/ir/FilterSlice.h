#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallSet.h"

namespace intentdsl::dsa {
// Full-width contractions over an existing byte pool use explicit,
// constant-offset FP16 or FP32 views. Derive extents from the allocating op in
// both dialects. Dynamic offsets and nested address aliases cannot qualify.
struct PrivatePanelRange {
  mlir::Value base;
  int64_t first, end;
  bool disjoint(PrivatePanelRange other) const {
    return base != other.base || end <= other.first || other.end <= first;
  }
};

template <class View, class Allocation>
std::optional<PrivatePanelRange>
privatePanelRange(mlir::Value value, int64_t rows, int64_t cols,
                  mlir::Attribute local) {
  using namespace mlir;
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || type.getRank() != 1 || !type.getLayout().isIdentity() ||
      type.getMemorySpace() != local ||
      !(type.getElementType().isF32() || type.getElementType().isF16()) ||
      rows <= 0 || cols <= 0 || cols > INT32_MAX / 4 / rows ||
      (type.hasStaticShape() && type.getDimSize(0) < rows * cols))
    return {};
  int64_t unit = type.getElementTypeBitWidth() / 8;
  if (auto raw = value.getDefiningOp<Allocation>()) {
    int64_t count = raw.getElementsAttr().getInt();
    if (count < rows * cols || count > INT32_MAX / unit ||
        (type.hasStaticShape() && type.getDimSize(0) != count))
      return {};
    return PrivatePanelRange{value, 0, unit * rows * cols};
  }
  auto view = value.getDefiningOp<View>();
  if (!view)
    return {};
  Value base = view->getOperand(0);
  auto storage = base.getDefiningOp<Allocation>();
  auto pool = dyn_cast<MemRefType>(base.getType());
  auto offset = getConstantIntValue(view->getOperand(1));
  if (!pool || !storage || pool.getRank() != 1 ||
      pool.getMemorySpace() != local || !pool.getLayout().isIdentity() ||
      !pool.getElementType().isInteger(8) || !offset || *offset < 0 ||
      *offset % 128)
    return {};
  int64_t bytes = storage.getElementsAttr().getInt();
  if (bytes <= 0 || bytes > INT32_MAX || *offset > bytes - unit * rows * cols ||
      (pool.hasStaticShape() && pool.getDimSize(0) != bytes))
    return {};
  return PrivatePanelRange{base, *offset, *offset + unit * rows * cols};
}

template <class View, class Allocation, class Filter>
bool hasFullPanelFilter(mlir::Value filter, mlir::Value source, int64_t n,
                        int64_t k, mlir::Attribute weights,
                        mlir::Attribute local) {
  auto type = mlir::dyn_cast<mlir::MemRefType>(filter.getType());
  auto input = mlir::dyn_cast<mlir::MemRefType>(source.getType());
  auto dst = filter.getDefiningOp<Filter>();
  if (!type || !input || !dst || input.getElementType() != type.getElementType() ||
      type.getMemorySpace() != weights || type.getRank() != 1 ||
      !type.getLayout().isIdentity() || n <= 64 || n % 64 || k <= 0 ||
      k % (type.getElementType().isF32() ? 32 : 64) ||
      !privatePanelRange<View, Allocation>(source, n, k, local))
    return false;
  int64_t capacity = dst.getElementsAttr().getInt();
  return capacity >= n * k && capacity <= INT32_MAX / 4 &&
         (!type.hasStaticShape() || type.getDimSize(0) == capacity);
}

template <class View, class Allocation>
bool disjointPrivatePanels(mlir::Value out, mlir::Value lhs, mlir::Value rhs,
                           int64_t m, int64_t n, int64_t k, mlir::Attribute local) {
  auto a = privatePanelRange<View, Allocation>(lhs, m, k, local);
  auto b = privatePanelRange<View, Allocation>(rhs, n, k, local);
  auto c = privatePanelRange<View, Allocation>(out, m, n, local);
  return a && b && c && a->disjoint(*b) && a->disjoint(*c) && b->disjoint(*c);
}

// The logical filter is a complete [channel, depth] rectangle. The two
// dialects differ in their address space encoding only.
template <class View, class Allocation, class Filter, class Op>
mlir::LogicalResult verifyFilterSlice(Op op, mlir::Attribute weights,
                                      mlir::Attribute local) {
  auto dst = mlir::cast<mlir::MemRefType>(op.getFilter().getType());
  auto src = mlir::cast<mlir::MemRefType>(op.getTransposed().getType());
  auto allocated = [](mlir::Value value, int64_t elements) {
    auto *storage = value.getDefiningOp();
    auto count = storage ? storage->getAttrOfType<mlir::IntegerAttr>("elements")
                         : nullptr;
    return count && count.getInt() == elements;
  };
  int64_t n = op.getColumnsAttr().getInt(), k = op.getDepthAttr().getInt();
  int64_t first = op.getFirstAttr().getInt();
  int64_t slice = op.getSliceDepthAttr().getInt();
  if (dst.getElementType().isF32() || !dst.hasStaticShape()) {
    if (first || slice != k ||
        !hasFullPanelFilter<View, Allocation, Filter>(
            op.getFilter(), op.getTransposed(), n, k, weights, local))
      return op.emitOpError(
          "requires an aligned complete filter in distinct local storage");
    return mlir::success();
  }
  if (dst.getMemorySpace() != weights || src.getMemorySpace() != local ||
      !dst.getElementType().isF16() || !src.getElementType().isF16() ||
      !dst.hasStaticShape() || !src.hasStaticShape() || dst.getRank() != 1 ||
      src.getRank() != 1 || !dst.getLayout().isIdentity() ||
      !src.getLayout().isIdentity() ||
      !allocated(op.getFilter(), dst.getDimSize(0)) ||
      !allocated(op.getTransposed(), src.getDimSize(0)) || n <= 0 || n % 64 ||
      k <= 0 || k > INT32_MAX / 2 / n || slice <= 0 || slice % 64 ||
      k % slice || first < 0 || first % slice || first > k - slice ||
      k * n != dst.getDimSize(0) || slice > src.getDimSize(0) / n)
    return op.emitOpError(
        "requires an aligned in-bounds slice of a complete FP16 filter");
  return mlir::success();
}

// A streaming product may reuse its WRAM allocation between K tiles.
// Require a full overwrite immediately before this use in the same block.
// A partial slice or a write in a different control-flow arm cannot qualify.
template <class SliceOp>
bool hasFreshFilter(mlir::Operation *consumer, mlir::Value filter, int64_t n,
                    int64_t k, mlir::Value source = {}) {
  auto slice = mlir::dyn_cast_or_null<SliceOp>(consumer->getPrevNode());
  return slice && slice.getFilter() == filter && slice.getColumns() == n &&
         slice.getDepth() == k && slice.getFirst() == 0 &&
         slice.getSliceDepth() == k && (!source || slice.getTransposed() == source);
}

// A filter is packed once in the compute-core arm of the enclosing
// column program. Every consumer must execute under the same guard,
// after a complete, non-overlapping set of depth slices.
template <class SliceOp, class ProductOp>
bool hasCompleteFilter(mlir::Operation *consumer, mlir::Value filter, int64_t n,
                       int64_t k) {
  auto type = mlir::dyn_cast<mlir::MemRefType>(filter.getType());
  if (!type || type.getRank() != 1 || n <= 0 || n % 64 || k <= 0 ||
      k > INT32_MAX / 2 / n || type.getDimSize(0) != k * n)
    return false;
  llvm::SmallSet<int64_t, 8> starts;
  int64_t stride = 0;
  mlir::scf::IfOp packing;
  for (auto *op : filter.getUsers()) {
    if (mlir::isa<ProductOp>(op))
      continue;
    auto slice = mlir::dyn_cast<SliceOp>(op);
    auto guard = mlir::dyn_cast_or_null<mlir::scf::IfOp>(op->getParentOp());
    if (!slice || !guard || guard.thenBlock() != op->getBlock() ||
        (packing && (packing->getBlock() != guard->getBlock() ||
                     packing.getCondition() != guard.getCondition())) ||
        slice.getColumns() != n ||
        slice.getDepth() != k || (stride && stride != slice.getSliceDepth()) ||
        !starts.insert(slice.getFirst()).second)
      return false;
    // Cluster fences may separate slices. Only sibling arms under the
    // very same SSA predicate qualify, and the last must precede use.
    if (!packing || (packing != guard && packing->isBeforeInBlock(guard)))
      packing = guard;
    stride = slice.getSliceDepth();
  }
  if (!packing || stride <= 0 || k % stride ||
      int64_t(starts.size()) != k / stride)
    return false;
  bool guarded = false;
  for (auto *p = consumer; p; p = p->getParentOp()) {
    if (p->getBlock() == packing->getBlock())
      return guarded && packing->isBeforeInBlock(p);
    if (auto guard = mlir::dyn_cast_or_null<mlir::scf::IfOp>(p->getParentOp()))
      guarded |= guard.thenBlock() == p->getBlock() &&
                 guard.getCondition() == packing.getCondition();
  }
  return false;
}
} // namespace intentdsl::dsa
