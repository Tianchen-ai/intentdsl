#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"

namespace intentdsl::kir {
// Count the footprint in physical stride order. Logical axis order can
// differ between two outputs of the same owner, including padded views.
inline bool independentOwnerStrides(mlir::BlockArgument dst, size_t rank,
                                    const CallFacts *facts) {
  if (!facts || dst.getArgNumber() >= facts->arguments.size())
    return false;
  auto *desc = facts->arguments[dst.getArgNumber()].getAsObject();
  auto *strides = desc ? desc->getArray("strides") : nullptr;
  auto *shape = facts->shapeOf(dst);
  if (!strides || !shape || strides->size() != rank || shape->size() != rank)
    return false;
  llvm::SmallVector<std::pair<int64_t, int64_t>> ordered;
  for (auto [s, n] : llvm::zip(*strides, *shape)) {
    auto stride = s.getAsInteger(), extent = n.getAsInteger();
    if (!stride || !extent || *extent <= 0) return false;
    if (*extent > 1) ordered.emplace_back(*stride, *extent);
  }
  llvm::sort(ordered);
  int64_t span = 1;
  for (auto [stride, extent] : ordered) {
    int64_t delta;
    if (stride < span || __builtin_mul_overflow(stride, extent - 1, &delta) ||
        __builtin_add_overflow(span, delta, &span)) return false;
  }
  return true;
}

// Separate alias groups also prevent an input read from observing
// another owner's scatter.
inline bool independentOwnerStorage(mlir::func::FuncOp fn, mlir::Value dst,
                                    size_t rank, const CallFacts *facts) {
  using namespace mlir;
  if (!facts) return false;
  auto group = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts->arguments.size())
      return {};
    auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  };
  auto id = group(dst);
  if (!id || *id < 0)
    return false;
  for (auto arg : fn.getArguments()) {
    if (arg == dst || !isa<MemRefType>(arg.getType())) continue;
    auto other = group(arg);
    if (!other || *other < 0 || other == id) return false;
  }
  return independentOwnerStrides(cast<BlockArgument>(dst), rank, facts);
}

} // namespace intentdsl::kir
