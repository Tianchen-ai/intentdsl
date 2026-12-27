#pragma once

#include "BoundExtent.h"
#include "OwnerAssembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/TypeUtilities.h"

namespace intentdsl::kir {

// Streaming to an output is only valid when moving writes cannot destroy a
// later input. A view's physical alias identity comes from the bound call.
inline bool disjointDestination(mlir::func::FuncOp fn, mlir::Value output,
                                const CallFacts *facts) {
  auto group = [&](mlir::Value view) -> std::optional<int64_t> {
    auto arg = mlir::dyn_cast<mlir::BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() || !facts ||
        arg.getArgNumber() >= facts->arguments.size())
      return {};
    auto *info = facts->arguments[arg.getArgNumber()].getAsObject();
    return info ? info->getInteger("alias_group") : std::nullopt;
  };
  auto dest = group(output);
  if (!dest || *dest < 0)
    return false;
  for (auto arg : fn.getArguments()) {
    if (arg == output || !mlir::isa<mlir::MemRefType>(arg.getType()))
      continue;
    auto other = group(arg);
    if (!other || *other < 0 || *other == *dest)
      return false;
  }
  return true;
}

// One rank-one prefix feeding one or more pointwise publications. The body
// can update an arbitrary product of scalar fields. Nothing here assumes an
// additive combiner, commutativity, or a particular order of the field names.
struct PrefixRow {
  scan prefix;
  Pack source, seed, result;
  llvm::SmallVector<view_store> stores;
  int64_t width;

  static std::optional<PrefixRow> match(mlir::Block &block, mlir::func::FuncOp fn,
                                         const CallFacts *facts) {
    using namespace mlir;
    auto scans = block.getOps<scan>();
    if (!llvm::hasSingleElement(scans))
      return {};
    auto op = *scans.begin();
    if (op->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
      return {};
    auto source = op->getOperand(0).getDefiningOp<Pack>();
    auto seed = op->getOperand(1).getDefiningOp<Pack>();
    auto result = op->getRegion(0).front().back().getOperand(0).getDefiningOp<Pack>();
    if (!source || !source->getNumOperands() || !seed || !result ||
        !llvm::all_of(seed->getOperandTypes(), [](Type t) { return t.isIntOrIndexOrFloat(); }))
      return {};

    PrefixRow plan{op, source, seed, result, {}, -1};
    llvm::DenseSet<Value> destinations;
    for (auto &action : block.without_terminator()) {
      if (auto store = dyn_cast<view_store>(action)) {
        auto width = boundExtent(store.getBase(), 1, facts);
        if (store.getLayout() != "ia" || !width || *width < 0 ||
            (plan.width >= 0 && plan.width != *width) ||
            !destinations.insert(store.getBase()).second ||
            !disjointDestination(fn, store.getBase(), facts) ||
            !op->isBeforeInBlock(&action))
          return {};
        plan.width = *width;
        plan.stores.push_back(store);
      } else if (!isa<view_load>(action) && !isMemoryEffectFree(&action)) {
        return {};
      }
    }
    if (plan.stores.empty()) return {};
    for (auto load : block.getOps<view_load>())
      if (destinations.contains(load.getBase())) return {};

    bool readsRow = false;
    auto pointwise = [&](auto &self, Value v, bool output) -> bool {
      if (v.getType().isIntOrIndexOrFloat())
        return true;
      auto t = dyn_cast<RankedTensorType>(v.getType());
      auto *producer = v.getDefiningOp();
      if (!t || t.getRank() != 1 || !producer) return false;
      if (auto project = dyn_cast<Project>(producer))
        return output && project.getAggregate() == op->getResult(0);
      if (auto read = dyn_cast<view_load>(producer)) {
        if (read.getLayout() != "ia" || destinations.contains(read.getBase()) ||
            boundExtent(read.getBase(), 1, facts) != plan.width)
          return false;
        if (!output) readsRow = true;
        return true;
      }
      return isa<Map>(producer) && llvm::all_of(producer->getOperands(), [&](Value arg) {
        return self(self, arg, output);
      });
    };
    for (Value src : source->getOperands())
      if (!pointwise(pointwise, src, false)) return {};
    for (auto store : plan.stores)
      if (!pointwise(pointwise, store.getValue(), true)) return {};
    return readsRow ? std::optional<PrefixRow>(std::move(plan)) : std::nullopt;
  }
};
} // namespace intentdsl::kir
