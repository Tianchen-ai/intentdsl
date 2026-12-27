// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/MathExtras.h"
namespace intentdsl::shared::panel {
using namespace mlir;
inline bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}

inline bool plain(Operation *op) {
  return !op->hasAttr("fastmath") && !op->hasAttr("denormal-fp-math") &&
         !op->hasAttr("saturate");
}

inline bool code(Operation *op, StringRef name) {
  return named(op, "kir.map") && op->getAttrOfType<StringAttr>("opcode") == name;
}

inline std::optional<int64_t> constant(Value v) {
  auto *op = v.getDefiningOp();
  auto attr = named(op, "kir.constant") ? op->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
  return attr ? std::optional<int64_t>(attr.getInt()) : std::nullopt;
}

// A zero-based unit-step induction variable cannot take the negative arm
// of the author's index normalization.
inline bool coordinate(Value index, Value iv) {
  if (index == iv)
    return true;
  auto *select = index.getDefiningOp();
  if (!code(select, "select") || select->getOperand(2) != iv)
    return false;
  auto *test = select->getOperand(0).getDefiningOp();
  return code(test, "lt") && test->getOperand(0) == iv && constant(test->getOperand(1)) == 0;
}

struct Layout {
  SmallVector<int64_t, 3> shape, strides;
  int64_t alias;
};

struct Views {
  func::FuncOp fn;
  const CallFacts &facts;
  DenseMap<Value, Layout> layouts;
  Views(func::FuncOp fn, const CallFacts &facts) : fn(fn), facts(facts) {}

  bool readLayouts() {
    for (auto arg : fn.getArguments()) {
      auto type = dyn_cast<MemRefType>(arg.getType());
      if (!type)
        continue;
      // Index and other target-sized elements do not have a fixed MLIR
      // element width. Leave them to paths with a concrete storage ABI.
      if (!type.getElementType().isIntOrFloat())
        return false;
      auto slot = arg.getArgNumber();
      auto *shape = facts.shapeOf(arg);
      if (!shape || shape->size() != size_t(type.getRank()) || fn.getArgAttr(slot, "kir.indexing"))
        return false;
      auto *info = facts.arguments[slot].getAsObject();
      auto *strides = info->getArray("strides");
      auto alias = info->getInteger("alias_group");
      if (!alias || *alias < 0 || !strides || shape->size() != strides->size())
        return false;
      auto &view = layouts[arg];
      view.alias = *alias;
      int64_t span = 1;
      for (auto [dim, step] : llvm::zip_equal(*shape, *strides)) {
        auto n = dim.getAsInteger().value_or(0), s = step.getAsInteger().value_or(-1);
        int64_t last;
        if (n < 1 || n > INT32_MAX || s < 0 || __builtin_mul_overflow(n - 1, s, &last) ||
            __builtin_add_overflow(span, last, &span))
          return false;
        view.shape.push_back(n);
        view.strides.push_back(s);
      }
      if (span > INT64_MAX / llvm::divideCeil(type.getElementTypeBitWidth(), 8))
        return false;
    }
    return true;
  }

  std::optional<int64_t> extent(Operation *loop) {
    auto *range = loop->getOperand(0).getDefiningOp();
    if (!named(range, "kir.domain") || constant(range->getOperand(0)) != 0 ||
        constant(range->getOperand(2)) != 1)
      return {};
    return length(range->getOperand(1));
  }

  std::optional<int64_t> length(Value end) {
    auto *dim = end.getDefiningOp();
    if (!named(dim, "kir.dim"))
      return constant(end);
    auto it = layouts.find(dim->getOperand(0));
    auto axis = dim->getAttrOfType<IntegerAttr>("axis").getInt();
    if (it == layouts.end() || axis < 0 || size_t(axis) >= it->second.shape.size())
      return {};
    return it->second.shape[axis];
  }
};
} // namespace intentdsl::shared::panel
