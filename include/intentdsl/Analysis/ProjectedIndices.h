#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstdint>
#include <optional>

namespace intentdsl::compiler {
// Bounds for scalar metadata projections. The projected coordinates must
// be independent of the feature lane. Keep the original SSA expressions
// (including clamps and index normalization) for the actual access.
struct ProjectedRange {
  int64_t lo, hi;
};

class ProjectedIndices {
  using Value = mlir::Value;
  using Operation = mlir::Operation;
  llvm::DenseMap<Value, ProjectedRange> known;

  std::optional<ProjectedRange> get(Value v) const {
    if (!v.getType().isIndex())
      return {};
    if (auto c = mlir::getConstantIntValue(v))
      return ProjectedRange{*c, *c};
    auto it = known.find(v);
    if (it == known.end())
      return {};
    return it->second;
  }

public:
  void bind(Value v, int64_t extent) {
    if (extent > 0)
      known[v] = {0, extent - 1};
  }

  bool contains(Value v, int64_t extent) const {
    auto bound = get(v);
    return bound && bound->lo >= 0 && bound->hi < extent;
  }

  void observe(Operation &op) {
    using namespace mlir;
    if (op.getNumResults() != 1)
      return;
    Value result = op.getResult(0);
    if (!result.getType().isIndex())
      return;
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      auto yes = get(select.getTrueValue()), no = get(select.getFalseValue());
      if (!yes || !no)
        return;
      auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
      // A lane-dependent predicate could select two in-range indices
      // without being a uniform address. Prove both sides of the test.
      if (!cmp)
        return;
      auto x = get(cmp.getLhs()), y = get(cmp.getRhs());
      if (!x || !y)
        return;
      if (cmp.getPredicate() == arith::CmpIPredicate::slt) {
        if (x->hi < y->lo || x->lo >= y->hi) {
          known[result] = x->hi < y->lo ? *yes : *no;
          return;
        }
        // A signed minimum of overlapping intervals.
        if (cmp.getLhs() == select.getTrueValue() &&
            cmp.getRhs() == select.getFalseValue()) {
          known[result] = {std::min(x->lo, y->lo), std::min(x->hi, y->hi)};
          return;
        }
      }
      known[result] = {std::min(yes->lo, no->lo), std::max(yes->hi, no->hi)};
      return;
    }
    if (op.getNumOperands() != 2)
      return;
    auto a = get(op.getOperand(0)), b = get(op.getOperand(1));
    if (!a || !b)
      return;
    int64_t lo, hi;
    if (isa<arith::AddIOp>(op) && !llvm::AddOverflow(a->lo, b->lo, lo) &&
        !llvm::AddOverflow(a->hi, b->hi, hi))
      known[result] = {lo, hi};
    if (isa<arith::SubIOp>(op) && !llvm::SubOverflow(a->lo, b->hi, lo) &&
        !llvm::SubOverflow(a->hi, b->lo, hi))
      known[result] = {lo, hi};
    if (isa<arith::MulIOp>(op) && a->lo >= 0 && b->lo >= 0 &&
        !llvm::MulOverflow(a->lo, b->lo, lo) && !llvm::MulOverflow(a->hi, b->hi, hi))
      known[result] = {lo, hi};
  }
};
} // namespace intentdsl::compiler
