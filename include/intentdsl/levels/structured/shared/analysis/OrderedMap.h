// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/structured/shared/analysis/PanelViews.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
namespace intentdsl::shared::panel {
using namespace mlir;
// The complete trailing axes of a matrix stay in the register tile. Only
// the independent leading owners are grouped. A reduce removes one axis
// and a singleton slice projects the result back along that same axis.
struct OrderedMap : Views {
  using Views::Views;
  Operation *owner = nullptr, *read = nullptr, *write = nullptr;
  scf::ForOp loop;
  Value input, output;
  int64_t count, rows, cols, steps;
  enum Shape { Scalar, Matrix, ByRow, ByColumn, RowSlice, ColumnSlice };
  DenseMap<Value, Shape> known;

  bool map(Operation &op) {
    if (!plain(&op) || op.getNumResults() != 1 ||
        !getElementTypeOrSelf(op.getResult(0)).isF32())
      return false;
    auto name = op.getAttrOfType<StringAttr>("opcode");
    if (!name || !llvm::StringSwitch<bool>(name.getValue())
                     .Cases("add", "sub", "mul", "fdiv", "negate", true)
                     .Cases("exp", "exp2", "log", "log2", true).Default(false))
      return false;
    bool matrix = false;
    for (Value v : op.getOperands()) {
      auto it = known.find(v);
      if (it == known.end() || it->second == ByRow || it->second == ByColumn)
        return false;
      matrix |= it->second == Matrix;
    }
    if (!matrix)
      return false;
    known[op.getResult(0)] = Matrix;
    return true;
  }

  bool sum(Operation &op) {
    if (op.getNumOperands() != 2 || known.lookup(op.getOperand(0)) != Matrix ||
        !plain(&op))
      return false;
    auto *seed = op.getOperand(1).getDefiningOp();
    auto init = named(seed, "kir.constant") ? seed->getAttrOfType<FloatAttr>("value") : FloatAttr{};
    auto &body = op.getRegion(0).front();
    if (!init || !init.getType().isF32() || !init.getValue().isZero() ||
        init.getValue().isNegative() || body.getNumArguments() != 2 ||
        body.getOperations().size() != 2)
      return false;
    auto &add = body.front();
    if (!code(&add, "add") || !plain(&add) || add.getNumOperands() != 2 ||
        add.getOperand(0) != body.getArgument(0) || add.getOperand(1) != body.getArgument(1) ||
        body.back().getOperand(0) != add.getResult(0))
      return false;
    auto axis = op.getAttrOfType<IntegerAttr>("axis").getInt();
    if (axis != 0 && axis != 1)
      return false;
    known[op.getResult(0)] = axis ? ByRow : ByColumn;
    return true;
  }

  bool matches() {
    if (!fn->hasAttr("kir.structured") || fn->hasAttr("kir.strict_numerics") ||
        fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
        fn->getAttrOfType<StringAttr>("kir.fp_contract") != "on" || !readLayouts())
      return false;
    for (Operation &op : fn.front().without_terminator()) {
      if (named(&op, "kir.forall") && !owner)
        owner = &op;
      else if (!named(&op, "kir.constant") && !named(&op, "kir.dim") &&
               !named(&op, "kir.domain"))
        return false;
    }
    if (!owner)
      return false;
    auto &outer = owner->getRegion(0).front();
    auto index = outer.getArgument(0);
    for (auto &op : outer.without_terminator()) {
      if (named(&op, "kir.constant") || named(&op, "kir.dim"))
        continue;
      if (named(&op, "kir.view_load") && !read && !loop) {
        if (op.getAttrOfType<StringAttr>("layout") != "iaa" ||
            op.getNumOperands() != 2 || !coordinate(op.getOperand(1), index))
          return false;
        read = &op;
        input = op.getOperand(0);
        known[op.getResult(0)] = Matrix;
      } else if (auto update = dyn_cast<scf::ForOp>(op); update && read && !loop) {
        if (update.getNumResults() != 1 || !update.getInductionVar().use_empty() ||
            constant(update.getLowerBound()) != 0 || constant(update.getStep()) != 1 ||
            known.lookup(update.getInitArgs().front()) != Matrix)
          return false;
        steps = constant(update.getUpperBound()).value_or(-1);
        if (steps <= 0 || steps > INT32_MAX)
          return false;
        loop = update;
        known[loop.getResult(0)] = Matrix;
      } else if (named(&op, "kir.view_store") && loop && !write) {
        if (op.getAttrOfType<StringAttr>("layout") != "iaa" ||
            op.getNumOperands() != 3 || op.getOperand(1) != loop.getResult(0) ||
            !coordinate(op.getOperand(2), index))
          return false;
        write = &op;
        output = op.getOperand(0);
      } else if (!named(&op, "kir.map") ||
                 (getElementTypeOrSelf(op.getResult(0)).isF32() && (loop || !map(op)))) {
        return false;
      }
    }
    if (!read || !write || !layouts.count(input) || !layouts.count(output))
      return false;
    auto &a = layouts[input];
    auto &b = layouts[output];
    if (a.shape.size() != 3 || a.shape != b.shape ||
        (input != output && a.alias == b.alias) || !getElementTypeOrSelf(input).isF32() ||
        !getElementTypeOrSelf(output).isF32() || extent(owner) != a.shape[0])
      return false;
    count = a.shape[0];
    rows = a.shape[1];
    cols = a.shape[2];
    if (rows <= 1 || cols <= 1 || !llvm::isPowerOf2_64(rows) ||
        !llvm::isPowerOf2_64(cols) ||
        a.strides != ArrayRef<int64_t>({rows * cols, cols, 1}) || a.strides != b.strides)
      return false;
    auto state = loop.getRegionIterArg(0);
    known[state] = Matrix;
    unsigned reductions = 0;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (named(&op, "kir.constant") && op.getResult(0).getType().isF32()) {
        known[op.getResult(0)] = Scalar;
      } else if (named(&op, "kir.reduce") && sum(op)) {
        ++reductions;
      } else if (named(&op, "kir.slice")) {
        auto layout = op.getAttrOfType<StringAttr>("layout");
        auto source = known.lookup(op.getOperand(0));
        if (layout == "an" && source == ByRow)
          known[op.getResult(0)] = RowSlice;
        else if (layout == "na" && source == ByColumn)
          known[op.getResult(0)] = ColumnSlice;
        else
          return false;
      } else if (!named(&op, "kir.map") || !map(op))
        return false;
    }
    return reductions && known.lookup(loop.getBody()->getTerminator()->getOperand(0)) == Matrix;
  }
};
} // namespace intentdsl::shared::panel
