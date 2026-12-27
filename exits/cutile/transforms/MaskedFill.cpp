#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/DenseSet.h"

namespace intentdsl::cutile_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;

namespace {
Value scalar(Value v) {
  auto *op = v.getDefiningOp();
  if (op && op->getName().getStringRef() == "ct_src.tile_broadcast" &&
      op->getOperand(0).getType() == getElementTypeOrSelf(v))
    return op->getOperand(0);
  return v;
}

// The mask must imply both bounds for each unproved coordinate. Only
// conjunctions imply their operands. Do not look through disjunctions,
// unrelated comparisons or lossy casts.
bool coordinateFits(Value coordinate, int64_t extent, ArrayRef<arith::CmpIOp> guards) {
  auto element = getElementTypeOrSelf(coordinate);
  if (!element.isInteger(32) && !element.isInteger(64))
    return false;
  Value v = scalar(coordinate);
  if (auto n = getConstantIntValue(v))
    return *n >= 0 && *n < extent;
  if (auto ext = v.getDefiningOp<arith::ExtUIOp>())
    v = ext.getIn();
  if (auto rem = v.getDefiningOp<arith::RemUIOp>()) {
    auto count = getConstantIntValue(scalar(rem.getRhs()));
    if (count && *count > 0 && *count <= extent)
      return true;
  }
  bool lower = false, upper = false;
  for (auto cmp : guards) {
    if (cmp.getLhs() != coordinate)
      continue;
    auto limit = getConstantIntValue(scalar(cmp.getRhs()));
    if (!limit)
      continue;
    using P = arith::CmpIPredicate;
    lower |= cmp.getPredicate() == P::sge && *limit >= 0;
    upper |= cmp.getPredicate() == P::slt && *limit <= extent;
  }
  return lower && upper;
}
} // namespace

// A masked gather with zero padding followed by select(mask, loaded, fill)
// gives zero on an out-of-bounds *active* lane. A nonzero SDK padding
// value would silently change that lane. Keep the SDK bounds check and
// require proof that only inactive lanes can see the alternate padding.
bool validMaskedFill(func::FuncOp fn, Operation *read, FloatAttr fill,
                     const TargetProfile &target) {
  if (!fill || read->getNumOperands() != 3 || fn->hasAttr("ct_src.native_views"))
    return false;
  Type t = getElementTypeOrSelf(read->getResult(0));
  if ((!t.isF16() && !t.isBF16() && !t.isF32()) || fill.getType() != t ||
      fill.getValue().isNaN() || fill.getValue().isZero() || fill.getValue().isDenormal())
    return false;
  auto view = dyn_cast<BlockArgument>(read->getOperand(0));
  auto *addr = read->getOperand(1).getDefiningOp();
  if (!view || view.getOwner() != &fn.front() || fn.getArgAttr(view.getArgNumber(), "kir.indexing") ||
      !addr || addr->getName().getStringRef() != "ct_src.tile_address" ||
      addr->getOperand(0) != view)
    return false;
  auto *facts = target.services.get<intentdsl::CallFacts>();
  auto *bound = facts ? facts->shapeOf(view) : nullptr;
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.shape");
  if (!bound || !shape || shape.size() != bound->size() ||
      addr->getNumOperands() != shape.size() + 1)
    return false;
  Value mask = read->getOperand(2);
  SmallVector<Value> pending{mask};
  llvm::SmallDenseSet<Value, 16> seen;
  SmallVector<arith::CmpIOp> guards;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (auto both = v.getDefiningOp<arith::AndIOp>()) {
      pending.push_back(both.getLhs());
      pending.push_back(both.getRhs());
    } else if (auto cmp = v.getDefiningOp<arith::CmpIOp>()) {
      guards.push_back(cmp);
    }
  }
  for (unsigned i = 0; i < shape.size(); ++i) {
    if (shape[i] <= 0 || shape[i] > INT32_MAX || (*bound)[i].getAsInteger() != shape[i] ||
        !coordinateFits(addr->getOperand(i + 1), shape[i], guards))
      return false;
  }
  return true;
}

void foldMaskedFills(func::FuncOp fn, const TargetProfile &target) {
  fn.walk([&](arith::SelectOp select) {
    Value loaded = select.getTrueValue();
    Operation *read = loaded.getDefiningOp();
    if (!read || !loaded.hasOneUse() || read->getName().getStringRef() != "ct_src.tile_read" ||
        read->getNumOperands() != 3 || select.getCondition() != read->getOperand(2))
      return;
    auto c = scalar(select.getFalseValue()).getDefiningOp<arith::ConstantOp>();
    if (!c)
      return;
    auto fill = dyn_cast<FloatAttr>(c.getValue());
    if (!validMaskedFill(fn, read, fill, target))
      return;
    read->setAttr("ct_src.padding", fill);
    select.getResult().replaceAllUsesWith(loaded);
    select.erase();
  });
}
} // namespace intentdsl::cutile_pipeline
