#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace intentdsl::triton_pipeline {
using namespace mlir;

// A masked product may have to preserve both the pre-update accumulator
// and the result until a row predicate chooses between them. In particular
// a zero weight does not suppress a nonfinite value in the right operand.
// Inspect the actual SSA edge, including which accumulator the dot uses.
static bool guardedPanel(scf::ForOp loop, double registerWords) {
  for (auto select : loop.getBody()->getOps<arith::SelectOp>()) {
    auto *dot = select.getTrueValue().getDefiningOp();
    if (!dot || dot->getName().getStringRef() != "triton_src.tile_dot" ||
        dot->getNumOperands() != 3 || dot->getOperand(2) != select.getFalseValue())
      continue;
    auto acc = dyn_cast<RankedTensorType>(select.getType());
    auto weight = dyn_cast<RankedTensorType>(dot->getOperand(0).getType());
    if (!acc || !weight || !acc.hasStaticShape() || !weight.hasStaticShape() ||
        acc.getRank() != 2 || weight.getRank() != 2 || !acc.getElementType().isF32() ||
        !weight.getElementType().isF16())
      continue;
    // Estimate the working set from two FP32 panels, the FP32 score
    // and its narrowed product input. Reserve a third for row state,
    // addressing and pipelining. Native register counts remain decisive.
    double words = 2.0 * acc.getNumElements() + 1.5 * weight.getNumElements();
    if (3 * words < 2 * registerWords)
      continue;
    // When the diagonal also masks a partial transfer or a field has
    // its own observation domain, invariant predicates can save work
    // across iterations. Keep ordinary code motion for those panels.
    Value predicate;
    for (auto op : loop.getBody()->getOps<arith::SelectOp>()) {
      auto t = dyn_cast<RankedTensorType>(op.getType());
      if (op == select || !t || t.getShape() != weight.getShape())
        continue;
      if (predicate && predicate != op.getCondition())
        return false;
      predicate = op.getCondition();
    }
    return true;
  }
  return false;
}

void limitPanelHoisting(func::FuncOp fn, const compiler::TargetProfile &profile) {
  auto &entry = fn.front().front();
  auto fields = entry.getAttrOfType<IntegerAttr>("block.rebased_reductions");
  auto pipeline = entry.getAttrOfType<BoolAttr>("block.segment_pipeline");
  if (!entry.hasAttr("block.prefix_split") || !entry.hasAttr("block.joint_moment") ||
      !pipeline || !pipeline.getValue() || !fields || fields.getInt() < 2)
    return;
  auto *file = profile.services.facts.find("register_file");
  double words = file ? file->value.getAsNumber().value_or(0) : 0;
  if (words <= 0)
    return;
  // The two loops share the carried state. Limit the lifetime of
  // invariants in both, leaving transfer order and all selects intact.
  SmallVector<scf::ForOp, 2> loops;
  for (auto loop : entry.getRegion(0).front().getOps<scf::ForOp>())
    if (loop->hasAttr("block.runtime_range"))
      loops.push_back(loop);
  if (loops.size() == 2 && guardedPanel(loops.back(), words))
    for (auto loop : loops)
      loop->setAttr("triton_src.disable_licm", UnitAttr::get(fn.getContext()));
}

// In a pipelined loop returning an asynchronous MMA, Triton can place the
// final wait at the join with the zero-trip edge. The initial accumulator
// then aliases outstanding WGMMA results and ptxas serializes the pipeline.
// Keep the empty edge outside the pipelined region so the wait precedes it.
void isolateEmptyRange(scf::ForOp loop) {
  OpBuilder builder(loop);
  auto loc = loop.getLoc();
  Value active = builder.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::slt, loop.getLowerBound(), loop.getUpperBound());
  auto branch = builder.create<scf::IfOp>(loc, loop.getResultTypes(), active, true);
  loop->replaceAllUsesWith(branch.getResults());
  loop->moveBefore(branch.thenBlock(), branch.thenBlock()->begin());
  builder.setInsertionPointToEnd(branch.thenBlock());
  builder.create<scf::YieldOp>(loc, loop.getResults());
  builder.setInsertionPointToStart(branch.elseBlock());
  builder.create<scf::YieldOp>(loc, loop.getInitArgs());
}

void guardEmptyPrefix(func::FuncOp fn) {
  auto &entry = fn.front().front();
  auto pipeline = entry.getAttrOfType<BoolAttr>("block.segment_pipeline");
  if (entry.getName().getStringRef() != "triton_src.tile_program" ||
      !entry.hasAttr("block.prefix_split") || !pipeline || !pipeline.getValue())
    return;
  for (auto loop : entry.getRegion(0).front().getOps<scf::ForOp>()) {
    if (!loop->hasAttr("block.runtime_range") ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getUpperBound()) ||
        getConstantIntValue(loop.getStep()).value_or(0) <= 0)
      continue;
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    if (!llvm::any_of(yield.getOperands(), [](Value v) {
          auto *dot = v.getDefiningOp();
          return dot && dot->getName().getStringRef() == "triton_src.tile_dot" &&
                 dot->getNumOperands() == 3;
        }))
      continue;
    // The owner program's prefix bounds are CTA-uniform. The false edge
    // yields every initial value unchanged, including the validity field.
    isolateEmptyRange(loop);
    entry.setAttr("triton_src.guarded_prefix", UnitAttr::get(entry.getContext()));
    return;
  }
}
} // namespace intentdsl::triton_pipeline
