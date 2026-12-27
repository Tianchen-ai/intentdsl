#include "intentdsl/levels/algorithm/kir/ir/ColumnFold.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::kir {
using namespace mlir;
std::optional<ColumnFold> columnFold(Operation &sp, const CallFacts &facts,
                                     bool allowModular, bool allowFlat) {
  auto &body = sp.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  auto stores = body.getOps<memref::StoreOp>();
  if (body.getNumArguments() != 1 || !llvm::hasSingleElement(loops) ||
      !llvm::hasSingleElement(stores))
    return {};
  auto loop = *loops.begin();
  auto store = *stores.begin();
  auto owner = body.getArgument(0);
  if (loop.getNumResults() != 1 || loop->hasAttr("kir.sequential_state") ||
      (loop->hasAttr("kir.reassociate") &&
       !loop->hasAttrOfType<UnitAttr>("kir.permutable_reduction")))
    return {};
  auto type = loop.getResult(0).getType();
  bool modular = allowModular && type.isSignlessInteger(32);
  if ((!modular && (!type.isF32() || !loop->hasAttr("kir.reassociate"))) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      !(modular ? matchPattern(loop.getInitArgs()[0], m_Zero())
                : matchPattern(loop.getInitArgs()[0], m_PosZeroFloat())) ||
      store.getIndices().size() != 1 ||
      store.getIndices()[0] != owner)
    return {};
  auto fn = sp.getParentOfType<func::FuncOp>();
  int64_t n = kir::ownerCount(&sp, facts);
  bool vector = n == 1 && allowFlat && !modular && !fn->hasAttr("kir.strict_numerics");
  if (store.getValue() != loop.getResult(0) && !vector)
    return {};
  auto extent = getConstantIntValue(loop.getUpperBound());
  if (auto dim = loop.getUpperBound().getDefiningOp<memref::DimOp>()) {
    auto ds = facts.shapeOf(dim.getSource());
    if (auto ax = dim.getConstantIndex();
        ds && ax && *ax >= 0 && size_t(*ax) < ds->size())
      extent = (*ds)[*ax].getAsInteger();
  }
  if (!extent || *extent < 1 || n < 1)
    return {};
  auto output = dyn_cast<BlockArgument>(store.getMemRef());
  if (!output || output.getOwner() != &fn.front())
    return {};
  auto layout = [&](BlockArgument arg) {
    return arg.getArgNumber() < facts.arguments.size()
               ? facts.arguments[arg.getArgNumber()].getAsObject()
               : nullptr;
  };
  auto conform = [&](BlockArgument v, ArrayRef<int64_t> dims) {
    auto obj = layout(v);
    auto shape = obj ? obj->getArray("shape") : nullptr;
    auto strides = obj ? obj->getArray("strides") : nullptr;
    return shape && strides && shape->size() == dims.size() &&
           strides->size() == dims.size() &&
           strides->back().getAsInteger() == 1 &&
           llvm::all_of(llvm::zip(*shape, dims), [](auto pair) {
             return std::get<0>(pair).getAsInteger() == std::get<1>(pair);
           });
  };
  if (!conform(output, {n}) || !layout(output)->getInteger("alias_group"))
    return {};
  auto *result = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
  if (!result || !loop.getRegionIterArgs()[0].hasOneUse())
    return {};
  if (modular) {
    auto add = dyn_cast<arith::AddIOp>(result);
    if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return {};
  } else if (!isa<arith::AddFOp>(result) ||
             !kir::hasFastMath(result, arith::FastMathFlags::reassoc))
    return {};
  if (result->getOperand(0) != loop.getRegionIterArgs()[0])
    return {};
  // Preserve a scalar post-reduction expression in the final stage.
  // No work from it may leak into a partial, including normalization.
  DenseSet<Value> derived{loop.getResult(0)};
  for (auto &op : body.without_terminator()) {
    if (&op == loop.getOperation() || &op == store.getOperation() ||
        isa<arith::ConstantOp, memref::DimOp>(op))
      continue;
    if (!vector || !isa<arith::AddFOp, arith::MulFOp, arith::SubFOp,
                         arith::DivFOp, arith::NegFOp, math::SqrtOp>(op) ||
        !op.getResult(0).getType().isF32() ||
        !llvm::all_of(op.getOperands(), [&](Value v) {
          return derived.contains(v) || v.getDefiningOp<arith::ConstantOp>();
        }))
      return {};
    if (llvm::any_of(op.getOperands(), [&](Value v) { return derived.contains(v); }))
      derived.insert(op.getResult(0));
  }
  if (!derived.contains(store.getValue()))
    return {};
  ColumnFold plan{*extent, n};
  plan.modular = modular;
  auto iv = loop.getInductionVar();
  for (auto &op : loop.getBody()->without_terminator()) {
    if (&op == result)
      continue;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto v = dyn_cast<BlockArgument>(load.getMemRef());
      if (!v || v.getOwner() != &fn.front() || !layout(v) ||
          !layout(v)->getInteger("alias_group") ||
          (vector && layout(v)->getInteger("alias_group").value_or(-1) < 0) ||
          layout(v)->getInteger("alias_group") ==
              layout(output)->getInteger("alias_group"))
        return {};
      auto ix = load.getIndices();
      if (modular ? load.getType() != type : !isa<FloatType>(load.getType()))
        return {};
      int64_t bytes =
          llvm::divideCeil(load.getType().getIntOrFloatBitWidth(), 8);
      if (ix.size() == 2 && ix[0] == iv && ix[1] == owner &&
          conform(v, {*extent, n})) {
        plan.matrixBytes += bytes;
        ++plan.matrixReads;
        plan.narrowestMatrixElement =
            std::min(plan.narrowestMatrixElement, bytes);
      } else if (ix.size() == 1 && ix[0] == iv && conform(v, {*extent})) {
        plan.rowBytes += bytes;
        if (vector) {
          ++plan.matrixReads;
          plan.narrowestMatrixElement = std::min(plan.narrowestMatrixElement, bytes);
        }
      } else if (ix.size() == 1 && ix[0] == owner && conform(v, {n}))
        plan.columnBytes += bytes;
      else
        return {};
    } else if (vector && isa<math::ExpOp, math::LogOp, math::AbsFOp, arith::NegFOp>(op)) {
      if (!op.getResult(0).getType().isF32())
        return {};
    } else if (modular || !isa<arith::ExtFOp, arith::TruncFOp, arith::MulFOp,
                    arith::AddFOp, arith::SubFOp, arith::ConstantOp>(op))
      return {};
  }
  // Every external value in the term must be a scalar argument or constant.
  for (auto &op : loop.getBody()->without_terminator())
    for (Value v : op.getOperands()) {
      if (v.getParentBlock() == loop.getBody() || v == owner ||
          (isa<BlockArgument>(v) && v.getParentBlock() == &fn.front()) ||
          v.getDefiningOp<arith::ConstantOp>())
        continue;
      return {};
    }
  if (vector && plan.rowBytes && !plan.matrixBytes && !plan.columnBytes) {
    if (layout(output)->getInteger("alias_group").value_or(-1) < 0)
      return {};
    plan.flat = true;
    return plan;
  }
  return plan.matrixBytes && store.getValue() == loop.getResult(0)
             ? std::optional<ColumnFold>(plan) : std::nullopt;
}

} // namespace intentdsl::kir
