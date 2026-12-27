// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/structured/shared/analysis/PrivateSweep.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::shared {
using namespace mlir;

bool isLocalArithmetic(Operation &op) {
  return op.getNumResults() == 1 && op.getResult(0).getType().isIntOrIndexOrFloat() &&
         (isa<arith::ConstantOp>(op) || (op.hasTrait<OpTrait::Elementwise>() && isPure(&op)));
}

std::optional<PrivateCopy> analyzePrivateCopy(scf::ForOp rows) {
  auto loops = rows.getBody()->getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return {};
  auto columns = *loops.begin();
  for (auto loop : {rows, columns})
    if (loop.getNumResults() || getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return {};
  int64_t height = getConstantIntValue(rows.getUpperBound()).value_or(0);
  int64_t width = getConstantIntValue(columns.getUpperBound()).value_or(0);
  if (height < 1 || width < 1 || height > INT32_MAX / width)
    return {};

  for (auto &op : rows.getBody()->without_terminator())
    if (&op != columns && !isLocalArithmetic(op))
      return {};
  kir::OwnerPrivateAccess access;
  Operation *external = nullptr;
  for (auto &op : columns.getBody()->without_terminator()) {
    if (isLocalArithmetic(op))
      continue;
    if (auto cell = dyn_cast<kir::OwnerPrivateAccess>(op)) {
      if (access)
        return {};
      access = cell;
    } else if (!external && isa<memref::LoadOp, memref::StoreOp>(op)) {
      external = &op;
    } else {
      return {};
    }
  }
  if (!access || !external)
    return {};
  bool toPrivate = access.isPrivateWrite();
  if (!access.getPrivateOffset() || toPrivate != isa<memref::LoadOp>(external))
    return {};
  Value data = toPrivate ? external->getResult(0) : external->getOperand(0);
  if (data != access.getPrivateValue() || !data.getType().isF32())
    return {};
  auto view = dyn_cast<BlockArgument>(external->getOperand(toPrivate ? 0 : 1));
  auto fn = rows->getParentOfType<func::FuncOp>();
  if (!fn || !view || view.getOwner() != &fn.front() ||
      !llvm::equal(external->getOperands().drop_front(toPrivate ? 1 : 2),
                   ValueRange{rows.getInductionVar(), columns.getInductionVar()}))
    return {};
  auto matches = [&](StringRef suffix, ArrayRef<int64_t> expected) {
    auto dialect = access->getName().getDialectNamespace();
    auto attr = fn.getArgAttrOfType<DenseI64ArrayAttr>(
        view.getArgNumber(), (dialect + suffix).str());
    return attr && attr.asArrayRef() == expected;
  };
  if (!matches(".shape", {height, width}) || !matches(".strides", {width, 1}))
    return {};
  Value buffer = access.getPrivateBuffer();
  auto alloc = buffer.getDefiningOp<memref::AllocaOp>();
  if (!alloc || !alloc.getType().getLayout().isIdentity() ||
      !alloc.getType().getElementType().isF32() ||
      alloc.getType().getShape() != ArrayRef<int64_t>{height * width} ||
      !rows.isDefinedOutsideOfLoop(buffer))
    return {};
  Value offset = access.getPrivateOffset();
  // The final publication can retain an unsigned in-bounds guard. Prove
  // the complete rectangle is in range before removing its fallback.
  if (auto sel = offset.getDefiningOp<arith::SelectOp>()) {
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
        cmp.getLhs() != sel.getTrueValue() ||
        getConstantIntValue(cmp.getRhs()).value_or(0) < height * width)
      return {};
    offset = sel.getTrueValue();
  }
  auto cell = offset.getDefiningOp<arith::AddIOp>();
  if (!cell || cell.getRhs() != columns.getInductionVar() ||
      !columns.isDefinedOutsideOfLoop(cell.getLhs()))
    return {};
  auto stride = cell.getLhs().getDefiningOp<arith::MulIOp>();
  if (!stride || getConstantIntValue(stride.getRhs()) != width)
    return {};
  auto row = stride.getLhs();
  if (auto add = row.getDefiningOp<arith::AddIOp>();
      add && getConstantIntValue(add.getRhs()) == 0)
    row = add.getLhs();
  if (row != rows.getInductionVar())
    return {};
  return PrivateCopy{rows, columns, view, buffer, cell.getLhs(), height, width, toPrivate};
}

std::optional<PrivateSweep> analyzePrivateSweep(scf::ForOp rows) {
  auto loops = rows.getBody()->getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops) || rows.getNumResults())
    return {};
  auto columns = *loops.begin();
  auto steps = rows->getParentOfType<scf::ForOp>();
  auto n = getConstantIntValue(rows.getUpperBound());
  auto width = getConstantIntValue(columns.getUpperBound());
  auto next = rows.getLowerBound().getDefiningOp<arith::AddIOp>();
  if (!steps || !n || !width || *n < 2 || *n > INT32_MAX || *width < *n ||
      *width > INT32_MAX / *n || !next || getConstantIntValue(next.getRhs()) != 1 ||
      columns.getLowerBound() != rows.getLowerBound() || columns.getNumResults() ||
      steps.getInductionVar() != next.getLhs() ||
      getConstantIntValue(steps.getLowerBound()) != 0 ||
      getConstantIntValue(steps.getUpperBound()).value_or(INT64_MAX) > *n)
    return {};
  for (auto loop : {steps, rows, columns})
    if (getConstantIntValue(loop.getStep()) != 1 || loop->hasAttr("unsignedCmp"))
      return {};

  PrivateSweep result{columns, {}, {}, *width, 0, {}};
  Value pivot = steps.getInductionVar(), row = rows.getInductionVar();
  DenseSet<Value> mapped;
  bool canPack = true;
  for (auto loop : {rows, columns}) {
    const bool inside = loop == columns;
    bool written = false;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (&op == columns) {
        if (!written)
          return {};
        continue;
      }
      if (isLocalArithmetic(op)) {
        if (inside && op.getResult(0).getType().isF32()) {
          // Do not change the order of any arithmetic. A row scalar can
          // be broadcast, but a conversion of the lane index is not one.
          canPack &= isa<arith::AddFOp, arith::SubFOp, arith::MulFOp>(op) &&
                     llvm::any_of(op.getOperands(), [&](Value v) { return mapped.contains(v); }) &&
                     llvm::all_of(op.getOperands(), [&](Value v) {
                       return mapped.contains(v) || columns.isDefinedOutsideOfLoop(v);
                     });
          result.map.push_back({&op, {}});
          mapped.insert(op.getResult(0));
        }
        continue;
      }
      auto access = dyn_cast<kir::OwnerPrivateAccess>(op);
      if (written || !access || !access.getPrivateOffset() || !access.getPrivateValue().getType().isF32())
        return {};
      bool store = access.isPrivateWrite();
      auto base = access.getPrivateBuffer();
      if (!base.getDefiningOp<memref::AllocaOp>() || (result.buffer && result.buffer != base))
        return {};
      result.buffer = base;
      auto view = cast<MemRefType>(base.getType());
      if (!view.getElementType().isF32() || view.getRank() != 1 ||
          !view.getLayout().isIdentity() || view.getDimSize(0) < *n * *width)
        return {};
      auto cell = access.getPrivateOffset().getDefiningOp<arith::AddIOp>();
      if (!cell || cell.getRhs() != (inside ? columns.getInductionVar() : pivot))
        return {};
      auto stride = cell.getLhs().getDefiningOp<arith::MulIOp>();
      if (!stride || getConstantIntValue(stride.getRhs()) != *width)
        return {};
      Value index = stride.getLhs();
      if (auto add = index.getDefiningOp<arith::AddIOp>();
          add && getConstantIntValue(add.getRhs()) == 0)
        index = add.getLhs();
      if (index != row && (store || index != pivot))
        return {};
      if (store)
        written = true;
      else
        ++result.reads;
      if (inside) {
        canPack &= columns.isDefinedOutsideOfLoop(cell.getLhs());
        result.map.push_back({&op, cell.getLhs()});
        if (store) {
          result.update = access.getPrivateValue();
          canPack &= mapped.contains(result.update);
        } else {
          mapped.insert(access.getPrivateValue());
        }
      }
    }
    if (!written)
      return {};
  }
  if (!canPack || result.map.back().op->getNumResults())
    result.map.clear();
  return result;
}
} // namespace intentdsl::shared
