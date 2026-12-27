#include "intentdsl/levels/execution/block/ir/CheckedPrefix.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::block {
using namespace mlir;
namespace {
bool named(Operation *op, StringRef dialect, StringRef name) {
  return op && op->getName().getDialectNamespace() == dialect &&
         op->getName().stripDialect() == name;
}

// Match a vector of consecutive absolute positions broadcast over the
// other matrix axis. Do not infer a mask solely from the panel dimensions.
Value origin(Value x, int axis, StringRef dialect) {
  auto *matrix = x.getDefiningOp();
  if (!named(matrix, dialect, "tile_broadcast") ||
      matrix->getAttrOfType<IntegerAttr>("axis").getInt() != axis)
    return {};
  auto sum = matrix->getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!sum || !named(sum.getRhs().getDefiningOp(), dialect, "tile_axis"))
    return {};
  auto *vector = sum.getLhs().getDefiningOp();
  if (!named(vector, dialect, "tile_broadcast") ||
      vector->getAttrOfType<IntegerAttr>("axis").getInt() != -1 ||
      !vector->getOperand(0).getType().isInteger(64))
    return {};
  return vector->getOperand(0);
}

Value prefixOrigin(arith::CmpIOp cmp, scf::ForOp loop, StringRef dialect) {
  auto type = dyn_cast<RankedTensorType>(cmp.getType());
  if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
      cmp.getPredicate() != arith::CmpIPredicate::sge ||
      cmp->use_empty() || !llvm::all_of(cmp.getResult().getUses(), [&](OpOperand &use) {
        return isa<arith::SelectOp>(use.getOwner()) && use.getOperandNumber() == 0;
      }))
    return {};
  auto row = origin(cmp.getLhs(), 0, dialect), col = origin(cmp.getRhs(), 1, dialect);
  if (!row || !col || !loop.isDefinedOutsideOfLoop(row))
    return {};
  auto rows = type.getDimSize(0), width = type.getDimSize(1);
  auto rowTile = row.getDefiningOp<arith::MulIOp>();
  auto colTile = col.getDefiningOp<arith::MulIOp>();
  if (!rowTile || !colTile || rows <= 0 || width <= 0 ||
      width > INT32_MAX || !llvm::isPowerOf2_64(width) ||
      getConstantIntValue(rowTile.getRhs()) != rows ||
      getConstantIntValue(colTile.getRhs()) != width)
    return {};
  auto block = rowTile.getLhs().getDefiningOp<arith::RemUIOp>();
  auto index = colTile.getLhs().getDefiningOp<arith::ExtSIOp>();
  if (!block || !index || index.getIn() != loop.getInductionVar())
    return {};
  auto count = getConstantIntValue(block.getRhs());
  if (!count || *count <= 0 || *count > INT32_MAX / rows)
    return {};
  return row;
}
} // namespace

scf::ForOp splitCheckedPrefix(func::FuncOp fn) {
  auto &entry = fn.front().front();
  if (!entry.hasAttr("block.value_bounds") || !entry.hasAttr("block.pair_axis"))
    return {};
  auto dialect = entry.getName().getDialectNamespace();
  for (auto version : entry.getRegion(0).front().getOps<scf::IfOp>()) {
    // Only the checked branch may use a normalized online update.
    // The literal branch still visits the entire authored value domain.
    for (auto loop : version.thenBlock()->getOps<scf::ForOp>()) {
      if (!loop.getInductionVar().getType().isInteger(32) ||
          getConstantIntValue(loop.getLowerBound()) != 0 ||
          getConstantIntValue(loop.getStep()) != 1 ||
          !llvm::any_of(loop.getYieldedValues(), [&](Value v) {
            auto *producer = v.getDefiningOp();
            return named(producer, dialect, "tile_dot") && producer->getNumOperands() == 3;
          }))
        continue;
      for (auto cmp : loop.getBody()->getOps<arith::CmpIOp>()) {
        auto row = prefixOrigin(cmp, loop, dialect);
        if (!row)
          continue;
        // All positions in block j < floor(row/width) are less than
        // every query position in this tile. Both domains fit signed i64.
        auto width = cast<RankedTensorType>(cmp.getType()).getDimSize(1);
        OpBuilder b(loop);
        auto loc = loop.getLoc();
        auto shift = b.create<arith::ConstantIntOp>(loc, llvm::Log2_64(width), 64);
        auto complete = b.create<arith::ShRUIOp>(loc, row, shift);
        auto count = b.create<arith::TruncIOp>(loc, b.getI32Type(), complete);
        auto end = b.create<arith::MinSIOp>(loc, loop.getUpperBound(), count);
        IRMapping map;
        auto first = cast<scf::ForOp>(b.clone(*loop, map));
        first.setUpperBound(end);
        auto mask = map.lookup(cmp.getResult());
        for (auto *user : llvm::make_early_inc_range(mask.getUsers())) {
          auto select = cast<arith::SelectOp>(user);
          select.replaceAllUsesWith(select.getTrueValue());
          select.erase();
        }
        mask.getDefiningOp()->erase();
        loop.setLowerBound(end);
        loop.getInitArgsMutable().assign(first.getResults());
        return first;
      }
    }
  }
  return {};
}

} // namespace intentdsl::block
