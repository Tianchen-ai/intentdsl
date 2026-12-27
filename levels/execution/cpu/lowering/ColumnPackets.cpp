#include "intentdsl/levels/execution/cpu/ir/ColumnPackets.h"
#include "intentdsl/levels/structured/shared/ir/ColumnInterleave.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
Value broadcast(OpBuilder &b, Location loc, Value value, int64_t width) {
  if (isa<VectorType>(value.getType()))
    return value;
  return b.create<vector::BroadcastOp>(
      loc, VectorType::get({width}, value.getType()), value);
}

void emitPacket(OpBuilder &b, Operation &op, IRMapping &map, int64_t width) {
  auto loc = op.getLoc();
  auto indices = [&](ValueRange values) {
    SmallVector<Value> result;
    for (auto x : values)
      result.push_back(map.lookupOrDefault(x));
    return result;
  };
  if (auto load = dyn_cast<memref::LoadOp>(op)) {
    Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(load.getType()));
    auto read = b.create<vector::TransferReadOp>(
        loc, VectorType::get({width}, load.getType()), load.getMemRef(),
        indices(load.getIndices()), pad, ArrayRef<bool>{true});
    map.map(load.getResult(), read.getResult());
  } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
    b.create<vector::TransferWriteOp>(
        loc, map.lookup(store.getValue()), store.getMemRef(),
        indices(store.getIndices()), ArrayRef<bool>{true});
  } else {
    SmallVector<Value> operands;
    for (auto [i, operand] : llvm::enumerate(op.getOperands()))
      operands.push_back(
          i == 0 && isa<arith::SelectOp>(op)
              ? map.lookupOrDefault(operand)
              : broadcast(b, loc, map.lookupOrDefault(operand), width));
    auto *copy = b.clone(op, map);
    copy->setOperands(operands);
    copy->getResult(0).setType(
        VectorType::get({width}, op.getResult(0).getType()));
  }
}
} // namespace

void interleaveColumns(Block &owner, const CallFacts &facts, int64_t width,
                       int64_t packets) {
  shared::interleaveColumns(owner, facts, packets, width,
                            {broadcast, emitPacket});
}
} // namespace intentdsl::cpu
