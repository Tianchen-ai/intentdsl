// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/analysis/PrivateSweep.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
void packCopy(shared::PrivateCopy &copy, int64_t lanes) {
  auto loop = copy.columns;
  auto loc = loop.getLoc();
  OpBuilder b(loop);
  Value step = b.create<arith::ConstantIndexOp>(loc, lanes);
  Value stop = b.create<arith::ConstantIndexOp>(loc, copy.width / lanes * lanes);
  auto group = b.create<scf::ForOp>(loc, loop.getLowerBound(), stop, step);
  b.setInsertionPointToStart(group.getBody());
  Value col = group.getInductionVar();
  Value offset = b.create<arith::AddIOp>(loc, copy.rowBase, col);
  auto packet = VectorType::get({lanes}, b.getF32Type());
  SmallVector<Value> external{copy.rows.getInductionVar(), col}, local{offset};
  auto src = copy.view, dst = copy.buffer;
  if (!copy.toPrivate) {
    std::swap(src, dst);
    std::swap(external, local);
  }
  Value data = b.create<vector::TransferReadOp>(
      loc, packet, src, external, ArrayRef<bool>{true});
  b.create<vector::TransferWriteOp>(loc, data, dst, local, ArrayRef<bool>{true});
  if (copy.width % lanes == 0)
    loop.erase();
  else
    loop.setLowerBound(stop);
}

// Pack only complete suffix packets. Neither a row scalar nor a column
// before the evolving lower bound may be recomputed or overwritten.
void packColumns(shared::PrivateSweep &s, int64_t lanes) {
  auto loop = s.columns;
  auto loc = loop.getLoc();
  OpBuilder b(loop);
  Value start = loop.getLowerBound(), end = loop.getUpperBound();
  Value step = b.create<arith::ConstantIndexOp>(loc, lanes);
  Value length = b.create<arith::SubIOp>(loc, end, start);
  Value tail = b.create<arith::RemUIOp>(loc, length, step);
  Value stop = b.create<arith::SubIOp>(loc, end, tail);
  auto packet = VectorType::get({lanes}, b.getF32Type());
  IRMapping values;
  for (auto [op, base] : s.map)
    if (!base)
      for (auto v : op->getOperands())
        if (loop.isDefinedOutsideOfLoop(v) && !values.contains(v))
          values.map(v, b.create<vector::BroadcastOp>(loc, packet, v).getResult());
  auto group = b.create<scf::ForOp>(loc, start, stop, step);
  b.setInsertionPointToStart(group.getBody());
  for (auto [op, base] : s.map) {
    if (!base) {
      // Cloning preserves the scalar operation's attributes. No contraction
      // or reassociation is inferred from lane independence.
      auto *vectorOp = b.clone(*op, values);
      vectorOp->getResult(0).setType(packet);
      continue;
    }
    Value offset = b.create<arith::AddIOp>(loc, base, group.getInductionVar());
    auto access = cast<kir::OwnerPrivateAccess>(op);
    if (!access.isPrivateWrite()) {
      Value data = b.create<vector::TransferReadOp>(
          loc, packet, s.buffer, ValueRange{offset}, ArrayRef<bool>{true});
      values.map(access.getPrivateValue(), data);
    } else {
      b.create<vector::TransferWriteOp>(loc, values.lookup(s.update),
                                        s.buffer, ValueRange{offset}, ArrayRef<bool>{true});
    }
  }
  loop.setLowerBound(stop);
}

template <auto pack>
struct PackPrivate : PassWrapper<PackPrivate<pack>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PackPrivate)
  explicit PackPrivate(int64_t lanes) : lanes(lanes) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<vector::VectorDialect>();
  }
  void runOnOperation() override {
    this->getOperation().walk([&](scf::ForOp rows) { pack(rows, lanes); });
  }
  int64_t lanes;
};

void vectorizeCopy(scf::ForOp rows, int64_t lanes) {
  auto copy = shared::analyzePrivateCopy(rows);
  if (copy && copy->width >= lanes)
    packCopy(*copy, lanes);
}

void vectorizeMap(scf::ForOp rows, int64_t lanes) {
  auto s = shared::analyzePrivateSweep(rows);
  if (s && !s->map.empty() && s->pitch > lanes)
    packColumns(*s, lanes);
}
} // namespace

void addPrivateCopies(OpPassManager &pm, const RowMachine &machine) {
  if (machine.vectorPrivateTransfers && machine.vectorBits >= 64)
    pm.addPass(std::make_unique<PackPrivate<vectorizeCopy>>(machine.vectorBits / 32));
}

void addPrivateSweeps(OpPassManager &pm, const RowMachine &machine) {
  if (machine.vectorPrivateTransfers && machine.vectorBits >= 64)
    pm.addPass(std::make_unique<PackPrivate<vectorizeMap>>(machine.vectorBits / 32));
}
} // namespace intentdsl::cpu
