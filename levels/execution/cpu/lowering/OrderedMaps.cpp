// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/analysis/OrderedMap.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using shared::panel::OrderedMap;
using shared::panel::named;

// Keep all state in SSA. Broadcast a reduced row or column by reusing its
// value, preserving the seed, the order within an axis and each time step.
void materialize(OrderedMap &p) {
  auto &entry = p.fn.front();
  OpBuilder b(&entry.front());
  Location loc = p.loop.getLoc();
  int64_t size = p.rows * p.cols;
  p.fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(cast<BlockArgument>(p.output).getArgNumber()));
  auto space = b.create<OrderedOwnerSpace>(loc, ValueRange{p.output}, ArrayRef<int64_t>{0});
  auto &body = space.getBody().emplaceBlock();
  auto owner = body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToStart(&body);
  auto idx = [&](int64_t i) -> Value { return b.create<arith::ConstantIndexOp>(loc, i); };
  using Plane = SmallVector<Value, 16>;
  DenseMap<Value, Plane> values;
  for (int64_t i = 0; i < size; ++i)
    values[p.read->getResult(0)].push_back(b.create<memref::LoadOp>(
        loc, p.input, ValueRange{owner, idx(i / p.cols), idx(i % p.cols)}));
  auto emit = [&](Operation &op) {
    auto &out = values[op.getResult(0)];
    auto get = [&](unsigned operand, int64_t lane) -> Value {
      Value key = op.getOperand(operand);
      auto &part = values.find(key)->second;
      switch (p.known.lookup(key)) {
      case OrderedMap::Scalar: return part.front();
      case OrderedMap::RowSlice: return part[lane / p.cols];
      case OrderedMap::ColumnSlice: return part[lane % p.cols];
      default: return part[lane];
      }
    };
    if (named(&op, "kir.constant")) {
      out.push_back(b.create<arith::ConstantOp>(loc, cast<TypedAttr>(op.getAttr("value"))));
    } else if (named(&op, "kir.reduce")) {
      auto axis = op.getAttrOfType<IntegerAttr>("axis").getInt();
      for (int64_t r = 0; r < (axis ? p.rows : p.cols); ++r) {
        Value sum = get(1, 0);
        for (int64_t j = 0; j < (axis ? p.cols : p.rows); ++j)
          sum = b.create<arith::AddFOp>(loc, sum, get(0, axis ? r * p.cols + j : j * p.cols + r));
        out.push_back(sum);
      }
    } else if (named(&op, "kir.slice")) {
      out = values.lookup(op.getOperand(0));
    } else {
      auto code = op.getAttrOfType<StringAttr>("opcode").getValue();
      for (int64_t lane = 0; lane < size; ++lane) {
        Value x = get(0, lane), y;
        if (op.getNumOperands() == 2) y = get(1, lane);
        if (code == "add") out.push_back(b.create<arith::AddFOp>(loc, x, y));
        else if (code == "sub") out.push_back(b.create<arith::SubFOp>(loc, x, y));
        else if (code == "mul") out.push_back(b.create<arith::MulFOp>(loc, x, y));
        else if (code == "fdiv") out.push_back(b.create<arith::DivFOp>(loc, x, y));
        else if (code == "negate") out.push_back(b.create<arith::NegFOp>(loc, x));
        else if (code == "exp") out.push_back(b.create<math::ExpOp>(loc, x));
        else if (code == "exp2") out.push_back(b.create<math::Exp2Op>(loc, x));
        else if (code == "log") out.push_back(b.create<math::LogOp>(loc, x));
        else if (code == "log2") out.push_back(b.create<math::Log2Op>(loc, x));
        else llvm_unreachable("unverified ordered map");
      }
    }
  };
  for (auto &op : p.owner->getRegion(0).front().without_terminator())
    if (named(&op, "kir.map") && p.known.count(op.getResult(0)))
      emit(op);
  auto steps = b.create<scf::ForOp>(loc, idx(0), idx(p.steps), idx(1),
                                    ValueRange(values.find(p.loop.getInitArgs().front())->second));
  steps->setAttr("cpu.ordered_map", b.getDenseI64ArrayAttr({p.rows, p.cols}));
  steps->setAttr("kir.sequential_state", b.getUnitAttr());
  b.setInsertionPointToStart(steps.getBody());
  values[p.loop.getRegionIterArg(0)] = Plane(steps.getRegionIterArgs());
  for (auto &op : p.loop.getBody()->without_terminator())
    emit(op);
  b.create<scf::YieldOp>(loc, values.find(p.loop.getYieldedValues().front())->second);
  b.setInsertionPointAfter(steps);
  for (int64_t i = 0; i < size; ++i)
    b.create<memref::StoreOp>(loc, steps.getResult(i), p.output,
                             ValueRange{owner, idx(i / p.cols), idx(i % p.cols)});
  b.create<end>(loc);
  while (entry.back().getPrevNode() != &entry.front())
    entry.back().getPrevNode()->erase();
  p.fn->removeAttr("kir.structured");
}

struct FormOrderedMaps : PassWrapper<FormOrderedMaps, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormOrderedMaps)
  const CallFacts &facts;
  int64_t lanes;
  FormOrderedMaps(const CallFacts &facts, int64_t lanes) : facts(facts), lanes(lanes) {}
  void runOnOperation() override {
    OrderedMap plan{getOperation(), facts};
    if (plan.matches() && plan.rows * plan.cols <= lanes)
      materialize(plan);
  }
};
} // namespace

void addOrderedMaps(OpPassManager &pm, const CallFacts *facts, const RowMachine *machine) {
  if (facts && machine && machine->uniformPanelMath && machine->vectorPrivateTransfers &&
      machine->ownerRegisters >= 8) {
    auto capacity = std::min(machine->vectorBits / 32, machine->ownerRegisters / 2);
    pm.addNestedPass<func::FuncOp>(std::make_unique<FormOrderedMaps>(*facts, capacity));
  }
}
} // namespace intentdsl::cpu
