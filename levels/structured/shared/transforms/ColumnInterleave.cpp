#include "intentdsl/levels/structured/shared/ir/ColumnInterleave.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
// Project only the part of the computation that depends on the output
// column. In particular a nested dot, predicate or scaling factor common to
// the columns is evaluated just once. No reduction dimension is permuted.
struct Projection {
  scf::ForOp columns;
  const CallFacts &facts;
  int64_t width, packets;
  ColumnEmitter emitter;
  DenseSet<Value> varying;
  SmallVector<IRMapping, 4> mapping;

  std::optional<int64_t> alias(Value v) const {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || !isa<func::FuncOp>(arg.getOwner()->getParentOp()) ||
        arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = info ? info->getInteger("alias_group") : std::nullopt;
    return group && *group >= 0 ? group : std::nullopt;
  }

  bool dense(Value view, ValueRange indices) {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || indices.empty() || indices.back() != columns.getInductionVar())
      return false;
    auto step =
        facts.axisStride(columns, arg.getArgNumber(), indices.size() - 1);
    if (!step) {
      llvm::consumeError(step.takeError());
      return false;
    }
    return *step == 1 && llvm::none_of(indices.drop_back(), [&](Value i) {
      return varying.contains(i);
    });
  }

  // Loop results feed their corresponding next-iteration arguments. Compute
  // the closure first so an early use of a carry cannot be misclassified.
  bool analyze() {
    if (getConstantIntValue(columns.getLowerBound()) != 0 ||
        getConstantIntValue(columns.getStep()) != 1 || columns.getNumResults())
      return false;
    auto extent = getConstantIntValue(columns.getUpperBound());
    if (!extent || *extent <= 1 || *extent % width)
      return false;
    while (packets > 1 && *extent % (width * packets))
      packets /= 2;
    if (packets * width < 2)
      return false;
    auto writes = columns.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(writes))
      return false;
    auto store = *writes.begin();
    auto output = alias(store.getMemRef());
    if (!output || store->getNextNode() != columns.getBody()->getTerminator())
      return false;
    bool reduction = false;
    auto check = columns.getRegion().walk([&](Operation *op) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        reduction |= loop.getNumResults() > 0;
        return WalkResult::advance();
      }
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        auto input = alias(load.getMemRef());
        return input && *input != *output ? WalkResult::advance()
                                          : WalkResult::interrupt();
      }
      if (op == store || isa<scf::YieldOp>(op))
        return WalkResult::advance();
      // Values stay inside their original control-flow paths; for example
      // an integer quotient with a runtime divisor is never speculated.
      return !op->getNumRegions() && isMemoryEffectFree(op)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    });
    if (check.wasInterrupted() || !reduction)
      return false;
    SmallVector<Value> work;
    auto visit = [&](Value x) {
      if (varying.insert(x).second)
        work.push_back(x);
    };
    visit(columns.getInductionVar());
    while (!work.empty()) {
      Value v = work.pop_back_val();
      for (OpOperand &use : v.getUses()) {
        auto *op = use.getOwner();
        if (auto yield = dyn_cast<scf::YieldOp>(op)) {
          auto loop = cast<scf::ForOp>(yield->getParentOp());
          visit(loop.getRegionIterArgs()[use.getOperandNumber()]);
          visit(loop.getResult(use.getOperandNumber()));
        } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
          if (use.getOperandNumber() < 3)
            return false;
          auto i = use.getOperandNumber() - 3;
          visit(loop.getRegionIterArgs()[i]);
          visit(loop.getResult(i));
        } else if (isa<memref::StoreOp>(op)) {
          if (op != store.getOperation())
            return false;
        } else if (isa<memref::LoadOp, arith::AddIOp, arith::AddFOp,
                       arith::SubFOp, arith::MulFOp, arith::DivFOp,
                       arith::ExtFOp, arith::TruncFOp, arith::SelectOp,
                       arith::NegFOp>(op)) {
          visit(op->getResult(0));
        } else {
          return false;
        }
      }
    }
    if (!varying.contains(store.getValue()) ||
        !dense(store.getMemRef(), store.getIndices()))
      return false;
    int transfers = 0;
    for (auto v : varying) {
      auto *op = v.getDefiningOp();
      if (v == columns.getInductionVar())
        continue;
      if (auto add = dyn_cast_or_null<arith::AddIOp>(op)) {
        if (add.getLhs() != columns.getInductionVar() ||
            getConstantIntValue(add.getRhs()) != 0)
          return false;
        continue;
      }
      if (!isa<FloatType>(v.getType()))
        return false;
      if (auto read = dyn_cast_or_null<memref::LoadOp>(op)) {
        SmallVector<Value> indices(read.getIndices());
        if (!indices.empty())
          if (auto add = indices.back().getDefiningOp<arith::AddIOp>();
              add && varying.contains(add.getResult()))
            indices.back() = add.getLhs();
        // The scalar form retains each original address. Only a physical
        // packet read requires contiguous column coordinates.
        if (width > 1 && !dense(read.getMemRef(), indices))
          return false;
        ++transfers;
      }
    }
    return transfers > 0;
  }

  unsigned copies(Value value) const {
    return varying.contains(value) ? packets : 1;
  }
  Value lane(OpBuilder &b, Location loc, Value v, unsigned p, bool vector) {
    auto value = mapping[p].lookupOrDefault(v);
    return width > 1 && vector ? emitter.broadcast(b, loc, value, width)
                               : value;
  }

  void emitLoop(OpBuilder &b, scf::ForOp loop) {
    SmallVector<Value> initial;
    auto carry = loop.getRegionIterArgs();
    for (auto [arg, init] : llvm::zip_equal(carry, loop.getInitArgs()))
      for (unsigned p = 0; p < copies(arg); ++p)
        initial.push_back(
            lane(b, loop.getLoc(), init, p, varying.contains(arg)));
    auto bound = [&](Value v) { return mapping.front().lookupOrDefault(v); };
    auto projected = b.create<scf::ForOp>(
        loop.getLoc(), bound(loop.getLowerBound()), bound(loop.getUpperBound()),
        bound(loop.getStep()), initial,
        [&](OpBuilder &at, Location loc, Value iv, ValueRange state) {
          size_t pos = 0;
          for (auto &map : mapping)
            map.map(loop.getInductionVar(), iv);
          for (Value x : carry) {
            for (int64_t p = 0; p < packets; ++p)
              mapping[p].map(x, state[pos + (varying.contains(x) ? p : 0)]);
            pos += copies(x);
          }
          emitBody(at, *loop.getBody());
          SmallVector<Value> next;
          for (auto [arg, value] :
               llvm::zip_equal(carry, loop.getYieldedValues()))
            for (unsigned p = 0; p < copies(arg); ++p)
              next.push_back(lane(at, loc, value, p, varying.contains(arg)));
          at.create<scf::YieldOp>(loc, next);
        });
    size_t pos = 0;
    for (Value result : loop.getResults()) {
      for (int64_t p = 0; p < packets; ++p)
        mapping[p].map(result, projected.getResult(
                                   pos + (varying.contains(result) ? p : 0)));
      pos += copies(result);
    }
  }

  void emitBody(OpBuilder &b, Block &body) {
    for (Operation &op : body.without_terminator()) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (llvm::any_of(loop.getResults(),
                         [&](Value r) { return varying.contains(r); })) {
          emitLoop(b, loop);
          continue;
        }
      }
      if (!isa<memref::StoreOp>(op) &&
          llvm::none_of(op.getResults(),
                        [&](Value r) { return varying.contains(r); })) {
        auto *clone = b.clone(op, mapping.front());
        for (int64_t p = 1; p < packets; ++p)
          mapping[p].map(op.getResults(), clone->getResults());
        continue;
      }
      for (unsigned p = 0; p < packets; ++p) {
        auto &map = mapping[p];
        if (width == 1 || isa<arith::AddIOp>(op)) {
          b.clone(op, map);
          continue;
        }
        emitter.emit(b, op, map, width);
      }
    }
  }

  void apply() {
    OpBuilder b(columns);
    auto loc = columns.getLoc();
    mapping.resize(packets);
    Value step = b.create<arith::ConstantIndexOp>(loc, width * packets);
    auto tiled = b.create<scf::ForOp>(loc, columns.getLowerBound(),
                                      columns.getUpperBound(), step);
    b.setInsertionPointToStart(tiled.getBody());
    for (int64_t p = 0; p < packets; ++p) {
      Value col = tiled.getInductionVar();
      if (p) {
        Value inc = b.create<arith::ConstantIndexOp>(loc, p * width);
        col = b.create<arith::AddIOp>(loc, col, inc);
      }
      mapping[p].map(columns.getInductionVar(), col);
    }
    emitBody(b, *columns.getBody());
    columns.erase();
  }
};
} // namespace

void interleaveColumns(Block &owner, const CallFacts &facts, int64_t packets,
                       int64_t width, ColumnEmitter emitter) {
  if (width <= 0 || packets <= 0 ||
      (width > 1 && (!emitter.emit || !emitter.broadcast)))
    return;
  for (scf::ForOp loop :
       llvm::make_early_inc_range(owner.getOps<scf::ForOp>())) {
    Projection p{loop, facts, width, packets, emitter, {}, {}};
    if (p.analyze())
      p.apply();
  }
}
} // namespace intentdsl::shared
