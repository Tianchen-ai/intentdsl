// SPDX-License-Identifier: Apache-2.0
// Coalesce independent owners of a vector recurrence. An outer product
// updates the columns, then one row contraction projects the updated state.
// The time loop and all its publications retain their original order.
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using shared::panel::coord;
using shared::panel::integer;
static bool is(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}
static bool map(Operation *op, StringRef code) {
  return is(op, "kir.map") && op->getAttrOfType<StringAttr>("opcode") == code &&
         !op->hasAttr("fastmath") && !op->hasAttr("saturate") &&
         !op->hasAttr("denormal-fp-math");
}
static Operation *producer(Value x) {
  auto *op = x.getDefiningOp();
  if (map(op, "cast") && x.getType() == op->getOperand(0).getType())
    return op->getOperand(0).getDefiningOp();
  return op;
}
static FloatAttr scalar(Value x) {
  auto *op = x.getDefiningOp();
  if (map(op, "negate") && x.getType().isF32()) {
    if (auto a = scalar(op->getOperand(0))) {
      auto value = a.getValue();
      value.changeSign();
      return FloatAttr::get(a.getType(), value);
    }
    return {};
  }
  if (!is(op, "kir.constant") || !x.getType().isF32())
    return {};
  return op->getAttrOfType<FloatAttr>("value");
}

struct RankUpdate {
  func::FuncOp fn;
  const CallFacts &facts;
  const RowMachine &machine;
  SmallVector<int64_t> extents;
  SmallVector<Value> owners;
  scf::ForOp time;
  Value col, x, y, projection, result, final;
  int64_t rows, columns, steps, width;
  FloatAttr initial;
  DenseSet<int64_t> reads, writes;

  // Each view is bound to all outer axes in order. The free column is
  // contiguous, while a shared vector has no column coordinate.
  Value view(Operation *op, bool write, bool shared, bool last) {
    if (!is(op, write ? "kir.view_store" : "kir.view_load"))
      return {};
    auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
    if (!arg || arg.getOwner() != &fn.front() || !getElementTypeOrSelf(arg).isF32())
      return {};
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    if (!info)
      return {};
    auto group = info->getInteger("alias_group");
    auto *dims = info->getArray("shape"), *strides = info->getArray("strides");
    if (!group || *group < 0 || !dims || !strides || writes.count(*group) ||
        (write && reads.count(*group)))
      return {};
    (write ? writes : reads).insert(*group);
    std::string layout(owners.size(), 'i');
    layout += last ? "ai" : shared ? "ia" : "ii";
    auto args = op->getOperands().drop_front(write ? 2 : 1);
    auto shape = extents;
    shape.append({last ? rows : steps, shared ? rows : columns});
    auto indices = owners;
    if (!last)
      indices.push_back(time.getInductionVar());
    if (!shared)
      indices.push_back(col);
    if (dims->size() != shape.size() || strides->size() != shape.size() ||
        args.size() != indices.size() ||
        op->getAttrOfType<StringAttr>("layout") != layout)
      return {};
    for (auto [value, iv] : llvm::zip_equal(args, indices))
      if (!coord(value, iv, facts))
        return {};
    int64_t pitch = 1;
    for (size_t i = shape.size(); i-- > 0;)
      if ((*dims)[i].getAsInteger() != shape[i] ||
          (*strides)[i].getAsInteger() != pitch || llvm::MulOverflow(pitch, shape[i], pitch))
        return {};
    return arg;
  }

  bool match() {
    if (!fn->hasAttr("kir.structured") || fn->hasAttr("kir.strict_numerics") ||
        machine.orderedPanelProduct.empty() || !machine.vectorBits ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    auto *scope = &fn.front();
    Operation *finish = nullptr;
    while (!time) {
      Operation *nested = nullptr;
      for (auto &op : scope->without_terminator()) {
        if (is(&op, "kir.forall") || isa<scf::ForOp>(op)) {
          if (nested)
            return false;
          nested = &op;
        } else if (is(&op, "kir.view_store")) {
          if (finish || !isa_and_nonnull<scf::ForOp>(nested))
            return false;
          finish = &op;
        } else if (!is(&op, "kir.constant") && !is(&op, "kir.dim") &&
                   !is(&op, "kir.domain") && !is(&op, "kir.full") && !is(&op, "kir.map"))
          return false;
      }
      if (!nested)
        return false;
      if ((time = dyn_cast<scf::ForOp>(nested)))
        break;
      auto *d = nested->getOperand(0).getDefiningOp();
      if (!is(d, "kir.domain") || integer(d->getOperand(0), facts) != 0 ||
          integer(d->getOperand(2), facts) != 1)
        return false;
      auto n = integer(d->getOperand(1), facts).value_or(-1);
      if (n < 1 || n > INT32_MAX)
        return false;
      scope = &nested->getRegion(0).front();
      extents.push_back(n);
      owners.push_back(scope->getArgument(0));
    }
    if (owners.size() < 2 || !finish || time.getNumResults() != 1 ||
        !time.getResult(0).hasOneUse() || finish->getOperand(1) != time.getResult(0) ||
        integer(time.getLowerBound(), facts) != 0 ||
        integer(time.getStep(), facts) != 1)
      return false;
    col = owners.pop_back_val();
    columns = extents.pop_back_val();
    auto *fill = time.getInitArgs()[0].getDefiningOp();
    if (!is(fill, "kir.full") || fill->getNumOperands() != 2 ||
        !(initial = scalar(fill->getOperand(0))))
      return false;
    rows = integer(fill->getOperand(1), facts).value_or(0);
    steps = integer(time.getUpperBound(), facts).value_or(-1);
    if (rows < 1 || rows > 4096 || steps < 1 || steps > INT32_MAX)
      return false;
    Operation *publish = nullptr;
    for (auto &op : time.getBody()->without_terminator()) {
      if (is(&op, "kir.view_store")) {
        if (publish)
          return false;
        publish = &op;
      } else if (!is(&op, "kir.constant") && !is(&op, "kir.dim") &&
                 !is(&op, "kir.map") && !is(&op, "kir.view_load") &&
                 !is(&op, "kir.reduce"))
        return false;
    }
    Value updated = time.getBody()->getTerminator()->getOperand(0);
    auto *plus = updated.getDefiningOp();
    if (!publish || !map(plus, "add") || plus->getOperand(0) != time.getRegionIterArgs()[0])
      return false;
    auto *product = plus->getOperand(1).getDefiningOp();
    auto *sum = producer(publish->getOperand(1));
    if (!map(product, "mul") || !is(sum, "kir.reduce") ||
        sum->getNumOperands() != 2 || sum->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
      return false;
    auto seed = scalar(sum->getOperand(1));
    auto &fold = sum->getRegion(0).front();
    auto *merge = fold.getTerminator()->getOperand(0).getDefiningOp();
    if (!seed || !seed.getValue().isPosZero() || !map(merge, "add") ||
        fold.getNumArguments() != 2 || merge->getOperand(0) != fold.getArgument(0) ||
        merge->getOperand(1) != fold.getArgument(1))
      return false;
    auto *term = sum->getOperand(0).getDefiningOp();
    if (!map(term, "mul") || term->getOperand(1) != updated)
      return false;
    x = view(producer(product->getOperand(0)), false, true, false);
    y = view(producer(product->getOperand(1)), false, false, false);
    projection = view(producer(term->getOperand(0)), false, true, false);
    result = view(publish, true, false, false);
    final = view(finish, true, false, true);
    if (!x || !y || !projection || !result || !final)
      return false;
    int64_t cap = machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    if (machine.l1CacheBytes)
      cap = std::min<int64_t>(cap, machine.l1CacheBytes);
    width = std::min<int64_t>(columns, 64);
    while (width >= 4 && (columns % width || (rows * width + rows + 2 * width) * 4 > cap))
      --width;
    return width >= 4 && width % std::min<int64_t>(4, machine.vectorBits / 32) == 0;
  }
};

struct Emit {
  RankUpdate &plan;
  OpBuilder b;
  Location loc;
  SmallVector<Value> batch;
  Value zero, one;
  Emit(RankUpdate &p) : plan(p), b(&p.fn.front().front()), loc(p.fn.getLoc()) {}
  Value idx(int64_t x) { return b.create<arith::ConstantIndexOp>(loc, x); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(loc, x, y); }
  Value buffer(int64_t count) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({count}, b.getF32Type()));
  }
  void loop(int64_t n, int64_t step, llvm::function_ref<void(Value)> op, bool columns = false) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(n), idx(step));
    if (columns)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    op(l.getInductionVar());
  }
  void pack(Value from, Value to, int64_t n, Value time, Value base) {
    loop(n, 1, [&](Value j) {
      auto indices = batch;
      indices.append({time, add(base, j)});
      auto val = b.create<memref::LoadOp>(loc, from, indices);
      b.create<memref::StoreOp>(loc, val, to, ValueRange{j});
    }, true);
  }
  void publish(Value to, Value from, Value time, Value base, Value start) {
    loop(plan.width, 1, [&](Value j) {
      auto indices = batch;
      indices.append({time, add(base, j)});
      auto val = b.create<memref::LoadOp>(loc, from, ValueRange{add(start, j)});
      b.create<memref::StoreOp>(loc, val, to, indices);
    }, true);
  }
  void run() {
    auto &p = plan;
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < p.extents.size(); ++i)
      axes.push_back(i);
    auto space = b.create<OrderedOwnerSpace>(
        loc, SmallVector<Value>(p.extents.size(), p.result), axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(p.width));
    p.fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(cast<BlockArgument>(p.result).getArgNumber()));
    auto &body = space.getBody().emplaceBlock();
    for (size_t i = 0; i < axes.size(); ++i)
      batch.push_back(body.addArgument(b.getIndexType(), loc));
    b.setInsertionPointToStart(&body);
    zero = idx(0);
    one = idx(1);
    auto matrix = buffer(p.rows * p.width), row = buffer(p.rows);
    auto vector = buffer(p.width), output = buffer(p.width);
    Value init = b.create<arith::ConstantOp>(loc, p.initial);
    loop(p.columns, p.width, [&](Value base) {
      loop(p.rows * p.width, 1, [&](Value j) {
        b.create<memref::StoreOp>(loc, init, matrix, ValueRange{j});
      }, true);
      loop(p.steps, 1, [&](Value t) {
        pack(p.x, row, p.rows, t, zero);
        pack(p.y, vector, p.width, t, base);
        // An elementwise multiply followed by an add has a visible FP32
        // intermediate, even on a target with native fused contractions.
        auto update = b.create<PanelMatmul>(loc, row, vector, matrix, p.rows,
                                             p.width, 1, false, false, true);
        update->setAttr("cpu.separate_product", b.getUnitAttr());
        pack(p.projection, row, p.rows, t, zero);
        auto project = b.create<PanelMatmul>(loc, row, matrix, output, 1,
                                              p.width, p.rows, false, false, false);
        project->setAttr("cpu.separate_product", b.getUnitAttr());
        publish(p.result, output, t, base, zero);
      });
      loop(p.rows, 1, [&](Value i) {
        publish(p.final, matrix, i, base, b.create<arith::MulIOp>(loc, i, idx(p.width)));
      });
    });
    b.create<end>(loc);
    auto &entry = p.fn.front();
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    p.fn->removeAttr("kir.structured");
  }
};
} // namespace

bool formRankUpdate(func::FuncOp fn, const CallFacts &facts, const RowMachine &machine) {
  RankUpdate plan{fn, facts, machine};
  if (!plan.match())
    return false;
  Emit(plan).run();
  return true;
}
} // namespace intentdsl::cpu
