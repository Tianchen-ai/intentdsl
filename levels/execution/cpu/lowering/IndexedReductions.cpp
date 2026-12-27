// SPDX-License-Identifier: Apache-2.0
// The sparse row schedule pairs each private value with its index.
// Pack only the currently live RHS stripe,
// after proving a bound on its projected reduction coordinate.
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
static bool isMap(Operation *op, StringRef code) {
  return op && op->getName().getStringRef() == "kir.map" &&
         op->getAttrOfType<StringAttr>("opcode") == code;
}

// A position can come from any packed metadata expression. Only the
// outer nonnegative range is relevant to the local addressing proof.
static bool bounded(Value value, int64_t span) {
  if (auto n = getConstantIntValue(value))
    return *n >= 0 && *n < span;
  if (auto sel = value.getDefiningOp<arith::SelectOp>())
    return bounded(sel.getTrueValue(), span) && bounded(sel.getFalseValue(), span);
  auto *op = value.getDefiningOp();
  if (isMap(op, "cast") && value.getType().isIndex() &&
      op->getOperand(0).getType().isInteger(32))
    return bounded(op->getOperand(0), span);
  if (isMap(op, "bit_and") || isa_and_nonnull<arith::AndIOp>(op)) {
    auto mask = getConstantIntValue(op->getOperand(1));
    return mask && *mask >= 0 && *mask < span;
  }
  return false;
}

struct Projection {
  OrderedOwnerSpace space;
  const CallFacts &facts;
  const RowMachine &machine;
  scf::ForOp dot;
  memref::StoreOp publish;
  memref::LoadOp rhs;
  arith::ExtFOp lifted;
  arith::AddFOp sum;
  arith::MulFOp mul;
  Value value, index;
  bool allowFma = false;
  int64_t m, n, k, stored, group, rows, depth, pitch, width, lanes;
  DenseSet<Value> views;
  DenseSet<int64_t> aliases;

  bool view(Value v) {
    if (!views.insert(v).second)
      return true;
    auto arg = dyn_cast<BlockArgument>(v);
    auto fn = space->getParentOfType<func::FuncOp>();
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return false;
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    if (!info)
      return false;
    auto id = info->getInteger("alias_group");
    auto *shape = info->getArray("shape"), *stride = info->getArray("strides");
    auto ty = cast<MemRefType>(v.getType());
    if (!id || *id < 0 || !aliases.insert(*id).second || !shape || !stride ||
        shape->size() != stride->size() || shape->size() != ty.getRank())
      return false;
    int64_t s = 1;
    for (size_t i = shape->size(); i-- > 0;) {
      auto size = (*shape)[i].getAsInteger();
      if (!size || *size <= 0 || *size > INT32_MAX ||
          (!ty.isDynamicDim(i) && ty.getDimSize(i) != *size) ||
          (*stride)[i].getAsInteger() != s || __builtin_mul_overflow(s, *size, &s))
        return false;
    }
    return true;
  }

  bool match() {
    auto grain = space->getAttrOfType<IntegerAttr>("cpu.grain");
    auto inner = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto &body = space.getBody().front();
    if (!inner || inner.getInt() != 1 || !grain || body.getNumArguments() != 2 ||
        space->hasAttr("cpu.explicit_owner_group") || space->hasAttr("cpu.owner_pitch") ||
        space->hasAttr("cpu.column_partitions") || space->hasAttr("cpu.task_owner_span") ||
        space->hasAttr("cpu.score_cache") || space->hasAttr("cpu.worker_grain") ||
        space->getNumOperands() != 2 || space->getOperand(0) != space->getOperand(1))
      return false;
    auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{0, 1})
      return false;
    for (Operation &op : body.without_terminator()) {
      if (!dot && isa<scf::ForOp>(op))
        dot = cast<scf::ForOp>(op);
      else if (!publish && isa<memref::StoreOp>(op))
        publish = cast<memref::StoreOp>(op);
      else if (!isa<arith::ConstantOp>(op))
        return false;
    }
    if (!dot || !publish || dot.getNumResults() != 1 ||
        !dot.getResult(0).getType().isF32() ||
        publish.getValue() != dot.getResult(0) || publish.getMemRef() != space->getOperand(0) ||
        publish.getIndices().size() != 2 || publish.getIndices()[0] != body.getArgument(0) ||
        publish.getIndices()[1] != body.getArgument(1) || !view(publish.getMemRef()) ||
        getConstantIntValue(dot.getLowerBound()) != 0 ||
        getConstantIntValue(dot.getStep()) != 1 ||
        !matchPattern(dot.getInitArgs()[0], m_PosZeroFloat()))
      return false;
    k = getConstantIntValue(dot.getUpperBound()).value_or(0);
    auto *shape = facts.shapeOf(publish.getMemRef());
    m = *(*shape)[0].getAsInteger();
    n = *(*shape)[1].getAsInteger();
    sum = dot.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
    if (!sum || sum.getLhs() != dot.getRegionIterArgs()[0])
      return false;
    mul = sum.getRhs().getDefiningOp<arith::MulFOp>();
    if (!sum->hasOneUse() || !mul || !mul->hasOneUse() || !dot.getRegionIterArgs()[0].hasOneUse())
      return false;
    value = mul.getLhs();
    if (mul->hasAttr("denormal-fp-math") || sum->hasAttr("denormal-fp-math"))
      return false;
    auto fn = space->getParentOfType<func::FuncOp>();
    auto a = value.getDefiningOp<arith::ExtFOp>();
    allowFma = a && a.getIn().getType().isF16() &&
               !fn->hasAttr("kir.strict_numerics") &&
               intentdsl::kir::permitsContraction(fn) &&
               kir::hasFastMath(mul, arith::FastMathFlags::contract) &&
               kir::hasFastMath(sum, arith::FastMathFlags::contract);
    lifted = mul.getRhs().getDefiningOp<arith::ExtFOp>();
    if (!lifted || !lifted->hasOneUse())
      return false;
    rhs = lifted.getIn().getDefiningOp<memref::LoadOp>();
    if (!rhs || !rhs->hasOneUse() || !rhs.getType().isF16() || !view(rhs.getMemRef()) ||
        rhs.getIndices().size() != 2 || rhs.getIndices()[1] != body.getArgument(1))
      return false;
    for (auto *user : body.getArgument(1).getUsers())
      if (user != rhs && user != publish)
        return false;
    for (auto &op : dot.getBody()->without_terminator()) {
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (load.getMemRef() == publish.getMemRef() || !view(load.getMemRef()))
          return false;
      } else if (op.getNumRegions() || (!isMemoryEffectFree(&op) &&
                 op.getName().getStringRef() != "kir.map")) {
        return false;
      }
    }
    index = rhs.getIndices()[0];
    auto plus = index.getDefiningOp<arith::AddIOp>();
    auto base = plus ? plus.getLhs().getDefiningOp<arith::MulIOp>() : arith::MulIOp{};
    auto block = base ? base.getLhs().getDefiningOp<arith::DivUIOp>() : arith::DivUIOp{};
    if (!block || block.getLhs() != dot.getInductionVar())
      return false;
    stored = getConstantIntValue(block.getRhs()).value_or(0);
    group = getConstantIntValue(base.getRhs()).value_or(0);
    auto *dense = facts.shapeOf(rhs.getMemRef());
    if (stored < 1 || stored > 32 || group < stored || group > 64 ||
        k < stored || k > INT32_MAX || k % stored ||
        k / stored * group != (*dense)[0].getAsInteger() ||
        n != (*dense)[1].getAsInteger() || !bounded(plus.getRhs(), group))
      return false;

    lanes = machine.vectorBits / 32;
    if (lanes < 4 || n % lanes)
      return false;
    // Reserve half the vectors for the indexed stream and its addresses
    // when one packet can be updated with a single fused instruction.
    // Keep a separate product register for non-contracted arithmetic.
    int64_t basePackets = std::min<int64_t>(8, machine.ownerRegisters / 4);
    if (basePackets < 1)
      return false;
    // Preserve the narrowest viable non-fused stripe. Shrinking it solely
    // to fit a cache would repeatedly stage the same indices and values.
    while (basePackets > 1 && n % (lanes * basePackets))
      --basePackets;
    int64_t packets = allowFma ? std::min<int64_t>(16, machine.ownerRegisters / 2)
                               : basePackets;
    int64_t budget = machine.privatePanelBytes / 4;
    if (machine.ownerStackBytes > 0)
      budget = std::min<int64_t>(budget, machine.ownerStackBytes / 4);
    for (; packets >= basePackets; --packets) {
      width = lanes * packets;
      if (n % width)
        continue;
      // One L1 stripe feeds an entire batch of rows. Avoid shortening
      // the depth below a packet to accommodate a wider register tile.
      depth = std::min<int64_t>(32 / stored, k / stored) * stored;
      while (depth && (k % depth ||
             depth / stored * group * width * 4 > machine.l1CacheBytes))
        depth -= stored;
      if (!depth || (packets > 8 && depth < lanes))
        continue;
      int64_t fixed = depth / stored * group * width;
      int64_t workers = std::max<int64_t>(1, machine.workers);
      double best = 0;
      for (int64_t batch = 2; batch <= std::min<int64_t>(grain.getInt(), m); batch *= 2) {
        if (m % batch || grain.getInt() % batch)
          break;
        if (batch > 32 && m / batch < workers)
          break;
        if (batch > (budget - fixed) / (width + 2 * depth))
          break;
        int64_t available = (budget - fixed) / batch - 2 * depth;
        int64_t span = std::min<int64_t>(n, available) / width * width;
        while (span > width && n % span)
          span -= width;
        // Amortized staging traffic per selected product. The expanded
        // right stripe is shared over batch, and decoded values/indices
        // are shared over span. The recurrence itself stays in K order.
        double bytes = 6.0 * group / (stored * batch) + 8.0 / span;
        if (!best || bytes < best) {
          rows = batch;
          pitch = span;
          best = bytes;
        }
      }
      if (best)
        return true;
    }
    return false;
  }
};

// Emit the same register recurrence for any bounded position expression.
// Each column packet uses a contiguous RHS load and its own live sum.
struct Emit {
  Projection &p;
  OpBuilder b;
  Location loc;
  Value zero, one, lhs, offsets, right, output;
  VectorType packet;
  Emit(Projection &p) : p(p), b(p.space), loc(p.space.getLoc()) {}
  Value idx(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(loc, x, y); }
  Value at(Value row, Value col, int64_t pitch) {
    return add(b.create<arith::MulIOp>(loc, row, idx(pitch)), col);
  }
  Value alloc(int64_t count, Type ty) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({count}, ty));
  }
  void loop(int64_t count, int64_t step, llvm::function_ref<void(Value)> fn) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(count), idx(step));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    fn(l.getInductionVar());
  }
  Value load(Value base, Value index) {
    return b.create<memref::LoadOp>(loc, base, ValueRange{index});
  }
  Value read(Value base, Value index) {
    return b.create<vector::TransferReadOp>(loc, packet, base, ValueRange{index},
                                            ArrayRef<bool>{true});
  }
  void write(Value v, Value base, ValueRange indices) {
    b.create<vector::TransferWriteOp>(loc, v, base, indices, ArrayRef<bool>{true});
  }
  void microkernel(IndexedPanel op) {
    auto col = op.getColumn();
    loop(p.rows, 1, [&](Value r) {
      SmallVector<Value> sums, addresses;
      for (int64_t i = 0; i < p.width; i += p.lanes) {
        auto x = at(r, add(col, idx(i)), p.pitch);
        addresses.push_back(x);
        sums.push_back(read(output, x));
      }
      auto reduce = b.create<scf::ForOp>(loc, zero, idx(p.depth), one, sums);
      reduce->setAttr("cpu.indexed_register_panel",
                      b.getDenseI64ArrayAttr({p.rows, p.depth, p.width, p.lanes}));
      b.setInsertionPointToStart(reduce.getBody());
      auto x = at(r, reduce.getInductionVar(), p.depth);
      auto broadcast = b.create<vector::BroadcastOp>(loc, packet, load(lhs, x));
      auto where = b.create<arith::IndexCastOp>(loc, b.getIndexType(), load(offsets, x));
      SmallVector<Value> next;
      for (auto [i, incoming] : llvm::enumerate(reduce.getRegionIterArgs())) {
        auto row = read(right, at(where, idx(i * p.lanes), p.width));
        if (op->hasAttr("cpu.indexed_fma"))
          next.push_back(b.create<vector::FMAOp>(loc, broadcast, row, incoming));
        else {
          auto term = b.create<arith::MulFOp>(loc, broadcast, row);
          next.push_back(b.create<arith::AddFOp>(loc, incoming, term));
        }
      }
      b.create<scf::YieldOp>(loc, next);
      b.setInsertionPointAfter(reduce);
      for (auto [pos, value] : llvm::zip_equal(addresses, reduce.getResults()))
        write(value, output, ValueRange{pos});
    });
    op.erase();
  }
  LogicalResult run(const compiler::TargetProfile &profile) {
    auto &old = p.space.getBody().front();
    auto dst = p.publish.getMemRef();
    auto space = b.create<OrderedOwnerSpace>(loc, ValueRange{dst}, ArrayRef<int64_t>{0});
    auto grain = p.space->getAttrOfType<IntegerAttr>("cpu.grain");
    space->setAttr("cpu.grain", grain);
    space->setAttr("cpu.owner_batch", b.getI64IntegerAttr(p.rows));
    space->setAttr("cpu.owners", b.getI64IntegerAttr(p.m));
    space->setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    space->setAttr("cpu.worker_grain", b.getI64IntegerAttr(
        std::min<int64_t>(grain.getInt(), p.rows * llvm::divideCeil(
            p.m / p.rows, std::max<int64_t>(1, p.machine.workers)))));
    auto &body = space.getBody().emplaceBlock();
    auto owner = body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    IRMapping common;
    for (auto c : old.getOps<arith::ConstantOp>())
      b.clone(*c, common);
    auto fp = b.getF32Type();
    packet = VectorType::get({p.lanes}, fp);
    auto narrow = VectorType::get({p.lanes}, b.getF16Type());
    zero = idx(0);
    one = idx(1);
    int64_t span = p.depth / p.stored * p.group;
    lhs = alloc(p.rows * p.depth, fp);
    offsets = alloc(p.rows * p.depth, b.getI32Type());
    right = alloc(span * p.width, fp);
    output = alloc(p.rows * p.pitch, fp);
    Value init = b.create<vector::BroadcastOp>(
        loc, packet, common.lookupOrDefault(p.dot.getInitArgs()[0]));
    LogicalResult status = success();
    loop(p.n, p.pitch, [&](Value first) {
      loop(p.rows * p.pitch, p.lanes, [&](Value j) { write(init, output, ValueRange{j}); });
      loop(p.k, p.depth, [&](Value begin) {
        auto start = b.create<arith::MulIOp>(
            loc, b.create<arith::DivUIOp>(loc, begin, idx(p.stored)), idx(p.group));
        loop(p.rows, 1, [&](Value r) {
          auto row = add(owner, r);
          loop(p.depth, 1, [&](Value k) {
            IRMapping map(common);
            map.map(old.getArgument(0), row);
            map.map(p.dot.getInductionVar(), add(begin, k));
            for (auto &op : p.dot.getBody()->without_terminator())
              if (&op != p.rhs && &op != p.lifted &&
                  &op != p.sum && &op != p.mul)
                b.clone(op, map);
            Value pos = b.create<arith::SubIOp>(loc, map.lookupOrDefault(p.index), start);
            Value linear = at(r, k, p.depth);
            b.create<memref::StoreOp>(loc, map.lookupOrDefault(p.value), lhs, ValueRange{linear});
            b.create<memref::StoreOp>(loc, b.create<arith::IndexCastOp>(
                loc, b.getI32Type(), pos), offsets, ValueRange{linear});
          });
        });
        loop(p.pitch, p.width, [&](Value col) {
          loop(span, 1, [&](Value k) {
            auto src = add(start, k);
            loop(p.width, p.lanes, [&](Value j) {
              auto raw = b.create<vector::TransferReadOp>(
                  loc, narrow, p.rhs.getMemRef(), ValueRange{src, add(first, add(col, j))},
                  ArrayRef<bool>{true});
              write(b.create<arith::ExtFOp>(loc, packet, raw.getResult()), right,
                    ValueRange{at(k, j, p.width)});
            });
          });
          auto op = b.create<IndexedPanel>(loc, lhs, offsets, right, output, col, p.rows,
                                            p.depth, span, p.width, p.pitch);
          if (p.allowFma)
            op->setAttr("cpu.indexed_fma", b.getUnitAttr());
          if (failed(op.verify())) {
            status = failure();
            return;
          }
          if (auto err = profile.checkImplementationForOp(p.machine.indexedPanelProduct, op)) {
            op.emitError() << llvm::toString(std::move(err));
            status = failure();
            return;
          }
          microkernel(op);
        });
      });
      loop(p.rows, 1, [&](Value r) {
        loop(p.pitch, p.lanes, [&](Value j) {
          write(read(output, at(r, j, p.pitch)), dst, ValueRange{add(owner, r), add(first, j)});
        });
      });
    });
    b.create<end>(loc);
    p.space.erase();
    return status;
  }
};

struct IndexedReductions : PassWrapper<IndexedReductions, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(IndexedReductions)
  const compiler::TargetProfile *profile;
  explicit IndexedReductions(const compiler::TargetProfile &p) : profile(&p) {}
  void getDependentDialects(DialectRegistry &r) const override { r.insert<vector::VectorDialect>(); }
  void runOnOperation() override {
    auto *machine = profile->services.get<RowMachine>();
    auto *facts = profile->services.get<CallFacts>();
    if (!machine || !facts || machine->indexedPanelProduct.empty())
      return;
    if (auto err = profile->checkImplementation(machine->indexedPanelProduct)) {
      llvm::consumeError(std::move(err));
      return;
    }
    getOperation().walk([&](OrderedOwnerSpace space) {
      Projection p{space, *facts, *machine};
      if (p.match() && failed(Emit(p).run(*profile)))
        signalPassFailure();
    });
  }
};
} // namespace
void addIndexedReductions(OpPassManager &pm, const compiler::TargetProfile &profile) {
  pm.addPass(std::make_unique<IndexedReductions>(profile));
}
} // namespace intentdsl::cpu
