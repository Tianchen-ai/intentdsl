#include "intentdsl/levels/structured/shared/ir/PanelCarry.h"
#include "PanelProduct.h"
#include "PanelPackets.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
LogicalResult formPanelSolve(func::FuncOp, const CallFacts &,
                             const RowMachine &);
bool formPanelScan(func::FuncOp, const CallFacts &, const RowMachine &);
bool formRankUpdate(func::FuncOp, const CallFacts &, const RowMachine &);
bool formMaskedProduct(func::FuncOp, const CallFacts &, const RowMachine &);
bool formIndexedChain(func::FuncOp, const CallFacts &, const RowMachine &);
bool formGroupProduct(func::FuncOp, const CallFacts &, const RowMachine &);
bool formPanelChain(func::FuncOp, const CallFacts &, const RowMachine &);
bool formIndexedProducts(func::FuncOp, const CallFacts &, const RowMachine &);
bool formIndexedMoments(func::FuncOp, const CallFacts &, const RowMachine &);
namespace {
// A rounded RHS is consumed by every output row. Widen its visible
// half result once, after (and never instead of) the author's truncation.
bool expandedProductInput(Value v, const RowMachine &machine) {
  auto ty = getElementTypeOrSelf(v);
  return machine.vectorPrivateTransfers && (ty.isF16() || ty.isBF16()) &&
         !v.use_empty() && llvm::all_of(v.getUses(), [](OpOperand &use) {
           return use.getOperandNumber() == 1 &&
                  use.getOwner()->getName().getStringRef() ==
                      "kir.tensor_contract";
         });
}
// Each worker advances a private K x N strip. The ordered loop has one
// physical state and does not expose a separate value per matrix element.
struct CarryOwner {
  shared::PanelCarry &p;
  OpBuilder b;
  Location loc;
  int64_t width, lanes, regs;
  Block *owner;
  Value step, first, zero, one, span;
  DenseMap<Value, Value> panels, scalars;
  DenseSet<Value> fused;
  const RowMachine &machine;
  CarryOwner(shared::PanelCarry &plan, int64_t w, const RowMachine &machine)
      : p(plan), b(&p.function.front().front()), loc(p.function.getLoc()),
        width(w), lanes(machine.vectorBits / 32), regs(machine.ownerRegisters),
        machine(machine) {}
  Value idx(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(loc, x, y); }
  Value offset(Value i, Value j) {
    return add(b.create<arith::MulIOp>(loc, i, span), j);
  }
  Value alloc(int64_t rows, Type type) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(owner);
    return b.create<memref::AllocaOp>(loc,
                                      MemRefType::get({rows * width}, type));
  }
  template <typename F>
  void loop(Value hi, Value stride, F body, bool strip = false) {
    auto l = b.create<scf::ForOp>(loc, zero, hi, stride);
    if (strip)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    body(l.getInductionVar());
  }
  SmallVector<Value> coords(bool end = false) {
    SmallVector<Value> ix;
    if (!end)
      ix.push_back(step);
    llvm::append_range(ix, owner->getArguments());
    return ix;
  }
  Value load(Value v, Value i, Value j, Value at = {}) {
    if (auto s = scalars.lookup(v))
      return s;
    if (auto buf = panels.lookup(v))
      return b.create<memref::LoadOp>(loc, buf,
                                      ValueRange{at ? at : offset(i, j)});
    auto *op = v.getDefiningOp();
    if (fused.contains(v))
      return point(*op, i, j, at);
    if (op->getName().getStringRef() == "kir.transpose")
      return load(op->getOperand(0), j, i);
    auto ix = coords();
    ix.append({i, p.shapes.lookup(v).split ? add(first, j) : j});
    return b.create<memref::LoadOp>(loc, op->getOperand(0), ix);
  }
  Value fp(Value v) {
    return v.getType().isF32()
               ? v
               : Value(b.create<arith::ExtFOp>(loc, b.getF32Type(), v));
  }
  Value point(Operation &op, Value i, Value j, Value at) {
    auto tag = op.getAttrOfType<StringAttr>("opcode").getValue();
    auto a = load(op.getOperand(0), i, j, at);
    if (tag == "cast") {
      auto ty = getElementTypeOrSelf(op.getResult(0));
      return ty.isF32() ? fp(a) : Value(b.create<arith::TruncFOp>(loc, ty, a));
    }
    auto y = load(op.getOperand(1), i, j, at);
    auto flags = kir::getFastMathFlags(&op);
    if (tag == "add")
      return b.create<arith::AddFOp>(loc, a, y, flags);
    if (tag == "sub")
      return b.create<arith::SubFOp>(loc, a, y, flags);
    return b.create<arith::MulFOp>(loc, a, y, flags);
  }
  void store(Value dst, Value v, int64_t rows, bool end = false) {
    loop(idx(rows), one, [&](Value i) {
      loop(
          span, one,
          [&](Value j) {
            auto ix = coords(end);
            ix.append({i, add(first, j)});
            b.create<memref::StoreOp>(loc, load(v, i, j), dst, ix);
          },
          true);
    });
  }
  bool product(Operation &op, Value dst, int64_t rows) {
    auto lhs = op.getOperand(0), rhs = op.getOperand(1);
    return panelProduct(
        b, loc, lanes, regs, rows, width, p.shapes.lookup(lhs).columns,
        [&](Value i, Value k) { return fp(load(lhs, i, k)); },
        [&](Value k, Value j) { return fp(load(rhs, k, j)); },
        [&](Value i, Value j, Value x) {
          b.create<memref::StoreOp>(loc, x, dst, ValueRange{offset(i, j)});
        });
  }
  void apply(Operation &op) {
    auto k = op.getName().getStringRef();
    if (auto it = p.windows.find(&op); it != p.windows.end()) {
      auto win = it->second;
      auto row = b.create<arith::MulIOp>(loc, step, idx(win.rows));
      loop(idx(win.rows), one, [&](Value i) {
        auto pos = add(row, i);
        if (win.length % win.rows) {
          Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                               pos, idx(win.length));
          auto branch = b.create<scf::IfOp>(loc, live, false);
          b.setInsertionPointToStart(branch.thenBlock());
        }
        loop(
            span, one,
            [&](Value j) {
              SmallVector<Value> ix(owner->getArguments());
              ix.insert(ix.begin() + win.axis, pos);
              ix.push_back(add(first, j));
              b.create<memref::StoreOp>(loc, load(op.getOperand(3), i, j),
                                        op.getOperand(0), ix);
            },
            true);
      });
      return;
    }
    if (k == "kir.view_store") {
      auto x = op.getOperand(1);
      store(op.getOperand(0), x, p.shapes.lookup(x).rows);
      return;
    }
    auto v = op.getResult(0);
    auto sh = p.shapes.lookup(v);
    if (k == "kir.view_load") {
      if (!sh.rows)
        scalars[v] = b.create<memref::LoadOp>(loc, op.getOperand(0), coords());
      return;
    }
    if (k == "kir.transpose")
      return;
    auto ty = getElementTypeOrSelf(v);
    if (k == "kir.map" && v.hasOneUse()) {
      auto kind = (*v.getUsers().begin())->getName().getStringRef();
      if (kind == "kir.map" || kind == "kir.view_store" ||
          p.windows.count(*v.getUsers().begin())) {
        fused.insert(v);
        return;
      }
    }
    bool widen = expandedProductInput(v, machine);
    // Only an elementwise final update can overwrite its own prior lane.
    // At this point every product and every publication reading the old
    // state has completed.
    bool commit = k == "kir.map" && &op == p.body.back() &&
                  v == p.loop.getYieldedValues()[0];
    auto dst = commit ? panels.lookup(p.loop.getRegionIterArgs()[0])
                      : alloc(sh.rows, widen ? b.getF32Type() : ty);
    panels[v] = dst;
    if (k == "kir.tensor_contract" && product(op, dst, sh.rows))
      return;
    loop(idx(sh.rows), one, [&](Value i) {
      if (k == "kir.tensor_contract") {
        auto a = op.getOperand(0), rhs = op.getOperand(1);
        Value init = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
        auto row = b.create<arith::MulIOp>(loc, i, span);
        loop(
            span, one,
            [&](Value j) {
              b.create<memref::StoreOp>(loc, init, dst,
                                        ValueRange{add(row, j)});
            },
            true);
        loop(idx(p.shapes.lookup(a).columns), one, [&](Value r) {
          Value scale = fp(load(a, i, r));
          loop(
              span, one,
              [&](Value j) {
                auto index = add(row, j);
                Value old =
                    b.create<memref::LoadOp>(loc, dst, ValueRange{index});
                Value product =
                    b.create<arith::MulFOp>(loc, scale, fp(load(rhs, r, j)),
                                            arith::FastMathFlags::contract);
                Value sum = b.create<arith::AddFOp>(
                    loc, old, product, arith::FastMathFlags::contract);
                b.create<memref::StoreOp>(loc, sum, dst, ValueRange{index});
              },
              true);
        });
        return;
      }
      loop(
          span, one,
          [&](Value j) {
            auto at = offset(i, j);
            Value result = point(op, i, j, at);
            b.create<memref::StoreOp>(loc, widen ? fp(result) : result, dst,
                                      ValueRange{at});
          },
          true);
    });
  }
  void emit() {
    auto fn = p.function;
    fn->setAttr(
        "kir.domain_arg",
        b.getI64IntegerAttr(cast<BlockArgument>(p.destination).getArgNumber()));
    SmallVector<Value> bases(p.outer.size(), p.destination);
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < p.outer.size(); ++i)
      axes.push_back(i);
    auto space = b.create<OrderedOwnerSpace>(loc, bases, axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(width));
    owner = &space.getBody().emplaceBlock();
    for (auto unused : p.outer) {
      (void)unused;
      owner->addArgument(b.getIndexType(), loc);
    }
    b.setInsertionPointToStart(owner);
    zero = idx(0);
    one = idx(1);
    span = idx(width);
    Value state = alloc(p.rows, b.getF32Type());
    auto incoming = p.loop.getRegionIterArgs()[0];
    panels[incoming] = state;
    loop(idx(p.columns), span, [&](Value col) {
      first = col;
      Value initial = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
      loop(
          idx(p.rows * width), one,
          [&](Value i) {
            b.create<memref::StoreOp>(loc, initial, state, ValueRange{i});
          },
          true);
      loop(idx(p.steps), one, [&](Value tick) {
        step = tick;
        for (auto *op : p.body)
          apply(*op);
        auto updated = p.loop.getYieldedValues()[0];
        if (panels.lookup(updated) == state)
          return;
        loop(idx(p.rows), one, [&](Value i) {
          loop(
              span, one,
              [&](Value j) {
                b.create<memref::StoreOp>(loc, load(updated, i, j), state,
                                          ValueRange{offset(i, j)});
              },
              true);
        });
      });
      store(p.destination, incoming, p.rows, true);
    });
    b.create<end>(loc);
    auto &body = fn.front();
    while (body.back().getPrevNode() != &body.front())
      body.back().getPrevNode()->erase();
    fn->removeAttr("kir.structured");
  }
};
// Vectorize only complete unit-stride strips. Reads and the single write
// may alias a private accumulator only at the exact same lane index.
struct VectorizeCarry : PassWrapper<VectorizeCarry, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorizeCarry)
  int64_t lanes;
  bool uniformMath;
  VectorizeCarry(int64_t n, bool uniformMath)
      : lanes(n), uniformMath(uniformMath) {}
  // Widen the unit-stride dimension of a private product, carrying the
  // complete accumulator tile through the inner reduction. Index arithmetic
  // and LHS loads independent of the column coordinate stay scalar.
  void product(scf::ForOp loop) {
    auto extent = getConstantIntValue(loop.getUpperBound());
    auto reductions = loop.getBody()->getOps<scf::ForOp>();
    if (!extent || *extent % lanes || !llvm::hasSingleElement(reductions) ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return;
    auto dot = *reductions.begin();
    DenseSet<Value> columns{loop.getInductionVar()};
    if (loop.walk<WalkOrder::PreOrder>([&](Operation *op) {
              if (isa<scf::ForOp, scf::YieldOp, arith::ConstantOp,
                      arith::ExtFOp, arith::AddFOp, arith::MulFOp>(op))
                return WalkResult::advance();
              if (auto read = dyn_cast<memref::LoadOp>(op)) {
                if (!llvm::any_of(read.getIndices().drop_back(),
                                  [&](Value x) { return columns.contains(x); }))
                  return WalkResult::advance();
              }
              if (auto write = dyn_cast<memref::StoreOp>(op)) {
                if (write.getIndices().size() == 1 &&
                    columns.contains(write.getIndices().back()) &&
                    write.getMemRef().getDefiningOp<memref::AllocaOp>())
                  return WalkResult::advance();
              }
              if (isa<arith::AddIOp, arith::MulIOp>(op)) {
                auto count = llvm::count_if(op->getOperands(), [&](Value x) {
                  return columns.contains(x);
                });
                if (!count)
                  return WalkResult::advance();
                if (count == 1 && isa<arith::AddIOp>(op)) {
                  columns.insert(op->getResult(0));
                  return WalkResult::advance();
                }
              }
              return WalkResult::interrupt();
            })
            .wasInterrupted())
      return;
    OpBuilder b(loop);
    auto loc = loop.getLoc();
    auto step = b.create<arith::ConstantIndexOp>(loc, lanes);
    auto next = b.create<scf::ForOp>(loc, loop.getLowerBound(),
                                     loop.getUpperBound(), step);
    b.setInsertionPointToStart(next.getBody());
    IRMapping map;
    map.map(loop.getInductionVar(), next.getInductionVar());
    auto type = [&](Type t) { return VectorType::get({lanes}, t); };
    auto widen = [&](Value v) -> Value {
      Value x = map.lookupOrDefault(v);
      if (isa<VectorType>(x.getType()))
        return x;
      return b.create<vector::BroadcastOp>(loc, type(x.getType()), x);
    };
    auto indices = [&](ValueRange ix) {
      return llvm::map_to_vector(
          ix, [&](Value x) { return map.lookupOrDefault(x); });
    };
    for (auto &op : loop.getBody()->without_terminator()) {
      if (&op == dot.getOperation()) {
        auto seeds = llvm::map_to_vector(dot.getInitArgs(), widen);
        auto panel = b.create<scf::ForOp>(
            loc, map.lookupOrDefault(dot.getLowerBound()),
            map.lookupOrDefault(dot.getUpperBound()),
            map.lookupOrDefault(dot.getStep()), seeds,
            [&](OpBuilder &at, Location, Value r, ValueRange acc) {
              OpBuilder::InsertionGuard guard(b);
              b.restoreInsertionPoint(at.saveInsertionPoint());
              map.map(dot.getInductionVar(), r);
              map.map(dot.getRegionIterArgs(), acc);
              for (auto &e : dot.getBody()->without_terminator()) {
                if (auto read = dyn_cast<memref::LoadOp>(e);
                    read && columns.contains(read.getIndices().back())) {
                  auto t = read.getType();
                  auto pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(t));
                  auto fragment = b.create<vector::TransferReadOp>(
                      loc, type(t), read.getMemRef(),
                      indices(read.getIndices()), pad, ArrayRef<bool>{true});
                  map.map(read.getResult(), fragment.getResult());
                } else if (llvm::any_of(e.getOperands(), [&](Value v) {
                             return isa<VectorType>(
                                 map.lookupOrDefault(v).getType());
                           })) {
                  OperationState state(loc, e.getName());
                  state.addOperands(
                      llvm::map_to_vector(e.getOperands(), widen));
                  state.addTypes(type(e.getResult(0).getType()));
                  state.addAttributes(e.getAttrs());
                  map.map(e.getResult(0), b.create(state)->getResult(0));
                } else
                  b.clone(e, map);
              }
              b.create<scf::YieldOp>(
                  loc, llvm::map_to_vector(dot.getYieldedValues(), widen));
            });
        panel->setAttr("cpu.panel_product", b.getUnitAttr());
        map.map(dot.getResults(), panel.getResults());
      } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
        b.create<vector::TransferWriteOp>(
            loc, widen(write.getValue()), write.getMemRef(),
            indices(write.getIndices()), ArrayRef<bool>{true});
      } else
        b.clone(op, map);
    }
    loop.erase();
  }
  // A compact [row,...,depth] capture or flat private [row,depth]
  // packing feeds a distinct private [depth,row] tile.
  // Re-prove both affine maps before the first lane permutation, including
  // when resuming from a serialized CPU stage.
  void transpose(scf::ForOp rows) {
    auto nest = rows.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(nest) || lanes > 16 || !llvm::isPowerOf2_64(lanes))
      return;
    auto inner = *nest.begin();
    auto complete = [&](scf::ForOp l) {
      auto n = getConstantIntValue(l.getUpperBound());
      return n && *n > 0 && *n % lanes == 0 && !l.getNumResults() &&
             matchPattern(l.getLowerBound(), m_Zero()) &&
             matchPattern(l.getStep(), m_One());
    };
    if (!complete(rows) || !complete(inner))
      return;
    auto reads = inner.getBody()->getOps<memref::LoadOp>();
    auto writes = inner.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(reads) || !llvm::hasSingleElement(writes))
      return;
    auto read = *reads.begin();
    auto write = *writes.begin();
    for (auto &op : rows.getBody()->without_terminator())
      if (&op != inner.getOperation() &&
          !isa<arith::ConstantOp, arith::AddIOp, arith::MulIOp>(op))
        return;
    for (auto &op : inner.getBody()->without_terminator())
      if (!isa<arith::ConstantOp, arith::AddIOp, arith::MulIOp, arith::ExtFOp,
               memref::LoadOp, memref::StoreOp>(op))
        return;
    auto ix = read.getIndices();
    Value dst = write.getMemRef(), src = read.getMemRef();
    auto arg = dyn_cast<BlockArgument>(src);
    auto fn = rows->getParentOfType<func::FuncOp>();
    if (!dst.getDefiningOp<memref::AllocaOp>() || !rows.isDefinedOutsideOfLoop(dst) ||
        write.getIndices().size() != 1)
      return;
    if (ix.empty())
      return;
    arith::AddIOp row;
    unsigned sourceAxis = 0;
    bool packed = !arg && src != dst && src.getDefiningOp<memref::AllocaOp>() &&
                  rows.isDefinedOutsideOfLoop(src) && ix.size() == 1;
    if (packed) {
      row = ix.front().getDefiningOp<arith::AddIOp>();
      if (!row)
        return;
      auto stride = row.getLhs().getDefiningOp<arith::MulIOp>();
      if (row.getRhs() != inner.getInductionVar() || !stride ||
          stride.getLhs() != rows.getInductionVar() ||
          getConstantIntValue(stride.getRhs()) != getConstantIntValue(inner.getUpperBound()))
        return;
    } else {
      if (!arg || arg.getOwner() != &fn.front() || ix.size() < 2 ||
          ix.back() != inner.getInductionVar())
        return;
      // Any leading axis may name the advancing row. Batch and group
      // coordinates must be invariant over the entire register tile.
      for (auto [axis, index] : llvm::enumerate(ix.drop_back())) {
        if (rows.isDefinedOutsideOfLoop(index))
          continue;
        auto advance = index.getDefiningOp<arith::AddIOp>();
        if (row || !advance || advance.getRhs() != rows.getInductionVar() ||
            !rows.isDefinedOutsideOfLoop(advance.getLhs()))
          return;
        row = advance;
        sourceAxis = axis;
      }
      if (!row)
        return;
      auto stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "cpu.strides");
      if (!stride || stride.size() != ix.size() || stride.asArrayRef().back() != 1)
        return;
    }
    auto pos = write.getIndices().front().getDefiningOp<arith::AddIOp>();
    if (!pos || pos.getRhs() != rows.getInductionVar())
      return;
    auto mul = pos.getLhs().getDefiningOp<arith::MulIOp>();
    if (!mul || mul.getLhs() != inner.getInductionVar() ||
        getConstantIntValue(mul.getRhs()) != getConstantIntValue(rows.getUpperBound()))
      return;
    auto ext = write.getValue().getDefiningOp<arith::ExtFOp>();
    if ((ext ? ext.getIn() : write.getValue()) != read.getResult())
      return;
    auto loc = rows.getLoc();
    OpBuilder b(rows);
    auto step = b.create<arith::ConstantIndexOp>(loc, lanes);
    auto outer = b.create<scf::ForOp>(loc, rows.getLowerBound(), rows.getUpperBound(), step);
    outer->setAttr("cpu.register_transpose", b.getI64IntegerAttr(lanes));
    b.setInsertionPointToStart(outer.getBody());
    auto j = outer.getInductionVar();
    Value dmax = b.create<arith::ConstantIndexOp>(loc, *getConstantIntValue(inner.getUpperBound()));
    auto col = b.create<scf::ForOp>(loc, rows.getLowerBound(), dmax, step);
    b.setInsertionPointToStart(col.getBody());
    auto d = col.getInductionVar();
    auto add = [&](Value x, int64_t r) -> Value {
      return b.create<arith::AddIOp>(loc, x, b.create<arith::ConstantIndexOp>(loc, r));
    };
    Value base = packed ? j : b.create<arith::AddIOp>(loc, row.getLhs(), j).getResult();
    transposePackets(b, loc, lanes, [&](int64_t r) -> Value {
      SmallVector<Value> coords(ix);
      if (packed) {
        auto line = b.create<arith::MulIOp>(loc, add(base, r), dmax);
        coords.front() = b.create<arith::AddIOp>(loc, line, d);
      } else {
        coords[sourceAxis] = add(base, r);
        coords.back() = d;
      }
      return b.create<vector::TransferReadOp>(loc, VectorType::get({lanes}, read.getType()),
                                                src, coords, ArrayRef<bool>{true});
    }, [&](int64_t r, Value v) {
      if (ext)
        v = b.create<arith::ExtFOp>(loc, VectorType::get({lanes}, ext.getType()), v);
      auto line = b.create<arith::MulIOp>(loc, add(d, r), rows.getUpperBound());
      auto at = b.create<arith::AddIOp>(loc, line, j);
      b.create<vector::TransferWriteOp>(loc, v, dst, ValueRange{at}, ArrayRef<bool>{true});
    });
    rows.erase();
  }
  void visit(scf::ForOp loop) {
    if (loop->hasAttr("cpu.transpose_columns"))
      return transpose(loop);
    if (loop->hasAttr("cpu.product_columns"))
      return product(loop);
    if (!loop->hasAttr("cpu.carry_columns") || loop.getNumResults() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return;
    auto hi = getConstantIntValue(loop.getUpperBound());
    if (!hi || *hi % lanes)
      return;
    auto stores = loop.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(stores))
      return;
    auto store = *stores.begin();
    Value iv = loop.getInductionVar();
    auto contiguous = [&](ValueRange ix) {
      if (ix.empty() || !llvm::all_of(ix.drop_back(), [&](Value x) {
            return loop.isDefinedOutsideOfLoop(x);
          }))
        return false;
      if (ix.back() == iv)
        return true;
      auto plus = ix.back().getDefiningOp<arith::AddIOp>();
      return plus && ((plus.getRhs() == iv &&
                       loop.isDefinedOutsideOfLoop(plus.getLhs())) ||
                      (plus.getLhs() == iv &&
                       loop.isDefinedOutsideOfLoop(plus.getRhs())));
    };
    if (!contiguous(store.getIndices()))
      return;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (!contiguous(load.getIndices()) ||
            (load.getMemRef() == store.getMemRef() &&
             !llvm::equal(load.getIndices(), store.getIndices())))
          return;
      } else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
        if (!uniformMath || cmp.getRhs() != iv ||
            !loop.isDefinedOutsideOfLoop(cmp.getLhs()))
          return;
      } else if (uniformMath && isa<arith::MinimumFOp, arith::SelectOp,
                                    arith::DivFOp, math::TanhOp, math::ExpOp>(op)) {
        if (!op.getResult(0).getType().isF32())
          return;
      } else if (!isa<arith::AddIOp, arith::MulIOp, arith::ExtFOp,
                      arith::TruncFOp, arith::MulFOp, arith::AddFOp,
                      arith::SubFOp, memref::StoreOp>(op) &&
                 !(isa<math::ExpOp, math::Exp2Op>(op) &&
                   kir::hasFastMath(&op, arith::FastMathFlags::afn) &&
                   kir::allowsSignedFtz(&op)))
        return;
    }
    OpBuilder b(loop);
    auto loc = loop.getLoc();
    auto step = b.create<arith::ConstantIndexOp>(loc, lanes);
    auto next = b.create<scf::ForOp>(loc, loop.getLowerBound(),
                                     loop.getUpperBound(), step);
    next->setAttr("cpu.carry_vector", b.getUnitAttr());
    b.setInsertionPointToStart(next.getBody());
    IRMapping map;
    map.map(iv, next.getInductionVar());
    auto type = [&](Type t) { return VectorType::get({lanes}, t); };
    auto packet = [&](Value x) -> Value {
      if (auto v = map.lookupOrNull(x))
        return v;
      return b.create<vector::BroadcastOp>(loc, type(x.getType()), x);
    };
    auto coords = [&](ValueRange ix) {
      return llvm::map_to_vector(
          ix, [&](Value v) { return map.lookupOrDefault(v); });
    };
    for (auto &op : loop.getBody()->without_terminator()) {
      if (auto read = dyn_cast<memref::LoadOp>(op)) {
        auto ty = read.getType();
        Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(ty));
        Value v = b.create<vector::TransferReadOp>(
            loc, type(ty), read.getMemRef(), coords(read.getIndices()), pad,
            ArrayRef<bool>{true});
        map.map(read.getResult(), v);
      } else if (&op == store) {
        b.create<vector::TransferWriteOp>(
            loc, packet(store.getValue()), store.getMemRef(),
            coords(store.getIndices()), ArrayRef<bool>{true});
      } else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
        auto indices = type(iv.getType());
        Value base = b.create<vector::BroadcastOp>(loc, indices, next.getInductionVar());
        Value offsets = b.create<vector::StepOp>(loc, indices);
        Value ids = b.create<arith::AddIOp>(loc, base, offsets);
        map.map(cmp.getResult(), b.create<arith::CmpIOp>(
            loc, cmp.getPredicate(), packet(cmp.getLhs()), ids));
      } else if (op.getResult(0).getType().isIndex()) {
        b.clone(op, map);
      } else {
        auto args = llvm::map_to_vector(op.getOperands(), packet);
        OperationState state(loc, op.getName());
        state.addOperands(args);
        state.addTypes(type(op.getResult(0).getType()));
        state.addAttributes(op.getAttrs());
        map.map(op.getResult(0), b.create(state)->getResult(0));
      }
    }
    loop.erase();
  }
  void runOnOperation() override {
    if (lanes > 1)
      getOperation().walk([&](scf::ForOp l) { visit(l); });
  }
};
struct FormCarry : PassWrapper<FormCarry, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormCarry)
  const compiler::TargetProfile *profile;
  explicit FormCarry(const compiler::TargetProfile &p) : profile(&p) {}
  void runOnOperation() override {
    auto *facts = profile->services.get<CallFacts>();
    auto *machine = profile->services.get<RowMachine>();
    if (!facts || !machine)
      return;
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (formRankUpdate(fn, *facts, *machine) ||
          formGroupProduct(fn, *facts, *machine) ||
          formIndexedChain(fn, *facts, *machine) ||
          formIndexedProducts(fn, *facts, *machine) ||
          formIndexedMoments(fn, *facts, *machine) ||
          formPanelChain(fn, *facts, *machine) ||
          formMaskedProduct(fn, *facts, *machine) ||
          formPanelScan(fn, *facts, *machine))
        continue;
      auto p = shared::PanelCarry::analyze(fn, *facts);
      if (!p) {
        if (failed(formPanelSolve(fn, *facts, *machine)))
          return signalPassFailure();
        continue;
      }
      int64_t size = 4 * p->rows;
      for (auto *op : p->body)
        if (op->getNumResults() &&
            op->getName().getStringRef() != "kir.view_load" &&
            op->getName().getStringRef() != "kir.transpose") {
          auto v = op->getResult(0);
          size += p->shapes.lookup(v).rows *
                  (expandedProductInput(v, *machine)
                       ? 4
                       : getElementTypeOrSelf(v).getIntOrFloatBitWidth() / 8);
        }
      int64_t width = std::min<int64_t>(64, p->columns);
      while (width > 1 &&
             (p->columns % width || (machine->ownerStackBytes &&
                                     size * width > machine->ownerStackBytes)))
        --width;
      if (machine->ownerStackBytes && size * width > machine->ownerStackBytes) {
        fn.emitError("ordered state exceeds the per-owner stack budget");
        return signalPassFailure();
      }
      CarryOwner(*p, width, *machine).emit();
    }
  }
};
} // namespace
void addCarryVectors(OpPassManager &pm, int64_t lanes, bool uniformMath) {
  pm.addPass(std::make_unique<VectorizeCarry>(lanes, uniformMath));
}
void addCarryOwners(OpPassManager &pm, const compiler::TargetProfile &profile) {
  pm.addPass(std::make_unique<FormCarry>(profile));
}
} // namespace intentdsl::cpu
