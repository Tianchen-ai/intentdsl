#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "PanelProduct.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace intentdsl::cpu {
using namespace mlir;
using shared::PanelSolve;
namespace {
struct SolveOwner {
  PanelSolve &p;
  const RowMachine &machine;
  OpBuilder b;
  Location loc;
  Block *body;
  Value zero, one, start, scratch;
  Value mapBase;
  int64_t mapWidth = 0;
  int64_t bytes = 0;
  DenseMap<Value, Value> panels, scalars;
  DenseMap<Value, Value> transposed;
  DenseSet<Value> fused;
  SolveOwner(PanelSolve &p, const RowMachine &machine)
      : p(p), machine(machine), b(&p.function.front().front()),
        loc(p.function.getLoc()) {}
  Value idx(int64_t i) { return b.create<arith::ConstantIndexOp>(loc, i); }
  Value fp32(float x) {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x));
  }
  Value add(Value i, Value j) { return b.create<arith::AddIOp>(loc, i, j); }
  Value mul(Value i, int64_t n) {
    return b.create<arith::MulIOp>(loc, i, idx(n));
  }
  Value alloc(Type type, int64_t elements) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(body);
    bytes += elements * type.getIntOrFloatBitWidth() / 8;
    return b.create<memref::AllocaOp>(loc, MemRefType::get({elements}, type));
  }
  // Every panel is materialized in a sequence of top-level loops. Reuse a
  // slot only after the last enclosing loop using its old value finishes.
  // In particular an initializer and all reads in a solve share one lifetime.
  void reuseStorage() {
    struct Interval {
      memref::AllocaOp buffer;
      int64_t first, last;
    };
    DenseMap<Operation *, int64_t> position;
    for (auto [i, op] : llvm::enumerate(*body))
      position[&op] = i;
    SmallVector<Interval> intervals, slots;
    for (auto buffer : body->getOps<memref::AllocaOp>()) {
      int64_t first = INT64_MAX, last = 0;
      for (auto *op : buffer->getUsers()) {
        auto at = position.lookup(body->findAncestorOpInBlock(*op));
        first = std::min(first, at);
        last = std::max(last, at);
      }
      intervals.push_back({buffer, first, last});
    }
    llvm::stable_sort(intervals, [](const Interval &x, const Interval &y) {
      return x.first < y.first;
    });
    for (auto current : intervals) {
      auto type = current.buffer.getType();
      auto prev = llvm::find_if(slots, [&](Interval &x) {
        return x.last < current.first && x.buffer.getType() == type;
      });
      if (prev == slots.end()) {
        slots.push_back(current);
        continue;
      }
      current.buffer.replaceAllUsesWith(prev->buffer.getResult());
      current.buffer.erase();
      prev->last = current.last;
      bytes -= type.getNumElements() * type.getElementTypeBitWidth() / 8;
    }
  }
  template <typename F> void loop(Value hi, F emit, bool vector = false) {
    auto l = b.create<scf::ForOp>(loc, zero, hi, one);
    if (vector)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    emit(l.getInductionVar());
  }
  Value offset(Value i, Value j, int64_t width) {
    return add(mul(i, width), j);
  }
  Value load(Value data, Value at) {
    return b.create<memref::LoadOp>(loc, data, ValueRange{at});
  }
  void store(Value data, Value at, Value x) {
    b.create<memref::StoreOp>(loc, x, data, ValueRange{at});
  }
  Value read(Value v, Value i, Value j) {
    if (isa<BlockArgument>(v))
      return v;
    if (auto scalar = scalars.lookup(v))
      return scalar;
    auto s = p.shapes.lookup(v);
    if (getElementTypeOrSelf(v).isIndex())
      return s.rows ? i : j;
    auto *op = v.getDefiningOp();
    if (fused.contains(v))
      return point(*op, i, j);
    if (getElementTypeOrSelf(v).isInteger(1)) {
      Value a = read(op->getOperand(0), i, j),
            y = read(op->getOperand(1), i, j);
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, a, y);
    }
    // Keep one scalar per row and let the column packet broadcast it.
    if (mapBase && s.rows && !s.columns) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(b.getInsertionBlock()->getParentOp());
      return load(panels.lookup(v), i);
    }
    auto at = s.rows && s.columns
                  ? (mapBase && s.columns == mapWidth ? add(mapBase, j)
                                                      : offset(i, j, s.columns))
              : s.rows ? i
                       : j;
    return load(panels.lookup(v), at);
  }
  Value widen(Value x) {
    if (x.getType().isF32())
      return x;
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), x);
  }
  Value point(Operation &op, Value i, Value j) {
    auto a = read(op.getOperand(0), i, j);
    auto tag = op.getAttrOfType<StringAttr>("opcode").getValue();
    auto flags = kir::getFastMathFlags(&op);
    if (tag == "cast") {
      auto ty = getElementTypeOrSelf(op.getResult(0));
      if (ty == a.getType())
        return a;
      return ty.isF32() ? widen(a)
                        : Value(b.create<arith::TruncFOp>(loc, ty, a));
    }
    if (tag == "exp")
      return b.create<math::ExpOp>(loc, a, flags);
    auto c = read(op.getOperand(1), i, j);
    if (tag == "select")
      return b.create<arith::SelectOp>(loc, a, c, read(op.getOperand(2), i, j));
    if (tag == "minimum")
      return b.create<arith::MinimumFOp>(loc, a, c, flags);
    if (tag == "add")
      return b.create<arith::AddFOp>(loc, a, c, flags);
    if (tag == "sub")
      return b.create<arith::SubFOp>(loc, a, c, flags);
    return b.create<arith::MulFOp>(loc, a, c, flags);
  }
  template <typename Left, typename Right, typename Store>
  void product(int64_t rows, int64_t width, int64_t depth, Left lhs, Right rhs,
               Store put) {
    if (p.reassociate &&
        panelProduct(b, loc, machine.vectorBits / 32, machine.ownerRegisters,
                     rows, width, depth, lhs, rhs, put))
      return;
    loop(idx(rows), [&](Value i) {
      loop(idx(width), [&](Value j) {
        auto dot = b.create<scf::ForOp>(
            loc, zero, idx(depth), one, ValueRange{fp32(0)},
            [&](OpBuilder &at, Location, Value k, ValueRange acc) {
              OpBuilder::InsertionGuard guard(b);
              b.restoreInsertionPoint(at.saveInsertionPoint());
              auto term = b.create<arith::MulFOp>(loc, lhs(i, k), rhs(k, j));
              Value sum = b.create<arith::AddFOp>(loc, acc.front(), term);
              b.create<scf::YieldOp>(loc, sum);
            });
        put(i, j, dot.getResult(0));
      });
    });
  }
  // Invert each diagonal panel on its own. For adjacent inverted
  // diagonals X,Y, the bottom-left tile is -Y * (C * X).
  void inverse(Value src, Value dst, int64_t pitch, int64_t base, int64_t n) {
    auto at = [&](Value i, Value j, int64_t row = 0, int64_t col = 0) {
      return add(add(idx((base + row) * pitch + base + col), mul(i, pitch)), j);
    };
    if (p.reassociate && n > 16 && n % 2 == 0) {
      int64_t h = n / 2;
      inverse(src, dst, pitch, base, h);
      inverse(src, dst, pitch, base + h, h);
      product(
          h, h, h, [&](Value i, Value k) { return load(src, at(i, k, h)); },
          [&](Value k, Value j) { return load(dst, at(k, j)); },
          [&](Value i, Value j, Value x) {
            store(scratch, offset(i, j, h), x);
          });
      product(
          h, h, h, [&](Value i, Value k) { return load(dst, at(i, k, h, h)); },
          [&](Value k, Value j) { return load(scratch, offset(k, j, h)); },
          [&](Value i, Value j, Value x) { store(dst, at(i, j, h), x); });
      auto z = fp32(0);
      loop(idx(h), [&](Value i) {
        auto row = at(i, zero, h);
        loop(
            idx(h),
            [&](Value j) {
              auto ix = add(row, j);
              store(dst, ix, b.create<arith::SubFOp>(loc, z, load(dst, ix)));
            },
            true);
      });
      return;
    }
    Value z = fp32(0), unit = fp32(1);
    loop(idx(n), [&](Value i) {
      auto row = at(i, zero);
      // In strict mode retain zero-times-row terms and the source
      // reduction order, including their behaviour for non-finite data.
      if (!p.reassociate) {
        loop(idx(n), [&](Value j) { store(scratch, j, z); }, true);
      } else {
        loop(idx(n), [&](Value j) { store(dst, add(row, j), z); }, true);
      }
      loop(p.reassociate ? i : idx(n), [&](Value k) {
        Value a = load(src, add(row, k));
        if (!p.reassociate) {
          auto before =
              b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, k, i);
          a = b.create<arith::SelectOp>(loc, before, a, z);
        }
        auto prior = at(k, zero);
        loop(
            idx(n),
            [&](Value j) {
              auto product =
                  b.create<arith::MulFOp>(loc, a, load(dst, add(prior, j)));
              auto buf = p.reassociate ? dst : scratch;
              auto pos = p.reassociate ? add(row, j) : j;
              auto update =
                  b.create<arith::AddFOp>(loc, load(buf, pos), product);
              store(buf, pos, update);
            },
            true);
      });
      loop(idx(n), [&](Value j) {
        Value eye = b.create<arith::SelectOp>(
            loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, i, j),
            unit, z);
        Value sum = p.reassociate ? load(dst, add(row, j)) : load(scratch, j);
        store(dst, add(row, j), b.create<arith::SubFOp>(loc, eye, sum));
      });
    });
  }
  void gather(Operation &op, Value dst) {
    auto win = p.windows.lookup(&op);
    auto first = mul(body->getArgument(0), win.rows);
    Value base = op.getOperand(0);
    loop(idx(win.rows), [&](Value i) {
      auto pos = add(first, i);
      auto copy = [&](bool live) {
        SmallVector<Value> ix(body->getArguments().drop_front());
        ix.insert(ix.begin() + win.axis, pos);
        auto row = mul(i, win.columns);
        auto move = [&](Value j) {
          SmallVector<Value> coords(ix);
          if (win.columns)
            coords.push_back(j);
          Value x;
          if (live)
            x = b.create<memref::LoadOp>(loc, base, coords);
          else
            x = b.create<arith::ConstantOp>(
                loc, b.getZeroAttr(getElementTypeOrSelf(base)));
          store(dst, win.columns ? add(row, j) : i, x);
        };
        if (win.columns)
          loop(idx(win.columns), move, true);
        else
          move(zero);
      };
      if (win.length % win.rows) {
        Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                              pos, idx(win.length));
        auto branch = b.create<scf::IfOp>(loc, valid, true);
        b.setInsertionPointToStart(branch.thenBlock());
        copy(true);
        b.setInsertionPointToStart(branch.elseBlock());
        copy(false);
      } else
        copy(true);
    });
  }
  template <typename F> void pointwise(PanelSolve::Shape s, F fn) {
    if (s.rows && s.columns)
      loop(idx(s.rows), [&](Value i) {
        mapBase = mul(i, s.columns);
        mapWidth = s.columns;
        loop(idx(s.columns), [&](Value j) { fn(i, j, add(mapBase, j)); }, true);
        mapBase = {};
      });
    else if (s.rows || s.columns)
      loop(idx(s.elements()), [&](Value i) { fn(i, i, i); }, true);
    else
      fn(zero, zero, zero);
  }
  SmallVector<Value> address(Operation &op, Value i, Value j, PanelSolve::Shape s) {
    SmallVector<Value> ix;
    auto view = p.views.find(&op);
    if (view == p.views.end()) {
      ix.append(body->args_begin(), body->args_end());
      if (s.rows)
        ix.append({i, j});
      return ix;
    }
    for (auto c : view->second) {
      if (c.lane >= 0 && c.owner < 0) {
        ix.push_back(c.lane ? j : i);
        continue;
      }
      // Keep group selection and the slab origin out of the SIMD loop.
      OpBuilder::InsertionGuard guard(b);
      if (mapBase && c.lane != 1)
        b.setInsertionPoint(b.getInsertionBlock()->getParentOp());
      if (c.owner < 0) {
        ix.push_back(idx(c.offset));
        continue;
      }
      Value offset = body->getArgument(c.owner);
      if (c.divisor > 1)
        offset = b.create<arith::DivUIOp>(loc, offset, idx(c.divisor));
      if (c.lane >= 0)
        offset = add(mul(offset, c.width), c.lane ? j : i);
      ix.push_back(offset);
    }
    return ix;
  }
  // Keep the author's narrow boundary before widening for a private FP32
  // product. In particular, never absorb a cast into the preceding multiply.
  Value packed(Value v) {
    if (auto panel = panels.lookup(v))
      if (getElementTypeOrSelf(v).isF32())
        return panel;
    auto s = p.shapes.lookup(v);
    Value buffer = alloc(b.getF32Type(), s.elements());
    pointwise(s, [&](Value i, Value j, Value at) {
      store(buffer, at, widen(read(v, i, j)));
    });
    return buffer;
  }
  void emit(Operation &op) {
    auto k = op.getName().getStringRef();
    if (k == "kir.view_store") {
      Value x = op.getOperand(1);
      auto s = p.shapes.lookup(x);
      pointwise(s, [&](Value i, Value j, Value) {
        auto ix = address(op, i, j, s);
        b.create<memref::StoreOp>(loc, read(x, i, j), op.getOperand(0), ix);
      });
      return;
    }
    auto v = op.getResult(0);
    auto ty = getElementTypeOrSelf(v);
    if (ty.isIntOrIndex())
      return;
    auto s = p.shapes.lookup(v);
    if (k == "kir.constant") {
      scalars[v] = b.create<arith::ConstantOp>(
          loc, op.getAttrOfType<TypedAttr>("value"));
      return;
    }
    if (k == "kir.slice") {
      auto x = op.getOperand(0);
      if (s.rows || s.columns)
        panels[v] = panels.lookup(x);
      else
        scalars[v] = load(panels.lookup(x), idx(p.shapes.lookup(x).rows - 1));
      return;
    }
    // A single-use map can execute in its consumer's column loop.
    // Keep every explicit cast, including an immediately widened value.
    if (k == "kir.map" && s.rows && s.columns && v.hasOneUse()) {
      auto *user = *v.getUsers().begin();
      auto kind = user->getName().getStringRef();
      if (user->getBlock() == op.getBlock() &&
          (kind == "kir.view_store" ||
           (!p.views.empty() && kind == "kir.tensor_contract") ||
           (kind == "kir.map" &&
            (!p.views.empty() || user->getAttrOfType<StringAttr>("opcode") != "select") &&
            p.shapes.lookup(user->getResult(0)) == s))) {
        fused.insert(v);
        return;
      }
    }
    if (k == "kir.transpose")
      if (auto previous = transposed.lookup(op.getOperand(0))) {
        panels[v] = previous;
        return;
      }
    Value dst;
    if (s.rows || s.columns)
      panels[v] = dst = alloc(ty, s.elements());
    if (k == "kir.gather")
      return gather(op, dst);
    if (auto lower = p.lower.lookup(&op)) {
      Value unit = fp32(1), z = fp32(0);
      loop(idx(s.elements()), [&](Value i) { store(dst, i, z); }, true);
      if (!p.reassociate)
        loop(idx(s.rows),
             [&](Value i) { store(dst, offset(i, i, s.columns), unit); });
      inverse(panels.lookup(lower), dst, s.rows, 0, s.rows);
      return;
    }
    auto x = op.getOperand(0);
    if (k == "kir.scan") {
      b.create<scf::ForOp>(
          loc, zero, idx(s.rows), one, ValueRange{fp32(0)},
          [&](OpBuilder &at, Location, Value i, ValueRange acc) {
            OpBuilder::InsertionGuard guard(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            Value next =
                b.create<arith::AddFOp>(loc, acc.front(), read(x, i, zero));
            store(dst, i, next);
            b.create<scf::YieldOp>(loc, next);
          });
      return;
    }
    if (k == "kir.tensor_contract") {
      auto rhs = op.getOperand(1);
      if (!p.views.empty()) {
        auto left = packed(x);
        auto right = packed(rhs);
        auto mm = b.create<PanelMatmul>(loc, left, right, dst, s.rows, s.columns,
                                         p.shapes.lookup(x).columns,
                                         false, false, false);
        if (!p.reassociate)
          mm->setAttr("cpu.separate_product", b.getUnitAttr());
        return;
      }
      product(
          s.rows, s.columns, p.shapes.lookup(x).columns,
          [&](Value i, Value k) { return widen(read(x, i, k)); },
          [&](Value k, Value j) { return widen(read(rhs, k, j)); },
          [&](Value i, Value j, Value y) {
            store(dst, offset(i, j, s.columns), y);
          });
      return;
    }
    if (k == "kir.transpose") {
      transposed[x] = dst;
      auto rows = b.create<scf::ForOp>(loc, zero, idx(s.columns), one);
      if (machine.vectorPrivateTransfers)
        rows->setAttr("cpu.transpose_columns", b.getUnitAttr());
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(rows.getBody());
      auto i = rows.getInductionVar();
      loop(idx(s.rows), [&](Value j) {
        store(dst, offset(j, i, s.columns), read(x, i, j));
      });
      return;
    }
    pointwise(s, [&](Value i, Value j, Value ix) {
      Value result;
      if (k == "kir.view_load") {
        auto at = address(op, i, j, s);
        result = b.create<memref::LoadOp>(loc, x, at);
      } else
        result = point(op, i, j);
      if (dst)
        store(dst, ix, result);
      else
        scalars[v] = result;
    });
  }
  LogicalResult run() {
    auto fn = p.function;
    bool slabs = !p.views.empty();
    if (!slabs)
      for (size_t i = 0; i < p.outer.size(); ++i) {
        p.domainViews.push_back(p.destination);
        p.domainAxes.push_back(i);
      }
    auto space = b.create<OrderedOwnerSpace>(loc, p.domainViews, p.domainAxes);
    int64_t size = 0;
    for (auto [loop, x] : p.lower)
      size = std::max(size, p.shapes.lookup(x).rows);
    if (slabs) {
      for (auto *op : p.body)
        if (op->getName().getStringRef() == "kir.tensor_contract")
          size = std::max(size, p.shapes.lookup(op->getResult(0)).columns);
      space->setAttr("cpu.disjoint_slabs", b.getUnitAttr());
    }
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(size));
    if (!slabs && p.reassociate)
      space->setAttr("cpu.block_inverse", b.getI64IntegerAttr(16));
    body = &space.getBody().emplaceBlock();
    for (size_t i = 0; i < p.domainAxes.size(); ++i)
      body->addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(body);
    zero = idx(0);
    one = idx(1);
    if (!slabs)
      scratch = alloc(b.getF32Type(), p.reassociate
                                          ? std::max<int64_t>(1, size * size / 4)
                                          : size);
    for (auto *op : p.body)
      emit(*op);
    reuseStorage();
    if ((machine.ownerStackBytes && bytes > machine.ownerStackBytes) ||
        (slabs && machine.privatePanelBytes && bytes > machine.privatePanelBytes)) {
      if (slabs) {
        space.erase();
        return success();
      }
      return fn.emitError("private solve exceeds the per-owner stack budget");
    }
    if (slabs)
      space->setAttr("cpu.private_bytes", b.getI64IntegerAttr(bytes));
    fn->setAttr(
        "kir.domain_arg",
        b.getI64IntegerAttr(cast<BlockArgument>(p.destination).getArgNumber()));
    b.create<end>(loc);
    auto &entry = fn.front();
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    fn->removeAttr("kir.structured");
    return success();
  }
};
} // namespace
LogicalResult formPanelSolve(func::FuncOp fn, const CallFacts &facts,
                             const RowMachine &machine) {
  auto p = PanelSolve::analyze(fn, facts);
  if (!p && !machine.panelProduct.empty() && !machine.orderedPanelProduct.empty())
    p = PanelSolve::analyzeProducts(fn, facts);
  if (!p)
    return success();
  return SolveOwner(*p, machine).run();
}
} // namespace intentdsl::cpu
