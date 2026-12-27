#include "intentdsl/levels/structured/shared/ir/PanelChain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using shared::PanelChain;
using Shape = PanelChain::Shape;

StringRef kind(Value v) { return v.getDefiningOp()->getName().getStringRef(); }

// Materialize operands and results of contractions. Pointwise expressions
// are evaluated directly into the consumer layout. In particular a transposed
// left operand never requires transposing the original global matrix.
struct ChainOwner {
  PanelChain &p;
  OpBuilder b;
  Location loc;
  int64_t rows = 32, members = 32;
  DenseSet<Value> stored, fixed;
  DenseMap<Value, Value> duplicate;
  DenseMap<Value, Value> slots;
  SmallVector<Value> outer, partial, total;
  Value row, member, head, zero, domain, lane;
  int64_t parts = 1;
  scf::ForOp columns;
  explicit ChainOwner(PanelChain &p)
      : p(p), b(&p.function.front().front()), loc(p.function.getLoc()) {}

  Shape tile(Value v) { return p.shapes.lookup(v).tile(rows, members); }
  bool plan(const RowMachine &machine) {
    for (auto [v, s] : p.shapes) {
      if (kind(v) == "kir.tensor_contract") {
        stored.insert(v);
        auto *op = v.getDefiningOp();
        stored.insert(op->getOperand(0));
        stored.insert(op->getOperand(1));
      } else if ((!v.hasOneUse() ||
                  (kind(v) == "kir.map" &&
                   v.getDefiningOp()->getAttrOfType<StringAttr>("opcode") ==
                       "exp2")) &&
                 s.m && s.n && getElementTypeOrSelf(v).isF32())
        stored.insert(v);
    }
    for (auto &out : p.outputs) {
      stored.insert(out.lhs);
      stored.insert(out.rhs);
    }
    int64_t planes = 1;
    for (auto n : p.outer)
      if (__builtin_mul_overflow(planes, n, &planes))
        return false;
    // If there are too few outer planes, reuse the proven expanded
    // group extent as a cyclic partition of the row axis. This changes
    // ownership only. Every row still visits its complete group in order.
    auto expanded = p.outer.back() * p.group;
    DenseMap<Value, Value> loaded;
    for (auto [v, s] : p.shapes) {
      auto r = p.reads.lookup(v);
      if (r.base && r.groupedStep && planes < machine.workers &&
          expanded >= machine.workers && llvm::isPowerOf2_64(expanded) &&
          !(p.rows % expanded)) {
        domain = r.base;
        parts = expanded;
      }
      if (!stored.contains(v))
        continue;
      if (r.base) {
        auto prev = loaded.lookup(r.base);
        if (prev && p.shapes.lookup(prev) == s &&
            p.reads.lookup(prev).groupedStep == r.groupedStep &&
            p.reads.lookup(prev).divisor == r.divisor) {
          duplicate[v] = prev;
          stored.erase(v);
          continue;
        }
        loaded[r.base] = v;
      } else if (kind(v) == "kir.transpose")
        r = p.reads.lookup(v.getDefiningOp()->getOperand(0));
      if (r.base && !r.groupedStep && s.m != PanelChain::Member &&
          s.n != PanelChain::Member)
        fixed.insert(v);
    }
    auto limit = machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    auto bytes = [&]() {
      int64_t n = 0;
      for (auto v : stored) {
        auto [m, k] = tile(v);
        n += 4 * m * k;
      }
      for (auto &out : p.outputs)
        n += 4 * rows * out.columns * (p.group > 1 ? 2 : 1);
      return n;
    };
    while (rows > 1 && p.rows / parts % rows)
      rows /= 2;
    while (members > 1 && p.members % members)
      members /= 2;
    while (bytes() > int64_t(limit)) {
      if (rows == 1 && members == 1)
        return false;
      if (rows >= members)
        rows /= 2;
      else
        members /= 2;
    }
    return true;
  }

  Value idx(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value mul(Value a, int64_t n) {
    return b.create<arith::MulIOp>(loc, a, idx(n));
  }
  Value alloc(int64_t n) {
    return b.create<memref::AllocaOp>(loc,
                                      MemRefType::get({n}, b.getF32Type()));
  }
  Value load(Value a, Value i) {
    return b.create<memref::LoadOp>(loc, a, ValueRange{i});
  }
  void put(Value a, Value i, Value x) {
    b.create<memref::StoreOp>(loc, x, a, ValueRange{i});
  }
  void loop(int64_t n, llvm::function_ref<void(Value)> body, bool vec = false) {
    auto l = b.create<scf::ForOp>(loc, idx(0), idx(n), idx(1));
    if (vec)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    body(l.getInductionVar());
  }
  Value offset(int64_t axis, Value pos) {
    if (axis == PanelChain::Row) {
      auto i = add(row, pos);
      return lane ? add(lane, mul(i, parts)) : i;
    }
    if (axis == PanelChain::Member)
      return add(member, pos);
    return pos;
  }
  Value widen(Value x) {
    if (x.getType().isF32())
      return x;
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), x);
  }
  Value point(Value v, Value i, Value j, Value dst) {
    if (isa<BlockArgument>(v))
      return v;
    auto s = p.shapes.lookup(v);
    auto *op = v.getDefiningOp();
    auto k = kind(v);
    // Materialize broadcasts and row addresses before the contiguous
    // column strip. Only strip-invariant coordinates may cross its scope.
    OpBuilder::InsertionGuard save(b);
    if (columns && !s.n && (!s.m || columns.isDefinedOutsideOfLoop(i)))
      b.setInsertionPoint(columns);
    auto beforeColumns = [&](auto emit) {
      OpBuilder::InsertionGuard inner(b);
      if (columns && columns.isDefinedOutsideOfLoop(i))
        b.setInsertionPoint(columns);
      return emit();
    };
    if (v != dst && slots.count(v)) {
      Value base = beforeColumns([&] { return mul(i, tile(v).n); });
      return load(slots.lookup(v), add(base, j));
    }
    if (k == "kir.view_load") {
      auto r = p.reads.lookup(v);
      SmallVector<Value> at(outer);
      if (r.groupedStep)
        at.back() = head;
      else if (r.divisor > 1)
        at.back() = b.create<arith::DivUIOp>(loc, at.back(), idx(r.divisor));
      at.push_back(beforeColumns([&] { return offset(s.m, i); }));
      if (s.n)
        at.push_back(offset(s.n, j));
      return widen(b.create<memref::LoadOp>(loc, r.base, at));
    }
    if (k == "kir.constant")
      return b.create<arith::ConstantOp>(loc,
                                         op->getAttrOfType<TypedAttr>("value"));
    if (k == "kir.indices")
      return s.m ? offset(s.m, i) : offset(s.n, j);
    if (k == "kir.transpose")
      return point(op->getOperand(0), j, i, dst);
    auto arg = [&](unsigned t) { return point(op->getOperand(t), i, j, dst); };
    auto a = arg(0);
    if (k == "kir.slice")
      return a;
    auto tag = op->getAttrOfType<StringAttr>("opcode").getValue();
    auto flags = kir::getFastMathFlags(op);
    if (tag == "cast")
      return widen(b.create<arith::TruncFOp>(loc, getElementTypeOrSelf(v), a));
    if (tag == "exp2") {
      auto e = b.create<math::Exp2Op>(loc, a, flags);
      e->setAttr("denormal-fp-math",
                 b.getStringAttr(kir::getDenormalFpMath(op)));
      return e;
    }
    Value c = arg(1);
    if (tag == "le" || tag == "ge")
      return b.create<arith::CmpIOp>(loc,
                                     tag == "le" ? arith::CmpIPredicate::sle
                                                 : arith::CmpIPredicate::sge,
                                     a, c);
    if (tag == "select")
      return b.create<arith::SelectOp>(loc, a, c, arg(2));
    if (tag == "mul")
      return b.create<arith::MulFOp>(loc, a, c, flags);
    if (tag == "sub")
      return b.create<arith::SubFOp>(loc, a, c, flags);
    return b.create<arith::AddFOp>(loc, a, c, flags);
  }
  void prepare(bool invariant) {
    for (auto [v, s] : p.shapes) {
      auto z = slots.lookup(v);
      if (!stored.contains(v) || fixed.contains(v) != invariant)
        continue;
      auto [m, n] = tile(v);
      if (kind(v) == "kir.tensor_contract") {
        auto *op = v.getDefiningOp();
        auto x = op->getOperand(0), y = op->getOperand(1);
        b.create<PanelMatmul>(loc, slots.lookup(x), slots.lookup(y), z, m, n,
                              tile(x).n, false, false, false);
      } else {
        loop(m, [&](Value i) {
          auto base = mul(i, n);
          loop(
              n,
              [&](Value j) {
                columns =
                    cast<scf::ForOp>(b.getInsertionBlock()->getParentOp());
                auto x = point(v, i, j, v);
                columns = {};
                put(z, add(base, j), x);
              },
              true);
        });
      }
    }
  }
  void products() {
    for (auto [out, buf] : llvm::zip(p.outputs, partial))
      loop(rows * out.columns, [&](Value i) { put(buf, i, zero); }, true);
    loop(p.members / members, [&](Value a) {
      member = mul(a, members);
      prepare(false);
      for (auto [out, buf] : llvm::zip(p.outputs, partial))
        b.create<PanelMatmul>(loc, slots.lookup(out.lhs), slots.lookup(out.rhs),
                              buf, rows, out.columns, members, false, false,
                              true);
    });
  }
  void slabs() {
    loop(p.rows / parts / rows, [&](Value a) {
      row = mul(a, rows);
      prepare(true);
      if (p.group > 1) {
        for (auto [out, buf] : llvm::zip(p.outputs, total))
          loop(rows * out.columns, [&](Value i) { put(buf, i, zero); }, true);
        loop(p.group, [&](Value g) {
          head = add(mul(outer.back(), p.group), g);
          products();
          for (auto [out, sum, tmp] : llvm::zip(p.outputs, total, partial))
            loop(
                rows * out.columns,
                [&](Value i) {
                  put(sum, i,
                      b.create<arith::AddFOp>(loc, load(sum, i), load(tmp, i)));
                },
                true);
        });
      } else {
        head = outer.back();
        products();
      }
      for (auto [out, buf] : llvm::zip(p.outputs, total)) {
        loop(rows, [&](Value i) {
          auto r = offset(PanelChain::Row, i), base = mul(i, out.columns);
          loop(
              out.columns,
              [&](Value j) {
                SmallVector<Value> at(outer);
                at.push_back(r);
                at.push_back(j);
                Value x = load(buf, add(base, j));
                if (out.scale)
                  x = b.create<arith::MulFOp>(loc, x, out.scale);
                x = b.create<arith::TruncFOp>(
                    loc, getElementTypeOrSelf(out.destination), x);
                b.create<memref::StoreOp>(loc, x, out.destination, at);
              },
              true);
        });
      }
    });
  }
  void visitPlanes() {
    if (outer.size() == p.outer.size())
      return slabs();
    loop(p.outer[outer.size()], [&](Value i) {
      outer.push_back(i);
      visitPlanes();
      outer.pop_back();
    });
  }
  void emit() {
    auto fn = p.function;
    auto dst =
        cast<BlockArgument>(domain ? domain : p.outputs.front().destination);
    SmallVector<int64_t> axes;
    if (domain)
      axes.push_back(p.outer.size() - 1);
    else
      for (size_t i = 0; i < p.outer.size(); i++)
        axes.push_back(i);
    fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dst.getArgNumber()));
    auto space = b.create<OrderedOwnerSpace>(
        loc, SmallVector<Value>(axes.size(), dst), axes);
    space->setAttr("cpu.resident_columns",
                   b.getI64IntegerAttr(p.outputs.front().columns));
    auto &body = space.getBody().emplaceBlock();
    if (domain)
      lane = body.addArgument(b.getIndexType(), loc);
    else
      for (size_t i = 0; i < axes.size(); i++)
        outer.push_back(body.addArgument(b.getIndexType(), loc));
    b.setInsertionPointToStart(&body);
    zero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    for (auto [v, s] : p.shapes)
      if (stored.contains(v)) {
        auto [m, n] = tile(v);
        slots[v] = alloc(m * n);
      }
    for (auto &out : p.outputs) {
      partial.push_back(alloc(rows * out.columns));
      total.push_back(p.group > 1 ? alloc(rows * out.columns) : partial.back());
    }
    for (auto [v, original] : duplicate)
      slots[v] = slots.lookup(original);
    if (lane)
      visitPlanes();
    else
      slabs();
    b.create<end>(loc);
    auto &entry = fn.front();
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    fn->removeAttr("kir.structured");
  }
};
} // namespace
bool formPanelChain(func::FuncOp fn, const CallFacts &facts,
                    const RowMachine &machine) {
  auto p = PanelChain::analyze(fn, facts);
  if (!p)
    return false;
  ChainOwner plan(*p);
  if (!plan.plan(machine))
    return false;
  plan.emit();
  return true;
}
} // namespace intentdsl::cpu
