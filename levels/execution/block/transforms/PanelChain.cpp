#include "intentdsl/levels/structured/shared/ir/PanelChain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "llvm/Support/MathExtras.h"
namespace intentdsl::block {
using namespace mlir;
using shared::PanelChain;
bool bindPanelViews(func::FuncOp, const CallFacts &);
namespace {
struct TileChain {
  PanelChain &p;
  Tiles t;
  OpBuilder &b;
  Location loc;
  bool array, swapped;
  int64_t rows, members;
  SmallVector<Value> outer;
  Value row, member, head;
  DenseMap<Value, Value> values;
  TileChain(PanelChain &p, bool array, int64_t rows, int64_t members)
      : p(p), t(p.function, "owners", "", "block",
                SmallVector<Value>(p.outer.size() + 1,
                                   p.outputs.front().destination)),
        b(t.b), loc(t.loc), array(array), rows(rows), members(members) {
    t.blockFragments = true;
    // Push a shared transpose through the pairwise maps. This orients
    // the inner products as B @ A^T and leaves both terminal operands in
    // their consumer layout. All original broadcasts and casts stay on
    // the same side of the products.
    swapped = llvm::all_of(p.outputs, [](auto &o) {
      return o.lhs.getDefiningOp()->getName().getStringRef() ==
                 "kir.transpose" &&
             o.rhs.getDefiningOp()->getName().getStringRef() == "kir.view_load";
    });
    for (auto [v, s] : p.shapes) {
      auto *op = v.getDefiningOp();
      auto kind = op->getName().getStringRef();
      if (kind == "kir.tensor_contract")
        swapped &=
            s.m == PanelChain::Member && s.n == PanelChain::Row &&
            op->getOperand(1).getDefiningOp()->getName().getStringRef() ==
                "kir.transpose";
      if (kind == "kir.transpose" && s.n == PanelChain::Row)
        swapped &=
            s.m > 0 && llvm::all_of(v.getUsers(), [](Operation *use) {
              return use->getName().getStringRef() == "kir.tensor_contract";
            });
      if (kind == "kir.view_load" && s.m == PanelChain::Member &&
          s.n == PanelChain::Row)
        swapped = false;
    }
  }
  PanelChain::Shape logical(Value v) const {
    auto s = p.shapes.lookup(v);
    if (swapped && (!s.m || s.m == PanelChain::Member) &&
        (!s.n || s.n == PanelChain::Row))
      return {s.n, s.m};
    return s;
  }
  Type type(PanelChain::Shape s, Type elem) {
    auto [a, c] = s.tile(rows, members);
    if (a && c)
      return t.shaped({a, c}, elem);
    if (a || c)
      return t.shaped({a + c}, elem);
    return elem;
  }
  Value mul(Value i, int64_t n) {
    return b.create<arith::MulIOp>(loc, i, t.integer(n));
  }
  Value index(int64_t axis) {
    return axis == PanelChain::Row      ? row
           : axis == PanelChain::Member ? member
                                        : t.integer(0);
  }
  Value transfer(PanelChain::Read r, PanelChain::Shape s, Value stored = {}) {
    auto [m, n] = s.tile(rows, members);
    SmallVector<Value> at(outer);
    if (r.groupedStep)
      at.back() = head;
    else if (r.divisor > 1)
      at.back() =
          b.create<arith::DivSIOp>(loc, at.back(), t.integer(r.divisor));
    if (array) {
      SmallVector<int64_t> dims(at.size(), 1), local{m};
      dims.push_back(m);
      at.push_back(index(s.m));
      if (n) {
        dims.push_back(n);
        local.push_back(n);
        at.push_back(index(s.n));
      }
      SmallVector<Value> args{r.base};
      if (stored)
        args.push_back(t.reshapeTile(stored, dims));
      llvm::append_range(args, at);
      if (stored) {
        t.op("rect_write", args);
        return {};
      }
      auto *op =
          t.op("rect_read", args, t.shaped(dims, getElementTypeOrSelf(r.base)),
               {b.getNamedAttr("allow_tma", b.getBoolAttr(false))});
      return t.reshapeTile(op->getResult(0), local);
    }
    SmallVector<int64_t> axes(at.size(), -1);
    at.push_back(t.stepped(mul(index(s.m), m), m));
    axes.push_back(0);
    if (n) {
      at.push_back(t.stepped(mul(index(s.n), n), n));
      axes.push_back(1);
    }
    auto addr = t.address(r.base, at, axes);
    if (!stored)
      return t.read(r.base, addr);
    t.write(r.base, addr, stored);
    return {};
  }
  Value get(Value x) { return isa<BlockArgument>(x) ? x : values.lookup(x); }
  Value compute(Value v, PanelChain::Shape s) {
    auto *op = v.getDefiningOp();
    auto name = op->getName().getStringRef();
    if (name == "kir.view_load")
      return transfer(p.reads.lookup(v), s);
    s = logical(v);
    auto ty = type(s, getElementTypeOrSelf(v));
    if (name == "kir.constant")
      return b.create<arith::ConstantOp>(loc,
                                         op->getAttrOfType<TypedAttr>("value"));
    if (name == "kir.indices") {
      auto axis = s.m ? s.m : s.n;
      auto [m, n] = s.tile(rows, members);
      return t.stepped(mul(index(axis), m + n), m + n);
    }
    Value x = get(op->getOperand(0));
    if (name == "kir.slice")
      return x;
    if (name == "kir.transpose" && swapped &&
        (s.n == PanelChain::Row ||
         (s.m == PanelChain::Row && s.n == PanelChain::Member)))
      return x;
    if (name == "kir.transpose")
      return t.op("transpose", x, ty)->getResult(0);
    if (name == "kir.tensor_contract" && swapped)
      return t.dot(get(op->getOperand(1)), x, true);
    if (name == "kir.tensor_contract")
      return t.dot(x, get(op->getOperand(1)), false);
    auto code = op->getAttrOfType<StringAttr>("opcode").getValue();
    auto flags = kir::getFastMathFlags(op);
    if (code == "cast")
      return b.create<arith::TruncFOp>(loc, ty, x);
    if (code == "exp2") {
      auto exp = b.create<math::Exp2Op>(loc, x, flags);
      exp->setAttr("denormal-fp-math",
                   b.getStringAttr(kir::getDenormalFpMath(op)));
      return exp;
    }
    auto broadcast = [&](Value v) {
      auto input = logical(v);
      auto a = get(v);
      return t.like(a, type(s, getElementTypeOrSelf(a)),
                    input.m   ? 0
                    : input.n ? 1
                              : -1);
    };
    x = broadcast(op->getOperand(0));
    Value y = broadcast(op->getOperand(1));
    if (code == "le" || code == "ge")
      return b.create<arith::CmpIOp>(loc,
                                     code == "le" ? arith::CmpIPredicate::sle
                                                  : arith::CmpIPredicate::sge,
                                     x, y);
    if (code == "select")
      return b.create<arith::SelectOp>(loc, x, y, broadcast(op->getOperand(2)));
    if (code == "mul")
      return b.create<arith::MulFOp>(loc, x, y, flags);
    if (code == "sub")
      return b.create<arith::SubFOp>(loc, x, y, flags);
    return b.create<arith::AddFOp>(loc, x, y, flags);
  }
  SmallVector<Value>
  sweep(int64_t n, ValueRange seed,
        llvm::function_ref<SmallVector<Value>(Value, ValueRange)> body) {
    auto c = [&](int64_t x) -> Value {
      return b.create<arith::ConstantIntOp>(loc, x, 32);
    };
    auto l = b.create<scf::ForOp>(loc, c(0), c(n), c(1), seed);
    l->setAttr("block.runtime_range", b.getUnitAttr());
    b.setInsertionPointToStart(l.getBody());
    Value i =
        b.create<arith::ExtUIOp>(loc, b.getI64Type(), l.getInductionVar());
    auto next = body(i, l.getRegionIterArgs());
    b.create<scf::YieldOp>(loc, next);
    b.setInsertionPointAfter(l);
    return SmallVector<Value>(l.getResults());
  }
  void run(int64_t count) {
    auto base = cast<BlockArgument>(p.outputs.front().destination);
    auto *prog = t.program;
    SmallVector<int64_t> axes;
    for (size_t i = 0; i <= p.outer.size(); ++i)
      axes.push_back(i);
    prog->setAttr("axes", b.getDenseI64ArrayAttr(axes));
    prog->setAttr("block.owner_tile", b.getI64IntegerAttr(rows));
    prog->setAttr("block.owners", b.getI64IntegerAttr(count));
    prog->setAttr("block.panel_chain", b.getI64IntegerAttr(members));
    p.function->setAttr("kir.domain_arg",
                        b.getI64IntegerAttr(base.getArgNumber()));
    Value pid = t.pid(0);
    auto pop = [&](int64_t n) -> Value {
      auto c = t.integer(n);
      auto x = b.create<arith::RemSIOp>(loc, pid, c);
      pid = b.create<arith::DivSIOp>(loc, pid, c);
      return x;
    };
    row = pop(p.rows / rows);
    outer.resize(p.outer.size());
    for (size_t i = p.outer.size(); i-- > 0;)
      outer[i] = i ? pop(p.outer[i]) : pid;
    SmallVector<Value> seed;
    for (auto &item : p.outputs)
      seed.push_back(
          t.like(t.scalar(0), t.shaped({rows, item.columns}, b.getF32Type())));
    // Input rectangles independent of both reduction levels are read once.
    for (auto [v, s] : p.shapes) {
      auto r = p.reads.lookup(v);
      if (r.base && s.m != PanelChain::Member && !r.groupedStep)
        values[v] = transfer(r, s);
    }
    auto products = [&]() {
      return sweep(p.members / members, seed, [&](Value i, ValueRange state) {
        member = i;
        DenseMap<Value, Value> reads;
        for (auto [v, s] : p.shapes) {
          if (values.count(v))
            continue;
          if (auto r = p.reads.find(v); r != p.reads.end()) {
            auto earlier = reads.lookup(r->second.base);
            if (earlier && p.shapes.lookup(earlier) == s &&
                p.reads.lookup(earlier).divisor == r->second.divisor &&
                p.reads.lookup(earlier).groupedStep == r->second.groupedStep) {
              values[v] = get(earlier);
              continue;
            }
            reads[r->second.base] = v;
          }
          values[v] = compute(v, s);
        }
        SmallVector<Value> next;
        for (auto [result, acc] : llvm::zip(p.outputs, state))
          next.push_back(t.dot(get(result.lhs), get(result.rhs), false, acc));
        return next;
      });
    };
    SmallVector<Value> results;
    if (p.group == 1) {
      head = outer.back();
      results = products();
    } else
      results = sweep(p.group, seed, [&](Value g, ValueRange state) {
        head = b.create<arith::AddIOp>(loc, mul(outer.back(), p.group), g);
        auto local = products();
        for (auto [x, old] : llvm::zip(local, state))
          x = b.create<arith::AddFOp>(loc, old, x);
        return local;
      });
    for (auto [z, out] : llvm::zip(results, p.outputs)) {
      Value x = z;
      if (out.scale)
        x = b.create<arith::MulFOp>(loc, x, t.like(out.scale, x.getType()));
      PanelChain::Shape sh{PanelChain::Row, out.columns};
      auto narrow = b.create<arith::TruncFOp>(
          loc, type(sh, getElementTypeOrSelf(out.destination)), x);
      transfer({out.destination, 1, false}, sh, narrow);
    }
    t.op("end");
    auto &body = p.function.front();
    while (body.back().getPrevNode() != &body.front())
      body.back().getPrevNode()->erase();
    p.function->removeAttr("kir.structured");
  }
};
} // namespace
bool formChainTiles(func::FuncOp fn, const compiler::TargetProfile &profile,
                    const CallFacts &facts) {
  auto p = PanelChain::analyze(fn, facts);
  if (!p)
    return false;
  int64_t count = p->rows;
  for (auto n : p->outer)
    if (__builtin_mul_overflow(count, n, &count) || count > INT32_MAX)
      return false;
  int64_t rows = 64, members = 64;
  auto *machine = profile.services.get<OwnerMachine>();
  if (machine && machine->residentRegisters > 0) {
    // Count the separate group accumulator, the current output panels,
    // live FP32 inner maps and the packed 16-bit source rectangles.
    int64_t outputs = 0, depth = 0, inner = 0;
    for (auto &o : p->outputs)
      outputs += o.columns;
    for (auto [v, s] : p->shapes)
      if (v.getDefiningOp()->getName().getStringRef() ==
          "kir.tensor_contract") {
        depth += p->shapes.lookup(v.getDefiningOp()->getOperand(0)).n;
        ++inner;
      }
    auto registers = [&]() {
      return rows * outputs * (p->group > 1 ? 2 : 1) + rows * members * inner +
             (rows + members) * depth / 2;
    };
    while (rows > 16 && registers() > machine->residentRegisters)
      rows /= 2;
    while (members > 16 && registers() > machine->residentRegisters)
      members /= 2;
  }
  while (rows >= 16 && p->rows % rows)
    rows /= 2;
  while (members >= 16 && p->members % members)
    members /= 2;
  if (rows < 16 || members < 16)
    return false;
  for (auto [v, s] : p->shapes) {
    if (v.getDefiningOp()->getName().getStringRef() == "kir.tensor_contract" &&
        kir::requiresSourceDot(
            v.getDefiningOp(),
            getElementTypeOrSelf(v.getDefiningOp()->getOperand(0))))
      return false;
    for (auto n : {s.m, s.n})
      if (n > 0 && (!llvm::isPowerOf2_64(n) || n < 16 || n > 128))
        return false;
  }
  for (auto &o : p->outputs)
    if (kir::requiresSourceDot(o.dot, getElementTypeOrSelf(o.lhs)))
      return false;
  if (!bindPanelViews(fn, facts))
    return false;
  TileChain(*p, profile.features.count("rectangular-tiles"), rows, members)
      .run(count);
  return true;
}
} // namespace intentdsl::block
