#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "PanelWindow.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "llvm/Support/MathExtras.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
using namespace mlir;
using shared::PanelSolve;
bool bindPanelViews(func::FuncOp, const CallFacts &);
namespace {
struct SolveTiles {
  PanelSolve &p;
  Tiles t;
  OpBuilder &b;
  Location loc;
  bool array;
  bool storage;
  Value column;
  int64_t width = 0;
  int64_t simtSolveColumns = 0;
  SmallVector<Value> outer;
  DenseMap<Value, Value> values;
  SolveTiles(PanelSolve &p, bool array, bool storage)
      : p(p), t(p.function, "owners", "", "block",
                SmallVector<Value>(p.outer.size(), p.destination)),
        b(t.b), loc(t.loc), array(array), storage(storage) {
    t.blockFragments = true;
  }
  Type type(PanelSolve::Shape s, Type elem) {
    if (s.rows && s.columns)
      return t.shaped({s.rows, s.columns}, elem);
    if (s.rows || s.columns)
      return t.shaped({s.rows + s.columns}, elem);
    return elem;
  }
  Value transpose(Value x) {
    auto a = cast<RankedTensorType>(x.getType());
    auto ty = t.shaped({a.getDimSize(1), a.getDimSize(0)}, a.getElementType());
    return t.op("transpose", x, ty)->getResult(0);
  }
  Value half(Value x, bool second) {
    auto a = cast<RankedTensorType>(x.getType());
    auto n = a.getNumElements() / 2;
    auto v = t.reshapeTile(x, {2 * n});
    auto y = t.op("tile_half", v, t.shaped({n}, a.getElementType()),
                  {b.getNamedAttr("side", b.getI64IntegerAttr(second)),
                   b.getNamedAttr("width", b.getI64IntegerAttr(n))})
                 ->getResult(0);
    return t.reshapeTile(y, {a.getDimSize(0) / 2, a.getDimSize(1)});
  }
  Value join(Value x, Value y) {
    auto a = cast<RankedTensorType>(x.getType());
    auto n = a.getNumElements();
    auto v = t.op("tile_cat", {t.reshapeTile(x, {n}), t.reshapeTile(y, {n})},
                  t.shaped({2 * n}, a.getElementType()))
                 ->getResult(0);
    return t.reshapeTile(v, {2 * a.getDimSize(0), a.getDimSize(1)});
  }
  Value inverse(Value a, int64_t n) {
    auto ty = a.getType();
    if (storage)
      return b.create<iblock::UnitLowerInverse>(loc, ty, a,
                                                b.getI64IntegerAttr(32));
    if (n == 16) {
      auto zero = t.like(t.scalar(0), ty);
      // P is the negated strict lower part, so P^16 = 0. The finite
      // product (I+P)(I+P^2)(I+P^4)(I+P^8) has no convergence condition.
      Value ids = t.lanes(n);
      auto ix = t.shaped({n, n}, b.getI64Type());
      Value i = t.like(ids, ix, 0), j = t.like(ids, ix, 1);
      auto lt = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, j, i);
      auto eq = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, j, i);
      Value minus = b.create<arith::SubFOp>(loc, zero, a);
      Value power = b.create<arith::SelectOp>(loc, lt, minus, zero);
      Value inv =
          b.create<arith::SelectOp>(loc, eq, t.like(t.scalar(1), ty), power);
      for (int64_t degree = 2; degree < n; degree *= 2) {
        power = t.dot(power, power, false);
        inv = t.dot(power, inv, false, inv);
      }
      return inv;
    }
    // The off-diagonal inverse of [[A,0],[C,D]] is -Y*C*X,
    // where X=A^-1 and Y=D^-1.
    // The unreferenced upper block need never be materialized.
    auto top = transpose(half(a, false)), bottom = transpose(half(a, true));
    auto x = inverse(transpose(half(top, false)), n / 2);
    auto y = inverse(transpose(half(bottom, true)), n / 2);
    auto c = transpose(half(bottom, false));
    auto z = t.like(t.scalar(0), x.getType());
    auto lower =
        b.create<arith::SubFOp>(loc, z, t.dot(y, t.dot(c, x, false), false));
    return transpose(join(transpose(join(x, lower)), transpose(join(z, y))));
  }
  Value transfer(Value base, PanelSolve::Shape shape, Value stored = {}) {
    SmallVector<Value> at(outer);
    if (array && shape.rows) {
      SmallVector<int64_t> dims(at.size(), 1);
      dims.append({shape.rows, shape.columns});
      SmallVector<Value> args{base};
      if (stored)
        args.push_back(t.reshapeTile(stored, dims));
      llvm::append_range(args, at);
      args.append({t.integer(0), column ? column : t.integer(0)});
      if (stored) {
        t.op("rect_write", args);
        return {};
      }
      auto ty = t.shaped(dims, getElementTypeOrSelf(base));
      auto *read = t.op("rect_read", args, ty,
                        {b.getNamedAttr("allow_tma", b.getBoolAttr(false))});
      return t.reshapeTile(read->getResult(0), {shape.rows, shape.columns});
    }
    SmallVector<int64_t> axes(at.size(), -1);
    if (shape.rows) {
      Value cols = column ? t.stepped(b.create<arith::MulIOp>(loc, column,
                                                              t.integer(width)),
                                      width)
                          : t.lanes(shape.columns);
      at.append({t.lanes(shape.rows), cols});
      axes.append({0, 1});
    }
    auto addr = t.address(base, at, axes);
    if (!stored)
      return t.read(base, addr);
    t.write(base, addr, stored);
    return {};
  }
  Value get(Value x) { return isa<BlockArgument>(x) ? x : values.lookup(x); }
  Value compute(Operation &op) {
    auto v = op.getResult(0);
    auto shape = p.shapes.lookup(v);
    if (column && shape.columns)
      shape.columns = width;
    auto k = op.getName().getStringRef();
    if (k == "kir.gather")
      return windowTransfer(t, array, op.getOperand(0), p.windows.lookup(&op),
                            ArrayRef<Value>(outer).drop_front(), outer.front(),
                            column ? column : t.integer(0), shape.columns);
    if (k == "kir.view_load")
      return transfer(op.getOperand(0), shape);
    if (k == "kir.indices")
      return t.lanes(shape.rows);
    if (k == "kir.constant")
      return b.create<arith::ConstantOp>(loc,
                                         op.getAttrOfType<TypedAttr>("value"));
    if (auto lower = p.lower.lookup(&op))
      return inverse(get(lower), shape.rows);
    auto x = get(op.getOperand(0));
    if (k == "kir.scan") {
      auto row = t.reshapeTile(x, {1, shape.rows});
      auto *scan = t.op("scan_sum", row, row.getType());
      if (storage)
        kir::setFastMathFlags(
            scan, kir::getFastMathFlags(&op.getRegion(0).front().front()));
      return t.reshapeTile(scan->getResult(0), {shape.rows});
    }
    if (k == "kir.slice") {
      if (shape.rows || shape.columns)
        return x;
      auto n = p.shapes.lookup(op.getOperand(0)).rows;
      if (storage)
        return b.create<iblock::PanelElement>(loc, b.getF32Type(), x,
                                              b.getI64IntegerAttr(n - 1));
      auto ix = t.lanes(n);
      auto mask =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, ix,
                                  t.like(t.integer(n - 1), ix.getType()));
      auto last = b.create<arith::SelectOp>(loc, mask, x,
                                            t.like(t.scalar(0), x.getType()));
      return t.reduce(last, "sum", 0);
    }
    if (k == "kir.transpose")
      return transpose(x);
    if (k == "kir.tensor_contract")
      return t.dot(x, get(op.getOperand(1)), false);
    auto ty = type(shape, getElementTypeOrSelf(v));
    auto tag = op.getAttrOfType<StringAttr>("opcode").getValue();
    if (tag == "cast") {
      if (getElementTypeOrSelf(v).isF32())
        return b.create<arith::ExtFOp>(loc, ty, x);
      return b.create<arith::TruncFOp>(loc, ty, x);
    }
    auto broadcast = [&](unsigned i) {
      auto arg = op.getOperand(i);
      auto a = p.shapes.lookup(arg);
      auto y = get(arg);
      int axis = a.rows ? 0 : a.columns ? 1 : -1;
      return t.like(y, type(shape, getElementTypeOrSelf(y)), axis);
    };
    auto flags = kir::getFastMathFlags(&op);
    if (tag == "exp")
      return b.create<math::ExpOp>(loc, x, flags);
    x = broadcast(0);
    auto y = broadcast(1);
    if (tag == "ge")
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, x, y);
    if (tag == "select")
      return b.create<arith::SelectOp>(loc, x, y, broadcast(2));
    if (tag == "mul")
      return b.create<arith::MulFOp>(loc, x, y, flags);
    if (tag == "sub")
      return b.create<arith::SubFOp>(loc, x, y, flags);
    return b.create<arith::AddFOp>(loc, x, y, flags);
  }
  // A free RHS column can be restricted through pointwise producers and
  // a final cast. Keep the inverse live outside the strip loop and publish
  // each strip as soon as its dot finishes.
  struct Strip {
    SmallVector<Operation *> body;
    int64_t columns;
    int64_t issueWidth;
  };
  std::optional<Strip> strip(Operation *store) {
    auto out = store->getOperand(1);
    auto *cast = out.getDefiningOp();
    if (!cast || !out.hasOneUse() ||
        cast->getName().getStringRef() != "kir.map" ||
        cast->getAttrOfType<StringAttr>("opcode") != "cast")
      return {};
    auto *dot = cast->getOperand(0).getDefiningOp();
    if (!dot || dot->getName().getStringRef() != "kir.tensor_contract" ||
        !dot->hasOneUse() || !p.lower.count(dot->getOperand(0).getDefiningOp()))
      return {};
    auto rhs = dot->getOperand(1);
    auto s = p.shapes.lookup(rhs);
    if (s.columns <= 32)
      return {};
    int64_t issue = array ? 8 : 16;
    if (simtSolveColumns > 0 && getElementTypeOrSelf(rhs).isF32() && s.rows >= 64)
      issue = simtSolveColumns;
    if (s.columns % issue)
      return {};
    Strip path{{}, s.columns, issue};
    auto collect = [&](auto &&recur, Value v) -> bool {
      auto a = p.shapes.lookup(v);
      if (!a.columns)
        return true;
      auto *op = v.getDefiningOp();
      if (!op || a != s)
        return false;
      if (op->getName().getStringRef() != "kir.gather") {
        if (op->getName().getStringRef() != "kir.map" || !op->hasOneUse())
          return false;
        for (auto x : op->getOperands())
          if (!recur(recur, x))
            return false;
      }
      if (!llvm::is_contained(path.body, op))
        path.body.push_back(op);
      return true;
    };
    if (!collect(collect, rhs))
      return {};
    path.body.append({dot, cast});
    return path;
  }
  void emitStrip(Operation *store, const Strip &path) {
    // Only split the independent RHS columns. No partial product is
    // accumulated across strips and the input precision is unchanged.
    width = path.issueWidth;
    auto tick = [&](int64_t x) -> Value {
      return b.create<arith::ConstantIntOp>(loc, x, 32);
    };
    auto l =
        b.create<scf::ForOp>(loc, tick(0), tick(path.columns / width), tick(1));
    l->setAttr("block.runtime_range", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    column = b.create<arith::ExtUIOp>(loc, b.getI64Type(), l.getInductionVar());
    SmallVector<std::pair<Value, Value>> saved;
    for (auto *op : path.body) {
      auto x = op->getResult(0);
      saved.emplace_back(x, values.lookup(x));
      values[x] = compute(*op);
    }
    auto x = store->getOperand(1);
    transfer(store->getOperand(0), {p.shapes.lookup(x).rows, width}, get(x));
    for (auto [x, y] : saved)
      values[x] = y;
    column = {};
  }
  // Independent publications can otherwise keep wide input rectangles
  // and pairwise maps alive through the recursive inverse and both RHS
  // sweeps. The analyzer proved all output aliases distinct and disjoint
  // from the inputs. Preserve the original order within each subgraph.
  void shortenLiveRanges() {
    DenseSet<Operation *> after, early;
    for (auto *op : p.body) {
      if (p.lower.count(op) ||
          llvm::any_of(op->getOperands(), [&](Value v) {
            return after.contains(v.getDefiningOp());
          }))
        after.insert(op);
      else if (!op->getNumResults())
        early.insert(op);
    }
    for (auto *op : llvm::reverse(p.body))
      if (early.contains(op))
        for (auto v : op->getOperands())
          if (auto *def = v.getDefiningOp())
            early.insert(def);
    std::stable_partition(p.body.begin(), p.body.end(),
                          [&](Operation *op) { return early.contains(op); });
  }
  void emit(int64_t count) {
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < p.outer.size(); ++i)
      axes.push_back(i);
    t.program->setAttr("axes", b.getDenseI64ArrayAttr(axes));
    t.program->setAttr("block.owners", b.getI64IntegerAttr(count));
    t.program->setAttr("block.owner_tile", b.getI64IntegerAttr(1));
    t.program->setAttr("block.panel_solve",
                       b.getI64IntegerAttr(storage ? 32 : 16));
    if (storage)
      t.program->setAttr("block.panel_carry", b.getUnitAttr());
    t.fn->setAttr(
        "kir.domain_arg",
        b.getI64IntegerAttr(cast<BlockArgument>(p.destination).getArgNumber()));
    Value id = t.pid(0);
    outer.resize(p.outer.size());
    for (size_t i = outer.size(); i-- > 0;) {
      if (i) {
        auto n = t.integer(p.outer[i]);
        outer[i] = b.create<arith::RemSIOp>(loc, id, n);
        id = b.create<arith::DivSIOp>(loc, id, n);
      } else
        outer[i] = id;
    }
    DenseMap<Operation *, Strip> strips;
    DenseSet<Operation *> deferred;
    if (!storage)
      shortenLiveRanges();
    if (!storage)
      for (auto *op : p.body)
        if (!op->getNumResults())
          if (auto path = strip(op)) {
            for (auto *inst : path->body)
              if (inst->hasOneUse())
                deferred.insert(inst);
            strips[op] = std::move(*path);
          }
    for (auto *op : p.body) {
      if (deferred.contains(op))
        continue;
      if (auto it = strips.find(op); it != strips.end()) {
        emitStrip(op, it->second);
        continue;
      }
      if (op->getNumResults())
        values[op->getResult(0)] = compute(*op);
      else {
        auto x = op->getOperand(1);
        transfer(op->getOperand(0), p.shapes.lookup(x), get(x));
      }
    }
    t.op("end");
  }
};
} // namespace

bool formSolveTiles(func::FuncOp fn, const compiler::TargetProfile &profile,
                    const CallFacts &facts) {
  auto p = PanelSolve::analyze(fn, facts);
  bool storage = profile.features.count("resident-moment-panels");
  if (!p || !p->reassociate || p->sourceDot ||
      fn->getAttrOfType<StringAttr>("kir.matmul_precision") != "highest")
    return false;
  int64_t count = 1;
  for (auto n : p->outer)
    if (__builtin_mul_overflow(count, n, &count) || count > INT32_MAX)
      return false;
  for (auto [v, s] : p->shapes)
    for (auto n : {s.rows, s.columns})
      if (n && (n < (storage ? 64 : 16) || n > 128 || !llvm::isPowerOf2_64(n)))
        return false;
  if (!bindPanelViews(fn, facts))
    return false;
  SolveTiles tiles(*p, storage || profile.features.count("rectangular-tiles"), storage);
  if (auto cap = profile.services.get<MatrixTarget>())
    tiles.simtSolveColumns = cap->simtSolveColumns;
  tiles.emit(count);
  auto &body = fn.front();
  while (body.back().getPrevNode() != &body.front())
    body.back().getPrevNode()->erase();
  fn->removeAttr("kir.structured");
  return true;
}
} // namespace intentdsl::block
