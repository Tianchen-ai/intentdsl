#include "intentdsl/levels/structured/shared/ir/PanelCarry.h"
#include "PanelWindow.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>
namespace intentdsl::block {
using namespace mlir;
using shared::PanelCarry;
namespace {
struct CarryTiles {
  PanelCarry &p;
  Tiles t;
  OpBuilder &b;
  Location loc;
  int64_t width;
  bool array;
  SmallVector<Value> outer;
  Value column, step;
  DenseMap<Value, Value> values;
  CarryTiles(PanelCarry &p, ValueRange axes, int64_t n, bool array)
      : p(p), t(p.function, "owners", "", "block", axes), b(t.b), loc(t.loc),
        width(n), array(array) {
    t.blockFragments = true;
  }
  Value transfer(Value view, PanelCarry::Shape shape, Value stored = {},
                 bool final = false) {
    SmallVector<Value> at;
    if (!final)
      at.push_back(step);
    llvm::append_range(at, outer);
    int64_t n = shape.split ? width : shape.columns;
    if (array && shape.rows) {
      SmallVector<int64_t> dims(at.size(), 1);
      dims.append({shape.rows, n});
      SmallVector<Value> args{view};
      if (stored)
        args.push_back(t.reshapeTile(stored, dims));
      llvm::append_range(args, at);
      args.append({t.integer(0), shape.split ? column : t.integer(0)});
      if (stored) {
        t.op("rect_write", args);
        return {};
      }
      auto type = t.shaped(dims, getElementTypeOrSelf(view));
      auto read = t.op("rect_read", args, type,
                       {b.getNamedAttr("allow_tma", b.getBoolAttr(false))});
      return t.reshapeTile(read->getResult(0), {shape.rows, n});
    }
    SmallVector<int64_t> projection(at.size(), -1);
    if (shape.rows) {
      Value col =
          shape.split
              ? t.stepped(b.create<arith::MulIOp>(loc, column, t.integer(n)), n)
              : t.lanes(n);
      at.append({t.lanes(shape.rows), col});
      projection.append({0, 1});
    }
    auto addr = t.address(view, at, projection);
    if (!stored)
      return t.read(view, addr);
    t.write(view, addr, stored);
    return {};
  }
  Value compute(Operation &op) {
    auto k = op.getName().getStringRef();
    auto v = op.getResult(0);
    auto z = p.shapes.lookup(v);
    if (k == "kir.view_load")
      return transfer(op.getOperand(0), z);
    Value x = values.lookup(op.getOperand(0));
    auto ty = t.shaped({z.rows, z.split ? width : z.columns},
                       getElementTypeOrSelf(v));
    if (k == "kir.transpose")
      return t.op("transpose", x, ty)->getResult(0);
    if (k == "kir.tensor_contract") {
      t.sourceDot = &op;
      return t.dot(x, values.lookup(op.getOperand(1)), false);
    }
    auto tag = op.getAttrOfType<StringAttr>("opcode").getValue();
    if (tag == "cast") {
      if (getElementTypeOrSelf(v).isF32())
        return b.create<arith::ExtFOp>(loc, ty, x);
      return b.create<arith::TruncFOp>(loc, ty, x);
    }
    auto y = t.like(values.lookup(op.getOperand(1)), ty);
    auto flags = kir::getFastMathFlags(&op);
    if (tag == "mul")
      return b.create<arith::MulFOp>(loc, x, y, flags);
    if (tag == "sub")
      return b.create<arith::SubFOp>(loc, x, y, flags);
    return b.create<arith::AddFOp>(loc, x, y, flags);
  }
  void emit() {
    SmallVector<int64_t> axes;
    int64_t groups = p.columns;
    for (auto extent : p.outer) {
      axes.push_back(axes.size());
      groups *= extent;
    }
    axes.push_back(p.outer.size() + 1);
    t.program->setAttr("axes", b.getDenseI64ArrayAttr(axes));
    t.program->setAttr("block.owners", b.getI64IntegerAttr(groups));
    t.program->setAttr("block.owner_tile", b.getI64IntegerAttr(width));
    t.program->setAttr("block.panel_carry", b.getUnitAttr());
    auto dst = cast<BlockArgument>(p.destination);
    t.fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dst.getArgNumber()));
    Value id = t.pid(0);
    auto pop = [&](int64_t size) -> Value {
      auto n = t.integer(size);
      auto digit = b.create<arith::RemSIOp>(loc, id, n);
      id = b.create<arith::DivSIOp>(loc, id, n);
      return digit;
    };
    column = pop(p.columns / width);
    outer.resize(p.outer.size());
    for (size_t i = p.outer.size(); i-- > 0;)
      outer[i] = i ? pop(p.outer[i]) : id;
    auto start = t.like(t.scalar(0), t.shaped({p.rows, width}, b.getF32Type()));
    auto tick = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 32);
    };
    auto loop = b.create<scf::ForOp>(loc, tick(0), tick(p.steps), tick(1),
                                     ValueRange{start});
    loop->setAttr("block.runtime_range", b.getUnitAttr());
    b.setInsertionPointToStart(loop.getBody());
    step =
        b.create<arith::ExtUIOp>(loc, b.getI64Type(), loop.getInductionVar());
    values[p.loop.getRegionIterArgs()[0]] = loop.getRegionIterArgs()[0];
    for (auto *op : p.body) {
      if (auto it = p.windows.find(op); it != p.windows.end()) {
        windowTransfer(t, array, op->getOperand(0), it->second, outer, step,
                       column, width, values.lookup(op->getOperand(3)));
      } else if (!op->getNumResults()) {
        Value v = op->getOperand(1);
        transfer(op->getOperand(0), p.shapes.lookup(v), values.lookup(v));
      } else
        values[op->getResult(0)] = compute(*op);
    }
    b.create<scf::YieldOp>(loc, values.lookup(p.loop.getYieldedValues()[0]));
    b.setInsertionPointAfter(loop);
    transfer(dst, {p.rows, p.columns, true}, loop.getResult(0), true);
    t.op("end");
  }
};
} // namespace

bool bindPanelViews(func::FuncOp fn, const CallFacts &facts) {
  // Only attach view facts once the whole signature has been checked.
  for (auto v : fn.getArguments()) {
    if (!isa<MemRefType>(v.getType()))
      continue;
    auto *info = facts.arguments[v.getArgNumber()].getAsObject();
    if (!info || !info->getInteger("alias_group"))
      return false;
    for (StringRef key : {"shape", "strides"}) {
      auto *array = info->getArray(key);
      if (!array || !llvm::all_of(*array, [](auto &x) {
            return x.getAsInteger().has_value();
          }))
        return false;
    }
  }
  Builder b(fn.getContext());
  for (auto v : fn.getArguments()) {
    if (!isa<MemRefType>(v.getType()))
      continue;
    auto slot = v.getArgNumber();
    auto *info = facts.arguments[slot].getAsObject();
    for (StringRef key : {"shape", "strides"}) {
      SmallVector<int64_t> dims;
      for (auto &x : *info->getArray(key))
        dims.push_back(*x.getAsInteger());
      fn.setArgAttr(slot, ("block." + key).str(), b.getDenseI64ArrayAttr(dims));
    }
    fn.setArgAttr(slot, "block.alias_group",
                  b.getI64IntegerAttr(*info->getInteger("alias_group")));
  }
  return true;
}

bool formChainTiles(func::FuncOp, const compiler::TargetProfile &,
                    const CallFacts &);
bool formSolveTiles(func::FuncOp, const compiler::TargetProfile &,
                    const CallFacts &);
bool formCarryTiles(func::FuncOp fn, const compiler::TargetProfile &profile,
                    const CallFacts &facts) {
  bool storage = profile.features.count("resident-moment-panels");
  if (!storage && !profile.features.count("register-segments"))
    return false;
  auto p = PanelCarry::analyze(fn, facts);
  if (!p)
    return (!storage && formChainTiles(fn, profile, facts)) ||
           formSolveTiles(fn, profile, facts);
  int64_t width = storage ? 64 : 32;
  if (!storage && p->steps > 1) {
    // A carried matrix is projected only on independent columns. A
    // smaller legal strip can fill an otherwise partial device wave
    // without splitting the serial dimension or storing its state.
    int64_t work = p->columns;
    for (auto n : p->outer)
      if (__builtin_mul_overflow(work, n, &work))
        return false;
    if (work / width < facts.participants)
      width = 16;
  }
  while (!storage && width > 16 && p->columns % width)
    width /= 2;
  if (p->columns % width || p->steps <= 0)
    return false;
  for (auto [value, shape] : p->shapes) {
    if (!shape.rows)
      continue;
    for (auto extent : {shape.rows, shape.split ? width : shape.columns})
      if (!llvm::isPowerOf2_64(extent) || extent < (storage ? 64 : 16) ||
          extent > 128)
        return false;
  }
  if (storage)
    for (auto *op : p->body)
      if (op->getName().getStringRef() == "kir.tensor_contract" &&
          kir::requiresSourceDot(op, getElementTypeOrSelf(op->getOperand(0))))
        return false;
  if (!bindPanelViews(fn, facts))
    return false;
  SmallVector<Value> axes(p->outer.size() + 1, p->destination);
  CarryTiles emit(*p, axes, width,
                  storage || profile.features.count("rectangular-tiles"));
  emit.emit();
  auto &body = fn.front();
  while (body.back().getPrevNode() != &body.front())
    body.back().getPrevNode()->erase();
  fn->removeAttr("kir.structured");
  return true;
}
} // namespace intentdsl::block
