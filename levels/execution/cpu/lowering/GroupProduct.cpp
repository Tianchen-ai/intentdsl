// SPDX-License-Identifier: Apache-2.0
// Strip-mine the free rows of an ordered matrix update. A scalar expression
// can depend on the old element, a dot, per-row metadata and group metadata.
// Its evaluation happens after every group, never outside the ordered loop.
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/algorithm/kir/ir/Projection.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
StringRef name(Operation *op) { return op ? op->getName().getStringRef() : StringRef{}; }
Operation *def(Value v, StringRef tag) {
  auto *op = v ? v.getDefiningOp() : nullptr;
  return name(op) == tag ? op : nullptr;
}
Operation *map(Value v, StringRef code) {
  auto *op = def(v, "kir.map");
  return op && op->getAttrOfType<StringAttr>("opcode") == code ? op : nullptr;
}

// Coordinates of a gathered row may vary with any owner, the ordered
// step, and the free row, but never the contraction lane. The mask and
// fallback are part of the graph. Keep false lanes out of the read region.
struct PointSelection {
  SmallVector<Value> owners, leftPrefix, rightPrefix;
  SmallVector<int64_t> shape;
  DenseSet<Value> visited;
  SmallVector<Value> order;
  Value step, valid, fallback;
  const CallFacts &facts;

  explicit PointSelection(const CallFacts &facts) : facts(facts) {}

  bool full(Value v, int64_t count) const {
    auto *dom = def(v, "kir.domain");
    auto num = [&](Value x) { return shared::panel::integer(x, facts); };
    return dom && num(dom->getOperand(0)) == 0 && num(dom->getOperand(1)) == count &&
           num(dom->getOperand(2)) == 1;
  }
  bool project(Value x, int64_t rows) {
    if (x == step || llvm::is_contained(owners, x))
      return true;
    if (!visited.insert(x).second)
      return true;
    auto *op = x.getDefiningOp();
    // "an" inserts a broadcast axis. Do not erase a nontrivial slice.
    if (name(op) == "kir.slice") {
      if (op->getAttrOfType<StringAttr>("layout") != "an" ||
          !project(op->getOperand(0), rows))
        return false;
    } else if (name(op) == "kir.indices") {
      if (!rows || !full(op->getOperand(0), rows))
        return false;
    } else if (name(op) == "kir.map") {
      if (!isMemoryEffectFree(op) ||
          !llvm::all_of(op->getOperands(), [&](Value v) { return project(v, rows); }))
        return false;
    } else if (name(op) != "kir.constant" || isa<ShapedType>(x.getType()))
      return false;
    order.push_back(x);
    return true;
  }
  IRMapping materialize(OpBuilder &b, Location loc, ValueRange outer, Value k,
                        Value row, const IRMapping *common = nullptr) const {
    IRMapping map;
    if (common)
      map = *common;
    else {
      map.map(owners, outer);
      map.map(step, k);
    }
    DenseSet<Value> nonnegative{k};
    nonnegative.insert(outer.begin(), outer.end());
    if (row)
      nonnegative.insert(row);
    for (auto v : order) {
      if (map.contains(v))
        continue;
      auto *op = v.getDefiningOp();
      if (name(op) == "kir.indices") {
        if (row)
          map.map(v, row);
      } else if (name(op) == "kir.constant") {
        map.map(v, b.create<arith::ConstantOp>(loc, cast<TypedAttr>(op->getAttr("value"))).getResult());
      } else if (llvm::all_of(op->getOperands(), [&](Value a) { return map.contains(a); })) {
        if (name(op) == "kir.slice")
          map.map(v, map.lookup(op->getOperand(0)));
        else {
          auto args = llvm::map_to_vector(op->getOperands(), [&](Value x) { return map.lookup(x); });
          auto code = op->getAttrOfType<StringAttr>("opcode").getValue();
          auto ty = getElementTypeOrSelf(v);
          if (code == "cast" && ty == args.front().getType())
            map.map(v, args.front());
          else if (auto value = kir::projectIndex(b, op->getLoc(), code, ty, args, nonnegative))
            map.map(v, value);
          else
            b.clone(*op, map)->getResult(0).setType(ty);
        }
      }
    }
    return map;
  }
};

struct GroupProduct {
  func::FuncOp fn;
  const CallFacts &facts;
  PointSelection selection{facts};
  bool split;
  Value owner, left, right, dst, product, old, update, anchor;
  SmallVector<Operation *> dag;
  DenseSet<Value> live;
  scf::ForOp loop;
  int64_t rows, columns, groups, depth, width, tile;
  Type input, output;

  std::optional<int64_t> number(Value v) { return shared::panel::integer(v, facts); }
  bool coord(Value x, Value expected) {
    if (x == expected)
      return true;
    auto *sel = map(x, "select");
    if (!sel || sel->getOperand(2) != expected)
      return false;
    auto *negative = map(sel->getOperand(0), "lt");
    return negative && negative->getOperand(0) == expected &&
           number(negative->getOperand(1)) == 0;
  }
  bool panel(Value v) {
    auto *d = def(v, "kir.slice_domain");
    if (!d || d->getNumOperands() != 3 || d->getAttrOfType<StringAttr>("bounds") != "lu" ||
        number(d->getOperand(0)) != columns)
      return false;
    auto *first = map(d->getOperand(1), "mul"), *limit = map(d->getOperand(2), "mul");
    if (!first || !limit || number(first->getOperand(1)) != width ||
        number(limit->getOperand(1)) != width || first->getOperand(0) != owner)
      return false;
    auto *next = map(limit->getOperand(0), "add");
    return next && next->getOperand(0) == owner && number(next->getOperand(1)) == 1;
  }
  bool layout(Value v, Type element, ArrayRef<int64_t> dims) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front())
      return false;
    auto t = dyn_cast<MemRefType>(v.getType());
    auto *meta = facts.arguments[arg.getArgNumber()].getAsObject();
    if (!meta || !t || t.getElementType() != element || t.getRank() != int64_t(dims.size()))
      return false;
    auto *shape = meta->getArray("shape"), *stride = meta->getArray("strides");
    if (!shape || !stride || shape->size() != dims.size() || stride->size() != dims.size())
      return false;
    int64_t pitch = 1;
    for (size_t i = dims.size(); i-- > 0;)
      if (dims[i] < 1 || (*shape)[i].getAsInteger() != dims[i] ||
          (*stride)[i].getAsInteger() != pitch || __builtin_mul_overflow(pitch, dims[i], &pitch))
        return false;
    return true;
  }
  bool gathered(Operation *op) {
    auto *g = def(op->getOperand(0), "kir.gather");
    auto *r = def(op->getOperand(1), "kir.view_load");
    auto *coords = g ? def(g->getOperand(1), "kir.pack") : nullptr;
    if (!r || !coords || coords->getNumOperands() < 2)
      return false;
    left = g->getOperand(0);
    right = r->getOperand(0);
    input = getElementTypeOrSelf(left);
    if ((!input.isF32() && !input.isF16()) || getElementTypeOrSelf(right) != input ||
        op->getAttrOfType<DenseI64ArrayAttr>("axes_lhs").asArrayRef() != ArrayRef<int64_t>{1} ||
        op->getAttrOfType<DenseI64ArrayAttr>("axes_rhs").asArrayRef() != ArrayRef<int64_t>{0} ||
        !op->getAttrOfType<DenseI64ArrayAttr>("batch_lhs").empty() ||
        !op->getAttrOfType<DenseI64ArrayAttr>("batch_rhs").empty())
      return false;
    auto dims = [&](Value v) {
      SmallVector<int64_t> d;
      if (auto *s = facts.shapeOf(v))
        for (auto &n : *s)
          d.push_back(n.getAsInteger().value_or(0));
      return d;
    };
    auto a = dims(left), b = dims(right);
    if (a.size() != coords->getNumOperands() || b.size() != r->getNumOperands() + 1 ||
        r->getAttrOfType<StringAttr>("layout") != std::string(b.size() - 2, 'i') + "aa" ||
        !layout(left, input, a) || !layout(right, input, b))
      return false;
    depth = a.back();
    auto *last = def(coords->getOperands().back(), "kir.slice");
    auto *k = last ? def(last->getOperand(0), "kir.indices") : nullptr;
    if (depth > 4096 || b.back() != columns || b[b.size() - 2] != depth ||
        !k || last->getAttrOfType<StringAttr>("layout") != "na" ||
        !selection.full(k->getOperand(0), depth))
      return false;
    selection.step = loop.getInductionVar();
    selection.valid = g->getOperand(2);
    selection.fallback = g->getOperand(3);
    auto rowProjection = [&](Value v) {
      if (!isa<ShapedType>(v.getType()))
        return selection.project(v, 0);
      auto *s = def(v, "kir.slice");
      return s && s->getAttrOfType<StringAttr>("layout") == "an" &&
             selection.project(v, rows);
    };
    for (Value v : r->getOperands().drop_front()) {
      if (!v.getType().isIndex() || !selection.project(v, 0))
        return false;
      selection.rightPrefix.push_back(v);
    }
    if (selection.fallback.getType() != input ||
        !selection.project(selection.fallback, 0) ||
        !rowProjection(selection.valid))
      return false;
    bool coversRows = false;
    for (Value v : coords->getOperands().drop_back()) {
      if (!rowProjection(v))
        return false;
      coversRows |= isa<ShapedType>(v.getType());
      selection.leftPrefix.push_back(v);
    }
    return coversRows && llvm::any_of(selection.order, [](Value v) { return def(v, "kir.indices"); });
  }
  bool formula(Value v) {
    if (live.contains(v))
      return true;
    if (!getElementTypeOrSelf(v).isF32())
      return false;
    live.insert(v);
    if (v == old)
      return true;
    auto *op = v.getDefiningOp();
    if (name(op) == "kir.tensor_contract") {
      if (product || op->getNumOperands() != 2 || op->hasAttr("fastmath") ||
          op->hasAttr("denormal-fp-math"))
        return false;
      product = v;
      if (!split)
        return gathered(op);
      auto *a = def(op->getOperand(0), "kir.view_load");
      auto *tr = def(op->getOperand(1), "kir.transpose");
      auto *b = tr ? def(tr->getOperand(0), "kir.view_load") : nullptr;
      if (!a || !b || a->getAttrOfType<StringAttr>("layout") != "aia" ||
          b->getAttrOfType<StringAttr>("layout") != "dia" ||
          tr->getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef() != ArrayRef<int64_t>{1, 0} ||
          op->getAttrOfType<DenseI64ArrayAttr>("axes_lhs").asArrayRef() != ArrayRef<int64_t>{1} ||
          op->getAttrOfType<DenseI64ArrayAttr>("axes_rhs").asArrayRef() != ArrayRef<int64_t>{0} ||
          !op->getAttrOfType<DenseI64ArrayAttr>("batch_lhs").empty() ||
          !op->getAttrOfType<DenseI64ArrayAttr>("batch_rhs").empty() ||
          !coord(a->getOperand(1), loop.getInductionVar()) ||
          !coord(b->getOperand(2), loop.getInductionVar()) || !panel(b->getOperand(1)))
        return false;
      left = a->getOperand(0);
      right = b->getOperand(0);
      input = getElementTypeOrSelf(left);
      auto *shape = facts.shapeOf(left);
      if (!shape || shape->size() != 3 || !(input.isF32() || input.isF16() ||
          isa<Float8E4M3FNType, Float8E5M2Type>(input)))
        return false;
      depth = (*shape)[2].getAsInteger().value_or(0);
      return depth > 0 && depth <= 1024 && layout(left, input, {rows, groups, depth}) &&
             layout(right, input, {columns, groups, depth});
    }
    if (!split && (name(op) == "kir.slice" || name(op) == "kir.view_load"))
      return false;
    if (name(op) == "kir.slice") {
      auto *src = def(op->getOperand(0), "kir.view_load");
      if (!src || op->getAttrOfType<StringAttr>("layout") != "an" ||
          src->getAttrOfType<StringAttr>("layout") != "ai" ||
          !coord(src->getOperand(1), loop.getInductionVar()) ||
          !layout(src->getOperand(0), getElementTypeOrSelf(v), {rows, groups}))
        return false;
    } else if (name(op) == "kir.view_load") {
      if (op->getAttrOfType<StringAttr>("layout") != "ii" ||
          !coord(op->getOperand(1), owner) ||
          !coord(op->getOperand(2), loop.getInductionVar()) ||
          !layout(op->getOperand(0), v.getType(), {columns / width, groups}))
        return false;
      anchor = op->getOperand(0);
    } else if (name(op) == "kir.map") {
      if (!isMemoryEffectFree(op) || !llvm::all_of(op->getOperands(), [&](Value x) {
            return formula(x);
          }))
        return false;
    } else if (name(op) != "kir.constant" || !v.getType().isF32())
      return false;
    dag.push_back(op);
    return true;
  }

  bool match(const RowMachine &machine) {
    if (!machine.vectorPrivateTransfers || !fn->hasAttr("kir.structured") ||
        fn->hasAttr("kir.strict_numerics") ||
        !intentdsl::kir::permitsContraction(fn) ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    Operation *publish = nullptr;
    Block *scope = &fn.front();
    while (true) {
      Operation *outer = nullptr;
      for (auto &op : scope->without_terminator()) {
        if (!outer && name(&op) == "kir.forall")
          outer = &op;
        else if (!loop && isa<scf::ForOp>(op))
          loop = cast<scf::ForOp>(op);
        else if (!publish && name(&op) == "kir.view_store")
          publish = &op;
        else if (op.getNumRegions() || !isMemoryEffectFree(&op))
          return false;
      }
      if (!outer)
        break;
      if (loop || publish || outer->getNumOperands() != 1)
        return false;
      auto *dom = def(outer->getOperand(0), "kir.domain");
      if (!dom || number(dom->getOperand(0)) != 0 || number(dom->getOperand(2)) != 1)
        return false;
      auto count = number(dom->getOperand(1)).value_or(0);
      if (count <= 0 || count > INT32_MAX)
        return false;
      scope = &outer->getRegion(0).front();
      selection.owners.push_back(scope->getArgument(0));
      selection.shape.push_back(count);
    }
    if (!loop || !publish || selection.owners.empty() || loop.getNumResults() != 1 ||
        number(loop.getStep()) != 1 || number(loop.getLowerBound()) != 0)
      return false;
    auto writeLayout = publish->getAttrOfType<StringAttr>("layout");
    split = writeLayout == "ad";
    if (split) {
      if (selection.owners.size() != 1)
        return false;
      owner = selection.owners.front();
    } else {
      if (writeLayout != std::string(selection.owners.size(), 'i') + "aa")
        return false;
      for (auto [i, x] : llvm::enumerate(selection.owners))
        if (!coord(publish->getOperand(i + 2), x))
          return false;
    }
    for (auto &op : loop.getBody()->without_terminator())
      if (op.getNumRegions() || (!isMemoryEffectFree(&op) && name(&op) != "kir.view_load" &&
                                 name(&op) != "kir.gather"))
        return false;
    auto *seed = def(loop.getInitArgs()[0], "kir.full");
    auto *z = seed ? def(seed->getOperand(0), "kir.constant") : nullptr;
    auto attr = z ? z->getAttrOfType<FloatAttr>("value") : FloatAttr{};
    if (!attr || !attr.getType().isF32() || !attr.getValue().isPosZero() || seed->getNumOperands() != 3)
      return false;
    rows = number(seed->getOperand(1)).value_or(0);
    width = number(seed->getOperand(2)).value_or(0);
    groups = number(loop.getUpperBound()).value_or(-1);
    if (rows <= 0 || rows > INT32_MAX || groups <= 0 || groups > INT32_MAX ||
        width < 1 || width > (split ? 512 : INT32_MAX))
      return false;
    columns = split ? selection.shape.front() * width : width;
    dst = publish->getOperand(0);
    output = getElementTypeOrSelf(dst);
    Value result = publish->getOperand(1);
    if (!output.isF32()) {
      auto *castOp = map(result, "cast");
      if (!castOp || !(output.isF16() || output.isBF16()) || castOp->hasAttr("saturate"))
        return false;
      result = castOp->getOperand(0);
    }
    SmallVector<int64_t> dimensions;
    if (!split)
      dimensions = selection.shape;
    dimensions.append({rows, columns});
    if (result != loop.getResult(0) || !layout(dst, output, dimensions) ||
        (split && !panel(publish->getOperand(2))))
      return false;
    old = loop.getRegionIterArgs()[0];
    update = loop.getBody()->back().getOperand(0);
    if (!formula(update) || !product || (split && !anchor) || !live.contains(old))
      return false;
    auto *resultMeta = facts.arguments[cast<BlockArgument>(dst).getArgNumber()].getAsObject();
    auto alias = resultMeta->getInteger("alias_group");
    if (!alias || *alias < 0)
      return false;
    for (auto arg : fn.getArguments()) {
      auto *meta = facts.arguments[arg.getArgNumber()].getAsObject();
      auto set = meta ? meta->getInteger("alias_group") : std::nullopt;
      if (!set || *set < 0 || (arg != dst && *set == *alias))
        return false;
    }
    auto limit = machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    if (machine.l2CacheBytes)
      limit = std::min<int64_t>(limit, machine.l2CacheBytes / 2);
    if (!split) {
      anchor = dst;
      width = std::min<int64_t>(128, columns);
      while (width > 1 && (columns % width || (depth * width + 2 * width + depth) * 4 > limit))
        --width;
    }
    tile = 128;
    while (tile > 0 && (rows % tile ||
           (tile * (2 * width + depth) + depth * width) * 4 > limit))
      tile /= 2;
    return tile > 0;
  }
};

// Each owner publishes a disjoint column interval. Tile independent rows,
// retain the accumulator across groups and materialize only the current dot.
struct GroupOwner {
  GroupProduct &p;
  OpBuilder b;
  Location loc;
  SmallVector<Value> outer;
  Value bank, base, zero, one, state, product, lhs, rhs;
  explicit GroupOwner(GroupProduct &plan)
      : p(plan), b(&p.fn.front().front()), loc(p.fn.getLoc()) {}
  Value idx(int64_t i) { return b.create<arith::ConstantIndexOp>(loc, i); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(loc, x, y); }
  Value offset(Value i, Value j, int64_t width) {
    return add(b.create<arith::MulIOp>(loc, i, idx(width)), j);
  }
  Value alloc(int64_t count) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({count}, b.getF32Type()));
  }
  Value load(Value buf, ValueRange coords) {
    return b.create<memref::LoadOp>(loc, buf, coords);
  }
  void store(Value buf, Value at, Value v) {
    b.create<memref::StoreOp>(loc, v, buf, ValueRange{at});
  }
  Value expand(Value x) {
    if (getElementTypeOrSelf(x).isF32())
      return x;
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), x);
  }
  template <class F>
  scf::ForOp loop(int64_t n, int64_t step, F emit, bool vector = false) {
    auto sweep = b.create<scf::ForOp>(loc, zero, idx(n), step == 1 ? one : idx(step));
    if (vector)
      sweep->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPointToStart(sweep.getBody());
    emit(sweep.getInductionVar());
    return sweep;
  }

  IRMapping metadata(Value k, Value row) {
    IRMapping bindings;
    for (Operation *op : p.dag) {
      auto v = op->getResult(0);
      if (name(op) == "kir.slice") {
        auto view = op->getOperand(0).getDefiningOp()->getOperand(0);
        bindings.map(v, load(view, ValueRange{row, k}));
      } else if (name(op) == "kir.view_load") {
        bindings.map(v, load(op->getOperand(0), ValueRange{bank, k}));
      } else if (name(op) == "kir.constant") {
        bindings.map(v, b.create<arith::ConstantOp>(loc, cast<TypedAttr>(op->getAttr("value"))).getResult());
      }
    }
    return bindings;
  }
  Value evaluate(IRMapping &bindings, Value at) {
    bindings.map(p.product, load(product, at));
    bindings.map(p.old, load(state, at));
    for (Operation *op : p.dag) {
      if (name(op) != "kir.map")
        continue;
      auto code = op->getAttrOfType<StringAttr>("opcode");
      if (!op->hasAttr("fastmath") && !op->hasAttr("denormal-fp-math") &&
          (code == "mul" || code == "add" || code == "sub")) {
        Value a = bindings.lookup(op->getOperand(0)), d = bindings.lookup(op->getOperand(1));
        Value x;
        if (code == "mul")
          x = b.create<arith::MulFOp>(loc, a, d);
        else if (code == "add")
          x = b.create<arith::AddFOp>(loc, a, d);
        else
          x = b.create<arith::SubFOp>(loc, a, d);
        bindings.map(op->getResult(0), x);
      } else {
        auto x = b.clone(*op, bindings)->getResult(0);
        x.setType(b.getF32Type());
      }
    }
    return bindings.lookup(p.update);
  }

  void gatherPanels(Value first, Value k) {
    auto common = p.selection.materialize(b, loc, outer, k, {});
    auto columns = [&](ArrayRef<Value> prefix, const IRMapping &bindings) {
      return llvm::map_to_vector(prefix, [&](Value x) { return bindings.lookup(x); });
    };
    auto weight = columns(p.selection.rightPrefix, common);
    loop(p.depth, 1, [&](Value d) {
      auto start = b.create<arith::MulIOp>(loc, d, idx(p.width));
      loop(p.width, 1, [&](Value j) {
        auto coords = weight;
        coords.append({d, add(base, j)});
        store(rhs, add(start, j), expand(load(p.right, coords)));
      }, true);
    });
    loop(p.tile, 1, [&](Value i) {
      auto mapped = p.selection.materialize(b, loc, outer, k, add(first, i), &common);
      auto pos = columns(p.selection.leftPrefix, mapped);
      auto start = b.create<arith::MulIOp>(loc, i, idx(p.depth));
      auto branch = b.create<scf::IfOp>(loc, mapped.lookup(p.selection.valid), true);
      b.setInsertionPointToStart(&branch.getThenRegion().front());
      loop(p.depth, 1, [&](Value d) {
        auto coords = pos;
        coords.push_back(d);
        store(lhs, add(start, d), expand(load(p.left, coords)));
      }, true);
      b.setInsertionPointToStart(&branch.getElseRegion().front());
      auto pad = expand(mapped.lookup(p.selection.fallback));
      loop(p.depth, 1, [&](Value d) { store(lhs, add(start, d), pad); }, true);
    });
  }
  void multiply(Value first, Value k) {
    if (!p.split) {
      gatherPanels(first, k);
      return;
    }
    loop(p.tile, 1, [&](Value i) {
      auto row = add(first, i);
      auto start = b.create<arith::MulIOp>(loc, i, idx(p.depth));
      loop(p.depth, 1, [&](Value d) {
        Value x = load(p.left, ValueRange{row, k, d});
        store(lhs, add(start, d), expand(x));
      }, true);
    });
    loop(p.width, 1, [&](Value j) {
      loop(p.depth, 1, [&](Value d) {
        Value x = load(p.right, ValueRange{add(base, j), k, d});
        store(rhs, offset(d, j, p.width), expand(x));
      });
    })->setAttr("cpu.transpose_columns", b.getUnitAttr());
  }
  void run() {
    auto &entry = p.fn.front();
    p.fn->setAttr("kir.domain_arg",
                  b.getI64IntegerAttr(cast<BlockArgument>(p.anchor).getArgNumber()));
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < p.selection.owners.size(); ++i)
      axes.push_back(i);
    auto space = b.create<OrderedOwnerSpace>(loc, SmallVector<Value>(axes.size(), p.anchor), axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(p.width));
    auto &body = space.getBody().emplaceBlock();
    if (p.split)
      bank = body.addArgument(b.getIndexType(), loc);
    else
      for (size_t i = 0; i < axes.size(); ++i)
        outer.push_back(body.addArgument(b.getIndexType(), loc));
    b.setInsertionPointToStart(&body);
    state = alloc(p.tile * p.width);
    product = alloc(p.tile * p.width);
    lhs = alloc(p.tile * p.depth);
    rhs = alloc(p.depth * p.width);
    zero = idx(0);
    one = idx(1);
    Value blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    auto process = [&](Value col) {
      base = col;
      loop(p.rows, p.tile, [&](Value first) {
        loop(p.tile * p.width, 1, [&](Value i) { store(state, i, blank); }, true);
        loop(p.groups, 1, [&](Value k) {
          multiply(first, k);
          b.create<PanelMatmul>(loc, lhs, rhs, product, p.tile, p.width, p.depth,
                                false, false, false);
          loop(p.tile, 1, [&](Value i) {
            auto metadataAtRow = metadata(k, add(first, i));
            auto start = b.create<arith::MulIOp>(loc, i, idx(p.width));
            loop(p.width, 1, [&](Value j) {
              auto at = add(start, j);
              store(state, at, evaluate(metadataAtRow, at));
            }, true);
          });
        });
        loop(p.tile, 1, [&](Value i) {
          auto row = add(first, i);
          auto start = b.create<arith::MulIOp>(loc, i, idx(p.width));
          loop(p.width, 1, [&](Value j) {
            Value v = load(state, add(start, j));
            if (!p.output.isF32())
              v = b.create<arith::TruncFOp>(loc, p.output, v);
            auto at = outer;
            at.append({row, add(base, j)});
            b.create<memref::StoreOp>(loc, v, p.dst, at);
          }, true);
        });
      });
    };
    if (p.split)
      process(b.create<arith::MulIOp>(loc, bank, idx(p.width)));
    else
      loop(p.columns, p.width, process);
    b.create<end>(loc);
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    p.fn->removeAttr("kir.structured");
  }
};
} // namespace

bool formGroupProduct(func::FuncOp fn, const CallFacts &facts,
                      const RowMachine &machine) {
  GroupProduct p{fn, facts};
  if (!p.match(machine))
    return false;
  GroupOwner(p).run();
  return true;
}
} // namespace intentdsl::cpu
