#include "OwnerConversion.h"
#include "OwnerPredication.h"
#include "llvm/ADT/MapVector.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"

namespace intentdsl::block {
namespace {
// A sequence of full-vector reads, sums and writes can share one physical
// panel across independent instances of an enclosing loop. Check this on
// separate allocations, before private storage is packed into a single view.
// Neither the enclosing recurrence nor the order of dependent phases moves.
constexpr StringLiteral panelShape = "block.independent_panel";
constexpr StringLiteral temporary = "block.panel_local";
constexpr StringLiteral transition = "block.panel_transition";

static std::optional<int64_t> trips(scf::ForOp f) {
  if (!f || getConstantIntValue(f.getLowerBound()) != 0 ||
      getConstantIntValue(f.getStep()) != 1)
    return {};
  return getConstantIntValue(f.getUpperBound());
}

// Evaluate only a bounded index DAG. There is no speculation about a value
// supplied by the caller. Using the whole constant domain, rather than a
// sample, lets this recognize non-affine permutations with a fixed point.
struct Coordinates {
  Value round, lane;
  DenseMap<Value, int64_t> values{};
  std::optional<int64_t> eval(Value x, unsigned depth = 0) {
    if (auto it = values.find(x); it != values.end()) return it->second;
    if (depth >= 32 || values.size() >= 128) return {};
    if (auto n = getConstantIntValue(x); n && llvm::isInt<32>(*n)) return n;
    auto *op = x.getDefiningOp();
    if (!op || op->getNumOperands() < 2 || op->getNumOperands() > 3) return {};
    auto left = eval(op->getOperand(0), depth + 1);
    if (!left) return {};
    if (auto choose = dyn_cast<arith::SelectOp>(op))
      return eval(*left ? choose.getTrueValue() : choose.getFalseValue(), depth + 1);
    Type type = op->getOperand(0).getType();
    if (!type.isIndex() && !type.isInteger(1)) return {};
    auto right = eval(op->getOperand(1), depth + 1);
    if (!right) return {};
    int64_t a = *left, b = *right, result;
    // Floor modulus lowers to a signed remainder plus a sign/zero
    // correction. Evaluate the actual correction DAG, never assume a
    // nonnegative residue for a truncating remainder. Normalize i1
    // constants before combining them with comparison results.
    if (type.isInteger(1)) {
      a = a != 0;
      b = b != 0;
    }
    if (isa<arith::XOrIOp>(op)) result = a ^ b;
    else if (isa<arith::AndIOp>(op)) result = a & b;
    else if (isa<arith::OrIOp>(op)) result = a | b;
    else if (type.isInteger(1)) return {};
    else if (isa<arith::AddIOp>(op)) result = a + b;
    else if (isa<arith::SubIOp>(op)) result = a - b;
    else if (isa<arith::MulIOp>(op)) result = a * b;
    else if (isa<arith::RemSIOp>(op) && b > 0) result = a % b;
    else if (auto compare = dyn_cast<arith::CmpIOp>(op)) {
      switch (compare.getPredicate()) {
      case arith::CmpIPredicate::eq: result = a == b; break;
      case arith::CmpIPredicate::ne: result = a != b; break;
      case arith::CmpIPredicate::slt: result = a < b; break;
      case arith::CmpIPredicate::sgt: result = a > b; break;
      case arith::CmpIPredicate::sle: result = a <= b; break;
      case arith::CmpIPredicate::sge: result = a >= b; break;
      default: return {};
      }
    } else return {};
    if (!llvm::isInt<32>(result)) return {};
    return values[x] = result;
  }
};

static bool memberIndex(Value v, Value member) {
  if (auto plus = v.getDefiningOp<arith::AddIOp>())
    if (getConstantIntValue(plus.getRhs()) == 0) v = plus.getLhs();
  return v == member;
}

static bool guardedBy(Value cond, Value index, int64_t count) {
  auto cmp = cond.getDefiningOp<arith::CmpIOp>();
  return cmp && cmp.getPredicate() == arith::CmpIPredicate::ult &&
         cmp.getLhs() == index && getConstantIntValue(cmp.getRhs()) == count;
}

static bool pointwise(Operation &op) {
  if (op.getNumResults() != 1 || !op.getResult(0).getType().isIntOrIndexOrFloat())
    return false;
  if (auto rem = dyn_cast<arith::RemSIOp>(op))
    return getConstantIntValue(rem.getRhs()).value_or(0) > 0;
  return isa<arith::ConstantOp>(op) ||
         (op.hasTrait<OpTrait::Elementwise>() && isPure(&op));
}

static Value sumTerm(scf::ForOp f) {
  if (f.getNumResults() != 1 || !(f.getResult(0).getType().isF32() ||
                                  f.getResult(0).getType().isF64()) ||
      !matchPattern(f.getInitArgs()[0], m_PosZeroFloat())) return {};
  auto add = f.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  auto carry = f.getRegionIterArgs()[0];
  if (!add || !carry.hasOneUse() || !add.getResult().hasOneUse() ||
      !shared::isReorderableSum(add, f)) return {};
  if (add.getLhs() == carry) return add.getRhs();
  if (add.getRhs() == carry) return add.getLhs();
  return {};
}

// Produce a complete, privately owned matrix in the layout the consumers
// use. Invert its bijection once so that the final store is the linear
// induction variable. The normal member-strip pass then controls vector
// width, masks and the target's issue budget. No private reads may cross.
static bool packedInitialization(Operation *store, int64_t rows, int64_t cols) {
  if (store->getName().stripDialect() != "private_write")
    return false;
  auto index = store->getOperand(2);
  const int64_t count = rows * cols;
  Operation *effect = store;
  if (auto guard = dyn_cast<scf::IfOp>(store->getParentOp())) {
    if (guard.getNumResults() || !guard.getElseRegion().empty() ||
        !llvm::hasSingleElement(guard.thenBlock()->without_terminator()) ||
        !guardedBy(guard.getCondition(), index, count))
      return false;
    effect = guard;
  }
  auto inner = dyn_cast<scf::ForOp>(effect->getParentOp());
  if (!inner || inner.getNumResults() || inner->hasAttr("kir.sequential_state"))
    return false;
  // A complete uniform fill is invariant under the change of coordinates.
  if (trips(inner) == count && index == inner.getInductionVar() &&
      inner.isDefinedOutsideOfLoop(store->getOperand(0)) &&
      llvm::hasSingleElement(inner.getBody()->without_terminator()))
    return true;
  auto outer = dyn_cast<scf::ForOp>(inner->getParentOp());
  if (!outer || outer.getNumResults() || outer->hasAttr("kir.sequential_state") ||
      trips(inner) != cols || trips(outer) != rows ||
      !outer.isDefinedOutsideOfLoop(store->getOperand(1)))
    return false;
  auto plus = index.getDefiningOp<arith::AddIOp>();
  if (!plus || !memberIndex(plus.getRhs(), inner.getInductionVar()))
    return false;
  auto mul = plus.getLhs().getDefiningOp<arith::MulIOp>();
  if (!mul || getConstantIntValue(mul.getRhs()) != cols ||
      !memberIndex(mul.getLhs(), outer.getInductionVar()))
    return false;
  for (auto &op : outer.getBody()->without_terminator())
    if (&op != inner.getOperation() && !pointwise(op))
      return false;
  for (auto &op : inner.getBody()->without_terminator()) {
    if (&op == effect || pointwise(op)) continue;
    auto load = dyn_cast<memref::LoadOp>(op);
    if (!load || !isa<BlockArgument>(load.getMemRef()) ||
        !outer.isDefinedOutsideOfLoop(load.getMemRef()))
      return false;
  }

  OpBuilder b(outer);
  auto loc = outer.getLoc();
  auto n = b.create<arith::ConstantIndexOp>(loc, count);
  auto stride = b.create<arith::ConstantIndexOp>(loc, rows);
  auto linear = b.create<scf::ForOp>(loc, outer.getLowerBound(), n, outer.getStep());
  b.setInsertionPointToStart(linear.getBody());
  auto iv = linear.getInductionVar();
  IRMapping map;
  map.map(outer.getInductionVar(), b.create<arith::RemUIOp>(loc, iv, stride));
  map.map(inner.getInductionVar(), b.create<arith::DivUIOp>(loc, iv, stride));
  for (auto &op : outer.getBody()->without_terminator()) {
    if (&op != inner.getOperation()) {
      b.clone(op, map);
      continue;
    }
    for (auto &nested : inner.getBody()->without_terminator()) {
      if (&nested == effect)
        b.clone(*store, map)->setOperand(2, iv);
      else
        b.clone(nested, map);
    }
  }
  outer.erase();
  return true;
}

struct PrivatePanel {
  PrivatePanel(scf::ForOp f, int64_t n) : outer(f), lanes(n) {}
  scf::ForOp outer;
  int64_t lanes, members = 0, packet = 0;
  Type element;
  struct Access {
    Operation *op;
    Value column, member;
    scf::IfOp guard;
  };
  llvm::MapVector<Value, SmallVector<Access, 4>> fields;
  DenseMap<Value, int64_t> locals;
  SmallVector<Operation *> snapshots;

  bool collect(scf::ForOp f, Operation &op) {
    if (pointwise(op)) return true;
    auto guard = dyn_cast<scf::IfOp>(op);
    Operation *effect = &op;
    if (guard) {
      if (guard.getNumResults() || !guard.getElseRegion().empty() ||
          !llvm::hasSingleElement(guard.thenBlock()->without_terminator()))
        return false;
      effect = &guard.thenBlock()->front();
    }
    bool write = effect->getName().stripDialect() == "private_write";
    if (!write && (guard || effect->getName().stripDialect() != "private_read"))
      return false;
    auto base = effect->getOperand(write ? 1 : 0);
    auto alloc = base.getDefiningOp<memref::AllocaOp>();
    if (!alloc || alloc.getType().getRank() != 1 || !alloc.getType().hasStaticShape()) return false;
    auto type = alloc.getType().getElementType();
    if (!(type.isF32() || type.isF64()) || (element && type != element)) return false;
    element = type;
    auto size = alloc.getType().getDimSize(0);
    Value index = effect->getOperands().back(), iv = f.getInductionVar();
    if (size == members && !guard && memberIndex(index, iv)) {
      if (!locals.contains(base)) {
        if (!write || llvm::any_of(base.getUsers(), [&](Operation *u) {
              return !outer->isProperAncestor(u);
            })) return false;
        locals[base] = locals.size();
      }
      snapshots.push_back(effect);
      return true;
    }
    if (size <= members || size % members || size > INT32_MAX) return false;
    if (auto sel = index.getDefiningOp<arith::SelectOp>()) {
      if (!guardedBy(sel.getCondition(), sel.getTrueValue(), size) ||
          getConstantIntValue(sel.getFalseValue()) != 0) return false;
      index = sel.getTrueValue();
    }
    if (guard && !guardedBy(guard.getCondition(), index, size)) return false;
    auto add = index.getDefiningOp<arith::AddIOp>();
    if (!add) return false;
    auto mul = add.getLhs().getDefiningOp<arith::MulIOp>();
    if (!mul || getConstantIntValue(mul.getRhs()) != size / members ||
        !memberIndex(mul.getLhs(), iv) || !f.isDefinedOutsideOfLoop(add.getRhs()))
      return false;
    fields[base].push_back({effect, add.getRhs(), iv, guard});
    return true;
  }

  bool check(int64_t registers) {
    auto parent = outer->getParentOfType<scf::ForOp>();
    auto rounds = trips(parent);
    if (!rounds || *rounds < 1 || *rounds > 16384 / lanes ||
        outer->hasAttr("kir.sequential_state") ||
        !llvm::equal(outer.getBody()->getTerminator()->getOperands(),
                     outer.getRegionIterArgs())) return false;
    unsigned sums = 0;
    for (auto &op : outer.getBody()->without_terminator()) {
      if (pointwise(op)) continue;
      auto f = dyn_cast<scf::ForOp>(op);
      auto count = trips(f);
      if (!count || *count <= 1 || *count > registers / lanes ||
          !llvm::isPowerOf2_64(*count) || (members && *count != members))
        return false;
      members = *count;
      if (f.getNumResults()) {
        if (!sumTerm(f) || (element && element != f.getResult(0).getType())) return false;
        element = f.getResult(0).getType();
        ++sums;
      }
      for (auto &nested : f.getBody()->without_terminator())
        if (!collect(f, nested)) return false;
    }
    if (!sums || fields.empty() || locals.empty()) return false;
    // Prove disjointness over the entire round below, even if a wider
    // element type requires several packets to execute that round.
    int64_t words = element.getIntOrFloatBitWidth() / 32;
    int64_t live = members * int64_t(8 + locals.size() + fields.size()) * words;
    packet = lanes;
    while (packet > 1 && packet > registers / live) packet /= 2;
    if (packet < 2) return false;
    // A member-vector temporary has no uses outside this packet. Each
    // instance has its own value, including across a later redefinition.
    // Persistent column sets must be pairwise disjoint at every round.
    Coordinates env{parent.getInductionVar(), outer.getInductionVar()};
    for (auto &[base, accesses] : fields) {
      int64_t cols = cast<MemRefType>(base.getType()).getDimSize(0) / members;
      for (int64_t r = 0; r < *rounds; ++r) {
        DenseMap<int64_t, int64_t> owners;
        for (int64_t k = 0; k < lanes; ++k) {
          env.values.clear();
          env.values[env.round] = r;
          env.values[env.lane] = k;
          for (auto &a : accesses) {
            auto column = env.eval(a.column);
            if (!column || *column < 0 || *column >= cols ||
                owners.try_emplace(*column, k).first->second != k) return false;
          }
        }
      }
    }
    return true;
  }
  // For a complete pair of reads followed by a complete pair of writes,
  // derive the register permutation from one round to the next. Check
  // every lane, all fields and the wraparound. A changing permutation,
  // partial cover or another effect keeps the ordinary memory schedule.
  void planExchange(int64_t registers) {
    auto round = dyn_cast<scf::ForOp>(outer->getParentOp());
    auto count = trips(round);
    if (!count || *count < 2 || round.getNumResults() || packet != lanes ||
        2 * lanes * members * (2 * int64_t(fields.size()) + 2) *
                (element.getIntOrFloatBitWidth() / 32) > registers)
      return;
    for (auto &op : round.getBody()->without_terminator())
      if (&op != outer && !pointwise(op)) return;
    Coordinates env{round.getInductionVar(), outer.getInductionVar()};
    SmallVector<int64_t> permutation;
    for (auto &[storage, ops] : fields) {
      if (cast<MemRefType>(storage.getType()).getDimSize(0) != 2 * lanes * members ||
          ops.size() != 4 || !ops[0].op->getNumResults() || !ops[1].op->getNumResults() ||
          ops[2].op->getNumResults() || ops[3].op->getNumResults())
        return;
      SmallVector<int64_t> previous;
      for (int64_t r = 0; r <= *count; ++r) {
        SmallVector<int64_t> incoming(2 * lanes), inverse(2 * lanes, -1);
        for (int64_t i = 0; i < lanes; ++i) {
          env.values.clear();
          env.values[env.round] = r % *count;
          env.values[env.lane] = i;
          for (int side = 0; side < 2; ++side) {
            auto src = env.eval(ops[side].column);
            auto dst = env.eval(ops[2 + side].column);
            if (!src || src != dst || *src < 0 || *src >= 2 * lanes || inverse[*src] != -1)
              return;
            inverse[*src] = i + lanes * side;
            incoming[i + lanes * side] = *src;
          }
        }
        if (r) {
          for (auto &column : incoming) column = previous[column];
          if (permutation.empty()) permutation = incoming;
          if (incoming != permutation) return;
        }
        previous = std::move(inverse);
      }
    }
    // A piecewise translation is cheap to synthesize from a lane ID.
    // Keep irregular permutation tables out of the register budget.
    unsigned discontinuities = 0;
    for (unsigned i = 1; i < permutation.size(); ++i)
      discontinuities += permutation[i] != permutation[i - 1] + 1;
    if (discontinuities > 4) return;
    Builder b(outer.getContext());
    int64_t slot = 0;
    for (auto &[base, accesses] : fields) {
      for (unsigned i = 0; i < accesses.size(); ++i) {
        SmallVector<int64_t> layout{slot + i % 2, *count};
        llvm::append_range(layout, permutation);
        accesses[i].op->setAttr(transition, b.getDenseI64ArrayAttr(layout));
      }
      slot += 2;
    }
  }

  void apply() {
    OpBuilder b(outer);
    outer->setAttr(panelShape, b.getDenseI64ArrayAttr(
        {packet, members, lanes, int64_t(element.getIntOrFloatBitWidth())}));
    for (Operation *op : snapshots) {
      Value base = op->getOperand(op->getNumResults() ? 0 : 1);
      op->setAttr(temporary, b.getI64IntegerAttr(locals.lookup(base)));
    }
    // Store recurrent columns contiguously. All other users of this fresh
    // allocation (including initialization and publication) use the same
    // bijection. The original algorithm's logical indexing is unchanged.
    for (auto &[base, accesses] : fields) {
      int64_t cols = cast<MemRefType>(base.getType()).getDimSize(0) / members;
      DenseSet<Operation *> handled;
      for (auto &a : accesses) {
        handled.insert(a.op);
        if (a.guard) {
          a.op->moveBefore(a.guard);
          a.guard.erase();
        }
        b.setInsertionPoint(a.op);
        auto loc = a.op->getLoc();
        auto stride = b.create<arith::ConstantIndexOp>(loc, members);
        auto start = b.create<arith::MulIOp>(loc, a.column, stride);
        auto next = b.create<arith::AddIOp>(loc, start, a.member);
        a.op->setOperand(a.op->getNumOperands() - 1, next);
      }
      for (Operation *use : llvm::to_vector(base.getUsers())) {
        if (handled.contains(use)) continue;
        if (packedInitialization(use, members, cols)) continue;
        b.setInsertionPoint(use);
        auto loc = use->getLoc();
        auto index = use->getOperands().back();
        if (auto guard = dyn_cast<scf::IfOp>(use->getParentOp());
            guard && index.getParentBlock() != use->getBlock())
          b.setInsertionPoint(guard);
        auto n = b.create<arith::ConstantIndexOp>(loc, cols);
        auto row = b.create<arith::DivUIOp>(loc, index, n);
        auto col = b.create<arith::RemUIOp>(loc, index, n);
        auto stride = b.create<arith::ConstantIndexOp>(loc, members);
        auto start = b.create<arith::MulIOp>(loc, col, stride);
        auto next = b.create<arith::AddIOp>(loc, start, row);
        use->setOperand(use->getNumOperands() - 1, next);
      }
    }
  }
};

struct ConvertPrivatePanel : OpConversionPattern<scf::ForOp> {
  ConvertPrivatePanel(MLIRContext *ctx, OwnerConversion &c)
      : OpConversionPattern(ctx, /*benefit=*/4), c(c) {}
  OwnerConversion &c;

  LogicalResult matchAndRewrite(scf::ForOp source, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto shape = source->getAttrOfType<DenseI64ArrayAttr>(panelShape);
    if (!shape) return failure();
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(source);
    auto lanes = shape[0], width = shape[1];
    llvm::SetVector<Value> captures;
    getUsedValuesDefinedAbove(source.getRegion(), captures);
    DenseMap<Value, Value> values;
    DenseMap<int64_t, Value> local;
    for (Value arg : captures) {
      if (isa<MemRefType, RankedTensorType>(arg.getType())) continue;
      auto v = rw.getRemappedValue(arg);
      if (isa<RankedTensorType>(v.getType()) && t.elem(v.getType()).isInteger(1))
        values[arg] = t.reduce(v, "max", 0);
      else
        values[arg] = c.materialize(rw, source.getLoc(), v, t.elem(v.getType()));
    }
    auto lift = [&](Value v, Type target) {
      auto ranked = dyn_cast<RankedTensorType>(v.getType());
      return t.like(v, target, ranked && ranked.getRank() == 1 ? 0 : -1);
    };
    auto calculate = [&](Operation &op) -> LogicalResult {
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        values[constant.getResult()] = t.constant(constant);
        return success();
      }
      if (!pointwise(op)) return failure();
      SmallVector<Value> args;
      ArrayRef<int64_t> dims;
      for (Value v : op.getOperands()) {
        Value value = values.lookup(v);
        // Enclosing SCF conversion can already have detached the source
        // block argument and remapped the uniform induction variable.
        if (!value && isa<BlockArgument>(v))
          value = rw.getRemappedValue(v);
        if (!value) return failure();
        args.push_back(value);
        if (auto shaped = dyn_cast<RankedTensorType>(value.getType()))
          if (shaped.getShape().size() > dims.size()) dims = shaped.getShape();
      }
      for (auto &arg : args) arg = lift(arg, t.shaped(dims, t.elem(arg.getType())));
      Type result = op.getResult(0).getType();
      if (result.isIndex()) result = t.b.getI64Type();
      values[op.getResult(0)] = buildTileElementwise(t, op, args, t.shaped(dims, result));
      return success();
    };
    auto coords = t.shaped({lanes, width}, t.b.getI64Type());
    Type element = shape[3] == 64 ? Type(t.b.getF64Type()) : Type(t.b.getF32Type());
    auto data = t.shaped({lanes, width}, element);
    auto mask = t.shaped({lanes, width}, t.b.getI1Type());
    auto live = t.like(t.reduce(t.active, "max", 0), mask);
    if (lanes < shape[2]) {
      auto packets = t.b.create<scf::ForOp>(t.loc, t.integer(0), t.integer(shape[2]),
                                            t.integer(lanes));
      packets->setAttr(t.symbol("runtime_range"), t.b.getUnitAttr());
      t.b.setInsertionPointToStart(packets.getBody());
      values[source.getInductionVar()] = t.stepped(packets.getInductionVar(), lanes);
    } else {
      values[source.getInductionVar()] = t.lanes(lanes);
    }
    Value member = t.like(t.lanes(width), coords, 1);
    for (Operation &op : source.getBody()->without_terminator()) {
      auto f = dyn_cast<scf::ForOp>(op);
      if (!f) {
        if (failed(calculate(op))) return failure();
        continue;
      }
      values[f.getInductionVar()] = member;
      auto term = sumTerm(f);
      if (f.getNumResults() && !term) return failure();
      for (Operation &nested : f.getBody()->without_terminator()) {
        if (term && &nested == f.getBody()->getTerminator()->getOperand(0).getDefiningOp())
          continue;
        auto guard = dyn_cast<scf::IfOp>(nested);
        Operation *effect = guard ? guardedOwnerEffect(guard) : &nested;
        if (!effect) return failure();
        if (!isa<memref::LoadOp, memref::StoreOp>(effect)) {
          if (failed(calculate(nested))) return failure();
          continue;
        }
        // Snapshot temporaries are fully assigned before use and never
        // escape the packet. The SSA value already spans both dimensions.
        if (auto slot = effect->getAttrOfType<IntegerAttr>(temporary)) {
          if (auto store = dyn_cast<memref::StoreOp>(effect))
            local[slot.getInt()] = lift(values.lookup(store.getValue()), data);
          else
            values[nested.getResult(0)] = local.lookup(slot.getInt());
          continue;
        }
        Value valid = live;
        if (guard)
          valid = t.b.create<arith::AndIOp>(t.loc, valid, lift(values.lookup(guard.getCondition()), mask));
        Value base = effect->getOperand(effect->getNumResults() ? 0 : 1);
        // The scratch array is linear but each index is already a panel
        // coordinate. A flattened gather forces a redistribution before
        // reducing a row and again before every dependent scatter.
        auto index = lift(values.lookup(effect->getOperands().back()), coords);
        auto addr = t.address(base, index, {-2});
        if (isa<memref::LoadOp>(effect)) {
          values[nested.getResult(0)] = t.read(base, addr, valid);
        } else {
          auto write = cast<memref::StoreOp>(effect);
          t.write(base, addr, lift(values.lookup(write.getValue()), data), valid);
        }
        if (auto layout = effect->getAttr(transition))
          std::prev(t.b.getInsertionPoint())->setAttr(transition, layout);
      }
      if (term)
        values[f.getResult(0)] = t.reduce(lift(values.lookup(term), data), "sum", 1);
    }
    rw.replaceOp(source, adaptor.getInitArgs());
    return success();
  }
};
} // namespace

// Keep a proven cyclic panel exchange local to its cooperating team.
// Only the pure arithmetic is cloned into the loop with a changed state
// signature. Initial reads and final writes use the same round-zero
// addresses, including the original validity predicate.
static void liftExchange(OwnerTiles &t, scf::ForOp loop) {
  auto rounds = trips(loop);
  if (loop.getNumResults() || !rounds || *rounds < 2) return;
  SmallVector<Operation *> reads, writes;
  SmallVector<int64_t> permutation;
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto tag = op.getAttrOfType<DenseI64ArrayAttr>(transition);
    if (!tag) {
      if (!isMemoryEffectFree(&op) || op.getNumRegions()) return;
      continue;
    }
    bool read = op.getNumResults() == 1;
    if (tag.size() < 4 || tag[0] < 0 || tag[0] > 63 || tag[1] != *rounds ||
        op.getNumOperands() != (read ? 3u : 4u)) return;
    auto &slots = read ? reads : writes;
    unsigned id = tag[0];
    if (id >= slots.size()) slots.resize(id + 1);
    if (slots[id]) return;
    slots[id] = &op;
    auto order = tag.asArrayRef().drop_front(2);
    if (permutation.empty()) llvm::append_range(permutation, order);
    if (!llvm::equal(permutation, order)) return;
  }
  if (reads.empty() || reads.size() % 2 || reads.size() != writes.size() ||
      llvm::is_contained(reads, nullptr) || llvm::is_contained(writes, nullptr)) return;
  auto panel = cast<RankedTensorType>(reads[0]->getResult(0).getType());
  int64_t n = panel.getDimSize(0), width = panel.getDimSize(1);
  if (int64_t(permutation.size()) != 2 * n) return;
  // Both the active-owner test and the optional outer predicate have
  // to be invariant and identical across all reads and writes.
  auto uniform = [&](auto &self, Value v) -> Value {
    if (loop.isDefinedOutsideOfLoop(v)) return v;
    auto *op = v.getDefiningOp();
    if (!op || op->getNumOperands() != 1) return {};
    auto name = op->getName().stripDialect();
    if (name != "tile_broadcast" && name != "tile_reduce") return {};
    return self(self, op->getOperand(0));
  };
  Value mask, ownerMask;
  for (auto zip : llvm::zip(reads, writes)) {
    for (auto *op : {std::get<0>(zip), std::get<1>(zip)}) {
      Value active = op->getOperands().back();
      Value owner;
      if (auto both = active.getDefiningOp<arith::AndIOp>()) {
        owner = uniform(uniform, both.getLhs());
        if (!owner) return;
        active = both.getRhs();
      }
      Value condition = uniform(uniform, active);
      if (!condition || (mask && (condition != mask || owner != ownerMask))) return;
      mask = condition;
      ownerMask = owner;
    }
  }
  DenseSet<Operation *> setup;
  auto need = [&](auto &self, Value v) -> bool {
    if (loop.isDefinedOutsideOfLoop(v) || v == loop.getInductionVar()) return true;
    auto *op = v.getDefiningOp();
    if (!op || op->hasAttr(transition)) return false;
    return !setup.insert(op).second ||
           llvm::all_of(op->getOperands(), [&](Value x) { return self(self, x); });
  };
  for (auto *op : reads)
    for (Value v : op->getOperands())
      if (!need(need, v)) return;

  auto &b = t.b;
  auto l = loop.getLoc();
  OpBuilder::InsertionGuard save(b);
  b.setInsertionPoint(loop);
  IRMapping initial;
  initial.map(loop.getInductionVar(), loop.getLowerBound());
  for (auto &op : loop.getBody()->without_terminator())
    if (setup.contains(&op) || llvm::is_contained(reads, &op))
      b.clone(op, initial);
  auto transpose = [&](Value v) {
    auto type = cast<RankedTensorType>(v.getType());
    auto target = t.shaped({type.getDimSize(1), type.getDimSize(0)}, type.getElementType());
    return t.op("transpose", v, target)->getResult(0);
  };
  // Interleave the two operands of each lane. A lane can then issue the
  // pair as a single packet, without exchanging two separated halves
  // of the panel before every arithmetic step.
  auto couple = [&](Value a, Value b) {
    Value pair = t.op("tile_cat",
        {t.reshapeTile(transpose(a), {width * n, 1}),
         t.reshapeTile(transpose(b), {width * n, 1})},
        t.shaped({width * n, 2}, panel.getElementType()))->getResult(0);
    return t.reshapeTile(pair, {width, 2 * n});
  };
  auto separate = [&](Value x, int64_t side) {
    auto part = t.op("tile_half", t.reshapeTile(x, {width * n, 2}),
                     t.shaped({width * n, 1}, panel.getElementType()),
                     {b.getNamedAttr("side", b.getI64IntegerAttr(side)),
                      b.getNamedAttr("width", b.getI64IntegerAttr(1))})->getResult(0);
    return transpose(t.reshapeTile(part, {width, n}));
  };
  SmallVector<Value> seed;
  for (unsigned i = 0; i < reads.size(); i += 2)
    seed.push_back(couple(initial.lookup(reads[i]->getResult(0)),
                          initial.lookup(reads[i + 1]->getResult(0))));
  Value lane = t.castElement(t.lanes(2 * n), b.getI32Type());
  auto splat = [&](int64_t k) {
    return t.like(b.create<arith::ConstantIntOp>(l, k, 32), lane.getType());
  };
  Value at;
  for (auto [i, src] : llvm::enumerate(permutation)) {
    if (i && src == permutation[i - 1] + 1) continue;
    Value next = b.create<arith::AddIOp>(l, lane, splat(src - int64_t(i)));
    if (i) {
      auto right = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::sge, lane, splat(i));
      next = b.create<arith::SelectOp>(l, right, next, at);
    }
    at = next;
  }
  // The proof numbers the two planes consecutively. Convert both the
  // domain and range of the bijection to the interleaved representation.
  at = t.reshapeTile(transpose(t.reshapeTile(at, {2, n})), {2 * n});
  auto member = b.create<arith::RemUIOp>(l, at, splat(n));
  auto plane = b.create<arith::DivUIOp>(l, at, splat(n));
  at = b.create<arith::AddIOp>(l, b.create<arith::MulIOp>(l, member, splat(2)), plane);
  auto indices = t.like(at, t.shaped({width, 2 * n}, b.getI32Type()), 1);
  auto carried = b.create<scf::ForOp>(l, loop.getLowerBound(), loop.getUpperBound(),
                                      loop.getStep(), seed);
  carried->setAttr(t.symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(carried.getBody());
  IRMapping body;
  body.map(loop.getInductionVar(), carried.getInductionVar());
  for (auto [i, read] : llvm::enumerate(reads))
    body.map(read->getResult(0), separate(carried.getRegionIterArgs()[i / 2], i % 2));
  for (auto &op : loop.getBody()->without_terminator())
    if (!op.hasAttr(transition)) b.clone(op, body);
  SmallVector<Value> updated;
  for (unsigned i = 0; i < writes.size(); i += 2) {
    auto pair = couple(body.lookupOrDefault(writes[i]->getOperand(2)),
                       body.lookupOrDefault(writes[i + 1]->getOperand(2)));
    updated.push_back(t.tileGather(pair, indices, 1));
  }
  b.create<scf::YieldOp>(l, updated);
  b.setInsertionPointAfter(carried);
  for (auto [i, read] : llvm::enumerate(reads)) {
    auto *load = initial.lookup(read->getResult(0)).getDefiningOp();
    t.write(load->getOperand(0), load->getOperand(1),
            separate(carried.getResult(i / 2), i % 2), load->getOperand(2));
  }
  loop.erase();
}

void promotePanelExchanges(OwnerTiles &t) {
  if (!t.access.nativeTileGather) return;
  llvm::SetVector<Operation *> candidates;
  t.program->walk([&](Operation *op) {
    if (op->hasAttr(transition) && isa<scf::ForOp>(op->getParentOp()))
      candidates.insert(op->getParentOp());
  });
  for (auto *op : candidates)
    liftExchange(t, cast<scf::ForOp>(op));
  if (!candidates.empty())
    t.program->walk([](Operation *op) { op->removeAttr(transition); });
}

void planPrivatePanels(func::FuncOp fn, Operation &space, const OwnerMachine &machine) {
  space.walk([](Operation *op) { op->removeAttr(transition); });
  if (fn->hasAttr("kir.strict_numerics") || machine.residentRegisters <= 0 ||
      space.getRegion(0).front().getOps<memref::AllocaOp>().empty()) return;
  DenseSet<Value> packed;
  space.walk([&](scf::ForOp loop) {
    loop->removeAttr(panelShape);
    auto n = trips(loop);
    if (!n || *n < 2 || *n > machine.warpSize || !llvm::isPowerOf2_64(*n))
      return;
    PrivatePanel plan{loop, *n};
    if (!plan.check(machine.residentRegisters) ||
        llvm::any_of(plan.fields, [&](auto &p) { return packed.contains(p.first); }))
      return;
    for (auto &p : plan.fields) packed.insert(p.first);
    if (machine.nativeTileGather)
      plan.planExchange(machine.residentRegisters);
    plan.apply();
  });
}

void populatePrivatePanelConversion(RewritePatternSet &patterns, OwnerConversion &c) {
  patterns.add<ConvertPrivatePanel>(patterns.getContext(), c);
}
} // namespace intentdsl::block
