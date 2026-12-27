#include "StripProjection.h"
#include "OwnerConversion.h"
#include "OwnerPredication.h"
#include "IndexedCarries.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/Support/SaveAndRestore.h"

namespace intentdsl::block {
namespace {
constexpr StringLiteral fused = "block.column_publication";

static bool scalarOp(Operation &op) {
  return op.getNumResults() == 1 && op.getResult(0).getType().isIntOrIndexOrFloat() &&
         (isa<arith::ConstantOp>(op) ||
          (op.hasTrait<OpTrait::Elementwise>() && isPure(&op)));
}

static Value contribution(scf::ForOp loop) {
  if (loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat())) return {};
  auto add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  auto carry = loop.getRegionIterArgs()[0];
  if (!add || !carry.hasOneUse() || !add.getResult().hasOneUse() ||
      !shared::isReorderableSum(add, loop)) return {};
  if (add.getLhs() == carry) return add.getRhs();
  if (add.getRhs() == carry) return add.getLhs();
  return {};
}

static bool unitRange(scf::ForOp loop, int64_t n) {
  return !loop.getNumResults() && !loop->hasAttr("kir.sequential_state") &&
         getConstantIntValue(loop.getLowerBound()) == 0 &&
         getConstantIntValue(loop.getUpperBound()) == n &&
         getConstantIntValue(loop.getStep()) == 1;
}

static int64_t columnWidth(int64_t m, int64_t n, const OwnerMachine &machine) {
  // At most two full data panels live across the reduction. Row-side
  // expressions are vectors, not repeated rectangular fields.
  int64_t limit = machine.residentRegisters / (2 * m);
  return std::min<int64_t>(llvm::PowerOf2Ceil(n),
                           llvm::bit_floor<uint64_t>(std::min(limit, machine.warpSize)));
}

static Value inactivePrefix(scf::ForOp columns, scf::ForOp publish);

// When the author has already nested a projected reduction and an
// update under the same free coordinate, there is no column temporary
// to fuse. Prove that each packet can retain and update its own source
// cells, then use the same contraction and publication as the fused form.
static void explicitColumns(func::FuncOp fn, scf::ForOp columns, const CallFacts &facts,
                            const OwnerMachine &machine) {
  auto n = getConstantIntValue(columns.getUpperBound());
  if (!n || *n < 2 || *n > INT32_MAX || !unitRange(columns, *n) ||
      !columns->getParentOfType<scf::ForOp>()) return;
  auto inner = columns.getBody()->getOps<scf::ForOp>();
  if (!llvm::hasNItems(inner, 2)) return;
  auto fold = *inner.begin(), update = *std::next(inner.begin());
  auto m = getConstantIntValue(fold.getUpperBound());
  if (!m || *m < machine.warpSize || *m > machine.residentRegisters / 4 ||
      !llvm::isPowerOf2_64(*m) || getConstantIntValue(fold.getStep()) != 1 ||
      getConstantIntValue(fold.getLowerBound()) != 0 || !contribution(fold) ||
      !unitRange(update, *m) || update.getBody()->without_terminator().empty()) return;
  auto store = dyn_cast<memref::StoreOp>(update.getBody()->getTerminator()->getPrevNode());
  Value col = columns.getInductionVar();
  if (!store || !store.getValue().getType().isF32() ||
      !llvm::equal(store.getIndices(), ValueRange{update.getInductionVar(), col})) return;
  auto matrix = dyn_cast<BlockArgument>(store.getMemRef());
  if (!matrix || matrix.getOwner() != &fn.front() ||
      !injectiveSliceLayout(fn, matrix, &facts) ||
      fn.getArgAttr(matrix.getArgNumber(), "kir.indexing")) return;
  auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(matrix.getArgNumber(), "block.shape");
  if (!dims || dims.size() != 2 || dims[0] != *m || dims[1] != *n) return;
  bool projected = false;
  for (auto loop : {columns, fold, update}) {
    for (auto &op : loop.getBody()->without_terminator()) {
      if (&op == fold || &op == update || &op == store || scalarOp(op)) continue;
      if (loop == columns) return;
      if (op.getName().stripDialect() == "private_read") {
        if (!op.getOperand(0).getDefiningOp<memref::AllocaOp>() ||
            !op.getResult(0).getType().isF32()) return;
        // Only row and scalar captures may be hoisted out of a packet.
        SmallVector<Value> inputs{op.getOperand(1)};
        DenseSet<Value> seen;
        while (!inputs.empty()) {
          auto v = inputs.pop_back_val();
          if (!seen.insert(v).second || columns.isDefinedOutsideOfLoop(v) ||
              v == loop.getInductionVar()) continue;
          auto *def = v.getDefiningOp();
          if (!def || !scalarOp(*def)) return;
          llvm::append_range(inputs, def->getOperands());
        }
        continue;
      }
      auto read = dyn_cast<memref::LoadOp>(op);
      if (!read || read.getMemRef() != matrix ||
          !llvm::equal(read.getIndices(), ValueRange{loop.getInductionVar(), col})) return;
      projected |= loop == fold;
    }
  }
  int64_t width = columnWidth(*m, *n, machine);
  if (projected && width > 1) {
    auto low = inactivePrefix(columns, update);
    bool skip = low && columns.isDefinedOutsideOfLoop(low);
    columns->setAttr(fused, Builder(fn).getDenseI64ArrayAttr({*m, *n, width, skip}));
  }
}

// A temporary holding one sum per column can be replaced by an SSA
// edge when its sole use updates that column pointwise. Check the
// original view indices and the complete lifetime before interchanging
// the publication loops. The surrounding recurrence remains sequential.
static void fuseColumns(func::FuncOp fn, scf::ForOp columns, const CallFacts &facts,
                        const OwnerMachine &machine) {
  if (!columns->getParentOfType<scf::ForOp>()) return;
  auto n = getConstantIntValue(columns.getUpperBound());
  if (!n || *n < 2 || *n > INT32_MAX || !unitRange(columns, *n)) return;
  auto inner = columns.getBody()->getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(inner)) return;
  auto fold = *inner.begin();
  auto m = getConstantIntValue(fold.getUpperBound());
  if (!m || *m < machine.warpSize || *m > machine.residentRegisters / 4 ||
      !llvm::isPowerOf2_64(*m) || getConstantIntValue(fold.getStep()) != 1 ||
      getConstantIntValue(fold.getLowerBound()) != 0 ||
      !contribution(fold) || !fold.getResult(0).hasOneUse()) return;
  auto *assignment = *fold.getResult(0).getUsers().begin();
  if (assignment->getName().stripDialect() != "private_write" ||
      assignment->getBlock() != columns.getBody() ||
      assignment->getOperand(2) != columns.getInductionVar()) return;
  auto slot = assignment->getOperand(1);
  auto alloc = slot.getDefiningOp<memref::AllocaOp>();
  if (!alloc || alloc.getType().getDimSize(0) != *n ||
      !llvm::hasNItems(slot.getUses(), 2)) return;
  auto *next = columns->getNextNode();
  while (next && scalarOp(*next)) next = next->getNextNode();
  auto rows = dyn_cast_or_null<scf::ForOp>(next);
  if (!rows || !unitRange(rows, *m)) return;
  auto members = rows.getBody()->getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(members)) return;
  auto update = *members.begin();
  if (!unitRange(update, *n)) return;
  auto stores = update.getBody()->getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores)) return;
  auto store = *stores.begin();
  auto matrix = dyn_cast<BlockArgument>(store.getMemRef());
  if (!matrix || matrix.getOwner() != &fn.front() ||
      !store.getValue().getType().isF32() ||
      !injectiveSliceLayout(fn, matrix, &facts) ||
      !llvm::equal(store.getIndices(), ValueRange{rows.getInductionVar(), update.getInductionVar()}) ||
      store->getNextNode() != update.getBody()->getTerminator()) return;
  auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(matrix.getArgNumber(), "block.shape");
  if (!dims || dims.size() != 2 || dims[0] != *m || dims[1] != *n ||
      fn.getArgAttr(matrix.getArgNumber(), "kir.indexing")) return;
  Operation *consumption = nullptr;
  bool projected = false;
  for (auto loop : {columns, fold, rows, update}) {
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (&op == fold || &op == update || &op == store || &op == assignment || scalarOp(op))
        continue;
      if (op.getName().stripDialect() == "private_read") {
        if (op.getOperand(0) == slot) {
          Value pos = op.getOperand(1);
          if (auto add = pos.getDefiningOp<arith::AddIOp>())
            if (getConstantIntValue(add.getRhs()) == 0) pos = add.getLhs();
          if (loop != update || pos != update.getInductionVar()) return;
          consumption = &op;
        } else if (!op.getOperand(0).getDefiningOp<memref::AllocaOp>() ||
                   !op.getResult(0).getType().isF32())
          return;
        continue;
      }
      auto read = dyn_cast<memref::LoadOp>(op);
      if (!read || read.getMemRef() != matrix || (loop != fold && loop != update))
        return;
      auto r = loop == fold ? fold.getInductionVar() : rows.getInductionVar();
      auto c = loop == fold ? columns.getInductionVar() : update.getInductionVar();
      if (!llvm::equal(read.getIndices(), ValueRange{r, c})) return;
      projected |= loop == fold;
    }
  }
  if (!projected || !consumption) return;
  int64_t width = columnWidth(*m, *n, machine);
  if (width < 2) return;
  columns->moveBefore(rows);
  consumption->getResult(0).replaceAllUsesWith(fold.getResult(0));
  consumption->erase();
  assignment->erase();
  alloc.erase();
  update.getInductionVar().replaceAllUsesWith(columns.getInductionVar());
  auto &body = rows.getBody()->getOperations();
  auto &nested = update.getBody()->getOperations();
  body.splice(update->getIterator(), nested, nested.begin(), std::prev(nested.end()));
  update.erase();
  rows->moveBefore(columns.getBody()->getTerminator());
  auto low = inactivePrefix(columns, rows);
  bool skip = low && columns.isDefinedOutsideOfLoop(low);
  columns->setAttr(fused, Builder(fn).getDenseI64ArrayAttr({*m, *n, width, skip}));
}

// Skip complete packets below an invariant publication guard. The
// boundary packet still executes the author's elementwise selection.
static Value inactivePrefix(scf::ForOp columns, scf::ForOp publish) {
  memref::StoreOp store;
  publish.walk([&](memref::StoreOp op) { store = op; });
  if (!store) return {};
  // Each non-identity arm must require column >= the same invariant.
  // A conjunct may further restrict a row or a diagonal. Do not infer
  // the lower bound through disjunctions. Prove loop invariance during
  // planning only: conversion may have detached the original enclosing
  // block while the scalar is still present in the remapping table.
  Value column = columns.getInductionVar(), bound;
  auto requiresColumn = [&](Value test) {
    SmallVector<Value> pending{test};
    DenseSet<Value> seen;
    while (!pending.empty()) {
      auto term = pending.pop_back_val();
      if (!seen.insert(term).second) continue;
      if (auto both = term.getDefiningOp<arith::AndIOp>()) {
        llvm::append_range(pending, both->getOperands());
        continue;
      }
      auto cmp = term.getDefiningOp<arith::CmpIOp>();
      if (!cmp || (cmp.getLhs() != column && cmp.getRhs() != column)) continue;
      bool left = cmp.getLhs() == column;
      Value other = left ? cmp.getRhs() : cmp.getLhs();
      auto p = cmp.getPredicate();
      if (bound && bound != other) continue;
      using P = arith::CmpIPredicate;
      if (p == P::eq || (left ? p == P::sgt || p == P::sge : p == P::slt || p == P::sle)) {
        bound = other;
        return true;
      }
    }
    return false;
  };
  Value fallback = store.getValue();
  while (auto select = fallback.getDefiningOp<arith::SelectOp>()) {
    if (!requiresColumn(select.getCondition())) return {};
    fallback = select.getFalseValue();
  }
  if (!bound) return {};
  auto *source = fallback.getDefiningOp();
  if (!source) return {};
  if (auto guard = dyn_cast<scf::IfOp>(source)) source = guardedOwnerEffect(guard);
  auto old = dyn_cast_or_null<memref::LoadOp>(source);
  if (!old || old.getMemRef() != store.getMemRef() ||
      !llvm::equal(old.getIndices(), store.getIndices())) return {};
  return bound;
}

struct ConvertColumnUpdate : OpConversionPattern<scf::ForOp> {
  ConvertColumnUpdate(MLIRContext *ctx, OwnerConversion &c)
      : OpConversionPattern(ctx, /*benefit=*/4), c(c) {}
  OwnerConversion &c;
  LogicalResult matchAndRewrite(scf::ForOp source, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    auto size = source->getAttrOfType<DenseI64ArrayAttr>(fused);
    if (!size) return failure();
    auto &t = c.tiles;
    auto loops = source.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasNItems(loops, 2)) return failure();
    auto fold = *loops.begin(), publish = *std::next(loops.begin());
    auto term = contribution(fold);
    auto height = size[0], n = size[1], width = size[2];
    if (!term || !unitRange(publish, height) ||
        getConstantIntValue(fold.getUpperBound()) != height) return failure();
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(source);
    llvm::SetVector<Value> captures;
    getUsedValuesDefinedAbove(source.getRegion(), captures);
    DenseMap<Value, Fragment> values;
    for (Value arg : captures) {
      if (isa<MemRefType>(arg.getType())) continue;
      Value v = rw.getRemappedValue(arg);
      if (isa<RankedTensorType>(v.getType()) && t.elem(v.getType()).isInteger(1))
        v = t.reduce(v, "max", 0);
      else
        v = c.materialize(rw, source.getLoc(), v, t.elem(v.getType()));
      values[arg] = {v, Axis::Scalar};
    }
    auto get = [&](Value v) -> Fragment {
      auto it = values.find(v);
      if (it != values.end()) return it->second;
      return {rw.getRemappedValue(v), Axis::Scalar};
    };
    auto capture = [&](Value v) { return get(v).value; };
    Value live = t.reduce(t.active, "max", 0);
    llvm::SaveAndRestore<int64_t> physical(t.rows, height);
    StripProjection s{t, capture, width, {}, {}, false};
    auto row = t.lanes(height);
    Value begin = t.integer(0);
    if (auto prefix = inactivePrefix(source, publish); prefix && size.size() > 3 && size[3]) {
      auto lower = capture(prefix);
      if (isa<ShapedType>(lower.getType()))
        lower = c.materialize(rw, source.getLoc(), lower, t.b.getI64Type());
      Value low = t.b.create<arith::MaxSIOp>(t.loc, begin, lower);
      low = t.b.create<arith::MinSIOp>(t.loc, low, t.integer(n));
      auto offset = t.b.create<arith::DivSIOp>(t.loc, low, t.integer(width));
      begin = t.b.create<arith::MulIOp>(t.loc, offset, t.integer(width));
    }
    auto tiles = t.b.create<scf::ForOp>(t.loc, begin, t.integer(n), t.integer(width));
    tiles->setAttr(t.symbol("runtime_range"), t.b.getUnitAttr());
    t.b.setInsertionPointToStart(tiles.getBody());
    Value col = t.stepped(tiles.getInductionVar(), width);
    values[source.getInductionVar()] = {col, Axis::Member};
    values[fold.getInductionVar()] = values[publish.getInductionVar()] = {row, Axis::Owner};
    Value valid = t.like(live, s.type(Axis::Member, t.b.getI1Type()));
    if (n % width) {
      auto tail = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::slt, col,
                                           t.like(t.integer(n), col.getType()));
      valid = t.b.create<arith::AndIOp>(t.loc, valid, tail);
    }
    Value mask = s.expand({valid, Axis::Member}, Axis::Both);
    Value original, address;
    auto point = [&](Operation &op) -> LogicalResult {
      auto guard = dyn_cast<scf::IfOp>(op);
      Operation *access = guard ? guardedOwnerEffect(guard) : &op;
      if (!access) return failure();
      if (auto read = dyn_cast<memref::LoadOp>(access)) {
        // No write to this matrix precedes the publication in the
        // projected region. All column addresses were checked on views.
        if (read.getIndices().size() == 2) {
          if (!original) {
            address = t.address(read.getMemRef(), {row, col}, {0, 1});
            original = t.read(read.getMemRef(), address, mask);
          }
          Value value = original;
          if (guard) {
            auto pred = s.expand(get(guard.getCondition()), Axis::Both);
            value = t.select(pred, original, t.like(t.scalar(0), original.getType()));
          }
          values[op.getResult(0)] = {value, Axis::Both};
        } else {
          auto coord = get(read.getIndices()[0]);
          if (coord.axis != Axis::Owner && coord.axis != Axis::Scalar) return failure();
          OpBuilder::InsertionGuard setup(t.b);
          t.b.setInsertionPoint(tiles);
          Value select = live;
          if (guard) {
            auto predicate = get(guard.getCondition());
            if (predicate.axis != Axis::Scalar) return failure();
            select = t.b.create<arith::AndIOp>(t.loc, select, predicate.value);
          }
          auto addr = t.address(read.getMemRef(), coord.value, {coord.axis == Axis::Scalar ? -1 : 0});
          auto active = t.like(select, s.type(coord.axis, t.b.getI1Type()));
          values[op.getResult(0)] = {t.read(read.getMemRef(), addr, active), coord.axis};
        }
        return success();
      }
      if (auto write = dyn_cast<memref::StoreOp>(access)) {
        if (!address) return failure();
        Value active = mask;
        if (guard)
          active = t.b.create<arith::AndIOp>(t.loc, active,
                         s.expand(get(guard.getCondition()), Axis::Both));
        t.write(write.getMemRef(), address, s.expand(get(write.getValue()), Axis::Both), active);
        return success();
      }
      if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
        OpBuilder::InsertionGuard setup(t.b);
        t.b.setInsertionPoint(tiles);
        values[op.getResult(0)] = {t.constant(cst), Axis::Scalar};
        return success();
      }
      if (!scalarOp(op)) return failure();
      Axis axis = Axis::Scalar;
      auto args = llvm::map_to_vector(op.getOperands(), get);
      for (auto v : args) axis = s.join(axis, v.axis);
      OpBuilder::InsertionGuard setup(t.b);
      if (axis == Axis::Scalar || axis == Axis::Owner) t.b.setInsertionPoint(tiles);
      auto operands = llvm::map_to_vector(args, [&](Fragment a) { return s.expand(a, axis); });
      auto type = s.type(axis, op.getResult(0).getType());
      values[op.getResult(0)] = {buildTileElementwise(t, op, operands, type), axis};
      return success();
    };
    for (auto &op : source.getBody()->without_terminator()) {
      auto loop = dyn_cast<scf::ForOp>(op);
      if (!loop) {
        if (failed(point(op))) return failure();
        continue;
      }
      for (auto &member : loop.getBody()->without_terminator()) {
        if (loop == fold && &member == fold.getBody()->getTerminator()->getOperand(0).getDefiningOp())
          continue;
        if (failed(point(member))) return failure();
      }
      if (loop == fold) {
        Value data = s.expand(get(term), Axis::Both);
        if (getConstantIntValue(fold.getLowerBound()) != 0) {
          auto lower = get(fold.getLowerBound());
          auto active = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::sge,
              s.expand({row, Axis::Owner}, Axis::Both), s.expand(lower, Axis::Both));
          data = t.select(active, data, t.like(t.scalar(0), data.getType()));
        }
        values[fold.getResult(0)] = {t.reduce(data, "sum", 0), Axis::Member};
      }
    }
    auto prior = t.program->getAttrOfType<DenseI64ArrayAttr>("block.reduction_panel");
    if (!prior || prior[0] * prior[1] < height * width)
      t.program->setAttr("block.reduction_panel", t.b.getDenseI64ArrayAttr({height, width}));
    rw.eraseOp(source);
    return success();
  }
};
} // namespace

void planColumnUpdates(func::FuncOp fn, Operation &space,
                       const compiler::TargetProfile &profile) {
  auto *machine = profile.services.get<OwnerMachine>();
  auto *facts = profile.services.get<CallFacts>();
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  auto width = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!machine || !facts || !owners || !width || owners.getInt() != 1 ||
      width.getInt() != 1 || fn->hasAttr("kir.strict_numerics") ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      space.getRegion(0).front().getOps<memref::AllocaOp>().empty())
    return;
  SmallVector<scf::ForOp> candidates;
  space.walk([&](scf::ForOp loop) {
    loop->removeAttr(fused);
    explicitColumns(fn, loop, *facts, *machine);
    if (llvm::any_of(loop.getBody()->without_terminator(), [](Operation &op) {
          return op.getName().stripDialect() == "private_write";
        })) candidates.push_back(loop);
  });
  for (auto loop : candidates) fuseColumns(fn, loop, *facts, *machine);
}

void populateColumnUpdateConversion(RewritePatternSet &patterns, OwnerConversion &c) {
  patterns.add<ConvertColumnUpdate>(patterns.getContext(), c);
}
} // namespace intentdsl::block
