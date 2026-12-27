#include "OwnerConversion.h"
#include "OwnerPredication.h"
#include "IndexedCarries.h"
#include "StripProjection.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/structured/shared/analysis/PrivateSweep.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/Support/SaveAndRestore.h"

namespace intentdsl::block {
namespace {
constexpr StringLiteral sweepWidth = "block.sweep_width";
constexpr StringLiteral guardedSweep = "block.guarded_sweep";
constexpr StringLiteral suffixSweep = "block.suffix_sweep";
constexpr StringLiteral denseUpdate = "block.dense_update";
constexpr StringLiteral suffixCapacity = "block.suffix_capacity";

// A row-selected identity map writes A[i,j] = pred(i) ? v(i,j) : A[i,j].
// Snapshot reads have already been placed. Only exact self-reads and
// read-only private sources may cross the removed identity publications.
static void projectSelectedRows(func::FuncOp fn, scf::ForOp rows,
                                const CallFacts *facts) {
  auto nested = rows.getBody()->getOps<scf::ForOp>();
  auto height = getConstantIntValue(rows.getUpperBound());
  if (!height || *height < 2 || *height > INT32_MAX || rows.getNumResults() ||
      !rows->getParentOfType<scf::ForOp>() || rows->hasAttr("unsignedCmp") ||
      getConstantIntValue(rows.getLowerBound()) != 0 ||
      getConstantIntValue(rows.getStep()) != 1 || !llvm::hasSingleElement(nested))
    return;
  auto cols = *nested.begin();
  if (cols.getNumResults() || !rows.isDefinedOutsideOfLoop(cols.getUpperBound()) ||
      getConstantIntValue(cols.getLowerBound()) != 0 ||
      getConstantIntValue(cols.getStep()) != 1 ||
      cols.getBody()->without_terminator().empty()) return;
  auto store = dyn_cast<memref::StoreOp>(cols.getBody()->getTerminator()->getPrevNode());
  auto row = rows.getInductionVar(), col = cols.getInductionVar();
  if (!store || !llvm::equal(store.getIndices(), ValueRange{row, col})) return;
  auto view = dyn_cast<BlockArgument>(store.getMemRef());
  if (!view || view.getOwner() != &fn.front() || !injectiveSliceLayout(fn, view, facts))
    return;

  for (Block *body : {rows.getBody(), cols.getBody()}) {
    for (Operation &op : body->without_terminator()) {
      if (&op == store || &op == cols) continue;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (load.getMemRef() != view || !llvm::equal(load.getIndices(), store.getIndices()))
          return;
      } else if (auto read = dyn_cast<kir::OwnerPrivateAccess>(op)) {
        if (read.isPrivateWrite() || !read.getPrivateBuffer().getDefiningOp<memref::AllocaOp>())
          return;
      } else if (op.getNumRegions() || !isMemoryEffectFree(&op)) return;
    }
  }

  SmallVector<std::pair<Value, Value>> choices;
  Value value = store.getValue();
  auto isOld = [&](Value v) {
    auto old = v.getDefiningOp<memref::LoadOp>();
    return old && old.getMemRef() == view && llvm::equal(old.getIndices(), store.getIndices());
  };
  while (auto select = value.getDefiningOp<arith::SelectOp>()) {
    auto pred = select.getCondition().getDefiningOp<arith::CmpIOp>();
    // Clip a lower guard on just the row axis. Keep the exact predicate
    // for the column mask and for any other uses of the condition.
    if (!pred && choices.empty() && isOld(select.getFalseValue())) {
      auto both = select.getCondition().getDefiningOp<arith::AndIOp>();
      if (both)
        for (auto part : both->getOperands())
          if (auto cmp = part.getDefiningOp<arith::CmpIOp>(); cmp && cmp.getLhs() == row)
            pred = cmp;
    }
    if (!pred || pred.getLhs() != row || !rows.isDefinedOutsideOfLoop(pred.getRhs())) return;
    if (pred.getPredicate() != arith::CmpIPredicate::eq) {
      if (!choices.empty() || !isOld(select.getFalseValue())) return;
      bool strict = pred.getPredicate() == arith::CmpIPredicate::sgt;
      if (!strict && pred.getPredicate() != arith::CmpIPredicate::sge) return;
      OpBuilder b(rows);
      auto l = rows.getLoc();
      Value start = pred.getRhs();
      // Clamp before incrementing to keep even INT_MAX defined.
      if (strict) {
        auto cap = b.create<arith::ConstantIndexOp>(l, *height - 1);
        start = b.create<arith::MinSIOp>(l, start, cap);
        start = b.create<arith::AddIOp>(l, start, rows.getStep());
      }
      rows.setLowerBound(b.create<arith::MaxSIOp>(l, start, rows.getLowerBound()));
      rows->setAttr("block.clipped_rows", b.getUnitAttr());
      // All reads of the destination above use the current cell, with
      // no intervening write. The arithmetic and the inactive arm may
      // have requested it separately. Give the packet cost model the
      // same number of memory streams that the device will actually see.
      memref::LoadOp first;
      for (auto load : llvm::make_early_inc_range(cols.getBody()->getOps<memref::LoadOp>())) {
        if (!first) first = load;
        else if (first->getAttrDictionary() == load->getAttrDictionary()) {
          load.getResult().replaceAllUsesWith(first);
          load.erase();
        }
      }
      return;
    }
    // A conjunction is not an exact equality selector.
    if (select.getCondition() != pred.getResult()) return;
    choices.emplace_back(pred.getRhs(), select.getTrueValue());
    value = select.getFalseValue();
  }
  if (choices.empty() || choices.size() >= uint64_t(*height) || !isOld(value)) return;

  // Clone only the selected dataflow. Guards retain the priority of
  // nested selects when two selectors coincide or lie outside the domain.
  SmallVector<Value> prior;
  for (auto [key, result] : choices) {
    OpBuilder b(rows);
    auto l = rows.getLoc();
    Value take = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key, rows.getUpperBound());
    for (Value excluded : prior) {
      auto distinct = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ne, key, excluded);
      take = b.create<arith::AndIOp>(l, take, distinct);
    }
    prior.push_back(key);
    auto guard = b.create<scf::IfOp>(l, take, false);
    b.setInsertionPoint(guard.thenYield());
    auto stripe = b.create<scf::ForOp>(l, rows.getLowerBound(), cols.getUpperBound(), rows.getStep());
    b.setInsertionPointToStart(stripe.getBody());
    IRMapping mapping;
    mapping.map(row, key);
    mapping.map(col, stripe.getInductionVar());
    auto copy = [&](auto &self, Value v) -> Value {
      if (auto mapped = mapping.lookupOrNull(v)) return mapped;
      if (rows.isDefinedOutsideOfLoop(v)) return v;
      auto *op = v.getDefiningOp();
      for (Value input : op->getOperands()) self(self, input);
      b.clone(*op, mapping);
      return mapping.lookup(v);
    };
    b.create<memref::StoreOp>(l, copy(copy, result), view, ValueRange{key, stripe.getInductionVar()});
  }
  rows.erase();
}

// A selected identity arm on the publication address is a predicate on
// the update. Expose it before scheduling. Only speculate away arithmetic
// and plain reads, with no other effect or observable loop result.
static void exposeIdentityArm(scf::ForOp loop) {
  auto *body = loop.getBody();
  if (loop.getNumResults() || body->without_terminator().empty() ||
      !loop->getParentOfType<scf::ForOp>()) return;
  auto write = dyn_cast<memref::StoreOp>(body->getTerminator()->getPrevNode());
  if (!write || write.getIndices().size() != 2 ||
      write.getIndices().front() != loop.getInductionVar()) return;
  auto select = write.getValue().getDefiningOp<arith::SelectOp>();
  if (!select || !select->hasOneUse() || select->getBlock() != body) return;
  auto old = select.getFalseValue().getDefiningOp<memref::LoadOp>();
  auto pred = select.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!old || !old->hasOneUse() || old->getBlock() != body ||
      old.getMemRef() != write.getMemRef() ||
      !llvm::equal(old.getIndices(), write.getIndices()) || !pred ||
      pred->getBlock() != body || pred.getLhs() != loop.getInductionVar() ||
      pred.getRhs() != write.getIndices().back() ||
      !loop.isDefinedOutsideOfLoop(pred.getRhs())) return;
  auto folds = body->getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(folds)) return;
  auto dot = *folds.begin();
  auto allowed = [](Operation &op) {
    auto access = dyn_cast<kir::OwnerPrivateAccess>(op);
    return isa<memref::LoadOp>(op) ||
           (access && !access.isPrivateWrite()) || shared::isLocalArithmetic(op);
  };
  for (auto &op : body->without_terminator())
    if (&op != dot && &op != write && !allowed(op)) return;
  if (!llvm::all_of(dot.getBody()->without_terminator(), allowed)) return;
  auto value = select.getTrueValue();
  write->setOperand(0, value);
  select.erase();
  old.erase();
  pred->moveBefore(body, body->begin());
  OpBuilder b(pred);
  b.setInsertionPointAfter(pred);
  auto branch = b.create<scf::IfOp>(write.getLoc(), pred, false);
  while (branch->getNextNode() != body->getTerminator())
    branch->getNextNode()->moveBefore(branch.thenYield());
}

// A pivot stream is shared across the packet. Reserve room for the
// varying input rows, reductions, coordinates, and live fixed vectors.
static int64_t projectionWidth(const OwnerMachine &machine, int64_t size, int64_t rows,
                               unsigned inputs, unsigned matrixInputs, unsigned fixedRows) {
  int64_t fixed = size * fixedRows;
  int64_t perRow = size * (matrixInputs + 1) + inputs + 4;
  if (fixed >= machine.residentRegisters || !matrixInputs) return 0;
  int64_t cap = std::min(machine.warpSize, (machine.residentRegisters - fixed) / perRow);
  int64_t packet = 1;
  while (packet * 2 <= cap && rows % (packet * 2) == 0) packet *= 2;
  return packet;
}

// A sweep starting at pivot+1 may read its pivot and its own row and
// publish a single coefficient back to the current row. Check offsets
// while private storage still has a distinct identity. The original
// dynamic lower bound masks the last packet after projection.
static int64_t privateProjectionWidth(scf::ForOp outer, const OwnerMachine &machine) {
  auto parent = outer->getParentOfType<scf::ForOp>();
  auto n = getConstantIntValue(outer.getUpperBound());
  auto lo = outer.getLowerBound().getDefiningOp<arith::AddIOp>();
  auto folds = outer.getBody()->getOps<scf::ForOp>();
  if (!parent || !n || *n <= 1 || *n > INT32_MAX || !lo ||
      getConstantIntValue(lo.getRhs()) != 1 || lo.getLhs() != parent.getInductionVar() ||
      getConstantIntValue(parent.getLowerBound()).value_or(-1) < 0 ||
      getConstantIntValue(parent.getUpperBound()).value_or(INT64_MAX) > *n ||
      getConstantIntValue(parent.getStep()) != 1 || parent->hasAttr("unsignedCmp") ||
      getConstantIntValue(outer.getStep()) != 1 || outer->hasAttr("unsignedCmp") ||
      outer.getNumResults() || outer->hasAttr("kir.sequential_state") ||
      !llvm::hasSingleElement(folds)) return 0;
  auto fold = *folds.begin();
  auto m = getConstantIntValue(fold.getUpperBound());
  if (!m || *m < *n || *m > INT32_MAX / *n || *m > machine.residentRegisters ||
      fold.getNumResults() != 1 || !fold.getResult(0).getType().isF32() ||
      getConstantIntValue(fold.getLowerBound()) != 0 ||
      getConstantIntValue(fold.getStep()) != 1 ||
      !shared::isReorderableSum(fold.getBody()->getTerminator()->getOperand(0).getDefiningOp(),
                                fold)) return 0;
  auto store = dyn_cast<kir::OwnerPrivateAccess>(outer.getBody()->getTerminator()->getPrevNode());
  if (!store || !store.isPrivateWrite() || !store.getPrivateOffset()) return 0;
  auto base = store.getPrivateBuffer().getDefiningOp<memref::AllocaOp>();
  if (!base || !base.getType().getElementType().isF32() ||
      base.getType().getShape() != ArrayRef<int64_t>{*n * *m}) return 0;
  auto pivot = parent.getInductionVar(), row = outer.getInductionVar();
  auto sourceRow = [&](Value offset, Value column) -> Value {
    if (auto sel = offset.getDefiningOp<arith::SelectOp>()) {
      auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
          cmp.getLhs() != sel.getTrueValue() ||
          getConstantIntValue(cmp.getRhs()) != *n * *m) return {};
      offset = sel.getTrueValue();
    }
    auto cell = offset.getDefiningOp<arith::AddIOp>();
    if (!cell || cell.getRhs() != column) return {};
    auto stride = cell.getLhs().getDefiningOp<arith::MulIOp>();
    if (!stride || getConstantIntValue(stride.getRhs()) != *m) return {};
    Value which = stride.getLhs();
    if (auto add = which.getDefiningOp<arith::AddIOp>();
        add && getConstantIntValue(add.getRhs()) == 0) which = add.getLhs();
    return which;
  };
  if (sourceRow(store.getPrivateOffset(), pivot) != row) return 0;
  unsigned inputs = 0, fixed = 0, varying = 0;
  for (Block *body : {outer.getBody(), fold.getBody()}) {
    bool inner = body == fold.getBody();
    for (auto &op : body->without_terminator()) {
      if (&op == fold || &op == store.getOperation() || shared::isLocalArithmetic(op)) continue;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (inner || !load.getType().isF32() ||
            !llvm::equal(load.getIndices(), ValueRange{row, pivot})) return 0;
      } else {
        auto access = dyn_cast<kir::OwnerPrivateAccess>(op);
        if (!access || access.isPrivateWrite() || !access.getPrivateOffset() ||
            access.getPrivateBuffer() != base) return 0;
        auto r = sourceRow(access.getPrivateOffset(), inner ? fold.getInductionVar() : pivot);
        if (r != pivot && r != row) return 0;
        if (inner) {
          fixed += r == pivot;
          varying += r == row;
        }
      }
      ++inputs;
    }
  }
  return projectionWidth(machine, *m, *n, inputs, varying, fixed);
}

static int64_t groupWidth(func::FuncOp fn, scf::ForOp outer, const OwnerMachine &machine,
                          const CallFacts *facts, const RowCapacity *caps, Block *body);

// Group independent rows of a guarded dot and its pointwise publication.
// A mutable matrix may supply both the current row and a shared pivot row.
// The pivot is disjoint only when the guard actually excludes it.
static int64_t guardedWidth(func::FuncOp fn, scf::ForOp outer, const OwnerMachine &machine,
                            const CallFacts *facts, const RowCapacity *caps) {
  auto n = getConstantIntValue(outer.getUpperBound());
  auto guards = outer.getBody()->getOps<scf::IfOp>();
  if (!n || *n <= 1 || *n > INT32_MAX || outer.getNumResults() ||
      getConstantIntValue(outer.getLowerBound()) != 0 ||
      getConstantIntValue(outer.getStep()) != 1 || !llvm::hasSingleElement(guards) ||
      !outer->getParentOfType<scf::ForOp>()) return 0;
  auto guard = *guards.begin();
  if (guard.getNumResults() || (guard.elseBlock() &&
      !guard.elseBlock()->without_terminator().empty())) return 0;
  for (Operation &op : outer.getBody()->without_terminator())
    if (&op != guard && !shared::isLocalArithmetic(op)) return 0;
  auto pred = guard.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!pred || !llvm::is_contained(
          ArrayRef<arith::CmpIPredicate>{arith::CmpIPredicate::sgt, arith::CmpIPredicate::slt,
                                         arith::CmpIPredicate::ne}, pred.getPredicate()))
    return 0;
  Value row = outer.getInductionVar();
  Value pivot = pred.getLhs() == row ? pred.getRhs() : pred.getRhs() == row ? pred.getLhs() : Value();
  if (!pivot || outer.getRegion().isAncestor(pivot.getParentRegion())) return 0;
  auto *body = guard.thenBlock();
  auto loops = body->getOps<scf::ForOp>();
  auto stores = body->getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(loops)) return 0;
  auto dot = *loops.begin();
  // A guard on the outer coordinate is uniform over the row's members.
  // Keep the predicate on all effects; prove row independence as usual.
  if (!dot.getNumResults() && !outer->hasAttr("unsignedCmp") && !dot->hasAttr("unsignedCmp"))
    return groupWidth(fn, outer, machine, facts, caps, body);
  if (!llvm::hasSingleElement(stores)) return 0;
  auto size = getConstantIntValue(dot.getUpperBound());
  auto write = *stores.begin();
  auto view = dyn_cast<BlockArgument>(write.getMemRef());
  if (!view || view.getOwner() != &fn.front() || !injectiveSliceLayout(fn, view, facts) ||
      !llvm::equal(write.getIndices(), ValueRange{row, pivot}) ||
      !size || *size <= 1 || *size > machine.residentRegisters ||
      dot.getNumResults() != 1 || !dot.getResult(0).getType().isF32() ||
      getConstantIntValue(dot.getLowerBound()) != 0 ||
      getConstantIntValue(dot.getStep()) != 1 || !dot->isBeforeInBlock(write) ||
      !llvm::isPowerOf2_64(*size)) return 0;
  auto *combine = dot.getBody()->getTerminator()->getOperand(0).getDefiningOp();
  if (!combine || !shared::isReorderableSum(combine, dot)) return 0;
  unsigned inputs = 0, matrixInputs = 0, fixedRows = 0;
  for (auto *scope : {body, dot.getBody()})
    for (Operation &op : scope->without_terminator()) {
      if (&op == write || &op == dot) continue;
      if (auto access = dyn_cast<kir::OwnerPrivateAccess>(op);
          scope == dot.getBody() && access && !access.isPrivateWrite()) {
        auto a = access.getPrivateBuffer().getDefiningOp<memref::AllocaOp>();
        Value index = access.getPrivateOffset();
        if (!index) return 0;
        if (auto plus = index.getDefiningOp<arith::AddIOp>())
          if (getConstantIntValue(plus.getRhs()) == 0) index = plus.getLhs();
        if (!a || a.getType().getRank() != 1 || a.getType().getDimSize(0) != *size ||
            !a.getType().getElementType().isF32() || index != dot.getInductionVar()) return 0;
        ++fixedRows;
        ++inputs;
      } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
        auto source = dyn_cast<BlockArgument>(load.getMemRef());
        auto indices = load.getIndices();
        if (!source || source.getOwner() != &fn.front() || indices.size() != 2 ||
            (indices.front() != row && indices.front() != pivot) ||
            indices.back() != (scope == body ? pivot : dot.getInductionVar()) ||
            (source != view && !orderedViewsDisjoint(fn, facts, view, source)) ||
            (scope == body && !op.isBeforeInBlock(write))) return 0;
        if (scope == dot.getBody()) {
          if (indices.front() == row) ++matrixInputs;
          else ++fixedRows;
        }
        ++inputs;
      } else if (!shared::isLocalArithmetic(op)) return 0;
    }
  return projectionWidth(machine, *size, *n, inputs, matrixInputs, fixedRows);
}

// A sliced publication often reaches block as "j in [0,n-k)" followed
// by a shift of every use by k. Recover its absolute coordinate so a
// scalar loop and its tensor-slice spelling share the same proof. Fold
// only address guards proved true on the entire rectangular domain.
static void canonicalizeSuffix(scf::ForOp rows) {
  auto pivot = rows->getParentOfType<scf::ForOp>();
  auto n = getConstantIntValue(rows.getUpperBound());
  auto lo = rows.getLowerBound().getDefiningOp<arith::AddIOp>();
  auto inner = rows.getBody()->getOps<scf::ForOp>();
  if (!pivot || !n || *n < 2 || *n > INT32_MAX || !lo ||
      getConstantIntValue(rows.getStep()) != 1 ||
      getConstantIntValue(lo.getRhs()) != 1 || lo.getLhs() != pivot.getInductionVar() ||
      getConstantIntValue(pivot.getLowerBound()) != 0 ||
      getConstantIntValue(pivot.getStep()) != 1 ||
      getConstantIntValue(pivot.getUpperBound()).value_or(INT64_MAX) > *n ||
      !llvm::hasSingleElement(inner)) return;
  auto columns = *inner.begin();
  auto clipped = columns.getUpperBound().getDefiningOp<arith::MaxSIOp>();
  if (!clipped || getConstantIntValue(clipped.getRhs()) != 0 ||
      getConstantIntValue(columns.getLowerBound()) != 0 ||
      getConstantIntValue(columns.getStep()) != 1 || columns.getNumResults()) return;
  auto distance = clipped.getLhs().getDefiningOp<arith::SubIOp>();
  if (!distance || distance.getRhs() != rows.getLowerBound()) return;
  auto width = getConstantIntValue(distance.getLhs());
  if (!width || *width < *n || *width > INT32_MAX / *n) return;
  auto iv = columns.getInductionVar();
  if (!iv.hasOneUse()) return;
  auto coordinate = dyn_cast<arith::AddIOp>(*iv.getUsers().begin());
  if (!coordinate || coordinate.getLhs() != iv ||
      coordinate.getRhs() != rows.getLowerBound()) return;
  SmallVector<arith::CmpIOp> checks;
  for (Operation *use : coordinate->getUsers()) {
    auto cell = dyn_cast<arith::AddIOp>(use);
    if (!cell || cell.getRhs() != coordinate) return;
    auto stride = cell.getLhs().getDefiningOp<arith::MulIOp>();
    if (!stride || getConstantIntValue(stride.getRhs()) != *width) return;
    auto row = stride.getLhs();
    if (auto add = row.getDefiningOp<arith::AddIOp>();
        add && getConstantIntValue(add.getRhs()) == 0) row = add.getLhs();
    if (row != rows.getInductionVar() && row != pivot.getInductionVar()) return;
    for (auto *user : cell->getUsers()) {
      auto cmp = dyn_cast<arith::CmpIOp>(user);
      if (cmp && cmp.getLhs() == cell && cmp.getPredicate() == arith::CmpIPredicate::ult &&
          getConstantIntValue(cmp.getRhs()).value_or(0) >= *n * *width)
        checks.push_back(cmp);
    }
  }
  columns.setLowerBound(rows.getLowerBound());
  columns.setUpperBound(distance.getLhs());
  coordinate.getResult().replaceAllUsesWith(iv);
  coordinate.erase();
  for (auto cmp : checks) {
    for (auto *op : llvm::make_early_inc_range(cmp->getUsers())) {
      if (auto s = dyn_cast<arith::SelectOp>(op); s && s.getCondition() == cmp) {
        s.getResult().replaceAllUsesWith(s.getTrueValue());
        s.erase();
      } else if (auto g = dyn_cast<scf::IfOp>(op);
                 g && g.getCondition() == cmp && !g.getNumResults() && g.getElseRegion().empty()) {
        auto &body = g.thenBlock()->getOperations();
        auto &parent = g->getBlock()->getOperations();
        parent.splice(g->getIterator(), body, body.begin(), std::prev(body.end()));
        g.erase();
      }
    }
    if (cmp->use_empty()) cmp.erase();
  }
  // Unrelated, unmodified private values are sometimes carried through
  // every statement of an ordered region. They do not connect its rows.
  if (!rows.getNumResults() ||
      !llvm::equal(rows.getBody()->getTerminator()->getOperands(), rows.getRegionIterArgs()) ||
      !llvm::all_of(rows.getRegionIterArgs(), [](Value v) { return v.hasOneUse(); })) return;
  OpBuilder b(rows);
  auto projected = b.create<scf::ForOp>(rows.getLoc(), rows.getLowerBound(),
                                       rows.getUpperBound(), rows.getStep());
  projected->setAttrs(rows->getAttrs());
  rows.getInductionVar().replaceAllUsesWith(projected.getInductionVar());
  auto &from = rows.getBody()->getOperations();
  auto &to = projected.getBody()->getOperations();
  to.splice(to.begin(), from, from.begin(), std::prev(from.end()));
  rows->replaceAllUsesWith(rows.getInitArgs());
  rows.erase();
}

// The first active column is p + 1 with p >= 0. The pitch includes
// at least one column outside every update, even on the first step.
static int64_t suffixLanes(int64_t pitch) {
  return std::max<int64_t>(16, llvm::PowerOf2Ceil(pitch - 1));
}

static int64_t suffixWidth(scf::ForOp outer, const OwnerMachine &machine,
                           const RowCapacity *caps) {
  auto sweep = shared::analyzePrivateSweep(outer);
  if (!sweep || sweep->pitch > machine.residentRegisters)
    return 0;
  int64_t lanes = suffixLanes(sweep->pitch);
  int64_t cap = machine.residentRegisters / (lanes * (sweep->reads + 2));
  // A full first strip can share the pivot across the whole team.
  // For a padded strip keep the one-packet issue budget, since every
  // later step will have even more inactive lanes.
  if (machine.orderedTileMemory) {
    if (!caps) return 0;
    // A private sweep has exactly one active owner. Even without a wide
    // map policy, a register-fed team can issue a bounded state packet.
    // Do not apply a dense-map expansion to this smaller direct limit.
    int64_t words = caps->mapIssueBytes ? caps->mapIssueBytes / int64_t(sizeof(float))
                                        : caps->directStateWords;
    if (caps->mapIssueBytes && lanes == sweep->pitch - 1 && lanes >= machine.parallelMembers) {
      words = std::max(words, machine.parallelMembers * machine.warpSize);
      cap = std::min(cap, machine.warpSize / 2);
    }
    cap = std::min(cap, words / lanes);
  }
  return llvm::bit_floor<uint64_t>(std::min(machine.warpSize, cap));
}

// A private rectangular publication has one distinct cell per active
// iteration even when its origin changes in the enclosing recurrence.
// Uniform offsets cancel in a difference of two linearized coordinates.
// The pitch separates rows and the allocation bounds the full span.
static Value privateRectangle(Operation &op, scf::ForOp outer, scf::ForOp inner,
                              int64_t rows, int64_t cols) {
  Operation *write = &op;
  if (auto branch = dyn_cast<scf::IfOp>(op)) {
    if (branch.getNumResults() || !branch.getElseRegion().empty() ||
        !llvm::hasSingleElement(branch.thenBlock()->without_terminator()))
      return {};
    write = &branch.thenBlock()->front();
  }
  auto access = dyn_cast<kir::OwnerPrivateAccess>(write);
  if (!access || !access.isPrivateWrite() || !access.getPrivateOffset() || inner.getNumResults() ||
      getConstantIntValue(inner.getLowerBound()) != 0 ||
      !(access.getPrivateValue().getType().isF32() || access.getPrivateValue().getType().isF64()))
    return {};
  Value buffer = access.getPrivateBuffer();
  if (!buffer.getDefiningOp<memref::AllocaOp>()) return {};
  auto type = cast<MemRefType>(buffer.getType());
  if (type.getRank() != 1 || !type.hasStaticShape()) return {};
  auto cell = access.getPrivateOffset().getDefiningOp<arith::AddIOp>();
  if (!cell) return {};
  auto base = cell.getLhs().getDefiningOp<arith::MulIOp>();
  if (!base) return {};
  auto pitch = getConstantIntValue(base.getRhs());
  if (!pitch || *pitch < cols || *pitch > type.getDimSize(0) / rows) return {};
  auto shifted = [&](Value coordinate, Value axis) {
    while (auto add = coordinate.getDefiningOp<arith::AddIOp>()) {
      if (outer.isDefinedOutsideOfLoop(add.getRhs()) || getConstantIntValue(add.getRhs()))
        coordinate = add.getLhs();
      else if (outer.isDefinedOutsideOfLoop(add.getLhs()) || getConstantIntValue(add.getLhs()))
        coordinate = add.getRhs();
      else return false;
    }
    return coordinate == axis;
  };
  if (!shifted(base.getLhs(), outer.getInductionVar()) ||
      !shifted(cell.getRhs(), inner.getInductionVar()))
    return {};
  return buffer;
}

// Prove independence before the private arrays are placed in a common
// allocation. A map may read its own cell. A fold may publish a different
// private row per iteration, but cannot read from that same allocation.
// Neither proof permits moving any operation across an enclosing recurrence.
static int64_t groupWidth(func::FuncOp fn, scf::ForOp outer, const OwnerMachine &machine,
                          const CallFacts *facts, const RowCapacity *caps, Block *body) {
  auto loops = body->getOps<scf::ForOp>();
  auto extent = getConstantIntValue(outer.getUpperBound());
  bool bounded = !extent;
  if (bounded && !outer->hasAttr("unsignedCmp"))
    extent = nestedFoldBound(outer.getUpperBound());
  if (!llvm::hasSingleElement(loops) || !extent || *extent < 2 || *extent > INT32_MAX ||
      outer.getNumResults() || (getConstantIntValue(outer.getLowerBound()) != 0 &&
                                !outer->hasAttr("block.clipped_rows")) ||
      getConstantIntValue(outer.getStep()) != 1 || !outer->getParentOfType<scf::ForOp>())
    return 0;
  auto inner = *loops.begin();
  auto width = getConstantIntValue(inner.getUpperBound());
  if (bounded) {
    if (inner->hasAttr("unsignedCmp") || !outer.isDefinedOutsideOfLoop(inner.getUpperBound()) ||
        getConstantIntValue(inner.getLowerBound()) != 0)
      return 0;
    if (!width) width = nestedFoldBound(inner.getUpperBound());
  }
  // A reduction with a common prefix may have been clipped against
  // its allocation bound. Use the bound for sizing only. The emitted
  // strip and every effect keep the dynamic limit.
  if (!width && inner.getNumResults() == 1)
    if (auto clamp = inner.getUpperBound().getDefiningOp<arith::MinSIOp>())
      for (Value v : clamp->getOperands())
        if (auto n = getConstantIntValue(v); n && *n > 0) width = n;
  if (!width || *width <= 1 || *width > machine.residentRegisters ||
      getConstantIntValue(inner.getStep()) != 1 ||
      inner.getNumResults() > 1)
    return 0;
  Value row = outer.getInductionVar(), col = inner.getInductionVar();
  // A prefix may shrink at each step of the enclosing recurrence. All
  // columns grouped at that step must still have the same two bounds.
  DenseSet<Value> varying{row};
  for (Operation &op : body->without_terminator()) {
    if (&op == inner.getOperation())
      break;
    if (llvm::any_of(op.getOperands(), [&](Value x) { return varying.contains(x); }))
      varying.insert(op.getResults().begin(), op.getResults().end());
  }
  if (varying.contains(inner.getLowerBound()) || varying.contains(inner.getUpperBound()))
    return 0;
  Value dest;
  SmallVector<memref::LoadOp> reads;
  SmallVector<Value> privateReads;
  SmallVector<Value> privateOffsets;
  SmallVector<kir::OwnerPrivateAccess> rowAccesses;
  Value ownOffset;
  int64_t dataWords = 1;
  bool vectorInputs = true;
  Value rowStart = movingSuffixOrigin(outer.getUpperBound());
  Value colStart = movingSuffixOrigin(inner.getUpperBound());
  auto coordinate = [](Value v, Value iv, Value start) {
    if (!start) return v == iv;
    auto add = v.getDefiningOp<arith::AddIOp>();
    return add && add.getLhs() == iv && add.getRhs() == start;
  };
  auto cell = [&](ValueRange coords) {
    return coords.size() == 2 && coordinate(coords[0], row, rowStart) &&
           coordinate(coords[1], col, colStart);
  };
  for (auto *scope : {inner.getBody(), body}) {
    for (Operation &op : scope->without_terminator()) {
      if (&op == inner.getOperation())
        continue;
      bool inside = scope == inner.getBody();
      auto access = dyn_cast<kir::OwnerPrivateAccess>(op);
      if (inside && ((bounded && isa<scf::IfOp>(op)) || (access && access.isPrivateWrite()))) {
        if (dest || !(dest = privateRectangle(op, outer, inner, *extent, *width)))
          return 0;
        if (access) ownOffset = access.getPrivateOffset();
        if (getElementTypeOrSelf(dest).isF64()) dataWords = 2;
        continue;
      }
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (!inside || dest || !(load.getType().isF32() || load.getType().isF64()))
          return 0;
        if (load.getType().isF64()) dataWords = 2;
        reads.push_back(load);
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        auto view = dyn_cast<BlockArgument>(store.getMemRef());
        if (dest || !inside || inner.getNumResults() || !cell(store.getIndices()) ||
            !view || view.getOwner() != &fn.front() || !injectiveSliceLayout(fn, view, facts))
          return 0;
        dest = view;
      } else if (access && !access.isPrivateWrite()) {
        auto element = access.getPrivateValue().getType();
        if (!inside && !bounded && !inner.getNumResults() &&
            (op.isBeforeInBlock(inner) || ownOffset) && access.getPrivateOffset() &&
            (element.isF32() || element.isF64()) &&
            access.getPrivateBuffer().getDefiningOp<memref::AllocaOp>()) {
          if (element.isF64()) dataWords = 2;
          rowAccesses.push_back(access);
          continue;
        }
        if (!inside || dest || !(element.isF32() || element.isF64()) ||
            !access.getPrivateOffset())
          return 0;
        if (element.isF64()) dataWords = 2;
        privateReads.push_back(access.getPrivateBuffer());
        privateOffsets.push_back(access.getPrivateOffset());
        Value index = access.getPrivateOffset();
        if (auto add = index.getDefiningOp<arith::AddIOp>())
          if (getConstantIntValue(add.getRhs()) == 0) index = add.getLhs();
        vectorInputs &= index == row || index == col;
      } else if (access) {
        if (!inside && ownOffset && inner->isBeforeInBlock(&op) &&
            access.getPrivateBuffer() == dest && access.getPrivateOffset()) {
          rowAccesses.push_back(access);
          continue;
        }
        if (dest || inside || inner.getNumResults() != 1 || access.getPrivateOffset() != row ||
            access.getPrivateValue() != inner.getResult(0) ||
            !(inner.getResult(0).getType().isF32() || inner.getResult(0).getType().isF64()) ||
            !access.getPrivateBuffer().getDefiningOp<memref::AllocaOp>())
          return 0;
        if (inner.getResult(0).getType().isF64()) dataWords = 2;
        dest = access.getPrivateBuffer();
      } else if (op.getNumRegions() || op.getNumResults() != 1 ||
                 !op.getResult(0).getType().isIntOrIndexOrFloat() ||
                 (!isa<arith::ConstantOp>(op) &&
                  !(op.hasTrait<OpTrait::Elementwise>() && isPure(&op)))) {
        return 0;
      }
    }
  }
  if (!dest) return 0;
  // A fixed private rectangle may read its own cell, but never another
  // row or column that could be overwritten by a peer. A projection to a
  // separate rank-one buffer still requires disjoint input allocations.
  for (auto [base, offset] : llvm::zip(privateReads, privateOffsets))
    if (base == dest && offset != ownOffset) return 0;
  // A scalar capture or a trailing publication can touch its own row.
  // The member loop and scalar effects remain in their original order.
  // The pitch proof is from privateRectangle. A neighboring row, or an
  // unbounded scalar column, cannot participate in this packet.
  for (auto input : rowAccesses) {
    if (input.getPrivateBuffer() != dest) continue;
    auto src = input.getPrivateOffset().getDefiningOp<arith::AddIOp>();
    auto dst = ownOffset ? ownOffset.getDefiningOp<arith::AddIOp>() : arith::AddIOp{};
    if (!src || !dst || src.getLhs() != dst.getLhs() || dst.getRhs() != col)
      return 0;
    Value at = src.getRhs();
    if (auto pos = getConstantIntValue(at); pos && *pos >= 0 && *pos < *width) continue;
    auto arg = dyn_cast<BlockArgument>(at);
    auto scope = arg ? dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp()) : scf::ForOp{};
    if (!scope || scope.getInductionVar() != at || scope->hasAttr("unsignedCmp") ||
        getConstantIntValue(scope.getLowerBound()).value_or(-1) < 0 ||
        getConstantIntValue(scope.getUpperBound()).value_or(INT64_MAX) > *width ||
        getConstantIntValue(scope.getStep()) != 1) return 0;
  }
  if (bounded && dest.getDefiningOp<memref::AllocaOp>()) {
    if (!reads.empty() || privateReads.empty() ||
        !llvm::all_of(privateReads, [](Value v) { return v.getDefiningOp<memref::AllocaOp>(); }))
      return 0;
  } else if (bounded) {
    if (!rowStart || !colStart || !vectorInputs || inner.getNumResults() ||
        llvm::any_of(privateReads, [](Value v) { return !v.getDefiningOp<memref::AllocaOp>(); }))
      return 0;
  } else if (reads.empty()) {
    if (privateReads.empty() || !dest.getDefiningOp<memref::AllocaOp>() ||
        llvm::any_of(privateReads, [](Value v) { return !v.getDefiningOp<memref::AllocaOp>(); }))
      return 0;
  }
  for (auto read : reads) {
    auto view = dyn_cast<BlockArgument>(read.getMemRef());
    if (!view || view.getOwner() != &fn.front())
      return 0;
    if (inner.getNumResults() == 0 &&
        !(dest == view && cell(read.getIndices())) &&
        !orderedViewsDisjoint(fn, facts, view, dest))
      return 0;
  }
  // Include address and mask words as well as the live data streams.
  int64_t lanes = std::max<int64_t>(bounded ? 16 : 1, llvm::PowerOf2Ceil(*width));
  int64_t words = lanes * (2 + dataWords * (2 + reads.size() + privateReads.size()));
  words += rowAccesses.size() * (dataWords + 2);
  int64_t capacity = std::min(machine.warpSize, machine.residentRegisters / words);
  // For a shrinking private rectangle, an old cell can stay in its lane
  // while row and column factors are broadcast across the packet. Reserve
  // their addresses and masks in addition to the rectangular live set.
  bool privateUpdate = bounded && ownOffset && colStart && rowStart &&
      !inner.getNumResults() && reads.empty() && rowAccesses.empty() &&
      llvm::count(privateOffsets, ownOffset) == 1 && dataWords == 1 &&
      privateOffsets.size() <= 3 && llvm::all_of(privateOffsets, [&](Value at) {
        if (at == ownOffset) return true;
        if (auto plus = at.getDefiningOp<arith::AddIOp>())
          if (getConstantIntValue(plus.getRhs()) == 0) at = plus.getLhs();
        return at == row || at == col;
      });
  if (privateUpdate) {
    int64_t captures = (privateOffsets.size() - 1) * (lanes + machine.warpSize);
    capacity = std::min(capacity, (machine.residentRegisters - captures) / words);
    // Materialize one masked column packet only when it is nonempty
    // for every iteration entering this sweep. A shared origin also
    // suffices if an active row implies an active column.
    Value base = colStart;
    int64_t shift = 0;
    if (auto plus = base.getDefiningOp<arith::AddIOp>()) {
      shift = *getConstantIntValue(plus.getRhs());
      base = plus.getLhs();
    }
    auto iv = cast<BlockArgument>(base);
    auto scope = cast<scf::ForOp>(iv.getOwner()->getParentOp());
    if (*getConstantIntValue(scope.getUpperBound()) <= *width - shift ||
        (rowStart == colStart && *extent <= *width))
      outer->setAttr(suffixCapacity, Builder(fn).getI64IntegerAttr(*width));
  }
  // With a single old matrix element per result the two indices and
  // the pivot vectors are shared by a row or a column. Budget the old
  // fragment, pointwise temporary and result over the full rectangle.
  // Keep the serial issue limit for shifted or partial publications.
  auto self = [&](memref::LoadOp load) {
    return load.getMemRef() == dest && cell(load.getIndices());
  };
  bool direct = !inner.getNumResults() && vectorInputs && dataWords == 1 && rowAccesses.empty() &&
                llvm::count_if(reads, self) == 1 &&
                llvm::all_of(reads, [&](memref::LoadOp r) {
                  return self(r) || llvm::all_of(r.getIndices(), [&](Value v) {
                    return outer.isDefinedOutsideOfLoop(v);
                  });
                }) &&
                getConstantIntValue(inner.getLowerBound()) == 0 &&
                *width == lanes && *width >= machine.warpSize &&
                privateReads.size() <= 2;
  if (direct) {
    int64_t fixed = lanes * (2 + privateReads.size()) + reads.size() - 1;
    int64_t perRow = 3 * lanes + 4;
    capacity = std::min(machine.warpSize, (machine.residentRegisters - fixed) / perRow);
    // A clipped panel carries a live mask. On ordered targets its
    // read/modify/write stream cannot overlap the next panel. Keep at
    // most one group of native transfers on that dependency.
    if (outer->hasAttr("block.clipped_rows") && machine.orderedTileMemory &&
        machine.groupedPanelReads && caps && caps->mapIssueBytes)
      capacity = std::min<int64_t>(capacity, machine.groupedPanelReads *
          (caps->mapIssueBytes / (sizeof(float) * lanes)));
  }
  // When a target carries the view token between iterations, a larger
  // strip delays every dependent transfer. Bound each stream to one
  // native issue packet as well as checking the register footprint.
  if (machine.orderedTileMemory && !direct && !inner.getNumResults() && caps && caps->mapIssueBytes) {
    int64_t group = privateUpdate && machine.groupedPanelReads ? machine.groupedPanelReads : 1;
    capacity = std::min<int64_t>(capacity,
        group * (caps->mapIssueBytes / (sizeof(float) * dataWords * lanes)));
  }
  int64_t packet = 1;
  while (packet * 2 <= capacity &&
         (bounded ? packet < *extent : *extent % (packet * 2) == 0))
    packet *= 2;
  if (direct && packet * lanes >= 4096)
    outer->setAttr(denseUpdate, Builder(fn).getUnitAttr());
  return packet;
}

// Run the existing member-strip projection with several adjacent independent
// instances as its owner dimension. Retain the inner strip's combine,
// predicates, tail policy and accumulator precision.
struct ConvertSweep : OpConversionPattern<scf::ForOp> {
  ConvertSweep(MLIRContext *ctx, OwnerConversion &c)
      : OpConversionPattern(ctx, /*benefit=*/3), c(c) {}

  LogicalResult matchAndRewrite(scf::ForOp source, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    auto width = source->getAttrOfType<IntegerAttr>(sweepWidth);
    auto &t = c.tiles;
    if (!width || t.rows != 1) return failure();
    auto body = source.getBody();
    scf::IfOp conditional;
    if (source->hasAttr(guardedSweep)) {
      auto branches = body->getOps<scf::IfOp>();
      if (!llvm::hasSingleElement(branches)) return failure();
      conditional = *branches.begin();
      body = conditional.thenBlock();
    }
    auto loops = body->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(loops))
      return failure();
    auto inner = *loops.begin();
    auto strip = memberStrip(inner);
    if (!strip || inner->hasAttr("block.indexed_prefix") || inner->hasAttr("block.moments") ||
        inner->hasAttr("block.contribution_width") || memberStrip(source))
      return failure();
    // Only the lane index and scalar register calculations may surround
    // the member loop. Projection of a result has one guarded publication.
    auto upper = getConstantIntValue(source.getUpperBound());
    bool dynamicRows = source->hasAttr(suffixSweep) || !upper ||
                       getConstantIntValue(source.getLowerBound()) != 0;
    int64_t lanes = strip.getWidth();
    if (auto suffix = source->getAttrOfType<IntegerAttr>(suffixSweep))
      lanes = std::min(lanes, suffix.getInt());
    SmallVector<Operation *> ops;
    for (Operation &op : source.getBody()->without_terminator()) {
      if (conditional && &op == conditional) {
        for (Operation &nested : body->without_terminator())
          ops.push_back(&nested);
      } else ops.push_back(&op);
    }
    for (Operation *inst : ops) {
      auto &op = *inst;
      if (isa<memref::LoadOp>(op)) continue;
      if (isa<scf::ForOp, memref::StoreOp, arith::ConstantOp>(op))
        continue;
      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        auto *effect = guardedOwnerEffect(branch);
        if (!isa_and_nonnull<memref::LoadOp, memref::StoreOp>(effect))
          return failure();
      } else if (!op.hasTrait<OpTrait::Elementwise>() || !isPure(&op)) {
        return failure();
      }
    }
    // Materialize captures in the original one-owner context, before
    // temporarily using its row axis for independent iterations.
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(source);
    llvm::SetVector<Value> captures;
    getUsedValuesDefinedAbove(source.getRegion(), captures);
    DenseMap<Value, Value> values;
    for (Value input : captures) {
      if (isa<MemRefType>(input.getType()))
        continue;
      Value value = rw.getRemappedValue(input);
      if (isa<RankedTensorType>(value.getType()) && t.elem(value.getType()).isInteger(1))
        values[input] = t.reduce(value, "max", 0);
      else
        values[input] = c.materialize(rw, source.getLoc(), value, t.elem(value.getType()));
    }
    auto get = [&](Value v) -> Value {
      if (auto known = values.lookup(v))
        return known;
      // An enclosing SCF conversion may already have remapped its
      // uniform induction variable when the region was cloned.
      return rw.getRemappedValue(v);
    };
    Value live = t.reduce(t.active, "max", 0);
    int64_t n = width.getInt();
    llvm::SaveAndRestore<int64_t> packet(t.rows, n), logical(t.logical, n);
    llvm::SaveAndRestore<Value> active(t.active);
    llvm::SaveAndRestore<bool> exact(t.exactOwners);
    Value low = t.integer(0);
    if (dynamicRows) {
      auto v = rw.getRemappedValue(source.getLowerBound());
      low = c.materialize(rw, source.getLoc(), v, t.b.getI64Type());
    }
    Value high = upper ? t.integer(*upper)
                       : c.materialize(rw, source.getLoc(),
                                       rw.getRemappedValue(source.getUpperBound()),
                                       t.b.getI64Type());
    if (conditional) {
      // Skip complete packets which cannot take the guard. Keep the
      // original predicate even in the packet containing the pivot.
      auto cmp = conditional.getCondition().getDefiningOp<arith::CmpIOp>();
      if (cmp && (cmp.getPredicate() == arith::CmpIPredicate::sgt ||
                  cmp.getPredicate() == arith::CmpIPredicate::slt)) {
        bool left = cmp.getLhs() == source.getInductionVar();
        auto pivot = get(left ? cmp.getRhs() : cmp.getLhs());
        auto at = source.getLoc();
        Value bound = t.b.create<arith::MaxSIOp>(at, low, pivot);
        bound = t.b.create<arith::MinSIOp>(at, high, bound);
        if (left == (cmp.getPredicate() == arith::CmpIPredicate::sgt)) {
          auto packet = t.b.create<arith::DivSIOp>(at, bound, t.integer(n));
          low = t.b.create<arith::MulIOp>(at, packet, t.integer(n));
        } else
          high = bound;
      }
    }
    auto scope = t.b.create<scf::ForOp>(source.getLoc(), low, high, t.integer(n));
    // The packet executes inside a recurrence. Expanding every packet
    // duplicates reductions and all their live addresses in target IR.
    scope->setAttr(t.symbol("runtime_range"), t.b.getUnitAttr());
    t.b.setInsertionPointToStart(scope.getBody());
    t.active = t.broadcast(live, t.shaped({n}, t.b.getI1Type()));
    Value row = t.stepped(scope.getInductionVar(), n);
    values[source.getInductionVar()] = row;
    if (dynamicRows) {
      auto valid = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::slt,
                                            row, t.like(high, row.getType()));
      t.active = t.b.create<arith::AndIOp>(t.loc, t.active, valid);
      t.exactOwners = false;
    }
    auto address = [&](auto access) {
      SmallVector<Value> coords;
      for (Value v : access.getIndices()) {
        auto coord = get(v);
        coords.push_back(t.broadcast(coord, t.shaped({n}, t.b.getI64Type())));
      }
      return t.address(access.getMemRef(), coords, SmallVector<int64_t>(coords.size(), 0));
    };
    for (Operation *inst : ops) {
      auto &op = *inst;
      if (conditional && inst == &body->front()) {
        auto pred = t.broadcast(get(conditional.getCondition()), t.active.getType());
        t.active = t.b.create<arith::AndIOp>(t.loc, t.active, pred);
        t.exactOwners = false;
      }
      if (&op == inner.getOperation()) {
        IRMapping mapping;
        auto points = cast<scf::ForOp>(t.b.clone(op, mapping));
        StripProjection projection{t, get, lanes, t.active, {},
                                   inner.getNumResults() != 0};
        if (auto bound = source->getAttrOfType<IntegerAttr>(suffixCapacity))
          projection.oneMaskedStrip = bound.getInt() <= lanes;
        auto result = t.projectMemberPoints(projection, points, {});
        points.erase();
        if (failed(result))
          return source.emitOpError("independent member strip could not be projected");
        if (inner.getNumResults())
          values[inner.getResult(0)] = result->front();
        continue;
      }
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        values[constant.getResult()] = t.constant(constant);
        continue;
      }
      auto guard = dyn_cast<scf::IfOp>(op);
      if (auto read = dyn_cast<memref::LoadOp>(guard ? guardedOwnerEffect(guard) : &op)) {
        Value valid = t.active;
        if (guard)
          valid = t.b.create<arith::AndIOp>(t.loc, valid,
                                           t.broadcast(get(guard.getCondition()), valid.getType()));
        values[op.getResult(0)] = t.read(read.getMemRef(), address(read), valid);
        continue;
      }
      if (auto write = dyn_cast<memref::StoreOp>(guard ? guardedOwnerEffect(guard) : &op)) {
        Value addr = address(write);
        Value valid = t.active;
        if (guard)
          valid = t.b.create<arith::AndIOp>(t.loc, valid,
                                           t.broadcast(get(guard.getCondition()), valid.getType()));
        auto data = get(write.getValue());
        t.write(write.getMemRef(), addr, t.broadcast(data, t.shaped({n}, t.elem(data.getType()))), valid);
        continue;
      }
      SmallVector<Value> operands = llvm::map_to_vector(op.getOperands(), get);
      bool varying = llvm::any_of(operands, [](Value v) { return isa<ShapedType>(v.getType()); });
      auto ty = op.getResult(0).getType();
      if (ty.isIndex())
        ty = t.b.getI64Type();
      if (varying) {
        for (Value &value : operands)
          value = t.broadcast(value, t.shaped({n}, t.elem(value.getType())));
        ty = t.shaped({n}, ty);
      }
      values[op.getResult(0)] = buildTileElementwise(t, op, operands, ty);
    }
    if (source->hasAttr(denseUpdate) || (source->hasAttr(suffixSweep) && n * lanes >= 4096)) {
      auto prior = t.program->getAttrOfType<DenseI64ArrayAttr>("block.update_panel");
      if (!prior || prior[0] * prior[1] < n * lanes)
        t.program->setAttr("block.update_panel", t.b.getDenseI64ArrayAttr({n, lanes}));
    }
    if (conditional && inner.getNumResults() && n >= 8) {
      auto prior = t.program->getAttrOfType<DenseI64ArrayAttr>("block.reduction_panel");
      if (!prior || prior[0] * prior[1] < n * strip.getWidth())
        t.program->setAttr("block.reduction_panel", t.b.getDenseI64ArrayAttr({n, strip.getWidth()}));
    }
    rw.eraseOp(source);
    return success();
  }
  OwnerConversion &c;
};
} // namespace

void planPrivatePanels(func::FuncOp, Operation &, const OwnerMachine &);
void populatePrivatePanelConversion(RewritePatternSet &, OwnerConversion &);
void populateColumnUpdateConversion(RewritePatternSet &, OwnerConversion &);
void populateResidentProductConversion(RewritePatternSet &, OwnerConversion &);

void planOwnerSweeps(func::FuncOp fn, Operation &space, const compiler::TargetProfile &profile) {
  auto *machine = profile.services.get<OwnerMachine>();
  auto *facts = profile.services.get<CallFacts>();
  auto *caps = profile.services.get<RowCapacity>();
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  bool eligible = owners && owners.getInt() == 1 && machine &&
                  machine->residentRegisters > 0 && !space.hasAttr("block.fold_split") &&
                  !space.hasAttr("block.map_strip") && !space.hasAttr("block.matrix_rows");
  if (eligible && !space.getRegion(0).front().getOps<memref::AllocaOp>().empty())
    space.walk([](scf::ForOp loop) { canonicalizeSuffix(loop); });
  if (eligible && !fn->hasAttr("kir.strict_numerics")) {
    space.walk([&](scf::ForOp loop) { projectSelectedRows(fn, loop, facts); });
    space.walk([](scf::ForOp loop) { exposeIdentityArm(loop); });
  }
  if (eligible)
    planPrivatePanels(fn, space, *machine);
  space.walk([&](scf::ForOp loop) {
    loop->removeAttr(sweepWidth);
    loop->removeAttr(guardedSweep);
    loop->removeAttr(suffixSweep);
    loop->removeAttr(denseUpdate);
    loop->removeAttr(suffixCapacity);
    if (eligible) {
      int64_t width = groupWidth(fn, loop, *machine, facts, caps, loop.getBody());
      loop->removeAttr("block.clipped_rows");
      if (width <= 1 && (width = guardedWidth(fn, loop, *machine, facts, caps)) > 1)
        loop->setAttr(guardedSweep, Builder(fn).getUnitAttr());
      if (width <= 1 && !fn->hasAttr("kir.strict_numerics"))
        width = privateProjectionWidth(loop, *machine);
      if (width <= 1 && (width = suffixWidth(loop, *machine, caps)) > 1) {
        auto inner = *loop.getBody()->getOps<scf::ForOp>().begin();
        auto pitch = *getConstantIntValue(inner.getUpperBound());
        loop->setAttr(suffixSweep, Builder(fn).getI64IntegerAttr(suffixLanes(pitch)));
      }
      if (width > 1)
        loop->setAttr(sweepWidth, Builder(fn).getI64IntegerAttr(width));
    }
  });
}

void populateOwnerSweepConversion(RewritePatternSet &patterns, OwnerConversion &c) {
  patterns.add<ConvertSweep>(patterns.getContext(), c);
  populatePrivatePanelConversion(patterns, c);
  populateColumnUpdateConversion(patterns, c);
  populateResidentProductConversion(patterns, c);
}
} // namespace intentdsl::block
