#include "OwnerTiles.h"
#include "GroupedExtrema.h"
#include "OwnerPredication.h"
#include "IndexedCarries.h"
#include "StripPrefix.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "intentdsl/levels/structured/shared/ir/OnlinePair.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
using namespace mlir;
// A constant translation preserves member identity. Keep its offset for the
// per-view dependence test and for address emission on the member axis.
static std::optional<int64_t> memberOffset(Value v, scf::ForOp loop, Value start = {}) {
  if (start) {
    auto add = v.getDefiningOp<arith::AddIOp>();
    Value iv = loop.getInductionVar();
    if (add && ((add.getLhs() == iv && add.getRhs() == start) ||
                (add.getRhs() == iv && add.getLhs() == start)))
      return 0;
    return {};
  }
  if (v == loop.getInductionVar())
    return 0;
  auto a = v.getDefiningOp<arith::AddIOp>();
  if (!a)
    return {};
  auto iv = loop.getInductionVar();
  auto offset = a.getLhs() == iv   ? getConstantIntValue(a.getRhs())
                : a.getRhs() == iv ? getConstantIntValue(a.getLhs())
                                   : std::nullopt;
  auto size = getConstantIntValue(loop.getUpperBound());
  if (!offset || !size || *offset < 0 || *size < 0 ||
      *offset > INT64_MAX - *size)
    return {};
  return offset;
}

static std::optional<std::pair<unsigned, int64_t>>
findMemberAxis(ValueRange indices, scf::ForOp loop, Value start = {}) {
  std::optional<std::pair<unsigned, int64_t>> found;
  for (auto [ax, idx] : llvm::enumerate(indices)) {
    if (auto off = memberOffset(idx, loop, start)) {
      if (found)
        return std::nullopt;
      found = {static_cast<unsigned>(ax), *off};
    } else if (!loop.isDefinedOutsideOfLoop(idx)) {
      return std::nullopt;
    }
  }
  return found;
}

static bool hasUniformPhiloxKey(iblock::PhiloxUniform op, func::FuncOp fn) {
  Value key = op.getKey();
  auto arg = dyn_cast<BlockArgument>(key);
  return (arg && arg.getOwner() == &fn.front()) ||
         key.getDefiningOp<arith::ConstantOp>();
}

struct OverwrittenSlice {
  memref::StoreOp first;
  Value left, right;
};

// In a nonempty zero-based strip the first position wins even when
// every input equals the identity infinity. NaNs outrank that seed.
bool neutralExtremeAtZero(scf::ForOp loop, ExtremeCarry extreme) {
  if (getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getInitArgs()[extreme.index]).value_or(-1) <= 0)
    return false;
  auto seed = loop.getInitArgs()[extreme.value].getDefiningOp<arith::ConstantOp>();
  auto number = seed ? dyn_cast<FloatAttr>(seed.getValue()) : FloatAttr();
  return number && number.getValue().isInfinity() &&
         number.getValue().isNegative() == extreme.maximum;
}

// Recover a selected coordinate without assuming anything about the
// data being compared. A select between the previous position and the
// current iteration stays in range even for ties and unordered floats.
static bool boundedPosition(Value v, int64_t limit, unsigned depth = 0) {
  if (depth > 8 || limit <= 0 || limit > INT32_MAX || !v.getType().isIndex())
    return false;
  if (auto n = getConstantIntValue(v))
    return *n >= 0 && *n < limit;
  auto bounded = [&](Value x, int64_t n) { return boundedPosition(x, n, depth + 1); };
  auto unit = [](scf::ForOp loop) {
    return loop && !loop->hasAttr("unsignedCmp") && getConstantIntValue(loop.getStep()) == 1;
  };
  if (auto iv = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast_or_null<scf::ForOp>(iv.getOwner()->getParentOp());
    return unit(loop) && iv == loop.getInductionVar() &&
           getConstantIntValue(loop.getUpperBound()).value_or(INT64_MAX) <= limit &&
           bounded(loop.getLowerBound(), limit + 1);
  }
  if (auto loop = v.getDefiningOp<scf::ForOp>()) {
    unsigned n = cast<OpResult>(v).getResultNumber();
    auto next = loop.getBody()->getTerminator()->getOperand(n).getDefiningOp<arith::SelectOp>();
    if (!next || !bounded(loop.getInitArgs()[n], limit) ||
        !bounded(loop.getInductionVar(), limit))
      return false;
    Value iv = loop.getInductionVar(), old = loop.getRegionIterArgs()[n];
    return (next.getTrueValue() == iv && next.getFalseValue() == old) ||
           (next.getFalseValue() == iv && next.getTrueValue() == old);
  }
  if (auto select = v.getDefiningOp<arith::SelectOp>()) {
    auto test = select.getCondition().getDefiningOp<arith::CmpIOp>();
    return test && test.getPredicate() == arith::CmpIPredicate::slt &&
           getConstantIntValue(test.getRhs()) == 0 &&
           test.getLhs() == select.getFalseValue() && bounded(test.getLhs(), limit);
  }
  auto add = v.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  if (auto d = getConstantIntValue(add.getRhs()); d && *d >= 0 && *d < limit)
    return bounded(add.getLhs(), limit - *d);
  // An extremum over a nonempty suffix [start,end) yields a relative
  // ordinal. Prove that even an all-infinite first entry wins the seed.
  auto fold = add.getRhs().getDefiningOp<scf::ForOp>();
  if (!unit(fold) || getConstantIntValue(fold.getLowerBound()) != 0)
    return false;
  auto extreme = stableExtreme(fold);
  if (!extreme || fold.getResult(extreme->index) != add.getRhs() ||
      !neutralExtremeAtZero(fold, *extreme))
    return false;
  Value upper = fold.getUpperBound();
  if (auto clamp = upper.getDefiningOp<arith::MaxSIOp>();
      clamp && getConstantIntValue(clamp.getRhs()) == 0)
    upper = clamp.getLhs();
  auto distance = upper.getDefiningOp<arith::SubIOp>();
  if (!distance || distance.getRhs() != add.getLhs())
    return false;
  auto end = getConstantIntValue(distance.getLhs());
  return end && *end <= limit && bounded(add.getLhs(), *end);
}

// In a flat private allocation, (origin + row * pitch + lane) keeps
// distinct lanes disjoint. A fallback read of element zero would break
// this proof, so require its guard to hold for every live lane.
static Value privateRow(Value at, scf::ForOp loop, int64_t size,
                        int64_t &origin, Value &guard) {
  auto width = getConstantIntValue(loop.getUpperBound());
  if (!width || *width < 2 || *width > size || getConstantIntValue(loop.getLowerBound()) != 0)
    return {};
  int64_t start = 0;
  if (auto offset = at.getDefiningOp<arith::AddIOp>()) {
    if (auto n = getConstantIntValue(offset.getRhs())) {
      start = *n;
      at = offset.getLhs();
    }
  }
  if (start < 0 || start >= size || (origin >= 0 && origin != start))
    return {};
  origin = start;
  int64_t limit = size - start;
  auto check = [&](Value condition) {
    auto cmp = condition.getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult || cmp.getLhs() != at)
      return false;
    auto upper = getConstantIntValue(cmp.getRhs());
    if (!upper || *upper <= 0)
      return false;
    limit = std::min(limit, *upper);
    return true;
  };
  if (auto safe = at.getDefiningOp<arith::SelectOp>()) {
    at = safe.getTrueValue();
    if (getConstantIntValue(safe.getFalseValue()) != 0 || !check(safe.getCondition()))
      return {};
  }
  if (guard) {
    // Predication can conjoin an independent owner mask. Discharge
    // just the proven capacity test, keeping the actual exclusion.
    if (auto both = guard.getDefiningOp<arith::AndIOp>()) {
      if (check(both.getLhs()))
        guard = both.getRhs();
      else if (check(both.getRhs()))
        guard = both.getLhs();
    } else if (check(guard)) {
      guard = {};
    }
  }
  auto address = at.getDefiningOp<arith::AddIOp>();
  if (!address || address.getRhs() != loop.getInductionVar())
    return {};
  auto stride = address.getLhs().getDefiningOp<arith::MulIOp>();
  if (!stride || getConstantIntValue(stride.getRhs()) != width ||
      !boundedPosition(stride.getLhs(), limit / *width))
    return {};
  return stride.getLhs();
}

// A row or column update in an ordered sweep can be strip-mined when
// every distinct member owns disjoint addresses. This also covers a
// reflected publication: a row and a column intersect at one point,
// which must be provably outside the current interval. No carried scalar
// or floating reduction is permitted to enter this transformation.
static bool independentSlices(func::FuncOp fn, Operation &space, scf::ForOp loop,
                              const CallFacts *facts,
                              SmallVectorImpl<OverwrittenSlice> *overwritten = nullptr) {
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  if (!owners || owners.getInt() != 1 || !loop->getParentOfType<scf::ForOp>() ||
      loop.getNumResults() || space.hasAttr("block.map_strip") ||
      space.hasAttr("block.fold_split") || !matchPattern(loop.getStep(), m_One()))
    return false;
  auto interval = [](Value index) -> scf::ForOp {
    auto arg = dyn_cast<BlockArgument>(index);
    if (!arg)
      return {};
    auto scope = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
    return scope && scope.getInductionVar() == index && !scope->hasAttr("unsignedCmp")
               ? scope : scf::ForOp();
  };
  auto incremented = [](Value next) -> Value {
    auto add = next.getDefiningOp<arith::AddIOp>();
    if (!add)
      return {};
    if (getConstantIntValue(add.getRhs()) == 1)
      return add.getLhs();
    if (getConstantIntValue(add.getLhs()) == 1)
      return add.getRhs();
    return {};
  };
  // Prove the increment is non-wrapping and bounds fit signed indices.
  auto bounded = [&](Value v) {
    auto scope = interval(v);
    auto hi = getConstantIntValue(scope ? scope.getUpperBound() : v);
    return hi && *hi >= 0 && *hi < INT32_MAX;
  };
  auto lo = loop.getLowerBound(), hi = loop.getUpperBound();
  Value preceding = incremented(lo);
  if (!bounded(hi) || !bounded(preceding ? preceding : lo))
    return false;
  auto before = [&](Value a, Value b) {
    auto scope = interval(b);
    return scope && incremented(scope.getLowerBound()) == a && bounded(a);
  };
  auto excluded = [&](Value x) {
    return x == hi || (preceding && (x == preceding || before(x, preceding))) ||
           before(hi, x);
  };

  struct Access {
    BlockArgument view;
    unsigned axis;
    Value fixed;
    memref::StoreOp store;
    Value guard;
  };
  SmallVector<Access> prior;
  bool writes = false;
  int64_t origin = -1;
  auto scratch = fn->getAttrOfType<IntegerAttr>("block.owner_scratch");
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto *guarded = guardedOwnerEffect(dyn_cast<scf::IfOp>(op));
    auto load = dyn_cast<memref::LoadOp>(guarded ? guarded : &op);
    auto store = dyn_cast<memref::StoreOp>(guarded ? guarded : &op);
    if (!load && !store) {
      if (op.getNumRegions() || op.getNumResults() != 1 ||
          !op.getResult(0).getType().isIntOrIndexOrFloat() ||
          (!isa<arith::ConstantOp>(op) &&
           !(op.hasTrait<OpTrait::Elementwise>() && isPure(&op))))
        return false;
      continue;
    }
    auto view = dyn_cast<BlockArgument>(load ? load.getMemRef() : store.getMemRef());
    auto ix = load ? load.getIndices() : store.getIndices();
    if (!view || view.getOwner() != &fn.front())
      return false;
    Value mask = guarded ? cast<scf::IfOp>(op).getCondition() : Value{};
    unsigned axis = 1;
    Value fixed;
    if (ix.size() == 1 && scratch && view.getArgNumber() + 1 == fn.getNumArguments()) {
      fixed = privateRow(ix.front(), loop, scratch.getInt(), origin, mask);
    } else if (ix.size() == 2 && injectiveSliceLayout(fn, view, facts)) {
      axis = ix[0] == loop.getInductionVar() ? 0 : 1;
      if (ix[axis] == loop.getInductionVar())
        fixed = ix[1 - axis];
    }
    if (!fixed || !loop.isDefinedOutsideOfLoop(fixed))
      return false;
    if (load && writes)
      for (auto &p : prior)
        if (p.store && !orderedViewsDisjoint(fn, facts, view, p.view))
          return false;
    if (store) {
      writes = true;
      for (auto &p : prior) {
        if (view != p.view) {
          if (!orderedViewsDisjoint(fn, facts, view, p.view))
            return false;
        } else if (axis != p.axis) {
          if (!excluded(fixed) && !excluded(p.fixed))
            return false;
        } else if (p.store && !before(fixed, p.fixed) && !before(p.fixed, fixed)) {
          // Two column (or row) indices can coincide. The last write
          // then supersedes the earlier write in this lane only. Require
          // an explicit exclusion so the target never races two stores.
          auto excludes = [&](Value cond) {
            auto test = cond.getDefiningOp<arith::CmpIOp>();
            return test && test.getPredicate() == arith::CmpIPredicate::ne &&
                   ((test.getLhs() == fixed && test.getRhs() == p.fixed) ||
                    (test.getLhs() == p.fixed && test.getRhs() == fixed));
          };
          auto both = p.guard ? p.guard.getDefiningOp<arith::AndIOp>() : nullptr;
          if ((p.guard && excludes(p.guard)) ||
              (both && (excludes(both.getLhs()) || excludes(both.getRhs()))))
            continue;
          if (!overwritten || mask != p.guard || p.fixed == fixed ||
              llvm::any_of(*overwritten, [&](const auto &old) {
                return old.first == p.store;
              }))
            return false;
          overwritten->push_back({p.store, p.fixed, fixed});
        }
      }
    }
    prior.push_back({view, axis, fixed, store, mask});
  }
  return writes;
}

// Prove independence on address expressions after flattening the private
// allocation. Columns may have non-unit pitch. A read must be entirely
// outside the output interval or have the same lane residue in each row.
// This does not permit changes to reductions or cross-column recurrences.
static bool independentPrivateSlice(func::FuncOp fn, Operation &space, scf::ForOp loop,
                                    const CallFacts *facts) {
  auto size = fn->getAttrOfType<IntegerAttr>("block.owner_scratch");
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  if (!size || !owners || owners.getInt() != 1 || loop.getNumResults() ||
      !matchPattern(loop.getStep(), m_One()) || loop->hasAttr("unsignedCmp") ||
      !loop->getParentOfType<scf::ForOp>())
    return false;
  auto scratch = fn.getArgument(fn.getNumArguments() - 1);
  struct Address {
    int64_t lo, hi;
    // If positive, the address increases by this amount per iteration.
    // A negative value denotes a non-affine read with a known range.
    int64_t step;
    // The part not depending on the strip index varies by whole rows.
    bool aligned;
  };
  int64_t width = 0;
  auto range = [&](auto &self, Value v, unsigned depth) -> std::optional<Address> {
    if (depth > 12)
      return {};
    if (auto n = getConstantIntValue(v); n && *n >= 0 && *n < INT32_MAX)
      return Address{*n, *n, 0, true};
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto parent = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!parent || parent.getInductionVar() != arg || parent->hasAttr("unsignedCmp") ||
          getConstantIntValue(parent.getStep()) != 1)
        return {};
      if (parent == loop)
        return width ? std::optional<Address>({0, width - 1, 1, true}) : std::nullopt;
      // A bounded outer window may shrink with a preceding induction
      // variable. Its actual limit stays on the loop and in the mask.
      auto hi = self(self, parent.getUpperBound(), depth + 1);
      if (hi && hi->hi > 0 && hi->hi < INT32_MAX &&
          self(self, parent.getLowerBound(), depth + 1))
        return Address{0, hi->hi - 1, 0, false};
      return {};
    }
    // For i in [0, max(N - start, 0)), i + start is in [0, N).
    // Adding the two independent upper bounds would lose the correlation
    // and incorrectly make a full trailing rectangle exceed its storage.
    if (auto plus = v.getDefiningOp<arith::AddIOp>()) {
      // A nonempty suffix selects an offset relative to its start.
      // Recover the absolute position before comparing the selected row
      // against a snapshot packed into a different scratch interval.
      if (auto pick = plus.getRhs().getDefiningOp<scf::ForOp>();
          pick && loop.isDefinedOutsideOfLoop(v)) {
        auto end = nestedFoldBound(pick.getUpperBound());
        if (end && boundedPosition(v, *end))
          return Address{0, *end - 1, 0, false};
      }
      auto iv = dyn_cast<BlockArgument>(plus.getLhs());
      auto scope = iv ? dyn_cast_or_null<scf::ForOp>(iv.getOwner()->getParentOp()) : scf::ForOp{};
      if (scope && scope.getInductionVar() == iv && !scope->hasAttr("unsignedCmp") &&
          getConstantIntValue(scope.getLowerBound()) == 0 &&
          getConstantIntValue(scope.getStep()) == 1 &&
          movingSuffixOrigin(scope.getUpperBound()) == plus.getRhs()) {
        auto n = nestedFoldBound(scope.getUpperBound());
        if (n && *n > 0 && *n < INT32_MAX)
          return Address{0, *n - 1, scope == loop ? 1 : 0, false};
      }
    }
    // A scalar position selected by an earlier ordered fold is uniform
    // across this strip. Its interval follows from the index recurrence,
    // not from the values, ties or NaNs used to choose the position.
    if (auto fold = v.getDefiningOp<scf::ForOp>();
        fold && loop.isDefinedOutsideOfLoop(v)) {
      auto hi = getConstantIntValue(fold.getUpperBound());
      if (hi && *hi > 0 && *hi < INT32_MAX && boundedPosition(v, *hi))
        return Address{0, *hi - 1, 0, false};
    }
    // A guarded private read uses index zero as its safe fallback.
    if (auto select = v.getDefiningOp<arith::SelectOp>()) {
      auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
      // All intervals recovered here are nonnegative, so normalization
      // of a known in-range Python index cannot take its negative arm.
      if (cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
          getConstantIntValue(cmp.getRhs()) == 0 && cmp.getLhs() == select.getFalseValue())
        return self(self, select.getFalseValue(), depth + 1);
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
          cmp.getLhs() != select.getTrueValue() ||
          getConstantIntValue(select.getFalseValue()) != 0)
        return {};
      auto hi = getConstantIntValue(cmp.getRhs());
      if (hi && *hi > 0 && *hi < INT32_MAX)
        return Address{0, *hi - 1, -1, false};
      return {};
    }
    auto *op = v.getDefiningOp();
    if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp,
                         arith::MaxSIOp, arith::MinSIOp>(op))
      return {};
    auto a = self(self, op->getOperand(0), depth + 1);
    auto b = self(self, op->getOperand(1), depth + 1);
    if (!a || !b)
      return {};
    if (isa<arith::AddIOp>(op) && a->hi + b->hi < INT32_MAX)
      return Address{a->lo + b->lo, a->hi + b->hi,
                     a->step < 0 || b->step < 0 ? -1 : a->step + b->step,
                     a->aligned && b->aligned};
    if (isa<arith::MulIOp>(op) && b->lo == b->hi && b->step == 0 &&
        a->hi * b->hi < INT32_MAX)
      return Address{a->lo * b->lo, a->hi * b->hi,
                     a->step < 0 ? -1 : a->step * b->lo,
                     a->aligned || (width && b->lo % width == 0)};
    if (a->step || b->step)
      return {};
    if (isa<arith::SubIOp>(op) && a->lo >= b->hi)
      return Address{a->lo - b->hi, a->hi - b->lo, 0, false};
    if (isa<arith::MaxSIOp>(op))
      return Address{std::max(a->lo, b->lo), std::max(a->hi, b->hi), 0, false};
    if (isa<arith::MinSIOp>(op))
      return Address{std::min(a->lo, b->lo), std::min(a->hi, b->hi), 0, false};
    return {};
  };
  auto hi = range(range, loop.getUpperBound(), 0);
  // A dynamic prefix can have a bounded trip count even if the
  // expression selecting its endpoint has no nonnegative address proof
  // (e.g. Python index normalization inside a descending sweep).
  // Use its cap only for the IV. The exact endpoint still masks the strip.
  if (!hi) {
    auto cap = nestedFoldBound(loop.getUpperBound());
    if (cap && *cap > 0 && *cap < INT32_MAX)
      hi = Address{0, *cap, 0, false};
  }
  if (!hi || hi->hi < 2 || !range(range, loop.getLowerBound(), 0))
    return false;
  width = hi->hi;
  SmallVector<std::pair<Value, Address>> reads;
  Value written;
  std::optional<Address> output;
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto *guarded = guardedOwnerEffect(dyn_cast<scf::IfOp>(op));
    auto *site = guarded ? guarded : &op;
    if (auto read = dyn_cast<memref::LoadOp>(site)) {
      if (output)
        return false;
      if (read.getMemRef() != scratch) {
        if (!orderedViewsDisjoint(fn, facts, scratch, read.getMemRef()))
          return false;
        continue;
      }
      auto access = range(range, read.getIndices().front(), 0);
      if (!access || access->hi >= size.getInt())
        return false;
      reads.emplace_back(read.getIndices().front(), *access);
    } else if (auto store = dyn_cast<memref::StoreOp>(site)) {
      if (output || store.getMemRef() != scratch)
        return false;
      written = store.getIndices().front();
      output = range(range, written, 0);
      if (!output || output->step <= 0 || (!guarded && output->hi >= size.getInt()))
        return false;
    } else if (op.getNumRegions() || op.getNumResults() != 1 ||
               !op.getResult(0).getType().isIntOrIndexOrFloat() ||
               (!isa<arith::ConstantOp>(op) &&
                !(op.hasTrait<OpTrait::Elementwise>() && isPure(&op)))) {
      return false;
    }
  }
  return output && llvm::all_of(reads, [&](const auto &entry) {
    auto [index, read] = entry;
    // The output is strictly increasing. A read at exactly its own
    // offset is safe even if a dynamic origin changes lane residues.
    // Packing can materialize the same constant base twice.
    if (index == written) return true;
    auto a = index.template getDefiningOp<arith::AddIOp>();
    auto b = written.getDefiningOp<arith::AddIOp>();
    if (a && b && a.getLhs() == b.getLhs()) {
      auto base = getConstantIntValue(a.getRhs());
      if (base && base == getConstantIntValue(b.getRhs())) return true;
    }
    if (read.hi < output->lo || output->hi < read.lo)
      return true;
    return read.step == 1 && output->step == 1 && read.aligned && output->aligned &&
           read.lo % width == output->lo % width;
  });
}

// A linearized publication decomposes one ordinal into the complete
// suffix coordinates. Recheck the quotient/remainder chain at the point
// where a parallel lane assignment is requested.
static bool independentRectangularMap(func::FuncOp fn, Operation &space, scf::ForOp loop,
                                      const CallFacts *facts) {
  if (!space.hasAttr("block.row_projection") || loop.getNumResults() ||
      !facts || getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      loop->getParentOp() != &space)
    return false;
  auto stores = loop.getBody()->getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores))
    return false;
  auto write = *stores.begin();
  auto view = dyn_cast<BlockArgument>(write.getMemRef());
  auto &owners = space.getRegion(0).front();
  unsigned prefix = owners.getNumArguments();
  auto indices = write.getIndices();
  if (!view || view.getOwner() != &fn.front() || indices.size() < prefix + 2 ||
      !llvm::equal(indices.take_front(prefix), owners.getArguments()) ||
      !injectiveSliceLayout(fn, view, facts))
    return false;
  Value current = loop.getInductionVar();
  int64_t total = 1;
  for (unsigned d = indices.size(); d-- > prefix;) {
    auto size = orderedArgDim(fn, facts, view, d);
    if (!size || *size < 2 || *size > INT32_MAX / total)
      return false;
    total *= *size;
    if (d == prefix) {
      if (indices[d] != current)
        return false;
      break;
    }
    auto remainder = indices[d].getDefiningOp<arith::RemUIOp>();
    if (!remainder || remainder.getLhs() != current ||
        getConstantIntValue(remainder.getRhs()) != *size)
      return false;
    auto next = indices[d - 1];
    if (d - 1 > prefix) {
      auto digit = next.getDefiningOp<arith::RemUIOp>();
      if (!digit)
        return false;
      next = digit.getLhs();
    }
    auto quotient = next.getDefiningOp<arith::DivUIOp>();
    if (!quotient || quotient.getLhs() != current ||
        getConstantIntValue(quotient.getRhs()) != *size)
      return false;
    current = next;
  }
  if (getConstantIntValue(loop.getUpperBound()) != total)
    return false;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (&op == write)
      continue;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (!orderedViewsDisjoint(fn, facts, view, load.getMemRef()))
        return false;
    } else if (op.getNumRegions() || op.getNumResults() != 1 || !isPure(&op) ||
               (!isa<arith::ConstantOp>(op) && !op.hasTrait<OpTrait::Elementwise>()))
      return false;
  }
  return true;
}

static bool independentMap(func::FuncOp fn, Operation &space, int64_t rows,
                           scf::ForOp loop, const CallFacts *facts) {
  if (independentRectangularMap(fn, space, loop, facts))
    return true;
  if (rows == 1 && (independentSlices(fn, space, loop, facts) ||
                    independentPrivateSlice(fn, space, loop, facts)))
    return true;
  if (loop.getNumResults() != 0 ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return false;
  if (!loop.isDefinedOutsideOfLoop(loop.getUpperBound()))
    return false;
  if (rows > 1) {
    // Multi-owner tiles require the loop bound to be invariant across owners.
    if (auto barg = dyn_cast<BlockArgument>(loop.getUpperBound());
        barg && barg.getOwner() == &space.getRegion(0).front())
      return false;
    if (!isa<arith::ConstantOp, arith::ConstantIndexOp, memref::DimOp>(
            loop.getUpperBound().getDefiningOp()))
      return false;
  }
  // Use one origin for every offset comparison. In particular, a raw
  // induction variable is not interchangeable with group_start + iv.
  Value start = space.hasAttr("block.row_projection")
                    ? groupedMemberBase(fn, space, loop, facts) : Value{};
  if (!start && rows == 1 && loop->getParentOfType<scf::ForOp>()) {
    Value origin = movingSuffixOrigin(loop.getUpperBound());
    if (origin && loop.walk([&](memref::StoreOp st) {
          return findMemberAxis(st.getIndices(), loop, origin)
                     ? WalkResult::interrupt() : WalkResult::advance();
        }).wasInterrupted())
      start = origin;
  }
  Value iv = loop.getInductionVar();
  bool atomicMap = loop->walk([](memref::AtomicRMWOp) {
    return WalkResult::interrupt();
  }).wasInterrupted();
  SmallVector<memref::LoadOp, 4> loads;
  SmallVector<memref::StoreOp, 4> stores;
  SmallVector<memref::AtomicRMWOp, 4> atomics;
  std::function<bool(Block &, bool)> checkBlock = [&](Block &blk,
                                                      bool top) -> bool {
    for (Operation &site : blk.without_terminator()) {
      auto br = dyn_cast<scf::IfOp>(site);
      Operation *guarded = guardedOwnerEffect(br);
      if (br && !guarded) {
        if (br.getNumResults() == 0 || br.getElseRegion().empty() ||
            !checkBlock(*br.thenBlock(), false) ||
            !checkBlock(*br.elseBlock(), false))
          return false;
        continue;
      }
      Operation &inst = guarded ? *guarded : site;
      if (inst.getNumRegions() != 0)
        return false;
      if (auto philox = dyn_cast<iblock::PhiloxUniform>(inst)) {
        if (!hasUniformPhiloxKey(philox, fn))
          return false;
        continue;
      }
      if (auto ld = dyn_cast<memref::LoadOp>(inst)) {
        if (!top && !guarded)
          return false;
        auto arg = dyn_cast<BlockArgument>(ld.getMemRef());
        if (!arg || arg.getOwner() != &fn.front())
          return false;
        if (atomicMap) {
          loads.push_back(ld);
          continue;
        }
        int ivCount = 0;
        bool indirect = false;
        for (Value idx : ld.getIndices()) {
          if (memberOffset(idx, loop, start))
            ++ivCount;
          else if (!loop.isDefinedOutsideOfLoop(idx))
            indirect = true;
        }
        // A snapshot may contain several concatenated intervals. Its
        // address need not be affine in the destination column when it
        // cannot alias any store. Keep the read-before-write test below.
        if (ivCount > 1 || indirect) {
          auto writable = loop.walk([&](memref::StoreOp st) {
            return orderedViewsDisjoint(fn, facts, ld.getMemRef(), st.getMemRef())
                       ? WalkResult::advance() : WalkResult::interrupt();
          });
          if (rows != 1 || !fn->hasAttr("block.owner_scratch") ||
              writable.wasInterrupted())
            return false;
        }
        loads.push_back(ld);
        continue;
      }
      if (auto st = dyn_cast<memref::StoreOp>(inst)) {
        if (!top)
          return false;
        auto arg = dyn_cast<BlockArgument>(st.getMemRef());
        if (!arg || arg.getOwner() != &fn.front() || st.getIndices().empty())
          return false;
        auto member = findMemberAxis(st.getIndices(), loop, start);
        if (!member || (member->first + 1 != st.getIndices().size() &&
                        !injectiveSliceLayout(fn, arg, facts)))
          return false;
        stores.push_back(st);
        continue;
      }
      if (auto atomic = dyn_cast<memref::AtomicRMWOp>(inst)) {
        auto view = dyn_cast<BlockArgument>(atomic.getMemref());
        if (!view || view.getOwner() != &fn.front() || !atomic->use_empty() ||
            (atomic.getKind() != arith::AtomicRMWKind::addi &&
             atomic.getKind() != arith::AtomicRMWKind::addf))
          return false;
        atomics.push_back(atomic);
        continue;
      }
      if (!isa<arith::ConstantOp>(inst) &&
          (!inst.hasTrait<OpTrait::Elementwise>() ||
           !isMemoryEffectFree(&inst) || inst.getNumResults() != 1 ||
           !inst.getResult(0).getType().isIntOrIndexOrFloat() ||
           (!top && !isSpeculatable(&inst))))
        return false;
    }
    return true;
  };
  if (!checkBlock(*loop.getBody(), true))
    return false;
  if (!atomics.empty()) {
    return stores.empty() && llvm::all_of(atomics, [&](memref::AtomicRMWOp op) {
      return llvm::all_of(loads, [&](memref::LoadOp load) {
        return orderedViewsDisjoint(fn, facts, op.getMemref(), load.getMemRef());
      });
    });
  }
  if (stores.empty())
    return false;
  auto aliasGroup = [&](Value memrefVal) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(memrefVal);
    if (!arg || arg.getOwner() != &fn.front())
      return std::nullopt;
    auto attr = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                 "block.alias_group");
    if (attr)
      return attr.getInt();
    // During cost estimation the selected layout has not been attached yet.
    if (facts && !fn->hasAttr("kir.iteration") &&
        arg.getArgNumber() < facts->arguments.size())
      if (auto *desc = facts->arguments[arg.getArgNumber()].getAsObject())
        return desc->getInteger("alias_group");
    return std::nullopt;
  };
  for (size_t i = 0; i < stores.size(); ++i) {
    auto sg = aliasGroup(stores[i].getMemRef());
    if (!sg)
      return false;
    // Parent snapshots are live across this publication. Keep the owner's
    // lane layout when another member of the block could issue the store
    // before the original lane has taken its snapshot.
    if (rows > 1 && space
                        .walk([&](memref::LoadOp load) {
                          if (loop->isAncestor(load))
                            return WalkResult::advance();
                          auto group = aliasGroup(load.getMemRef());
                          if (group && *group != *sg)
                            return WalkResult::advance();
                          for (auto *scope = loop.getOperation();
                               scope && scope != &space;
                               scope = scope->getParentOp())
                            if (scope->getBlock() == load->getBlock() &&
                                load->isBeforeInBlock(scope))
                              return WalkResult::interrupt();
                          return WalkResult::advance();
                        })
                        .wasInterrupted())
      return false;
    for (size_t j = i + 1; j < stores.size(); ++j) {
      auto og = aliasGroup(stores[j].getMemRef());
      if (!og)
        return false;
      if (*sg == *og && stores[i].getIndices() != stores[j].getIndices()) {
        if (stores[i].getMemRef() != stores[j].getMemRef())
          return false;
        auto firstMember = *findMemberAxis(stores[i].getIndices(), loop, start);
        auto secondMember = *findMemberAxis(stores[j].getIndices(), loop, start);
        if (firstMember.first != secondMember.first)
          return false;
        unsigned ax = firstMember.first;
        bool sameFixed = true, distinctConst = false;
        for (unsigned k = 0; k < stores[i].getIndices().size(); ++k) {
          if (k == ax)
            continue;
          Value a = stores[i].getIndices()[k], b = stores[j].getIndices()[k];
          if (a != b) {
            sameFixed = false;
            auto x = getConstantIntValue(a), y = getConstantIntValue(b);
            if (x && y && *x != *y)
              distinctConst = true;
          }
        }
        if (!sameFixed) {
          // Separate fixed coordinates of an injective view cannot overlap,
          // regardless of which member of each slice is being stored.
          auto view = cast<BlockArgument>(stores[i].getMemRef());
          if (!distinctConst || !injectiveSliceLayout(fn, view, facts))
            return false;
          continue;
        }
        auto n = getConstantIntValue(loop.getUpperBound());
        int64_t a = firstMember.second, d = secondMember.second;
        if (!n || std::max(a, d) - std::min(a, d) < *n)
          return false;
      } else if (*sg == *og && stores[i].getMemRef() != stores[j].getMemRef())
        return false;
    }
    for (auto ld : loads) {
      auto lg = aliasGroup(ld.getMemRef());
      if (!lg)
        return false;
      if (*sg == *lg) {
        if (stores[i].getMemRef() != ld.getMemRef())
          return false;
        auto write = stores[i].getIndices(), read = ld.getIndices();
        if (write != read) {
          // A map may read several disjoint slices before publishing each
          // one in place. Normalize iv+0, but keep the read-before-write
          // check for the same physical lane.
          auto writeMember = *findMemberAxis(write, loop, start);
          auto readMember = findMemberAxis(read, loop, start);
          if (!readMember || writeMember.first != readMember->first)
            return false;
          for (unsigned k = 0; k < write.size(); ++k)
            if (k != writeMember.first && write[k] != read[k])
              return false;
          auto size = getConstantIntValue(loop.getUpperBound());
          if (!size ||
              !injectiveSliceLayout(fn, cast<BlockArgument>(ld.getMemRef()), facts))
            return false;
          if (std::abs(readMember->second - writeMember.second) >= *size)
            continue;
          if (readMember->second != writeMember.second)
            return false;
        }
        Operation *readSite = loop.getBody()->findAncestorOpInBlock(*ld);
        Operation *writeSite =
            loop.getBody()->findAncestorOpInBlock(*stores[i]);
        if (!readSite || !writeSite || !readSite->isBeforeInBlock(writeSite))
          return false;
      }
    }
  }
  return true;
}

std::optional<ExtremeCarry> stableExtreme(scf::ForOp loop) {
  auto iter = loop.getRegionIterArgs();
  auto yielded = loop.getBody()->getTerminator()->getOperands();
  std::optional<unsigned> valuePos, indexPos;
  for (auto [i, next] : llvm::enumerate(yielded)) {
    if (next == iter[i])
      continue;
    if (iter[i].getType().isIndex() && !indexPos)
      indexPos = i;
    else if (isa<FloatType>(iter[i].getType()) && !valuePos)
      valuePos = i;
    else
      return std::nullopt;
  }
  if (!valuePos || !indexPos)
    return std::nullopt;
  Value lhs = iter[*valuePos], oldIndex = iter[*indexPos],
        iv = loop.getInductionVar();
  auto val = yielded[*valuePos].getDefiningOp<arith::SelectOp>();
  auto idx = yielded[*indexPos].getDefiningOp<arith::SelectOp>();
  if (!val || !idx || val.getCondition() != idx.getCondition() ||
      val.getTrueValue() != lhs || idx.getTrueValue() != oldIndex ||
      idx.getFalseValue() != iv)
    return std::nullopt;
  Value rhs = val.getFalseValue();
  SmallVector<Value> pending{rhs};
  DenseSet<Value> seen;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!seen.insert(v).second || loop.isDefinedOutsideOfLoop(v) || v == iv)
      continue;
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != loop.getBody())
      return std::nullopt;
    if (op->getNumRegions()) {
      // Predication wraps an otherwise independent load. Check both
      // the mask and all address inputs for dependence on either carry.
      auto guard = dyn_cast<scf::IfOp>(op);
      auto read = dyn_cast_or_null<memref::LoadOp>(guardedOwnerEffect(guard));
      if (!read || guard.getNumResults() != 1 || guard.getElseRegion().empty() ||
          guard.thenYield().getOperand(0) != read.getResult() ||
          !matchPattern(guard.elseYield().getOperand(0), m_PosZeroFloat()))
        return std::nullopt;
      llvm::append_range(pending, read->getOperands());
    }
    llvm::append_range(pending, op->getOperands());
  }
  auto cmp = [](Value v, arith::CmpFPredicate pred, Value a, Value b) {
    auto c = v.getDefiningOp<arith::CmpFOp>();
    if (!c || c.getPredicate() != pred)
      return false;
    // Widening half or bfloat values before comparison preserves ordering,
    // ties and NaN classification. The selected payload remains narrow.
    auto same = [](Value x, Value source) {
      if (x == source)
        return true;
      auto widen = x.getDefiningOp<arith::ExtFOp>();
      return widen && widen.getIn() == source && x.getType().isF32() &&
             (source.getType().isF16() || source.getType().isBF16());
    };
    return same(c.getLhs(), a) && same(c.getRhs(), b);
  };
  auto nan = [&](Value v, Value x) {
    return cmp(v, arith::CmpFPredicate::UNO, x, x) ||
           cmp(v, arith::CmpFPredicate::UNE, x, x);
  };
  auto test = val.getCondition().getDefiningOp<arith::SelectOp>();
  if (!test || !nan(test.getCondition(), lhs))
    return std::nullopt;
  auto nanTie = test.getTrueValue().getDefiningOp<arith::SelectOp>();
  auto order = test.getFalseValue().getDefiningOp<arith::OrIOp>();
  if (!nanTie || !order || !nan(nanTie.getCondition(), rhs) ||
      !matchPattern(nanTie.getFalseValue(), m_One()))
    return std::nullopt;
  auto tie = order.getRhs().getDefiningOp<arith::AndIOp>();
  auto earlier = nanTie.getTrueValue().getDefiningOp<arith::CmpIOp>();
  if (!tie || !earlier || tie.getRhs() != earlier.getResult() ||
      earlier.getPredicate() != arith::CmpIPredicate::sle ||
      earlier.getLhs() != oldIndex || earlier.getRhs() != iv ||
      !cmp(tie.getLhs(), arith::CmpFPredicate::OEQ, lhs, rhs))
    return std::nullopt;
  bool max = cmp(order.getLhs(), arith::CmpFPredicate::OGT, lhs, rhs);
  if (!max && !cmp(order.getLhs(), arith::CmpFPredicate::OLT, lhs, rhs))
    return std::nullopt;

  return ExtremeCarry{*valuePos, *indexPos, max};
}

// In an ordered selection, only the first strictly better sample can
// replace the incumbent. With no other observation of either carried
// value, a strip can find its earliest non-NaN extremum and compare that
// once with the seed. Keep this proof local to member strips: the column
// and grouped-read plans have a different NaN and tie convention.
std::optional<ExtremeCarry> memberExtreme(scf::ForOp loop) {
  if (auto stable = stableExtreme(loop))
    return stable;
  auto iter = loop.getRegionIterArgs();
  if (iter.size() != 2) return std::nullopt;
  unsigned v = iter[0].getType().isF32() ? 0 : 1, i = 1 - v;
  if (!iter[v].getType().isF32() || !iter[i].getType().isIndex())
    return std::nullopt;
  auto out = loop.getBody()->getTerminator()->getOperands();
  auto val = out[v].getDefiningOp<arith::SelectOp>();
  auto idx = out[i].getDefiningOp<arith::SelectOp>();
  if (!val || !idx || val.getCondition() != idx.getCondition() ||
      val.getFalseValue() != iter[v] || idx.getFalseValue() != iter[i] ||
      idx.getTrueValue() != loop.getInductionVar() ||
      !val->hasOneUse() || !idx->hasOneUse() || !iter[i].hasOneUse())
    return std::nullopt;
  auto cmp = val.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!cmp || cmp.getLhs() != val.getTrueValue() || cmp.getRhs() != iter[v] ||
      cmp.getLhs() == iter[v] || !llvm::hasNItems(iter[v].getUses(), 2) ||
      !llvm::hasNItems(cmp.getResult().getUses(), 2))
    return std::nullopt;
  bool max = cmp.getPredicate() == arith::CmpFPredicate::OGT;
  if (!max && cmp.getPredicate() != arith::CmpFPredicate::OLT)
    return std::nullopt;
  return ExtremeCarry{v, i, max, /*strictImprovement=*/true};
}

// Shared coordinates occupy one fragment per block. A member-varying
// value that also depends on the owner occupies one fragment per owner lane.
static int64_t stripLimit(scf::ForOp loop, Operation &space, int64_t extent,
                          int64_t ownerTile, const intentdsl::compiler::TargetProfile &p,
                          bool sharedStrip) {
  auto physical = space.getAttrOfType<IntegerAttr>("block.matrix_rows");
  int64_t rows = physical ? physical.getInt() : ownerTile;
  // Bound the issued rectangle before exit legalization expands its address
  // and mask values.
  int64_t rectangularWidth = std::min(
      llvm::PowerOf2Ceil(extent),
      llvm::bit_floor<uint64_t>(std::max<int64_t>(1, 2048 / rows)));
  auto *machine = p.services.get<OwnerMachine>();
  if (!machine || machine->residentRegisters <= 0)
    return rectangularWidth;
  enum { Owner = 1, Member = 2 };
  DenseMap<Value, unsigned> axes;
  auto dims = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!dims)
    return rectangularWidth;
  auto *facts = p.services.get<CallFacts>();
  // Follow the owner launch order. Its step is the logical tile size;
  // the physical width only determines the size of an owner fragment.
  auto first = space.getAttrOfType<IntegerAttr>("block.pair_axis");
  if (!first)
    first = space.getAttrOfType<IntegerAttr>("block.group_axis");
  int64_t pitch = 1;
  auto schedule = [&](unsigned i) {
    auto *shape = facts ? facts->shapeOf(space.getOperand(i)) : nullptr;
    int64_t size = shape && dims[i] >= 0 && uint64_t(dims[i]) < shape->size()
                       ? (*shape)[dims[i]].getAsInteger().value_or(0)
                       : 0;
    bool uniform = pitch > 0 && pitch % ownerTile == 0;
    axes[space.getRegion(0).front().getArgument(i)] = uniform ? 0u : Owner;
    pitch = size > 0 && pitch <= INT64_MAX / size ? pitch * size : 0;
  };
  if (first)
    schedule(first.getInt());
  for (int i = dims.size() - 1; i >= 0; --i)
    if (!first || first.getInt() != i)
      schedule(i);
  axes[loop.getInductionVar()] = Member;
  std::function<unsigned(Value)> variation = [&](Value v) -> unsigned {
    if (auto it = axes.find(v); it != axes.end())
      return it->second;
    unsigned mask = 0;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto parent = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
      if (parent && v == parent.getInductionVar())
        mask = variation(parent.getLowerBound()) |
               variation(parent.getUpperBound()) | variation(parent.getStep());
      else if (!isa<func::FuncOp>(arg.getOwner()->getParentOp()))
        mask = Owner;
    } else {
      auto *op = v.getDefiningOp();
      if (op->getNumRegions())
        mask = Owner;
      for (Value operand : op->getOperands())
        mask |= variation(operand);
    }
    return axes[v] = mask;
  };
  // Count peak simultaneously live member-varying SSA words. Owner-only
  // captures do not scale with strip width. Index registers are 64-bit.
  DenseSet<Value> live;
  int64_t peak = 0, words = 0;
  bool mixed = false;
  auto cost = [&](Value v) -> int64_t {
    if (!v.getType().isIntOrIndexOrFloat())
      return 0;
    unsigned mask = variation(v);
    if (!(mask & Member))
      return 0;
    mixed |= mask & Owner;
    int64_t bits =
        v.getType().isIndex() ? 64 : v.getType().getIntOrFloatBitWidth();
    return llvm::divideCeil(bits, 32) * ((mask & Owner) ? rows : 1);
  };
  auto addLive = [&](Value value) {
    if (live.insert(value).second)
      words += cost(value);
  };
  auto yield = loop.getBody()->getTerminator()->getOperands();
  // Account for the inputs to the horizontal reductions. The SCF carries
  // and the scalar combiners no longer run on every member after conversion.
  if (auto extrema = memberExtreme(loop)) {
    auto select = yield[extrema->value].getDefiningOp<arith::SelectOp>();
    addLive(extrema->strictImprovement ? select.getTrueValue() : select.getFalseValue());
  } else {
    for (auto [i, value] : llvm::enumerate(yield)) {
      SmallVector<Operation *> combiners;
      Value term = matchReduction(loop.getRegionIterArgs(), i, combiners);
      // The cost model can see KIR before its combiners become arithmetic.
      addLive(term ? term : value);
    }
  }
  peak = words;
  for (Operation &op : llvm::reverse(loop.getBody()->without_terminator())) {
    if (auto write = dyn_cast<memref::StoreOp>(op); write && !loop.getNumResults()) {
      for (auto v : write->getOperands())
        addLive(v);
      peak = std::max(peak, words);
      continue;
    }
    if (llvm::none_of(op.getResults(), [&](Value v) { return live.contains(v); }))
      continue;
    for (Value v : op.getResults())
      if (live.erase(v)) words -= cost(v);
    for (Value v : op.getOperands())
      addLive(v);
    peak = std::max(peak, words);
  }
  // The emitted strip also needs a member index even when the term itself
  // is invariant. Charge its index width as the minimum fragment demand.
  int64_t wordsPerMember = std::max<int64_t>(2, peak);
  int64_t budgetWidth = llvm::bit_floor<uint64_t>(
      std::max<int64_t>(1, machine->residentRegisters / wordsPerMember));
  // In a complete shared strip, column indices and payloads have one
  // member dimension, not one copy per owner. Reserve half the physical
  // register budget for address formation and native layout conversion.
  if (sharedStrip && rows > 1 && machine->residentRegisters > 0)
    return std::min<int64_t>(llvm::PowerOf2Ceil(extent), llvm::bit_floor<uint64_t>(
        machine->residentRegisters / (2 * wordsPerMember)));
  int64_t issueWidth = mixed ? rectangularWidth : llvm::PowerOf2Ceil(extent);
  return std::min(budgetWidth, issueWidth);
}

int64_t memberStripWidth(scf::ForOp loop, Operation &space, int64_t extent,
                         int64_t ownerTile, const intentdsl::compiler::TargetProfile &p) {
  return stripLimit(loop, space, extent, ownerTile, p, false);
}

std::optional<int64_t> projectedRowFoldExtent(Operation &space) {
  if (auto extent = space.getAttrOfType<IntegerAttr>("block.row_projection"))
    return extent.getInt();
  std::optional<int64_t> extent;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (!loop->hasAttr("block.moments"))
      continue;
    auto end = getConstantIntValue(loop.getUpperBound());
    if (!end || *end < 16 || *end > INT32_MAX || (extent && *extent != *end))
      return std::nullopt;
    extent = end;
  }
  return extent;
}

static std::optional<ResidentRow>
checkResidentRow(Operation &space, const intentdsl::compiler::TargetProfile &p,
                 std::optional<int64_t> width) {
  if (!p.features.count("resident-row-reduction"))
    return {};
  auto fn = space.getParentOfType<func::FuncOp>();
  auto *machine = p.services.get<OwnerMachine>();
  auto *rowRegisters = p.services.get<RowRegisterBudget>();
  auto *facts = p.services.get<CallFacts>();
  auto *caps = p.services.get<RowCapacity>();
  bool extra = p.features.count("resident-row-inputs");
  if (!machine || !facts || !caps || caps->rows.empty() || !width || *width < 1 ||
      !llvm::isPowerOf2_64(*width) || fn->hasAttr("kir.strict_numerics") ||
      *width > (rowRegisters ? rowRegisters->words
                             : std::min(machine->residentRegisters, machine->contributionLimit)))
    return {};
  // Every collective and every publication must read the same complete
  // rows. Additional unit-stride invariant vectors may enter at publication.
  // This excludes a varying epilogue input absent from the original fold.
  auto &body = space.getRegion(0).front();
  ResidentRow result{*width, 0, 0, 0};
  Type element;
  DenseSet<Value> inputs, outputs, vectors;
  bool earlyWrite = false;
  auto alias = [&](Value view) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts->arguments.size())
      return {};
    auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  };
  for (Operation &op : body.without_terminator()) {
    auto loop = dyn_cast<scf::ForOp>(op);
    if (!loop) {
      if (op.getNumRegions() || !isPure(&op))
        return {};
      continue;
    }
    if ((result.writeBytes && !extra) ||
        getConstantIntValue(loop.getUpperBound()) != *width ||
        getConstantIntValue(loop.getLowerBound()) != 0 || getConstantIntValue(loop.getStep()) != 1)
      return {};
    if (loop.getNumResults()) {
      earlyWrite |= !outputs.empty();
      if (!loop->hasAttr("kir.reassociate") || !loop->hasAttr("kir.permutable_reduction") ||
          loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32())
        return {};
      if (!result.folds)
        result.onlinePair = shared::matchOnlineScalarMass(loop, "block.").has_value();
      ++result.folds;
    }
    auto direct = [&](auto access, bool invariant = false) {
      auto arg = dyn_cast<BlockArgument>(access.getMemRef());
      auto coords = access.getIndices();
      if (!arg || arg.getOwner() != &fn.front() || fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
          coords.empty() || coords.back() != loop.getInductionVar() ||
          (invariant ? coords.size() != 1 || body.getNumArguments() == 0
                     : !llvm::equal(coords.drop_back(), body.getArguments())) ||
          orderedArgDim(fn, facts, arg, coords.size() - 1) != *width)
        return false;
      auto pitch = facts->axisStride(&space, arg.getArgNumber(), coords.size() - 1);
      if (!pitch) {
        llvm::consumeError(pitch.takeError());
        return false;
      }
      return *pitch == 1;
    };
    DenseSet<Value> reads;
    bool stored = false;
    for (auto &inst : loop.getBody()->without_terminator()) {
      if (auto read = dyn_cast<memref::LoadOp>(inst)) {
        if (stored)
          return {};
        if (extra && element && !loop.getNumResults() && read.getType() == element &&
            direct(read, true)) {
          vectors.insert(read.getMemRef());
          continue;
        }
        if ((!extra && !reads.empty()) || !direct(read) || (element && element != read.getType()) ||
            !(read.getType().isF16() || read.getType().isBF16() ||
              (extra && read.getType().isF32())))
          return {};
        element = read.getType();
        reads.insert(read.getMemRef());
      } else if (auto write = dyn_cast<memref::StoreOp>(inst)) {
        if (reads.empty() || stored || loop.getNumResults() || !direct(write) ||
            write.getValue().getType() != element || !outputs.insert(write.getMemRef()).second)
          return {};
        stored = true;
        result.writeBytes += *width * (element.getIntOrFloatBitWidth() / 8);
      } else if (inst.getNumRegions() || !isPure(&inst)) {
        return {};
      }
    }
    if (reads.empty() || (!loop.getNumResults() && !stored))
      return {};
    if (inputs.empty())
      inputs = std::move(reads);
    else if (inputs != reads)
      return {};
  }
  if (!result.folds || !result.writeBytes || (earlyWrite && outputs.size() < 2) ||
      result.folds > caps->maxExpandedReductionLanes / uint64_t(*width))
    return {};
  // Compare the full set of input lanes against the normal single-stream
  // table. Short rows still use the packed owner schedules.
  if (llvm::any_of(caps->rows, [&](auto &row) {
        return row.width > uint64_t(*width) * inputs.size() ||
               (!extra && row.width == uint64_t(*width));
      }))
    return {};
  result.publications = outputs.size();
  int64_t bytes = *width * (element.getIntOrFloatBitWidth() / 8);
  result.readBytes = inputs.size() * bytes;
  result.epilogueReadBytes = vectors.size() * bytes;
  // Single narrow input/output plans reuse a tile. Otherwise charge a
  // widened fragment per stream and require disjoint publication groups.
  int64_t tiles = 1;
  if (!vectors.empty() || element.isF32() || inputs.size() > 1 || outputs.size() > 1) {
    DenseSet<int64_t> written;
    for (Value output : outputs) {
      auto dest = alias(output);
      if (!dest || *dest < 0 || !written.insert(*dest).second)
        return {};
    }
    auto separate = [&](Value view) {
      auto source = alias(view);
      return source && *source >= 0 && !written.contains(*source);
    };
    if (!llvm::all_of(inputs, separate) || !llvm::all_of(vectors, separate))
      return {};
    tiles = inputs.size() + outputs.size() + vectors.size();
  }
  if (*width > (rowRegisters ? rowRegisters->words : machine->residentRegisters) / tiles)
    return {};
  result.panelWords = tiles * *width;
  return result;
}

std::optional<ResidentRow>
residentRow(Operation &space, const intentdsl::compiler::TargetProfile &p) {
  if (!space.hasAttr("block.row_projection"))
    return {};
  return checkResidentRow(space, p, projectedRowFoldExtent(space));
}

void projectDisjointRows(func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
  // A publication preceding a fold can arrive through ordinary owner
  // lowering. Recover the complete row only after proving all accesses
  // and every publication, before enumerating alternative partitions.
  if (!p.features.count("resident-row-inputs") || !kir::orderedOwners(fn) ||
      fn->hasAttr("kir.iteration"))
    return;
  auto &space = fn.front().front();
  if (space.hasAttr("block.row_projection"))
    return;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (!loop.getNumResults())
      continue;
    auto proof = checkResidentRow(space, p, getConstantIntValue(loop.getUpperBound()));
    if (proof && proof->publications > 1)
      space.setAttr("block.row_projection", Builder(fn).getI64IntegerAttr(proof->width));
    return;
  }
}

std::optional<int64_t>
projectedRowStripWidth(Operation &space, int64_t ownerTile,
                       const intentdsl::compiler::TargetProfile &p) {
  auto extent = projectedRowFoldExtent(space);
  auto *caps = p.services.get<RowCapacity>();
  if (!extent || *extent < 2 || !caps || caps->rows.empty())
    return std::nullopt;
  DenseSet<Value> inputs;
  uint64_t bytesPerMember = 0;
  uint64_t folds = 0;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (getConstantIntValue(loop.getUpperBound()) != *extent ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      continue;
    if (loop->hasAttr("block.moments") || loop->hasAttr("block.magnitude_key") ||
        loop->hasAttr("block.ordinal_key") ||
        (loop->hasAttr("block.prefix_candidate") && !indexedCarryExtent(loop)))
      ++folds;
    else if (loop->hasAttr("kir.reassociate"))
      folds += llvm::count_if(loop.getResultTypes(), [](Type type) {
        return isa<FloatType>(type);
      });
    for (auto load : loop.getBody()->getOps<memref::LoadOp>())
      if (inputs.insert(load.getMemref()).second)
        bytesPerMember += llvm::divideCeil(
            load.getType().getIntOrFloatBitWidth(), 8u);
  }
  if (!folds)
    return std::nullopt;
  uint64_t limit = llvm::PowerOf2Ceil(*extent);
  if (ownerTile <= 1)
    if (auto resident = residentRow(space, p))
      return resident->width;
  unsigned width = 0;
  for (const auto &row : caps->rows) {
    if ((ownerTile && row.rows != ownerTile) || row.width > limit)
      continue;
    uint64_t lanes = uint64_t(row.width) * row.rows;
    if (caps->stagedInputBudget &&
        bytesPerMember > caps->stagedInputBudget / lanes)
      continue;
    if (caps->maxExpandedReductionLanes &&
        folds > caps->maxExpandedReductionLanes / lanes)
      continue;
    width = std::max(width, row.width);
  }
  return width;
}

// Guarded publication of a prefix counter is injective only on lanes
// whose increment is one. A capacity predicate may further restrict it.
// The counter starts at zero and the classified loop has <= INT32_MAX steps.
static bool guardedCounterStore(scf::ForOp loop, scf::IfOp branch,
                                memref::StoreOp store) {
  if (!store->hasAttrOfType<UnitAttr>("kir.disjoint_write") ||
      store.getIndices().size() != 1 || loop.getNumRegionIterArgs() != 1 ||
      !matchPattern(loop.getInitArgs().front(), m_Zero()))
    return false;
  Value carry = loop.getRegionIterArgs().front();
  auto cast = store.getIndices().front().getDefiningOp<arith::IndexCastOp>();
  auto add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!carry.getType().isInteger(32) || !cast || cast.getIn() != carry || !add ||
      (add.getLhs() != carry && add.getRhs() != carry))
    return false;
  Value delta = add.getLhs() == carry ? add.getRhs() : add.getLhs();
  auto bit = delta.getDefiningOp<arith::ExtUIOp>();
  if (!bit || !bit.getIn().getType().isInteger(1))
    return false;
  // Predication can conjoin the enclosing owner mask as well.
  SmallVector<Value> terms{branch.getCondition()};
  DenseSet<Value> seen;
  while (!terms.empty()) {
    Value term = terms.pop_back_val();
    if (term == bit.getIn())
      return true;
    if (seen.insert(term).second)
      if (auto both = term.getDefiningOp<arith::AndIOp>())
        llvm::append_range(terms, both->getOperands());
  }
  return false;
}

static bool independentPrefixStores(func::FuncOp fn, scf::ForOp loop,
                                    const CallFacts *facts) {
  SmallVector<memref::StoreOp> stores;
  SmallVector<memref::LoadOp> loads;
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto branch = dyn_cast<scf::IfOp>(op);
    Operation *effect = branch ? guardedOwnerEffect(branch) : &op;
    if (auto load = dyn_cast_or_null<memref::LoadOp>(effect))
      loads.push_back(load);
  }
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto branch = dyn_cast<scf::IfOp>(op);
    auto store = dyn_cast_or_null<memref::StoreOp>(branch ? guardedOwnerEffect(branch) : &op);
    if (!store)
      continue;
    auto view = dyn_cast<BlockArgument>(store.getMemRef());
    if (!view || view.getOwner() != &fn.front() ||
        !injectiveSliceLayout(fn, view, facts) || store.getIndices().empty() ||
        (branch ? !guardedCounterStore(loop, branch, store)
                : !store->hasAttrOfType<UnitAttr>(distinctMemberStore) &&
                  !memberOffset(store.getIndices().back(), loop)) ||
        llvm::any_of(store.getIndices().drop_back(), [&](Value index) {
          return !loop.isDefinedOutsideOfLoop(index);
        }))
      return false;
    for (auto load : loads)
      if (!orderedViewsDisjoint(fn, facts, view, load.getMemRef()))
        return false;
    for (auto prior : stores)
      if (!orderedViewsDisjoint(fn, facts, view, prior.getMemRef()))
        return false;
    stores.push_back(store);
  }
  return true;
}

static StringRef prefixStrategy(IndexedPrefix strategy) {
  switch (strategy) {
  case IndexedPrefix::Pairwise: return "pairwise";
  case IndexedPrefix::Memory: return "memory";
  case IndexedPrefix::Sorted: return "sorted";
  case IndexedPrefix::SortedMemory: return "sorted_memory";
  case IndexedPrefix::OneHot: return {};
  }
  llvm_unreachable("unknown indexed prefix strategy");
}

std::optional<TiledMapInfo>
tiledMapInfo(Operation &space, const intentdsl::compiler::TargetProfile &p) {
  auto *machine = p.services.get<OwnerMachine>();
  auto *facts = p.services.get<CallFacts>();
  if (!machine || machine->parallelMembers <= 1 ||
      space.getNumRegions() != 1 || !space.getRegion(0).hasOneBlock())
    return std::nullopt;
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return std::nullopt;
  auto loop = *loops.begin();
  SmallVector<memref::LoadOp, 2> snapshots;
  if (loop.getNumResults() != 0 ||
      llvm::any_of(body.without_terminator(), [&](Operation &op) {
        if (auto read = dyn_cast<memref::LoadOp>(op)) {
          if (!op.isBeforeInBlock(loop))
            return true;
          snapshots.push_back(read);
          return false;
        }
        return &op != loop && !isa<memref::DimOp>(op) && !isMemoryEffectFree(&op);
      }) ||
      loop->walk([](memref::AtomicRMWOp) { return WalkResult::interrupt(); })
          .wasInterrupted())
    return std::nullopt;
  auto fn = space.getParentOfType<func::FuncOp>();
  auto extent = orderedStaticLoopExtent(loop, fn, facts);
  if (!extent || *extent <= 1 || !independentMap(fn, space, 2, loop, facts))
    return std::nullopt;
  auto dependsOnOwner = [&](Value idx, bool requireSnapshot = false) -> bool {
    if (!loop.isDefinedOutsideOfLoop(idx))
      return false;
    SmallVector<Value, 8> pending{idx};
    DenseSet<Value> seen;
    bool owner = false, snapshot = false;
    while (!pending.empty()) {
      Value cur = pending.pop_back_val();
      if (!seen.insert(cur).second)
        continue;
      if (auto barg = dyn_cast<BlockArgument>(cur); barg && barg.getOwner() == &body)
        owner = true;
      if (auto read = cur.getDefiningOp<memref::LoadOp>())
        snapshot |= llvm::is_contained(snapshots, read);
      if (owner && (!requireSnapshot || snapshot))
        return true;
      if (Operation *def = cur.getDefiningOp();
          def && space.getRegion(0).isAncestor(def->getParentRegion()))
        llvm::append_range(pending, def->getOperands());
    }
    return false;
  };
  auto getStride = [&](BlockArgument view, unsigned ax) -> std::optional<int64_t> {
    if (auto attr = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                           "block.strides");
        attr && ax < attr.size())
      return std::abs(attr[ax]);
    if (facts) {
      auto s = facts->axisStride(&space, view.getArgNumber(), ax);
      if (s)
        return std::abs(*s);
      llvm::consumeError(s.takeError());
    }
    return std::nullopt;
  };
  bool hasTransposed = false;
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  int64_t packedRows = 0;
  if (axes && !axes.empty() && axes.size() == body.getNumArguments() &&
      axes.size() == space.getNumOperands() && p.features.count("register-segments") &&
      *extent >= machine->warpSize && !space.hasAttr("block.row_projection") &&
      llvm::all_of(loop.getBody()->without_terminator(), [](Operation &op) {
        return !op.getNumRegions();
      }))
    packedRows = orderedArgDim(fn, facts, space.getOperand(axes.size() - 1),
                               axes.asArrayRef().back()).value_or(0);
  bool displaced = false;
  bool indexedRows = false;
  double rowBytes = 0.;
  unsigned accesses = 0;
  double broadcastBytes = 0.;
  double bytesPerPoint = 0.0;
  double minElemBytes = 0.0;
  auto inspectAccess = [&](Value memrefVal, ValueRange indices, bool read) {
    auto view = dyn_cast<BlockArgument>(memrefVal);
    if (!view || view.getOwner() != &fn.front()) {
      packedRows = 0;
      return;
    }
    Type elemTy = getElementTypeOrSelf(memrefVal.getType());
    if (elemTy.isInteger(1) || !elemTy.isIntOrFloat()) {
      packedRows = 0;
      return;
    }
    double elemBytes = std::max<double>(
        1.0, llvm::divideCeil(elemTy.getIntOrFloatBitWidth(), 8u));
    ++accesses;
    if (packedRows > 0) {
      // A fixed coordinate (e.g. an unrolled reduction lane) cannot
      // introduce a new varying axis. Prove its bounds on this view.
      auto fixed = [&](ValueRange coords) {
        for (auto [axis, coord] : llvm::enumerate(coords)) {
          if (auto arg = dyn_cast<BlockArgument>(coord); arg && arg.getOwner() == &body)
            continue;
          auto literal = getConstantIntValue(coord);
          auto bound = orderedArgDim(fn, facts, view, axis);
          if (!literal || !bound || *literal < 0 || *literal >= *bound)
            return false;
        }
        return true;
      };
      // independentMap checked each snapshot and invariant load against
      // all writes. Only full, statically bounded strips may duplicate it.
      if (read && !indices.empty() && !fn.getArgAttr(view.getArgNumber(), "kir.indexing") &&
          fixed(indices)) {
        rowBytes += elemBytes;
        return;
      }
      auto offset = indices.empty() ? std::nullopt : memberOffset(indices.back(), loop);
      auto cols = orderedArgDim(fn, facts, view, int64_t(indices.size()) - 1);
      // A row key can still address a contiguous column interval. Keep
      // the original key (including signed normalization) and its gather.
      // independentMap checked the table and snapshots against all writes.
      // The proof implies neither bounded nor unique row keys.
      bool indirect = read && indices.size() == 2 && offset &&
                      dependsOnOwner(indices.front(), /*requireSnapshot=*/true);
      if (!offset || *offset < 0 || *offset % *extent || !cols || *cols % *extent ||
          *offset > *cols - *extent || getStride(view, indices.size() - 1) != 1 ||
          fn.getArgAttr(view.getArgNumber(), "kir.indexing") ||
          (!indirect && !fixed(indices.drop_back()))) {
        packedRows = 0;
      } else {
        displaced |= *offset > 0;
        indexedRows |= indirect;
        if (!indirect && !llvm::is_contained(indices.drop_back(), body.getArguments().back()))
          broadcastBytes += elemBytes;
      }
    }
    bytesPerPoint += elemBytes;
    minElemBytes = minElemBytes > 0.0 ? std::min(minElemBytes, elemBytes) : elemBytes;
    int64_t minOwnerStride = INT64_MAX, minMemberStride = INT64_MAX;
    bool hasOwner = false, hasMember = false;
    for (auto [ax, idx] : llvm::enumerate(indices)) {
      auto st = getStride(view, static_cast<unsigned>(ax));
      if (!st || *st <= 0)
        continue;
      if (memberOffset(idx, loop)) {
        hasMember = true;
        minMemberStride = std::min(minMemberStride, *st);
      } else if (dependsOnOwner(idx)) {
        hasOwner = true;
        minOwnerStride = std::min(minOwnerStride, *st);
      }
    }
    if (hasOwner && hasMember && minOwnerStride < minMemberStride)
      hasTransposed = true;
  };
  for (auto ld : snapshots)
    inspectAccess(ld.getMemRef(), ld.getIndices(), true);
  loop.walk([&](Operation *inst) {
    if (auto ld = dyn_cast<memref::LoadOp>(inst))
      inspectAccess(ld.getMemRef(), ld.getIndices(), true);
    else if (auto st = dyn_cast<memref::StoreOp>(inst)) {
      if (st.getIndices().empty() || !llvm::equal(st.getIndices().drop_back(), body.getArguments()))
        packedRows = 0;
      inspectAccess(st.getMemRef(), st.getIndices(), false);
    }
  });
  bool shared = body.getNumArguments() > 1 && packedRows > 1 &&
                rowBytes > 0. && broadcastBytes > 0.;
  if (packedRows > 0 && (displaced || shared || indexedRows) && !hasTransposed)
    return TiledMapInfo{*extent, bytesPerPoint, minElemBytes, packedRows,
                        broadcastBytes, accesses, rowBytes, indexedRows};
  // A long streaming row does not have to visit independent, full
  // packets in sequence. Use the actual strip classification, including
  // the exit's packet and register limits. Fixed or indirect operands,
  // reductions and read-after-write dependencies are not such a map.
  if (packedRows > 0 && !hasTransposed && !rowBytes && !broadcastBytes &&
      snapshots.empty() && body.getNumArguments() == 1 && accesses >= 2 &&
      llvm::hasSingleElement(loop.getBody()->getOps<memref::StoreOp>())) {
    auto strip = classifyMemberStrip(fn, space, 1, loop, p, facts);
    if (strip && !strip->reduction && strip->width > 0 && *extent > strip->width &&
        *extent % strip->width == 0 && strip->width <= memberStripWidth(loop, space, *extent, 1, p))
      return TiledMapInfo{*extent, bytesPerPoint, minElemBytes, packedRows,
                          0., accesses, 0., false, strip->width};
  }
  if (!snapshots.empty() || !hasTransposed || minElemBytes <= 0.0)
    return std::nullopt;
  return TiledMapInfo{*extent, bytesPerPoint + rowBytes, minElemBytes};
}

bool validTiledMapChoice(Operation &space,
                         const intentdsl::compiler::TargetProfile &p, int64_t rows,
                         int64_t stripWidth) {
  auto info = tiledMapInfo(space, p);
  if (!info)
    return false;
  if (info->packedRows) {
    if (info->parallelStrip && (rows != 1 || info->parallelStrip != stripWidth))
      return false;
    if (rows < 1 || rows > 64 || !llvm::isPowerOf2_64(rows) ||
        stripWidth < 16 || stripWidth > 4096 || !llvm::isPowerOf2_64(stripWidth) ||
        info->packedRows % rows || info->extent % stripWidth || rows * stripWidth > 4096 ||
        info->extent / stripWidth > 65535)
      return false;
    auto loop = *space.getRegion(0).front().getOps<scf::ForOp>().begin();
    return stripWidth <= stripLimit(loop, space, info->extent, rows, p,
                                    info->rowBytes && (info->broadcastBytes || info->indexedRows));
  }
  return rows >= 8 && rows <= 64 && llvm::isPowerOf2_64(rows) &&
         stripWidth >= 16 && stripWidth <= 64 &&
         llvm::divideCeil(info->extent, stripWidth) <= 65535 &&
         llvm::isPowerOf2_64(stripWidth) && rows * stripWidth <= 4096 &&
         stripWidth <= std::max<int64_t>(16, llvm::PowerOf2Ceil(info->extent));
}

// A slice in an ordered owner can have a statically bounded but varying
// reduction length. Use the upper bound only for resource selection.
// The emitted range and lane predicates always use the original SSA value.
// A sliced map uses local coordinates [0, max(N - start, 0)). Recover
// the common translation for dependence checks, never for loop bounds.
Value movingSuffixOrigin(Value limit) {
  auto clipped = limit.getDefiningOp<arith::MaxSIOp>();
  if (!clipped || getConstantIntValue(clipped.getRhs()) != 0) return {};
  auto sub = clipped.getLhs().getDefiningOp<arith::SubIOp>();
  if (!sub) return {};
  auto extent = getConstantIntValue(sub.getLhs());
  if (!extent || *extent < 0 || *extent > INT32_MAX) return {};
  auto origin = sub.getRhs();
  Value base = origin;
  int64_t offset = 0;
  if (auto add = base.getDefiningOp<arith::AddIOp>()) {
    offset = getConstantIntValue(add.getRhs()).value_or(-1);
    if (offset < 0 || offset > INT32_MAX) return {};
    base = add.getLhs();
  }
  auto arg = dyn_cast<BlockArgument>(base);
  auto loop = arg ? dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp()) : scf::ForOp{};
  if (!loop || loop.getInductionVar() != base || loop->hasAttr("unsignedCmp") ||
      getConstantIntValue(loop.getLowerBound()).value_or(-1) < 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      getConstantIntValue(loop.getUpperBound()).value_or(INT64_MAX) > INT32_MAX - offset)
    return {};
  return origin;
}

std::optional<int64_t> nestedFoldBound(Value limit) {
  if (movingSuffixOrigin(limit)) {
    auto sub = limit.getDefiningOp<arith::MaxSIOp>().getLhs().getDefiningOp<arith::SubIOp>();
    return getConstantIntValue(sub.getLhs());
  }
  if (auto clamp = limit.getDefiningOp<arith::MaxSIOp>()) {
    if (getConstantIntValue(clamp.getRhs()) == 0) limit = clamp.getLhs();
    else if (getConstantIntValue(clamp.getLhs()) == 0) limit = clamp.getRhs();
  }
  if (auto clipped = limit.getDefiningOp<arith::MinSIOp>()) {
    for (Value v : clipped->getOperands())
      if (auto cap = getConstantIntValue(v); cap && *cap > 0) return cap;
  }
  auto induction = [](Value v) -> scf::ForOp {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg) return {};
    auto loop = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || loop.getInductionVar() != v || loop->hasAttr("unsignedCmp") ||
        getConstantIntValue(loop.getStep()) != 1 ||
        getConstantIntValue(loop.getLowerBound()).value_or(-1) < 0)
      return {};
    return loop;
  };
  if (auto loop = induction(limit))
    return getConstantIntValue(loop.getUpperBound());
  // For a suffix the origin is either the enclosing IV or a clamped
  // start. A decreasing iteration may have normalized a negative index.
  auto sub = limit.getDefiningOp<arith::SubIOp>();
  if (!sub) return {};
  auto extent = getConstantIntValue(sub.getLhs());
  if (!extent || *extent < 0) return {};
  Value start = sub.getRhs();
  if (induction(start)) return extent;
  if (auto hi = start.getDefiningOp<arith::MinSIOp>()) {
    if (getConstantIntValue(hi.getRhs()).value_or(-1) < 0) return {};
    start = hi.getLhs();
  }
  auto lo = start.getDefiningOp<arith::MaxSIOp>();
  if (lo && getConstantIntValue(lo.getRhs()).value_or(-1) >= 0)
    return extent;
  return {};
}

std::optional<MemberStrip>
classifyMemberStrip(func::FuncOp fn, Operation &space, int64_t rows,
                    scf::ForOp loop, const intentdsl::compiler::TargetProfile &p,
                    const CallFacts *facts) {
  if (loop->hasAttr("block.contribution_width"))
    return std::nullopt;
  if (auto write = indexedMemberUpdate(loop)) {
    if (!llvm::all_of(loop.getBody()->without_terminator(), [&](Operation &op) {
          if (auto read = dyn_cast<tensor::ExtractOp>(op))
            return read.getTensor() == write.getDest();
          return &op == write || isa<memref::LoadOp, arith::ConstantOp>(op) ||
                 (op.hasTrait<OpTrait::Elementwise>() && isPure(&op));
        }))
      return std::nullopt;
    return MemberStrip{int64_t(llvm::PowerOf2Ceil(write.getType().getDimSize(0))),
                       false};
  }
  if (!loop.getNumResults()) {
    if (!independentMap(fn, space, rows, loop, facts))
      return std::nullopt;
    if (auto mapStrip = space.getAttrOfType<IntegerAttr>("block.map_strip"))
      return MemberStrip{mapStrip.getInt(), false};
    auto budget = space.getAttrOfType<IntegerAttr>("block.token_span");
    auto extent = space.getAttrOfType<IntegerAttr>("block.row_projection");
    if (!budget && extent && getConstantIntValue(loop.getUpperBound()) ==
                                 extent.getInt())
      if (auto width = projectedRowStripWidth(space, rows, p); width && *width)
        return MemberStrip{*width, false};
    if (auto split = space.getAttrOfType<IntegerAttr>("block.fold_split")) {
      auto *machine = p.services.get<OwnerMachine>();
      int64_t extent = atomicFoldExtent(&space);
      if (!machine || !extent)
        return std::nullopt;
      int64_t perBlock = llvm::divideCeil(extent, split.getInt());
      int64_t elements = machine->warpSize * machine->maxGroupReads;
      int64_t width = llvm::bit_floor<uint64_t>(std::max<int64_t>(1, elements / rows));
      return MemberStrip{std::min<int64_t>(width, llvm::PowerOf2Ceil(perBlock)),
                         false};
    }
    int64_t width = std::max<int64_t>(
        16, std::min<int64_t>(4096, budget ? budget.getInt() : 512) / rows);
    // A dense independent map can use wide memory packets even without
    // a leading slice. Only the sole top-level sweep qualifies here.
    // Multi-pass reductions and their publications have separate budgets.
    auto n = getConstantIntValue(loop.getUpperBound());
    bool nested = bool(loop->getParentOfType<scf::ForOp>());
    auto *caps = p.services.get<RowCapacity>();
    bool packets = !nested && caps && caps->mapIssueBytes &&
                   loop->getParentOp() == &space &&
                   llvm::hasSingleElement(space.getRegion(0).front().getOps<scf::ForOp>());
    if (!budget && n && *n > width && rows == 1 && facts &&
        (nested || packets) && p.features.count("register-segments") &&
        getConstantIntValue(loop.getLowerBound()) == 0 &&
        getConstantIntValue(loop.getStep()) == 1) {
      auto dense = [&](auto access) {
        auto view = dyn_cast<BlockArgument>(access.getMemRef());
        auto coords = access.getIndices();
        if (!view || view.getOwner() != &fn.front() || coords.size() < 2 ||
            fn.getArgAttr(view.getArgNumber(), "kir.indexing") ||
            coords.back() != loop.getInductionVar() ||
            !llvm::all_of(coords.drop_back(), [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
          return false;
        auto stride = facts->axisStride(&space, view.getArgNumber(), coords.size() - 1);
        if (!stride) {
          llvm::consumeError(stride.takeError());
          return false;
        }
        return *stride == 1 && orderedArgDim(fn, facts, view, coords.size() - 1) == n;
      };
      auto reads = loop.getBody()->getOps<memref::LoadOp>();
      auto stores = loop.getBody()->getOps<memref::StoreOp>();
      if (caps && !reads.empty() && llvm::hasSingleElement(stores) &&
          dense(*stores.begin()) && llvm::all_of(reads, dense) &&
          llvm::all_of(loop.getBody()->without_terminator(),
                       [](Operation &op) { return op.getNumRegions() == 0; })) {
        int64_t limit = memberStripWidth(loop, space, *n, rows, p);
        if (packets) {
          auto bytes = [](Type t) -> int64_t {
            return t.isIndex() ? 8 : llvm::divideCeil(t.getIntOrFloatBitWidth(), 8);
          };
          auto widest = bytes((*stores.begin()).getValue().getType());
          for (auto read : reads)
            widest = std::max(widest, bytes(read.getType()));
          limit = std::min<int64_t>(limit, caps->mapIssueBytes / widest);
        }
        for (const auto &row : caps->rows)
          if (row.rows == 1 && row.width > width && row.width <= limit && *n % row.width == 0)
            width = row.width;
      }
    }
    if (nested) {
      if (!n && rows == 1 && fn->hasAttr("block.owner_scratch"))
        n = nestedFoldBound(loop.getUpperBound());
      if (n && *n > 0 && *n < width)
        width = std::max<int64_t>(16, llvm::PowerOf2Ceil(*n));
    }
    return MemberStrip{width, false};
  }
  auto extreme = memberExtreme(loop);
  bool strictPick = extreme && extreme->strictImprovement;
  if (strictPick) {
    auto outer = loop->getParentOfType<scf::ForOp>();
    auto start = loop.getLowerBound().getDefiningOp<arith::AddIOp>();
    if (rows != 1 || space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
        !outer || !start || start.getLhs() != outer.getInductionVar() ||
        getConstantIntValue(start.getRhs()) != 1 ||
        getConstantIntValue(outer.getLowerBound()) != 0 ||
        getConstantIntValue(outer.getUpperBound()).value_or(INT64_MAX) > INT32_MAX ||
        getConstantIntValue(outer.getStep()) != 1)
      return std::nullopt;
  }
  bool ordinal = loop->hasAttr("block.ordinal_key");
  int64_t payload = indexedCarryExtent(loop);
  auto prefix = matchPrefixCarry(loop);
  if (prefix && (rows != 1 || !independentPrefixStores(fn, loop, facts)))
    return std::nullopt;
  // Guard narrowing can replace a zero lower bound by max(0, pivot).
  // In a one-owner nested fold that bound is uniform across the strip.
  // Keep the narrowed interval and let the reduction proof below check
  // the combiner. Never widen an ordered carry by matching the guard.
  bool suffixSum = false;
  if (auto lower = loop.getLowerBound().getDefiningOp<arith::MaxSIOp>();
      lower && rows == 1 && loop->getParentOfType<scf::ForOp>() &&
      !prefix && !payload && !extreme && !ordinal &&
      !space.hasAttr("block.fold_split") && !space.hasAttr("block.map_strip") &&
      loop.getNumResults() == 1 && isa<FloatType>(loop.getResult(0).getType()) &&
      loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>())
    suffixSum = getConstantIntValue(lower.getLhs()) == 0 ||
                getConstantIntValue(lower.getRhs()) == 0;
  if (!matchPattern(loop.getStep(), m_One()) ||
      (!extreme && !suffixSum && !matchPattern(loop.getLowerBound(), m_Zero())) ||
      (extreme && !strictPick && !getConstantIntValue(loop.getLowerBound())))
    return std::nullopt;
  auto n = getConstantIntValue(loop.getUpperBound());
  // For a short seeded window, preserve static offsets and the exact
  // per-tap bounds proof. A cross-member strip would add a second
  // reduction and obscure the conditional fill on each access.
  if (extreme && !strictPick && n && rows > 1) {
    auto first = getConstantIntValue(loop.getLowerBound());
    auto *machine = p.services.get<OwnerMachine>();
    if (machine && first && *first > 0 && *n > *first &&
        uint64_t(*n - *first) <= machine->fullUnrollTrips)
      return std::nullopt;
  }
  bool moments = loop->hasAttr("block.moments");
  // A member fold nested in an ordered sweep can still reduce one strip
  // across the CTA. The combiner's reassociation permission is checked
  // below, independently of how the surrounding owners were formed.
  bool scalarFloat =
      (space.hasAttr("block.row_projection") ||
       loop->getParentOfType<scf::ForOp>()) &&
      llvm::all_of(loop.getResultTypes(),
                   [](Type type) { return isa<FloatType>(type); });
  if (!n && rows == 1 && loop->getParentOfType<scf::ForOp>() &&
      !payload && !prefix && !moments && !ordinal && (scalarFloat || extreme) &&
      !space.hasAttr("block.fold_split") && !space.hasAttr("block.map_strip") &&
      !space.hasAttr("block.row_projection") &&
      getConstantIntValue(loop.getLowerBound()) == 0)
    n = nestedFoldBound(loop.getUpperBound());
  if (!n || *n < (extreme || payload || prefix ? 2 : 16) ||
      (!payload && !prefix && !scalarFloat && !moments && !extreme && !ordinal && *n > 4096) ||
      ((scalarFloat || moments || prefix || extreme || ordinal) && *n > INT32_MAX) ||
      (payload && (*n > INT32_MAX || rows != 1)))
    return std::nullopt;
  if (!extreme && !prefix && !moments)
    for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      SmallVector<Operation *> combiners;
      if ((!payload && !scalarFloat && !arg.getType().isInteger(32) &&
           !(ordinal && arg.getType().isInteger(64))) ||
          !matchReduction(loop.getRegionIterArgs(), i, combiners) ||
          combiners.size() != 1)
        return std::nullopt;
      auto *combine = combiners.front();
      if (scalarFloat) {
        if (!isa<arith::AddFOp, arith::MaxNumFOp>(combine) ||
            !shared::reorderableReduction(combine, loop))
          return std::nullopt;
      } else if (!isReorderableSum(combine, loop) &&
                 !(isa<arith::MaxSIOp>(combine) && (loop->hasAttr("block.magnitude_key") || ordinal ||
                     (!payload && p.features.count("register-segments") &&
                      shared::reorderableReduction(combine, loop))))) {
        return std::nullopt;
      }
    }
  // Keep a predicated load's mask when projecting its member lanes. Other
  // region operations still need a separate proof before they can be tiled.
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto philox = dyn_cast<iblock::PhiloxUniform>(op)) {
      if (!hasUniformPhiloxKey(philox, fn))
        return std::nullopt;
      continue;
    }
    Operation *guarded = guardedOwnerEffect(dyn_cast<scf::IfOp>(op));
    if (auto load = dyn_cast<memref::LoadOp>(guarded ? guarded : &op)) {
      auto base = dyn_cast<BlockArgument>(load.getMemref());
      if (base && base.getOwner() == &fn.front() && !load.getIndices().empty())
        continue;
    }
    if (payload && isa<kir::OwnerLaneSplat>(op))
      continue;
    if (prefix && (isa<memref::StoreOp>(guarded ? guarded : &op) ||
                   (payload && isa<tensor::ExtractOp>(op))))
      continue;
    if (op.getNumRegions() || op.getNumResults() != 1 ||
        !getElementTypeOrSelf(op.getResult(0)).isIntOrIndexOrFloat() ||
        (!payload && isa<ShapedType>(op.getResult(0).getType())) ||
        (!isa<arith::ConstantOp>(op) && !op.hasTrait<OpTrait::Elementwise>()) ||
        !isMemoryEffectFree(&op))
      return std::nullopt;
  }
  auto ownerTile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  int64_t width = memberStripWidth(loop, space, *n,
                                  ownerTile ? ownerTile.getInt() : rows, p);
  // A stable extremum needs two reductions and a payload extraction.
  // Prefer one complete strip when all three fit; a tiled reduction
  // otherwise has to merge a value/index pair after each partial.
  if (extreme && !payload && rows > 0 && llvm::isPowerOf2_64(*n) &&
      (strictPick || getConstantIntValue(loop.getLowerBound()) == 0)) {
    auto *machine = p.services.get<OwnerMachine>();
    if (machine) {
      // The selected key is dead before bit extraction. A streamed
      // collective needs one payload and an index (three words), while
      // token-ordered storage also retains its address and predicate.
      int64_t words = machine->orderedTileMemory ? 8 : 3;
      if (*n <= machine->residentRegisters / (words * rows))
        width = *n;
    }
  }
  if (scalarFloat || moments || ordinal || (prefix && !payload) ||
      loop->hasAttr("block.magnitude_key"))
    if (projectedRowFoldExtent(space) == n)
      if (auto planned = projectedRowStripWidth(space, rows, p); planned && *planned)
        width = prefix ? std::max(width, *planned) : *planned;
  // The exclusive rank is consumed by a guarded write. Looking only at
  // the yielded carry misses both its addresses and the live payload.
  // Reserve enough room to reduce every partial count in one strip.
  if (prefix && prefix->observesOld && !payload && rows == 1) {
    auto *machine = p.services.get<OwnerMachine>();
    if (machine && machine->maskedPrefixWords && machine->residentRegisters > 0) {
      for (auto branch : loop.getBody()->getOps<scf::IfOp>()) {
        auto *effect = guardedOwnerEffect(branch);
        if (!effect || !isa<memref::StoreOp>(effect) ||
            !effect->hasAttr("kir.disjoint_write"))
          continue;
        int64_t capacity = llvm::bit_floor<uint64_t>(
            machine->residentRegisters / machine->maskedPrefixWords);
        if (capacity >= 4 && llvm::divideCeil(*n, capacity) <= capacity)
          width = std::min(width, capacity);
      }
    }
  }
  // A direct inclusive scan has a bounded live set: input, local scan,
  // incoming contribution and the published prefix. A complete row then
  // avoids materializing the final prefix lane at every internal boundary.
  if (prefix && !payload && rows == 1 && !prefix->observesOld &&
      p.features.count("resident-row-prefix") && *n > width &&
      llvm::isPowerOf2_64(*n) && projectedRowFoldExtent(space) == n) {
    auto *machine = p.services.get<OwnerMachine>();
    auto load = prefix->term.getDefiningOp<memref::LoadOp>();
    auto direct = [&](auto access) {
      auto arg = dyn_cast<BlockArgument>(access.getMemRef());
      if (!arg || arg.getOwner() != &fn.front() ||
          fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
          access.getIndices().size() != 2 ||
          access.getIndices().back() != loop.getInductionVar())
        return false;
      auto stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
      if (stride)
        return stride.size() == 2 && stride.asArrayRef().back() == 1;
      if (!facts)
        return false;
      auto bound = facts->axisStride(&space, arg.getArgNumber(), 1);
      if (!bound) {
        llvm::consumeError(bound.takeError());
        return false;
      }
      return *bound == 1;
    };
    auto stores = loop.getBody()->getOps<memref::StoreOp>();
    if (machine && machine->residentRegisters / 4 >= *n && load && direct(load) &&
        llvm::hasSingleElement(stores) && direct(*stores.begin()) &&
        (*stores.begin()).getValue() == prefix->combine->getResult(0) &&
        llvm::hasSingleElement(loop.getBody()->getOps<memref::LoadOp>()))
      width = *n;
  }
  // Keep a complete contiguous slice resident where the target register
  // budget admits all three fields and their live merge temporaries.
  if (moments && p.features.count("register-segments") && rows == 1) {
    auto *machine = p.services.get<OwnerMachine>();
    if (machine && machine->contributionLimit >= 32768) {
      width = std::min<int64_t>(4096, llvm::PowerOf2Ceil(*n));
      // Reduce a whole number of naturally aligned packets. Keep the
      // same strip for horizontal and deferred record collection. The
      // latter keeps multiple full-width states live across each load.
      auto *caps = p.services.get<RowCapacity>();
      auto reads = loop.getBody()->getOps<memref::LoadOp>();
      if (caps && caps->summaryPacketBytes && facts && llvm::hasSingleElement(reads) &&
          !space.hasAttr("block.overlap_member_reads")) {
        auto read = *reads.begin();
        auto view = dyn_cast<BlockArgument>(read.getMemRef());
        auto *shape = facts->shapeOf(read.getMemRef());
        auto strides = view && view.getOwner() == &fn.front()
                           ? fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.strides")
                           : DenseI64ArrayAttr{};
        int64_t last = shape && !shape->empty() ? shape->back().getAsInteger().value_or(0) : 0;
        int64_t packet = caps->summaryPacketBytes / 2;
        if ((read.getType().isF16() || read.getType().isBF16()) &&
            strides && !strides.empty() && strides.asArrayRef().back() == 1 &&
            packet > 0 && llvm::isPowerOf2_64(packet) && last > 0 &&
            llvm::isPowerOf2_64(last) && last % packet == 0 && *n % last == 0)
          width = std::min(width, packet);
      }
    }
  }
  IndexedPrefix strategy = IndexedPrefix::OneHot;
  if (payload) {
    auto *machine = p.services.get<OwnerMachine>();
    if (!machine || machine->residentRegisters <= payload)
      return std::nullopt;
    // The carry stays resident and the one-hot comparisons and selected deltas
    // are live across members.
    int64_t limit = width;
    int64_t budget = machine->residentRegisters - payload;
    bool memoryEligible = prefix && machine->orderedTileMemory &&
                          !machine->nativeTileGather &&
                          canKeepPrefixInMemory(loop, space);
    if (prefix && machine->sortPanelWidth > machine->scatterPanelWidth &&
        *n > machine->scatterPanelWidth && hasSortablePrefix(loop)) {
      bool nativeSorted =
          machine->nativeTileGather && machine->nativeTileHistogram;
      if (memoryEligible || nativeSorted) {
        int64_t regPool =
            memoryEligible ? machine->residentRegisters : budget;
        int64_t cap = std::min<int64_t>(
            {limit, machine->sortPanelWidth, int64_t(llvm::PowerOf2Ceil(*n))});
        for (int64_t w = llvm::bit_floor<uint64_t>(std::max<int64_t>(0, cap));
             w > machine->scatterPanelWidth; w /= 2) {
          if (w <= regPool / 16 && payload <= INT32_MAX / (2 * w))
            return MemberStrip{w, true, extreme,
                               memoryEligible ? IndexedPrefix::SortedMemory
                                              : IndexedPrefix::Sorted};
        }
      }
    }
    if (memoryEligible) {
      int64_t cap = std::max<int64_t>(0, std::min(limit, machine->scatterPanelWidth));
      for (int64_t w = llvm::bit_floor<uint64_t>(cap); w >= 2; w /= 2) {
        // Both placements need the rank matrix. Without a register gather,
        // the resident table also visits B*W cells for each of lookup and
        // update. Memory issues one point read and at most one write per bin.
        if (w <= machine->residentRegisters / (w + 4) &&
            w + std::min(w, payload) < __int128(2) * payload * w)
          return MemberStrip{w, true, extreme, IndexedPrefix::Memory};
      }
    }
    width = std::min<int64_t>(
        width, llvm::bit_floor<uint64_t>(
                   budget / (2 * payload)));
    // Native histograms keep one key and predicate per point. Their panel
    // width does not need to reserve the expanded one-hot rectangle.
    if (!prefix && hasUnitIndexedCounts(loop)) {
      // The dense unit-count reduction keeps a predicate per cell and one
      // selected i32 term. The native form has only point-sized scratch.
      int64_t limit = machine->hasCountStrip(payload, *n)
                          ? std::min(machine->histogramPanelWidth, budget / 4)
                          : std::min(machine->minHistogramPanelWidth,
                                     budget / (payload + 4));
      width = std::max<int64_t>(width, std::min<int64_t>(
          llvm::bit_floor<uint64_t>(limit), llvm::PowerOf2Ceil(*n)));
    }
    if (prefix && hasPairwisePrefix(loop)) {
      int64_t cap = std::min(limit, machine->scatterPanelWidth);
      if (width >= 2)
        cap = std::min(cap, payload);
      bool nativeCounts = machine->nativeTileHistogram && hasUnitIndexedCounts(loop);
      for (int64_t w = llvm::bit_floor<uint64_t>(std::max<int64_t>(0, cap));
           w >= 2; w /= 2) {
        // The rank, seed lookup and carry reduction are separate phases.
        // Without native primitives, the latter two have a B-by-W tile.
        int64_t scratch = std::max({w, nativeCounts ? int64_t(1) : payload,
                                   machine->nativeTileGather ? int64_t(1) : payload});
        if (w > budget / (scratch + 4))
          continue;
        // Compare work per point. One-hot scans scale with the bin count,
        // while each pairwise rank visits W points in its own strip.
        if (w >= width) {
          width = w;
          strategy = IndexedPrefix::Pairwise;
        }
        break;
      }
    }
    // The compact prefix is the fallback when neither dense strategy fits
    // a strip that can make progress in parallel.
    if (prefix && width < 2 && *n >= payload &&
        payload <= machine->sortPanelWidth / 2 &&
        payload <= machine->residentRegisters / 16 && hasSortablePrefix(loop)) {
      width = payload;
      strategy = IndexedPrefix::Sorted;
    }
  }
  if (width < (payload ? 2 : 4) && !extreme)
    return std::nullopt;
  return MemberStrip{std::max<int64_t>(width, 2), true, extreme, strategy};
}
static IntegerAttr ownerWidth(Operation &space) {
  if (auto physical = space.getAttrOfType<IntegerAttr>("block.matrix_rows"))
    return physical;
  return space.getAttrOfType<IntegerAttr>("block.owner_tile");
}
bool coversPrefixWithOneStrip(scf::ForOp loop, Operation &space,
                             const intentdsl::compiler::TargetProfile &p) {
  if (!matchPrefixCarry(loop))
    return false;
  auto extent = getConstantIntValue(loop.getUpperBound());
  auto fn = space.getParentOfType<func::FuncOp>();
  auto plan = classifyMemberStrip(fn, space, 1, loop, p,
                                  p.services.get<CallFacts>());
  return extent && plan && plan->width >= *extent;
}
void planOwnerStrips(func::FuncOp fn, const intentdsl::compiler::TargetProfile &p) {
  auto &space = fn.front().front();
  auto rows = ownerWidth(space);
  if (!rows)
    return;
  auto *facts = p.services.get<CallFacts>();
  proveDistinctMemberStores(fn, space, facts);
  space.walk([&](scf::ForOp loop) {
    // Commit guards only after checking the entire body, including all
    // subsequent reads and alias groups. The classifier below verifies
    // the resulting predicates again without relying on a marker.
    if (rows.getInt() == 1 && !loop.getNumResults() && loop->getParentOfType<scf::ForOp>()) {
      SmallVector<OverwrittenSlice> overwritten;
      if (independentSlices(fn, space, loop, facts, &overwritten)) {
        for (auto [first, left, right] : overwritten) {
          OpBuilder b(loop);
          auto loc = first.getLoc();
          Value distinct = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, left, right);
          if (auto branch = dyn_cast<scf::IfOp>(first->getParentOp())) {
            b.setInsertionPoint(branch);
            Value active = b.create<arith::AndIOp>(loc, branch.getCondition(), distinct);
            branch.getConditionMutable().assign(active);
            continue;
          }
          b.setInsertionPoint(first);
          auto guard = b.create<scf::IfOp>(loc, distinct, false);
          first->moveBefore(guard.thenBlock()->getTerminator());
        }
      }
    }
    if (auto strip =
            classifyMemberStrip(fn, space, rows.getInt(), loop, p, facts)) {
      // The arithmetic remains in the author's SCF for consumers that stage
      // it in local storage; register-tile consumers use the member extent.
      hoistOwnerScalars(loop, [](Operation *) { return false; });
      setMemberStrip(loop, strip->width);
      if (auto strategy = prefixStrategy(strip->indexedPrefix); !strategy.empty())
        loop->setAttr("block.indexed_prefix", Builder(fn).getStringAttr(strategy));
    }
  });
}
LogicalResult verifyOwnerStrips(func::FuncOp fn,
                                const intentdsl::compiler::TargetProfile &p) {
  auto &space = fn.front().front();
  auto rows = ownerWidth(space);
  return failure(space
                     .walk([&](scf::ForOp loop) {
                       if (auto width = loop->getAttr("block.member_strip")) {
                         auto proof = rows ? classifyMemberStrip(
                                                 fn, space, rows.getInt(), loop, p)
                                           : std::nullopt;
                         auto strategy = loop->getAttrOfType<StringAttr>("block.indexed_prefix");
                         auto strip = dyn_cast<iblock::MemberStripAttr>(width);
                         if (!proof || !strip || strip.getWidth() != proof->width ||
                             prefixStrategy(proof->indexedPrefix) !=
                                 (strategy ? strategy.getValue() : StringRef())) {
                           loop.emitOpError("member strip requires independent "
                                            "accesses or associative carries");
                           return WalkResult::interrupt();
                         }
                       }
                       return WalkResult::advance();
                     })
                     .wasInterrupted());
}
} // namespace intentdsl::block
