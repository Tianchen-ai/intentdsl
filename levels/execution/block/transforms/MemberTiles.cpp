#include "StripProjection.h"
#include "StableSelection.h"
#include "IndexedCarries.h"
#include "StripPrefix.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/levels/structured/shared/ir/Moments.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
// Reduce positions first. Recovering the winning bits preserves signed zero
// and NaN payloads even on targets without a native gather primitive.
static SmallVector<Value> reduceWinners(StripProjection &s, Fragment candidate,
                                        Value positions, scf::ForOp strip,
                                        ExtremeCarry carry, bool neutral) {
  auto &t = s.t;
  Axis domain = candidate.axis == Axis::Owner || candidate.axis == Axis::Both
                    ? Axis::Both
                    : Axis::Member;
  unsigned axis = domain == Axis::Both ? 1 : 0;
  Value x = s.expand(candidate, domain);
  Value live = s.inside ? s.expand({s.inside, Axis::Member}, domain) : Value();
  Value index = s.expand({positions, Axis::Member}, domain);
  auto cmp = [&](arith::CmpFPredicate pred, Value a, Value b) -> Value {
    return t.b.create<arith::CmpFOp>(t.loc, pred, a, b);
  };
  auto element = cast<FloatType>(t.elem(x.getType()));
  // For a complete row the member coordinate is its true logical index.
  // Carry the payload through the reduction instead of broadcasting a
  // winner back to every lane and reducing its payload a second time.
  if (neutral && domain == Axis::Both && t.access.stableRowPick &&
      s.width > 1 && s.width <= INT32_MAX && (element.isF32() || element.isF16())) {
    auto [ranks, bits] = rankedBits(t, x, carry.maximum);
    auto [payload, position] = t.access.stableRowPick(t, ranks, bits);
    if (element.isF16())
      payload = t.b.create<arith::TruncIOp>(
          t.loc, s.type(Axis::Owner, t.b.getI16Type()), payload);
    Value winner = t.b.create<arith::BitcastOp>(
        t.loc, s.type(Axis::Owner, element), payload);
    Value wide = t.b.create<arith::ExtUIOp>(
        t.loc, s.type(Axis::Owner, t.b.getI64Type()), position);
    SmallVector<Value> next(strip.getRegionIterArgs());
    next[carry.value] = t.like(winner, next[carry.value].getType());
    next[carry.index] = t.like(wide, next[carry.index].getType());
    return next;
  }
  if (carry.strictImprovement) {
    Value number = cmp(arith::CmpFPredicate::OEQ, x, x);
    if (live) number = t.b.create<arith::AndIOp>(t.loc, number, live);
    live = number;
  }
  Value position = stablePosition(t, x, index, carry.maximum, axis, live);
  Value hit = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq, index,
                                        t.broadcast(position, index.getType()));
  if (live) hit = t.b.create<arith::AndIOp>(t.loc, hit, live);
  Type bitsType = s.type(domain, t.b.getIntegerType(element.getWidth()));
  Value bits = t.b.create<arith::BitcastOp>(t.loc, bitsType, x);
  Value zero = t.b.create<arith::ConstantIntOp>(t.loc, 0, element.getWidth());
  Value selected = t.select(hit, bits, t.like(zero, bitsType));
  if (element.getWidth() < 32)
    selected = t.b.create<arith::ExtUIOp>(
        t.loc, s.type(domain, t.b.getI32Type()), selected);
  Value one = t.reduce(selected, "sum", axis);
  if (element.getWidth() < 32)
    one = t.b.create<arith::TruncIOp>(
        t.loc,
        domain == Axis::Both
            ? s.type(Axis::Owner, t.b.getIntegerType(element.getWidth()))
            : Type(t.b.getIntegerType(element.getWidth())),
        one);
  Value winner = t.b.create<arith::BitcastOp>(
      t.loc,
      domain == Axis::Both ? s.type(Axis::Owner, element) : Type(element), one);
  SmallVector<Value> next(strip.getRegionIterArgs());
  Value prev = next[carry.value], pi = next[carry.index];
  position = t.like(position, pi.getType());
  winner = t.like(winner, prev.getType());
  // With no incoming competitor, an index-only caller need not recover
  // the winning float just to compare it to the initial sentinel.
  if (neutral) {
    next[carry.value] = winner;
    next[carry.index] = position;
    return next;
  }
  if (carry.strictImprovement) {
    // No live candidate yields the sentinel. The recovered zero bits in
    // that case must not replace a negative incumbent (or its index).
    Value found = t.b.create<arith::CmpIOp>(
        t.loc, arith::CmpIPredicate::ne, position,
        t.like(t.integer(INT64_MAX), position.getType()));
    Value better = cmp(carry.maximum ? arith::CmpFPredicate::OGT
                                     : arith::CmpFPredicate::OLT, winner, prev);
    Value take = t.b.create<arith::AndIOp>(t.loc, found, better);
    next[carry.value] = t.select(take, winner, prev);
    next[carry.index] = t.select(take, position, pi);
    return next;
  }
  Value leftNan = cmp(arith::CmpFPredicate::UNO, prev, prev),
        rightNan = cmp(arith::CmpFPredicate::UNO, winner, winner);
  Value earlier =
      t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::sle, pi, position);
  Value better =
      cmp(carry.maximum ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT,
          prev, winner);
  Value tie = t.b.create<arith::AndIOp>(
      t.loc, earlier, cmp(arith::CmpFPredicate::OEQ, prev, winner));
  Value prefer =
      t.select(leftNan,
               t.select(rightNan, earlier,
                        t.like(t.b.create<arith::ConstantIntOp>(t.loc, 1, 1),
                               earlier.getType())),
               t.b.create<arith::OrIOp>(t.loc, better, tie));
  next[carry.value] = t.select(prefer, prev, winner);
  next[carry.index] = t.select(prefer, pi, position);
  return next;
}
} // namespace

FailureOr<SmallVector<Value>> OwnerTiles::projectMemberPoints(
    StripProjection &s, scf::ForOp source, std::optional<ExtremeCarry> extreme) {
  int64_t width = s.width;
  bool indexedMap = bool(indexedMemberUpdate(source));
  if (indexedMap)
    s.reduction = false;
  s.memberPayload = indexedCarryExtent(source);
  auto prefix = matchPrefixCarry(source);
  if (isMemoryPrefix(source)) {
    s.memoryPrefix = source.getInitArgs().front().getDefiningOp();
    auto kind = source->getAttrOfType<StringAttr>("block.indexed_prefix");
    s.indexedPrefix = kind && kind.getValue() == "sorted_memory"
                          ? IndexedPrefix::SortedMemory
                          : IndexedPrefix::Memory;
  } else if (auto strategy = source->getAttrOfType<StringAttr>("block.indexed_prefix")) {
    s.indexedPrefix = strategy.getValue() == "pairwise" ? IndexedPrefix::Pairwise
                                                       : IndexedPrefix::Sorted;
  }
  if (prefix) {
    Value carriedView =
        s.memoryPrefix ? cast<kir::OwnerSlice>(s.memoryPrefix).getOwnerView()
                       : Value();
    bool hoistExtraReads = s.indexedPrefix != IndexedPrefix::SortedMemory &&
                           !(s.indexedPrefix == IndexedPrefix::Sorted &&
                             !access.nativeTileGather);
    stagePrefixPoints(source, *prefix, carriedView, hoistExtraReads);
    program->setAttr("block.prefix_pipeline", b.getUnitAttr());
  }
  if (s.memberPayload || prefix)
    s.singleOwner = true;
  Value limit = widen(s.capture(source.getUpperBound()));
  if (isa<RankedTensorType>(limit.getType()))
    limit = reduce(limit, "max", 0);
  Value begin = widen(s.capture(source.getLowerBound()));
  if (rows == 1 && isa<RankedTensorType>(begin.getType()))
    begin = reduce(begin, "max", 0);
  auto split = space.getAttrOfType<IntegerAttr>("block.fold_split");
  bool tiledMap = space.hasAttr("block.map_strip");
  Value panelOffset;
  if (tiledMap) {
    panelOffset = split ? b.create<arith::MulIOp>(loc, pid(1), integer(width))
                        : begin;
  } else if (split) {
    int64_t extent = atomicFoldExtent(&space);
    int64_t span = llvm::divideCeil(extent, split.getInt() * width) * width;
    begin = b.create<arith::MulIOp>(loc, pid(1), integer(span));
    Value end = b.create<arith::AddIOp>(loc, begin, integer(span));
    limit = b.create<arith::MinSIOp>(loc, limit, end);
  }
  // Only the physical strip count becomes constant. Use the original
  // dynamic limit below for every predicate, including the last lane.
  auto [strip, domain] = tiledMap || s.oneMaskedStrip
                             ? s.createRange(source, integer(0), integer(width))
                             : s.createRange(source, begin, limit);
  for (StringRef attr : {"kir.reassociate", "kir.permutable_reduction", "block.online_normalization"})
    if (auto value = source->getAttr(attr); value &&
        space.hasAttr("block.row_projection"))
      strip->setAttr(attr, value);
  memberStrips.push_back(strip);
  s.memberAnchor = strip;
  Value stripBase = tiledMap ? Value(b.create<arith::AddIOp>(
                                   loc, panelOffset, domain.getLowerBound()))
                             : domain.getLowerBound();
  Value indices = stepped(stripBase, width);
  auto lo = getConstantIntValue(source.getLowerBound());
  auto hi = getConstantIntValue(source.getUpperBound());
  // For an ordinary map, only a complete, active owner and an exact
  // unpartitioned column domain justify eliding the range predicate.
  // Keep all user-authored load/store guards in the projection.
  bool plainMap = !source.getNumResults() && !split && !tiledMap &&
                  !s.memberPayload && !s.base && exactOwners &&
                  s.active == active && !s.reduction && lo && *lo == 0 &&
                  getConstantIntValue(source.getStep()) == 1;
  bool full = (plainMap || s.reduction || indexedMap || tiledMap ||
               space.hasAttr("block.row_projection")) &&
              lo && hi && *lo >= 0 && *hi >= *lo &&
              (!tiledMap || *lo == 0) &&
              (*hi - *lo) % width == 0;
  Value inside;
  bool completeSelection = extreme && full && width > 0 && !split && !tiledMap && !s.base &&
                           !s.memberPayload && lo && *lo == 0 && hi && *hi == width &&
                           getConstantIntValue(source.getStep()) == 1;
  bool neutral = completeSelection && neutralExtremeAtZero(source, *extreme);
  if ((!full || extreme) && !completeSelection)
    inside = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, indices,
                                     like(limit, indices.getType()));
  if (!full && s.reduction)
    indices = select(inside, indices,
                     like(b.create<arith::SubIOp>(loc, limit, integer(1)),
                          indices.getType()));
  s.inside = inside;
  // A split map emits one strip per program. Only a bijection between
  // program indices and full strips proves the lane predicate redundant.
  bool exactMap = tiledMap && !s.reduction && !s.base && !s.memberPayload &&
                  !source.getNumResults() && lo && *lo == 0 && hi && *hi > 0 &&
                  getConstantIntValue(source.getStep()) == 1 &&
                  *hi % width == 0 && *hi / width == (split ? split.getInt() : 1);
  // A single complete reduction strip has no lane tail, irrespective of
  // how many independent rows share its CTA. Prove this locally so that
  // its read and a later full map can reuse the same tile. Explicit branch
  // conditions are still projected by the access lowering.
  bool sameRow = (program->hasAttr("block.resident_row") ||
                  (s.reduction && !tiledMap && getConstantIntValue(source.getStep()) == 1)) &&
                 full && !split && !s.base && !s.memberPayload &&
                 lo && *lo == 0 && hi && *hi == width;
  if (indexedMap || plainMap || exactMap || sameRow)
    s.full = !inside && exactOwners && s.active == active;
  domain.getRegion().takeBody(source.getRegion());
  Block &points = *domain.getBody();
  s.placements[points.getArgument(0)] = {indices, Axis::Member};
  // A flattened pair of axes frequently appears as (i / n, owner, i % n).
  // Recover a complete row or a packet dividing it exactly. For the
  // latter, the quotient is constant across the packet and the
  // remainder of its first lane is the physical column origin.
  // The proof concerns addresses only. It leaves the reduction tree intact.
  if (s.reduction && !split && !tiledMap && !inside && !s.base && !s.memberPayload &&
      exactOwners && rows == 1 && s.active == active && lo && *lo == 0 && hi &&
      getConstantIntValue(source.getStep()) == 1 && llvm::isPowerOf2_64(width) &&
      *hi > 0 && *hi % width == 0) {
    for (auto load : points.getOps<memref::LoadOp>()) {
      auto coord = load.getIndices();
      auto arg = dyn_cast<BlockArgument>(load.getMemRef());
      if (coord.size() != 3 || !arg || arg.getOwner() != &fn.front() ||
          fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
        continue;
      auto sizes = shape(arg);
      auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
      if (!sizes || sizes.size() != 3 || !strides || strides.size() != 3 || strides[2] != 1)
        continue;
      int64_t pitch = sizes[2];
      if (pitch <= 0 || !llvm::isPowerOf2_64(pitch) || pitch % width ||
          *hi % pitch || *hi / pitch != sizes[0])
        continue;
      auto leading = coord[0].getDefiningOp<arith::DivUIOp>();
      auto trailing = coord[2].getDefiningOp<arith::RemUIOp>();
      if (!leading || !trailing || leading.getLhs() != trailing.getLhs() ||
          getConstantIntValue(leading.getRhs()) != pitch ||
          getConstantIntValue(trailing.getRhs()) != pitch)
        continue;
      Value position = leading.getLhs();
      if (auto add = position.getDefiningOp<arith::AddIOp>();
          add && getConstantIntValue(add.getRhs()) == 0)
        position = add.getLhs();
      if (position != points.getArgument(0))
        continue;
      Value row = b.create<arith::ShRUIOp>(loc, stripBase, integer(llvm::Log2_64(pitch)));
      Value column;
      if (pitch != width)
        column = b.create<arith::RemUIOp>(loc, stripBase, integer(pitch));
      s.contiguousSlices[load] = {row, column};
    }
    if (overlapRegisterWords > 0 && s.contiguousSlices.size() == 1 &&
        (!source->hasAttr("block.moments") || source->hasAttr("block.partial_moments")))
      strip->setAttr("block.overlap_member_reads", b.getUnitAttr());
  }
  auto yield = cast<scf::YieldOp>(points.getTerminator());
  struct Reduction {
    StringRef algebra;
    TypedAttr neutral;
    arith::FastMathFlagsAttr fastmath;
  };
  SmallVector<Reduction> reductions;
  bool moments = source->hasAttr("block.moments");
  bool partialMoments = moments && source->hasAttr("block.partial_moments");
  // Reassociate only the single-use combiners proved by matchReduction.
  if (indexedMap) {
    Value old = strip.getRegionIterArgs().front();
    PatternRewriter rw(fn.getContext());
    auto put = yield.getOperand(0).getDefiningOp<tensor::InsertOp>();
    yield->setOperands(put.getScalar());
    rw.eraseOp(put);
    for (auto read : llvm::make_early_inc_range(points.getOps<tensor::ExtractOp>())) {
      assert(read.getTensor() == points.getArgument(1));
      s.replace(read, old, Axis::Both, rw);
    }
  } else if (moments) {
    auto sample = momentSample(points);
    if (!sample)
      return source.emitError("moments carry has no sample"), failure();
    yield->setOperands(sample);
    for (auto *op = yield->getPrevNode(); op;) {
      auto *previous = op->getPrevNode();
      if (isOpTriviallyDead(op))
        op->erase();
      op = previous;
    }
  } else if (extreme) {
    auto pick = yield.getOperand(extreme->value).getDefiningOp<arith::SelectOp>();
    Value candidate = extreme->strictImprovement ? pick.getTrueValue() : pick.getFalseValue();
    yield->setOperands(candidate);
    for (auto *op = yield->getPrevNode(); op;) {
      auto *prev = op->getPrevNode();
      if (isOpTriviallyDead(op))
        op->erase();
      op = prev;
    }
  } else if (!prefix)
    for (auto [i, state] : llvm::enumerate(strip.getRegionIterArgs())) {
      Operation *comb = yield.getOperand(i).getDefiningOp();
      Value arg = points.getArgument(i + 1);
      if (!isa_and_nonnull<arith::AddIOp, arith::MinSIOp, arith::MaxSIOp,
                           arith::AddFOp, arith::MaxNumFOp>(comb) ||
          !comb->hasOneUse() ||
          (comb->getOperand(0) != arg && comb->getOperand(1) != arg))
        return source.emitError("member strip lost its reduction combiner"),
               failure();
      StringRef algebra = isa<arith::MinSIOp>(comb) ? "min"
                          : isa<arith::MaxSIOp, arith::MaxNumFOp>(comb) ? "max"
                                                                      : "sum";
      auto element = elem(state.getType());
      TypedAttr neutral;
      if (isa<arith::MaxNumFOp>(comb))
        neutral = b.getFloatAttr(element, -INFINITY);
      else if (isa<arith::AddFOp>(comb))
        neutral = b.getFloatAttr(element, 0);
      else if (s.memberPayload) {
        neutral = *arith::getNeutralElement(comb);
        if (auto splat = dyn_cast<SplatElementsAttr>(neutral))
          neutral = splat.getSplatValue<TypedAttr>();
      } else {
        unsigned bits = element.getIntOrFloatBitWidth();
        neutral = b.getIntegerAttr(element, algebra == "min" ? APInt::getSignedMaxValue(bits)
                                          : algebra == "max" ? APInt::getSignedMinValue(bits)
                                                             : APInt(bits, 0));
      }
      reductions.push_back({algebra, neutral,
                            comb->getAttrOfType<arith::FastMathFlagsAttr>("fastmath")});
      yield->setOperand(i, comb->getOperand(comb->getOperand(0) == arg ? 1 : 0));
      comb->erase();
    }
  RewritePatternSet patterns(fn.getContext());
  populateStripProjection(patterns, s);
  if (prefix)
    populateStripPrefixes(patterns, s, points.getArgument(1),
                          s.memoryPrefix ? Value() : strip.getRegionIterArgs().front(),
                          *prefix);
  walkAndApplyPatterns(domain, FrozenRewritePatternSet(std::move(patterns)));
  b.setInsertionPoint(yield);
  SmallVector<Value> next;
  if (indexedMap) {
    Value old = strip.getRegionIterArgs().front();
    Value value = s.expand(s.get(yield.getOperand(0)), Axis::Both);
    next.push_back(inside ? select(s.expand({inside, Axis::Member}, Axis::Both),
                                   value, old)
                          : value);
  } else if (moments) {
    Value sample = s.expand(s.get(yield.getOperand(0)), Axis::Both);
    Value mask = s.mask(Axis::Both);
    if (!mask)
      mask = like(b.create<arith::ConstantIntOp>(loc, 1, 1),
                  s.type(Axis::Both, b.getI1Type()));
    auto count = shaped({rows}, b.getI32Type());
    auto floatRow = shaped({rows}, b.getF32Type());
    auto type = TupleType::get(b.getContext(), {count, floatRow, floatRow});
    Value bn, bm, bv;
    auto state = strip.getRegionIterArgs();
    Value an = state[0];
    // In a complete unpartitioned traversal every partial summary begins
    // empty and receives exactly one sample per member strip. A ragged
    // final strip or a masked owner still needs independent lane counts.
    bool uniform = partialMoments && exactOwners && !inside && !s.base && !split &&
                   s.active == active && lo && *lo == 0 && hi && *hi > 0 &&
                   *hi <= INT32_MAX && *hi % width == 0 && llvm::isPowerOf2_64(width) &&
                   getConstantIntValue(source.getStep()) == 1 &&
                   matchPattern(source.getInitArgs().front(), m_Zero());
    if (partialMoments) {
      // A masked member contributes the zero-count identity. No horizontal
      // collective occurs until all input slices have been visited.
      auto counts = shaped({rows, width}, b.getI32Type());
      auto samples = shaped({rows, width}, b.getF32Type());
      auto zeros = like(b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0)), samples);
      if (uniform) {
        Value index = b.create<arith::ShRUIOp>(loc, stripBase, integer(llvm::Log2_64(width)));
        an = b.create<arith::TruncIOp>(loc, b.getI32Type(), index);
        bn = b.create<arith::ConstantIntOp>(loc, 1, 32);
        bm = sample;
      } else {
        bn = select(mask, like(b.create<arith::ConstantIntOp>(loc, 1, 32), counts),
                    like(b.create<arith::ConstantIntOp>(loc, 0, 32), counts));
        bm = select(mask, sample, zeros);
      }
      bv = zeros;
    } else {
      auto summary = b.create<iblock::Dialect_summary_reduceOp>(loc, type, sample, mask);
      bn = b.create<iblock::Dialect_summary_fieldOp>(loc, count, summary, 0);
      bm = b.create<iblock::Dialect_summary_fieldOp>(loc, floatRow, summary, 1);
      bv = b.create<iblock::Dialect_summary_fieldOp>(loc, floatRow, summary, 2);
    }
    auto merged = shared::mergeMoments(
        b, loc, {an, state[1], state[2]}, {bn, bm, bv},
        [&](Value x, Type type) { return x.getType() == type ? x : like(x, type); },
        [&](Value cond, Value x, Value y) { return select(cond, x, y); });
    if (uniform)
      merged[0] = like(merged[0], state[0].getType());
    next.assign(merged.begin(), merged.end());
  } else if (extreme)
    next = reduceWinners(s, s.get(yield.getOperand(0)), indices, strip,
                         *extreme, neutral);
  else if (s.memoryPrefix)
    writeMemoryPrefix(s);
  else if (prefix)
    next.push_back(yield.getOperand(0));
  else
    for (auto [term, acc, reduction] : llvm::zip_equal(
             yield.getOperands(), strip.getRegionIterArgs(), reductions)) {
      auto [algebra, identity, fastmath] = reduction;
      auto fragment = s.get(term);
      Axis axis = s.join(fragment.axis, Axis::Member);
      Value v = s.expand(fragment, axis, s.memberPayload);
      if (inside) {
        Value neutral = b.create<arith::ConstantOp>(loc, identity);
        Value live = s.expand({inside, Axis::Member}, axis, s.memberPayload);
        v = select(live, v, like(neutral, v.getType()));
      }
      auto sum = reduce(v, algebra, s.memberPayload || axis == Axis::Both ? 1 : 0);
      Value total = s.memberPayload ? broadcast(sum, acc.getType(), 1)
                                    : like(sum, acc.getType());
      if (isa<FloatType>(elem(acc.getType()))) {
        auto flags = fastmath ? fastmath.getValue() : arith::FastMathFlags::none;
        next.push_back(algebra == "max"
                           ? Value(b.create<arith::MaxNumFOp>(loc, acc, total, flags))
                           : Value(b.create<arith::AddFOp>(loc, acc, total, flags)));
      } else if (algebra == "min")
        next.push_back(b.create<arith::MinSIOp>(loc, acc, total));
      else if (algebra == "max")
        next.push_back(b.create<arith::MaxSIOp>(loc, acc, total));
      else
        next.push_back(b.create<arith::AddIOp>(loc, acc, total));
    }
  IRRewriter rw(b);
  rw.eraseOp(yield);
  // Projected values dominate their uses independently of the scalar IV.
  rw.inlineBlockBefore(&points, domain,
                       SmallVector<Value>(points.getNumArguments()));
  rw.eraseOp(strip.getBody()->getTerminator());
  rw.eraseOp(domain);
  b.setInsertionPointToEnd(strip.getBody());
  b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(strip);
  if (partialMoments) {
    auto count = shaped({rows}, b.getI32Type());
    auto floatRow = shaped({rows}, b.getF32Type());
    auto type = TupleType::get(b.getContext(), {count, floatRow, floatRow});
    auto summary = b.create<iblock::Dialect_summary_collectOp>(
        loc, type, strip.getResult(0), strip.getResult(1), strip.getResult(2));
    SmallVector<Value> fields;
    for (int i = 0; i != 3; ++i)
      fields.push_back(b.create<iblock::Dialect_summary_fieldOp>(
          loc, type.getType(i), summary, i));
    return fields;
  }
  if (s.memberPayload &&
      ((access.nativeTileHistogram && (!prefix || s.indexedPrefix == IndexedPrefix::Pairwise)) ||
       (!prefix && access.countStrip && access.countStrip(s.memberPayload, s.width))))
    useNativeHistograms(strip);
  return SmallVector<Value>(strip.getResults());
}
} // namespace intentdsl::block
