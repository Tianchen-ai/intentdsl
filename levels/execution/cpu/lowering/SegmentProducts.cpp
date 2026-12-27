#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/SegmentLayout.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "MemberFields.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include <limits>

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using Vals = SmallVector<Value>;
} // namespace

void formPrefixPanel(const shared::SegmentProducts &, OrderedOwnerSpace,
                     const RowMachine &, const SegmentLayout &, int64_t);

bool vectorizeSegmentProducts(OrderedOwnerSpace space,
                              const RowMachine &machine, bool automaticWidth) {
  auto fn = space->getParentOfType<func::FuncOp>();
  auto plan = shared::SegmentProducts::get(fn, *space, /*acceptFields=*/true);
  auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
  auto inner = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto grain = space->getAttrOfType<IntegerAttr>("cpu.grain");
  int64_t lanes = machine.vectorBits / 32;
  if (!plan || !batch || !grain)
    return false;
  auto &p = *plan;
  Block &body = space.getBody().front();
  Location loc = space.getLoc();
  OpBuilder b(body.getTerminator());
  shared::FieldMaps fields{p.fields, b, loc};
  if (!fields.check(fn, body.getNumArguments()))
    return false;
  auto owners = space->getAttrOfType<IntegerAttr>("cpu.owners");
  auto layout = planSegmentLayout(p, *space, machine, grain.getInt(), automaticWidth,
                                  owners ? owners.getInt() : 0, inner,
                                  batch.getInt(), fields.count);
  if (!layout)
    return false;
  if (layout->matrix) {
    formPrefixPanel(p, space, machine, *layout, fields.count);
    return true;
  }
  int64_t axis = inner ? inner.getInt() : body.getNumArguments() - 1;
  int64_t m = layout->rows;
  int64_t parts = p.columns / lanes;
  while (&body.front() != &body.back())
    body.back().getPrevNode()->erase();
  b.setInsertionPoint(body.getTerminator());
  // All accesses, including score-to-weight reuse for the single-row
  // remainder, belong to this fully materialized panel.
  space->setAttr("cpu.owner_batch", b.getI64IntegerAttr(m));
  space->setAttr("cpu.explicit_owner_group", b.getUnitAttr());
  int64_t slots = p.width * m;
  space->setAttr("cpu.score_cache", b.getI64IntegerAttr(slots));
  Value scores = b.create<LocalBuffer>(
      loc, MemRefType::get({slots}, b.getF32Type()), b.getI64IntegerAttr(slots),
      TypeAttr::get(b.getF32Type()), b.getStringAttr("score_cache"));
  auto idx = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto plus = [&](Value x, Value y) -> Value {
    return b.create<arith::AddIOp>(loc, x, y);
  };
  auto f32 = b.getF32Type(), f16 = b.getF16Type();
  auto packet = VectorType::get({lanes}, f32),
       narrow = VectorType::get({lanes}, f16);
  auto fp = [&](float x) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x));
  };
  Value zero = fp(0), one = fp(1),
        neg = fp(-std::numeric_limits<float>::infinity());
  Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(f16));
  Value start = idx(0), step = idx(1), span = idx(p.width);
  auto indices = [&](ArrayRef<Value> prefix, Value i, Value j) {
    Vals ix(prefix);
    ix.append({i, j});
    return ix;
  };
  auto load = [&](Value view, ArrayRef<Value> prefix, Value i,
                  Value j) -> Value {
    auto read = b.create<vector::TransferReadOp>(
        loc, narrow, view, indices(prefix, i, j), pad, ArrayRef<bool>{true});
    return b.create<arith::ExtFOp>(loc, packet, read.getResult());
  };
  auto splat = [&](Value v) -> Value {
    return b.create<vector::BroadcastOp>(loc, packet, v);
  };
  auto sub = [&](Value x, Value y) -> Value {
    return b.create<arith::SubFOp>(loc, x, y);
  };
  auto add = [&](Value x, Value y) -> Value {
    return b.create<arith::AddFOp>(loc, x, y);
  };
  auto mul = [&](Value x, Value y) -> Value {
    return b.create<arith::MulFOp>(loc, x, y);
  };
  auto choose = [&](Value cond, Value yes, Value no) -> Value {
    return b.create<arith::SelectOp>(loc, cond, yes, no);
  };
  auto exp = [&](Value x) -> Value {
    auto e = b.create<math::Exp2Op>(loc, x, arith::FastMathFlags::afn);
    e->setAttr("denormal-fp-math", b.getStringAttr("preserve-sign"));
    return e;
  };
  auto loop = [&](Value end, Value inc, ValueRange seed, auto emit) {
    return b.create<scf::ForOp>(
        loc, start, end, inc, seed,
        [&](OpBuilder &at, Location, Value i, ValueRange old) {
          OpBuilder::InsertionGuard guard(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          auto vals = emit(i, old);
          b.create<scf::YieldOp>(loc, vals);
        });
  };
  Value factor = b.create<arith::ConstantOp>(loc, p.factor);
  Value scale = mul(p.scale, factor), empty = splat(zero);
  Vals source(body.getArguments().drop_back()), row, offsets, bases;
  SmallVector<Vals, 4> queries, outer;
  if (p.groups)
    for (auto [i, n] : llvm::enumerate(p.groups.asArrayRef()))
      if (n > 1)
        source[i] = b.create<arith::DivSIOp>(loc, source[i], idx(n));
  for (int64_t j = 0; j < std::max(p.depth, p.columns); j += lanes)
    offsets.push_back(idx(j));
  Vals init;
  const int64_t stateSize = 1 + fields.count + parts, pieceSize = stateSize - 1;
  for (int64_t r = 0; r < m; r++) {
    Vals args(body.getArguments());
    if (r)
      args[axis] = plus(args[axis], idx(r));
    row.push_back(args.pop_back_val());
    outer.push_back(args);
    bases.push_back(idx(r * p.width));
    Vals q;
    for (int64_t j = 0; j < p.depth / lanes; ++j)
      q.push_back(load(p.rows, args, row[r], offsets[j]));
    queries.push_back(q);
    init.push_back(neg);
    init.append(fields.count, zero);
    init.append(parts, empty);
  }
  Value limit = idx(p.memberCount);
  if (p.bounded)
    limit = b.create<arith::MinSIOp>(loc, limit, plus(row.back(), step));
  auto segment = loop(limit, span, init, [&](Value base, ValueRange old) {
    Value live = span;
    if (p.memberCount % p.width) {
      Value left = b.create<arith::SubIOp>(loc, idx(p.memberCount), base);
      live = b.create<arith::MinSIOp>(loc, span, left);
    }
    // The first product has m row accumulators for each K vector.
    auto peak = loop(live, step, Vals(m, neg), [&](Value i, ValueRange acc) {
      Value j = plus(base, i);
      Vals sums(m, empty), peaks;
      for (int64_t k = 0; k < p.depth / lanes; k++) {
        Value key = load(p.members, source, j, offsets[k]);
        for (int64_t r = 0; r < m; r++)
          sums[r] = b.create<vector::FMAOp>(loc, queries[r][k], key, sums[r]);
      }
      for (int64_t r = 0; r < m; r++) {
        Value dot = b.create<vector::ReductionOp>(
            loc, vector::CombiningKind::ADD, sums[r], zero,
            arith::FastMathFlags::reassoc | arith::FastMathFlags::contract);
        Value score = mul(dot, scale);
        if (!p.groups) {
          auto visible = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                                 j, row[r]);
          score = choose(visible, score, neg);
        }
        b.create<BufferStore>(loc, score, scores,
                              ValueRange{plus(bases[r], i)});
        peaks.push_back(b.create<arith::MaxNumFOp>(loc, acc[r], score));
      }
      return peaks;
    });
    // Every prior nonempty prefix contains member zero. Its validity is
    // independent of the peak, which may itself equal negative infinity.
    Value prior;
    if (p.memberValidity)
      prior = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, base, start);
    Vals next, valid, origin, alpha, beta, carry, seeds;
    for (int64_t r = 0; r < m; r++) {
      Value before = old[r * stateSize], local = peak.getResult(r);
      next.push_back(b.create<arith::MaxNumFOp>(loc, before, local));
      valid.push_back(p.memberValidity
          ? Value(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, base, row[r]))
          : Value(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, local, neg)));
      origin.push_back(p.fields ? choose(valid[r], p.joined ? next[r] : local, zero)
                                : p.joined ? next[r] : choose(valid[r], local, zero));
      Value aScale = exp(sub(before, next[r]));
      if (p.fields && !p.memberValidity)
        aScale = choose(b.create<arith::CmpFOp>(
            loc, arith::CmpFPredicate::OGT, before, neg), aScale, zero);
      alpha.push_back(prior ? choose(prior, aScale, zero) : aScale);
      beta.push_back(p.joined ? one : exp(sub(origin[r], next[r])));
      seeds.append(fields.count, zero);
      Value a = splat(alpha[r]);
      for (auto v : old.slice(r * stateSize + 1 + fields.count, parts)) {
        carry.push_back(mul(a, v));
        seeds.push_back(p.joined ? carry.back() : empty);
      }
    }
    // Finish all scalar exponentials and statistics before entering the
    // outer product. A call to libm must not spill the entire value panel on
    // each key. Reuse the same private scratch, consuming a score before
    // replacing it with its narrowed coefficient.
    Vals scalarSeed, panelSeed;
    for (int64_t r = 0; r < m; ++r) {
      auto oneRow = ValueRange(seeds).slice(r * pieceSize, pieceSize);
      llvm::append_range(scalarSeed, oneRow.take_front(fields.count));
      llvm::append_range(panelSeed, oneRow.drop_front(fields.count));
    }
    auto summary = loop(live, step, scalarSeed, [&](Value i, ValueRange acc) {
      Value j = plus(base, i);
      Vals out;
      for (int64_t r = 0; r < m; ++r) {
        Value index = plus(bases[r], i);
        Value score = b.create<BufferLoad>(loc, f32, scores, ValueRange{index});
        Value x = sub(score, origin[r]), w = exp(x);
        if (p.fields || p.memberValidity) {
          auto visible = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                                 j, row[r]);
          if (p.memberValidity || p.fields)
            w = choose(visible, w, zero);
          if (p.fields)
            x = choose(visible, x, zero);
        }
        for (auto v : memberFields(fields, fn, j, w, x))
          out.push_back(add(acc[out.size()], v));
        Value rounded = b.create<arith::TruncFOp>(loc, f16, w);
        Value coefficient = b.create<arith::ExtFOp>(loc, f32, rounded);
        b.create<BufferStore>(loc, coefficient, scores, ValueRange{index});
      }
      return out;
    });
    auto partial = loop(live, step, panelSeed, [&](Value i, ValueRange acc) {
      Value j = plus(base, i);
      Vals coeff, out(acc.size());
      for (int64_t r = 0; r < m; ++r) {
        auto w = b.create<BufferLoad>(loc, f32, scores,
                                      ValueRange{plus(bases[r], i)});
        coeff.push_back(splat(w));
      }
      for (int64_t k = 0; k < parts; k++) {
        Value value = load(p.values, source, j, offsets[k]);
        for (int64_t r = 0; r < m; ++r) {
          auto at = r * parts + k;
          out[at] = b.create<vector::FMAOp>(loc, coeff[r], value, acc[at]);
        }
      }
      return out;
    });
    Vals result;
    for (int64_t r = 0; r < m; r++) {
      auto previous = old.slice(r * stateSize, stateSize);
      auto piece = partial.getResults().slice(r * parts, parts);
      Value seen = prior ? prior : Value(b.create<arith::CmpFOp>(
          loc, arith::CmpFPredicate::OGT, previous[0], neg));
      Value delta = sub(choose(seen, previous[0], next[r]), next[r]);
      if (p.fields)
        delta = choose(seen, delta, zero);
      auto kept =
          fields.apply(1, alpha[r], delta, previous.slice(1, fields.count));
      Vals term(summary.getResults().slice(r * fields.count, fields.count));
      if (p.fields) {
        // Only the tensor contribution is guarded by present. Preserve
        // IEEE 0 * NaN in the independently rebased scalar fields.
        auto absent = fields.apply(1, zero, zero, term);
        if (!p.joined)
          term = fields.apply(1, beta[r], sub(origin[r], next[r]), term);
        for (size_t j = 0; j < term.size(); ++j)
          term[j] = choose(valid[r], term[j], absent[j]);
      } else if (!p.joined)
        term = fields.apply(1, beta[r], sub(origin[r], next[r]), term);
      result.push_back(next[r]);
      for (int64_t k = 0; k < fields.count; k++)
        result.push_back(
            p.fields ? add(kept[k], term[k])
                     : choose(valid[r], add(kept[k], term[k]), previous[1 + k]));
      for (int64_t k = 0; k < parts; k++) {
        Value v = piece[k];
        if (!p.joined)
          v = add(carry[r * parts + k], mul(splat(beta[r]), v));
        result.push_back(choose(valid[r], v, previous[1 + fields.count + k]));
      }
    }
    return result;
  });
  segment->setAttr("cpu.segment_panel", b.getUnitAttr());
  segment->setAttr("cpu.query_rows", b.getI64IntegerAttr(m));
  for (int64_t r = 0; r < m; r++) {
    auto elems = segment.getResults().slice(r * stateSize, stateSize);
    Value mass = elems[1];
    // The verified member count is positive, so every published row of
    // an inclusive prefix has at least one member after the last segment.
    Value den = mass;
    if (!p.memberValidity)
      den = choose(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, elems[0], neg),
                   mass, one);
    Value divisor = splat(den);
    for (int64_t k = 0; k < parts; k++) {
      Value v =
          b.create<arith::DivFOp>(loc, elems[1 + fields.count + k], divisor);
      Value rounded = b.create<arith::TruncFOp>(loc, narrow, v);
      b.create<vector::TransferWriteOp>(loc, rounded, p.result,
                                        indices(outer[r], row[r], offsets[k]),
                                        ArrayRef<bool>{true});
    }
    auto extra = fields.apply(2, den, {}, elems.slice(1, fields.count));
    for (auto [i, v] : llvm::enumerate(extra)) {
      Vals ix(outer[r]);
      ix.push_back(row[r]);
      b.create<memref::StoreOp>(loc, v, fields.destination(fn, i), ix);
    }
  }
  return true;
}
} // namespace intentdsl::cpu
