#include "PanelTiling.h"
#include "ProductWorkspace.h"
#include <limits>
#include <numeric>

namespace intentdsl::dsa::panel {
void PanelTiling::segmentProducts(const shared::SegmentProducts &p,
                                  ValueRange coords, const ProductFields &plan) {
  const int64_t d = p.depth, v = p.columns;
  ProductWorkspace arena(M, S, d, v, bankColumns, plan);
  shared::FieldMaps fields{p.fields, b, loc, plan.count};
  auto fp = b.getF32Type();
  auto half = [&](int64_t off) { return nramPtr(storage, cI64(off), halfTy); };
  auto full = [&](int64_t off) { return nramPtr(storage, cI64(off), fp); };
  Value rows = half(arena.rows), keys = half(arena.keys);
  Value values = half(arena.values), transposed = half(arena.transposed);
  Value scores = full(arena.scores), rounded = half(arena.narrowed);
  Value peak = full(arena.peak), mass = full(arena.mass);
  Value result = full(arena.result);
  Value update = arena.update == arena.result ? result : full(arena.update);
  Value centered = plan.centered ? full(arena.centered) : scores;
  SmallVector<Value> carries{mass}, partials{padding}, outputs;
  for (auto off : arena.carries)
    carries.push_back(full(off));
  for (auto off : arena.partials)
    partials.push_back(full(off));
  for (auto off : arena.publication)
    outputs.push_back(full(off));
  auto address = [&](Value view, Value first) {
    SmallVector<Value> index, stride;
    for (auto [axis, iv] : llvm::enumerate(coords.drop_back())) {
      Value coordinate = toI64(iv);
      if (p.groups && (view == p.members || view == p.values) &&
          p.groups[axis] != 1)
        coordinate = b.create<arith::DivSIOp>(loc, coordinate, cI64(p.groups[axis]));
      index.push_back(coordinate);
    }
    index.push_back(first);
    if (cast<MemRefType>(view.getType()).getRank() > int64_t(index.size()))
      index.push_back(cI64(0));
    for (unsigned i = 0; i < index.size(); ++i)
      stride.push_back(cI64(dimAttr(view, "block.strides", i)));
    return makeAddr(view, index, stride);
  };
  Value zero = cF32(0), one = cF32(1);
  Value neg = cF32(-std::numeric_limits<float>::infinity());
  Value scale = b.create<arith::MulFOp>(
      loc, p.scale, b.create<arith::ConstantOp>(loc, p.factor));
  auto exponent = [&](Value x) -> Value {
    auto op = b.create<math::Exp2Op>(loc, x, arith::FastMathFlags::afn);
    op->setAttr("denormal-fp-math", b.getStringAttr("preserve-sign"));
    return op;
  };
  auto local = [&](Operation *op, Value out, int64_t n, ValueRange inputs,
                   Value tmp = {}) {
    emitLocalMap(b, *op, out, cI64(n), true, inputs, {}, tmp);
    b.eraseOp(op);
  };
  auto multiply = [&](Value out, Value in, Value scalar, int64_t n) {
    local(b.create<arith::MulFOp>(loc, zero, one), out, n, {in, scalar});
  };
  auto narrow = [&](Value src, int64_t n) {
    local(b.create<arith::TruncFOp>(loc, halfTy, zero), rounded, n, {src},
          magScratch);
    fence(FenceScope::Compute);
  };
  auto reduce = [&](Operation *op, Value out, Value input) {
    emitPanelReduction(b, *op, out, panelWork, input, cI64(M), cI64(S),
                       cI64(S), {}, 0);
    b.eraseOp(op);
    fence(FenceScope::Compute);
  };
  auto each = [&](auto body) { forLoop(cI64(0), cI64(M), cI64(1), body); };
  // For a complete row group, repeat the M coefficients at zero source
  // pitch, then transpose into [row, column]. Both operands stay in the
  // existing score workspace. Short groups retain scalar broadcasts.
  bool grouped = M % bankColumns == 0 && v <= S;
  // Only aligned, geometrically live joins can advance every row at
  // once. Rows sharing one packet still have distinct peaks and masses.
  bool fullJoin = grouped && update == result;
  // The owner grid rounds up each individual plane. The final DMA in
  // either axis must not read the next plane or publish its padding.
  auto read = [&](Value local, Value view, Value first, int64_t count,
                  int64_t size, int64_t columns) {
    Value elements = cI64(size * columns);
    if (count % size) {
      Value live = min(cI64(size), sub(cI64(count), first));
      ifThen(lt(live, cI64(size)), [&] {
        auto pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(halfTy));
        fillVec(local, elements, pad);
        fence(FenceScope::All);
      });
      elements = mul(live, cI64(columns));
    }
    transfer(local, address(view, first), elements);
  };
  read(rows, p.rows, rowBase, p.rowCount, M, d);
  fillVec(peak, cI64(M), neg);
  for (Value state : carries)
    fillVec(state, cI64(M), zero);
  fillVec(result, cI64(M * v), zero);
  fence(FenceScope::All);
  Value end = cI64(p.memberCount);
  if (p.bounded)
    end = min(end, add(rowBase, cI64(M)));
  forLoop(cI64(0), end, cI64(S), [&](Value first) {
    read(keys, p.members, first, p.memberCount, S, d);
    read(values, p.values, first, p.memberCount, S, v);
    fence(FenceScope::Transfer);
    auto dot = b.create<arith::MulFOp>(loc, zero, one);
    product(dot, scores, rows, keys, d, S, false);
    multiply(scores, scores, scale, M * S);
    fence(FenceScope::Compute);

    // A dense projection sees every key, including keys after the query.
    // Only the physical padding of the final DMA is absent from its mass.
    auto maskSuffix = [&](Value buffer, Value fill) {
      if (p.groups && !(p.memberCount % S))
        return;
      auto limit = [&](Value row) -> Value {
        if (p.groups)
          return cI64(p.memberCount);
        return min(add(rowBase, add(row, cI64(1))), cI64(p.memberCount));
      };
      ifThen(lt(limit(cI64(0)), add(first, cI64(S))), [&] {
        if (!p.groups && p.memberCount % S == 0 && llvm::isPowerOf2_64(S)) {
          selectPrefix(buffer, buffer, fill, first);
          return;
        }
        // One aligned seed covers any clipped suffix. An unaligned or
        // short suffix is a byte copy, never a vector write to padding.
        fillVec(padding, cI64(S), fill);
        fence(FenceScope::Compute);
        each([&](Value r) {
          Value live = max(cI64(0), sub(limit(r), first));
          ifThen(lt(live, cI64(S)), [&] {
            transfer(offset(buffer, add(mul(r, cI64(S)), live)), padding,
                     sub(cI64(S), live));
          });
        });
      });
    };
    maskSuffix(scores, neg);
    fence(FenceScope::All);
    reduce(b.create<arith::MaxNumFOp>(loc, zero, one), panelRedOut, scores);
    // The first dot has released its conversion workspace. Reserve two
    // M-element slices until the second dot reuses it.
    Value delta = grouped && p.joined ? offset(convTmp, cI64(M)) : Value{};
    each([&](Value r) {
      Value localPeak = loadAt(panelRedOut, r);
      Value old = loadAt(peak, r);
      Value merged = b.create<arith::MaxNumFOp>(loc, old, localPeak);
      Value origin = p.joined ? merged : localPeak;
      if (!p.memberValidity) {
        auto invalid = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, origin, neg);
        origin = b.create<arith::SelectOp>(loc, invalid, zero, origin);
      }
      if (grouped) {
        storeAt(convTmp, r, origin);
        if (fullJoin)
          storeAt(peak, r, merged);
        if (p.joined) {
          Value shift = b.create<arith::SubFOp>(loc, old, merged);
          if (p.memberValidity)
            shift = b.create<arith::SelectOp>(loc, lt(cI64(0), first), shift, neg);
          storeAt(delta, r, shift);
        }
      } else {
        Value start = mul(r, cI64(S));
        local(b.create<arith::SubFOp>(loc, zero, one), offset(centered, start),
              S, {offset(scores, start), origin});
      }
    });
    fence(FenceScope::All);
    if (grouped) {
      broadcastPanelRows(convTmp, padding, S);
      local(b.create<arith::SubFOp>(loc, zero, one), centered, M * S,
            {scores, padding});
      fence(FenceScope::Compute);
    }
    local(exponent(zero).getDefiningOp(), scores, M * S, {centered}, panelWork);
    fence(FenceScope::Compute);
    // Mask both inputs to each centered moment. A zero weight alone is
    // insufficient because the masked score is negative infinity.
    if (plan.centered) {
      maskSuffix(centered, zero);
      fence(FenceScope::All);
    }
    // Replay the checked scalar DAG on private FP32 panels. Keep the
    // author's precision up to the distinct weight cast used by the dot.
    if (!p.fields) {
      reduce(b.create<arith::AddFOp>(loc, zero, one), partials[0], scores);
    } else {
      auto section = cast<ArrayAttr>(p.fields[0]);
      SmallVector<Value> planes;
      auto lookup = [&](Attribute term) -> Value {
        if (auto ref = dyn_cast<IntegerAttr>(term))
          return planes[ref.getInt()];
        return cast<StringAttr>(term) == "weight" ? scores : centered;
      };
      for (auto [i, attr] : llvm::enumerate(cast<ArrayAttr>(section[0]))) {
        auto node = cast<ArrayAttr>(attr);
        Value dst = full(arena.terms[i]), src = lookup(node[1]);
        if (cast<StringAttr>(node[0]) == "restrict") {
          // All rows observe the same member interval. Clip a private
          // copy, never the input to normalization or the value product.
          Value lo = first, hi = add(first, cI64(S));
          for (auto item : cast<ArrayAttr>(node[2])) {
            auto edge = cast<ArrayAttr>(item);
            Value limit = toI64(fn.getArgument(cast<IntegerAttr>(edge[1]).getInt()));
            if (cast<StringAttr>(edge[0]) == "ge")
              lo = max(lo, limit);
            else
              hi = min(hi, limit);
          }
          fillVec(dst, cI64(M * S), zero);
          fence(FenceScope::Compute);
          ifThen(lt(lo, hi), [&] {
            each([&](Value r) {
              Value at = add(mul(r, cI64(S)), sub(lo, first));
              transfer(offset(dst, at), offset(src, at), sub(hi, lo));
            });
          });
          fence(FenceScope::All);
        } else {
          local(b.create<arith::MulFOp>(loc, zero, one), dst, M * S,
                {src, lookup(node[2])});
        }
        planes.push_back(dst);
      }
      for (auto [i, term] : llvm::enumerate(cast<ArrayAttr>(section[1])))
        reduce(b.create<arith::AddFOp>(loc, zero, one), partials[i], lookup(term));
    }
    narrow(scores, M * S);
    b.create<TransposePanelOp>(loc, transposed, values, cI64(S), cI64(v));
    fence(FenceScope::All);
    auto oldScale = [&](Value old, Value merged) -> Value {
      Value scale = exponent(b.create<arith::SubFOp>(loc, old, merged));
      if (p.memberValidity)
        scale = b.create<arith::SelectOp>(loc, lt(cI64(0), first), scale, zero);
      return scale;
    };
    Value scales;
    if (grouped && p.joined) {
      // The first M values in padding hold the mass. The next M hold
      // the common rescale used by the value and every summary field.
      scales = offset(padding, cI64(M));
      local(exponent(zero).getDefiningOp(), scales, M, {delta}, panelWork);
      fence(FenceScope::Compute);
      broadcastPanelRows(scales, scores, v);
      multiply(update, result, scores, M * v);
      fence(FenceScope::All);
    } else if (p.joined) {
      each([&](Value r) {
        Value old = loadAt(peak, r);
        Value merged =
            b.create<arith::MaxNumFOp>(loc, old, loadAt(panelRedOut, r));
        auto alpha = oldScale(old, merged);
        Value at = mul(r, cI64(v));
        multiply(offset(update, at), offset(result, at), alpha, v);
      });
      fence(FenceScope::All);
    }
    product(dot, update, rounded, transposed, S, v, p.joined);
    b.eraseOp(dot);
    fence(FenceScope::All);
    if (fullJoin) {
      // Scores and their transpose are dead. Preserve the original
      // multiply then add, including the explicit first-segment zero.
      multiply(panelWork, mass, scales, M);
      fence(FenceScope::Compute);
      addStrip(mass, panelWork, padding, cI64(M));
      fence(FenceScope::All);
      return;
    }
    each([&](Value r) {
      // A masked contraction may have read nonfinite payloads. Publish its
      // result only when the local reduction had a participating member.
      Value part = loadAt(panelRedOut, r);
      // A nonempty [first,end) intersects [0,row] iff first <= row.
      Value live = p.memberValidity
          ? lt(first, add(add(rowBase, r), cI64(1)))
          : Value(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, part, neg));
      auto mergeFields = [&](Value old, Value merged, Value a, Value c,
                             bool absent) {
        SmallVector<Value> previous, term;
        for (Value state : carries)
          previous.push_back(loadAt(state, r));
        for (Value value : partials)
          term.push_back(loadAt(value, r));
        Value shift = zero;
        if (p.fields) {
          Value seen = p.memberValidity
              ? lt(cI64(0), first)
              : Value(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, old, neg));
          shift = b.create<arith::SubFOp>(
              loc, b.create<arith::SelectOp>(loc, seen, old, merged), merged);
        }
        auto kept = fields.apply(1, a, shift, previous);
        if (!p.joined || absent) {
          Value delta = b.create<arith::SubFOp>(loc, absent ? merged : part, merged);
          term = fields.apply(1, c, delta, term);
        }
        for (auto [i, state] : llvm::enumerate(carries))
          storeAt(state, r, b.create<arith::AddFOp>(loc, kept[i], term[i]));
      };
      if (p.fields && !p.memberValidity) {
        // The payload is explicitly guarded by the peak. Mass and the
        // extra fields are not. A visible -inf can give 0 * -inf and a
        // visible NaN can contaminate even the sum of weights. Replay
        // both arms of the merge with the author's zero coefficient.
        Value visible = lt(first, add(add(rowBase, r), cI64(1)));
        Value absent = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, part, neg);
        ifThen(b.create<arith::AndIOp>(loc, visible, absent), [&] {
          Value old = loadAt(peak, r);
          Value seen = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, old, neg);
          Value merged = b.create<arith::SelectOp>(loc, seen, old, zero);
          Value a = b.create<arith::SelectOp>(loc, seen, oldScale(old, merged), zero);
          mergeFields(old, merged, a, zero, true);
        });
      }
      ifThen(live, [&] {
        Value old = loadAt(peak, r);
        Value merged = b.create<arith::MaxNumFOp>(loc, old, part);
        Value a = scales ? loadAt(scales, r) : oldScale(old, merged);
        Value c = p.joined
                      ? one
                      : exponent(b.create<arith::SubFOp>(loc, part, merged));
        mergeFields(old, merged, a, c, false);
        storeAt(peak, r, merged);
        Value at = mul(r, cI64(v));
        Value dst = offset(result, at), src = offset(update, at);
        if (p.joined) {
          // The loop bound is min(K, rowBase + M). When S is divisible
          // by M every visited first is <= rowBase. All rows participate,
          // so a geometric guard cannot select a previous row here.
          if (update != result)
            transfer(dst, src, cI64(v));
        } else {
          multiply(dst, dst, a, v);
          multiply(src, src, c, v);
          addStrip(dst, dst, src, cI64(v));
        }
      });
    });
    fence(FenceScope::All);
  });
  each([&](Value r) {
    Value denominator = loadAt(mass, r);
    if (p.groups || (p.fields && !p.memberValidity)) {
      auto valid = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT,
                                          loadAt(peak, r), neg);
      denominator = b.create<arith::SelectOp>(loc, valid, denominator, one);
    }
    if (p.fields) {
      SmallVector<Value> complete;
      for (Value state : carries)
        complete.push_back(loadAt(state, r));
      auto extra = fields.apply(2, denominator, {}, complete);
      for (auto [i, value] : llvm::enumerate(extra))
        storeAt(outputs[i], r, value);
    }
    storeAt(padding, r, denominator);
  });
  fence(FenceScope::All);
  // The two private update planes are dead after the final segment. Use
  // distinct quotient storage so exact division can certify a whole group
  // without overwriting the dividend needed by the exceptional-lane path.
  Value quotient = update == result ? scores : update;
  int64_t group = std::gcd(M, profile.services.get<LocalSupply>()->divisionGroupRows);
  // The certified group primitive needs four scratch vectors. The existing
  // conversion slot holds at least M * v f32 lanes and M >= 8.
  while (group > 1 && 4 * group > M)
    group = std::gcd(M, group / 2);
  forLoop(cI64(0), cI64(M), cI64(group), [&](Value r) {
    Value start = mul(r, cI64(v));
    auto divide = b.create<arith::DivFOp>(loc, zero, one);
    Value divisor = group == 1 ? loadAt(padding, r) : offset(padding, r);
    emitLocalMap(b, *divide, offset(quotient, start), cI64(group * v), true,
                 {offset(result, start), divisor}, {}, convTmp, {},
                 group == 1 ? ArrayRef<int64_t>{} : ArrayRef<int64_t>{1, v});
    b.eraseOp(divide);
    fence(FenceScope::Compute);
  });
  narrow(quotient, M * v);
  Value live = cI64(M);
  if (p.rowCount % M)
    live = min(cI64(M), sub(cI64(p.rowCount), rowBase));
  Value published = p.rowCount % M ? mul(live, cI64(v)) : cI64(M * v);
  transfer(address(p.result, rowBase), rounded, published);
  for (auto [i, out] : llvm::enumerate(outputs))
    transfer(address(fields.destination(fn, i), rowBase), out, live);
  fence(FenceScope::All);
}
} // namespace intentdsl::dsa::panel
