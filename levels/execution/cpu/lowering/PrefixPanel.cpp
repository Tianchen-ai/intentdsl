// SPDX-License-Identifier: Apache-2.0
// Turn a proven prefix pair into a sequence of private matrix products.
// Coordinate selection, causal clipping and online rescaling stay outside
// the local contraction. No work item owns the entire sequence of scores.
#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/SegmentLayout.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "PanelPackets.h"
#include "PanelMoments.h"
#include "MemberFields.h"
#include <limits>

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using Values = SmallVector<Value>;

struct PrefixPanel {
  const shared::SegmentProducts &p;
  OrderedOwnerSpace space;
  OpBuilder b;
  Location loc;
  Type element;
  int64_t m, w;
  Value zero, one, blank, neg, query, transposed, weights, running, peak, mass;
  Values target, source, summaries;
  Value accepted, saved;

  PrefixPanel(const shared::SegmentProducts &plan, OrderedOwnerSpace s, int64_t rows)
      : p(plan), space(s), b(s.getBody().front().getTerminator()), loc(s.getLoc()),
        element(cast<MemRefType>(p.rows.getType()).getElementType()), m(rows), w(p.width) {}

  Value idx(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value plus(Value x, Value y) { return b.create<arith::AddIOp>(loc, x, y); }
  Value offset(Value i, Value j, int64_t stride) {
    return plus(b.create<arith::MulIOp>(loc, i, idx(stride)), j);
  }
  Value buffer(int64_t n) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({n}, b.getF32Type()));
  }
  Value read(Value x, Value i) {
    return b.create<memref::LoadOp>(loc, x, ValueRange{i});
  }
  void store(Value x, Value i, Value v) {
    b.create<memref::StoreOp>(loc, v, x, ValueRange{i});
  }
  Values coordinates(ArrayRef<Value> prefix, Value i, Value j) {
    Values args(prefix);
    args.push_back(i);
    args.push_back(j);
    return args;
  }
  Value widen(Value x) {
    if (element.isF32())
      return x;
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), x);
  }
  Value narrow(Value x) {
    if (element.isF32())
      return x;
    return b.create<arith::TruncFOp>(loc, element, x);
  }
  Value load(Value x, ArrayRef<Value> prefix, Value i, Value j) {
    return widen(b.create<memref::LoadOp>(loc, x, coordinates(prefix, i, j)));
  }
  Value exponential(Value x) {
    if (element.isF32())
      return b.create<math::ExpOp>(loc, x);
    auto exp = b.create<math::Exp2Op>(loc, x, arith::FastMathFlags::afn);
    exp->setAttr("denormal-fp-math", b.getStringAttr("preserve-sign"));
    return exp;
  }
  template <typename Body>
  void loop(int64_t count, Body body, bool columns = false) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(count), one);
    if (columns)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    body(l.getInductionVar());
  }
  template <typename Body>
  Value reduce(Value count, Value init, Body body) {
    auto l = b.create<scf::ForOp>(loc, zero, count, one, ValueRange{init});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    Value next = body(l.getInductionVar(), l.getRegionIterArgs().front());
    b.create<scf::YieldOp>(loc, next);
    return l.getResult(0);
  }
  int64_t lanes = 0, expLanes = 0;
  Value splat(Value v) {
    return b.create<vector::BroadcastOp>(loc, VectorType::get({lanes}, v.getType()), v);
  }
  Value packet(Value x, ValueRange at) {
    auto ty = cast<MemRefType>(x.getType()).getElementType();
    return b.create<vector::TransferReadOp>(
        loc, VectorType::get({lanes}, ty), x, at, ArrayRef<bool>{true});
  }
  void writePacket(Value dst, ValueRange at, Value value) {
    b.create<vector::TransferWriteOp>(loc, value, dst, at, ArrayRef<bool>{true});
  }
  Value expandPacket(Value v) {
    return b.create<arith::ExtFOp>(loc, VectorType::get({lanes}, b.getF32Type()), v);
  }
  Value roundPacket(Value v) {
    return b.create<arith::TruncFOp>(loc, VectorType::get({lanes}, element), v);
  }

  template <typename Body>
  void packets(int64_t count, Body body) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(count), idx(lanes));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    body(l.getInductionVar());
  }
  void copyRow(Value dst, Value i, int64_t n, Value src,
               ArrayRef<Value> prefix, Value r) {
    if (!lanes) {
      loop(n, [&](Value j) { store(dst, offset(i, j, n), load(src, prefix, r, j)); }, true);
      return;
    }
    packets(n, [&](Value j) {
      Value v = packet(src, coordinates(prefix, r, j));
      writePacket(dst, ValueRange{offset(i, j, n)}, expandPacket(v));
    });
  }

  // Padded key entries have no observable score. Reuse an in-bounds
  // key for their dot only. Their weights and V entries must be zero.
  Value keyRow(Value position) {
    if (p.memberCount % w)
      return b.create<arith::MinSIOp>(loc, position, idx(p.memberCount - 1));
    return position;
  }
  void packKeys(Value first) {
    if (!lanes) {
      loop(w, [&](Value j) {
        loop(p.depth, [&](Value k) {
          store(transposed, offset(k, j, w), load(p.members, source, keyRow(plus(first, j)), k));
        });
      });
      return;
    }
    // Transpose one narrow tile in registers. Stage b exchanges bit b
    // of the row with bit b of the lane. Widen only after the last exchange.
    packets(w, [&](Value j) {
      packets(p.depth, [&](Value k) {
        transposePackets(b, loc, lanes, [&](int64_t r) {
          return packet(p.members, coordinates(source, keyRow(plus(plus(first, j), idx(r))), k));
        }, [&](int64_t r, Value t) {
          writePacket(transposed, ValueRange{offset(plus(k, idx(r)), j, w)}, expandPacket(t));
        });
      });
    });
  }
  std::pair<Value, Value> packetWeights(Value i, Value row, Value first,
                                        Value scale, bool full) {
    Value visible = (full || p.groups) ? Value{} : visibleKeys(row, first);
    Value best = p.joined ? read(peak, i) : neg;
    return moments::normalize(b, loc, weights, offset(i, zero, w), w, lanes, element,
                              scale, best, neg, blank, visible,
                              [&](Value x) { return exponential(x); });
  }
  std::pair<Value, Value> scalarWeights(Value i, Value r, Value first, Value scale) {
    // A clipped scalar prefix is contiguous. Mask the suffix once, and
    // never evaluate exp for a member that the author excluded.
    Value visible = b.create<arith::SubIOp>(loc, plus(r, one), first);
    Value active = b.create<arith::MinSIOp>(loc, visible, idx(w));
    Value next = reduce(active, read(peak, i), [&](Value j, Value best) -> Value {
      auto at = offset(i, j, w);
      Value score = b.create<arith::MulFOp>(loc, read(weights, at), scale);
      store(weights, at, score);
      return b.create<arith::MaxNumFOp>(loc, best, score);
    });
    auto scalar = [&] {
      return reduce(active, blank, [&](Value j, Value sum) -> Value {
        auto at = offset(i, j, w);
        auto shifted = b.create<arith::SubFOp>(loc, read(weights, at), next);
        Value weight = exponential(shifted);
        // The scalar normalizer consumes FP32, while the product consumes
        // the exact rounding point specified by the author.
        store(weights, at, widen(narrow(weight)));
        return b.create<arith::AddFOp>(loc, sum, weight);
      });
    };
    Value part;
    if (expLanes) {
      // A complete FP32 strip can map independent entries before folding
      // them in the original order. Never speculate on a masked suffix.
      auto full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, active, idx(w));
      auto split = b.create<scf::IfOp>(loc, TypeRange{b.getF32Type()}, full, true);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(split.thenBlock());
      auto ty = VectorType::get({expLanes}, b.getF32Type());
      Value origin = b.create<vector::BroadcastOp>(loc, ty, next);
      auto map = b.create<scf::ForOp>(loc, zero, idx(w), idx(expLanes));
      b.setInsertionPointToStart(map.getBody());
      auto at = offset(i, map.getInductionVar(), w);
      Value scores = b.create<vector::TransferReadOp>(
          loc, ty, weights, ValueRange{at}, ArrayRef<bool>{true});
      Value delta = b.create<arith::SubFOp>(loc, scores, origin);
      writePacket(weights, ValueRange{at}, exponential(delta));
      b.setInsertionPointAfter(map);
      auto sum = reduce(idx(w), blank, [&](Value j, Value acc) -> Value {
        return b.create<arith::AddFOp>(loc, acc, read(weights, offset(i, j, w)));
      });
      b.create<scf::YieldOp>(loc, sum);
      b.setInsertionPointToStart(split.elseBlock());
      b.create<scf::YieldOp>(loc, scalar());
      part = split.getResult(0);
    } else {
      part = scalar();
    }
    auto tail = b.create<scf::ForOp>(loc, active, idx(w), one);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(tail.getBody());
    store(weights, offset(i, tail.getInductionVar(), w), blank);
    return {next, part};
  }
  // Phase zero consumes a weight and a centered score. The same checked
  // DAG is evaluated over individual members or native packets. Reductions
  // extend only over a contiguous author segment, before narrowing for PV.
  Value keep(Value pred, Value yes, Value no) {
    return b.create<arith::SelectOp>(loc, pred, yes, no);
  }
  Value visibleKeys(Value row, Value first) {
    auto end = plus(row, one);
    if (p.rowCount > p.memberCount || p.rowCount % m)
      end = b.create<arith::MinSIOp>(loc, end, idx(p.memberCount));
    return b.create<arith::SubIOp>(loc, end, first);
  }
  void updateFields(shared::FieldMaps &fields, Value i, Value row,
                    Value first, Value scale, Value scales) {
    auto fn = space->getParentOfType<func::FuncOp>();
    Value visible = visibleKeys(row, first);
    Value prior = read(peak, i), local = neg;
    Values values, masks;
    if (lanes) {
      for (int64_t j = 0; j < w; j += lanes) {
        auto at = offset(i, idx(j), w);
        Value score = b.create<arith::MulFOp>(loc, packet(weights, at), splat(scale));
        auto len = b.create<arith::SubIOp>(loc, visible, idx(j));
        Value mask = b.create<vector::CreateMaskOp>(
            loc, VectorType::get({lanes}, b.getI1Type()), ValueRange{len});
        auto x = keep(mask, score, splat(neg));
        values.push_back(x);
        masks.push_back(mask);
      }
      local = moments::horizontal(b, loc, values, local, vector::CombiningKind::MAXNUMF);
    } else {
      local = reduce(idx(w), neg, [&](Value j, Value previous) -> Value {
        auto at = offset(i, j, w);
        Value score = b.create<arith::MulFOp>(loc, read(weights, at), scale);
        auto mask = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, j, visible);
        auto x = keep(mask, score, neg);
        store(weights, at, x);
        return b.create<arith::MaxNumFOp>(loc, previous, x);
      });
    }
    // For a nonempty inclusive prefix, member zero is always visible.
    // An authored any(member) does not inspect the numeric peak.
    Value valid = p.memberValidity
        ? Value(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, visible, zero))
        : Value(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, local, neg));
    Value seen = p.memberValidity
        ? Value(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, first, zero))
        : Value(b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, prior, neg));
    Value next = b.create<arith::MaxNumFOp>(loc, prior, local);
    // An invalid local summary uses the author's zero origin. It is
    // different from an empty member set: a visible -Inf can leave
    // 0 * -Inf in a centered moment even when the numerator is masked.
    Value origin = keep(valid, next, blank);
    Value shift = keep(seen, b.create<arith::SubFOp>(loc, prior, next), blank);
    Value alpha = keep(seen, exponential(shift), blank);
    store(peak, i, next);
    store(scales, i, alpha);
    store(accepted, i, valid);
    Values inputs, terms(fields.count, blank);
    for (auto buf : summaries)
      inputs.push_back(read(buf, i));
    auto carried = fields.apply(1, alpha, shift, inputs);
    if (lanes) {
      SmallVector<Values> partials(fields.count);
      for (auto [j, x] : llvm::enumerate(values)) {
        auto zeroes = splat(blank);
        Value delta = keep(masks[j], b.create<arith::SubFOp>(loc, x, splat(origin)), zeroes);
        Value weight = keep(masks[j], exponential(delta), zeroes);
        auto termsHere = memberFields(fields, fn, plus(first, idx(j * lanes)), weight, delta);
        for (auto [t, value] : llvm::enumerate(termsHere)) {
          if (!isa<VectorType>(value.getType()))
            value = splat(value);
          partials[t].push_back(value);
        }
        writePacket(weights, ValueRange{offset(i, idx(j * lanes), w)},
                    expandPacket(roundPacket(weight)));
      }
      for (auto [t, packets] : llvm::enumerate(partials))
        terms[t] = moments::horizontal(b, loc, packets, blank, vector::CombiningKind::ADD);
    } else {
      auto l = b.create<scf::ForOp>(loc, zero, idx(w), one, terms);
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(l.getBody());
        Value j = l.getInductionVar(), at = offset(i, j, w);
        auto mask = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, j, visible);
        Value delta = keep(mask, b.create<arith::SubFOp>(loc, read(weights, at), origin), blank);
        Value weight = keep(mask, exponential(delta), blank);
        auto termsHere = memberFields(fields, fn, plus(first, j), weight, delta);
        for (auto [t, value] : llvm::enumerate(termsHere))
          termsHere[t] = b.create<arith::AddFOp>(loc, l.getRegionIterArgs()[t], value);
        store(weights, at, widen(narrow(weight)));
        b.create<scf::YieldOp>(loc, termsHere);
      }
      terms.assign(l.getResults().begin(), l.getResults().end());
    }
    auto absent = fields.apply(1, blank, blank, terms);
    for (auto [t, value] : llvm::enumerate(terms))
      store(summaries[t], i, b.create<arith::AddFOp>(
          loc, carried[t], keep(valid, value, absent[t])));
  }
  // An invalid local peak makes the entire output update invisible.
  // Preserve just these rows. Zero coefficients cannot neutralize NaN V.
  void preserveInactive(Value from, Value to) {
    loop(m, [&](Value i) {
      Value invalid = b.create<arith::XOrIOp>(loc, read(accepted, i),
                                             b.create<arith::ConstantIntOp>(loc, 1, 1));
      auto save = b.create<scf::IfOp>(loc, invalid, false);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(save.thenBlock());
      loop(p.columns, [&](Value j) {
        auto at = offset(i, j, p.columns);
        store(to, at, read(from, at));
      }, true);
    });
  }
  void run(const RowMachine &machine, shared::FieldMaps &fields, int64_t paddedOwners) {
    auto width = machine.vectorBits / 32;
    if (element.isF32() && machine.expPacketLanes &&
        !space->getParentOfType<func::FuncOp>()->hasAttr("kir.strict_numerics")) {
      auto width = std::min(w, machine.expPacketLanes);
      if (width >= 4 && w % width == 0)
        expLanes = width;
    }
    if (machine.vectorPrivateTransfers && !element.isF32() && width >= 4 && width <= 16 &&
        llvm::isPowerOf2_64(width) &&
        w % width == 0 && (w <= 4 * width ||
            (!p.fields && 2 * (w / width) + 8 <= machine.ownerRegisters)) &&
        p.depth % width == 0 && p.columns % width == 0)
      lanes = width;
    auto &body = space.getBody().front();
    while (&body.front() != &body.back())
      body.back().getPrevNode()->erase();
    space->setAttr("cpu.owner_batch", b.getI64IntegerAttr(m));
    space->setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    // A complete group spans consecutive heads and every query in each
    // head. Its physical rank is still the original row-major owner rank.
    const bool across = p.groups && m > p.rowCount;
    if (across)
      space->setAttr("cpu.shared_outer_rows", b.getI64IntegerAttr(m / p.rowCount));
    if (!across && p.rowCount % m) {
      space->setAttr("cpu.owner_pitch", b.getI64IntegerAttr(llvm::alignTo(p.rowCount, m)));
      space->setAttr("cpu.innermost_owner", b.getI64IntegerAttr(body.getNumArguments() - 1));
      space->setAttr("cpu.owners", b.getI64IntegerAttr(paddedOwners));
      space->setAttr("cpu.clipped_owner_tail", b.getUnitAttr());
    } else {
      space->removeAttr("cpu.innermost_owner");
    }
    target.assign(body.getArguments().begin(), body.getArguments().end() - 1);
    source = target;
    Value row = body.getArguments().back();
    zero = idx(0);
    one = idx(1);
    blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    neg = b.create<arith::ConstantOp>(
        loc, b.getF32FloatAttr(-std::numeric_limits<float>::infinity()));
    auto divisors = p.groups ? p.groups : p.prefixGroups;
    if (divisors)
      for (auto [i, n] : llvm::enumerate(divisors.asArrayRef()))
        if (n > 1)
          source[i] = b.create<arith::DivSIOp>(loc, source[i], idx(n));
    auto owner = [&](Value i) {
      Values prefix = target;
      Value q = plus(row, i);
      if (across) {
        auto height = idx(p.rowCount);
        prefix.back() = plus(prefix.back(), b.create<arith::DivUIOp>(loc, q, height));
        q = b.create<arith::RemUIOp>(loc, q, height);
      }
      return std::make_pair(prefix, q);
    };

    query = buffer(m * p.depth);
    // K^T dies before V is packed. Both use the same storage.
    transposed = buffer(w * std::max(p.depth, p.columns));
    weights = buffer(m * w);
    running = buffer(m * p.columns);
    peak = buffer(m);
    mass = buffer(m);
    auto scales = buffer(m);
    Value contribution, correction;
    if (!p.joined) {
      contribution = buffer(m * p.columns);
      correction = buffer(m);
      if (p.groups)
        accepted = b.create<memref::AllocaOp>(loc, MemRefType::get({m}, b.getI1Type()));
    }
    if (p.fields) {
      accepted = b.create<memref::AllocaOp>(loc, MemRefType::get({m}, b.getI1Type()));
      saved = buffer(m * p.columns);
      summaries.push_back(mass);
      for (int64_t i = 1; i < fields.count; ++i)
        summaries.push_back(buffer(m));
    }
    loop(m, [&](Value i) {
      store(peak, i, neg);
      store(mass, i, blank);
      for (size_t a = 1; a < summaries.size(); ++a)
        store(summaries[a], i, blank);
      auto [prefix, q] = owner(i);
      if (!across && p.rowCount % m)
        q = b.create<arith::MinSIOp>(loc, q, idx(p.rowCount - 1));
      copyRow(query, i, p.depth, p.rows, prefix, q);
      loop(p.columns, [&](Value j) { store(running, offset(i, j, p.columns), blank); }, true);
    });
    Value scale = p.scale;
    if (!element.isF32())
      scale = b.create<arith::MulFOp>(loc, scale, b.create<arith::ConstantOp>(loc, p.factor));
    Value end = idx(p.memberCount);
    if (p.bounded)
      end = b.create<arith::MinSIOp>(
          loc, idx(std::min(p.memberCount, p.rowCount)), plus(row, idx(m)));
    auto tiles = b.create<scf::ForOp>(loc, zero, end, idx(w));
    tiles->setAttr("cpu.segment_panel", b.getUnitAttr());
    tiles->setAttr("cpu.query_rows", b.getI64IntegerAttr(m));
    tiles->setAttr("cpu.score_panel", b.getDenseI64ArrayAttr({m, w}));
    // Only a complete, unpredicated sweep has two statically countable
    // input preparations per segment. Ragged and clipped sweeps must not
    // report the unmasked upper bound as executed work.
    if (p.groups && !p.bounded && !p.fields && p.memberCount % w == 0 &&
        !space->hasAttr("cpu.clipped_owner_tail"))
      tiles->setAttr("cpu.member_inputs", b.getDenseI64ArrayAttr({
          p.memberCount, p.depth, p.columns,
          cast<MemRefType>(p.members.getType()).getElementTypeBitWidth(),
          cast<MemRefType>(p.values.getType()).getElementTypeBitWidth()}));
    if (w > p.width)
      tiles->setAttr("cpu.logical_segment_width", b.getI64IntegerAttr(p.width));
    b.setInsertionPointToStart(tiles.getBody());
    Value first = tiles.getInductionVar();
    packKeys(first);
    b.create<PanelMatmul>(loc, query, transposed, weights, m, w, p.depth,
                          false, false, false);
    // For the full traversal, every additional tile is completely
    // invisible: m divides w and both origins are aligned to m. Compute
    // the local product but never publish 0 * NaN into an earlier prefix.
    Value active;
    if (!p.bounded && !p.groups)
      active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, first, row);
    auto normalize = [&](bool full) {
      loop(m, [&](Value i) {
        Value r = plus(row, i);
        if (p.fields) {
          updateFields(fields, i, r, first, scale, scales);
          return;
        }
        auto [next, part] = lanes ? packetWeights(i, r, first, scale, full)
                                  : scalarWeights(i, r, first, scale);
        // Dense groups carry the author's peak-based validity. In contrast
        // a causal interval is valid by membership even for an all -inf row.
        Value valid = active;
        if (p.groups) {
          valid = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, next, neg);
          store(accepted, i, valid);
        }
        if (!p.joined) {
          // The unjoined author rounds weights at the local maximum. Scale
          // the complete FP32 value contribution only after the product.
          Value origin = next;
          next = b.create<arith::MaxNumFOp>(loc, read(peak, i), origin);
          Value beta = exponential(b.create<arith::SubFOp>(loc, origin, next));
          store(correction, i, beta);
          part = b.create<arith::MulFOp>(loc, beta, part);
        }
        auto delta = b.create<arith::SubFOp>(loc, read(peak, i), next);
        Value prior = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, first, zero);
        if (p.groups)
          prior = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, read(peak, i), neg);
        Value alpha = b.create<arith::SelectOp>(loc, prior, exponential(delta), blank);
        store(peak, i, valid ? keep(valid, next, read(peak, i)) : next);
        auto old = b.create<arith::MulFOp>(loc, alpha, read(mass, i));
        Value total = b.create<arith::AddFOp>(loc, old, part);
        store(mass, i, valid ? keep(valid, total, read(mass, i)) : total);
        // The scale is rounded once as the incoming FP32 factor. Applying
        // it to the product seed avoids a second trip through the output.
        store(scales, i, alpha);
      });
    };
    // Only a strip spanning multiple logical groups already needs
    // separate diagonal code. Leave single-group and fixed-cut controls
    // with one normalization body and unchanged instruction counts.
    if (p.bounded && p.joined && !p.fields && !p.groups && lanes &&
        w > p.width && m > p.width) {
      Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                           plus(first, idx(w)), row);
      auto edge = b.create<scf::IfOp>(loc, full, true);
      b.setInsertionPointToStart(edge.thenBlock());
      normalize(true);
      b.setInsertionPointToStart(edge.elseBlock());
      normalize(false);
      b.setInsertionPointAfter(edge);
    } else {
      normalize(false);
    }
    // Pack through the final query's logical boundary. A widened tile
    // can serve multiple complete groups, never a fraction of a group.
    // For a coalesced diagonal panel, exclude *only* the entirely invisible
    // segments from the value product. Zero-weight values inside the last
    // visible logical segment can still contribute 0 * Inf or 0 * NaN.
    Value valueEnd;
    if (w > p.width) {
      Value width = idx(p.width);
      Value last = m > p.width ? plus(row, idx(m - 1)) : row;
      Value group = b.create<arith::DivUIOp>(loc, last, width);
      valueEnd = b.create<arith::MulIOp>(loc, plus(group, one), width);
    } else if (p.memberCount % w)
      valueEnd = idx(p.memberCount);
    loop(w, [&](Value i) {
      Value r = plus(first, i);
      if (!valueEnd) {
        copyRow(transposed, i, p.columns, p.values, source, r);
        return;
      }
      Value inRange = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, r, valueEnd);
      auto edge = b.create<scf::IfOp>(loc, inRange, true);
      b.setInsertionPointToStart(edge.thenBlock());
      copyRow(transposed, i, p.columns, p.values, source, r);
      b.setInsertionPointToStart(edge.elseBlock());
      loop(p.columns, [&](Value j) {
        store(transposed, offset(i, j, p.columns), blank);
      }, true);
    });
    if (p.fields)
      preserveInactive(running, saved);
    if (p.joined) {
      auto project = [&](int64_t from, int64_t count) {
        auto mm = b.create<PanelMatmul>(loc, weights, transposed, running,
                                        count, p.columns, w, false, false, true, scales);
        if (from)
          mm.setRowOriginAttr(b.getI64IntegerAttr(from));
      };
      if (m <= p.width || w == p.width) {
        project(0, m);
      } else {
        // In the full prefix all rows see the same V. On the diagonal,
        // visit query groups from right to left. After a group consumes
        // its last V segment, clear those lanes before the next group.
        // Each row uses the same contraction depth and scale exactly once.
        Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                             plus(first, idx(w)), row);
        auto edge = b.create<scf::IfOp>(loc, full, true);
        b.setInsertionPointToStart(edge.thenBlock());
        project(0, m);
        b.setInsertionPointToStart(edge.elseBlock());
        Value diagonal = b.create<arith::SubIOp>(loc, row, first);
        for (int64_t begin = m - p.width; begin >= 0; begin -= p.width) {
          project(begin, p.width);
          if (!begin)
            break;
          Value segment = plus(diagonal, idx(begin));
          loop(p.width, [&](Value i) {
            Value local = plus(segment, i);
            loop(p.columns, [&](Value j) {
              store(transposed, offset(local, j, p.columns), blank);
            }, true);
          });
        }
        b.setInsertionPointAfter(edge);
      }
    } else {
      b.create<PanelMatmul>(loc, weights, transposed, contribution, m, p.columns, w,
                            false, false, false);
      loop(m, [&](Value i) {
        Value alpha = splat(read(scales, i)), beta = splat(read(correction, i));
        Value valid = p.groups ? read(accepted, i) : active;
        packets(p.columns, [&](Value j) {
          Value pos = offset(i, j, p.columns);
          Value old = packet(running, pos);
          Value out = b.create<arith::AddFOp>(loc,
              b.create<arith::MulFOp>(loc, alpha, old),
              b.create<arith::MulFOp>(loc, beta, packet(contribution, pos)));
          writePacket(running, ValueRange{pos}, valid ? keep(valid, out, old) : out);
        });
      });
    }
    if (p.fields)
      preserveInactive(saved, running);
    b.setInsertionPointAfter(tiles);
    auto publish = [&](Value i) {
      Value z = read(mass, i);
      auto [prefix, q] = owner(i);
      if (p.groups || (p.fields && !p.memberValidity)) {
        auto valid = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, read(peak, i), neg);
        z = keep(valid, z, b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1)));
      }
      if (p.fields) {
        Values inputs, coords(target);
        coords.push_back(plus(row, i));
        for (auto buf : summaries)
          inputs.push_back(read(buf, i));
        auto published = fields.apply(2, z, {}, inputs);
        auto fn = space->getParentOfType<func::FuncOp>();
        for (auto [n, v] : llvm::enumerate(published))
          b.create<memref::StoreOp>(loc, v, fields.destination(fn, n), coords);
      }
      if (lanes) {
        // Reuse a reciprocal only for outputs that admitted approximate division.
        Value inv = p.approximateDivision
            ? b.create<arith::DivFOp>(loc, b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1)), z)
            : Value{};
        packets(p.columns, [&](Value j) {
          auto at = offset(i, j, p.columns);
          Value v = packet(running, at);
          Value y = inv ? b.create<arith::MulFOp>(loc, v, splat(inv)).getResult()
                        : b.create<arith::DivFOp>(loc, v, splat(z)).getResult();
          writePacket(p.result, coordinates(prefix, q, j), roundPacket(y));
        });
        return;
      }
      loop(p.columns, [&](Value j) {
        Value result = b.create<arith::DivFOp>(loc, read(running, offset(i, j, p.columns)), z);
        b.create<memref::StoreOp>(loc, narrow(result), p.result, coordinates(prefix, q, j));
      }, true);
    };
    if (across || !(p.rowCount % m)) {
      loop(m, publish);
      return;
    }
    Value remaining = b.create<arith::SubIOp>(loc, idx(p.rowCount), row);
    Value live = b.create<arith::MinSIOp>(loc, idx(m), remaining);
    auto tail = b.create<scf::ForOp>(loc, zero, live, one);
    tail->setAttr("cpu.clipped_publication", b.getUnitAttr());
    b.setInsertionPointToStart(tail.getBody());
    publish(tail.getInductionVar());
  }
};
} // namespace

void formPrefixPanel(const shared::SegmentProducts &p, OrderedOwnerSpace space,
                     const RowMachine &machine, const SegmentLayout &plan,
                     int64_t fieldCount) {
  PrefixPanel emitter(p, space, plan.rows);
  emitter.w = plan.members;
  shared::FieldMaps maps{p.fields, emitter.b, space.getLoc(), fieldCount};
  emitter.run(machine, maps, plan.paddedOwners);
}
} // namespace intentdsl::cpu
