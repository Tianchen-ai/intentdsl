// SPDX-License-Identifier: Apache-2.0
// Physical panels for projected products. All extents are in elements except
// for the target's byte capacities. Accesses at a ragged edge copy live
// elements only and explicitly zero the remainder of the on-chip tile.
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include "intentdsl/levels/structured/shared/analysis/WindowProduct.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
struct Panels {
  RewriterBase &b;
  Location loc;
  LocalMemory memory;
  ParticipantRangeOp range;
  Value zero, one, blank;

  Panels(RewriterBase &b, Operation &space, func::FuncOp fn, int64_t jobs,
         const LocalSupply &caps)
      : b(b), loc(space.getLoc()), memory(fn) {
    b.setInsertionPoint(&space);
    auto launch = b.create<OwnerScheduleOp>(loc, jobs, 1, caps.consumers, 0, 0);
    b.createBlock(&launch.getBody());
    Type i64 = b.getI64Type();
    range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
    zero = number(0);
    one = number(1);
    blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  }

  Value number(int64_t n) { return b.create<arith::ConstantIntOp>(loc, n, 64); }
  Value idx(Value i) { return b.create<arith::IndexCastOp>(loc, b.getIndexType(), i); }
  Value wide(Value i) { return b.create<arith::IndexCastOp>(loc, b.getI64Type(), i); }
  Value mul(Value i, int64_t n) { return b.create<arith::MulIOp>(loc, i, number(n)); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(loc, x, y); }
  Value live(Value start, int64_t dim, int64_t tile) {
    if (dim % tile == 0) return number(tile);
    auto rem = b.create<arith::SubIOp>(loc, number(dim), start);
    return b.create<arith::MinSIOp>(loc, rem, number(tile));
  }
  Value slot(StringRef name, int64_t n, StringRef storage = "private") {
    memory.add(name, storage, b.getF32Type(), n);
    auto type = MemRefType::get({n}, b.getF32Type(), AffineMap{}, b.getStringAttr(storage));
    return b.create<LocalAllocOp>(loc, type, n);
  }
  Value offset(Value base, Value pos, StringRef storage = "external") {
    auto ptr = MemRefType::get({ShapedType::kDynamic}, b.getF32Type(),
                               AffineMap{}, b.getStringAttr(storage));
    return b.create<LinearAddressOp>(loc, ptr, base, ValueRange{pos}, ValueRange{one});
  }
  void clear(Value v, int64_t count) {
    b.create<LocalFillOp>(loc, v, number(count), blank);
  }
  void sync(FenceScope scope = FenceScope::All) { b.create<FenceOp>(loc, scope); }
  void copy(Value dst, Value src, Value rows, Value width,
            int64_t dstPitch, int64_t srcPitch) {
    if (dstPitch == srcPitch && getConstantIntValue(width) == dstPitch)
      b.create<TransferOp>(loc, dst, src, mul(rows, dstPitch), false);
    else
      b.create<StridedTransferOp>(loc, dst, src, width, number(dstPitch),
          number(srcPitch), b.create<arith::SubIOp>(loc, rows, one), false);
  }

  template <typename F>
  void loop(Value start, Value end, Value step, F body) {
    auto loop = b.create<scf::ForOp>(loc, idx(start), idx(end), idx(step));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(loop.getBody());
    body(wide(loop.getInductionVar()));
  }
};

// Only pure, zero-preserving pointwise operations for which the target has
// a vector implementation may consume the native FP32 contraction.
bool localTerm(Operation *op) {
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, math::AbsFOp>(op) &&
         op->getResult(0).getType().isF32() && !op->hasAttr("denormal-fp-math");
}

struct FoldPlan {
  shared::ReducedProduct p;
  int64_t rows, cols, depth, bank, lanes;
  SmallVector<Operation *> expression;
};

std::optional<FoldPlan> planFold(Operation &space, const CallFacts &facts,
                                 const MatrixStorage &storage, const LocalSupply &caps) {
  auto product = shared::denseReducedProduct(space, facts, localTerm, "block.native_product");
  if (!product) return {};
  auto &p = *product;
  FoldPlan plan{p, 0, storage.coreGrid.filterColumns, 0,
                storage.coreGrid.filterColumns, caps.alignment / 4, {}};
  DenseSet<Value> seen;
  auto visit = [&](auto &self, Value v) -> void {
    if (v == p.dot.getResult(0) || !seen.insert(v).second ||
        v.getDefiningOp<memref::LoadOp>()) return;
    auto *op = v.getDefiningOp();
    for (auto operand : op->getOperands()) self(self, operand);
    plan.expression.push_back(op);
  };
  visit(visit, p.term);

  int64_t n = plan.cols;
  if (n <= 0 || caps.alignment <= 0 || caps.consumers <= 0) return {};
  int64_t align = caps.alignment / 4;
  if (align <= 0 || n % align != 0) return {};
  plan.depth = llvm::alignTo(p.k, align);
  if (plan.depth > storage.wramBytes / 4 / n) return {};
  int64_t budget = std::min(caps.capacity, caps.budget) / 4;
  // Choose the smallest native row panel that covers a worker's share.
  // Shrink only when doing so releases enough local capacity.
  int64_t m = std::min(n, int64_t(llvm::alignTo(llvm::divideCeil(p.m, caps.consumers), align)));
  int64_t fixed = n * plan.depth * (p.transpose ? 1 : 2) + align;
  // Reserve a live-lane copy for a short row or column panel.
  int64_t planes = 2 + p.sides.size() + plan.expression.size() + (!p.full ? 2 : 0);
  while (m >= align && fixed + m * (plan.depth + planes * n) > budget)
    m -= align;
  if (m < align) return {};
  // For depth-major input, widen the physical transfer up to the
  // resource bound. This amortizes a transpose across adjacent columns.
  if (!p.transpose && !p.full)
    while (n <= p.n / 2 && n * 2 <= storage.wramBytes / 4 / plan.depth &&
           4 * n * plan.depth + align + m * (plan.depth + 2 * planes * n) <= budget)
      n *= 2;
  plan.cols = n;
  plan.rows = m;
  return plan;
}

void emitFold(Panels &s, FoldPlan &plan) {
  auto &p = plan.p;
  auto &b = s.b;
  auto loc = s.loc;
  int64_t m = plan.rows, n = plan.cols, k = plan.depth;
  auto matrix = s.slot("activation", m * k);
  auto bank = s.slot("coefficients", n * k);
  auto input = p.transpose ? bank : s.slot("source", n * k);
  auto filter = s.slot("filter", n * k, "weights");
  auto score = s.slot("product", m * n);
  auto clipped = (p.m % m || p.n % n) ? s.slot("live", m * n) : Value();
  auto partial = s.slot("partial", p.full ? plan.lanes : m);
  Value totals, transposed;
  if (!p.full) {
    totals = s.slot("totals", m * n);
    transposed = s.slot("rows", m * n);
  }
  DenseMap<Value, Value> slots;
  slots[p.dot.getResult(0)] = score;
  unsigned index = 0;
  auto assign = [&](Value v) {
    slots[v] = s.slot("term_" + std::to_string(index++), m * n);
  };
  for (auto r : p.sides) assign(r.getResult());
  for (auto *op : plan.expression) assign(op->getResult(0));
  Value lanes = s.number(m * n);
  auto *mul = p.dot.getBody()->getTerminator()->getOperand(0).getDefiningOp();
  auto *sum = p.term.getParentBlock()->getTerminator()->getOperand(0).getDefiningOp();
  auto jobs = b.create<scf::ForOp>(loc, s.idx(s.range.getId()), s.idx(s.range.getLimit()),
      s.idx(s.range.getStride()), ValueRange{s.blank});
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(jobs.getBody());
    Value i = s.mul(s.wide(jobs.getInductionVar()), m);
    Value rows = s.live(i, p.m, m);
    if (p.m % m || p.k != k) s.clear(matrix, m * k);
    if (!p.full) s.clear(totals, m * n);
    s.sync();
    s.copy(matrix, s.offset(p.a.getMemRef(), s.mul(i, p.k)), rows, s.number(p.k), k, p.k);
    // Pair each diagonal group with its next neighbours cyclically.
    // For an even number of groups, only the first half owns the
    // opposite pair. Work differs by at most one product per stripe.
    int64_t count = llvm::divideCeil(p.n, n);
    Value home, steps = s.number(count);
    if (p.symmetric) {
      home = b.create<arith::DivSIOp>(loc, i, s.number(n));
      steps = s.number((count + 1) / 2);
      if (count % 2 == 0) {
        auto first = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, home, steps);
        steps = b.create<arith::SelectOp>(loc, first, s.add(steps, s.one), steps);
      }
    }
    auto columns = b.create<scf::ForOp>(loc, s.idx(s.zero), s.idx(steps),
        s.idx(s.one), ValueRange{jobs.getRegionIterArgs()[0]});
    if (p.symmetric) columns->setAttr("dsa.symmetric_product", b.getUnitAttr());
    {
      OpBuilder::InsertionGuard inner(b);
      b.setInsertionPointToStart(columns.getBody());
      Value step = s.wide(columns.getInductionVar()), group = step;
      if (p.symmetric) group = b.create<arith::RemSIOp>(loc, s.add(step, home), s.number(count));
      Value j = s.mul(group, n);
      Value live = s.live(j, p.n, n);
      if (p.n % n || k != p.k) s.clear(input, n * k);
      if (p.m % m || p.n % n)
        for (auto r : p.sides) s.clear(slots.lookup(r.getResult()), m * n);
      s.sync();
      Value weight = p.b.getMemRef();
      if (p.transpose)
        s.copy(bank, s.offset(weight, s.mul(j, p.k)), live, s.number(p.k), k, p.k);
      else {
        s.copy(input, s.offset(weight, j), s.number(p.k), live, n, p.n);
        s.sync();
        b.create<TransposePanelOp>(loc, bank, input, s.number(k), s.number(n));
      }
      s.sync();
      if (n > plan.bank)
        b.create<FilterSliceOp>(loc, filter, bank, n, k, 0, k);
      else
        b.create<TransferOp>(loc, filter, bank, s.number(n * k), false);
      emitPanelContract(b, *mul, score, matrix, bank, filter, m, n, k, false, false);
      Value product = score;
      if (clipped) {
        // Zero times a non-finite operand need not be zero. Mask the
        // computed lanes before a row or scalar reduction sees them.
        s.sync();
        s.clear(clipped, m * n);
        s.sync();
        s.copy(clipped, score, rows, live, n, n);
        product = clipped;
      }
      auto consume = [&](Value current, Value data, Value row, Value col, Value h, Value w,
                         int64_t stride) -> Value {
        slots[p.dot.getResult(0)] = data;
        for (auto r : p.sides) {
          auto src = s.offset(r.getMemRef(), s.add(s.mul(row, p.n), col));
          s.copy(slots.lookup(r.getResult()), src, h, w, stride, p.n);
        }
        s.sync();
        for (auto *op : plan.expression) {
          SmallVector<Value> args;
          for (auto v : op->getOperands()) args.push_back(slots.lookup(v));
          emitLocalMap(b, *op, slots.lookup(op->getResult(0)), lanes, true, args);
          s.sync(FenceScope::Compute);
        }
        auto result = slots.lookup(p.term);
        if (p.full) {
          b.create<ColumnSumOp>(loc, partial, result, s.number(m * n / plan.lanes),
                                s.number(plan.lanes));
          s.sync();
          auto term = b.create<FragmentSumOp>(loc, b.getF32Type(), partial, s.number(plan.lanes));
          current = b.create<arith::AddFOp>(loc, current, term);
        } else {
          emitLocalMap(b, *sum, totals, lanes, true, {totals, result});
        }
        s.sync();
        return current;
      };
      Value acc = consume(columns.getRegionIterArgs()[0], product, i, j, rows, live, n);
      if (p.symmetric) {
        auto offDiagonal = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, step, s.zero);
        auto pair = b.create<scf::IfOp>(loc, TypeRange{b.getF32Type()}, offDiagonal, true);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(pair.thenBlock());
        // No further weight reads until the next iteration. Reuse the
        // dead source panel for the opposite product, not its consumer.
        b.create<TransposePanelOp>(loc, bank, product, s.number(m), s.number(n));
        if (clipped)
          for (auto r : p.sides) s.clear(slots.lookup(r.getResult()), m * n);
        s.sync();
        b.create<scf::YieldOp>(loc, consume(acc, bank, j, i, live, rows, m));
        b.setInsertionPointToStart(pair.elseBlock());
        b.create<scf::YieldOp>(loc, acc);
        acc = pair.getResult(0);
      }
      b.create<scf::YieldOp>(loc, acc);
    }
    if (!p.full) {
      b.create<TransposePanelOp>(loc, transposed, totals, s.number(m), s.number(n));
      s.sync();
      b.create<ColumnSumOp>(loc, partial, transposed, s.number(n), s.number(m));
      s.sync();
      b.create<TransferOp>(loc, s.offset(p.store.getMemRef(), i), partial, rows, false);
      s.sync();
    }
    b.create<scf::YieldOp>(loc, columns.getResult(0));
  }
  if (p.full)
    b.create<ParticipantSumOp>(loc, p.store.getMemRef(), jobs.getResult(0));
}
struct WindowPlan {
  shared::WindowProduct p;
  shared::WindowAxis y, x;
  int64_t rows, width, positions, filters, depth, jobs;
};

std::optional<WindowPlan> planWindow(Operation &space, const CallFacts &facts,
                                    const MatrixStorage &storage, const LocalSupply &caps) {
  auto window = shared::analyzeWindowProduct(space, facts);
  if (!window || window->axes.size() > 2 || caps.consumers <= 0) return {};
  auto &p = *window;
  auto x = p.axes.back();
  auto y = p.axes.size() == 2 ? p.axes.front() : shared::WindowAxis{1, 1, 1, 0};
  int64_t bank = storage.coreGrid.filterColumns;
  int64_t pack = caps.alignment / 4;
  if (pack < 1 || bank < 1 || p.filters > bank || p.channels > caps.localTransferPlanes ||
      x.output > INT32_MAX / 4 || x.input > INT32_MAX / 4 ||
      x.stride > INT32_MAX / 4 || y.stride > INT32_MAX / 4 / x.input ||
      x.output * y.output > INT32_MAX / 4) return {};
  int64_t depth = llvm::alignTo(p.depth(), pack);
  if (depth > storage.wramBytes / 4 / bank) return {};
  int64_t available = std::min(caps.capacity, caps.budget) / 4;
  int64_t image = p.channels * y.input * x.input;
  // Keep the source image resident. The temporary is a translated panel
  // over the live positions, never a global image of all patches.
  int64_t fixed = llvm::alignTo(image, pack) + bank * depth + (p.bias ? bank : 0);
  int64_t perPosition = 2 * depth + (p.bias ? 3 : 2) * bank;
  if (fixed + pack * perPosition > available) return {};
  int64_t bound = llvm::alignDown((available - fixed) / perPosition, pack);
  int64_t share = llvm::divideCeil(p.batches * y.output * x.output, caps.consumers);
  int64_t target = std::min(bound, int64_t(llvm::alignTo(share, pack)));
  int64_t w = std::min(target, x.output);
  int64_t h = std::min(y.output, target / w);
  // Full-width strips publish in one DMA per feature. A clipped strip
  // spanning several rows must also cover the full logical width.
  int64_t positions = llvm::alignTo(h * w, pack);
  int64_t jobs = p.batches * llvm::divideCeil(y.output, h) * llvm::divideCeil(x.output, w);
  return WindowPlan{p, y, x, h, w, positions, bank, depth, jobs};
}

void emitWindow(Panels &s, WindowPlan &plan) {
  auto &p = plan.p;
  auto &b = s.b;
  auto loc = s.loc;
  int64_t m = plan.positions, n = plan.filters, k = plan.depth;
  int64_t image = plan.x.input * plan.y.input;
  int64_t output = plan.x.output * plan.y.output;
  int64_t taps = plan.x.taps * plan.y.taps;
  int64_t columns = llvm::divideCeil(plan.x.output, plan.width);
  int64_t groups = plan.jobs / p.batches;
  auto raw = s.slot("input_planes", p.channels * image);
  auto coeff = s.slot("coefficient_bank", n * k);
  auto weights = s.slot("filter", n * k, "weights");
  auto plane = s.slot("window_planes", m * k);
  auto lhs = s.slot("window_matrix", m * k);
  auto result = s.slot("product", m * n);
  auto tmp = s.slot("transpose", m * n);
  Value bias;
  if (p.bias) {
    auto row = s.slot("bias", n);
    bias = s.slot("bias_panel", m * n);
    s.clear(row, n);
    s.sync();
    b.create<TransferOp>(loc, row, s.offset(p.bias, s.zero), s.number(p.filters), false);
    s.copy(bias, row, s.number(m), s.number(n), n, 0);
  }
  s.clear(coeff, n * k);
  s.sync();
  s.copy(coeff, s.offset(p.weights, s.zero), s.number(p.filters), s.number(p.depth()), k, p.depth());
  b.create<TransferOp>(loc, weights, coeff, s.number(n * k), false);
  s.sync();
  auto sub = [&](Value v, Value w) -> Value { return b.create<arith::SubIOp>(loc, v, w); };
  auto div = [&](Value v, int64_t d) -> Value { return b.create<arith::DivSIOp>(loc, v, s.number(d)); };
  auto rem = [&](Value v, int64_t d) -> Value { return b.create<arith::RemSIOp>(loc, v, s.number(d)); };
  s.loop(s.range.getId(), s.range.getLimit(), s.range.getStride(), [&](Value id) {
    Value batch = div(id, groups);
    Value r = s.mul(div(rem(id, groups), columns), plan.rows);
    Value c = s.mul(rem(id, columns), plan.width);
    auto liveY = s.live(r, plan.y.output, plan.rows);
    auto liveX = s.live(c, plan.x.output, plan.width);
    auto source = s.offset(p.source, s.mul(batch, p.channels * image));
    b.create<TransferOp>(loc, raw, source, s.number(p.channels * image), false);
    s.clear(plane, m * k);
    s.sync();

    // A padded start may miss the input by less than one sampling step.
    // Advance by whole steps, preserving the residue of the sampling grid.
    auto intersect = [&](Value start, Value tap, shared::WindowAxis axis, Value live) {
      if (axis.stride != 1) start = s.mul(start, axis.stride);
      if (axis.dilation != 1) tap = s.mul(tap, axis.dilation);
      Value offset = sub(s.add(start, tap), s.number(axis.before));
      Value first = b.create<arith::MaxSIOp>(loc, offset, s.zero);
      Value skip = sub(first, offset);
      auto ceil = [&](Value n) { return div(s.add(n, s.number(axis.stride - 1)), axis.stride); };
      if (axis.stride != 1) {
        skip = ceil(skip);
        first = s.add(offset, s.mul(skip, axis.stride));
      }
      Value remaining = sub(s.number(axis.input), first);
      if (axis.stride != 1)
        remaining = ceil(b.create<arith::MaxSIOp>(loc, remaining, s.zero));
      Value count = b.create<arith::MinSIOp>(loc, sub(live, skip), remaining);
      return std::tuple{first, skip, count};
    };
    s.loop(s.zero, s.number(taps), s.one, [&](Value t) {
      auto [sy, dy, h] = intersect(r, div(t, plan.x.taps), plan.y, liveY);
      auto [sx, dx, w] = intersect(c, rem(t, plan.x.taps), plan.x, liveX);
      auto nonempty = [&](Value extent) {
        return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, extent, s.zero);
      };
      auto cond = b.create<arith::AndIOp>(loc, nonempty(h), nonempty(w));
      auto inside = b.create<scf::IfOp>(loc, cond, false);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(inside.thenYield());
      auto from = s.offset(raw, s.add(s.mul(sy, plan.x.input), sx), "private");
      auto at = s.add(s.mul(t, m), s.add(s.mul(dy, plan.width), dx));
      auto to = s.offset(plane, at, "private");
      int64_t pitch = plan.x.input * plan.y.stride;
      if (plan.x.stride == 1) {
        b.create<PlaneTransferOp>(loc, to, from, w, s.number(plan.width),
            s.number(pitch), sub(h, s.one), s.number(taps * m),
            s.number(image), s.number(p.channels - 1), false);
      } else {
        // Spend the two DMA repeat fields on sampled columns and channels.
        // All intermediate rectangles stay in private storage.
        s.loop(s.zero, h, s.one, [&](Value y) {
          auto dst = s.offset(to, s.mul(y, plan.width), "private");
          auto src = s.offset(from, s.mul(y, pitch), "private");
          b.create<PlaneTransferOp>(loc, dst, src, s.one, s.one,
              s.number(plan.x.stride), sub(w, s.one), s.number(taps * m),
              s.number(image), s.number(p.channels - 1), false);
        });
      }
    });
    s.sync();
    b.create<TransposePanelOp>(loc, lhs, plane, s.number(k), s.number(m));
    s.sync();
    emitPanelContract(b, *p.product, result, lhs, coeff, weights, m, n, k, false, false);
    s.sync();
    if (p.bias) {
      emitLocalMap(b, *p.shift, tmp, s.number(m * n), true, {result, bias});
      s.sync();
    }
    Value ordered = p.bias ? result : tmp;
    b.create<TransposePanelOp>(loc, ordered, p.bias ? tmp : result, s.number(m), s.number(n));
    s.sync();
    auto position = s.add(s.mul(batch, p.filters * output), s.add(s.mul(r, plan.x.output), c));
    auto dest = s.offset(p.output, position);
    Value live = b.create<arith::MulIOp>(loc, liveX, liveY);
    s.copy(dest, ordered, s.number(p.filters), live, output, m);
    s.sync();
  });
}
} // namespace

FailureOr<bool> materializeProjectedPanels(func::FuncOp fn,
    const compiler::TargetProfile &profile, RewriterBase &b) {
  auto *caps = profile.services.get<LocalSupply>();
  auto *storage = profile.services.get<MatrixStorage>();
  auto *facts = profile.services.get<CallFacts>();
  if (!caps || !storage || !facts || !profile.features.count("f32-panel-product"))
    return false;
  auto &space = fn.front().front();
  if (auto window = planWindow(space, *facts, *storage, *caps)) {
    OpBuilder::InsertionGuard guard(b);
    Panels s(b, space, fn, window->jobs, *caps);
    emitWindow(s, *window);
    b.eraseOp(&space);
    if (failed(s.memory.bind(fn, true))) return failure();
    return true;
  }
  auto plan = planFold(space, *facts, *storage, *caps);
  if (!plan) return false;
  plan->p.symmetric &= profile.features.count("reuse-symmetric-products") &&
                        plan->cols % plan->rows == 0 && plan->depth >= plan->rows &&
                        plan->p.n > plan->cols;
  OpBuilder::InsertionGuard guard(b);
  Panels s(b, space, fn, llvm::divideCeil(plan->p.m, plan->rows), *caps);
  emitFold(s, *plan);
  b.eraseOp(&space);
  if (failed(s.memory.bind(fn, true))) return failure();
  return true;
}
} // namespace intentdsl::dsa
