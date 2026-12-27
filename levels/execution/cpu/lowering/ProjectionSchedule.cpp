// SPDX-License-Identifier: Apache-2.0
// Form bounded contraction panels inside verified CPU owner domains. Keep
// the original pointwise SSA and pass only private matrices to the selected
// panel implementation. The same operation feeds fixed SIMD and RVV.
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include "intentdsl/levels/structured/shared/analysis/WindowProduct.h"
#include "PanelPackets.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>

namespace intentdsl::cpu {
using namespace mlir;
namespace {
struct Panels {
  OrderedOwnerSpace input, space;
  Location loc;
  OpBuilder b;
  Value zero, one, blank;

  Panels(OrderedOwnerSpace source, Value result, ArrayRef<int64_t> axes, int64_t owners,
         int64_t step)
      : input(source), loc(input.getLoc()), b(input) {
    SmallVector<Value> destinations(axes.size(), result);
    space = b.create<OrderedOwnerSpace>(loc, destinations, axes);
    space->setAttr("cpu.owners", b.getI64IntegerAttr(owners));
    space->setAttr("cpu.owner_batch", b.getI64IntegerAttr(step));
    space->setAttr("cpu.grain", b.getI64IntegerAttr(step));
    space->setAttr("cpu.worker_grain", b.getI64IntegerAttr(step));
    space->setAttr("cpu.innermost_owner", b.getI64IntegerAttr(axes.size() - 1));
    space->setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    auto &body = space.getBody().emplaceBlock();
    for (unsigned i = 0; i < axes.size(); ++i)
      body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    zero = index(0);
    one = index(1);
    blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  }

  Value id(unsigned axis) { return space.getBody().front().getArgument(axis); }
  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value mul(Value v, int64_t c) { return b.createOrFold<arith::MulIOp>(loc, v, index(c)); }
  Value add(Value v, Value k) { return b.createOrFold<arith::AddIOp>(loc, v, k); }
  Value sub(Value v, Value k) { return b.createOrFold<arith::SubIOp>(loc, v, k); }
  Value below(Value i, Value n) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, i, n);
  }
  Value min(Value x, Value y) { return b.create<arith::SelectOp>(loc, below(x,y), x,y); }
  Value alloc(int64_t count) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({count}, b.getF32Type()));
  }
  Value load(Value view, ValueRange subscripts) {
    return b.create<memref::LoadOp>(loc, view, subscripts);
  }
  void store(Value v, Value view, ValueRange at) {
    b.create<memref::StoreOp>(loc, v, view, at);
  }
  template <class F>
  void when(Value condition, F fn) {
    auto branch = b.create<scf::IfOp>(loc, condition, false);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(branch.thenYield());
    fn();
  }
  template <class F>
  void loop(Value lo, Value hi, int64_t stride, F fn) {
    auto range = b.create<scf::ForOp>(loc, lo, hi, index(stride));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(range.getBody());
    fn(range.getInductionVar());
  }
  template <class F>
  void each(int64_t n, F fn) { loop(zero, index(n), 1, fn); }
  void clear(Value buf, int64_t n) { each(n, [&](Value i) { store(blank, buf, i); }); }
  void finish() {
    b.create(OperationState(loc, "cpu.end"));
    input.erase();
  }
};

struct WindowPlan {
  shared::WindowProduct p;
  shared::WindowAxis x, y;
  int64_t width;
  bool byColumn;
};

std::optional<WindowPlan> windowPlan(OrderedOwnerSpace space, const CallFacts &facts,
                                     const RowMachine &machine) {
  auto p = shared::analyzeWindowProduct(*space, facts);
  if (!p || p->axes.size() > 2) return {};
  auto x = p->axes.back();
  auto y = p->axes.size() == 2 ? p->axes.front() : shared::WindowAxis{1, 1, 1, 0};
  int64_t lanes = machine.vectorBits / 32;
  int64_t budget = machine.privateTileBytes / 4;
  int64_t filters = p->filters, depth = p->depth();
  if (lanes < 1 || budget <= filters * depth || filters < 2) return {};
  auto available = (budget - filters * depth) / (filters + depth);
  // Choose a whole number of register packets. Prefer complete output
  // strips so independent tasks never share a destination.
  int64_t width = std::min<int64_t>(4 * lanes, llvm::alignTo(x.output, lanes));
  while (width > available && width > lanes)
    width -= lanes;
  if (width > available) return {};
  bool byColumn = p->axes.size() == 1 && x.output % width == 0 &&
                  llvm::isPowerOf2_64(width) && width <= 256;
  return WindowPlan{*p, x, y, width, byColumn};
}

void emitWindow(OrderedOwnerSpace space, WindowPlan &plan) {
  auto &p = plan.p;
  auto x = plan.x, y = plan.y;
  bool image = p.axes.size() == 2;
  int64_t width = plan.width, depth = p.depth(), filters = p.filters;
  int64_t owners = p.batches * (plan.byColumn ? x.output : y.output);
  SmallVector<int64_t> axes{0};
  if (image || plan.byColumn) axes.push_back(2);
  Panels s(space, p.output, axes, owners, plan.byColumn ? width : 1);
  auto &b = s.b;
  s.space->setAttr("cpu.window_panel", b.getDenseI64ArrayAttr({filters, width, depth}));
  Value batch = s.id(0), row = image ? s.id(1) : s.zero;
  auto weights = s.alloc(filters * depth);
  auto rhs = s.alloc(depth * width);
  auto values = s.alloc(filters * width);
  auto coordinates = [&](Value outer, Value c, Value i, Value j) {
    SmallVector<Value> indices{outer, c};
    if (image) indices.push_back(i);
    indices.push_back(j);
    return indices;
  };
  // Keep the author's reduction order (channel, then tap axes).
  auto terms = [&](auto fn) {
    s.each(p.channels, [&](Value c) {
      s.each(y.taps, [&](Value a) {
        auto base = s.mul(s.add(s.mul(c, y.taps), a), x.taps);
        s.each(x.taps, [&](Value d) { fn(c, a, d, s.add(base, d)); });
      });
    });
  };
  s.each(filters, [&](Value f) {
    terms([&](Value c, Value a, Value d, Value k) {
      s.store(s.load(p.weights, coordinates(f, c, a, d)), weights,
              s.add(s.mul(f, depth), k));
    });
  });
  auto emit = [&](Value start) {
    auto live = x.output % width ? s.min(s.sub(s.index(x.output), start), s.index(width))
                                 : s.index(width);
    s.clear(rhs, depth * width);
    terms([&](Value c, Value a, Value d, Value k) {
      auto scale = [&](Value v, int64_t by) { return by == 1 ? v : s.mul(v, by); };
      auto ceil = [&](Value v) -> Value {
        if (x.stride == 1) return v;
        return b.create<arith::DivUIOp>(s.loc, s.add(v, s.index(x.stride - 1)),
                                       s.index(x.stride));
      };
      Value sourceRow = s.sub(s.add(scale(row, y.stride), scale(a, y.dilation)),
                              s.index(y.before));
      auto copy = [&] {
        auto col = s.add(scale(start, x.stride), scale(d, x.dilation));
        auto pad = s.index(x.before);
        // Advance to the first valid sample on the original lattice.
        auto begin = ceil(s.sub(pad, s.min(col, pad)));
        auto src = x.stride == 1 ? s.sub(col, s.min(col, pad))
                                 : s.sub(s.add(col, scale(begin, x.stride)), pad);
        auto remaining = s.sub(s.index(x.input), s.min(src, s.index(x.input)));
        auto end = s.min(s.add(begin, ceil(remaining)), live);
        auto base = s.mul(k, width);
        s.loop(begin, end, 1, [&](Value j) {
          auto pos = s.sub(s.add(col, scale(j, x.stride)), pad);
          s.store(s.load(p.source, coordinates(batch, c, sourceRow, pos)), rhs, s.add(base, j));
        });
      };
      if (image) s.when(s.below(sourceRow, s.index(y.input)), copy);
      else copy();
    });
    b.create<PanelMatmul>(s.loc, weights, rhs, values, filters, width, depth, false, false, false);
    s.each(filters, [&](Value f) {
      auto shift = p.bias ? s.load(p.bias, f) : Value{};
      auto base = s.mul(f, width);
      s.loop(s.zero, live, 1, [&](Value j) {
        Value term = s.load(values, s.add(base, j));
        if (shift) term = b.create<arith::AddFOp>(s.loc, term, shift);
        s.store(term, p.output, coordinates(batch, f, row, s.add(start, j)));
      });
    });
  };
  if (plan.byColumn) emit(s.id(1));
  else s.loop(s.zero, s.index(x.output), width, emit);
  s.finish();
}

// Partition whole row panels. A full fold merges one scalar per worker
// via the normal private-column ABI. A row fold owns disjoint publications.
struct ReductionPlan {
  shared::ReducedProduct p;
  int64_t height, width, lanes, parts;
};

std::optional<ReductionPlan> reductionPlan(OrderedOwnerSpace space, const CallFacts &facts,
                                          const RowMachine &machine) {
  auto p = shared::denseReducedProduct(*space, facts, [](Operation *op) {
    return shared::projectionMath(op).has_value();
  });
  if (!p) return {};
  int64_t lanes = machine.vectorBits / 32;
  if (lanes <= 0 || !llvm::isPowerOf2_64(lanes) || lanes > 256 ||
      p->m < 2 || p->n < lanes || p->k < 2) return {};
  int64_t budget = machine.privateTileBytes / sizeof(float);
  int64_t width = std::min<int64_t>(4 * lanes, llvm::alignTo(p->n, lanes));
  int64_t workers = std::max<int64_t>(1, machine.workers);
  int64_t rows = std::max<int64_t>(1, p->m / workers);
  int64_t height = std::min<int64_t>({2 * lanes, 256, int64_t(1) << llvm::Log2_64(rows)});
  while (height * (width + 1) + (height + width) * p->k > budget) {
    if (width > lanes && width > height) width -= lanes;
    else if (height > 1) height /= 2;
    else return {};
  }
  int64_t count = llvm::divideCeil(p->m, height);
  int64_t parts = p->full ? std::min({workers, count, p->m / lanes}) : 1;
  if (!fitsColumnFold(kir::ColumnFold{p->m, 1}, parts, machine)) parts = 1;
  if (!machine.vectorPrivateTransfers) lanes = 1;
  return ReductionPlan{*p, height, width, lanes, parts};
}

struct FoldPanels {
  ReductionPlan &plan;
  shared::ReducedProduct &p;
  int64_t h, w, lanes;
  Panels s;
  OpBuilder &b;
  Location loc;
  Value lhs, rhs, acc, totals;

  FoldPanels(OrderedOwnerSpace space, ReductionPlan &r)
      : plan(r), p(r.p), h(r.height), w(r.width), lanes(r.lanes),
        s(space, p.store.getMemRef(), {0}, p.full ? 1 : p.m, p.full || p.m % h ? 1 : h),
        b(s.b), loc(s.loc), lhs(s.alloc(h * p.k)), rhs(s.alloc(p.k * w)),
        acc(s.alloc(h * w)), totals(p.full ? Value() : s.alloc(h)) {}

  template <class F>
  Value fold(Value lo, Value hi, int64_t step, Value init, F point) {
    // Row-wise sums live in the private panel. Do not retain a dummy
    // loop-carried scalar when the loop only mutates that panel.
    if (!init) {
      s.loop(lo, hi, step, [&](Value iv) { point(iv, Value()); });
      return {};
    }
    auto loop = b.create<scf::ForOp>(loc, lo, hi, s.index(step), ValueRange{init});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(loop.getBody());
    Value v = point(loop.getInductionVar(), loop.getRegionIterArgs().front());
    b.create<scf::YieldOp>(loc, v);
    return loop.getResult(0);
  }

  Value plus(Value a, Value c) { return b.create<arith::AddFOp>(loc, a, c); }
  Value packet(Value view, ValueRange indices) {
    auto type = VectorType::get({lanes}, b.getF32Type());
    return b.create<vector::TransferReadOp>(loc, type, view, indices, ArrayRef<bool>{true});
  }
  Value live(int64_t size, Value start, int64_t tile) {
    return size % tile ? s.min(s.sub(s.index(size), start), s.index(tile)) : s.index(tile);
  }

  void packRight(Value col, Value width) {
    if (p.n % w) s.clear(rhs, p.k * w);
    if (p.transpose && lanes > 1 && p.k % lanes == 0 && p.n % w == 0) {
      s.loop(s.zero, width, lanes, [&](Value j) {
        auto start = s.add(col, j);
        s.loop(s.zero, s.index(p.k), lanes, [&](Value k) {
          transposePackets(b, loc, lanes, [&](int64_t r) {
            return packet(p.b.getMemRef(), {s.add(start, s.index(r)), k});
          }, [&](int64_t r, Value data) {
            auto at = s.add(s.mul(s.add(k, s.index(r)), w), j);
            b.create<vector::TransferWriteOp>(loc, data, rhs, ValueRange{at}, ArrayRef<bool>{true});
          });
        });
      });
    } else {
      s.each(p.k, [&](Value k) {
        auto base = s.mul(k, w);
        s.loop(s.zero, width, 1, [&](Value j) {
          Value c = s.add(col, j);
          auto v = p.transpose ? s.load(p.b.getMemRef(), {c, k}) : s.load(p.b.getMemRef(), {k, c});
          s.store(v, rhs, s.add(base, j));
        });
      });
    }
  }

  // Lift the original scalar SSA over a complete packet, or replay it
  // scalarly for the last partial packet. Only live coordinates are read.
  Value evaluate(Value data, Value row, Value col, Value at, bool vectorized) {
    IRMapping map;
    auto read = [&](Value storage, ValueRange coords) {
      return vectorized ? packet(storage, coords) : s.load(storage, coords);
    };
    map.map(p.dot.getResult(0), read(data, at));
    for (auto side : p.sides)
      map.map(side.getResult(), read(side.getMemRef(), {row, col}));
    auto visit = [&](auto &self, Value v) -> Value {
      if (auto prior = map.lookupOrNull(v)) return prior;
      auto *op = v.getDefiningOp();
      Value a = self(self, op->getOperand(0)), c, out;
      if (op->getNumOperands() == 2) c = self(self, op->getOperand(1));
      switch (*shared::projectionMath(op)) {
      case shared::ProjectionMath::Identity: out = a; break;
      case shared::ProjectionMath::Add: out = plus(a, c); break;
      case shared::ProjectionMath::Sub: out = b.create<arith::SubFOp>(loc, a, c); break;
      case shared::ProjectionMath::Mul: out = b.create<arith::MulFOp>(loc, a, c); break;
      case shared::ProjectionMath::Abs: out = b.create<math::AbsFOp>(loc, a); break;
      }
      map.map(v, out);
      return out;
    };
    return visit(visit, p.term);
  }

  // A contribution belongs to a logical coordinate, not to the
  // orientation in which the contraction happened to be computed.
  Value consume(Value data, int64_t stride, Value row, Value col, Value height,
                Value width, Value total) {
    auto limit = width;
    bool fringe = p.n % stride != 0;
    if (lanes > 1 && fringe)
      limit = s.sub(width, b.create<arith::RemUIOp>(loc, width, s.index(lanes)));
    return fold(s.zero, height, 1, total, [&](Value i, Value partial) {
      auto r = s.add(row, i), base = s.mul(i, stride);
      Value sum = p.full ? partial : s.load(totals, i);
      if (lanes > 1) {
        sum = fold(s.zero, limit, lanes, sum, [&](Value j, Value init) -> Value {
          auto v = evaluate(data, r, s.add(col, j), s.add(base, j), true);
          return b.create<vector::ReductionOp>(loc, vector::CombiningKind::ADD, v, init);
        });
      }
      if (lanes == 1 || p.n % lanes)
        sum = fold(lanes == 1 ? s.zero : limit, width, 1, sum, [&](Value j, Value init) {
          auto v = evaluate(data, r, s.add(col, j), s.add(base, j), false);
          return plus(init, v);
        });
      if (p.full) return sum;
      s.store(sum, totals, i);
      return partial;
    });
  }

  // The packed right operand dies at the product. Reuse its storage to
  // transpose the result, keeping both the forward and reverse reads of
  // side inputs contiguous. This is never a transpose of the epilogue.
  void reflect() {
    s.loop(s.zero, s.index(h), lanes, [&](Value i) {
      s.loop(s.zero, s.index(w), lanes, [&](Value j) {
        if (lanes == 1) {
          auto v = s.load(acc, s.add(s.mul(i, w), j));
          s.store(v, rhs, s.add(s.mul(j, h), i));
          return;
        }
        transposePackets(b, loc, lanes, [&](int64_t r) {
          return packet(acc, s.add(s.mul(s.add(i, s.index(r)), w), j));
        }, [&](int64_t r, Value data) {
          auto at = s.add(s.mul(s.add(j, s.index(r)), h), i);
          b.create<vector::TransferWriteOp>(loc, data, rhs, ValueRange{at}, ArrayRef<bool>{true});
        });
      });
    });
  }

  Value band(Value row, Value prior) {
    auto height = live(p.m, row, h);
    if (!p.full) s.clear(totals, h);
    if (p.m % h) s.clear(lhs, h * p.k);
    s.loop(s.zero, height, 1, [&](Value i) {
      auto r = s.add(row, i), base = s.mul(i, p.k);
      s.each(p.k, [&](Value k) {
        s.store(s.load(p.a.getMemRef(), {r, k}), lhs, s.add(base, k));
      });
    });
    // Rows form complete groups of w except at the end. Compute the
    // diagonal square in full and each off-diagonal rectangle only once.
    Value begin = p.symmetric ? s.sub(row, b.create<arith::RemUIOp>(loc, row, s.index(w))) : s.zero;
    auto result = fold(begin, s.index(p.n), w, prior, [&](Value col, Value total) {
      Value width = live(p.n, col, w);
      packRight(col, width);
      b.create<PanelMatmul>(loc, lhs, rhs, acc, h, w, p.k, false, false, false);
      auto sum = consume(acc, w, row, col, height, width, total);
      if (!p.symmetric) return sum;
      auto pair = b.create<scf::IfOp>(loc, TypeRange{b.getF32Type()}, s.below(begin, col), true);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(pair.thenBlock());
      reflect();
      b.create<scf::YieldOp>(loc, consume(rhs, h, col, row, width, height, sum));
      b.setInsertionPointToStart(pair.elseBlock());
      b.create<scf::YieldOp>(loc, sum);
      return pair.getResult(0);
    });
    if (!p.full)
      s.loop(s.zero, height, 1, [&](Value i) {
        s.store(s.load(totals, i), p.store.getMemRef(), s.add(row, i));
      });
    return result;
  }

  Value balancedStripe(Value stripe) {
    int64_t count = llvm::divideCeil(p.m, h), parts = plan.parts;
    if (!p.symmetric || parts == 1 || count < 2 * parts) return stripe;
    // Reverse the second worksharing round of every complete pair to
    // give a worker with a long triangular band a short one next.
    auto offset = b.create<arith::RemUIOp>(loc, stripe, s.index(2 * parts));
    Value reverse = s.below(s.index(parts - 1), offset);
    if (auto left = count % (2 * parts))
      reverse = b.create<arith::AndIOp>(loc, reverse, s.below(stripe, s.index(count - left)));
    auto other = s.add(s.sub(stripe, offset), s.sub(s.index(3 * parts - 1), offset));
    return b.create<arith::SelectOp>(loc, reverse, other, stripe);
  }

  void emit() {
    auto dims = b.getDenseI64ArrayAttr({h, w, p.k});
    s.space->setAttr("cpu.reduced_panel", dims);
    if (p.symmetric) s.space->setAttr("cpu.symmetric_product", b.getUnitAttr());
    if (p.full) {
      int64_t parts = plan.parts;
      auto out = cast<BlockArgument>(p.store.getMemRef());
      if (parts > 1) {
        auto fn = s.space->getParentOfType<func::FuncOp>();
        auto binding = b.getDenseI64ArrayAttr({int64_t(out.getArgNumber()), 1});
        s.space->setAttr("cpu.column_partitions", b.getI64IntegerAttr(parts));
        s.space->setAttr("cpu.column_rows", b.getI64IntegerAttr(p.m));
        s.space->setAttr("cpu.private_columns", binding);
        fn->setAttr("cpu.private_columns", binding);
      }
      Value sum = fold(parts > 1 ? s.id(0) : s.zero, s.index(llvm::divideCeil(p.m, h)), parts,
                       s.blank, [&](Value stripe, Value init) {
        return band(s.mul(balancedStripe(stripe), h), init);
      });
      if (parts > 1) sum = plus(s.load(out, s.zero), sum);
      s.store(sum, out, s.zero);
    } else if (p.m % h) {
      auto residue = b.create<arith::RemUIOp>(loc, s.id(0), s.index(h));
      s.when(s.below(residue, s.one), [&] { band(s.id(0), {}); });
    } else {
      band(s.id(0), {});
    }
    s.finish();
  }
};
} // namespace

bool formProjectedPanels(OrderedOwnerSpace space, const CallFacts &facts,
                         const RowMachine &machine, bool share) {
  if (space->hasAttr("cpu.explicit_owner_group") || space->hasAttr("cpu.column_partitions") ||
      space->hasAttr("cpu.fold_tile") || machine.privateTileBytes <= 0)
    return false;
  if (auto plan = windowPlan(space, facts, machine)) {
    emitWindow(space, *plan);
    return true;
  }
  if (auto plan = reductionPlan(space, facts, machine)) {
    plan->p.symmetric &= share && plan->p.n > plan->width &&
                         plan->width % plan->height == 0 &&
                         plan->height % plan->lanes == 0 && plan->p.k >= plan->height;
    FoldPanels(space, *plan).emit();
    return true;
  }
  return false;
}
} // namespace intentdsl::cpu
