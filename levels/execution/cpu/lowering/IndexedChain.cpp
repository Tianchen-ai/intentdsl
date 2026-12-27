// SPDX-License-Identifier: Apache-2.0
// Two dense contractions over the same dynamic row interval. Preserve the
// between-product SSA map and the final indexed read/modify/write in KIR.
// Only the two private products are handed to the panel implementation.
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
StringRef kind(Operation *op) { return op ? op->getName().getStringRef() : StringRef{}; }
Operation *producer(Value v, StringRef name) {
  auto *op = v ? v.getDefiningOp() : nullptr;
  return kind(op) == name ? op : nullptr;
}
Operation *mapped(Value v, StringRef name) {
  auto *op = producer(v, "kir.map");
  return op && op->getAttrOfType<StringAttr>("opcode") == name ? op : nullptr;
}
Value operand(Operation *op, unsigned i = 0) {
  return op && i < op->getNumOperands() ? op->getOperand(i) : Value{};
}
Value slice(Value v, StringRef layout) {
  auto *op = producer(v, "kir.slice");
  return op && op->getNumOperands() == 1 &&
                 op->getAttrOfType<StringAttr>("layout") == layout ? op->getOperand(0) : Value{};
}
bool gather(Value v, Value index) {
  auto *op = producer(v, "kir.gather");
  auto *guard = producer(operand(op, 2), "kir.constant");
  auto on = guard ? guard->getAttrOfType<BoolAttr>("value") : BoolAttr{};
  return on && on.getValue() && index && operand(op, 1) == index;
}

struct IndexedChain {
  func::FuncOp fn;
  const CallFacts &facts;
  Value input, offsets, members, indices, scales, first, second, dst, owner;
  SmallVector<Operation *> pointwise;
  int64_t banks, tokens, routes, depth, hidden, cols;
  int64_t mr, kr, hr, nr;
  bool columnPanels = false;
  bool workspace = false;
  bool groupFirst = false, groupSecond = false;
  bool weighted = false;

  std::optional<int64_t> number(Value v) const {
    return v ? shared::panel::integer(v, facts) : std::nullopt;
  }
  int64_t dim(Value value, unsigned i) {
    auto arg = dyn_cast_if_present<BlockArgument>(value);
    if (!arg || arg.getOwner() != &fn.front())
      return 0;
    auto *meta = facts.arguments[arg.getArgNumber()].getAsObject();
    auto *dims = meta ? meta->getArray("shape") : nullptr;
    return dims && i < dims->size() ? (*dims)[i].getAsInteger().value_or(0) : 0;
  }
  // Normalize only the exact negative-index expansion for an in-range
  // bank coordinate. Other selections must retain their own predicates.
  Value unsignedIndex(Value x, int64_t n) const {
    auto *sel = mapped(x, "select");
    if (!sel)
      return x;
    auto *lt = mapped(operand(sel), "lt");
    auto *sum = mapped(operand(sel, 1), "add");
    Value raw = operand(sel, 2);
    if (lt && sum && operand(lt) == raw && number(operand(lt, 1)) == 0 &&
        number(operand(sum)) == n && operand(sum, 1) == raw)
      return raw;
    return {};
  }
  bool bound(Value v, int64_t shift) {
    auto *read = producer(operand(mapped(v, "cast")), "kir.view_load");
    if (!read || read->getAttrOfType<StringAttr>("layout") != "i" ||
        (offsets && offsets != operand(read)))
      return false;
    offsets = operand(read);
    auto i = unsignedIndex(operand(read, 1), banks + 1);
    if (!shift)
      return i == owner;
    auto *plus = mapped(i, "add");
    return plus && operand(plus) == owner && number(operand(plus, 1)) == shift;
  }
  bool matrix(Value v, Value &bank, bool &regroup) {
    auto *dot = producer(v, "kir.tensor_contract");
    if (!dot || dot->getNumOperands() != 2 || !getElementTypeOrSelf(v).isF32() ||
        dot->hasAttr("denormal-fp-math") || dot->hasAttr("fastmath"))
      return false;
    for (auto side : {StringRef("lhs"), StringRef("rhs")}) {
      auto k = dot->getAttrOfType<DenseI64ArrayAttr>(("axes_" + side).str());
      auto batch = dot->getAttrOfType<DenseI64ArrayAttr>(("batch_" + side).str());
      if (!k || k.size() != 1 || k[0] != (side == "lhs" ? 1 : 0) || !batch || !batch.empty())
        return false;
    }
    auto *load = producer(operand(dot, 1), "kir.view_load");
    if (!load || load->getAttrOfType<StringAttr>("layout") != "iaa" ||
        unsignedIndex(operand(load, 1), banks) != owner)
      return false;
    regroup = intentdsl::kir::permitsResidentDotRegrouping(fn, dot);
    bank = operand(load);
    return true;
  }

  bool match(const RowMachine &machine) {
    if (!machine.relaxedFloatAdd || !fn->hasAttr("kir.structured") ||
        fn->hasAttr("kir.strict_numerics") ||
        !intentdsl::kir::permitsContraction(fn) ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    Operation *loop = nullptr;
    for (auto &op : fn.front().without_terminator()) {
      if (!loop && kind(&op) == "kir.forall")
        loop = &op;
      else if (op.getNumRegions() || !isMemoryEffectFree(&op))
        return false;
    }
    auto *dom = producer(operand(loop), "kir.domain");
    if (!dom || loop->getNumOperands() != 1 || number(operand(dom)) != 0 ||
        number(operand(dom, 2)) != 1)
      return false;
    banks = number(operand(dom, 1)).value_or(0);
    if (banks < 1 || banks > INT32_MAX)
      return false;
    Block &body = loop->getRegion(0).front();
    owner = body.getArgument(0);
    Operation *update = nullptr;
    for (auto &op : body.without_terminator()) {
      if (!update && kind(&op) == "kir.atomic.rmw")
        update = &op;
      else if (op.getNumRegions() || (!isMemoryEffectFree(&op) &&
               kind(&op) != "kir.view_load" && kind(&op) != "kir.gather"))
        return false;
    }
    if (!update || !update->use_empty() ||
        update->getAttrOfType<StringAttr>("mode") != "add" ||
        update->getAttrOfType<StringAttr>("ordering") != "relaxed")
      return false;
    dst = operand(update);
    auto *positions = producer(operand(update, 1), "kir.pack");
    if (!positions || positions->getNumOperands() != 2)
      return false;
    auto ids = slice(operand(positions), "an");
    auto columns = slice(operand(positions, 1), "na");
    auto *range = producer(operand(producer(columns, "kir.indices")), "kir.domain");
    if (!ids || !range || number(operand(range)) != 0 || number(operand(range, 2)) != 1)
      return false;
    cols = number(operand(range, 1)).value_or(0);
    auto token = operand(mapped(ids, "cast"));
    auto *lookup = producer(token, "kir.gather");
    auto route = operand(lookup, 1);
    if (!gather(token, route))
      return false;
    indices = operand(lookup);
    auto *sliceLoad = producer(operand(mapped(route, "cast")), "kir.view_load");
    auto *cut = producer(operand(sliceLoad, 1), "kir.slice_domain");
    if (!cut || sliceLoad->getAttrOfType<StringAttr>("layout") != "d" ||
        cut->getAttrOfType<StringAttr>("bounds") != "lu" ||
        !bound(operand(cut, 1), 0) || !bound(operand(cut, 2), 1))
      return false;
    members = operand(sliceLoad);
    routes = dim(members, 0);
    if (routes <= 0 || number(operand(cut)) != routes)
      return false;
    auto value = operand(update, 2);
    if (auto *mul = mapped(value, "mul")) {
      Value weight = slice(operand(mul, 1), "an");
      if (!gather(weight, route) || mul->hasAttr("denormal-fp-math") ||
          mul->hasAttr("fastmath"))
        return false;
      weighted = true;
      scales = operand(weight.getDefiningOp());
      value = operand(mul);
    }
    if (!matrix(value, second, groupSecond))
      return false;
    auto inner = operand(value.getDefiningOp());
    // Lift the author's pointwise chain. It must consume just the previous
    // element and scalar literals; neither dimension may be reduced here.
    while (auto *map = producer(inner, "kir.map")) {
      if (!isMemoryEffectFree(map) || map->getNumOperands() < 1 ||
          !isa<RankedTensorType>(operand(map).getType()) ||
          !llvm::all_of(map->getOperands().drop_front(), [](Value v) {
            return v.getType().isIntOrFloat() && producer(v, "kir.constant");
          }))
        return false;
      pointwise.push_back(map);
      inner = operand(map);
    }
    if (!matrix(inner, first, groupFirst))
      return false;
    auto lhs = operand(inner.getDefiningOp());
    auto *data = producer(lhs, "kir.gather");
    auto *coord = producer(operand(data, 1), "kir.pack");
    if (!data || !coord || coord->getNumOperands() != 2 ||
        slice(operand(coord), "an") != ids || slice(operand(coord, 1), "na") != columns ||
        !gather(lhs, coord->getResult(0)))
      return false;
    input = operand(data);
    tokens = dim(input, 0);
    depth = dim(input, 1);
    hidden = dim(second, 1);
    if (depth != cols || cols <= 0 || hidden <= 0 || tokens <= 0 ||
        hidden > INT32_MAX || depth > INT32_MAX || routes > INT32_MAX)
      return false;

    DenseSet<int64_t> aliases;
    auto layout = [&](Value v, Type t, ArrayRef<int64_t> shape) {
      auto arg = dyn_cast_if_present<BlockArgument>(v);
      if (!arg || arg.getOwner() != &fn.front())
        return false;
      auto type = dyn_cast<MemRefType>(v.getType());
      auto *meta = facts.arguments[arg.getArgNumber()].getAsObject();
      auto *strides = meta ? meta->getArray("strides") : nullptr;
      if (!type || type.getElementType() != t || type.getRank() != int64_t(shape.size()) ||
          !strides || strides->size() != shape.size())
        return false;
      auto id = meta->getInteger("alias_group");
      if (!id || *id < 0 || !aliases.insert(*id).second)
        return false;
      int64_t pitch = 1;
      for (size_t i = shape.size(); i-- > 0;) {
        if (dim(v, i) != shape[i] || (*strides)[i].getAsInteger() != pitch ||
            __builtin_mul_overflow(pitch, shape[i], &pitch))
          return false;
      }
      return true;
    };
    Builder b(fn.getContext());
    auto half = b.getF16Type();
    auto i32 = b.getI32Type();
    if (!layout(input, half, {tokens, depth}) || !layout(first, half, {banks, depth, hidden}) ||
        !layout(second, half, {banks, hidden, cols}) ||
        !layout(dst, b.getF32Type(), {tokens, cols}) ||
        !layout(offsets, i32, {banks + 1}) || !layout(members, i32, {routes}) ||
        !layout(indices, i32, {routes}) || (weighted && !layout(scales, b.getF32Type(), {routes})))
      return false;
    auto tile = [](int64_t n) {
      int64_t block = 128;
      while (block > 1 && n % block)
        block /= 2;
      return block;
    };
    kr = tile(depth);
    hr = tile(hidden);
    nr = tile(cols);
    if (std::min({kr, hr, nr}) < 8)
      return false;
    auto limit = machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    if (machine.l2CacheBytes)
      limit = std::min<int64_t>(limit, machine.l2CacheBytes / 2);
    mr = 32;
    while (mr >= 4 && 4 * (mr * (cols + kr + hr + nr) + std::max(kr * hr, hr * nr)) > limit)
      mr /= 2;
    // Amortize each widened weight panel across the live route rows.
    // A complete column traversal can use a slice of the private state
    // directly. Only the row-major fallback needs a separate output tile.
    if (mr >= 4 && machine.privatePanelBytes && cols > nr) {
      int64_t free = std::min(limit, machine.privatePanelBytes) / 4 -
                     std::max(kr * hr, hr * nr);
      int64_t capacity = free / (cols + kr + hr);
      if (capacity >= mr) {
        columnPanels = true;
        auto useful = std::min<int64_t>({capacity, routes / banks, 128});
        mr = std::max(mr, useful / 8 * 8);
        // Only one output panel is hot during a contraction. Price the
        // packed operands and that panel against the private cache. The
        // remaining columns have a longer lifetime and can use the task
        // workspace. Require at least twice the weight reuse before taking
        // on the allocation. The route count is an estimate, never a bound
        // on a particular bank: the tail is still handled below.
        if (machine.taskWorkspaceBytes > 0) {
          int64_t resident = free / (kr + hr + nr);
          int64_t saved = machine.taskWorkspaceBytes / 4 / cols;
          int64_t target = llvm::bit_floor<uint64_t>(std::min({resident, saved, routes / banks}));
          if (target >= mr * 2) {
            mr = target;
            workspace = true;
          }
        }
      }
    }
    // With independent output storage the latent strip can grow without
    // spilling the live weight panel. Keep both products on the same
    // geometry and consume each gathered input across more output columns.
    // Count the FP32 input, weight, activation and one hot output slice
    // against private capacity. The innermost contraction needs only one
    // register tile's input streams and destination resident in L1.
    if (workspace && kr == hr && hr == nr && machine.vectorBits == 512 &&
        machine.ownerRegisters >= 24 && machine.l1CacheBytes > 4096) {
      int64_t stripe = 2 * (machine.vectorBits / 32);
      int64_t rowBlock = 8;
      int64_t privateElements = std::min(limit, machine.privatePanelBytes) / 4;
      int64_t hotElements = (machine.l1CacheBytes - 4096) / 4;
      for (int64_t next = hr * 2; next <= privateElements / next; next *= 2) {
        if (depth % next || hidden % next || cols % next ||
            mr > (privateElements / next - next) / 3 ||
            next > (hotElements - rowBlock * stripe) / (rowBlock + stripe))
          break;
        kr = hr = nr = next;
      }
    }
    return mr >= 4;
  }
};

// Keep the intermediate at its authored precision. The split over the
// latent dimension carries a private FP32 output and visits K in order.
struct IndexedOwner {
  IndexedChain &p;
  OpBuilder b;
  Location l;
  Value bank, zero, one, blank, a, bTile, activations, block, state;

  explicit IndexedOwner(IndexedChain &plan)
      : p(plan), b(&p.fn.front().front()), l(p.fn.getLoc()) {}
  Value idx(int64_t n) { return b.create<arith::ConstantIndexOp>(l, n); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(l, x, y); }
  Value sub(Value x, Value y) { return b.create<arith::SubIOp>(l, x, y); }
  Value at(Value i, Value j, int64_t n) {
    return add(b.create<arith::MulIOp>(l, i, idx(n)), j);
  }
  Value load(Value v, ValueRange coords) {
    return b.create<memref::LoadOp>(l, v, coords);
  }
  void put(Value v, Value off, Value x) {
    b.create<memref::StoreOp>(l, x, v, ValueRange{off});
  }
  Value index(Value v, Value i) {
    return b.create<arith::IndexCastOp>(l, b.getIndexType(), load(v, i));
  }
  Value bound(Value i) {
    auto n = idx(p.routes);
    auto x = index(p.offsets, i);
    auto negative = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt, x, zero);
    Value start = b.create<arith::SelectOp>(l, negative, add(n, x), x);
    Value lo = b.create<arith::MaxSIOp>(l, start, zero);
    return b.create<arith::MinSIOp>(l, lo, n);
  }
  Value alloc(int64_t n) {
    return b.create<memref::AllocaOp>(l, MemRefType::get({n}, b.getF32Type()));
  }
  Value wide(Value v) {
    return v.getType().isF32() ? v : b.create<arith::ExtFOp>(l, b.getF32Type(), v).getResult();
  }
  template <class F> void loop(Value begin, Value end, int64_t step, F emit, bool vector = false) {
    auto sweep = b.create<scf::ForOp>(l, begin, end, step == 1 ? one : idx(step));
    if (vector)
      sweep->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(sweep.getBody());
    emit(sweep.getInductionVar());
  }
  // Keep strided row arithmetic outside the contiguous lane loop. Both
  // operands then expose an invariant base plus the same unit coordinate.
  void pack(Value banked, Value k, Value col, int64_t rows, int64_t n) {
    loop(zero, idx(rows), 1, [&](Value i) {
      auto row = add(k, i), base = at(i, zero, n);
      loop(zero, idx(n), 1, [&](Value j) {
        put(bTile, add(base, j), wide(load(banked, ValueRange{bank, row, add(col, j)})));
      }, true);
    });
  }
  void transferState(Value col, bool publish) {
    loop(zero, idx(p.mr), 1, [&](Value i) {
      auto src = at(i, col, p.cols), dst = at(i, zero, p.nr);
      loop(zero, idx(p.nr), 1, [&](Value j) {
        auto a = add(src, j), d = add(dst, j);
        if (publish)
          put(state, a, load(block, d));
        else
          put(block, d, load(state, a));
      }, true);
    });
  }
  Value mapElement(Value x) {
    for (auto *op : llvm::reverse(p.pointwise)) {
      IRMapping values;
      values.map(op->getOperand(0), x);
      for (auto v : op->getOperands().drop_front()) {
        auto attr = cast<TypedAttr>(v.getDefiningOp()->getAttr("value"));
        values.map(v, b.create<arith::ConstantOp>(l, attr).getResult());
      }
      x = b.clone(*op, values)->getResult(0);
      x.setType(getElementTypeOrSelf(x));
    }
    return wide(x);
  }

  void product(Value lhs, Value dst, int64_t n, int64_t k, bool regroup, Value column = {}) {
    auto panel = b.create<PanelMatmul>(l, lhs, bTile, dst, p.mr, n, k,
                                      false, false, true, Value{}, column);
    if (regroup)
      panel->setAttr("cpu.reassoc_dot", b.getUnitAttr());
  }

  void emit() {
    p.fn->setAttr("kir.domain_arg",
                  b.getI64IntegerAttr(cast<BlockArgument>(p.first).getArgNumber()));
    auto space = b.create<OrderedOwnerSpace>(l, ValueRange{p.first}, ArrayRef<int64_t>{0});
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(p.nr));
    // Route counts are data dependent. Preserve the bound argument so
    // observations can use the actual cuts, including clipped last blocks.
    space->setAttr("cpu.indexed_extent", b.getDenseI64ArrayAttr({
        p.routes, p.cols, p.depth, p.hidden, cast<BlockArgument>(p.offsets).getArgNumber()}));
    space->setAttr("cpu.indexed_tile", b.getDenseI64ArrayAttr({p.mr, p.nr, p.kr, p.hr}));
    if (p.columnPanels)
      space->setAttr("cpu.projected_panel", b.getDenseI64ArrayAttr({p.mr, p.nr}));
    auto &body = space.getBody().emplaceBlock();
    bank = body.addArgument(b.getIndexType(), l);
    b.setInsertionPointToStart(&body);
    a = alloc(p.mr * p.kr);
    bTile = alloc(std::max(p.kr * p.hr, p.hr * p.nr));
    activations = alloc(p.mr * p.hr);
    if (!p.columnPanels)
      block = alloc(p.mr * p.nr);
    state = alloc(p.mr * p.cols);
    if (p.workspace)
      state.getDefiningOp()->setAttr("cpu.task_workspace", b.getUnitAttr());
    zero = idx(0);
    one = idx(1);
    blank = b.create<arith::ConstantOp>(l, b.getF32FloatAttr(0));
    auto begin = bound(bank), end = bound(add(bank, one));
    loop(begin, end, p.mr, [&](Value base) {
      Value count = b.create<arith::MinSIOp>(l, sub(end, base), idx(p.mr));
      // For a short final row tile, reuse one live input row solely
      // for inactive arithmetic. Never read or publish a padded index.
      auto last = sub(end, one);
      loop(zero, idx(p.mr * p.cols), 1,
           [&](Value i) { put(state, i, blank); }, true);
      loop(zero, idx(p.hidden), p.hr, [&](Value h) {
        loop(zero, idx(p.mr * p.hr), 1,
             [&](Value i) { put(activations, i, blank); }, true);
        loop(zero, idx(p.depth), p.kr, [&](Value k) {
          loop(zero, idx(p.mr), 1, [&](Value i) {
            Value pos = b.create<arith::MinSIOp>(l, add(base, i), last);
            Value row = index(p.indices, index(p.members, pos));
            Value dst = at(i, zero, p.kr);
            loop(zero, idx(p.kr), 1, [&](Value d) {
              Value x = load(p.input, ValueRange{row, add(k, d)});
              put(a, add(dst, d), wide(x));
            }, true);
          });
          pack(p.first, k, h, p.kr, p.hr);
          product(a, activations, p.hr, p.kr, p.groupFirst);
        });
        loop(zero, idx(p.mr * p.hr), 1, [&](Value i) {
          put(activations, i, mapElement(load(activations, i)));
        }, true);
        loop(zero, idx(p.cols), p.nr, [&](Value n) {
          pack(p.second, h, n, p.hr, p.nr);
          if (p.columnPanels) {
            product(activations, state, p.nr, p.hr, p.groupSecond, n);
            return;
          }
          transferState(n, false);
          product(activations, block, p.nr, p.hr, p.groupSecond);
          transferState(n, true);
        });
      });
      loop(zero, count, 1, [&](Value i) {
        auto route = index(p.members, add(base, i));
        auto row = index(p.indices, route);
        Value scale = p.weighted ? load(p.scales, route) : Value{};
        auto emit = [&](Value j, Value offset) {
          Value v = load(state, offset);
          if (scale)
            v = b.create<arith::MulFOp>(l, v, scale);
          b.create<RelaxedAccumulate>(l, p.dst, ValueRange{row, j}, v, "add", "relaxed");
        };
        if (p.columnPanels)
          loop(zero, idx(p.cols), p.nr, [&](Value n) {
            auto start = at(n, at(i, zero, p.nr), p.mr);
            loop(zero, idx(p.nr), 1, [&](Value j) {
              emit(add(n, j), add(start, j));
            });
          });
        else
          loop(zero, idx(p.cols), 1, [&](Value j) {
            emit(j, at(i, j, p.cols));
          });
      });
    });
    b.create<cpu::end>(l);
    auto &entry = p.fn.front();
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    p.fn->removeAttr("kir.structured");
  }
};
} // namespace

bool formIndexedChain(func::FuncOp fn, const CallFacts &facts,
                      const RowMachine &machine) {
  IndexedChain plan{fn, facts};
  if (!plan.match(machine))
    return false;
  IndexedOwner(plan).emit();
  return true;
}
} // namespace intentdsl::cpu
