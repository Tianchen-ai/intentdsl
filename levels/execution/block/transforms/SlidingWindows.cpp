#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "OwnerConversion.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::block_pipeline {
using namespace mlir;
namespace {

// Recognize a unit-shifted coordinate, not merely an expression depending
// on time. Arithmetic on the varying coordinate has no overflow flags.
std::optional<int64_t> displacement(Value value, Value time, unsigned depth = 0) {
  if (value == time)
    return 0;
  auto *op = value.getDefiningOp();
  if (!op || depth == 8 || !isa<arith::AddIOp, arith::SubIOp>(op) ||
      !value.getType().isIndex())
    return {};
  auto offset = getConstantIntValue(op->getOperand(1));
  auto prefix = displacement(op->getOperand(0), time, depth + 1);
  int64_t result;
  if (!offset || !prefix)
    return {};
  if (auto add = dyn_cast<arith::AddIOp>(op)) {
    if (add.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
        llvm::AddOverflow(*prefix, *offset, result))
      return {};
  } else if (cast<arith::SubIOp>(op).getOverflowFlags() != arith::IntegerOverflowFlags::none ||
             llvm::SubOverflow(*prefix, *offset, result))
    return {};
  return result;
}

struct Window {
  func::FuncOp fn;
  const CallFacts &facts;
  scf::ForOp sweep, taps;
  scf::IfOp branch;
  memref::LoadOp sample;
  arith::CmpIOp guard;
  Value lane, limit;
  TypedAttr fill;
  int64_t first, width, extent;

  bool independent(Value view, int rank) {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        !kir::independentOwnerStorage(fn, view, rank, &facts))
      return false;
    return llvm::all_of(view.getUsers(), [&](Operation *op) {
      return isa<memref::LoadOp, memref::DimOp>(op) ||
             op == &fn.front().front();
    });
  }

  bool match(const block::OwnerMachine &machine) {
    if (sweep.getNumResults() || getConstantIntValue(sweep.getStep()) != 1 ||
        !sweep.getInductionVar().getType().isIndex() ||
        !llvm::hasSingleElement(sweep.getBody()->getOps<scf::ForOp>()))
      return false;
    taps = *sweep.getBody()->getOps<scf::ForOp>().begin();
    auto n = getConstantIntValue(taps.getUpperBound());
    if (!n || *n < 2 || *n > machine.maxGroupReads ||
        getConstantIntValue(taps.getStep()) != 1 || getConstantIntValue(taps.getLowerBound()) != 0 ||
        taps.getNumResults() != 1 || !taps.getResult(0).getType().isIntOrFloat() ||
        !llvm::hasSingleElement(taps.getBody()->getOps<scf::IfOp>()))
      return false;
    width = *n;
    branch = *taps.getBody()->getOps<scf::IfOp>().begin();
    if (!branch.elseBlock() || branch.getNumResults() != 1 ||
        !llvm::hasSingleElement(branch.thenBlock()->without_terminator()) ||
        !llvm::all_of(branch.elseBlock()->without_terminator(),
                      [](Operation &op) { return isa<arith::ConstantOp>(op); }))
      return false;
    sample = dyn_cast<memref::LoadOp>(&branch.thenBlock()->front());
    guard = branch.getCondition().getDefiningOp<arith::CmpIOp>();
    auto pad = branch.elseYield().getOperand(0).getDefiningOp<arith::ConstantOp>();
    if (!sample || !guard || !pad || sample.getIndices().size() != 2 ||
        branch.thenYield().getOperand(0) != sample.getResult() ||
        guard.getLhs() != sample.getIndices()[0] || !sweep.isDefinedOutsideOfLoop(guard.getRhs()) ||
        !independent(sample.getMemRef(), 2))
      return false;
    fill = pad.getValue();
    limit = guard.getRhs();
    auto &space = fn.front().front();
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    lane = sample.getIndices()[1];
    if (!axes || axes.empty() || lane != space.getRegion(0).front().getArguments().back())
      return false;
    auto size = block::orderedArgDim(fn, &facts, space.getOperands().back(),
                                     axes.asArrayRef().back());
    if (!size || *size <= 0 || block::orderedArgDim(fn, &facts, sample.getMemRef(), 1) != size)
      return false;
    extent = *size;
    auto ix = guard.getLhs().getDefiningOp<arith::AddIOp>();
    if (!ix || ix.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
        ix.getRhs() != taps.getInductionVar())
      return false;
    auto offset = displacement(ix.getLhs(), sweep.getInductionVar());
    if (!offset || *offset > INT64_MAX - width)
      return false;
    first = *offset;
    return llvm::all_of(taps.getBody()->without_terminator(), [&](Operation &op) {
      if (&op == branch.getOperation()) return true;
      if (auto read = dyn_cast<memref::LoadOp>(op))
        return canHoist(read);
      return !op.getNumRegions() && isMemoryEffectFree(&op);
    });
  }

  // Only complete independent row reads can move across a possibly empty
  // run. A feature-dependent index or a nonuniform coefficient stays put.
  bool canHoist(memref::LoadOp read) {
    auto ids = read.getIndices();
    if (ids.empty() || ids.size() > 2 || ids[0] != lane ||
        !independent(read.getMemRef(), ids.size()) ||
        block::orderedArgDim(fn, &facts, read.getMemRef(), 0) != extent)
      return false;
    return ids.size() == 1 ||
           (ids[1] == taps.getInductionVar() &&
            block::orderedArgDim(fn, &facts, read.getMemRef(), 1).value_or(0) >= width);
  }

  Value load(OpBuilder &b, Value time, int64_t tap, Value live = {}) {
    auto loc = branch.getLoc();
    Value pos = b.create<arith::AddIOp>(loc, time, b.create<arith::ConstantIndexOp>(loc, first + tap));
    Value active = b.create<arith::CmpIOp>(loc, guard.getPredicate(), pos, limit);
    if (live)
      active = b.create<arith::AndIOp>(loc, active, live);
    return b.create<scf::IfOp>(
        loc, active,
        [&](OpBuilder &inner, Location l) {
          auto x = inner.create<memref::LoadOp>(l, sample.getMemRef(), ValueRange{pos, lane});
          inner.create<scf::YieldOp>(l, x.getResult());
        },
        [&](OpBuilder &inner, Location l) {
          auto x = inner.create<arith::ConstantOp>(l, fill);
          inner.create<scf::YieldOp>(l, x.getResult());
        }).getResult(0);
  }

  // Prove a finite upper bound from min(start + n, end). A wrapped
  // signed addition yields an empty sweep and still needs a live guard.
  int64_t parallelExtent() {
    if (sweep->hasAttr("kir.sequential_state") || sweep->hasAttr("kir.ordered") ||
        fn->hasAttr("kir.strict_numerics") || width > 4)
      return 0;
    auto stop = sweep.getUpperBound().getDefiningOp<arith::SelectOp>();
    if (!stop)
      return 0;
    auto cmp = stop.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        cmp.getLhs() != stop.getTrueValue() || cmp.getRhs() != stop.getFalseValue())
      return 0;
    auto n = displacement(cmp.getLhs(), sweep.getLowerBound());
    return n && *n > 0 && llvm::isPowerOf2_64(*n) ? *n : 0;
  }

  void realize() {
    OpBuilder before(sweep);
    auto loc = sweep.getLoc();
    auto &space = fn.front().front();
    if (llvm::hasSingleElement(space.getRegion(0).front().getOps<scf::ForOp>())) {
      space.setAttr("block.window_taps", before.getI64IntegerAttr(width));
      if (auto bound = parallelExtent())
        space.setAttr("block.window_extent", before.getI64IntegerAttr(bound));
    }
    auto lo = sweep.getLowerBound(), hi = sweep.getUpperBound();
    Value live = before.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lo, hi);
    SmallVector<Value> history;
    for (int64_t j = 0; j + 1 < width; ++j)
      history.push_back(load(before, lo, j, live));
    auto loop = before.create<scf::ForOp>(loc, lo, hi, sweep.getStep(), history);
    loop->setAttr("kir.sequential_state", before.getUnitAttr());
    before.setInsertionPoint(loop);
    OpBuilder body = OpBuilder::atBlockBegin(loop.getBody());
    IRMapping main;
    main.map(sweep.getInductionVar(), loop.getInductionVar());
    auto copy = [&](Operation &op, IRMapping &map) {
      if (auto read = dyn_cast<memref::LoadOp>(op); read && canHoist(read))
        before.clone(op, map);
      else
        body.clone(op, map);
    };
    SmallVector<Value> laneValues(loop.getRegionIterArgs());
    for (auto &op : sweep.getBody()->without_terminator()) {
      if (&op == taps.getOperation()) {
        laneValues.push_back(load(body, loop.getInductionVar(), width - 1));
        Value carry = main.lookupOrDefault(taps.getInitArgs()[0]);
        for (int64_t j = 0; j < width; ++j) {
          IRMapping tile(main);
          tile.map(taps.getInductionVar(), before.create<arith::ConstantIndexOp>(loc, j));
          tile.map(taps.getRegionIterArgs()[0], carry);
          tile.map(branch.getResult(0), laneValues[j]);
          for (auto &term : taps.getBody()->without_terminator())
            if (&term != branch.getOperation())
              copy(term, tile);
          carry = tile.lookupOrDefault(taps.getYieldedValues().front());
        }
        main.map(taps.getResult(0), carry);
      } else if (auto cond = dyn_cast<scf::IfOp>(op);
                 cond && !cond.getNumResults() && !cond.elseBlock() &&
                 matchPattern(cond.getCondition(), m_One())) {
        for (auto &inst : cond.thenBlock()->without_terminator())
          copy(inst, main);
      } else
        copy(op, main);
    }
    body.create<scf::YieldOp>(loc, ValueRange(laneValues).drop_front());
    sweep.erase();
  }
};
} // namespace

static void planWindow(func::FuncOp, const compiler::TargetProfile &);

LogicalResult reuseSlidingWindows(func::FuncOp fn, const compiler::TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  auto *machine = profile.services.get<block::OwnerMachine>();
  if (!facts || !machine || !kir::orderedOwners(fn) || !profile.features.count("register-segments"))
    return success();
  auto &space = fn.front().front();
  bool changed = false;
  for (auto loop : llvm::make_early_inc_range(space.getRegion(0).front().getOps<scf::ForOp>())) {
    Window window{fn, *facts, loop};
    if (window.match(*machine)) {
      window.realize();
      changed = true;
    }
  }
  if (changed) {
    IRRewriter rw(fn.getContext());
    DominanceInfo dom(fn);
    eliminateCommonSubExpressions(rw, dom, &space);
    planWindow(fn, profile);
  }
  return success();
}
namespace {
struct BoundedWindow {
  scf::ForOp loop;
  scf::IfOp newest;
  memref::LoadOp sample;
  memref::StoreOp store;
  arith::ConstantOp pad;
  Value limit, lane;
  int64_t delta, columns, steps, extent, taps;
  SmallVector<scf::IfOp> seeds;
};
static std::optional<BoundedWindow> matchPanel(func::FuncOp fn,
                                               const compiler::TargetProfile &profile) {
  auto &space = fn.front().front();
  auto extent = space.getAttrOfType<IntegerAttr>("block.window_extent");
  auto taps = space.getAttrOfType<IntegerAttr>("block.window_taps");
  auto *panel = profile.services.get<block::WindowPanel>();
  auto *facts = profile.services.get<CallFacts>();
  if (!extent || !taps || !panel || !facts || space.hasAttr("block.pair_axis") ||
      space.hasAttr("block.group_axis") || space.hasAttr("block.matrix_rows") ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      space.hasAttr("block.token_span") || space.hasAttr("block.row_projection"))
    return {};
  const int64_t steps = panel->steps, cols = panel->columns, n = extent.getInt();
  if (n < steps * 4 || n > panel->maxElements / cols || n % steps)
    return {};
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!llvm::hasSingleElement(loops) || !axes || axes.size() < 2 ||
      body.getNumArguments() != axes.size())
    return {};
  auto channels = block::orderedArgDim(fn, facts, space.getOperands().back(),
                                        axes.asArrayRef().back());
  if (!channels || *channels <= 0 || *channels % cols != 0)
    return {};
  auto loop = *loops.begin();
  auto guards = loop.getBody()->getOps<scf::IfOp>();
  auto stores = loop.getBody()->getOps<memref::StoreOp>();
  if (!loop->use_empty() || !llvm::hasSingleElement(guards) ||
      !llvm::hasSingleElement(stores) || loop.getNumResults() + 1 != taps.getInt() ||
      !llvm::all_of(loop.getBody()->without_terminator(), [](Operation &op) {
        return isa<scf::IfOp, memref::StoreOp>(op) ||
               (!op.getNumRegions() && isPure(&op));
      }))
    return {};
  auto store = *stores.begin();
  Value lane = body.getArguments().back(), iv = loop.getInductionVar();
  // An interval private to one channel cannot supply a common time
  // vector. Keep it in the ordinary per-owner traversal.
  shared::OwnerUniformity deps(space, {lane}, block::classifyOwnerVariation);
  if (failed(deps.run()) || deps.varies(loop.getLowerBound()) ||
      deps.varies(loop.getUpperBound()))
    return {};
  if (!store->hasAttr("kir.disjoint_write") || store.getIndices().size() != 2 ||
      store.getIndices()[0] != iv || store.getIndices()[1] != lane ||
      !kir::independentOwnerStorage(fn, store.getMemRef(), 2, facts) ||
      !store.getMemRef().hasOneUse())
    return {};
  auto newest = *guards.begin();
  auto guard = newest.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!guard || guard.getPredicate() != arith::CmpIPredicate::sge ||
      !loop.isDefinedOutsideOfLoop(guard.getRhs()) || !newest.elseBlock() ||
      !llvm::hasSingleElement(newest.thenBlock()->without_terminator()) ||
      newest.getNumResults() != 1)
    return {};
  auto delta = displacement(guard.getLhs(), iv);
  auto sample = dyn_cast<memref::LoadOp>(&newest.thenBlock()->front());
  auto pad = newest.elseYield().getOperand(0).getDefiningOp<arith::ConstantOp>();
  if (!delta || !sample || !pad || sample.getIndices().size() != 2 ||
      sample.getIndices()[0] != guard.getLhs() || sample.getIndices()[1] != lane)
    return {};
  auto yielded = loop.getYieldedValues();
  if (yielded.back() != newest.getResult(0) ||
      !llvm::equal(yielded.drop_back(), loop.getRegionIterArgs().drop_front()))
    return {};
  SmallVector<scf::IfOp> seeds;
  for (auto v : loop.getInitArgs()) {
    auto seed = v.getDefiningOp<scf::IfOp>();
    if (!seed || !v.hasOneUse())
      return {};
    seeds.push_back(seed);
  }

  return BoundedWindow{loop, newest, sample, store, pad, guard.getRhs(), lane,
                       *delta, cols, steps, n, taps.getInt(), std::move(seeds)};
}
} // namespace

static void planWindow(func::FuncOp fn, const compiler::TargetProfile &profile) {
  auto &space = fn.front().front();
  if (auto p = matchPanel(fn, profile)) {
    Builder b(fn.getContext());
    space.setAttr("block.window_shape", b.getDenseI64ArrayAttr(
        {p->columns, p->extent / p->steps, p->steps}));
  }
}

// Once the physical owner grid is known, specialize a bounded window into
// independent runs. The input halo is rebuilt at each run boundary. Only
// the explicitly synthesized shift register may cross steps within a run.
// No author-provided loop-carried value can be consumed by this rewrite.
void distributeWindow(func::FuncOp fn, const compiler::TargetProfile &profile) {
  auto &space = fn.front().front();
  auto shape = space.removeAttr("block.window_shape");
  auto plan = shape ? matchPanel(fn, profile) : std::nullopt;
  space.removeAttr("block.window_extent");
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!plan || !tile || tile.getInt() != plan->columns)
    return;
  auto &[loop, newest, sample, store, pad, limit, lane, delta, cols, steps, n, taps, seeds] = *plan;
  auto &body = space.getRegion(0).front();
  auto iv = loop.getInductionVar();

  OpBuilder b(loop);
  auto loc = loop.getLoc();
  // Temporary row coordinate bound by OwnerTiles along with the column.
  // The physical launch still has one CTA per disjoint column strip.
  Value group = body.addArgument(b.getIndexType(), loc);
  space.setAttr("block.window_panel", b.getDenseI64ArrayAttr({n / steps, steps}));
  space.removeAttr("block.window_taps");
  auto add = [&](Value v, int64_t k) -> Value {
    return k ? Value(b.create<arith::AddIOp>(loc, v, b.create<arith::ConstantIndexOp>(loc, k))) : v;
  };
  Value lo = loop.getLowerBound(), hi = loop.getUpperBound();
  Value start = b.create<arith::AddIOp>(
      loc, lo, b.create<arith::MulIOp>(loc, group, b.create<arith::ConstantIndexOp>(loc, steps)));
  Value nonempty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lo, hi);
  auto read = [&](Value pos, Value live) -> Value {
    Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, pos, limit);
    valid = b.create<arith::AndIOp>(loc, live, valid);
    return b.create<scf::IfOp>(
        loc, valid,
        [&](OpBuilder &inner, Location l) {
          auto x = inner.create<memref::LoadOp>(l, sample.getMemRef(), ValueRange{pos, lane});
          inner.create<scf::YieldOp>(l, x.getResult());
        },
        [&](OpBuilder &inner, Location l) {
          auto x = inner.create<arith::ConstantOp>(l, pad.getValue());
          inner.create<scf::YieldOp>(l, x.getResult());
        }).getResult(0);
  };
  SmallVector<Value> history;
  for (int64_t i = 0; i < steps; ++i) {
    Value time = add(start, i);
    Value active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, time, hi);
    active = b.create<arith::AndIOp>(loc, active, nonempty);
    if (i == 0)
      for (int64_t j = 1 - taps; j < 0; ++j)
        history.push_back(read(add(add(start, delta), j), active));
    auto current = read(add(time, delta), active);
    IRMapping map;
    map.map(iv, time);
    map.map(loop.getRegionIterArgs(), history);
    map.map(newest.getResult(0), current);
    for (auto &op : loop.getBody()->without_terminator()) {
      if (&op == newest.getOperation())
        continue;
      if (&op != store.getOperation()) {
        b.clone(op, map);
        continue;
      }
      b.create<scf::IfOp>(loc, active, [&](OpBuilder &inner, Location l) {
        inner.clone(op, map);
        inner.create<scf::YieldOp>(l);
      });
    }
    history.erase(history.begin());
    history.push_back(current);
  }
  loop.erase();
  for (auto seed : seeds)
    seed.erase();
}
} // namespace intentdsl::block_pipeline
