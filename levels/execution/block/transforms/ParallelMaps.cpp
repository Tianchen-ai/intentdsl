#include "OwnerTiles.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
namespace {
// The distributed coordinate must name a distinct physical slab even
// when the source view has a nonzero origin or padding between rows.
bool distinctSlabs(func::FuncOp fn, const CallFacts &facts, Value view,
                   unsigned axis, int64_t count) {
  auto arg = dyn_cast<BlockArgument>(view);
  if (!arg || arg.getOwner() != &fn.front() || fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
      arg.getArgNumber() >= facts.arguments.size())
    return false;
  auto *shape = facts.shapeOf(view);
  return shape && axis < shape->size() && (*shape)[axis].getAsInteger() == count &&
         kir::independentOwnerStrides(arg, cast<MemRefType>(view.getType()).getRank(), &facts);
}
} // namespace

// A sequence of independent maps can share a grid without padding the
// shorter maps to the longest trip count. Each map owns a contiguous
// interval on the second grid axis. Analyze the original scalar accesses
// before projecting addresses into tiles.
ParallelMaps planParallelMaps(func::FuncOp fn, Operation &space,
                             const compiler::TargetProfile &profile, const CallFacts &facts,
                             int64_t rows, int64_t owners) {
  if (space.hasAttr("block.fold_split") || space.hasAttr("block.pair_axis") ||
      space.hasAttr("block.group_axis") || space.hasAttr("block.map_strip") ||
      space.hasAttr("block.window_panel") || space.hasAttr("block.token_span"))
    return {};
  auto *machine = profile.services.get<OwnerMachine>();
  if (!machine || rows <= 0 || owners <= 0 || owners % rows)
    return {};

  SmallVector<int64_t> sizes;
  int64_t total = 0;
  DenseSet<Value> written, readOnly;
  bool allReuse = true;
  for (auto &op : space.getRegion(0).front().without_terminator()) {
    auto outer = dyn_cast<scf::ForOp>(op);
    if (!outer) {
      if (!isPure(&op)) return {};
      continue;
    }
    auto trip = [](scf::ForOp loop) -> int64_t {
      if (loop.getNumResults() || loop->hasAttr("kir.sequential_state") ||
          getConstantIntValue(loop.getLowerBound()) != 0 ||
          getConstantIntValue(loop.getStep()) != 1)
        return 0;
      return getConstantIntValue(loop.getUpperBound()).value_or(0);
    };
    auto inner = outer.getBody()->getOps<scf::ForOp>();
    int64_t n = trip(outer);
    if (!outer->hasAttrOfType<UnitAttr>("kir.parallel_member") ||
        !llvm::hasSingleElement(inner) || n <= 0 || n > 65535 - total)
      return {};
    auto members = *inner.begin();
    auto width = trip(members);
    // A grid slice owns one complete strip. An extra loop over narrow
    // fragments would repeatedly rematerialize the same row addresses.
    auto strip = classifyMemberStrip(fn, space, rows, members, profile, &facts);
    if (!strip || strip->reduction || strip->width != width ||
        width < int64_t(llvm::divideCeil(machine->parallelMembers, rows)))
      return {};
    // Track slab-dependent SSA values, including derived indices. A
    // read-only operand indexed by the slab is still a distinct panel.
    DenseSet<Value> varying{outer.getInductionVar()};
    auto varies = [&](Value v) { return varying.contains(v); };
    auto propagate = [&](Operation &point) {
      if (point.getNumRegions() || llvm::any_of(point.getOperands(), varies))
        varying.insert(point.result_begin(), point.result_end());
    };
    for (auto &setup : outer.getBody()->without_terminator()) {
      if (&setup == members) continue;
      if (!isPure(&setup)) return {};
      propagate(setup);
    }
    auto stores = members.getBody()->getOps<memref::StoreOp>();
    if (stores.empty()) return {};
    Value dest = (*stores.begin()).getMemRef();
    if (!written.insert(dest).second) return {};
    std::optional<unsigned> split;
    bool reuse = false;
    for (auto &point : members.getBody()->without_terminator()) {
      propagate(point);
      ValueRange coords;
      if (auto read = dyn_cast<memref::LoadOp>(point)) {
        if (read.getMemRef() != dest) {
          readOnly.insert(read.getMemRef());
          reuse |= !varies(read.getResult());
          continue;
        }
        coords = read.getIndices();
      } else if (auto store = dyn_cast<memref::StoreOp>(point)) {
        if (store.getMemRef() != dest) return {};
        coords = store.getIndices();
      } else {
        if (!isPure(&point) || point.getNumRegions()) return {};
        continue;
      }
      auto axis = llvm::find(coords, outer.getInductionVar());
      if (axis == coords.end()) return {};
      unsigned index = axis - coords.begin();
      if (split && *split != index) return {};
      split = index;
    }
    if (!split || !distinctSlabs(fn, facts, dest, *split, n)) return {};
    allReuse &= reuse;
    sizes.push_back(n);
    total += n;
  }
  if (sizes.size() < 2) return {};
  auto known = [&](Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size())
      return false;
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    return info && info->getInteger("alias_group").value_or(-1) >= 0;
  };
  if (!llvm::all_of(written, known) || !llvm::all_of(readOnly, known)) return {};
  for (Value dst : written) {
    for (Value other : written)
      if (other != dst && !orderedViewsDisjoint(fn, &facts, dst, other)) return {};
    for (Value src : readOnly)
      if (!orderedViewsDisjoint(fn, &facts, dst, src)) return {};
  }
  // Amortize the shared inputs over a pair of adjacent slabs only on
  // rectangular targets with enough row tiles to fill the machine.
  // Odd banks retain their exact one-slab grid, with no inactive work.
  auto *matrix = profile.services.get<MatrixTarget>();
  bool pair = matrix && matrix->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular &&
              allReuse && facts.participants > 0 &&
              owners / rows >= facts.participants &&
              llvm::all_of(sizes, [](int64_t n) { return n % 2 == 0; });
  return {std::move(sizes), pair ? 2 : 1};
}

bool distributeMaps(OwnerTiles &t, const ParallelMaps &plan) {
  ArrayRef<int64_t> sizes = plan.extents;
  if (sizes.empty() || !t.exactOwners) return false;
  auto &body = t.program->getRegion(0).front();
  auto loops = llvm::to_vector(body.getOps<scf::ForOp>());
  if (loops.size() != sizes.size()) return false;
  for (auto [loop, n] : llvm::zip(loops, sizes))
    if (!loop->hasAttr("kir.parallel_member") || loop.getNumResults() ||
        !loop.getInductionVar().getType().isInteger(64) ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        getConstantIntValue(loop.getUpperBound()) != n)
      return false;
  OpBuilder::InsertionGuard guard(t.b);
  // All writes are disjoint and invariant reads are immutable. Dispatch
  // after the preheaders so the arms can share the same coefficient tiles.
  t.b.setInsertionPoint(loops.back());
  Value id = t.pid(1);
  int64_t offset = 0;
  for (auto [i, loop] : llvm::enumerate(loops)) {
    int64_t n = sizes[i] / plan.grain;
    Value local = id;
    if (offset)
      local = t.b.create<arith::SubIOp>(t.loc, id, t.integer(offset));
    // Reaching an else arm proves id >= offset. The grid size already
    // proves the upper bound of the last interval.
    scf::IfOp branch;
    if (i + 1 < loops.size()) {
      auto active = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::ult,
                                             local, t.integer(n));
      branch = t.b.create<scf::IfOp>(t.loc, active, true);
      t.b.setInsertionPoint(branch.thenYield());
    }
    {
      OpBuilder::InsertionGuard region(t.b);
      if (plan.grain > 1) {
        Value grain = t.integer(plan.grain);
        auto base = t.b.create<arith::MulIOp>(t.loc, local, grain);
        auto group = t.b.create<scf::ForOp>(t.loc, t.integer(0), grain, t.integer(1));
        t.b.setInsertionPointToStart(group.getBody());
        local = t.b.create<arith::AddIOp>(t.loc, base, group.getInductionVar());
      }
      IRMapping map;
      map.map(loop.getInductionVar(), local);
      for (auto &op : loop.getBody()->without_terminator())
        t.b.clone(op, map);
    }
    if (branch)
      t.b.setInsertionPoint(branch.elseYield());
    loop.erase();
    offset += n;
  }
  t.program->setAttr("block.parallel_map_sizes", t.b.getDenseI64ArrayAttr(sizes));
  if (plan.grain > 1)
    t.program->setAttr("block.parallel_map_grain", t.b.getI64IntegerAttr(plan.grain));
  t.program->setAttr("block.fold_split", t.b.getI64IntegerAttr(offset));
  return true;
}
} // namespace intentdsl::block
