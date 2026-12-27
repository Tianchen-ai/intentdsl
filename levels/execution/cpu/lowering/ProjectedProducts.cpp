// SPDX-License-Identifier: Apache-2.0
// Project a scalar contraction back to the two independent output axes.
// The register panel consumes only widened operands. Packing and the
// destination update remain the original SSA, including explicit rounding.
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "PanelPackets.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include <numeric>

namespace intentdsl::cpu {
using namespace mlir;
bool formProjectedPanels(OrderedOwnerSpace, const CallFacts &, const RowMachine &, bool);
namespace {
bool opIs(Operation *op, StringRef tag) {
  return op && op->getName().getStringRef() == "kir.map" &&
         op->getAttrOfType<StringAttr>("opcode") == tag;
}
int64_t trip(scf::ForOp loop) {
  if (!loop || !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return -1;
  auto n = getConstantIntValue(loop.getUpperBound()).value_or(-1);
  return n > 0 && n <= INT32_MAX ? n : -1;
}

// A conservative magnitude bound for scalar bit-field decoders. The
// sum of magnitudes also bounds every intermediate partial sum. All
// integers in [-2^24, 2^24] and their bounded products are exact in f32.
constexpr int64_t exact = 1 << 24;
int64_t magnitude(Value v, unsigned remaining = 8) {
  if (!remaining || !v.getType().isInteger(32))
    return exact + 1;
  auto *op = v.getDefiningOp();
  if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
    return ext.getIn().getType().isInteger(8) ? 128 : exact + 1;
  if (auto ext = v.getDefiningOp<arith::ExtUIOp>())
    return ext.getIn().getType().isInteger(8) ? 255 : exact + 1;
  if (!op || op->getNumOperands() != 2)
    return exact + 1;
  auto bound = [&](unsigned i) { return magnitude(op->getOperand(i), remaining - 1); };
  auto n = getConstantIntValue(op->getOperand(1)).value_or(-1);
  if ((isa<arith::AndIOp>(op) || opIs(op, "bit_and")) && n >= 0)
    return std::min(n, exact + 1);
  if ((isa<arith::ShLIOp>(op) || opIs(op, "shl")) && n >= 0 && n < 24)
    return std::min(bound(0) << n, exact + 1);
  if (isa<arith::SubIOp, arith::AddIOp>(op) ||
      opIs(op, "sub") || opIs(op, "add"))
    return std::min(bound(0) + bound(1), exact + 1);
  return exact + 1;
}

// A packet axis is legal only if every varying load is unit stride and
// the rest of the projection is lane-wise. Keep constants and the index
// subgraph scalar. This includes the bit operations of low-precision
// decoders, without recognizing a format by the name of its author.
struct PackPlan {
  DenseSet<Value> packets;
  DenseMap<Value, int64_t> replication{};
  DenseMap<Value, std::pair<int64_t, int64_t>> shifts{};
  bool transpose = false;
  int64_t lanes = 0;
  bool match(Value input, Value axis, ArrayRef<Operation *> ops, int64_t count) {
    packets.clear();
    replication.clear();
    shifts.clear();
    DenseSet<Value> remainders;
    // Packet starts are multiples of count in the original reduction
    // slab. For contiguous fixed-size fields, the quotient names the
    // word and the remainder selects a field within the word.
    for (auto *op : ops) {
      auto rem = dyn_cast<arith::RemSIOp>(op);
      if (!rem || rem.getLhs() != axis || !rem->hasOneUse())
        continue;
      auto group = getConstantIntValue(rem.getRhs()).value_or(0);
      auto mul = dyn_cast<arith::MulIOp>(*rem->getUsers().begin());
      if (group < 2 || count % group || !mul || !mul->hasOneUse() ||
          mul.getLhs() != rem.getResult())
        continue;
      auto bits = getConstantIntValue(mul.getRhs()).value_or(0);
      auto *convert = *mul->getUsers().begin();
      if (bits < 1 || bits > 32 / group || !opIs(convert, "cast") ||
          !convert->getResult(0).getType().isInteger(32))
        continue;
      shifts[convert->getResult(0)] = {group, bits};
      remainders.insert(rem.getResult());
    }
    for (auto *op : ops) {
      Value dst = op->getResult(0);
      if (auto quotient = dyn_cast<arith::FloorDivSIOp>(op);
          quotient && quotient.getLhs() == axis) {
        auto group = getConstantIntValue(quotient.getRhs()).value_or(0);
        if (group < 2 || count % group || count / group < 2 ||
            !llvm::all_of(dst.getUsers(), [&](Operation *user) {
              auto load = dyn_cast<memref::LoadOp>(user);
              return load && !load.getIndices().empty() && load.getIndices().back() == dst &&
                     llvm::count(load.getIndices(), dst) == 1;
            }))
          return false;
        replication[dst] = group;
        continue;
      }
      if (shifts.count(dst)) {
        packets.insert(dst);
        continue;
      }
      if (remainders.contains(dst))
        continue;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        auto ix = load.getIndices();
        if (ix.empty() || (ix.back() != axis && !replication.count(ix.back())) ||
            llvm::any_of(ix.drop_back(), [&](Value v) { return v == axis || packets.contains(v); }))
          return false;
        auto type = dst.getType();
        if (!type.isF16() && !type.isF32() && !type.isInteger(8) && !type.isInteger(32))
          return false;
      } else {
        if (llvm::is_contained(op->getOperands(), axis))
          return false;
        if (!llvm::any_of(op->getOperands(), [&](Value v) { return packets.contains(v); }))
          continue;
        if (opIs(op, "cast")) {
          if (op->hasAttr("saturate") || !dst.getType().isF32() ||
              !(op->getOperand(0).getType().isF16() || op->getOperand(0).getType().isInteger(32)))
            return false;
        } else if (opIs(op, "bit_and") || opIs(op, "shr") ||
                   opIs(op, "shl") || opIs(op, "sub")) {
          if (!dst.getType().isInteger(32) || op->getNumOperands() != 2 ||
              op->hasAttr("saturate"))
            return false;
        } else if (opIs(op, "mul")) {
          if (!dst.getType().isF32() || op->hasAttr("fastmath") ||
              op->hasAttr("denormal-fp-math") || op->hasAttr("saturate"))
            return false;
        } else if (!isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp,
                        arith::SIToFPOp, arith::BitcastOp, arith::AndIOp,
                        arith::OrIOp, arith::ShRUIOp, arith::ShLIOp,
                        arith::AddIOp, arith::SubIOp, arith::MulFOp,
                        arith::CmpIOp, arith::SelectOp>(op))
          return false;
        auto t = dst.getType();
        if (!t.isF32() && !t.isInteger(1) && !t.isInteger(32))
          return false;
      }
      packets.insert(dst);
    }
    return packets.contains(input);
  }
};

struct Product {
  OrderedOwnerSpace space;
  const CallFacts &facts;
  const RowMachine &machine;
  scf::ForOp columns, ordered, reduction, inner;
  memref::StoreOp store;
  Value i, j, a, b, dst;
  int64_t m, n, k, slab, mr, nr, kr;
  int64_t reuse = 1;
  bool integer = false, invariantRight = false, groupedSum = false;
  bool partitioned = false, sibling = false;
  SmallVector<Operation *> left, right, before, update, after;
  PackPlan lhsPack, rhsPack;
  DenseSet<Value> reads;
  func::FuncOp fn;

  // Each value used in a packed operand may depend on its own free
  // coordinate, the reduction axes and the current ordered step only.
  bool collect(Value x, ArrayRef<Value> allowed, SmallVectorImpl<Operation *> &ops) {
    if (llvm::is_contained(allowed, x))
      return true;
    if (auto arg = dyn_cast<BlockArgument>(x))
      return arg.getOwner() == &fn.front();
    Operation *op = x.getDefiningOp();
    if (!op || op->getNumRegions() || op->getNumResults() != 1)
      return false;
    if (llvm::is_contained(ops, op))
      return true;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto base = dyn_cast<BlockArgument>(load.getMemRef());
      if (!base || base.getOwner() != &fn.front())
        return false;
      if (base == dst) {
        if (!ordered || &ops != &before ||
            !llvm::equal(load.getIndices(), store.getIndices()))
          return false;
      } else
        reads.insert(base);
    } else if (!isMemoryEffectFree(op) ||
               (op->getName().getDialectNamespace() != "arith" &&
                op->getName().getStringRef() != "kir.map"))
      return false;
    for (auto v : op->getOperands())
      if (!collect(v, allowed, ops))
        return false;
    ops.push_back(op);
    return true;
  }

  bool layout(Value x, int64_t &alias) {
    auto base = dyn_cast<BlockArgument>(x);
    if (!base || base.getOwner() != &fn.front())
      return false;
    auto *meta = facts.arguments[base.getArgNumber()].getAsObject();
    auto *shape = meta ? meta->getArray("shape") : nullptr;
    auto *strides = meta ? meta->getArray("strides") : nullptr;
    auto type = dyn_cast<MemRefType>(x.getType());
    if (!type || !shape || !strides || shape->size() != strides->size() ||
        shape->size() != size_t(type.getRank()))
      return false;
    int64_t pitch = 1;
    for (size_t d = shape->size(); d-- > 0;) {
      auto extent = (*shape)[d].getAsInteger().value_or(0);
      if (extent <= 0 || extent > INT32_MAX || (*strides)[d].getAsInteger() != pitch ||
          (!type.isDynamicDim(d) && type.getDimSize(d) != extent) ||
          __builtin_mul_overflow(pitch, extent, &pitch))
        return false;
    }
    alias = meta->getInteger("alias_group").value_or(-1);
    return alias >= 0;
  }

  // Prove a contiguous K packet through a dense reshape. A quantity
  // that starts aligned and advances by one within a packet may be
  // reduced modulo a multiple of its width. The matching quotient
  // remains invariant. Never coalesce across a partial inner extent.
  bool packetize(PackPlan &plan, ArrayRef<Operation *> path, Value value, int64_t lanes) {
    DenseSet<Value> aligned{reduction.getInductionVar()}, ramp{inner.getInductionVar()};
    auto multiple = [&](Value v) {
      return aligned.contains(v) || getConstantIntValue(v).value_or(-1) % lanes == 0;
    };
    for (auto *op : path) {
      Value out = op->getResult(0);
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        auto indices = load.getIndices();
        auto *dims = facts.shapeOf(load.getMemRef());
        if (!dims || indices.empty() || !ramp.contains(indices.back()) ||
            dims->back().getAsInteger().value_or(-1) % lanes ||
            llvm::any_of(indices.drop_back(), [&](Value x) { return ramp.contains(x); }) ||
            (!out.getType().isF32() && !out.getType().isF16() && !out.getType().isBF16()))
          return false;
        plan.packets.insert(out);
        continue;
      }
      if (llvm::any_of(op->getOperands(), [&](Value x) { return plan.packets.contains(x); })) {
        if (op->getNumOperands() != 1 || op->hasAttr("denormal-fp-math") ||
            op->hasAttr("fastmath") || op->hasAttr("saturate"))
          return false;
        auto from = op->getOperand(0).getType(), to = out.getType();
        if (!((isa<arith::ExtFOp>(op) || opIs(op, "cast")) && to.isF32() &&
              (from.isBF16() || from.isF16())) &&
            !(opIs(op, "cast") && from.isF32() && (to.isF16() || to.isBF16())))
          return false;
        plan.packets.insert(out);
        continue;
      }
      if (!llvm::any_of(op->getOperands(), [&](Value x) { return ramp.contains(x); })) {
        if (isa<arith::MulIOp>(op) && (multiple(op->getOperand(0)) || multiple(op->getOperand(1))))
          aligned.insert(out);
        continue;
      }
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (!multiple(add.getLhs()) && !multiple(add.getRhs()))
          return false;
        ramp.insert(out);
      } else if (isa<arith::RemUIOp, arith::DivUIOp>(op) && ramp.contains(op->getOperand(0)) &&
                 getConstantIntValue(op->getOperand(1)).value_or(0) > 0 &&
                 multiple(op->getOperand(1))) {
        if (isa<arith::RemUIOp>(op))
          ramp.insert(out);
      } else
        return false;
    }
    plan.lanes = lanes;
    return plan.packets.contains(value);
  }

  // A partitioned multiply may share its row with an independent
  // reduction. Keep that computation verbatim, once per original row.
  // Neither its algebra nor its result type is used to select a panel.
  bool partition(int64_t alias) {
    auto &root = space.getBody().front();
    if (!columns || columns.getInductionVar() != j || root.getArgument(0) != i ||
        reduction->hasAttr("kir.sequential_state") || reduction->hasAttr("kir.ordered_members") ||
        !matchPattern(reduction.getLowerBound(), m_Zero()) ||
        !matchPattern(reduction.getInitArgs()[0], m_PosZeroFloat()) ||
        store.getValue() != reduction.getResult(0) || !machine.uniformPanelMath)
      return false;
    auto *sum = reduction.getYieldedValues()[0].getDefiningOp();
    if (!opIs(sum, "add") || sum->getNumOperands() != 2 ||
        sum->getOperand(0) != reduction.getRegionIterArgs().front() ||
        sum->hasAttr("fastmath") || sum->hasAttr("denormal-fp-math"))
      return false;
    inner = sum->getOperand(1).getDefiningOp<scf::ForOp>();
    if (!inner || inner->getBlock() != reduction.getBody() || inner.getNumResults() != 1 ||
        inner->hasAttr("kir.sequential_state") || !matchPattern(inner.getLowerBound(), m_Zero()) ||
        !matchPattern(inner.getStep(), m_One()) || !matchPattern(inner.getInitArgs()[0], m_PosZeroFloat()))
      return false;
    k = getConstantIntValue(reduction.getUpperBound()).value_or(0);
    slab = getConstantIntValue(reduction.getStep()).value_or(0);
    auto limit = inner.getUpperBound().getDefiningOp<arith::MinSIOp>();
    if (!limit || k < 32 || k > INT32_MAX || slab < 4 || k % slab)
      return false;
    Value diff = limit.getLhs(), width = limit.getRhs();
    if (getConstantIntValue(diff) == slab) std::swap(diff, width);
    auto tail = diff.getDefiningOp<arith::SubIOp>();
    if (getConstantIntValue(width) != slab || !tail ||
        tail.getLhs() != reduction.getUpperBound() || tail.getRhs() != reduction.getInductionVar())
      return false;
    int64_t side = -1;
    auto outputs = root.getOps<memref::StoreOp>();
    if (!outputs.empty()) {
      if (!llvm::hasSingleElement(outputs)) return false;
      auto publish = *outputs.begin();
      if (publish.getIndices().size() != 1 || publish.getIndices().front() != i ||
          !layout(publish.getMemRef(), side) || alias == side ||
          facts.shapeOf(publish.getMemRef())->front().getAsInteger() != m)
        return false;
      sibling = true;
    }
    return !space.walk([&](Operation *op) {
      if (op == space || op == columns || op == store || op == reduction || op == inner ||
          isa<scf::YieldOp, end>(op))
        return WalkResult::advance();
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        int64_t group;
        if (!layout(load.getMemRef(), group) || group == alias || group == side)
          return WalkResult::interrupt();
      } else if (isa<memref::StoreOp>(op)) {
        if (!sibling || op != *outputs.begin()) return WalkResult::interrupt();
      } else if (isa<scf::ForOp>(op)) {
        if (!sibling || op->getBlock() != &root) return WalkResult::interrupt();
      } else if (op->getNumRegions() || !isMemoryEffectFree(op))
        return WalkResult::interrupt();
      return WalkResult::advance();
    }).wasInterrupted();
  }

  bool analyze(bool share) {
    fn = space->getParentOfType<func::FuncOp>();
    if (!fn || !fn->hasAttr("kir.domain_arg") ||
        fn->hasAttr("kir.strict_numerics") ||
        !intentdsl::kir::permitsContraction(fn) ||
        facts.arguments.size() != fn.getNumArguments() ||
        space->hasAttr("cpu.explicit_owner_group") ||
        space->hasAttr("cpu.resident_columns") ||
        space->hasAttr("cpu.column_partitions") || space->hasAttr("cpu.task_owner_span") ||
        space->hasAttr("cpu.score_cache") || space->hasAttr("cpu.worker_grain") ||
        space->hasAttr("cpu.owner_pitch"))
      return false;
    auto &root = space.getBody().front();
    auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
    auto grain = space->getAttrOfType<IntegerAttr>("cpu.grain");
    auto owners = space->getAttrOfType<IntegerAttr>("cpu.owners");
    if (!grain || grain.getInt() < 1 || !owners ||
        !axes || axes.size() != root.getNumArguments() ||
        axes.size() != space->getNumOperands() || axes.empty() || axes.size() > 2)
      return false;
    // Only a rectangular, fully parallel publication may change task
    // shape. Never merge a scatter, a subview write or a relaxed update.
    Block *scope = &root;
    auto single = [&](Block *body) -> scf::ForOp {
      auto loops = body->getOps<scf::ForOp>();
      return llvm::hasSingleElement(loops) ? *loops.begin() : scf::ForOp{};
    };
    if (axes.size() == 1) {
      columns = single(scope);
      if (!columns) {
        for (auto l : scope->getOps<scf::ForOp>())
          if (!l.getNumResults()) {
            if (columns) return false;
            columns = l;
          }
        if (!columns || !single(columns.getBody()) ||
            !single(columns.getBody())->hasAttrOfType<UnitAttr>("kir.partitioned_dot"))
          return false;
      }
      if (!columns || columns.getNumResults() || trip(columns) < 1)
        return false;
      scope = columns.getBody();
    }
    auto stores = scope->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(stores))
      return false;
    store = *stores.begin();
    dst = store.getMemRef();
    int64_t alias;
    if (!layout(dst, alias) || store.getIndices().size() != 2)
      return false;
    auto *shape = facts.shapeOf(dst);
    m = *(*shape)[0].getAsInteger();
    n = *(*shape)[1].getAsInteger();
    i = store.getIndices()[0];
    j = store.getIndices()[1];
    int64_t extent = 1;
    for (auto [d, coord] : llvm::enumerate(root.getArguments())) {
      auto view = space->getOperand(d);
      auto *dims = facts.shapeOf(view);
      if (!dims || axes[d] < 0 || size_t(axes[d]) >= dims->size() ||
          (coord != i && coord != j) ||
          (*dims)[axes[d]].getAsInteger() != (coord == i ? m : n))
        return false;
      extent *= coord == i ? m : n;
    }
    if (owners.getInt() != extent)
      return false;
    if (columns) {
      auto col = columns.getInductionVar();
      if ((col != i && col != j) || trip(columns) != (col == i ? m : n))
        return false;
    }
    auto outer = single(scope);
    if (i == j || !outer || outer.getNumResults() != 1)
      return false;
    reduction = outer;
    partitioned = outer->hasAttrOfType<UnitAttr>("kir.partitioned_dot");
    if (partitioned ? !partition(alias) : trip(outer) < 1)
      return false;
    auto zero = [](Value x) {
      return matchPattern(x, m_Zero()) || matchPattern(x, m_PosZeroFloat());
    };
    // An independent inner product can feed a second reduction, including
    // one seeded with zero. A flattened K traversal instead passes the
    // outer accumulator directly into the inner loop. Use the SSA edge,
    // not the numerical value of the outer initializer, to distinguish them.
    auto nested = single(outer.getBody());
    bool fresh = nested && nested.getNumResults() == 1 &&
                 zero(nested.getInitArgs().front());
    if (!partitioned && (fresh || !zero(outer.getInitArgs()[0]))) {
      ordered = outer;
      reduction = nested;
      if (trip(reduction) < 1 || reduction.getNumResults() != 1 ||
          !collect(ordered.getInitArgs()[0], {i, j}, before))
        return false;
    }
    if (!zero(reduction.getInitArgs()[0]))
      return false;
    inner = single(reduction.getBody());
    if (inner && !partitioned) {
      if (trip(inner) < 1 || inner.getNumResults() != 1 ||
          inner.getInitArgs()[0] != reduction.getRegionIterArgs()[0] ||
          reduction.getYieldedValues()[0] != inner.getResult(0))
        return false;
    }
    auto step = inner ? inner : reduction;
    if (!partitioned) {
      slab = trip(step);
      k = slab * (inner ? trip(reduction) : 1);
    }
    if (k > INT32_MAX || k < 32 || m < 16 || n < 16)
      return false;
    auto *sum = step.getYieldedValues()[0].getDefiningOp();
    if (!sum || sum->getNumOperands() != 2 ||
        sum->getOperand(0) != step.getRegionIterArgs()[0])
      return false;
    auto *mul = sum->getOperand(1).getDefiningOp();
    if (!mul || !mul->hasOneUse() || mul->getNumOperands() != 2 ||
        !step.getRegionIterArgs()[0].hasOneUse())
      return false;
    a = mul->getOperand(0);
    b = mul->getOperand(1);
    integer = isa<arith::AddIOp>(sum) && isa<arith::MulIOp>(mul);
    if (integer) {
      if (partitioned || ordered || !a.getType().isInteger(32) ||
          __int128(magnitude(a)) * magnitude(b) * k > exact)
        return false;
    } else {
      using FM = arith::FastMathFlags;
      if (!isa<arith::AddFOp>(sum) || !isa<arith::MulFOp>(mul) || !a.getType().isF32() ||
          (partitioned && (!kir::hasFastMath(sum, FM::reassoc) || !kir::hasFastMath(mul, FM::reassoc))) ||
          !kir::hasFastMath(sum, FM::contract) || !kir::hasFastMath(mul, FM::contract) ||
          sum->hasAttr("denormal-fp-math") || mul->hasAttr("denormal-fp-math"))
        return false;
    }
    groupedSum = integer || (kir::hasFastMath(sum, arith::FastMathFlags::reassoc) &&
                             kir::hasFastMath(mul, arith::FastMathFlags::reassoc));
    SmallVector<Value> members{step.getInductionVar()};
    if (inner)
      members.push_back(reduction.getInductionVar());
    if (ordered) {
      members.push_back(ordered.getInductionVar());
      if (!collect(ordered.getYieldedValues()[0], {i, j, ordered.getInductionVar(),
                   ordered.getRegionIterArgs()[0], reduction.getResult(0)}, update))
        return false;
    }
    auto separate = [&] {
      auto coords = members;
      coords.push_back(i);
      if (!collect(a, coords, left))
        return false;
      coords.back() = j;
      return collect(b, coords, right);
    };
    if (!separate()) {
      if (!integer)
        return false;
      left.clear();
      right.clear();
      std::swap(a, b);
      if (!separate())
        return false;
    }
    if (!collect(store.getValue(), {i, j, outer.getResult(0)}, after))
      return false;
    for (Value v : reads) {
      int64_t group;
      if (!layout(v, group) || group == alias)
        return false;
    }
    if (!partitioned && space.walk([&](Operation *op) {
          if (op == space || op == store || op == reduction || op == ordered ||
              op == inner || op == columns || isa<scf::YieldOp, memref::LoadOp, end>(op))
            return WalkResult::advance();
          return !op->getNumRegions() && isMemoryEffectFree(op)
                     ? WalkResult::advance() : WalkResult::interrupt();
        }).wasInterrupted())
      return false;
    // Keep each materialized group within the selected grain. Even when
    // the original space iterates over columns, the new row partition
    // must cover whole panels and expose enough groups to the workers.
    mr = std::gcd(std::gcd(m, int64_t(128)), grain.getInt());
    nr = partitioned && n <= 128 ? n : std::gcd(n, int64_t(128));
    kr = std::gcd(partitioned ? k : slab, int64_t(128));
    // A single complete K panel can stay resident across all ordered
    // updates if the entire right-side data and address slice is invariant.
    if (share && ordered && k == kr) {
      Value time = ordered.getInductionVar();
      invariantRight = b != time && llvm::none_of(right, [&](Operation *op) {
        return llvm::is_contained(op->getOperands(), time);
      });
    }
    auto budget = machine.privatePanelBytes;
    auto usage = [&] {
      return ((mr + nr) * kr + (1 + bool(ordered)) * mr * nr) * 4;
    };
    while (mr > 16 && (usage() > budget || m / mr < machine.workers))
      mr /= 2;
    // The slot for the widened left tile is dead after each local call.
    // Keep disjoint accumulators for two groups while the same right
    // panel is live. The local ABI and the K traversal do not change.
    if (share && m % (2 * mr) == 0 && grain.getInt() % (2 * mr) == 0 &&
        m / (2 * mr) >= machine.workers &&
        usage() + 4 * (1 + bool(ordered)) * mr * nr <= budget)
      reuse = 2;
    auto lanes = machine.vectorBits / 32;
    if (partitioned) {
      lanes = std::gcd(std::gcd(lanes, nr), std::gcd(slab, kr));
      if (lanes < 4 || lanes > 16 || !llvm::isPowerOf2_64(lanes) ||
          !packetize(lhsPack, left, a, lanes) || !packetize(rhsPack, right, b, lanes))
        return false;
      rhsPack.transpose = true;
    } else if (machine.uniformPanelMath && lanes >= 4 && lanes <= 16 &&
        llvm::isPowerOf2_64(lanes) && kr % lanes == 0 && nr % lanes == 0) {
      if (lhsPack.match(a, step.getInductionVar(), left, lanes))
        lhsPack.lanes = lanes;
      if (rhsPack.match(b, j, right, lanes))
        rhsPack.lanes = lanes;
      else if (rhsPack.match(b, step.getInductionVar(), right, lanes)) {
        rhsPack.lanes = lanes;
        rhsPack.transpose = true;
      }
    }
    return mr >= 16 && nr >= 16 && kr >= 16 && usage() <= budget &&
           (!ordered || ordered.getResult(0).getType().isF16() ||
                        ordered.getResult(0).getType().isF32());
  }
};

struct Emit {
  Product &p;
  OpBuilder b;
  Location loc;
  Value zero, one, lhs, rhs;
  Emit(Product &p) : p(p), b(p.space), loc(p.space.getLoc()) {}
  Value idx(int64_t i) { return b.create<arith::ConstantIndexOp>(loc, i); }
  Value add(Value x, Value y) { return b.create<arith::AddIOp>(loc, x, y); }
  Value mul(Value i, int64_t n) { return b.create<arith::MulIOp>(loc, i, idx(n)); }
  Value alloc(int64_t n, Type t = {}) {
    return b.create<memref::AllocaOp>(loc, MemRefType::get({n}, t ? t : b.getF32Type()));
  }
  Value load(Value buf, Value pos) {
    return b.create<memref::LoadOp>(loc, buf, ValueRange{pos});
  }
  void put(Value buf, Value pos, Value value) {
    b.create<memref::StoreOp>(loc, value, buf, ValueRange{pos});
  }
  template <class F> void loop(int64_t n, int64_t step, F fn, bool packets = false) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(n), step == 1 ? one : idx(step));
    if (packets)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    fn(l.getInductionVar());
  }
  Value emit(Value value, ArrayRef<Operation *> order, IRMapping &map) {
    for (auto *op : order)
      b.clone(*op, map);
    return map.lookupOrDefault(value);
  }
  Value packet(const PackPlan &plan, bool left, Value coord, Value member, Value group) {
    IRMapping map;
    map.map(left ? p.i : p.j, coord);
    if (p.inner) {
      auto slab = idx(p.slab);
      Value groupIndex = b.create<arith::DivUIOp>(loc, member, slab);
      if (p.partitioned) groupIndex = mul(groupIndex, p.slab);
      map.map(p.reduction.getInductionVar(), groupIndex);
      map.map(p.inner.getInductionVar(), b.create<arith::RemUIOp>(loc, member, slab));
    } else
      map.map(p.reduction.getInductionVar(), member);
    if (p.ordered)
      map.map(p.ordered.getInductionVar(), group);
    auto vector = [&](Type type) { return VectorType::get({plan.lanes}, type); };
    for (auto *op : left ? p.left : p.right) {
      Value dest = op->getResult(0);
      if (!plan.packets.contains(dest)) {
        b.clone(*op, map);
        continue;
      }
      Type type = vector(dest.getType());
      if (auto it = plan.shifts.find(dest); it != plan.shifts.end()) {
        auto [groupSize, bits] = it->second;
        SmallVector<int32_t> offsets;
        for (int64_t i = 0; i < plan.lanes; ++i)
          offsets.push_back((i % groupSize) * bits);
        auto data = DenseIntElementsAttr::get(cast<VectorType>(type), ArrayRef<int32_t>(offsets));
        map.map(dest, b.create<arith::ConstantOp>(loc, data).getResult());
        continue;
      }
      if (auto read = dyn_cast<memref::LoadOp>(op)) {
        auto indices = llvm::map_to_vector(read.getIndices(), [&](Value v) {
          return map.lookupOrDefault(v);
        });
        auto groupSize = std::max<int64_t>(1, plan.replication.lookup(read.getIndices().back()));
        auto wordType = VectorType::get({plan.lanes / groupSize}, dest.getType());
        Value load = b.create<vector::TransferReadOp>(
            loc, wordType, read.getMemRef(), indices, ArrayRef<bool>{true});
        if (groupSize != 1) {
          SmallVector<int64_t> duplicate;
          for (int64_t i = 0; i < plan.lanes; ++i)
            duplicate.push_back(i / groupSize);
          load = b.create<vector::ShuffleOp>(loc, load, load, duplicate);
        }
        map.map(dest, load);
        continue;
      }
      SmallVector<Value> args;
      for (auto x : op->getOperands()) {
        Value value = map.lookupOrDefault(x);
        if (!plan.packets.contains(x))
          value = b.create<vector::BroadcastOp>(loc, vector(x.getType()), value);
        args.push_back(value);
      }
      Value y;
      if (opIs(op, "cast")) {
        if (dest.getType().isF16() || dest.getType().isBF16())
          y = b.create<arith::TruncFOp>(loc, type, args[0]);
        else if (op->getOperand(0).getType().isF16() || op->getOperand(0).getType().isBF16())
          y = b.create<arith::ExtFOp>(loc, type, args[0]);
        else
          y = b.create<arith::SIToFPOp>(loc, type, args[0]);
      } else if (opIs(op, "shr"))
        y = b.create<arith::ShRSIOp>(loc, args[0], args[1]);
      else if (opIs(op, "shl"))
        y = b.create<arith::ShLIOp>(loc, args[0], args[1]);
      else if (opIs(op, "bit_and"))
        y = b.create<arith::AndIOp>(loc, args[0], args[1]);
      else if (opIs(op, "sub"))
        y = b.create<arith::SubIOp>(loc, args[0], args[1]);
      else if (opIs(op, "mul"))
        y = b.create<arith::MulFOp>(loc, args[0], args[1]);
      else {
        OperationState s(loc, op->getName());
        s.addOperands(args);
        s.addTypes(type);
        s.addAttributes(op->getAttrs());
        y = b.create(s)->getResult(0);
      }
      map.map(dest, y);
    }
    Value input = map.lookup(left ? p.a : p.b);
    if (p.integer)
      input = b.create<arith::SIToFPOp>(loc, vector(b.getF32Type()), input);
    return input;
  }
  void pack(bool left, Value tile, Value base, Value group) {
    int64_t rows = left ? p.mr : p.kr;
    int64_t cols = left ? p.kr : p.nr;
    auto &plan = left ? p.lhsPack : p.rhsPack;
    if (plan.lanes) {
      loop(rows, plan.transpose ? plan.lanes : 1, [&](Value i) {
        loop(cols, plan.lanes, [&](Value j) {
          auto store = [&](int64_t r, Value v) {
            auto at = add(mul(r ? add(i, idx(r)) : i, cols), j);
            b.create<vector::TransferWriteOp>(loc, v, left ? lhs : rhs,
                                               ValueRange{at}, ArrayRef<bool>{true});
          };
          if (plan.transpose) {
            auto member = add(i, base);
            auto first = add(j, tile);
            transposePackets(b, loc, plan.lanes, [&](int64_t r) {
              return packet(plan, false, add(first, idx(r)), member, group);
            }, store);
          } else
            store(0, packet(plan, left, add(tile, left ? i : j), add(base, left ? j : i), group));
        });
      });
      return;
    }
    loop(rows, 1, [&](Value i) {
      Value origin = mul(i, cols);
      Value first = add(left ? tile : base, i);
      loop(cols, 1, [&](Value j) {
        IRMapping map;
        auto second = add(left ? base : tile, j);
        Value member = left ? second : first;
        map.map(left ? p.i : p.j, left ? first : second);
        if (p.inner) {
          auto slab = idx(p.slab);
          map.map(p.reduction.getInductionVar(), b.create<arith::DivUIOp>(loc, member, slab));
          map.map(p.inner.getInductionVar(), b.create<arith::RemUIOp>(loc, member, slab));
        } else
          map.map(p.reduction.getInductionVar(), member);
        if (p.ordered)
          map.map(p.ordered.getInductionVar(), group);
        Value value = emit(left ? p.a : p.b, left ? p.left : p.right, map);
        if (p.integer)
          value = b.create<arith::SIToFPOp>(loc, b.getF32Type(), value);
        put(left ? lhs : rhs, add(origin, j), value);
      }, true);
    });
  }
  template <class F> void points(Value row, Value col, F fn) {
    loop(p.mr, 1, [&](Value i) {
      auto first = mul(i, p.nr);
      auto r = add(row, i);
      loop(p.nr, 1, [&](Value j) {
        IRMapping map;
        map.map(p.i, r);
        map.map(p.j, add(col, j));
        fn(map, add(first, j));
      });
    });
  }
  void run() {
    auto space = b.create<OrderedOwnerSpace>(loc, ValueRange{p.dst}, ArrayRef<int64_t>{0});
    space->setAttr("cpu.owners", b.getI64IntegerAttr(p.m));
    int64_t batch = p.reuse * p.mr;
    space->setAttr("cpu.owner_batch", b.getI64IntegerAttr(batch));
    auto grain = p.space->getAttrOfType<IntegerAttr>("cpu.grain");
    space->setAttr("cpu.grain", grain);
    int64_t groups = p.m / batch;
    auto workers = std::max<int64_t>(1, p.machine.workers);
    int64_t span = std::max<int64_t>(1, groups / workers);
    space->setAttr("cpu.worker_grain", b.getI64IntegerAttr(
        batch * std::gcd(groups, std::min<int64_t>(grain.getInt() / batch, span))));
    space->setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    space->setAttr("cpu.projection_reuse", b.getI64IntegerAttr(p.reuse));
    if (p.invariantRight)
      space->setAttr("cpu.invariant_projection_rhs", b.getUnitAttr());
    space->setAttr("cpu.projected_product", b.getDenseI64ArrayAttr({p.mr, p.nr, p.kr}));
    space->setAttr("cpu.projection_extent", b.getDenseI64ArrayAttr({
        p.m, p.n, p.k, p.ordered ? trip(p.ordered) : 1}));
    space->setAttr("cpu.packing_lanes",
                   b.getDenseI64ArrayAttr({p.lhsPack.lanes, p.rhsPack.lanes}));
    if (p.integer)
      space->setAttr("cpu.exact_integer_bound", b.getI64IntegerAttr(
          magnitude(p.a) * magnitude(p.b) * p.k));
    auto &body = space.getBody().emplaceBlock();
    auto row = body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    zero = idx(0);
    one = idx(1);
    lhs = alloc(p.mr * p.kr);
    rhs = alloc(p.kr * p.nr);
    struct Panel {
      Value row, accum, carry;
    };
    SmallVector<Panel, 2> panels;
    for (int64_t i = 0; i < p.reuse; ++i) {
      Value first = i ? add(row, idx(i * p.mr)) : row;
      Value carry;
      if (p.ordered)
        carry = alloc(p.mr * p.nr, p.ordered.getResult(0).getType());
      panels.push_back({first, alloc(p.mr * p.nr), carry});
    }
    Value blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    loop(p.n, p.nr, [&](Value col) {
      if (p.invariantRight)
        pack(false, col, zero, zero);
      auto product = [&](Value group) {
        for (auto tile : panels)
          loop(p.mr * p.nr, 1, [&](Value pos) { put(tile.accum, pos, blank); }, true);
        loop(p.k, p.kr, [&](Value base) {
          if (!p.invariantRight)
            pack(false, col, base, group);
          for (auto tile : panels) {
            pack(true, tile.row, base, group);
            auto mm = b.create<PanelMatmul>(loc, lhs, rhs, tile.accum, p.mr, p.nr, p.kr,
                                            false, false, true);
            if (p.groupedSum)
              mm->setAttr("cpu.reassoc_dot", b.getUnitAttr());
          }
        });
      };
      if (p.ordered) {
        for (auto tile : panels)
          points(tile.row, col, [&](IRMapping &map, Value pos) {
            put(tile.carry, pos, emit(p.ordered.getInitArgs()[0], p.before, map));
          });
        loop(trip(p.ordered), 1, [&](Value group) {
          product(group);
          for (auto tile : panels)
            points(tile.row, col, [&](IRMapping &map, Value pos) {
              map.map(p.ordered.getInductionVar(), group);
              map.map(p.ordered.getRegionIterArgs()[0], load(tile.carry, pos));
              map.map(p.reduction.getResult(0), load(tile.accum, pos));
              put(tile.carry, pos, emit(p.ordered.getYieldedValues()[0], p.update, map));
            });
        });
      } else
        product({});
      for (auto tile : panels)
        points(tile.row, col, [&](IRMapping &map, Value pos) {
          Value x = load(p.ordered ? tile.carry : tile.accum, pos);
          if (p.integer)
            x = b.create<arith::FPToSIOp>(loc, b.getI32Type(), x);
          map.map((p.ordered ? p.ordered : p.reduction).getResult(0), x);
          auto value = emit(p.store.getValue(), p.after, map);
          b.create<memref::StoreOp>(loc, value, p.dst,
                                   ValueRange{map.lookup(p.i), map.lookup(p.j)});
        });
    });
    if (p.sibling) {
      loop(batch, 1, [&](Value r) {
        IRMapping map;
        map.map(p.i, add(row, r));
        for (auto &op : p.space.getBody().front().without_terminator())
          if (&op != p.columns.getOperation())
            b.clone(op, map);
      });
    }
    b.create<end>(loc);
    p.space.erase();
  }
};

// Two independent rectangular loops can present an entire contraction as
// row slices. The surrounding owner coordinates may index any number of
// batch axes and need not occupy a common prefix in the three views.
struct SliceProduct {
  Product &p;
  scf::ForOp rows, cols;
  struct Slice {
    Value view;
    SmallVector<Value> prefix;
  } left, right;
  int64_t lanes;

  bool analyze() {
    auto &space = p.space;
    auto &body = space.getBody().front();
    p.fn = space->getParentOfType<func::FuncOp>();
    auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
    auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
    if (!p.fn || !kir::permitsContraction(p.fn) || !axes ||
        axes.size() != body.getNumArguments() || axes.size() != space->getNumOperands() ||
        p.facts.arguments.size() != p.fn.getNumArguments() ||
        (batch && batch.getInt() != 1) || space->hasAttr("cpu.explicit_owner_group") ||
        space->hasAttr("cpu.resident_columns") || space->hasAttr("cpu.owner_pitch") ||
        space->hasAttr("cpu.column_partitions") || space->hasAttr("cpu.task_owner_span") ||
        !p.machine.uniformPanelMath)
      return false;
    auto single = [](Block &scope) {
      auto loops = scope.getOps<scf::ForOp>();
      return llvm::hasSingleElement(loops) ? *loops.begin() : scf::ForOp{};
    };
    rows = single(body);
    if (trip(rows) < 16 || rows.getNumResults())
      return false;
    cols = single(*rows.getBody());
    if (trip(cols) < 16 || cols.getNumResults())
      return false;
    p.m = trip(rows);
    p.n = trip(cols);
    p.i = rows.getInductionVar();
    p.j = cols.getInductionVar();
    auto stores = cols.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(stores))
      return false;
    p.store = *stores.begin();
    p.dst = p.store.getMemRef();
    auto *narrow = p.store.getValue().getDefiningOp();
    if (!narrow || (!isa<arith::TruncFOp>(narrow) && !opIs(narrow, "cast")))
      narrow = nullptr;
    if (narrow && (narrow->getNumOperands() != 1 || narrow->hasAttr("roundingmode") ||
                   narrow->hasAttr("denormal-fp-math")))
      return false;
    Value result = narrow ? narrow->getOperand(0) : p.store.getValue();
    using FM = arith::FastMathFlags;
    if (!result.getType().isF32())
      return false;
    SmallVector<Operation *> matched{rows, cols, p.store};
    SmallVector<Block *> scopes{&body, rows.getBody(), cols.getBody()};
    // A specialized wide member can arrive as an explicit reduction.
    // It must traverse the complete minor axis once, starting at +0.
    Value terms, member;
    int64_t steps = 0;
    if (auto sum = result.getDefiningOp<OrderedLaneSum>()) {
      if (!kir::hasFastMath(sum, FM::reassoc) || sum->hasAttr("denormal-fp-math"))
        return false;
      matched.push_back(sum);
      terms = sum.getValues();
    } else if (auto loop = result.getDefiningOp<scf::ForOp>()) {
      steps = trip(loop);
      if (steps < 1 || loop->getBlock() != cols.getBody() || loop.getNumResults() != 1 ||
          loop->hasAttr("kir.sequential_state") || !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()))
        return false;
      auto add = loop.getYieldedValues()[0].getDefiningOp<arith::AddFOp>();
      if (!add || add.getLhs() != loop.getRegionIterArgs()[0] ||
          !kir::hasFastMath(add, FM::reassoc) || !kir::hasFastMath(add, FM::contract) ||
          add->hasAttr("denormal-fp-math"))
        return false;
      matched.push_back(loop);
      matched.push_back(add);
      scopes.push_back(loop.getBody());
      member = loop.getInductionVar();
      terms = add.getRhs();
    } else
      return false;
    auto mul = terms.getDefiningOp<arith::MulFOp>();
    if (!mul || (member && !kir::hasFastMath(mul, FM::contract)) || !getElementTypeOrSelf(mul.getType()).isF32() ||
        mul->hasAttr("denormal-fp-math"))
      return false;
    // Widening two binary16 operands to FP32 makes their finite product
    // exact. A full precision product additionally needs its own FMA grant.
    matched.push_back(mul);
    if (narrow)
      matched.push_back(narrow);
    auto slice = [&](Value x, Slice &into) {
      if (auto ext = x.getDefiningOp<arith::ExtFOp>()) {
        matched.push_back(ext);
        x = ext.getIn();
      }
      if (member) {
        auto load = x.getDefiningOp<memref::LoadOp>();
        if (!load || load.getIndices().empty() || load.getIndices().back() != member)
          return false;
        matched.push_back(load);
        into = {load.getMemRef(), SmallVector<Value>(load.getIndices().drop_back())};
      } else {
        auto read = x.getDefiningOp<OrderedSliceRead>();
        if (!read || read.getAxis() != cast<MemRefType>(read.getView().getType()).getRank() - 1)
          return false;
        matched.push_back(read);
        into = {read.getView(), SmallVector<Value>(read.getIndices())};
      }
      return true;
    };
    if (!slice(mul.getLhs(), left) || !slice(mul.getRhs(), right))
      return false;
    for (Block *scope : scopes)
      for (Operation &op : scope->without_terminator())
        if (!isa<arith::ConstantOp>(op) && !llvm::is_contained(matched, &op))
          return false;

    DenseMap<Value, int64_t> extents{{p.i, p.m}, {p.j, p.n}};
    for (auto [d, v] : llvm::enumerate(body.getArguments())) {
      auto *dims = p.facts.shapeOf(space->getOperand(d));
      if (!dims || axes[d] < 0 || size_t(axes[d]) >= dims->size())
        return false;
      extents[v] = (*dims)[axes[d]].getAsInteger().value_or(0);
    }
    int64_t dstAlias;
    if (!p.layout(p.dst, dstAlias) || p.store.getIndices().size() != extents.size() ||
        p.fn.getArgAttr(cast<BlockArgument>(p.dst).getArgNumber(), "kir.indexing") ||
        p.store.getIndices().back() != p.j ||
        !(p.store.getValue().getType().isF32() || p.store.getValue().getType().isF16() ||
          p.store.getValue().getType().isBF16()))
      return false;
    auto *out = p.facts.shapeOf(p.dst);
    DenseSet<Value> seen;
    for (auto [d, v] : llvm::enumerate(p.store.getIndices()))
      if (!seen.insert(v).second || extents.lookup(v) != (*out)[d].getAsInteger())
        return false;
    auto width = [&](const Slice &read, Value axis, Value forbidden) -> int64_t {
      int64_t alias;
      auto view = read.view;
      auto type = cast<MemRefType>(view.getType());
      if (!p.layout(view, alias) || alias == dstAlias ||
          p.fn.getArgAttr(cast<BlockArgument>(view).getArgNumber(), "kir.indexing") ||
          read.prefix.size() + 1 != size_t(type.getRank()) ||
          !llvm::is_contained(read.prefix, axis) ||
          (!type.getElementType().isF16() &&
           !(type.getElementType().isF32() && kir::hasFastMath(mul, arith::FastMathFlags::contract))))
        return 0;
      auto *dims = p.facts.shapeOf(view);
      for (auto [d, v] : llvm::enumerate(read.prefix))
        if (v == forbidden || extents.lookup(v) != (*dims)[d].getAsInteger())
          return 0;
      return *dims->back().getAsInteger();
    };
    p.k = width(left, p.i, p.j);
    if (p.k < 32 || (member && steps != p.k) || p.k != width(right, p.j, p.i))
      return false;
    lanes = p.machine.vectorBits / 32;
    if (lanes < 4 || lanes > 16 || !llvm::isPowerOf2_64(lanes) ||
        p.n % lanes || p.k % lanes)
      return false;
    // Reuse the transposed right panel over all complete row tiles.
    // Keep the entire reduction dimension in each call (overwrite, no
    // extra rounding or partial products in the caller).
    auto budget = p.machine.privatePanelBytes;
    if (p.machine.ownerStackBytes)
      budget = std::min(budget, p.machine.ownerStackBytes);
    p.mr = std::gcd<int64_t>(p.m, 64);
    p.nr = p.n;
    auto fits = [&] {
      return (p.mr + p.nr) * p.k + p.mr * p.nr <= budget / 4;
    };
    while (p.nr > lanes && !fits() && p.nr % (2 * lanes) == 0)
      p.nr /= 2;
    return p.mr >= 16 && p.nr >= 16 && fits();
  }

  void emit(bool share) {
    Emit e(p);
    auto &b = e.b;
    auto loc = rows.getLoc();
    b.setInsertionPoint(rows);
    e.zero = e.idx(0);
    e.one = e.idx(1);
    auto lhs = e.alloc(p.mr * p.k), rhs = e.alloc(p.k * p.nr);
    auto accum = e.alloc(p.mr * p.nr);
    auto fp = VectorType::get({lanes}, b.getF32Type());
    auto packet = [&](const Slice &read, Value oldRow, Value row, Value member) {
      SmallVector<Value> indices(read.prefix);
      std::replace(indices.begin(), indices.end(), oldRow, row);
      indices.push_back(member);
      auto type = VectorType::get({lanes}, getElementTypeOrSelf(read.view.getType()));
      Value data = b.create<vector::TransferReadOp>(
          loc, type, read.view, indices, ArrayRef<bool>{true});
      if (type != fp)
        data = b.create<arith::ExtFOp>(loc, fp, data);
      return data;
    };
    auto put = [&](Value data, Value buffer, Value index) {
      b.create<vector::TransferWriteOp>(loc, data, buffer, ValueRange{index},
                                        ArrayRef<bool>{true});
    };
    auto packRight = [&](Value start) {
      e.loop(p.nr, lanes, [&](Value j) {
        Value first = e.add(start, j);
        e.loop(p.k, lanes, [&](Value k) {
          transposePackets(b, loc, lanes, [&](int64_t r) {
            return packet(right, p.j, e.add(first, e.idx(r)), k);
          }, [&](int64_t r, Value data) {
            put(data, rhs, e.add(e.mul(e.add(k, e.idx(r)), p.nr), j));
          });
        });
      });
    };
    e.loop(p.n, p.nr, [&](Value start) {
      if (share)
        packRight(start);
      e.loop(p.m, p.mr, [&](Value first) {
        if (!share)
          packRight(start);
        e.loop(p.mr, 1, [&](Value i) {
          Value row = e.add(first, i);
          e.loop(p.k, lanes, [&](Value k) {
            put(packet(left, p.i, row, k), lhs, e.add(e.mul(i, p.k), k));
          });
        });
        b.create<PanelMatmul>(loc, lhs, rhs, accum, p.mr, p.nr, p.k, false, false, false);
        e.loop(p.mr, 1, [&](Value i) {
          Value row = e.add(first, i);
          e.loop(p.nr, lanes, [&](Value j) {
            Value data = b.create<vector::TransferReadOp>(
                loc, fp, accum, ValueRange{e.add(e.mul(i, p.nr), j)}, ArrayRef<bool>{true});
            Type out = p.store.getValue().getType();
            if (!out.isF32())
              data = b.create<arith::TruncFOp>(loc, VectorType::get({lanes}, out), data);
            SmallVector<Value> indices(p.store.getIndices());
            std::replace(indices.begin(), indices.end(), p.i, row);
            std::replace(indices.begin(), indices.end(), p.j, e.add(start, j));
            b.create<vector::TransferWriteOp>(loc, data, p.dst, indices, ArrayRef<bool>{true});
          });
        });
      });
    });
    p.space->setAttr("cpu.slice_panel", b.getDenseI64ArrayAttr({p.mr, p.nr, p.k}));
    p.space->setAttr("cpu.projection_extent", b.getDenseI64ArrayAttr({p.m, p.n, p.k, 1}));
    p.space->setAttr("cpu.projection_reuse", b.getI64IntegerAttr(share ? p.m / p.mr : 1));
    rows.erase();
  }
};

struct ProjectProducts : PassWrapper<ProjectProducts, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProjectProducts)
  const compiler::TargetProfile *profile;
  explicit ProjectProducts(const compiler::TargetProfile &profile) : profile(&profile) {}
  void runOnOperation() override {
    auto *facts = profile->services.get<CallFacts>();
    auto *machine = profile->services.get<RowMachine>();
    if (!facts || !machine || machine->panelProduct.empty())
      return;
    if (auto err = profile->checkImplementation(machine->panelProduct)) {
      llvm::consumeError(std::move(err));
      return;
    }
    getOperation().walk([&](OrderedOwnerSpace space) {
      if (formProjectedPanels(space, *facts, *machine,
                              profile->features.count("reuse-symmetric-products")) ||
          !machine->vectorPrivateTransfers || machine->privatePanelBytes <= 0)
        return;
      Product p{space, *facts, *machine};
      SliceProduct slices{p};
      if (slices.analyze()) {
        slices.emit(profile->features.count("reuse_projection_rhs"));
        return;
      }
      if (p.analyze(profile->features.count("reuse_projection_rhs")))
        Emit(p).run();
    });
  }
};
} // namespace
void addProjectedProducts(OpPassManager &pm, const compiler::TargetProfile &profile) {
  pm.addPass(std::make_unique<ProjectProducts>(profile));
}
} // namespace intentdsl::cpu
