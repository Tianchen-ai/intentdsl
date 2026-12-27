#include "intentdsl/Analysis/ProjectedIndices.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/structured/shared/analysis/OwnerUniformity.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;

namespace {
// Reuse a strip only after its last read. Model the yield as a parallel
// assignment: a source used on a second backedge stays live until the end.
struct StripUpdates {
  DenseMap<Value, Value> destination;
  DenseSet<Operation *> prime;

  static bool consumedBefore(Value v, Operation *write) {
    return llvm::all_of(v.getUsers(), [&](Operation *user) {
      return user->getBlock() == write->getBlock() && user->isBeforeInBlock(write);
    });
  }

  // If f(carry) is used early and the same pure expression f(next) is
  // computed later, the latter is already the next iteration's f(carry).
  // Prime once from the seed, then overwrite its slot on each step. No
  // memory reference, changing scalar, or arithmetic reassociation crosses
  // the backedge. Chain through e.g. a comparison followed by a select.
  void reuseExpressions(scf::ForOp loop, DenseMap<Value, Value> next,
                        const llvm::SmallSetVector<Value, 16> &vectors) {
    DenseSet<Value> updates;
    for (auto &entry : next)
      updates.insert(entry.second);
    Block *body = loop.getBody();
    for (auto &op : body->without_terminator()) {
      if (!isa<arith::CmpFOp, arith::SelectOp, arith::AddFOp, arith::SubFOp,
               arith::MulFOp, arith::NegFOp, math::AbsFOp>(op))
        continue;
      Value old = op.getResult(0);
      if (!vectors.contains(old) || updates.contains(old))
        continue;
      SmallVector<Value> operands;
      for (Value v : op.getOperands()) {
        if (Value replacement = next.lookup(v))
          operands.push_back(replacement);
        else if (v.getParentBlock() != body && !vectors.contains(v))
          operands.push_back(v);
        else
          break;
      }
      if (operands.size() != op.getNumOperands() ||
          llvm::equal(op.getOperands(), operands))
        continue;
      for (auto *later = op.getNextNode(); later; later = later->getNextNode()) {
        if (op.getName() != later->getName() ||
            op.getAttrDictionary() != later->getAttrDictionary() ||
            old.getType() != later->getResult(0).getType() ||
            !llvm::equal(later->getOperands(), operands))
          continue;
        Value fresh = later->getResult(0);
        if (updates.contains(fresh) || !vectors.contains(fresh) ||
            !consumedBefore(old, later))
          continue;
        updates.insert(fresh);
        next[old] = fresh;
        destination[fresh] = old;
        prime.insert(&op);
        break;
      }
    }
  }
};

void selectStrip(OpBuilder &b, Location loc, Value output, Value width,
                 ValueRange inputs) {
  // Select one whole strip without computing an arithmetic blend. A
  // discarded NaN must not contaminate the selected arm.
  auto choose = [&](Value value) {
    return [&, value](OpBuilder &branch, Location l) {
      if (isa<MemRefType>(value.getType())) {
        branch.create<TransferOp>(l, output, value, width, false);
        branch.create<FenceOp>(l, FenceScope::Transfer);
      } else {
        branch.create<LocalFillOp>(l, output, width, value);
        branch.create<FenceOp>(l, FenceScope::Compute);
      }
      branch.create<scf::YieldOp>(l);
    };
  };
  b.create<FenceOp>(loc, FenceScope::Compute);
  b.create<scf::IfOp>(loc, inputs[0], choose(inputs[1]), choose(inputs[2]));
}
} // namespace

// A state transition with independent contiguous features can keep several
// neighboring owners in one local strip. Time remains ordered. Every transfer
// uses the original offset and pitch, including the last partial strip.
LogicalResult materializeLaneRecurrence(func::FuncOp fn,
    const intentdsl::compiler::TargetProfile &profile, RewriterBase &b) {
  auto &space = fn.front().front();
  auto &owner = space.getRegion(0).front();
  auto *caps = profile.services.get<LocalSupply>();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto loops = owner.getOps<scf::ForOp>();
  if (!caps || caps->alignment < 4 || !axes || axes.empty() ||
      !llvm::hasSingleElement(loops) || axes.size() != owner.getNumArguments() ||
      axes.size() != space.getNumOperands())
    return success();
  auto loop = *loops.begin();
  if (!loop.getNumResults() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return success();
  int64_t steps = getConstantIntValue(loop.getUpperBound()).value_or(0);
  if (!loop.getLowerBound().getDefiningOp<arith::ConstantOp>() ||
      !loop.getUpperBound().getDefiningOp<arith::ConstantOp>() ||
      !loop.getStep().getDefiningOp<arith::ConstantOp>() || steps < 1)
    return success();

  auto facts = [&](Value v, StringRef name) -> DenseI64ArrayAttr {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front()) return {};
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), name);
  };
  SmallVector<int64_t> extents;
  int64_t owners = 1;
  for (auto [ref, axis] : llvm::zip(space.getOperands(), axes.asArrayRef())) {
    auto shape = facts(ref, "block.shape");
    if (!shape || axis < 0 || axis >= (int64_t)shape.size() || shape[axis] < 1 ||
        llvm::MulOverflow(owners, shape[axis], owners))
      return success();
    extents.push_back(shape[axis]);
  }
  int64_t width = extents.back();
  if (width < 32 || !caps->consumers) return success();
  Value lane = owner.getArguments().back();
  // The same SSA analysis used by CPU state packets follows each
  // backedge, including unpublished fields with initially uniform seeds.
  shared::OwnerUniformity dependence(space, ValueRange{lane}, nullptr);
  if (failed(dependence.run())) return success();
  // A lane-dependent FP32 state owns a strip even when it starts at a constant.
  // Scalar backedges may stay in registers only if they are uniform for the
  // whole strip. Prove their updates after classifying the loop body.
  struct State {
    Value carry, incoming, next;
    memref::StoreOp publish;
  };
  SmallVector<State> states;
  DenseSet<Operation *> outer;
  SmallVector<unsigned> scalarSlots;
  DenseSet<Value> uniform;
  compiler::ProjectedIndices projections;
  for (auto [i, arg] : llvm::enumerate(owner.getArguments().drop_back())) {
    uniform.insert(arg);
    projections.bind(arg, extents[i]);
  }
  uniform.insert(loop.getInductionVar());
  projections.bind(loop.getInductionVar(), steps);
  for (auto arg : fn.getArguments())
    if (arg.getType().isIntOrIndexOrFloat())
      uniform.insert(arg);
  auto uniformExpression = [&](Operation &op) {
    return isa<arith::ConstantOp, arith::NegFOp, arith::AddIOp, arith::SubIOp,
               arith::MulIOp, arith::CmpIOp, arith::AndIOp, arith::OrIOp,
               arith::XOrIOp, arith::SelectOp, arith::CmpFOp, arith::IndexCastOp,
               math::ExpOp, math::Exp2Op, math::SqrtOp, math::LogOp, math::AbsFOp,
               arith::DivFOp, arith::MinimumFOp, arith::AddFOp, arith::MulFOp,
               arith::SubFOp>(op) &&
           llvm::all_of(op.getOperands(), [&](Value v) { return uniform.contains(v); });
  };
  SmallVector<Operation *> invariants;
  for (auto &op : owner.without_terminator()) {
    if (op.getNumResults() == 1 && uniformExpression(op)) {
      invariants.push_back(&op);
      uniform.insert(op.getResult(0));
      projections.observe(op);
    }
  }
  for (auto [i, init] : llvm::enumerate(loop.getInitArgs())) {
    Value result = loop.getResult(i), carry = loop.getRegionIterArgs()[i];
    auto seed = init.getDefiningOp<memref::LoadOp>();
    if (!dependence.varies(carry) && result.use_empty()) {
      Type type = init.getType();
      if (!init.getDefiningOp<arith::ConstantOp>() ||
          !(type.isF32() || type.isInteger(32) || type.isInteger(64) || type.isInteger(1)))
        return success();
      scalarSlots.push_back(i);
      uniform.insert(carry);
      continue;
    }
    if (!init.getType().isF32())
      return success();
    memref::StoreOp publish;
    if (!result.use_empty()) {
      if (!result.hasOneUse()) return success();
      publish = dyn_cast<memref::StoreOp>(*result.getUsers().begin());
      if (!publish || publish.getValue() != result || publish->getBlock() != &owner)
        return success();
      outer.insert(publish);
    }
    if (seed) {
      if (seed->getBlock() != &owner || !seed->hasOneUse())
        return success();
      outer.insert(seed);
    } else if (!init.getDefiningOp<arith::ConstantOp>() && !uniform.contains(init)) {
      return success();
    }
    states.push_back({carry, init, loop.getYieldedValues()[i], publish});
  }
  if (states.empty())
    return success();
  for (Operation &op : owner.without_terminator()) {
    if (&op != loop.getOperation() && !outer.contains(&op) &&
        !(op.getNumResults() == 1 && uniform.contains(op.getResult(0))))
      return success();
  }

  // Strip transfers must be contiguous projections. Scalar reads may use
  // bounded, noncontiguous coordinates but never issue a widened transfer.
  DenseSet<int64_t> readAliases, writeAliases;
  auto valid = [&](Value ref, ValueRange coords, bool varying, bool store) {
    auto shape = facts(ref, "block.shape");
    auto strides = facts(ref, "block.strides");
    if (!shape || !strides || shape.size() != coords.size() ||
        shape.size() != strides.size())
      return false;
    auto element = getElementTypeOrSelf(ref);
    bool metadata = !varying && (element.isInteger(32) || element.isInteger(64));
    bool narrowInput = varying && !store && (element.isF16() || element.isBF16());
    if (!element.isF32() && !metadata && !narrowInput)
      return false;
    auto group = fn.getArgAttrOfType<IntegerAttr>(
        cast<BlockArgument>(ref).getArgNumber(), "block.alias_group");
    if (!group) return false;
    DenseSet<Value> used;
    for (auto [i, coord] : llvm::enumerate(coords)) {
      if (!varying) {
        if (!uniform.contains(coord) || !projections.contains(coord, shape[i]))
          return false;
        continue;
      }
      if (!used.insert(coord).second) return false;
      auto idx = dyn_cast<BlockArgument>(coord);
      if (coord == loop.getInductionVar()) {
        if (shape[i] < steps) return false;
      } else if (!idx || idx.getOwner() != &owner ||
                 shape[i] < extents[idx.getArgNumber()]) {
        return false;
      }
    }
    if (varying != used.contains(lane) ||
        (varying && (coords.back() != lane || strides.asArrayRef().back() != 1)))
      return false;
    if (store) {
      if (!writeAliases.insert(group.getInt()).second ||
          !hasDisjointOwnerOffsets(shape.asArrayRef(), strides.asArrayRef()) ||
          !llvm::all_of(owner.getArguments(), [&](Value id) { return used.contains(id); }))
        return false;
    } else {
      readAliases.insert(group.getInt());
    }
    return true;
  };
  llvm::SmallSetVector<Value, 16> vectors;
  DenseSet<Value> carriedStrips;
  for (auto &state : states) {
    if (auto seed = state.incoming.getDefiningOp<memref::LoadOp>())
      if (!valid(seed.getMemRef(), seed.getIndices(), true, false))
        return success();
    auto write = state.publish;
    if (write && !valid(write.getMemRef(), write.getIndices(), true, true))
      return success();
    vectors.insert(state.carry);
    carriedStrips.insert(state.carry);
  }
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto write = dyn_cast<memref::StoreOp>(op)) {
      if (!valid(write.getMemRef(), write.getIndices(), true, true) ||
          !llvm::is_contained(write.getIndices(), loop.getInductionVar()) ||
          !vectors.contains(write.getValue()))
        return success();
      continue;
    }
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      bool shared = !llvm::is_contained(load.getIndices(), lane);
      if (!valid(load.getMemRef(), load.getIndices(), !shared, false))
        return success();
      if (shared) uniform.insert(load.getResult());
      else vectors.insert(load.getResult());
      continue;
    }
    if (op.getNumResults() != 1)
      return success();
    if (uniformExpression(op)) {
      uniform.insert(op.getResult(0));
      projections.observe(op);
      continue;
    }
    if (!llvm::all_of(op.getOperands(), [&](Value v) {
          return uniform.contains(v) || vectors.contains(v);
        }))
      return success();
    if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
      if (!cmp.getLhs().getType().isF32() || !caps->streamComparison ||
          !caps->streamComparison(cmp.getPredicate()))
        return success();
    } else {
      if (!op.getResult(0).getType().isF32() ||
          !(isa<arith::SelectOp, arith::NegFOp, math::AbsFOp>(op) ||
            canStepVectorize(op, uniform)))
        return success();
    }
    vectors.insert(op.getResult(0));
  }
  for (unsigned i : scalarSlots)
    if (!uniform.contains(loop.getYieldedValues()[i]))
      return success();
  if (llvm::any_of(writeAliases, [&](int64_t group) { return readAliases.contains(group); }))
    return success();

  // scf.yield updates every carried value simultaneously. Capture any old
  // strip used directly by another backedge before overwriting its storage.
  llvm::SmallSetVector<Value, 4> preserve;
  for (auto &state : states) {
    if (!vectors.contains(state.next))
      return success();
    if (state.next != state.carry && carriedStrips.contains(state.next))
      preserve.insert(state.next);
  }
  StripUpdates reuse;
  DenseMap<Value, Value> nextStrip;
  for (auto &state : states) {
    nextStrip[state.carry] = state.next;
    Operation *write = state.next.getDefiningOp();
    if (write && write->getBlock() == loop.getBody() &&
        !isa<memref::LoadOp>(write) &&
        StripUpdates::consumedBefore(state.carry, write))
      reuse.destination.try_emplace(state.next, state.carry);
  }
  reuse.reuseExpressions(loop, std::move(nextStrip), vectors);
  // A single-use comparison selecting exactly FP32 one or positive zero
  // can be stored directly as a numeric flag. Keep genuine bit masks when
  // a use crosses the step boundary or two readers need the predicate.
  DenseSet<Value> flags;
  if (caps->numericComparison) {
    for (auto select : loop.getBody()->getOps<arith::SelectOp>()) {
      auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
      if (!cmp || !cmp->hasOneUse() || cmp->getNextNode() != select ||
          !vectors.contains(cmp.getResult()) ||
          !caps->numericComparison(cmp.getPredicate()) ||
          !matchPattern(select.getTrueValue(), m_OneFloat()) ||
          !matchPattern(select.getFalseValue(), m_PosZeroFloat()) ||
          reuse.prime.contains(cmp) != reuse.prime.contains(select))
        continue;
      flags.insert(cmp.getResult());
    }
    // A reused mask and its replacement must agree about representation.
    for (auto [later, prior] : reuse.destination)
      if (flags.contains(later) != flags.contains(prior)) {
        flags.erase(later);
        flags.erase(prior);
      }
  }
  // Size the shared workspace after accounting for eliminated masks.
  int64_t scratchStrips = 0;
  for (Value vec : vectors) {
    auto *op = vec.getDefiningOp();
    if (!op || flags.contains(vec)) continue;
    int64_t tiles = isa<arith::CmpFOp>(op) ? 1 : f32ScratchTilesFor(*op, *caps, profile);
    scratchStrips = std::max(scratchStrips, tiles);
  }
  // Stage the source precision directly. Widen only at the author's cast.
  // A predicate is a full-word mask while it is in local memory.
  auto storageType = [&](Value v) -> Type {
    return v.getType().isInteger(1) ? Type(b.getI32Type()) : v.getType();
  };
  int64_t bytesPerLane = 4 * (preserve.size() + scratchStrips);
  int64_t alignment = caps->alignment / 4;
  for (Value vec : vectors) {
    if (flags.contains(vec) || reuse.destination.contains(vec)) continue;
    int64_t bytes = storageType(vec).getIntOrFloatBitWidth() / 8;
    bytesPerLane += bytes;
    alignment = std::max(alignment, caps->alignment / bytes);
  }
  if (scratchStrips || !flags.empty())
    alignment = std::max<int64_t>(64, alignment);
  int64_t limit = std::min(caps->capacity, caps->budget);
  int64_t perTask = llvm::alignTo(llvm::divideCeil(owners, caps->consumers), alignment);
  int64_t lanes = std::min<int64_t>({int64_t(llvm::alignTo(width, alignment)), perTask,
      int64_t(llvm::alignDown(limit / bytesPerLane, alignment))});
  if (lanes <= 0) return success();
  int64_t chunks = llvm::divideCeil(width, lanes), padded;
  if (llvm::MulOverflow(chunks, lanes, padded) ||
      llvm::MulOverflow(owners / width, padded, padded))
    return success();
  auto loc = space.getLoc();
  LocalMemory plan(fn);
  b.setInsertionPoint(&space);
  auto schedule = b.create<OwnerScheduleOp>(loc, padded, lanes, caps->consumers, 0, 0);
  b.createBlock(&schedule.getBody());
  auto i64 = b.getI64Type();
  auto f32 = b.getF32Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  auto constant = [&](int64_t n) { return b.create<arith::ConstantIntOp>(loc, n, 64).getResult(); };
  Value full = constant(lanes), zero = constant(0);
  IRMapping map;
  int64_t allocated = 0;
  auto allocate = [&](Type type, int64_t count = 1) -> Value {
    int64_t elements = count * lanes;
    auto local = MemRefType::get({elements}, type, AffineMap{}, b.getStringAttr("private"));
    plan.privateBuffer("state_strip_" + std::to_string(allocated++), type, elements);
    return b.create<LocalAllocOp>(loc, local, elements);
  };
  for (Value vec : vectors) {
    if (flags.contains(vec)) continue;
    if (Value prior = reuse.destination.lookup(vec)) {
      map.map(vec, map.lookup(prior));
      continue;
    }
    Type type = storageType(vec);
    Value slot = allocate(type);
    if (width % lanes && (carriedStrips.contains(vec) || vec.getDefiningOp<memref::LoadOp>()))
      b.create<LocalFillOp>(loc, slot, full, b.create<arith::ConstantOp>(loc, b.getZeroAttr(type)));
    map.map(vec, slot);
  }
  DenseMap<Value, Value> saved;
  for (Value src : preserve)
    saved[src] = allocate(f32);
  Value scratch = scratchStrips ? allocate(f32, scratchStrips) : Value();
  if (width % lanes) b.create<FenceOp>(loc, FenceScope::Compute);
  auto toIndex = [&](Value n) { return b.create<arith::IndexCastOp>(loc, b.getIndexType(), n).getResult(); };
  auto lb = toIndex(range.getId()), ub = toIndex(range.getLimit()), stride = toIndex(range.getStride());
  b.create<scf::ForOp>(loc, lb, ub, stride, ValueRange{},
      [&](OpBuilder &task, Location l, Value iv, ValueRange) {
    auto number = [&](int64_t n) { return task.create<arith::ConstantIntOp>(l, n, 64).getResult(); };
    Value job = task.create<arith::IndexCastOp>(l, i64, iv);
    DenseMap<Value, Value> coord;
    for (int d = extents.size() - 1; d >= 0; --d) {
      Value radix = number(d == (int)extents.size()-1 ? chunks : extents[d]);
      Value axis = task.create<arith::RemUIOp>(l, job, radix);
      if (d == (int)extents.size()-1)
        axis = task.create<arith::MulIOp>(l, axis, full);
      coord[owner.getArgument(d)] = axis;
      Value index = owner.getArgument(d);
      if (index != lane && llvm::any_of(index.getUsers(), [](Operation *op) {
            return !isa<memref::StoreOp, memref::LoadOp>(op);
          }))
        map.map(index, task.create<arith::IndexCastOp>(l, b.getIndexType(), axis).getResult());
      job = task.create<arith::DivUIOp>(l, job, radix);
    }
    for (auto *op : invariants)
      task.clone(*op, map);
    Value live = full;
    if (width % lanes)
      live = task.create<arith::MinUIOp>(l, full,
          task.create<arith::SubIOp>(l, number(width), coord.lookup(lane)));
    auto address = [&](OpBuilder &at, Value ref, ValueRange indices) -> Value {
      SmallVector<Value> coordinates, pitches;
      auto ext = MemRefType::get({ShapedType::kDynamic}, getElementTypeOrSelf(ref),
                                 AffineMap{}, b.getStringAttr("external"));
      for (auto index : indices) {
        Value axis = coord.lookup(index);
        if (!axis)
          axis = at.create<arith::IndexCastOp>(l, i64, map.lookup(index));
        coordinates.push_back(axis);
      }
      for (int64_t s : facts(ref,"block.strides").asArrayRef())
        pitches.push_back(at.create<arith::ConstantIntOp>(l, s, 64));
      return at.create<LinearAddressOp>(l, ext, ref, coordinates, pitches);
    };
    for (auto &state : states) {
      Value dst = map.lookup(state.carry);
      if (auto seed = state.incoming.getDefiningOp<memref::LoadOp>()) {
        Value src = address(task, seed.getMemRef(), seed.getIndices());
        task.create<TransferOp>(l, dst, src, live, false);
      } else {
        task.create<LocalFillOp>(l, dst, full, map.lookupOrDefault(state.incoming));
      }
    }
    task.create<FenceOp>(l, FenceScope::Transfer);
    if (llvm::any_of(states, [](const State &s) {
          return !s.incoming.getDefiningOp<memref::LoadOp>();
        }))
      task.create<FenceOp>(l, FenceScope::Compute);
    auto emitStrip = [&](OpBuilder &at, Operation &op) {
      if (flags.contains(op.getResult(0))) return;
      SmallVector<Value> inputs;
      if (auto select = dyn_cast<arith::SelectOp>(op);
          select && flags.contains(select.getCondition())) {
        auto *cmp = select.getCondition().getDefiningOp();
        for (Value v : cmp->getOperands()) inputs.push_back(map.lookupOrDefault(v));
        emitLocalMap(at, *cmp, map.lookup(select.getResult()), full, true, inputs, {}, {}, live);
        return;
      }
      for (Value operand : op.getOperands()) inputs.push_back(map.lookupOrDefault(operand));
      Value output = map.lookup(op.getResult(0));
      if (auto select = dyn_cast<arith::SelectOp>(op);
          select && uniform.contains(select.getCondition())) {
        selectStrip(at, l, output, full, inputs);
      } else {
        bool needsScratch = isa<arith::SelectOp, arith::CmpFOp>(op) ||
                            f32ScratchTilesFor(op, *caps, profile) > 0;
        Value temp = needsScratch ? scratch : Value();
        emitLocalMap(at, op, output, full, true, inputs, {}, temp, live);
      }
    };
    for (auto &op : loop.getBody()->without_terminator())
      if (reuse.prime.contains(&op))
        emitStrip(task, op);
    SmallVector<Value> initial;
    for (unsigned i : scalarSlots)
      initial.push_back(map.lookup(loop.getInitArgs()[i]));
    task.create<scf::ForOp>(l, map.lookup(loop.getLowerBound()), map.lookup(loop.getUpperBound()),
                            map.lookup(loop.getStep()), initial,
        [&](OpBuilder &at, Location l, Value t, ValueRange carried) {
      coord[loop.getInductionVar()] = at.create<arith::IndexCastOp>(l, i64, t);
      map.map(loop.getInductionVar(), t);
      for (auto [i, scalar] : llvm::zip(scalarSlots, carried))
        map.map(loop.getRegionIterArgs()[i], scalar);
      for (Operation &op : loop.getBody()->without_terminator()) {
        if (auto load = dyn_cast<memref::LoadOp>(op)) {
          auto src = address(at, load.getMemRef(), load.getIndices());
          if (uniform.contains(load.getResult()))
            map.map(load.getResult(), at.create<LoadElementOp>(l, load.getType(), src, zero).getResult());
          else {
            at.create<TransferOp>(l, map.lookup(load.getResult()), src, live, false);
            at.create<FenceOp>(l, FenceScope::Transfer);
          }
        } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
          at.create<FenceOp>(l, FenceScope::Compute);
          at.create<TransferOp>(l, address(at, store.getMemRef(), store.getIndices()),
                                map.lookup(store.getValue()), live, false);
          at.create<FenceOp>(l, FenceScope::Transfer);
        } else if (uniform.contains(op.getResult(0))) {
          at.clone(op, map);
        } else {
          if (!reuse.prime.contains(&op))
            emitStrip(at, op);
        }
      }
      at.create<FenceOp>(l, FenceScope::Compute);
      for (Value src : preserve)
        at.create<TransferOp>(l, saved.lookup(src), map.lookup(src), full, false);
      if (!preserve.empty())
        at.create<FenceOp>(l, FenceScope::Transfer);
      for (auto &state : states) {
        if (map.lookup(state.carry) == map.lookup(state.next)) continue;
        Value src = saved.lookup(state.next);
        at.create<TransferOp>(l, map.lookup(state.carry), src ? src : map.lookup(state.next),
                              full, false);
      }
      at.create<FenceOp>(l, FenceScope::Transfer);
      SmallVector<Value> next;
      for (unsigned i : scalarSlots)
        next.push_back(map.lookupOrDefault(loop.getYieldedValues()[i]));
      at.create<scf::YieldOp>(l, next);
    });
    for (auto &state : states) {
      auto write = state.publish;
      if (!write) continue;
      task.create<TransferOp>(l, address(task, write.getMemRef(), write.getIndices()),
                              map.lookup(state.carry), live, false);
    }
    task.create<FenceOp>(l, FenceScope::Transfer);
    task.create<scf::YieldOp>(l);
  });
  b.eraseOp(&space);
  return plan.bind(fn, true);
}

} // namespace intentdsl::dsa
