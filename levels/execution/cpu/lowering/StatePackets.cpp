#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/structured/shared/analysis/OwnerUniformity.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cpu {
using namespace mlir;

// Form SIMD packets before cloning scalar owners. A packet is one vector
// per live field, not a tuple of scalar carries for the backend to repack.
// There is no horizontal operation and the temporal dependency is untouched.
bool projectStatePackets(func::FuncOp fn, Operation &space, const RowMachine &machine,
                         const CallFacts &facts, unsigned axis, int64_t lanes,
                         int64_t extent, int64_t grain) {
  if (!machine.maskedContiguousLoads || !machine.ownerRegisters ||
      lanes != machine.ownerVectorLanes || lanes != machine.vectorBits / 32 ||
      !llvm::isPowerOf2_64(lanes))
    return false;
  Block &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops)) return false;
  auto loop = *loops.begin();
  auto steps = getConstantIntValue(loop.getUpperBound());
  if (!loop->hasAttr("kir.sequential_state") || !steps || *steps < 1 ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 || !loop.getNumResults() ||
      loop.getBody()->getOps<memref::StoreOp>().empty())
    return false;
  auto proof = sharedInterval(&space, facts, machine, axis);
  if (!proof || !proof->disjointPublications || proof->quotient ||
      !proof->supports(lanes, grain))
    return false;

  Value lane = body.getArgument(axis);
  // Track dependence through loop-carried values, including an initially
  // uniform seed that becomes feature-dependent on the first update.
  shared::OwnerUniformity dependence(space, ValueRange{lane}, nullptr);
  if (failed(dependence.run())) return false;
  SmallVector<unsigned> scalars, fields;
  for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    if (dependence.varies(arg)) {
      if (!arg.getType().isF32()) return false;
      fields.push_back(i);
    } else {
      if (!arg.getType().isIntOrIndexOrFloat() ||
          dependence.varies(loop.getYieldedValues()[i]) ||
          dependence.varies(loop.getInitArgs()[i]))
        return false;
      scalars.push_back(i);
    }
  }
  if (fields.empty()) return false;
  auto pitch = space.getAttrOfType<IntegerAttr>("cpu.owner_pitch");
  bool clip = pitch && (lanes > grain / 2 || pitch.getInt() % grain);
  auto contiguous = [&](Value view, ValueRange indices) {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() || indices.empty() ||
        !getElementTypeOrSelf(view).isF32() || indices.back() != lane ||
        llvm::count(indices, lane) != 1 ||
        dimOfCpuView(fn, view, "cpu.strides", indices.size() - 1) != 1 ||
        dimOfCpuView(fn, view, "cpu.shape", indices.size() - 1) != extent)
      return false;
    return llvm::all_of(indices.drop_back(), [&](Value i) {
      auto arg = dyn_cast<BlockArgument>(i);
      return i == loop.getInductionVar() || (arg && arg.getOwner() == &body);
    });
  };
  SmallVector<Operation *> originals;
  for (Operation &op : body.without_terminator()) {
    if (isa<arith::ConstantOp>(op)) continue;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (!load->isBeforeInBlock(loop) ||
          !contiguous(load.getMemRef(), load.getIndices()))
        return false;
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (!loop->isBeforeInBlock(store) ||
          !contiguous(store.getMemRef(), store.getIndices()))
        return false;
    } else if (&op != loop) {
      return false;
    }
    originals.push_back(&op);
  }
  int64_t streams = 0;
  SmallVector<Operation *> common, varying;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (op.getNumResults() == 1 && !dependence.varies(op.getResult(0)) &&
        (isa<memref::LoadOp, math::ExpOp, math::Exp2Op, math::AbsFOp>(op) ||
         isa_and_nonnull<arith::ArithDialect>(op.getDialect()))) {
      if (!op.getResult(0).getType().isIntOrIndexOrFloat() ||
          !llvm::all_of(op.getOperands(), [&](Value src) {
            return !dependence.varies(src);
          }))
        return false;
      common.push_back(&op);
      continue;
    }
    varying.push_back(&op);
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (!contiguous(load.getMemRef(), load.getIndices()))
        return false;
      ++streams;
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (!contiguous(store.getMemRef(), store.getIndices()) ||
          !llvm::is_contained(store.getIndices(), loop.getInductionVar()))
        return false;
      ++streams;
    } else if (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp,
                    arith::CmpFOp, arith::SelectOp>(op) ||
               !llvm::all_of(op.getOperandTypes(), [](Type t) {
                 return t.isF32() || t.isInteger(1);
               })) {
      return false;
    }
  }

  // Each state consumes one register across the backedge. In cache, leave
  // space for the incoming packet too. For a streaming tile, use the full
  // carry budget and let short-lived intermediates use the private cache.
  int64_t physical = pitch ? pitch.getInt() : extent;
  double working = double(*steps) * streams * grain * sizeof(float);
  bool inCache = machine.l1CacheBytes && working <= machine.l1CacheBytes;
  int64_t live = fields.size() + int64_t(inCache);
  if (live > machine.ownerRegisters) return false;
  int64_t packets = 1;
  while (2 * packets * live <= machine.ownerRegisters &&
         grain % (2 * packets * lanes) == 0 &&
         (clip || physical % (2 * packets * lanes) == 0))
    packets *= 2;

  OpBuilder b(body.getTerminator());
  if (clip && physical % (packets * lanes)) {
    // Retain contiguous access across most of a ragged row. Round the
    // execution pitch, not the tensor pitch, up to one register group.
    auto total = space.getAttrOfType<IntegerAttr>("cpu.owners");
    if (!total || total.getInt() % physical ||
        physical > INT64_MAX - (packets * lanes - 1)) return false;
    int64_t next = llvm::alignTo(physical, packets * lanes), count;
    if (llvm::MulOverflow(total.getInt() / physical, next, count)) return false;
    space.setAttr("cpu.owners", b.getI64IntegerAttr(count));
    space.setAttr("cpu.owner_pitch", b.getI64IntegerAttr(next));
  }
  Location loc = loop.getLoc();
  auto vec = VectorType::get({lanes}, b.getF32Type());
  SmallVector<Value> bases;
  Value last;
  if (pitch) last = b.create<arith::ConstantIndexOp>(loc, clip ? extent : extent - lanes);
  for (int64_t i = 0; i < packets; ++i) {
    Value base = lane;
    if (i)
      base = b.create<arith::AddIOp>(loc, lane,
          b.create<arith::ConstantIndexOp>(loc, i * lanes));
    // Only the final native packet can overlap its predecessor. Moving
    // the complete register group would cross the preceding task boundary.
    // Fully masked packets point one past the row, never farther.
    if (clip || (pitch && i == packets - 1))
      base = b.create<arith::MinSIOp>(loc, base, last);
    bases.push_back(base);
  }
  SmallVector<IRMapping> maps(packets);
  auto packet = [&](OpBuilder &at, IRMapping &map, Value src) -> Value {
    Value value = map.lookupOrDefault(src);
    if (isa<VectorType>(value.getType())) return value;
    auto type = VectorType::get({lanes}, src.getType());
    return at.create<vector::BroadcastOp>(loc, type, value);
  };
  auto project = [&](OpBuilder &at, Operation &op, IRMapping &map) {
    auto coords = [&](ValueRange indices) {
      SmallVector<Value> result;
      for (Value idx : indices) result.push_back(map.lookupOrDefault(idx));
      return result;
    };
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto read = at.create<vector::TransferReadOp>(
          loc, vec, ld.getMemRef(), coords(ld.getIndices()), ArrayRef<bool>{!clip});
      map.map(ld.getResult(), read);
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      at.create<vector::TransferWriteOp>(
          loc, packet(at, map, st.getValue()), st.getMemRef(),
          coords(st.getIndices()), ArrayRef<bool>{!clip});
    } else {
      OperationState state(op.getLoc(), op.getName());
      for (Value v : op.getOperands()) state.addOperands(packet(at, map, v));
      state.addTypes(VectorType::get({lanes}, op.getResult(0).getType()));
      state.addAttributes(op.getAttrs());
      map.map(op.getResult(0), at.create(state)->getResult(0));
    }
  };
  SmallVector<Value> seeds;
  for (unsigned i : scalars) seeds.push_back(loop.getInitArgs()[i]);
  for (auto [map, base] : llvm::zip_equal(maps, bases)) {
    map.map(lane, base);
    for (auto *op : originals)
      if (isa<memref::LoadOp>(op)) project(b, *op, map);
    for (unsigned i : fields) seeds.push_back(packet(b, map, loop.getInitArgs()[i]));
  }
  auto sweep = b.create<scf::ForOp>(
      loc, loop.getLowerBound(), loop.getUpperBound(), loop.getStep(), seeds,
      [&](OpBuilder &at, Location l, Value iv, ValueRange carried) {
        IRMapping uniform;
        uniform.map(loop.getInductionVar(), iv);
        for (unsigned i : scalars) {
          uniform.map(loop.getRegionIterArgs()[i], carried.front());
          carried = carried.drop_front();
        }
        // The stream proof rules out aliasing with publications. Evaluate
        // scalar metadata once per time step, without moving it in time.
        for (auto *op : common) at.clone(*op, uniform);
        SmallVector<Value> next;
        for (unsigned i : scalars)
          next.push_back(uniform.lookupOrDefault(loop.getYieldedValues()[i]));
        for (auto &map : maps) {
          for (auto [src, value] : uniform.getValueMap()) map.map(src, value);
          for (unsigned i : fields) {
            map.map(loop.getRegionIterArgs()[i], carried.front());
            carried = carried.drop_front();
          }
          for (auto *op : varying) project(at, *op, map);
          for (unsigned i : fields)
            next.push_back(packet(at, map, loop.getYieldedValues()[i]));
        }
        at.create<scf::YieldOp>(l, next);
      });
  sweep->setAttrs(loop->getAttrs());
  unsigned slot = scalars.size();
  for (auto &map : maps) {
    for (auto [j, i] : llvm::enumerate(scalars))
      map.map(loop.getResult(i), sweep.getResult(j));
    for (unsigned i : fields) map.map(loop.getResult(i), sweep.getResult(slot++));
    for (auto *op : originals)
      if (isa<memref::StoreOp>(op)) project(b, *op, map);
  }
  for (auto *op : llvm::reverse(originals)) op->erase();
  space.setAttr("cpu.explicit_owner_group", b.getUnitAttr());
  space.setAttr("cpu.owner_batch", b.getI64IntegerAttr(lanes * packets));
  space.setAttr("cpu.worker_batch", b.getI64IntegerAttr(lanes * packets));
  return true;
}

} // namespace intentdsl::cpu
