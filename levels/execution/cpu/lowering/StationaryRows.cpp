// SPDX-License-Identifier: Apache-2.0
// A stationary [owner, feature] strip is read again at every step of
// an ordered sweep. Transpose it once to put different owners in SIMD
// lanes. Only the inner, explicitly permutable sum changes its tree.
#include "PanelPackets.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/StationaryRows.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
struct Sweep {
  Operation &space;
  const RowMachine &machine;
  const CallFacts &facts;
  int64_t owners, grain, batch;
  int64_t lanes = machine.vectorBits / 32, groups = 1, features = 0;
  func::FuncOp fn = space.getParentOfType<func::FuncOp>();
  Block &body = space.getRegion(0).front();
  scf::ForOp steps, fold;
  vector::TransferReadOp fixed, varying;
  vector::ReductionOp sum;
  Value left, right;
  SmallVector<memref::StoreOp> stores;
  SmallVector<Operation *> terms, updates;

  bool identifyRead(vector::TransferReadOp read, int64_t count) {
    auto ix = read.getIndices();
    auto type = read.getVectorType();
    auto elem = type.getElementType();
    if (ix.size() != 2 || ix.back() != fold.getInductionVar() || read.getMask() ||
        !read.getPermutationMap().isMinorIdentity() || !read.isDimInBounds(0) ||
        type.getShape() != ArrayRef<int64_t>{lanes} || type.isScalable() ||
        (!elem.isF16() && !elem.isF32()) || !isa<BlockArgument>(read.getSource()))
      return false;
    bool constant = ix.front() == body.getArgument(0);
    if (!constant && ix.front() != steps.getInductionVar())
      return false;
    auto &slot = constant ? fixed : varying;
    auto arg = cast<BlockArgument>(read.getSource());
    if (slot || arg.getOwner() != &fn.front() ||
        dimOfCpuView(fn, arg, "cpu.shape", 0) != (constant ? owners : count) ||
        dimOfCpuView(fn, arg, "cpu.shape", 1) != features ||
        dimOfCpuView(fn, arg, "cpu.strides", 1) != 1)
      return false;
    slot = read;
    return true;
  }

  bool match() {
    if (fn->hasAttr("kir.strict_numerics") || !machine.vectorPrivateTransfers ||
        lanes < 2 || !llvm::isPowerOf2_64(lanes) || body.getNumArguments() != 1 ||
        space.hasAttr("cpu.owner_pitch"))
      return false;
    for (auto &op : body.without_terminator()) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (steps) return false;
        steps = loop;
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (!steps || store.getValue().getDefiningOp() != steps ||
            store.getIndices().size() != 1 || store.getIndices().front() != body.getArgument(0) ||
            !kir::independentOwnerStorage(fn, store.getMemRef(), 1, &facts) ||
            dimOfCpuView(fn, store.getMemRef(), "cpu.shape", 0) != owners ||
            dimOfCpuView(fn, store.getMemRef(), "cpu.strides", 0) != 1)
          return false;
        stores.push_back(store);
      } else if (!isa<arith::ConstantOp>(op))
        return false;
    }
    if (!steps || stores.empty() || !steps->hasAttr("kir.sequential_state") ||
        !steps->hasAttr("cpu.share_owner_body") ||
        !matchPattern(steps.getLowerBound(), m_Zero()) || !matchPattern(steps.getStep(), m_One()))
      return false;
    auto count = getConstantIntValue(steps.getUpperBound());
    if (!count || *count <= 0) return false;
    for (Value seed : steps.getInitArgs())
      if ((!seed.getType().isF32() && !seed.getType().isInteger(32)) ||
          !seed.getDefiningOp<arith::ConstantOp>())
        return false;

    // Lift the scalar carry expression lane-wise. Its ordered key and
    // compare/select predicates are unchanged, including unordered cases.
    for (auto &op : steps.getBody()->without_terminator()) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (fold) return false;
        fold = loop;
      } else if (auto red = dyn_cast<vector::ReductionOp>(op)) {
        if (sum || !fold || red.getVector().getDefiningOp() != fold ||
            red.getKind() != vector::CombiningKind::ADD || !red.getType().isF32() ||
            !kir::hasFastMath(red, arith::FastMathFlags::reassoc) ||
            (red.getAcc() && !matchPattern(red.getAcc(), m_PosZeroFloat())))
          return false;
        sum = red;
      } else if (isa<arith::ConstantOp, vector::BroadcastOp>(op)) {
        continue;
      } else {
        if (!sum || !isa<arith::CmpFOp, arith::SelectOp, arith::IndexCastOp, arith::AddFOp,
                         arith::SubFOp, arith::MulFOp, arith::MaxNumFOp>(op) ||
            !isa<FloatType, IntegerType>(op.getResult(0).getType()))
          return false;
        if (auto index = dyn_cast<arith::IndexCastOp>(op);
            index && (index.getIn() != steps.getInductionVar() || !index.getType().isInteger(32)))
          return false;
        updates.push_back(&op);
      }
    }
    DenseSet<Value> live(steps.getRegionIterArgs().begin(), steps.getRegionIterArgs().end());
    if (!sum) return false;
    live.insert(sum.getResult());
    auto known = [&](Value v) { return live.contains(v); };
    for (auto *op : updates) {
      if (!isa<arith::IndexCastOp>(op) && !llvm::all_of(op->getOperands(), known)) return false;
      live.insert(op->getResult(0));
    }
    if (!llvm::all_of(steps.getYieldedValues(), known)) return false;
    if (!fold || fold.getNumResults() != 1 || !fold.getResult(0).hasOneUse() ||
        !fold->hasAttr("kir.permutable_reduction") || !fold->hasAttr("kir.reassociate") ||
        fold->hasAttr("kir.sequential_state") || !fold->hasAttr("cpu.share_owner_body") ||
        !matchPattern(fold.getLowerBound(), m_Zero()) || getConstantIntValue(fold.getStep()) != lanes)
      return false;
    auto seed = fold.getInitArgs()[0].getDefiningOp<vector::BroadcastOp>();
    auto add = fold.getYieldedValues()[0].getDefiningOp<arith::AddFOp>();
    Value carry = fold.getRegionIterArgs()[0];
    if (!seed || !matchPattern(seed.getSource(), m_NegZeroFloat()) || !add ||
        !kir::hasFastMath(add, arith::FastMathFlags::reassoc) || !carry.hasOneUse() ||
        (add.getLhs() != carry && add.getRhs() != carry))
      return false;
    features = getConstantIntValue(fold.getUpperBound()).value_or(0);
    if (features < lanes || features % lanes) return false;
    for (auto &op : fold.getBody()->without_terminator()) {
      if (auto read = dyn_cast<vector::TransferReadOp>(op)) {
        if (!identifyRead(read, *count)) return false;
      } else if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
        if (!ext.getIn().getDefiningOp<vector::TransferReadOp>() ||
            !getElementTypeOrSelf(ext.getType()).isF32()) return false;
      } else if (isa<arith::AddFOp, arith::MulFOp, arith::SubFOp, math::AbsFOp>(op)) {
        if (op.getResult(0).getType() != carry.getType()) return false;
        terms.push_back(&op);
      } else if (!isa<arith::ConstantOp>(op))
        return false;
    }
    if (!fixed || !varying || terms.empty() || terms.back() != add) return false;
    auto promoted = [](vector::TransferReadOp read) -> Value {
      if (read.getVectorType().getElementType().isF32()) return read.getResult();
      if (!read->hasOneUse()) return {};
      auto cast = dyn_cast<arith::ExtFOp>(*read->getUsers().begin());
      return cast ? cast.getResult() : Value{};
    };
    left = promoted(fixed);
    right = promoted(varying);
    if (!left || !right) return false;
    live.clear();
    live.insert(left);
    live.insert(right);
    live.insert(carry);
    for (auto *op : terms) {
      if (!llvm::all_of(op->getOperands(), known)) return false;
      live.insert(op->getResult(0));
    }
    for (auto store : stores)
      if (store.getMemRef() == fixed.getSource() || store.getMemRef() == varying.getSource())
        return false;
    groups = stationaryPackets(machine, owners, grain, batch, features, *count,
                               steps.getNumResults(), terms.size());
    return groups != 0;
  }
};

struct Project {
  Sweep &s;
  OpBuilder b{s.steps};
  Location loc = s.steps.getLoc();
  int64_t width = s.lanes * s.groups;
  Value buffer;

  Value index(int64_t v) { return b.create<arith::ConstantIndexOp>(loc, v); }
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value scale(Value a, int64_t n) { return b.create<arith::MulIOp>(loc, a, index(n)); }
  VectorType packet(Type t) { return VectorType::get({s.lanes}, t); }
  Value broadcast(Value x) { return b.create<vector::BroadcastOp>(loc, packet(x.getType()), x); }

  // Load each source row once, widening after transposition. Layout
  // [feature, packet, lane] makes the new inner loads unit-stride.
  void pack() {
    auto mem = MemRefType::get({s.features * width}, b.getF32Type());
    buffer = b.create<memref::AllocaOp>(loc, mem);
    OpBuilder::InsertionGuard guard(b);
    auto groups = b.create<scf::ForOp>(loc, index(0), index(s.groups), index(1));
    b.setInsertionPointToStart(groups.getBody());
    Value offset = scale(groups.getInductionVar(), s.lanes);
    Value owner = add(s.body.getArgument(0), offset);
    auto cols = b.create<scf::ForOp>(loc, index(0), index(s.features), index(s.lanes));
    b.setInsertionPointToStart(cols.getBody());
    Value col = cols.getInductionVar();
    Value start = add(scale(col, width), offset);
    auto elem = s.fixed.getVectorType().getElementType();
    transposePackets(b, loc, s.lanes, [&](int64_t lane) -> Value {
      return b.create<vector::TransferReadOp>(loc, packet(elem), s.fixed.getSource(),
          ValueRange{add(owner, index(lane)), col}, ArrayRef<bool>{true});
    }, [&](int64_t lane, Value word) {
      if (elem.isF16())
        word = b.create<arith::ExtFOp>(loc, packet(b.getF32Type()), word);
      b.create<vector::TransferWriteOp>(loc, word, buffer,
          ValueRange{add(start, index(width * lane))}, ArrayRef<bool>{true});
    });
  }

  // Keep both partial sums live across the feature loop. The ordered
  // update sees one complete reduction per owner, in source key order.
  SmallVector<Value> reduce(Value key) {
    auto ty = packet(b.getF32Type());
    Value zero = broadcast(b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(-0.)));
    SmallVector<Value> accum(2 * s.groups, zero);
    auto loop = b.create<scf::ForOp>(loc, index(0), index(s.features), index(2), accum);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(loop.getBody());
      auto iv = loop.getInductionVar();
      Value first = scale(iv, width);
      for (int64_t u = 0; u < 2; ++u) {
        Value x = b.create<memref::LoadOp>(loc, s.varying.getSource(),
                                            ValueRange{key, add(iv, index(u))});
        if (x.getType().isF16())
          x = b.create<arith::ExtFOp>(loc, b.getF32Type(), x);
        x = broadcast(x);
        for (int64_t g = 0; g < s.groups; ++g) {
          int64_t i = u * s.groups + g;
          Value base = add(first, index(i * s.lanes));
          auto row = b.create<vector::TransferReadOp>(loc, ty, buffer, ValueRange{base},
                                                        ArrayRef<bool>{true});
          IRMapping map;
          map.map(s.left, row.getResult());
          map.map(s.right, x);
          map.map(s.fold.getRegionIterArgs()[0], loop.getRegionIterArgs()[i]);
          for (Operation *op : s.terms)
            b.clone(*op, map);
          accum[i] = map.lookup(s.fold.getYieldedValues()[0]);
        }
      }
      b.create<scf::YieldOp>(loc, accum);
    }
    SmallVector<Value> values;
    for (int64_t g = 0; g < s.groups; ++g) {
      Value v = b.create<arith::AddFOp>(loc, loop.getResult(g), loop.getResult(g + s.groups),
                                        s.sum.getFastmath());
      if (s.sum.getAcc()) {
        Value plus = broadcast(b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.)));
        v = b.create<arith::AddFOp>(loc, v, plus, s.sum.getFastmath());
      }
      values.push_back(v);
    }
    return values;
  }

  void emit() {
    pack();
    SmallVector<Value> init;
    for (Value seed : s.steps.getInitArgs()) {
      Value v = broadcast(seed);
      init.append(s.groups, v);
    }
    auto next = b.create<scf::ForOp>(loc, s.steps.getLowerBound(), s.steps.getUpperBound(),
                                     s.steps.getStep(), init);
    next->setAttr("kir.sequential_state", b.getUnitAttr());
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(next.getBody());
      auto key = next.getInductionVar();
      auto values = reduce(key);
      SmallVector<Value> result(init.size());
      for (int64_t g = 0; g < s.groups; ++g) {
        IRMapping map;
        map.map(s.steps.getInductionVar(), key);
        map.map(s.sum.getResult(), values[g]);
        for (auto [i, prior] : llvm::enumerate(s.steps.getRegionIterArgs()))
          map.map(prior, next.getRegionIterArgs()[i * s.groups + g]);
        for (Operation *op : s.updates) {
          auto copy = b.clone(*op, map);
          auto value = copy->getResult(0);
          if (isa<arith::IndexCastOp>(op))
            map.map(op->getResult(0), broadcast(value));
          else
            value.setType(packet(value.getType()));
        }
        for (auto [i, value] : llvm::enumerate(s.steps.getYieldedValues()))
          result[i * s.groups + g] = map.lookup(value);
      }
      b.create<scf::YieldOp>(loc, result);
    }
    for (auto write : s.stores) {
      unsigned field = cast<OpResult>(write.getValue()).getResultNumber();
      for (int64_t g = 0; g < s.groups; ++g) {
        Value base = add(s.body.getArgument(0), index(g * s.lanes));
        b.create<vector::TransferWriteOp>(loc, next.getResult(field * s.groups + g),
                                         write.getMemRef(), ValueRange{base}, ArrayRef<bool>{true});
      }
      write.erase();
    }
    s.steps.erase();
    s.space.setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    s.space.setAttr("cpu.owner_batch", b.getI64IntegerAttr(width));
    s.space.setAttr("cpu.worker_batch", b.getI64IntegerAttr(width));
  }
};
} // namespace

bool projectStationaryRows(Operation &space, const RowMachine &machine,
                           const CallFacts &facts, int64_t owners, int64_t grain, int64_t batch) {
  Sweep s{space, machine, facts, owners, grain, batch};
  if (!s.match()) return false;
  Project{s}.emit();
  return true;
}
} // namespace intentdsl::cpu
