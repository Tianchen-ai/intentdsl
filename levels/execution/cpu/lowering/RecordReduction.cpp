// SPDX-License-Identifier: Apache-2.0
// Adapted from the record tree in MaterializeStructuredComputations.cpp.
// The merge operates directly on typed SSA fields.
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "RecordChains.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::cpu {
using namespace mlir;
using Values = SmallVector<Value>;

LogicalResult RecordMerge::verify() {
  if (!(*this)->hasAttrOfType<UnitAttr>("kir.permutable_reduction"))
    return emitOpError("requires a permutable reduction");
  Block &body = getBody().front();
  unsigned n = getNumResults();
  if (!n || body.empty() || getNumOperands() != 2 * n ||
      !llvm::equal(body.getArgumentTypes(), getOperandTypes()) ||
      !llvm::equal(getInputs().take_front(n).getTypes(), getResultTypes()) ||
      !llvm::equal(getInputs().drop_front(n).getTypes(), getResultTypes()) ||
      !isa<RecordYield>(body.back()) ||
      !llvm::equal(body.back().getOperandTypes(), getResultTypes()))
    return emitOpError("expected two equally typed summaries and one result");
  return success();
}

Operation *retainRecordMerge(OpBuilder &b, Location loc, ValueRange left,
                             ValueRange right) {
  if (left.size() < 2 || !llvm::equal(left.getTypes(), right.getTypes()) ||
      !llvm::all_of(left, [](Value v) {
        Type t = v.getType();
        return t.isF32() || t.isF64() || t.isInteger(1) ||
               t.isSignlessInteger(32) || t.isSignlessInteger(64);
      }))
    return nullptr;
  Values args(left);
  llvm::append_range(args, right);
  auto merge = b.create<RecordMerge>(loc, left.getTypes(), args);
  merge->setAttr("kir.permutable_reduction", b.getUnitAttr());
  auto &body = merge.getBody().emplaceBlock();
  for (Value v : args)
    body.addArgument(v.getType(), loc);
  OpBuilder::atBlockEnd(&body).create<RecordYield>(loc, ValueRange{});
  return merge;
}

namespace {
// Only the source reduce carries the permutation license. An ordered
// recurrence with identical scalar instructions never reaches this pass.
struct PartialTree {
  RecordMerge merge;
  scf::ForOp loop;
  OpBuilder b;
  Location loc;
  int64_t width;
  bool pair = false;
  std::optional<int64_t> count;
  explicit PartialTree(RecordMerge m)
      : merge(m), loop(dyn_cast<scf::ForOp>(m->getParentOp())), b(m),
        loc(m.getLoc()) {}

  static bool elementwise(Operation &op) {
    return isa<arith::ConstantOp>(op) ||
           (op.hasTrait<OpTrait::Elementwise>() &&
            op.getNumResults() == 1 && op.getNumRegions() == 0 &&
            op.getResult(0).getType().isIntOrFloat() && isMemoryEffectFree(&op));
  }

  bool legal(int64_t bits, int64_t registers) {
    if (!loop || !llvm::equal(loop.getRegionIterArgs(),
                              merge.getInputs().take_front(merge.getNumResults())) ||
        !llvm::equal(merge.getResults(), loop.getBody()->back().getOperands()) ||
        !llvm::all_of(merge.getBody().front().without_terminator(), elementwise))
      return false;
    auto fn = loop->getParentOfType<func::FuncOp>();
    count = staticCpuIndexVal(fn, loop.getUpperBound());
    unsigned widest = 32;
    for (Type t : merge.getResultTypes())
      widest = std::max(widest, t.getIntOrFloatBitWidth());
    width = bits / widest;
    pair = count && pairRecordPackets(*count, width, merge.getNumResults(), registers) &&
           !fn->hasAttr("kir.strict_numerics") &&
           fn->getAttrOfType<StringAttr>("kir.normalization") != "source";
    if ((count && *count < 2 * width) || width < 2 || !llvm::isPowerOf2_64(width) ||
        merge.getNumResults() * 2 + 4 > registers ||
        staticCpuIndexVal(fn, loop.getLowerBound()) != 0 ||
        staticCpuIndexVal(fn, loop.getStep()) != 1)
      return false;
    auto iv = loop.getInductionVar();
    for (auto &op : loop.getBody()->without_terminator()) {
      if (&op == merge.getOperation())
        continue;
      if (auto read = dyn_cast<memref::LoadOp>(op)) {
        auto indices = read.getIndices();
        if (indices.empty() || indices.back() != iv ||
            dimOfCpuView(fn, read.getMemref(), "cpu.strides", indices.size() - 1) != 1 ||
            !llvm::all_of(indices.drop_back(), [&](Value v) {
              return v.getParentBlock() != loop.getBody();
            }))
          return false;
      } else if (!elementwise(op) || llvm::is_contained(op.getOperands(), iv))
        return false;
    }
    for (Value arg : loop.getRegionIterArgs())
      for (auto *user : arg.getUsers())
        if (user != merge.getOperation())
          return false;
    // An external capture must be invariant, never a leaf or a recurrence.
    for (auto &op : merge.getBody().front())
      for (Value v : op.getOperands())
        if (v.getParentBlock() == loop.getBody())
          return false;
    return true;
  }

  Value lift(Value v, int64_t lanes) {
    if (!lanes)
      return v;
    return b.create<vector::BroadcastOp>(loc, VectorType::get({lanes}, v.getType()), v);
  }

  void clonePoint(Operation &op, IRMapping &map, int64_t lanes) {
    if (!lanes) {
      b.clone(op, map);
      return;
    }
    if (isa<arith::ConstantOp>(op)) {
      Value value = b.clone(op, map)->getResult(0);
      map.map(op.getResult(0), lift(value, lanes));
      return;
    }
    for (Value v : op.getOperands())
      if (!map.contains(v))
        map.map(v, lift(v, lanes));
    auto ty = VectorType::get({lanes}, op.getResult(0).getType());
    b.clone(op, map)->getResult(0).setType(ty);
  }

  Values combine(ValueRange left, ValueRange right, int64_t lanes) {
    auto &body = merge.getBody().front();
    IRMapping map;
    map.map(body.getArguments().take_front(left.size()), left);
    map.map(body.getArguments().drop_front(left.size()), right);
    for (auto &op : body.without_terminator())
      clonePoint(op, map, lanes);
    Values result;
    for (Value v : body.back().getOperands())
      result.push_back(map.contains(v) ? map.lookup(v) : lift(v, lanes));
    return result;
  }

  Values members(Value start) {
    IRMapping map;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (&op == merge.getOperation())
        break;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        Values coords(load.getIndices());
        coords.back() = start;
        auto type = VectorType::get({width}, load.getType());
        auto read = b.create<vector::TransferReadOp>(loc, type, load.getMemref(),
                                                     coords, ArrayRef<bool>{true});
        map.map(load.getResult(), read.getResult());
      } else {
        clonePoint(op, map, width);
      }
    }
    Values result;
    for (Value v : merge.getInputs().drop_front(merge.getNumResults()))
      result.push_back(map.contains(v) ? map.lookup(v) : lift(v, width));
    return result;
  }

  // Keep the generic V1 even/odd merge order and use the very same combiner
  // for lane updates, horizontal merges and the final scalar tail.
  Values horizontal(Values partial) {
    for (int64_t n = width; n > 1; n /= 2) {
      Values left, right;
      auto half = [&](Value v, int64_t offset) -> Value {
        if (n == 2)
          return b.create<vector::ExtractOp>(loc, v, ArrayRef<int64_t>{offset});
        SmallVector<int64_t> lanes;
        for (int64_t lane = offset; lane < n; lane += 2)
          lanes.push_back(lane);
        return b.create<vector::ShuffleOp>(loc, v, v, lanes);
      };
      for (Value value : partial) {
        left.push_back(half(value, 0));
        right.push_back(half(value, 1));
      }
      partial = combine(left, right, n == 2 ? 0 : n / 2);
    }
    return partial;
  }

  void inlineScalar() {
    b.setInsertionPoint(merge);
    auto args = merge.getInputs();
    auto fields = combine(args.take_front(merge.getNumResults()),
                          args.drop_front(merge.getNumResults()), 0);
    merge.replaceAllUsesWith(fields);
    merge.erase();
  }

  Values completeBlocks(Value step, Value end) {
    auto seeds = members(loop.getLowerBound());
    auto tiles = b.create<scf::ForOp>(loc, step, end, step, seeds);
    tiles->setAttr("cpu.partial_records", b.getUnitAttr());
    b.setInsertionPointToStart(tiles.getBody());
    auto next = combine(tiles.getRegionIterArgs(), members(tiles.getInductionVar()), width);
    b.create<scf::YieldOp>(loc, next);
    b.setInsertionPointAfter(tiles);
    Values vectors(tiles.getResults());
    if (pair) {
      auto nextSeed = members(step);
      auto first = b.create<arith::ConstantIndexOp>(loc, 2 * width);
      auto both = pairRecordChains(b, tiles, first, nextSeed);
      vectors = combine(both.getResults().take_front(seeds.size()),
                        both.getResults().drop_front(seeds.size()), width);
      tiles.erase();
    }
    auto partial = horizontal(std::move(vectors));
    return combine(loop.getInitArgs(), partial, 0);
  }

  void emit() {
    b.setInsertionPoint(loop);
    Value step = b.create<arith::ConstantIndexOp>(loc, width);
    Value end;
    Values result;
    if (count) {
      end = b.create<arith::ConstantIndexOp>(loc, *count - *count % width);
      result = completeBlocks(step, end);
    } else {
      // Dynamic lengths can be smaller than a single strip, even empty.
      // Keep the seed load inside the nonempty branch and use the original
      // scalar traversal for every remaining element.
      auto limit = loop.getUpperBound();
      Value remainder = b.create<arith::RemUIOp>(loc, limit, step);
      end = b.create<arith::SubIOp>(loc, limit, remainder);
      Value any = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                        end, loop.getLowerBound());
      auto full = b.create<scf::IfOp>(loc, loop.getResultTypes(), any, true);
      b.setInsertionPointToStart(full.thenBlock());
      auto values = completeBlocks(step, end);
      b.create<scf::YieldOp>(loc, values);
      b.setInsertionPointToStart(full.elseBlock());
      b.create<scf::YieldOp>(loc, loop.getInitArgs());
      llvm::append_range(result, full.getResults());
    }
    if (!count || *count % width) {
      loop.getLowerBoundMutable().assign(end);
      loop.getInitArgsMutable().assign(result);
      inlineScalar();
    } else {
      loop.replaceAllUsesWith(result);
      loop.erase();
    }
  }
};

struct RecordReductions : PassWrapper<RecordReductions, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RecordReductions)
  int64_t bits, regs;
  llvm::StringRef implementation;
  const compiler::TargetProfile *profile;
  explicit RecordReductions(const RowMachine &m, const compiler::TargetProfile &p)
      : bits(m.vectorBits), regs(m.ownerRegisters), implementation(m.recordTree), profile(&p) {}
  void runOnOperation() final {
    SmallVector<RecordMerge> merges;
    getOperation().walk([&](RecordMerge m) { merges.push_back(m); });
    for (auto merge : merges) {
      PartialTree tree(merge);
      if (!implementation.empty() && tree.legal(bits, regs)) {
        if (auto err = profile->checkImplementationForOp(implementation, merge)) {
          merge.emitError() << llvm::toString(std::move(err));
          return signalPassFailure();
        }
        tree.emit();
      } else
        tree.inlineScalar();
    }
  }
};
} // namespace
void addRecordReductions(OpPassManager &pm, const RowMachine &machine,
                         const compiler::TargetProfile &profile) {
  pm.addPass(std::make_unique<RecordReductions>(machine, profile));
}
} // namespace intentdsl::cpu
