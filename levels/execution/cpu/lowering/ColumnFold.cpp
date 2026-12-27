#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::cpu {
using namespace mlir;

// A complete singleton output may be written either at the literal zero
// or at its only owner. Rebinding the owner to a partition is sound only
// when its ordinal is unobservable in the computation being partitioned.
static bool scalarDestination(Block &body, memref::StoreOp store) {
  if (body.getNumArguments() != 1 || store.getIndices().size() != 1)
    return false;
  Value owner = body.getArgument(0), index = store.getIndices()[0];
  return owner == index ? owner.hasOneUse()
                        : owner.use_empty() && matchPattern(index, m_Zero());
}

// One scalar sum is a degenerate column reduction. Reuse the private
// partial ABI and worker cost, without turning its rows into length-one
// SIMD transfers. Only read-only contiguous inputs can be partitioned.
std::optional<kir::ColumnFold> partitionableFold(Operation &space, const CallFacts &facts) {
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  auto stores = body.getOps<memref::StoreOp>();
  auto fn = space.getParentOfType<func::FuncOp>();
  if (!fn || fn->hasAttr("kir.strict_numerics") ||
      !llvm::hasSingleElement(loops) || !llvm::hasSingleElement(stores))
    return {};
  auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
  if (!mode || mode.getValue() != "online-eligible")
    return {};
  auto loop = *loops.begin();
  if (loop->hasAttr("kir.sequential_state") ||
      (loop->hasAttr("kir.reassociate") && !loop->hasAttrOfType<UnitAttr>("kir.permutable_reduction")))
    return {};
  if (auto columns = kir::columnFold(space, facts))
    return columns;
  auto store = *stores.begin();
  auto rows = getConstantIntValue(loop.getUpperBound());
  if (!scalarDestination(body, store) ||
      kir::ownerCount(&space, facts) != 1 || !rows || *rows <= 0 || *rows > INT32_MAX ||
      !matchPattern(loop.getLowerBound(), m_Zero()) || !matchPattern(loop.getStep(), m_One()) ||
      loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()) ||
      store.getValue() != loop.getResult(0))
    return {};
  auto sum = loop.getYieldedValues()[0].getDefiningOp<arith::AddFOp>();
  if (!sum || !loop.getRegionIterArgs()[0].hasOneUse() ||
      sum.getLhs() != loop.getRegionIterArgs()[0] || !sum.getResult().hasOneUse() ||
      !shared::isReorderableSum(sum, loop) || sum->hasAttr("denormal-fp-math"))
    return {};
  auto slot = [&](Value base, int64_t extent) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(base);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size() ||
        fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      return {};
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    auto *shape = info ? info->getArray("shape") : nullptr;
    auto *stride = info ? info->getArray("strides") : nullptr;
    if (!shape || shape->size() != 1 || shape->front().getAsInteger() != extent ||
        !stride || stride->size() != 1 || stride->front().getAsInteger() != 1)
      return {};
    auto alias = info->getInteger("alias_group");
    return alias && *alias >= 0 ? alias : std::nullopt;
  };
  auto dst = slot(store.getMemRef(), 1);
  if (!dst)
    return {};
  for (auto &op : body.without_terminator())
    if (&op != loop && &op != store && !isa<arith::ConstantOp>(op))
      return {};
  kir::ColumnFold plan{*rows, 1};
  for (auto &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto src = slot(load.getMemRef(), *rows);
      if (!src || src == dst || !load.getType().isF32() ||
          load.getIndices().size() != 1 || load.getIndices()[0] != loop.getInductionVar())
        return {};
      plan.rowBytes += sizeof(float);
    } else if (op.getName().getStringRef() == "kir.map") {
      auto code = op.getAttrOfType<StringAttr>("opcode");
      if (!code || (code != "add" && code != "sub" && code != "mul") ||
          op.getNumResults() != 1 || !op.getResult(0).getType().isF32() ||
          op.hasAttr("saturate"))
        return {};
    } else if (!isa<arith::AddFOp, arith::MulFOp, arith::SubFOp, arith::ConstantOp>(op))
      return {};
  }
  return plan.rowBytes ? std::optional<kir::ColumnFold>(plan) : std::nullopt;
}

void lowerColumnPartition(func::FuncOp fn) {
  auto &space = fn.front().front().getRegion(0).front().front();
  auto partitions = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
  if (!partitions || space.hasAttr("cpu.private_columns"))
    return;
  Block &old = space.getRegion(0).front();
  auto fold = *old.getOps<scf::ForOp>().begin();
  auto store = *old.getOps<memref::StoreOp>().begin();
  auto output = cast<BlockArgument>(store.getMemRef());
  auto sum = fold.getBody()
                 ->getTerminator()
                 ->getOperand(0)
                 .getDefiningOp<arith::AddFOp>();
  OpBuilder b(fn.getContext());
  auto loc = fold.getLoc();
  Block *body = b.createBlock(&space.getRegion(0));
  auto part = body->addArgument(b.getIndexType(), loc);
  auto index = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto rowType = [&](Type t) {
    return RankedTensorType::get({ShapedType::kDynamic}, t);
  };
  auto slice = [&](StringRef name, ValueRange args, TypeRange types,
                   int64_t axis) {
    OperationState s(loc, name);
    s.addOperands(args);
    s.addTypes(types);
    s.addAttribute("axis", b.getI64IntegerAttr(axis));
    return b.create(s);
  };
  int64_t rows = space.getAttrOfType<IntegerAttr>("cpu.column_rows").getInt();
  auto p = partitions.getInt();
  if (scalarDestination(old, store) &&
      space.getAttrOfType<IntegerAttr>("cpu.owners").getInt() == 1) {
    IRMapping captures;
    for (Operation &op : old.without_terminator())
      if (isa<arith::ConstantOp>(op))
        b.clone(op, captures);
    Value zero = index(0), one = index(1), height = index(rows / p);
    Value first = b.create<arith::MulIOp>(loc, part, height);
    Value extra;
    if (auto tail = rows % p) {
      Value count = index(tail);
      extra = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, part, count);
      first = b.create<arith::AddIOp>(loc, first, b.create<arith::SelectOp>(loc, extra, part, count));
    }
    auto point = [&](Value i, Value acc) {
      IRMapping map = captures;
      map.map(fold.getInductionVar(), i);
      map.map(fold.getRegionIterArgs()[0], acc);
      for (Operation &op : fold.getBody()->without_terminator())
        b.clone(op, map);
      return map.lookup(fold.getYieldedValues().front());
    };
    auto init = captures.lookup(fold.getInitArgs()[0]);
    auto tile = b.create<scf::ForOp>(loc, zero, height, one, ValueRange{init});
    tile->setDiscardableAttrs(llvm::to_vector(fold->getDiscardableAttrs()));
    b.setInsertionPointToStart(tile.getBody());
    auto i = b.create<arith::AddIOp>(loc, first, tile.getInductionVar());
    b.create<scf::YieldOp>(loc, point(i, tile.getRegionIterArgs()[0]));
    b.setInsertionPointAfter(tile);
    Value result = tile.getResult(0);
    if (extra) {
      auto remainder = b.create<scf::IfOp>(loc, TypeRange{b.getF32Type()}, extra, true);
      b.setInsertionPointToStart(remainder.thenBlock());
      b.create<scf::YieldOp>(loc, point(b.create<arith::AddIOp>(loc, first, height), result));
      b.setInsertionPointToStart(remainder.elseBlock());
      b.create<scf::YieldOp>(loc, result);
      result = remainder.getResult(0);
      b.setInsertionPointAfter(remainder);
    }
    // Several contiguous chunks may share an OpenMP worker. Accumulate
    // into its private zero-initialized slot before the team merge.
    Value prior = b.create<memref::LoadOp>(loc, output, ValueRange{zero});
    Value merged = b.create<arith::AddFOp>(loc, prior, result);
    b.create<memref::StoreOp>(loc, merged, output, ValueRange{zero});
    b.create(OperationState(loc, "cpu.end"));
    old.erase();
    auto binding = b.getDenseI64ArrayAttr({int64_t(output.getArgNumber()), 1});
    space.setAttr("cpu.private_columns", binding);
    fn->setAttr("cpu.private_columns", binding);
    return;
  }
  // Balance disjoint intervals, including a short final partition.
  Value height = index(rows / p), one = index(1);
  Value start = b.create<arith::MulIOp>(loc, part, height);
  Value length = height;
  if (auto tail = rows % p) {
    Value extra = index(tail);
    Value inPrefix =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, part, extra);
    start = b.create<arith::AddIOp>(
        loc, start, b.create<arith::SelectOp>(loc, inPrefix, part, extra));
    length = b.create<arith::AddIOp>(
        loc, length, b.create<arith::SelectOp>(loc, inPrefix, one, index(0)));
  }
  auto end = b.create<arith::AddIOp>(loc, start, length);
  // A reduced OpenMP team can run several partitions per worker. Continue
  // from its private row, which the array reduction initializes to zero.
  auto init =
      slice("cpu.slice_read", output, rowType(b.getF32Type()), 0)->getResult(0);
  auto loop = b.create<scf::ForOp>(
      loc, start, end, one, ValueRange{init},
      [&](OpBuilder &nested, Location, Value iv, ValueRange carry) {
        OpBuilder::InsertionGuard guard(b);
        b.restoreInsertionPoint(nested.saveInsertionPoint());
        DenseMap<Value, Value> lifted;
        auto lift = [&](auto &self, Value v) -> Value {
          if (auto mapped = lifted.lookup(v))
            return mapped;
          Value result;
          auto type = rowType(v.getType());
          if (auto load = v.getDefiningOp<memref::LoadOp>()) {
            auto view = load.getMemRef();
            if (load.getIndices().size() == 2)
              result =
                  slice("cpu.slice_read", {view, iv}, type, 1)->getResult(0);
            else if (load.getIndices().front() == old.getArgument(0))
              result = slice("cpu.slice_read", view, type, 0)->getResult(0);
            else {
              Value cell = b.create<memref::LoadOp>(loc, view, iv);
              result = slice("cpu.lane_splat", {cell, output}, type, 0)
                           ->getResult(0);
            }
          } else if (isa<BlockArgument>(v) ||
                     v.getDefiningOp<arith::ConstantOp>()) {
            Value scalar = isa<BlockArgument>(v)
                               ? v
                               : b.clone(*v.getDefiningOp())->getResult(0);
            result = slice("cpu.lane_splat", {scalar, output}, type, 0)
                         ->getResult(0);
          } else {
            auto *op = v.getDefiningOp();
            OperationState s(op->getLoc(), op->getName());
            for (Value arg : op->getOperands())
              s.addOperands(self(self, arg));
            s.addTypes(type);
            s.addAttributes(op->getAttrs());
            result = b.create(s)->getResult(0);
          }
          return lifted[v] = result;
        };
        auto term = lift(lift, sum.getRhs());
        auto next = b.create<arith::AddFOp>(loc, carry.front(), term);
        next->setAttrs(sum->getAttrs());
        b.create<scf::YieldOp>(loc, next.getResult());
      });
  loop->setDiscardableAttrs(llvm::to_vector(fold->getDiscardableAttrs()));
  slice("cpu.slice_write", {loop.getResult(0), output}, {}, 0);
  b.create(OperationState(loc, "cpu.end"));
  old.erase();
  space.setAttr("cpu.private_columns",
                b.getDenseI64ArrayAttr(
                    {int64_t(output.getArgNumber()),
                     space.getAttrOfType<IntegerAttr>("cpu.owners").getInt()}));
  fn->setAttr("cpu.private_columns", space.getAttr("cpu.private_columns"));
}

// Validate the physical output and matrix extent against the specialized
// arguments after the scalar column fold has become a private row loop.
std::optional<kir::ColumnFold> privateColumnFold(Operation &space,
                                                 const CallFacts &facts) {
  auto fn = space.getParentOfType<func::FuncOp>();
  auto binding = space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  if (!binding || binding.size() != 2 ||
      binding != fn->getAttr("cpu.private_columns") || binding[0] < 0 ||
      uint64_t(binding[0]) >= fn.getNumArguments())
    return std::nullopt;
  Value output = fn.getArgument(binding[0]);
  auto *shape = facts.shapeOf(output);
  auto strides =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(binding[0], "cpu.strides");
  auto type = dyn_cast<MemRefType>(output.getType());
  if (!shape || shape->size() != 1 ||
      shape->front().getAsInteger() != binding[1] ||
      kir::ownerCount(&space, facts) != binding[1] || !strides ||
      strides.size() != 1 || strides[0] != 1 || !type ||
      !type.getElementType().isF32())
    return std::nullopt;
  auto &body = space.getRegion(0).front();
  if (binding[1] == 1) {
    auto writes = body.getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(writes))
      return {};
    auto write = *writes.begin();
    if (write.getMemRef() != output || !matchPattern(write.getIndices().front(), m_Zero()))
      return {};
    // A folded matrix panel partitions row stripes, not individual
    // elements. Verify the worker merge, trip count and panel footprint
    // against the specialized input rather than treating scratch as input.
    if (auto dims = space.getAttrOfType<DenseI64ArrayAttr>("cpu.reduced_panel")) {
      auto rows = space.getAttrOfType<IntegerAttr>("cpu.column_rows");
      auto parts = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
      auto add = write.getValue().getDefiningOp<arith::AddFOp>();
      if (!add || !rows || !parts || dims.size() != 3 ||
          dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 || rows.getInt() <= 0)
        return {};
      auto prior = add.getLhs().getDefiningOp<memref::LoadOp>();
      auto loop = add.getRhs().getDefiningOp<scf::ForOp>();
      if (!prior || prior.getMemRef() != output ||
          !matchPattern(prior.getIndices().front(), m_Zero()) ||
          !loop || loop->getBlock() != &body || loop.getNumResults() != 1 ||
          !matchPattern(loop.getInitArgs().front(), m_PosZeroFloat()) ||
          loop.getLowerBound() != body.getArgument(0) ||
          getConstantIntValue(loop.getStep()) != parts.getInt() ||
          getConstantIntValue(loop.getUpperBound()) !=
              int64_t(llvm::divideCeil(rows.getInt(), dims[0])))
        return {};
      bool left = false, multiply = false;
      loop.walk([&](PanelMatmul panel) {
        multiply |= panel.getMAttr().getInt() == dims[0] &&
                    panel.getNAttr().getInt() == dims[1] &&
                    panel.getKAttr().getInt() == dims[2];
      });
      // A target can already have lowered the checked panel to its
      // register loops by the vectorized checkpoint.
      loop.walk([&](scf::ForOp micro) {
        multiply |= micro->hasAttrOfType<DenseI64ArrayAttr>("cpu.register_panel") &&
                    micro->getAttr("cpu.register_extent") == dims;
      });
      auto access = loop.walk([&](Operation *op) {
        if (!isa<memref::LoadOp, vector::TransferReadOp>(op))
          return WalkResult::advance();
        auto buf = op->getOperand(0);
        if (buf == output) return WalkResult::interrupt();
        if (auto *d = facts.shapeOf(buf))
          left |= d->size() == 2 && (*d)[0].getAsInteger() == rows.getInt() &&
                  (*d)[1].getAsInteger() == dims[2];
        return WalkResult::advance();
      });
      if (!left || !multiply || access.wasInterrupted()) return {};
      return kir::ColumnFold{rows.getInt(), 1};
    }
    std::optional<int64_t> count;
    auto status = space.walk([&](Operation *op) {
      if (!isa<memref::LoadOp, vector::TransferReadOp>(op) || op->getOperand(0) == output)
        return WalkResult::advance();
      auto *dims = facts.shapeOf(op->getOperand(0));
      if (!dims || dims->size() != 1 || (count && dims->front().getAsInteger() != count))
        return WalkResult::interrupt();
      count = dims->front().getAsInteger();
      return WalkResult::advance();
    });
    if (!count || status.wasInterrupted())
      return {};
    return kir::ColumnFold{*count, 1};
  }
  auto loops = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return std::nullopt;
  auto loop = *loops.begin();
  auto *write = loop->getNextNode();
  if (!loop->hasAttr("kir.reassociate") || loop.getNumResults() != 1 ||
      !write || write->getName().getStringRef() != "cpu.slice_write" ||
      write->getOperand(0) != loop.getResult(0) ||
      write->getOperand(1) != output)
    return std::nullopt;
  std::optional<int64_t> rows;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (op.getName().getStringRef() != "cpu.slice_read" ||
        op.getNumOperands() != 2)
      continue;
    auto *matrix = facts.shapeOf(op.getOperand(0));
    if (op.getOperand(1) != loop.getInductionVar() || !matrix ||
        matrix->size() != 2 || (*matrix)[1].getAsInteger() != binding[1])
      return std::nullopt;
    auto r = (*matrix)[0].getAsInteger();
    if (!r || (rows && rows != r))
      return std::nullopt;
    rows = r;
  }
  if (!rows)
    return std::nullopt;
  return kir::ColumnFold{*rows, binding[1]};
}

LogicalResult verifyColumnReduction(func::FuncOp fn, StringRef ompLoop) {
  auto expected = fn->getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  unsigned loops = 0;
  auto walk = fn.walk([&](Operation *op) {
    if (!op->hasAttr("private_columns"))
      return WalkResult::advance();
    ++loops;
    if (!expected || expected != op->getAttr("private_columns") ||
        op->getName().getStringRef() != ompLoop || expected.size() != 2 ||
        expected[0] < 0 || uint64_t(expected[0]) >= fn.getNumArguments())
      return WalkResult::interrupt();
    auto slot = unsigned(expected[0]);
    auto type = dyn_cast<MemRefType>(fn.getArgument(slot).getType());
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.strides");
    return type && type.getRank() == 1 && type.getElementType().isF32() &&
                   shape && shape.size() == 1 && shape[0] == expected[1] &&
                   shape[0] > 0 && strides && strides.size() == 1 &&
                   strides[0] == 1
               ? WalkResult::advance()
               : WalkResult::interrupt();
  });
  if (walk.wasInterrupted() || loops != unsigned(bool(expected)))
    return fn.emitError("invalid private column reduction binding");
  return success();
}
} // namespace intentdsl::cpu
