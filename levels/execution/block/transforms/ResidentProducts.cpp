#include "OwnerConversion.h"
#include "OwnerPredication.h"
#include "IndexedCarries.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
namespace {
// In a one-owner recurrence the final matrix operation may consume
// expressions over private tables, including reductions common to all
// output cells. Track their varying axes instead of recomputing the
// expression inside every scalar multiply. A small complete contraction
// can then use the same typed matrix operation as a tiled global product.
constexpr unsigned M = 1, K = 2, N = 4, Reduction = 8;
constexpr StringLiteral ready = "block.resident_product";
static int64_t extent(scf::ForOp f) {
  if (!f || getConstantIntValue(f.getLowerBound()) != 0 ||
      getConstantIntValue(f.getStep()) != 1 || f->hasAttr("kir.sequential_state"))
    return 0;
  return getConstantIntValue(f.getUpperBound()).value_or(0);
}
static scf::ForOp onlyLoop(scf::ForOp f) {
  auto loops = f.getBody()->getOps<scf::ForOp>();
  return llvm::hasSingleElement(loops) ? *loops.begin() : scf::ForOp();
}
static Value term(scf::ForOp f) {
  if (!extent(f) || f.getNumResults() != 1 ||
      !(f.getResult(0).getType().isF32() || f.getResult(0).getType().isF64()) ||
      !matchPattern(f.getInitArgs().front(), m_PosZeroFloat())) return {};
  auto add = f.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  auto carry = f.getRegionIterArgs().front();
  if (!add || !carry.hasOneUse() || !shared::isReorderableSum(add, f) ||
      add->hasAttr("denormal-fp-math")) return {};
  if (add.getLhs() == carry) return add.getRhs();
  return add.getRhs() == carry ? add.getLhs() : Value();
}

struct ResidentProduct {
  scf::ForOp rows;
  Value scratch, predicate, left, right;
  memref::StoreOp store;
  arith::TruncFOp narrow;
  DenseMap<Value, unsigned> axes;
  int64_t height = 0, width = 0, depth = 0, span = 0;
  ResidentProduct(scf::ForOp rows, Value scratch) : rows(rows), scratch(scratch) {}

  std::optional<unsigned> analyze(Value v) {
    auto known = axes.find(v);
    if (known != axes.end()) return known->second;
    if (!v.getType().isIntOrIndexOrFloat()) return {};
    auto *op = v.getDefiningOp();
    if (!op) return {};
    unsigned deps = 0;
    if (auto sum = dyn_cast<scf::ForOp>(op)) {
      Value x = term(sum);
      int64_t n = extent(sum);
      if (!x || n < 2 || (span && n != span) || !llvm::isPowerOf2_64(n) ||
          n > std::max(height, width) || sum->getParentOp() != onlyLoop(onlyLoop(rows)))
        return {};
      span = n;
      axes[sum.getInductionVar()] = Reduction;
      auto d = analyze(x);
      if (!d || *d != (K | Reduction)) return {};
      deps = K;
    } else if (isa<scf::IfOp, memref::LoadOp>(op)) {
      auto branch = dyn_cast<scf::IfOp>(op);
      if (branch && (branch.getCondition() != predicate || !branch.elseBlock() ||
                     !matchPattern(branch.elseYield().getOperand(0), m_PosZeroFloat())))
        return {};
      auto load = dyn_cast_or_null<memref::LoadOp>(branch ? guardedOwnerEffect(branch) : op);
      if (!load || load.getMemRef() != scratch || load.getIndices().size() != 1)
        return {};
      auto address = analyze(load.getIndices()[0]);
      if (!address || !*address) return {};
      deps = *address;
    } else {
      if (!isa<arith::ConstantOp>(op) && (op->getNumRegions() ||
          !op->hasTrait<OpTrait::Elementwise>() || !isPure(op))) return {};
      for (Value operand : op->getOperands()) {
        auto d = analyze(operand);
        if (!d) return {};
        deps |= *d;
      }
    }
    if (llvm::popcount(deps) > 2) return {};
    axes[v] = deps;
    return deps;
  }

  bool match(int64_t words) {
    auto cols = onlyLoop(rows);
    if (!cols || rows.getNumResults() || cols.getNumResults()) return false;
    auto dot = onlyLoop(cols);
    if (!dot || !dot->hasAttr("block.native_product")) return false;
    height = extent(rows);
    width = extent(cols);
    depth = extent(dot);
    for (auto dim : {height, width, depth})
      if (dim < 16 || dim > words || !llvm::isPowerOf2_64(dim)) return false;
    if (dot.getNumResults() != 1) return false;
    int64_t scale = dot.getResult(0).getType().isF64() ? 2 : 1;
    if (height * depth + depth * width + height * width > words / scale) return false;
    Value x = term(dot);
    auto mul = x ? x.getDefiningOp<arith::MulFOp>() : arith::MulFOp();
    auto *add = dot.getBody()->getTerminator()->getOperand(0).getDefiningOp();
    auto flags = arith::FastMathFlags::reassoc | arith::FastMathFlags::contract;
    if (!mul || mul->hasAttr("denormal-fp-math") ||
        !arith::bitEnumContainsAll(mul.getFastmath(), flags) ||
        !arith::bitEnumContainsAll(cast<arith::AddFOp>(add).getFastmath(), flags)) return false;
    if (rows.walk([&](Operation *op) {
          if (auto write = dyn_cast<memref::StoreOp>(op)) {
            auto value = write.getValue();
            if (auto cast = value.getDefiningOp<arith::TruncFOp>()) {
              if (!cast.getIn().getType().isF64() || !value.getType().isF32() ||
                  !value.hasOneUse() || cast->getBlock() != cols.getBody())
                return WalkResult::interrupt();
              narrow = cast;
              value = cast.getIn();
            }
            if (store || write.getMemRef() == scratch ||
                value != dot.getResult(0) ||
                !llvm::equal(write.getIndices(), ValueRange{rows.getInductionVar(),
                                                             cols.getInductionVar()}))
              return WalkResult::interrupt();
            auto guard = dyn_cast<scf::IfOp>(write->getParentOp());
            if (guard) {
              if (guard->getParentOp() != cols || guardedOwnerEffect(guard) != op ||
                  !rows.isDefinedOutsideOfLoop(guard.getCondition()))
                return WalkResult::interrupt();
              predicate = guard.getCondition();
            } else if (write->getParentOp() != cols) return WalkResult::interrupt();
            store = write;
            return WalkResult::advance();
          }
          if (isa<scf::IfOp, scf::ForOp, scf::YieldOp, memref::LoadOp>(op) || isPure(op))
            return WalkResult::advance();
          return WalkResult::interrupt();
        }).wasInterrupted() || !store) return false;
    axes[rows.getInductionVar()] = M;
    axes[cols.getInductionVar()] = N;
    axes[dot.getInductionVar()] = K;
    left = mul.getLhs();
    right = mul.getRhs();
    auto a = analyze(left);
    auto b = analyze(right);
    if (!a || !b) return false;
    if (*a == (N | K) && *b == (M | K)) std::swap(left, right);
    return axes.lookup(left) == (M | K) && axes.lookup(right) == (K | N);
  }
};

struct ConvertResidentProduct : OpConversionPattern<scf::ForOp> {
  OwnerConversion &c;
  ConvertResidentProduct(MLIRContext *ctx, OwnerConversion &c)
      : OpConversionPattern(ctx, /*benefit=*/4), c(c) {}

  LogicalResult matchAndRewrite(scf::ForOp rows, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    auto capacity = rows->getAttrOfType<IntegerAttr>(ready);
    if (!capacity) return failure();
    auto &t = c.tiles;
    ResidentProduct p(rows, t.fn.getArguments().back());
    if (!p.match(capacity.getInt())) return failure();
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(rows);
    auto cols = onlyLoop(rows), dot = onlyLoop(cols);
    DenseMap<Value, Value> values;
    Value i = t.lanes(p.height), j = t.lanes(p.width);
    values[rows.getInductionVar()] = i;
    values[cols.getInductionVar()] = j;
    values[dot.getInductionVar()] = t.lanes(p.depth);
    Value live = t.reduce(t.active, "max", 0);
    if (p.predicate) {
      Value extra = rw.getRemappedValue(p.predicate);
      if (isa<RankedTensorType>(extra.getType())) extra = t.reduce(extra, "max", 0);
      live = t.b.create<arith::AndIOp>(t.loc, live, extra);
    }
    auto shape = [&](unsigned deps, Type type) {
      SmallVector<int64_t, 2> dims;
      if (deps & M) dims.push_back(p.height);
      if (deps & K) dims.push_back(p.depth);
      if (deps & N) dims.push_back(p.width);
      if (deps & Reduction) dims.push_back(p.span);
      return t.shaped(dims, type.isIndex() ? t.b.getI64Type() : type);
    };
    auto lower = [&](auto &self, Value v) -> Value {
      if (auto result = values.lookup(v)) return result;
      auto *op = v.getDefiningOp();
      unsigned deps = p.axes.lookup(v);
      if (auto cst = dyn_cast<arith::ConstantOp>(op))
        return values[v] = t.constant(cst);
      if (auto sum = dyn_cast<scf::ForOp>(op)) {
        values[sum.getInductionVar()] = t.lanes(p.span);
        return values[v] = t.reduce(self(self, term(sum)), "sum", 1);
      }
      if (isa<memref::LoadOp, scf::IfOp>(op)) {
        auto read = cast<memref::LoadOp>(isa<scf::IfOp>(op) ?
                                         guardedOwnerEffect(cast<scf::IfOp>(op)) : op);
        Value coord = self(self, read.getIndices()[0]);
        auto layout = cast<RankedTensorType>(coord.getType());
        auto flat = t.reshapeTile(coord, {layout.getNumElements()});
        auto mask = t.like(live, t.shaped({layout.getNumElements()}, t.b.getI1Type()));
        auto data = t.read(p.scratch, t.address(p.scratch, flat, {0}), mask);
        return values[v] = t.reshapeTile(data, layout.getShape());
      }
      SmallVector<Value> args;
      for (Value source : op->getOperands()) {
        auto x = self(self, source);
        auto original = p.axes.lookup(source);
        int axis = original ? (original == (deps & -deps) ? 0 : 1) : -1;
        args.push_back(t.like(x, shape(deps, t.elem(x.getType())), axis));
      }
      return values[v] = buildTileElementwise(t, *op, args, shape(deps, v.getType()));
    };
    Value left = lower(lower, p.left);
    Value right = lower(lower, p.right);
    Value product = t.dot(left, right, false);
    if (p.narrow)
      product = buildTileElementwise(t, *p.narrow, ValueRange{product},
                                     shape(M | N, p.narrow.getType()));
    auto dest = p.store.getMemRef();
    auto valid = t.like(live, shape(M | N, t.b.getI1Type()));
    t.write(dest, t.address(dest, {i, j}, {0, 1}), product, valid);
    t.program->setAttr("block.reduction_panel", t.b.getDenseI64ArrayAttr({p.height, p.width}));
    rw.eraseOp(rows);
    return success();
  }
};
} // namespace

void planResidentProducts(func::FuncOp fn, Operation &space, const OwnerMachine &machine,
                          const CallFacts *facts) {
  if (!fn->hasAttr("block.owner_scratch") || !facts || !kir::permitsContraction(fn) ||
      fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      fn->getAttrOfType<StringAttr>("kir.matmul_precision") == "high" ||
      !machine.mappedPanelProducts || machine.residentRegisters <= 0)
    return;
  space.walk([&](scf::ForOp loop) {
    loop->removeAttr(ready);
    ResidentProduct p(loop, fn.getArguments().back());
    if (!p.match(machine.residentRegisters)) return;
    auto view = dyn_cast<BlockArgument>(p.store.getMemRef());
    if (!view || view.getOwner() != &fn.front() || !injectiveSliceLayout(fn, view, facts))
      return;
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.shape");
    if (!shape || shape.size() != 2 || shape[0] != p.height || shape[1] != p.width)
      return;
    loop->setAttr(ready, Builder(fn).getI64IntegerAttr(machine.residentRegisters));
  });
}

void populateResidentProductConversion(RewritePatternSet &patterns, OwnerConversion &c) {
  patterns.add<ConvertResidentProduct>(patterns.getContext(), c);
}
} // namespace intentdsl::block
