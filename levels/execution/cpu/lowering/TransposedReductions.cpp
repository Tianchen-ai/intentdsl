// SPDX-License-Identifier: Apache-2.0
// Strip-mine a shared leading-axis reduction before owner expansion. The
// original interval computation remains in place, including signed slicing.
// Keep only complete K blocks in the register product implementation.
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "PanelPackets.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {

struct Product {
  OrderedOwnerSpace space;
  const CallFacts &facts;
  const RowMachine &machine;
  scf::ForOp columns, dot;
  Value lhs, rhs, result, origin, row;
  SmallVector<Value> prefix;
  int64_t m, n, k, width, rows, cols, depth;
  DenseSet<int64_t> aliases;
  bool view(Value x, SmallVectorImpl<int64_t> &shape) {
    auto a = dyn_cast<BlockArgument>(x);
    if (!a || a.getOwner() != &space->getParentOfType<func::FuncOp>().front() ||
        a.getArgNumber() >= facts.arguments.size())
      return false;
    auto *info = facts.arguments[a.getArgNumber()].getAsObject();
    if (!info)
      return false;
    auto id = info->getInteger("alias_group");
    auto *dims = info->getArray("shape"), *strides = info->getArray("strides");
    auto type = cast<MemRefType>(x.getType());
    if (!id || *id < 0 || !aliases.insert(*id).second || !dims || !strides ||
        dims->size() != type.getRank() || dims->size() != strides->size())
      return false;
    shape.resize(dims->size());
    int64_t pitch = 1;
    for (size_t i = dims->size(); i-- > 0;) {
      auto size = (*dims)[i].getAsInteger();
      if (!size || *size <= 0 || *size > INT32_MAX ||
          (!type.isDynamicDim(i) && type.getDimSize(i) != *size) ||
          (*strides)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, *size, &pitch))
        return false;
      shape[i] = *size;
    }
    return true;
  }
  bool read(Value value, Value lane, Value &base, int64_t &features) {
    auto ext = value.getDefiningOp<arith::ExtFOp>();
    auto load =
        ext ? ext.getIn().getDefiningOp<memref::LoadOp>() : memref::LoadOp();
    if (!load || !load.getType().isF16() || load.getIndices().size() != 2 ||
        load.getIndices().back() != lane)
      return false;
    auto plus = load.getIndices().front().getDefiningOp<arith::AddIOp>();
    if (!plus || plus.getLhs() != dot.getInductionVar() ||
        !columns.isDefinedOutsideOfLoop(plus.getRhs()) ||
        (origin && origin != plus.getRhs()))
      return false;
    origin = plus.getRhs();
    base = load.getMemRef();
    SmallVector<int64_t> shape;
    if (!view(base, shape) || shape.size() != 2 || (k && shape.front() != k))
      return false;
    k = shape.front();
    features = shape.back();
    return true;
  }
  bool match() {
    // The physical row group is independent of the register microkernel.
    // Retain the scheduler's shared-axis proof, layout and grain boundary.
    auto fn = space->getParentOfType<func::FuncOp>();
    auto grain = space->getAttrOfType<IntegerAttr>("cpu.grain");
    auto axis = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto group = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
    if (!grain || !axis || !group || group.getInt() < 2 ||
        !machine.vectorPrivateTransfers || machine.panelProduct.empty() ||
        fn->hasAttr("kir.strict_numerics") ||
        !intentdsl::kir::permitsContraction(fn) ||
        space->hasAttr("cpu.owner_pitch") || space->hasAttr("cpu.fold_tile") ||
        space->hasAttr("cpu.explicit_owner_group") ||
        space->hasAttr("cpu.column_partitions"))
      return false;
    width = machine.vectorBits / 32;
    if (width < 4 || width > 16 || !llvm::isPowerOf2_64(width))
      return false;
    auto &body = space.getBody().front();
    auto loops = body.getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(loops) || body.getNumArguments() < 1 ||
        axis.getInt() != body.getNumArguments() - 1)
      return false;
    columns = *loops.begin();
    row = body.getArguments().back();
    auto nested = columns.getBody()->getOps<scf::ForOp>();
    auto stores = columns.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(nested) || !llvm::hasSingleElement(stores) ||
        columns.getNumResults() ||
        !matchPattern(columns.getLowerBound(), m_Zero()) ||
        !matchPattern(columns.getStep(), m_One()))
      return false;
    dot = *nested.begin();
    if (dot.getNumResults() != 1 || !dot.getResult(0).getType().isF32() ||
        !matchPattern(dot.getLowerBound(), m_Zero()) ||
        !matchPattern(dot.getStep(), m_One()) ||
        !columns.isDefinedOutsideOfLoop(dot.getUpperBound()) ||
        !matchPattern(dot.getInitArgs()[0], m_PosZeroFloat()))
      return false;
    auto sum = dot.getYieldedValues()[0].getDefiningOp<arith::AddFOp>();
    if (!sum || sum.getLhs() != dot.getRegionIterArgs()[0])
      return false;
    auto product = sum.getRhs().getDefiningOp<arith::MulFOp>();
    if (!product ||
        !kir::hasFastMath(product, arith::FastMathFlags::contract) ||
        !kir::hasFastMath(sum, arith::FastMathFlags::contract) ||
        kir::getDenormalFpMath(sum) != "ieee" ||
        kir::getDenormalFpMath(product) != "ieee")
      return false;
    k = 0;
    if (!read(product.getLhs(), row, lhs, m) ||
        !read(product.getRhs(), columns.getInductionVar(), rhs, n))
      return false;
    auto output = *stores.begin();
    auto coords = output.getIndices();
    if (coords.size() != body.getNumArguments() + 1 ||
        coords.back() != columns.getInductionVar() ||
        !llvm::equal(coords.drop_back(), body.getArguments()) ||
        getConstantIntValue(columns.getUpperBound()) != n)
      return false;
    result = output.getMemRef();
    SmallVector<int64_t> dest;
    if (!view(result, dest) || dest.back() != n || dest[dest.size() - 2] != m)
      return false;
    auto *castOp = output.getValue().getDefiningOp();
    if (!castOp || castOp->getName().getStringRef() != "kir.map" ||
        castOp->getAttrOfType<StringAttr>("opcode") != "cast" ||
        castOp->hasAttr("saturate") || castOp->getNumOperands() != 1 ||
        castOp->getOperand(0) != dot.getResult(0) ||
        !output.getValue().getType().isF16())
      return false;
    // Refuse hidden reads, captures of a sibling's row and any extra
    // publication. The only metadata reads belong to the shared interval.
    for (auto &op : columns.getBody()->without_terminator())
      if (&op != dot && &op != castOp && &op != output)
        return false;
    for (auto &op : dot.getBody()->without_terminator())
      if (!isa<arith::AddIOp, arith::MulFOp, arith::AddFOp, arith::ExtFOp,
               memref::LoadOp>(op))
        return false;
    if (llvm::range_size(dot.getBody()->getOps<memref::LoadOp>()) != 2)
      return false;
    DenseSet<Value> seen;
    for (auto &op : body.without_terminator()) {
      if (&op == columns)
        continue;
      if (op.getNumRegions() || llvm::is_contained(op.getOperands(), row))
        return false;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (!load.getType().isInteger(32))
          return false;
        SmallVector<int64_t> dims;
        if (seen.insert(load.getMemRef()).second &&
            !view(load.getMemRef(), dims))
          return false;
      } else if (!isMemoryEffectFree(&op))
        return false;
    }
    auto shared = sharedInterval(space, facts, machine);
    if (!shared || !shared->disjointPublications || shared->quotient ||
        shared->extent != m || shared->axis != axis.getInt())
      return false;
    llvm::append_range(prefix, coords.drop_back(2));
    // Leave enough L1 capacity for the active micro-panel and its RHS.
    // Each worker retains its FP32 result and two packed tiles privately.
    depth = 4 * width;
    cols = 8 * width;
    while (cols >= 2 * width && n % cols)
      cols /= 2;
    if (cols < 2 * width || k < depth)
      return false;
    int64_t budget =
        machine.ownerStackBytes ? machine.ownerStackBytes : 1 << 20;
    if (machine.l2CacheBytes)
      budget = std::min(budget, machine.l2CacheBytes / 2);
    for (rows = 8 * width; rows >= width; rows /= 2) {
      if (rows < group.getInt() || m % rows ||
          !shared->supports(rows, grain.getInt()) ||
          4 * (rows * cols + depth * (rows + cols)) > budget)
        continue;
      return true;
    }
    return false;
  }
};

struct Emit {
  Product &p;
  OpBuilder b;
  Location loc;
  Value zero, one, blank, left, right, output;
  explicit Emit(Product &p) : p(p), b(p.columns), loc(p.columns.getLoc()) {}
  Value idx(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value base(Value i, int64_t width) {
    return b.create<arith::MulIOp>(loc, i, idx(width));
  }
  Value alloc(int64_t n) {
    return b.create<memref::AllocaOp>(loc,
                                      MemRefType::get({n}, b.getF32Type()));
  }
  Value load(Value x, ValueRange at) {
    return b.create<memref::LoadOp>(loc, x, at);
  }
  void store(Value x, Value i, Value v) {
    b.create<memref::StoreOp>(loc, v, x, ValueRange{i});
  }
  Value f32(Value x) { return b.create<arith::ExtFOp>(loc, b.getF32Type(), x); }
  void loop(Value lo, Value hi, Value step, llvm::function_ref<void(Value)> f,
            bool vector = false) {
    auto body = b.create<scf::ForOp>(loc, lo, hi, step);
    if (vector)
      body->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(body.getBody());
    f(body.getInductionVar());
  }
  void columns(int64_t n, llvm::function_ref<void(Value)> f) {
    loop(zero, idx(n), one, f, true);
  }
  void pack(Value first, Value col) {
    // Move full-width packets from [K,M] to [M,K] before widening.
    auto packet = VectorType::get({p.width}, b.getF16Type());
    auto wide = VectorType::get({p.width}, b.getF32Type());
    auto step = idx(p.width);
    loop(zero, idx(p.depth), step, [&](Value d) {
      auto k = add(first, d);
      loop(zero, idx(p.rows), step, [&](Value i) {
        auto row = add(p.row, i);
        transposePackets(
            b, loc, p.width,
            [&](int64_t r) -> Value {
              return b.create<vector::TransferReadOp>(
                  loc, packet, p.lhs, ValueRange{add(k, idx(r)), row},
                  ArrayRef<bool>{true});
            },
            [&](int64_t r, Value tile) {
              auto at = add(base(add(i, idx(r)), p.depth), d);
              auto data = b.create<arith::ExtFOp>(loc, wide, tile);
              b.create<vector::TransferWriteOp>(loc, data, left, ValueRange{at},
                                                ArrayRef<bool>{true});
            });
      });
    });
    loop(zero, idx(p.depth), one, [&](Value d) {
      auto k = add(first, d), at = base(d, p.cols);
      columns(p.cols, [&](Value j) {
        store(right, add(at, j), f32(load(p.rhs, ValueRange{k, add(col, j)})));
      });
    });
  }
  void run() {
    p.space->setAttr("cpu.owner_batch", b.getI64IntegerAttr(p.rows));
    p.space->setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    p.space->removeAttr("cpu.innermost_owner");
    zero = idx(0);
    one = idx(1);
    blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    left = alloc(p.rows * p.depth);
    right = alloc(p.depth * p.cols);
    output = alloc(p.rows * p.cols);
    Value length = b.create<arith::MaxSIOp>(loc, zero, p.dot.getUpperBound());
    auto step = idx(p.depth);
    auto rem = b.create<arith::RemUIOp>(loc, length, step);
    Value full = b.create<arith::SubIOp>(loc, length, rem);
    loop(zero, idx(p.n), idx(p.cols), [&](Value col) {
      columns(p.rows * p.cols, [&](Value at) { store(output, at, blank); });
      loop(zero, full, step, [&](Value d) {
        pack(add(p.origin, d), col);
        b.create<PanelMatmul>(loc, left, right, output, p.rows, p.cols, p.depth,
                              false, false, true);
      });
      // A ragged suffix is a literal increasing-K outer product. Never
      // access either side beyond the interval, even for a zero weight.
      loop(full, length, one, [&](Value d) {
        auto k = add(p.origin, d);
        loop(zero, idx(p.rows), one, [&](Value i) {
          auto x = f32(load(p.lhs, ValueRange{k, add(p.row, i)})),
               at = base(i, p.cols);
          columns(p.cols, [&](Value j) {
            auto y = f32(load(p.rhs, ValueRange{k, add(col, j)})),
                 pos = add(at, j);
            auto prod = b.create<arith::MulFOp>(loc, x, y,
                                                arith::FastMathFlags::contract);
            auto sum =
                b.create<arith::AddFOp>(loc, load(output, ValueRange{pos}),
                                        prod, arith::FastMathFlags::contract);
            store(output, pos, sum);
          });
        });
      });
      loop(zero, idx(p.rows), one, [&](Value i) {
        auto row = add(p.row, i), at = base(i, p.cols);
        columns(p.cols, [&](Value j) {
          auto coords = p.prefix;
          coords.append({row, add(col, j)});
          auto v = load(output, ValueRange{add(at, j)});
          b.create<memref::StoreOp>(
              loc, b.create<arith::TruncFOp>(loc, b.getF16Type(), v), p.result,
              coords);
        });
      });
    });
    p.columns.erase();
  }
};

struct TransposedProducts
    : PassWrapper<TransposedProducts, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TransposedProducts)
  const compiler::TargetProfile *profile;
  explicit TransposedProducts(const compiler::TargetProfile &p) : profile(&p) {}
  void runOnOperation() override {
    auto *machine = profile->services.get<RowMachine>();
    auto *facts = profile->services.get<CallFacts>();
    if (!machine || !facts)
      return;
    getOperation().walk([&](OrderedOwnerSpace space) {
      Product p{space, *facts, *machine};
      if (p.match())
        Emit(p).run();
    });
  }
};
} // namespace
void addTransposedReductions(OpPassManager &pm,
                             const compiler::TargetProfile &profile) {
  pm.addPass(std::make_unique<TransposedProducts>(profile));
}
} // namespace intentdsl::cpu
