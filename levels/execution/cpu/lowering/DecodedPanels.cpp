// SPDX-License-Identifier: Apache-2.0
// Group complete, independently computed columns before invoking a typed
// transposed contraction. The decoder is the original SSA slice.
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
struct ColumnPanel {
  func::FuncOp fn;
  Operation &space;
  const RowMachine &target;
  const CallFacts &facts;
  scf::ForOp fill, rows;
  memref::AllocaOp storage;
  memref::StoreOp assign;
  Value lhs, output;
  Operation *convert = nullptr;
  int64_t mr = 0, nr = 0, m = 0, n = 0, k = 0;

  std::optional<int64_t> alias(Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  }

  bool complete(Value view, int64_t height, int64_t width) {
    auto type = dyn_cast<MemRefType>(view.getType());
    if (!isa<BlockArgument>(view) || !type || type.getRank() != 2 || !type.getElementType().isBF16())
      return false;
    return dimOfCpuView(fn, view, "cpu.shape", 0) == height &&
           dimOfCpuView(fn, view, "cpu.shape", 1) == width &&
           dimOfCpuView(fn, view, "cpu.strides", 0) == width &&
           dimOfCpuView(fn, view, "cpu.strides", 1) == 1;
  }

  // Check each original scalar recurrence, including its initial value
  // and postprocessing. A decoded column alone cannot authorize a new dot.
  bool dot(scf::ForOp fold, Value col) {
    auto plain = [](Operation *op) {
      return !op->hasAttr("denormal-fp-math") && !op->hasAttr("denormal-fp-math-f32");
    };
    auto legal = [&](Operation *op) {
      using FM = arith::FastMathFlags;
      return plain(op) && kir::hasFastMath(op, FM::contract) && kir::hasFastMath(op, FM::reassoc) &&
             kir::permitsBf16Dot(op);
    };
    if (!fold->hasAttrOfType<UnitAttr>("kir.contract_fold") || !plain(fold) ||
        getConstantIntValue(fold.getLowerBound()) != 0 ||
        getConstantIntValue(fold.getUpperBound()) != k || getConstantIntValue(fold.getStep()) != 1 ||
        getConstantIntValue(rows.getStep()) != fold.getNumResults() || !fold.getNumResults() ||
        m % fold.getNumResults())
      return false;
    Value iv = fold.getInductionVar();
    for (unsigned i = 0; i < fold.getNumResults(); ++i) {
      auto sum = fold.getBody()->getTerminator()->getOperand(i).getDefiningOp<arith::AddFOp>();
      if (!sum || sum.getLhs() != fold.getRegionIterArgs()[i] ||
          !matchPattern(fold.getInitArgs()[i], m_PosZeroFloat()) || !sum.getType().isF32() ||
          !legal(sum))
        return false;
      auto mul = sum.getRhs().getDefiningOp<arith::MulFOp>();
      if (!mul || !legal(mul))
        return false;
      auto load = [&](Value v) -> memref::LoadOp {
        auto ext = v.getDefiningOp<arith::ExtFOp>();
        if (!ext || !ext.getIn().getType().isBF16() || !plain(ext))
          return {};
        return ext.getIn().getDefiningOp<memref::LoadOp>();
      };
      auto a = load(mul.getLhs()), b = load(mul.getRhs());
      if (!a || !b)
        return false;
      if (a.getMemRef() == storage)
        std::swap(a, b);
      if (b.getMemRef() != storage || b.getIndices().size() != 1 || b.getIndices()[0] != iv ||
          a.getIndices().size() != 2 || a.getIndices()[1] != iv || (lhs && a.getMemRef() != lhs))
        return false;
      lhs = a.getMemRef();
      Value row = a.getIndices()[0];
      if (!i) {
        if (row != rows.getInductionVar())
          return false;
      } else {
        auto add = row.getDefiningOp<arith::AddIOp>();
        if (!add || add.getLhs() != rows.getInductionVar() || getConstantIntValue(add.getRhs()) != i)
          return false;
      }
      auto result = fold->getResult(i);
      if (!result.hasOneUse())
        return false;
      auto *cast = *result.getUsers().begin();
      if (!isa<arith::TruncFOp>(cast) || !cast->getResult(0).getType().isBF16() || !cast->hasOneUse() ||
          (convert && convert->getAttrs() != cast->getAttrs()))
        return false;
      convert = cast;
      auto store = dyn_cast<memref::StoreOp>(*cast->getUsers().begin());
      if (!store || store->getBlock() != rows.getBody() || store.getMemRef() != output ||
          !llvm::equal(store.getIndices(), SmallVector<Value>{row, col}))
        return false;
    }
    return complete(lhs, m, k) &&
           llvm::range_size(rows.getBody()->getOps<memref::StoreOp>()) == fold.getNumResults();
  }

  bool match() {
    auto &body = space.getRegion(0).front();
    auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
    auto group = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    auto count = space.getAttrOfType<IntegerAttr>("cpu.owners");
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!grain || !count || !group || group.getInt() <= 0 || !axes || axes.size() != 1 ||
        axes[0] != 1 || grain.getInt() < 16 || body.getNumArguments() != 1 ||
        space.getNumOperands() != 1 || space.hasAttr("cpu.owner_pitch") ||
        space.hasAttr("cpu.explicit_owner_group") || space.hasAttr("cpu.column_partitions") ||
        space.hasAttr("cpu.task_owner_span") || !kir::permitsContraction(fn) ||
        target.privatePanelBytes <= 0)
      return false;
    auto loops = llvm::to_vector(body.getOps<scf::ForOp>());
    auto alloc = body.getOps<memref::AllocaOp>();
    if (!llvm::hasSingleElement(alloc) || loops.size() != 2)
      return false;
    storage = *alloc.begin();
    fill = loops[0];
    rows = loops[1];
    output = space.getOperand(0);
    auto dst = alias(output);
    n = count.getInt();
    k = getConstantIntValue(fill.getUpperBound()).value_or(0);
    m = getConstantIntValue(rows.getUpperBound()).value_or(0);
    if (!storage->hasAttr("cpu.packed_column") || !storage.getType().getElementType().isBF16() ||
        !storage.getType().hasStaticShape() || storage.getType().getRank() != 1 ||
        !storage.getType().getLayout().isIdentity() || storage.getType().getDimSize(0) < k || !dst ||
        *dst < 0 || m < 64 || n < 16 || k < 64 || k % 32 || !complete(output, m, n) ||
        fill.getNumResults() || rows.getNumResults() ||
        getConstantIntValue(fill.getLowerBound()) != 0 || getConstantIntValue(fill.getStep()) != 1 ||
        getConstantIntValue(rows.getLowerBound()) != 0 ||
        !llvm::hasSingleElement(fill.getBody()->getOps<memref::StoreOp>()) ||
        !llvm::hasSingleElement(rows.getBody()->getOps<scf::ForOp>()))
      return false;
    assign = *fill.getBody()->getOps<memref::StoreOp>().begin();
    auto fold = *rows.getBody()->getOps<scf::ForOp>().begin();
    if (llvm::any_of(storage->getUsers(),
                     [&](Operation *op) {
                       return op != assign && !(isa<memref::LoadOp>(op) && fold->isProperAncestor(op));
                     }) ||
        assign.getMemRef() != storage || assign.getIndices().size() != 1 ||
        assign.getIndices()[0] != fill.getInductionVar() || !dot(fold, body.getArgument(0)))
      return false;
    // An effect outside the recognized writes could be observable after
    // interchanging the decoding and output loops.
    if (body.walk([&](Operation *op) {
              if (op == storage || op == fill || op == rows || op == fold || op == assign ||
                  op->hasTrait<OpTrait::IsTerminator>())
                return WalkResult::advance();
              if (auto read = dyn_cast<memref::LoadOp>(op)) {
                if (read.getMemRef() == storage)
                  return fold->isProperAncestor(read) ? WalkResult::advance() : WalkResult::interrupt();
                auto group = alias(read.getMemRef());
                return group && *group >= 0 && *group != *dst &&
                               (fold->isProperAncestor(read) || fill->isProperAncestor(read))
                           ? WalkResult::advance()
                           : WalkResult::interrupt();
              }
              if (auto write = dyn_cast<memref::StoreOp>(op))
                return write->getBlock() == rows.getBody() ? WalkResult::advance()
                                                           : WalkResult::interrupt();
              return !op->getNumRegions() && isMemoryEffectFree(op) &&
                             (op->getBlock() != &body || isa<arith::ConstantOp>(op))
                         ? WalkResult::advance()
                         : WalkResult::interrupt();
            })
            .wasInterrupted())
      return false;
    // Account for both the decoded row major panel and the local engine's
    // packed copy, plus the FP32 destination. One panel stays within a task.
    int64_t budget = target.privatePanelBytes;
    if (target.ownerStackBytes > 0)
      budget = std::min(budget, target.ownerStackBytes);
    for (int64_t cols : {64, 32, 16}) {
      if (cols % group.getInt() || n % cols || grain.getInt() % cols || n / cols < facts.participants)
        continue;
      for (int64_t height : {256, 128, 64}) {
        if (height % fold.getNumResults() || m % height || k > budget / 4 / cols - height ||
            k > (target.l2CacheBytes - 4 * cols * height) / (4 * cols + 2 * height))
          continue;
        nr = cols;
        mr = height;
        return true;
      }
    }
    return false;
  }

  // Keep the outer column panel and the output conversion identical in
  // the two local implementations. The ordinary reduction deliberately
  // reuses the existing member vectorizer (and its numerical checks).
  void emitVectorProduct(OpBuilder &b, Value right, Value result, Value first) {
    OpBuilder::InsertionGuard guard(b);
    Location loc = rows.getLoc();
    auto idx = [&](int64_t x) -> Value { return b.create<arith::ConstantIndexOp>(loc, x); };
    auto zero = idx(0), one = idx(1);
    auto seed = b.create<arith::ConstantFloatOp>(loc, APFloat(0.f), b.getF32Type());
    auto orig = *rows.getBody()->getOps<scf::ForOp>().begin();
    auto step = orig.getNumResults();
    auto row = b.create<scf::ForOp>(loc, zero, idx(mr), idx(step));
    b.setInsertionPointToStart(row.getBody());
    auto col = b.create<scf::ForOp>(loc, zero, idx(nr), one);
    b.setInsertionPointToStart(col.getBody());
    SmallVector<Value> inputs, destinations;
    for (unsigned i = 0; i < step; ++i) {
      Value dst = b.create<arith::AddIOp>(loc, row.getInductionVar(), idx(i));
      destinations.push_back(dst);
      inputs.push_back(b.create<arith::AddIOp>(loc, first, dst));
    }
    auto fold = b.create<scf::ForOp>(loc, zero, idx(k), one, SmallVector<Value>(step, seed));
    fold->setAttr("kir.contract_fold", b.getUnitAttr());
    b.setInsertionPointToStart(fold.getBody());
    auto widen = [&](Value view, Value r) -> Value {
      auto value = b.create<memref::LoadOp>(loc, view, ValueRange{r, fold.getInductionVar()});
      return b.create<arith::ExtFOp>(loc, b.getF32Type(), value, arith::FastMathFlagsAttr());
    };
    auto rhs = widen(right, col.getInductionVar());
    auto flags = arith::FastMathFlags::contract | arith::FastMathFlags::reassoc;
    SmallVector<Value> next;
    for (unsigned i = 0; i < step; ++i) {
      auto term = b.create<arith::MulFOp>(loc, widen(lhs, inputs[i]), rhs, flags);
      next.push_back(b.create<arith::AddFOp>(loc, fold.getRegionIterArgs()[i], term, flags));
    }
    b.create<scf::YieldOp>(loc, next);
    b.setInsertionPointAfter(fold);
    for (unsigned i = 0; i < step; ++i)
      b.create<memref::StoreOp>(loc, fold->getResult(i), result,
                                ValueRange{destinations[i], col.getInductionVar()});
  }

  void emit(bool reuse, bool matrix) {
    auto loc = space.getLoc();
    auto &body = space.getRegion(0).front();
    auto owner = body.getArgument(0);
    OpBuilder b(rows);
    auto idx = [&](int64_t n) -> Value { return b.create<arith::ConstantIndexOp>(loc, n); };
    auto zero = idx(0), one = idx(1);
    auto alloc = [&](int64_t h, int64_t w, Type type) -> Value {
      return b.create<memref::AllocaOp>(loc, MemRefType::get({h, w}, type), b.getI64IntegerAttr(64));
    };
    auto bf = b.getBF16Type(), fp = b.getF32Type();
    Value right = alloc(nr, k, bf), result = alloc(mr, nr, fp);
    auto columns = b.create<scf::ForOp>(loc, zero, idx(nr), one);
    b.setInsertionPointToStart(columns.getBody());
    Value j = columns.getInductionVar();
    Value pos = b.create<arith::AddIOp>(loc, owner, j);
    owner.replaceUsesWithIf(pos, [&](OpOperand &u) { return fill->isProperAncestor(u.getOwner()); });
    fill->moveBefore(columns.getBody()->getTerminator());
    b.setInsertionPoint(assign);
    b.create<memref::StoreOp>(loc, assign.getValue(), right, ValueRange{j, fill.getInductionVar()});
    assign.erase();
    b.setInsertionPoint(rows);
    auto panels = b.create<scf::ForOp>(loc, zero, idx(m), idx(mr));
    b.setInsertionPointToStart(panels.getBody());
    Value first = panels.getInductionVar();
    if (!reuse)
      columns->moveBefore(panels.getBody(), panels.getBody()->begin());
    b.setInsertionPoint(panels.getBody()->getTerminator());
    if (matrix) {
      auto read = [&](Value view, int64_t height, Value row) -> Value {
        return b.create<vector::TransferReadOp>(loc, VectorType::get({height, k}, bf), view,
                                                ValueRange{row, zero}, ArrayRef<bool>{true, true});
      };
      Value x = read(lhs, mr, first), y = read(right, nr, zero);
      auto out = VectorType::get({mr, nr}, fp);
      Value empty = b.create<arith::ConstantOp>(loc, b.getZeroAttr(out));
      auto i = b.getAffineDimExpr(0), ncol = b.getAffineDimExpr(1), d = b.getAffineDimExpr(2);
      using It = vector::IteratorType;
      auto product = b.create<vector::ContractionOp>(
          loc, x, y, empty, ArrayRef<ArrayRef<AffineExpr>>{{i, d}, {ncol, d}, {i, ncol}},
          ArrayRef<It>{It::parallel, It::parallel, It::reduction});
      product->setAttr("intent.implementation", b.getStringAttr(target.foldBF16));
      product->setAttr("cpu.ordered_panel", b.getUnitAttr());
      product->setAttr(
          "fastmath", arith::FastMathFlagsAttr::get(b.getContext(), arith::FastMathFlags::contract |
                                                                        arith::FastMathFlags::reassoc));
      b.create<vector::TransferWriteOp>(loc, product.getResult(), result, ValueRange{zero, zero},
                                        ArrayRef<bool>{true, true});
    } else {
      emitVectorProduct(b, right, result, first);
    }
    auto row = b.create<scf::ForOp>(loc, zero, idx(mr), one);
    b.setInsertionPointToStart(row.getBody());
    auto dstRow = b.create<arith::AddIOp>(loc, first, row.getInductionVar());
    auto col = b.create<scf::ForOp>(loc, zero, idx(nr), one);
    b.setInsertionPointToStart(col.getBody());
    auto dstCol = b.create<arith::AddIOp>(loc, owner, col.getInductionVar());
    auto value =
        b.create<memref::LoadOp>(loc, result, ValueRange{row.getInductionVar(), col.getInductionVar()});
    IRMapping mapping;
    mapping.map(convert->getOperand(0), value);
    b.create<memref::StoreOp>(loc, b.clone(*convert, mapping)->getResult(0), output,
                              ValueRange{dstRow, dstCol});
    rows.erase();
    storage.erase();
    space.setAttr("cpu.owner_batch", b.getI64IntegerAttr(nr));
    space.setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    space.setAttr(matrix ? "cpu.decoded_panel" : "cpu.decoded_vectors",
                  b.getDenseI64ArrayAttr({mr, nr, k}));
  }
};

struct DecodedPanels : PassWrapper<DecodedPanels, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DecodedPanels)
  const RowMachine &target;
  const CallFacts &facts;
  bool reuse, matrix, required;
  DecodedPanels(const RowMachine &target, const CallFacts &facts, bool reuse, bool matrix,
                bool required)
      : target(target), facts(facts), reuse(reuse), matrix(matrix), required(required) {}
  void runOnOperation() override {
    bool applied = false;
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      auto &space = fn.front().front().getRegion(0).front().front();
      ColumnPanel panel{fn, space, target, facts};
      if (panel.match()) {
        panel.emit(reuse, matrix);
        applied = true;
      }
    }
    if (required && !applied) {
      getOperation().emitError("no eligible complete decoded panel for the requested product");
      signalPassFailure();
    }
  }
};
} // namespace
llvm::Error addDecodedPanels(OpPassManager &pm, const compiler::TargetProfile &p) {
  auto *target = p.services.get<RowMachine>();
  auto *facts = p.services.get<CallFacts>();
  bool required = p.features.count("require-decoded-panels");
  if (!target || !facts || !p.features.count("decoded-panels") || target->foldBF16.empty()) {
    if (required)
      return llvm::createStringError("target lacks the requested decoded panel contract");
    return llvm::Error::success();
  }
  if (auto err = p.checkImplementation(target->foldBF16)) {
    if (required)
      return err;
    llvm::consumeError(std::move(err));
    return llvm::Error::success();
  }
  pm.addPass(std::make_unique<DecodedPanels>(*target, *facts, p.features.count("reuse-decoded-columns"),
                                             p.features.count("decoded-brgemm"),
                                             required));
  return llvm::Error::success();
}
} // namespace intentdsl::cpu
