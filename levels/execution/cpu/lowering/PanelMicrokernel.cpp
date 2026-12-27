// SPDX-License-Identifier: Apache-2.0
// The fixed-width layout uses a register-blocked outer product.
// The CPU task owns the buffers and all segment boundaries.
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/PreparedPanel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "PanelMoments.h"
#include <limits>

namespace intentdsl::cpu {
using namespace mlir;
using namespace compiler;

static void registerProduct(Pipeline &unit, llvm::StringRef estimator, bool fused) {
  ImplementationContract c;
  c.name = fused ? "private-panel-fma" : "private-panel-ordered";
  c.operation = "cpu.panel_matmul";
  c.symbol = fused ? "panel-outer-product" : "panel-ordered-outer-product";
  c.layout = "distinct output, contiguous row-major private FP32 buffers";
  c.accumulator = "one register group per output packet, optional FP32 row scale before increasing K";
  c.numerical = fused ? "FP32 fused multiply-add only with contraction permission"
                      : "Separate FP32 multiply and add in increasing K order";
  c.estimator = unit.qualify(estimator);
  c.costParameters = {"vector_bits", "vector_registers"};
  c.available = [fused](const TargetProfile &p) -> llvm::Error {
    auto *m = p.services.get<RowMachine>();
    if (!m || (fused ? m->panelProduct : m->orderedPanelProduct).empty() ||
        m->ownerRegisters < 8)
      return llvm::createStringError("unavailable panel register budget");
    return llvm::Error::success();
  };
  TypedContract tc;
  tc.shape.minOperands = 3;
  tc.shape.maxOperands = 5;
  tc.shape.minResults = tc.shape.maxResults = 0;
  tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::Index};
  tc.effects = EffectMask::ReadWrite;
  tc.precondition = [fused](Operation *op, const TargetProfile &) -> llvm::Error {
    auto fn = op->getParentOfType<func::FuncOp>();
    auto mm = dyn_cast<PanelMatmul>(op);
    if (!mm || mm.getTransposeLhs() || mm.getTransposeRhs() || !fn)
      return llvm::createStringError("outer product requires contiguous private panels");
    if (fused && (op->hasAttr("cpu.separate_product") || fn->hasAttr("kir.strict_numerics") ||
                  !intentdsl::kir::permitsContraction(fn)))
      return llvm::createStringError("panel FMA requires contraction permission");
    return llvm::Error::success();
  };
  c.typed = std::move(tc);
  populateTypedContractSummaries(c);
  unit.implementations.push_back(std::move(c));
}

void registerPrivatePanelContract(Pipeline &unit, llvm::StringRef estimator) {
  registerProduct(unit, estimator, true);
  registerProduct(unit, estimator, false);
  ImplementationContract c;
  c.name = "private-panel-moment";
  c.operation = "cpu.panel_moment";
  c.symbol = "packet-normalization";
  c.layout = "disjoint FP32 rows, full strips or aligned inclusive diagonals in a row suffix";
  c.accumulator = "FP32 peak and mass, FP16-rounded payload weights";
  c.numerical = "authorized maxNum and sum trees, approximate exp2 with FTZ";
  c.estimator = unit.qualify(estimator);
  c.costParameters = {"vector_bits", "vector_registers"};
  c.available = [](const TargetProfile &p) -> llvm::Error {
    auto *m = p.services.get<RowMachine>();
    if (!m || m->panelMoment.empty() || !m->vectorPrivateTransfers)
      return llvm::createStringError("unavailable private moment packets");
    return llvm::Error::success();
  };
  TypedContract tc;
  tc.shape.minOperands = tc.shape.maxOperands = 5;
  tc.shape.minResults = tc.shape.maxResults = 0;
  tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::I1};
  tc.effects = EffectMask::ReadWrite;
  tc.precondition = [](Operation *op, const TargetProfile &p) -> llvm::Error {
    auto moment = dyn_cast<PanelMoment>(op);
    auto *machine = p.services.get<RowMachine>();
    int64_t lanes = machine ? machine->vectorBits / 32 : 0;
    if (!moment || failed(moment.verify()) || lanes < 4 || lanes > 16 ||
        !llvm::isPowerOf2_64(lanes) || moment.getWidth() % lanes ||
        int64_t(moment.getWidth()) / lanes >
            (machine->ownerRegisters - 8) / (moment.getDiagonal() ? 3 : 2))
      return llvm::createStringError("incomplete or over-budget normalization packets");
    return llvm::Error::success();
  };
  c.typed = std::move(tc);
  populateTypedContractSummaries(c);
  unit.implementations.push_back(std::move(c));
}

namespace {
// An unscaled FP32 update can spill its partial sums to the same private
// destination between successive K intervals, with no extra rounding.
// Retain the active A strip, one B strip and its output columns in L1.
int64_t residentDepth(PanelMatmul op, int64_t rows, int64_t columns, int64_t cache) {
  int64_t m = op.getM(), n = op.getN(), k = op.getK();
  if (cache <= 0 || !op.getAccumulate() || op.getRowScale() ||
      m / rows < 2 || n / columns < 2 || k < 2 * columns || k <= cache / 4 / n)
    return k;
  int64_t budget = (cache / 16) * 3;
  if (m > budget / columns)
    return k;
  int64_t capacity = (budget - m * columns) / (m + columns);
  for (int64_t d = k; d % 2 == 0 && d / 2 >= columns;) {
    d /= 2;
    if (d <= capacity)
      return d;
  }
  return k;
}

void fixedWidth(PanelMatmul op, int64_t rows, int64_t lanes, int64_t packets, bool fused,
                int64_t cache, int64_t start, int64_t columns) {
  auto loc = op.getLoc();
  OpBuilder b(op);
  auto idx = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto plus = [&](Value a, int64_t offset) -> Value {
    return offset ? b.create<arith::AddIOp>(loc, a, idx(offset)).getResult() : a;
  };
  auto address = [&](Value i, Value j, int64_t pitch) -> Value {
    return b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, i, idx(pitch)), j);
  };
  auto packet = VectorType::get({lanes}, b.getF32Type());
  auto read = [&](Value buffer, Value at) -> Value {
    return b.create<vector::TransferReadOp>(loc, packet, buffer, ValueRange{at},
                                            ArrayRef<bool>{true});
  };
  Value zero = idx(0), one = idx(1), depth = idx(op.getK());
  Value blank = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(packet, b.getF32FloatAttr(0)));
  auto tile = [&](int64_t extent, int64_t step) -> Value {
    auto loop = b.create<scf::ForOp>(loc, zero, idx(extent), idx(step));
    b.setInsertionPointToStart(loop.getBody());
    return loop.getInductionVar();
  };
  Value first = zero, limit = depth, i, j;
  int64_t block = residentDepth(op, rows, packets * lanes, cache);
  if (block < int64_t(op.getK())) {
    first = tile(op.getK(), block);
    first.getParentBlock()->getParentOp()->setAttr(
        "cpu.panel_depth", b.getI64IntegerAttr(block));
    limit = plus(first, block);
    j = plus(tile(columns, packets * lanes), start);
    i = tile(op.getM(), rows);
  } else {
    i = tile(op.getM(), rows);
    j = plus(tile(columns, packets * lanes), start);
  }
  i = plus(i, op.getRowOrigin());
  SmallVector<Value> offsets, seeds;
  Value base = address(i, j, op.getN());
  if (Value column = op.getDstColumn())
    base = address(column, base, op.getM());
  for (int64_t r = 0; r < rows; ++r) {
    Value broadcast;
    if (auto scale = op.getRowScale()) {
      Value a = b.create<memref::LoadOp>(loc, scale, ValueRange{plus(i, r)});
      broadcast = b.create<vector::BroadcastOp>(loc, packet, a);
    }
    for (int64_t p = 0; p < packets; ++p) {
      auto at = plus(base, r * op.getN() + p * lanes);
      offsets.push_back(at);
      Value seed = op.getAccumulate() ? read(op.getDst(), at) : blank;
      if (broadcast)
        seed = b.create<arith::MulFOp>(loc, broadcast, seed);
      seeds.push_back(seed);
    }
  }
  auto dot = b.create<scf::ForOp>(loc, first, limit, one, seeds);
  dot->setAttr(fused ? "cpu.register_panel" : "cpu.ordered_panel",
               b.getDenseI64ArrayAttr({rows, packets, lanes}));
  if (fused)
    dot->setAttr("cpu.register_extent", b.getDenseI64ArrayAttr({
        int64_t(op.getM()), columns, int64_t(op.getK())}));
  b.setInsertionPointToStart(dot.getBody());
  Value k = dot.getInductionVar();
  auto rhs = address(k, j, op.getN());
  SmallVector<Value> right, next;
  for (int64_t p = 0; p < packets; ++p)
    right.push_back(read(op.getRhs(), plus(rhs, p * lanes)));
  auto lhs = address(i, k, op.getK());
  for (int64_t r = 0; r < rows; ++r) {
    Value x = b.create<memref::LoadOp>(loc, op.getLhs(), ValueRange{plus(lhs, r * op.getK())});
    Value broadcast = b.create<vector::BroadcastOp>(loc, packet, x);
    for (int64_t p = 0; p < packets; ++p) {
      Value a = dot.getRegionIterArgs()[r * packets + p];
      if (fused)
        next.push_back(b.create<vector::FMAOp>(loc, broadcast, right[p], a));
      else {
        Value product = b.create<arith::MulFOp>(loc, broadcast, right[p]);
        next.push_back(b.create<arith::AddFOp>(loc, a, product));
      }
    }
  }
  b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(dot);
  for (auto [at, value] : llvm::zip_equal(offsets, dot.getResults()))
    b.create<vector::TransferWriteOp>(loc, value, op.getDst(), ValueRange{at},
                                      ArrayRef<bool>{true});
}

void emitMoment(PanelMoment op, int64_t lanes) {
  OpBuilder b(op);
  auto loc = op.getLoc();
  auto idx = [&](int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); };
  Value zero = idx(0), one = idx(1), width = idx(op.getWidth());
  Value blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  Value present = b.create<arith::ConstantIntOp>(loc, 1, 1);
  Value start = op.getRowOrigin() ? idx(op.getRowOrigin()) : zero;
  auto rows = b.create<scf::ForOp>(loc, start, idx(op.getRowOrigin() + op.getRows()), one);
  rows->setAttr(op.getDiagonal() ? "cpu.diagonal_packet_moment" : "cpu.complete_packet_moment",
                b.getUnitAttr());
  b.setInsertionPointToStart(rows.getBody());
  auto i = rows.getInductionVar();
  auto read = [&](Value x) { return b.create<memref::LoadOp>(loc, x, i).getResult(); };
  auto store = [&](Value x, Value value) {
    b.create<memref::StoreOp>(loc, value, x, i);
  };
  auto exp = [&](Value x) -> Value {
    auto y = b.create<math::Exp2Op>(loc, x, arith::FastMathFlags::afn);
    y->setAttr("denormal-fp-math", b.getStringAttr("preserve-sign"));
    return y;
  };
  Value prior = read(op.getPeak()), scale = read(op.getFactor());
  Value base = b.create<arith::MulIOp>(loc, i, width);
  Value visible, neg;
  if (op.getDiagonal()) {
    Value relative = b.create<arith::SubIOp>(loc, i, start);
    visible = b.create<arith::AddIOp>(loc, relative, one);
    neg = b.create<arith::ConstantOp>(loc,
        b.getF32FloatAttr(-std::numeric_limits<float>::infinity()));
  }
  auto [next, part] = moments::normalize(
      b, loc, op.getScores(), base, op.getWidth(), lanes, b.getF16Type(),
      scale, prior, neg, blank, visible, exp);
  Value alpha = b.create<arith::SelectOp>(
      loc, read(op.getHistory()), exp(b.create<arith::SubFOp>(loc, prior, next)), blank);
  Value old = b.create<arith::MulFOp>(loc, alpha, read(op.getMass()));
  store(op.getPeak(), next);
  store(op.getMass(), b.create<arith::AddFOp>(loc, old, part));
  store(op.getFactor(), alpha);
  store(op.getHistory(), present);
  op.erase();
}

struct PanelKernels : PassWrapper<PanelKernels, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PanelKernels)
  const TargetProfile *profile;
  explicit PanelKernels(const TargetProfile &p) : profile(&p) {}

  void runOnOperation() final {
    auto *m = profile->services.get<RowMachine>();
    if (!m || m->ownerRegisters < 8)
      return;
    SmallVector<PanelMoment> moments;
    getOperation().walk([&](PanelMoment op) { moments.push_back(op); });
    for (auto op : moments) {
      if (auto err = profile->checkImplementationForOp(m->panelMoment, op)) {
        op.emitError() << llvm::toString(std::move(err));
        return signalPassFailure();
      }
      emitMoment(op, m->vectorBits / 32);
    }
    SmallVector<PanelMatmul> ops;
    getOperation().walk([&](PanelMatmul op) { ops.push_back(op); });
    auto *plan = profile->services.get<PreparedPanel>();
    if (plan) {
      // The terminal host has one descriptor per invocation. A mixed
      // geometry, transpose or carry-in stays on the native path.
      if (auto err = profile->checkImplementation(plan->implementation)) {
        llvm::consumeError(std::move(err));
        plan = nullptr;
      }
    }
    DenseSet<Operation *> prepared;
    if (plan)
      getOperation().walk([&](OwnerTasks owner) {
        PanelMatmul first;
        auto match = owner.walk([&](PanelMatmul op) {
          if (!first)
            first = op;
          if (op.getTransposeLhs() || op.getTransposeRhs() || op.getRowScale() ||
              op.getRowOrigin() ||
              op->hasAttr("cpu.separate_product") ||
              (op.getAccumulate() && !plan->canAddPartial(op)) ||
              op.getAccumulate() != first.getAccumulate() ||
              op.getM() != first.getM() || op.getN() != first.getN() ||
              op.getK() != first.getK() ||
              !plan->accepts(op.getM(), op.getN(), op.getK()))
            return WalkResult::interrupt();
          return WalkResult::advance();
        });
        if (first && !match.wasInterrupted())
          prepared.insert(owner);
      });
    for (auto op : ops) {
      if (op.getTransposeLhs() || op.getTransposeRhs())
        continue;
      if ((op.getDstColumn() || op.getRowOrigin()) && m->panelRegisterGroup)
        continue;
      auto fn = op->getParentOfType<func::FuncOp>();
      bool fused = !op->hasAttr("cpu.separate_product") &&
                   !fn->hasAttr("kir.strict_numerics") &&
                   intentdsl::kir::permitsContraction(fn);
      auto contract = fused ? m->panelProduct : m->orderedPanelProduct;
      if (contract.empty())
        continue;
      if (auto err = profile->checkImplementationForOp(contract, op)) {
        op.emitError() << llvm::toString(std::move(err));
        return signalPassFailure();
      }
      if (fused && plan && prepared.contains(op->getParentOfType<OwnerTasks>())) {
        op->setAttr("cpu.prepared_panel",
                    StringAttr::get(op.getContext(), plan->implementation));
        if (op.getAccumulate())
          op->setAttr("cpu.prepared_accumulate", UnitAttr::get(op.getContext()));
        continue;
      }
      int64_t rows = op.getM() % 4 == 0 ? 4 : op.getM() % 2 == 0 ? 2 : 1;
      int64_t lanes = m->vectorBits / 32;
      if (int64_t group = m->panelRegisterGroup) {
        while (group > 1 && op.getN() <= lanes * group / 2)
          group /= 2;
        op->setAttr("cpu.register_panel",
                    DenseI64ArrayAttr::get(op.getContext(), {rows, group}));
        if (!fused)
          op->setAttr("cpu.separate_product", UnitAttr::get(op.getContext()));
        continue;
      }
      auto *tiles = profile->services.get<RegisterPanelTiles>();
      if (tiles && tiles->exact) {
        const auto [r, p] = tiles->choices.front();
        if (!fused || op.getRowScale() || lanes < 4 || op.getM() % r ||
            op.getN() % (p * lanes) || op.getK() < tiles->minimumDepth ||
            r * p + p + tiles->scratchRegisters > m->ownerRegisters) {
          op.emitError("requested register tile cannot cover the inline panel under its contract");
          return signalPassFailure();
        }
      }
      while (lanes >= 4 && op.getN() % lanes)
        lanes /= 2;
      if (lanes < 4)
        continue;
      int64_t packets = op.getN() % (2 * lanes) == 0 && 2 * rows + 4 <= m->ownerRegisters ? 2 : 1;
      // Two RHS packets, one broadcast, and room for conversion and
      // address temporaries in addition to the live accumulators.
      if (fused && lanes >= 16 && packets == 2 && op.getM() % 8 == 0 &&
          op.getK() >= 32 && m->ownerRegisters >= 24)
        rows = 8;
      // Keep 16 live sums, but balance vector loads and scalar broadcasts
      // (4 + 4 instead of 2 + 8) for long additive outer products. Reserve
      // four RHS registers and four temporaries. On wide, short panels
      // retain the thinner RHS strip for the private L1 depth partition.
      if (!tiles && rows == 8 && op.getAccumulate() && !op.getRowScale() &&
          op.getM() >= op.getN() && op.getN() % (4 * lanes) == 0 &&
          op.getK() >= 8 * lanes && m->ownerRegisters >= 16 + 4 + 4) {
        rows = 4;
        packets = 4;
      }
      if (tiles && fused && !op.getRowScale() && lanes == m->vectorBits / 32 &&
          op.getK() >= tiles->minimumDepth) {
        // Prefer an exact register shape before splitting the last strip.
        for (bool whole : {true, false}) {
          auto best = llvm::find_if(tiles->choices, [&](auto tile) {
            auto [r, p] = tile;
            return op.getM() % r == 0 && op.getN() >= p * lanes &&
                   (!whole || op.getN() % (p * lanes) == 0) &&
                   r * p + p + tiles->scratchRegisters <= m->ownerRegisters;
          });
          if (best != tiles->choices.end()) {
            rows = best->rows;
            packets = best->packets;
            break;
          }
        }
      }
      int64_t cache = profile->features.count("block_private_depth") ? m->l1CacheBytes : 0;
      // Specialize the last complete SIMD packets separately. All indices,
      // including the offset into a projected output, retain the original
      // row pitch. The two calls have disjoint destinations and identical
      // accumulation order for each element.
      int64_t n = op.getN(), tail = n % (packets * lanes);
      fixedWidth(op, rows, lanes, packets, fused, cache, 0, n - tail);
      if (tail)
        fixedWidth(op, rows, lanes, tail / lanes, fused, cache, n - tail, tail);
      op.erase();
    }
  }
};
} // namespace

void addPanelMatmulKernels(OpPassManager &pm, const TargetProfile &p) {
  pm.addPass(std::make_unique<PanelKernels>(p));
}
} // namespace intentdsl::cpu
