#include "intentdsl/Compiler/Resources.h"
#include "intentdsl/levels/algorithm/kir/ir/ContractionShape.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

namespace intentdsl::cpu {
mlir::LogicalResult ProjectionRow::verify() {
  using namespace mlir;
  auto src = getElementTypeOrSelf(getSource());
  auto dst = getElementTypeOrSelf(getDestination());
  for (Value v : {getSource(), getFirst(), getSecond(), getDestination()})
    if (cast<MemRefType>(v.getType()).getRank() != 2)
      return emitOpError("expected rank-two matrices");
  if ((!src.isF16() && !src.isBF16()) || src != getElementTypeOrSelf(getFirst()) ||
      src != getElementTypeOrSelf(getSecond()) ||
      !(dst.isF16() || dst.isBF16() || dst.isF32()))
    return emitOpError("expected matching half inputs and a floating point output");
  return success();
}
} // namespace intentdsl::cpu

namespace intentdsl::cpu_pipeline {
using namespace mlir;
namespace {
// Recognition of compatible accesses and numeric policies belongs to KIR.
// The CPU choice is whether the two accumulators share a K traversal.
struct ShareInput : PassWrapper<ShareInput, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ShareInput)
  void runOnOperation() final {
    getOperation().walk([](kir::MatrixCombine op) {
      op->setAttr("cpu.shared_input", UnitAttr::get(op.getContext()));
    });
  }
};

struct FormPairedRows : PassWrapper<FormPairedRows, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormPairedRows)
  const CallFacts *facts;
  const cpu::RowMachine *machine;
  explicit FormPairedRows(const compiler::TargetProfile &p)
      : facts(p.services.get<CallFacts>()), machine(p.services.get<cpu::RowMachine>()) {}

  LogicalResult lower(func::FuncOp fn, cpu::MatrixDomain domain,
                      cpu::MatrixCombine pair) {
    if (!facts || !machine || machine->vectorBits < 32)
      return pair.emitOpError("requires bound CPU vector capabilities");
    if (failed(kir::verifyMatrix(fn, "cpu", true)))
      return failure();
    auto a = pair.getFirst().getDefiningOp<cpu::MatrixContract>();
    auto b = pair.getSecond().getDefiningOp<cpu::MatrixContract>();
    if (!a || !b || a.getLhsK() != 1 || a.getRhsK() != 0)
      return pair.emitOpError("expected two row by column contractions");
    Value dst = domain.getOutput();
    auto geometry = kir::contractionShape(*a, dst, *facts);
    if (!geometry)
      return pair.emitOpError(llvm::toString(geometry.takeError()));
    auto other = kir::contractionShape(*b, dst, *facts);
    if (!other)
      return pair.emitOpError(llvm::toString(other.takeError()));
    if (geometry->k != other->k || geometry->n != other->n || geometry->n <= 0)
      return pair.emitOpError("incompatible projection extents");
    OpBuilder builder(domain);
    auto loc = pair.getLoc();
    auto owner = builder.create<cpu::OrderedOwnerSpace>(
        loc, ValueRange{dst}, ArrayRef<int64_t>{0});
    auto &body = owner->getRegion(0).emplaceBlock();
    Value row = body.addArgument(builder.getIndexType(), loc);
    builder.setInsertionPointToStart(&body);
    auto flags = a->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
    auto projection = builder.create<cpu::ProjectionRow>(
        loc, a.getLhs(), a.getRhs(), b.getRhs(), dst, row, pair.getPositiveLhs(),
        pair.getProduct(), pair->hasAttr("cpu.shared_input"),
        flags && bitEnumContainsAny(flags.getValue(), arith::FastMathFlags::contract));
    // verifyMatrix proves equal flags and denormal modes for both terms.
    // FMA alone does not permit folding different K positions into lanes.
    if (projection.getContract() && !fn->hasAttr("kir.strict_numerics") &&
        bitEnumContainsAny(flags.getValue(), arith::FastMathFlags::reassoc))
      projection->setAttr("cpu.reassoc_dot", builder.getUnitAttr());
    builder.create<cpu::end>(loc);
    domain.erase();
    return success();
  }

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || fn.front().empty()) continue;
      auto domain = dyn_cast<cpu::MatrixDomain>(fn.front().front());
      if (!domain) continue;
      auto pairs = domain.getBody().front().getOps<cpu::MatrixCombine>();
      if (!pairs.empty() && failed(lower(fn, domain, *pairs.begin())))
        return signalPassFailure();
    }
  }
};

// A pair of large projections can reuse the same private product ABI as
// single contractions. Keep the two sums live across K slabs, then apply
// the original epilogue once. Only preparation of the left slab is shared.
struct PairedPanels {
  cpu::ProjectionRow pair;
  cpu::OrderedOwnerSpace space;
  const CallFacts &facts;
  const cpu::RowMachine &machine;
  int64_t lanes, m, n, k;
  int64_t mr = 0, nr = 0, kr = 0;

  bool fits(int64_t grain) {
    auto fn = pair->getParentOfType<func::FuncOp>();
    if (!machine.vectorPrivateTransfers || !machine.privatePanelBytes ||
        machine.panelProduct.empty() || lanes < 4 || lanes > 16 ||
        !llvm::isPowerOf2_64(lanes) || !pair.getContract() ||
        !pair->hasAttrOfType<UnitAttr>("cpu.reassoc_dot") ||
        !kir::permitsContraction(fn) || n < 16 * lanes || k < 128)
      return false;
    int64_t publication = -1;
    for (Value v : {pair.getDestination(), pair.getSource(), pair.getFirst(), pair.getSecond()}) {
      auto arg = dyn_cast<BlockArgument>(v);
      if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size())
        return false;
      auto *meta = facts.arguments[arg.getArgNumber()].getAsObject();
      auto *pitch = meta ? meta->getArray("strides") : nullptr;
      auto *shape = facts.shapeOf(v);
      if (!pitch || !shape || pitch->size() != 2 || (*pitch)[1].getAsInteger() != 1 ||
          (*pitch)[0].getAsInteger().value_or(0) < (*shape)[1].getAsInteger().value_or(0))
        return false;
      auto alias = meta->getInteger("alias_group").value_or(-1);
      if (alias < 0 || alias == publication) return false;
      if (v == pair.getDestination()) publication = alias;
    }
    // One activation, one reusable RHS and two disjoint FP32 accumulators.
    // Bound row ownership by the chosen grain and leave all workers work.
    for (int64_t rows : {256, 128, 64, 32}) {
      if (grain % rows || m % rows || m / rows < machine.workers) continue;
      for (int64_t columns : {128, 64}) {
        if (n % columns) continue;
        for (int64_t depth : {256, 128, 64}) {
          auto bytes = 4 * ((rows + columns) * depth + 2 * rows * columns);
          if (k % depth || bytes > machine.privatePanelBytes ||
              (machine.ownerStackBytes && bytes > machine.ownerStackBytes - 1024))
            continue;
          mr = rows;
          nr = columns;
          kr = depth;
          return true;
        }
      }
    }
    return false;
  }

  void emit() {
    OpBuilder b(pair);
    Location loc = pair.getLoc();
    auto idx = [&](int64_t n) -> Value { return b.create<arith::ConstantIndexOp>(loc, n); };
    auto add = [&](Value x, Value y) -> Value { return b.create<arith::AddIOp>(loc, x, y); };
    auto loop = [&](int64_t length, int64_t step, auto body) {
      auto l = b.create<scf::ForOp>(loc, idx(0), idx(length), idx(step));
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(l.getBody());
      body(l.getInductionVar());
    };
    auto buffer = [&](int64_t length) -> Value {
      return b.create<memref::AllocaOp>(loc, MemRefType::get({length}, b.getF32Type()));
    };
    auto vector = [&](Type ty) { return VectorType::get({lanes}, ty); };
    auto fp = vector(b.getF32Type());
    Value blank = b.create<arith::ConstantOp>(loc, b.getZeroAttr(fp));
    auto read = [&](Value from, Value offset) -> Value {
      return b.create<vector::TransferReadOp>(loc, fp, from, ValueRange{offset}, ArrayRef<bool>{true});
    };
    auto write = [&](Value to, Value offset, Value packet) {
      b.create<vector::TransferWriteOp>(loc, packet, to, ValueRange{offset}, ArrayRef<bool>{true});
    };
    auto pack = [&](Value src, Value row, Value col, Value target, int64_t rows, int64_t cols) {
      loop(rows, 1, [&](Value i) {
        Value r = add(row, i);
        Value pos = b.create<arith::MulIOp>(loc, i, idx(cols));
        loop(cols, lanes, [&](Value j) {
          Value pack = b.create<vector::TransferReadOp>(
              loc, vector(getElementTypeOrSelf(src)), src, ValueRange{r, add(col, j)},
              ArrayRef<bool>{true});
          write(target, add(pos, j), b.create<arith::ExtFOp>(loc, fp, pack));
        });
      });
    };
    space->setAttr("cpu.owner_batch", b.getI64IntegerAttr(mr));
    space->setAttr("cpu.explicit_owner_group", b.getUnitAttr());
    space->setAttr("cpu.paired_panel", b.getDenseI64ArrayAttr({mr, nr, kr}));
    Value left = buffer(mr * kr), right = buffer(kr * nr);
    Value first = buffer(mr * nr), second = buffer(mr * nr);
    loop(n, nr, [&](Value col) {
      loop(mr * nr, lanes, [&](Value pos) {
        write(first, pos, blank);
        write(second, pos, blank);
      });
      auto sweep = [&](Value rhs, Value dst, bool both) {
        loop(k, kr, [&](Value depth) {
          pack(pair.getSource(), pair.getRow(), depth, left, mr, kr);
          auto product = [&](Value from, Value to) {
            pack(from, depth, col, right, kr, nr);
            auto mm = b.create<cpu::PanelMatmul>(loc, left, right, to, mr, nr, kr, false, false, true);
            // Eligibility above required both source products to permit regrouping.
            mm->setAttr("cpu.reassoc_dot", b.getUnitAttr());
          };
          product(rhs, dst);
          if (both) product(pair.getSecond(), second);
        });
      };
      sweep(pair.getFirst(), first, pair.getShared());
      if (!pair.getShared()) sweep(pair.getSecond(), second, false);
      loop(mr, 1, [&](Value i) {
        Value row = add(pair.getRow(), i);
        Value base = b.create<arith::MulIOp>(loc, i, idx(nr));
        loop(nr, lanes, [&](Value j) {
          Value at = add(base, j);
          auto out = finish(b, loc, pair, read(first, at), read(second, at), blank);
          b.create<vector::TransferWriteOp>(loc, out, pair.getDestination(),
                                           ValueRange{row, add(col, j)}, ArrayRef<bool>{true});
        });
      });
    });
    pair.erase();
  }

  static Value finish(OpBuilder &b, Location loc, cpu::ProjectionRow pair,
                      Value first, Value second, Value zero) {
    if (pair.getPositiveLhs()) {
      // maximum(x, +0) propagates NaN and maps either signed zero to +0.
      Value nonpositive = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLE, first, zero);
      first = b.create<arith::SelectOp>(loc, nonpositive, zero, first);
    }
    Value out = pair.getProduct() ? Value(b.create<arith::MulFOp>(loc, first, second))
                                  : Value(b.create<arith::AddFOp>(loc, first, second));
    auto elem = getElementTypeOrSelf(pair.getDestination());
    if (!elem.isF32())
      out = b.create<arith::TruncFOp>(loc, cast<VectorType>(out.getType()).clone(elem), out);
    return out;
  }
};

struct VectorizeProjections : PassWrapper<VectorizeProjections, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorizeProjections)
  const CallFacts *facts;
  const cpu::RowMachine *machine;
  explicit VectorizeProjections(const compiler::TargetProfile &p)
      : facts(p.services.get<CallFacts>()), machine(p.services.get<cpu::RowMachine>()) {}

  LogicalResult lower(cpu::ProjectionRow pair) {
    auto dim = [&](Value operand, unsigned axis) -> int64_t {
      auto *shape = facts ? facts->shapeOf(operand) : nullptr;
      return shape && shape->size() == 2 ? (*shape)[axis].getAsInteger().value_or(-1) : -1;
    };
    Value row = pair.getRow(), dst = pair.getDestination();
    const int64_t n = dim(dst, 1), kSize = dim(pair.getSource(), 1);
    if (!machine || machine->vectorBits < 32 || n <= 0 || kSize < 0 ||
        dim(dst, 0) != dim(pair.getSource(), 0) ||
        dim(pair.getFirst(), 0) != kSize || dim(pair.getSecond(), 0) != kSize ||
        dim(pair.getFirst(), 1) != n || dim(pair.getSecond(), 1) != n)
      return pair.emitOpError("incompatible bound projection matrices");
    int64_t width = llvm::bit_floor<uint64_t>(std::min(n, machine->vectorBits / 32));
    // A packet carries two FP32 sums. Reserve registers for the source,
    // widened right operands, and loop control. A final short packet has
    // masked transfers and uses the very same arithmetic.
    int64_t packets = std::clamp<int64_t>(machine->ownerRegisters / 8, 1, 2);
    while (packets > 1 && n % (packets * width))
      --packets;
    OpBuilder builder(pair);
    auto loc = pair.getLoc();
    auto index = [&](int64_t i) -> Value { return builder.create<arith::ConstantIndexOp>(loc, i); };
    auto space = pair->getParentOfType<cpu::OrderedOwnerSpace>();
    if (!space || space.getBody().front().getNumArguments() != 1 ||
        row != space.getBody().front().getArgument(0))
      return pair.emitOpError("projection needs one exclusive output row axis");
    auto grain = space->getAttrOfType<IntegerAttr>("cpu.grain");
    auto m = dim(dst, 0);
    PairedPanels panels{pair, space, *facts, *machine, width, m, n, kSize};
    if (grain && panels.fits(grain.getInt())) {
      panels.emit();
      return success();
    }
    // A register block uses two accumulators for each (row, packet).
    // Keep the grouping identical in the fused and independent schedules.
    int64_t rows = 1;
    for (int64_t r : {8, 4, 2}) {
      int64_t registers = 2 * r * packets + r + 2 * packets + 2;
      if (registers <= machine->ownerRegisters && m >= r * machine->workers &&
          m % r == 0 && grain && grain.getInt() % r == 0) {
        rows = r;
        break;
      }
    }
    // Across a large strided RHS, revisiting K for every register row
    // block streams through the same pages and repeats the widening.
    // Assign a complete group to one worker and prepare each right tile
    // once. The two K traversals in the independent schedule stay separate.
    const int64_t tile = width * packets;
    int64_t group = rows;
    if (machine->vectorPrivateTransfers && grain && kSize > 0 &&
        kSize <= machine->privatePanelBytes / (2 * tile * 4) &&
        n >= 8 * tile && n % tile == 0) {
      for (int64_t r = 32 * rows; r >= 4 * rows; r /= 2)
        if (m >= r * machine->workers && m % r == 0 && grain.getInt() % r == 0) {
          group = r;
          break;
        }
    }
    if (group > 1) {
      space->setAttr("cpu.owner_batch", builder.getI64IntegerAttr(group));
      space->setAttr("cpu.explicit_owner_group", builder.getUnitAttr());
    }
    auto floats = VectorType::get({width}, builder.getF32Type());
    Value zero = builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(floats));
    Value start = index(0), one = index(1), depth = index(kSize);
    Value firstRhs = pair.getFirst(), secondRhs = pair.getSecond();
    if (group > rows) {
      auto storage = MemRefType::get({kSize, tile}, builder.getF32Type());
      firstRhs = builder.create<memref::AllocaOp>(loc, storage);
      secondRhs = builder.create<memref::AllocaOp>(loc, storage);
    }
    auto cols = builder.create<scf::ForOp>(loc, start, index(n), index(tile));
    builder.setInsertionPointToStart(cols.getBody());
    SmallVector<Value> columns;
    for (int64_t p = 0; p < packets; ++p)
      columns.push_back(builder.createOrFold<arith::AddIOp>(
          loc, cols.getInductionVar(), index(p * width)));
    const bool full = n % width == 0;
    SmallVector<Value> localColumns = columns;
    Value rowBase = row;
    if (group > rows) {
      for (int64_t p = 0; p < packets; ++p)
        localColumns[p] = index(p * width);
      auto copy = builder.create<scf::ForOp>(loc, start, depth, one);
      builder.setInsertionPointToStart(copy.getBody());
      auto prepare = [&](Value source, Value packed) {
        Value k = copy.getInductionVar();
        auto elem = getElementTypeOrSelf(source);
        Value pad = builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(elem));
        for (int64_t p = 0; p < packets; ++p) {
          Value packet = builder.create<vector::TransferReadOp>(
              loc, VectorType::get({width}, elem), source, ValueRange{k, columns[p]},
              pad, ArrayRef<bool>{true});
          Value fp = builder.create<arith::ExtFOp>(loc, floats, packet);
          builder.create<vector::TransferWriteOp>(loc, fp, packed,
              ValueRange{k, localColumns[p]}, ArrayRef<bool>{true});
        }
      };
      prepare(pair.getFirst(), firstRhs);
      prepare(pair.getSecond(), secondRhs);
      builder.setInsertionPointAfter(copy);
      auto blocks = builder.create<scf::ForOp>(loc, start, index(group), index(rows));
      builder.setInsertionPointToStart(blocks.getBody());
      rowBase = builder.create<arith::AddIOp>(loc, row, blocks.getInductionVar());
    }
    SmallVector<Value> rowIndices{rowBase};
    for (int64_t i = 1; i < rows; ++i)
      rowIndices.push_back(builder.create<arith::AddIOp>(loc, rowBase, index(i)));
    auto accumulate = [&](ValueRange weights) {
      SmallVector<Value> init(weights.size() * packets * rows, zero);
      auto loop = builder.create<scf::ForOp>(
          loc, start, depth, one, init,
          [&](OpBuilder &inner, Location loc, Value k, ValueRange sums) {
            SmallVector<Value> activations;
            for (Value index : rowIndices) {
              Value x = inner.create<memref::LoadOp>(loc, pair.getSource(), ValueRange{index, k});
              x = inner.create<arith::ExtFOp>(loc, inner.getF32Type(), x);
              activations.push_back(inner.create<vector::BroadcastOp>(loc, floats, x));
            }
            SmallVector<Value> next;
            for (Value rhs : weights) {
              auto elem = getElementTypeOrSelf(rhs);
              Value pad = inner.create<arith::ConstantOp>(loc, inner.getZeroAttr(elem));
              for (Value col : localColumns) {
                Value y = inner.create<vector::TransferReadOp>(
                    loc, VectorType::get({width}, elem), rhs, ValueRange{k, col},
                    pad, ArrayRef<bool>{full});
                if (!elem.isF32())
                  y = inner.create<arith::ExtFOp>(loc, floats, y);
                for (Value lhs : activations) {
                  Value sum = sums[next.size()];
                  if (pair.getContract()) {
                    next.push_back(inner.create<vector::FMAOp>(loc, lhs, y, sum));
                  } else {
                    Value prod = inner.create<arith::MulFOp>(loc, lhs, y);
                    next.push_back(inner.create<arith::AddFOp>(loc, sum, prod));
                  }
                }
              }
            }
            inner.create<scf::YieldOp>(loc, next);
          });
      if (pair.getContract() && pair->hasAttrOfType<UnitAttr>("cpu.reassoc_dot"))
        loop->setAttr("cpu.reassoc_dot", builder.getUnitAttr());
      return SmallVector<Value>(loop.getResults());
    };
    SmallVector<Value> sums;
    if (pair.getShared())
      sums = accumulate({firstRhs, secondRhs});
    else {
      sums = accumulate({firstRhs});
      llvm::append_range(sums, accumulate({secondRhs}));
    }
    for (int64_t p = 0; p < packets * rows; ++p) {
      Value first = sums[p], second = sums[p + packets * rows];
      Value out = PairedPanels::finish(builder, loc, pair, first, second, zero);
      builder.create<vector::TransferWriteOp>(
          loc, out, dst, ValueRange{rowIndices[p % rows], columns[p / rows]},
          ArrayRef<bool>{full});
    }
    pair.erase();
    return success();
  }

  void runOnOperation() final {
    if (getOperation().walk([&](cpu::ProjectionRow pair) {
          return failed(lower(pair)) ? WalkResult::interrupt() : WalkResult::advance();
        }).wasInterrupted())
      signalPassFailure();
  }
};
} // namespace

void markSharedInputs(OpPassManager &pm) { pm.addPass(std::make_unique<ShareInput>()); }
void lowerPairedContractions(OpPassManager &pm, const compiler::TargetProfile &p) {
  pm.addPass(std::make_unique<FormPairedRows>(p));
}
void vectorizeProjections(OpPassManager &pm, const compiler::TargetProfile &p) {
  pm.addPass(std::make_unique<VectorizeProjections>(p));
}
} // namespace intentdsl::cpu_pipeline
