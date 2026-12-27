#include "intentdsl/levels/algorithm/kir/ir/RecordDomain.h"
#include "intentdsl/levels/algorithm/kir/ir/ContractionShape.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

using namespace mlir;

namespace intentdsl::cpu {
LogicalResult RecordTransform::verify() {
  if (getPreferNegative() && !isa<kir::Q8KType>(getFormat()))
    return emitOpError("only Q8_K encoding has an extremum tie rule");
  auto in = getSource().getType(), out = getDestination().getType();
  auto packed = isa<kir::Q8KType>(getFormat()) ? out : in;
  auto values = packed == out ? in : out;
  if (!isa<kir::Q8KType, kir::Q4KType>(getFormat()) ||
      in.getRank() < 2 || in.getRank() > 3 || in.getRank() != out.getRank() ||
      in.getShape().drop_back() != out.getShape().drop_back() ||
      in.getRank() != int64_t(getIndices().size() + 1) ||
      !packed.getElementType().isInteger(8) || !values.getElementType().isF32() ||
      values.getShape().back() != kir::Q4KRecord::elements ||
      packed.getShape().back() != (isa<kir::Q8KType>(getFormat())
                                        ? kir::Q8KRecord::bytes : kir::Q4KRecord::bytes))
    return emitOpError("invalid record transform layout or coordinates");
  return success();
}

LogicalResult RecordProduct::verify() {
  auto w = getWeights().getType(), x = getActivations().getType();
  if (!isa<kir::Q4KType>(getLhsFormat()) || !isa<kir::Q8KType>(getRhsFormat()) ||
      w.getRank() != 3 || x.getRank() != 3 || !w.getElementType().isInteger(8) ||
      !x.getElementType().isInteger(8) || w.getDimSize(1) != x.getDimSize(1) ||
      w.getDimSize(2) != kir::Q4KRecord::bytes || x.getDimSize(2) != kir::Q8KRecord::bytes)
    return emitOpError("expected one Q4_K and one Q8_K record at a common group index");
  return success();
}
} // namespace intentdsl::cpu

namespace intentdsl::cpu_pipeline {
namespace {
// The operation describes values. A CPU task supplies the independent outer
// coordinates and folds one local product at a time in ascending group order.
// Neither the target nor the kernel argument names participate in this match.
struct PackedRecords : PassWrapper<PackedRecords, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PackedRecords)
  explicit PackedRecords(const CallFacts *facts) : facts(facts) {}
  const CallFacts *facts;

  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect, cpu::CpuDialect>();
  }

  LogicalResult project(func::FuncOp fn, Operation *expression) {
    auto domain = kir::bindRecordDomain(fn, expression, facts);
    if (failed(domain)) return failure();
    const auto &sources = domain->inputs;
    auto out = domain->output;
    const auto &axes = domain->axes;
    int64_t rank = axes.size();
    SmallVector<Value> views(axes.size(), out);
    auto loc = expression->getLoc();
    OpBuilder b(&fn.front().front());
    auto owners = b.create<cpu::OrderedOwnerSpace>(loc, views, axes);
    auto &body = owners.getBody().emplaceBlock();
    for (int64_t axis = 0; axis < rank; ++axis)
      body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    if (auto product = dyn_cast<kir::RecordDot>(expression)) {
      Value first = b.create<arith::ConstantIndexOp>(loc, 0);
      Value end = b.create<arith::ConstantIndexOp>(loc, domain->groups);
      Value one = b.create<arith::ConstantIndexOp>(loc, 1);
      Value zero = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
      auto fold = b.create<scf::ForOp>(
          loc, first, end, one, ValueRange{zero},
          [&](OpBuilder &nested, Location l, Value g, ValueRange carry) {
            auto contribution = nested.create<cpu::RecordProduct>(
                l, nested.getF32Type(), sources[0], sources[1], body.getArgument(0),
                body.getArgument(1), g, product.getLhsFormat(), product.getRhsFormat());
            Value next = nested.create<arith::AddFOp>(l, carry.front(), contribution.getValue());
            nested.create<scf::YieldOp>(l, next);
          });
      b.create<memref::StoreOp>(loc, fold.getResult(0), out, body.getArguments());
    } else {
      auto op = cast<kir::RecordTransform>(expression);
      b.create<cpu::RecordTransform>(loc, sources[0], out, body.getArguments(),
                                     op.getFormat(), op.getPreferNegative());
    }
    b.create<cpu::end>(loc);
    domain->finish(fn, owners);
    return success();
  }

  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!fn->hasAttr("kir.structured"))
        continue;
      Operation *expression = nullptr;
      fn.walk([&](Operation *op) {
        if (isa<kir::RecordTransform, kir::RecordDot>(op))
          expression = op;
      });
      if (expression && failed(project(fn, expression)))
        return signalPassFailure();
    }
  }
};
} // namespace

void addPackedRecords(OpPassManager &pm, const CallFacts *facts) {
  pm.addPass(std::make_unique<PackedRecords>(facts));
}
} // namespace intentdsl::cpu_pipeline
