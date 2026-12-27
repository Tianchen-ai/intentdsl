#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::mojo_pipeline {
using namespace intentdsl::compiler;
using namespace mlir;
using namespace intentdsl::rowmojo;

namespace {
DenseI64ArrayAttr argumentLayout(Operation *op, Value base, StringRef name) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!arg || !fn || arg.getArgNumber() >= fn.getNumArguments())
    return {};
  auto *owner = arg.getOwner()->getParentOp();
  if (owner != fn.getOperation() && !isa<MojoOwnerFn>(owner))
    return {};
  return fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), name);
}

Value address(Operation *op, Value base, ValueRange indices, OpBuilder &rw) {
  auto strides = argumentLayout(op, base, "cpu.strides");
  if (!strides || strides.size() != indices.size())
    return {};
  return rw.create<MojoAddress>(
      op->getLoc(), base, indices, strides, rw.getI32IntegerAttr(64),
      DenseI64ArrayAttr(), DenseI64ArrayAttr(), DenseI64ArrayAttr());
}

template <typename Op>
struct ScalarAccess : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto offset = address(op, a.getMemref(), a.getIndices(), rw);
    if (!offset)
      return rw.notifyMatchFailure(op, "host view has no matching ABI strides");
    if constexpr (std::is_same_v<Op, memref::LoadOp>)
      rw.replaceOpWithNewOp<MojoLoadScalar>(op, op.getType(), a.getMemref(), offset);
    else
      rw.replaceOpWithNewOp<MojoStoreScalar>(op, a.getMemref(), offset, a.getValue());
    return success();
  }
};

struct StaticDim : OpConversionPattern<memref::DimOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(memref::DimOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto dim = op.getConstantIndex();
    auto shape = argumentLayout(op, a.getSource(), "cpu.shape");
    if (!dim || !shape || *dim < 0 || *dim >= shape.size())
      return rw.notifyMatchFailure(op, "dimension has no static ABI extent");
    rw.replaceOpWithNewOp<arith::ConstantIndexOp>(op, shape[*dim]);
    return success();
  }
};

struct RecordAddress {
  Value offset;
  int64_t step;
};

static std::optional<RecordAddress> recordAddress(Operation *op, Value view, ValueRange prefix,
                                                  OpBuilder &rw) {
  auto strides = argumentLayout(op, view, "cpu.strides");
  if (!strides || strides.size() != prefix.size() + 1 || strides.asArrayRef().back() < 0)
    return std::nullopt;
  SmallVector<Value> coordinates(prefix);
  coordinates.push_back(rw.create<arith::ConstantIndexOp>(op->getLoc(), 0));
  auto off = address(op, view, coordinates, rw);
  if (!off)
    return std::nullopt;
  return RecordAddress{off, strides.asArrayRef().back()};
}

struct TransformRecord : OpConversionPattern<cpu::RecordTransform> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::RecordTransform op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto src = recordAddress(op, a.getSource(), a.getIndices(), rw);
    auto dst = recordAddress(op, a.getDestination(), a.getIndices(), rw);
    if (!src || !dst || !dst->step)
      return rw.notifyMatchFailure(op, "unbound record layout");
    rw.replaceOpWithNewOp<MojoRecordTransform>(op, a.getSource(), src->offset,
        a.getDestination(), dst->offset, op.getFormat(), src->step, dst->step, op.getPreferNegative());
    return success();
  }
};

static void requireRecordSource(MojoOrderedProgram program, Location loc, StringRef impl,
                                OpBuilder &rw) {
  auto &kernel = program->getRegion(0).front();
  if (llvm::any_of(kernel.getOps<MojoRuntimeSource>(), [&](auto source) {
        return source.getImplementation() == impl;
      }))
    return;
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPointToStart(&kernel);
  rw.create<MojoRuntimeSource>(loc, FlatSymbolRefAttr::get(rw.getContext(), impl));
}

// Owner grouping has already established independent output lanes. Only combine
// the integer trees when all four read the very same activation and no memory
// effect can intervene. The positions of the FP32 additions remain unchanged.
struct RecordQuad : OpRewritePattern<vector::FromElementsOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::FromElementsOp op, PatternRewriter &rw) const override {
    auto program = op->getParentOfType<MojoOrderedProgram>();
    if (!program || op.getType() != VectorType::get({4}, rw.getF32Type()))
      return failure();
    SmallVector<cpu::RecordProduct, 4> lanes;
    for (Value v : op.getElements()) {
      auto dot = v.getDefiningOp<cpu::RecordProduct>();
      if (!dot || !v.hasOneUse() || dot->getBlock() != op->getBlock())
        return failure();
      lanes.push_back(dot);
    }
    auto first = lanes.front();
    Value w = first.getWeights(), x = first.getActivations();
    for (auto dot : lanes)
      if (dot.getWeights() != w || dot.getActivations() != x ||
          dot.getGroup() != first.getGroup() || dot.getRow() != first.getRow() ||
          dot.getLhsFormat() != first.getLhsFormat() || dot.getRhsFormat() != first.getRhsFormat())
        return failure();
    Operation *cursor = op;
    for (auto dot : llvm::reverse(lanes)) {
      while ((cursor = cursor->getPrevNode()) && cursor != dot)
        if (!isMemoryEffectFree(cursor))
          return failure();
      if (!cursor)
        return failure();
    }
    auto unit = [&](Value base) {
      auto strides = argumentLayout(op, base, "cpu.strides");
      return strides && strides.size() == 3 && strides.asArrayRef().back() == 1;
    };
    if (!unit(w) || !unit(x))
      return failure();

    // The scalar and grouped operations share one runtime source file.
    requireRecordSource(program, op.getLoc(), "exits/mojo::record-vnni-pairs", rw);
    auto zero = rw.create<arith::ConstantIndexOp>(op.getLoc(), 0);
    auto weight = [&](unsigned i) {
      return address(op, w, {lanes[i].getColumn(), first.getGroup(), zero}, rw);
    };
    auto input = address(op, x, {first.getRow(), first.getGroup(), zero}, rw);
    auto quad = rw.replaceOpWithNewOp<MojoRecordQuad>(
        op, op.getType(), w, weight(0), weight(1), weight(2), weight(3), x, input,
        first.getLhsFormat(), first.getRhsFormat(), 1, 1);
    quad->setAttr("intent.implementation", rw.getStringAttr("exits/mojo::record-vnni-quad"));
    for (auto dot : lanes)
      rw.eraseOp(dot);
    return success();
  }
};

struct ProductRecord : OpConversionPattern<cpu::RecordProduct> {
  StringRef impl;
  ProductRecord(TypeConverter &types, MLIRContext *ctx, StringRef impl)
      : OpConversionPattern(types, ctx), impl(impl) {}
  LogicalResult matchAndRewrite(cpu::RecordProduct op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto w = recordAddress(op, a.getWeights(), {a.getColumn(), a.getGroup()}, rw);
    auto x = recordAddress(op, a.getActivations(), {a.getRow(), a.getGroup()}, rw);
    if (!w || !x)
      return rw.notifyMatchFailure(op, "unbound record layout");
    bool contiguous = !impl.empty() && w->step == 1 && x->step == 1;
    if (contiguous) {
      auto program = op->getParentOfType<MojoOrderedProgram>();
      if (!program)
        return rw.notifyMatchFailure(op, "missing record product owner");
      requireRecordSource(program, op.getLoc(), impl, rw);
    }
    auto dot = rw.replaceOpWithNewOp<MojoRecordProduct>(op, rw.getF32Type(), a.getWeights(), w->offset,
        a.getActivations(), x->offset, op.getLhsFormat(), op.getRhsFormat(), w->step, x->step);
    dot->setAttr("intent.implementation",
                 rw.getStringAttr(contiguous ? StringRef(impl) : "exits/mojo::record-widened"));
    return success();
  }
};

struct AddFloat : OpConversionPattern<cpu::RelaxedAccumulate> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::RelaxedAccumulate op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto ptr = a.getBase();
    if (op.getKind() != "add" || op.getOrdering() != "relaxed" ||
        !cast<MemRefType>(ptr.getType()).getElementType().isF32())
      return failure();
    auto off = address(op, ptr, a.getIndices(), rw);
    if (!off)
      return rw.notifyMatchFailure(op, "expected an ABI-indexed atomic destination");
    rw.replaceOpWithNewOp<MojoAddFloat>(op, ptr, off, a.getIncrement());
    return success();
  }
};

struct AtomicAccess : ConversionPattern {
  AtomicAccess(const TypeConverter &types, MLIRContext *ctx)
      : ConversionPattern(types, "cpu.owner_atomic", 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rw) const override {
    intentdsl::cpu::OwnerAtomicAccess atomic(*op);
    Value base = operands.front();
    auto indices = operands.drop_front().take_front(atomic.indices.size());
    auto offset = address(op, base, indices, rw);
    if (!offset)
      return rw.notifyMatchFailure(op, "atomic view has no matching ABI strides");
    rw.replaceOpWithNewOp<MojoScalarAtomic>(
        op, rw.getI32Type(), base, offset, operands.take_back(atomic.data.size()),
        op->getAttrOfType<StringAttr>("kind"), cast<StringAttr>(atomic.ordering));
    return success();
  }
};

template <typename Op>
struct ScalarCast : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor a,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoScalarCast>(op, op.getType(), a.getIn());
    return success();
  }
};
} // namespace

void registerMemoryPatterns(Pipeline &unit, DialectGate &gate) {
  PatternContribution group;
  group.name = "shared-record-products";
  group.at = "mojo@realized";
  group.kind = PatternKind::Rewrite;
  group.populate = [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
    if (auto e = p.checkImplementation("exits/mojo::record-vnni-quad"))
      llvm::consumeError(std::move(e));
    else
      patterns.add<RecordQuad>(patterns.getContext());
  };
  group.dependentDialects = [](DialectRegistry &r) {
    r.insert<RowMojoDialect, arith::ArithDialect, vector::VectorDialect>();
  };
  unit.patterns.push_back(std::move(group));

  std::vector<std::string> roots{
      memref::LoadOp::getOperationName().str(), memref::StoreOp::getOperationName().str(),
      memref::DimOp::getOperationName().str(), "cpu.owner_atomic",
      cpu::RelaxedAccumulate::getOperationName().str(),
      cpu::RecordTransform::getOperationName().str(), cpu::RecordProduct::getOperationName().str(),
      arith::SIToFPOp::getOperationName().str(), arith::FPToSIOp::getOperationName().str()};
  gate.illegalOps.insert(roots.begin(), roots.end());
  intentdsl::compiler::PatternContribution scalarAccessAndConversionPattern;
  scalarAccessAndConversionPattern.name = "scalar-access-and-conversion";
  scalarAccessAndConversionPattern.at = "mojo@realized";
  scalarAccessAndConversionPattern.kind = PatternKind::Conversion;
  scalarAccessAndConversionPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *types, const TargetProfile &profile) {
        StringRef record;
        for (StringRef name : {"exits/mojo::record-vnni-pairs", "exits/mojo::record-vnni"}) {
          if (auto error = profile.checkImplementation(name)) {
            llvm::consumeError(std::move(error));
            continue;
          }
          record = name;
          break;
        }
        patterns.add<ProductRecord>(*types, patterns.getContext(), record);
        patterns.add<ScalarAccess<memref::LoadOp>, ScalarAccess<memref::StoreOp>,
                     StaticDim, AtomicAccess, AddFloat, TransformRecord, ScalarCast<arith::SIToFPOp>,
                     ScalarCast<arith::FPToSIOp>>(*types, patterns.getContext());
      };
  scalarAccessAndConversionPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<RowMojoDialect, arith::ArithDialect, memref::MemRefDialect>();
      };
  unit.patterns.push_back(
      std::move(scalarAccessAndConversionPattern));
}
} // namespace intentdsl::mojo_pipeline
