#include "../capabilities/VectorMath.h"
#include "Rows.h"
#include "LocalMap.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::bangc_pipeline {
using namespace intentdsl::compiler;
using namespace mlir;
using namespace intentdsl::bangc_src;

namespace {
struct PanelPrefix : LocalMapConversion<arith::SelectOp, resultMap> {
  PanelPrefix(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : LocalMapConversion(converter, ctx, 3), profile(profile) {}

  LogicalResult lowerMap(arith::SelectOp select, LocalMapOp op,
                         LocalMapOp::Adaptor args,
                         ConversionPatternRewriter &b) const override {
    auto indexed = op.getIndexedInputsAttr();
    auto in = args.getInputs();
    auto &body = op.getBody().front();
    if (!op.getFull() || !indexed || indexed.asArrayRef() != ArrayRef<int64_t>{2} ||
        in.size() != 6 || args.getLanes() != args.getLive() ||
        op.getInputDivisorsAttr() || !args.getScratch() ||
        !llvm::hasNItems(body.without_terminator(), 6) ||
        !isa<MemRefType>(in[0].getType()) || !in[1].getType().isF32() ||
        !in[3].getType().isInteger(64) || !in[4].getType().isInteger(64) ||
        select.getTrueValue() != body.getArgument(0) ||
        select.getFalseValue() != body.getArgument(1))
      return failure();
    auto lanes = getConstantIntValue(args.getLanes());
    auto pitch = getConstantIntValue(in[5]);
    auto scratch = args.getScratch().getDefiningOp<NramBufferOp>();
    if (getConstantIntValue(in[2]) != 0 || !pitch || *pitch < 64 ||
        !llvm::isPowerOf2_64(*pitch) || !lanes || *lanes <= 0 ||
        *lanes % *pitch || !scratch || scratch.getElements() != *lanes)
      return failure();
    auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sle)
      return failure();
    auto column = cmp.getLhs().getDefiningOp<arith::AddIOp>();
    auto row = cmp.getRhs().getDefiningOp<arith::AddIOp>();
    if (!column || !row || column.getLhs() != body.getArgument(4) ||
        row.getLhs() != body.getArgument(3))
      return failure();
    auto c = column.getRhs().getDefiningOp<arith::RemUIOp>();
    auto r = row.getRhs().getDefiningOp<arith::DivUIOp>();
    if (!c || !r || c.getLhs() != body.getArgument(2) ||
        c.getRhs() != body.getArgument(5) || r.getLhs() != c.getLhs() ||
        r.getRhs() != c.getRhs())
      return failure();
    constexpr StringLiteral implementation = "exits/bangc::prefix-select";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto native = b.create<PrefixSelectOp>(op.getLoc(), args.getOutput(),
        in[0], args.getScratch(), in[3], in[4], in[1], *lanes / *pitch, *pitch);
    native->setAttr("intent.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }
  const TargetProfile &profile;
};

// The result of uitofp(cmpf) is a numerical flag, not an all-bits mask.
// Use the native ordered comparison without a spill or mask conversion.
struct NumericFlag : LocalMapConversion<arith::UIToFPOp, resultMap> {
  NumericFlag(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &)
      : LocalMapConversion(converter, ctx, 3) {}

  LogicalResult lowerMap(arith::UIToFPOp cast, LocalMapOp op,
                         LocalMapOp::Adaptor args,
                         ConversionPatternRewriter &b) const override {
    auto cmp = cast.getIn().getDefiningOp<arith::CmpFOp>();
    Block &body = op.getBody().front();
    if (!cmp || !op.getFull() || !getElementTypeOrSelf(cast.getResult()).isF32() ||
        !getElementTypeOrSelf(cmp.getLhs()).isF32() || args.getInputs().size() != 2 ||
        cmp.getLhs() != body.getArgument(0) || cmp.getRhs() != body.getArgument(1) ||
        !llvm::hasNItems(body.without_terminator(), 2))
      return failure();
    Value lhs = args.getInputs()[0], rhs = args.getInputs()[1];
    bool swapped = !isa<MemRefType>(lhs.getType());
    if (swapped) std::swap(lhs, rhs);
    auto code = streamCmpfPredCode(cmp.getPredicate(), swapped);
    if (!isa<MemRefType>(lhs.getType()) || code < 1 || code > 5)
      return failure();
    if (isa<MemRefType>(rhs.getType())) {
      using Op = VecBinaryOpcode;
      constexpr Op ops[] = {Op::Eq, Op::Gt, Op::Ge, Op::Lt, Op::Le};
      b.create<VecBinaryOp>(op.getLoc(), args.getOutput(), lhs, rhs,
                            args.getLanes(), ops[code - 1]);
    } else {
      using Op = VecScalarOpcode;
      constexpr Op ops[] = {Op::Eq, Op::Gt, Op::Ge, Op::Lt, Op::Le};
      b.create<VecScalarOp>(op.getLoc(), args.getOutput(), lhs, rhs,
                            args.getLanes(), ops[code - 1]);
    }
    b.eraseOp(op);
    return success();
  }
};

struct StripCompare : LocalMapConversion<arith::CmpFOp, resultMap> {
  StripCompare(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : LocalMapConversion(converter, ctx, 2), profile(profile) {}

  LogicalResult lowerMap(arith::CmpFOp cmp, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Block &body = op.getBody().front();
    auto finish = cast<LocalYieldOp>(body.back());
    if (!op.getFull() || !args.getScratch() || args.getInputs().size() != 2)
      return failure();
    auto mask = finish.getValue().getDefiningOp<arith::ExtSIOp>();
    if (!mask || mask.getIn() != cmp.getResult() || cmp.getLhs() != body.getArgument(0) ||
        cmp.getRhs() != body.getArgument(1) || !getElementTypeOrSelf(mask.getResult()).isInteger(32) ||
        !llvm::hasNItems(body.without_terminator(), 2))
      return failure();
    Value lhs = args.getInputs()[0], rhs = args.getInputs()[1];
    bool swapped = !isa<MemRefType>(lhs.getType());
    if (swapped)
      std::swap(lhs, rhs);
    int32_t predicate = streamCmpfPredCode(cmp.getPredicate(), swapped);
    if (!predicate || !isa<MemRefType>(lhs.getType()) ||
        !getElementTypeOrSelf(lhs).isF32() || !getElementTypeOrSelf(rhs).isF32())
      return b.notifyMatchFailure(op, "expected a supported FP32 strip predicate");
    constexpr StringLiteral implementation = "exits/bangc::ieee-vec-cmpf";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    // The runtime implements the ordered and unordered IEEE predicates over
    // FP32 bit patterns using the mtp_372 NRAM comparison primitives.
    auto result = b.create<VecCmpMaskOp>(
        op.getLoc(), args.getOutput(), args.getScratch(), lhs, rhs,
        args.getLanes(), predicate, isa<MemRefType>(rhs.getType()));
    result->setAttr("intent.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }
  const TargetProfile &profile;
};

struct StripSelect : LocalMapConversion<arith::SelectOp, resultMap> {
  StripSelect(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : LocalMapConversion(converter, ctx, 2), profile(profile) {}

  LogicalResult lowerMap(arith::SelectOp select, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Block &body = op.getBody().front();
    auto mask = dyn_cast<arith::TruncIOp>(body.front());
    if (!mask || !op.getFull() || !args.getScratch() || args.getInputs().size() != 3)
      return failure();
    if (select.getCondition() != mask.getResult() ||
        mask.getIn() != body.getArgument(0) || !getElementTypeOrSelf(mask.getIn()).isInteger(32) ||
        select.getTrueValue() != body.getArgument(1) ||
        select.getFalseValue() != body.getArgument(2) || !getElementTypeOrSelf(select.getResult()).isF32() ||
        !llvm::hasNItems(body.without_terminator(), 2))
      return failure();
    Value flags = args.getInputs()[0], yes = args.getInputs()[1], no = args.getInputs()[2];
    bool yesStrip = isa<MemRefType>(yes.getType()), noStrip = isa<MemRefType>(no.getType());
    if (!isa<MemRefType>(flags.getType()))
      return b.notifyMatchFailure(op, "expected a resident mask");
    auto mode = yesStrip ? (noStrip ? VectorOperands::VV : VectorOperands::VS)
                         : (noStrip ? VectorOperands::SV : VectorOperands::SS);
    StringRef implementation = mode == VectorOperands::SS
        ? "exits/bangc::ieee-vec-bitselect-scalars"
        : "exits/bangc::ieee-vec-bitselect";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto result = b.create<VecBitSelectOp>(op.getLoc(), args.getOutput(), args.getScratch(),
        flags, yes, no, args.getLanes(), mode);
    result->setAttr("intent.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }
  const TargetProfile &profile;
};

template <typename Op>
struct LocalExtrema : LocalMapConversion<Op> {
  LocalExtrema(TypeConverter &converter, MLIRContext *ctx,
               const TargetProfile &profile)
      : LocalMapConversion<Op>(converter, ctx, 2), profile(profile) {}

  LogicalResult lowerMap(Op scalar, LocalMapOp op, LocalMapOp::Adaptor args,
                         ConversionPatternRewriter &b) const override {
    if (!op.getFull() || !args.getScratch() || op.getIndexedInputsAttr() ||
        op.getInputDivisorsAttr() || args.getInputs().size() != 2 ||
        !getElementTypeOrSelf(args.getOutput()).isF32())
      return failure();
    auto lanes = getConstantIntValue(args.getLanes());
    auto scTy = dyn_cast<MemRefType>(args.getScratch().getType());
    if (!lanes || *lanes <= 0 || *lanes % 64 || !scTy ||
        !scTy.hasStaticShape() || scTy.getNumElements() < 3 * (*lanes))
      return failure();
    Value lhs = args.getInputs()[0], rhs = args.getInputs()[1];
    bool lhsVec = isa<MemRefType>(lhs.getType()), rhsVec = isa<MemRefType>(rhs.getType());
    if ((!lhsVec && !rhsVec) || !getElementTypeOrSelf(lhs).isF32() ||
        !getElementTypeOrSelf(rhs).isF32())
      return failure();
    if (!hasFastMath(scalar, arith::FastMathFlags::nnan, profile.numerical) &&
        rhsVec && args.getOutput() == lhs)
      return failure();
    constexpr StringLiteral cmpImpl = "exits/bangc::ieee-vec-cmpf";
    constexpr StringLiteral selImpl = "exits/bangc::ieee-vec-bitselect";
    if (auto err = profile.checkImplementation(cmpImpl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(err)));
    if (auto err = profile.checkImplementation(selImpl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(err)));

    Location loc = op.getLoc();
    auto maskTy = MemRefType::get({ShapedType::kDynamic}, b.getI32Type(),
                                  AffineMap{}, scTy.getMemorySpace());
    Value maskOff = b.create<arith::ConstantIntOp>(loc, 2 * (*lanes) * 4, 64);
    Value maskBuf = b.create<NramPtrOp>(loc, maskTy, args.getScratch(), maskOff);

    constexpr bool isMax = std::is_same_v<Op, arith::MaxNumFOp>;
    Value cmpL = lhs, cmpR = rhs;
    bool swapped = !lhsVec;
    if (swapped)
      std::swap(cmpL, cmpR);
    int32_t pred = streamCmpfPredCode(
        isMax ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT, swapped);
    auto cmpOp = b.create<VecCmpMaskOp>(loc, maskBuf, args.getScratch(), cmpL,
                                        cmpR, args.getLanes(), pred,
                                        isa<MemRefType>(cmpR.getType()));
    cmpOp->setAttr("intent.implementation", b.getStringAttr(cmpImpl));

    auto mode = lhsVec ? (rhsVec ? VectorOperands::VV : VectorOperands::VS)
                       : VectorOperands::SV;
    auto selOp = b.create<VecBitSelectOp>(loc, args.getOutput(), args.getScratch(),
                                          maskBuf, lhs, rhs, args.getLanes(), mode);
    selOp->setAttr("intent.implementation", b.getStringAttr(selImpl));

    if (!hasFastMath(scalar, arith::FastMathFlags::nnan, profile.numerical) && rhsVec) {
      int32_t nanPred = streamCmpfPredCode(arith::CmpFPredicate::UNE, false);
      auto nanCmp = b.create<VecCmpMaskOp>(loc, maskBuf, args.getScratch(), rhs,
                                           rhs, args.getLanes(), nanPred, true);
      nanCmp->setAttr("intent.implementation", b.getStringAttr(cmpImpl));
      auto nanMode = lhsVec ? VectorOperands::VV : VectorOperands::SV;
      auto nanSel = b.create<VecBitSelectOp>(loc, args.getOutput(), args.getScratch(),
                                             maskBuf, lhs, args.getOutput(),
                                             args.getLanes(), nanMode);
      nanSel->setAttr("intent.implementation", b.getStringAttr(selImpl));
    }
    bindPatternRuntimeSource(b, *op, profile, cmpImpl);
    bindPatternRuntimeSource(b, *op, profile, selImpl);
    b.eraseOp(op);
    return success();
  }
  const TargetProfile &profile;
};
} // namespace

void localMaskPatterns(Pipeline &unit) {
  intentdsl::compiler::PatternContribution stripMaskPattern;
  stripMaskPattern.name = "strip-mask";
  stripMaskPattern.at = "bangc@callable";
  stripMaskPattern.kind = PatternKind::Conversion;
  stripMaskPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter, const TargetProfile &profile) {
        patterns.add<PanelPrefix, NumericFlag, StripCompare, StripSelect,
                     LocalExtrema<arith::MaxNumFOp>,
                     LocalExtrema<arith::MinNumFOp>>(*converter, patterns.getContext(), profile);
      };
  unit.patterns.push_back(std::move(stripMaskPattern));
}
} // namespace intentdsl::bangc_pipeline
