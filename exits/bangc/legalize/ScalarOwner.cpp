#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/storage/dsa/Dialect.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::bangc_pipeline {
using namespace intentdsl::compiler;
using namespace mlir;
using namespace intentdsl::bangc_src;
namespace dsa = intentdsl::dsa;
using intentdsl::iblock::OrderedOwnerAtomic;

namespace {
DenseI64ArrayAttr viewLayout(Value base, StringRef key) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto fn = arg ? dyn_cast_or_null<func::FuncOp>(arg.getOwner()->getParentOp())
                : func::FuncOp();
  return fn ? fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), key)
            : DenseI64ArrayAttr();
}

Value integer(OpBuilder &b, Location loc, int64_t value) {
  return b.create<arith::ConstantIntOp>(loc, value, 64);
}

MemRefType pointerType(OpBuilder &b, Type element) {
  return MemRefType::get({ShapedType::kDynamic}, element, AffineMap{},
                         b.getI32IntegerAttr(0));
}

Value address(OpBuilder &b, Location loc, Value base, ValueRange indices,
              ArrayRef<int64_t> strides) {
  SmallVector<Value> coords, steps;
  for (auto [coord, stride] : llvm::zip_equal(indices, strides)) {
    coords.push_back(b.create<arith::IndexCastOp>(loc, b.getI64Type(), coord));
    steps.push_back(integer(b, loc, stride));
  }
  Type element = cast<MemRefType>(base.getType()).getElementType();
  return b.create<AddressOp>(loc, pointerType(b, element), base, coords, steps,
                             64);
}

struct ScalarDim : OpConversionPattern<memref::DimOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(memref::DimOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    auto shape = viewLayout(op.getSource(), "block.shape");
    auto axis = op.getConstantIndex();
    if (!shape || !axis || *axis < 0 || size_t(*axis) >= shape.size())
      return b.notifyMatchFailure(op, "expected a bound argument extent");
    b.replaceOpWithNewOp<arith::ConstantIndexOp>(op, shape[*axis]);
    return success();
  }
};

struct OwnerAtomic : OpConversionPattern<OrderedOwnerAtomic> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(OrderedOwnerAtomic op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op.getOrdering() == "seq_cst")
      return op.emitError("MLU370 has no cross-address sequential-consistency primitive");
    auto strides = viewLayout(op.getBase(), "block.strides");
    auto kind = dsa::symbolizeAtomicUpdateKind(op.getKind());
    if (!strides || !kind)
      return b.notifyMatchFailure(op, "expected a bound view and supported atomic");
    auto loc = op.getLoc();
    auto elements = args.getOperands().drop_front();
    Value ptr = address(b, loc, args.getBase(), elements.take_front(strides.size()),
                        strides);
    if (op.getOrdering() == "release" || op.getOrdering() == "acq_rel")
      b.create<dsa::FenceOp>(loc, dsa::FenceScope::All);
    auto atomic = b.create<dsa::AtomicUpdateOp>(
        loc, b.getI32Type(), ptr, elements.drop_front(strides.size()), *kind);
    if (op.getOrdering() == "acquire" || op.getOrdering() == "acq_rel")
      b.create<dsa::FenceOp>(loc, dsa::FenceScope::All);
    b.replaceOp(op, atomic.getOld());
    return success();
  }
};

template <typename Math, typename Intrinsic>
struct ScalarMath : OpConversionPattern<Math> {
  using OpConversionPattern<Math>::OpConversionPattern;

  LogicalResult matchAndRewrite(Math op, typename Math::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op->template getParentOfType<dsa::LocalMapOp>() || !op.getType().isF32())
      return b.notifyMatchFailure(op, "expected scalar FP32 math");
    if constexpr (std::is_same_v<Math, math::Exp2Op>) {
      // A scalar tail must follow the same explicit FTZ mode as the
      // vector body. exp2 is positive. An ordered comparison leaves NaN
      // untouched and the strict boundary retains the smallest normal.
      if (intentdsl::kir::hasFastMath(op, arith::FastMathFlags::afn) &&
          intentdsl::kir::allowsSignedFtz(op)) {
        auto loc = op.getLoc();
        Value result = b.create<Intrinsic>(loc, TypeRange{op.getType()}, args.getOperands())
                           ->getResult(0);
        auto threshold = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0x1p-126f));
        auto zero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f));
        auto sub = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, result, threshold);
        b.replaceOpWithNewOp<arith::SelectOp>(op, sub, zero, result);
        return success();
      }
    }
    b.replaceOpWithNewOp<Intrinsic>(op, TypeRange{op.getType()}, args.getOperands());
    return success();
  }
};

LoadScalarOp externalI64Load(Value value) {
  if (!value.getType().isInteger(64))
    return {};
  auto load = value.getDefiningOp<LoadScalarOp>();
  if (!load)
    return {};
  auto type = cast<MemRefType>(load.getPtr().getType());
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  return !space || space.getInt() == 0 ? load : LoadScalarOp();
}

Value stripWideIndexCasts(Value value) {
  // The BANG C terminal represents index and i64 as long long. Signed
  // and unsigned index casts between these two types preserve all bits.
  auto wide = [](Type type) { return type.isIndex() || type.isInteger(64); };
  while (wide(value.getType())) {
    auto *cast = value.getDefiningOp();
    if (!isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(cast))
      break;
    Value input = cast->getOperand(0);
    if (!wide(input.getType()))
      break;
    value = input;
  }
  return value;
}

static bool externalWordPair(dsa::LoadElementOp load) {
  if (!load || !load.getType().isInteger(64))
    return false;
  auto type = cast<MemRefType>(load.getSource().getType());
  return type.getMemorySpace() == StringAttr::get(load.getContext(), "external");
}

static std::pair<Value, Value> loadWords(OpBuilder &b, Location loc, Value base, Value index) {
  Value ptr = b.create<AddressOp>(
      loc, pointerType(b, b.getI32Type()), base, ValueRange{}, ValueRange{}, 64);
  Value low = b.create<arith::MulIOp>(loc, index, integer(b, loc, 2));
  Value high = b.create<arith::AddIOp>(loc, low, integer(b, loc, 1));
  return {b.create<LoadScalarOp>(loc, b.getI32Type(), ptr, low),
          b.create<LoadScalarOp>(loc, b.getI32Type(), ptr, high)};
}

static Value joinWords(OpBuilder &b, Location loc, Value lo, Value hi) {
  Value lower = b.create<arith::ExtUIOp>(loc, b.getI64Type(), lo);
  Value upper = b.create<arith::ExtUIOp>(loc, b.getI64Type(), hi);
  upper = b.create<arith::ShLIOp>(loc, upper, integer(b, loc, 32));
  return b.create<arith::OrIOp>(loc, lower, upper);
}

struct ScalarElement : OpConversionPattern<dsa::LoadElementOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(dsa::LoadElementOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto type = getTypeConverter()->convertType(op.getType());
    if (!type)
      return b.notifyMatchFailure(op, "unsupported scalar read type");
    if (!externalWordPair(op)) {
      b.replaceOpWithNewOp<LoadScalarOp>(op, type, args.getSource(), args.getIndex());
      return success();
    }
    // Reconstruct before the backedge. Splitting only the comparison
    // would still carry a truncated label into the next iteration.
    auto loc = op.getLoc();
    auto [lo, hi] = loadWords(b, loc, args.getSource(), args.getIndex());
    b.replaceOp(op, joinWords(b, loc, lo, hi));
    return success();
  }
};

// MTP 372 may drop bits 48..63 in a scalar GDRAM load or store, even
// for a constant or a reconstructed kernel parameter. Keep both words
// visible to the target for comparisons and non-atomic publication.
std::pair<Value, Value> scalarWords(ConversionPatternRewriter &b, Location loc,
                                    Value original) {
  Value v = b.getRemappedValue(stripWideIndexCasts(original));
  if (auto load = externalI64Load(v)) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(load);
    return loadWords(b, loc, load.getPtr(), load.getIndex());
  }
  if (v.getType().isIndex())
    v = b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
  Value high = b.create<arith::ShRUIOp>(loc, v, integer(b, loc, 32));
  return {b.create<arith::TruncIOp>(loc, b.getI32Type(), v),
          b.create<arith::TruncIOp>(loc, b.getI32Type(), high)};
}

template <typename Access>
struct ScalarAccess : OpConversionPattern<Access> {
  using OpConversionPattern<Access>::OpConversionPattern;

  LogicalResult matchAndRewrite(Access op, typename Access::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    auto strides = viewLayout(op.getMemref(), "block.strides");
    if (!strides || strides.size() != args.getIndices().size())
      return b.notifyMatchFailure(op, "expected a bound external view");
    auto loc = op.getLoc();
    Value ptr = address(b, loc, args.getMemref(), args.getIndices(), strides);
    Value zero = integer(b, loc, 0);
    if constexpr (std::is_same_v<Access, memref::LoadOp>) {
      b.replaceOpWithNewOp<LoadScalarOp>(op, op.getType(), ptr, zero);
    } else if (args.getValue().getType().isSignlessInteger(64)) {
      auto [lo, hi] = scalarWords(b, loc, op.getValue());
      Value words = b.create<AddressOp>(loc, pointerType(b, b.getI32Type()),
                                        ptr, ValueRange{}, ValueRange{}, 64);
      b.create<StoreScalarOp>(loc, words, zero, lo);
      b.replaceOpWithNewOp<StoreScalarOp>(op, words, integer(b, loc, 1), hi);
    } else {
      b.replaceOpWithNewOp<StoreScalarOp>(op, ptr, zero, args.getValue());
    }
    return success();
  }
};

bool requiresWordCompare(arith::CmpIOp op) {
  auto predicate = op.getPredicate();
  if (predicate != arith::CmpIPredicate::eq && predicate != arith::CmpIPredicate::ne)
    return false;
  auto fromExternal = [](Value v) {
    v = stripWideIndexCasts(v);
    if (!v.getType().isInteger(64))
      return false;
    // Inspect the DSA load before dialect conversion too. Otherwise a
    // comparison can appear legal until the source becomes a GDRAM pointer.
    return externalWordPair(v.getDefiningOp<dsa::LoadElementOp>()) ||
           externalI64Load(v) || v.getDefiningOp<memref::LoadOp>();
  };
  return fromExternal(op.getLhs()) || fromExternal(op.getRhs());
}

struct CompareExternalWords : OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::CmpIOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    if (!requiresWordCompare(op))
      return failure();
    // On mtp_372, GDRAM scalar loads followed by eq.gpr.s64 may
    // ignore bits 48–63. Read and compare the two little-endian words.
    auto loc = op.getLoc();
    auto [l0, l1] = scalarWords(b, loc, op.getLhs());
    auto [r0, r1] = scalarWords(b, loc, op.getRhs());
    Value lo = b.create<arith::CmpIOp>(loc, op.getPredicate(), l0, r0);
    Value hi = b.create<arith::CmpIOp>(loc, op.getPredicate(), l1, r1);
    if (op.getPredicate() == arith::CmpIPredicate::eq)
      b.replaceOpWithNewOp<arith::AndIOp>(op, lo, hi);
    else
      b.replaceOpWithNewOp<arith::OrIOp>(op, lo, hi);
    return success();
  }
};

template <typename... Patterns>
void contribute(Pipeline &unit, DialectGate &gate, const char *name,
                std::vector<std::string> roots) {
  gate.illegalOps.insert(roots.begin(), roots.end());
  intentdsl::compiler::PatternContribution ownerAccessPattern;
  ownerAccessPattern.name = name;
  ownerAccessPattern.at = "bangc@callable";
  ownerAccessPattern.kind = PatternKind::Conversion;
  ownerAccessPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<Patterns...>(*converter, patterns.getContext());
      };
  ownerAccessPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, dsa::SupplyDialect, arith::ArithDialect>();
      };
  unit.patterns.push_back(std::move(ownerAccessPattern));
}
} // namespace

// On MTP 372 even a reconstructed external word can lose bits 48..63
// across a scalar loop backedge. Keep each half in its own SSA slot.
// The logical i64 is reconstructed only inside the iteration.
void splitExternalCarries(func::FuncOp fn) {
  SmallVector<scf::ForOp> loops;
  fn.walk([&](scf::ForOp loop) {
    if (llvm::any_of(loop.getYieldedValues(), [](Value v) {
          return externalWordPair(v.getDefiningOp<dsa::LoadElementOp>());
        }))
      loops.push_back(loop);
  });
  for (auto loop : loops) {
    OpBuilder b(loop);
    auto loc = loop.getLoc();
    SmallVector<Value> initial(loop.getInitArgs());
    SmallVector<unsigned> split;
    for (auto [i, next] : llvm::enumerate(loop.getYieldedValues())) {
      auto seed = initial[i].getDefiningOp<arith::ConstantIntOp>();
      if (!seed || !loop.getResult(i).use_empty() ||
          !externalWordPair(next.getDefiningOp<dsa::LoadElementOp>()))
        continue;
      auto bits = uint64_t(seed.value());
      initial[i] = b.create<arith::ConstantIntOp>(loc, int32_t(bits), 32);
      initial.push_back(b.create<arith::ConstantIntOp>(loc, int32_t(bits >> 32), 32));
      split.push_back(i);
    }
    if (split.empty())
      continue;
    auto wide = b.create<scf::ForOp>(loc, loop.getLowerBound(), loop.getUpperBound(),
        loop.getStep(), initial, [&](OpBuilder &at, Location l, Value id, ValueRange args) {
      IRMapping map;
      map.map(loop.getInductionVar(), id);
      map.map(loop.getRegionIterArgs(), args.take_front(loop.getNumResults()));
      for (auto [i, high] : llvm::zip_equal(split, args.drop_front(loop.getNumResults())))
        map.map(loop.getRegionIterArgs()[i], joinWords(at, l, args[i], high));
      for (auto &op : loop.getBody()->without_terminator())
        at.clone(op, map);
      SmallVector<Value> yield;
      for (auto v : loop.getYieldedValues())
        yield.push_back(map.lookupOrDefault(v));
      for (auto i : split) {
        Value high = at.create<arith::ShRUIOp>(l, yield[i], integer(at, l, 32));
        yield[i] = at.create<arith::TruncIOp>(l, at.getI32Type(), yield[i]);
        yield.push_back(at.create<arith::TruncIOp>(l, at.getI32Type(), high));
      }
      at.create<scf::YieldOp>(l, yield);
    });
    wide->setAttrs(loop->getAttrs());
    for (auto [i, result] : llvm::enumerate(loop.getResults()))
      if (!result.use_empty())
        result.replaceAllUsesWith(wide.getResult(i));
    loop.erase();
  }
}

void scalarOwnerPatterns(Pipeline &unit, DialectGate &gate) {
  contribute<ScalarElement, ScalarAccess<memref::LoadOp>, ScalarAccess<memref::StoreOp>, ScalarDim>(
      unit, gate, "owner-scalar-access", {"memref.load", "memref.store", "memref.dim"});
  contribute<OwnerAtomic>(unit, gate, "owner-atomic",
                          {OrderedOwnerAtomic::getOperationName().str()});
  contribute<ScalarMath<math::SqrtOp, ScalarSqrtOp>,
             ScalarMath<math::ExpOp, ScalarExpOp>,
             ScalarMath<math::Exp2Op, ScalarExp2Op>,
             ScalarMath<math::LogOp, ScalarLogOp>,
             ScalarMath<math::AbsFOp, ScalarAbsOp>,
             ScalarMath<math::FloorOp, ScalarFloorOp>,
             ScalarMath<arith::MinimumFOp, ScalarMinimumOp>>(
      unit, gate, "owner-scalar-math",
      {"math.sqrt", "math.exp", "math.exp2", "math.log", "math.absf", "math.floor",
       "arith.minimumf"});
  for (StringRef name : {math::AbsFOp::getOperationName(),
                         math::FloorOp::getOperationName()})
    gate.dynamicOps[name.str()] = [](Operation *site, const TargetProfile &) {
      return isa<dsa::LocalMapOp>(site->getParentOp());
    };
  auto cmp = arith::CmpIOp::getOperationName().str();
  gate.dynamicOps.emplace(cmp, [](Operation *op, const TargetProfile &) {
    return !requiresWordCompare(cast<arith::CmpIOp>(op));
  });
  intentdsl::compiler::PatternContribution ownerCompareExternalWordsPattern;
  ownerCompareExternalWordsPattern.name = "owner-compare-external-words";
  ownerCompareExternalWordsPattern.at = "bangc@callable";
  ownerCompareExternalWordsPattern.kind = PatternKind::Conversion;
  ownerCompareExternalWordsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<CompareExternalWords>(*converter, patterns.getContext());
      };
  ownerCompareExternalWordsPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  unit.patterns.push_back(
      std::move(ownerCompareExternalWordsPattern));
}
} // namespace intentdsl::bangc_pipeline
