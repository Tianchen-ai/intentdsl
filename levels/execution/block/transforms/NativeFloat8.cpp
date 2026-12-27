#include "GroupedExtrema.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
using namespace mlir;
namespace {
bool constant(Value v, int64_t n) {
  auto op = v.getDefiningOp<arith::ConstantIntOp>();
  return op && op.value() == n;
}

// Only the authored clamp establishes a finite E4M3FN range for all
// non-NaNs. The check includes both endpoints, even for +/- infinity.
bool clampsToFiniteRange(Value v) {
  auto upper = v.getDefiningOp<arith::MinimumFOp>();
  if (!upper)
    return false;
  auto lower = upper.getLhs().getDefiningOp<arith::MaximumFOp>();
  APFloat high(0.f), low(0.f);
  if (!lower || !matchPattern(upper.getRhs(), m_ConstantFloat(&high)) ||
      high.convertToFloat() != 448.f)
    return false;
  if (auto neg = lower.getRhs().getDefiningOp<arith::NegFOp>())
    return neg.getOperand() == upper.getRhs();
  return matchPattern(lower.getRhs(), m_ConstantFloat(&low)) &&
         low.convertToFloat() == -448.f;
}

bool uniform(Value v, scf::ForOp loop, DenseSet<Value> &seen) {
  if (loop.isDefinedOutsideOfLoop(v) || !seen.insert(v).second)
    return true;
  auto *producer = v.getDefiningOp();
  return producer && !producer->getNumRegions() && isMemoryEffectFree(producer) &&
         llvm::all_of(producer->getOperands(), [&](Value x) { return uniform(x, loop, seen); });
}

// Only the E4M3FN consumer may use this quotient. For nonzero finite
// FP32 operands the exact ratio is in binary64's normal range. A rounded
// reciprocal followed by a rounded product has relative error < 2^-51.
// A normal FP32 midpoint cannot be a ratio of two binary32 numbers: its
// reduced numerator needs 25 significant bits. For a non-tie the distance
// to the midpoint, in FP32 ulps, is at least 1/(2*n), n < 2^24 the
// divisor significand. The estimate errs by < 2^-27 ulp. At a subnormal
// FP32 midpoint both neighbors encode the same signed E4M3FN zero.
// Zero, infinities and NaNs pass through the original NaN-propagating
// clamp. Never substitute the estimate into a separate FP32 consumer.
Value encodedQuotient(OpBuilder &b, Value input) {
  auto upper = input.getDefiningOp<arith::MinimumFOp>();
  auto lower = upper.getLhs().getDefiningOp<arith::MaximumFOp>();
  auto division = lower.getLhs().getDefiningOp<arith::DivFOp>();
  auto loop = upper->getParentOfType<scf::ForOp>();
  if (!loop || !division || !division.getType().isF32() ||
      !division->hasOneUse() || !lower->hasOneUse() || !upper->hasOneUse() ||
      matchPattern(division.getRhs(), m_Constant()))
    return {};
  for (Operation *op : {division.getOperation(), lower.getOperation(), upper.getOperation()})
    if (kir::getFastMathFlags(op) != arith::FastMathFlags::none ||
        compiler::effectiveDenormalMode(op) != llvm::DenormalMode::getIEEE())
      return {};
  DenseSet<Value> seen;
  if (!uniform(division.getRhs(), loop, seen))
    return {};
  auto loc = division.getLoc();
  Value one = b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(1.0));
  Value divisor = b.create<arith::ExtFOp>(loc, b.getF64Type(), division.getRhs());
  Value inverse = b.create<arith::DivFOp>(loc, one, divisor);
  Value x = b.create<arith::ExtFOp>(loc, b.getF64Type(), division.getLhs());
  Value ratio = b.create<arith::MulFOp>(loc, x, inverse);
  Value rounded = b.create<arith::TruncFOp>(loc, b.getF32Type(), ratio);
  Value lo = b.create<arith::MaximumFOp>(loc, rounded, lower.getRhs());
  return b.create<arith::MinimumFOp>(loc, lo, upper.getRhs());
}

// Recognize the entire exact binary32 -> E4M3FN round-to-nearest-even
// conversion. This is an arithmetic identity, independent of the destination
// pointer type or how the input to the conversion was computed.
struct Encoding {
  Value input, sign, magnitude;

  bool match(arith::TruncIOp trunc) {
    if (!trunc.getType().isInteger(8) || !trunc.getIn().getType().isInteger(32))
      return false;
    auto bits = trunc.getIn().getDefiningOp<arith::OrIOp>();
    if (!bits)
      return false;
    auto polarity = bits.getLhs().getDefiningOp<arith::AndIOp>();
    auto code = bits.getRhs().getDefiningOp<arith::SelectOp>();
    if (!polarity || !constant(polarity.getRhs(), 128) || !code)
      return false;
    auto shift = polarity.getLhs().getDefiningOp<arith::ShRUIOp>();
    if (!shift || !constant(shift.getRhs(), 24))
      return false;
    auto raw = shift.getLhs().getDefiningOp<arith::BitcastOp>();
    auto small = code.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!raw || !raw.getIn().getType().isF32() || !small ||
        small.getPredicate() != arith::CmpIPredicate::slt || !constant(small.getRhs(), 121 << 23))
      return false;
    auto mag = small.getLhs().getDefiningOp<arith::AndIOp>();
    if (!mag || mag.getLhs() != raw || !constant(mag.getRhs(), 0x7fffffff))
      return false;
    input = raw.getIn();
    sign = polarity;
    magnitude = mag;
    return subnormal(code.getTrueValue()) && normal(code.getFalseValue());
  }

  bool subnormal(Value code) {
    auto diff = code.getDefiningOp<arith::SubIOp>();
    if (!diff)
      return false;
    auto biased = diff.getLhs().getDefiningOp<arith::BitcastOp>();
    auto bias = diff.getRhs().getDefiningOp<arith::BitcastOp>();
    if (!biased || !bias)
      return false;
    auto add = biased.getIn().getDefiningOp<arith::AddFOp>();
    APFloat offset(0.f);
    if (!add || add.getRhs() != bias.getIn() ||
        !matchPattern(bias.getIn(), m_ConstantFloat(&offset)) || offset.convertToFloat() != 16384.f)
      return false;
    auto asFloat = add.getLhs().getDefiningOp<arith::BitcastOp>();
    return asFloat && asFloat.getIn() == magnitude;
  }

  bool normal(Value code) {
    auto limit = code.getDefiningOp<arith::SelectOp>();
    if (!limit || !constant(limit.getTrueValue(), 127))
      return false;
    auto overflow = limit.getCondition().getDefiningOp<arith::CmpIOp>();
    auto exponent = limit.getFalseValue().getDefiningOp<arith::SubIOp>();
    if (!overflow || !exponent || overflow.getPredicate() != arith::CmpIPredicate::sgt ||
        overflow.getLhs() != exponent || !constant(overflow.getRhs(), 126) ||
        !constant(exponent.getRhs(), 960))
      return false;
    auto shift = exponent.getLhs().getDefiningOp<arith::ShRUIOp>();
    if (!shift || !constant(shift.getRhs(), 20))
      return false;
    auto rounded = shift.getLhs().getDefiningOp<arith::AddIOp>();
    if (!rounded)
      return false;
    auto add = rounded.getLhs().getDefiningOp<arith::AddIOp>();
    auto lsb = rounded.getRhs().getDefiningOp<arith::AndIOp>();
    if (!add || add.getLhs() != magnitude || !constant(add.getRhs(), (1 << 19) - 1) ||
        !lsb || !constant(lsb.getRhs(), 1))
      return false;
    auto high = lsb.getLhs().getDefiningOp<arith::ShRUIOp>();
    return high && high.getLhs() == magnitude && constant(high.getRhs(), 20);
  }
};
} // namespace

LogicalResult selectNativeE4M3(func::FuncOp fn, const compiler::TargetProfile &target) {
  if (!target.features.count("e4m3-f32-conversion") || fn->hasAttr("kir.strict_numerics") ||
      fn.empty() || fn.front().empty() || !fn.front().front().hasAttr("block.row_projection"))
    return success();
  fn.walk([&](arith::TruncIOp trunc) {
    Encoding pack;
    if (!pack.match(trunc))
      return;
    auto loc = trunc.getLoc();
    OpBuilder b(trunc);
    auto word = [&](int n) { return b.create<arith::ConstantIntOp>(loc, n, 32); };
    if (target.features.count("e4m3-bounded-sign") && clampsToFiniteRange(pack.input)) {
      // Native conversion agrees on every clamped magnitude. E4M3FN has
      // only one unsigned NaN code (127). Restore the original sign bit
      // explicitly for NaNs as well as for zero and ordinary numbers.
      Value input = pack.input, sign = pack.sign;
      if (target.features.count("wide-quotient-encoding") &&
          target.features.count("native-binary64-math")) {
        if (auto wide = encodedQuotient(b, input)) {
          input = wide;
          Value bits = b.create<arith::BitcastOp>(loc, b.getI32Type(), input);
          Value shifted = b.create<arith::ShRUIOp>(loc, bits, word(24));
          sign = b.create<arith::AndIOp>(loc, shifted, word(128));
        }
      }
      auto fp8 = b.create<arith::TruncFOp>(loc, Float8E4M3FNType::get(fn.getContext()), input);
      auto encoded = b.create<arith::BitcastOp>(loc, b.getI8Type(), fp8);
      auto payload = b.create<arith::AndIOp>(
          loc, b.create<arith::ExtUIOp>(loc, b.getI32Type(), encoded), word(127));
      auto result = b.create<arith::TruncIOp>(
          loc, b.getI8Type(), b.create<arith::OrIOp>(loc, sign, payload));
      trunc.replaceAllUsesWith(result.getResult());
      trunc.erase();
      return;
    }
    // Saturating device conversions differ for overflow. The halfway
    // value 464 rounds to the even code 126. Larger magnitudes, including
    // infinities and every NaN, yield a signed NaN byte.
    auto large = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                         pack.magnitude, word(0x43e80000));
    auto nan = b.create<arith::OrIOp>(loc, pack.sign, word(127));
    auto invalid = b.create<arith::TruncIOp>(loc, b.getI8Type(), nan);
    auto fp8 = b.create<arith::TruncFOp>(loc, Float8E4M3FNType::get(fn.getContext()), pack.input);
    auto encoded = b.create<arith::BitcastOp>(loc, b.getI8Type(), fp8);
    auto result = b.create<arith::SelectOp>(loc, large, invalid, encoded);
    trunc.replaceAllUsesWith(result.getResult());
    trunc.erase();
  });
  return success();
}
} // namespace intentdsl::block
