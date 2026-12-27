#include "GroupedExtrema.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::block {
using namespace mlir;
namespace {
// A rounded binary64 reciprocal r suffices for correctly rounded binary32
// division if |r*d - 1| <= 2^-54. The product of the 53- and 24-bit
// significands is exact in binary128, as is the residual near one.
std::optional<APFloat> widenedReciprocal(APFloat d) {
  constexpr auto rn = APFloat::rmNearestTiesToEven;
  bool lost;
  d.convert(APFloat::IEEEdouble(), rn, &lost);
  APFloat inverse(1.);
  inverse.divide(d, rn);
  auto wide = [&](APFloat v) {
    v.convert(APFloat::IEEEquad(), rn, &lost);
    return v;
  };
  APFloat error = wide(inverse);
  error.multiply(wide(d), rn);
  error.subtract(wide(APFloat(1.)), rn);
  error.clearSign();
  if (error.compare(wide(APFloat(0x1p-54))) == APFloat::cmpGreaterThan)
    return std::nullopt;
  // Exact f32 midpoints (including subnormal ones) survive the f64
  // multiply because the perturbation is below half a binary64 ulp.
  // Otherwise write |x/d| in f32 ulps as m*2^k/n, m,n < 2^24. For k>=0
  // the denominator is <2^24. For k<0 and a value >=1/4 ulp, it is
  // <=4*m. Thus the distance to a midpoint exceeds 2^-27 ulp, while
  // reciprocal and multiply rounding together cause <2^-28 ulp.
  return inverse;
}
} // namespace

LogicalResult simplifyConstantDivisions(func::FuncOp fn, const compiler::TargetProfile &target) {
  if (!target.features.count("exact-constant-division") ||
      !target.features.count("native-binary64-math") || fn->hasAttr("kir.strict_numerics") ||
      fn.empty() || fn.front().empty() || !fn.front().front().hasAttr("block.row_projection"))
    return success();
  fn.walk([](arith::DivFOp div) {
    APFloat divisor(0.f);
    if (!div.getType().isF32() || !matchPattern(div.getRhs(), m_ConstantFloat(&divisor)) ||
        !divisor.isNormal() || kir::getFastMathFlags(div) != arith::FastMathFlags::none ||
        compiler::effectiveDenormalMode(div) != llvm::DenormalMode::getIEEE())
      return;
    auto loc = div.getLoc();
    OpBuilder b(div);
    Value lhs = div.getLhs();
    APFloat reciprocal(0.f);
    if (!divisor.getExactInverse(&reciprocal) || !reciprocal.isNormal()) {
      auto inverse = widenedReciprocal(divisor);
      if (!inverse)
        return;
      reciprocal = std::move(*inverse);
      lhs = b.create<arith::ExtFOp>(loc, b.getF64Type(), lhs);
    }
    auto scale = b.create<arith::ConstantOp>(loc, FloatAttr::get(lhs.getType(), reciprocal));
    Value result = b.create<arith::MulFOp>(loc, lhs, scale);
    if (result.getType().isF64())
      result = b.create<arith::TruncFOp>(loc, b.getF32Type(), result);
    result.getDefiningOp()->setDiscardableAttrs(llvm::to_vector(div->getDiscardableAttrs()));
    div.replaceAllUsesWith(result);
    div.erase();
  });
  return success();
}
} // namespace intentdsl::block
