#include "intentdsl/levels/execution/block/ir/TileQuotient.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/IR/TypeUtilities.h"

namespace intentdsl::block {
using namespace mlir;

// As in the FP8 encoding proof, for finite nonzero binary32 operands the
// ratio and both intermediates are normal in binary64. Reciprocal and
// product together err by < 2^-51 relative, or < 2^-27 binary32 ulps.
// A normal binary32 midpoint needs a 25-bit odd numerator, so x/y cannot
// equal it. Its distance is >= 1/(2*n) ulps for divisor significand n < 2^24.
// A subnormal binary32 tie may move, but both neighbors narrow to the
// same signed binary16 zero. This last argument does not cover BF16.
// Keep the intermediate RN32 rounding before the author's RN16 conversion.
bool widenHalfQuotient(arith::DivFOp div, int64_t registerWords) {
  auto tile = dyn_cast<RankedTensorType>(div.getType());
  if (!tile || !tile.hasStaticShape() || !tile.getElementType().isF32() ||
      !div->hasOneUse() || kir::getFastMathFlags(div) != arith::FastMathFlags::none ||
      compiler::effectiveDenormalMode(div) != llvm::DenormalMode::getIEEE())
    return false;
  auto narrow = dyn_cast<arith::TruncFOp>(*div->user_begin());
  if (!narrow || !getElementTypeOrSelf(narrow.getType()).isF16() ||
      narrow.getRoundingmodeAttr() || kir::getFastMathFlags(narrow) != arith::FastMathFlags::none ||
      compiler::effectiveDenormalMode(narrow) != llvm::DenormalMode::getIEEE())
    return false;
  auto *broadcast = div.getRhs().getDefiningOp();
  Value divisor = broadcast->getOperand(0);
  auto row = dyn_cast<RankedTensorType>(divisor.getType());
  // Two simultaneously live binary64 operands, with at least one
  // warp sharing the same binary64 division in each row.
  if (!row || !row.hasStaticShape() || !row.getElementType().isF32() ||
      row.getNumElements() > tile.getNumElements() / 32 ||
      tile.getNumElements() > registerWords / 4)
    return false;
  OpBuilder b(div);
  auto loc = div.getLoc();
  auto row64 = row.clone(b.getF64Type());
  auto tile64 = tile.clone(b.getF64Type());
  Value one = b.create<arith::ConstantOp>(loc, b.getOneAttr(row64));
  Value denominator = b.create<arith::ExtFOp>(loc, row64, divisor);
  Value inverse = b.create<arith::DivFOp>(loc, one, denominator);
  auto *scale = b.clone(*broadcast);
  scale->setOperand(0, inverse);
  scale->getResult(0).setType(tile64);
  Value numerator = b.create<arith::ExtFOp>(loc, tile64, div.getLhs());
  Value product = b.create<arith::MulFOp>(loc, numerator, scale->getResult(0));
  Value rounded = b.create<arith::TruncFOp>(loc, tile, product);
  div.replaceAllUsesWith(rounded);
  div.erase();
  if (broadcast->use_empty())
    broadcast->erase();
  return true;
}
} // namespace intentdsl::block
