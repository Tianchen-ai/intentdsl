#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/Analysis/Contract.h"
#include "mlir/IR/BuiltinTypes.h"

namespace intentdsl::bangc_pipeline {
inline std::optional<int64_t> approximateScratch(mlir::Operation *op) {
  using namespace mlir;
  StringRef name = op->getName().getStringRef();
  if (name != "block.sqrt" && name != "block.div")
    return {};
  auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  auto flags = name == "block.sqrt" ? arith::FastMathFlags::afn
                                    : arith::FastMathFlags::arcp;
  if (!out || out.getRank() != 2 || !out.getElementType().isF32() ||
      !arith::bitEnumContainsAll(intentdsl::compiler::effectiveFastMath(op), flags) ||
      (name == "block.sqrt" && (!intentdsl::compiler::allowsInputSubnormalFlush(op) ||
                                !intentdsl::compiler::allowsOutputSubnormalFlush(op))))
    return {};
  unsigned tiles = 0;
  for (auto v : op->getOperands()) {
    if (auto t = dyn_cast<RankedTensorType>(v.getType())) {
      if (!t.getElementType().isF32() ||
          (t.getRank() != 2 && !(name == "block.div" && t.getRank() == 1)))
        return {};
      tiles += t.getRank() == 2;
    } else if (!v.getType().isF32()) {
      return {};
    }
  }
  if (!tiles)
    return {};
  auto rhs = name == "block.div"
                 ? dyn_cast<RankedTensorType>(op->getOperand(1).getType())
                 : RankedTensorType{};
  bool vecDivisor = rhs && rhs.getRank() == 2;
  if (name == "block.div" && !vecDivisor)
    return 0;
  if (name == "block.div" && (!intentdsl::compiler::allowsInputSubnormalFlush(op) ||
                              !intentdsl::compiler::allowsOutputSubnormalFlush(op)))
    return 5 * sizeof(float);
  return tiles == 2 ? sizeof(float) : 0;
}
inline std::optional<int64_t>
approximateOpScratch(mlir::Operation *op,
                     const intentdsl::compiler::TargetProfile &profile) {
  using namespace mlir;
  auto hasImpl = [&](StringRef impl) {
    if (auto err = profile.checkImplementation(impl)) {
      llvm::consumeError(std::move(err));
      return false;
    }
    return true;
  };
  StringRef name = op->getName().getStringRef();
  if (name == "math.sqrt") {
    if (op->getNumResults() != 1 || !op->getResult(0).getType().isF32() ||
        !intentdsl::compiler::hasFastMath(op, arith::FastMathFlags::afn,
                                    profile.numerical) ||
        !intentdsl::compiler::allowsSubnormalFlush(op, profile.numerical) ||
        !hasImpl("exits/bangc::approximate-sqrt"))
      return {};
    return 0;
  }
  if (name == "arith.divf") {
    if (op->getNumResults() != 1 || !op->getResult(0).getType().isF32() ||
        !intentdsl::compiler::hasFastMath(op, arith::FastMathFlags::arcp,
                                    profile.numerical))
      return {};
    if (intentdsl::compiler::allowsSubnormalFlush(op, profile.numerical) &&
        hasImpl("exits/bangc::reciprocal-product"))
      return int64_t(sizeof(float));
    if (hasImpl("exits/bangc::guarded-reciprocal-product"))
      return int64_t(5 * sizeof(float));
    return {};
  }
  return approximateScratch(op);
}
inline int32_t streamCmpfPredCode(mlir::arith::CmpFPredicate p, bool swapped) {
  if (swapped) {
    switch (p) {
    case mlir::arith::CmpFPredicate::OGT:
      p = mlir::arith::CmpFPredicate::OLT;
      break;
    case mlir::arith::CmpFPredicate::OGE:
      p = mlir::arith::CmpFPredicate::OLE;
      break;
    case mlir::arith::CmpFPredicate::OLT:
      p = mlir::arith::CmpFPredicate::OGT;
      break;
    case mlir::arith::CmpFPredicate::OLE:
      p = mlir::arith::CmpFPredicate::OGE;
      break;
    default:
      break;
    }
  }
  switch (p) {
  case mlir::arith::CmpFPredicate::OEQ:
    return 1;
  case mlir::arith::CmpFPredicate::OGT:
    return 2;
  case mlir::arith::CmpFPredicate::OGE:
    return 3;
  case mlir::arith::CmpFPredicate::OLT:
    return 4;
  case mlir::arith::CmpFPredicate::OLE:
    return 5;
  case mlir::arith::CmpFPredicate::ONE:
    return 6;
  case mlir::arith::CmpFPredicate::UNE:
    return 7;
  default:
    return 0;
  }
}
}
