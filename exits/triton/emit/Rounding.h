#pragma once
#include "intentdsl/Target/Translation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringExtras.h"

namespace intentdsl::triton_pipeline {
// tl.div_rn and tl.sqrt_rn accept fp32. Libdevice overloads both for fp64.
inline std::string roundedMath(const intentdsl::compiler::LocalOpView &v,
                               llvm::StringRef op, llvm::StringRef sep = ",") {
  auto prefix = mlir::getElementTypeOrSelf(v.resultType(0)).isF64()
                    ? "libdevice."
                    : "tl.";
  return (prefix + op + "_rn(" + llvm::join(v.operands(), sep) + ")").str();
}
} // namespace intentdsl::triton_pipeline
