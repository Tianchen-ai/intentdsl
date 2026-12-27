#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::kir {
// Checkpoints may predate the explicit contraction attribute. Absence
// cannot authorize contraction, even when the target has a fused body.
inline bool permitsContraction(mlir::func::FuncOp fn) {
  if (!fn || fn->hasAttr("kir.strict_numerics"))
    return false;
  auto attr = fn->getAttrOfType<mlir::StringAttr>("kir.fp_contract");
  return attr && attr.getValue() == "on";
}

// This is the resident contraction's internal reduction permission. It
// does not authorize regrouping an enclosing state update or permuting K.
// A local arithmetic annotation supersedes the default dot policy.
inline bool permitsResidentDotRegrouping(mlir::func::FuncOp fn, mlir::Operation *dot) {
  if (!fn || fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<mlir::StringAttr>("kir.normalization") == "source")
    return false;
  auto flags = dot->getAttrOfType<mlir::arith::FastMathFlagsAttr>("fastmath");
  return !dot->hasAttr("fastmath") ||
         (flags && mlir::arith::bitEnumContainsAll(flags.getValue(),
                                                    mlir::arith::FastMathFlags::reassoc));
}

// Matrix units whose manuals leave subnormal handling unspecified need an
// explicit widened product when the source environment must be preserved.
inline bool requiresSourceDot(mlir::Operation *op, mlir::Type element) {
  auto fn = op->getParentOfType<mlir::func::FuncOp>();
  bool scaled = op->getName().stripDialect() == "scaled_contract";
  if (!fn || (!scaled && !element.isBF16() && !element.isF16()))
    return false;
  auto mode =
      fn->getAttrOfType<mlir::StringAttr>(scaled             ? "kir.fp8_dot"
                                          : element.isBF16() ? "kir.bf16_dot"
                                                             : "kir.f16_dot");
  if (!mode)
    return false;
  return mode == "fp32-product" ||
         (op->hasAttr("denormal-fp-math")
              ? !intentdsl::compiler::allowsSubnormalFlush(op)
              : mode == "source");
}

// Query the resolved contract of a structurally proven BF16 x BF16 -> FP32 dot.
// A local denormal override takes precedence over the target default.
inline bool permitsBf16Dot(mlir::Operation *op) {
  auto fn = op->getParentOfType<mlir::func::FuncOp>();
  if (!fn)
    return false;
  auto product = fn->getAttrOfType<mlir::StringAttr>("kir.bf16_dot");
  if (product == "fp32-product")
    return false;
  if (op->hasAttr("denormal-fp-math") || product != "native")
    return intentdsl::compiler::allowsSubnormalFlush(op);
  return true;
}
} // namespace intentdsl::kir
