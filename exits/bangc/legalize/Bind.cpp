#include "../capabilities/VectorMath.h"
#include "intentdsl/levels/storage/dsa/Dialect.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;
namespace intentdsl::bangc_pipeline {
using namespace intentdsl::compiler;
void matrixLibraryPatterns(Pipeline &, DialectGate &);
void splitExternalCarries(func::FuncOp);
void quantizedPanelPatterns(Pipeline &, DialectGate &);
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &);
namespace {
struct Legalize : PassWrapper<Legalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Legalize)
  unsigned phase;
  explicit Legalize(unsigned step) : phase(step) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::bangc_src::BangcSrcDialect, intentdsl::dsa::SupplyDialect,
                    scf::SCFDialect, arith::ArithDialect>();
  }

  void runOnOperation() final {
    auto f = *getOperation().getOps<func::FuncOp>().begin();
    if (phase == 2) {
      // Lowering spells scalar SSA definitions as separate C statements.
      // CNCC's "on" permits contraction within a generated expression only.
      auto policy = f->getAttrOfType<StringAttr>("kir.fp_contract");
      getOperation()->setAttr("bangc.fp_contract", StringAttr::get(
          f.getContext(), !policy || policy == "off" ? "off" : "on"));
    }
    if (intentdsl::dsa::hasMatrixLaunch(f) || intentdsl::dsa::hasOwnerSchedule(f)) {
      if (phase == 2) {
        splitExternalCarries(f);
        stampScfCarryIds(getOperation());
      }
      return;
    }
    Builder b(&getContext());
    auto layout = f->getAttrOfType<DictionaryAttr>("dsa.layout");
    if (layout && layout.contains("library_impl")) {
      if (phase == 0) {
        f->setAttr("bangc.space", b.getStringAttr("external.cnnl"));
        f->setAttr("bangc.participant", b.getStringAttr("host-queue"));
        return;
      }
      if (phase == 1) {
        auto kind = layout.getAs<StringAttr>("library_kind");
        auto &call = f.front().front();
        if (!kind || call.getName().getStringRef() != "dsa.library_call") {
          f.emitError("missing dsa.library_call for external library supply");
          signalPassFailure();
          return;
        }
        call.setAttr("bangc.primitive",
                     b.getStringAttr(("cnnl_" + kind.getValue()).str()));
        return;
      }
      if (failed(lowerLibraryToCallable(getOperation())))
        signalPassFailure();
      return;
    }
    f.emitError("expected a matrix, owner, or external CNNL program");
    signalPassFailure();
  }
};
LogicalResult verify(ModuleOp m, const TargetProfile &p, unsigned stage) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return failure();
  auto fn = *funcs.begin();
  if (stage == 2 && !fn.empty() && !fn.front().empty()) {
    auto top = fn.front().front().getName().getStringRef();
    if (top == "bangc_src.matrix_program")
      return verifyCallableMatrix(m, p);
    if (top == "bangc_src.row_program")
      return verifyCallableRows(m, p);
    if (top == "bangc_src.ordered_program")
      return verifyCallableOrdered(m, p);
    return failure();
  }
  if (stage == 2)
    return failure();
  if (failed(intentdsl::dsa::verifyProgram(m, p, true)))
    return failure();
  if (intentdsl::kir::orderedOwners(fn) || intentdsl::dsa::hasOwnerSchedule(fn) ||
      intentdsl::dsa::hasMatrixLaunch(fn))
    return success();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  if (layout && layout.contains("library_impl")) {
    if (fn->getAttrOfType<StringAttr>("bangc.space") != "external.cnnl" ||
        fn->getAttrOfType<StringAttr>("bangc.participant") != "host-queue")
      return fn.emitError("missing external CNNL participant mapping");
    if (stage > 0) {
      auto kind = layout.getAs<StringAttr>("library_kind");
      auto &call = fn.front().front();
      if (!kind || call.getName().getStringRef() != "dsa.library_call" ||
          call.getAttrOfType<StringAttr>("bangc.primitive") !=
              ("cnnl_" + kind.getValue()).str())
        return fn.emitError("external library call primitive mismatch");
    }
    return success();
  }
  return fn.emitError("expected a matrix, owner, or external CNNL program");
}
} // namespace
void dmaCost(Pipeline &);
void panelCost(Pipeline &);
void registerCNNL(Pipeline &);
void localMaskPatterns(Pipeline &);
void halfConversion(Pipeline &);
void bind(Pipeline &u) {
  u.semantics.push_back(
      {"exp-accuracy",
        "ordinary FP32 natural and base-2 exponential",
        "torch.softmax on MLU370",
        "u10",
        "torch.softmax -> torch_mlu::ops::cnnl_softmax_out_internal -> "
        "cnnlSoftmaxForward_v2 (CNNL_SOFTMAX_ACCURATE, "
        "CNNL_COMPUTATION_HIGH_PRECISION; MLU370 [256, 4096] FP32 vs FP64 "
        "max_abs 1.62e-9). Ordinary vector exp/exp2 uses range reduction "
        "and FP32 polynomials (<=1 ULP including subnormal outputs). With "
        "fastmath<afn> (LLVM LangRef: Fast-Math Flags, afn), BANG C keeps "
        "u10 for FP32 row domains. Other domains may select "
        "__bang_active_exphp (cncc bang_device_functions_math.h; MLU370 "
        "[-15, 15] max relative error 8.88e-4).",
        [](const intentdsl::compiler::TargetProfile &p, const llvm::json::Object &)
            -> std::optional<intentdsl::compiler::SemanticChoice> {
          if (p.name != "bangc")
            return std::nullopt;
          auto flags = p.numerical.defaultFastMath;
          if (auto *policy = p.services.get<intentdsl::kir::FastMathPolicy>();
              policy && policy->explicitFastMath)
            flags = policy->defaultFlags;
          bool afn = mlir::arith::bitEnumContainsAll(
              flags, mlir::arith::FastMathFlags::afn);
          return intentdsl::compiler::SemanticChoice{
              afn ? "exphp" : "u10", afn ? "configuration" : "reference",
              "kir.exp_accuracy", afn ? "Explicit afn fast-math policy" : ""};
        }});
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "bf16", "torch.bmm on MLU370", "native",
      "torch.bmm -> torch_mlu::ops::cnnl_baddbmm_out_internal -> "
      "cnnlStrideBatchMatMul_v3, BF16 inputs and FP32 "
      "accumulation. "
      "MLU370: 256 products 2^-127 * 2^119 and 2^-100 * 2^-33 both give zero "
      "(IEEE results of 1 and 2^-125 in the two BF16 dot-product tests).");
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "f16", "torch.bmm on MLU370", "ieee",
      "torch.bmm -> torch_mlu::ops::cnnl_baddbmm_out_internal -> "
      "cnnlStrideBatchMatMul_v3 / cnnlBatchMatMulBCast_v2, FP16 inputs and "
      "FP32 accumulation. MLU370: 256 products 2^-24 * 2^15 = 0.5, 256 "
      "products 2^-14 * 2^-14 = 2^-20, 16384 products 2^-14 * 2^-14 = 2^-14, "
      "and __bang_conv 256 products 2^-24 * 2^-24 = 2^-40 (all match IEEE).");
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "fp8", "Cambricon BANG C matrix operations", "undocumented",
      "MLU370 cncc 4.7 neuware headers: matrix-unit subnormal and "
      "intermediate-rounding guarantees not found.");
  registerCNNL(u);
  dmaCost(u);
  panelCost(u);
  rowContracts(u);
  addressOptimization(u);
  halfConversion(u);
  u.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::bangc_src::BangcSrcDialect, scf::SCFDialect,
             arith::ArithDialect>();
  };
  unsigned stage = 0;
  for (StringRef name : {"bound", "legal", "callable"}) {
    u.boundaries.push_back(
        {name.str(),
          [stage](OpPassManager &pm, const TargetProfile &) {
            if (stage == 1)
              intentdsl::kir::legalizeElementwise(pm, intentdsl::kir::MathTarget::BangC);
            if (stage == 2)
              intentdsl::kir::legalizeArithmetic(pm,intentdsl::kir::MathTarget::BangC);
            pm.addPass(std::make_unique<Legalize>(stage));
            if (stage == 2) legalizeAddressing(pm);
            return llvm::Error::success();
          },
          [stage](ModuleOp m, const TargetProfile &p) {
            return verify(m, p, stage);
          }});
    ++stage;
  }
  ownerSchedulePatterns(u, u.boundaries.back().gate);
  scalarOwnerPatterns(u, u.boundaries.back().gate);
  localMapPatterns(u, u.boundaries.back().gate);
  localMaskPatterns(u);
  panelContractPatterns(u, u.boundaries.back().gate);
  quantizedPanelPatterns(u, u.boundaries.back().gate);
  matrixLibraryPatterns(u, u.boundaries.back().gate);
  panelReducePatterns(u, u.boundaries.back().gate);
  ExitImplementation exit;
  exit.capabilities = capabilities;
  exit.terminal = rowPrinter();
  u.exit = std::move(exit);
}
} // namespace intentdsl::bangc_pipeline
