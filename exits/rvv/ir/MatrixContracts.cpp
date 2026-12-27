#include "TaskTypes.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::rvv_pipeline {
using intentdsl::rvvhost::formatRVVScalar;
using intentdsl::rvvhost::TaskType;
using intentdsl::rvvhost::TaskTypeKind;

using namespace intentdsl::compiler;
using namespace mlir;

void registerRVVMatrixContracts(Pipeline &u) {
  cpu::registerPrivatePanelContract(u, "native-panels");

  auto add = [&](ImplementationContract c) {
    u.implementations.push_back(std::move(c));
  };

  {
    ImplementationContract c;
    c.name = "exp-u10";
    c.operation = "rvv_host.task_exp_u10";
    c.symbol = "intent_expf_u10_m1 / intent_expf_u10_m2 / intent_expf_u10_m4";
    c.source = ImplementationSource::Runtime;
    c.resource = "runtime/rvv/kernels/exp_u10.h";
    c.minimum = Reuse::Native;
    c.layout = "compact FP32 value tile, dynamic VL in the last strip";
    c.accumulator = "none";
    c.numerical = "SLEEF xexpf, <=1 ULP in binary32, including subnormal results";
    c.estimator = u.qualify("native-panels");
    c.costParameters = {"vector_bits", "vector_registers", "max_lmul_eighths"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      for (auto group : {4, 2, 1})
        if (p.features.count("exp_u10_m" + std::to_string(group)))
          return llvm::Error::success();
      return llvm::createStringError("native FP32 exponential disabled or unavailable");
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 1;
    tc.shape.minResults = tc.shape.maxResults = 1;
    // The carrier is an rvv_host task value. Check its element and shape
    // here as well as in the operation verifier at a boundary restart.
    tc.operandTypes = tc.resultTypes = {ScalarTypeKind::Any};
    tc.effects = EffectMask::None;
    tc.precondition = [](Operation *op, const TargetProfile &p) -> llvm::Error {
      auto fn = op->getParentOfType<func::FuncOp>();
      auto tile = dyn_cast<TaskType>(op->getOperand(0).getType());
      auto lmul = op->getAttrOfType<IntegerAttr>("lmul");
      auto *machine = p.services.get<cpu::RowMachine>();
      if (!fn || fn->hasAttr("kir.strict_numerics") || !tile ||
          tile.getKind() != TaskTypeKind::Value || !tile.getElementType().isF32() ||
          tile.getDims().empty() || tile != op->getResult(0).getType() ||
          llvm::any_of(tile.getDims(), [](int64_t n) { return n <= 0; }) ||
          !machine || !lmul || (lmul.getInt() != 1 && lmul.getInt() != 2 && lmul.getInt() != 4))
        return llvm::createStringError("invalid RVV exponential tile or numerical mode");
      for (auto group : {4, 2, 1})
        if (p.features.count("exp_u10_m" + std::to_string(group)) &&
            lmul.getInt() <= group && 7 * lmul.getInt() + 2 <= machine->ownerRegisters)
          return llvm::Error::success();
      return llvm::createStringError("exponential LMUL exceeds the available register budget");
    };
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "register-products";
    c.operation = "rvv_host.task_register_products";
    c.symbol = "vfmacc.vf / vfwmacc.vf / vfwmacc.vv";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("register_products"))
        return llvm::createStringError("RVV product packets unavailable");
      return llvm::Error::success();
    };
    c.layout = "half inputs, contiguous RHS columns, dense tuples for K streams";
    c.accumulator = "one FP32 sum per row, panel and column";
    c.numerical = "fused in K order unless the dot also permits reassociation";
    c.estimator = u.qualify("native-panels");
    c.costParameters = {"vector_bits", "vector_registers", "max_lmul_eighths"};
    TypedContract tc;
    tc.shape.minOperands = 4;
    tc.shape.maxOperands = 12;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 16;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::Any};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::Read;
    tc.precondition = [](Operation *op, const TargetProfile &p) -> llvm::Error {
      auto *machine = p.services.get<cpu::RowMachine>();
      if (!machine || !p.features.count("register_products") ||
          (op->getAttrOfType<BoolAttr>("widening_fma").getValue() &&
           !p.features.count("wide_half_fma")))
        return llvm::createStringError("RVV product lacks the selected half arithmetic");
      auto rows = op->getAttrOfType<IntegerAttr>("stream_rows").getInt();
      auto group = op->getAttrOfType<IntegerAttr>("lmul").getInt();
      auto width = cast<TaskType>(op->getResult(0).getType()).getDims().front();
      if (rows && (group > machine->panelRegisterGroup ||
          rvvhost::streamRegisters(rows, width, 2, group) > machine->ownerRegisters))
        return llvm::createStringError("K streams exceed the RVV register budget");
      if (op->getAttrOfType<BoolAttr>("join_panels").getValue() &&
          2 * width > machine->vectorBits / 32)
        return llvm::createStringError("joined product does not fit a register");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "signed-widening-products";
    c.operation = "rvv_host.task_widening_products";
    c.symbol = "vsext.vf2 / vwmacc.vx";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.available = [](const TargetProfile &p) -> llvm::Error {
      auto *machine = p.services.get<cpu::RowMachine>();
      if (!machine || machine->vectorBits < 128 || !machine->panelRegisterGroup ||
          !p.features.count("register_products"))
        return llvm::createStringError("signed widening products require native register panels");
      return llvm::Error::success();
    };
    c.layout = "row-strided signed byte operands, contiguous i32 lane results";
    c.accumulator = "one i32 vector per active output row";
    c.numerical = "signed i8 widened to i16 before multiplication, i32 modular sum in K order";
    c.estimator = u.qualify("native-panels");
    c.costParameters = {"vector_bits", "vector_registers", "max_lmul_eighths"};
    TypedContract tc;
    tc.shape.minOperands = 4;
    tc.shape.maxOperands = 7;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 4;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::Any};
    tc.accumulatorTypes = {ScalarTypeKind::I32};
    tc.effects = EffectMask::Read;
    tc.precondition = [](Operation *op, const TargetProfile &p) -> llvm::Error {
      auto *machine = p.services.get<cpu::RowMachine>();
      auto group = op->getAttrOfType<IntegerAttr>("lmul");
      if (!machine || !p.features.count("register_products") || !group ||
          group.getInt() < 1 || group.getInt() > machine->panelRegisterGroup ||
          (int64_t(op->getNumResults()) + 1) * group.getInt() + 2 > machine->ownerRegisters)
        return llvm::createStringError("signed widening product exceeds the RVV register budget");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "record-tile";
    c.operation = "rvv_host.task_record_tile";
    c.symbol = "intent_dot_q4_q8_tile / intent_dot_q4_q8_short";
    c.layout = "one or four unit-stride Q4_K records consume a Q8_K record";
    c.accumulator = "i16 to i32 widening reduction, then one f32 term per column";
    c.numerical = "signed byte by unsigned nibble, <=2 terms in i16 before widening";
    c.estimator = u.qualify("native-panels");
    c.costParameters = {"vector_bits", "vector_registers"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("record_tiles"))
        return llvm::createStringError("record_tiles unavailable for this register budget");
      return llvm::Error::success();
    };
    TypedContract tc;
    tc.shape.minOperands = 5;
    tc.shape.maxOperands = 8;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 4;
    tc.precondition = [](Operation *op, const TargetProfile &p) -> llvm::Error {
      unsigned columns = p.features.count("short_record_tiles") ? 1 : 4;
      if (op->getNumResults() != columns || op->getNumOperands() != columns + 4)
        return llvm::createStringError("record tile does not fit the target register groups");
      return llvm::Error::success();
    };
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::Read;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  auto checkMatrixProgram = [](Operation *op, StringRef expectedId) -> bool {
    for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
      if (p->getName().getStringRef() == "rvv_host.matrix_program") {
        auto impl = p->getAttrOfType<FlatSymbolRefAttr>("implementation");
        return impl && impl.getValue() == expectedId;
      }
    }
    return false;
  };

  {
    ImplementationContract c;
    c.name = "rvv-simd-fma";
    c.operation = "rvv_host.task_contract";
    c.symbol = "rvv_host.task_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands = "f32, f16, bf16 or i8 panels";
    c.layout = "strided LHS/RHS or packed row-major panels";
    c.accumulator = "f32 or si32";
    c.effects = "pure local contraction";
    c.numerical = "f32 multiply-accumulate or signed integer multiply-accumulate";
    c.estimator = u.qualify("native-panels");
    c.costParameters = {"vector_bits", "vector_registers", "workers"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      auto *rm = p.services.get<intentdsl::cpu::RowMachine>();
      if (!rm || rm->vectorBits < 128)
        return llvm::createStringError(
            "RVV SIMD contraction requires >=128-bit vector width");
      return llvm::Error::success();
    };
    c.verify = [checkMatrixProgram](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 2 || op->getNumResults() != 1)
        return failure();
      auto eng = op->getAttrOfType<StringAttr>("engine");
      auto ftz = op->getAttrOfType<BoolAttr>("allow_subnormal_ftz");
      auto kind = op->getAttrOfType<StringAttr>("kind");
      auto accAttr = op->getAttrOfType<TypeAttr>("acc_type");
      if (!eng || (eng.getValue() != "auto" && eng.getValue() != "vector") ||
          !ftz || ftz.getValue() || op->hasAttr("kir.storage") || !kind ||
          !accAttr)
        return failure();
      if (kind.getValue() != "outer_contract")
        return failure();
      std::string accSp = formatRVVScalar(accAttr.getValue());
      if (accSp != "f32" && accSp != "si32")
        return failure();
      if (checkMatrixProgram(op, "exits/rvv::rvv-simd-fma"))
        return success();
      for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
        if (p->getName().getStringRef() == "rvv_host.owner_program")
          return success(accSp == "f32");
      return failure();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 2;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::Any};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    tc.accumulatorTypes.push_back(ScalarTypeKind::I32);
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "rvv-f32-panel-fma";
    c.operation = "rvv_host.task_contract";
    c.symbol = "rvv_host.task_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands =
        "f32 panels (including host-widened f16|bf16) -> f32 RVV SIMD/RVV lanes";
    c.layout = "row-major [M, K] x packed [K, nr] f32 panels";
    c.accumulator = "f32 RVV vector/tile registers";
    c.effects = "pure local value contraction inside each RVV task";
    c.numerical = "IEEE-754 f32 FMA preserving subnormals, Inf, and qNaN";
    c.estimator = u.qualify("native-panels");
    c.costParameters = {"vector_bits", "vector_registers", "workers"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      auto *rm = p.services.get<intentdsl::cpu::RowMachine>();
      if (!rm || rm->vectorBits < 128)
        return llvm::createStringError(
            "RVV f32 panel FMA requires >=128-bit vector width");
      return llvm::Error::success();
    };
    c.verify = [checkMatrixProgram](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 2 || op->getNumResults() != 1)
        return failure();
      auto eng = op->getAttrOfType<StringAttr>("engine");
      auto ftz = op->getAttrOfType<BoolAttr>("allow_subnormal_ftz");
      auto kind = op->getAttrOfType<StringAttr>("kind");
      auto accAttr = op->getAttrOfType<TypeAttr>("acc_type");
      if (!eng || eng.getValue() != "auto" || !ftz || ftz.getValue() ||
          op->hasAttr("kir.storage") || !kind || !accAttr ||
          !accAttr.getValue().isF32())
        return failure();
      if (kind.getValue() != "outer_contract")
        return failure();
      for (Value opnd : op->getOperands()) {
        Type t = opnd.getType();
        if (t.isF32())
          continue;
        auto wt = dyn_cast<TaskType>(t);
        if (!wt || wt.getKind() != TaskTypeKind::Value ||
            !wt.getElementType().isF32() || wt.getDims().empty())
          return failure();
      }
      return success(
          checkMatrixProgram(op, "exits/rvv::rvv-f32-panel-fma"));
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 2;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::Any};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

}

void populateRVVMatrixContracts(intentdsl::cpu::MatrixMachine &m, int64_t v,
                                int64_t vectorRegisters) {
  m.independentPackingTeams = true;
  m.nativePanelProduct = false;
  m.f32OuterRegisters = std::max<int64_t>(1, vectorRegisters / 2);
  std::vector<std::tuple<int64_t, int64_t, int64_t>> nativeShapes{
      {4, 4 * v, 64}, {4, 2 * v, 64}, {8, 2 * v, 64}, {2, v, 32}};
  for (auto [r, c, d] : nativeShapes) {
    m.addContract(r, c, d, v, "exits/rvv", "rvv-simd-fma", "native-panels",
                  "any");
    m.addContract(r, c, d, v, "exits/rvv", "rvv-f32-panel-fma",
                  "native-panels", "f32");
    m.contracts.back().acceptsWidenedInput = true;
    // Keep one FP32 accumulator per row and one RHS fragment live. Count
    // register groups in units of VLEN, including space for the epilogue.
    if ((r + 2) * llvm::divideCeil(c, v) <= vectorRegisters) {
      m.addContract(r, c, d, v, "exits/rvv", "rvv-f32-panel-fma",
                    "native-panels", "f32");
      m.contracts.back().registerFma = true;
      m.contracts.back().supportsRoutedRegisterFma = true;
    }
  }
}
} // namespace intentdsl::rvv_pipeline
