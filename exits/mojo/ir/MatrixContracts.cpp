#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::mojo_pipeline {
using namespace intentdsl::compiler;
using namespace mlir;

void registerMatrixContracts(Pipeline &u) {
  cpu::registerPrivatePanelContract(u, "member-primitive");
  auto add = [&](ImplementationContract c) {
    u.implementations.push_back(std::move(c));
  };

  {
    ImplementationContract c;
    c.name = "stream-f32";
    c.operation = "mojo_row.stream_store";
    c.symbol = "Pointer.unsafe_store[non_temporal=True]";
    c.source = ImplementationSource::Builtin;
    c.layout = "one FP32 cache line with runtime alignment check and worker fence";
    c.numerical = "store all sixteen lanes unchanged";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("streaming_stores") || !p.features.count("avx512f"))
        return llvm::createStringError("streaming output requires enabled AVX-512 stores");
      return llvm::Error::success();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 3;
    tc.shape.minResults = tc.shape.maxResults = 0;
    tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::Index};
    tc.effects = EffectMask::Write;
    tc.precondition = [](Operation *op, const TargetProfile &) -> llvm::Error {
      auto *address = op->getOperand(1).getDefiningOp();
      auto v = dyn_cast<VectorType>(op->getOperand(2).getType());
      if (!address || address->getName().getStringRef() != "mojo_row.address" ||
          address->getOperand(0) != op->getOperand(0) || !v || v.isScalable() ||
          v.getShape() != ArrayRef<int64_t>{16} || !v.getElementType().isF32())
        return llvm::createStringError("streaming output requires a single addressed FP32 line");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "gather-f32-i32";
    c.operation = "mojo_row.masked_gather_dword";
    c.symbol = "llvm.x86.avx512.mask.gather.dps.512";
    c.source = ImplementationSource::Builtin;
    c.layout = "wide base with sixteen signed i32 offsets at four bytes per element";
    c.numerical = "preserve FP32 bits and pass through inactive lanes without reading them";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("avx512f") || !p.features.count("dword_gather"))
        return llvm::createStringError("signed dword gather requires an enabled AVX-512 packet");
      return llvm::Error::success();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 5;
    tc.shape.minResults = tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::Index,
                       ScalarTypeKind::I32, ScalarTypeKind::I1};
    tc.resultTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::Read;
    tc.precondition = [](Operation *op, const TargetProfile &) -> llvm::Error {
      auto *addr = op->getOperand(1).getDefiningOp();
      auto strides = addr ? addr->getAttrOfType<DenseI64ArrayAttr>("strides")
                          : DenseI64ArrayAttr();
      auto mem = dyn_cast<MemRefType>(op->getOperand(0).getType());
      if (!mem || !addr || addr->getName().getStringRef() != "mojo_row.address" ||
          !addr->getNumOperands() || addr->getOperand(0) != op->getOperand(0) ||
          !strides || strides.empty() || strides.size() != size_t(mem.getRank()) ||
          strides.asArrayRef().back() != 1)
        return llvm::createStringError("dword gather requires a matching unit-stride view");
      for (Value value : {op->getOperand(2), op->getOperand(3), op->getOperand(4),
                          Value(op->getResult(0))}) {
        auto v = dyn_cast<VectorType>(value.getType());
        if (!v || v.isScalable() || v.getShape() != ArrayRef<int64_t>{16})
          return llvm::createStringError("dword gather needs a single sixteen-lane vector");
      }
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "indexed-panel-ordered";
    c.operation = "cpu.indexed_panel";
    c.symbol = "indexed-register-update";
    c.layout = "packed RHS rows with relative i32 offsets and private FP32 output";
    c.accumulator = "one SIMD packet per strip in stored reduction order";
    c.numerical = "FP32 in stored order, separate rounding unless a widened FP16 "
                  "product and its single consuming add both permit contraction";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits", "vector_registers"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      auto *m = p.services.get<cpu::RowMachine>();
      if (!m || !m->privatePanelBytes || m->indexedPanelProduct.empty() ||
          m->ownerRegisters < 8 || !m->vectorPrivateTransfers)
        return llvm::createStringError("no indexed SIMD panel capacity");
      return llvm::Error::success();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 5;
    tc.shape.minResults = tc.shape.maxResults = 0;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.effects = EffectMask::ReadWrite;
    tc.precondition = [](Operation *op, const TargetProfile &p) -> llvm::Error {
      auto mm = dyn_cast<cpu::IndexedPanel>(op);
      auto fn = op->getParentOfType<func::FuncOp>();
      auto *m = p.services.get<cpu::RowMachine>();
      if (!mm || !fn || !m || m->vectorBits < 32 ||
          mm.getWidth() % (m->vectorBits / 32) ||
          mm.getWidth() / (m->vectorBits / 32) + 3 > m->ownerRegisters)
        return llvm::createStringError("indexed product requires complete SIMD strips");
      if (op->hasAttr("cpu.indexed_fma") &&
          (fn->hasAttr("kir.strict_numerics") ||
           !intentdsl::kir::permitsContraction(fn)))
        return llvm::createStringError("indexed FMA requires contraction permission");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  for (bool native : {false, true}) {
    ImplementationContract c;
    c.name = native ? "round-bf16-guarded" : "round-bf16";
    c.operation = "mojo_row.epilogue_round_bf16";
    c.symbol = native ? "round_bf16_guarded" : "round_bf16";
    if (native) {
      c.source = ImplementationSource::Runtime;
      c.resource = "runtime/mojo/kernels/round_bf16.mojo";
    }
    c.layout = "elementwise, unchanged lane order";
    c.accumulator = "none";
    c.numerical = "round to nearest even, preserve signed subnormals and quiet NaN payloads";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits"};
    c.available = [native](const TargetProfile &p) -> llvm::Error {
      if (native && !p.features.count("guarded-bf16-round"))
        return llvm::createStringError("guarded BF16 conversion requires AVX-512 BF16");
      return llvm::Error::success();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 1;
    tc.shape.minResults = tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::F32};
    tc.resultTypes = {ScalarTypeKind::BF16};
    tc.precondition = [native](Operation *op, const TargetProfile &) -> llvm::Error {
      auto width = op->getAttrOfType<IntegerAttr>("width");
      Type src = op->getOperand(0).getType(), dst = op->getResult(0).getType();
      // Owner projection represents fixed packets by ranked tensors,
      // while the direct matrix path retains vector packets.
      auto packet = dyn_cast<ShapedType>(dst);
      if (!width || (packet ? (!isa<RankedTensorType, VectorType>(dst) ||
                               !packet.hasStaticShape() || packet.getRank() != 1 ||
                               (isa<VectorType>(dst) && cast<VectorType>(dst).isScalable()) ||
                               src != packet.clone(Float32Type::get(op->getContext())))
                            : !src.isF32() || !dst.isBF16()) ||
          width.getInt() != (packet ? packet.getNumElements() : 1) ||
          (native && width.getInt() != 16 && width.getInt() != 32))
        return llvm::createStringError("invalid BF16 conversion width");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    add(std::move(c));
  }

  for (bool maximum : {false, true}) {
    ImplementationContract c;
    c.name = maximum ? "maximum-tree" : "minimum-tree";
    c.source = ImplementationSource::Expansion;
    c.operation = maximum ? "arith.maxnumf" : "arith.minnumf";
    c.symbol = maximum ? "simd-maximum-number" : "simd-minimum-number";
    c.layout = "contiguous SIMD strips with independent vector carries";
    c.accumulator = "FP32 numeric bound";
    c.numerical = "permutable reduction from the matching infinity, ignore NaN inputs";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits", "vector_registers"};
    c.available = [](const TargetProfile &) { return llvm::Error::success(); };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 2;
    tc.shape.minResults = tc.shape.maxResults = 1;
    tc.operandTypes = tc.resultTypes = {ScalarTypeKind::F32};
    tc.precondition = [maximum](Operation *op, const TargetProfile &p) -> llvm::Error {
      auto loop = dyn_cast_or_null<scf::ForOp>(op->getParentOp());
      auto fn = op->getParentOfType<func::FuncOp>();
      auto *m = p.services.get<cpu::RowMachine>();
      if (!loop || !fn || !m || m->ownerRegisters < 8 ||
          fn->hasAttr("kir.strict_numerics") || loop->hasAttr("kir.sequential_state") ||
          fn->getAttr("kir.normalization") == StringAttr::get(fn.getContext(), "source") ||
          !loop->hasAttrOfType<UnitAttr>("kir.permutable_reduction") ||
          !loop->hasAttrOfType<UnitAttr>("kir.reassociate") ||
          loop.getNumResults() != 1 || loop.getYieldedValues()[0] != op->getResult(0) ||
          !llvm::is_contained(op->getOperands(), loop.getRegionIterArgs()[0]) ||
          kir::hasFastMath(op, arith::FastMathFlags::ninf))
        return llvm::createStringError("extrema tree requires a permutable numeric fold");
      auto seed = loop.getInitArgs()[0].getDefiningOp<arith::ConstantOp>();
      auto fp = seed ? dyn_cast<FloatAttr>(seed.getValue()) : FloatAttr{};
      if (!fp || !fp.getValue().isInfinity() || fp.getValue().isNegative() != maximum)
        return llvm::createStringError("extrema tree requires the corresponding infinite bound");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "record-tree";
    c.operation = "cpu.record_merge";
    c.symbol = "simd-partial-tree";
    c.layout = "one vector per field, unit-stride leaves, scalar tail";
    c.accumulator = "unchanged field types";
    c.numerical = "permutable reduce only, original binary combiner";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits", "vector_registers"};
    c.available = [](const TargetProfile &) { return llvm::Error::success(); };
    TypedContract tc;
    tc.shape.minOperands = 4;
    tc.shape.minResults = 2;
    tc.operandTypes = tc.resultTypes = {
        ScalarTypeKind::I1, ScalarTypeKind::I32, ScalarTypeKind::I64,
        ScalarTypeKind::F32, ScalarTypeKind::F64};
    // Effects of the nested combiner are recursive. Check the full region.
    tc.verifyEffectsInterface = false;
    tc.precondition = [](Operation *op, const TargetProfile &) -> llvm::Error {
      auto fn = op->getParentOfType<func::FuncOp>();
      if (!fn || fn->hasAttr("kir.strict_numerics") ||
          fn->getAttr("kir.normalization") == StringAttr::get(fn.getContext(), "source") ||
          !op->hasAttrOfType<UnitAttr>("kir.permutable_reduction") ||
          !isMemoryEffectFree(op))
        return llvm::createStringError("partial tree requires a pure permutable reduction");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "exp-u10";
    c.operation = "mojo_row.exp_u10";
    c.symbol = "intent_expf_u10";
    c.source = ImplementationSource::Runtime;
    c.resource = "runtime/mojo/kernels/exp_u10.mojo";
    c.minimum = Reuse::Native;
    c.layout = "scalar or SIMD lanes";
    c.accumulator = "none";
    c.numerical = "SLEEF xexpf, <=1 ULP in binary32, including subnormal results";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits"};
    c.available = [](const TargetProfile &) { return llvm::Error::success(); };
    c.verify = [](Operation *op) {
      return success(op->getNumOperands() == 1 && op->getNumResults() == 1 &&
                     op->getOperand(0).getType() == op->getResult(0).getType() &&
                     getElementTypeOrSelf(op->getResult(0).getType()).isF32());
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 1;
    tc.shape.minResults = tc.shape.maxResults = 1;
    tc.operandTypes = tc.resultTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }
  {
    ImplementationContract c;
    c.name = "exp2-u10";
    c.operation = "mojo_row.exp2_u10";
    c.symbol = "intent_exp2f_u10";
    c.source = ImplementationSource::Runtime;
    c.resource = "runtime/mojo/kernels/exp2_u10.mojo";
    c.minimum = Reuse::Native;
    c.layout = "scalar or SIMD lanes";
    c.accumulator = "none";
    c.numerical = "SLEEF xexp2f, <=1 ULP in binary32, including subnormal results";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits"};
    c.available = [](const TargetProfile &) { return llvm::Error::success(); };
    c.verify = [](Operation *op) {
      return success(op->getNumOperands() == 1 && op->getNumResults() == 1 &&
                     op->getOperand(0).getType() == op->getResult(0).getType() &&
                     getElementTypeOrSelf(op->getResult(0).getType()).isF32());
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 1;
    tc.shape.minResults = tc.shape.maxResults = 1;
    tc.operandTypes = tc.resultTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }
  {
    ImplementationContract c;
    c.name = "simd-fma";
    c.operation = "mojo_row.simd_fma";
    c.symbol = "std.math.fma";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands = "f32|f16|bf16|i8 widened to f32|i32 SIMD lanes";
    c.layout = "row-major or arbitrary strided LHS/RHS, optional [K,nr] panels";
    c.accumulator = "f32 or i32 SIMD registers";
    c.effects = "pure register arithmetic";
    c.numerical = "IEEE-754 f32 FMA preserving subnormals, Inf, and NaN; exact i32 MAC";
    c.estimator = u.qualify("register-block");
    c.costParameters = {"vector_bits", "workers"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      auto *rm = p.services.get<intentdsl::cpu::RowMachine>();
      if (!rm || rm->vectorBits < 128)
        return llvm::createStringError("SIMD FMA requires >=128-bit CPU SIMD");
      return llvm::Error::success();
    };
    c.verify = [](Operation *op) -> LogicalResult {
      if (auto ci = dyn_cast<ContractOpInterface>(op))
        return success(succeeded(ci.verifyShapeAndTypes()) &&
                       succeeded(ci.verifyLayoutAndAddressSpace()));
      return failure();
    };
    TypedContract tc;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 3;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.shape.operandRanks = {1, 1, 1};
    tc.shape.resultRanks = {1};
    tc.shape.sameFirstOperandAndResultShape = true;
    tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::I32};
    tc.resultTypes = {ScalarTypeKind::F32, ScalarTypeKind::I32};
    tc.accumulatorTypes = {ScalarTypeKind::F32, ScalarTypeKind::I32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  for (StringRef mode : {"record-widened", "record-vnni", "record-vnni-pairs",
                         "record-vnni-quad"}) {
    bool quad = mode == "record-vnni-quad";
    bool native = mode != "record-widened", pairs = quad || mode == "record-vnni-pairs";
    ImplementationContract c;
    c.name = mode.str();
    c.operation = quad ? "mojo_row.record_quad" : "mojo_row.record_product";
    c.symbol = quad ? "intent_dot_q4_q8_quad"
                     : pairs ? "intent_dot_q4_q8_pairs"
                     : native ? "intent_dot_q4_q8_vnni" : "intent_dot_q4_q8";
    c.source = native ? ImplementationSource::Runtime : ImplementationSource::Builtin;
    if (native)
      c.resource = "runtime/mojo/kernels/record_vnni.mojo";
    c.minimum = Reuse::Native;
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits", "vector_registers"};
    c.layout = native ? "one contiguous Q4_K and Q8_K pair, unaligned byte offsets"
                      : "independently strided bytes of one Q4_K and Q8_K pair";
    c.accumulator = "signed int32 sums and widened signed bias correction";
    c.numerical = "exact integer products, original FP32 group scale and subtraction";
    if (pairs)
      c.numerical += ". Each unsigned 4-bit by signed byte pair has magnitude <= 3840, "
                     "so signed word saturation is unreachable before the VNNI dword sum";
    if (quad) {
      c.layout = "four Q4_K offsets, one shared Q8_K offset, unit byte strides";
      c.numerical += ". Four independent integer trees, no reassociation of FP32 groups";
    }
    c.available = [native, pairs, quad](const TargetProfile &p) -> llvm::Error {
      if (!native) return llvm::Error::success();
      if (pairs && !p.features.count("record_pairs"))
        return llvm::createStringError("paired record dot requires AVX-512BW and AVX2");
      auto *m = p.services.get<cpu::RowMachine>();
      if (!m || !p.features.count("record_vnni") || m->vectorBits != 512 ||
          m->ownerRegisters < 16)
        return llvm::createStringError("record dot requires AVX-512 VNNI and 16 registers");
      if (quad && m->packedRecordColumns < 4)
        return llvm::createStringError("record quad requires four simultaneous record columns");
      return llvm::Error::success();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = quad ? 7 : 4;
    tc.shape.minResults = tc.shape.maxResults = 1;
    if (quad)
      tc.shape.resultRanks = {1};
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::Read;
    tc.precondition = [native, quad](Operation *op, const TargetProfile &) -> llvm::Error {
      auto bytes = [&](unsigned operand, int64_t width, StringRef step) {
        if (operand >= op->getNumOperands()) return false;
        auto type = dyn_cast<MemRefType>(op->getOperand(operand).getType());
        auto stride = op->getAttrOfType<IntegerAttr>(step);
        return type && type.getRank() == 3 && type.getElementType().isInteger(8) &&
               (type.isDynamicDim(2) || type.getDimSize(2) == width) &&
               stride && (!native || stride.getInt() == 1);
      };
      auto lhs = op->getAttrOfType<TypeAttr>("lhs_format");
      auto rhs = op->getAttrOfType<TypeAttr>("rhs_format");
      if (!lhs || !rhs || !isa<kir::Q4KType>(lhs.getValue()) ||
          !isa<kir::Q8KType>(rhs.getValue()) || !bytes(0, 144, "weight_step") ||
          !bytes(quad ? 5 : 2, 292, "activation_step"))
        return llvm::createStringError("invalid Q4_K and Q8_K byte fields or record dot strides");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "vnni-dot4";
    c.operation = "mojo_row.vnni_dot4";
    c.symbol = "llvm.x86.avx512.vpdpbusd.512";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands = "u8x64 (xor-shifted i8) x s8x64 -> s32x16";
    c.layout = "LHS unit K stride; RHS packed signed-dot4-panels [K/4, nr, 4] + colSums";
    c.accumulator = "s32x16 ZMM registers with -128*colSum bias correction";
    c.effects = "pure register arithmetic";
    c.numerical = "exact two's-complement s8*s8->s32 wraparound-free dot4";
    c.estimator = u.qualify("register-block");
    c.costParameters = {"vector_bits", "workers"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("avx512_vnni"))
        return llvm::createStringError("requires AVX-512 VNNI on all active CPUs");
      return llvm::Error::success();
    };
    c.verify = [](Operation *op) -> LogicalResult {
      if (auto ci = dyn_cast<ContractOpInterface>(op))
        return success(succeeded(ci.verifyShapeAndTypes()) &&
                       succeeded(ci.verifyLayoutAndAddressSpace()));
      return failure();
    };
    TypedContract tc;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 3;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.shape.operandRanks = {1, 1, 1};
    tc.shape.resultRanks = {1};
    tc.shape.sameFirstOperandAndResultShape = true;
    tc.operandTypes = {ScalarTypeKind::I32, ScalarTypeKind::UI8,
                       ScalarTypeKind::I8};
    tc.resultTypes = {ScalarTypeKind::I32};
    tc.accumulatorTypes = {ScalarTypeKind::I32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "avx512-bf16-dot";
    c.operation = "mojo_row.bf16_dot";
    c.symbol = "llvm.x86.avx512bf16.dpbf16ps.512";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands = "bf16x2 or bf16x32 with bf16x32 -> f32x16";
    c.layout = "one broadcast LHS pair or 16 lane-matched LHS and RHS pairs";
    c.accumulator = "f32x16";
    c.effects = "pure register arithmetic";
    c.numerical = "native BF16 dot, flushing subnormal inputs and results";
    c.estimator = u.qualify("register-block");
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("avx512_bf16"))
        return llvm::createStringError("requires AVX-512 BF16 on all active CPUs");
      return llvm::Error::success();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 3;
    tc.shape.minResults = tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::BF16, ScalarTypeKind::BF16};
    tc.resultTypes = {ScalarTypeKind::F32};
    tc.precondition = [](Operation *op, const TargetProfile &) -> llvm::Error {
      // Candidate ranking sees the source matrix, which need not return
      // any SSA result. Only the materialized dot has three register inputs.
      if (!intentdsl::kir::permitsBf16Dot(op))
        return llvm::createStringError("native BF16 dot requires subnormal flush permission");
      return llvm::Error::success();
    };
    c.typed = std::move(tc);
    c.verify = [](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 3 || op->getNumResults() != 1)
        return failure();
      auto type = [&](int64_t width, Type element) {
        return VectorType::get({width}, element);
      };
      Builder b(op->getContext());
      auto acc = type(16, b.getF32Type());
      auto packed = type(32, b.getBF16Type());
      auto left = op->getOperand(1).getType();
      return success(op->getOperand(0).getType() == acc &&
                     op->getResult(0).getType() == acc &&
                     (left == type(2, b.getBF16Type()) || left == packed) &&
                     op->getOperand(2).getType() == packed);
    };
    add(std::move(c));
  }

  auto makeBrgemm = [&](StringRef name, StringRef operands, StringRef layout,
                        StringRef acc, StringRef numerical, bool requiresFtz,
                        ScalarTypeKind accKind,
                        std::function<llvm::Error(const TargetProfile &)> avail) {
    ImplementationContract c;
    c.name = name.str();
    c.operation = "mojo_row.brgemm_call";
    c.symbol = "intent_brgemm_tile";
    c.source = ImplementationSource::External;
    c.minimum = Reuse::Vendor;
    c.operands = operands.str();
    c.layout = layout.str();
    c.accumulator = acc.str();
    c.effects = "writes tile accumulation buffer and per-worker scratchpad";
    c.numerical = numerical.str();
    c.estimator = u.qualify("brgemm-tile");
    c.costParameters = {"vector_bits", "workers"};
    c.dependencies = {"onednn"};
    c.available = [avail = std::move(avail),
                   requiresFtz](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("onednn_runtime"))
        return llvm::createStringError(
            "Mojo host runtime lacks oneDNN ukernel library and headers");
      if (requiresFtz) {
        auto it = p.semanticDefaults.find("exits/mojo::bf16-dot-denormal");
        if (it != p.semanticDefaults.end() &&
            it->second.value == "fp32-product")
          return llvm::createStringError(
              "oneDNN bf16 BRGeMM requires native BF16 dot permission "
              "(disabled under fp32-product)");
      }
      return avail(p);
    };
    c.verify = [requiresFtz](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 5 || op->getNumResults() != 1 ||
          !op->getResult(0).getType().isInteger(32))
        return failure();
      auto ftz = op->getAttrOfType<BoolAttr>("allow_subnormal_ftz");
      if (!ftz || ftz.getValue() != requiresFtz)
        return failure();
      auto fn = op->getParentOfType<func::FuncOp>();
      if (!fn || (requiresFtz && !intentdsl::kir::permitsBf16Dot(op)))
        return failure();
      return success();
    };
    TypedContract tc;
    tc.shape.minOperands = 5;
    tc.shape.maxOperands = 5;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::I32};
    tc.accumulatorTypes = {accKind};
    tc.effects = EffectMask::ReadWrite;
    // The BF16 verifier checks the resolved dot contract.
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  };

  makeBrgemm(
      "onednn-brgemm-f32", "f32 x f32 -> f32",
      "LHS row-major (unit K stride), RHS row-major or [K, nr] panels",
      "f32 ZMM registers written to tile stack buffer",
      "IEEE-754 f32 FMA preserving subnormals, signed zero, Inf, and qNaN",
      false, ScalarTypeKind::F32,
      [](const TargetProfile &p) -> llvm::Error {
        if (!p.features.count("avx2") && !p.features.count("avx512f"))
          return llvm::createStringError("oneDNN f32 BRGeMM requires AVX2 or AVX-512");
        return llvm::Error::success();
      });

  makeBrgemm(
      "onednn-brgemm-f16", "f16 x f16 -> f32",
      "LHS row-major (unit K stride), RHS row-major or [K, nr] panels",
      "f32 ZMM registers written to tile stack buffer",
      "IEEE-754 f16 widened to f32 FMA preserving f16 subnormals, Inf, and qNaN",
      false, ScalarTypeKind::F32,
      [](const TargetProfile &p) -> llvm::Error {
        if (!p.features.count("avx512_fp16") && !p.features.count("avx512f"))
          return llvm::createStringError("oneDNN f16 BRGeMM requires AVX-512");
        return llvm::Error::success();
      });

  makeBrgemm(
      "onednn-brgemm-bf16", "bf16 x bf16 -> f32",
      "LHS row-major (unit K stride, K%2==0), RHS VNNI pack32 [K/2, nr, 2]",
      "f32 AMX/AVX-512 BF16 dot-pair accumulator",
      "AMX/AVX512-BF16 dot2 to f32; flushes subnormal inputs and results under the resolved dot contract",
      true, ScalarTypeKind::F32,
      [](const TargetProfile &p) -> llvm::Error {
        if (!p.features.count("amx_bf16") && !p.features.count("avx512_bf16"))
          return llvm::createStringError(
              "oneDNN bf16 BRGeMM requires AMX-BF16 or AVX512-BF16");
        return llvm::Error::success();
      });

  for (bool pack : {true, false}) {
    ImplementationContract c;
    c.name = pack ? "pack-bf16-rows" : "check-value-rows";
    c.operation = pack ? "mojo_row.pack_value_table" : "mojo_row.check_value_table";
    c.symbol = pack ? "intent_pack_bf16_rows" : "isfinite";
    c.source = pack ? ImplementationSource::External : ImplementationSource::Builtin;
    c.minimum = pack ? Reuse::Vendor : Reuse::Native;
    if (pack)
      c.dependencies = {"onednn"};
    c.layout = pack ? "dense BF16 planes to VNNI row pairs" : "contiguous floating-point view";
    c.effects = pack ? "allocates and fills a packed value table"
                     : "reads values and initializes the host invocation bindings";
    c.numerical = pack ? "bit-preserving BF16 copy" : "IEEE exponent field classification";
    c.estimator = u.qualify("brgemm-tile");
    c.costParameters = {"vector_bits", "workers"};
    c.available = [pack](const TargetProfile &p) -> llvm::Error {
      return pack ? p.checkImplementation("exits/mojo::onednn-brgemm-bf16") : llvm::Error::success();
    };
    c.verify = [pack](Operation *op) {
      auto slot = op->getAttrOfType<IntegerAttr>("slot").getInt();
      auto fn = op->getParentOfType<func::FuncOp>();
      if (!fn || slot < 0 || slot >= fn.getNumArguments())
        return failure();
      auto view = dyn_cast<MemRefType>(fn.getArgument(slot).getType());
      auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
      auto strides =
          fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.strides");
      if (!view || !shape || !strides ||
          shape.size() < 2 || shape.size() != strides.size())
        return failure();
      auto elem = view.getElementType();
      if (pack ? !elem.isBF16() || op->hasAttr("value_type")
               : (!elem.isF16() && !elem.isF32()) ||
                 op->getAttrOfType<TypeAttr>("value_type") != TypeAttr::get(elem))
        return failure();
      int64_t count = 1;
      for (int i = shape.size() - 1; i >= 0; --i)
        if (shape[i] <= 0 || strides[i] != count ||
            __builtin_mul_overflow(count, shape[i], &count))
          return failure();
      auto cols = shape.asArrayRef().back(), rows = shape[shape.size() - 2];
      int64_t allocationRows = count / cols;
      if (auto pitch = op->getAttrOfType<IntegerAttr>("packed_plane_rows")) {
        if (!pack || !(rows % 2) || rows == INT64_MAX ||
            pitch.getInt() != rows + 1 ||
            count / rows > (INT64_MAX / 2) / pitch.getInt())
          return failure();
        allocationRows = (allocationRows / rows) * pitch.getInt();
      } else if (pack && rows % 2)
        return failure();
      if (pack && op->getAttrOfType<IntegerAttr>("allocation_rows").getInt() !=
                      allocationRows)
        return failure();
      return success(
          count <= INT64_MAX / (elem.getIntOrFloatBitWidth() / 8) &&
          op->getAttrOfType<IntegerAttr>("rows").getInt() == count / cols &&
          op->getAttrOfType<IntegerAttr>("plane_rows").getInt() == rows &&
          op->getAttrOfType<IntegerAttr>("columns").getInt() == cols);
    };
    TypedContract t;
    t.shape.minOperands = t.shape.maxOperands = 0;
    t.shape.minResults = t.shape.maxResults = 0;
    t.effects = pack ? EffectMask::Allocate | EffectMask::ReadWrite
                     : EffectMask::ReadWrite;
    c.typed = std::move(t);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "transpose-bf16-weights";
    c.operation = "mojo_row.transpose_weights";
    c.symbol = "intent_transpose_bf16";
    c.source = ImplementationSource::External;
    c.minimum = Reuse::Vendor;
    c.dependencies = {"onednn"};
    c.operands = "BF16 source, BF16 destination, row count";
    c.layout = "out-of-place rectangular transpose";
    c.accumulator = "none";
    c.numerical = "bit-preserving BF16 copy";
    c.effects = "read source, write destination";
    c.estimator = u.qualify("brgemm-tile");
    c.costParameters = {"vector_bits", "workers"};
    c.available = [](const TargetProfile &p) {
      return p.checkImplementation("exits/mojo::onednn-brgemm-bf16");
    };
    c.verify = [](Operation *op) {
      return success(op->getAttrOfType<IntegerAttr>("columns").getInt() > 0 &&
                     op->getAttrOfType<IntegerAttr>("pitch").getInt() > 0);
    };
    TypedContract t;
    t.shape.minOperands = t.shape.maxOperands = 3;
    t.shape.minResults = t.shape.maxResults = 0;
    t.operandTypes = {ScalarTypeKind::Index};
    t.effects = EffectMask::ReadWrite;
    c.typed = std::move(t);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }
  for (StringRef elem : {"bf16", "f16", "f32"}) {
    bool bf16 = elem == "bf16";
    ImplementationContract c;
    c.name = (elem + "-fold-gemm").str();
    c.operation = "mojo_row.fold_gemm";
    c.symbol = "intent_fold_brgemm";
    c.source = ImplementationSource::External;
    c.minimum = Reuse::Vendor;
    c.dependencies = {"onednn"};
    c.operands = "worker plan and scratch, two native input panels, F32 "
                 "destination";
    c.layout = "row-major with transposed B for scores or direct B for updates";
    c.accumulator = "F32";
    c.effects = "writes worker-private output and scratch";
    c.numerical = bf16 ? "native BF16 dot with F32 accumulation"
                       : "F32 FMA with exact widening of narrower operands";
    c.estimator = u.qualify("brgemm-tile");
    c.costParameters = {"vector_bits", "workers"};
    c.available = [elem](const TargetProfile &p) {
      return p.checkImplementation(("exits/mojo::onednn-brgemm-" + elem).str());
    };
    c.verify = [bf16](Operation *op) {
      if (bf16 && !intentdsl::kir::permitsBf16Dot(op))
        return failure();
      auto dim = [&](StringRef n) {
        return op->getAttrOfType<IntegerAttr>(n).getInt();
      };
      bool update = dim("add_c") == 1;
      return success((op->getNumOperands() == 5 || (!update && op->getNumOperands() == 6)) &&
                     dim("rows") > 0 && dim("cols") > 0 && dim("depth") > 0 &&
                     dim("lda") == dim("depth") &&
                     dim("ldb") == dim(update ? "cols" : "depth") &&
                     (update || dim("add_c") == 0));
    };
    TypedContract t;
    t.shape.minOperands = 5;
    t.shape.maxOperands = 6;
    t.shape.minResults = t.shape.maxResults = 1;
    t.operandTypes = {ScalarTypeKind::Index};
    t.resultTypes = {ScalarTypeKind::I32};
    t.effects = EffectMask::ReadWrite;
    c.typed = std::move(t);
    add(std::move(c));
  }
  for (StringRef elem : {"bf16", "f16", "f32"}) {
    bool bf16 = elem == "bf16";
    ImplementationContract c;
    c.name = (elem + "-value-prefix").str();
    c.operation = "mojo_row.value_prefix";
    c.symbol = bf16 ? "intent_brgemm_bf16_prefix" : "intent_brgemm_value_panel";
    c.source = ImplementationSource::External;
    c.minimum = Reuse::Vendor;
    c.dependencies = {"onednn"};
    c.operands = "weights, values, F32 output[M,ldc], active K, QK context and scratch";
    c.layout = bf16 ? "dense weight rows and interleaved value pairs"
                    : "token-major weight and value panels";
    c.accumulator = "F32";
    c.effects = "reads active prefix, writes output and scratch, restores the "
                "QK hardware context";
    c.numerical = bf16 ? "BF16 pair dot with f32 accumulator and flushed subnormals"
                       : "f32 FMA with exact widening of narrower operands";
    c.estimator = u.qualify("brgemm-tile");
    c.costParameters = {"vector_bits", "workers"};
    c.available = [elem](const TargetProfile &p) {
      return p.checkImplementation(("exits/mojo::onednn-brgemm-" + elem).str());
    };
    c.verify = [bf16](Operation *op) {
      auto dim = [&](StringRef name) {
        return op->getAttrOfType<IntegerAttr>(name).getInt();
      };
      return success(dim("rows") > 0 && dim("columns") > 0 && dim("lda") > 0 &&
                     dim("ldc") >= dim("columns") &&
                     (!bf16 || intentdsl::kir::permitsBf16Dot(op)));
    };
    TypedContract t;
    t.shape.minOperands = t.shape.maxOperands = 6;
    t.shape.minResults = t.shape.maxResults = 1;
    t.operandTypes = {ScalarTypeKind::Index};
    t.resultTypes = {ScalarTypeKind::I32};
    t.accumulatorTypes = {ScalarTypeKind::F32};
    t.effects = EffectMask::ReadWrite;
    // The verifier checks the resolved BF16 dot contract.
    c.typed = std::move(t);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }
  makeBrgemm(
      "onednn-brgemm-s8", "s8 x s8 -> s32",
      "LHS row-major (unit K stride, K%4==0), RHS VNNI pack32 [K/4, nr, 4]",
      "s32 AMX/VNNI tile accumulator",
      "exact two's-complement s8*s8->s32 accumulation",
      false, ScalarTypeKind::I32,
      [](const TargetProfile &p) -> llvm::Error {
        if (!p.features.count("amx_int8") && !p.features.count("avx512_vnni"))
          return llvm::createStringError(
              "oneDNN s8 BRGeMM requires AMX-INT8 or AVX512-VNNI");
        return llvm::Error::success();
      });

  auto requireSimd = [](const TargetProfile &p) -> llvm::Error {
    auto *rm = p.services.get<intentdsl::cpu::RowMachine>();
    if (!rm || rm->vectorBits < 128)
      return llvm::createStringError("requires >=128-bit CPU SIMD");
    return llvm::Error::success();
  };

  {
    ImplementationContract c;
    c.name = "philox-uniform";
    c.operation = "mojo_row.uniform";
    c.symbol = "uniform_at";
    c.source = ImplementationSource::Runtime;
    c.resource = "runtime/mojo/kernels/philox.mojo";
    c.minimum = Reuse::Native;
    c.operands = "ui64 seed x ui64[W] counter -> f32[W]";
    c.layout = "SIMD register lanes";
    c.accumulator = "u32x4[W] 10-round Philox-4x32 state";
    c.effects = "pure register arithmetic";
    c.numerical = "10-round Philox-4x32 upper-24-bit mantissa * 2^-24 in [0, 1)";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits", "workers"};
    c.available = requireSimd;
    c.verify = [](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 2 || op->getNumResults() != 1 ||
          !op->getOperand(0).getType().isUnsignedInteger(64))
        return failure();
      auto wAttr = op->getAttrOfType<IntegerAttr>("width");
      if (!wAttr || wAttr.getInt() < 1)
        return failure();
      if (wAttr.getInt() == 1 && op->getOperand(1).getType().isUnsignedInteger(64) &&
          op->getResult(0).getType().isF32())
        return success();
      auto out = dyn_cast<ShapedType>(op->getResult(0).getType());
      if (op->getOperand(1).getType().isUnsignedInteger(64))
        return success(out && out.getElementType().isF32() &&
                       out.getRank() == 1 &&
                       out.getDimSize(0) == wAttr.getInt());
      auto pos = dyn_cast<ShapedType>(op->getOperand(1).getType());
      return success(pos && out && pos.getElementType().isUnsignedInteger(64) &&
                     out.getElementType().isF32() &&
                     pos.getShape() == out.getShape());
    };
    TypedContract tc;
    tc.shape.minOperands = 2;
    tc.shape.maxOperands = 2;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::I64};
    tc.resultTypes = {ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::I32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "simd-reduce-16x16";
    c.operation = "mojo_row.reduce_sum_16x16";
    c.symbol = "reduce_sum_16x16";
    c.source = ImplementationSource::Runtime;
    c.resource = "runtime/mojo/kernels/ordered_reduce.mojo";
    c.minimum = Reuse::Native;
    c.operands = "16 x f32[16] -> f32[16]";
    c.layout = "16 SIMD width-16 vectors reduced pairwise into 1 width-16 vector";
    c.accumulator = "f32 pairwise butterfly tree sum";
    c.effects = "pure register arithmetic";
    c.numerical = "exact IEEE-754 height-4 balanced pairwise binary tree sum";
    c.estimator = u.qualify("member-primitive");
    c.costParameters = {"vector_bits", "workers"};
    c.available = requireSimd;
    c.verify = [](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 16 || op->getNumResults() != 1)
        return failure();
      auto out = dyn_cast<ShapedType>(op->getResult(0).getType());
      return success(out && out.getRank() == 1 && out.getDimSize(0) == 16 &&
                     out.getElementType().isF32());
    };
    TypedContract tc;
    tc.shape.minOperands = 16;
    tc.shape.maxOperands = 16;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::F32};
    tc.resultTypes = {ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

}

void populateMojoMatrixContracts(intentdsl::cpu::MatrixMachine &m, int64_t v) {
  using intentdsl::cpu::MatrixPanelKernel;
  for (auto [r, c, d] : std::initializer_list<std::tuple<int64_t, int64_t, int64_t>>{
           {2, v, 32}, {4, 2 * v, 64}, {8, 2 * v, 64}, {8, 4 * v, 64},
           {8, 3 * v, 128}, {12, 2 * v, 128}}) {
    m.addContract(r, c, d, v, "exits/mojo", "simd-fma", "register-block",
                  "any");
    m.contracts.back().panelKernel = MatrixPanelKernel::RegisterBlock;
    if (!m.integerPacking.empty()) {
      m.addContract(r, c, d, v, "exits/mojo", "vnni-dot4", "register-block",
                    "vnni-dot4", 4, true, false);
      m.contracts.back().engine = intentdsl::cpu::MatrixEngine::VnniDot4;
      m.contracts.back().panelKernel = MatrixPanelKernel::RegisterBlock;
    }
    if (v == 16 && r * c / v <= 24) {
      m.addContract(r, c, d, v, "exits/mojo", "avx512-bf16-dot",
                    "register-block", "bf16", 2, true, true);
      m.contracts.back().engine = intentdsl::cpu::MatrixEngine::Bf16Dot;
      m.contracts.back().panelKernel = MatrixPanelKernel::RegisterBlock;
    }
  }
  m.useStreamTailSpan = true;
  m.populateVendorBrgemmContracts("exits/mojo", "brgemm-tile", v,
                                  MatrixPanelKernel::PreparedBrgemm);
  if (v == 16) {
    // Group four independently packed B panels in one engine invocation.
    m.addContract(28, 128, 512, v, "exits/mojo", "onednn-brgemm-f32",
                  "brgemm-tile", "f32", 512, true, false, true);
    m.contracts.back().panelKernel = MatrixPanelKernel::PreparedBrgemm;
    m.contracts.back().rhsPanelColumns = 32;
  }
}
} // namespace intentdsl::mojo_pipeline
