#include "Printer.h"
#include "intentdsl/Compiler/Resources.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/Support/JSON.h"
#include "llvm/ADT/StringExtras.h"

namespace intentdsl::bangc_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;
using namespace intentdsl::bangc_src;

namespace {
void loadRuntimeSources(TerminalPrinter &p) {
  static const std::pair<const char *, const char *> bindings[] = {
      {"exits/bangc::row-reduce", "runtime/bangc/kernels/reduce.mlu"},
      {"exits/bangc::participant-sum", "runtime/bangc/kernels/participant_sum.mlu"},
      {"exits/bangc::exp-u10", "runtime/bangc/kernels/exp.mlu"},
      {"exits/bangc::exp2-u10", "runtime/bangc/kernels/exp.mlu"},
      {"exits/bangc::approximate-exp", "runtime/bangc/kernels/exp.mlu"},
      {"exits/bangc::approximate-exp2", "runtime/bangc/kernels/exp.mlu"},
      {"exits/bangc::power2-ftz", "runtime/bangc/kernels/power.mlu"},
      {"exits/bangc::power2-table-ftz", "runtime/bangc/kernels/power.mlu"},
      {"exits/bangc::validated-log", "runtime/bangc/kernels/exp.mlu"},
      {"exits/bangc::ieee-vec-cmpf", "runtime/bangc/kernels/predicates.mlu"},
      {"exits/bangc::prefix-select", "runtime/bangc/kernels/prefix.mlu"},
      {"exits/bangc::ieee-vec-bitselect", "runtime/bangc/kernels/predicates.mlu"},
      {"exits/bangc::ieee-vec-bitselect-scalars", "runtime/bangc/kernels/bitselect_scalar.mlu"},
      {"exits/bangc::quant-lut-init", "runtime/bangc/kernels/quant.mlu"},
      {"exits/bangc::quant-record-2plane-lut", "runtime/bangc/kernels/quant.mlu"},
      {"exits/bangc::record-2plane-panel", "runtime/bangc/kernels/quant.mlu"},
      {"exits/bangc::record-2plane-scalar", "runtime/bangc/kernels/quant.mlu"},
      {"exits/bangc::quant-e8m0-guard", "runtime/bangc/kernels/quant.mlu"},
      {"exits/bangc::quant-block-scaled", "runtime/bangc/kernels/quant.mlu"},
      {"exits/bangc::q8k-panel", "runtime/bangc/kernels/record.mlu"},
      {"exits/bangc::q8k-scalar", "runtime/bangc/kernels/record.mlu"},
      {"exits/bangc::q4k-panel", "runtime/bangc/kernels/record.mlu"},
      {"exits/bangc::q4k-scalar", "runtime/bangc/kernels/record.mlu"},
      {"exits/bangc::nram-transpose", "runtime/bangc/kernels/transpose.mlu"},
      {"exits/bangc::bf16-tile-convert", "runtime/bangc/kernels/bf16.mlu"},
      {"exits/bangc::bf16-tile-product", "runtime/bangc/kernels/bf16.mlu"},
      {"exits/bangc::bf16-scalar-convert", "runtime/bangc/kernels/bf16.mlu"},
      {"exits/bangc::ieee-sqrt-rn", "runtime/bangc/kernels/ieee_math.mlu"},
      {"exits/bangc::ieee-half-rn", "runtime/bangc/kernels/half.mlu"},
      {"exits/bangc::inclusive-scan", "runtime/bangc/kernels/scan.mlu"},
      {"exits/bangc::member-ramp", "runtime/bangc/kernels/selection.mlu"},
      {"exits/bangc::stable-filter", "runtime/bangc/kernels/selection.mlu"},
      {"exits/bangc::moments-reduce", "runtime/bangc/kernels/moments.mlu"},
      {"exits/bangc::moments-panel", "runtime/bangc/kernels/moments.mlu"},
      {"exits/bangc::moments-reduce-fast", "runtime/bangc/kernels/moments.mlu"},
      {"exits/bangc::moments-merge", "runtime/bangc/kernels/moments.mlu"},
      {"exits/bangc::philox4x32-linear", "runtime/bangc/kernels/philox.mlu"},
      {"exits/bangc::philox4x32-element", "runtime/bangc/kernels/philox.mlu"},
      {"exits/bangc::ieee-vec-min", "runtime/bangc/kernels/matrix.mlu"},
      {"exits/bangc::bf16-panel-guard", "runtime/bangc/kernels/matrix.mlu"},
      {"exits/bangc::bf16-ieee-dot", "runtime/bangc/kernels/matrix.mlu"},
      {"exits/bangc::bf16-acc-narrow", "runtime/bangc/kernels/matrix.mlu"},
      {"exits/bangc::i32-to-bf16", "runtime/bangc/kernels/matrix.mlu"},
  };
  for (auto [key, res] : bindings)
    p.runtimeSources[key] = runtimeSource(res).str();
}
} // namespace

TerminalPrinter rowPrinter() {
  TerminalPrinter p;
  loadRuntimeSources(p);
  Rules rules(p);
  registerCallableRules(rules);
  registerControlRules(rules);
  registerMemoryRules(rules);
  registerScalarRules(rules);

  // Declarative format rules (zero C++ logic needed).
  rules.rule<ModuleOp>() = PrintRule::format("");
  rules.rule<func::ReturnOp>() = PrintRule::format("");
  rules.rule<RowProgramOp>() = PrintRule::format(
      "#include <bang.h>\n#include <cnrt.h>\n#include <math.h>\n"
      "constexpr int R = INTENT_TILE_R, B = {batch}, EB = R * B, W = "
      "INTENT_TILE_W, P = INTENT_TILE_P, BYTES = INTENT_TILE_BYTES;");
  rules.rule<MatrixProgramOp>() = PrintRule::format(
      "#include <bang.h>\n#include <cnrt.h>\n#include <math.h>\n"
      "constexpr int BM = {tile_m}, BN = {tile_n}, BK = {tile_k};");
  rules.rule<OrderedProgramOp>() = PrintRule::format(
      "#include <bang.h>\n#include <cnrt.h>\n#include <math.h>");
  rules.rule<NramAllocOp>() = PrintRule::format(
      "__nram__ unsigned char $r0[BYTES] __attribute__((aligned({alignment})));");
  rules.rule<IsMpuOp>() =
      PrintRule::format("unsigned char $r0 = __is_mpu();");
  rules.rule<DimOp>() = PrintRule::format("long long $r0 = $0_d{axis};");
  rules.rule<StrideOp>() = PrintRule::format("long long $r0 = $0_s{axis};");
  rules.rule<SymbolOp>() = PrintRule::format("long long $r0 = {name};");
  rules.rule<MomentArrayOp>() =
      PrintRule::format("Moment $r0[{extent_symbol}] = {{}};");
  rules.rule<MomentGetOp>() = PrintRule::format("Moment $r0 = $0[$1];");
  rules.rule<MomentSetOp>() = PrintRule::format("$0[$1] = $2;");
  rules.rule<SummaryZeroOp>() =
      PrintRule::format("Moment $r0 = {{0, 0.0f, 0.0f}};");
  rules.rule<SummaryReduceOp>() =
      PrintRule::format("Moment $r0 = welford_row($0, $1, (int)($2));");
  rules.rule<SummaryPanelOp>() =
      PrintRule::format("Moment $r0 = welford_panel($0, $1, (int)($2), (int)($3), $4);");
  rules.rule<SummaryReduceFastOp>() =
      PrintRule::format("Moment $r0 = welford_row_fast($0, $1, (int)($2));");
  rules.rule<SummaryMergeOp>() =
      PrintRule::format("Moment $r0 = merge_moments($0, $1);");
  rules.enter<SegmentProductOp>([](const LocalOpView &view, PrintContext &c) {
    std::string call = view.symbol().str() + "(";
    for (auto [i, operand] : llvm::enumerate(view.operands())) {
      if (i)
        call += ",";
      if (i >= 7)
        call += "(int)";
      call += operand;
    }
    c.line(call + ");");
    return llvm::Error::success();
  });
  rules.rule<ReserveTicketsOp>() = PrintRule::format(
      "reserve_tickets($0,$1,$2,$3,$4,(int)$5,(int)$6,(int)$7,(int)$8,$9);");
  rules.rule<OrderedScatterOp>() = PrintRule::format(
      "ordered_scatter_i32($0,$1,$2,$3,(int)$4,(int)$5);");
  rules.rule<CountEncodedKeysOp>() = PrintRule::format(
      "count_encoded_keys($0,$1,$2,$3,$4,(int)$5,(int)$6);");
  rules.rule<MemberRampOp>() =
      PrintRule::format("i32_ramp($0,(unsigned)$1,(int)$2);");
  rules.rule<StableFilterOp>() =
      PrintRule::format("int $r0=filter_i32($0,$1,$2,$3,(int)$4);");
  rules.rule<FinitePanelOp>() = PrintRule::format(
      "unsigned char $r0=finite_narrow_panel((const unsigned short "
      "*)$0,(unsigned short *)$1,(int)$2,(unsigned short)$3);");
  rules.rule<PanelMagnitudeOp>() =
      PrintRule::format("int $r0=max_narrow_magnitude((const unsigned short "
                        "*)$0,(unsigned short *)$1,(float *)$2,(int)$3);");
  rules.enter<OrderedSelectOp>([](const LocalOpView &view, PrintContext &c) {
    c.line((view.symbol() + "(" + view.operand(0) + "," + view.operand(1) + "," +
            view.operand(2) + "," + view.operand(3) + ",(int)" + view.operand(4) +
            ",(int)" + view.operand(5) + ",(int)" + view.operand(6) + ");").str());
    return llvm::Error::success();
  });
  rules.rule<KeyHistogramOp>() =
      PrintRule::format("tile_partition_histogram($0,$1,$2,$3,$4,(int)$5,(int)$6);");
  rules.enter<ScalarAtomicOp>([](const LocalOpView &view, PrintContext &c) {
    auto instruction = view.attrOfType<AtomicInstructionAttr>("instruction").getValue();
    std::string out = view.result(0).str();
    c.line("__nram__ int " + out + "_old;");
    std::string args = "&" + out + "_old," + view.operand(0).str();
    for (StringRef operand : view.operands().drop_front())
      args += "," + operand.str();
    c.line("__bang_atomic_" + stringifyAtomicInstruction(instruction) + "(" + args + ");");
    c.line("int " + out + " = " + out + "_old;");
    return llvm::Error::success();
  });
  rules.rule<AtomicReadByAddOp>() = PrintRule::format(
      "__nram__ int $r0_old;\n__bang_atomic_add(&$r0_old,$0,0);\nint $r0 = $r0_old;");
  rules.rule<AtomicAddOp>() =
      PrintRule::format("__bang_atomic_add($0, $1, $2, (int)($3));");
  rules.rule<MaskZeroB16Op>() = PrintRule::format(
      "__cn_vector_cast_u8_to_s16((int)($4), $1, $2); "
      "__bang_mul_scalar($1,$1,(short)-1,(int)($4)); "
      "__bang_band((char *)$0,(const char *)$3,(const char *)$1,2*(int)($4));");
  rules.rule<PositiveHalfOrNanOp>() = PrintRule::format(
      "positive_half_or_nan($0, $1, (int)($2));");
  rules.rule<PositiveFloatOrNanOp>() = PrintRule::format(
      "positive_float_or_nan($0, $1, (int)($2));");
  rules.enter<CheckedPanelMaxOp>([](const LocalOpView &v, PrintContext &c) {
    auto limit = v.attrOfType<IntegerAttr>("magnitude_limit");
    auto bits = limit && limit.getInt() == 8 ? "0x4800" : "0x4c00";
    c.line("bool " + v.result(0) + " = checked_group_max_num(" + v.operand(0) +
           ", " + v.operand(1) + ", " + v.operand(2) + ", " + v.operand(3) +
           ", (int)(" + v.operand(4) + "), (int)(" + v.operand(5) + "), " + bits + ");");
    return llvm::Error::success();
  });
  auto guarded = [](StringRef name, unsigned extent, bool divide = false) {
    return [name, extent, divide](const LocalOpView &v, PrintContext &c) {
      auto tail = v.numOperands() == 6 ? ", " + v.operand(5).str() : std::string();
      c.line(name + "(" + v.operand(0) + ", " + v.operand(1) + ", " +
             v.operand(2) + (divide ? ", " : ", (int)") + "(" + v.operand(3) +
             "), (int)(" + v.operand(extent) + ")" + tail + ");");
      return llvm::Error::success();
    };
  };
  rules.rule<ExpWorkspaceOp>() = PrintRule::format(
      "__nram__ float $r0[16384] __attribute__((aligned(128)));\nexp_init_cells($r0);");
  rules.enter<RowExpOp>([](const LocalOpView &v, PrintContext &c) {
    auto bound = v.numOperands() == 7 ? v.operand(6).str() : "false";
    c.line("row_exp(" + v.operand(0) + ", " + v.operand(1) + ", " + v.operand(2) +
           ", (int)(" + v.operand(3) + "), (int)(" + v.operand(4) + "), " +
           v.operand(5) + ", " + bound + ");");
    return llvm::Error::success();
  });
  rules.rule<PrefixSelectOp>() = PrintRule::format(
      "select_panel_prefix<{rows}, {columns}>($0, $1, $2, $3, $4, $5);");
  rules.rule<RowExp2Op>() =
      PrintRule::format("row_exp2($0, $1, $2, (int)($3), (int)($3));");
  rules.rule<RowExpAfnOp>() =
      PrintRule::format("row_exp_afn($0, $1, $2, (int)($3), (int)($3));");
  rules.rule<RowExp2AfnOp>() =
      PrintRule::format("row_exp2_afn($0, $1, $2, (int)($3), (int)($3));");
  rules.enter<RowExp2FtzOp>([guarded](const LocalOpView &v, PrintContext &c) {
    auto impl = v.attrOfType<StringAttr>("intent.implementation");
    StringRef symbol = impl && impl.getValue() == "exits/bangc::power2-table-ftz"
                           ? "row_exp2_table_ftz" : "row_exp2_ftz";
    return guarded(symbol, 4)(v, c);
  });
  rules.rule<RowLogOp>() =
      PrintRule::format("row_log($0, $1, $2, (int)($3), (int)($4));");
  rules.rule<QuantInitLutOp>() = PrintRule::format(
      "quant_init_byte_lut_f16($0, $1, $2, $3, $4, $5);");
  rules.rule<Q8KEncodeOp>() = PrintRule::format(
      "float $r0 = encode_q8k_panel($0, $1, $2, $3);");
  rules.rule<Q8KEncodeScalarOp>() = PrintRule::format(
      "float $r0 = encode_q8k_scalar($0, $1, $2, $3);");
  rules.rule<Q4KDotOp>() = PrintRule::format(
      "packed_nibble_dot($0, (const unsigned char *)$1, $2, $3, $4, $5, "
      "(int)$6, $7, $8, $9, $10, $11, $12, $13, $14);");
  rules.rule<Q4KDotScalarOp>() = PrintRule::format(
      "scalar_nibble_dot($0, (const unsigned char *)$1, $2, $3, $4, $5, "
      "(int)$6, $7, $8, $9, $10, $11, $12, $13, $14);");
  rules.rule<QuantInit2PlaneLutOp>() = PrintRule::format(
      "quant_init_record_2plane_lut($0, $1, $2, $3, $4, $5, $6);");
  rules.rule<Record2PlaneDotOp>() = PrintRule::format(
      "quant_record_gemv_2plane_q8k($0, (const unsigned char *)$1, "
      "(unsigned char *)$2, $3, $4, (unsigned short *)$5, $6, $7, $8, $9, "
      "(int)$10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, "
      "$23, $24, $25, $26, $27);");
  rules.rule<Record2PlaneDotScalarOp>() = PrintRule::format(
      "quant_record_gemv_2plane_q8k_scalar($0, (const unsigned char *)$1, "
      "(unsigned char *)$2, $3, $4, (unsigned short *)$5, $6, $7, $8, $9, "
      "(int)$10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, "
      "$23, $24, $25, $26, $27);");
  rules.rule<QuantE8m0GuardOp>() = PrintRule::format(
      "unsigned char $r0 = quant_e8m0_panel_ok((const unsigned char *)$0, "
      "(int)($1), (const unsigned char *)$2, (int)($3), (short *)$4, $5, $6);");
  rules.rule<QuantDecodeBlockScaledOp>() = PrintRule::format(
      "quant_decode_block_scaled_f16($0, (const unsigned char *)$1, "
      "(unsigned char *)$2, $3, (unsigned int *)$4, $5, $6, (int)($7), "
      "(int)($8), (int)($9), (int)($10), $11, $12);");
  rules.rule<Reduce32SumOp>() = PrintRule::format(
      "__bang_reduce_sum($0, $0, 32); __sync_compute(); float $r0 = ((volatile "
      "float *)$0)[0];");
  rules.rule<SumpoolOp>() = PrintRule::format(
      "__bang_sumpool($0, $1, (int)($2), (int)($3), 1, (int)($3), 1, 1, 1);");
  rules.rule<CycleMulOp>() =
      PrintRule::format("__bang_cycle_mul($0, $1, $2, (int)($3), (int)($4));");
  rules.rule<VecMinScalarOp>() = PrintRule::format(
      "vec_min_scalar_ieee($0, $1, $2, $3, (int)($4), (int)($5));");
  rules.rule<Bf16PanelGuardOp>() = PrintRule::format(
      "unsigned char $r0 = ordinary_panel((const unsigned short *)$0, "
      "(int)($3), (unsigned short *)$1, (unsigned short *)$2, "
      "{scratch_elements});");
  rules.rule<Bf16IeeeDotOp>() = PrintRule::format(
      "bf16_ieee_dot_panel($0, (const unsigned short *)$1, (const unsigned "
      "short *)$2, (int)($3), (int)($4), (int)($5), (int)($6), (int)($7));");
  rules.rule<Bf16AccNarrowOp>() = PrintRule::format(
      "bf16_acc_narrow((unsigned short *)$0, $1, (int)($2), $3);");
  rules.rule<I32ToBf16Op>() =
      PrintRule::format("unsigned short $r0 = signed_to_bf16($0);");
  rules.rule<FromLeHalfOp>() = PrintRule::format(
      "float $r0; {{ union {{ unsigned short u; half h; }} _h; _h.u = "
      "(unsigned short)(((unsigned)($0) & 0xffu) | (((unsigned)($1) & 0xffu) "
      "<< 8)); $r0 = (float)_h.h; }}");
  rules.rule<Bf16ProductOp>() = PrintRule::format(
      "bf16_product_tile($0, $1, $2, $3, (int)($4), (int)($5));");
  rules.rule<VecHalfRnOp>() =
      PrintRule::format("narrow_half_rn($0, $1, (int)($2));");
  rules.rule<VecSqrtRnOp>() =
      PrintRule::format("vec_sqrt_rn($0, $1, $2, (int)($3), (int)($4));");
  rules.rule<VecSqrtOp>() = PrintRule::format("__bang_sqrt($0, $1, (int)($2));");
  rules.rule<VecDivApproxOp>() =
      PrintRule::format("reciprocal_product($0, $1, $2, $3, (int)($4));");
  rules.rule<ScanSumOp>() =
      PrintRule::format("tile_prefix($0, $1, $2, (int)($3), (int)($4));");
  rules.rule<PhiloxUniformOp>() = PrintRule::format(
      "philox4x32_linear($0, (unsigned *)$1, (unsigned long long)($2), "
      "(unsigned long long)($3), (int)($4));");
  rules.rule<PhiloxAtOp>() = PrintRule::format(
      "float $r0 = uniform_at((unsigned long long)($0), (unsigned long "
      "long)($1));");

  rules.enter<SummaryFieldOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto pos = view.attrOfType<IntegerAttr>("position").getInt();
               std::string field = pos == 0 ? ".n" : pos == 1 ? ".mean" : ".m2";
               c.line(ctype(view.resultType(0)) + " " + view.result(0).str() +
                      " = " + view.operand(0).str() + field + ";");
               return llvm::Error::success();
             });

  rules.enter<VecBinaryOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto opcode = view.attrOfType<VecBinaryOpcodeAttr>("op").getValue();
               c.line("__bang_" + stringifyVecBinaryOpcode(opcode) + "(" +
                      view.operand(0) + ", " + view.operand(1) + ", " +
                      view.operand(2) + ", (int)(" + view.operand(3) + "));");
               return llvm::Error::success();
             });

  rules.enter<VecScalarOp>([](const LocalOpView &view, PrintContext &c) {
    auto opcode = view.attrOfType<VecScalarOpcodeAttr>("op").getValue();
    c.line("__bang_" + stringifyVecScalarOpcode(opcode) + "_scalar(" +
           view.operand(0) + ", " + view.operand(1) + ", " + view.operand(2) +
           ", (int)(" + view.operand(3) + "));");
    return llvm::Error::success();
  });
  rules.rule<VecShiftRightArithmeticOp>() = PrintRule::format(
      "__cn_vector_shift_right_arithmetic_scalar_s32((int)($3),$0,$1,$2);");
  rules.rule<VecShiftRightArithmeticVecOp>() = PrintRule::format(
      "__cn_vector_shift_right_arithmetic_s32((int)($3),$0,$1,$2);");
  rules.rule<VecAddNegatedScalarOp>() = PrintRule::format(
      "__bang_add_scalar($0, $1, -($2), (int)($3));");
  rules.enter<VecShiftScaleOp>([](const LocalOpView &v, PrintContext &c) {
    auto bits = v.attrOfType<FloatAttr>("scale").getValue().bitcastToAPInt();
    c.line("asm volatile(\"fuse.nram.f32 [%[dst]], %[n], [%[x]], .sub(%[p]), "
           ".mul(0x" + llvm::utohexstr(bits.getZExtValue()) +
           ");\" :: [dst]\"r\"(" + v.operand(0) + "), [x]\"r\"(" + v.operand(1) +
           "), [p]\"r\"(" + v.operand(2) + "), [n]\"r\"((int)" + v.operand(3) +
           ") : \"memory\");");
    return llvm::Error::success();
  });

  // Neuware specifies nearest-even for __bang_int322float_rn with zero scale.
  rules.rule<VecI32ToF32Op>() =
      PrintRule::format("__bang_int322float_rn($0,$1,(int)($2),0);");
  rules.rule<VecF32ToF16RneOp>() =
      PrintRule::format("__cn_vector_cast_f32_to_f16_rn((int)($2), $0, $1);");
  rules.rule<VecF32ToF16Op>() =
      PrintRule::format("__bang_float2half_rn($0, $1, (int)($2));");
  rules.rule<VecHalfNoNegZeroOp>() =
      PrintRule::format("__bang_float2half_rn($0, $1, (int)($2));");
  rules.rule<VecF16ToF32Op>() =
      PrintRule::format("__bang_half2float($0, $1, (int)($2));");

  auto unary = [&]<typename Op>(StringRef fn) {
    rules.enter<Op>([fn](const LocalOpView &view, PrintContext &c) {
      c.line(ctype(view.resultType(0)) + " " + view.result(0) + " = " +
             fn + "(" + view.operand(0) + ");");
      return llvm::Error::success();
    });
  };
  unary.operator()<ScalarSqrtOp>("sqrtf");
  unary.operator()<ScalarExpOp>("expf");
  unary.operator()<ScalarExp2Op>("exp2f");
  unary.operator()<ScalarLogOp>("logf");
  unary.operator()<ScalarAbsOp>("fabsf");
  unary.operator()<ScalarFloorOp>("floorf");
  rules.rule<ScalarRsqrtOp>() =
      PrintRule::format("float $r0 = (1.0f / sqrtf($0));");
  rules.rule<ScalarMinimumOp>() = PrintRule::format(
      "float $r0 = (isnan((float)($0)) ? ($0) : (isnan((float)($1)) ? ($1) : "
      "fminf($0, $1)));");

  rules.enter<RowReduceOp>([](const LocalOpView &view, PrintContext &c) {
    auto reduction = view.attrOfType<RowReductionAttr>("reduction").getValue();
    auto out = cast<MemRefType>(view.operandType(0));
    auto space = dyn_cast_or_null<IntegerAttr>(out.getMemorySpace());
    c.line(stringifyRowReduction(reduction) + "(" + view.operand(0) + ", " +
           view.operand(1) + ", " + view.operand(2) + ", (int)(" +
           view.operand(3) + "), (int)(" + view.operand(4) + "), (int)(" +
           view.operand(5) + "), " +
           (space && space.getInt() == 1 ? "true" : "false") + ");");
    return llvm::Error::success();
  });

  rules.enter<TileTransposeOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto instruction =
                   view.attrOfType<TransposeInstructionAttr>("instruction").getValue();
               auto fnName = stringifyTransposeInstruction(instruction);
               c.line(fnName + "(" + view.operand(0).str() + ", " +
                      view.operand(1).str() + ", (int)(" +
                      view.operand(2).str() + "), (int)(" +
                      view.operand(3).str() + "));");
               return llvm::Error::success();
             });

  rules.enter<WramConvOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type element = cast<MemRefType>(view.operandType(2)).getElementType();
               int64_t parts = view.attrOfType<BoolAttr>("split_rows").getValue() ? 2 : 1;
               int64_t rows = view.attrOfType<IntegerAttr>("bm").getInt() / parts;
               auto bm = std::to_string(rows);
               auto bn =
                   std::to_string(view.attrOfType<IntegerAttr>("bn").getInt());
               auto bk =
                   std::to_string(view.attrOfType<IntegerAttr>("bk").getInt());
               auto acc = view.operand(0).str(), lhs = view.operand(1).str(),
                    flt = view.operand(2).str(), accum = view.operand(3).str();
               std::string ptrTy = element.isBF16() ? "bfloat16_t" : ctype(element);
               for (int64_t i = 0; i < parts; ++i) {
                 auto slice = [&](const std::string &base, StringRef extent) {
                   if (!i)
                     return base;
                   int64_t pitch = view.attrOfType<IntegerAttr>(extent).getInt();
                   return "(" + base + " + " + std::to_string(i * rows * pitch) + ")";
                 };
                 auto dst = slice(acc, "bn");
                 auto input = slice(lhs, "bk");
                 c.line("if (" + accum + ") __bang_conv_partial(" + dst + ", (" +
                        ptrTy + " *)" + input + ", (" + ptrTy + " *)" + flt +
                        ", " + dst + ", " + bk + ", " + bm +
                        ", 1, 1, 1, 1, 1, " + bn + "); else __bang_conv(" + dst +
                        ", (" + ptrTy + " *)" + input + ", (" + ptrTy + " *)" +
                        flt + ", " + bk + ", " + bm + ", 1, 1, 1, 1, 1, " + bn +
                        ");");
               }
               return llvm::Error::success();
             });

  rules.rule<WramConvI8Op>() = PrintRule::format(
      "__bang_conv($1, (signed char *)$2, (signed char *)$3, {bk}, {bm}, 1, 1, 1, 1, 1, {bn}, 0);\n"
      "__bang_float2int32_rn((int *)$1, $1, {bm} * {bn}, 0);\n"
      "__bang_add($0, $0, (int *)$1, {bm} * {bn});");

  rules.enter<Bf16TileOp>([](const LocalOpView &view, PrintContext &c) {
    auto conversion = view.attrOfType<Bf16TileConversionAttr>("conversion").getValue();
    auto fn = stringifyBf16TileConversion(conversion);
    auto args = (fn + "(" + view.operand(0) + ", " + view.operand(1)).str();
    switch (conversion) {
    case Bf16TileConversion::Widen:
      c.line(args + ", (int)(" + view.operand(3) + "));");
      break;
    case Bf16TileConversion::Narrow:
      c.line(args + ", (int)(" + view.operand(2) + "), (int)(" + view.operand(3) + "));");
      break;
    case Bf16TileConversion::NarrowWithScratch:
      c.line(args + ", (unsigned short *)" + view.operand(2) + ", (int)(" +
             view.operand(3) + "), (int)(" + view.operand(4) + "));");
      break;
    }
    return llvm::Error::success();
  });

  rules.rule<VecGuardedDivOp>() = PrintRule::format(
      "guarded_reciprocal_product($0, $1, $2, $3, (int)($4), (int)($5));");
  rules.enter<VecDivHalfRnOp>(guarded("divide_half_rn", 4, true));
  rules.enter<VecDivRnOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               StringRef fnName = view.symbol();
               c.line((fnName + "(" + view.operand(0) + ", " +
                       view.operand(1) + ", " + view.operand(2) + ", " +
                       view.operand(3) + ", (int)(" + view.operand(4) +
                       "), (int)(" + view.operand(5) + "));")
                          .str());
               return llvm::Error::success();
             });
  rules.rule<DivRnOp>() =
      PrintRule::format("float $r0 = __cn_scalar_div_f32_rn($0, $1);");

  rules.enter<VecCmpMaskOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool isVec = view.attrOfType<BoolAttr>("rhs_is_vec").getValue();
               int32_t pc =
                   view.attrOfType<IntegerAttr>("pred_code").getInt();
               std::string fnName =
                   isVec ? "vec_cmpf_mask_vv" : "vec_cmpf_mask_vs";
               c.line(fnName + "((int *)" + view.operand(0).str() +
                      ", (int *)" + view.operand(1).str() + ", " +
                      view.operand(2).str() + ", " + view.operand(3).str() +
                      ", (int)(" + view.operand(4).str() + "), " +
                      std::to_string(pc) + ");");
               return llvm::Error::success();
             });

  rules.enter<VecBitSelectOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto mode = view.attrOfType<VectorOperandsAttr>("mode").getValue();
               c.line("vec_bitselect_" + stringifyVectorOperands(mode) + "(" + view.operand(0).str() + ", (int *)" +
                      view.operand(1).str() + ", (const int *)" +
                      view.operand(2).str() + ", " + view.operand(3).str() +
                      ", " + view.operand(4).str() + ", (int)(" +
                      view.operand(5).str() + "));");
               return llvm::Error::success();
             });

  rules.enter<Bf16ScalarOp>([](const LocalOpView &view, PrintContext &c) {
    auto conversion = view.attrOfType<Bf16ScalarConversionAttr>("conversion").getValue();
    c.line(ctype(view.resultType(0)) + " " + view.result(0) + " = " +
           stringifyBf16ScalarConversion(conversion) + "(" + view.operand(0) + ");");
    return llvm::Error::success();
  });

  p.package = [](DictionaryAttr attrs,
                 const std::map<std::string, std::string> &files,
                 llvm::raw_pwrite_stream &os) -> llvm::Error {
    auto pkg = attrs.getAs<StringAttr>("bangc_src.package");
    if (!pkg)
      return llvm::createStringError("missing verified BANG C package");
    auto data = llvm::json::parse(pkg.getValue());
    if (!data)
      return data.takeError();
    auto file = files.find("kernel.mlu");
    if (!data->getAsObject() || file == files.end())
      return llvm::createStringError("incomplete BANG C kernel artifact");
    auto contract = attrs.getAs<StringAttr>("bangc.fp_contract");
    if (!contract || (contract != "on" && contract != "off"))
      return llvm::createStringError("missing or invalid CNCC contraction binding");
    (*data->getAsObject())["fp_contract"] = contract.str();
    (*data->getAsObject())["source"] = file->second;
    os << *data;
    return llvm::Error::success();
  };

  intentdsl::kir::registerElementwisePrinter(p, intentdsl::kir::MathTarget::BangC);
  rules.rule<math::RoundEvenOp>() = PrintRule::format(
      "float $r0; {{ union {{ float f; unsigned u; }} _rx; _rx.f = ($0); "
      "unsigned _ru = _rx.u, _rs = _ru & 0x80000000U, _ra = _ru & 0x7fffffffU; "
      "if (_ra >= 0x4b000000U) {{ _rx.u = (_ra > 0x7f800000U) ? (_ru | "
      "0x00400000U) : _ru; }} "
      "else if (_ra <= 0x3f000000U) {{ _rx.u = _rs; }} "
      "else if (_ra < 0x3f800000U) {{ _rx.u = _rs | 0x3f800000U; }} "
      "else {{ int _rf = 150 - (int)(_ra >> 23); unsigned _rh = 1U << (_rf - "
      "1), _rm = (1U << _rf) - 1U, _rem = _ra & _rm; "
      "_rx.u = _rs | ((_ra & ~_rm) + (((_rem > _rh) || (_rem == _rh && ((_ra "
      ">> _rf) & 1U) != 0U)) ? (1U << _rf) : 0U)); }} "
      "$r0 = _rx.f; }}");

  p.forbidCodeStringAttrs = true;
  p.allowEnumStringAttr(
      SymbolOp::getOperationName(), "name",
      {"B", "BK", "BM", "BN", "BYTES", "EB", "M", "N", "P", "R", "W",
       "clusterDim", "clusterId", "coreId", "grid", "taskDim", "taskId",
       "dispatch_begin", "dispatch_end"});
  for (StringRef op : {LocalVarOp::getOperationName(), MomentArrayOp::getOperationName()})
    p.allowEnumStringAttr(op, "extent_symbol", {"R", "EB"});
  for (StringRef op : {Memcpy1DOp::getOperationName(), Memcpy2DOp::getOperationName(),
                       Memcpy3DOp::getOperationName()})
    p.allowEnumStringAttr(
        op, "direction",
        {"GDRAM2NRAM", "GDRAM2SRAM", "NRAM2GDRAM", "NRAM2NRAM", "NRAM2SRAM",
         "NRAM2WRAM", "SRAM2NRAM", "SRAM2WRAM"});
  const std::initializer_list<StringRef> denormalModes = {
      "ieee",
      "preserve-sign",
      "positive-zero",
      "dynamic",
      "ieee,ieee",
      "ieee,preserve-sign",
      "ieee,positive-zero",
      "ieee,dynamic",
      "preserve-sign,ieee",
      "preserve-sign,preserve-sign",
      "preserve-sign,positive-zero",
      "preserve-sign,dynamic",
      "positive-zero,ieee",
      "positive-zero,preserve-sign",
      "positive-zero,positive-zero",
      "positive-zero,dynamic",
      "dynamic,ieee",
      "dynamic,preserve-sign",
      "dynamic,positive-zero",
      "dynamic,dynamic"};
  for (StringRef op :
       {RowProgramOp::getOperationName(), MatrixProgramOp::getOperationName(),
        OrderedProgramOp::getOperationName(), CnnlMatmulOp::getOperationName(),
        CnnlGatherRowsOp::getOperationName(), CnnlTransposeOp::getOperationName(),
        CnnlSoftmaxOp::getOperationName(), CnnlLayerNormOp::getOperationName(), VecSqrtOp::getOperationName(),
        VecDivApproxOp::getOperationName(), VecDivRnOp::getOperationName(),
        VecDivHalfRnOp::getOperationName(),
        VecGuardedDivOp::getOperationName(), RowExpOp::getOperationName(), RowExp2Op::getOperationName(),
        RowExpAfnOp::getOperationName(), RowExp2AfnOp::getOperationName(),
        RowExp2FtzOp::getOperationName(), RowLogOp::getOperationName(),
        ScanSumOp::getOperationName(), SummaryReduceFastOp::getOperationName(),
        WramConvOp::getOperationName(), WramConvI8Op::getOperationName(), arith::AddFOp::getOperationName(), arith::SubFOp::getOperationName(), arith::MulFOp::getOperationName(),
        arith::DivFOp::getOperationName()})
    p.allowEnumStringAttr(op, "denormal-fp-math", denormalModes);
  return p;
}

} // namespace intentdsl::bangc_pipeline
