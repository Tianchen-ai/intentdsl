#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/Compiler/Resources.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "intentdsl/levels/execution/cpu/ir/NativeVectors.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/PreparedPanel.h"
#include <algorithm>
using namespace intentdsl::compiler;
using namespace mlir;
namespace intentdsl::mojo_pipeline {
void registerVectorPatterns(Pipeline &, DialectGate &);
void registerContractionPatterns(Pipeline &);
void registerControlPatterns(Pipeline &, DialectGate &);
void registerHostTransferPatterns(Pipeline &, DialectGate &);
void registerEmptySuitePattern(Pipeline &, DialectGate &);
void registerOwnerTaskPatterns(Pipeline &, DialectGate &);
void registerMemoryPatterns(Pipeline &, DialectGate &);
void registerMatrixEpiloguePatterns(Pipeline &, DialectGate &);
void registerMatrixExecutablePattern(Pipeline &, DialectGate &);
void dialect(DialectRegistry &);
TerminalPrinter mojoTerminalPrinter();
void populateMojoMatrixContracts(intentdsl::cpu::MatrixMachine &, int64_t);
void publishABI(OpPassManager &, const TargetProfile &);
LogicalResult verifyLoops(ModuleOp, const TargetProfile &, bool callable);
void realizeMatrix(OpPassManager &, const TargetProfile &);
namespace {
std::string probeHostMojoCalibration() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x86";
#else
  return "";
#endif
}

llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile p;
  if (options.empty()) {
    p.services.calibrationProfile = probeHostMojoCalibration();
    return p;
  }
  auto bits = options.getInteger("vector_bits"),
       workers = options.getInteger("workers");
  if (!bits || !workers || *workers <= 0 ||
      (*bits != 128 && *bits != 256 && *bits != 512 && *bits != 1024))
    return llvm::createStringError(
        "invalid execution group or vector capabilities");
  if (auto err = intentdsl::bindPerformance(
          p, options, "",
          options.getString("calibration").value_or("").str(), *workers))
    return std::move(err);
  if (*bits >= 256)
    p.features.insert("avx2");
  if (*bits >= 512)
    p.features.insert("avx512f");
  if (options.get("streaming_stores") && !options.getBoolean("streaming_stores"))
    return llvm::createStringError("streaming_stores requires a boolean");
  if (*bits == 512 && options.getString("arch").value_or("x86_64") == "x86_64" &&
      options.getBoolean("streaming_stores").value_or(true))
    p.features.insert("streaming_stores");
  if (options.get("dword_gather") && !options.getBoolean("dword_gather"))
    return llvm::createStringError("dword_gather requires a boolean");
  if (*bits == 512 && options.getBoolean("dword_gather").value_or(true))
    p.features.insert("dword_gather");
  if (options.get("peel_indexed_tails") && !options.getBoolean("peel_indexed_tails"))
    return llvm::createStringError("peel_indexed_tails requires a boolean");
  if (*bits == 512 && options.getBoolean("peel_indexed_tails").value_or(true))
    p.features.insert("peel_indexed_tails");
  if (options.getBoolean("grouped_i8").value_or(false))
    p.features.insert("avx512_vnni");
  if (options.get("record_vnni") && !options.getBoolean("record_vnni"))
    return llvm::createStringError("record_vnni requires a boolean");
  if (*bits == 512 && p.features.count("avx512_vnni") &&
      options.getBoolean("record_vnni").value_or(true))
    p.features.insert("record_vnni");
  if (options.get("record_pairs") && !options.getBoolean("record_pairs"))
    return llvm::createStringError("record_pairs requires a boolean");
  if (p.features.count("record_vnni") && options.getBoolean("avx512_bw").value_or(false) &&
      options.getBoolean("record_pairs").value_or(true))
    p.features.insert("record_pairs");
  for (StringRef feat :
       {"avx512_bf16", "avx512_fp16", "amx_int8", "amx_bf16", "amx_fp16"}) {
    if (options.getBoolean(feat).value_or(false))
      p.features.insert(feat.str());
  }
  if (options.get("native_bf16_round") && !options.getBoolean("native_bf16_round"))
    return llvm::createStringError("native_bf16_round requires a boolean");
  if (*bits == 512 && p.features.count("avx512_bf16") &&
      options.getBoolean("native_bf16_round").value_or(true))
    p.features.insert("guarded-bf16-round");
  if (p.features.count("amx_bf16") || p.features.count("avx512_bf16"))
    p.features.insert("native_bf16_dot");
  if (options.getBoolean("onednn_runtime").value_or(true))
    p.features.insert("onednn_runtime");
  auto caps = std::make_shared<intentdsl::cpu::RowMachine>();
  if (auto err = intentdsl::shared::bindProductSharing(p, options)) return err;
  if (options.get("private_stack_bytes") &&
      options.getInteger("private_stack_bytes").value_or(0) <= 0)
    return llvm::createStringError("private_stack_bytes must be positive");
  caps->ownerStackBytes = options.getInteger("private_stack_bytes").value_or(0);
  caps->privateTileBytes = caps->ownerStackBytes ? caps->ownerStackBytes : 65536;
  if (options.get("partial_moments") && !options.getBoolean("partial_moments"))
    return llvm::createStringError("partial_moments requires a boolean");
  caps->partialMoments = options.getBoolean("partial_moments").value_or(true);
  caps->scoreF16 = "onednn-brgemm-f16";
  caps->scoreBF16 = "onednn-brgemm-bf16";
  caps->scoreF32 = "onednn-brgemm-f32";
  caps->foldF16 = "exits/mojo::f16-fold-gemm";
  caps->foldBF16 = "exits/mojo::bf16-fold-gemm";
  if (options.get("bf16_reduction_pairs") && !options.getBoolean("bf16_reduction_pairs"))
    return llvm::createStringError("bf16_reduction_pairs requires a boolean");
  if (*bits == 512 && p.features.count("avx512_bf16") &&
      options.getBoolean("bf16_reduction_pairs").value_or(false))
    caps->bf16ReductionPairs = "exits/mojo::avx512-bf16-dot";
  caps->workerOutputFtz = p.features.count("amx_bf16");
  if (options.get("decoded_panels") && !options.getBoolean("decoded_panels"))
    return llvm::createStringError("decoded_panels requires a boolean");
  // An explicit request for the column microkernel or its placement
  // keeps that route, including comparisons of stream and resident forms.
  bool columnPolicy = options.get("block_packed_columns") || options.get("bf16_reduction_pairs");
  if (options.getBoolean("decoded_panels").value_or(false)) {
    if (columnPolicy)
      return llvm::createStringError("decoded_panels conflicts with the column microkernel selection");
    if (!p.features.count("amx_bf16") || !p.features.count("onednn_runtime"))
      return llvm::createStringError("decoded_panels requires AMX BF16 and oneDNN");
    p.features.insert("require-decoded-panels");
  }
  if (options.getBoolean("decoded_panels").value_or(!columnPolicy) &&
      p.features.count("amx_bf16") && p.features.count("onednn_runtime"))
    p.features.insert("decoded-panels");
  for (auto name : {"reuse_decoded_columns", "decoded_brgemm"})
    if (options.get(name) && !options.getBoolean(name))
      return llvm::createStringError("%s requires a boolean", name);
  if (options.getBoolean("reuse_decoded_columns").value_or(true))
    p.features.insert("reuse-decoded-columns");
  if (options.getBoolean("decoded_brgemm").value_or(true))
    p.features.insert("decoded-brgemm");
  caps->bf16DotRows = p.features.count("amx_bf16") ? 16 : 1;
  caps->f16DotRows = p.features.count("amx_fp16") ? 16 : 1;
  caps->maskedContiguousLoads = true;
  caps->vectorPrivateTransfers = true;
  caps->uniformPanelMath = true; // LLVM minimum and the shared exp-u10 binding.
  caps->relaxedFloatAdd = true;
  // The fringe loads each complete accumulator as a native SIMD[DType,D].
  caps->powerOfTwoFoldAccumulator = true;
  caps->vectorBits = *bits;
  caps->ownerVectorLanes = std::clamp<int64_t>(*bits / 32, 8, 16);
  caps->narrowOwnerVectorLanes = *bits >= 512 ? 32 : caps->ownerVectorLanes;
  caps->windowUnrollBudget = 512;
  caps->legalizeScalars = [](OpPassManager &pm) {
    intentdsl::kir::legalizeElementwise(pm, intentdsl::kir::MathTarget::Mojo);
    intentdsl::kir::legalizeArithmetic(pm, intentdsl::kir::MathTarget::Mojo);
  };
  // The x86-64 AVX-512 encoding addresses 32 vector registers, AVX2 16.
  caps->ownerRegisters = *bits == 512 ? 32 : *bits == 256 ? 16 : 0;
  if (options.get("vector_registers")) {
    auto available = options.getInteger("vector_registers");
    if (!available || *available <= 0)
      return llvm::createStringError("invalid vector register budget");
    caps->ownerRegisters = std::min<int64_t>(caps->ownerRegisters, *available);
  }
  if (caps->vectorBits == 512)
    p.features.insert("uniform_moment_packets");
  if (options.get("partial_records") && !options.getBoolean("partial_records"))
    return llvm::createStringError("partial_records requires a boolean");
  if (options.getBoolean("partial_records").value_or(true))
    caps->recordTree = "exits/mojo::record-tree";
  if (options.get("partial_extrema") && !options.getBoolean("partial_extrema"))
    return llvm::createStringError("partial_extrema requires a boolean");
  if (options.getBoolean("partial_extrema").value_or(true)) {
    caps->maximumTree = "exits/mojo::maximum-tree";
    caps->minimumTree = "exits/mojo::minimum-tree";
  }
  if (options.get("panel_products") && !options.getBoolean("panel_products"))
    return llvm::createStringError("panel_products requires a boolean");
  if (options.get("panel_brgemm") && !options.getBoolean("panel_brgemm"))
    return llvm::createStringError("panel_brgemm requires a boolean");
  if (options.get("panel_register_shape") &&
      (!options.getBoolean("panel_products").value_or(true) ||
       options.getBoolean("panel_brgemm").value_or(false) ||
       options.getBoolean("wide_register_panels").value_or(false)))
    return llvm::createStringError("panel_register_shape requires inline panel products");
  if (options.getBoolean("panel_products").value_or(true)) {
    caps->panelProduct = "exits/mojo::private-panel-fma";
    caps->panelMoment = "exits/mojo::private-panel-moment";
    caps->orderedPanelProduct = "exits/mojo::private-panel-ordered";
    caps->indexedPanelProduct = "exits/mojo::indexed-panel-ordered";
    if (options.get("wide_register_panels") && !options.getBoolean("wide_register_panels"))
      return llvm::createStringError("wide_register_panels requires a boolean");
    if (options.get("panel_register_shape")) {
      auto *shape = options.getArray("panel_register_shape");
      if (!shape || shape->size() != 2)
        return llvm::createStringError("panel_register_shape requires [rows, packets]");
      auto rows = (*shape)[0].getAsInteger(), packets = (*shape)[1].getAsInteger();
      if (!rows || !packets || *rows < 1 || *rows > 8 || *packets < 1 ||
          *packets > 4 || *rows * *packets + *packets + 4 > caps->ownerRegisters)
        return llvm::createStringError("unsupported panel_register_shape or register budget");
      auto tiles = std::make_shared<intentdsl::cpu::RegisterPanelTiles>();
      tiles->choices = {{*rows, *packets}};
      tiles->scratchRegisters = 4;
      tiles->exact = true;
      if (auto e = p.services.provide<intentdsl::cpu::RegisterPanelTiles>(tiles))
        return std::move(e);
    } else if (*bits == 512 && options.getBoolean("wide_register_panels").value_or(false)) {
      // The register_float shapes keep at most 24 accumulator vectors,
      // four RHS packets and four broadcast/packing temporaries live.
      auto tiles = std::make_shared<intentdsl::cpu::RegisterPanelTiles>();
      tiles->choices = {{8, 3}, {6, 4}};
      tiles->scratchRegisters = 4;
      tiles->minimumDepth = 32;
      if (auto e = p.services.provide<intentdsl::cpu::RegisterPanelTiles>(tiles))
        return std::move(e);
    }
    if (!options.get("panel_register_shape") &&
        options.getBoolean("panel_brgemm").value_or(*bits == 512) &&
        p.features.count("onednn_runtime") && p.features.count("avx2")) {
      auto plan = std::make_shared<intentdsl::cpu::PreparedPanel>();
      plan->implementation = "exits/mojo::onednn-brgemm-f32";
      // Overwriting a complete output and repeatedly adding to a live
      // panel have different call costs. Keep the latter opt-in.
      plan->supportsAccumulation = options.getBoolean("panel_brgemm").value_or(false);
      plan->accepts = [](int64_t m, int64_t n, int64_t k) {
        // Keep skinny or very short products inline. Use full cache lines
        // and contiguous B, never the bridge's blocked 32-column layout.
        return m >= 16 && n >= 64 && n % 16 == 0 && k >= 64;
      };
      if (auto e = p.services.provide<intentdsl::cpu::PreparedPanel>(plan))
        return std::move(e);
    }
  }
  caps->l1CacheBytes = options.getInteger("l1_cache_bytes").value_or(0);
  caps->pageBytes = options.getInteger("page_bytes").value_or(0);
  caps->l2CacheBytes = options.getInteger("l2_cache_bytes").value_or(0);
  caps->l3CacheBytes = options.getInteger("l3_cache_bytes").value_or(0);
  // Reserve space for the activation stream and epilogue. This is per
  // worker, with a hard upper bound independent of the processor cache.
  if (options.get("pack_projections") && !options.getBoolean("pack_projections"))
    return llvm::createStringError("pack_projections requires a boolean");
  if (options.get("reuse_projection_rhs") && !options.getBoolean("reuse_projection_rhs"))
    return llvm::createStringError("reuse_projection_rhs requires a boolean");
  if (options.getBoolean("reuse_projection_rhs").value_or(*bits == 512))
    p.features.insert("reuse_projection_rhs");
  if (options.getBoolean("pack_projections").value_or(true))
    caps->privatePanelBytes = std::min<int64_t>(1 << 20, caps->l2CacheBytes / 2);
  if (options.get("task_workspace") && !options.getBoolean("task_workspace"))
    return llvm::createStringError("task_workspace requires a boolean");
  if (caps->privatePanelBytes && options.getBoolean("task_workspace").value_or(*bits == 512))
    caps->taskWorkspaceBytes = 2 * std::min<int64_t>(4 << 20, caps->l2CacheBytes);
  if (options.get("interval_phase_tiles") && !options.getBoolean("interval_phase_tiles"))
    return llvm::createStringError("interval_phase_tiles requires a boolean");
  if (*bits == 512 && options.getBoolean("interval_phase_tiles").value_or(true))
    p.features.insert("interval_phase_tiles");
  if (options.get("block_packed_columns") && !options.getBoolean("block_packed_columns"))
    return llvm::createStringError("block_packed_columns requires a boolean");
  if (options.getBoolean("block_packed_columns").value_or(true))
    p.features.insert("block_packed_columns");
  if (options.get("block_private_depth") && !options.getBoolean("block_private_depth"))
    return llvm::createStringError("block_private_depth requires a boolean");
  if (options.getBoolean("block_private_depth").value_or(true))
    p.features.insert("block_private_depth");
  // Reserve half the private cache for the input streams of a shared fold.
  caps->sharedFoldRowBytes = caps->l1CacheBytes / 2;
  caps->packedOwners = std::clamp<int64_t>(*bits / 32, 4, 16);
  if (p.features.count("record_vnni") && caps->ownerRegisters >= 16) {
    // Four activation packets, pair sums, zero and two masks are shared.
    // Each concurrent record has four dot4 partials, its own correction
    // and a running FP32 sum. Only offer groups that fit the vector file.
    caps->packedRecordColumns = (caps->ownerRegisters - 8) / 6;
  }
  if (options.get("record_group")) {
    auto group = options.getInteger("record_group");
    if (!group || *group <= 0 || (*group & (*group - 1)) ||
        *group > caps->packedRecordColumns)
      return llvm::createStringError("record_group requires a supported power of two within the VNNI register budget");
    caps->packedRecordColumns = *group;
  }
  if (options.getBoolean("record_pairs").value_or(false) &&
      (!p.features.count("record_pairs") || !caps->packedRecordColumns))
    return llvm::createStringError("record_pairs requires AVX-512BW, AVX2 and VNNI with at least 16 registers");
  // BRGEMM accepts multiple register rows in one task. The shared CPU
  // decision checks owner divisibility and the resident score window.
  caps->orderedMatrixOwners = p.features.count("avx512f") || p.features.count("avx2")
                                  ? 256 : 0;
  // The wide replay loop groups 16-lane chunks in pairs and stages
  // values larger than a single 32-element register block.
  caps->orderedValueMinColumns = 64;
  caps->materializeMatrixScores = true;
  caps->separateValueProjection = true;
  caps->staticCyclicFoldTasks = true;
  caps->orderedValueColumnMultiple = 32;
  caps->handlesPanelTails = true;
  caps->workers = *workers;
  int64_t v = *bits / 32;
  auto matrix = std::make_shared<intentdsl::cpu::MatrixMachine>();
  matrix->i8DotRate = p.features.count("amx_int8") ? 16 : 4;
  matrix->bf16DotRate = p.features.count("amx_bf16") ? 8 : 2;
  matrix->f16DotRate = p.features.count("amx_fp16") ? 8 : 1;
  if (*bits == 512 && options.getBoolean("grouped_i8").value_or(false))
    matrix->integerPacking = "signed-dot4-panels";
  matrix->choices = {{2, v, 32, v},
                     {4, 2 * v, 64, v},
                     {8, 2 * v, 64, v},
                     {8, 4 * v, 64, v},
                     {8, 3 * v, 128, v},
                     {12, 2 * v, 128, v}};
  matrix->estimate = "exits/mojo::register-block";
  populateMojoMatrixContracts(*matrix, v);
  if (auto e = p.services.provide<intentdsl::cpu::MatrixMachine>(matrix))
    return e;
  if (auto e = p.services.provide<intentdsl::cpu::RowMachine>(caps))
    return e;
  return p;
}
} // namespace
void registerBlockCost(Pipeline &);
void registerOneDNN(Pipeline &);
void registerMatrixContracts(Pipeline &);
void bind(Pipeline &u) {
  intentdsl::cpu::registerWeightExp(u);
  intentdsl::kir::registerDotSemantics(
      u, "mojo", "bf16", "oneDNN BRGEMM / AVX-512 BF16; ATen CPU FlashAttentionKernel.cpp",
      "native",
      "oneDNN Data Types and Floating-point Math Mode; Intel SDM TDPBF16PS and "
      "VDPBF16PS: DAZ inputs, FTZ FP32 results independent of MXCSR.",
      "native_bf16_dot");
  intentdsl::kir::registerDotSemantics(
      u, "mojo", "f16", "oneDNN data types", "ieee",
      "FP16 widened to FP32 for accumulation; Intel SDM VCVTPH2PS.");
  intentdsl::kir::registerDotSemantics(
      u, "mojo", "fp8", "target matrix primitive", "undocumented",
      "FP8 matrix unit on this CPU target: no documented implementation.");
  registerBlockCost(u);
  registerOneDNN(u);
  registerMatrixContracts(u);
  u.dialects = dialect;
  for (StringRef phase : {"legal", "realized", "callable"})
    u.boundaries.push_back(
        {phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &p) {
            auto *caps = p.services.get<intentdsl::cpu::RowMachine>();
            if (phase == "legal" && caps) {
              // A CPU checkpoint can precede explicit score panel formation.
              intentdsl::cpu::addOrderedProjections(pm, p, /*resume=*/true);
              intentdsl::cpu::addNativeVectorLowering(pm, caps->vectorBits,
                                                      /*lowerRegisterStrips=*/true);
              intentdsl::cpu::addOwnerGroupSchedule(pm, p);
            }
            if (phase == "callable")
              publishABI(pm, p);
            if (phase == "realized" && caps) {
              intentdsl::cpu::addOwnerGroupProjection(pm, p);
              realizeMatrix(pm, p);
            }
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &p) {
            if (phase == "legal")
              return intentdsl::cpu::verifyTask(m, p, "private-values");
            return verifyLoops(m, p, phase == "callable");
          }});
  registerVectorPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerContractionPatterns(u);
  registerControlPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerHostTransferPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerOwnerTaskPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerMemoryPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerMatrixEpiloguePatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerMatrixExecutablePattern(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerEmptySuitePattern(u, u.boundaries.back().gate);
  ExitImplementation exit;
  exit.terminal = mojoTerminalPrinter();
  exit.terminal.runtimeSources["records"] =
      runtimeSource("runtime/mojo/kernels/records.mojo").str();
  exit.capabilities = capabilities;
  u.exit = std::move(exit);
}
} // namespace intentdsl::mojo_pipeline
