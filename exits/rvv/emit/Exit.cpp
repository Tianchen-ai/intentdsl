#include "../legalize/Matrix.h"
#include "llvm/Support/MathExtras.h"
#include "intentdsl/Compiler/Resources.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "intentdsl/levels/execution/cpu/ir/NativeVectors.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include <algorithm>
#include <fstream>
#include <set>
#include <string>
#if defined(__riscv) && defined(__linux__)
#include <sched.h>
#endif

using namespace intentdsl::compiler;
using namespace mlir;

namespace intentdsl::rvv_pipeline {
void registerVectorPatterns(Pipeline &, DialectGate &);
void registerControlPatterns(Pipeline &, DialectGate &);
void registerHostTransferPatterns(Pipeline &, DialectGate &);
void registerOwnerTaskPatterns(Pipeline &, DialectGate &);
void registerMatrixExecutablePattern(Pipeline &, DialectGate &);
void registerRegisterTilePatterns(Pipeline &, DialectGate &);
void dialect(DialectRegistry &);
TerminalPrinter rvvTerminalPrinter();
void registerRVVMatrixContracts(Pipeline &);
void populateRVVMatrixContracts(intentdsl::cpu::MatrixMachine &, int64_t,
                                 int64_t);
void publishRVVABI(OpPassManager &);
void lower(OpPassManager &, StringRef, const intentdsl::CallFacts &,
           const RecordFields &, const TargetProfile &);
LogicalResult verifyHost(ModuleOp, const TargetProfile &, StringRef);

namespace {
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile p;
  if (options.empty())
    return p;
  auto bits = options.getInteger("vector_bits"),
       workers = options.getInteger("workers");
  if (options.getString("arch").value_or("riscv64") != "riscv64")
    return llvm::createStringError("the RVV exit requires a riscv64 target");
  if (!bits || !workers || *workers <= 0 ||
      (*bits != 128 && *bits != 256 && *bits != 512 && *bits != 1024))
    return llvm::createStringError(
        "invalid execution group or vector capabilities");
  if (auto err = intentdsl::bindPerformance(
          p, options, "",
          options.getString("calibration").value_or("").str(), *workers))
    return std::move(err);

  p.features.insert("v");
  if (auto err = intentdsl::shared::bindProductSharing(p, options)) return err;
  int64_t v = *bits / 32;
  int64_t vecRegs = options.getInteger("vector_registers")
                        .value_or(32);
  int64_t maxLmul8 =
      options.getInteger("max_lmul_eighths").value_or(64);
  int64_t privStack =
      options.getInteger("private_stack_bytes").value_or(65536);
  bool hasZvfbfmin = options.getBoolean("zvfbfmin").value_or(false);
  if (vecRegs <= 0 || vecRegs > 32 || maxLmul8 <= 0 || maxLmul8 > 64 ||
      !llvm::isPowerOf2_64(maxLmul8) || privStack <= 0)
    return llvm::createStringError("invalid probed vector register budget");
  if (options.get("register_products") && !options.getBoolean("register_products"))
    return llvm::createStringError("register_products requires a boolean");
  if (options.getBoolean("register_products").value_or(true) &&
      vecRegs >= 24 && maxLmul8 >= 8)
    p.features.insert("register_products");
  if (auto *features = options.getArray("features")) {
    auto has = [&](StringRef name) {
      return llvm::any_of(*features, [&](const llvm::json::Value &v) {
        return v.getAsString() == name;
      });
    };
    if (has("zfh") && has("zvfh"))
      p.features.insert("wide_half_fma");
  }

  if (auto *value = options.get("row_streams"); value && !value->getAsBoolean())
    return llvm::createStringError("row_streams requires a boolean");
  if (options.getBoolean("row_streams").value_or(true) && maxLmul8 >= 32 && vecRegs >= 24)
    p.features.insert("row_streams");
  auto caps = std::make_shared<intentdsl::cpu::RowMachine>();
  if (options.get("partial_moments") && !options.getBoolean("partial_moments"))
    return llvm::createStringError("partial_moments requires a boolean");
  caps->partialMoments = options.getBoolean("partial_moments").value_or(true);
  caps->vectorBits = *bits;
  caps->legalizeScalars = [](OpPassManager &pm) {
    intentdsl::kir::legalizeElementwise(pm, intentdsl::kir::MathTarget::RVV);
    intentdsl::kir::legalizeArithmetic(pm, intentdsl::kir::MathTarget::RVV);
  };
  caps->l1CacheBytes = options.getInteger("l1_cache_bytes").value_or(0);
  caps->pageBytes = options.getInteger("page_bytes").value_or(0);
  caps->l2CacheBytes = options.getInteger("l2_cache_bytes").value_or(0);
  caps->l3CacheBytes = options.getInteger("l3_cache_bytes").value_or(0);
  caps->panelRowSweeps = true;
  caps->orderedDotTokens = std::min<int64_t>(
      v, intentdsl::cpu::RowMachine::streamedDotTokens);
  caps->packedOwners = std::clamp<int64_t>(v, 4, 16);
  // A short product consumes e16,m2 either as two halves (VLEN128) or
  // as a complete scale group. The four-column window holds raw bytes
  // and widened products at once and needs e16,m8 on VLEN256.
  const bool partialCapable = vecRegs == 32 && maxLmul8 >= 16;
  if (options.get("record_group") && !options.getInteger("record_group"))
    return llvm::createStringError("record_group requires an integer");
  int64_t group = options.getInteger("record_group").value_or(
      partialCapable ? 1 : caps->packedOwners);
  if (group < 1 || group > caps->packedOwners || (group & (group - 1)))
    return llvm::createStringError("record_group must be a supported power of two");
  caps->packedRecordColumns = group;
  if (options.get("record_partials") && !options.getBoolean("record_partials"))
    return llvm::createStringError("record_partials requires a boolean");
  bool partial = options.getBoolean("record_partials").value_or(*bits == 128 || group < 4);
  if (!partial && (*bits == 128 || group < 4))
    return llvm::createStringError("record_partials=false needs four owners and 32 byte lanes");
  int64_t requiredLmul = partial ? 2 : *bits == 256 ? 8 : 4;
  const bool packedTile = vecRegs == 32 && maxLmul8 >= 8 * requiredLmul;
  if (options.get("record_tiles") && !options.getBoolean("record_tiles"))
    return llvm::createStringError("record_tiles requires a boolean");
  if (options.getBoolean("record_tiles").value_or(packedTile)) {
    if (!packedTile)
      return llvm::createStringError(
          "record_tiles requires 32 registers and LMUL >= %lld",
          static_cast<long long>(requiredLmul));
    p.features.insert("record_tiles");
    if (partial)
      p.features.insert("short_record_tiles");
  }
  caps->orderedMatrixOwners = 256;
  caps->separateValueProjection = true;
  caps->staticCyclicFoldTasks = true;
  caps->ownerStackBytes = privStack;
  caps->privateTileBytes = privStack;
  caps->ownerRegisters = vecRegs;
  // Keep the source and mask for exceptional lanes while evaluating the
  // reduced argument, polynomial and two normal scaling factors. Budget
  // seven live groups and reserve two physical registers for masks.
  for (StringRef key : {"packet_exp", "exp_u10"})
    if (options.get(key) && !options.getBoolean(key))
      return llvm::createStringError(key + " requires a boolean");
  for (int64_t group : {4, 2, 1}) {
    if (8 * group > maxLmul8 || 7 * group + 2 > vecRegs)
      continue;
    if (options.getBoolean("packet_exp").value_or(true))
      caps->expPacketLanes = group * (*bits / 32);
    if (options.getBoolean("exp_u10").value_or(true))
      p.features.insert("exp_u10_m" + std::to_string(group));
    break;
  }
  if (options.get("panel_products") && !options.getBoolean("panel_products"))
    return llvm::createStringError("panel_products requires a boolean");
  if (options.getBoolean("panel_products").value_or(true) && maxLmul8 >= 8 &&
      vecRegs >= 8) {
    caps->panelProduct = "exits/rvv::private-panel-fma";
    caps->orderedPanelProduct = "exits/rvv::private-panel-ordered";
    // Reserve a group for the RHS and leave space for temporary values.
    int64_t groups = std::min({maxLmul8 / 8, (vecRegs - 2) / 5, int64_t(4)});
    caps->panelRegisterGroup = groups >= 4 ? 4 : groups >= 2 ? 2 : 1;
  }
  caps->workers = *workers;
  {
    // Software f32->bf16 RNE requires (4 * groups + 1) <= vector_registers.
    int64_t maxCastGroups =
        hasZvfbfmin ? (vecRegs / 2) : std::max<int64_t>(1, (vecRegs - 1) / 4);
    int64_t maxLmulGroups = std::max<int64_t>(1, maxLmul8 / 8);
    int64_t limitGroups =
        std::min({int64_t(4), maxCastGroups, maxLmulGroups,
                  std::max<int64_t>(1, int64_t(64) / v)});
    int64_t p2Groups = 1;
    while (p2Groups * 2 <= limitGroups)
      p2Groups *= 2;
    caps->wideningPanel = p2Groups * v;
  }
  caps->boundWidening = true;
  // Full strips support indexed loads. A masked tail must still guard each
  // address before dereference, including empty sparse segments.
  caps->scalarizesMaskedReads = false;
  caps->vectorPrivateTransfers = false;
  // Reserve half the private cache for the input streams of a shared fold.
  caps->sharedFoldRowBytes = caps->l1CacheBytes / 2;
  caps->ownerVectorLanes = caps->narrowOwnerVectorLanes = v;
  caps->ownerStreamGrainLimit = 65536;
  caps->rankOneOwnerSlices = true;
  caps->sharedOwnerSlices = true;
  caps->clampOwnerPrefixes = true;
  caps->unsignedOwnerCompare = caps->unorderedOwnerNE = caps->ieeeOwnerExtrema =
      true;
  caps->integerNarrowCarry = true;
  caps->repeatedScoreOwners = std::min<int64_t>(v, vecRegs / 4);

  auto matrix = std::make_shared<intentdsl::cpu::MatrixMachine>();
  matrix->choices = {
      {2, v, 32, v}, {4, 2 * v, 64, v}, {8, 4 * v, 128, v}, {8, 3 * v, 64, v}};
  matrix->estimate = "exits/rvv::native-panels";
  populateRVVMatrixContracts(*matrix, v, vecRegs);
  if (auto e = p.services.provide<intentdsl::cpu::MatrixMachine>(matrix))
    return e;
  if (auto e = p.services.provide<RecordFields>(std::make_shared<RecordFields>(
          RecordFields{caps->boundWidening, vecRegs, maxLmul8, hasZvfbfmin,
                       privStack})))
    return e;

  if (auto e = p.services.provide<intentdsl::cpu::RowMachine>(caps))
    return e;
  return p;
}
} // namespace

void nativePanelCost(Pipeline &);
void bind(Pipeline &u) {
  intentdsl::cpu::registerWeightExp(u);
  intentdsl::kir::registerDotSemantics(
      u, "rvv", "bf16", "RVV widening product", "ieee",
      "BF16 is widened to FP32 before the product.");
  intentdsl::kir::registerDotSemantics(
      u, "rvv", "f16", "RVV widening product", "ieee",
      "FP16 is widened to FP32 before the product.");
  intentdsl::kir::registerDotSemantics(
      u, "rvv", "fp8", "RVV matrix primitive", "undocumented",
      "No native FP8 contraction.");
  nativePanelCost(u);
  registerRVVMatrixContracts(u);
  u.dialects = dialect;
  for (StringRef phase : {"legal", "realized", "callable"})
    u.boundaries.push_back(
        {phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
            int64_t tailVec = 1;
            if (auto *rm = p.services.get<intentdsl::cpu::RowMachine>())
              tailVec = std::max<int64_t>(1, rm->vectorBits / 32);
            if (phase == "legal")
              intentdsl::cpu::addNativeVectorLowering(
                  pm, tailVec * 32, /*lowerRegisterStrips=*/!p.features.count("v"));
            if (phase == "realized")
              intentdsl::cpu::addOwnerGroupProjection(pm, p);
            const auto *rf = p.services.get<RecordFields>();
            if (!rf || !p.services.get<intentdsl::CallFacts>())
              return llvm::createStringError("RVV lowering requires bound CPU vector and argument facts");
            lower(pm, phase, *p.services.get<intentdsl::CallFacts>(), *rf,
                  p);
            if (phase == "callable")
              publishRVVABI(pm);
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &p) {
            return verifyHost(m, p, phase);
          }});
  registerVectorPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerControlPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerHostTransferPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerOwnerTaskPatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerMatrixExecutablePattern(u, u.boundaries[u.boundaries.size() - 2].gate);
  registerRegisterTilePatterns(u, u.boundaries[u.boundaries.size() - 2].gate);
  ExitImplementation exit;
  exit.terminal = rvvTerminalPrinter();
  exit.terminal.runtimeSources["native"] =
      runtimeSource("runtime/rvv/kernels/native.h").str();
  exit.terminal.runtimeSources["streams"] =
      runtimeSource("runtime/rvv/kernels/streams.h").str();
  exit.terminal.runtimeSources["record_fields"] =
      runtimeSource("runtime/rvv/kernels/record_fields.h").str();
  exit.terminal.runtimeSources["record_tile"] =
      runtimeSource("runtime/rvv/kernels/record_tile.h").str();
  exit.terminal.runtimeSources["records"] =
      runtimeSource("runtime/rvv/kernels/records.h").str();
  exit.capabilities = capabilities;
  u.exit = std::move(exit);
}
} // namespace intentdsl::rvv_pipeline
