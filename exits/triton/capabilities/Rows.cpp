#include "Target.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/MatrixTransferLayout.h"
#include "intentdsl/levels/execution/block/ir/SegmentTiles.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "llvm/Support/MathExtras.h"
#include "intentdsl/levels/execution/block/decisions/Cuda.h"

namespace intentdsl::triton_pipeline {
using namespace intentdsl::compiler;
bool tritonPanelPermitsTma(mlir::Operation *, mlir::func::FuncOp, bool);

// A routed row brings a live destination, a source index and a validity
// predicate across the whole reduction. A dense batched contraction or
// a plain interval of rows does not have that register lifetime.
static bool routedHalfProduct(mlir::Operation *domain, int64_t, const CallFacts &) {
  bool found = false;
  auto walk = domain->walk([&](mlir::Operation *op) {
    if (op->getName().stripDialect() != "contract")
      return mlir::WalkResult::advance();
    if (!kir::contractRoutes(*op))
      return mlir::WalkResult::interrupt();
    for (auto v : op->getOperands().take_front(2)) {
      auto ty = mlir::dyn_cast<mlir::MemRefType>(v.getType());
      if (!ty || !(ty.getElementType().isF16() || ty.getElementType().isBF16()))
        return mlir::WalkResult::interrupt();
    }
    found = true;
    return mlir::WalkResult::advance();
  });
  return found && !walk.wasInterrupted();
}

static bool batchedNarrowProduct(mlir::Operation *domain, int64_t, const CallFacts &) {
  // The very same predicate is queried before tiling and inside panel_fold.
  bool found = false;
  auto walk = domain->walk([&](mlir::Operation *op) {
    if (op->getName().stripDialect() != "contract")
      return mlir::WalkResult::advance();
    for (auto v : op->getOperands().take_front(2)) {
      auto ty = mlir::dyn_cast<mlir::MemRefType>(v.getType());
      if (!ty || ty.getRank() != 3 ||
          !(ty.getElementType().isF16() || ty.getElementType().isBF16()))
        return mlir::WalkResult::interrupt();
    }
    found = true;
    return mlir::WalkResult::advance();
  });
  return found && !walk.wasInterrupted();
}

llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile profile;
  if (auto err = intentdsl::block::bindCudaProfile(profile, options))
    return err;
  auto arch = options.getInteger("sm");
  if (!arch)
    return profile;
  if (*arch != 90 && *arch != 120)
    return llvm::createStringError("unsupported Triton GPU architecture");
  auto target = std::make_shared<intentdsl::itsrc::TritonTarget>();
  // Triton static_range expands the body in its Python frontend. Budget
  // the expanded operations: the w41 packed reductions needed up to about
  // 500 ops, with Q6 native compile already approaching one second.
  target->expandedReductionOps = 512;
  target->permitTma = options.getBoolean("allow_tma").value_or(false);
  if (options.get("host_descriptors") && !options.getBoolean("host_descriptors"))
    return llvm::createStringError("host_descriptors must be a boolean");
  target->hostDescriptors = target->permitTma &&
                            options.getBoolean("host_descriptors").value_or(false);
  auto abi = options.getBoolean("host_descriptor_abi");
  if (target->hostDescriptors && abi && !*abi)
    return llvm::createStringError("the installed Triton lacks host descriptor support");
  target->hostMatrixDescriptors = target->permitTma && !options.get("host_descriptors") &&
                                  abi.value_or(false);
  target->hostPrefixDescriptors = target->permitTma && *arch == 90 &&
                                  !options.get("host_descriptors") && abi.value_or(false);
  target->hostWarpDescriptors = target->permitTma && *arch == 120 &&
                                !options.get("host_descriptors") && abi.value_or(false);
  if (options.get("split_warp_products") && !options.getBoolean("split_warp_products"))
    return llvm::createStringError("split_warp_products must be a boolean");
  if (*arch != 120 && options.getBoolean("split_warp_products").value_or(false))
    return llvm::createStringError("split_warp_products requires SM120 warp-level MMA");
  if (*arch == 120 && options.getBoolean("split_warp_products").value_or(false))
    profile.features.insert("split-warp-products");
  if (options.get("warp_prefix_loads") && !options.getBoolean("warp_prefix_loads"))
    return llvm::createStringError("warp_prefix_loads must be a boolean");
  if (*arch == 120) {
    // Explicit descriptor or microkernel comparisons own their physical
    // transfer choice. Let the ordinary launch use the dense-view proof.
    bool automatic = abi.value_or(false) && !options.get("host_descriptors") &&
                     !options.get("split_warp_products");
    bool choose = options.getBoolean("warp_prefix_loads").value_or(automatic);
    using Layout = intentdsl::block::ReplicatedOperand;
    if (auto err = profile.services.provide<Layout>(
            std::make_shared<Layout>(Layout{32, 255, 128, 8, 4, choose})))
      return err;
  }
  target->scaledMma = (*arch == 90 || *arch == 120);
  if (auto err =
          profile.services.provide<intentdsl::itsrc::TritonTarget>(target))
    return std::move(err);
  auto caps = std::make_shared<intentdsl::RowCapacity>();
  caps->onlineRowReductions = true;
  caps->maxColumnPanel = 256;
  caps->maxKeyPanel = 8192;
  caps->binary64RowReductions = true;
  caps->globalAtomicBins=true;
  auto matrix = intentdsl::block::cudaMatrixTarget(
      "exits/triton", options,
      intentdsl::block::MatrixTarget::ScaledAccess::MaskedTiles,
      target->scaledMma, intentdsl::itsrc::matrixOperands.mixedMX);
  matrix->globalTransfer =
      intentdsl::block::MatrixTarget::GlobalTransfer::Descriptor;
  if ((*arch == 90 || *arch == 120) && options.getInteger("max_threads").value_or(0) >= 128)
    matrix->segmentPartialLaunch = llvm::json::Object{{"num_warps", 4}, {"num_stages", 2}};
  // The device supplies allow_tma after checking every runtime view.
  // Matrix scheduling may narrow this capability, never manufacture it.
  auto descriptors = options.getBoolean("matrix_descriptors");
  if (options.get("matrix_descriptors") && !descriptors)
    return llvm::createStringError("matrix_descriptors must be a boolean");
  matrix->allowTensorMemory = target->permitTma && descriptors.value_or(true);
  if (*arch == 90 && matrix->allowTensorMemory &&
      (target->hostDescriptors || target->hostPrefixDescriptors))
    target->shiftedPanelBytes = options.getInteger("dynamic_shared_per_block").value_or(0);
  target->hostWindowDescriptors =
      matrix->allowTensorMemory && abi.value_or(false) &&
      (target->hostDescriptors || target->hostMatrixDescriptors);
  // A direct rank-five output can use a pre-bound store on both targets.
  // Only opt into the register-fed input pipeline on SM120 by default.
  if (target->hostWindowDescriptors && (*arch == 120 || target->hostDescriptors)) {
    using Pipeline = intentdsl::block::WindowDescriptorPipeline;
    auto shared = options.getInteger("shared_per_sm").value_or(0);
    auto storage = [](int64_t m, int64_t n, int64_t k, int64_t resultBytes,
                      mlir::DictionaryAttr row) -> int64_t {
      auto stages = row ? row.getAs<mlir::IntegerAttr>("num_stages") : mlir::IntegerAttr{};
      if (!stages || stages.getInt() < 2)
        return 0;
      // Each pipeline slot has two 16-bit panels, two FP32 vectors and
      // two i64 completion barriers. The transformed right operand stays
      // live through the dot. Its storage can serve the final TMA store.
      int64_t slot = (2 * (m + n) + 8) * k + 16;
      return std::max((stages.getInt() - 1) * slot + 2 * k * n,
                      m * n * resultBytes);
    };
    if (auto err = profile.services.provide<Pipeline>(
            std::make_shared<Pipeline>(Pipeline{shared, 2, storage})))
      return err;
  }
  if (*arch == 90 && matrix->allowTensorMemory) {
    // Use the same two-owner saturation hypothesis and per-owner register
    // budget as the checked panel pipeline. A wider CTA can occupy both.
    using Transfer = intentdsl::block::StagedMatrixTransfer;
    auto stages = [](mlir::DictionaryAttr row) -> int64_t {
      auto count = row ? row.getAs<mlir::IntegerAttr>("num_stages") : mlir::IntegerAttr{};
      return count ? count.getInt() : 0;
    };
    if (auto err = profile.services.provide<Transfer>(
            std::make_shared<Transfer>(Transfer{2, stages, target->hostPrefixDescriptors})))
      return err;
  }
  if (target->hostDescriptors || target->hostPrefixDescriptors)
    matrix->panelTransfer = tritonPanelPermitsTma;
  // A row-major member reused on both sides of a logical transpose
  // requires a staging allocation for layout conversion in TritonGPU.
  profile.features.insert("transposed-member-staging");
  matrix->flatRecordBitPlanes = true;
  matrix->flatSplitDequant = (*arch != 90);
  matrix->splitDequantWriteScale = 1.0;
  matrix->smMmaOpsPerNs = (*arch == 90 ? 4500.0 : 1800.0);
  matrix->librarySmMmaOpsPerNs = (*arch == 90 ? 5500.0 : 2100.0);
  if (*arch == 90)
    profile.features.insert("warp-group-mma");
  if (*arch == 120)
    matrix->fragments = {16, 8, 8, /*splitZeroLeft=*/true, /*streamStages=*/2};
  if (options.get("paired_warpgroup") && !options.getBoolean("paired_warpgroup"))
    return llvm::createStringError("paired_warpgroup must be a boolean");
  if (options.getBoolean("paired_warpgroup").value_or(false)) {
    if (*arch != 90 || !(target->hostDescriptors || target->hostPrefixDescriptors))
      return llvm::createStringError("paired warp groups require SM90 host TMA descriptors");
    profile.features.insert("paired-warpgroup");
  }
  if (options.get("guard_empty_prefix") && !options.getBoolean("guard_empty_prefix"))
    return llvm::createStringError("guard_empty_prefix must be a boolean");
  if (options.get("checked_prefix") && !options.getBoolean("checked_prefix"))
    return llvm::createStringError("checked_prefix must be a boolean");
  if (options.getBoolean("checked_prefix").value_or(*arch == 90))
    profile.features.insert("checked-prefix");
  if (*arch == 90 && options.getBoolean("guard_empty_prefix").value_or(true))
    profile.features.insert("guard-empty-prefix");
  if (options.get("parallel_panel_reads") && !options.getBoolean("parallel_panel_reads"))
    return llvm::createStringError("parallel_panel_reads must be a boolean");
  if (*arch == 90 && options.getBoolean("parallel_panel_reads").value_or(true))
    profile.features.insert("parallel-panel-reads");
  if (options.get("limit_panel_hoisting") && !options.getBoolean("limit_panel_hoisting"))
    return llvm::createStringError("limit_panel_hoisting must be a boolean");
  if (*arch == 120 && options.getBoolean("range_licm_abi").value_or(false) &&
      options.getBoolean("limit_panel_hoisting").value_or(true))
    profile.features.insert("limit-panel-hoisting");
  if (*arch == 90)
    matrix->tiles = {
        {2, 32, 256, R"({"num_warps":1,"num_stages":2})", "q4k_dot"},
        {4, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {8, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {16, 32, 32, R"({"num_warps":4,"num_stages":2})"},
        {32, 64, 32, R"({"num_warps":4,"num_stages":3})"},
        {64, 32, 32, R"({"num_warps":4,"num_stages":2})", "contract", 2},
        {32, 64, 64, R"({"num_warps":4,"num_stages":3})", "contract"},
        {64, 64, 32, R"({"num_warps":4,"num_stages":3})"},
        {64, 32, 64, R"({"num_warps":4,"num_stages":3})", "window_contract"},
        {64, 64, 64, R"({"num_warps":4,"num_stages":3})", "window_contract"},
        {64, 128, 32, R"({"num_warps":8,"num_stages":3})", "window_contract"},
        {64, 64, 64, R"({"num_warps":4,"num_stages":5})", "contract", 2},
        {64, 128, 64, R"({"num_warps":4,"num_stages":5})", "contract", 2},
        {64, 128, 64, R"({"num_warps":8,"num_stages":3})"},
        {64, 64, 128, R"({"num_warps":4,"num_stages":3})", "scaled_contract"},
        {64, 128, 128, R"({"num_warps":8,"num_stages":3})", "scaled_contract"},
        {128, 128, 128, R"({"num_warps":8,"num_stages":3})", "scaled_contract"},
        {128, 128, 64, R"({"num_warps":8,"num_stages":3})", "contract"},
        {128, 256, 64, R"({"num_warps":8,"num_stages":4})", "contract", 2}};
  else
    matrix->tiles = {
        {2, 32, 256, R"({"num_warps":1,"num_stages":2})", "q4k_dot"},
        {4, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {8, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {16, 32, 32, R"({"num_warps":4,"num_stages":2})"},
        {32, 64, 32, R"({"num_warps":4,"num_stages":2})"},
        {64, 32, 32, R"({"num_warps":4,"num_stages":2})", "contract", 2},
        {32, 64, 64, R"({"num_warps":4,"num_stages":3})", "contract"},
        {64, 64, 64, R"({"num_warps":4,"num_stages":4})", "contract", 2},
        {128, 64, 64, R"({"num_warps":8,"num_stages":4})", "contract", 2},
        {64, 64, 64, R"({"num_warps":4,"num_stages":3})"},
        {64, 128, 64, R"({"num_warps":8,"num_stages":4})", "contract", 2},
        {64, 128, 64, R"({"num_warps":8,"num_stages":2})"},
        {128, 128, 64, R"({"num_warps":8,"num_stages":3})", "contract", 2},
        {64, 64, 128, R"({"num_warps":4,"num_stages":3})", "scaled_contract"},
        {64, 128, 128, R"({"num_warps":8,"num_stages":2})", "scaled_contract"},
        {128, 128, 128, R"({"num_warps":8,"num_stages":2})", "scaled_contract"}};

  if (*arch == 120 && options.getInteger("warp_size") == 32 &&
      options.getInteger("max_threads").value_or(0) >= 128) {
    // Keep the same output tile and K order. With three stages, two
    // pairs of narrow input panels are live plus one barrier per pair.
    // Even at the register allocation ceiling, four warps leave space
    // for an independent indexed CTA. Prefer the shallower row on equal
    // traffic only when this restores overlap lost by the deeper panel.
    constexpr int64_t side = 128, k = 32, warps = 4, stages = 3;
    auto staging = [](int64_t depth) -> int64_t {
      return (stages - 1) * (2 * side * depth * sizeof(uint16_t) + 8);
    };
    constexpr int64_t registers = warps * 32 * 256;
    int64_t shared = options.getInteger("shared_per_sm").value_or(0);
    int64_t words = options.getInteger("registers").value_or(0);
    if (shared >= 2 * staging(k) && words >= 2 * registers &&
        options.getInteger("dynamic_shared_per_block").value_or(0) >= staging(k) &&
        (shared < 2 * staging(2 * k) || words < 4 * registers))
      matrix->tiles.insert(matrix->tiles.begin(),
                           {side, side, k, R"({"num_warps":4,"num_stages":3})",
                            "contract", 2, routedHalfProduct, 2});
  }
  if (*arch == 120 && matrix->allowTensorMemory) {
    // A descriptor pipeline buffers stages-1 K panels plus one outgoing
    // tile. Prefer the shallower native row only if it restores a second
    // resident CTA. Keep the deeper row available for explicit schedules.
    auto shared = options.getInteger("shared_per_sm").value_or(0);
    constexpr int64_t side = 64, depth = 64;
    constexpr int64_t inputs = 2 * (side + side) * depth;
    constexpr int64_t output = 2 * side * side;
    if (shared > 2 * (2 * inputs + output) && shared < 2 * (3 * inputs + output))
      matrix->tiles.insert(matrix->tiles.begin(),
                           {side, side, depth, R"({"num_warps":4,"num_stages":3})",
                            "contract", 2, batchedNarrowProduct});
  }
  if (*arch == 120)
    matrix->tiles.push_back({64, 128, 32, R"({"num_warps":4,"num_stages":3})",
                             "window_contract", 2});
  // Four warps retaining a 64-row FP32 inverse spill their replicated
  // RHS at 16 columns on SM90. Eight columns remove the local traffic.
  if (*arch == 90 || *arch == 120)
    matrix->simtSolveColumns = intentdsl::itsrc::matrixOperands.minIeeeF32Columns;
  // IEEE f32 issues scalar FMAs. Keep an operand panel and its accumulator
  // fragment resident together, instead of using a deep Tensor Core tile.
  if (*arch == 120) {
    matrix->simtTileFmas = 64 * 128 * 16;
    matrix->simtFoldFmas = 64 * 32 * 128;
    // Two warps hold 64 or 128 independent accumulators per thread.
    // On the wider tile, another prefetched fragment increases register spills.
    matrix->tiles.push_back({64, 64, 16, R"({"num_warps":2,"num_stages":2})", "contract", 0,
                             intentdsl::block::simtF32Contract});
    matrix->tiles.push_back({64, 128, 16, R"({"num_warps":2,"num_stages":1})", "contract", 0,
                             intentdsl::block::simtF32Contract});
  }
  if (auto err =
          profile.services.provide<intentdsl::block::MatrixTarget>(matrix))
    return std::move(err);
  caps->storeSectorBytes = 32;
  caps->nativePrivateHistogram = true;
  caps->privateBinGranule = 1;
  caps->privateBinCapacity = options.getInteger("shared_per_block");
  caps->maxExpandedReductionLanes = 65536;
  caps->independentWidths = {32, 64, 128};
  if(auto error=caps->bind(options))return error;
  struct NativeRow {
    unsigned id, rows, warps, stages;
  };
  static constexpr NativeRow hopper[] = {{0, 1, 4, 1}, {1, 2, 8, 1}, {2, 1, 8, 1}};
  static constexpr NativeRow blackwell[] = {{0, 1, 4, 1}, {1, 2, 4, 1}, {2, 1, 8, 1}};
  auto warp = options.getInteger("warp_size"),
       threads = options.getInteger("max_threads");
  if (!warp || !threads || *warp <= 0 || *threads <= 0)
    return llvm::createStringError(
        "expected local warp size and block thread limit");
  caps->scheduledWarpWidth = unsigned(*warp);
  target->maxWarps = *threads / *warp;
  if ((*arch == 90 || *arch == 120) && *warp == 32 && target->maxWarps >= 4 &&
      options.getInteger("registers").value_or(0) >= 65536) {
    using Panel = intentdsl::block::WindowPanel;
    // A few consecutive steps amortize the input halo on SM90. For
    // register-fed SM120, prefer a wider transfer per independent row.
    auto panel = *arch == 90 ? Panel{*warp, 4, 2048} : Panel{2 * *warp, 1, 4096};
    if (auto e = profile.services.provide<Panel>(std::make_shared<Panel>(panel)))
      return e;
  }
  // On SM120 a complete column reduction can stay inside a single warp.
  // Budget one warp's share of the register file at 32 resident warps.
  // Keep the default multi-warp policy on architectures without this win.
  if (*arch == 120 && *warp == 32 && target->maxWarps >= 4)
    target->warpPanelWords = options.getInteger("registers").value_or(0) / 32;
  // Two independent narrow reads can overlap a serial update on these
  // issue paths. The owner scheduler still checks the live register set.
  if ((*arch == 90 || *arch == 120) && target->maxWarps >= 8)
    profile.features.insert("overlap-member-reads");
  // Reserve a 128-bit memory packet per issuing thread for independent
  // row maps. OwnerDependence also checks the live register footprint.
  if (target->maxWarps >= 8 && options.getInteger("registers").value_or(0) > 0)
    caps->mapIssueBytes = 8 * *warp * 16;
  if (options.get("resident_row_reductions") && !options.getBoolean("resident_row_reductions"))
    return llvm::createStringError("resident_row_reductions must be a boolean");
  // One CTA owns the whole row. Keep one word per expanded value and
  // another for its pointwise image. At least 16 warps are needed to
  // spread this live set across threads without excessive register use.
  if (options.get("resident_row_inputs") && !options.getBoolean("resident_row_inputs"))
    return llvm::createStringError("resident_row_inputs must be a boolean");
  if (auto words = options.getInteger("registers");
      words && *words > 0 && target->maxWarps >= 16 &&
      options.getBoolean("resident_row_reductions").value_or(true)) {
    profile.features.insert("resident-row-reduction");
    // Model one high word per lane for wide coordinates reused in the
    // epilogue. SM120 showed heavy spilling in full-register-file rows,
    // unlike SM90. This affects price, not the legal CTA shapes.
    if (*arch == 120)
      profile.features.insert("materialized-wide-coordinates");
    // SM90 can retain a complete strip at the largest ordinary width.
    // Let the owner proof check the exact pitches, alias groups, extra
    // publication inputs and private register footprint. Without that
    // proof the masked reduction cannot share a load with the final map.
    if (options.getBoolean("resident_row_inputs").value_or(*arch == 90))
      profile.features.insert("resident-row-inputs");
    if (auto err = profile.services.provide<intentdsl::block::RowRegisterBudget>(
            std::make_shared<intentdsl::block::RowRegisterBudget>(
                intentdsl::block::RowRegisterBudget{*words / 2})))
      return std::move(err);
  }
  for (const auto &r : (*arch == 90 ? hopper : blackwell)) {
    if (r.warps > *threads / *warp)
      continue;
    std::string payload;
    llvm::raw_string_ostream os(payload);
    os << llvm::json::Value(llvm::json::Object{
        {"num_warps", int64_t(r.warps)}, {"num_stages", int64_t(r.stages)}});
    const unsigned minWideRow = unsigned(r.warps) * unsigned(*warp) * 4u;
    for(unsigned width=1; width<=8192; width*=2) {
      if (r.id == 2 && width < minWideRow)
        continue;
      unsigned rowId = r.id < 2 ? (width * 2 + r.id) : (262144u + width);
      caps->rows.push_back({rowId, r.rows, width, payload});
      if(r.id==0 && width<=128)
        for(unsigned group:{8u,16u})
          caps->rows.push_back({65536+32*width+group,group,width,payload});
    }
  }
  if(auto registers=options.getInteger("registers"))
    if(auto err=profile.services.facts.query("register_file",{*registers,"reg32","CUDA",llvm::json::Object{{"source","device properties"}}}))return err;
  int64_t exchangeW = *arch == 90 ? 64 : 32;
  int64_t residentEl = 256;
  if (auto err = profile.services.provide<intentdsl::block::OwnerMachine>(
          std::make_shared<intentdsl::block::OwnerMachine>(
              intentdsl::block::OwnerMachine{
                  128, int(residentEl),
                  options.getInteger("dynamic_shared_per_block").value_or(0),
                  32768, exchangeW,
                  *arch == 90
                      ? options.getInteger("registers").value_or(0) * 7 / 16
                      : options.getInteger("registers").value_or(0) * 3 / 8,
                  *arch == 90 ? 64 : 0, *arch == 90 ? 2 : 1, 16, true, *warp,
                  /*scatterPanelWidth=*/*arch == 90 ? 32 : 64,
                  /*histogramPanelWidth=*/residentEl * 16,
                  /*minHistogramPanelWidth=*/64,
                  /*sortPanelWidth=*/*warp * *warp, /*minimumMatrixRows=*/16,
                  /*mappedPanelProducts=*/true, /*scalarizeMaskedCAS=*/true,
                  /*atomicOwnerFolds=*/true, /*blockAtomicMemoryBins=*/false,
                  /*nativeTileHistogram=*/true, /*orderedTileMemory=*/false,
                  /*groupedPanelReads=*/0, /*nativeUniformColumnExtract=*/false,
                  /*ownerVectorBytes=*/16,
                  /*fullUnrollTrips=*/16, /*fullUnrollBodyOps=*/48,
                  /*countStrip=*/nullptr, /*maxGridX=*/INT32_MAX,
                  /*maskedPrefixWords=*/0,
                  /*projectedIssueFmas=*/ *arch == 90 ? 64u * 64u * 16u : 0u,
                  /*addressableBytes=*/0, /*projectedWarps=*/int64_t(target->maxWarps)})))
    return err;
  std::string cal = options.getString("calibration")
                        .value_or(*arch == 90 ? "sm90" : "sm120")
                        .str();
  if (auto err = intentdsl::bindPerformance(
          profile, options, "", cal, options.getInteger("sm_count").value_or(1)))
    return std::move(err);
  if (auto e = profile.services.provide<intentdsl::RowCapacity>(caps))
    return e;
  return profile;
}
} // namespace intentdsl::triton_pipeline
