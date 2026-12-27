#include "Index.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/OrderedPanel.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/decisions/Cuda.h"
namespace intentdsl::cutile_pipeline {
namespace {
// The wide issue uses both worker groups for one accumulator. It cannot
// also keep a second result, an indexed input or a broadcast operand live.
bool fullDensePanels(mlir::Operation *domain, int64_t depth,
                     const intentdsl::CallFacts &facts) {
  auto shape = intentdsl::block::matrixShape(domain, facts);
  if (!shape) {
    llvm::consumeError(shape.takeError());
    return false;
  }
  if (shape->routed || shape->grouped || shape->batches != 1 ||
      shape->m <= 0 || shape->n <= 0 || shape->k <= 0 ||
      shape->m % 128 || shape->n % 256 || shape->k % depth)
    return false;
  // The realizer wraps each product in a panel fold before validating
  // the native row again. Apply the same proof on either representation.
  unsigned products = 0;
  auto match = domain->walk([&](mlir::Operation *step) {
    if (step->getName().stripDialect() != "contract")
      return mlir::WalkResult::advance();
    if (++products != 1 || intentdsl::kir::contractOffsets(*step) ||
        step->getNumOperands() != 2 ||
        !intentdsl::block::directHalfPanels(*step, facts, 2))
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  });
  return !match.wasInterrupted() && products == 1;
}

// The dynamic row interval is expressed by an offset array. Even a
// physically regular slice then has an indexed, mask-carrying path. The
// native issue row must be legal for that path and for its aligned peer.
bool indexedPanels(mlir::Operation *domain, int64_t, const intentdsl::CallFacts &) {
  return domain->walk([](mlir::Operation *op) {
    if (op->getName().stripDialect() != "contract" || !intentdsl::kir::contractOffsets(*op))
      return mlir::WalkResult::advance();
    auto a = mlir::getElementTypeOrSelf(op->getOperand(0));
    auto b = mlir::getElementTypeOrSelf(op->getOperand(1));
    return a == b && (a.isF16() || a.isBF16()) ? mlir::WalkResult::interrupt()
                                              : mlir::WalkResult::advance();
  }).wasInterrupted();
}
} // namespace
llvm::Expected<intentdsl::compiler::TargetProfile>
capabilities(const llvm::json::Object &options) {
  intentdsl::compiler::TargetProfile profile;
  if (auto err = intentdsl::block::bindCudaProfile(profile, options))
    return err;
  if (options.get("joint_row_sums") && !options.getBoolean("joint_row_sums"))
    return llvm::createStringError("joint_row_sums must be a boolean");
  if (options.get("atomic_panel_updates") && !options.getBoolean("atomic_panel_updates"))
    return llvm::createStringError("atomic_panel_updates must be a boolean");
  if (options.getBoolean("joint_row_sums").value_or(true))
    profile.features.insert("joint-row-sums");
  // tileiras expands nested ranges once their bounds become Python
  // literals. This was observed compiling group_norm_backward tail3
  // (>300 s with folding, 23.9 s with the computed bound; 0d97e7c1).
  if (auto err = profile.services.provide<intentdsl::cutile::TileIRToolchain>(
          std::make_shared<intentdsl::cutile::TileIRToolchain>(
              intentdsl::cutile::TileIRToolchain{/*expandsNestedLiteralBounds=*/true})))
    return err;
  auto architecture = options.getInteger("sm");
  if (!architecture)
    return profile;
  if (options.get("device_histogram") && !options.getBoolean("device_histogram"))
    return llvm::createStringError("device_histogram must be a boolean");
  // Native SM90 code for four independent 16x128 by 128x16 byte
  // products uses 64 registers per lane, 17 KiB of shared memory per CTA.
  // The memory limit for one CTA and the SM residency bound differ.
  constexpr int64_t countStorage = 2 * 512 * 16 + 256 * sizeof(int32_t);
  bool packedCounts = options.getBoolean("device_histogram").value_or(true) &&
                      options.getInteger("registers").value_or(0) >= 4 * 32 * 64 &&
                      options.getInteger("shared_per_block").value_or(0) >= countStorage;
  if (options.get("parallel_panel_reads") && !options.getBoolean("parallel_panel_reads"))
    return llvm::createStringError("parallel_panel_reads must be a boolean");
  if (*architecture == 90 && options.getBoolean("parallel_panel_reads").value_or(true))
    profile.features.insert("parallel-panel-reads");
  if (options.get("indexed_range_i32") && !options.getBoolean("indexed_range_i32"))
    return llvm::createStringError("indexed_range_i32 must be a boolean");
  if (options.getBoolean("indexed_range_i32").value_or(*architecture == 90))
    profile.features.insert("indexed-range-i32");
  if (options.get("fixed_indexed_views") && !options.getBoolean("fixed_indexed_views"))
    return llvm::createStringError("fixed_indexed_views must be a boolean");
  if (options.getBoolean("fixed_indexed_views").value_or(*architecture == 90))
    profile.features.insert("fixed-indexed-views");
  if (options.get("fixed_segment_views") && !options.getBoolean("fixed_segment_views"))
    return llvm::createStringError("fixed_segment_views must be a boolean");
  if (options.getBoolean("fixed_segment_views").value_or(false))
    profile.features.insert("fixed-segment-views");
  if (!options.get("fixed_segment_views"))
    profile.features.insert("auto-segment-views");
  if (!options.get("wide_group_workers") && *architecture == 90 &&
      options.getInteger("max_threads").value_or(0) >= 512)
    profile.features.insert("auto-packed-workers");
  for (const char *name : {"checked_prefix", "ordered_product_loads", "checked_ranges",
                           "checked_loop_tma",
                           "transpose_shared_products", "wide_shared_workers",
                           "contiguous_owner_rows", "wide_matrix_workers"})
    if (options.get(name) && !options.getBoolean(name))
      return llvm::createStringError("%s must be a boolean", name);
  if (options.getBoolean("checked_prefix").value_or(true))
    profile.features.insert("checked_prefix");
  if (options.getBoolean("transpose_shared_products").value_or(true))
    profile.features.insert("transpose-shared-products");
  // Keep a single CTA responsible for the full carried panel. Different
  // numbers of workers are legal within that ownership boundary.
  if (options.getInteger("max_threads").value_or(0) >= 512) {
    profile.features.insert("shared-product-layout");
    if (options.getBoolean("wide_shared_workers").value_or(true))
      profile.features.insert("wide-shared-workers");
  }
  if (options.getBoolean("contiguous_owner_rows").value_or(true))
    profile.features.insert("contiguous-owner-rows");
  // On SM90, the load permutation pays off only with a proven complete
  // prefix. Explicit settings independently control both transformations.
  if (options.getBoolean("ordered_product_loads").value_or(*architecture == 90))
    profile.features.insert("ordered_product_loads");
  if (!options.get("ordered_product_loads"))
    profile.features.insert("order-split-only");
  if (*architecture != 90 && *architecture != 120)
    return llvm::createStringError(
        "cuTile requires SM90 or SM120 and a nonnegative bound width");
  auto bits = options.getInteger("index_bits");
  if (bits != 32 && bits != 64)
    return llvm::createStringError(
        "cuTile requires a proven array index class");
  auto indices = std::make_shared<intentdsl::cutile::ArrayIndices>();
  profile.features.insert("rectangular-tiles");
  indices->bits = *bits;
  indices->scaledMma=*architecture>=100;
  indices->permitTma = options.getBoolean("allow_tma").value_or(false);
  int64_t warpSize = options.getInteger("warp_size").value_or(32);
  int64_t exchangeW = *architecture == 90 ? 64 : 32;
  int64_t residentEl = 256;
  if(auto registers=options.getInteger("registers"))
    if(auto err=profile.services.facts.query("register_file",{*registers,"reg32","CUDA",llvm::json::Object{{"source","device properties"}}}))return err;
  if (auto err = profile.services.provide<intentdsl::block::OwnerMachine>(
          std::make_shared<intentdsl::block::OwnerMachine>(
              intentdsl::block::OwnerMachine{
                  128, int(residentEl),
                  options.getInteger("dynamic_shared_per_block").value_or(0),
                  *architecture == 90 ? 32768 : 24576, exchangeW,
                  *architecture == 90
                      ? options.getInteger("registers").value_or(0) / 2
                      : options.getInteger("registers").value_or(0) * 3 / 8,
                  *architecture == 90 ? 64 : 0,
                  /*maxWarpgroups=*/1,
                  /*maxGroupReads=*/16,
                  /*nativeTileGather=*/false, warpSize,
                  /*scatterPanelWidth=*/64,
                  /*histogramPanelWidth=*/residentEl * 2,
                  /*minHistogramPanelWidth=*/64,
                  /*sortPanelWidth=*/warpSize * 16, /*minimumMatrixRows=*/16,
                  /*mappedPanelProducts=*/true, /*scalarizeMaskedCAS=*/false,
                  /*atomicOwnerFolds=*/true, /*blockAtomicMemoryBins=*/true,
                  /*nativeTileHistogram=*/false,
                  // cuTile's token_order_pass carries the last store token for
                  // a view across iterations and feeds it to the next gather.
                  /*orderedTileMemory=*/true,
                  /*groupedPanelReads=*/4,
                  /*nativeUniformColumnExtract=*/true,
                  /*ownerVectorBytes=*/16,
                  /*fullUnrollTrips=*/16, /*fullUnrollBodyOps=*/48,
                  packedCounts ? +[](int64_t bins, int64_t points) {
                    return bins >= 64 && bins <= 256 && llvm::isPowerOf2_64(bins) &&
                           points >= 512 && points % 512 == 0;
                  } : nullptr,
                  /*maxGridX=*/(int64_t(1) << 24) - 1,
                  // Three wide coordinates, predicate, payload, prefix
                  // and seed, plus local scan exchange temporaries.
                  /*maskedPrefixWords=*/12,
                  /*projectedIssueFmas=*/ *architecture == 90 ? 32u * 64u * 16u : 0u})))
    return err;
  std::string cal = options.getString("calibration")
                        .value_or(*architecture == 90 ? "sm90" : "sm120")
                        .str();
  if (auto err = intentdsl::bindPerformance(
          profile, options, "", cal, options.getInteger("sm_count").value_or(1)))
    return std::move(err);
  if (auto e =
          profile.services.provide<intentdsl::cutile::ArrayIndices>(indices))
    return e;
  auto table = std::make_shared<intentdsl::RowCapacity>();
  // On a register-fed CTA, the minimum four-warp team can take two
  // adjacent FP32 values per lane directly into a short state update.
  if (*architecture == 120 && warpSize == 32)
    table->directStateWords = 2 * 4 * warpSize;
  // A full contiguous strip can issue 128 bits per lane. Keep the
  // smaller native packets on targets where crossing to the next CTA
  // is cheaper than extending the lifetime of a wide strip.
  if (*architecture == 90 && warpSize == 32 &&
      options.getInteger("max_threads").value_or(0) >= 8 * warpSize &&
      options.getInteger("registers").value_or(0) >= 65536)
    table->mapIssueBytes = 8 * warpSize * 16;
  table->onlineRowReductions = true;
  table->maxColumnPanel = 256;
  table->fixedKeyPanel = 64;
  table->storeSectorBytes = 32;
  table->globalAtomicBins=true;
  auto matrix = intentdsl::block::cudaMatrixTarget(
      "exits/cutile", options,
      intentdsl::block::MatrixTarget::ScaledAccess::CompleteArrays,
      indices->scaledMma, intentdsl::cutile::matrixOperands.mixedMX);
  matrix->globalTransfer =
      intentdsl::block::MatrixTarget::GlobalTransfer::Rectangular;
  matrix->allowTensorMemory = indices->permitTma;
  // Use the minimum native worker team for the replication lower bound.
  // A rectangular input benefits from a guarded transfer, not two loops.
  if (*architecture == 120)
    matrix->fragments = {16, 8, 4, /*splitZeroLeft=*/false};
  if (indices->permitTma && warpSize == 32 &&
      options.getInteger("max_threads").value_or(0) >= 128) {
    using Issue = intentdsl::block::OrderedPanelIssue;
    // Reuse the RHS across more rows on Hopper. Register-fed products
    // instead reuse the left tile across columns with a shorter K stage.
    Issue issue = matrix->fragments.warps ? Issue{64, 128, 64, 8}
                                          : Issue{128, 64, 128, 8};
    // A register-fed square product shares both operands across more
    // workers. Only the full team can hold the narrow ordered carry and
    // FP32 scaling temporaries. No other owner gains a larger budget.
    if (matrix->fragments.warps && options.getBoolean("wide_matrix_workers").value_or(true) &&
        options.getInteger("max_threads").value_or(0) >= 512) {
      Issue wide{128, 128, 64, 8, 8};
      auto *owner = profile.services.get<intentdsl::block::OwnerMachine>();
      if (owner && wide.fits(*matrix, *owner))
        issue = wide;
    }
    if (auto e = profile.services.provide<Issue>(std::make_shared<Issue>(issue)))
      return e;
    // Register-fed fragments benefit from releasing the incoming carry.
    // On warp-group MMA prefer a private output across the update loop.
    if (options.getBoolean("atomic_panel_updates").value_or(matrix->fragments.warps != 0)) {
      using Add = intentdsl::block::AtomicPanelIssue;
      // Native TileIR 1.6 feedback for a four-warp, three-stage issue
      // uses 50,236 bytes, including 1,084 beyond the operand panels.
      // Round this additional storage up to a 256-byte allocation unit.
      if (auto e = profile.services.provide<Add>(
              std::make_shared<Add>(Add{128, 128, 64, 4, 2, 3, 1280})))
        return e;
    }
  }
  if (*architecture == 90) {
    profile.features.insert("register-mapped-operand");
    profile.features.insert("avoid-conditional-tma");
  }
  if (indices->permitTma && options.getBoolean("checked_ranges").value_or(*architecture == 90))
    profile.features.insert("checked-ranges");
  if (!options.getBoolean("checked_loop_tma").value_or(true))
    profile.features.insert("disable-checked-loop-tma");
  matrix->flatSplitDequant = false;
  if (*architecture == 120 && options.getInteger("warp_size") == 32 &&
      options.getInteger("max_threads").value_or(0) >= 128 &&
      options.getInteger("registers").value_or(0) >= 65536) {
    using Panel = intentdsl::block::WindowPanel;
    if (auto e = profile.services.provide<Panel>(
            std::make_shared<Panel>(Panel{64, 1, 4096})))
      return e;
  }
  matrix->splitDequantWriteScale = (*architecture == 90 ? 1.5 : 3.5);
  matrix->smMmaOpsPerNs = (*architecture == 90 ? 5200.0 : 1800.0);
  if (*architecture == 90 || *architecture == 120)
    matrix->segmentPartialLaunch =
        llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3}};
  matrix->librarySmMmaOpsPerNs = (*architecture == 90 ? 5500.0 : 2100.0);
  if (*architecture == 90)
    matrix->tiles = {
        {2, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {4, 32, 256, R"({"num_ctas":1,"occupancy":4,"opt_level":3})",
         "q4k_dot"},
        {8, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {16, 32, 32, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {32, 64, 32, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {32, 64, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "contract"},
        {64, 32, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "window_contract"},
        {64, 64, 32, R"({"num_ctas":1,"occupancy":2,"opt_level":3,"num_worker_warps":4})",
         "window_contract"},
        {64, 64, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3,"num_worker_warps":4})",
         "window_contract"},
        {64, 128, 32, R"({"num_ctas":1,"occupancy":1,"opt_level":3,"num_worker_warps":8})",
         "window_contract"},
        {64, 128, 64, R"({"num_ctas":1,"occupancy":1,"opt_level":3})"},
        {128, 128, 64, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "contract"},
        {64, 64, 256, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {64, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {128, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {32, 64, 128, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "scaled_contract"}};
  else
    matrix->tiles = {
        {2, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {4, 32, 256, R"({"num_ctas":1,"occupancy":4,"opt_level":3})",
         "q4k_dot"},
        {8, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {16, 32, 32, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {32, 64, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {64, 32, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "window_contract"},
        {64, 64, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "contract"},
        {64, 128, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "contract"},
        {128, 128, 64, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "contract", 2},
        {64, 64, 256, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {64, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {128, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {32, 64, 128, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "scaled_contract"}};
  if (*architecture == 120) {
    // One window CTA can share the endpoint and both projections over
    // several output fragments. Keep the mapped FP32 value until the
    // author's explicit narrowing, in addition to both narrow operands.
    auto budget = profile.services.get<intentdsl::block::OwnerMachine>();
    for (int64_t n : {64, 128}) {
      for (int64_t k : {64, 32}) {
        int64_t words = 64 * n + (64 + n) * k / 2 + k * n + 2 * k;
        if (!budget || words > budget->residentRegisters)
          continue;
        matrix->tiles.push_back({64, n, k,
            R"({"num_ctas":1,"occupancy":2,"opt_level":3})", "window_contract", 2});
      }
    }
  }
  if (*architecture == 90 && matrix->allowTensorMemory &&
      options.getInteger("warp_size") == 32 &&
      options.getInteger("max_threads").value_or(0) >= 256) {
    // Keep the complete FP32 result and two packed operands in registers.
    // The input pipeline and the narrowed publication reuse shared storage.
    constexpr int64_t rows = 128, columns = 256, reduction = 64;
    constexpr int64_t elements = (rows + columns) * reduction;
    constexpr int64_t live = rows * columns + elements / 2;
    constexpr int64_t shared = std::max(2 * elements * 2, 2 * rows * columns);
    if (live <= std::min<int64_t>(8 * 32 * 255, options.getInteger("registers").value_or(0)) &&
        shared <= options.getInteger("dynamic_shared_per_block").value_or(0)) {
      matrix->denseWaveElements = rows * columns / 2;
      matrix->tiles.push_back({rows, columns, reduction,
          R"({"num_ctas":1,"occupancy":1,"opt_level":3,"num_worker_warps":8})",
          "contract", 2, fullDensePanels});
    }
  }
  if (*architecture == 120 && !indices->permitTma)
    matrix->tiles.push_back({64, 64, 128,
        R"({"num_ctas":1,"occupancy":2,"opt_level":3})", "contract", 2});
  if (options.getBoolean("wide_matrix_workers").value_or(*architecture == 120) &&
      options.getInteger("max_threads").value_or(0) >= 512) {
    // Budget the FP32 result, two packed 16-bit panels, and the
    // projected addresses of one indexed panel. When the narrow group
    // exceeds 255 words per lane, distribute the same tile across eight
    // worker warps in one CTA. A second resident CTA can spill the output.
    // Keep the shape order unchanged. Other owner strategies enumerate
    // the same table and break ties by first legal geometry.
    auto base = std::move(matrix->tiles);
    matrix->tiles.clear();
    int64_t file = options.getInteger("registers").value_or(0);
    for (auto &t : base) {
      int64_t words = t.m * t.n + (t.m + t.n) * t.k / 2 + t.m * t.k;
      if (t.operation == "contract" && !t.accepts &&
          (!t.maxOperandBytes || t.maxOperandBytes == 2) &&
          words > 4 * warpSize * 255 && words <= std::min(file, 8 * warpSize * 255)) {
        auto candidate = t;
        candidate.maxOperandBytes = 2;
        candidate.accepts = indexedPanels;
        candidate.native = R"({"num_ctas":1,"occupancy":1,"opt_level":3,"num_worker_warps":8})";
        matrix->tiles.push_back(std::move(candidate));
      }
      matrix->tiles.push_back(std::move(t));
    }
  }
  for (auto &tile : matrix->tiles) {
    // A mapped right panel may share an SM with one or three peers.
    // Price the accumulator, packed inputs, expanded RHS and two member
    // vectors against the half-file budget. Leave the other half for
    // addresses and staging. Publish the chosen hint to the cost model.
    if (*architecture == 90 && indices->permitTma && warpSize == 32 &&
        options.getInteger("max_threads").value_or(0) >= 512 &&
        tile.operation == "window_contract") {
      int64_t words = tile.m * tile.n + (tile.m + tile.n) * tile.k / 2 +
                      tile.n * tile.k + 2 * tile.k;
      auto *owner = profile.services.get<intentdsl::block::OwnerMachine>();
      if (owner && words <= owner->residentRegisters / 4)
        tile.native = R"({"num_ctas":1,"occupancy":4,"opt_level":3,"num_worker_warps":4})";
      else if (owner && words <= owner->residentRegisters / 2)
        tile.native = R"({"num_ctas":1,"occupancy":2,"opt_level":3,"num_worker_warps":4})";
    }
    auto native = llvm::json::parse(tile.native);
    if (!native)
      return native.takeError();
    tile.pipelineResidentCTAs =
        native->getAsObject()->getInteger("occupancy").value_or(1);
  }
  // IEEE f32 issues scalar FMAs. Keep an operand panel and its accumulator
  // fragment resident together, instead of using a deep Tensor Core tile.
  if (*architecture == 120) {
    matrix->simtTileFmas = 32 * 64 * 16;
    matrix->simtFoldFmas = 16 * 32 * 128;
    matrix->tiles.push_back({32, 64, 16, R"({"num_ctas":1,"occupancy":2,"opt_level":3})", "contract", 0,
                             intentdsl::block::simtF32Contract});
  }
  if (auto err =
          profile.services.provide<intentdsl::block::MatrixTarget>(matrix))
    return std::move(err);
  table->privateBinCapacity=options.getInteger("shared_per_block");
  table->rectangularProjectedRows = true;
  // Bound tileiras expansion of repeated collectives. The limit admits a
  // single streamed 4096-wide row with 16 reductions; expanding that body
  // over two rows exceeded the native compilation budget on both targets.
  table->maxExpandedReductionLanes = 65536;
  table->independentWidths = {8, 16, 32, 64, 128};
  if (auto error = table->bind(options))
    return error;
  // Wide rectangular transfers amortize a large resident tile. For generic
  // strided loads a smaller table also bounds native compile-time expansion.
  const unsigned maxWidth = indices->permitTma ? 4096 : 256;
  if (profile.features.count("contiguous-owner-rows") && indices->permitTma) {
    profile.features.insert("resident-row-prefix");
    if (options.getInteger("dynamic_shared_per_block").value_or(0) >=
        2 * table->mapIssueBytes)
      table->summaryPacketBytes = table->mapIssueBytes;
  }
  if (options.get("resident_row_inputs") && !options.getBoolean("resident_row_inputs"))
    return llvm::createStringError("resident_row_inputs must be a boolean");
  // Dense row residency follows shape, stride and launch capacity. Aligned
  // asynchronous reads are a separate per-transfer decision.
  if (profile.features.count("contiguous-owner-rows") &&
      options.getInteger("max_threads").value_or(0) >= 8 * warpSize) {
    profile.features.insert("resident-row-reduction");
    // One eight-warp CTA can consume the whole register file for a
    // contiguous row. Reserve a second image for the pointwise update.
    // Do not raise the independent issue cap for matrix operands.
    if (*architecture == 120 && warpSize == 32 &&
        options.getInteger("registers").value_or(0) >= 65536) {
      using Budget = intentdsl::block::RowRegisterBudget;
      if (auto err = profile.services.provide<Budget>(
              std::make_shared<Budget>(Budget{*options.getInteger("registers") / 2})))
        return err;
    }
    if (indices->permitTma && options.getBoolean("resident_row_inputs").value_or(*architecture == 90))
      profile.features.insert("resident-row-inputs");
  }
  const unsigned warpU = unsigned(std::max<int64_t>(1, warpSize));
  const unsigned maxMultiRowElems = warpU * 32u;
  for (unsigned width = 1; width <= maxWidth; width *= 2) {
    for (unsigned rows : {1u, 2u, 8u, 16u}) {
      if (rows > 2 && width > 128)
        continue;
      llvm::SmallVector<unsigned, 2> occupancies;
      bool narrowMultiRow =
          rows == 8 && width >= warpU && rows * width <= maxMultiRowElems;
      if (*architecture == 90) {
        occupancies.push_back(2u);
        if ((rows == 1 && ((width >= 32 && width <= 256) || width >= 1024)) ||
            narrowMultiRow)
          occupancies.push_back(4u);
      } else {
        occupancies.push_back(
            rows == 1 && ((width >= 32 && width <= 256) || width >= 1024)
                ? 2u
                : std::min(rows, 2u));
        if ((rows == 1 && ((width >= 32 && width <= 256) || width >= 512)) ||
            narrowMultiRow)
          occupancies.push_back(
              (rows == 1 &&
               ((width >= 32 && width <= 256) || width >= 1024)) ||
                      narrowMultiRow
                  ? 4u
                  : 2u);
      }
      for (auto [idx, occupancy] : llvm::enumerate(occupancies)) {
        std::string rowOptions;
        llvm::raw_string_ostream(rowOptions) << llvm::json::Value(
            llvm::json::Object{
                {"num_ctas", 1}, {"occupancy", occupancy}, {"opt_level", 3}});
        auto baseId = rows <= 2 ? 2 * width + rows : 65536u + 32 * width + rows;
        auto id = idx == 0 ? baseId : 131072u + baseId;
        table->rows.push_back({id, rows, width, rowOptions});
      }
    }
  }
  if (auto e = profile.services.provide<intentdsl::RowCapacity>(table))
    return e;
  return profile;
}
} // namespace intentdsl::cutile_pipeline
