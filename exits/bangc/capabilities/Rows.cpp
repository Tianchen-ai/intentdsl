#include "intentdsl/levels/storage/dsa/ir/ScaledPanels.h"
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include "VectorMath.h"
#include "SignFilter.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/ExplicitStorage.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"

namespace intentdsl::bangc_pipeline {
static bool supportsSharedDecode(mlir::Operation *domain, int64_t depth,
                                 const intentdsl::CallFacts &facts) {
  return domain->walk([&](mlir::Operation *op) {
    if (op->getName().stripDialect() != "quant_contract")
      return mlir::WalkResult::advance();
    auto *shape = facts.shapeOf(op->getOperand(0));
    if (shape && shape->size() == 3 &&
        intentdsl::dsa::sharedDecodeGroups(
            intentdsl::kir::quantFormatSpec(*op),
            (*shape)[1].getAsInteger().value_or(0), depth))
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  }).wasInterrupted();
}

// A private filter can span several banks when one full-width DMA brings
// the dense K by N input into NRAM. Other layouts retain their own packing.
template <int64_t Channels>
static bool supportsFullFilter(mlir::Operation *domain, int64_t depth,
                               const intentdsl::CallFacts &facts) {
  using namespace mlir;
  Operation *product = nullptr;
  auto matched = domain->walk([&](Operation *op) {
    if (op->getName().stripDialect() != "contract")
      return WalkResult::advance();
    if (product || kir::contractOffsets(*op) || kir::contractRoutes(*op))
      return WalkResult::interrupt();
    product = op;
    return WalkResult::advance();
  });
  if (matched.wasInterrupted() || !product)
    return false;
  auto right = dyn_cast<BlockArgument>(product->getOperand(1));
  auto k = product->getAttrOfType<IntegerAttr>("rhs_k");
  if (!right || !k || k.getInt() != 0)
    return false;
  for (Value value : product->getOperands().take_front(2)) {
    auto type = dyn_cast<MemRefType>(value.getType());
    if (!type || type.getRank() != 2 || !type.getElementType().isF16())
      return false;
  }
  const auto *shape = facts.shapeOf(right);
  if (!shape || shape->size() != 2 || (*shape)[0].getAsInteger() != depth ||
      (*shape)[1].getAsInteger() != Channels)
    return false;
  for (unsigned axis : {0u, 1u}) {
    auto stride = facts.axisStride(product, right.getArgNumber(), axis);
    if (!stride) {
      llvm::consumeError(stride.takeError());
      return false;
    }
    if (*stride != (axis == 0 ? Channels : 1))
      return false;
  }
  return true;
}

static bool supportsCooperativeDense(mlir::Operation *domain, int64_t,
                                     const intentdsl::CallFacts &facts) {
  // Cooperative storage reserves one accumulator bank per output quadrant.
  // A pair needs two live sums in the same worker.
  unsigned products = 0;
  return !domain->walk([&](mlir::Operation *op) {
    return op->getName().stripDialect() == "contract" &&
                   (++products > 1 || (intentdsl::kir::contractOffsets(*op) &&
                                       !intentdsl::kir::contractRoutes(*op)))
               ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
  }).wasInterrupted();
}

llvm::Expected<intentdsl::compiler::TargetProfile>
capabilities(const llvm::json::Object &opts) {
  intentdsl::compiler::TargetProfile profile;

  profile.services.calibrationProfile =
      opts.getString("calibration").value_or("mlu370").str();
  if (opts.empty())
    return profile;
  auto isa = opts.getInteger("isa"),
       nram = opts.getInteger("nram_bytes"),
       clusters = opts.getInteger("clusters"), cores = opts.getInteger("cores");
  if (!isa || *isa != 372 || !nram || *nram <= 0 || !clusters ||
      !cores || *clusters <= 0 || *cores <= 0)
    return llvm::createStringError(
        "BANG C requires the MLU370 CNRT ISA, local capacity and core counts");
  // cncc mtp_372 BANG C __bang_atomic_add: FP32 and I32 NRAM vector to GDRAM.
  profile.features.insert("row_atomic_add");
  profile.features.insert("resident-moment-panels");
  // bang_device_functions_math.h enables the binary32 convolution overload on mtp_372.
  profile.features.insert("f32-panel-product");
  if (auto err = shared::bindProductSharing(profile, opts)) return err;
  auto caps = std::make_shared<intentdsl::RowCapacity>();
  auto matrices=std::make_shared<intentdsl::block::MatrixTarget>();
  matrices->structured.sparsePanels=true;
  matrices->sparseFilterChannels=64;
  matrices->tiles = {{8, 64, 64, "{}"},
                     {16, 64, 128, "{}"},
                     {32, 64, 128, "{}"},
                     {64, 64, 128, "{}"},
                     {16, 64, 256, "{}", "contract"},
                     {32, 64, 256, "{}", "contract"},
                     {64, 64, 256, "{}", "contract"},
                     {128, 64, 256, "{}"},
                     {256, 256, 128, "{}", "contract", 2, supportsCooperativeDense},
                     {256, 256, 192, "{}", "contract", 2, supportsCooperativeDense},
                     {512, 512, 256, "{}", "contract", 2, supportsCooperativeDense},
                     {512, 512, 128, "{}", "scaled_contract", 1, supportsSharedDecode},
                     {64, 1, 256, "{}", "q4k_dot"},
                     {64, 64, 64, "{}", "window_contract"},
                     {32, 64, 64, "{}", "window_contract"}};
  auto wram = opts.getInteger("wram_bytes");
  matrices->structured.pairedPanels = wram.value_or(0) > 0;
  matrices->structured.pairedContiguousColumns = true;
  for (int64_t depth : {64, 128, 256})
    for (int64_t rows : {16, 32, 64}) {
      matrices->tiles.push_back({rows, 128, depth, "{}", "contract", 2,
                                 supportsFullFilter<128>});
      matrices->tiles.push_back({rows, 256, depth, "{}", "contract", 2,
                                 supportsFullFilter<256>});
    }
  matrices->structured.pairedTypesSupported = [](mlir::Type in, mlir::Type out) {
    return in.isF16() && (out.isF16() || out.isF32());
  };
  matrices->structured.segmentedSlices = wram.value_or(0) > 0;
  // MatrixSelection checks adjacent expert bounds, route indexing, and
  // contraction layouts. The routed WRAM pipeline is enabled for native
  // half-width products. FP32 stays in the ordered owner program.
  matrices->structured.routedSlices = wram.value_or(0) > 0;
  matrices->structured.routedElementSupported = [](mlir::Type type) {
    return type.isF16() || type.isBF16();
  };
  if (wram.value_or(0) >= 4096) {
    caps->privateBinCapacity = *nram;
    caps->privateBinGranule = 64;
    caps->privateBinBytes =
        64; // WRAM filter bank requires a 64-byte NRAM comparison row per bin.
  }
  auto sram = opts.getInteger("sram_bytes");
  // Only admit implementations that fit physical owners (and cluster SRAM for
  // Union4 cooperative tiles). A row-only offline profile can still
  // compile its original row programs.
  if (opts.getBoolean("cnnl_runtime").value_or(true))
    profile.features.insert("cnnl_runtime");
  matrices->estimate="exits/bangc::matrix-transfer";
  auto storage = std::make_shared<intentdsl::dsa::MatrixStorage>(
      intentdsl::dsa::MatrixStorage{wram.value_or(0),
                                    sram.value_or(0),
                                    *clusters,
                                    *cores,
                                    "exits/bangc::cnnl-matmul-f16",
                                    "exits/bangc::cnnl-matmul-ftz",
                                    "exits/bangc::cnnl-matmul-cost",
                                    {512, 512, 4, 4, 2097152},
                                    {2, 2, 64, 2}, 64, {{256, 256}}});
  if (opts.get("matrix_lookahead") && !opts.getBoolean("matrix_lookahead"))
    return llvm::createStringError("matrix_lookahead requires a boolean");
  storage->panelLookahead = opts.getBoolean("matrix_lookahead").value_or(true);
  if (opts.get("split_matrix_rows") && !opts.getBoolean("split_matrix_rows"))
    return llvm::createStringError("split_matrix_rows requires a boolean");
  if (opts.getBoolean("split_matrix_rows").value_or(false))
    profile.features.insert("split-matrix-rows");
  const auto privateBudget = std::min<int64_t>(*nram / 3 * 2, 512 * 1024);
  // Keep 16 KiB for the mtp_372 device stack when every other allocation
  // is accounted for by the placed instructions. CNAS still checks the
  // actual stack and any spills against the physical memory limit.
  if (auto err = profile.services.provide<intentdsl::dsa::ExplicitStorage>(
          std::make_shared<intentdsl::dsa::ExplicitStorage>(
              intentdsl::dsa::ExplicitStorage{16 * 1024})))
    return err;
  storage->restrictTiles(*matrices, privateBudget);
  matrices->structured.q4kRecordPanels =
      llvm::any_of(matrices->tiles, [](const intentdsl::block::MatrixTile &tile) {
        return tile.operation == "q4k_dot";
      });
  if (auto e = profile.services.provide<intentdsl::dsa::MatrixStorage>(storage))
    return e;
  if(auto e=profile.services.provide<intentdsl::block::MatrixTarget>(matrices))return e;
  if(auto error=caps->bind(opts))return error;
  caps->storeSectorBytes = 128;
  caps->streamingWidths = {128, 512, 4096};
  for (unsigned w = 1; w <= 4096; w *= 2)
    for (unsigned r : {1u, 2u, 16u, 32u, 64u}) {
      if(r>16 && w>128)continue;
      auto tasks = (*clusters) * (*cores);
      auto id=r>16 ? 1048576u+128*w+r : w*32+r;
      caps->rows.push_back({id, r, w, std::to_string(tasks)});
    }
  auto resource =
      std::make_shared<intentdsl::dsa::LocalSupply>(intentdsl::dsa::LocalSupply{
          *nram, privateBudget, 128, (*clusters) * (*cores), sizeof(float),
          true, 16, 12, 8192, "exits/bangc::cnnl-transpose",
          "exits/bangc::cnnl-softmax", "exits/bangc::cnnl-layer-norm",
          "exits/bangc::cnnl-row-cost", "exits/bangc::cnnl-gather-rows",
          approximateOpScratch, true, [](mlir::arith::CmpFPredicate pred) {
            return streamCmpfPredCode(pred, false) != 0;
          }});
  // MLU370 scheduling policy measured on long scalar folds (8e0c5d62):
  // larger persistent launches hit the CNRT watchdog. This is a work budget
  // per IPU, independent of the grid size and the length of the inner fold.
  resource->iterationsPerDispatch = 1 << 20;
  // The second repeat field counts additional planes.
  resource->localTransferPlanes = 1 << 16;
  resource->countedLocalMaps = true;
  resource->numericComparison = [](mlir::arith::CmpFPredicate pred) {
    int code = streamCmpfPredCode(pred, false);
    return code >= 1 && code <= 5;
  };
  // group_div_rn stores one reciprocal per member in ys[8].
  resource->divisionGroupRows = 8;
  if (opts.get("half_quotient") && !opts.getBoolean("half_quotient"))
    return llvm::createStringError("half_quotient requires a boolean");
  if (opts.getBoolean("half_quotient").value_or(true))
    resource->halfQuotientScratchBytesPerLane = 6 * sizeof(float);
  if (opts.get("pointwise_lookahead") && !opts.getBoolean("pointwise_lookahead"))
    return llvm::createStringError("pointwise_lookahead requires a boolean");
  resource->pointwiseLookahead = opts.getBoolean("pointwise_lookahead").value_or(true);
  // MLU370: for a single vector sign filter, 1-4 KiB transfers spend more
  // time on dispatch than a pair of contiguous transfers on half the cores.
  resource->shortMapBytes = [](mlir::Value result, mlir::Value input) -> int64_t {
    return isPositiveOrNan(result, input) ? 4096 : 0;
  };
  resource->ownerLibraryEstimator = "exits/bangc::cnnl-owner-cost";
  caps->stagedInputBudget=std::min(resource->capacity,resource->budget);
  auto owners = std::make_shared<intentdsl::block::OwnerMachine>(
      intentdsl::block::OwnerMachine{1, 0});
  owners->addressableBytes = caps->stagedInputBudget;
  if (auto err = profile.services.provide<intentdsl::block::OwnerMachine>(owners))
    return err;
  if(auto err=intentdsl::bindPerformance(profile,opts,"exits/bangc::dma",opts.getString("calibration").value_or("").str(),*clusters * *cores))return std::move(err);
  if (auto e = profile.services.provide<intentdsl::RowCapacity>(caps))
    return e;
  if (auto e = profile.services.provide<intentdsl::dsa::LocalSupply>(resource))
    return e;
  return profile;
}
} // namespace intentdsl::bangc_pipeline
