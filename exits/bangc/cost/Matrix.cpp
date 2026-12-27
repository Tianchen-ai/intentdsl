#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/MatrixAccess.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
namespace intentdsl::bangc_pipeline {
void panelCost(intentdsl::compiler::Pipeline &u) {
  u.costModels.push_back(
      {"matrix-transfer", "levels/execution/block::contraction", "3",
        [](mlir::Operation *op, const intentdsl::compiler::StructuralCandidate &c,
           intentdsl::compiler::CostContext &ctx)
            -> llvm::Expected<intentdsl::compiler::CostEstimate> {
          auto t = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          intentdsl::compiler::CostEstimate estimate;
          estimate.scope = "one panel";
          estimate.bottleneck = "matrix supply";
          auto *storage =
              ctx.target.services.get<intentdsl::dsa::MatrixStorage>();
          // The storage provider restricts the candidate set to legal
          // cluster geometries. Every such tile owns a grid of core panels,
          // including the smaller cooperative tiles used for resident input.
          bool isCluster = storage && storage->isCooperative(t[0], t[1]);
          double coreM = isCluster ? t[0] / storage->coreGrid.rows : t[0];
          double coreN = isCluster ? t[1] / storage->coreGrid.columns : t[1];
          double clusterWaveFactor = 1.0;
          auto *facts = ctx.target.services.get<intentdsl::CallFacts>();
          bool privateContract = false;
          if (isCluster && facts) {
            auto sh = intentdsl::block::matrixShape(op, *facts);
            if (!sh)
              return sh.takeError();
            double jobs = sh->batches *
                          std::ceil(double(sh->m) / double(t[0])) *
                          std::ceil(double(sh->n) / double(t[1]));
            double cWaves = std::ceil(jobs / storage->clusters);
            double pWaves = std::max(
                1.0, std::ceil(jobs / std::max<int64_t>(1, facts->participants)));
            clusterWaveFactor = cWaves / pWaves;
            estimate.terms["cluster_waves"] = {cWaves, "count"};
          }
          for (auto &math : op->getRegion(0).front()) {
            auto kind = math.getName().stripDialect();
            if (kind == "quant_contract") {
              const auto *qSpec = intentdsl::kir::quantFormatSpec(math);
              if (!qSpec ||
                  qSpec->roleLayout !=
                      intentdsl::kir::QuantRoleLayout::BlockScaledPair)
                continue;
              auto latency = intentdsl::quantity(ctx, "dma_in_latency", "ns");
              auto bandwidth = intentdsl::quantity(ctx, "dma_in_bw", "B/ns");
              double decElems = double(t[0] + t[1]) * t[2] /
                                (isCluster ? storage->coresPerCluster : 1);
              double coreFlops = 2.0 * coreM * coreN * t[2];
              estimate.terms["local_filter_pack_bytes"] = {decElems * 2.0, "B"};
              estimate.terms["pitched_input_transfers"] = {4.0, "count"};
              if (latency && bandwidth) {
                double decNs = decElems * 0.45 + coreFlops / 2560.0 +
                               4.0 * *latency;
                estimate.timeNs = isCluster ? (clusterWaveFactor * decNs)
                                            : decNs;
              }
              continue;
            }
            if (kind != "contract" && kind != "window_contract")
              continue;
            auto bytes =
                llvm::divideCeil(
                    mlir::cast<mlir::MemRefType>(math.getOperand(0).getType())
                        .getElementTypeBitWidth(),
                    8u);
            if (isCluster) {
              double sramStage = (t[0] + t[1]) * t[2] * bytes;
              double coreFlops = 2.0 * coreM * coreN * t[2];
              estimate.terms["local_filter_pack_bytes"] = {
                  coreN * t[2] * bytes, "B"};
              estimate.terms["pitched_input_transfers"] = {2.0, "count"};
              auto dramBw = intentdsl::quantity(ctx, "read_1", "B/ns");
              auto latency = intentdsl::quantity(ctx, "dma_in_latency", "ns");
              if (dramBw && latency) {
                double mpuNs = sramStage / (*dramBw / storage->clusters);
                double ipuNs = coreFlops / 2400.0;
                double panelNs = 2.0 * *latency + std::max(mpuNs, ipuNs);
                estimate.timeNs = clusterWaveFactor * panelNs;
              }
              continue;
            }
            double packing = t[1] * t[2] * bytes;
            if (kind == "window_contract")
              packing += t[1] * t[2] * sizeof(float) + 2 * t[2] * sizeof(float);
            estimate.terms["local_filter_pack_bytes"] = {packing, "B"};
            double transfers = kind == "window_contract" ? 4 : 2;
            estimate.terms["pitched_input_transfers"] = {transfers, "count"};
            auto latency = intentdsl::quantity(ctx, "dma_in_latency", "ns");
            auto bandwidth = intentdsl::quantity(ctx, "dma_in_bw", "B/ns");
            if (latency && bandwidth) {
              estimate.timeNs =
                  transfers * *latency +
                  (packing + t[0] * t[2] * bytes) / *bandwidth;
              privateContract = kind == "contract";
              // The copy engine can overlap segment issue with data transfer.
              // A contiguous slab needs one issue, a pitched K by N slice
              // needs one per row. Use the larger lower bound, not their sum.
              auto rhs = mlir::dyn_cast<mlir::BlockArgument>(math.getOperand(1));
              auto k = math.getAttrOfType<mlir::IntegerAttr>("rhs_k");
              auto *shape = facts && rhs ? facts->shapeOf(rhs) : nullptr;
              if (kind == "contract" && k && k.getInt() == 0 && shape &&
                  shape->size() == 2 && (*shape)[0].getAsInteger() == t[2] &&
                  (*shape)[1].getAsInteger().value_or(0) >= t[1] &&
                  mlir::cast<mlir::MemRefType>(rhs.getType()).getElementType().isF16()) {
                auto pitch = facts->axisStride(&math, rhs.getArgNumber(), 0);
                auto inner = facts->axisStride(&math, rhs.getArgNumber(), 1);
                if (!pitch || !inner) {
                  llvm::consumeError(pitch.takeError());
                  llvm::consumeError(inner.takeError());
                } else if (*inner == 1 && *pitch >= t[1]) {
                  double segments = *pitch == t[1] ? 1 : t[2];
                  double issue = (segments - 1) * *latency;
                  estimate.terms["rhs_dma_segments"] = {segments, "count"};
                  estimate.terms["rhs_segment_issue_ns"] = {issue, "ns"};
                  *estimate.timeNs += std::max(0., issue - packing / *bandwidth);
                }
              }
            }
          }
          // One private core writes its result once per wave. The enclosing
          // model multiplies by waves * K panels, so amortize the largest
          // live rectangle across K only, including in a partial wave.
          if (privateContract && facts && estimate.timeNs) {
            auto sh = intentdsl::block::matrixShape(op, *facts);
            if (!sh)
              return sh.takeError();
            auto dst =
                mlir::dyn_cast<mlir::MemRefType>(op->getOperand(0).getType());
            auto write = intentdsl::quantity(ctx, "dma_out_bw", "B/ns");
            if (dst && !sh->routed && !sh->grouped && write && *write > 0 &&
                sh->k > 0) {
              auto elem = llvm::divideCeil(dst.getElementTypeBitWidth(), 8u);
              double output = double(std::min<int64_t>(sh->m, t[0])) *
                              std::min<int64_t>(sh->n, t[1]) * elem;
              double trips = std::ceil(double(sh->k) / t[2]);
              double perPanel = output / (*write * trips);
              estimate.terms["output_dma_per_wave"] = {output, "B"};
              estimate.terms["output_dma_per_panel"] = {perPanel, "ns"};
              *estimate.timeNs += perPanel;
            }
          }
          return estimate;
        }});
  u.costModels.push_back(
      {"cnnl-matmul-cost", "levels/storage/dsa::panel-supply", "2",
        [](mlir::Operation *op, const intentdsl::compiler::StructuralCandidate &,
           intentdsl::compiler::CostContext &ctx) {
          intentdsl::block::MatrixAccess a(
              op->getParentOfType<mlir::func::FuncOp>());
          auto d = a.shape;
          double M = d[0], N = d[1], K = d[2], B = d[3];
          double elemBytes =
              llvm::divideCeil(
                  mlir::cast<mlir::MemRefType>(a.dot.getOperand(0).getType())
                      .getElementTypeBitWidth(),
                  8u);
          double totalBytes = B * (M * K + K * N + M * N) * elemBytes;
          double flops = 2.0 * B * M * N * K;
          intentdsl::compiler::CostEstimate e;
          e.scope = "full_call";
          e.bottleneck = "external library";
          e.terms["bytes"] = {totalBytes, "B"};
          e.terms["flops"] = {flops, "count"};
          auto elem = mlir::cast<mlir::MemRefType>(a.dot.getOperand(0).getType())
                          .getElementType();
          double launches = elem.isBF16() && B <= INT32_MAX ? 1 : B;
          e.terms["queue_submissions"] = {launches, "count"};
          auto bw = intentdsl::quantity(ctx, "read_1", "B/ns"),
               launch = intentdsl::quantity(ctx, "launch", "ns");
          if (bw && launch) {
            double peakOpsPerNs = elemBytes <= 2.0 ? 48000.0 : 12000.0;
            e.timeNs = 1.8 * launches * (*launch) + totalBytes / (*bw) +
                       flops / peakOpsPerNs;
            e.rows["0"] = {e.terms, e.timeNs};
          }
          return e;
        }});
}
} // namespace intentdsl::bangc_pipeline
