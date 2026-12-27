#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/ResidentMatrix.h"
#include "intentdsl/levels/storage/dsa/ir/ExplicitStorage.h"
namespace intentdsl::dsa_pipeline {
using namespace intentdsl::compiler;
void matrixSupplyCost(Pipeline &u) {
  u.costModels.push_back(
      {"panel-transfers", u.qualify("panel-supply"), "3",
        [](mlir::Operation *op, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          if (mlir::isa<mlir::StringAttr>(c.value)) {
            auto ms = ctx.target.services.get<intentdsl::dsa::MatrixStorage>();
            if (!ms || ms->libraryEstimator.empty())
              return llvm::createStringError(
                  "missing target library matrix estimator");
            return ctx.local(ms->libraryEstimator);
          }
          intentdsl::block::MatrixAccess a(
              op->getParentOfType<mlir::func::FuncOp>());
          auto t = a.tile, d = a.shape;
          double jobs = std::ceil(double(d[0]) / t[0]) *
                        std::ceil(double(d[1]) / t[1]) * d[3];
          auto ms = ctx.target.services.get<intentdsl::dsa::MatrixStorage>();
          auto plan = ms ? intentdsl::dsa::PanelPlan::read(c.value, a, *ms)
                         : std::nullopt;
          if (!plan)
            return llvm::createStringError("invalid matrix placement for estimation");
          bool resident = plan->placement == "resident-filter";
          bool residentLhs = plan->placement == "resident-lhs";
          bool sharedRhs = plan->placement == "shared-rhs";
          bool isCluster = plan->placement == "shared-tile" || resident || sharedRhs || residentLhs;
          auto stripe = intentdsl::dsa::ResidentLhsPlan::get(
              a, *ms, intentdsl::dsa::ExplicitStorage::budget(ctx.target));
          if (residentLhs) {
            if (!stripe)
              return llvm::createStringError("invalid resident activation panel");
            jobs = stripe->groups;
          }
          if (resident)
            jobs = double(d[1]) / t[1];
          if (sharedRhs)
            jobs /= ms->coresPerCluster;
          double rawWorkers = plan->participants,
                 workers = isCluster ? std::max(1.0, rawWorkers / ms->coresPerCluster)
                                     : rawWorkers,
                 waves = std::ceil(jobs / workers),
                 active = std::min(workers, std::max(1.0, jobs));
          double inElemBytes =
              llvm::divideCeil(
                  mlir::cast<mlir::MemRefType>(a.dot.getOperand(0).getType())
                      .getElementTypeBitWidth(),
                  8u);
          double panels = std::ceil(double(d[2]) / t[2]),
                 bytes = inElemBytes * t[2] * (t[0] + t[1]),
                 transactions = 2 * panels;
          CostEstimate e;
          if (residentLhs) {
            // A single whole-depth left panel and one complete right stripe
            // per depth step. The output element count per core is unchanged.
            bytes = inElemBytes * d[2] * (stripe->rows + stripe->width);
            transactions = 1 + panels;
            panels = 1;
            e.terms["private_bytes_per_core"] = {double(stripe->privateBytes()), "B"};
            e.terms["shared_bytes_per_cluster"] = {double(stripe->sharedBytes()), "B"};
            e.terms["activation_rows"] = {double(stripe->rows), "count"};
            e.terms["rhs_stripe_columns"] = {double(stripe->width), "count"};
          }
          if (sharedRhs) {
            auto r = intentdsl::dsa::SharedRhsPlan::get(
                a, *ms, intentdsl::dsa::ExplicitStorage::budget(ctx.target));
            if (!r)
              return llvm::createStringError("invalid shared right panel");
            panels = 1;
            bytes = inElemBytes * d[2] * (ms->coresPerCluster * t[0] + t[1]);
            transactions = std::ceil(double(d[2]) / r->slab) +
                           std::ceil(double(d[2]) / r->depth) * ms->coresPerCluster;
            e.terms["private_bytes_per_core"] = {double(r->privateBytes()), "B"};
            e.terms["shared_bytes_per_cluster"] = {4.0 * t[1] * r->slab, "B"};
            e.terms["slab_depth"] = {double(r->slab), "count"};
          }
          if (resident) {
            auto r = intentdsl::dsa::ResidentFilterPlan::get(
                a, *ms, intentdsl::dsa::ExplicitStorage::budget(ctx.target));
            if (!r)
              return llvm::createStringError("invalid resident matrix placement");
            panels = 1;
            bytes = inElemBytes * d[2] * (d[0] + t[1]);
            double slices = d[2] / r->sliceDepth;
            double rhsReads = slices * (r->sharedColumns ? 1 : ms->coresPerCluster);
            transactions = std::ceil(double(d[0]) / r->rows) + rhsReads;
            e.terms["shared_bytes_per_cluster"] = {double(r->sharedBytes()), "B"};
            e.terms["filter_read_columns"] = {
                double(r->sharedColumns ? r->sharedColumns : r->columns), "count"};
            e.terms["filter_global_reads"] = {rhsReads, "count"};
            e.terms["filter_bytes_per_core"] = {inElemBytes * r->columns * r->depth, "B"};
            e.terms["activation_rows"] = {double(r->rows), "count"};
          }
          if (plan->placement == "shared-lhs") {
            // Only complete M tiles stage one LHS for the cluster. Tail rows
            // use the independent GDRAM path on each consuming core.
            double fullFraction = (d[0] / t[0]) / std::ceil(double(d[0]) / t[0]);
            double shared = inElemBytes * t[2] * t[0] * fullFraction;
            bytes -= shared * (1.0 - 1.0 / ms->coresPerCluster);
            e.terms["shared_lhs_bytes_per_panel"] = {shared, "B"};
          }
          e.scope = "full_call";
          e.bottleneck = "panel supply";
          e.terms["waves"] = {waves, "count"};
          e.terms["bytes_per_panel"] = {bytes, "B"};
          e.terms["transactions"] = {transactions, "count"};
          auto bw = intentdsl::quantity(ctx, "read_1", "B/ns"),
               dmaIn = intentdsl::quantity(ctx, "dma_in_bw", "B/ns"),
               sync = intentdsl::quantity(ctx, "sync", "ns"),
               launch = intentdsl::quantity(ctx, "launch", "ns");
          if (bw) {
            if (isCluster) {
              double perClusterBw = *bw / active;
              double dmaNs = bytes * panels / perClusterBw;
              // Compare the same dense operands in the rectangular and
              // row-stripe placements. A pitched transfer issues one segment
              // per row across the cluster's copy lanes. Payload and issue
              // overlap, but every submitted DMA has a completion cost.
              if (stripe && (residentLhs || plan->placement == "shared-tile")) {
                auto issue = intentdsl::quantity(ctx, "dma_in_latency", "ns");
                auto wait = intentdsl::quantity(ctx, "dma_in_sync_latency", "ns");
                double left = !residentLhs && d[2] != t[2] ? t[0] : 1;
                double right = !residentLhs && d[1] != t[1] ? t[2] : 1;
                e.terms["global_dma_segments"] = {
                    residentLhs ? transactions : (left + right) * panels, "count"};
                if (issue && wait) {
                  if (!residentLhs) {
                    auto copy = [&](double elements, double segments) {
                      return std::max(elements * inElemBytes / perClusterBw,
                                      segments * *issue / ms->coresPerCluster);
                    };
                    dmaNs = panels * (copy(t[0] * t[2], left) + copy(t[1] * t[2], right));
                  }
                  dmaNs += transactions * *wait;
                  e.terms["global_dma_ns"] = {dmaNs, "ns"};
                }
              }
              double coreComputeNs =
                  2.0 * (resident ? d[0] : t[0]) * t[1] /
                  (sharedRhs ? 1 : ms->coresPerCluster) *
                  (resident || sharedRhs || residentLhs ? d[2] : t[2] * panels) / 2048.0;
              double waveNs = std::max(dmaNs, coreComputeNs) +
                              0.2 * std::min(dmaNs, coreComputeNs) +
                              (sync ? transactions * *sync : 0);
              e.timeNs = launch.value_or(0.0) + waves * waveNs;
            } else {
              double perWorkerBw = std::min(dmaIn.value_or(*bw), *bw / active);
              double computeNs = (2.0 * t[0] * t[1] * t[2] * panels) / 512.0;
              e.timeNs =
                  launch.value_or(0.0) +
                  waves * (bytes * panels / perWorkerBw + computeNs +
                           (sync ? transactions * *sync : 0));
            }
            if (e.timeNs)
              e.rows["0"] = {e.terms, e.timeNs};
          }
          return e;
        }});
}
} // namespace intentdsl::dsa_pipeline
