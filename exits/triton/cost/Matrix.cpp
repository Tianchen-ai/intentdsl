#include "intentdsl/levels/execution/block/ir/CollectiveIssue.h"
#include "intentdsl/levels/execution/block/ir/MatrixIssue.h"
namespace intentdsl::triton_pipeline {
void matrixIssues(intentdsl::compiler::Pipeline &u) {
  u.costModels.push_back(
      intentdsl::block::collectiveSteps());
  u.costModels.push_back(
      {"matrix-issues", "levels/execution/block::contraction", "2",
        [](mlir::Operation *o, const intentdsl::compiler::StructuralCandidate &c,
           intentdsl::compiler::CostContext &ctx) {
          auto estimate = intentdsl::block::matrixIssues(o, c, ctx, 16, 8, 16, 2);
          auto *machine = ctx.target.services.get<intentdsl::block::MatrixTarget>();
          if (!machine || machine->smMmaOpsPerNs <= 0 ||
              !ctx.target.features.count("warp-group-mma") ||
              !estimate.terms.count("native_matrix_fragments"))
            return estimate;
          auto tile = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          if (tile.size() != 3) return estimate;
          auto &body = o->getRegion(0).front();
          for (auto &op : body) {
            if (op.getName().stripDialect() != "contract") continue;
            auto elem = mlir::getElementTypeOrSelf(op.getOperand(0));
            if (!(elem.isF16() || elem.isBF16()) ||
                intentdsl::kir::requiresSourceDot(&op, elem))
              continue;
            // The shared model charges peak-rate arithmetic. On SM90 a
            // narrow M tile misses the 64-row warp-group issue, while a
            // short row of half values underfills a 128-byte transaction.
            // This is an issue-time floor, never an eligibility restriction.
            double m = tile[0], n = tile[1], k = tile[2];
            double issued = std::max(64., m) * std::max(128. / 2., n);
            double idleNs = 2. * (issued - m * n) * k / machine->smMmaOpsPerNs;
            estimate.terms["issue_fill"] = {m * n / issued, "ratio"};
            estimate.terms["unoccupied_issue_ns"] = {idleNs, "ns"};
            estimate.timeNs = estimate.timeNs.value_or(0.) + idleNs;
            break;
          }
          return estimate;
        }});
}
} // namespace intentdsl::triton_pipeline
