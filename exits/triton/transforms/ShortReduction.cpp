#include "intentdsl/Compiler/Pipeline.h"
#include "../capabilities/Target.h"
#include "intentdsl/exits/triton/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::triton_pipeline {
using namespace mlir;
using intentdsl::itsrc::TileRead;
using intentdsl::itsrc::TileReduce;

static std::optional<int64_t> stripSumTrips(scf::ForOp loop, bool floating) {
  if ((!loop->hasAttr("triton_src.runtime_range") &&
       !loop->hasAttr("block.runtime_range")) ||
      loop->hasAttr("triton_src.pipeline_stages") ||
      loop->hasAttr("block.pipeline_stages") || loop.getNumResults() != 1)
    return std::nullopt;
  auto lower = getConstantIntValue(loop.getLowerBound());
  auto upper = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!lower || !upper || !step || *lower < 0 || *upper <= *lower ||
      *step <= 0 || (*upper - *lower) % *step)
    return std::nullopt;
  auto tripCount = (*upper - *lower) / *step;
  if (tripCount <= 1)
    return std::nullopt;

  auto carry = loop.getRegionIterArgs().front();
  auto type = dyn_cast<RankedTensorType>(carry.getType());
  if (!type || type.getRank() != 1 ||
      (floating ? !type.getElementType().isF32() : !type.getElementType().isInteger(32)))
    return std::nullopt;
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  auto *add = yield.getOperand(0).getDefiningOp();
  if (!add || (floating ? !isa<arith::AddFOp>(add) : !isa<arith::AddIOp>(add)))
    return std::nullopt;
  auto terms = add->getOperand(0) == carry ? add->getOperand(1)
               : add->getOperand(1) == carry ? add->getOperand(0)
                                             : Value();
  auto sum = terms ? terms.getDefiningOp<TileReduce>() : TileReduce();
  if (!sum || sum->getBlock() != loop.getBody() || sum.getAlgebra() != "sum")
    return std::nullopt;
  auto fragment = dyn_cast<RankedTensorType>(sum.getFragment().getType());
  if (!fragment || fragment.getRank() != 2 || sum.getAxis() != 1 ||
      fragment.getDimSize(1) != *step)
    return std::nullopt;
  return tripCount;
}

std::optional<int64_t> shortIntegerReductionTrips(scf::ForOp loop) {
  return stripSumTrips(loop, false);
}

namespace {
struct UnrollShortReduction : OpRewritePattern<scf::ForOp> {
  UnrollShortReduction(MLIRContext *ctx, unsigned expandedOps)
      : OpRewritePattern(ctx), expandedOps(expandedOps) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto tripCount = shortIntegerReductionTrips(loop);
    // A shared row sum can feed several separate broadcasts. Triton's
    // loop-local reduction rewrite assumes a single user of the carry
    // result. Specialize small strips in the same kernel, preserving
    // both the iteration sequence and each addition's rounding.
    if (!tripCount && loop.getNumResults() == 1 &&
        !loop.getResult(0).use_empty() && !loop.getResult(0).hasOneUse() &&
        !loop->hasAttr("kir.sequential_state") && !loop->hasAttr("triton_src.disable_licm"))
      tripCount = stripSumTrips(loop, true);
    if (!tripCount)
      return failure();

    // Each iteration reduces one regular strip. Unrolling lets Triton
    // specialize its packed address arithmetic for the strip ordinal.
    // Keep the amount of replicated IR bounded and leave pipelined loops alone.
    DenseSet<Value> varies{loop.getInductionVar()};
    bool specializesRead = false;
    unsigned bodyOps = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (++bodyOps > expandedOps / uint64_t(*tripCount))
        return rw.notifyMatchFailure(loop, "expanded reduction exceeds the Triton frontend budget");
      if (op.getNumRegions() ||
          (!isa<TileRead>(op) && !isMemoryEffectFree(&op)))
        return failure();
      if (llvm::any_of(op.getOperands(), [&](Value v) { return varies.contains(v); })) {
        if (isa<TileRead>(op))
          specializesRead = true;
        else
          varies.insert(op.result_begin(), op.result_end());
      }
    }
    if (!specializesRead)
      return rw.notifyMatchFailure(loop, "unrolling would not specialize strip reads");

    rw.modifyOpInPlace(loop, [&] {
      loop->removeAttr("block.runtime_range");
      loop->removeAttr("triton_src.runtime_range");
    });
    return success();
  }
  unsigned expandedOps;
};
} // namespace

void registerShortReduction(intentdsl::compiler::Pipeline &unit) {
  using namespace intentdsl::compiler;
  intentdsl::compiler::PatternContribution unrollShortIntegerReductionPattern;
  unrollShortIntegerReductionPattern.name = "unroll-short-integer-reduction";
  unrollShortIntegerReductionPattern.at = "triton@callable";
  unrollShortIntegerReductionPattern.kind = PatternKind::Rewrite;
  unrollShortIntegerReductionPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
        if (auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>())
          patterns.add<UnrollShortReduction>(
              patterns.getContext(), target->expandedReductionOps);
      };
  unit.patterns.push_back(
      std::move(unrollShortIntegerReductionPattern));
}
} // namespace intentdsl::triton_pipeline
