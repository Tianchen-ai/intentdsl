#include "intentdsl/levels/execution/block/ir/SegmentTiles.h"

namespace intentdsl::block {
using namespace mlir;
using shared::SegmentReduction;

std::optional<SegmentReduction> analyzeSegmentDomain(func::FuncOp fn, const CallFacts &facts) {
  if (auto direct = SegmentReduction::analyze(fn, facts, /*payloadLimit=*/512,
                                              /*recognizeFullMask=*/true,
                                              /*allowUniformInputs=*/true))
    return direct;
  if (auto interval = SegmentReduction::analyzeIndexed(
          fn, facts, /*payloadLimit=*/512, /*allowOffsets=*/false,
          /*contiguousIntervals=*/true))
    return interval;
  if (auto selected = SegmentReduction::analyzeIndexed(
          fn, facts, /*payloadLimit=*/256, /*allowOffsets=*/false,
          /*contiguousIntervals=*/false, SegmentReduction::Selection::FlatTable))
    return selected;
  auto indexed = SegmentReduction::analyzeIndexed(fn, facts);
  if (!indexed || indexed->products != 2)
    return {};
  for (const auto &input : indexed->inputs)
    if (input.payload && input.payload != indexed->featureWidth &&
        input.payload != indexed->valueWidth)
      return {};
  return indexed;
}
} // namespace intentdsl::block
