#pragma once
#include "intentdsl/levels/structured/shared/ir/SegmentReduction.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::block {
std::optional<shared::SegmentReduction> analyzeSegmentDomain(mlir::func::FuncOp,
                                                             const CallFacts &);
bool denseSegmentView(mlir::func::FuncOp, mlir::Value, const CallFacts &);
struct SegmentTile {
  int64_t rows;
  int64_t members;
  bool operator==(const SegmentTile &) const = default;
  std::string str() const;
};

// Each partial contains the unnormalized author record, not a rounded output.
struct SegmentIntervals {
  int64_t count = 1, mergeRows = 0, words = 0, groups = 0;
};
SegmentIntervals planSegmentIntervals(const shared::SegmentReduction &, SegmentTile,
                                     const compiler::TargetProfile &);

// A local contraction can distribute rows across groups but replicate
// each right-hand panel within every group. Register pressure then
// depends on its physical layout as well as the logical tensor shapes.
struct ReplicatedOperand {
  int64_t groupSize, laneLimit, wideRows, wideGroups, narrowGroups;
  bool chooseTransfers;
  struct Words {
    int64_t distributed, replicated;
    int64_t peak() const { return distributed + replicated; }
  };
  Words words(int64_t m, int64_t k, int64_t depth, int64_t n) const {
    int64_t lanes = groupSize * (m >= wideRows ? wideGroups : narrowGroups);
    // Retained query, FP32 scores during narrowing, packed weights
    // and the carried result. Inputs are packed two elements per word.
    int64_t shared = m * (depth / 2 + k + k / 2 + n);
    return {int64_t(llvm::divideCeil(shared, lanes)), k * n / (2 * groupSize)};
  }
};

// Word counts for one two-product loop body, before native software
// pipelining. Operand storage is charged separately from live registers.
struct SegmentFootprint {
  int64_t score, normalize, accumulate, panelBytes;
  int64_t conversionBytes = 0;
  int64_t peak() const { return std::max({score, normalize, accumulate}); }
  int64_t staging() const { return std::max(panelBytes, conversionBytes); }
};
std::optional<SegmentFootprint> segmentFootprint(
    const shared::SegmentReduction &, SegmentTile, const compiler::TargetProfile &);

llvm::SmallVector<SegmentTile> legalSegmentTiles(
    const shared::SegmentReduction &, const compiler::TargetProfile &);
llvm::Error materializeSegments(const shared::SegmentReduction &, SegmentTile,
                                const compiler::TargetProfile &);
llvm::Expected<compiler::CostEstimate> estimateSegments(
    mlir::Operation *, const compiler::StructuralCandidate &, compiler::CostContext &);
void registerSegments(compiler::Pipeline &);
} // namespace intentdsl::block
