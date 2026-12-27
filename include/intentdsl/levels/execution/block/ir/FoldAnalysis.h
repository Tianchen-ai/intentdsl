#pragma once

#include "intentdsl/levels/execution/block/ir/FoldAccess.h"
#include "intentdsl/levels/execution/block/ir/FoldIssue.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace intentdsl::block {
struct FoldCarry {
  mlir::Operation *combiner;
  mlir::Value term;
};

struct FoldLoop {
  mlir::scf::ForOp loop;
  llvm::SmallVector<FoldCarry> carries;
  llvm::SmallPtrSet<mlir::Operation *, 16> live;
};

std::optional<FoldLoop> analyzeFold(mlir::scf::ForOp, bool paired);
FoldGeometry foldGeometry(mlir::Operation &, const CallFacts &);
bool hasParallelFold(mlir::Operation *, const intentdsl::compiler::TargetProfile &,
                     int64_t span, bool paired = false);

struct TileDot {
  mlir::Value rows, tokens;
};
struct TileAccumulate {
  mlir::Value values, weights;
};
std::optional<TileDot> tileDot(kir::OwnerLaneSum, mlir::scf::ForOp);
std::optional<TileAccumulate> tileAccumulate(mlir::Value, mlir::scf::ForOp);
// Cross-reduction operand lifetime after unrolling and commoning reads.
bool retainedOperandsFit(mlir::Operation &, const OwnerMachine &, const CallFacts &);
// Length of a complete two-pass strip whose score contraction can be
// shared by ordinary CSE after unrolling, without rebasing either pass.
std::optional<int64_t> repeatedPanelLength(mlir::Operation &, const OwnerMachine &);
std::optional<unsigned> issueAxis(mlir::Operation *,
                                  const intentdsl::compiler::TargetProfile &,
                                  int64_t rows, int64_t span);

bool hasReassociativeNormalization(mlir::Operation &);
void partitionOwnerFolds(mlir::Operation *, unsigned, int64_t rows, int64_t span);
} // namespace intentdsl::block
