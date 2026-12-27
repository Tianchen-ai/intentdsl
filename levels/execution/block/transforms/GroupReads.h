#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::compiler {
struct TargetProfile;
}
namespace intentdsl::block {
// A lane is a distinct scalar recurrence. Steps remain serial even if
// their input reads are issued together. All counts are per logical row.
struct OrderedStream {
  int64_t extent = 0, steps = 0, laneBytes = 0, transferLanes = 0;
  int64_t carryWords = 0, updateWords = 0, commonWords = 0;
  int64_t readBytes = 0, writeBytes = 0, uniformBytes = 0;
  int64_t registerBudget = 0;
  int64_t maxWidth(int64_t group) const;
  int64_t liveWords(int64_t width, int64_t group) const {
    return width * (2 * carryWords + group * updateWords) + group * commonWords;
  }
};
std::optional<OrderedStream>
orderedStream(mlir::Operation *space, const compiler::TargetProfile &target);
struct OwnerMachine;
struct PanelRead {
  mlir::Value view;
  llvm::SmallVector<mlir::Value> coords;
  int64_t panelAxis, sliceAxis, sliceWidth, offset;
};
std::optional<PanelRead> panelRead(mlir::Operation &, mlir::scf::ForOp,
                                  unsigned width, bool unrolled);
bool readOnlyInLoop(mlir::Value, mlir::scf::ForOp);
void overlapMemberReads(mlir::scf::ForOp, int64_t registerWords);
void prepareOwnerLoops(mlir::Operation &, const OwnerMachine &, unsigned group);
} // namespace intentdsl::block
