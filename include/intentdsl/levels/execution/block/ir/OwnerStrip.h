#pragma once
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/structured/shared/ir/OwnerStrip.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "intentdsl/levels/execution/block/ir/OwnerChoice.h"

namespace intentdsl::compiler { struct TargetProfile; }
namespace intentdsl { struct CallFacts; }
namespace intentdsl::block {
inline iblock::MemberStripAttr memberStrip(mlir::scf::ForOp loop) {
  return loop->getAttrOfType<iblock::MemberStripAttr>("block.member_strip");
}
inline void setMemberStrip(mlir::scf::ForOp loop, int64_t width) {
  loop->setAttr("block.member_strip",
                iblock::MemberStripAttr::get(loop.getContext(), width));
}
struct OwnerMachine;
void planSelectionStrips(mlir::Operation &, const OwnerMachine &);
int64_t selectionStripWidth(mlir::scf::ForOp, int64_t owners);
struct ExtremeCarry {
  unsigned value, index;
  bool maximum;
  // A strict comparison retains the seed on ties and unordered inputs.
  // Unlike arg-reduction, a NaN arriving later never wins.
  bool strictImprovement = false;
};
std::optional<int64_t> nestedFoldBound(mlir::Value limit);
mlir::Value movingSuffixOrigin(mlir::Value limit);
std::optional<ExtremeCarry> stableExtreme(mlir::scf::ForOp);
std::optional<ExtremeCarry> memberExtreme(mlir::scf::ForOp);
bool neutralExtremeAtZero(mlir::scf::ForOp, ExtremeCarry);
enum class IndexedPrefix { OneHot, Pairwise, Memory, Sorted, SortedMemory };
mlir::Value momentSample(mlir::Block &);
llvm::SmallVector<mlir::Operation *> momentTerms(mlir::scf::ForOp);
struct MemberStrip {
  int64_t width;
  bool reduction;
  std::optional<ExtremeCarry> extreme = std::nullopt;
  IndexedPrefix indexedPrefix = IndexedPrefix::OneHot;
};
std::optional<MemberStrip>
classifyMemberStrip(mlir::func::FuncOp, mlir::Operation &space, int64_t rows,
                    mlir::scf::ForOp, const intentdsl::compiler::TargetProfile &,
                    const CallFacts *facts = nullptr);
int64_t memberStripWidth(mlir::scf::ForOp, mlir::Operation &space,
                         int64_t extent, int64_t ownerTile,
                         const intentdsl::compiler::TargetProfile &);
bool coversPrefixWithOneStrip(mlir::scf::ForOp, mlir::Operation &space,
                             const intentdsl::compiler::TargetProfile &);
bool preferMemberCountStrip(mlir::scf::ForOp, const OwnerMachine &);
struct TiledMapInfo {
  int64_t extent;
  double bytesPerPoint;
  double minElemBytes;
  // A nonzero final owner extent denotes a packed set of aligned slices.
  // Omitted trailing coordinates can be broadcast within that axis.
  int64_t packedRows = 0;
  double broadcastBytes = 0;
  unsigned accesses = 0;
  // Scalar coefficients are fetched per row and strip, not per column.
  double rowBytes = 0;
  // Each owner must read its indexed row even when keys might repeat.
  bool indexedRows = false;
  // For an unshifted streaming map, expose exactly the packet already
  // proved legal for a serial row. Parallelism is the only change.
  int64_t parallelStrip = 0;
};
std::optional<TiledMapInfo>
tiledMapInfo(mlir::Operation &space, const intentdsl::compiler::TargetProfile &p);
bool validTiledMapChoice(mlir::Operation &space,
                         const intentdsl::compiler::TargetProfile &p, int64_t rows,
                         int64_t stripWidth);
// Absent for domains without a projected row fold or bounded moments.
std::optional<int64_t> projectedRowFoldExtent(mlir::Operation &space);
// An exit can budget a single expanded row independently of the normal
// multi-CTA panel allowance when it also supplies the required launch.
struct RowRegisterBudget {
  int64_t words;
};
struct ResidentRow {
  int64_t width, readBytes, writeBytes;
  uint64_t folds;
  int64_t epilogueReadBytes = 0;
  int64_t panelWords = 0;
  bool onlinePair = false;
  unsigned publications = 0;
};
std::optional<ResidentRow>
residentRow(mlir::Operation &space, const intentdsl::compiler::TargetProfile &);
void projectDisjointRows(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
// Zero means the target
// has no legal member width for the requested owner group. Pass zero owners
// to query the widest strip across the target's groups.
std::optional<int64_t>
projectedRowStripWidth(mlir::Operation &space, int64_t ownerTile,
                       const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult fuseOnlineOwnerStrips(mlir::Operation &);
void planCheckedOnlinePair(mlir::scf::ForOp, mlir::Operation &space);
using shared::OwnerGuardRange;
using shared::clampOwnerRange;
OwnerGuardRange guardedOwnerRange(mlir::scf::ForOp);
void clampGuardedOwnerRanges(mlir::Operation &);
void clampDataGuardedOwnerRanges(mlir::Operation &, int64_t width);
mlir::LogicalResult
prepareOnlineOwnerStrips(mlir::Operation &, int64_t width,
                         llvm::function_ref<bool(mlir::scf::ForOp)>);
void planOwnerStrips(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyOwnerStrips(mlir::func::FuncOp,
                                      const intentdsl::compiler::TargetProfile &);
using shared::hoistOwnerScalars;
using shared::OwnerStrip;
using shared::stripMineOwner;
} // namespace intentdsl::block
