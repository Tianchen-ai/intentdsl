#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#pragma once
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/structured/shared/analysis/SelectionOrder.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"

namespace intentdsl::block {
using shared::analyzeSelectionOrder;
using shared::SelectionOrder;

bool isOwnerStrip(Operation &);
void planOwnerSweeps(func::FuncOp, Operation &, const compiler::TargetProfile &);
struct StripProjection;
struct ValueBounds;
struct PackedOwnerSelection {
  SmallVector<Value> values;
  Value unordered;
};
// An owner is one parallel execution of the author's ordered region. Outside
// panel folds scalars become [owner] and member vectors become [owner,member].
struct OwnerTiles : Tiles {
  Operation &space;
  int64_t rows, logical;
  bool exactOwners = false;
  DenseMap<Operation *, Value> translatedColumns;
  Value active, singleOwnerScalar;
  Value windowColumns, windowColumnMap;
  Value windowRows, windowRowMap;
  BlockArgument pairOwner;
  OwnerAccess access;
  unsigned groupedPanelReads = 0;
  int64_t overlapRegisterWords = 0;
  int64_t snapshotWords = 0;
  SmallVector<scf::ForOp> memberStrips;
  PackedOwnerSelection
  packSelection(scf::ForOp, const SelectionOrder &,
                llvm::function_ref<Value(Value)> capture, Value mask,
                int64_t width);
  FailureOr<SmallVector<Value>> projectMemberPoints(
      StripProjection &, scf::ForOp, std::optional<ExtremeCarry>);
  FailureOr<SmallVector<Value>> projectPanelPoints(StripProjection &, scf::ForOp,
                                                    OwnerGuardRange,
                                                    const FoldLoop &,
                                                    const IRMapping &);
  void forwardTileReads();
  void reuseMemberReads(const OwnerMachine &machine);
  bool reuseShiftedReads(const OwnerMachine &machine);
  OwnerTiles(func::FuncOp fn, Operation &scope, StringRef unit,
             OwnerAccess access);
  OwnerTiles(func::FuncOp stage, Operation &scope, StringRef unit,
             OwnerAccess access, BlockArgument partials)
      : Tiles(stage, "column_partials", unit,
              scope.getName().getDialectNamespace(), partials),
        space(scope), rows(1), logical(1), access(access) {}
  Type lifted(Value source);
  Value widen(Value v);
  Value castElement(Value v, Type element);
  Value broadcast(Value v, Type result, int axis = 0);
  Value constant(arith::ConstantOp c);
  Value select(Value condition, Value yes, Value no);
  Value pid(int axis) {
    auto id = Tiles::pid(axis);
    if (axis < 2 && space.hasAttr("block.columns_first"))
      id.getDefiningOp()->setAttr("block.columns_first", b.getUnitAttr());
    return id;
  }
  Value slice(Operation &old, ArrayRef<Value> coords, Value mask,
              Value stored = {});
  LogicalResult build(const ValueBounds *bounds = nullptr,
                      bool literal = false);
};
} // namespace intentdsl::block
