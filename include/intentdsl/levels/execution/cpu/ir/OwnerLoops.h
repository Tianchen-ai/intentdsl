#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include <optional>

namespace intentdsl {
struct CallFacts;
namespace cpu {
struct RowMachine;

// A variable-trip task can be shortened only on an intact owner group.
// Padded owner pitches already have a physical schedule.
int64_t variableTaskGrain(int64_t owners, int64_t batch, int64_t grain, bool padded);

// Preserve locality between adjacent columns in a variable-length row
// interval. Zero means that the ordinary owner grains apply.
int64_t intervalRowGrain(mlir::Operation &space, const RowMachine &machine,
                         int64_t owners, const CallFacts *facts = nullptr);

struct OwnerPrefix {
  mlir::Value cmpResult, boundVal;
  bool inclusive, canClamp;
};
std::optional<OwnerPrefix> readOwnerPrefix(mlir::scf::ForOp);
void scheduleOwnerPrefixes(mlir::func::FuncOp, mlir::Operation &space);
bool planWideOwnerTile(mlir::func::FuncOp, mlir::Operation &space,
                       int64_t batch);
void fuseReadOnlyIntegerPointLoops(mlir::Operation &space,
                                   const RowMachine &caps);
void unrollPeriodicStripLoops(mlir::func::FuncOp fn, mlir::Operation &space);
llvm::DenseSet<mlir::Value> immutableOwnerViews(mlir::func::FuncOp,
    mlir::Operation &task, mlir::Operation &space, const CallFacts &);
void addOwnerLoopSchedule(mlir::OpPassManager &,
                          const intentdsl::compiler::TargetProfile &);
void addOwnerGroupSchedule(mlir::OpPassManager &, const compiler::TargetProfile &);
void addOwnerGroupProjection(mlir::OpPassManager &,
                             const intentdsl::compiler::TargetProfile &);

} // namespace cpu
} // namespace intentdsl
