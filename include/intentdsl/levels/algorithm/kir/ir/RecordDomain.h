#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::kir {
// A publication of whole records. The owner coordinates are shared by
// scalar, strip and native local implementations.
struct RecordDomain {
  mlir::BlockArgument output;
  llvm::SmallVector<mlir::Value> inputs;
  llvm::SmallVector<int64_t> axes;
  int64_t groups = 0;
  void finish(mlir::func::FuncOp fn, mlir::Operation *space) const;
};

mlir::FailureOr<RecordDomain> bindRecordDomain(mlir::func::FuncOp fn,
                                              mlir::Operation *expression,
                                              const CallFacts *facts);
mlir::LogicalResult expandRecordArithmetic(mlir::func::FuncOp fn,
                                           const CallFacts *facts);
} // namespace intentdsl::kir
