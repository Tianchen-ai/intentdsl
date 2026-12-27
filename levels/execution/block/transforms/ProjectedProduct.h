#pragma once
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "mlir/IR/PatternMatch.h"

namespace intentdsl::block {
struct MatrixTarget;
bool projectReducedProduct(mlir::func::FuncOp fn, mlir::Operation &space,
                           llvm::StringRef unit, OwnerAccess access,
                           const compiler::TargetProfile &profile);
std::optional<MappedProductShape> projectedProductShape(mlir::Operation &space,
                                                       const CallFacts *facts);
mlir::LogicalResult materializeProjectedProduct(mlir::Operation &space,
                                                mlir::DenseI64ArrayAttr tile,
                                                const MatrixTarget *caps,
                                                const OwnerMachine *machine,
                                                int64_t participants,
                                                mlir::PatternRewriter &rw);
} // namespace intentdsl::block
