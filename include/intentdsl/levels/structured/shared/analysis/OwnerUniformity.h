#pragma once

#include "mlir/Analysis/DataFlowFramework.h"
#include <functional>

namespace intentdsl { struct CallFacts; }

namespace intentdsl::shared {

// The logical owner domain is unchanged. Suppress empty physical work
// only when the region itself proves every effect belongs to owner zero.
int64_t activeOwnerCount(mlir::Operation *space, const CallFacts &facts);

// Each query describes the source SSA value across owners of one program.
class OwnerUniformity {
public:
  enum class ResultVariation { Infer, Uniform, Varying };
  using ClassifyResult = std::function<ResultVariation(mlir::Operation *)>;

  explicit OwnerUniformity(mlir::Operation &space,
                           ClassifyResult classify = nullptr);
  OwnerUniformity(mlir::Operation &space, mlir::ValueRange varyingOwners,
                  ClassifyResult classify);
  mlir::LogicalResult run();
  bool varies(mlir::Value value) const;

private:
  mlir::Operation &space;
  mlir::DataFlowSolver solver;
};

} // namespace intentdsl::shared
