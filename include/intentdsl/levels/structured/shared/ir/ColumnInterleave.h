#pragma once
#include "mlir/IR/Builders.h"
#include <cstdint>

namespace mlir {
class IRMapping;
}
namespace intentdsl {
struct CallFacts;
namespace shared {
// Interleave scalar columns with identical control flow. A target that
// groups multiple elements per column supplies its own transfer operations.
struct ColumnEmitter {
  mlir::Value (*broadcast)(mlir::OpBuilder &, mlir::Location, mlir::Value,
                           int64_t);
  void (*emit)(mlir::OpBuilder &, mlir::Operation &, mlir::IRMapping &,
               int64_t);
};
void interleaveColumns(mlir::Block &owner, const CallFacts &facts,
                       int64_t packets, int64_t width = 1,
                       ColumnEmitter emitter = {});
} // namespace shared
} // namespace intentdsl
