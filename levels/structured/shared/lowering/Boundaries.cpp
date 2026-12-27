#include "intentdsl/Compiler/Pipeline.h"

namespace intentdsl::shared_pipeline {
void bind(intentdsl::compiler::Pipeline &unit) {
  unit.boundaries.push_back(
      {"ready", {}, [](mlir::ModuleOp, const intentdsl::compiler::TargetProfile &) {
          return mlir::success();
        }});
}
} // namespace intentdsl::shared_pipeline
