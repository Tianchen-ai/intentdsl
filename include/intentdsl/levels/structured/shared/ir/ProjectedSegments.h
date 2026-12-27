#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::shared {
void registerProjectedSegments(compiler::Pipeline &, llvm::StringRef boundary);
void projectSegmentLoops(mlir::OpPassManager &, const CallFacts *, int64_t width,
                         int64_t panelWidth = 0);
} // namespace intentdsl::shared
