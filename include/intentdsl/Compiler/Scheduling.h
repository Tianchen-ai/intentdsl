#ifndef INTENTDSL_COMPILER_SCHEDULING_H
#define INTENTDSL_COMPILER_SCHEDULING_H

#include "intentdsl/Analysis/Cost.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/AnalysisManager.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace intentdsl::compiler {
struct TargetProfile;
struct DecisionChoice {
  std::vector<std::string>
      strategies; // Ordered; last must decide or report unsupported.
  std::string realizer, model, candidate;
  double uncertainty = 0.0; // relative to the best prediction
};

struct DecisionFamily {
  std::string name;
  std::function<bool(mlir::Operation *)> applies;
  // read is defined on every operation, including rewritten IR. Return a null
  // attribute if the operation carries no outstanding decision.
  std::function<mlir::Attribute(mlir::Operation *)> read;
  std::function<llvm::Error(mlir::Operation *, mlir::Attribute)> write;
  std::function<llvm::Error(mlir::Operation *, mlir::Attribute,
                            const TargetProfile &)>
      verify;
  // Optional domain check of the topology and preconditions against its typed
  // value.
  std::function<llvm::Error(mlir::Operation *, const StructuralCandidate &,
                            const TargetProfile &)>
      verifyCandidate;
};
struct Strategy {
  std::string name, family;
  // Null = no match. Error = illegal. A strategy only proposes; it must not
  // mutate IR.
  std::function<llvm::Expected<mlir::Attribute>(
      mlir::Operation *, const TargetProfile &, mlir::AnalysisManager &)>
      propose;
  std::function<llvm::Expected<std::vector<StructuralCandidate>>(
      mlir::Operation *, const TargetProfile &, mlir::AnalysisManager &)>
      enumerate;
};
struct Realizer {
  std::string name, family;
  // Rewrite in postorder and consume the decision. Use the supplied rewriter
  // for erasure/replacement; preserve the top-level module.
  std::function<llvm::Error(mlir::Operation *, mlir::Attribute,
                            const TargetProfile &, mlir::RewriterBase &)>
      apply;
};
struct DecisionEvent {
  std::string family, action, implementation, operation, location, value;
  llvm::json::Object details;
};
using DecisionObserver = std::function<void(const DecisionEvent &)>;
// Keep only a compact, cost-ordered list for runtime trial planning. A
// configuration override fixes the structure and leaves no alternatives.
using SelectionSink =
    std::function<void(llvm::StringRef, llvm::StringRef, llvm::json::Array)>;

namespace detail {
struct DecisionProgram;
}
} // namespace intentdsl::compiler
#endif
