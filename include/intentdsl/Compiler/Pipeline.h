#pragma once
#include "intentdsl/Compiler/Scheduling.h"
#include "intentdsl/Target/Translation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/TypeID.h"
#include "llvm/ADT/DenseMap.h"
#include <set>
#include <variant>

namespace mlir {
class RewritePatternSet;
class TypeConverter;
}
namespace intentdsl::compiler {
using RegisterDialects = std::function<void(mlir::DialectRegistry &)>;
using BuildPasses = std::function<llvm::Error(mlir::OpPassManager &)>;
using PatternObserver = std::function<void(llvm::json::Object)>;

// Exit implementations bind typed hardware and toolchain services.
// MLIR TypeID keeps interface identity independent of the exit name.
class TargetServices {
public:
  MachineFacts facts;
  // The exit selects the calibrated device/toolchain profile during discovery.
  std::string calibrationProfile;
  template <typename Interface>
  llvm::Error provide(std::shared_ptr<const Interface> implementation) {
    if (!implementation)
      return llvm::createStringError("missing target interface implementation");
    if (!interfaces
             .try_emplace(mlir::TypeID::get<Interface>(),
                          std::move(implementation))
             .second)
      return llvm::createStringError("target interface already bound");
    return llvm::Error::success();
  }
  template <typename Interface> const Interface *get() const {
    auto it = interfaces.find(mlir::TypeID::get<Interface>());
    return it == interfaces.end()
               ? nullptr
               : static_cast<const Interface *>(it->second.get());
  }

private:
  llvm::DenseMap<mlir::TypeID, std::shared_ptr<const void>> interfaces;
};

struct TargetProfile;

// Register author and target references separately, even when they describe
// the same option. The callback runs once when linking a configured exit.
struct SemanticChoice {
  std::string value, source, downstreamOption, reason;
};
struct SemanticReference {
  std::string name, scope, upstreamConcept, upstreamDefault, citation;
  std::function<std::optional<SemanticChoice>(
      const TargetProfile &, const llvm::json::Object &exitOptions)> resolve;
  std::vector<std::string> manualPaths;
};

struct TargetProfile {
  std::string name;
  std::set<std::string> features;
  TargetServices services;
  Reuse reuse = Reuse::Vendor;
  NumericalOptions numerical;
  std::map<std::string, SemanticChoice> semanticDefaults;
  // Materialize an explicit author value or the configured default. A later
  // pass reads the attribute; it does not re-evaluate device policy.
  llvm::Error bindSemantic(mlir::Operation *op, llvm::StringRef attribute,
                           llvm::StringRef reference) const;
  std::map<std::string, ImplementationContract> implementations;
  std::set<std::string> implementationOps;
  std::map<std::string, std::function<llvm::json::Object()>> dependencies;
  llvm::Error checkImplementation(llvm::StringRef name) const;
  llvm::Error checkImplementationForOp(llvm::StringRef name,
                                       mlir::Operation *op) const;
};
using ModelCheck =
    std::function<mlir::LogicalResult(mlir::ModuleOp, const TargetProfile &)>;
using ModelPasses =
    std::function<llvm::Error(mlir::OpPassManager &, const TargetProfile &)>;

using OpLegality =
    std::function<bool(mlir::Operation *, const TargetProfile &)>;

struct DialectGate {
  std::set<std::string> allowedDialects, illegalDialects, illegalOps;
  std::map<std::string, OpLegality> dynamicOps;
};
struct Boundary {
  std::string name; // local to the registering node or exit
  ModelPasses lower;
  ModelCheck verify;
  DialectGate gate = {};
  RegisterDialects dependentDialects = {};
};
enum class PassPlacement { BeforeConversion, AfterConversion };
struct Contribution {
  std::string name, at;
  ModelPasses build;
  std::vector<std::string> after, afterIfPresent;
  bool enabled = true;
  // Consumers of legal target ops need the committed conversion, including
  // removal of replaced operations. They still run before boundary checks.
  PassPlacement placement = PassPlacement::BeforeConversion;
};
enum class PatternKind { Conversion, Rewrite };
struct PatternContribution {
  std::string name, at;
  PatternKind kind;
  // Conversion sets share the boundary's (initially identity) converter.
  // Local rewrite sets receive nullptr.
  std::function<void(mlir::RewritePatternSet &, mlir::TypeConverter *,
                     const TargetProfile &)>
      populate;
  bool enabled = true;
  // Adds requirements to the target while this conversion set is enabled.
  std::map<std::string, OpLegality> dynamicOps;
  RegisterDialects dependentDialects = {};
};
struct FamilyBinding {
  DecisionFamily family;
  std::string decideAt, materializeAt;
};
struct ExitImplementation {
  using Capabilities =
      std::function<llvm::Expected<TargetProfile>(const llvm::json::Object &)>;
  Capabilities capabilities;
  TerminalPrinter terminal;
};

// Each lowering registers native passes, conversions and optional scheduling
// policies. The driver selects the path before constructing pass managers.
struct Pipeline {
  explicit Pipeline(std::string name) : id(std::move(name)) {}
  std::string id;
  std::string name() const { return llvm::StringRef(id).rsplit('/').second.str(); }
  RegisterDialects dialects;
  std::vector<Boundary> boundaries;
  std::vector<SemanticReference> semantics;
  std::vector<Contribution> contributions;
  std::vector<PatternContribution> patterns;
  std::vector<FamilyBinding> families;
  std::vector<Strategy> strategies;
  std::vector<Realizer> realizers;
  std::vector<CostModel> costModels;
  std::vector<ImplementationContract> implementations;
  std::map<std::string, std::function<llvm::json::Object()>> dependencyProbes;
  std::optional<ExitImplementation> exit;
  std::string qualify(llvm::StringRef local) const { return id + "::" + local.str(); }
};
} // namespace intentdsl::compiler
