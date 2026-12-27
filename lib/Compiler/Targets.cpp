#include "Plan.h"
#include "intentdsl/Compiler/OptimizationOverrides.h"
#include "intentdsl/Compiler/Resources.h"
#include "llvm/Support/VersionTuple.h"

namespace intentdsl {
namespace kir_pipeline { void bind(compiler::Pipeline &); }
namespace block_pipeline { void bind(compiler::Pipeline &); }
namespace cpu_pipeline { void bind(compiler::Pipeline &); }
namespace dsa_pipeline { void bind(compiler::Pipeline &); }
namespace triton_pipeline { void bind(compiler::Pipeline &); }
namespace cutile_pipeline { void bind(compiler::Pipeline &); }
namespace bangc_pipeline { void bind(compiler::Pipeline &); }
namespace mojo_pipeline { void bind(compiler::Pipeline &); }
namespace rvv_pipeline { void bind(compiler::Pipeline &); }

namespace compiler {
using llvm::createStringError;
using llvm::StringRef;
using llvm::json::Object;

const Object &section(const Object &object, StringRef name) {
  static const Object empty;
  const Object *child = object.getObject(name);
  return child ? *child : empty;
}

// The storage pipeline consumes realized block ownership before GPU-specific
// normalization. CPU tasks and their bufferization form a separate path.
llvm::Expected<Path> buildPath(StringRef backend) {
  Path path;
  kir_pipeline::bind(path.emplace_back("levels/algorithm/kir"));
  if (backend.empty())
    return path;
  if (backend == "rvv") {
    cpu_pipeline::bind(path.emplace_back("levels/execution/cpu"));
    rvv_pipeline::bind(path.emplace_back("exits/rvv"));
  } else if (backend == "mojo") {
    cpu_pipeline::bind(path.emplace_back("levels/execution/cpu"));
    mojo_pipeline::bind(path.emplace_back("exits/mojo"));
  } else if (backend == "triton" || backend == "cutile" || backend == "bangc") {
    block_pipeline::bind(path.emplace_back("levels/execution/block"));
    if (backend == "bangc") {
      auto &phases = path.back().boundaries;
      if (phases.size() < 2 || phases.back().name != "normalized" ||
          phases[phases.size() - 2].name != "realized")
        return createStringError("expected realized blocks before normalization");
      phases.pop_back();
      dsa_pipeline::bind(path.emplace_back("levels/storage/dsa"));
      bangc_pipeline::bind(path.emplace_back("exits/bangc"));
    } else if (backend == "triton")
      triton_pipeline::bind(path.emplace_back("exits/triton"));
    else
      cutile_pipeline::bind(path.emplace_back("exits/cutile"));
  } else {
    return createStringError("unknown IntentDSL backend '" + backend + "'");
  }
  return path;
}

Object describe() {
  Object backends, components, nodes;
  for (StringRef name : {"triton", "cutile", "mojo", "bangc", "rvv"}) {
    auto path = llvm::cantFail(buildPath(name));
    llvm::json::Array phases;
    Object optimizations, decisions;
    for (auto &stage : path)
      for (auto &boundary : stage.boundaries)
        phases.emplace_back(stage.name() + "@" + boundary.name);
    for (auto &stage : path) {
      auto record = [&](StringRef id, StringRef kind, StringRef at, bool enabled) {
        if (!llvm::is_contained(phases, llvm::json::Value(at)))
          return;
        auto key = stage.qualify(id);
        components[key] = Object{{"owner", stage.id}, {"kind", kind.str()}, {"at", at.str()}};
        optimizations[key] = enabled;
      };
      for (auto &pass : stage.contributions)
        record(pass.name, "pass", pass.at, pass.enabled);
      for (auto &set : stage.patterns)
        record(set.name, "pattern", set.at, set.enabled);
      if (!stage.exit || !stage.families.empty()) {
        Object choices;
        for (const auto &family : stage.families) {
          auto id = stage.qualify(family.family.name);
          decisions[id] = stage.name();
          llvm::json::Array strategies;
          for (const auto &s : stage.strategies)
            if (s.family == id)
              strategies.emplace_back(stage.qualify(s.name));
          Object policy{{"strategies", std::move(strategies)}};
          for (const auto &r : stage.realizers)
            if (r.family == id)
              policy["realizer"] = stage.qualify(r.name);
          choices[id] = std::move(policy);
        }
        nodes[stage.name()] = Object{{"decisions", std::move(choices)}};
      }
    }
    const auto &from = path[path.size() - 2];
    auto &printer = path.back().exit->terminal;
    llvm::json::Array custom;
    for (auto &[op, rule] : printer.operations)
      if (rule.isCustom())
        custom.emplace_back(op);
    Object rules{{"custom_count", int64_t(custom.size())}, {"custom", std::move(custom)}};
    backends[name] = Object{
        {"at", from.name() + "@" + from.boundaries.back().name},
        {"strict_typed_terminal_attrs", printer.forbidCodeStringAttrs},
        {"print_rules", std::move(rules)},
        {"device_kind", (name == "mojo" || name == "rvv") ? "cpu" : name == "bangc" ? "mlu" : "cuda"},
        {"boundaries", std::move(phases)},
        {"decisions", std::move(decisions)},
        {"optimizations", std::move(optimizations)}};
  }
  Object defaults{{"nodes", std::move(nodes)}, {"reuse", "vendor"}};
  return Object{{"exits", std::move(backends)}, {"components", std::move(components)},
                {"configuration", std::move(defaults)}};
}

// A configuration may cover several targets. Resolve all keys against the
// same path declarations that clients see, including overrides on an exit.
static llvm::Error checkConfiguration(const Object &config) {
  static const Object layout = describe();
  const auto &nodes = section(section(layout, "configuration"), "nodes");
  const auto &exits = section(layout, "exits");
  const auto &components = section(layout, "components");
  for (const auto &[group, value] : config) {
    if (group == "reuse" && value.getAsString())
      continue;
    if (group == "numerical" && value.getAsObject())
      continue;
    const bool local = group == "exits";
    if ((!local && group != "nodes") || !value.getAsObject())
      return createStringError("invalid configuration section " + group.str());
    for (const auto &[owner, settings] : *value.getAsObject()) {
      const Object *scope = (local ? exits : nodes).getObject(owner);
      if (!scope || !settings.getAsObject())
        return createStringError("unknown or invalid configuration scope " + owner.str());
      for (const auto &[field, entries] : *settings.getAsObject()) {
        if (local && ((field == "options" && entries.getAsObject()) ||
                      (field == "reuse" && entries.getAsString())))
          continue;
        if ((field != "optimizations" && field != "decisions") ||
            !entries.getAsObject())
          return createStringError("invalid configuration field " + owner.str() + "/" + field.str());
        for (const auto &[key, item] : *entries.getAsObject()) {
          if (field == "decisions") {
            if (item.getAsObject() && section(*scope, field).get(key))
              continue;
          } else if (item.getAsBoolean().has_value()) {
            if (local && section(*scope, field).get(key))
              continue;
            const auto *component = components.getObject(key);
            if (!local && component &&
                component->getString("at")->split('@').first == StringRef(owner))
              continue;
          }
          return createStringError("invalid " + field.str() + " entry " +
                                   key.str() + " for " + owner.str());
        }
      }
    }
  }
  return llvm::Error::success();
}

static void attachDependencyProbes(const Pipeline &stage, TargetProfile &target) {
  for (const auto &[id, probe] : stage.dependencyProbes) {
    target.dependencies[id] = [id = id, probe = probe]() {
      auto report = probe();
      if (report.getBoolean("available").value_or(false)) {
        auto installed = report.getString("version");
        llvm::VersionTuple version;
        bool supported = installed && !version.tryParse(*installed);
        if (id == "onednn")
          supported &= version >= llvm::VersionTuple(3, 13) && version.getMajor() < 4;
        if (id == "cnnl")
          supported &= version >= llvm::VersionTuple(1, 15) && version.getMajor() < 3;
        if (!supported) {
          report["available"] = false;
          report["reason"] = "unsupported " + id + " runtime version";
        }
      }
      return report;
    };
  }
}

llvm::Expected<Object> probeDependencies(StringRef backend) {
  auto path = buildPath(backend);
  if (!path)
    return path.takeError();
  TargetProfile profile;
  for (auto &stage : *path)
    attachDependencyProbes(stage, profile);
  Object report;
  for (const auto &[id, probe] : profile.dependencies)
    report[id] = probe();
  return report;
}

static llvm::Error attachImplementations(Pipeline &stage, TargetProfile &target,
                                         TerminalPrinter &printer) {
  attachDependencyProbes(stage, target);
  for (auto &contract : stage.implementations) {
    std::string name = stage.qualify(contract.name);
    if (contract.typed)
      populateTypedContractSummaries(contract);
    if (!contract.available || (!contract.typed && !contract.verify) ||
        contract.operation.empty())
      return createStringError("incomplete implementation " + name);
    for (const auto &dependency : contract.dependencies)
      if (!target.dependencies.count(dependency))
        return createStringError("missing dependency " + dependency + " for " + name);
    if (contract.source == ImplementationSource::Runtime) {
      auto code = runtimeSource(contract.resource);
      if (code.empty())
        return createStringError("missing runtime source " + contract.resource);
      printer.runtimeSources.emplace(name, code.str());
    }
    if (contract.source == ImplementationSource::Expansion) {
      if (!contract.typed || !contract.typed->precondition)
        return createStringError("missing typed expansion precondition for " + name);
    } else {
      printer.implementationSymbols.emplace(name, contract.symbol);
      target.implementationOps.insert(contract.operation);
    }
    if (!target.implementations.emplace(name, std::move(contract)).second)
      return createStringError("duplicate implementation " + name);
  }
  return llvm::Error::success();
}

llvm::Expected<std::shared_ptr<const TargetProfile>>
configureTarget(Path &path, const CompileOptions &options) {
  const auto &config = options.configuration;
  if (auto error = checkConfiguration(config))
    return std::move(error);
  const auto &settings = section(section(config, "exits"), options.backend);
  const auto &hardware = section(settings, "options");
  auto &exit = path.back().exit;
  auto profile = std::make_shared<TargetProfile>();
  if (exit) {
    auto result = exit->capabilities(hardware);
    if (!result)
      return result.takeError();
    *profile = std::move(*result);
  }
  profile->name = options.backend;
  auto overrides = std::make_shared<OptimizationOverrides>();
  auto remember = [&](const Object &scope) {
    for (const auto &item : section(scope, "optimizations")) {
      overrides->names.insert(item.first.str());
      if (item.second.getAsBoolean() == false)
        overrides->disabled.insert(item.first.str());
      else
        overrides->disabled.erase(item.first.str());
    }
  };
  for (const auto &stage : path)
    remember(section(section(config, "nodes"), stage.name()));
  remember(settings);
  if (!overrides->names.empty())
    if (auto error = profile->services.provide<OptimizationOverrides>(overrides))
      return std::move(error);
  auto reuse = settings.getString("reuse").value_or(
      config.getString("reuse").value_or("vendor"));
  if (reuse == "native")
    profile->reuse = Reuse::Native;
  else if (reuse == "library")
    profile->reuse = Reuse::Library;
  else if (reuse != "vendor")
    return createStringError("unknown implementation policy " + reuse);
  if (auto *numerics = config.getObject("numerical")) {
    auto parsed = NumericalOptions::parse(*numerics);
    if (!parsed)
      return parsed.takeError();
    profile->numerical = *parsed;
  }
  if (!profile->services.calibrationProfile.empty()) {
    const auto &id = profile->services.calibrationProfile;
    auto contents = calibration(options.backend, id);
    if (contents.empty())
      return createStringError("unavailable calibration for " + options.backend + "/" + id);
    auto parsed = llvm::json::parse(contents);
    if (!parsed)
      return parsed.takeError();
    if (!parsed->getAsObject())
      return createStringError("expected a calibration object");
    if (auto e = profile->services.facts.loadCalibration(*parsed->getAsObject()))
      return e;
  }
  for (auto &stage : path) {
    for (auto &ref : stage.semantics)
      if (ref.resolve)
        if (auto value = ref.resolve(*profile, hardware))
          profile->semanticDefaults.emplace(stage.qualify(ref.name), *value);
    if (exit)
      if (auto e = attachImplementations(stage, *profile, exit->terminal))
        return e;
  }
  if (exit)
    if (auto e = exit->terminal.validateConfiguration())
      return e;
  return profile;
}
} // namespace compiler
} // namespace intentdsl
