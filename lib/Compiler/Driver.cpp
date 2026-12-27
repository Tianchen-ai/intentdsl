#include "Plan.h"
#include "NumericalTrace.h"
#include "intentdsl/Compiler/Conversion.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/raw_ostream.h"

namespace intentdsl::compiler {
using llvm::createStringError;
using llvm::StringRef;
using llvm::json::Array;
using llvm::json::Object;
using namespace mlir;

namespace {
// Observe the whole contribution, including its nested function passes.
// Keep this out of ordinary JIT compilation and preserve cached analyses.
class ObserveModule final : public PassWrapper<ObserveModule, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ObserveModule)
  explicit ObserveModule(std::function<void(ModuleOp)> fn) : fn(std::move(fn)) {}
  void runOnOperation() override {
    fn(getOperation());
    markAllAnalysesPreserved();
  }

private:
  std::function<void(ModuleOp)> fn;
};

struct Phase {
  std::string name;
  const Boundary *boundary;
  std::vector<std::pair<std::string, const Contribution *>> passes;
  detail::BoundaryPatterns patterns;
  size_t beforeConversion = 0;

  LogicalResult verify(ModuleOp module) const {
    if (failed(patterns.verify(module)))
      return failure();
    if (boundary->verify)
      return boundary->verify(module, *patterns.profile);
    return success();
  }
};

llvm::Expected<std::vector<Phase>>
makePhases(const Path &path, std::shared_ptr<const TargetProfile> profile,
           const Object &config) {
  std::vector<Phase> phases;
  const auto &options = section(section(config, "exits"), profile->name);
  for (const auto &stage : path) {
    const auto &common = section(section(config, "nodes"), stage.name());
    for (const auto &spec : stage.boundaries) {
      std::string at = stage.name() + "@" + spec.name;
      Phase phase{at, &spec, {}, {at, spec.gate, {}, profile, spec.dependentDialects}};
      std::map<std::string, const Contribution *> pending;
      std::map<std::string, PatternContribution> patterns;
      // Some target passes act directly on a shared representation. Keep
      // their registration local while ordering them with the common passes.
      for (const auto &layer : path) {
        for (auto &pass : layer.contributions)
          if (pass.at == at)
            pending.emplace(layer.qualify(pass.name), &pass);
        for (auto pattern : layer.patterns)
          if (pattern.at == at) {
            pattern.name = layer.qualify(pattern.name);
            patterns.emplace(pattern.name, pattern);
          }
      }
      auto enabled = [&](const std::string &id, bool defaultValue) {
        return section(options, "optimizations").getBoolean(id).value_or(
            section(common, "optimizations").getBoolean(id).value_or(defaultValue));
      };
      for (const auto &[id, pass] : pending)
        for (auto &dependency : pass->after)
          if (!pending.count(dependency))
            return createStringError(id + ": missing predecessor " + dependency);
      phase.beforeConversion = llvm::count_if(pending, [](const auto &entry) {
        return entry.second->placement == PassPlacement::BeforeConversion;
      });
      while (!pending.empty()) {
        auto placement = phase.passes.size() < phase.beforeConversion
                             ? PassPlacement::BeforeConversion
                             : PassPlacement::AfterConversion;
        auto waiting = [&](auto &name) { return pending.count(name); };
        auto ready = llvm::find_if(pending, [&](auto &entry) {
          return entry.second->placement == placement &&
                 !llvm::any_of(entry.second->after, waiting) &&
                 !llvm::any_of(entry.second->afterIfPresent, waiting);
        });
        if (ready == pending.end())
          return createStringError("cyclic pass dependencies at " + at);
        bool run = enabled(ready->first, ready->second->enabled);
        phase.passes.emplace_back(ready->first, run ? ready->second : nullptr);
        pending.erase(ready);
      }
      for (auto &[id, pattern] : patterns)
        if (enabled(id, pattern.enabled))
          phase.patterns.enabled.push_back(std::move(pattern));
      phases.push_back(std::move(phase));
    }
  }
  return phases;
}

llvm::Expected<size_t> past(ArrayRef<Phase> phases, StringRef name) {
  for (size_t i = 0; i < phases.size(); ++i)
    if (phases[i].name == name)
      return i + 1;
  return createStringError("checkpoint not on selected path: " + name);
}

// Validate typed decisions when restarting from IR supplied by the caller.
// Once materialized, a choice must no longer be attached to a carrier.
LogicalResult checkDecisions(ModuleOp module, ArrayRef<Phase> prefix,
                             ArrayRef<Schedule> schedules) {
  auto completed = [&](StringRef at) {
    return llvm::any_of(prefix, [&](const Phase &p) { return p.name == at; });
  };
  for (auto &schedule : schedules) {
    if (!completed(schedule.decideAt))
      continue;
    const auto &table = *schedule.program.table;
    const auto &family = table.family;
    bool done = completed(schedule.materializeAt);
    auto status = module.walk([&](Operation *op) {
      auto value = family.read(op);
      if (done && value)
        op->emitError() << "checkpoint retains materialized decision " << family.name;
      else if (!done && bool(value) != family.applies(op))
        op->emitError() << "inconsistent carrier for pending decision " << family.name;
      else if (value) {
        auto e = family.verify(op, value, *table.target);
        if (!e)
          return WalkResult::advance();
        op->emitError() << family.name << ": " << llvm::toString(std::move(e));
      } else
        return WalkResult::advance();
      return WalkResult::interrupt();
    });
    if (status.wasInterrupted())
      return failure();
  }
  return success();
}

struct Trace {
  Array decisions, alternatives, events, stages, patternEvents;
  DecisionObserver observe;
  PatternObserver patterns;
  SelectionSink selected;
  explicit Trace(bool explain) {
    selected = [this](StringRef family, StringRef structure, Array ranked) {
      decisions.emplace_back(Object{{"family", family.str()}, {"structure", structure.str()}});
      if (!ranked.empty())
        alternatives.emplace_back(Object{{"family", family.str()}, {"ranked", std::move(ranked)}});
    };
    if (!explain)
      return;
    observe = [this](const DecisionEvent &event) {
      events.emplace_back(Object{{"family", event.family}, {"action", event.action},
                                 {"implementation", event.implementation},
                                 {"operation", event.operation}, {"location", event.location},
                                 {"value", event.value}, {"details", Object(event.details)}});
    };
    patterns = [this](Object event) { patternEvents.emplace_back(std::move(event)); };
  }
};

llvm::Error runPhase(ModuleOp module, const Phase &phase,
                     ArrayRef<Schedule> schedules, Trace &trace) {
  PassManager pm(module.getContext());
  pm.enableVerifier();
  const auto &profile = *phase.patterns.profile;
  if (phase.boundary->lower)
    if (auto e = phase.boundary->lower(pm, profile))
      return e;
  auto conversions = [&] {
    if (!phase.patterns.empty())
      phase.patterns.build(pm, trace.patterns);
  };
  for (auto [index, item] : llvm::enumerate(phase.passes)) {
    if (index == phase.beforeConversion)
      conversions();
    const auto &[key, pass] = item;
    std::shared_ptr<std::optional<OperationFingerPrint>> before;
    if (trace.observe && pass) {
      before = std::make_shared<std::optional<OperationFingerPrint>>();
      pm.addPass(std::make_unique<ObserveModule>(
          [before](ModuleOp op) { before->emplace(op); }));
    }
    if (pass)
      if (auto e = pass->build(pm, profile))
        return e;
    if (trace.observe)
      pm.addPass(std::make_unique<ObserveModule>(
          [before, id = key, &phase, &trace](ModuleOp op) {
            bool changed = before && before->value() != OperationFingerPrint(op);
            trace.events.emplace_back(Object{{"action", "pass"},
                {"implementation", id}, {"boundary", phase.name},
                {"executed", bool(before)}, {"changed", changed}});
          }));
  }
  if (phase.beforeConversion == phase.passes.size())
    conversions();
  // Make all choices at this boundary before rewriting their carriers.
  for (bool materialize : {false, true})
    for (auto &schedule : schedules) {
      if ((materialize ? schedule.materializeAt : schedule.decideAt) != phase.name)
        continue;
      auto program = schedule.program;
      program.materialize = materialize;
      if (auto e = program.builder(trace.observe, trace.selected)(pm))
        return e;
    }
  if (failed(pm.run(module)))
    return createStringError("lowering failed at " + phase.name);
  if (failed(phase.verify(module)))
    return createStringError("invalid output at " + phase.name);
  if (trace.observe) {
    Array passes;
    for (const auto &[key, pass] : phase.passes)
      if (pass)
        passes.emplace_back(key);
    trace.stages.emplace_back(Object{{"boundary", phase.name}, {"passes", std::move(passes)}});
  }
  return llvm::Error::success();
}
} // namespace

llvm::Expected<Compilation> compile(StringRef source, const CompileOptions &options) {
  if (options.backend.empty() && options.through.empty())
    return createStringError("terminal compilation requires an explicit backend");
  auto path = buildPath(options.backend);
  if (!path)
    return path.takeError();
  auto profile = configureTarget(*path, options);
  if (!profile)
    return profile.takeError();
  auto schedule = buildSchedules(*path, *profile, options.configuration);
  if (!schedule)
    return schedule.takeError();
  auto phases = makePhases(*path, *profile, options.configuration);
  if (!phases)
    return phases.takeError();
  size_t begin = 0, end = phases->size();
  if (!options.after.empty()) {
    auto pos = past(*phases, options.after);
    if (!pos)
      return pos.takeError();
    begin = *pos;
  }
  if (!options.through.empty()) {
    auto pos = past(*phases, options.through);
    if (!pos)
      return pos.takeError();
    end = *pos;
  }
  if (end < begin)
    return createStringError("through precedes after on selected path");

  DialectRegistry registry;
  for (const auto &stage : *path)
    if (stage.dialects)
      stage.dialects(registry);
  for (const auto &phase : *phases) {
    if (phase.patterns.dependentDialects)
      phase.patterns.dependentDialects(registry);
    for (const auto &set : phase.patterns.enabled)
      if (set.dependentDialects)
        set.dependentDialects(registry);
  }
  MLIRContext context(registry, MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &d) {
    if (d.getSeverity() == DiagnosticSeverity::Error) {
      llvm::raw_string_ostream out(diagnostics);
      out << d.getLocation() << ": " << d << "\n";
      for (auto &note : d.getNotes())
        out << note << "\n";
    }
    return success();
  });
  auto error = [&](const llvm::Twine &message) {
    return createStringError(diagnostics.empty() ? message : message + "\n" + diagnostics);
  };
  auto module = parseSourceString<ModuleOp>(source, &context);
  if (!module || failed(mlir::verify(*module)))
    return error("invalid input module");
  if (begin && (failed((*phases)[begin - 1].verify(*module)) ||
                failed(checkDecisions(*module, ArrayRef(*phases).take_front(begin), *schedule))))
    return error("invalid checkpoint " + options.after);
  Trace trace(options.explain);
  NumericalTrace numerics(*path);
  numerics.observe(begin ? options.after : "input", *module);
  for (size_t i = begin; i < end; ++i) {
    if (auto e = runPhase(*module, (*phases)[i], *schedule, trace))
      return error(llvm::toString(std::move(e)));
    numerics.observe((*phases)[i].name, *module);
  }

  llvm::SmallVector<char, 0> bytes;
  llvm::raw_svector_ostream output(bytes);
  if (!options.through.empty()) {
    if (options.bytecode) {
      if (failed(writeBytecodeToFile(*module, output)))
        return error("could not serialize MLIR bytecode");
    } else
      module->print(output, OpPrintingFlags().enableDebugInfo());
  } else {
    auto &printer = path->back().exit->terminal;
    if (failed(printer.verify(*module, **profile)))
      return error("invalid terminal IR");
    if (auto e = printer.emit(*module, output))
      return error(llvm::toString(std::move(e)));
  }

  Object report{{"backend", options.backend}, {"decisions", std::move(trace.decisions)},
                {"alternatives", std::move(trace.alternatives)},
                {"reuse", spelling((*profile)->reuse).str()},
                {"calibration", (*profile)->services.calibrationProfile},
                {"numerical_permissions", numerics.toJSON(**profile)}};
  if (options.explain) {
    report["events"] = std::move(trace.events);
    report["patterns"] = std::move(trace.patternEvents);
    report["stages"] = std::move(trace.stages);
    report["ir"] = [&]() {
      std::string text;
      llvm::raw_string_ostream os(text);
      module->print(os);
      return text;
    }();
  }
  return Compilation{output.str().str(), std::move(report)};
}
} // namespace intentdsl::compiler
