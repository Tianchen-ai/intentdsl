#include "Plan.h"
#include <cmath>

namespace intentdsl::compiler {
using llvm::createStringError;
using llvm::json::Object;

// Strategy registration order is significant. A structural enumerator may
// contribute several legal alternatives. A simple proposal stops at a match.
static llvm::Expected<DecisionChoice>
selectPolicy(const detail::DecisionTable &table, const Object &settings,
             std::vector<std::string> strategies) {
  const auto &name = table.family.name;
  DecisionChoice choice;
  for (const auto &[key, value] : settings) {
    if ((key == "strategies" && value.getAsArray()) ||
        (key == "uncertainty" && value.getAsNumber()) ||
        ((key == "realizer" || key == "model" || key == "candidate") &&
         value.getAsString()))
      continue;
    return createStringError(name + ": invalid decision option " + key.str());
  }
  if (auto *specified = settings.getArray("strategies")) {
    strategies.clear();
    for (const auto &entry : *specified) {
      auto key = entry.getAsString();
      if (!key)
        return createStringError(name + ": expected a strategy identifier");
      strategies.push_back(key->str());
    }
  }
  choice.strategies = std::move(strategies);
  if (auto realizer = settings.getString("realizer"))
    choice.realizer = realizer->str();
  else if (table.realizers.size() == 1)
    choice.realizer = table.realizers.begin()->first;
  else
    return createStringError(name + ": select a realizer");
  if (auto model = settings.getString("model"))
    choice.model = model->str();
  else if (table.models.size() == 1)
    choice.model = table.models.begin()->first;
  else if (!table.models.empty())
    return createStringError(name + ": select a model");
  choice.candidate = settings.getString("candidate").value_or("").str();
  if (settings.get("uncertainty")) {
    auto bound = settings.getNumber("uncertainty");
    if (!bound || !std::isfinite(*bound) || *bound < 0)
      return createStringError(name + ": expected a nonnegative uncertainty");
    choice.uncertainty = *bound;
  }
  return choice;
}

llvm::Expected<std::vector<Schedule>>
buildSchedules(const Path &path, std::shared_ptr<const TargetProfile> target,
               const Object &configuration) {
  std::vector<Schedule> schedules;
  auto &overrides = section(section(configuration, "exits"), target->name);
  for (const auto &stage : path) {
    auto &node = section(section(configuration, "nodes"), stage.name());
    for (const auto &binding : stage.families) {
      auto table = std::make_shared<detail::DecisionTable>();
      table->target = target;
      table->family = binding.family;
      const auto id = stage.qualify(binding.family.name);
      table->family.name = id;
      std::vector<std::string> strategies;
      for (const auto &layer : path) {
        for (const auto &s : layer.strategies)
          if (s.family == id) {
            strategies.push_back(layer.qualify(s.name));
            table->strategies.emplace(strategies.back(), s);
          }
        for (const auto &r : layer.realizers)
          if (r.family == id)
            table->realizers.emplace(layer.qualify(r.name), r);
        for (auto model : layer.costModels) {
          if (model.family != id)
            continue;
          auto &models = layer.exit ? table->localModels : table->models;
          model.name = layer.qualify(model.name);
          models.emplace(model.name, model);
        }
      }
      Object settings(section(section(node, "decisions"), id));
      for (const auto &[key, value] : section(section(overrides, "decisions"), id))
        settings[key] = value;
      auto choice = selectPolicy(*table, settings, std::move(strategies));
      if (!choice)
        return choice.takeError();
      detail::DecisionProgram program{table, std::move(*choice), false};
      if (auto error = program.validate())
        return error;
      schedules.push_back({binding.decideAt, binding.materializeAt, std::move(program)});
    }
  }
  llvm::sort(schedules, [](const Schedule &a, const Schedule &b) {
    return a.program.table->family.name < b.program.table->family.name;
  });
  return schedules;
}
} // namespace intentdsl::compiler
