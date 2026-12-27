#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace intentdsl::compiler {
// Instructions are often erased by a later conversion. Remember each distinct
// permission at its first use, before the terminal printer sees the program.
class NumericalTrace {
  struct Record {
    std::string phase;
    std::set<std::string> operations;
  };
  using Key = std::tuple<std::string, std::string, std::string>;
  std::map<Key, Record> records;
  std::map<std::string, const SemanticReference *> references;

public:
  explicit NumericalTrace(llvm::ArrayRef<Pipeline> path) {
    for (const auto &stage : path)
      for (const auto &ref : stage.semantics)
        references[stage.qualify(ref.name)] = &ref;
  }

  void observe(llvm::StringRef phase, mlir::ModuleOp module) {
    module.walk([&](mlir::Operation *op) {
      auto add = [&](llvm::StringRef key, llvm::StringRef value, llvm::StringRef source) {
        auto &entry = records[{key.str(), value.str(), source.str()}];
        if (entry.phase.empty())
          entry.phase = phase.str();
        entry.operations.insert(op->getName().getStringRef().str());
      };
      auto flags = effectiveFastMath(op);
      if (flags != mlir::arith::FastMathFlags::none)
        add("fastmath", mlir::arith::stringifyFastMathFlags(flags), "ir");
      for (auto attr : {"denormal-fp-math", "intent.denormal_mode"})
        if (auto mode = op->getAttrOfType<mlir::StringAttr>(attr))
          add("denormal", mode.getValue(), "ir");
      auto metadata = op->getAttrOfType<mlir::DictionaryAttr>("intent.semantics");
      if (!metadata)
        return;
      for (auto named : metadata) {
        auto spec = mlir::dyn_cast<mlir::DictionaryAttr>(named.getValue());
        if (!spec)
          continue;
        auto reference = spec.getAs<mlir::StringAttr>("reference");
        auto value = spec.getAs<mlir::StringAttr>("value");
        auto source = spec.getAs<mlir::StringAttr>("source");
        if (reference && source && value)
          add(reference.getValue(), value.getValue(), source.getValue());
      }
    });
  }

  llvm::json::Object toJSON(const TargetProfile &target) const {
    using llvm::json::Array;
    using llvm::json::Object;
    Array bindings, permissions, fastMath;
    for (auto &[key, record] : records) {
      auto &[kind, value, source] = key;
      Object entry{{"kind", kind}, {"source", source}, {"effective", value},
                   {"operations", Array(record.operations)}, {"boundary", record.phase}};
      if (kind == "fastmath") {
        entry["flags"] = value;
        entry["permission"] = "fastmath<" + value + ">";
        fastMath.emplace_back(Object(entry));
      } else if (kind == "denormal") {
        if (value == "ieee" || value == "ieee,ieee")
          continue;
        entry["permission"] = "denormal-fp-math=" + value;
      } else {
        auto it = references.find(kind);
        if (it != references.end()) {
          auto &ref = *it->second;
          entry["scope"] = ref.scope;
          entry["concept"] = ref.upstreamConcept;
          entry["reference_default"] = ref.upstreamDefault;
          entry["deviation"] = ref.upstreamDefault != value;
          entry["citation"] = ref.citation;
        }
        if (auto choice = target.semanticDefaults.find(kind); choice != target.semanticDefaults.end()) {
          entry["downstream_option"] = choice->second.downstreamOption;
          entry["reason"] = source == "author" ? "author attribute" : choice->second.reason;
        }
        entry["id"] = kind;
        bindings.emplace_back(Object(entry));
        if (value == "ieee" || value == "none" || value == "highest" || value == "strict" ||
            value == "rn" || value == "false" || value == "source" || value == "off")
          continue;
        entry["permission"] = kind + "=" + value;
      }
      permissions.emplace_back(std::move(entry));
    }
    return Object{{"defaults", target.numerical.toJSON()}, {"bindings", std::move(bindings)},
                  {"fastmath", std::move(fastMath)}, {"ir_permissions", std::move(permissions)}};
  }
};
} // namespace intentdsl::compiler
