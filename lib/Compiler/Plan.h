#pragma once

#include "intentdsl/Compiler/Driver.h"
#include "intentdsl/Compiler/SchedulePass.h"

namespace intentdsl::compiler {
using Path = std::vector<Pipeline>;

llvm::Expected<Path> buildPath(llvm::StringRef backend);
llvm::Expected<std::shared_ptr<const TargetProfile>>
configureTarget(Path &path, const CompileOptions &options);

struct Schedule {
  std::string decideAt, materializeAt;
  detail::DecisionProgram program;
};
llvm::Expected<std::vector<Schedule>>
buildSchedules(const Path &path, std::shared_ptr<const TargetProfile> target,
               const llvm::json::Object &configuration);

const llvm::json::Object &section(const llvm::json::Object &object,
                                  llvm::StringRef name);
} // namespace intentdsl::compiler
