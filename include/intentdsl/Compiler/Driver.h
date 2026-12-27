#pragma once

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

namespace intentdsl::compiler {

// A checkpoint is named by the representation and the last completed phase,
// e.g. "block@decided". Through stops there, after resumes from that IR.
struct CompileOptions {
  std::string backend, through, after;
  llvm::json::Object configuration;
  bool explain = false;
  bool bytecode = false;
};

// A missing plan leaves the original ordered program untouched.
llvm::Expected<llvm::json::Object> planProgram(const llvm::json::Object &request);

struct Compilation {
  std::string output;
  llvm::json::Object report;
};

// Accepts text or bytecode. A terminal translation returns a launch package.
// The caller owns all bytes and needs no reference to the MLIR context.
llvm::Expected<Compilation> compile(llvm::StringRef source,
                                    const CompileOptions &options);
llvm::json::Object describe();
// Query optional runtime libraries with the same probes used by lowering.
llvm::Expected<llvm::json::Object> probeDependencies(llvm::StringRef backend);
} // namespace intentdsl::compiler
