#include "intentdsl/Compiler/CAPI.h"
#include "intentdsl/Compiler/Driver.h"
#include "llvm/Support/raw_ostream.h"

using namespace intentdsl::compiler;

struct IntentResult {
  std::string bytes, report;
  explicit IntentResult(llvm::json::Object data, std::string output = {})
      : bytes(std::move(output)) {
    llvm::raw_string_ostream(report) << llvm::json::Value(std::move(data));
  }
};

static IntentResult *fail(llvm::Error e) {
  return new IntentResult(llvm::json::Object{{"error", llvm::toString(std::move(e))}});
}

extern "C" IntentResult *intent_compile(const void *source, size_t length,
                                         const char *request) {
  if (!source || !request)
    return fail(llvm::createStringError("missing source or compilation request"));
  auto parsed = llvm::json::parse(request);
  if (!parsed)
    return fail(parsed.takeError());
  const auto *object = parsed->getAsObject();
  if (!object)
    return fail(llvm::createStringError("expected a compilation request object"));
  CompileOptions opts;
  opts.backend = object->getString("backend").value_or("").str();
  opts.through = object->getString("through").value_or("").str();
  opts.after = object->getString("after").value_or("").str();
  opts.explain = object->getBoolean("explain").value_or(false);
  opts.bytecode = object->getBoolean("bytecode").value_or(false);
  if (const auto *config = object->getObject("configuration"))
    opts.configuration = *config;
  else if (object->get("configuration"))
    return fail(llvm::createStringError("configuration must be an object"));
  auto result = compile(llvm::StringRef(static_cast<const char *>(source), length), opts);
  if (!result)
    return fail(result.takeError());
  return new IntentResult(std::move(result->report), std::move(result->output));
}

extern "C" IntentResult *intent_plan_program(const char *request) {
  auto parsed = llvm::json::parse(request ? request : "");
  if (!parsed)
    return fail(parsed.takeError());
  auto *obj = parsed->getAsObject();
  if (!obj)
    return fail(llvm::createStringError("expected a program request object"));
  auto result = planProgram(*obj);
  if (!result)
    return fail(result.takeError());
  return new IntentResult(std::move(*result));
}

extern "C" IntentResult *intent_describe() { return new IntentResult(describe()); }
extern "C" IntentResult *intent_probe_dependencies(const char *backend) {
  if (!backend || !*backend)
    return fail(llvm::createStringError("missing backend for dependency probes"));
  auto report = probeDependencies(backend);
  if (!report)
    return fail(report.takeError());
  return new IntentResult(std::move(*report));
}
extern "C" const char *intent_report(const IntentResult *result) {
  return result->report.c_str();
}
extern "C" const void *intent_output(const IntentResult *result, size_t *length) {
  *length = result->bytes.size();
  return result->bytes.data();
}
extern "C" void intent_destroy_result(IntentResult *result) { delete result; }
