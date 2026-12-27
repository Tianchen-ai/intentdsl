#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "Printer.h"
#include "llvm/Support/JSON.h"

namespace intentdsl::rvv_pipeline {
TerminalPrinter rvvTerminalPrinter() {
  TerminalPrinter p;
  intentdsl::cpu::registerHostCalls(p);
  p.forbidCodeStringAttrs = true;

  const std::initializer_list<llvm::StringRef> denormModes = {
      "ieee",
      "preserve-sign",
      "positive-zero",
      "dynamic",
      "ieee,ieee",
      "ieee,preserve-sign",
      "ieee,positive-zero",
      "ieee,dynamic",
      "preserve-sign,ieee",
      "preserve-sign,preserve-sign",
      "preserve-sign,positive-zero",
      "preserve-sign,dynamic",
      "positive-zero,ieee",
      "positive-zero,preserve-sign",
      "positive-zero,positive-zero",
      "positive-zero,dynamic",
      "dynamic,ieee",
      "dynamic,preserve-sign",
      "dynamic,positive-zero",
      "dynamic,dynamic"};
  for (llvm::StringRef fpOp :
       {MatrixProgramOp::getOperationName(), arith::AddFOp::getOperationName(), arith::SubFOp::getOperationName(), arith::MulFOp::getOperationName(),
        arith::DivFOp::getOperationName(), arith::ExtFOp::getOperationName(), arith::TruncFOp::getOperationName(), arith::MinimumFOp::getOperationName(),
        arith::MaximumFOp::getOperationName(), arith::MinNumFOp::getOperationName(), arith::MaxNumFOp::getOperationName(), math::ExpOp::getOperationName(),
        math::Exp2Op::getOperationName(), math::LogOp::getOperationName()}) {
    p.allowEnumStringAttr(fpOp, "denormal-fp-math", denormModes);
  }

  p.allowEnumStringAttr(TaskKernelOp::getOperationName(), "arg_access",
                        {"none", "read", "write", "readwrite"});
  p.allowEnumStringAttr(TaskSliceOp::getOperationName(), "selectors", {"all", "index"});
  p.allowEnumStringAttr(
      TaskUnaryOp::getOperationName(), "kind",
      {"exp", "exp2", "log", "sqrt", "rsqrt", "abs", "neg", "floor"});
  p.allowEnumStringAttr(TaskBinaryOp::getOperationName(), "kind",
                        {"add", "sub", "mul", "div", "mod", "rem", "max", "min",
                         "maximum", "minimum", "and", "or", "xor", "shl",
                         "shr"});
  p.allowEnumStringAttr(
      TaskCompareOp::getOperationName(), "predicate",
      {"eq", "ne", "lt", "le", "gt", "ge", "ult", "ule", "ugt", "uge", "uno"});
  p.allowEnumStringAttr(TaskCastOp::getOperationName(), "op_kind",
                        {"cast", "bitcast", "widen"});
  p.allowEnumStringAttr(
      TaskReduceOp::getOperationName(), "kind",
      {"add", "max", "min", "maximum", "minimum", "and", "or", "xor"});
  p.allowEnumStringAttr(
      TaskPtrAtomic::getOperationName(), "kind",
      {"load", "store", "add", "max", "min", "and", "or", "xor", "xchg",
       "cas"});
  p.allowEnumStringAttr(
      TaskPtrAtomic::getOperationName(), "ordering",
      {"relaxed", "acquire", "release", "acq_rel", "seq_cst"});
  p.allowEnumStringAttr(TaskAtomicRmwOp::getOperationName(), "kind",
                        {"add", "max", "min", "and", "or", "xor", "xchg"});
  p.allowEnumStringAttr(
      TaskAtomicRmwOp::getOperationName(), "ordering",
      {"relaxed", "acquire", "release", "acq_rel", "seq_cst"});
  p.allowEnumStringAttr(TaskContractOp::getOperationName(), "kind",
                        {"outer_contract", "contract"});
  p.allowEnumStringAttr(TaskContractOp::getOperationName(), "engine",
                        {"auto", "vector"});
  p.allowEnumStringAttr(TaskExtractOp::getOperationName(), "selector",
                        {"index", "gather"});
  p.allowEnumStringAttr(TaskLookupOp::getOperationName(), "bounds",
                        {"in_bounds", "exact", "clamp", "masked", "unchecked"});

  p.allowEnumStringAttr(HostFnOp::getOperationName(), "quant_formats", {"mxfp4"});
  p.allowEnumStringAttr(HostAllocOp::getOperationName(), "placement",
                        {"tls"});
  p.allowEnumStringAttr(HostOmpForOp::getOperationName(), "schedule",
                        {"static", "dynamic"});

  auto &rules = p.operations;
  // Declarative container & structural rules.
  rules[ModuleOp::getOperationName().str()] = PrintRule::format("");
  rules[func::FuncOp::getOperationName().str()] = PrintRule::format("");
  rules[func::ReturnOp::getOperationName().str()] = PrintRule::format("");
  rules[EndOp::getOperationName().str()] = PrintRule::format("");

  auto programRule = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginRegion) {
          c.file = c.region == 0 ? "task.c" : "host.c";
          c.indent = 0;
          if (c.region == 0) {
            auto header = c.source("native");
            if (!header)
              return header.takeError();
            c.line(*header);
          }
        }
        return llvm::Error::success();
      });
  rules[MatrixProgramOp::getOperationName().str()] = programRule;
  rules[OwnerProgramOp::getOperationName().str()] = programRule;

  addTaskRules(p);
  addHostScalarRules(p);
  addHostControlRules(p);
  addHostMemoryRules(p);
  addHostEntryRules(p);

  p.package = [](DictionaryAttr attrs,
                 const std::map<std::string, std::string> &files,
                 llvm::raw_pwrite_stream &out) -> llvm::Error {
    auto pkgAttr = attrs.getAs<StringAttr>("rvv_host.package");
    if (!pkgAttr)
      return llvm::createStringError("missing rvv_host.package attribute");
    auto parsed = llvm::json::parse(pkgAttr.getValue());
    if (!parsed)
      return parsed.takeError();
    auto *obj = parsed->getAsObject();
    std::string support;
    for (auto &[name, content] : files)
      if (llvm::StringRef(name).starts_with("support/"))
        support += content + "\n";
    (*obj)["source"] = support + files.at("task.c");
    (*obj)["host"] = files.at("host.c");
    (*obj)["backend"] = "rvv";
    (*obj)["device_kind"] = "cpu";
    (*obj)["source_language"] = "c+rvv";
    (*obj)["returns_status"] = true;
    out << llvm::json::Value(std::move(*obj));
    return llvm::Error::success();
  };

  return p;
}

} // namespace intentdsl::rvv_pipeline
