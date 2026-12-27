#include "NativeTask.h"

namespace intentdsl::rvv_pipeline {
using namespace native;

namespace {
llvm::Error kernel(const View &v, PrintPoint at, Writer &w) {
  if (at == PrintPoint::EndBlock) {
    --w.indent;
    w.line("}");
    return llvm::Error::success();
  }
  if (at != PrintPoint::BeginBlock)
    return llvm::Error::success();

  auto args = v.blockArguments();
  auto types = v.attrOfType<ArrayAttr>("view_types");
  auto symbols = v.attrOfType<ArrayAttr>("shape_symbols");
  auto strided = v.attrOfType<DenseI64ArrayAttr>("strided_slots").asArrayRef();
  if (args.size() != types.size() + symbols.size() + 1)
    return createStringError("inconsistent vector task signature");

  auto name = v.attrOfType<FlatSymbolRefAttr>("sym").getValue();
  if (name != "owner_task" && name != "matrix_panel")
    return createStringError("unknown vector task role");
  SmallVector<string> params, strides;
  for (auto [i, attr] : llvm::enumerate(types)) {
    auto type = cast<TypeAttr>(attr).getValue();
    auto view = dyn_cast<TaskType>(type);
    if (scalar(type).empty())
      return createStringError("unsupported RVV task argument type");
    params.push_back(scalar(type) + (view ? " *" : " ") + args[i]);
    if (!view) continue;
    for (auto [d, size] : llvm::enumerate(view.getDims())) {
      string decl = "int64_t " + stride(args[i], d);
      if (llvm::is_contained(strided, int64_t(i)))
        strides.push_back(decl);
    }
  }
  for (size_t i = 0; i < symbols.size(); ++i)
    params.push_back("int64_t " + args[types.size() + i]);
  llvm::append_range(params, strides);

  w.line("static inline void " + name + "_instance(" + llvm::join(params, ", ") + ") {");
  ++w.indent;
  for (size_t i = 0; i < symbols.size(); ++i)
    w.line("const int64_t dim" + to_string(i + 1) + " = " + args[types.size() + i] + ";");
  for (auto [i, attr] : llvm::enumerate(types)) {
    auto shape = dims(cast<TypeAttr>(attr).getValue());
    if (llvm::is_contained(strided, int64_t(i))) continue;
    for (size_t d = 0; d < shape.size(); ++d)
      w.line("const int64_t " + stride(args[i], d) + " = " + product(shape.drop_front(d + 1)) + ";");
  }
  return llvm::Error::success();
}

// Keep iteration inputs separate from results. A yield may swap fields or
// refer to the previous state more than once, including in nested branches.
llvm::Error structured(const View &v, PrintPoint at, Writer &w) {
  const bool branch = v.operation() == TaskIfOp::getOperationName();
  const bool counted = v.operation() == TaskForOp::getOperationName();
  if (at == PrintPoint::Enter) {
    if ((counted && v.numOperands() != v.numResults() + 3) ||
        (!branch && !counted && (!v.numResults() || v.numOperands() != v.numResults())))
      return createStringError("inconsistent loop-carried operands");
    for (unsigned i = 0; i < v.numResults(); ++i) {
      w.line(declare(v.resultType(i), v.result(i)) + ";");
      if (!branch)
        assign(w, v.resultType(i), v.result(i), v.operand(i + (counted ? 3 : 0)));
    }
  }
  if (at == PrintPoint::BeginBlock) {
    if (branch) {
      if (!v.numOperands()) return createStringError("missing branch condition");
      w.line(w.region ? "else {" : "if (" + v.operand(0).str() + ") {");
    } else {
      auto args = v.blockArguments();
      if (args.size() != v.numResults() + unsigned(counted))
        return createStringError("invalid vector loop arguments");
      if (counted)
        w.line("for (int64_t " + args[0] + " = " + v.operand(0) + "; " + args[0] +
               " < " + v.operand(1) + "; " + args[0] + " += " + v.operand(2) + ") {");
      else
        w.line("while (" + v.result(0) + ") {");
    }
    ++w.indent;
    if (!branch) {
      for (unsigned i = 0; i < v.numResults(); ++i) {
        auto arg = v.blockArguments()[i + unsigned(counted)];
        w.line(declare(v.resultType(i), arg) + ";");
        assign(w, v.resultType(i), arg, v.result(i));
      }
    }
  }
  if (at == PrintPoint::EndBlock) {
    if (v.blockYields().size() != v.numResults())
      return createStringError("vector task yield arity mismatch");
    for (unsigned i = 0; i < v.numResults(); ++i)
      assign(w, v.resultType(i), v.result(i), v.blockYields()[i]);
    --w.indent;
    w.line("}");
  }
  return llvm::Error::success();
}
} // namespace

void addTaskRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[TaskKernelOp::getOperationName().str()] = PrintRule::local(kernel);
  for (auto op : {TaskForOp::getOperationName(), TaskIfOp::getOperationName(),
                  TaskWhileOp::getOperationName()})
    rules[op.str()] = PrintRule::local(structured);
  rules[TaskYieldOp::getOperationName().str()] = PrintRule::format("");
  addEnterRule(p, TaskLocalShapeOp::getOperationName(), [](const View &v, Writer &w) {
    const auto id = v.attrOfType<IntegerAttr>("id").getInt();
    w.line("const int64_t " + v.result(0) + " = " + v.operand(0) + ";");
    w.line("const int64_t dim" + to_string(id) + " = " + v.result(0) + ";");
    return llvm::Error::success();
  });
  addEnterRule(p, TaskAssumeOp::getOperationName(), [](const View &v, Writer &w) {
    w.line("if (!(" + v.operand(0) + ")) __builtin_unreachable();");
    return llvm::Error::success();
  });
  registerMemory(p);
  registerMath(p);
  registerMatrix(p);
}
} // namespace intentdsl::rvv_pipeline
