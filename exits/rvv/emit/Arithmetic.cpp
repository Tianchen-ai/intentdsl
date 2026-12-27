#include "NativeTask.h"
#include <cmath>

namespace intentdsl::rvv_pipeline::native {
namespace {
llvm::Error constant(const View &v, Writer &w) {
  auto value = v.attr("value");
  string literal;
  if (auto f = dyn_cast<FloatAttr>(value)) {
    const APFloat &fp = f.getValue();
    if (fp.isNaN())
      literal = "NAN";
    else if (fp.isInfinity())
      literal = fp.isNegative() ? "-INFINITY" : "INFINITY";
    else {
      char buffer[128];
      fp.convertToHexString(buffer, 0, false, APFloat::rmNearestTiesToEven);
      literal = buffer;
    }
  } else if (auto i = dyn_cast<IntegerAttr>(value)) {
    literal = to_string(i.getValue().getZExtValue()) + "ULL";
  } else {
    return createStringError("invalid vector constant");
  }
  map(v, w, narrow(v.resultType(0), literal));
  return llvm::Error::success();
}

llvm::Error convert(const View &v, Writer &w) {
  auto kind = v.attrOfType<StringAttr>("op_kind").getValue();
  Type in = v.operandType(0), out = v.resultType(0);
  string x = input(v, 0);
  if (kind == "bitcast")
    map(v, w, "INTENT_BITS(" + scalar(out) + ", " + x + ")");
  else
    map(v, w, narrow(out, widen(in, x)));
  return llvm::Error::success();
}

llvm::Error expU10(const View &v, Writer &w) {
  if (auto err = w.requireSource("exits/rvv::exp-u10"))
    return err;
  allocate(v, w);
  auto group = v.attrOfType<IntegerAttr>("lmul").getInt();
  w.line("intent_expf_u10_m" + to_string(group) + "(" + v.operand(0).str() + ", " +
         v.result(0).str() + ", " + sizeOf(v.resultType(0)) + ");");
  return llvm::Error::success();
}

llvm::Error unary(const View &v, Writer &w) {
  auto kind = v.attrOfType<StringAttr>("kind").getValue();
  auto type = v.resultType(0);
  string x = widen(v.operandType(0), input(v, 0)), rhs;
  string suffix = element(type).isF64() ? "" : "f";
  if (kind == "neg") rhs = "-(" + x + ")";
  else if (kind == "rsqrt") rhs = "1.0" + suffix + " / sqrt" + suffix + "(" + x + ")";
  else if (kind == "abs" && isa<IntegerType>(element(type)))
    rhs = "(" + x + " < 0 ? -" + x + " : " + x + ")";
  else if (kind == "exp" || kind == "exp2" || kind == "sqrt" || kind == "log" ||
           kind == "floor" || kind == "abs")
    rhs = (kind == "abs" ? "fabs" : kind.str()) + suffix + "(" + x + ")";
  else
    return createStringError("unsupported vector unary operation " + kind);
  map(v, w, narrow(type, rhs));
  return llvm::Error::success();
}

string arithmetic(StringRef kind, Type type, const string &a, const string &b) {
  string op = llvm::StringSwitch<string>(kind)
      .Case("add", "+").Case("sub", "-").Case("mul", "*").Case("div", "/")
      .Cases("rem", "mod", "%").Case("and", "&").Case("or", "|").Case("xor", "^")
      .Case("shl", "<<").Case("shr", ">>").Default("");
  if (!op.empty()) {
    if (op == "%" && isa<FloatType>(type))
      return string(type.isF64() ? "fmod(" : "fmodf(") + a + ", " + b + ")";
    return "(" + a + " " + op + " " + b + ")";
  }
  bool max = kind == "max" || kind == "maximum";
  if (!max && kind != "min" && kind != "minimum") return "";
  if (isa<FloatType>(type)) {
    string call = string(max ? "fmax" : "fmin") + (type.isF64() ? "" : "f") +
                  "(" + a + ", " + b + ")";
    if (kind == "maximum" || kind == "minimum")
      call = "(isnan(" + a + ") || isnan(" + b + ") ? NAN : " + call + ")";
    return call;
  }
  return "(" + a + (max ? " > " : " < ") + b + " ? " + a + " : " + b + ")";
}

// The vector strip consumes the actual vl returned by the ISA. Changes in
// VLEN and partial final strips need no padding, out-of-range load or store.
bool vectorBinary(const View &v, Writer &w, StringRef kind) {
  auto type = v.resultType(0);
  if (!isTile(type) || !element(type).isF32() ||
      v.operandType(0) != type || v.operandType(1) != type)
    return false;
  auto intrinsic = llvm::StringSwitch<StringRef>(kind)
      .Case("add", "vfadd").Case("sub", "vfsub").Case("mul", "vfmul")
      .Case("div", "vfdiv").Default("");
  if (intrinsic.empty()) return false;
  allocate(v, w);
  string count = sizeOf(type);
  // A static packet is one SSA expression. Re-entering a variable-length
  // strip for every binary operation otherwise forces intermediate stores
  // between the multiply and the addition in a vector carry.
  auto shape = dims(type);
  if (shape.size() == 1 && shape[0] >= 4 && shape[0] <= 32 &&
      llvm::isPowerOf2_64(shape[0])) {
    w.line("{");
    ++w.indent;
    w.line("typedef float packet __attribute__((vector_size(" + count + " * sizeof(float))));");
    w.line("packet a, b;");
    w.line("memcpy(&a, " + v.operand(0) + ", sizeof(a));");
    w.line("memcpy(&b, " + v.operand(1) + ", sizeof(b));");
    string op = kind == "add" ? "+" : kind == "sub" ? "-" : kind == "mul" ? "*" : "/";
    w.line("packet out = a " + op + " b;");
    w.line("memcpy(" + v.result(0) + ", &out, sizeof(out));");
    --w.indent;
    w.line("}");
    return true;
  }
  w.line("for (size_t i = 0; i < " + count + "; ) {");
  ++w.indent;
  w.line("size_t vl = __riscv_vsetvl_e32m1(" + count + " - i);");
  w.line("vfloat32m1_t a = __riscv_vle32_v_f32m1(" + v.operand(0) + " + i, vl);");
  w.line("vfloat32m1_t b = __riscv_vle32_v_f32m1(" + v.operand(1) + " + i, vl);");
  w.line("__riscv_vse32_v_f32m1(" + v.result(0) + " + i, __riscv_" + intrinsic +
         "_vv_f32m1(a, b, vl), vl);");
  w.line("i += vl;");
  --w.indent;
  w.line("}");
  return true;
}

llvm::Error binary(const View &v, Writer &w) {
  auto kind = v.attrOfType<StringAttr>("kind").getValue();
  if (vectorBinary(v, w, kind)) return llvm::Error::success();
  auto type = v.resultType(0);
  string expr = arithmetic(kind, element(type),
                           widen(v.operandType(0), projected(v, 0)),
                           widen(v.operandType(1), projected(v, 1)));
  if (expr.empty()) return createStringError("unhandled RVV arithmetic " + kind);
  map(v, w, narrow(type, expr));
  return llvm::Error::success();
}

llvm::Error compare(const View &v, Writer &w) {
  auto pred = v.attrOfType<StringAttr>("predicate").getValue();
  const bool unordered = pred.starts_with("u");
  auto op = llvm::StringSwitch<StringRef>(pred)
       .Case("eq", "==").Case("ne", "!=").Cases("lt", "ult", "<")
       .Cases("le", "ule", "<=").Cases("gt", "ugt", ">")
       .Cases("ge", "uge", ">=").Default("");
  auto type = element(v.operandType(0));
  string a = widen(type, projected(v, 0)), b = widen(type, projected(v, 1));
  string nan = "(isnan(" + a + ") || isnan(" + b + "))";
  if (pred == "uno") {
    map(v, w, nan);
    return llvm::Error::success();
  }
  if (op.empty()) return createStringError("unknown RVV predicate " + pred);
  if (unordered && isa<IntegerType>(type)) {
    string u = "(uint" + to_string(type.getIntOrFloatBitWidth()) + "_t)";
    a = u + a;
    b = u + b;
  }
  string expr = "(" + a + " " + op.str() + " " + b + ")";
  if (unordered && isa<FloatType>(type))
    expr = "(" + nan + " || " + expr + ")";
  map(v, w, expr);
  return llvm::Error::success();
}

llvm::Error fusedProduct(const View &v, Writer &w) {
  Type type = v.resultType(0);
  auto shape = dims(type);
  if (shape.size() != 1 || !element(type).isF32() || shape.front() <= 0)
    return createStringError("expected a one-dimensional f32 multiply-add packet");
  allocate(v, w);
  // An explicit fused operation retains its own rounding even when
  // implicit contraction is disabled for the rest of the translation unit.
  if (llvm::isPowerOf2_64(shape.front()) && shape.front() <= 32) {
    w.line("{");
    ++w.indent;
    w.line("typedef float packet __attribute__((vector_size(" + sizeOf(type) + " * sizeof(float))));");
    w.line("packet a, b, c;");
    w.line("memcpy(&a, " + v.operand(0) + ", sizeof(a));");
    w.line("memcpy(&b, " + v.operand(1) + ", sizeof(b));");
    w.line("memcpy(&c, " + v.operand(2) + ", sizeof(c));");
    w.line("#if __has_builtin(__builtin_elementwise_fma)");
    w.line("packet out = __builtin_elementwise_fma(a, b, c);");
    w.line("#else");
    w.line("packet out;");
    w.line(loop("i", sizeOf(type)) + "out[i] = fmaf(a[i], b[i], c[i]);");
    w.line("#endif");
    w.line("memcpy(" + v.result(0) + ", &out, sizeof(out));");
    --w.indent;
    w.line("}");
  } else {
    w.line(loop("i",sizeOf(type)) + dest(v) + " = fmaf(" + input(v,0) +
           ", " + input(v,1) + ", " + input(v,2) + ");");
  }
  return llvm::Error::success();
}

llvm::Error reduction(const View &v, Writer &w) {
  auto shape = dims(v.operandType(0));
  int64_t axis = v.attrOfType<IntegerAttr>("axis").getInt();
  if (axis < 0 || unsigned(axis) >= shape.size() || shape[axis] <= 0)
    return createStringError("RVV reduction needs a nonempty fixed reduction axis");
  auto t = v.resultType(0);
  auto kind = v.attrOfType<StringAttr>("kind").getValue();
  string width = extent(shape[axis]), step = product(shape.drop_front(axis + 1));
  allocate(v, w);
  if (v.attr("rvv.reassociate") && kind == "add" && shape.size() == 1 &&
      t.isF32() && element(v.operandType(0)).isF32()) {
    w.line("{");
    ++w.indent;
    w.line("vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, 1);");
    w.line("for (size_t pos = 0; pos < " + width + "; ) {");
    w.line("  size_t vl = __riscv_vsetvl_e32m1(" + width + " - pos);");
    w.line("  vfloat32m1_t x = __riscv_vle32_v_f32m1(" + v.operand(0) + " + pos, vl);");
    w.line("  sum = __riscv_vfredusum_vs_f32m1_f32m1(x, sum, vl);");
    w.line("  pos += vl;");
    w.line("}");
    w.line(dest(v) + " = __riscv_vfmv_f_s_f32m1_f32(sum);");
    --w.indent;
    w.line("}");
    return llvm::Error::success();
  }
  w.line(loop("i", sizeOf(t)) + "{");
  ++w.indent;
  w.line("int64_t offset = (i / " + step + ") * (" + width + " * " + step + ") + i % " + step + ";");
  string x = input(v, 0, "offset + j * " + step);
  string acc = arithmetic(kind, element(t), widen(t, dest(v)), widen(v.operandType(0), x));
  if (acc.empty()) return createStringError("unsupported reduction " + kind);
  w.line(dest(v) + " = " + input(v, 0, "offset") + ";");
  w.line("for (int64_t j = 1; j < " + width + "; ++j) " + dest(v) + " = " + narrow(t, acc) + ";");
  --w.indent;
  w.line("}");
  return llvm::Error::success();
}
} // namespace

void registerMath(TerminalPrinter &p) {
  addEnterRule(p, TaskConstOp::getOperationName(), constant);
  addEnterRule(p, TaskUnaryOp::getOperationName(), unary);
  addEnterRule(p, TaskExpU10Op::getOperationName(), expU10);
  addEnterRule(p, TaskBinaryOp::getOperationName(), binary);
  addEnterRule(p, TaskFmaOp::getOperationName(), fusedProduct);
  addEnterRule(p, TaskCompareOp::getOperationName(), compare);
  addEnterRule(p, TaskCastOp::getOperationName(), convert);
  addEnterRule(p, TaskReduceOp::getOperationName(), reduction);
  addEnterRule(p, TaskNewOp::getOperationName(), [](const View &v, Writer &w) {
    map(v, w, v.operand(0).str());
    return llvm::Error::success();
  });
  addEnterRule(p, TaskSelectOp::getOperationName(), [](const View &v, Writer &w) {
    map(v, w, "(" + projected(v, 0) + " ? " + projected(v, 1) + " : " + projected(v, 2) + ")");
    return llvm::Error::success();
  });
  addEnterRule(p, TaskIotaOp::getOperationName(), [](const View &v, Writer &w) {
    map(v, w, "i + " + to_string(v.attrOfType<IntegerAttr>("start").getInt()));
    return llvm::Error::success();
  });
  addEnterRule(p, TaskDynamicIotaOp::getOperationName(), [](const View &v, Writer &w) {
    map(v, w, "i");
    return llvm::Error::success();
  });
}
} // namespace intentdsl::rvv_pipeline::native
