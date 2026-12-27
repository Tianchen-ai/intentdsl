#include "NativeTask.h"

namespace intentdsl::rvv_pipeline::native {
namespace {
// SPDX-License-Identifier: Apache-2.0
// Adapted from Weft (Copyright 2026 Weft contributors),
// Target/Emission/RVVContraction.cpp, scalar-vector outer-product step.
llvm::Error privatePanel(const View &v, Writer &w) {
  auto integer = [&](StringRef key) { return v.attrOfType<IntegerAttr>(key).getInt(); };
  const string m = to_string(integer("m")), n = to_string(integer("n"));
  const string k = to_string(integer("k")), group = "m" + to_string(integer("lmul"));
  const string suffix = "f32" + group, type = "vfloat32" + group + "_t";
  const bool accumulate = v.attrOfType<BoolAttr>("accumulate").getValue();
  const int64_t rows = integer("rows");
  auto address = [&](int64_t row) {
    return v.operand(2).str() + " + (r + " + to_string(row) + ") * " + n + " + col";
  };
  // All lanes carry independent columns. The active width is recomputed for
  // the final strip. No load or horizontal merge spans the row boundary.
  w.line("for (size_t r = 0; r < " + m + "; r += " + to_string(rows) + ") {");
  w.line("    for (size_t col = 0; col < " + n + "; ) {");
  w.line("        size_t vl = __riscv_vsetvl_e32" + group + "(" + n + " - col);");
  for (int64_t i = 0; i < rows; ++i) {
    string init = accumulate ? "__riscv_vle32_v_" + suffix + "(" + address(i) + ", vl)"
                             : "__riscv_vfmv_v_f_" + suffix + "(0.0f, vl)";
    if (v.numOperands() == 4)
      init = "__riscv_vfmul_vf_" + suffix + "(" + init + ", " +
             v.operand(3).str() + "[r + " + to_string(i) + "], vl)";
    w.line("        " + type + " sum" + to_string(i) + " = " + init + ";");
  }
  w.line("        for (size_t z = 0; z < " + k + "; ++z) {");
  w.line("            " + type + " right = __riscv_vle32_v_" + suffix + "(" +
         v.operand(1) + " + z * " + n + " + col, vl);");
  for (int64_t i = 0; i < rows; ++i) {
    string sum = "sum" + to_string(i);
    string x = v.operand(0).str() + "[(r + " + to_string(i) + ") * " + k + " + z]";
    if (v.attrOfType<UnitAttr>("separate_product"))
      w.line("            " + sum + " = __riscv_vfadd_vv_" + suffix + "(" + sum +
             ", __riscv_vfmul_vf_" + suffix + "(right, " + x + ", vl), vl);");
    else
      w.line("            " + sum + " = __riscv_vfmacc_vf_" + suffix + "(" + sum +
             ", " + x + ", right, vl);");
  }
  w.line("        }");
  for (int64_t i = 0; i < rows; ++i)
    w.line("        __riscv_vse32_v_" + suffix + "(" + address(i) + ", sum" +
           to_string(i) + ", vl);");
  w.line("        col += vl;");
  w.line("    }");
  w.line("}");
  return llvm::Error::success();
}

// SPDX-License-Identifier: Apache-2.0
// Adapted from Weft (Copyright 2026 Weft contributors), RVVContraction.cpp
// contract step. The e8/e16/e32 groups have the same active lane count.
llvm::Error wideningProducts(const View &v, Writer &w) {
  const int64_t group = v.attrOfType<IntegerAttr>("lmul").getInt();
  const string m = "m" + to_string(group);
  const string narrow = group == 1 ? "mf2" : "m" + to_string(group / 2);
  const string byte = group == 4 ? "m1" : "mf" + to_string(4 / group);
  const string width = sizeOf(v.resultType(0));
  const string depth = to_string(v.attrOfType<IntegerAttr>("depth").getInt());
  const string a = v.operand(0).str(), b = v.operand(1).str();
  for (unsigned i = 0; i < v.numResults(); ++i)
    w.line(declare(v.resultType(i), v.result(i)) + ";");
  w.line("for (size_t col = 0; col < " + width + "; ) {");
  w.line("    const size_t vl = __riscv_vsetvl_e32" + m + "(" + width + " - col);");
  for (unsigned i = 0; i < v.numResults(); ++i)
    w.line("    vint32" + m + "_t acc" + to_string(i) + " = __riscv_vle32_v_i32" +
           m + "(" + v.operand(2) + " + col, vl);");
  w.line("    for (int64_t k = 0; k < " + depth + "; ++k) {");
  w.line("        const int8_t *p = " + b + " + k * " + stride(b, 0) +
         " + col * " + stride(b, 1) + ";");
  w.line("        vint8" + byte + "_t bytes = " + stride(b, 1) +
         " == 1 ? __riscv_vle8_v_i8" + byte + "(p, vl) : __riscv_vlse8_v_i8" +
         byte + "(p, " + stride(b, 1) + ", vl);");
  w.line("        vint16" + narrow + "_t y = __riscv_vsext_vf2_i16" + narrow + "(bytes, vl);");
  for (unsigned i = 0; i < v.numResults(); ++i) {
    string acc = "acc" + to_string(i);
    w.line("        " + acc + " = __riscv_vwmacc_vx_i32" + m + "(" + acc +
           ", (int16_t)" + a + "[" + v.operand(3 + i) + " * " + stride(a, 0) +
           " + k * " + stride(a, 1) + "], y, vl);");
  }
  w.line("    }");
  for (unsigned i = 0; i < v.numResults(); ++i)
    w.line("    __riscv_vse32_v_i32" + m + "(" + v.result(i) + " + col, acc" +
           to_string(i) + ", vl);");
  w.line("    col += vl;");
  w.line("}");
  return llvm::Error::success();
}

// SPDX-License-Identifier: Apache-2.0
// Adapted from Weft (Copyright 2026 Weft contributors), RVVContraction.cpp
// compileRVVStreamContractStep. Here the RHS replica map comes from a
// contiguous tuple instead of a separately materialized transpose.
static llvm::Error streamProducts(const View &v, Writer &w, unsigned panels,
                                  unsigned rows, unsigned block) {
  const auto depth = to_string(v.attrOfType<IntegerAttr>("depth").getInt());
  const auto group = v.attrOfType<IntegerAttr>("lmul").getInt();
  const string narrow = group == 1 ? "mf2" : "m" + to_string(group / 2);
  const string wide = "m" + to_string(group);
  const string half = "f16" + narrow, fp = "f32" + wide;
  const unsigned cols = cast<TaskType>(v.resultType(0)).getDims().front();
  const string tuple = "x" + to_string(cols);
  auto acc = [&](unsigned p, unsigned r, unsigned j) {
    return "sum" + to_string((p * block + r) * cols + j);
  };
  for (unsigned i = 0; i < v.numResults(); ++i)
    w.line(declare(v.resultType(i), v.result(i)) + ";");
  for (unsigned first = 0; first < rows; first += block) {
    w.line("{");
    w.line("    const size_t capacity = __riscv_vsetvlmax_e32" + wide + "();");
    w.line("    const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, 1);");
    for (unsigned i = 0; i < panels * block * cols; ++i)
      w.line("    vfloat32" + wide + "_t sum" + to_string(i) +
             " = __riscv_vfmv_v_f_" + fp + "(0.0f, capacity);");
    w.line("    for (size_t k = 0; k < " + depth + "; k += capacity) {");
    w.line("        const size_t vl = " + depth + " - k < capacity ? " + depth + " - k : capacity;");
    for (unsigned r = 0; r < block; ++r)
      w.line("        vfloat16" + narrow + "_t x" + to_string(r) + " = __riscv_vle16_v_" +
             half + "(" + v.operand(0) + " + " + v.operand(2 + first + r) + " * " +
             stride(v.operand(0), 0) + " + k, vl);");
    for (unsigned p = 0; p < panels; ++p) {
      auto rhs = v.operand(2 + rows + p);
      const string base = rhs.str() + " + k * " + to_string(cols) + " + " + v.operand(1).str();
      w.line("        {");
      if (cols > 1)
        w.line("            vfloat16" + narrow + tuple + "_t parts = __riscv_vlseg" +
               to_string(cols) + "e16_v_" + half + tuple + "(" + base + ", vl);");
      for (unsigned j = 0; j < cols; ++j) {
        string y = "y" + to_string(j);
        string load = cols == 1 ? "__riscv_vle16_v_" + half + "(" + base + ", vl)"
                      : "__riscv_vget_v_" + half + tuple + "_" + half +
                        "(parts, " + to_string(j) + ")";
        w.line("            vfloat16" + narrow + "_t " + y + " = " + load + ";");
        for (unsigned r = 0; r < block; ++r) {
          string z = acc(p, r, j);
          // A final partial tuple must leave every inactive sum intact.
          w.line("            " + z + " = __riscv_vfwmacc_vv_" + fp +
                 "_tu(" + z + ", x" + to_string(r) + ", " + y + ", vl);");
        }
      }
      w.line("        }");
    }
    w.line("    }");
    for (unsigned p = 0; p < panels; ++p)
      for (unsigned r = 0; r < block; ++r)
        for (unsigned j = 0; j < cols; ++j)
          w.line("    " + v.result(p * rows + first + r) + "[" + to_string(j) +
                 "] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_" + fp +
                 "_f32m1(" + acc(p, r, j) + ", seed, capacity));");
    w.line("}");
  }
  return llvm::Error::success();
}

llvm::Error registerProducts(const View &v, Writer &w) {
  // The verifier has checked the rectangular packet shape. The native
  // implementation keeps the accumulators live for the complete K loop.
  unsigned panels = 0;
  for (unsigned i = v.numOperands(); i > 2; --i) {
    auto ty = dyn_cast<TaskType>(v.operandType(i - 1));
    if (!ty || ty.getKind() != TaskTypeKind::View) break;
    ++panels;
  }
  const unsigned rows = v.numOperands() - panels - 2;
  if (!panels || !rows || rows * panels != v.numResults())
    return createStringError("invalid register product panel geometry");
  if (auto block = v.attrOfType<IntegerAttr>("stream_rows").getInt())
    return streamProducts(v, w, panels, rows, block);
  const string width = sizeOf(v.resultType(0));
  const string kCount = to_string(v.attrOfType<IntegerAttr>("depth").getInt());
  const bool widening = v.attrOfType<BoolAttr>("widening_fma").getValue();
  const bool join = v.attrOfType<BoolAttr>("join_panels").getValue();
  const unsigned vectors = join ? 1 : panels;
  const string vectorType = widening ? "vfloat16mf2_t" : "vfloat32m1_t";
  const string load = widening ? "__riscv_vle16_v_f16mf2" : "intent_widen_half_packet";
  const string scalarType = widening ? "_Float16" : "float";
  const string update = widening ? "__riscv_vfwmacc_vf_f32m1" : "__riscv_vfmacc_vf_f32m1";
  for (unsigned i = 0; i < v.numResults(); ++i)
    w.line(declare(v.resultType(i), v.result(i)) + ";");
  w.line("for (size_t lane = 0; lane < " + width + "; ) {");
  if (join) {
    w.line("    const size_t half_capacity = __riscv_vsetvlmax_e32m1() / 2;");
    w.line("    const size_t vl = (" + width + " - lane < half_capacity) ? " +
           width + " - lane : half_capacity;");
  } else {
    w.line("    const size_t vl = __riscv_vsetvl_e32m1(" + width + " - lane);");
  }
  const string active = join ? "2 * vl" : "vl";
  for (unsigned i = 0; i < vectors * rows; ++i)
    w.line("    vfloat32m1_t acc" + to_string(i) + " = __riscv_vfmv_v_f_f32m1(0.0f, " + active + ");");
  w.line("    for (int64_t k = 0; k < " + kCount + "; ++k) {");
  for (unsigned p = 0; p < panels; ++p) {
    auto name = v.operand(2 + rows + p);
    w.line("        " + vectorType + " panel" + to_string(p) +
           " = " + load + "(" + name + " + k * " + stride(name, 0) +
           " + " + v.operand(1) + " + lane, vl);");
  }
  if (join)
    w.line("        panel0 = __riscv_vslideup_vx_f16mf2_tu(panel0, panel1, vl, 2 * vl);");
  auto x = v.operand(0);
  for (unsigned r = 0; r < rows; ++r) {
    string lhs = "x" + to_string(r);
    w.line("        const " + scalarType + " " + lhs + " = (" + scalarType + ")" + x + "[" +
           v.operand(2 + r) + " * " + stride(x, 0) + " + k * " + stride(x, 1) + "];");
    for (unsigned p = 0; p < vectors; ++p) {
      string sum = "acc" + to_string(p * rows + r);
      w.line("        " + sum + " = " + update + "(" + sum +
             ", " + lhs + ", panel" + to_string(p) + ", " + active + ");");
    }
  }
  w.line("    }");
  for (unsigned i = 0; i < vectors * rows; ++i) {
    w.line("    __riscv_vse32_v_f32m1(" + v.result(i) + " + lane, acc" + to_string(i) + ", vl);");
    if (join)
      w.line("    __riscv_vse32_v_f32m1(" + v.result(i + rows) +
             " + lane, __riscv_vslidedown_vx_f32m1(acc" + to_string(i) + ", vl, vl), vl);");
  }
  w.line("    lane += vl;");
  w.line("}");
  return llvm::Error::success();
}

// Both operand layouts have already been realized by the CPU panel builder.
// Lower the typed contraction's reduction axis, not the enclosing function.
llvm::Error contract(const View &v, Writer &w) {
  if (v.numOperands() != 2 || !isTile(v.resultType(0)))
    return createStringError("expected a vector panel product");
  auto a = dyn_cast<TaskType>(v.operandType(0));
  auto b = dyn_cast<TaskType>(v.operandType(1));
  auto c = cast<TaskType>(v.resultType(0));
  auto axes = v.attrOfType<DenseI64ArrayAttr>("over").asArrayRef();
  if (!a || !b || axes.size() != 1)
    return createStringError("expected two panels and one contraction axis");
  auto ia = llvm::find(a.getAxes(), axes.front()), ib = llvm::find(b.getAxes(), axes.front());
  if (ia == a.getAxes().end() || ib == b.getAxes().end())
    return createStringError("missing shared reduction axis");
  unsigned ka = ia - a.getAxes().begin(), kb = ib - b.getAxes().begin();
  if (a.getDims()[ka] != b.getDims()[kb])
    return createStringError("unequal reduction extents");
  const auto k = extent(a.getDims()[ka]);
  allocate(v, w);
  if (a.getDims().size() == 2 && b.getDims().size() == 2 && ka == 1 && kb == 0 &&
      c.getAxes().size() == 2 && c.getAxes()[0] == a.getAxes()[0] &&
      c.getAxes()[1] == b.getAxes()[1] && element(a).isF32() &&
      element(b).isF32() && element(c).isF32()) {
    auto m = extent(c.getDims()[0]), n = extent(c.getDims()[1]);
    w.line(loop("r", m) + "{");
    w.line("    for (int64_t col = 0; col < " + n + "; ) {");
    w.line("        size_t vl = __riscv_vsetvl_e32m1(" + n + " - col);");
    w.line("        vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);");
    w.line("        " + loop("k", k) + "{");
    w.line("            vfloat32m1_t rhs = __riscv_vle32_v_f32m1(" + v.operand(1) +
           " + k * " + n + " + col, vl);");
    w.line("            acc = __riscv_vfmacc_vf_f32m1(acc, " + v.operand(0) +
           "[r * " + k + " + k], rhs, vl);");
    w.line("        }");
    w.line("        __riscv_vse32_v_f32m1(" + v.result(0) + " + r * " + n + " + col, acc, vl);");
    w.line("        col += vl;");
    w.line("    }");
    w.line("}");
  } else {
    auto read = [&](TaskType t, unsigned slot, unsigned d) {
      return widen(t, input(v, slot, project(t, c, "i") + " + k * " +
                            product(t.getDims().drop_front(d + 1))));
    };
    const auto acc = scalar(v.attrOfType<TypeAttr>("acc_type").getValue());
    w.line(loop("i", sizeOf(c)) + "{");
    w.line("    " + acc + " sum = 0;");
    w.line("    " + loop("k", k) + "sum += (" + acc + ")" + read(a, 0, ka) +
           " * (" + acc + ")" + read(b, 1, kb) + ";");
    w.line("    " + dest(v) + " = " + narrow(c, "sum") + ";");
    w.line("}");
  }
  return llvm::Error::success();
}
} // namespace

void registerMatrix(TerminalPrinter &p) {
  addEnterRule(p, TaskPanelMatmulOp::getOperationName(), privatePanel);
  addEnterRule(p, TaskWideningProductsOp::getOperationName(), wideningProducts);
  addEnterRule(p, TaskRegisterProductsOp::getOperationName(), registerProducts);
  addEnterRule(p, TaskContractOp::getOperationName(), contract);
}
} // namespace intentdsl::rvv_pipeline::native
