#pragma once

#include "Printer.h"
#include "../ir/TaskTypes.h"
#include "llvm/Support/Error.h"

namespace intentdsl::rvv_pipeline::native {
using llvm::createStringError;
using std::string;
using std::to_string;
using View = LocalOpView;
using Writer = PrintContext;

// Views and slices use element strides. Private SSA tiles have their own
// compact storage, independent of the strides of the originating view.
inline Type element(Type t) {
  if (auto tile = dyn_cast<TaskType>(t))
    return tile.getElementType();
  return t;
}

inline ArrayRef<int64_t> dims(Type t) {
  if (auto tile = dyn_cast<TaskType>(t))
    return tile.getDims();
  return {};
}

inline bool isTile(Type t) {
  auto tile = dyn_cast<TaskType>(t);
  return tile && tile.getKind() == TaskTypeKind::Value && !dims(t).empty();
}

inline string scalar(Type type) {
  Type t = element(type);
  if (t.isIndex()) return "int64_t";
  if (t.isF16()) return "_Float16";
  if (t.isBF16()) return "uint16_t";
  if (t.isF32()) return "float";
  if (t.isF64()) return "double";
  if (t.isInteger(1)) return "_Bool";
  if (auto i = dyn_cast<IntegerType>(t))
    return string(i.isUnsigned() ? "uint" : "int") + to_string(i.getWidth()) + "_t";
  return {};
}

inline string stride(StringRef name, unsigned i) {
  return name.str() + "_s" + to_string(i);
}
inline string extent(int64_t size) {
  return size < 0 ? "dim" + to_string(-size) : to_string(size);
}
inline string product(ArrayRef<int64_t> shape) {
  if (shape.empty()) return "1";
  SmallVector<string> terms;
  for (auto size : shape)
    terms.push_back(extent(size));
  return "(" + llvm::join(terms, "*") + ")";
}
inline string sizeOf(Type type) { return product(dims(type)); }
inline string declare(Type type, StringRef name) {
  return scalar(type) + " " + name.str() + (isTile(type) ? "[" + sizeOf(type) + "]" : "");
}
inline string lane(Type t, StringRef x, StringRef n) {
  return isTile(t) ? x.str() + "[" + n.str() + "]" : x.str();
}
inline string input(const View &v, unsigned slot, StringRef i = "i") {
  return lane(v.operandType(slot), v.operand(slot), i);
}
inline string dest(const View &v, StringRef i = "i") {
  return lane(v.resultType(0), v.result(0), i);
}
inline void allocate(const View &v, Writer &w) {
  w.line(declare(v.resultType(0), v.result(0)) + ";");
}
inline string loop(StringRef i, const string &n) {
  return "for (int64_t " + i.str() + " = 0; " + i.str() + " < " + n +
         "; ++" + i.str() + ") ";
}
inline void assign(Writer &w, Type type, StringRef dst, StringRef src) {
  if (isTile(type)) {
    w.line("memcpy(" + dst + ", " + src + ", sizeof(" + dst + "));");
  } else {
    w.line(dst + " = " + src + ";");
  }
}
inline void map(const View &v, Writer &w, const string &rhs) {
  auto t = v.resultType(0);
  if (isTile(t)) {
    allocate(v, w);
    w.line(loop("i", sizeOf(t)) + dest(v) + " = " + rhs + ";");
  } else {
    w.line(declare(t, v.result(0)) + " = " + rhs + ";");
  }
}
inline string widen(Type t, const string &x) {
  return element(t).isBF16() ? "intent_bfloat_load(" + x + ")" : x;
}
inline string narrow(Type t, const string &x) {
  return element(t).isBF16() ? "intent_bfloat_store(" + x + ")" :
                              "(" + scalar(t) + ")(" + x + ")";
}

// Project a compact result coordinate into a subset of its axes. This also
// handles broadcasts when one operand is a scalar or a lower-rank value.
inline string coordinate(ArrayRef<int64_t> shape, unsigned axis, StringRef flat) {
  if (shape[axis] == 1) return "0";
  auto index = flat.str();
  if (axis + 1 < shape.size())
    index = "(" + index + " / " + product(shape.drop_front(axis + 1)) + ")";
  if (axis > 0)
    index = "(" + index + " % " + extent(shape[axis]) + ")";
  return index;
}
inline string project(TaskType src, TaskType dst, StringRef flat) {
  if (src.getAxes() == dst.getAxes() && src.getDims() == dst.getDims())
    return flat.str();
  string result = "0";
  for (auto [i, axis] : llvm::enumerate(src.getAxes())) {
    auto found = llvm::find(dst.getAxes(), axis);
    if (found == dst.getAxes().end() || src.getDims()[i] == 1) continue;
    result += " + " + coordinate(dst.getDims(), found - dst.getAxes().begin(), flat) +
              " * " + product(src.getDims().drop_front(i + 1));
  }
  return result;
}
inline string projected(const View &v, unsigned i) {
  auto x = v.operandType(i);
  if (!isTile(x) || !isTile(v.resultType(0))) return input(v, i);
  return input(v, i, project(cast<TaskType>(x), cast<TaskType>(v.resultType(0)), "i"));
}

void registerMath(TerminalPrinter &p);
void registerMemory(TerminalPrinter &p);
void registerMatrix(TerminalPrinter &p);
} // namespace intentdsl::rvv_pipeline::native
