#include "NativeTask.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"

namespace intentdsl::rvv_pipeline::native {
namespace {
string atOffset(ArrayRef<int64_t> shape, StringRef view, StringRef i) {
  string index = "0";
  for (unsigned d = 0; d < shape.size(); ++d)
    index += " + " + coordinate(shape, d, i) + " * " + stride(view, d);
  return index;
}

// A slice removes indexed dimensions. A subview preserves rank and changes
// just the origin and extents. Do not assume the original view was dense.
llvm::Error slice(const View &v, Writer &w) {
  const bool admit = v.attrOfType<BoolAttr>("admit").getValue();
  const auto selectors = v.attrOfType<ArrayAttr>("selectors");
  const auto source = v.operand(0);
  const auto base = dims(v.operandType(0));
  auto result = v.resultType(0);
  string name = v.result(0).str();
  string ptr = admit ? name + "_base" : name;
  string offset = "0";
  unsigned index = 1, axis = 0;
  if (selectors && selectors.size() != base.size())
    return createStringError("unexpected slice selector count");
  for (size_t i = 0; i < base.size(); ++i) {
    const bool keep = !selectors || cast<StringAttr>(selectors[i]).getValue() == "all";
    if (!keep || !selectors) {
      if (index >= v.numOperands())
        return createStringError("missing slice coordinate");
      offset += " + " + v.operand(index++).str() + " * " + stride(source, i);
    }
    if (keep)
      w.line("const int64_t " + stride(ptr, axis++) + " = " + stride(source, i) + ";");
  }
  if (axis != dims(result).size())
    return createStringError("inconsistent slice rank");
  w.line(scalar(v.operandType(0)) + " *" + ptr + " = " + source + " + (" + offset + ");");
  if (admit)
    map(v, w, ptr + "[" + atOffset(dims(result), ptr, "i") + "]");
  return llvm::Error::success();
}

llvm::Error commit(const View &v, Writer &w) {
  auto shape = dims(v.operandType(1));
  auto dst = v.operand(1);
  string index = atOffset(shape, dst, "i");
  string prefix = shape.empty() ? "" : loop("i", product(shape));
  w.line(prefix + dst + "[" + index + "] = " + input(v, 0) + ";");
  return llvm::Error::success();
}

llvm::Error reshape(const View &v, Writer &w) {
  auto order = v.attrOfType<DenseI64ArrayAttr>("order").asArrayRef();
  Type type = v.operandType(0);
  if (!isTile(type) || !isTile(v.resultType(0))) {
    map(v, w, input(v, 0, "0"));
    return llvm::Error::success();
  }
  auto src = cast<TaskType>(type);
  if (order.empty() || order == src.getAxes()) {
    // A change of axis labels without reordering is a view of the same SSA data.
    w.line(scalar(type) + " *" + v.result(0) + " = " + v.operand(0) + ";");
    return llvm::Error::success();
  }
  SmallVector<int64_t> shape;
  for (auto id : order) {
    auto it = llvm::find(src.getAxes(), id);
    if (it == src.getAxes().end())
      return createStringError("axis not present in reshaped operand");
    shape.push_back(src.getDims()[it - src.getAxes().begin()]);
  }
  auto permuted = TaskType::getValue(type.getContext(), src.getElementType(), shape, order);
  map(v, w, input(v, 0, project(src, permuted, "i")));
  return llvm::Error::success();
}

// A panel row keeps every column. Its first lane is at row * columns,
// including when a shuffle has reshaped a flat packet into several rows.
bool panelRow(Type panel, Type row) {
  auto shape = dims(panel);
  return shape.size() == 2 && dims(row) == shape.take_back() &&
         element(panel) == element(row);
}

llvm::Error extract(const View &v, Writer &w) {
  auto source = dims(v.operandType(0));
  if (source.empty()) return createStringError("expected a non-scalar extract");
  if (v.attr("keep_columns") && !panelRow(v.operandType(0), v.resultType(0)))
    return createStringError("panel extract must retain a complete row");
  string index = input(v, 1);
  if (isTile(v.resultType(0)) && !isTile(v.operandType(1)))
    index = index + " * " + sizeOf(v.resultType(0)) + " + i";
  map(v, w, input(v, 0, index));
  return llvm::Error::success();
}

llvm::Error update(const View &v, Writer &w) {
  auto result = v.result(0);
  allocate(v, w);
  assign(w, v.resultType(0), result, v.operand(0));
  string index = v.operand(2).str();
  auto type = v.operandType(1);
  if (v.attr("keep_columns") && !panelRow(v.resultType(0), type))
    return createStringError("panel update must write a complete row");
  if (isTile(type))
    index = index + " * " + sizeOf(type) + " + i";
  string prefix = isTile(type) ? loop("i", sizeOf(type)) : "";
  w.line(prefix + result + "[" + index + "] = " + input(v, 1) + ";");
  return llvm::Error::success();
}

llvm::Error lookup(const View &v, Writer &w) {
  string i = input(v, 1);
  string n = sizeOf(v.operandType(0));
  auto mode = v.attrOfType<StringAttr>("bounds").getValue();
  if (mode == "clamp")
    i = "(" + i + " < 0 ? 0 : " + i + " >= " + n + " ? " + n + " - 1 : " + i + ")";
  auto storage = dyn_cast<TaskType>(v.operandType(0));
  bool borrowed = storage && storage.getKind() == TaskTypeKind::Slice;
  if (borrowed && (storage.getDims().size() != 1 ||
                   element(v.resultType(0)) != storage.getElementType()))
    return createStringError("indexed read requires a compatible one-dimensional slice");
  if (auto indexed = v.attrOfType<BoolAttr>("use_indexed"); indexed && indexed.getValue()) {
    if (!borrowed || mode != "in_bounds" || !isTile(v.resultType(0)) ||
        !isTile(v.operandType(1)) || dims(v.operandType(1)) != dims(v.resultType(0)) ||
        !element(v.operandType(1)).isUnsignedInteger(64) || !storage.getElementType().isF32())
      return createStringError("RVV indexed f32 read requires a borrowed row and matching ui64 offsets");
    // Vector indices are element coordinates, the intrinsic takes byte
    // offsets. Keep the original view stride (including a possible zero).
    auto count = sizeOf(v.resultType(0));
    allocate(v, w);
    w.line("for (size_t i = 0; i < " + count + "; ) {");
    ++w.indent;
    w.line("size_t vl = __riscv_vsetvl_e32m1(" + count + " - i);");
    w.line("vuint64m2_t idx = __riscv_vle64_v_u64m2(" + v.operand(1) + " + i, vl);");
    w.line("idx = __riscv_vmul_vx_u64m2(idx, (uint64_t)" +
           stride(v.operand(0), 0) + " * sizeof(float), vl);");
    w.line("vfloat32m1_t val = __riscv_vluxei64_v_f32m1(" + v.operand(0) + ", idx, vl);");
    w.line("__riscv_vse32_v_f32m1(" + v.result(0) + " + i, val, vl);");
    w.line("i += vl;");
    --w.indent;
    w.line("}");
    return llvm::Error::success();
  }
  string value = borrowed
                     ? v.operand(0).str() + "[(int64_t)(" + i + ") * " +
                           stride(v.operand(0), 0) + "]"
                     : input(v, 0, i);
  if (mode == "masked")
    value = "((uint64_t)" + i + " < " + n + " ? " + value + " : 0)";
  map(v, w, value);
  return llvm::Error::success();
}
} // namespace

static llvm::Error bindAtomic(const View &v, Writer &w) {
  auto rank = dims(v.resultType(0)).size();
  if (v.numOperands() != 1 + 2 * rank || !element(v.resultType(0)).isInteger(32))
    return createStringError("atomic view requires an i32 base and one stride per axis");
  w.line(scalar(v.resultType(0)) + " *" + v.result(0) + " = " + v.operand(0) + ";");
  for (size_t axis = 0; axis < rank; ++axis)
    w.line("const int64_t " + stride(v.result(0), axis) + " = " +
           v.operand(1 + rank + axis) + ";");
  return llvm::Error::success();
}

static llvm::Error atomic(const View &v, Writer &w) {
  const bool ptr = v.numOperands() == 5;
  const auto kind = v.attrOfType<StringAttr>("kind").getValue();
  const auto order = v.attrOfType<StringAttr>("ordering").getValue();
  if (!element(v.resultType(0)).isInteger(32) ||
      !element(v.operandType(ptr ? 0 : 1)).isInteger(32))
    return createStringError("RVV atomic update requires a 32-bit integer");
  if ((kind == "load" && (order == "release" || order == "acq_rel")) ||
      (kind == "store" && (order == "acquire" || order == "acq_rel")))
    return createStringError("invalid order for atomic load or store");
  const string success = "__ATOMIC_" + order.upper();
  const string failure = order == "release" ? "__ATOMIC_RELAXED" :
                         order == "acq_rel" ? "__ATOMIC_ACQUIRE" : success;
  string laneIndex = ptr ? input(v, 1) : atOffset(dims(v.operandType(1)), v.operand(1), "i");
  string address = "(" + v.operand(ptr ? 0 : 1).str() + " + (" + laneIndex + "))";
  string update = input(v, ptr ? 3 : 0);
  string old = dest(v);
  allocate(v, w);
  w.line((isTile(v.resultType(0)) ? loop("i", sizeOf(v.resultType(0))) : "") + "{");
  ++w.indent;
  w.line(old + " = 0;");
  if (ptr) {
    w.line("if (" + input(v, 2) + ") {");
    ++w.indent;
  }
  if (kind == "load") {
    w.line(old + " = __atomic_load_n(" + address + ", " + success + ");");
  } else if (kind == "store") {
    w.line("__atomic_store_n(" + address + ", " + update + ", " + success + ");");
  } else if (kind == "cas") {
    // On failure the built-in updates its expected argument with the observed
    // value. On success it already contains the old value.
    w.line(old + " = " + input(v, 4) + ";");
    w.line("(void)__atomic_compare_exchange_n(" + address + ", &" + old + ", " +
           update + ", 0, " + success + ", " + failure + ");");
  } else if (kind == "max" || kind == "min") {
    w.line(old + " = __atomic_load_n(" + address + ", __ATOMIC_RELAXED);");
    string cmp = kind == "max" ? " > " : " < ";
    w.line("while (!__atomic_compare_exchange_n(" + address + ", &" + old + ", " +
           old + cmp + update + " ? " + old + " : " + update + ", 1, " +
           success + ", " + failure + ")) {}");
  } else {
    const string op = kind == "xchg" ? "exchange_n" : "fetch_" + kind.str();
    w.line(old + " = __atomic_" + op + "(" + address + ", " + update + ", " + success + ");");
  }
  if (ptr) {
    --w.indent;
    w.line("}");
  }
  --w.indent;
  w.line("}");
  return llvm::Error::success();
}

static string recordBase(const View &v, unsigned slot, ArrayRef<unsigned> coords) {
  auto ptr = v.operand(slot);
  string address = ptr.str();
  for (auto [d, pos] : llvm::enumerate(coords))
    address += " + " + v.operand(pos).str() + " * " + stride(ptr, d);
  return address;
}

// Project a byte address modulo four before adding coordinates. A complete
// record pitch is divisible by four, so the usual alignment test depends
// only on the two incoming pointers. Padded records may change alignment at
// every group; keep their actual offset in the guard.
static string recordAlignment(const View &v, unsigned slot, ArrayRef<unsigned> coords) {
  auto ptr = v.operand(slot);
  string address = "((uintptr_t)" + ptr.str();
  for (auto [d, pos] : llvm::enumerate(coords))
    address += " + (uintptr_t)" + v.operand(pos).str() + " * (" + stride(ptr, d) + " & 3)";
  return address + ")";
}

static llvm::Error rowStream(const View &v, Writer &w) {
  if (auto err = w.requireSource("streams"))
    return err;
  auto count = to_string(dims(v.operandType(0)).back());
  if (v.operation() == TaskRowSquaredNormOp::getOperationName()) {
    w.line("float " + v.result(0) + " = intent_row_squares(" + recordBase(v, 0, {1}) +
           ", " + count + ");");
    return llvm::Error::success();
  }
  auto rows = recordBase(v, 0, {2}) + ", " + recordBase(v, 1, {2}) + ", ";
  if (v.operation() == TaskRowScaleOp::getOperationName()) {
    string weights = v.numOperands() == 5 ? v.operand(4).str() : "NULL";
    w.line("intent_row_scale(" + rows + weights + ", " + v.operand(3) + ", " + count + ");");
  } else {
    w.line("float " + v.result(0) + " = intent_exp_store_sum(" + rows + v.operand(3) +
           ", " + count + ");");
  }
  return llvm::Error::success();
}

static llvm::Error recordTransform(const View &v, Writer &w) {
  if (auto err = w.requireSource("record_fields"))
    return err;
  if (auto err = w.requireSource("records"))
    return err;
  SmallVector<unsigned> axes;
  for (unsigned i = 2; i < v.numOperands(); ++i)
    axes.push_back(i);
  bool encode = isa<kir::Q8KType>(v.attrOfType<TypeAttr>("format").getValue());
  string name = encode ? "intent_pack_q8" : "intent_unpack_q4";
  string ties = encode ? (v.attrOfType<BoolAttr>("prefer_negative").getValue() ? ", 1" : ", 0") : "";
  w.line(name + "((const void *)(" + recordBase(v, 0, axes) + "), " +
         stride(v.operand(0), axes.size()) + ", (void *)(" + recordBase(v, 1, axes) +
         "), " + stride(v.operand(1), axes.size()) + ties + ");");
  return llvm::Error::success();
}

static llvm::Error recordTile(const View &v, Writer &w) {
  if (auto err = w.requireSource("record_fields"))
    return err;
  if (auto err = w.requireSource("record_tile"))
    return err;
  string args = "(const uint8_t *)(" + recordBase(v, 1, {2, 3}) + ")";
  if (v.numResults() == 1) {
    if (auto err = w.requireSource("records"))
      return err;
    string weights = "(const uint8_t *)(" + recordBase(v, 0, {4, 3}) + ")";
    w.line("float " + v.result(0) + " = ((" + recordAlignment(v, 1, {2, 3}) + " | " +
           recordAlignment(v, 0, {4, 3}) + ") & 3) ? intent_unaligned_record(" + weights + ", " + args +
           ") : intent_dot_q4_q8_short(" + args + ", " + weights + ");");
    return llvm::Error::success();
  }
  for (unsigned i = 0; i < 4; ++i)
    args += ", (const uint8_t *)(" + recordBase(v, 0, {4 + i, 3}) + ")";
  for (unsigned i = 0; i < 4; ++i) {
    w.line("float " + v.result(i) + ";");
    args += ", &" + v.result(i).str();
  }
  w.line("intent_dot_q4_q8_tile(" + args + ");");
  return llvm::Error::success();
}

static llvm::Error recordProduct(const View &v, Writer &w) {
  if (auto err = w.requireSource("record_fields"))
    return err;
  if (auto err = w.requireSource("records"))
    return err;
  w.line("float " + v.result(0) + " = intent_dot_q4_q8((const uint8_t *)(" +
         recordBase(v, 0, {3, 4}) + "), " + stride(v.operand(0), 2) +
         ", (const uint8_t *)(" + recordBase(v, 1, {2, 4}) + "), " +
         stride(v.operand(1), 2) + ");");
  return llvm::Error::success();
}

void registerMemory(TerminalPrinter &p) {
  addEnterRule(p, TaskRowSquaredNormOp::getOperationName(), rowStream);
  addEnterRule(p, TaskRowScaleOp::getOperationName(), rowStream);
  addEnterRule(p, TaskRowExpSumOp::getOperationName(), rowStream);
  addEnterRule(p, TaskRecordTransformOp::getOperationName(), recordTransform);
  addEnterRule(p, TaskRecordProductOp::getOperationName(), recordProduct);
  addEnterRule(p, TaskRecordTileOp::getOperationName(), recordTile);
  addEnterRule(p, TaskBindAtomicView::getOperationName(), bindAtomic);
  addEnterRule(p, TaskPtrAtomic::getOperationName(), atomic);
  addEnterRule(p, TaskAtomicRmwOp::getOperationName(), atomic);
  addEnterRule(p, TaskSliceOp::getOperationName(), slice);
  addEnterRule(p, TaskSubviewOp::getOperationName(), slice);
  addEnterRule(p, TaskReshapeOp::getOperationName(), reshape);
  addEnterRule(p, TaskCommitOp::getOperationName(), commit);
  addEnterRule(p, TaskExtractOp::getOperationName(), extract);
  addEnterRule(p, TaskUpdateOp::getOperationName(), update);
  addEnterRule(p, TaskLookupOp::getOperationName(), lookup);
  addEnterRule(p, TaskLocalAllocOp::getOperationName(), [](const View &v, Writer &w) -> llvm::Error {
    auto n = v.attrOfType<IntegerAttr>("elements").getInt();
    auto a = v.attrOfType<IntegerAttr>("alignment").getInt();
    if (n < 1 || a < 1 || !llvm::isPowerOf2_64(a))
      return createStringError("invalid private allocation");
    w.line("_Alignas(" + to_string(a) + ") " + scalar(v.resultType(0)) + " " +
           v.result(0) + "[" + to_string(n) + "];");
    return llvm::Error::success();
  });
  addEnterRule(p, TaskPtrLoadOp::getOperationName(), [](const View &v, Writer &w) {
    map(v, w, "(" + input(v, 2) + " ? " + v.operand(0).str() + "[" +
              input(v, 1) + "] : " + input(v, 3) + ")");
    return llvm::Error::success();
  });
  addEnterRule(p, TaskPtrStoreOp::getOperationName(), [](const View &v, Writer &w) {
    auto type = v.operandType(3);
    string prefix = isTile(type) ? loop("i", sizeOf(type)) : "";
    w.line(prefix + "if (" + input(v, 2) + ") " + v.operand(0) + "[" + input(v, 1) +
           "] = " + input(v, 3) + ";");
    return llvm::Error::success();
  });
}
} // namespace intentdsl::rvv_pipeline::native
