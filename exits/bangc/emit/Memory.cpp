#include "Printer.h"

namespace intentdsl::bangc_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;
using namespace intentdsl::bangc_src;

std::string ctype(Type t) {
  if (isa<TupleType>(t))
    return "Moment";
  if (auto s = dyn_cast<ShapedType>(t))
    t = s.getElementType();
  if (t.isBF16())
    return "unsigned short";
  if (t.isInteger(1))
    return "unsigned char";
  if (t.isSignedInteger(8))
    return "signed char";
  if (t.isInteger(8) || isa<Float8E4M3FNType>(t))
    return "unsigned char";
  if (t.isInteger(16))
    return t.isUnsignedInteger() ? "unsigned short" : "short";
  if (t.isInteger(32))
    return t.isUnsignedInteger() ? "unsigned int" : "int";
  if (t.isIndex() || t.isSignlessInteger(64) || t.isSignedInteger(64))
    return "long long";
  if (t.isUnsignedInteger(64))
    return "unsigned long long";
  return t.isF16() ? "half" : "float";
}

void registerMemoryRules(Rules &rules) {
  auto buffer = [&]<typename Op>(StringRef space) {
    rules.enter<Op>([space](const LocalOpView &view, PrintContext &c) {
      auto elems = view.attrOfType<IntegerAttr>("elements").getInt();
      auto align = view.attrOfType<IntegerAttr>("alignment").getInt();
      c.line(space + " " + ctype(view.resultType(0)) + " " + view.result(0) + "[" +
             std::to_string(elems) + "] __attribute__((aligned(" +
             std::to_string(align) + ")));");
      return llvm::Error::success();
    });
  };
  buffer.operator()<NramBufferOp>("__nram__");
  buffer.operator()<WramBufferOp>("__wram__");
  buffer.operator()<SramBufferOp>("__mlu_shared__");

  rules.enter<WramFilterSliceOp>([](const LocalOpView &v, PrintContext &c) {
    auto value = [&](StringRef attr) {
      return v.attrOfType<IntegerAttr>(attr).getInt();
    };
    int64_t columns = value("columns"), depth = value("depth");
    int64_t first = value("first"), slice = value("slice_depth");
    int64_t bytes = cast<MemRefType>(v.operandType(1)).getElementTypeBitWidth() / 8;
    // A complete group occupies [16 banks, 4 contiguous rows, K] in
    // NRAM. Collapse the four rows into each segment, then exchange the
    // group and bank strides in one three-dimensional transfer.
    int64_t groups = columns / 64;
    if (first == 0 && depth == slice && groups > 1 && groups <= 65536) {
      auto block = std::to_string(4 * bytes * depth);
      auto repeats = std::to_string(groups - 1);
      c.line("__memcpy_async(" + v.operand(0).str() + ", " +
             v.operand(1).str() + ", " + block +
             ", NRAM2WRAM, __MLU_WRAM_SIZE__ * 1024 / 16, 15, " + block +
             ", " + repeats + ", " + block + ", 15, " +
             std::to_string(64 * bytes * depth) + ", " + repeats + ");");
    } else {
      // Partial slices keep the full physical depth between channels.
      for (int64_t group = 0; group < groups; ++group) {
        c.line("__memcpy_async((unsigned char *)" + v.operand(0).str() + " + " +
               std::to_string((group * 4 * depth + first) * bytes) + ", " +
               v.operand(1).str() + " + " + std::to_string(group * 64 * slice) +
               ", " + std::to_string(bytes * slice) +
               ", NRAM2WRAM, __MLU_WRAM_SIZE__ * 1024 / 16, 15, " +
               std::to_string(bytes * depth) + ", 3, " +
               std::to_string(4 * bytes * slice) +
               ", 15, " + std::to_string(bytes * slice) + ", 3);");
      }
    }
    c.line("__sync_move();");
    return llvm::Error::success();
  });

  rules.enter<NramPtrOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               c.line(t + " *" + view.result(0).str() + " = (" + t + " *)(" +
                      view.operand(0).str() + " + " + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });

  rules.enter<AddressOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto segs =
                   view.attrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
               unsigned n = segs[1];
               int64_t bits =
                   view.attrOfType<IntegerAttr>("index_bits").getInt();
               std::string sum;
               if (n == 0) {
                 sum = "0LL";
               } else {
                 std::vector<std::string> terms;
                 for (unsigned i = 0; i < n; ++i) {
                   auto cv = view.operand(1 + i).str();
                   auto sv = view.operand(1 + n + i).str();
                   if (bits == 32)
                     terms.push_back("((int)(" + cv + ") * (int)(" + sv + "))");
                   else
                     terms.push_back("((long long)(" + cv +
                                     ") * (long long)(" + sv + "))");
                 }
                 sum = llvm::join(terms, " + ");
                 if (bits == 32)
                   sum = "(long long)(" + sum + ")";
               }
               auto t = ctype(view.resultType(0));
               c.line(t + " *" + view.result(0).str() + " = (" + t + " *)" +
                      view.operand(0).str() + " + (" + sum + ");");
               return llvm::Error::success();
             });

  rules.enter<LocalVarOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               auto align = view.attrOfType<IntegerAttr>("alignment").getInt();
               std::string ext;
               if (auto elems = view.attrOfType<IntegerAttr>("elements"))
                 ext = std::to_string(elems.getInt());
               else if (auto sym = view.attrOfType<StringAttr>("extent_symbol"))
                 ext = sym.str();
               else
                 return llvm::createStringError(
                     "local_var missing elements or extent_symbol");
               c.line(t + " " + view.result(0).str() + "[" + ext +
                      "] __attribute__((aligned(" + std::to_string(align) + ")));");
               return llvm::Error::success();
             });

  rules.enter<Memcpy1DOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool async = view.attrOfType<BoolAttr>("async").getValue();
               auto dir = view.attrOfType<StringAttr>("direction").str();
               auto elemTy = ctype(view.operandType(0));
               c.line(std::string(async ? "__memcpy_async" : "__memcpy") + "(" +
                      view.operand(0).str() + ", " + view.operand(1).str() +
                      ", (int)(" + view.operand(2).str() + ") * (int)sizeof(" +
                      elemTy + "), " + dir + ");");
               return llvm::Error::success();
             });

  rules.enter<Memcpy2DOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool async = view.attrOfType<BoolAttr>("async").getValue();
               auto dir = view.attrOfType<StringAttr>("direction").str();
               auto elemTy = ctype(view.operandType(0));
               c.line(std::string(async ? "__memcpy_async" : "__memcpy") + "(" +
                      view.operand(0).str() + ", " + view.operand(1).str() +
                      ", (int)(" + view.operand(2).str() + ") * (int)sizeof(" +
                      elemTy + "), " + dir + ", (int)(" +
                      view.operand(3).str() + ") * (int)sizeof(" + elemTy +
                      "), (int)(" + view.operand(4).str() + ") * (int)sizeof(" +
                      elemTy + "), (int)(" + view.operand(5).str() + "));");
               return llvm::Error::success();
             });

  rules.enter<Memcpy3DOp>([](const LocalOpView &view, PrintContext &c) {
    auto bytes = [&](unsigned i) {
      return "(int)(" + view.operand(i).str() + ") * (int)sizeof(" +
             ctype(view.operandType(0)) + ")";
    };
    auto rows = "(int)(" + view.operand(5).str() + ")";
    auto planes = "(int)(" + view.operand(8).str() + ")";
    auto copy = view.attrOfType<BoolAttr>("async").getValue() ? "__memcpy_async" : "__memcpy";
    c.line(std::string(copy) + "(" + view.operand(0).str() + ", " + view.operand(1).str() +
           ", " + bytes(2) + ", " + view.attrOfType<StringAttr>("direction").str() +
           ", " + bytes(3) + ", " + rows + ", " + bytes(6) + ", " + planes +
           ", " + bytes(4) + ", " + rows + ", " + bytes(7) + ", " + planes + ");");
    return llvm::Error::success();
  });

  rules.enter<LoadScalarOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               c.line(t + " " + view.result(0).str() + " = (" + t + ")(" +
                      view.operand(0).str() + "[" + view.operand(1).str() +
                      "]);");
               return llvm::Error::success();
             });

  rules.enter<StoreScalarOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto elemTy = ctype(view.operandType(0));
               c.line(view.operand(0).str() + "[" + view.operand(1).str() +
                      "] = (" + elemTy + ")(" + view.operand(2).str() + ");");
               return llvm::Error::success();
             });

  rules.enter<SyncOp>([](const LocalOpView &view, PrintContext &c) {
    auto instruction = view.attrOfType<FenceInstructionAttr>("instruction").getValue();
    c.line(stringifyFenceInstruction(instruction) + "();");
    return llvm::Error::success();
  });

  rules.enter<FillOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.operandType(0));
               c.line("__bang_write_value(" + view.operand(0).str() +
                      ", (int)(" + view.operand(1).str() + "), (" + t + ")(" +
                      view.operand(2).str() + "));");
               return llvm::Error::success();
             });
}

} // namespace intentdsl::bangc_pipeline
