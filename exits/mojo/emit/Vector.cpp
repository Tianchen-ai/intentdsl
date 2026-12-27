#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"

namespace intentdsl::mojo_pipeline {
void addVectorRules(TerminalPrinter &p) {
  auto emitRecord = [](const LocalOpView &op, PrintContext &c) -> llvm::Error {
    if (auto e = c.requireSource("records"))
      return e;
    bool dot = op.operation() == MojoRecordProduct::getOperationName();
    auto format = op.attrOfType<TypeAttr>("format");
    std::string fun;
    if (dot) {
      if (!isa<kir::Q4KType>(op.attrOfType<TypeAttr>("lhs_format").getValue()) ||
          !isa<kir::Q8KType>(op.attrOfType<TypeAttr>("rhs_format").getValue()))
        return llvm::createStringError("unsupported record contraction");
      fun = "var " + op.result(0).str() + " = " + op.symbol().str();
    } else if (isa<kir::Q8KType>(format.getValue())) {
      fun = "intent_pack_q8";
    } else if (isa<kir::Q4KType>(format.getValue())) {
      fun = "intent_unpack_q4";
    } else {
      return llvm::createStringError("unsupported record transform");
    }
    auto step = [&](StringRef name) {
      return std::to_string(op.attrOfType<IntegerAttr>(name).getInt());
    };
    std::string ties;
    if (!dot) {
      bool negative = op.attrOfType<BoolAttr>("prefer_negative").getValue();
      if (isa<kir::Q8KType>(format.getValue()))
        ties = negative ? ", True" : ", False";
      else if (negative)
        return llvm::createStringError("tie rule on a decoded record");
    }
    c.line(fun + "[" + step(dot ? "weight_step" : "source_step") + ", " +
           step(dot ? "activation_step" : "destination_step") + ties + "](" +
           op.operand(0) + ".unsafe_offset(" + op.operand(1) + "), " +
           op.operand(2) + ".unsafe_offset(" + op.operand(3) + "))");
    return llvm::Error::success();
  };
  addEnterRule(p, MojoRecordProduct::getOperationName(), emitRecord);
  addEnterRule(p, MojoRecordQuad::getOperationName(),
               [](const LocalOpView &op, PrintContext &c) -> llvm::Error {
                 if (auto e = c.requireSource("records"))
                   return e;
                 std::string call = "var " + op.result(0).str() + " = " + op.symbol().str() + "(";
                 for (unsigned i = 1; i <= 4; ++i)
                   call += (op.operand(0) + ".unsafe_offset(" + op.operand(i) + "), ").str();
                 c.line(call + op.operand(5) + ".unsafe_offset(" + op.operand(6) + "))");
                 return llvm::Error::success();
               });
  addEnterRule(p, MojoRecordTransform::getOperationName(), emitRecord);
  auto &rules = p.operations;
  addEnterRule(p, MojoSplatLane::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t ln = view.attrOfType<IntegerAttr>("lane").getInt();
               c.line("var " + view.result(0).str() + " = SIMD[" +
                      mojoDTypeName(view.resultType(0)) + "," +
                      std::to_string(w) + "](" + view.operand(0).str() + "[" +
                      std::to_string(ln) + "])");
               return llvm::Error::success();
             });
  rules[MojoLoadScalar::getOperationName().str()] =
      PrintRule::format("var $r0 = $0[unsafe_offset=$1]");
  rules[MojoStoreScalar::getOperationName().str()] =
      PrintRule::format("$0[unsafe_offset=$1] = $2");
  rules[MojoLoadSlice::getOperationName().str()] = PrintRule::format(
      "var $r0 = $0.unsafe_offset($1).unsafe_load[width={width}]()");
  addEnterRule(p, MojoMaskedSlice::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t bytes = view.attrOfType<IntegerAttr>("bytes").getInt();
               std::string dt = mojoDTypeName(view.resultType(0));
               c.line("var " + view.result(0).str() + " = " +
                      view.operand(2).str() + ".select(masked_load[" +
                      std::to_string(w) + "](Pointer[Scalar[" + dt +
                      "],MutUntrackedOrigin](unsafe_from_address=Int(" +
                      view.operand(0).str() + ")+" + view.operand(1).str() +
                      "*" + std::to_string(bytes) + "), " +
                      view.operand(2).str() + ", Scalar[" + dt + "](0)), " +
                      view.operand(3).str() + ")");
               return llvm::Error::success();
             });
  rules[MojoGatherSlice::getOperationName().str()] =
      PrintRule::format("var $r0 = $0.unsafe_gather($1)");
  addEnterRule(p, MojoMaskedGatherDWord::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               c.line("var " + v.result(0).str() + " = llvm_intrinsic[\"" +
                      v.symbol().str() + "\",SIMD[DType.float32,16]](" +
                      v.operand(4).str() + ", " + v.operand(0).str() + ".unsafe_offset(" +
                      v.operand(1).str() + "), " + v.operand(2).str() + ", " +
                      v.operand(3).str() + ", Int32(4))");
               return llvm::Error::success();
             });
  addEnterRule(p, MojoMaskedGather::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               std::string target = v.result(0).str();
               std::string base = v.operand(0).str() + ".unsafe_offset(" +
                                  v.operand(1).str() + ")";
               c.line("var " + target + " = " + base + ".unsafe_gather(" +
                      v.operand(2).str() + ", " + v.operand(3).str() + ", " +
                      v.operand(4).str() + ")");
               return llvm::Error::success();
             });
  addEnterRule(p, MojoMaskedGatherLanes::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               std::string target = v.result(0).str();
               std::string base = v.operand(0).str() + ".unsafe_offset(" +
                                  v.operand(1).str() + ")";
               auto lanes = cast<VectorType>(v.resultType(0)).getNumElements();
               c.line("var " + target + " = " + v.operand(4).str());
               c.line("comptime for lane in range(" + std::to_string(lanes) + "):");
               c.line("    if " + v.operand(3).str() + "[lane]:");
               c.line("        " + target + "[lane] = " + base + ".unsafe_offset(Int(" +
                      v.operand(2).str() + "[lane])).unsafe_load()");
               return llvm::Error::success();
             });
  rules[MojoStoreSlice::getOperationName().str()] =
      PrintRule::format("$0.unsafe_offset($1).unsafe_store($2)");
  rules[MojoStreamHead::getOperationName().str()] = PrintRule::format(
      "var $r0 = ((-Int($0.unsafe_offset($1))) & 63) >> 2");
  addEnterRule(p, MojoStreamStore::getOperationName(),
               [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
                 std::string ptr = v.operand(0).str() + ".unsafe_offset(" + v.operand(1).str() + ")";
                 std::string value = v.operand(2).str();
                 c.line("if (Int(" + ptr + ") & 63) == 0:");
                 c.line("    " + ptr + ".unsafe_store[non_temporal=True, alignment=64](" + value + ")");
                 c.line("else:");
                 c.line("    " + ptr + ".unsafe_store(" + value + ")");
                 return llvm::Error::success();
               });
  rules[MojoStreamFence::getOperationName().str()] =
      PrintRule::format("llvm_intrinsic[\"llvm.x86.sse.sfence\", NoneType]()");
  rules[MojoMaskedStore::getOperationName().str()] =
      PrintRule::format("masked_store[{width}]($2, $0.unsafe_offset($1), $3)");
  rules[MojoAccInsertLane::getOperationName().str()] = PrintRule::format("$0[$1] = $2");
  rules[MojoExtractLaneDyn::getOperationName().str()] = PrintRule::format("var $r0 = $0[$1]");
  addEnterRule(p, MojoSplatScalar::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               Type elem = getElementTypeOrSelf(v.resultType(0));
               auto width = v.attrOfType<IntegerAttr>("width").getInt();
               c.line("var " + v.result(0).str() + " = SIMD[" +
                      mojoDTypeName(elem) + "," + std::to_string(width) + "](" +
                      (elem.isInteger(1) ? "fill=" : "") + v.operand(0).str() +
                      ")");
               return llvm::Error::success();
             });
  rules[MojoLaneSum::getOperationName().str()] = PrintRule::format("var $r0 = $0.reduce_add()");
  rules[MojoHorizontalReduce::getOperationName().str()] =
      PrintRule::format("var $r0 = $0.reduce_{kind}()");
  addEnterRule(p, MojoSimdShuffle::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               auto mask = v.attrOfType<DenseI64ArrayAttr>("mask").asArrayRef();
               SmallVector<std::string> lanes;
               for (int64_t lane : mask)
                 lanes.push_back(std::to_string(lane));
               c.line("var " + v.result(0).str() + " = " + v.operand(0).str() +
                      ".shuffle[" + llvm::join(lanes, ", ") + "](" +
                      v.operand(1).str() + ")");
               return llvm::Error::success();
             });
  addEnterRule(p, MojoCollectLanes::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               auto lhsType = cast<VectorType>(v.operandType(0));
               auto mask = v.attrOfType<DenseI64ArrayAttr>("mask").asArrayRef();
               int64_t width = lhsType.getNumElements();
               bool interleaved = v.operandType(1) == lhsType && mask.size() == 2 * size_t(width);
               for (int64_t i = 0; interleaved && i < width; ++i)
                 interleaved = mask[2 * i] == i && mask[2 * i + 1] == width + i;
               if (interleaved) {
                 c.line("var " + v.result(0).str() + " = " + v.operand(0).str() +
                        ".interleave(" + v.operand(1).str() + ")");
                 return llvm::Error::success();
               }
               SmallVector<std::string> lanes;
               for (int64_t lane : mask) {
                 lanes.push_back(v.operand(lane < width ? 0 : 1).str() + "[" +
                                 std::to_string(lane < width ? lane : lane - width) + "]");
               }
               c.line("var " + v.result(0).str() + " = " +
                      mojoTypeSpec(v.resultType(0)) + "(" +
                      llvm::join(lanes, ", ") + ")");
               return llvm::Error::success();
             });
  rules[MojoLaneMax::getOperationName().str()] = PrintRule::format(
      "var $r0 = bitcast[DType.float32](UInt32(0x7fc00000)) if $0.ne($0).reduce_or() else $0.reduce_max()");
  rules[MojoLaneAll::getOperationName().str()] = PrintRule::format("var $r0 = $0.reduce_and()");
  rules[MojoLaneAny::getOperationName().str()] = PrintRule::format("var $r0 = $0.reduce_or()");
  rules[MojoReduceSum16x16::getOperationName().str()] =
      PrintRule::format("var $r0 = reduce_sum_16x16($operands)");
  addEnterRule(p, MojoSimdBitcast::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               c.line("var " + v.result(0).str() + " = bitcast[" +
                      mojoDTypeName(v.resultType(0)) +
                      (v.attrOfType<IntegerAttr>("width") ? "," + std::to_string(v.attrOfType<IntegerAttr>("width").getInt()) : "") + "](" +
                      v.operand(0).str() + ")");
               return llvm::Error::success();
             });
  rules[MojoSimdCmpI::getOperationName().str()] = PrintRule::format("var $r0 = $0.{pred}($1)");
  rules[MojoExtractLane::getOperationName().str()] = PrintRule::format("var $r0 = $0[{lane}]");
  rules[MojoAddFloat::getOperationName().str()] = PrintRule::format(
      "external_call[\"intent_accumulate_f32\", NoneType]($0.unsafe_offset($1), $2)");
  rules[MojoScalarAtomic::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point,
         PrintContext &c) -> llvm::Error {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        auto kind = v.attrOfType<StringAttr>("kind").getValue(),
             ord = v.attrOfType<StringAttr>("ordering").getValue();
        std::string args =
            (v.operand(0) + ".unsafe_offset(" + v.operand(1) + ")").str();
        for (unsigned i = 2; i < v.numOperands(); ++i)
          args += "," + v.operand(i).str();
        c.line("var " + v.result(0).str() +
               " = external_call[\"intent_atomic_" + kind.str() + "_" +
               ord.str() + "\", Int32](" + args + ")");
        return llvm::Error::success();
      });
  rules[MojoAtomicFetchAddI32::getOperationName().str()] = PrintRule::format(
      "var $r0 = Atomic[DType.int32].fetch_add($0.unsafe_offset($1), $2)");
  rules[MojoMemcpyElems::getOperationName().str()] = PrintRule::format(
      "unsafe_memcpy(dest=$0.unsafe_offset($1), src=$2.unsafe_offset($3), count=$4)");
  rules[MojoSimdSelect::getOperationName().str()] =
      PrintRule::format("var $r0 = $0.select($1, $2)");
  rules[MojoSimdCmpGt::getOperationName().str()] = PrintRule::format("var $r0 = $0.gt($1)");
  addEnterRule(p, MojoScalarConst::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("var " + view.result(0).str() + " = " +
                      formatMojoScalarLiteral(view.resultType(0),
                                              view.attr("value")));
               return llvm::Error::success();
             });

  addEnterRule(p, MojoSimdIotaAdd::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string dt = mojoDTypeName(view.resultType(0));
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               auto base = view.operand(0).str(), res = view.result(0).str();
               if (w == 1) {
                 c.line("var " + res + " = Scalar[" + dt + "](" + base + ")");
               } else {
                 SmallVector<std::string> seq;
                 for (int64_t i = 0; i < w; ++i)
                   seq.push_back(std::to_string(i));
                 std::string sTy = "SIMD[" + dt + "," + std::to_string(w) + "]";
                 c.line("var " + res + " = " + sTy + "(" + base + ") + " + sTy +
                        "(" + llvm::join(seq, ",") + ")");
               }
               return llvm::Error::success();
             });

  addEnterRule(p, MojoScalarCast::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto in = view.operand(0).str(), res = view.result(0).str();
               Type inTy = view.operandType(0), outTy = view.resultType(0);
               std::string dt = mojoDTypeName(outTy);
               if (auto sh = dyn_cast<ShapedType>(outTy)) {
                 if (getElementTypeOrSelf(inTy).isInteger(1) &&
                     !sh.getElementType().isInteger(1)) {
                   std::string wStr = std::to_string(sh.getNumElements());
                   c.line("var " + res + " = " + in + ".select(SIMD[" + dt +
                          "," + wStr + "](1), SIMD[" + dt + "," + wStr +
                          "](0))");
                 } else {
                   c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
                 }
               } else if (outTy.isInteger(1)) {
                 c.line("var " + res + " = Bool(" + in + " != 0)");
               } else if (inTy.isInteger(1)) {
                 c.line("var " + res + " = Scalar[" + dt + "](1) if " + in +
                        " else Scalar[" + dt + "](0)");
               } else if (inTy.isIndex()) {
                 c.line("var " + res + " = Int64(" + in + ").cast[" + dt +
                        "]()");
               } else {
                 c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
               }
               return llvm::Error::success();
             });
  addEnterRule(p, MojoUniform::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               if (w > 1 && !isa<ShapedType>(view.operandType(1))) {
                 c.line("var " + view.result(0).str() +
                        " = uniform_contiguous[" + std::to_string(w) + "](" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ")");
               } else {
                 std::string pos =
                     w == 1
                         ? ("SIMD[DType.uint64,1](" + view.operand(1).str() +
                            ")")
                         : view.operand(1).str();
                 c.line("var " + view.result(0).str() + " = uniform_at[" +
                        std::to_string(w) + "](" + view.operand(0).str() +
                        ", " + pos + ")");
               }
               return llvm::Error::success();
             });
}
} // namespace intentdsl::mojo_pipeline
