#include "Ordered.h"
#include "../ir/TaskTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringExtras.h"
#include <numeric>

namespace intentdsl::rvv_pipeline {
using namespace mlir;
namespace {
Operation *makeHostOp(OpBuilder &b, Location loc, StringRef name,
                      ValueRange args = {}, TypeRange types = {},
                      ArrayRef<NamedAttribute> attrs = {},
                      bool region = false) {
  OperationState st(loc, ("rvv_host." + name).str());
  st.addOperands(args);
  st.addTypes(types);
  st.addAttributes(attrs);
  if (region)
    st.addRegion();
  return b.create(st);
}

void selectFiniteExtent(OpBuilder &b, Operation &call, Value nonfinite) {
  unsigned extent = call.getAttrOfType<IntegerAttr>("num_slots").getInt() + 2;
  auto loc = call.getLoc();
  b.setInsertionPoint(&call);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value bad = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, nonfinite, zero);
  call.setOperand(extent, b.create<arith::SelectOp>(loc, bad, call.getOperand(extent), zero));
}

void recordNonfinite(OpBuilder &b, Location loc, Value flag, Value source,
                     Value index, FloatType element, Attribute limit) {
  // IEEE infinities have all their exponent bits set and zero fraction.
  auto mask = APFloat::getInf(element.getFloatSemantics()).bitcastToAPInt();
  auto bits = IntegerType::get(b.getContext(), mask.getBitWidth(), IntegerType::Unsigned);
  auto *check =
      makeHostOp(b, loc, "host_elem_or_nonfinite", {flag, source, index}, {},
                 {b.getNamedAttr("src_type", TypeAttr::get(bits)),
                  b.getNamedAttr("exponent_mask",
                                 b.getI64IntegerAttr(mask.getZExtValue()))});
  if (limit)
    check->setAttr("magnitude_limit", limit);
}

} // namespace

void scanInvocationValues(Operation &owners, Operation &call, Value source,
                          FloatType element, int64_t elements) {
  OpBuilder b(&owners);
  auto loc = owners.getLoc();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value end = b.create<arith::ConstantIndexOp>(loc, elements);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value nonfinite =
      makeHostOp(b, loc, "host_def_i64", {zero}, {b.getIndexType()},
                 {b.getNamedAttr("is_mut", b.getBoolAttr(true))})->getResult(0);
  auto *scan = makeHostOp(b, loc, "host_for", {zero, end, one}, {}, {}, true);
  auto &body = scan->getRegion(0).emplaceBlock();
  Value index = body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToStart(&body);
  recordNonfinite(b, loc, nonfinite, source, index, element,
                  call.getAttr("magnitude_limit"));
  makeHostOp(b, loc, "end");
  selectFiniteExtent(b, call, nonfinite);
}

} // namespace intentdsl::rvv_pipeline
