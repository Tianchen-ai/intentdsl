#pragma once
#include "intentdsl/levels/structured/shared/analysis/PanelViews.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"

namespace intentdsl::block::projection {
using namespace mlir;
using namespace compiler;

using shared::panel::Layout;
using shared::panel::Views;
using shared::panel::code;
using shared::panel::constant;
using shared::panel::coordinate;
using shared::panel::named;
using shared::panel::plain;

inline void publish(Views &p, Value output, Builder &b) {
  auto &layouts = p.layouts;
  auto fn = p.fn;
  for (auto &[arg, view] : layouts) {
    auto slot = cast<BlockArgument>(arg).getArgNumber();
    fn.setArgAttr(slot, "block.shape", b.getDenseI64ArrayAttr(view.shape));
    fn.setArgAttr(slot, "block.strides", b.getDenseI64ArrayAttr(view.strides));
    fn.setArgAttr(slot, "block.alias_group", b.getI64IntegerAttr(view.alias));
  }
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(cast<BlockArgument>(output).getArgNumber()));
}

inline bool nativeProduct(func::FuncOp fn, Operation *dot, Type type,
                          const TargetProfile &profile) {
  bool fp8 = isa<Float8E4M3FNType>(type);
  if (!plain(dot) || dot->getNumOperands() != 2 ||
      !getElementTypeOrSelf(dot->getResult(0)).isF32() ||
      (!fp8 && !type.isF16() && !type.isBF16()) ||
      (fp8 && !profile.features.count("e4m3-f32-conversion")))
    return false;
  auto mode = fn->getAttrOfType<StringAttr>(fp8 ? "kir.fp8_dot" :
                                              type.isF16() ? "kir.f16_dot" : "kir.bf16_dot");
  return mode == "native" || mode == "unspecified";
}
} // namespace intentdsl::block::projection
