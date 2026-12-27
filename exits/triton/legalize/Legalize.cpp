#include "../capabilities/Target.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/execution/block/ir/MatrixAccess.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/exits/triton/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::triton_pipeline {
using namespace mlir;
bool tritonOwnerPanelTma(Operation *, func::FuncOp, bool, int64_t);
bool tritonPagePermitsTma(Operation *, func::FuncOp, bool);

struct Legalize : PassWrapper<Legalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Legalize)
  bool tma = false;
  int64_t panelBytes = 0;
  Legalize() = default;
  explicit Legalize(const intentdsl::itsrc::TritonTarget *target)
      : tma(target && target->permitTma),
        panelBytes(target ? target->shiftedPanelBytes : 0) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::itsrc::ItsrcDialect, arith::ArithDialect>();
  }

  void runOnOperation() final {
    if (tma)
      for (auto f : getOperation().getOps<func::FuncOp>())
        f->setAttr("triton_src.tma", UnitAttr::get(&getContext()));
    getOperation().walk<WalkOrder::PostOrder>([&](Operation *op) {
      auto fn = op->getParentOfType<func::FuncOp>();
      if (op->getName().getDialectNamespace() != "block" ||
          op->getName().getStringRef() == "block.philox_uniform" ||
          (fn && !fn.front().empty() &&
           fn.front().front().getName().getStringRef() == "block.tile_program"))
        return;
      OpBuilder b(op);
      OperationState state(
          op->getLoc(), ("triton_src." + op->getName().stripDialect()).str());
      state.addOperands(op->getOperands());
      state.addTypes(op->getResultTypes());
      state.addAttributes(op->getAttrs());
      if (tritonPagePermitsTma(op, fn, tma))
        state.addAttribute("triton_src.page_tma", b.getUnitAttr());
      if (tritonOwnerPanelTma(op, fn, tma, panelBytes))
        state.addAttribute("triton_src.panel_tma", b.getUnitAttr());
      for (auto &region : op->getRegions())
        state.addRegion()->takeBody(region);
      auto *newOp = b.create(state);
      op->replaceAllUsesWith(newOp);
      op->erase();
    });
  }
};
void legalize(OpPassManager &pm, const intentdsl::compiler::TargetProfile &profile) {
  auto cap = profile.services.get<intentdsl::itsrc::TritonTarget>();
  pm.addPass(std::make_unique<Legalize>(cap));
}
} // namespace intentdsl::triton_pipeline
