#include "intentdsl/levels/execution/block/ir/PanelReads.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
using namespace mlir;

bool collectPanelIndex(Value value, scf::ForOp loop, llvm::SetVector<Operation *> &work) {
  if (loop.isDefinedOutsideOfLoop(value) || value == loop.getInductionVar())
    return true;
  auto *op = value.getDefiningOp();
  if (!op || op->getBlock() != loop.getBody() ||
      op->getName().getDialectNamespace() != "arith" || !value.getType().isIntOrIndex())
    return false;
  for (auto operand : op->getOperands())
    if (!collectPanelIndex(operand, loop, work))
      return false;
  work.insert(op);
  return true;
}

std::optional<PanelReads> issuePanelReads(scf::ForOp loop, int64_t availableBytes,
    StringRef transfer, llvm::function_ref<bool(Operation *)> eligible) {
  auto dialect = transfer.split('.').first;
  auto named = [&](Operation *op, StringRef name) {
    return op && op->getName().getDialectNamespace() == dialect &&
           op->getName().stripDialect() == name;
  };
  SmallVector<Operation *> reads, dots;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (op.getName().getStringRef() == transfer)
      reads.push_back(&op);
    else if (named(&op, "tile_dot"))
      dots.push_back(&op);
    else if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return {};
  }
  if (reads.size() != 2 || dots.size() != 2 || dots[0]->getNumOperands() != 2 ||
      dots[1]->getNumOperands() != 3 || !dots[1]->hasOneUse() ||
      *dots[1]->getUsers().begin() != loop.getBody()->getTerminator() ||
      !reads[0]->isBeforeInBlock(dots[0]) || reads[1]->isBeforeInBlock(dots[0]) ||
      reads[0]->getOperand(0) == reads[1]->getOperand(0))
    return {};
  for (auto [read, dot] : llvm::zip_equal(reads, dots)) {
    auto *view = dot->getOperand(1).getDefiningOp();
    auto tile = dyn_cast<RankedTensorType>(read->getResult(0).getType());
    if (!named(view, "reshape") || view->getNumOperands() != 1 ||
        view->getOperand(0).getDefiningOp() != read || !eligible(read) ||
        !loop.isDefinedOutsideOfLoop(read->getOperand(0)) ||
        !tile || !tile.hasStaticShape() || tile.getElementTypeBitWidth() != 16 ||
        tile.getNumElements() > availableBytes / 2)
      return {};
    availableBytes -= 2 * tile.getNumElements();
  }
  // A carried value, a load, or a result of the first product cannot be
  // used to determine the coordinates of the early transfer.
  llvm::SetVector<Operation *> early;
  for (Value index : reads[1]->getOperands().drop_front())
    if (!collectPanelIndex(index, loop, early))
      return {};
  for (Operation *op : early)
    if (dots[0]->isBeforeInBlock(op))
      op->moveBefore(dots[0]);
  reads[1]->moveBefore(dots[0]);
  dots[1]->getOperand(1).getDefiningOp()->moveBefore(dots[0]);
  return PanelReads{reads[0], reads[1]};
}
} // namespace intentdsl::block
