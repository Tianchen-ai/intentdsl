#include "OwnerOperations.h"
#include "../emit/Printer.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::rvv_pipeline {
// Match the def-use graph of an outer-product loop. The CPU schedule still
// owns row grouping, the column loop, the two epilogues and all tails.
bool OrderedLowerer::registerProducts(Operation &op) {
  auto loop = cast<scf::ForOp>(op);
  auto n = loop.getNumResults();
  auto depth = getConstantIntValue(loop.getUpperBound());
  if (!n || n > 16 || !depth || *depth <= 0 ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return false;
  auto packet = dyn_cast<VectorType>(loop.getResult(0).getType());
  if (!packet || packet.getRank() != 1 || packet.isScalable() ||
      !packet.getElementType().isF32() || packet.getNumElements() > 32)
    return false;
  auto typed = intentdsl::rvvhost::memberVectorType(packet);
  auto matrix = [&](Value base, unsigned axis) {
    auto arg = dyn_cast<BlockArgument>(base);
    auto t = dyn_cast<MemRefType>(base.getType());
    return t && t.getRank() == 2 && t.getElementType().isF16() && arg &&
           arg.getOwner() == &fn.front() && values.count(base) &&
           dimOf(base, "cpu.shape", axis) == *depth;
  };
  SmallVector<Value> rows, panels;
  DenseSet<Operation *> used;
  Value source, column;
  auto yielded = loop.getBody()->getTerminator();
  for (unsigned i = 0; i < n; ++i) {
    auto fma = yielded->getOperand(i).getDefiningOp<vector::FMAOp>();
    auto init = loop.getInitArgs()[i].getDefiningOp<arith::ConstantOp>();
    auto zeros = init ? dyn_cast<DenseFPElementsAttr>(init.getValue()) : DenseFPElementsAttr();
    if (!fma || fma->getBlock() != loop.getBody() || fma.getType() != packet ||
        fma.getAcc() != loop.getRegionIterArgs()[i] || !zeros ||
        !zeros.isSplat() || !zeros.getSplatValue<APFloat>().isPosZero())
      return false;
    auto broadcast = fma.getLhs().getDefiningOp<vector::BroadcastOp>();
    auto right = fma.getRhs().getDefiningOp<arith::ExtFOp>();
    if (!broadcast || !right) return false;
    auto left = broadcast.getSource().getDefiningOp<arith::ExtFOp>();
    auto x = left ? left.getIn().getDefiningOp<memref::LoadOp>() : memref::LoadOp();
    auto w = right.getIn().getDefiningOp<vector::TransferReadOp>();
    if (!x || !w || !matrix(x.getMemRef(), 1) || !matrix(w.getSource(), 0) ||
        w.getMask() || !w.isDimInBounds(0) || !w.getPermutationMap().isMinorIdentity() ||
        dimOf(w.getSource(), "cpu.strides", 1) != 1 ||
        x.getIndices()[1] != loop.getInductionVar() ||
        w.getIndices()[0] != loop.getInductionVar())
      return false;
    Value row = x.getIndices()[0], col = w.getIndices()[1];
    if (!values.count(row) || !values.count(col)) return false;
    if (!i) {
      source = x.getMemRef();
      column = col;
      panels.push_back(w.getSource());
    }
    if (x.getMemRef() != source || col != column) return false;
    if (panels.size() == 1 && w.getSource() == panels[0])
      rows.push_back(row);
    else {
      if (panels.size() == 1) panels.push_back(w.getSource());
      if (w.getSource() != panels[1] || i >= 2 * rows.size() || row != rows[i - rows.size()])
        return false;
    }
    for (Operation *node : {x.getOperation(), left.getOperation(), broadcast.getOperation(),
                            w.getOperation(), right.getOperation(), fma.getOperation()})
      used.insert(node);
  }
  if (rows.size() > 8 || rows.size() * panels.size() != n) return false;
  for (auto &inst : loop.getBody()->without_terminator())
    if (!used.contains(&inst) && !isa<arith::ConstantOp>(inst)) return false;
  bool reassoc = loop->hasAttrOfType<UnitAttr>("cpu.reassoc_dot") &&
                 !fn->hasAttr("kir.strict_numerics");
  int64_t width = packet.getNumElements(), stream = 0, group = 1;
  // The whole RHS row fits in one packet. K is contiguous along the
  // left and the right has no padding between consecutive tuples.
  // Amortize the reductions over at least eight chunks per output lane.
  if (reassoc && wideningFma && registerLanes >= 4 &&
      (width == 1 || width == 2 || width == 4) &&
      dimOf(source, "cpu.strides", 1) == 1 &&
      llvm::all_of(panels, [&](Value v) {
        return dimOf(v, "cpu.shape", 1) == width && dimOf(v, "cpu.strides", 0) == width;
      })) {
    // Keep row and lane grouping identical for independent and paired
    // traversals. Only the latter may reuse the input stream.
    for (int64_t r : {4, 2, 1}) {
      if (rows.size() % r) continue;
      for (int64_t g : {4, 2, 1}) {
        if (g > productGroups || *depth < 8 * registerLanes * g * width ||
            rvvhost::streamRegisters(r, width, 2, g) > registerBudget)
          continue;
        stream = r;
        group = g;
        break;
      }
      if (stream) break;
    }
  }
  for (auto &row : rows) row = values.at(row).v;
  for (auto &panel : panels) panel = values.at(panel).v;
  // Two independent, short column packets can occupy disjoint lanes of
  // one register. Keep the source order of the K loop and each FP32 sum.
  bool join = !stream && wideningFma && panels.size() == 2 &&
              packet.getNumElements() <= registerLanes / 2;
  auto local = b.create<rvvhost::TaskRegisterProductsOp>(
      op.getLoc(), SmallVector<Type>(n, typed), values.at(source).v,
      values.at(column).v, rows, panels, *depth, wideningFma, join, reassoc, stream, group);
  local->setAttr("intent.implementation", b.getStringAttr("exits/rvv::register-products"));
  local->setAttr("accumulator_type", TypeAttr::get(packet.getElementType()));
  for (auto [result, product] : llvm::zip_equal(loop.getResults(), local.getProducts()))
    values[result] = {product, formatTaskType(typed)};
  return true;
}
} // namespace intentdsl::rvv_pipeline
