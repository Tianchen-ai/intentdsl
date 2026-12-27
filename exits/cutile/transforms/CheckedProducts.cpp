#include "intentdsl/levels/execution/block/ir/PanelReads.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>

namespace intentdsl::cutile_pipeline {
using namespace mlir;
namespace {
bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}

// A header may fetch an immutable rectangle before dispatch. Native
// rectangles zero-pad the boundary. Require a fixed layout, an independent
// allocation and a read of that input on both paths. Do not speculate a
// gather, an output view or a producer of the dispatch condition.
bool immutableRectangle(func::FuncOp fn, scf::IfOp branch, Operation *read) {
  auto base = dyn_cast<BlockArgument>(read->getOperand(0));
  if (!base || base.getOwner() != &fn.front() ||
      fn.getArgAttr(base.getArgNumber(), "kir.indexing"))
    return false;
  auto group = fn.getArgAttrOfType<IntegerAttr>(base.getArgNumber(), "block.alias_group");
  if (!group || group.getInt() < 0)
    return false;
  // The trailing bounds allocation belongs to the compiler. All user
  // arguments, including outputs, must have known alias information.
  for (auto other : fn.getArguments().drop_back()) {
    if (base == other || !isa<MemRefType>(other.getType()))
      continue;
    auto id = fn.getArgAttrOfType<IntegerAttr>(other.getArgNumber(), "block.alias_group");
    if (!id || id.getInt() < 0 || id == group)
      return false;
  }
  bool literalRead = false;
  for (auto *user : base.getUsers()) {
    // The enclosing program lists its input views in the argument table.
    if (user == &fn.front().front() && named(user, "ct_src.tile_program"))
      continue;
    if (!named(user, "ct_src.rect_read"))
      return false;
    literalRead |= user->getBlock() == branch.elseBlock();
  }
  return literalRead;
}

bool productRange(scf::ForOp loop) {
  if (getConstantIntValue(loop.getStep()) != 1)
    return false;
  bool update = false;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions() || (!named(&op, "ct_src.rect_read") && !isMemoryEffectFree(&op)))
      return false;
    update |= named(&op, "ct_src.tile_dot") && op.getNumOperands() == 3;
  }
  return update;
}

} // namespace

// Keep the literal arm and all stores under the original CTA-uniform
// predicate. Only move the initial chain of read-only product loops.
// A failed guard gives each loop [lower,lower), even when a diagonal
// tail has a nonzero origin. TileIR can then pipeline each loop without
// placing the TMA barriers in mutually exclusive regions.
void predicateCheckedRanges(func::FuncOp fn, unsigned userArgs) {
  auto &entry = fn.front().front();
  if (fn.getNumArguments() != userArgs + 1 ||
      !fn->hasAttr("ct_src.fixed_projection") || !entry.hasAttr("block.value_bounds") ||
      !entry.hasAttr("block.pair_axis"))
    return;
  for (auto branch : entry.getRegion(0).front().getOps<scf::IfOp>()) {
    if (branch.getNumResults() || !branch.elseBlock())
      continue;
    SmallVector<Operation *> header;
    SmallVector<scf::ForOp> loops;
    for (auto &op : branch.thenBlock()->without_terminator()) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (!productRange(loop))
          break;
        loops.push_back(loop);
      } else if (loops.empty() && !op.getNumRegions() &&
                 (isPure(&op) || (named(&op, "ct_src.rect_read") &&
                                  immutableRectangle(fn, branch, &op)))) {
        header.push_back(&op);
      } else {
        break;
      }
    }
    if (loops.empty())
      continue;
    for (auto *op : header)
      op->moveBefore(branch);
    OpBuilder b(branch);
    for (auto loop : loops) {
      auto end = b.create<arith::SelectOp>(loop.getLoc(), branch.getCondition(),
                                           loop.getUpperBound(), loop.getLowerBound());
      loop.setUpperBound(end);
      loop->moveBefore(branch);
    }
    return;
  }
}

// Keep both independent transfers in the same unmasked prefix iteration.
// Give each read a short lookahead hint when the pair issues together.
void issuePrefixReads(func::FuncOp fn, int64_t capacity) {
  auto &entry = fn.front().front();
  auto pipeline = entry.getAttrOfType<BoolAttr>("block.segment_pipeline");
  if (!pipeline || !pipeline.getValue() || !entry.hasAttr("block.prefix_bound") ||
      !entry.hasAttr("block.joint_moment") || entry.hasAttr("block.value_bounds") ||
      fn->hasAttr("kir.strict_numerics") || entry.hasAttr("block.segment_score_lookahead"))
    return;
  for (auto loop : entry.getRegion(0).front().getOps<scf::ForOp>()) {
    if (getConstantIntValue(loop.getLowerBound()) != 0 || getConstantIntValue(loop.getStep()) != 1)
      continue;
    auto pair = intentdsl::block::issuePanelReads(
        loop, capacity, "ct_src.rect_read", [](Operation *op) {
          auto tma = op->getAttrOfType<BoolAttr>("allow_tma");
          return tma && tma.getValue() && !op->hasAttr("ct_src.order");
        });
    if (pair) {
      Builder b(fn.getContext());
      for (Operation *op : *pair)
        op->setAttr("latency", b.getI32IntegerAttr(2));
    }
  }
}

// A dependent gather has an extra memory edge before the payload can
// issue. Reserve space for both panels and their consumers. Only raise
// the payload latency hint; staging the index stream itself stretches
// the live ranges of every dependent address and can cause spills.
void scheduleIndirectPanels(func::FuncOp fn, int64_t registerWords) {
  auto &entry = fn.front().front();
  auto pipeline = entry.getAttrOfType<BoolAttr>("block.segment_pipeline");
  if (!pipeline || !pipeline.getValue() || registerWords <= 0)
    return;
  fn.walk([&](scf::ForOp loop) {
    if (!loop->hasAttr("block.runtime_range") ||
        getConstantIntValue(loop.getLowerBound()) != 0)
      return;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (!named(&op, "ct_src.tile_dot"))
        continue;
      auto *read = op.getOperand(1).getDefiningOp();
      if (!named(read, "ct_src.tile_read") || read->getBlock() != loop.getBody() ||
          read->getNumOperands() != 2)
        continue;
      auto tile = dyn_cast<RankedTensorType>(read->getResult(0).getType());
      auto *addr = read->getOperand(1).getDefiningOp();
      if (!tile || !tile.hasStaticShape() || tile.getRank() != 2 ||
          tile.getElementTypeBitWidth() != 16 || tile.getNumElements() > registerWords / 4 ||
          !named(addr, "ct_src.tile_address"))
        continue;
      for (Value axis : addr->getOperands().drop_front()) {
        auto extension = axis.getDefiningOp<arith::ExtSIOp>();
        if (!extension)
          continue;
        auto *flat = extension.getIn().getDefiningOp();
        if (!named(flat, "ct_src.reshape"))
          continue;
        auto *expand = flat->getOperand(0).getDefiningOp();
        if (!named(expand, "ct_src.tile_broadcast"))
          continue;
        Value slots = expand->getOperand(0);
        auto *index = slots.getDefiningOp();
        auto ids = dyn_cast<RankedTensorType>(slots.getType());
        if (!named(index, "ct_src.tile_read") || index->getBlock() != loop.getBody() ||
            index->getNumOperands() != 2 || !ids || ids.getRank() != 1 ||
            ids.getDimSize(0) < 2 || ids.getDimSize(0) >= tile.getDimSize(0))
          continue;
        read->setAttr("ct_src.latency", Builder(fn.getContext()).getI32IntegerAttr(6));
        break;
      }
    }
  });
}

void orderProductLoads(func::FuncOp fn) {
  auto &entry = fn.front().front();
  if (!entry.hasAttr("block.value_bounds") || !entry.hasAttr("block.pair_axis"))
    return;
  Builder b(fn.getContext());
  entry.walk([&](Operation *dot) {
    if (!named(dot, "ct_src.tile_dot"))
      return;
    auto *reshape = dot->getOperand(1).getDefiningOp();
    if (!named(reshape, "ct_src.reshape") || !reshape->hasOneUse())
      return;
    auto *read = reshape->getOperand(0).getDefiningOp();
    if (!named(read, "ct_src.rect_read") || !read->hasOneUse() ||
        read->hasAttr("ct_src.order") || !read->getParentOfType<scf::ForOp>())
      return;
    bool transpose = dot->getAttrOfType<BoolAttr>("transpose_rhs").getValue();
    read->setAttr("latency", b.getI32IntegerAttr(transpose ? 2 : 4));
    if (!transpose)
      return;
    // Unit outer axes guarantee that flattening them commutes with the
    // last-two-axis permutation. Permute tile indices and shape together.
    auto tile = cast<RankedTensorType>(read->getResult(0).getType());
    auto rhs = cast<RankedTensorType>(reshape->getResult(0).getType());
    auto rank = tile.getRank();
    if (rank < 2 || rhs.getRank() != 2 || tile.getShape().take_back(2) != rhs.getShape() ||
        !llvm::all_of(tile.getShape().drop_back(2), [](int64_t n) { return n == 1; }))
      return;
    SmallVector<int64_t> order(rank), shape(tile.getShape());
    std::iota(order.begin(), order.end(), 0);
    std::swap(order[rank - 2], order[rank - 1]);
    std::swap(shape[rank - 2], shape[rank - 1]);
    read->setAttr("ct_src.order", b.getDenseI64ArrayAttr(order));
    Value row = read->getOperand(rank - 1);
    read->setOperand(rank - 1, read->getOperand(rank));
    read->setOperand(rank, row);
    read->getResult(0).setType(RankedTensorType::get(shape, tile.getElementType()));
    reshape->getResult(0).setType(RankedTensorType::get(ArrayRef<int64_t>(shape).take_back(2),
                                                       tile.getElementType()));
    dot->setAttr("transpose_rhs", b.getBoolAttr(false));
  });
}
} // namespace intentdsl::cutile_pipeline
