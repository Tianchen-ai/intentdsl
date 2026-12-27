#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/SegmentTiles.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"

namespace intentdsl::triton_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;
namespace {
bool product(Operation *op) {
  return op && op->getName().getStringRef() == "triton_src.tile_dot" &&
         op->getAttrOfType<StringAttr>("intent.implementation") == "exits/triton::native-dot";
}

constexpr StringLiteral part = "triton_src.warp_half";

Value source(Value tile, int64_t side, bool transposed) {
  auto *op = tile.getDefiningOp();
  if (transposed) {
    if (!op || op->getName().getStringRef() != "triton_src.transpose")
      return {};
    op = op->getOperand(0).getDefiningOp();
  }
  if (!op || op->getName().getStringRef() != "triton_src.tile_half")
    return {};
  auto selected = op->getAttrOfType<IntegerAttr>("side");
  if (!selected || selected.getInt() != side)
    return {};
  return op->getOperand(0);
}

Value transpose(OpBuilder &b, Location loc, Value panel) {
  auto t = cast<RankedTensorType>(panel.getType());
  OperationState state(loc, "triton_src.transpose");
  state.addOperands(panel);
  state.addTypes(RankedTensorType::get({t.getDimSize(1), t.getDimSize(0)}, t.getElementType()));
  return b.create(state)->getResult(0);
}

Value half(OpBuilder &b, Location loc, Value panel, unsigned side) {
  auto t = cast<RankedTensorType>(panel.getType());
  int64_t width = t.getDimSize(1) / 2;
  OperationState state(loc, "triton_src.tile_half");
  state.addOperands(panel);
  state.addTypes(RankedTensorType::get({t.getDimSize(0), width}, t.getElementType()));
  state.addAttribute("side", b.getI64IntegerAttr(side));
  state.addAttribute("width", b.getI64IntegerAttr(width));
  return b.create(state)->getResult(0);
}

// The warp-level MMA layout places its warps along M. Each warp loads
// its own copy of B. During a paired traversal the first product retains
// its invariant A panel while its FP32 scores are narrowed for the next
// product. Count packed half operands and FP32 planes in register words.
bool exceedsLaneBudget(Operation *dot, int64_t m, int64_t k, int64_t depth,
                       const intentdsl::block::ReplicatedOperand &layout) {
  auto a = dyn_cast<RankedTensorType>(dot->getOperand(0).getType());
  auto b = dyn_cast<RankedTensorType>(dot->getOperand(1).getType());
  auto c = dyn_cast<RankedTensorType>(dot->getOperand(2).getType());
  if (!a || !b || !c || a.getShape() != ArrayRef<int64_t>{m, k} ||
      b.getRank() != 2 || b.getDimSize(0) != k || b.getElementType() != a.getElementType() ||
      !c.getElementType().isF32() || !(a.getElementType().isF16() || a.getElementType().isBF16()))
    return false;
  int64_t n = b.getDimSize(1);
  if (n < 16 || n > 256 || n % 8 || c.getShape() != ArrayRef<int64_t>{m, n})
    return false;
  auto live = layout.words(m, k, depth, n);
  return live.peak() > layout.laneLimit &&
         live.distributed + live.replicated / 2 <= layout.laneLimit;
}
} // namespace

LogicalResult splitWarpProducts(func::FuncOp fn, const TargetProfile &profile) {
  if (!profile.features.count("split-warp-products") || fn->hasAttr("kir.strict_numerics"))
    return success();
  auto &entry = fn.front().front();
  auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto span = entry.getAttrOfType<IntegerAttr>("block.token_span");
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  if (!machine || !rows || !span || !entry.hasAttr("block.pair_axis") ||
      !entry.hasAttr("block.joint_moment"))
    return success();
  int64_t m = rows.getInt(), k = span.getInt();
  if (m < 16 || m > 256 || k < 32 || k > 256 || k % 32 || machine->warpSize != 32)
    return success();
  // The halves must end on a native K=16 instruction boundary. Each
  // following MMA starts with the exact FP32 result of the preceding
  // instruction sequence, without changing order or adding a reduction.
  auto *layout = profile.services.get<intentdsl::block::ReplicatedOperand>();
  if (!layout || machine->warpSize != layout->groupSize)
    return success();
  SmallVector<Operation *> candidates;
  // The final diagonal may have a single iteration and be peeled into
  // its enclosing block. That copy shares the register allocation.
  DenseMap<Block *, int64_t> depths;
  entry.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!product(op))
      return;
    auto &depth = depths[op->getBlock()];
    auto orientation = op->getAttrOfType<BoolAttr>("transpose_rhs");
    if (!orientation)
      return;
    if (orientation.getValue()) {
      auto a = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto loop = op->getParentOfType<scf::ForOp>();
      depth = a && a.getRank() == 2 && a.getDimSize(0) == m &&
              (a.getElementType().isBF16() || a.getElementType().isF16()) &&
              (!loop || loop.isDefinedOutsideOfLoop(op->getOperand(0))) ? a.getDimSize(1) : 0;
    } else if (op->getNumOperands() == 3 && depth > 0 && depth <= 256 &&
               exceedsLaneBudget(op, m, k, depth, *layout)) {
      candidates.push_back(op);
    }
  });
  for (auto *original : candidates) {
    OpBuilder b(original);
    auto loc = original->getLoc();
    auto rhs = transpose(b, loc, original->getOperand(1));
    auto acc = original->getOperand(2);
    for (unsigned side : {0u, 1u}) {
      auto left = half(b, loc, original->getOperand(0), side);
      auto right = transpose(b, loc, half(b, loc, rhs, side));
      auto *dot = b.clone(*original);
      dot->setOperands({left, right, acc});
      dot->setAttr(part, b.getI64IntegerAttr(side));
      if (failed(verifyContractOp(dot, profile)))
        return failure();
      acc = dot->getResult(0);
    }
    original->getResult(0).replaceAllUsesWith(acc);
    original->erase();
    entry.setAttr("triton_src.warp_panels", b.getUnitAttr());
  }
  return success();
}

LogicalResult verifyWarpProducts(func::FuncOp fn, const TargetProfile &profile) {
  auto &entry = fn.front().front();
  bool marked = entry.hasAttr("triton_src.warp_panels");
  if (marked && (!profile.features.count("split-warp-products") ||
                 fn->hasAttr("kir.strict_numerics") || !entry.hasAttr("block.joint_moment")))
    return fn.emitError("warp panel split is not enabled for this launch");
  unsigned halves[2] = {};
  auto status = entry.walk([&](Operation *op) {
    if (!op->hasAttr(part))
      return WalkResult::advance();
    auto id = op->getAttrOfType<IntegerAttr>(part);
    auto orientation = op->getAttrOfType<BoolAttr>("transpose_rhs");
    if (!marked || !id || id.getInt() < 0 || id.getInt() > 1 || !product(op) ||
        op->getNumOperands() != 3 || !orientation || orientation.getValue() ||
        failed(verifyContractOp(op, profile)))
      return WalkResult::interrupt();
    ++halves[id.getInt()];
    if (!id.getInt())
      return WalkResult::advance();
    auto *first = op->getOperand(2).getDefiningOp();
    if (!product(first) || !first->hasOneUse() || first->getBlock() != op->getBlock() ||
        first->getAttr(part) != Builder(fn.getContext()).getI64IntegerAttr(0))
      return WalkResult::interrupt();
    for (unsigned i : {0u, 1u}) {
      Value whole = source(first->getOperand(i), 0, i == 1);
      if (!whole || whole != source(op->getOperand(i), 1, i == 1))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (status.wasInterrupted() || halves[0] != halves[1] || bool(halves[0]) != marked)
    return fn.emitError("warp MMA halves must cover consecutive panels of the same inputs");
  return success();
}
} // namespace intentdsl::triton_pipeline
