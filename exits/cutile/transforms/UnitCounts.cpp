#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cutile_pipeline {
using namespace mlir;
namespace ct = intentdsl::cutile;
namespace {
Value scalar(Value v) {
  auto b = v.getDefiningOp<ct::TileBroadcast>();
  return b && !isa<ShapedType>(b->getOperand(0).getType()) ? b->getOperand(0) : Value{};
}

// Recognize an exact strip [owner*span + iv, owner*span + iv + step).
// A clamped last sample, an independent predicate or a remapped view must
// keep its original addressing and predicate.
std::optional<std::pair<ct::TileRead, Value>>
completeStrip(scf::ForOp loop, int64_t span, int64_t step) {
  auto *entry = loop->getParentOp();
  if (!isa<ct::TileProgram>(entry))
    return {};
  auto rows = entry->getAttrOfType<IntegerAttr>("block.owners");
  auto tile = entry->getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!rows || !tile || tile.getInt() != 1 || rows.getInt() <= 0 ||
      rows.getInt() > INT32_MAX / span)
    return {};
  auto reads = loop.getBody()->getOps<ct::TileRead>();
  if (!llvm::hasSingleElement(reads))
    return {};
  auto read = *reads.begin();
  auto arg = dyn_cast<BlockArgument>(read->getOperand(0));
  auto fn = loop->getParentOfType<func::FuncOp>();
  auto type = cast<RankedTensorType>(read->getResult(0).getType());
  if (!arg || arg.getOwner() != &fn.front() || read->getNumOperands() != 2 ||
      type.getShape() != ArrayRef<int64_t>{step} ||
      fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
      fn.getArgAttr(arg.getArgNumber(), "kir.source"))
    return {};
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  auto addr = read->getOperand(1).getDefiningOp<ct::TileAddr>();
  if (!strides || strides.asArrayRef() != ArrayRef<int64_t>{1} || !shape ||
      shape.size() != 1 || rows.getInt() * span > shape[0] || !addr ||
      addr->getNumOperands() != 2 || addr->getOperand(0) != arg)
    return {};
  auto offset = addr->getOperand(1).getDefiningOp<arith::AddIOp>();
  if (!offset)
    return {};
  auto lane = offset.getRhs().getDefiningOp<arith::AddIOp>();
  auto start = scalar(offset.getLhs());
  auto reduce = start ? start.getDefiningOp<ct::TileReduce>() : ct::TileReduce{};
  if (!lane || !reduce || scalar(lane.getLhs()) != loop.getInductionVar() ||
      !lane.getRhs().getDefiningOp<ct::TileAxis>() ||
      cast<RankedTensorType>(reduce->getOperand(0).getType()).getNumElements() != 1)
    return {};
  auto mul = reduce->getOperand(0).getDefiningOp<arith::MulIOp>();
  if (!mul)
    return {};
  auto scale = scalar(mul.getRhs());
  auto owner = mul.getLhs().getDefiningOp<arith::AddIOp>();
  if (!scale || getConstantIntValue(scale) != span || !owner ||
      !owner.getRhs().getDefiningOp<ct::TileAxis>())
    return {};
  auto pid = scalar(owner.getLhs());
  if (!pid || !pid.getDefiningOp<ct::TilePid>() ||
      pid.getDefiningOp<ct::TilePid>().getAxis() != 0)
    return {};
  return std::make_pair(read, pid);
}

// The microkernel tests its i32 key against the bin count. Only discard
// a redundant conjunct that tests a lossless extension of the same key.
// In particular an i64 input tested before truncation must keep its mask.
Value activeLanes(ct::TileHistogram hist) {
  auto both = hist.getMask().getDefiningOp<arith::AndIOp>();
  if (!both)
    return hist.getMask();
  auto cmp = both.getRhs().getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult)
    return hist.getMask();
  auto ext = cmp.getLhs().getDefiningOp<arith::ExtSIOp>();
  auto bound = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
  if (!ext || ext.getIn() != hist.getKeys() || !bound)
    return hist.getMask();
  auto limit = dyn_cast<DenseIntElementsAttr>(bound.getValue());
  if (!limit || !limit.isSplat() || limit.getSplatValue<APInt>() != hist.getBins())
    return hist.getMask();
  return both.getLhs();
}

// A local radix product represents one vote by (-128)*(-128). Merge the
// independent groups only once after the member loop, then unscale. The
// limit proves that neither the signed sums nor the final reduction wrap.
void deferGroupMerge(ct::TileHistogram hist) {
  auto loop = dyn_cast<scf::ForOp>(hist->getParentOp());
  if (!loop || loop.getNumResults() != 1 || !hist->hasOneUse() ||
      getConstantIntValue(loop.getLowerBound()) != 0)
    return;
  auto span = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!span || *span <= 0 || !step || *step != 512 || *span % *step ||
      *span > INT32_MAX / (1 << 14))
    return;
  auto sum = dyn_cast<arith::AddIOp>(*hist->getUsers().begin());
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  auto iter = loop.getRegionIterArgs().front();
  if (!sum || sum.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
      !iter.hasOneUse() || !sum->hasOneUse() || sum.getLhs() != iter ||
      yield.getOperand(0) != sum.getResult())
    return;
  auto strip = completeStrip(loop, *span, *step);
  if (!strip)
    return;
  auto [read, pid] = *strip;
  if (!loop.getInductionVar().getType().isInteger(64))
    return;
  auto loc = hist.getLoc();
  OpBuilder b(loop);
  auto shape = RankedTensorType::get({4, int64_t(hist.getBins())}, b.getI32Type());
  auto seed = loop.getInitArgs().front();
  Value init = b.create<arith::ConstantOp>(loc, DenseElementsAttr::get(shape, b.getI32IntegerAttr(0)));
  auto trips = b.create<arith::ConstantIntOp>(loc, *span / *step, 64);
  auto unit = b.create<arith::ConstantIntOp>(loc, 1, 64);
  auto base = b.create<arith::MulIOp>(loc, pid, trips);
  auto increment = loop.getStep();
  loop.getUpperBoundMutable().assign(trips);
  loop.getStepMutable().assign(unit);
  loop.getInitArgsMutable().assign(init);
  iter.setType(shape);
  loop.getResult(0).setType(shape);
  b.setInsertionPointToStart(loop.getBody());
  auto index = b.create<arith::MulIOp>(loc, loop.getInductionVar(), increment);
  loop.getInductionVar().replaceAllUsesExcept(index, index);
  b.setInsertionPoint(read);
  Value panel = b.create<arith::AddIOp>(loc, base, loop.getInductionVar());
  auto loaded = b.create<ct::NativeRectRead>(loc, read->getResult(0).getType(),
      read->getOperand(0), ValueRange{panel}, b.getBoolAttr(false), IntegerAttr{});
  read->replaceAllUsesWith(loaded.getOperation());
  read.erase();
  b.setInsertionPoint(hist);
  auto parts = b.create<ct::RadixGroups>(loc, shape, hist.getKeys(), activeLanes(hist),
                                          hist.getBinsAttr());
  parts->setAttr("intent.implementation", b.getStringAttr("exits/cutile::radix-groups"));
  sum.getRhsMutable().assign(parts.getResult());
  sum.getResult().setType(shape);
  hist.erase();
  b.setInsertionPointAfter(loop);
  auto reduce = b.create<ct::TileReduce>(loc, seed.getType(), loop.getResult(0),
                                        b.getStringAttr("sum"), b.getI64IntegerAttr(0));
  reduce->setAttr("intent.implementation", b.getStringAttr("exits/cutile::row-collective"));
  auto offset = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(cast<RankedTensorType>(seed.getType()), b.getI32IntegerAttr(14)));
  Value total = b.create<arith::ShRSIOp>(loc, reduce.getResult(), offset);
  Value result = b.create<arith::AddIOp>(loc, seed, total);
  loop.getResult(0).replaceAllUsesExcept(result, reduce);
}
} // namespace

void groupUnitCounts(func::FuncOp fn) {
  fn.walk([](ct::TileHistogram hist) { deferGroupMerge(hist); });
}
} // namespace intentdsl::cutile_pipeline
