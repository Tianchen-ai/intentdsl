#include "OwnerTiles.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"

namespace intentdsl::block {
namespace {
// A panel of independent vectors is normally [owner, member]. A serial
// reduction over the long trailing axis may then span the entire CTA,
// requiring a shared-memory exchange on every dependency. Make the small
// independent axis contiguous for the lifetime of the loop instead.
struct CarryLayout {
  OwnerTiles &t;
  scf::ForOp loop;
  RankedTensorType state;
  llvm::SetVector<Value> captures;
  CarryLayout(OwnerTiles &t, scf::ForOp loop) : t(t), loop(loop) {}
  Type swap(Type ty) {
    auto x = cast<RankedTensorType>(ty);
    return t.shaped({x.getDimSize(1), x.getDimSize(0)}, x.getElementType());
  }
  Value transpose(Value x) {
    return t.op("transpose", x, swap(x.getType()))->getResult(0);
  }
  bool match() {
    if (loop.getNumResults() != 1)
      return false;
    state = dyn_cast<RankedTensorType>(loop.getResult(0).getType());
    if (!state || state.getRank() != 2 || !state.hasStaticShape() ||
        !state.getElementType().isF32() || state.getDimSize(0) != t.rows ||
        state.getDimSize(1) <= t.rows)
      return false;
    bool reduced = false;
    captures.insert(loop.getInitArgs()[0]);
    for (auto &op : loop.getBody()->without_terminator()) {
      if (op.getNumRegions() || op.getNumResults() > 1)
        return false;
      bool input = false, output = false;
      for (auto v : op.getOperands()) {
        auto ty = dyn_cast<RankedTensorType>(v.getType());
        if (!ty || ty.getRank() != 2)
          continue;
        if (ty.getShape() != state.getShape())
          return false;
        input = true;
        if (loop.isDefinedOutsideOfLoop(v))
          captures.insert(v);
      }
      if (op.getNumResults()) {
        auto ty = dyn_cast<RankedTensorType>(op.getResult(0).getType());
        output = ty && ty.getRank() == 2;
        if (output && ty.getShape() != state.getShape())
          return false;
      }
      if (!input)
        continue;
      if (op.getName().stripDialect() == "tile_reduce") {
        auto axis = op.getAttrOfType<IntegerAttr>("axis");
        if (!axis || axis.getInt() != 1 || output)
          return false;
        reduced = true;
      } else if (!output || !op.hasTrait<OpTrait::Elementwise>() ||
                 !isMemoryEffectFree(&op))
        return false;
    }
    return reduced && !loop.isDefinedOutsideOfLoop(loop.getYieldedValues()[0]);
  }
  void rewrite() {
    OpBuilder &b = t.b;
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(loop);
    IRMapping map;
    for (auto x : captures)
      map.map(x, transpose(x));
    auto next = b.create<scf::ForOp>(
        loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(),
        loop.getStep(), ValueRange{map.lookup(loop.getInitArgs()[0])});
    next->setAttrs(loop->getAttrs());
    b.setInsertionPointToStart(next.getBody());
    map.map(loop.getBody()->getArguments(), next.getBody()->getArguments());
    for (auto &op : loop.getBody()->without_terminator()) {
      auto *made = b.clone(op, map);
      auto tag = op.getName().stripDialect();
      if (tag == "tile_reduce") {
        if (cast<RankedTensorType>(op.getOperand(0).getType()).getRank() == 2)
          made->setAttr("axis", b.getI64IntegerAttr(0));
        continue;
      }
      if (!op.getNumResults())
        continue;
      auto ty = dyn_cast<RankedTensorType>(op.getResult(0).getType());
      if (!ty || ty.getRank() != 2)
        continue;
      auto v = made->getResult(0);
      if (tag == "tile_broadcast") {
        auto axis = op.getAttrOfType<IntegerAttr>("axis").getInt();
        if (axis >= 0)
          made->setAttr("axis", b.getI64IntegerAttr(1 - axis));
        v.setType(swap(ty));
      } else if (op.hasTrait<OpTrait::Elementwise>() && op.getNumOperands())
        v.setType(swap(ty));
      else
        map.map(op.getResult(0), transpose(v));
    }
    b.create<scf::YieldOp>(loop.getLoc(),
                           map.lookup(loop.getYieldedValues()[0]));
    b.setInsertionPointAfter(next);
    loop.getResult(0).replaceAllUsesWith(transpose(next.getResult(0)));
    loop.erase();
  }
};
} // namespace
void orientReductionCarries(OwnerTiles &tiles) {
  if (tiles.rows < 1 || tiles.rows > 16 ||
      tiles.fn->hasAttr("kir.strict_numerics"))
    return;
  SmallVector<scf::ForOp> work;
  tiles.program->walk([&](scf::ForOp loop) { work.push_back(loop); });
  for (auto loop : work) {
    CarryLayout candidate(tiles, loop);
    if (!candidate.match())
      continue;
    // Grouped array reads are unpacked directly into member-major
    // panels. Pointer-based reads retain a contiguous member axis and
    // overlap access to the next independent input window instead.
    if (tiles.access.groupedPanel && tiles.rows > 1)
      candidate.rewrite();
    else if (!tiles.access.groupedPanel)
      loop->setAttr("block.pipeline_stages", tiles.b.getI64IntegerAttr(2));
  }
}
} // namespace intentdsl::block
