#include "PanelTiling.h"
#include "OwnerTransferStaging.h"
#include "PanelCoordinates.h"

namespace intentdsl::dsa::panel {
namespace {
// Stage exactly the page-table entries touched by one live token interval.
// The page ordinal is floor(position / P), and its offset is position % P.
// Consecutive boundary crossings therefore advance one table entry even
// when the stored physical page numbers are repeated or out of order.
bool stagePageIndices(PanelTiling &t, OrderedSliceRead op, Strip &strip,
                      const Tile &result, int64_t size, Value first,
                      DenseI64ArrayAttr strides,
                      llvm::function_ref<void()> fallback) {
  auto coords = op.getIndices();
  auto *caps = t.profile.services.get<LocalSupply>();
  if (!caps || !caps->asynchronous || coords.size() < 2 ||
      coords.size() > strides.size() || !t.padding || t.S <= 0 ||
      t.S > UINT16_MAX ||
      size <= 0 || size > INT32_MAX || result.members <= 0 ||
      result.pitch < result.members || result.pitch > INT32_MAX / 4 ||
      strides[1] < result.members || strides[1] > INT32_MAX / 4)
    return false;
  auto buffer = t.padding.getDefiningOp<LocalAllocOp>();
  auto castIndex = coords[0].getDefiningOp<arith::IndexCastOp>();
  auto offset = coords[1].getDefiningOp<arith::RemSIOp>();
  auto read = castIndex ? castIndex.getIn().getDefiningOp<memref::LoadOp>()
                        : memref::LoadOp{};
  if (!buffer || !offset || !read || !read.getType().isInteger(32) ||
      !cast<MemRefType>(t.padding.getType()).getElementType().isF32() ||
      read.getIndices().size() != 1 ||
      buffer.getElementsAttr().getInt() < llvm::divideCeil(t.S + size - 1, size))
    return false;
  auto table = dyn_cast<BlockArgument>(read.getMemRef());
  auto sum = read.getIndices().front().getDefiningOp<arith::AddIOp>();
  if (!table || table.getOwner() != &t.fn.front() || !sum ||
      !independentReadOnlyInput(t.fn, table) ||
      t.dimAttr(table, "block.strides", 0) != 1)
    return false;
  int64_t extent = t.dimAttr(table, "block.shape", 0);
  Value position = offset.getLhs(), origin = sum.getLhs();
  auto quotient = sum.getRhs().getDefiningOp<arith::FloorDivSIOp>();
  if (!quotient) {
    quotient = sum.getLhs().getDefiningOp<arith::FloorDivSIOp>();
    origin = sum.getRhs();
  }
  auto translation = panelCoordinateOffset(position, strip.points.getInductionVar());
  auto period = getConstantIntValue(offset.getRhs());
  if (!period)
    if (auto dim = offset.getRhs().getDefiningOp<memref::DimOp>();
        dim && isa<BlockArgument>(dim.getSource()) && dim.getConstantIndex())
      period = t.dimAttr(dim.getSource(), "block.shape", *dim.getConstantIndex());
  if (!quotient || quotient.getLhs() != position ||
      quotient.getRhs() != offset.getRhs() || extent <= 0 || extent > INT32_MAX ||
      period != size || !translation ||
      (*translation && t.varies(*translation, &strip, false)) ||
      t.varies(origin, &strip, false))
    return false;

  auto zero = t.cI64(0), one = t.cI64(1), page = t.cI64(size);
  auto scalar = [&](Value v) { return t.toI64(t.at(v, &strip, zero, zero, zero)); };
  auto base = scalar(read.getIndices().front());
  auto token = scalar(position);
  auto pages = t.b.create<arith::DivSIOp>(
      t.loc, t.add(t.add(first, strip.count), t.cI64(size - 1)), page);
  Value valid = t.lt(zero, strip.count);
  auto guard = [&](Value v) { valid = t.b.create<arith::AndIOp>(t.loc, valid, v); };
  guard(t.lt(t.cI64(-1), token));
  guard(t.lt(token, t.cI64(INT64_MAX - t.S)));
  guard(t.lt(t.cI64(-1), base));
  guard(t.lt(base, t.sub(t.cI64(extent + 1), pages)));
  t.ifThenElse(valid, {}, [&] {
    // The dedicated padding plane is idle until the reduction consumes
    // this read. Drain its previous use and finish all page transfers
    // before releasing it back to the enclosing panel.
    t.fence(FenceScope::All);
    auto ids = t.nramPtr(t.padding, zero, t.b.getI32Type());
    t.transfer(ids, t.makeAddr(table, {base}, {one}), pages);
    t.fence(FenceScope::Transfer);
    t.forLoop(zero, pages, one, [&](Value index) {
      auto j = t.max(zero, t.sub(t.mul(index, page), first));
      auto intra = t.b.create<arith::SelectOp>(t.loc, t.lt(index, one), first, zero);
      auto count = t.min(t.sub(page, intra), t.sub(strip.count, j));
      SmallVector<Value> cs{t.toI64(t.loadAt(ids, index)), intra};
      for (auto v : coords.drop_front(2))
        cs.push_back(t.toI64(t.at(v, &strip, zero, j, zero)));
      SmallVector<Value> pitches;
      for (auto n : strides.asArrayRef().take_front(coords.size()))
        pitches.push_back(t.cI64(n));
      auto src = t.makeAddr(op.getView(), cs, pitches);
      auto dst = t.offset(result.buffer, t.mul(j, t.cI64(result.pitch)));
      t.b.create<StridedTransferOp>(t.loc, dst, src, t.cI64(result.members),
                                    t.cI64(result.pitch), t.cI64(strides[1]),
                                    t.sub(count, one), true);
    });
  }, fallback);
  return true;
}

struct UsePromotedSlice : OpRewritePattern<OrderedSliceRead> {
  UsePromotedSlice(MLIRContext *ctx, PanelTiling &t)
      : OpRewritePattern(ctx), t(t) {}
  LogicalResult matchAndRewrite(OrderedSliceRead op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("dsa.member_offsets"))
      return failure();
    auto *s = t.stripFor(op);
    OpBuilder::InsertionGuard g(t.b);
    t.b.setInsertionPoint(op);
    auto result = t.destination(op, s);
    result.owner = !s;
    result.token = bool(s);
    if (auto view = op.getView().getDefiningOp<memref::ReinterpretCastOp>()) {
      auto stage = view.getSource().getDefiningOp<scf::ExecuteRegionOp>();
      if (!stage)
        return failure();
      result.buffer = stage.getResult(0);
      if (stage.getNumResults() > 1)
        result.transpose = stage.getResult(1);
    } else if (auto page = op->getAttrOfType<IntegerAttr>("dsa.panel_paged");
               page && s) {
      auto type = cast<MemRefType>(op.getView().getType());
      auto coords = op.getIndices();
      auto strides = t.fn.getArgAttrOfType<DenseI64ArrayAttr>(
          cast<BlockArgument>(op.getView()).getArgNumber(), "block.strides");
      auto pad = [&] {
        t.fillVec(result.buffer, t.cI64(t.S * result.pitch),
                  t.b.create<arith::ConstantOp>(
                      op.getLoc(), t.b.getZeroAttr(type.getElementType())));
        t.fence(FenceScope::Compute);
      };
      auto issue = [&] {
        auto zero = t.cI64(0);
        if (result.pitch != result.members)
          pad();
        else
          t.ifThen(t.lt(s->count, t.cI64(t.S)), pad);

        Value first = t.toI64(t.at(coords[1], s, zero, zero, zero));
        Value pageSize = t.cI64(page.getInt());
        // One DMA per live page segment, including a split starting mid-page.
        auto scalarPages = [&] {
          t.forLoop(zero, t.add(s->count, first), pageSize, [&](Value boundary) {
            Value j = t.max(zero, t.sub(boundary, first));
            SmallVector<Value> cs, st;
            for (auto [i, v] : llvm::enumerate(coords)) {
              cs.push_back(t.toI64(t.at(v, s, zero, j, zero)));
              st.push_back(t.cI64(strides[i]));
            }
            Value count = t.min(t.sub(pageSize, cs[1]), t.sub(s->count, j));
            copyPanel(t.b, op.getLoc(),
                      t.offset(result.buffer, t.mul(j, t.cI64(result.pitch))),
                      t.makeAddr(op.getView(), cs, st), count, result.members,
                      result.pitch, strides[1]);
          });
        };
        if (!stagePageIndices(t, op, *s, result, page.getInt(), first, strides,
                              scalarPages))
          scalarPages();
        t.fence(FenceScope::Transfer);
      };
      if (op->hasAttr("dsa.cached_read")) {
        if (op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets").size() !=
                1 ||
            !t.productCache)
          return op.emitError(
              "cached read must supply a single retained product");
        auto miss =
            t.b.create<arith::CmpIOp>(op.getLoc(), arith::CmpIPredicate::sge,
                                      s->start, t.cI64(t.cacheMembers));
        t.ifThen(miss, issue);
      } else
        issue();
      if (op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets").size() >
          1) {
        result.transpose = t.slot(op, 1, type.getElementType());
        transposePanel(t.b, op.getLoc(), result.transpose, result.buffer, t.S,
                       result.pitch);
        t.fence(FenceScope::Compute);
      }
    } else
      return failure();
    t.publish(op, result, rw);
    return success();
  }
  PanelTiling &t;
};
struct UsePromotedScalar : OpRewritePattern<memref::LoadOp> {
  UsePromotedScalar(MLIRContext *ctx, PanelTiling &t)
      : OpRewritePattern(ctx, 2), t(t) {}
  LogicalResult matchAndRewrite(memref::LoadOp op,
                                PatternRewriter &rw) const override {
    auto stage = op.getMemref().getDefiningOp<scf::ExecuteRegionOp>();
    if (!stage || !t.stripFor(op))
      return failure();
    OpBuilder::InsertionGuard g(t.b);
    t.b.setInsertionPoint(op);
    t.publish(op, {stage.getResult(0), {}, true, true, 0, 0}, rw);
    return success();
  }
  PanelTiling &t;
};
} // namespace

void populateAccessPatterns(RewritePatternSet &patterns, PanelTiling &tiling) {
  patterns.add<UsePromotedSlice, UsePromotedScalar>(patterns.getContext(),
                                                    tiling);
}

} // namespace intentdsl::dsa::panel
