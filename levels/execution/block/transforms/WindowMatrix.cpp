#include "MatrixPlacement.h"
#include "MatrixTileOps.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"

namespace intentdsl::block {
namespace {
Value contractWindow(Tiles &t, MatrixAccess &p, const MatrixTarget &caps,
                     const MatrixCoordinates &coordinates, MatrixOutput &output) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [row, col, gp, validRow, validCol] = coordinates;
  auto op = cast<iblock::MatrixWindowContract>(p.dot);
  auto x = op.getLhs(), basis = op.getRhs(), dt = op.getCoefficients(),
       decay = op.getPrefix();
  int64_t heads = std::max<int64_t>(1, t.shape(dt)[1]),
          chunks = std::max<int64_t>(1, t.shape(dt)[2]), k = p.shape[2],
          bk = p.tile[2];
  auto headIndex = b.create<arith::DivUIOp>(loc, gp, t.integer(heads));
  Value head = b.create<arith::RemUIOp>(loc, gp, t.integer(heads));
  Value batch = b.create<arith::DivUIOp>(loc, headIndex, t.integer(chunks));
  Value chunk = b.create<arith::RemUIOp>(loc, headIndex, t.integer(chunks));
  output.prefix.assign({batch, chunk, head});
  Value group =
      b.create<arith::DivUIOp>(loc, head, t.integer(op.getHeadGroup()));
  if (k == 0)
    return zeroTile(t, {p.tile[0], p.tile[1]});
  using Transfer = MatrixTarget::GlobalTransfer;
  bool full = k > 0 && k % bk == 0 && p.shape[0] > 0 && p.shape[1] > 0 &&
              p.rank(x) == 4 && p.rank(basis) == 4 &&
              p.rank(dt) == 4 && p.rank(decay) == 4;
  auto transfer = full && p.dot.hasAttr("block.encoded_panel")
                      ? caps.globalTransfer
                      : Transfer::None;
  SmallVector<int64_t> xShape, xStrides, basisShape, basisStrides;
  SmallVector<int64_t> xTile{1, bk, 1, p.tile[0]}, basisTile{1, bk, 1, p.tile[1]};
  if (transfer == Transfer::Descriptor) {
    auto compatible = [&](Value view, auto &shape, auto &strides, auto &tile) {
      auto bytes = llvm::divideCeil(
          cast<MemRefType>(view.getType()).getElementTypeBitWidth(), 8);
      return matrixDescriptorLayout(view, t.fn, shape, strides) &&
             matrixDescriptorCompatible(shape, strides, tile, bytes);
    };
    if (!caps.allowTensorMemory || !compatible(x, xShape, xStrides, xTile) ||
        !compatible(basis, basisShape, basisStrides, basisTile))
      transfer = Transfer::None;
  }
  Value last = t.read(
      decay, t.address(decay, {batch, head, chunk, t.integer(k - 1)},
                        {-1, -1, -1, -1}));
  // The register operand of an asynchronous matrix product can consume
  // the mapped tile directly. Keep K in the original order and publish
  // the accumulator in its logical orientation after the last panel.
  auto groupRows = p.dot.getAttrOfType<IntegerAttr>("block.map_left");
  bool flip = full && groupRows && groupRows.getInt() > 0 &&
              p.tile[1] % groupRows.getInt() == 0 &&
              transfer == Transfer::Rectangular &&
              kir::permitsContraction(t.fn) &&
              !kir::requiresSourceDot(&p.dot, t.elem(basis.getType()));
  auto transpose = [&](Value value) -> Value {
    auto shape = cast<RankedTensorType>(value.getType());
    return b.create<iblock::MatrixTranspose>(
        loc, t.shaped({shape.getDimSize(1), shape.getDimSize(0)}, t.elem(value.getType())), value);
  };
  auto init = flip ? zeroTile(t, {p.tile[1], p.tile[0]}) : zeroTile(t, {p.tile[0], p.tile[1]});
  auto product = foldMatrixTiles(t, llvm::divideCeil(k, bk), init,
      [&](Value it, Value carry) {
        Value member =
            t.stepped(b.create<arith::MulIOp>(loc, it, t.integer(bk)), bk);
        auto start = b.create<arith::MulIOp>(loc, chunk, t.integer(k));
        auto seq = b.create<arith::AddIOp>(
            loc, t.like(start, member.getType()), member);
        // K is local to a complete window. Prove M and N independently:
        // a full reduction never makes a partial output panel in bounds.
        Value valid;
        if (!full)
          valid = compareTile(t, arith::CmpIPredicate::slt, member, t.integer(k));
        Value lhs, rhs;
        if (transfer == Transfer::Rectangular) {
          Value outer = b.create<arith::MulIOp>(loc, chunk, t.integer(k / bk));
          Value panel = b.create<arith::AddIOp>(loc, outer, it);
          lhs = readMatrixRectangle(t, x, {batch, panel, head, t.pid(0)}, xTile, caps.allowTensorMemory);
          rhs = readMatrixRectangle(t, basis, {batch, panel, group, t.pid(1)}, basisTile,
                     caps.allowTensorMemory);
        } else if (transfer == Transfer::Descriptor) {
          Value depth = b.create<arith::AddIOp>(
              loc, start, b.create<arith::MulIOp>(loc, it, t.integer(bk)));
          Value m = b.create<arith::MulIOp>(loc, t.pid(0), t.integer(p.tile[0]));
          Value n = b.create<arith::MulIOp>(loc, t.pid(1), t.integer(p.tile[1]));
          lhs = readMatrixDescriptor(t, x, {batch, depth, head, m},
                                     xShape, xStrides, xTile);
          rhs = readMatrixDescriptor(t, basis, {batch, depth, group, n},
                                     basisShape, basisStrides, basisTile);
        } else {
          auto left = t.address(x, {batch, seq, head, row}, {-1, 1, -1, 0});
          auto right = t.address(basis, {batch, seq, group, col}, {-1, 0, -1, 1});
          // Retain the two-axis predicate on the partial side. Its lanes
          // may be rounded up even when all coefficients are in bounds.
          if (full && (p.shape[0] % p.tile[0] || p.shape[1] % p.tile[1]))
            valid = compareTile(t, arith::CmpIPredicate::slt, member, t.integer(k));
          lhs = full && p.shape[0] % p.tile[0] == 0
                    ? t.read(x, left)
                    : t.read(x, left, matrixMask(t, validRow, valid));
          rhs = full && p.shape[1] % p.tile[1] == 0
                    ? t.read(basis, right)
                    : t.read(basis, right, matrixMask(t, valid, validCol));
        }
        if (transfer != Transfer::None) {
          lhs = reshapeMatrixTile(t, lhs, {bk, p.tile[0]});
          if (!flip)
            lhs = transpose(lhs);
          rhs = reshapeMatrixTile(t, rhs, {bk, p.tile[1]});
        }
        auto readCoefficient = [&](Value tensor) -> Value {
          if (transfer == Transfer::Rectangular)
            return reshapeMatrixTile(t, readMatrixRectangle(t, tensor, {batch, head, chunk, it},
                                      {1, 1, 1, bk}, false), {bk});
          Value address = t.address(tensor, {batch, head, chunk, member}, {-1, -1, -1, 0});
          return full ? t.read(tensor, address) : t.read(tensor, address, valid);
        };
        auto &body = op.getMap().front();
        auto ty = cast<RankedTensorType>(rhs.getType());
        // Project each SSA operation onto just the axes it depends on.
        // The basis varies along K and N, the two member views only along
        // K, and the endpoint is uniform. Broadcast a coefficient at its
        // first matrix consumer, after its arithmetic and rounding.
        IRMapping values;
        for (auto [arg, val] :
             llvm::zip(body.getArguments(),
                       SmallVector<Value>{rhs, readCoefficient(dt),
                                          readCoefficient(decay), last}))
          values.map(arg, val);
        auto expand = [&](Value v, RankedTensorType shape) {
          return t.like(v, shape.clone(t.elem(v.getType())),
                        isa<ShapedType>(v.getType()) ? 0 : -1);
        };
        for (auto &old : body.without_terminator()) {
          if (isa<arith::ConstantOp>(old)) {
            values.map(old.getResult(0), b.clone(old)->getResult(0));
            continue;
          }
          bool matrix = llvm::any_of(old.getOperands(), [&](Value operand) {
            auto type = dyn_cast<RankedTensorType>(values.lookup(operand).getType());
            return type && type.getRank() == 2;
          });
          auto shape = matrix ? ty : RankedTensorType::get({bk}, ty.getElementType());
          IRMapping inputs;
          for (auto arg : old.getOperands())
            if (!inputs.contains(arg))
              inputs.map(arg, expand(values.lookup(arg), shape));
          auto *lifted = b.clone(old, inputs);
          lifted->getResult(0).setType(shape.clone(old.getResult(0).getType()));
          values.map(old.getResult(0), lifted->getResult(0));
        }
        auto result = expand(values.lookup(body.back().getOperand(0)), ty);
        if (flip)
          return t.dot(transpose(result), lhs, false, carry);
        if (full)
          return t.dot(lhs, result, false, carry);
        auto guard = t.like(valid, ty.clone(b.getI1Type()), 0);
        auto nil = b.create<arith::ConstantOp>(
            loc, ty,
            DenseElementsAttr::get(ty, b.getZeroAttr(ty.getElementType())));
        return t.dot(lhs, b.create<arith::SelectOp>(loc, guard, result, nil),
                     false, carry);
      });
  return flip ? transpose(product) : product;
}

LogicalResult placeWindow(Tiles &t, MatrixAccess &p, const MatrixTarget &caps) {
  auto coordinates = matrixCoordinates(t, p);
  auto output = coordinates.output();
  Value result = contractWindow(t, p, caps, coordinates, output);
  return lowerMatrixEpilogue(t, p, caps, result, output);
}
} // namespace

void registerWindowMatrix(intentdsl::compiler::Pipeline &unit) {
  registerMatrixPlacement<iblock::MatrixWindowContract>(
      unit, "window-product", placeWindow);
}
} // namespace intentdsl::block
