#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/IRMapping.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
namespace intentdsl::cutile_pipeline {
using namespace mlir;
using intentdsl::block::Tiles;
namespace {
Value reshape(Tiles &t, Value value, ArrayRef<int64_t> shape) {
  return t.op("reshape", value, t.shaped(shape, t.elem(value.getType())))
      ->getResult(0);
}
Value scalarIndex(Tiles &t, Value value, StringRef op = "min") {
  return isa<RankedTensorType>(value.getType()) ? t.reduce(value, op, 0)
                                                : value;
}
Value scalarTileStart(Tiles &t, Value coord, int64_t rows) {
  if (!isa<RankedTensorType>(coord.getType()))
    return coord;
  if (auto add = coord.getDefiningOp<arith::AddIOp>()) {
    for (int side : {0, 1}) {
      Operation *bcast = add->getOperand(side).getDefiningOp();
      Operation *axis = add->getOperand(1 - side).getDefiningOp();
      if (bcast && axis &&
          bcast->getName().stripDialect() == "tile_broadcast" &&
          bcast->getAttrOfType<IntegerAttr>("axis").getInt() == -1 &&
          !isa<ShapedType>(bcast->getOperand(0).getType()) &&
          axis->getName().stripDialect() == "tile_axis" &&
          cast<RankedTensorType>(axis->getResult(0).getType()).getDimSize(0) ==
              rows)
        return bcast->getOperand(0);
    }
  }
  return scalarIndex(t, coord);
}
Value blockIndex(Tiles &t, Value index, int64_t width) {
  if (auto mul = index.getDefiningOp<arith::MulIOp>())
    if (auto c = mul.getRhs().getDefiningOp<arith::ConstantOp>())
      if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
          ia && ia.getValue().getSignificantBits() <= 64 &&
          ia.getInt() == width)
        return mul.getLhs();
  return t.b.create<arith::DivUIOp>(t.loc, index, t.integer(width));
}
Value load(Tiles &t, Value base, ValueRange at, ArrayRef<int64_t> shape,
           bool tma) {
  SmallVector<Value> args{base};
  llvm::append_range(args, at);
  return t
      .op("rect_read", args,
          t.shaped(shape, cast<MemRefType>(base.getType()).getElementType()),
          {t.b.getNamedAttr("allow_tma", t.b.getBoolAttr(tma))})
      ->getResult(0);
}
bool pureScalarCoord(Value v, unsigned depth = 0) {
  if (!v || isa<ShapedType>(v.getType()) || depth > 12)
    return false;
  if (auto barg = dyn_cast<BlockArgument>(v))
    return isa<scf::ForOp>(barg.getOwner()->getParentOp());
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (def->getName().stripDialect() == "tile_pid" ||
      isa<arith::ConstantOp>(def))
    return true;
  if (def->getName().getDialectNamespace() != "arith" ||
      def->getNumRegions() != 0)
    return false;
  return llvm::all_of(def->getOperands(),
                      [&](Value u) { return pureScalarCoord(u, depth + 1); });
}
bool rectangle(Tiles &t, Operation &op, ArrayRef<Value> coords, int64_t rows,
               Value stored, Value &result) {
  if (isa<memref::LoadOp, memref::StoreOp>(op)) {
    Value base = op.getOperand(stored ? 1 : 0);
    auto shape = t.shape(base).asArrayRef();
    if (shape.size() == 1) {
      if (stored || coords.size() != 1 || !pureScalarCoord(coords.front()))
        return false;
      auto scalar = load(t, base, coords, {1}, false);
      result = t.like(scalar, t.shaped({rows}, t.elem(scalar.getType())));
      return true;
    }
    SmallVector<int64_t> tile(shape.size(), 1);
    tile.back() = shape.back();
    tile[tile.size() - 2] = rows / tile.back();
    SmallVector<Value> at(shape.size());
    Value batch = t.pid(0);
    for (unsigned d = shape.size(); d-- > 0;) {
      auto blocks = shape[d] / tile[d];
      if (blocks == 1) {
        at[d] = t.integer(0);
        continue;
      }
      at[d] = d ? Value(t.b.create<arith::RemUIOp>(t.loc, batch, t.integer(blocks))) : batch;
      if (d) batch = t.b.create<arith::DivUIOp>(t.loc, batch, t.integer(blocks));
    }
    if (stored) {
      SmallVector<Value> args{base, reshape(t, stored, tile)};
      llvm::append_range(args, at);
      t.op("rect_write", args);
    } else {
      result = reshape(t, load(t, base, at, tile, /*tma=*/false), {rows});
    }
    return true;
  }
  auto rectAxis = op.getAttrOfType<IntegerAttr>("block.owner_rectangle");
  if (!rectAxis) {
    auto ownersAttr = t.program->getAttrOfType<IntegerAttr>("block.owners");
    auto base = dyn_cast<BlockArgument>(op.getOperand(0));
    int axis = op.getAttrOfType<IntegerAttr>("axis")
                   ? int(op.getAttrOfType<IntegerAttr>("axis").getInt())
                   : -1;
    int sliceCount = 0;
    if (Block *blk = op.getBlock())
      for (Operation &inst : *blk)
        if (inst.getName().stripDialect() == "slice_read")
          ++sliceCount;
    if (!stored && rows > 1 && sliceCount <= 8 && ownersAttr &&
        ownersAttr.getInt() > 0 && base &&
        base.getOwner() == &t.fn.front() &&
        !t.fn.getArgAttr(base.getArgNumber(), "kir.indexing") && axis >= 0 &&
        coords.size() + 1 == size_t(cast<MemRefType>(base.getType()).getRank()) &&
        llvm::all_of(coords, [](Value c) { return pureScalarCoord(c); })) {
      int64_t n = t.shape(base)[axis];
      if (n > 0 && llvm::isPowerOf2_64(n)) {
        SmallVector<Value> at(coords.begin(), coords.end());
        at.insert(at.begin() + axis, t.integer(0));
        SmallVector<int64_t> dims(at.size(), 1);
        dims[axis] = n;
        Value vec = reshape(t, load(t, base, at, dims, /*tma=*/false), {n});
        result = t.like(vec, t.shaped({rows, n}, t.elem(vec.getType())), 1);
        return true;
      }
    }
    return false;
  }
  int64_t pos = rectAxis.getInt();
  auto base = op.getOperand(stored ? 1 : 0);
  int64_t width = t.shape(base).asArrayRef().back();
  SmallVector<Value> at;
  for (auto [idx, coord] : llvm::enumerate(coords)) {
    Value sc = int64_t(idx) == pos ? scalarTileStart(t, coord, rows)
                                   : scalarIndex(t, coord);
    at.push_back(int64_t(idx) == pos ? blockIndex(t, sc, rows) : sc);
  }
  at.push_back(t.integer(0));
  SmallVector<int64_t> dims(at.size(), 1);
  dims[pos] = rows;
  dims.back() = width;
  if (stored) {
    SmallVector<Value> args{base, reshape(t, stored, dims)};
    llvm::append_range(args, at);
    t.op("rect_write", args);
  } else {
    bool tma = op.hasAttr("ct_src.owner_tma");
    result = reshape(t, load(t, base, at, dims, tma), {rows, width});
  }
  return true;
}
Value panel(Tiles &t, Operation &op, ArrayRef<Value> coords, Value start,
            int64_t span, int64_t width) {
  if (!llvm::isPowerOf2_64(width))
    return {};
  auto page = op.getAttrOfType<IntegerAttr>("block.page_extent");
  auto shifted = op.getAttrOfType<IntegerAttr>("block.shifted_token_axis");
  if (!page && !shifted && !op.hasAttr("block.rectangular_tokens"))
    return {};
  SmallVector<Value> at;
  int axis = page ? 1 : shifted ? shifted.getInt() : coords.size() - 1;
  for (auto [i, v] : llvm::enumerate(coords)) {
    if (int(i) == axis) {
      auto offset = page ? Value(t.b.create<arith::RemUIOp>(
                               t.loc, start, t.integer(page.getInt())))
                         : shifted ? scalarTileStart(t, v, span) : start;
      at.push_back(blockIndex(t, offset, span));
    } else
      at.push_back(scalarIndex(t, v, i == 0 && page ? "max" : "min"));
  }
  at.push_back(t.integer(0));
  SmallVector<int64_t> dims(at.size(), 1);
  dims[axis] = span;
  dims.back() = width;
  bool tma = op.hasAttr(page ? "ct_src.page_tma" : "ct_src.panel_tma");
  return reshape(t, load(t, op.getOperand(0), at, dims, tma), {span, width});
}
bool matchOwnerTileStart(Value coord, int64_t rows, Value &startOut) {
  if (!isa<RankedTensorType>(coord.getType()))
    return false;
  if (auto add = coord.getDefiningOp<arith::AddIOp>()) {
    for (int side : {0, 1}) {
      Operation *bcast = add->getOperand(side).getDefiningOp();
      Operation *axis = add->getOperand(1 - side).getDefiningOp();
      if (bcast && axis &&
          bcast->getName().stripDialect() == "tile_broadcast" &&
          bcast->getAttrOfType<IntegerAttr>("axis").getInt() == -1 &&
          !isa<ShapedType>(bcast->getOperand(0).getType()) &&
          axis->getName().stripDialect() == "tile_axis" &&
          cast<RankedTensorType>(axis->getResult(0).getType()).getDimSize(0) ==
              rows) {
        startOut = bcast->getOperand(0);
        return true;
      }
    }
  }
  return false;
}
bool isKnownMultiple(Value v, int64_t d) {
  if (d <= 1)
    return true;
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
        ia && ia.getValue().getSignificantBits() <= 64)
      return ia.getInt() % d == 0;
  if (auto mul = v.getDefiningOp<arith::MulIOp>())
    return isKnownMultiple(mul.getLhs(), d) ||
           isKnownMultiple(mul.getRhs(), d);
  return false;
}
bool groupedPanel(Tiles &t, Value view, ArrayRef<Value> coords,
                  int64_t panelAxis, Value panelStart, int64_t panelSpan,
                  int64_t sliceAxis, int64_t sliceWidth, int64_t rows,
                  SmallVectorImpl<Value> &slices) {
  if (panelSpan <= 1 || !llvm::isPowerOf2_64(panelSpan) || rows <= 0 ||
      !llvm::isPowerOf2_64(rows))
    return false;
  auto viewTy = dyn_cast<MemRefType>(view.getType());
  if (!viewTy)
    return false;
  int64_t rank = viewTy.getRank();
  auto sh = t.shape(view);
  if (!sh || sh.size() != size_t(rank) || panelAxis < 0 || panelAxis >= rank)
    return false;
  if (sh[panelAxis] <= 0 || sh[panelAxis] % panelSpan != 0)
    return false;
  if (sliceAxis >= 0) {
    if (sliceAxis >= rank || sliceAxis == panelAxis || sliceWidth <= 0 ||
        !llvm::isPowerOf2_64(sliceWidth) || sh[sliceAxis] != sliceWidth)
      return false;
  }
  SmallVector<Value> at;
  at.reserve(rank);
  SmallVector<int64_t> dims(rank, 1);
  int64_t ownerAxis = -1;
  for (int64_t d = 0; d < rank; ++d) {
    if (d == panelAxis) {
      at.push_back(blockIndex(t, panelStart, panelSpan));
      dims[d] = panelSpan;
    } else if (d == sliceAxis) {
      at.push_back(t.integer(0));
      dims[d] = sliceWidth;
    } else {
      Value c = coords[d];
      if (!c)
        return false;
      Value start;
      if (!isa<RankedTensorType>(c.getType())) {
        at.push_back(c);
      } else if (Operation *def = c.getDefiningOp();
                 def && def->getName().stripDialect() == "tile_broadcast" &&
                 def->getAttrOfType<IntegerAttr>("axis").getInt() == -1 &&
                 !isa<ShapedType>(def->getOperand(0).getType())) {
        at.push_back(def->getOperand(0));
      } else if (matchOwnerTileStart(c, rows, start)) {
        if (rows == 1) {
          at.push_back(start);
        } else {
          if (ownerAxis >= 0 || (sliceAxis >= 0 && d > sliceAxis) ||
              sh[d] <= 0 || sh[d] % rows != 0 || !isKnownMultiple(start, rows))
            return false;
          ownerAxis = d;
          dims[d] = rows;
          at.push_back(blockIndex(t, start, rows));
        }
      } else if (rows == 1) {
        at.push_back(scalarIndex(t, c));
      } else {
        return false;
      }
    }
  }
  Value panelTile = load(t, view, at, dims, /*tma=*/false);
  Type elemTy = viewTy.getElementType();
  Type outTy = sliceAxis >= 0 ? t.shaped({rows, sliceWidth}, elemTy)
                              : t.shaped({rows}, elemTy);
  slices.clear();
  slices.reserve(panelSpan);
  for (int64_t u = 0; u < panelSpan; ++u) {
    slices.push_back(
        t.op("panel_extract", panelTile, outTy,
             {t.b.getNamedAttr("axis", t.b.getI64IntegerAttr(panelAxis)),
              t.b.getNamedAttr("index", t.b.getI64IntegerAttr(u))})
            ->getResult(0));
  }
  return true;
}
// A two-axis owner projection can cross the contiguous axes of its source
// and destination. A transfer may use the array's rectangular tail handling
// only if its entire predicate is the product of the two physical bounds.
// A translated member interval has the same grid as the output, but a
// larger physical last axis. Prove each origin, including leading owner
// axes, before replacing an unmasked indexed transfer by a rectangle.
// An unrolled coordinate selects one physical slice. A scalar broadcast
// may be stripped only when it contributes the same index to every lane.
static Value boundedIndex(Value index, int64_t size, int64_t projection) {
  if (auto bc = index.getDefiningOp<intentdsl::cutile::TileBroadcast>();
      bc && bc.getAxis() == -1)
    index = bc.getValue();
  else if (projection != -1)
    return {};
  if (!index.getType().isInteger(32) && !index.getType().isInteger(64))
    return {};
  if (auto literal = getConstantIntValue(index))
    return *literal >= 0 && *literal < size ? index : Value{};
  auto ext = index.getDefiningOp<arith::ExtUIOp>();
  auto rem = (ext ? ext.getIn() : index).getDefiningOp<arith::RemUIOp>();
  return rem && getConstantIntValue(rem.getRhs()) == size ? index : Value{};
}

// A parameter has one value per owner and no column dependence. Retain
// its actual physical rank, including any singleton unrolled dimensions.
static bool ownerVector(Operation &op, intentdsl::cutile::TileAddr addr,
                        RankedTensorType type, ArrayRef<int64_t> shape,
                        int64_t owners, int64_t rows) {
  namespace ct = intentdsl::cutile;
  if (type.getRank() != 1 || type.getDimSize(0) != rows)
    return false;
  SmallVector<Value> at;
  SmallVector<int64_t> dims(shape.size(), 1);
  bool found = false;
  for (auto [i, coord] : llvm::enumerate(addr.getCoordinates())) {
    auto axis = addr.getProjection()[i];
    if (auto index = boundedIndex(coord, shape[i], axis)) {
      at.push_back(index);
      continue;
    }
    Value start;
    if (found || axis != 0 || shape[i] % rows || !matchOwnerTileStart(coord, rows, start))
      return false;
    auto scale = start.getDefiningOp<arith::MulIOp>();
    if (!scale || getConstantIntValue(scale.getRhs()) != rows)
      return false;
    auto tile = scale.getLhs();
    auto rem = tile.getDefiningOp<arith::RemUIOp>();
    auto pid = (rem ? rem.getLhs() : tile).getDefiningOp<ct::TilePid>();
    if (!pid || pid.getAxis() != 0 ||
        (rem ? getConstantIntValue(rem.getRhs()) != shape[i] / rows : owners > shape[i]))
      return false;
    found = true;
    dims[i] = rows;
    at.push_back(tile);
  }
  if (!found)
    return false;
  OpBuilder b(&op);
  auto loc = op.getLoc();
  for (auto &index : at)
    if (index.getType().isInteger(32))
      index = b.create<arith::ExtUIOp>(loc, b.getI64Type(), index);
  auto physical = RankedTensorType::get(dims, type.getElementType());
  auto read = b.create<ct::NativeRectRead>(loc, physical, addr.getView(), at,
                                           b.getBoolAttr(false), IntegerAttr{});
  read->setAttr("block.complete_rectangle", b.getUnitAttr());
  Value result = read->getResult(0);
  if (type != physical)
    result = b.create<ct::ArrayReshape>(loc, type, result);
  op.getResult(0).replaceAllUsesWith(result);
  return true;
}

// A distributed map uses PID(1) for a disjoint interval of whole slabs,
// not for offsetting the last axis. Follow the actual chain of unsigned
// comparisons before arithmetic legalization expands them into sign tests.
static bool inMapInterval(Operation &entry, Operation *op, Value index, int64_t extent) {
  auto total = entry.getAttrOfType<IntegerAttr>("block.fold_split");
  if (!total || total.getInt() <= 0 || total.getInt() > 65535 || extent <= 0)
    return false;
  auto grain = entry.getAttrOfType<IntegerAttr>("block.parallel_map_grain");
  if (grain) {
    auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
    auto add = index.getDefiningOp<arith::AddIOp>();
    if (!loop || !add || grain.getInt() != 2 || extent % grain.getInt() ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getUpperBound()) != grain.getInt() ||
        getConstantIntValue(loop.getStep()) != 1 || add.getRhs() != loop.getInductionVar())
      return false;
    auto base = add.getLhs().getDefiningOp<arith::MulIOp>();
    if (!base || getConstantIntValue(base.getRhs()) != grain.getInt())
      return false;
    index = base.getLhs();
    op = loop;
    extent /= grain.getInt();
  }
  SmallVector<Block *> path;
  for (auto *block = op->getBlock(); block->getParentOp() != &entry;
       block = block->getParentOp()->getBlock()) {
    if (!isa_and_nonnull<scf::IfOp>(block->getParentOp()))
      return false;
    path.push_back(block);
  }
  auto relative = [](Value value, int64_t origin) {
    if (origin) {
      auto sub = value.getDefiningOp<arith::SubIOp>();
      if (!sub || getConstantIntValue(sub.getRhs()) != origin)
        return false;
      value = sub.getLhs();
    }
    auto pid = value.getDefiningOp<intentdsl::cutile::TilePid>();
    return pid && pid.getAxis() == 1 && value.getType().isInteger(64);
  };
  int64_t lo = 0, hi = total.getInt();
  for (Block *block : llvm::reverse(path)) {
    auto branch = cast<scf::IfOp>(block->getParentOp());
    auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
        !relative(cmp.getLhs(), lo))
      return false;
    auto count = getConstantIntValue(cmp.getRhs());
    if (!count || *count <= 0 || *count >= hi - lo)
      return false;
    if (branch.thenBlock() == block)
      hi = lo + *count;
    else
      lo += *count;
  }
  return hi - lo == extent && relative(index, lo);
}

bool packedOwnerPlane(Operation &entry, Operation *op, intentdsl::cutile::TileAddr addr,
                      Value data, ArrayRef<int64_t> shape, bool write) {
  namespace ct = intentdsl::cutile;
  auto owners = entry.getAttrOfType<IntegerAttr>("block.owners");
  auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto strip = entry.getAttrOfType<IntegerAttr>("block.map_strip");
  auto splits = entry.getAttrOfType<IntegerAttr>("block.fold_split");
  bool maps = entry.hasAttr("block.parallel_map_sizes") && !strip;
  auto type = dyn_cast<RankedTensorType>(data.getType());
  if (!type || !type.hasStaticShape() || (type.getRank() != 2 && type.getRank() != 1) ||
      !owners || !rows || (!strip && (!maps || type.getRank() != 2)) ||
      rows.getInt() <= 0 || owners.getInt() % rows.getInt() ||
      shape.size() < unsigned(type.getRank()) || shape.size() > 5 ||
      type.getElementType() != cast<MemRefType>(addr.getView().getType()).getElementType() ||
      addr.getProjection().size() != shape.size() || addr.getCoordinates().size() != shape.size() ||
      addr.getStrides().size() != shape.size() || addr.getStrides().back() != 1 ||
      op->getNumOperands() != (write ? 3u : 2u))
    return false;
  auto coords = addr.getCoordinates();
  auto projection = addr.getProjection();
  int64_t n = maps ? type.getDimSize(1) : strip.getInt(), m = rows.getInt();
  int64_t count = !maps && splits ? splits.getInt() : 1;
  if (maps && (!llvm::isPowerOf2_64(n) || !llvm::isPowerOf2_64(m)))
    return false;
  if (!write && ownerVector(*op, addr, type, shape, owners.getInt(), m))
    return true;
  if (n < 1 || count < 1 || shape.back() / n < count || shape.back() % n ||
      type.getShape().back() != n || projection.back() != type.getRank() - 1)
    return false;
  SmallVector<Value> at;
  for (unsigned i = 0; i < shape.size() - type.getRank(); ++i) {
    auto index = boundedIndex(coords[i], shape[i], projection[i]);
    if (!index && maps && projection[i] == -1 && inMapInterval(entry, op, coords[i], shape[i]))
      index = coords[i];
    if (!index)
      return false;
    at.push_back(index);
  }
  if (type.getRank() == 2) {
    int axis = shape.size() - 2;
    Value origin;
    if (type.getDimSize(0) != m || projection[axis] != 0 || shape[axis] % m ||
        !matchOwnerTileStart(coords[axis], m, origin))
      return false;
    auto stride = origin.getDefiningOp<arith::MulIOp>();
    if (!stride || getConstantIntValue(stride.getRhs()) != m)
      return false;
    Value row = stride.getLhs();
    auto rem = row.getDefiningOp<arith::RemUIOp>();
    auto pid = (rem ? rem.getLhs() : row).getDefiningOp<ct::TilePid>();
    if (!pid || pid.getAxis() != 0 ||
        (rem ? getConstantIntValue(rem.getRhs()) != shape[axis] / m
             : owners.getInt() > shape[axis]))
      return false;
    at.push_back(row);
  } else if (write) return false;

  Value member = coords.back(), start;
  int64_t displacement = 0;
  if (!matchOwnerTileStart(member, n, start)) {
    auto add = member.getDefiningOp<arith::AddIOp>();
    if (!add || !matchOwnerTileStart(add.getLhs(), n, start))
      return false;
    auto shift = add.getRhs().getDefiningOp<ct::TileBroadcast>();
    if (!shift || shift.getAxis() != -1)
      return false;
    displacement = getConstantIntValue(shift.getValue()).value_or(-1);
  }
  if (displacement < 0 || displacement % n || displacement / n > shape.back() / n - count)
    return false;
  if (auto sum = start.getDefiningOp<arith::AddIOp>();
      sum && getConstantIntValue(sum.getRhs()) == 0)
    start = sum.getLhs();
  Value column;
  if (count > 1) {
    auto stride = start.getDefiningOp<arith::MulIOp>();
    if (!stride || getConstantIntValue(stride.getRhs()) != n)
      return false;
    column = stride.getLhs();
    auto id = column.getDefiningOp<ct::TilePid>();
    if (!id || id.getAxis() != 1) return false;
  } else if (getConstantIntValue(start) != 0) return false;

  OpBuilder b(op);
  auto loc = op->getLoc();
  for (auto &index : at)
    if (index.getType().isInteger(32))
      index = b.create<arith::ExtUIOp>(loc, b.getI64Type(), index);
  Value offset = b.create<arith::ConstantIntOp>(loc, displacement / n, 64);
  if (column && displacement)
    column = b.create<arith::AddIOp>(loc, column, offset);
  at.push_back(column ? column : offset);
  SmallVector<int64_t> dims(shape.size() - type.getRank(), 1);
  llvm::append_range(dims, type.getShape());
  auto physical = RankedTensorType::get(dims, type.getElementType());
  if (write) {
    if (type != physical) data = b.create<ct::ArrayReshape>(loc, physical, data);
    b.create<ct::RectWrite>(loc, addr.getView(), data, at);
  } else {
    auto read = b.create<ct::NativeRectRead>(loc, physical, addr.getView(), at,
                                              b.getBoolAttr(false), IntegerAttr{});
    read->setAttr("block.complete_rectangle", b.getUnitAttr());
    Value result = read->getResult(0);
    if (type != physical) result = b.create<ct::ArrayReshape>(loc, type, result);
    data.replaceAllUsesWith(result);
  }
  return true;
}

bool rectangularOwnerPlane(Operation &entry, Operation *op, intentdsl::cutile::TileAddr addr,
                           Value data, ArrayRef<int64_t> shape, bool write) {
  namespace ct = intentdsl::cutile;
  auto type = dyn_cast<RankedTensorType>(data.getType());
  auto owners = entry.getAttrOfType<IntegerAttr>("block.owners");
  auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto strip = entry.getAttrOfType<IntegerAttr>("block.map_strip");
  auto splits = entry.getAttrOfType<IntegerAttr>("block.fold_split");
  bool batched = shape.size() == 3;
  if (!owners || !rows || !strip || !splits || !type || type.getRank() != 2 ||
      !type.hasStaticShape() || (!batched && shape.size() != 2) ||
      addr.getCoordinates().size() != shape.size() || addr.getProjection().size() != shape.size() ||
      addr.getStrides().size() != shape.size() || addr.getStrides().back() != 1 ||
      addr.getProjection().drop_front(batched) != ArrayRef<int64_t>({0, 1}) ||
      !isa<FloatType>(type.getElementType()) ||
      type.getElementType() != cast<MemRefType>(addr.getView().getType()).getElementType())
    return false;
  SmallVector<Value, 3> at;
  if (batched) {
    // A uniform leading coordinate is kept verbatim. Its unsigned modulus
    // proves the batch bound without assuming a particular owner traversal.
    Value batch = addr.getCoordinates().front();
    auto ext = batch.getDefiningOp<arith::ExtUIOp>();
    auto rem = (ext ? ext.getIn() : batch).getDefiningOp<arith::RemUIOp>();
    if (addr.getProjection().front() != -1 || !rem ||
        !isa<IntegerType>(batch.getType()) || getConstantIntValue(rem.getRhs()) != shape[0] ||
        op->getNumOperands() != (write ? 3u : 2u))
      return false;
    at.push_back(batch);
    shape = shape.drop_front();
  }
  Value predicates[2];
  auto bound = [&](Value v) {
    auto bc = v.getDefiningOp<ct::TileBroadcast>();
    if (!bc || uint64_t(bc.getAxis()) > 1)
      return false;
    auto test = bc.getValue().getDefiningOp<arith::CmpIOp>();
    if (!test || test.getPredicate() != arith::CmpIPredicate::slt ||
        predicates[bc.getAxis()])
      return false;
    auto limit = test.getRhs().getDefiningOp<ct::TileBroadcast>();
    if (!limit || limit.getAxis() != -1 ||
        getConstantIntValue(limit.getValue()) != shape[bc.getAxis()])
      return false;
    predicates[bc.getAxis()] = test.getLhs();
    return true;
  };
  if (op->getNumOperands() == (write ? 4u : 3u)) {
    auto mask = op->getOperands().back();
    if (auto both = mask.getDefiningOp<arith::AndIOp>()) {
      if (!bound(both.getLhs()) || !bound(both.getRhs()))
        return false;
    } else if (!bound(mask))
      return false;
  } else if (op->getNumOperands() != (write ? 3u : 2u))
    return false;
  bool seen[2] = {false, false};
  bool full = true;
  auto origin = [&](Value index, int64_t span) -> Value {
    Value base;
    if (!matchOwnerTileStart(index, span, base))
      return {};
    if (auto add = base.getDefiningOp<arith::AddIOp>();
        add && getConstantIntValue(add.getRhs()) == 0)
      base = add.getLhs();
    auto mul = base.getDefiningOp<arith::MulIOp>();
    if (!mul || getConstantIntValue(mul.getRhs()) != span)
      return {};
    return mul.getLhs();
  };
  for (unsigned axis = 0; axis != 2; ++axis) {
    Value coord = addr.getCoordinates()[axis + batched];
    auto n = type.getDimSize(axis);
    if (n < 1 || shape[axis] > INT32_MAX ||
        (shape[axis] % n && !predicates[axis]))
      return false;
    full &= shape[axis] % n == 0;
    if (auto ext = coord.getDefiningOp<arith::ExtUIOp>())
      coord = ext.getIn();
    if (auto rem = coord.getDefiningOp<arith::RemUIOp>()) {
      auto divisor = rem.getRhs().getDefiningOp<ct::TileBroadcast>();
      if (!divisor || divisor.getAxis() != -1 ||
          getConstantIntValue(divisor.getValue()) != shape[axis])
        return false;
      coord = rem.getLhs();
      if (auto trunc = coord.getDefiningOp<arith::TruncIOp>()) {
        if (!getElementTypeOrSelf(trunc.getResult()).isInteger(32))
          return false;
        coord = trunc.getIn();
      }
    }
    auto start = origin(coord, n);
    if (!start)
      return false;
    auto pid = start.getDefiningOp<ct::TilePid>();
    // In a batched launch the low part of pid(0) selects a tile of
    // the innermost owner axis. Prove full, aligned tiles per batch.
    if (auto rem = start.getDefiningOp<arith::RemUIOp>()) {
      pid = rem.getLhs().getDefiningOp<ct::TilePid>();
      if (!batched || !pid || pid.getAxis() != 0 || shape[axis] % n ||
          getConstantIntValue(rem.getRhs()) != shape[axis] / n ||
          owners.getInt() % shape[axis])
        return false;
    } else if (pid && pid.getAxis() == 0 && shape[axis] != owners.getInt()) {
      return false;
    }
    if (!pid || uint64_t(pid.getAxis()) > 1 || seen[pid.getAxis()] ||
        (predicates[axis] && origin(predicates[axis], n) != start))
      return false;
    if (pid.getAxis() == 0 ? n != rows.getInt()
                           : (n != strip.getInt() ||
                              llvm::divideCeil(shape[axis], n) != splits.getInt()))
      return false;
    seen[pid.getAxis()] = true;
    at.push_back(start);
  }
  OpBuilder b(op);
  auto loc = op->getLoc();
  auto physical = batched ? RankedTensorType::get({1, type.getDimSize(0), type.getDimSize(1)},
                                                  type.getElementType()) : type;
  if (write) {
    Value panel = batched ? Value(b.create<ct::ArrayReshape>(loc, physical, data)) : data;
    b.create<ct::RectWrite>(loc, addr.getView(), panel, at);
  } else {
    auto read = b.create<ct::NativeRectRead>(loc, physical, addr.getView(), at,
                                             b.getBoolAttr(false), IntegerAttr{});
    if (full)
      read->setAttr("block.complete_rectangle", b.getUnitAttr());
    Value value = read->getResult(0);
    if (batched)
      value = b.create<ct::ArrayReshape>(loc, type, value);
    data.replaceAllUsesWith(value);
  }
  return true;
}

// A complete input row and an independent column vector share the same
// physical strip even when the row was formed by the token scheduler.
// Issue the vector alongside the row, before its horizontal reduction.
// Do not move a read across a write, branch or a dependent iteration.
static Operation *rowCompanion(Operation &entry, Operation *op, int64_t width) {
  namespace ct = intentdsl::cutile;
  if (op->getParentOp() != &entry || !entry.hasAttr("ct_src.contiguous_rows"))
    return nullptr;
  Operation *insert = nullptr;
  bool reduced = false;
  for (auto &prev : op->getBlock()->getOperations()) {
    if (&prev == op)
      break;
    if (auto read = dyn_cast<ct::NativeRectRead>(prev)) {
      auto tile = dyn_cast<RankedTensorType>(read->getResult(0).getType());
      if (tile && tile.getShape() == ArrayRef<int64_t>{1, width})
        insert = read->getNextNode();
      continue;
    }
    if (!insert)
      continue;
    if (prev.getNumRegions() || !(isa<ct::TileRead>(prev) || isMemoryEffectFree(&prev)))
      return nullptr;
    if (auto red = dyn_cast<ct::TileReduce>(prev)) {
      auto src = dyn_cast<RankedTensorType>(red->getOperand(0).getType());
      reduced |= src && src.getShape() == ArrayRef<int64_t>{1, width} && red.getAxis() == 1;
    }
  }
  return reduced ? insert : nullptr;
}

// A single owner can publish successive whole rows or contiguous member
// panels. Prove the exact launch and member bounds before dropping the owner
// mask. An extra data predicate, a transposed projection or a partial final
// panel must still take the indexed path.
bool completeRowPanel(Operation &entry, Operation *op, intentdsl::cutile::TileAddr addr,
                      Value data, ArrayRef<int64_t> shape, bool write) {
  namespace ct = intentdsl::cutile;
  auto type = dyn_cast<RankedTensorType>(data.getType());
  auto owners = entry.getAttrOfType<IntegerAttr>("block.owners");
  auto axes = entry.getAttrOfType<DenseI64ArrayAttr>("axes");
  bool batched = shape.size() == 3;
  auto projection = addr.getProjection();
  // A complete one-dimensional fragment of a two-dimensional array
  // has a scalar owner, not a broadcast axis. Keep indexed scalars on
  // the gather path even when they read this same array.
  if (entry.hasAttr("block.resident_row") && owners && shape.size() == 2 &&
      axes && axes.asArrayRef() == ArrayRef<int64_t>{0} &&
      shape.front() == owners.getInt() && type && type.getRank() == 1 &&
      type.getDimSize(0) == shape.back() && isa<FloatType>(type.getElementType()) &&
      type.getElementType() == cast<MemRefType>(addr.getView().getType()).getElementType() &&
      addr.getStrides() == ArrayRef<int64_t>{shape.back(), 1} &&
      projection == ArrayRef<int64_t>{-1, 0} && addr.getCoordinates().size() == 2 &&
      op->getNumOperands() == (write ? 3u : 2u)) {
    Value row = addr.getCoordinates().front(), start;
    if (auto mul = row.getDefiningOp<arith::MulIOp>();
        mul && getConstantIntValue(mul.getRhs()) == 1)
      row = mul.getLhs();
    auto pid = row.getDefiningOp<ct::TilePid>();
    auto col = addr.getCoordinates().back();
    if (!pid || pid.getAxis() != 0 || (!col.getDefiningOp<ct::TileAxis>() &&
        (!matchOwnerTileStart(col, shape.back(), start) || getConstantIntValue(start) != 0)))
      return false;
    OpBuilder b(op);
    auto loc = op->getLoc();
    auto rect = RankedTensorType::get({1, shape.back()}, type.getElementType());
    Value zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
    if (write) {
      Value panel = b.create<ct::ArrayReshape>(loc, rect, data);
      b.create<ct::RectWrite>(loc, addr.getView(), panel, ValueRange{row, zero});
    } else {
      auto read = b.create<ct::NativeRectRead>(loc, rect, addr.getView(), ValueRange{row, zero},
                                               b.getBoolAttr(false), IntegerAttr{});
      read->setAttr("block.complete_rectangle", b.getUnitAttr());
      data.replaceAllUsesWith(b.create<ct::ArrayReshape>(loc, type, read.getResult()));
    }
    return true;
  }
  // A broadcast epilogue input has no owner axis. It is a complete,
  // contiguous vector only if its one coordinate is exactly arange(W).
  if (!write && shape.size() == 1 &&
      op->getNumOperands() == 2 && type && type.getShape() == shape &&
      isa<FloatType>(type.getElementType()) &&
      type.getElementType() == cast<MemRefType>(addr.getView().getType()).getElementType() &&
      addr.getStrides() == ArrayRef<int64_t>{1} && projection == ArrayRef<int64_t>{0} &&
      addr.getCoordinates().size() == 1) {
    Value index = addr.getCoordinates().front(), start;
    if (!index.getDefiningOp<ct::TileAxis>() &&
        (!matchOwnerTileStart(index, shape.front(), start) || getConstantIntValue(start) != 0))
      return false;
    Operation *at = entry.hasAttr("block.resident_row")
                        ? op : rowCompanion(entry, op, shape.front());
    if (!at)
      return false;
    OpBuilder b(at);
    auto zero = b.create<arith::ConstantIntOp>(op->getLoc(), 0, 64);
    auto read = b.create<ct::NativeRectRead>(op->getLoc(), type, addr.getView(),
                                             ValueRange{zero}, b.getBoolAttr(false), IntegerAttr{});
    read->setAttr("block.complete_rectangle", b.getUnitAttr());
    data.replaceAllUsesWith(read.getResult());
    return true;
  }
  if (!axes || axes.size() != 1 || axes[0] != int64_t(batched) ||
      entry.hasAttr("block.pair_axis") ||
      !owners || !type || !type.hasStaticShape() || type.getRank() != 2 ||
      type.getDimSize(0) != 1 || type.getDimSize(1) < 32 ||
      (!batched && shape.size() != 2) || shape[batched] != owners.getInt() ||
      shape.back() % type.getDimSize(1) ||
      addr.getStrides().size() != shape.size() || addr.getStrides().back() != 1 ||
      projection.size() != shape.size() || (batched && projection[0] != -1) ||
      projection.drop_front(batched) != ArrayRef<int64_t>({0, 1}) ||
      addr.getCoordinates().size() != shape.size() ||
      type.getElementType() != cast<MemRefType>(addr.getView().getType()).getElementType() ||
      !(type.getElementType().isF32() || type.getElementType().isF16() ||
        type.getElementType().isBF16() || type.getElementType().isInteger(32)))
    return false;
  int64_t width = type.getDimSize(1);
  auto coords = addr.getCoordinates();
  Value pid, column;
  if (!matchOwnerTileStart(coords[batched], 1, pid))
    return false;
  if (auto mul = pid.getDefiningOp<arith::MulIOp>();
      mul && getConstantIntValue(mul.getRhs()) == 1)
    pid = mul.getLhs();
  auto id = pid.getDefiningOp<ct::TilePid>();
  if (!id || id.getAxis() != 0)
    return false;
  bool whole = shape.back() == width && coords.back().getDefiningOp<ct::TileAxis>();
  if (!whole && (!matchOwnerTileStart(coords.back(), width, column) ||
                 !column.getType().isInteger(64)))
    return false;
  if (op->getNumOperands() == (write ? 4u : 3u)) {
    auto mask = op->getOperands().back().getDefiningOp<ct::TileBroadcast>();
    if (!mask || mask.getAxis() != 0)
      return false;
    auto check = mask.getValue().getDefiningOp<arith::CmpIOp>();
    if (!check || check.getPredicate() != arith::CmpIPredicate::slt ||
        check.getLhs() != coords[batched])
      return false;
    auto bound = check.getRhs().getDefiningOp<ct::TileBroadcast>();
    if (!bound || bound.getAxis() != -1 ||
        getConstantIntValue(bound.getValue()) != shape[batched])
      return false;
  } else if (op->getNumOperands() != (write ? 3u : 2u)) {
    return false;
  }
  // The induction step is expressed in elements in the source loop. A
  // rectangular access takes a tile index. Convert only exact multiples.
  auto steps = [](Value v, int64_t end, int64_t step) {
    // After unrolling, each copy addresses iv + j*step. The last such
    // interval must be inside the final complete group, including its
    // entire tile. Never strip a partial-group predicate on this proof.
    int64_t offset = 0;
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      auto fixed = getConstantIntValue(add.getRhs());
      if (!fixed)
        return false;
      offset = *fixed;
      v = add.getLhs();
    }
    auto iv = dyn_cast<BlockArgument>(v);
    if (!iv || step <= 0 || end <= 0 || offset < 0 || offset % step)
      return false;
    auto loop = dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp());
    if (!loop || iv != loop.getInductionVar() ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getUpperBound()) != end)
      return false;
    auto stride = getConstantIntValue(loop.getStep());
    return stride && *stride > offset && *stride % step == 0 && end % *stride == 0;
  };
  // A flattened sweep can visit several packets per physical row. In
  // that case both projections must use the very same induction value.
  auto residue = column ? column.getDefiningOp<arith::RemUIOp>() : arith::RemUIOp{};
  bool flattened = residue && batched;
  if (!whole && !flattened && getConstantIntValue(column) != 0 && !steps(column, shape.back(), width))
    return false;
  SmallVector<Value, 3> at;
  if (batched) {
    // Either a direct outer loop or the scalar quotient of a full
    // member slice. Neither case requires per-lane address arithmetic.
    Value batch = coords.front();
    if (auto shift = batch.getDefiningOp<arith::ShRUIOp>()) {
      int64_t end;
      if ((!whole && !flattened) || shape.back() <= 0 || !llvm::isPowerOf2_64(shape.back()) ||
          (flattened && (getConstantIntValue(residue.getRhs()) != shape.back() ||
                         residue.getLhs() != shift.getLhs())) ||
          getConstantIntValue(shift.getRhs()) != llvm::Log2_64(shape.back()) ||
          llvm::MulOverflow(shape.front(), shape.back(), end) ||
          !steps(shift.getLhs(), end, width))
        return false;
    } else if (flattened || !steps(batch, shape.front(), 1))
      return false;
    at.push_back(batch);
  }
  OpBuilder b(op);
  auto loc = op->getLoc();
  at.push_back(pid);
  if (!whole && !llvm::isPowerOf2_64(width))
    return false;
  at.push_back(whole ? Value(b.create<arith::ConstantIntOp>(loc, 0, 64))
                     : Value(b.create<arith::ShRUIOp>(loc, column,
                          b.create<arith::ConstantIntOp>(loc, llvm::Log2_64(width), 64))));
  auto physical = batched ? RankedTensorType::get({1, 1, width}, type.getElementType()) : type;
  if (write) {
    Value panel = batched ? Value(b.create<ct::ArrayReshape>(loc, physical, data)) : data;
    b.create<ct::RectWrite>(loc, addr.getView(), panel, at);
  } else {
    auto panel = b.create<ct::NativeRectRead>(loc, physical, addr.getView(), at,
                                             b.getBoolAttr(false), IntegerAttr{});
    panel->setAttr("block.complete_rectangle", b.getUnitAttr());
    Value value = panel->getResult(0);
    if (batched)
      value = b.create<ct::ArrayReshape>(loc, type, value);
    data.replaceAllUsesWith(value);
  }
  return true;
}
// A split plane often reuses one parameter vector or a short coefficient
// panel for every outer row. Form a rectangular input only when every
// column was already requested, with no intervening write or control flow.
bool splitMemberPanels(func::FuncOp fn, Operation &entry) {
  namespace ct = intentdsl::cutile;
  auto strip = entry.getAttrOfType<IntegerAttr>("block.map_strip");
  auto split = entry.getAttrOfType<IntegerAttr>("block.fold_split");
  auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!strip || !split || !rows || strip.getInt() < 2 || split.getInt() < 1 ||
      !llvm::isPowerOf2_64(strip.getInt()))
    return false;

  auto &body = entry.getRegion(0).front();
  SmallVector<Operation *> replaced;
  for (auto &op : body) {
    if (!isa<ct::TileRead>(op) || op.getNumOperands() != 2)
      continue;
    auto arg = dyn_cast<BlockArgument>(op.getOperand(0));
    auto addr = op.getOperand(1).getDefiningOp<ct::TileAddr>();
    if (!arg || arg.getOwner() != &fn.front() || !addr || addr.getView() != arg)
      continue;
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
    auto type = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!shape || (shape.size() != 1 && shape.size() != 2) ||
        shape[0] % strip.getInt() || shape[0] / strip.getInt() != split.getInt() ||
        addr.getCoordinates().size() != shape.size() ||
        addr.getStrides().size() != shape.size() || addr.getStrides().back() != 1 ||
        addr.getProjection() != (shape.size() == 1 ? ArrayRef<int64_t>({0})
                                                   : ArrayRef<int64_t>({0, -1})) ||
        !type || type.getShape() != ArrayRef<int64_t>({strip.getInt()}) ||
        !isa<FloatType>(type.getElementType()))
      continue;

    Value base;
    auto lanes = addr.getCoordinates().front();
    if (!matchOwnerTileStart(lanes, strip.getInt(), base))
      continue;
    if (auto add = base.getDefiningOp<arith::AddIOp>();
        add && getConstantIntValue(add.getRhs()) == 0)
      base = add.getLhs();
    auto mul = base.getDefiningOp<arith::MulIOp>();
    if (!mul || getConstantIntValue(mul.getRhs()) != strip.getInt())
      continue;
    auto pid = mul.getLhs().getDefiningOp<ct::TilePid>();
    if (!pid || pid.getAxis() != 1)
      continue;
    SmallVector<Operation *> reads{&op};
    SmallVector<Value> at{pid.getId()};
    SmallVector<int64_t> dims{strip.getInt()};
    auto loc = op.getLoc();
    OpBuilder b(&op);
    if (shape.size() == 2) {
      int64_t width = shape[1];
      if (!llvm::isPowerOf2_64(width) || width > rows.getInt() ||
          addr.getStrides()[0] != width ||
          getConstantIntValue(addr.getCoordinates()[1]) != 0)
        continue;
      for (Operation *next = op.getNextNode(); next && int64_t(reads.size()) < width;
           next = next->getNextNode()) {
        if (!isa<ct::TileRead, ct::NativeRectRead>(next) &&
            (!isMemoryEffectFree(next) || next->getNumRegions()))
          break;
        if (!isa<ct::TileRead>(next) || next->getOperand(0) != arg)
          continue;
        auto other = next->getOperand(1).getDefiningOp<ct::TileAddr>();
        if (next->getNumOperands() != 2 || next->getResult(0).getType() != type || !other ||
            other.getView() != arg || other.getProjection() != addr.getProjection() ||
            other.getStrides() != addr.getStrides() || other.getCoordinates().size() != 2 ||
            other.getCoordinates()[0] != lanes ||
            getConstantIntValue(other.getCoordinates()[1]) != int64_t(reads.size()))
          break;
        reads.push_back(next);
      }
      if (int64_t(reads.size()) != width)
        continue;
      dims.push_back(width);
      at.push_back(b.create<arith::ConstantIntOp>(loc, 0, 64));
    }
    auto panel = b.create<ct::NativeRectRead>(
        loc, RankedTensorType::get(dims, type.getElementType()), arg, at,
        b.getBoolAttr(false), IntegerAttr{});
    panel->setAttr("block.complete_rectangle", b.getUnitAttr());
    for (auto [i, read] : llvm::enumerate(reads)) {
      Value value = panel->getResult(0);
      if (dims.size() == 2)
        value = b.create<ct::PanelExtract>(loc, type, value, b.getI64IntegerAttr(1),
                                           b.getI64IntegerAttr(i));
      read->getResult(0).replaceAllUsesWith(value);
      replaced.push_back(read);
    }
  }
  for (auto *read : replaced)
    read->erase();
  return !replaced.empty();
}

// A grouped ordered read often produces one aligned output row per
// logical step. Assemble the rows in program order only if no operation
// can observe a partial publication. Do not move the recurrence itself.
void combineStepRows(scf::ForOp loop, int64_t width, const DenseSet<Operation *> &rowsToPack) {
  namespace ct = intentdsl::cutile;
  auto span = getConstantIntValue(loop.getStep());
  auto end = getConstantIntValue(loop.getUpperBound());
  if (!span || !end || *span < 2 || !llvm::isPowerOf2_64(*span) || *end < *span ||
      *end % *span || getConstantIntValue(loop.getLowerBound()) != 0 ||
      !loop.getInductionVar().getType().isInteger(64) || width > 512 / *span)
    return;
  SmallVector<ct::RectWrite> writes;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto store = dyn_cast<ct::RectWrite>(op); store && rowsToPack.contains(&op))
      writes.push_back(store);
    else if (!writes.empty() && int64_t(writes.size()) < *span &&
             (op.getNumRegions() || !isMemoryEffectFree(&op)))
      return;
  }
  if (int64_t(writes.size()) != *span)
    return;
  auto first = writes.front();
  auto dst = dyn_cast<BlockArgument>(first.getBase());
  auto fn = loop->getParentOfType<func::FuncOp>();
  if (!dst || dst.getOwner() != &fn.front())
    return;
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(dst.getArgNumber(), "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(dst.getArgNumber(), "block.strides");
  auto at = first.getIndices();
  if (!shape || !strides || shape.size() != strides.size() || shape.size() != at.size() ||
      at.size() < 2)
    return;
  int64_t pitch = 1;
  for (int i = int(shape.size()) - 1; i >= 0; --i)
    if (shape[i] <= 0 || strides[i] != pitch || __builtin_mul_overflow(pitch, shape[i], &pitch))
      return;
  auto iv = loop.getInductionVar();
  auto time = llvm::find(at, iv);
  if (time == at.end() || time + 1 == at.end() || shape[time - at.begin()] < *end ||
      shape[time - at.begin()] % *span)
    return;
  unsigned axis = time - at.begin();
  auto column = at.back().getDefiningOp<arith::FloorDivSIOp>();
  if (!column || getConstantIntValue(column.getRhs()) != width)
    return;
  SmallVector<Value> rows;
  for (auto [step, store] : llvm::enumerate(writes)) {
    auto row = store.getValue().getDefiningOp<ct::ArrayReshape>();
    auto coords = store.getIndices();
    if (!row || store.getBase() != dst || coords.size() != at.size() ||
        cast<RankedTensorType>(row.getValue().getType()).getShape() != ArrayRef<int64_t>{width})
      return;
    auto tile = coords.back().getDefiningOp<arith::FloorDivSIOp>();
    if (!tile || tile.getLhs() != column.getLhs() || getConstantIntValue(tile.getRhs()) != width)
      return;
    for (unsigned d = 0; d + 1 < coords.size(); ++d) {
      if (d != axis || step == 0) {
        if (coords[d] != at[d])
          return;
      } else {
        auto next = coords[d].getDefiningOp<arith::AddIOp>();
        if (!next || next.getLhs() != iv || getConstantIntValue(next.getRhs()) != int64_t(step))
          return;
      }
    }
    rows.push_back(row.getValue());
  }
  OpBuilder b(writes.back());
  auto loc = first.getLoc();
  auto elem = getElementTypeOrSelf(rows.front());
  // CUDA Tile concatenates two equal fragments at a time.
  for (int64_t size = width; rows.size() > 1; size *= 2) {
    for (unsigned i = 0; i < rows.size(); i += 2)
      rows[i / 2] = b.create<ct::TileCat>(loc, RankedTensorType::get({size * 2}, elem),
                                          rows[i], rows[i + 1]);
    rows.resize(rows.size() / 2);
  }
  SmallVector<Value> indices(at);
  // Both coordinates are nonnegative exact multiples. The Tile IR
  // integer floor division instruction uses a signed operand type.
  indices[axis] = b.create<arith::FloorDivSIOp>(loc, iv, loop.getStep());
  SmallVector<int64_t> dimensions(at.size(), 1);
  dimensions[axis] = *span;
  dimensions.back() = width;
  Value panel = b.create<ct::ArrayReshape>(loc, RankedTensorType::get(dimensions, elem), rows.front());
  b.create<ct::RectWrite>(loc, dst, panel, indices);
  for (auto store : writes) {
    auto row = store.getValue().getDefiningOp<ct::ArrayReshape>();
    auto tile = store.getIndices().back().getDefiningOp<arith::FloorDivSIOp>();
    store.erase();
    if (row->use_empty())
      row.erase();
    if (tile->use_empty())
      tile.erase();
  }
}
// Batch independent complete rows into one rectangular transfer. This
// only changes a pointwise publication. Ordered folds producing captured
// scalars remain outside and retain their original grouping and precision.
static void batchRowMap(func::FuncOp fn, scf::ForOp outer, int64_t registers) {
  namespace ct = intentdsl::cutile;
  auto rows = getConstantIntValue(outer.getUpperBound());
  auto nests = outer.getBody()->getOps<scf::ForOp>();
  if (!rows || *rows < 2 || *rows > registers || !llvm::isPowerOf2_64(*rows) ||
      outer.getNumResults() || getConstantIntValue(outer.getLowerBound()) != 0 ||
      getConstantIntValue(outer.getStep()) != 1 ||
      (!nests.empty() && !llvm::hasSingleElement(nests)))
    return;
  // The inner loop is absent when its entire span already fits one row.
  bool single = nests.empty();
  auto inner = single ? outer : *nests.begin();
  if (!single)
    for (Operation &op : outer.getBody()->without_terminator())
      if (&op != inner && !isa<arith::ConstantOp>(op))
        return;
  auto stores = inner.getBody()->getOps<ct::RectWrite>();
  if (!llvm::hasSingleElement(stores))
    return;
  auto store = *stores.begin();
  auto physical = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!physical || physical.getRank() != 3 || !physical.hasStaticShape()) return;
  std::optional<int64_t> span = physical.getDimSize(2), step = span;
  if (!single) {
    span = getConstantIntValue(inner.getUpperBound());
    step = getConstantIntValue(inner.getStep());
  }
  if (!span || !step || *step < 1 || !llvm::isPowerOf2_64(*step) ||
      *span < *step || *span % *step || !inner.getInductionVar().getType().isInteger(64) ||
      getConstantIntValue(inner.getLowerBound()) != 0 || inner.getNumResults())
    return;
  auto external = [&](Value v) {
    return !outer->isAncestor(v.getParentBlock()->getParentOp());
  };
  auto layout = [&](Value base, ValueRange indices) -> int64_t {
    auto arg = dyn_cast<BlockArgument>(base);
    if (!arg || arg.getOwner() != &fn.front() || indices.size() != 3 ||
        indices[0] != outer.getInductionVar() || !external(indices[1]))
      return -1;
    auto shift = indices[2].getDefiningOp<arith::ShRUIOp>();
    if (!shift || (single ? getConstantIntValue(shift.getLhs()) != 0 :
                           shift.getLhs() != inner.getInductionVar()) ||
        getConstantIntValue(shift.getRhs()) != llvm::Log2_64(*step))
      return -1;
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
    auto group = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "block.alias_group");
    int64_t pitch;
    if (!shape || !strides || !group || shape.size() != 3 || strides.size() != 3 ||
        shape[0] != *rows || shape[2] != *span || shape[1] <= 0 ||
        __builtin_mul_overflow(shape[1], *span, &pitch) ||
        strides.asArrayRef() != ArrayRef<int64_t>({pitch, *span, 1}))
      return -1;
    return group.getInt();
  };
  auto output = layout(store.getBase(), store.getIndices());
  if (output < 0) return;

  auto panel = [&](Value v) {
    auto type = dyn_cast<RankedTensorType>(v.getType());
    return type && type.getShape() == ArrayRef<int64_t>({1, 1, *step});
  };
  DenseSet<Operation *> live;
  unsigned reads = 0;
  std::function<bool(Value)> prove = [&](Value v) {
    auto *op = v.getDefiningOp();
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!op || op->getBlock() != inner.getBody() || !type ||
        (!panel(v) && type.getShape() != ArrayRef<int64_t>({1, *step})) ||
        !type.getElementType().isIntOrFloat() || type.getElementTypeBitWidth() > 32 ||
        op->getNumResults() != 1 || op->getNumRegions())
      return false;
    if (!live.insert(op).second) return true;
    if (isa<ct::NativeRectRead>(op)) {
      ++reads;
      auto group = layout(op->getOperand(0), op->getOperands().drop_front());
      return group >= 0 && group != output && panel(v) && op->hasAttr("block.complete_rectangle");
    }
    if (auto bc = dyn_cast<ct::TileBroadcast>(op)) {
      auto x = bc.getValue();
      auto t = dyn_cast<RankedTensorType>(x.getType());
      return external(x) && (t ? t.hasStaticShape() && t.getNumElements() == 1 :
                                  x.getType().isIntOrFloat());
    }
    return (isa<ct::ArrayReshape>(op) || op->hasTrait<OpTrait::Elementwise>()) &&
           op->getNumOperands() && isPure(op) && llvm::all_of(op->getOperands(), prove);
  };
  if (!panel(store.getValue()) || !prove(store.getValue()) || !reads || reads > 2)
    return;
  // The proof above admits only single-word intermediates and scalar
  // broadcasts. A single stream with no fork needs one input and one
  // result image. Retain two more images for a second stream or a fork.
  bool chain = reads == 1 && llvm::all_of(live, [](Operation *op) {
    return isa<ct::TileBroadcast>(op) || op->getResult(0).hasOneUse();
  });
  int64_t images = chain ? 2 : 4;
  int64_t width = std::min<int64_t>(*step, llvm::bit_floor<uint64_t>(registers / *rows / images));
  if (width < 32 || width * *rows <= *step)
    return;
  for (Operation &op : inner.getBody()->without_terminator())
    if (&op != store && !live.contains(&op) && (op.getNumRegions() || !isMemoryEffectFree(&op)))
      return;

  OpBuilder b(outer);
  auto loc = outer.getLoc();
  auto col = b.create<arith::ConstantIntOp>(loc, 0, 64);
  auto stepOne = b.create<arith::ConstantIntOp>(loc, 1, 64);
  auto tiles = b.create<arith::ConstantIntOp>(loc, *span / width, 64);
  auto loop = b.create<scf::ForOp>(loc, col, tiles, stepOne);
  loop->setAttr("ct_src.runtime_range", b.getUnitAttr());
  b.setInsertionPointToStart(loop.getBody());
  IRMapping mapping;
  mapping.map(outer.getInductionVar(), col.getResult());
  for (Operation &op : inner.getBody()->without_terminator()) {
    if (!live.contains(&op)) continue;
    if (isa<ct::NativeRectRead>(op))
      mapping.map(op.getOperands().back(), loop.getInductionVar());
    Value old = op.getResult(0);
    auto elem = getElementTypeOrSelf(old);
    auto clone = b.clone(op, mapping);
    auto shape = panel(old) ? RankedTensorType::get({*rows, 1, width}, elem) :
                              RankedTensorType::get({1, *rows * width}, elem);
    clone->getResult(0).setType(shape);
  }
  mapping.map(store.getIndices().back(), loop.getInductionVar());
  b.clone(*store, mapping);
  outer.erase();
}

} // namespace

// An aligned group of owners need not be the innermost physical axis.
// When all other coordinates are uniform bounded scalars, the very same
// memory operation is a rectangular tile, including in a loop that reads
// the preceding publications. Never move it across a loop boundary.
static bool leadingOwnerTransfer(func::FuncOp fn, Operation &entry, Operation *op, int64_t lanes) {
  namespace ct = intentdsl::cutile;
  bool write = isa<ct::TileWrite>(op);
  if (op->getNumOperands() != (write ? 3u : 2u)) return false;
  auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
  auto addr = op->getOperand(1).getDefiningOp<ct::TileAddr>();
  if (!arg || arg.getOwner() != &fn.front() || !addr || addr.getView() != arg ||
      fn.getArgAttr(arg.getArgNumber(), "kir.indexing")) return false;
  // CUDA Tile orders the reads and writes of one in-place array, but
  // another view sharing that storage needs the original access form.
  auto group = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "block.alias_group");
  if (!group || group.getInt() < 0) return false;
  for (auto other : fn.getArguments()) {
    if (other == arg || !isa<MemRefType>(other.getType())) continue;
    auto id = fn.getArgAttrOfType<IntegerAttr>(other.getArgNumber(), "block.alias_group");
    if (!id || id.getInt() < 0 || id.getInt() == group.getInt()) return false;
  }
  auto data = write ? op->getOperand(2) : op->getResult(0);
  auto type = dyn_cast<RankedTensorType>(data.getType());
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  auto owners = entry.getAttrOfType<IntegerAttr>("block.owners");
  auto coords = addr.getCoordinates();
  if (!type || type.getShape() != ArrayRef<int64_t>{lanes} || !owners ||
      type.getElementType() != getElementTypeOrSelf(arg) || !shape || shape.size() < 1 ||
      shape.size() > 5 || shape.size() != coords.size() || shape[0] < lanes || shape[0] % lanes ||
      addr.getProjection().size() != shape.size() || addr.getStrides().size() != shape.size() ||
      !llvm::all_of(addr.getProjection(), [](int64_t a) { return a == 0; }))
    return false;
  Value start;
  if (!matchOwnerTileStart(coords.front(), lanes, start)) return false;
  auto block = start.getDefiningOp<arith::MulIOp>();
  if (!block || getConstantIntValue(block.getRhs()) != lanes) return false;
  auto index = block.getLhs();
  if (auto rem = index.getDefiningOp<arith::RemUIOp>()) {
    if (getConstantIntValue(rem.getRhs()) != shape[0] / lanes ||
        !rem.getLhs().getDefiningOp<ct::TilePid>()) return false;
  } else if (auto low = index.getDefiningOp<arith::AndIOp>()) {
    if (!llvm::isPowerOf2_64(shape[0] / lanes) ||
        getConstantIntValue(low.getRhs()) != shape[0] / lanes - 1 ||
        !low.getLhs().getDefiningOp<ct::TilePid>()) return false;
  } else {
    auto pid = index.getDefiningOp<ct::TilePid>();
    if (!pid || pid.getAxis() != 0 || owners.getInt() != shape[0]) return false;
  }
  auto bounded = [](Value v, int64_t extent) {
    for (unsigned depth = 0; depth < 6; ++depth) {
      if (auto value = getConstantIntValue(v))
        return *value >= 0 && *value < extent;
      auto iv = dyn_cast<BlockArgument>(v);
      auto loop = iv ? dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp()) : scf::ForOp();
      if (!loop || iv != loop.getInductionVar() ||
          getConstantIntValue(loop.getLowerBound()) != 0 || getConstantIntValue(loop.getStep()) != 1)
        return false;
      if (auto end = getConstantIntValue(loop.getUpperBound())) return *end <= extent;
      v = loop.getUpperBound();
    }
    return false;
  };
  SmallVector<Value> indices{index};
  SmallVector<int64_t> constants;
  for (unsigned i = 1; i < shape.size(); ++i) {
    Value at = coords[i];
    if (auto bc = at.getDefiningOp<ct::TileBroadcast>(); bc && bc.getAxis() == -1) {
      if (!bc.getValue().getType().isInteger(64) || !bounded(bc.getValue(), shape[i])) return false;
      indices.push_back(bc.getValue());
    } else {
      auto c = at.getDefiningOp<arith::ConstantOp>();
      auto all = c ? dyn_cast<DenseIntElementsAttr>(c.getValue()) : DenseIntElementsAttr();
      if (!all || !all.isSplat()) return false;
      int64_t n = all.getSplatValue<APInt>().getSExtValue();
      if (n < 0 || n >= shape[i]) return false;
      constants.push_back(n);
      indices.push_back({});
    }
  }
  OpBuilder b(op);
  auto loc = op->getLoc();
  auto it = constants.begin();
  for (auto &v : indices)
    if (!v) v = b.create<arith::ConstantIntOp>(loc, *it++, 64);
  SmallVector<int64_t> extents(shape.size(), 1);
  extents[0] = lanes;
  auto physical = RankedTensorType::get(extents, type.getElementType());
  if (write) {
    Value panel = type == physical ? data : Value(b.create<ct::ArrayReshape>(loc, physical, data));
    b.create<ct::RectWrite>(loc, arg, panel, indices);
  } else {
    auto read = b.create<ct::NativeRectRead>(loc, physical, arg, indices, b.getBoolAttr(false), IntegerAttr{});
    read->setAttr("block.complete_rectangle", b.getUnitAttr());
    Value panel = read.getResult();
    if (type != physical) panel = b.create<ct::ArrayReshape>(loc, type, panel);
    data.replaceAllUsesWith(panel);
  }
  op->erase();
  if (addr->use_empty()) addr.erase();
  return true;
}

// Unmasked complete lanes may have an indirect but uniform row. Keep
// that index scalar: repeating it across the coordinate tensor would
// obscure both the alignment and the fact that this is one contiguous
// transfer. Masked, remapped and partially covered rows stay indexed.
// Fuse all columns of a small coefficient bank into one rectangular
// transfer. Keep the column uses in their original arithmetic order.
static void collectOwnerColumns(func::FuncOp fn, Operation &entry) {
  namespace ct = intentdsl::cutile;
  auto &body = entry.getRegion(0).front();
  SmallVector<Operation *> erase;
  for (auto read : body.getOps<ct::NativeRectRead>()) {
    auto arg = dyn_cast<BlockArgument>(read.getBase());
    auto type = dyn_cast<RankedTensorType>(read.getTile().getType());
    if (!arg || arg.getOwner() != &fn.front() || !read->hasAttr("block.complete_rectangle") ||
        !type || !type.hasStaticShape() || type.getRank() < 2 || type.getShape().back() != 1 ||
        read.getIndices().size() != size_t(type.getRank()) || read.getAllowTma() ||
        getConstantIntValue(read.getIndices().back()) != 0)
      continue;
    auto sizes = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
    if (!sizes || sizes.size() != type.getRank() || !strides ||
        strides.size() != sizes.size() || strides.asArrayRef().back() != 1)
      continue;
    int64_t width = sizes.asArrayRef().back();
    if (width < 2 || !llvm::isPowerOf2_64(width) ||
        type.getNumElements() > 128 / width)
      continue;
    SmallVector<ct::NativeRectRead> columns{read};
    for (Operation *op = read->getNextNode(); op && int64_t(columns.size()) < width;
         op = op->getNextNode()) {
      if (op->getNumRegions() ||
          (!isa<ct::NativeRectRead>(op) && !isMemoryEffectFree(op)))
        break;
      auto next = dyn_cast<ct::NativeRectRead>(op);
      if (!next || next.getBase() != arg)
        continue;
      if (!next->hasAttr("block.complete_rectangle") || next.getAllowTma() ||
          next.getTile().getType() != type ||
          next.getIndices().size() != read.getIndices().size() ||
          !llvm::equal(next.getIndices().drop_back(), read.getIndices().drop_back()) ||
          getConstantIntValue(next.getIndices().back()) != int64_t(columns.size()))
        break;
      columns.push_back(next);
    }
    if (int64_t(columns.size()) != width)
      continue;
    OpBuilder b(read);
    SmallVector<int64_t> dims(type.getShape());
    dims.back() = width;
    auto all = b.create<ct::NativeRectRead>(
        read.getLoc(), RankedTensorType::get(dims, type.getElementType()), arg,
        read.getIndices(), b.getBoolAttr(false), IntegerAttr{});
    all->setAttr("block.complete_rectangle", b.getUnitAttr());
    for (auto [index, col] : llvm::enumerate(columns)) {
      b.setInsertionPoint(col);
      auto slice = b.create<ct::PanelExtract>(col.getLoc(), type, all.getTile(),
          b.getI64IntegerAttr(type.getRank() - 1), b.getI64IntegerAttr(index));
      col.getTile().replaceAllUsesWith(slice.getSlice());
      erase.push_back(col);
    }
  }
  for (auto *op : erase)
    op->erase();
}

// A register row may live across reductions only if all uses of the
// view read it, and no other argument can write through an alias.
static bool immutableInput(func::FuncOp fn, BlockArgument view) {
  namespace ct = intentdsl::cutile;
  auto group = fn.getArgAttrOfType<IntegerAttr>(view.getArgNumber(), "block.alias_group");
  if (!group || group.getInt() < 0)
    return false;
  for (auto other : fn.getArguments()) {
    if (other == view || !isa<MemRefType>(other.getType())) continue;
    auto id = fn.getArgAttrOfType<IntegerAttr>(other.getArgNumber(), "block.alias_group");
    if (!id || id.getInt() < 0 || id.getInt() == group.getInt()) return false;
  }
  return llvm::all_of(view.getUsers(), [](Operation *u) {
    return isa<ct::TileRead, ct::NativeRectRead, ct::TileAddr>(u);
  });
}

struct RowCache {
  int64_t words;
  DenseMap<Value, Value> inputs;
};

// Recover a tile from consecutive whole reductions. The owner coordinate
// must be exactly pid * rows + arange(rows); the other coordinate must
// run from zero to the full reduced extent. This also covers a matrix
// reshaped from one vector, without changing its public array rank.
static bool completeReductionInput(func::FuncOp fn, Operation &entry,
                                   Operation *op, int64_t rows, int64_t count, RowCache &cache) {
  namespace ct = intentdsl::cutile;
  if (!isa<ct::TileRead>(op) || rows < 1 || count < 2 || count % rows ||
      entry.hasAttr("block.pair_axis") || entry.hasAttr("block.fold_split") ||
      entry.hasAttr("block.columns_first") || entry.hasAttr("block.product_extents"))
    return false;
  auto view = dyn_cast<BlockArgument>(op->getOperand(0));
  auto addr = op->getOperand(1).getDefiningOp<ct::TileAddr>();
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!view || view.getOwner() != &fn.front() || !addr || addr.getView() != view ||
      !type || !type.hasStaticShape() || type.getElementType() != getElementTypeOrSelf(view) ||
      !isa<FloatType>(type.getElementType()))
    return false;
  auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.shape");
  auto coords = addr.getCoordinates();
  if (!dims || dims.size() != coords.size() || dims.size() != addr.getStrides().size() ||
      dims.empty() || addr.getStrides().back() != 1)
    return false;
  auto blockId = [&](Value coord) -> Value {
    Value start;
    if (!matchOwnerTileStart(coord, rows, start)) return {};
    if (auto mul = start.getDefiningOp<arith::MulIOp>()) {
      if (getConstantIntValue(mul.getRhs()) != rows) return {};
      start = mul.getLhs();
    } else if (rows != 1) return {};
    auto pid = start.getDefiningOp<ct::TilePid>();
    return pid && pid.getAxis() == 0 ? start : Value();
  };
  auto full = [](Value coord, int64_t length) {
    Value start;
    if (coord.getDefiningOp<ct::TileAxis>())
      return cast<RankedTensorType>(coord.getType()).getShape() == ArrayRef<int64_t>{length};
    return matchOwnerTileStart(coord, length, start) && getConstantIntValue(start) == 0;
  };
  // One horizontal iteration carries a redundant tail predicate. Match
  // its exact bounds and lane expression before removing that predicate.
  auto singlePacket = [&](Value reduced, Value lane, int64_t length) -> Value {
    auto reduce = reduced.getDefiningOp<ct::TileReduce>();
    auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
    Value start;
    if (!reduce || reduce.getAxis() != 0 ||
        cast<RankedTensorType>(reduce->getOperand(0).getType()).getShape() !=
            ArrayRef<int64_t>{1} ||
        !loop || !matchOwnerTileStart(lane, length, start) ||
        start != loop.getInductionVar() || getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getUpperBound()) != length ||
        getConstantIntValue(loop.getStep()) != length || op->getNumOperands() != 3)
      return {};
    auto cmp = op->getOperand(2).getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt || cmp.getLhs() != lane)
      return {};
    auto bound = cmp.getRhs().getDefiningOp<ct::TileBroadcast>();
    if (!bound || bound.getAxis() != -1 || getConstantIntValue(bound.getValue()) != length)
      return {};
    return reduce->getOperand(0);
  };
  SmallVector<Value, 2> ids;
  auto physical = type;
  if (dims.size() == 2 && type.getRank() == 2 && op->getNumOperands() == 2 &&
      addr.getProjection() == ArrayRef<int64_t>{0, 1}) {
    for (unsigned axis : {0u, 1u}) {
      if (dims[axis] != count || type.getDimSize(axis) != rows ||
          dims[1 - axis] < 32 || type.getDimSize(1 - axis) != dims[1 - axis] ||
          !full(coords[1 - axis], dims[1 - axis]))
        continue;
      if (Value pid = blockId(coords[axis])) {
        ids.resize(2);
        ids[axis] = pid;
        break;
      }
    }
  } else if (dims.size() == 2 && rows == 1 && dims[0] == count && dims[1] >= 32 &&
             type.getShape() == ArrayRef<int64_t>{dims[1]} &&
             addr.getProjection() == ArrayRef<int64_t>{0, 0}) {
    Value row;
    if (auto outer = coords[0].getDefiningOp<ct::TileBroadcast>()) {
      if (outer.getAxis() == -1)
        row = singlePacket(outer.getValue(), coords[1], dims[1]);
    } else if (op->getNumOperands() == 2) {
      auto unpack = [](Value x, int axis) -> Value {
        auto shape = x.getDefiningOp<ct::ArrayReshape>();
        if (!shape) return {};
        auto bc = shape->getOperand(0).getDefiningOp<ct::TileBroadcast>();
        return bc && bc.getAxis() == axis ? bc.getValue() : Value();
      };
      Value lane = unpack(coords[1], 1);
      if (lane && full(lane, dims[1]))
        row = unpack(coords[0], 0);
    }
    if (row)
      if (Value pid = blockId(row)) {
        ids = {pid, Value()};
        physical = RankedTensorType::get({1, dims[1]}, type.getElementType());
      }
  } else if (dims.size() == 1 && type.getRank() == 1 && dims[0] % count == 0 &&
             addr.getProjection() == ArrayRef<int64_t>{0}) {
    int64_t length = dims[0] / count;
    if (length < 32 || length > INT32_MAX || type.getNumElements() != length * rows)
      return false;
    Value linear = coords.front();
    if (auto reshape = linear.getDefiningOp<ct::ArrayReshape>()) linear = reshape->getOperand(0);
    auto flat = linear.getDefiningOp<arith::AddIOp>();
    if (!flat) return false;
    auto leading = flat.getLhs().getDefiningOp<ct::TileBroadcast>();
    if (!leading) return false;
    Value product = leading.getValue();
    if (rows > 1) {
      auto inner = flat.getRhs().getDefiningOp<ct::TileBroadcast>();
      if (op->getNumOperands() != 2 || !inner || leading.getAxis() != 0 ||
          inner.getAxis() != 1 || !full(inner.getValue(), length))
        return false;
    } else {
      if (leading.getAxis() != -1) return false;
      product = singlePacket(product, flat.getRhs(), length);
      if (!product) return false;
    }
    auto mul = product.getDefiningOp<arith::MulIOp>();
    if (!mul) return false;
    auto factor = mul.getRhs().getDefiningOp<ct::TileBroadcast>();
    if (!factor || factor.getAxis() != -1 || getConstantIntValue(factor.getValue()) != length)
      return false;
    if (Value pid = blockId(mul.getLhs())) ids.push_back(pid);
  }
  if (ids.empty()) return false;
  OpBuilder b(op);
  Operation *point = op;
  if (physical != type && isa<scf::ForOp>(op->getParentOp()))
    point = op->getParentOp();
  bool row = ids.size() == 2 && ids[0] && rows == 1 &&
             point->getParentOp() == &entry && ids[0].getParentBlock() == point->getBlock();
  Value data = row ? cache.inputs.lookup(view) : Value{};
  if (!data) {
    int64_t words = physical.getNumElements() *
                    llvm::divideCeil(physical.getElementTypeBitWidth(), 32);
    bool capture = row && words <= cache.words && immutableInput(fn, view);
    if (capture) b.setInsertionPoint(point);
    for (auto &id : ids)
      if (!id) id = b.create<arith::ConstantIntOp>(op->getLoc(), 0, 64);
    auto read = b.create<ct::NativeRectRead>(op->getLoc(), physical, view, ids,
                                              b.getBoolAttr(false), IntegerAttr{});
    read->setAttr("block.complete_rectangle", b.getUnitAttr());
    data = read.getResult();
    if (capture) {
      cache.words -= words;
      cache.inputs[view] = data;
    }
  }
  if (physical != type) {
    b.setInsertionPoint(op);
    data = b.create<ct::ArrayReshape>(op->getLoc(), type, data);
  }
  op->getResult(0).replaceAllUsesWith(data);
  op->erase();
  if (addr->use_empty()) addr.erase();
  return true;
}

void specializeContiguousRows(func::FuncOp fn, int64_t registers) {
  namespace ct = intentdsl::cutile;
  if (fn->hasAttr("kir.iteration") || fn->hasAttr("ct_src.native_views") ||
      fn.empty() || fn.front().empty())
    return;
  auto &entry = fn.front().front();
  auto lanes = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  bool maps = entry.hasAttr("block.parallel_map_sizes");
  bool plane = maps || entry.hasAttr("block.map_strip");
  if (!lanes || lanes.getInt() < 1 ||
      entry.getName().getStringRef() != "ct_src.tile_program")
    return;
  // A recurrence can carry very few independent columns. Its grouped
  // reads already expose the full row extent, so a complete, aligned
  // output at each step can use an ordinary tile store. Keep the original
  // shape threshold for unrelated short maps and all input views.
  bool narrow = !plane && lanes.getInt() > 1 && lanes.getInt() < 512;
  auto owners = entry.getAttrOfType<IntegerAttr>("block.owners");
  if (narrow && (!owners || owners.getInt() % lanes.getInt() ||
                 !llvm::isPowerOf2_64(lanes.getInt())))
    return;
  // The same constants are needed by the launcher's shape and stride
  // specialization, including views not used by the selected access.
  for (auto arg : fn.getArguments()) {
    auto view = dyn_cast<MemRefType>(arg.getType());
    if (!view)
      continue;
    if (fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      return;
    for (auto attr : {"block.shape", "block.strides"}) {
      auto values = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), attr);
      if (!values || values.size() != view.getRank() ||
          !llvm::all_of(values.asArrayRef(), [](int64_t n) { return n > 0; }))
        return;
    }
  }
  auto uniform = [](Value v) -> Value {
    if (auto bc = v.getDefiningOp<ct::TileBroadcast>(); bc && bc.getAxis() == -1)
      v = bc.getValue();
    return v.getType().isInteger(64) || v.getType().isInteger(32) ? v : Value();
  };
  if (plane && !maps && splitMemberPanels(fn, entry)) {
    entry.setAttr("ct_src.contiguous_rows", UnitAttr::get(fn.getContext()));
    fn->setAttr("ct_src.fixed_projection", UnitAttr::get(fn.getContext()));
  }
  DenseSet<Operation *> rowsToPack;
  RowCache cache{registers / 4, DenseMap<Value, Value>()};
  SmallVector<Operation *> transfers;
  entry.walk([&](Operation *op) {
    if (isa<ct::TileRead, ct::TileWrite>(op))
      transfers.push_back(op);
  });
  for (auto *op : transfers) {
    bool write = isa<ct::TileWrite>(op);
    if (!plane && !write && owners && completeReductionInput(fn, entry, op, lanes.getInt(),
                                                             owners.getInt(), cache)) {
      entry.setAttr("ct_src.contiguous_rows", UnitAttr::get(fn.getContext()));
      fn->setAttr("ct_src.fixed_projection", UnitAttr::get(fn.getContext()));
      continue;
    }
    if (narrow) {
      if (leadingOwnerTransfer(fn, entry, op, lanes.getInt())) {
        entry.setAttr("ct_src.contiguous_rows", UnitAttr::get(fn.getContext()));
        fn->setAttr("ct_src.fixed_projection", UnitAttr::get(fn.getContext()));
        continue;
      }
      auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
      // A projected window already shares one uniform interval and
      // guards each dynamic row before entering its transfer block.
      if (!entry.hasAttr("block.window_group") && !entry.hasAttr("block.window_panel") &&
          (!write || !loop || loop.getNumRegionIterArgs() == 0 ||
           loop.getBody()->getOps<ct::PanelExtract>().empty()))
        continue;
    }
    if (!plane && lanes.getInt() != 1 && op->getNumOperands() != (write ? 3u : 2u))
      continue;
    auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
    auto addr = op->getOperand(1).getDefiningOp<ct::TileAddr>();
    if (!arg || arg.getOwner() != &fn.front() || !addr || addr.getView() != arg ||
        fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      continue;
    auto view = cast<MemRefType>(arg.getType());
    auto data = write ? op->getOperand(2) : op->getResult(0);
    auto type = dyn_cast<RankedTensorType>(data.getType());
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
    if (plane || lanes.getInt() == 1) {
      if (shape && (plane ? (rectangularOwnerPlane(entry, op, addr, data, shape.asArrayRef(), write) ||
                             packedOwnerPlane(entry, op, addr, data, shape.asArrayRef(), write))
                          : completeRowPanel(entry, op, addr, data, shape.asArrayRef(), write))) {
        entry.setAttr("ct_src.contiguous_rows", UnitAttr::get(fn.getContext()));
        fn->setAttr("ct_src.fixed_projection", UnitAttr::get(fn.getContext()));
        op->erase();
        if (addr->use_empty())
          addr.erase();
      }
      continue;
    }
    if (!type || type.getRank() != 1 || type.getDimSize(0) != lanes.getInt() ||
        type.getElementType() != view.getElementType() ||
        !shape || !shape.size() || shape.size() != view.getRank() ||
        addr.getCoordinates().size() != shape.size() ||
        addr.getProjection().size() != shape.size() || addr.getStrides().size() != shape.size() ||
        addr.getStrides().back() != 1 || !llvm::all_of(addr.getProjection(),
                                                      [](int64_t a) { return a == 0; }))
      continue;
    auto loc = op->getLoc();
    OpBuilder b(op);
    auto widen = [&](Value v) -> Value {
      if (v.getType().isInteger(64))
        return v;
      return b.create<arith::ExtSIOp>(loc, b.getI64Type(), v);
    };
    auto coords = addr.getCoordinates();
    auto elem = type.getElementType();
    if (!write && coords.size() == 1 && elem.isInteger(64) &&
        llvm::all_of(data.getUsers(), [](Operation *u) { return isa<ct::TileAddr>(u); })) {
      Value id = uniform(coords.front());
      if (!id)
        continue;
      Value v = b.create<ct::NativeRectRead>(
          loc, RankedTensorType::get({1}, elem), arg, ValueRange{widen(id)}, b.getBoolAttr(false),
          IntegerAttr{});
      auto one = b.create<ct::TileReduce>(loc, elem, v, b.getStringAttr("sum"), b.getI64IntegerAttr(0));
      one->setAttr("intent.implementation", b.getStringAttr("exits/cutile::row-collective"));
      Value repeated = b.create<ct::TileBroadcast>(loc, type, one.getResult(), b.getI64IntegerAttr(-1));
      data.replaceAllUsesWith(repeated);
      op->erase();
      if (addr->use_empty()) addr.erase();
      continue;
    }
    int64_t width = lanes.getInt();
    Value base;
    if (!isa<FloatType>(elem) || shape.asArrayRef().back() % width ||
        !matchOwnerTileStart(coords.back(), width, base) || !isKnownMultiple(base, width) ||
        !base.getType().isInteger(64) ||
        !llvm::all_of(coords.drop_back(), [&](Value v) { return bool(uniform(v)); }))
      continue;
    SmallVector<Value> at;
    for (Value v : coords.drop_back())
      at.push_back(widen(uniform(v)));
    // The exact signed multiple is a tile coordinate. A signed division
    // also preserves a possible negative tile origin for padded transfers.
    at.push_back(b.create<arith::FloorDivSIOp>(loc, base, b.create<arith::ConstantIntOp>(loc, width, 64)));
    SmallVector<int64_t> dims(coords.size(), 1);
    dims.back() = width;
    auto rect = RankedTensorType::get(dims, elem);
    entry.setAttr("ct_src.contiguous_rows", b.getUnitAttr());
    fn->setAttr("ct_src.fixed_projection", b.getUnitAttr());
    if (write) {
      Value panel = b.create<ct::ArrayReshape>(loc, rect, data);
      auto store = b.create<ct::RectWrite>(loc, arg, panel, at);
      if (narrow && !entry.hasAttr("block.window_group"))
        rowsToPack.insert(store);
    } else {
      Value panel = b.create<ct::NativeRectRead>(loc, rect, arg, at, b.getBoolAttr(false), IntegerAttr{});
      Value fragment = b.create<ct::ArrayReshape>(loc, type, panel);
      data.replaceAllUsesWith(fragment);
    }
    op->erase();
    if (addr->use_empty()) addr.erase();
  }
  if (entry.hasAttr("block.columns_first"))
    collectOwnerColumns(fn, entry);
  if (!rowsToPack.empty())
    entry.walk([&](scf::ForOp loop) { combineStepRows(loop, lanes.getInt(), rowsToPack); });
  if (registers > 0 && lanes.getInt() == 1 && entry.hasAttr("ct_src.contiguous_rows"))
    for (auto loop : llvm::make_early_inc_range(entry.getRegion(0).front().getOps<scf::ForOp>()))
      batchRowMap(fn, loop, registers);
}

// Bitonic compare/exchange network over a power-of-two integer tile.
static Value sortKeys(Tiles &t, Value keys) {
  int64_t n = cast<RankedTensorType>(keys.getType()).getDimSize(0);
  for (int64_t size = 2; size <= n; size *= 2) {
    for (int64_t span = size / 2; span; span /= 2) {
      int64_t groups = n / (2 * span);
      Value block = reshape(t, keys, {groups, 2, span});
      auto halfTy = cast<RankedTensorType>(
          t.shaped({groups, 1, span}, t.elem(keys.getType())));
      auto half = [&](int64_t side) -> Value {
        return t.b.create<intentdsl::cutile::ExtractHalf>(
            t.loc, halfTy, block, side, groups, span);
      };
      Value a = half(0), b = half(1);
      Value low = t.b.create<arith::MinSIOp>(t.loc, a, b),
            high = t.b.create<arith::MaxSIOp>(t.loc, a, b);
      auto axis = t.lanes(groups);
      auto flag = t.b.create<arith::AndIOp>(
          t.loc, axis, t.like(t.integer(size / (2 * span)), axis.getType()));
      auto ascending =
          t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq, flag,
                                    t.like(t.integer(0), axis.getType()));
      Value direction = reshape(
          t,
          t.like(ascending, t.shaped({groups, span}, t.b.getI1Type()),
                 /*axis=*/0),
          {groups, 1, span});
      auto pair = [&](Value lhs, Value rhs) -> Value {
        return t.b.create<arith::SelectOp>(t.loc, direction, lhs, rhs);
      };
      Value merged = t.b.create<intentdsl::cutile::CatPair>(
          t.loc, block.getType(), pair(low, high), pair(high, low));
      keys = reshape(t, merged, {n});
    }
  }
  return keys;
}
intentdsl::block::OwnerAccess
nativeOwnerViews(const intentdsl::block::OwnerMachine *om) {
  return {rectangle,
          panel,
          /*scalarBroadcastRead=*/false,
          /*nativeTileGather=*/false,
          /*nativeTileHistogram=*/false,
          /*minMmaRows=*/om ? om->operandGroupRows : 0,
          groupedPanel,
          /*scatterPanelWidth=*/om ? om->scatterPanelWidth : 0,
          sortKeys,
          [](Tiles &t, Value tile, Value column) -> Value {
            auto type = cast<RankedTensorType>(tile.getType());
            return t.b.create<intentdsl::cutile::ExtractColumn>(
                t.loc, t.shaped({type.getDimSize(0)}, type.getElementType()),
                tile, column);
          },
          // Estimate in tile instructions: branch and join, reshape and
          // extract an operand, and materialize and broadcast a result.
          /*uniformBranch=*/{2, 2, 2}, om ? om->countStrip : nullptr,
          /*scalarGatherWidth=*/0,
          [](Tiles &t, Value ranks, Value bits) -> std::pair<Value, Value> {
            auto tile = cast<RankedTensorType>(ranks.getType());
            auto row = t.shaped({tile.getDimSize(0)}, t.b.getI32Type());
            auto pick = t.b.create<intentdsl::cutile::StableRowPick>(
                t.loc, row, row, ranks, bits);
            return {pick.getWinner(), pick.getPosition()};
          }};
}
} // namespace intentdsl::cutile_pipeline
