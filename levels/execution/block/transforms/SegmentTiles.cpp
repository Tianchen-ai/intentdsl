#include "intentdsl/levels/execution/block/ir/SegmentTiles.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "intentdsl/levels/execution/block/ir/TileQuotient.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "MatrixTransfers.h"
#include "PanelArithmetic.h"
#include "ValueBounds.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/StringSwitch.h"

namespace intentdsl::block {
using namespace mlir;
using shared::SegmentInput;
using shared::SegmentReduction;

namespace {
// A projection is a one-dimensional SSA value viewed along a specific
// dimension of a two-dimensional expression. Expand it only at the point
// of use. Transposition is absorbed by the consuming contraction.
struct Fragment {
  Value value;
  int axis = -1;
  bool transposed = false;
  Fragment() = default;
  Fragment(Value v, int axis = -1, bool transpose = false)
      : value(v), axis(axis), transposed(transpose) {}
};

using Record = llvm::SmallVector<Value>;

class SegmentEmitter {
  const SegmentReduction &domain;
  SegmentTile tile;
  Tiles t;
  OpBuilder &b;
  Location loc;
  SmallVector<Value> outer;
  Value rowBase, rowBlock, row, activeRows, member, memberStart, memberBlock, activeMembers, blockIndex;
  bool rectangles, descriptors;
  DenseMap<Value, Fragment> values;
  DenseMap<Value, Record> records;
  std::optional<shared::NormalizedMoment> joint;
  SegmentIntervals intervals;
  Value interval;
  Value satisfied, domainEnd, lastMember;
  bool onDiagonal = false;
  bool failed = false;

  // For j <= i a nonempty contiguous segment [s,e) contains an eligible
  // member precisely when s <= i. The full prefix proves this directly.
  // On a bounded traversal s is a multiple of width strictly below the
  // exclusive row-tile end. If each aligned row tile is contained in one
  // width interval, even the last s is <= the first row. No claim about
  // finite scores, inputs or the contents of the payload is needed.
  bool coversEveryRow() const {
    if (domain.band)
      return t.fn->hasAttr("block.fold_segment_validity") && (satisfied || onDiagonal);
    return t.fn->hasAttr("block.fold_segment_validity") &&
           (satisfied || domain.indexed || domain.completeMembers || domain.members <= tile.members ||
            (t.fn->hasAttr("block.identity_suffix") && tile.members % tile.rows == 0));
  }

  Fragment reject(Operation *op, StringRef reason) {
    if (!failed)
      op->emitError() << reason;
    failed = true;
    return {};
  }

  Value less(Value indices, int64_t n) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, indices,
                                   t.like(t.integer(n), indices.getType()));
  }

  Value extend(Value mask, Type type, int axis) {
    auto shape = cast<RankedTensorType>(type).clone(b.getI1Type());
    return t.like(mask, shape, axis);
  }

  Value where(Value mask, Value yes, Value no) {
    return b.create<arith::SelectOp>(loc, mask, yes, no);
  }

  SmallVector<Value> groupedCoordinates(ArrayRef<int64_t> groups) {
    SmallVector<Value> coordinates(outer);
    for (auto [axis, group] : llvm::enumerate(groups)) {
      if (group <= 1)
        continue;
      if (group == domain.outer[axis])
        coordinates[axis] = t.integer(0);
      else
        coordinates[axis] = b.create<arith::DivUIOp>(loc, coordinates[axis], t.integer(group));
    }
    return coordinates;
  }

  // One view address per tile. The payload dimension is read only for a
  // proven, complete physical vector. The other dimensions may have tails.
  Value address(Value base, Value major, Value minor = {}, ArrayRef<int64_t> groups = {}) {
    auto indices = groupedCoordinates(groups);
    SmallVector<int64_t> projection(outer.size(), -1);
    indices.push_back(major);
    projection.push_back(0);
    if (minor) {
      indices.push_back(minor);
      projection.push_back(1);
    }
    return t.address(base, indices, projection);
  }

  // Segment coordinates come from an aligned grid, not from a data
  // dependent gather. Keep the tile index until the array exit. The
  // group quotient is on the outer coordinates only.
  bool rectangle(Value base, Value block, Value start, int64_t rows, int64_t width,
                 ArrayRef<int64_t> groups, Value &value, bool store) {
    auto arg = dyn_cast<BlockArgument>(base);
    if ((!rectangles && !descriptors) || !arg || arg.getOwner() != &t.fn.front() ||
        t.fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      return false;
    auto strides = t.fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
    if (!strides || strides.size() != outer.size() + 1 + bool(width) ||
        strides.asArrayRef().back() != 1)
      return false;
    auto at = groupedCoordinates(groups);
    SmallVector<int64_t> dims(at.size(), 1), logical{rows};
    at.push_back(descriptors ? start : block);
    dims.push_back(rows);
    if (width) {
      at.push_back(t.integer(0));
      dims.push_back(width);
      logical.push_back(width);
    }
    // Descriptor offsets are in elements, array offsets in tiles. All
    // owners are in range and the only ragged dimension is the row span.
    // Zero-filled reads are neutralized on the contracted member axis.
    // Vector statistics remain independent ordinary stores.
    if (descriptors) {
      auto shape = t.shape(base);
      auto mem = cast<MemRefType>(base.getType());
      if (!width || !shape || shape.asArrayRef().back() != width ||
          !matrixDescriptorCompatible(shape.asArrayRef(), strides.asArrayRef(), dims,
                                      llvm::divideCeil(mem.getElementTypeBitWidth(), 8)))
        return false;
      if (store)
        writeMatrixDescriptor(t, base, t.reshapeTile(value, dims), at,
                              shape.asArrayRef(), strides.asArrayRef(), dims);
      else {
        Value tile = readMatrixDescriptor(t, base, at, shape.asArrayRef(),
                                          strides.asArrayRef(), dims);
        value = t.reshapeTile(tile, logical);
      }
      return true;
    }
    SmallVector<Value> args{base};
    if (store)
      args.push_back(t.reshapeTile(value, dims));
    llvm::append_range(args, at);
    if (store)
      t.op("rect_write", args);
    else {
      auto type = t.shaped(dims, cast<MemRefType>(base.getType()).getElementType());
      auto read = t.op("rect_read", args, type,
                       {b.getNamedAttr("allow_tma", b.getBoolAttr(false))});
      value = t.reshapeTile(read->getResult(0), logical);
    }
    return true;
  }

  // The interval proof ties each lane to either one immutable owner,
  // the local row or partition*width + member. Such gathers use the
  // ordinary rectangular microkernel even when different owners have
  // different final extents. Page tables and translated views keep their
  // indexed address policy.
  bool intervalRectangle(Operation *op, bool memberPanel, int64_t width,
                         Value &value, bool store) {
    if (!rectangles || !domain.indexed || !domain.indexed->intervalWidth ||
        domain.indexed->clipped || domain.indexed->groupedRows ||
        (memberPanel && domain.indexed->intervalWidth % tile.members) ||
        (store && domain.rows % tile.rows))
      return false;
    auto base = op->getOperand(0);
    auto arg = dyn_cast<BlockArgument>(base);
    if (!arg || arg.getOwner() != &t.fn.front() ||
        t.fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      return false;
    auto strides = t.fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
    auto *pack = op->getOperand(1).getDefiningOp();
    if (!strides || strides.size() != pack->getNumOperands() || (!width && !store) ||
        strides.asArrayRef().back() != 1)
      return false;
    int64_t rows = memberPanel ? tile.members : tile.rows;
    SmallVector<Value> at;
    SmallVector<int64_t> dims;
    for (Value axis : pack->getOperands().drop_back(bool(width))) {
      auto owner = llvm::find(domain.indexed->owners, axis);
      if (owner != domain.indexed->owners.end()) {
        at.push_back(outer[owner - domain.indexed->owners.begin()]);
        dims.push_back(1);
      } else {
        dims.push_back(rows);
        if (memberPanel) {
          Value origin = emit(domain.indexed->intervalBase).value;
          if (!origin)
            return false;
          Value start = b.create<arith::AddIOp>(loc, origin, memberStart);
          // Both addends are nonnegative multiples of the power-of-two
          // panel height. Keep signed division off the device hot path.
          at.push_back(b.create<arith::ShRUIOp>(loc, start, t.integer(llvm::Log2_64(rows))));
        } else
          at.push_back(rowBlock);
      }
    }
    if (width) {
      dims.push_back(width);
      at.push_back(t.integer(0));
    }
    SmallVector<Value> args{base};
    if (store)
      args.push_back(t.reshapeTile(value, dims));
    llvm::append_range(args, at);
    if (store)
      t.op("rect_write", args);
    else {
      auto type = t.shaped(dims, cast<MemRefType>(base.getType()).getElementType());
      auto read = t.op("rect_read", args, type,
                       {b.getNamedAttr("allow_tma", b.getBoolAttr(false))});
      value = t.reshapeTile(read->getResult(0), {rows, width});
    }
    return true;
  }

  // A gathered panel has a proven one-dimensional index for each logical
  // lane plus an independent payload coordinate. The intermediate metadata
  // lookup must obey the very same tail predicate as the payload itself.
  Value indexedAddress(Operation *op) {
    SmallVector<int64_t> projection;
    SmallVector<Value> coordinates;
    auto *indices = op->getOperand(1).getDefiningOp();
    for (auto v : indices->getOperands()) {
      auto coord = emit(v);
      if (!coord.value)
        return {};
      Value index = coord.value;
      if (getElementTypeOrSelf(index).isInteger(32)) {
        auto type = dyn_cast<RankedTensorType>(index.getType());
        index = b.create<arith::ExtSIOp>(loc, type ? Type(type.clone(b.getI64Type()))
                                                  : Type(b.getI64Type()), index);
      }
      projection.push_back(isa<RankedTensorType>(index.getType()) ? std::max(0, coord.axis) : -1);
      coordinates.push_back(index);
    }
    return t.address(op->getOperand(0), coordinates, projection);
  }

  Value load(const SegmentInput &input) {
    if (input.role == SegmentInput::Scalar)
      return input.value.getDefiningOp() ? emit(input.value).value : input.value;
    if (input.role == SegmentInput::RowCoordinates)
      return domain.indexed ? lastMember : row;
    if (domain.indexed && input.value == domain.indexed->memberPredicate) {
      Value predicate = emit(input.value).value;
      if (!predicate)
        return {};
      return activeMembers ? Value(b.create<arith::AndIOp>(loc, activeMembers, predicate))
                           : predicate;
    }
    if (input.role == SegmentInput::MemberCoordinates)
      return member;
    Value base = input.value.getDefiningOp()->getOperand(0);
    if (domain.hasMatrixInput()) {
      bool query = input.role == SegmentInput::Rows;
      if (domain.indexed) {
        Value panel;
        if (intervalRectangle(input.value.getDefiningOp(), !query, input.payload, panel, false))
          return panel;
        auto addr = indexedAddress(input.value.getDefiningOp());
        if (!addr)
          return {};
        Value valid = query ? activeRows : activeMembers;
        if (!query && domain.indexed->memberPredicate) {
          Value live = emit(domain.indexed->memberPredicate).value;
          if (!live)
            return {};
          valid = valid ? Value(b.create<arith::AndIOp>(loc, live, valid)) : live;
        }
        return t.read(base, addr, valid ? extend(valid, addr.getType(), 0) : Value());
      }
      Value panel;
      if (rectangle(base, query ? rowBlock : memberBlock, query ? rowBase : memberStart,
                    query ? tile.rows : tile.members, input.payload, input.groups, panel, false))
        return panel;
      auto addr = address(base, query ? row : member, t.lanes(input.payload), input.groups);
      Value valid = query ? activeRows : activeMembers;
      return t.read(base, addr, valid ? extend(valid, addr.getType(), 0) : Value());
    }
    auto addr = address(base, row, member, input.groups);
    Value mask;
    if (activeMembers)
      mask = extend(activeMembers, addr.getType(), 1);
    if (activeRows) {
      Value valid = extend(activeRows, addr.getType(), 0);
      mask = mask ? Value(b.create<arith::AndIOp>(loc, mask, valid)) : valid;
    }
    return t.read(base, addr, mask);
  }

  // Each register program owns a complete row. Coordinates within a row
  // are absolute, including when an irregular final tile is peeled.
  Value rowAddress(Value base, Value col = {}) {
    if (!col)
      return t.address(base, rowBase, {-1});
    return t.address(base, {rowBase, col}, {-1, isa<ShapedType>(col.getType()) ? 0 : -1});
  }

  Value rowMember(Value value, Value position, Value mask) {
    Operation *op = value.getDefiningOp();
    if (op->getName().getStringRef() == "kir.map") {
      auto operand = rowMember(op->getOperand(0), position, mask);
      return apply(op, "cast", {operand});
    }
    if (op->getName().getStringRef() == "kir.indices")
      return position;
    auto base = op->getOperand(0);
    return t.read(base, rowAddress(base, position), mask);
  }

  Value apply(Operation *op, StringRef code, ArrayRef<Value> args) {
    return applyPanelMap(t, op, code, args);
  }

  Fragment map(Operation *op) {
    if (satisfied && op->getAttrOfType<StringAttr>("opcode") == "select" &&
        op->getOperand(0) == satisfied && op->getOperand(1).getType() == op->getResult(0).getType())
      return emit(op->getOperand(1));
    SmallVector<Fragment, 3> args;
    SmallVector<int64_t, 2> shape;
    for (Value value : op->getOperands()) {
      auto arg = emit(value);
      if (!arg.value || arg.transposed)
        return reject(op, "invalid map input");
      args.push_back(arg);
      auto type = dyn_cast<RankedTensorType>(arg.value.getType());
      if (!type)
        continue;
      if (arg.axis >= 0) {
        if (shape.empty())
          shape.assign(2, 1);
        if (shape.size() != 2 || (shape[arg.axis] != 1 && shape[arg.axis] != type.getDimSize(0)))
          return reject(op, "incompatible broadcast projection");
        shape[arg.axis] = type.getDimSize(0);
      } else if (shape.empty()) {
        shape.assign(type.getShape().begin(), type.getShape().end());
      } else {
        if (shape.size() != type.getRank())
          return reject(op, "inconsistent map rank");
        for (auto [i, n] : llvm::enumerate(type.getShape())) {
          if (shape[i] != 1 && shape[i] != n)
            return reject(op, "incompatible map shape");
          shape[i] = n;
        }
      }
    }
    auto code = op->getAttrOfType<StringAttr>("opcode").getValue();
    // Signed comparisons of a logical coordinate with a sign-extended
    // scalar do not need 64-bit lanes. Cover the padded final fragment as
    // well as the visible domain. Leave indirect indices and address
    // arithmetic at their original width.
    if (!domain.indexed && args.size() == 2 &&
        (code == "lt" || code == "le" || code == "gt" ||
         code == "ge" || code == "eq" || code == "ne")) {
      auto fits = [&](Value v) {
        if (!getElementTypeOrSelf(v).isInteger(64))
          return false;
        if (v == member && isa<RankedTensorType>(v.getType()))
          return domain.members > 0 && domain.members <= INT32_MAX - tile.members + 1;
        if (v == row && isa<RankedTensorType>(v.getType()))
          return domain.rows > 0 && domain.rows <= INT32_MAX - tile.rows + 1;
        auto ext = v.getDefiningOp<arith::ExtSIOp>();
        return ext && ext.getIn().getType().isInteger(32);
      };
      if (fits(args[0].value) && fits(args[1].value))
        for (auto &arg : args) {
          if (auto ext = arg.value.getDefiningOp<arith::ExtSIOp>();
              ext && ext.getIn().getType().isInteger(32)) {
            arg.value = ext.getIn();
          } else {
            auto type = cast<RankedTensorType>(arg.value.getType());
            arg.value = b.create<arith::TruncIOp>(loc, type.clone(b.getI32Type()), arg.value);
          }
        }
    }
    // Keep coordinate arithmetic on its original vector. A later map can
    // then broadcast either operand of (j[None,:] > i[:,None] - w) once.
    int projected = -1;
    if (shape.size() == 2 && getElementTypeOrSelf(op->getResult(0)).isIndex()) {
      for (int axis : {0, 1})
        if (shape[1 - axis] == 1 && llvm::all_of(args, [=](Fragment x) {
              return x.axis == axis || !isa<ShapedType>(x.value.getType());
            })) {
          projected = axis;
          int64_t extent = shape[axis];
          shape.assign(1, extent);
          break;
        }
    }
    if (code == "fdiv" && args[1].axis == 0 && shape.size() == 2 &&
        shape[1] > 1 && getElementTypeOrSelf(args[1].value).isF32() &&
        t.fn->hasAttr("block.segment_reciprocal") && !t.fn->hasAttr("kir.strict_numerics") &&
        compiler::hasFastMath(op, arith::FastMathFlags::arcp) && kir::allowsSignedFtz(op)) {
      // Invert the row vector before broadcasting. The divide's local
      // permissions must be carried to the replacement arithmetic.
      Value den = args[1].value;
      auto inv = b.create<arith::DivFOp>(loc, t.like(t.scalar(1), den.getType()), den);
      auto type = t.shaped(shape, b.getF32Type());
      auto product = b.create<arith::MulFOp>(loc, t.like(args[0].value, type, args[0].axis),
                                             t.like(inv, type, 0));
      for (Operation *part : {inv.getOperation(), product.getOperation()}) {
        compiler::propagateNumericalFlags({op}, part);
        if (auto mode = op->getAttr("denormal-fp-math"))
          part->setAttr("denormal-fp-math", mode);
      }
      return product.getResult();
    }
    SmallVector<Value, 3> operands;
    for (auto arg : args) {
      auto type = t.shaped(shape, getElementTypeOrSelf(arg.value));
      operands.push_back(t.like(arg.value, type, arg.axis));
    }
    if (code == "select") {
      Value condition = operands.front();
      while (auto *source = condition.getDefiningOp()) {
        if (source->getName().getStringRef() != "block.tile_broadcast")
          break;
        condition = source->getOperand(0);
      }
      if (auto flag = condition.getDefiningOp<arith::ConstantIntOp>();
          flag && flag.getType().isInteger(1))
        return Fragment{operands[flag.value() ? 1 : 2], projected};
    }
    auto value = apply(op, code, operands);
    if (!value)
      return reject(op, "unsupported segment arithmetic");
    if (value != operands.front()) {
      auto *inst = value.getDefiningOp();
      compiler::propagateNumericalFlags({op}, inst);
      if (auto mode = op->getAttr("denormal-fp-math"))
        inst->setAttr("denormal-fp-math", mode);
    }
    return Fragment{value, projected};
  }

  // When a whole run of consecutive members shares one indirect index,
  // issue one load per distinct table slot. Preserve the physical ID (even
  // if it repeats) and expand only the register value for the payload.
  Value sharedTableRead(Value table, Value index) {
    if (!memberStart || activeMembers || domain.indexed->memberPredicate ||
        !satisfied || domain.indexed->intervalWidth)
      return {};
    auto loop = dyn_cast<scf::ForOp>(b.getInsertionBlock()->getParentOp());
    if (!loop || loop.getInductionVar() != memberStart)
      return {};
    auto start = loop.getLowerBound().getDefiningOp<arith::ConstantIntOp>();
    auto step = loop.getStep().getDefiningOp<arith::ConstantIntOp>();
    if (!start || start.value() != 0 || !step || step.value() != tile.members)
      return {};
    auto uniform = [](Value v) -> Value {
      Operation *op = v.getDefiningOp();
      if (op && op->getName().getStringRef() == "block.tile_broadcast" &&
          op->getOperand(0).getType().isInteger(64))
        return op->getOperand(0);
      return {};
    };
    auto add = index.getDefiningOp<arith::AddIOp>();
    if (!add)
      return {};
    Value base = uniform(add.getLhs());
    auto div = (base ? add.getRhs() : add.getLhs()).getDefiningOp<arith::DivUIOp>();
    if (!base)
      base = uniform(add.getRhs());
    if (!base || !div || div.getLhs() != member)
      return {};
    Value divisor = uniform(div.getRhs());
    if (!divisor)
      return {};
    auto stride = divisor.getDefiningOp<arith::ConstantIntOp>();
    if (!stride || stride.value() <= 1 || tile.members % stride.value())
      return {};

    // The full-tile offset is divisible by the run length. Thus
    // floor((offset + j) / d) == offset / d + floor(j / d).
    int64_t runs = tile.members / stride.value();
    Value first = b.create<arith::DivUIOp>(loc, memberStart, divisor);
    first = b.create<arith::AddIOp>(loc, base, first);
    Value slots = t.stepped(first, runs);
    Value data = t.read(table, t.address(table, slots, {0}));
    auto panel = t.shaped({runs, stride.value()}, t.elem(data.getType()));
    return t.reshapeTile(t.like(data, panel, 0), {tile.members});
  }

  Fragment expression(Operation *op, Value accumulator = {}) {
    auto name = op->getName().getStringRef();
    if (name == "kir.project") {
      auto key = op->getAttr("key");
      auto it = llvm::find(domain.keys, key);
      auto result = records.find(op->getOperand(0));
      if (it == domain.keys.end() || result == records.end())
        return reject(op, "unbound record field");
      auto index = it - domain.keys.begin();
      auto &field = result->second[index];
      if (!field && joint && op->getOperand(0) == domain.fold->getRegion(1).front().getArgument(1))
        field = emit(joint->local[index]).value;
      return field;
    }
    if (name == "kir.constant") {
      auto attr = cast<TypedAttr>(op->getAttr("value"));
      if (auto integer = dyn_cast<IntegerAttr>(attr); integer && integer.getType().isIndex())
        return t.integer(integer.getInt());
      return Value(b.create<arith::ConstantOp>(loc, attr));
    }
    if (name == "kir.map")
      return map(op);
    if (name == "kir.view_load" && !domain.ownerScalars.empty()) {
      for (const auto &capture : domain.ownerScalars) {
        if (capture.value != op->getResult(0))
          continue;
        SmallVector<Value> indices;
        for (unsigned axis : capture.axes)
          indices.push_back(outer[axis]);
        auto base = op->getOperand(0);
        return t.read(base, t.address(base, indices, SmallVector<int64_t>(indices.size(), -1)));
      }
    }
    if (domain.indexed && (name == "kir.view_load" || name == "kir.gather")) {
      auto base = op->getOperand(0);
      if (domain.indexed->memberPredicate && name == "kir.gather") {
        auto address = indexedAddress(op);
        return address ? t.read(base, address, activeMembers) : Value{};
      }
      auto index = emit(op->getOperand(1)).value;
      if (!index)
        return {};
      bool varying = isa<RankedTensorType>(index.getType());
      if (varying)
        if (Value shared = sharedTableRead(base, index))
          return shared;
      auto addr = t.address(base, index, {varying ? 0 : -1});
      return t.read(base, addr, varying ? activeMembers : Value{});
    }
    if (domain.indexed && name == "kir.indices") {
      // The member and grouped row coordinates are bound in their
      // respective scopes. The remaining axes are whole physical columns.
      auto *range = op->getOperand(0).getDefiningOp();
      auto n = range->getOperand(1).getDefiningOp()->getAttrOfType<IntegerAttr>("value");
      return t.lanes(n.getInt());
    }
    if (domain.rowCoordinate && name == "kir.dim")
      return t.integer(domain.members);
    if (domain.rowCoordinate && name == "kir.slice") {
      auto index = emit(op->getOperand(1)).value;
      if (!index) return {};
      return rowMember(op->getOperand(0), index, {});
    }
    if (name == "kir.full") {
      auto init = emit(op->getOperand(0)).value;
      if (!init)
        return {};
      if (domain.completeMembers && op == domain.completeMembers.getDefiningOp()) {
        auto type = t.shaped({tile.rows, tile.members}, b.getI1Type());
        return activeMembers ? t.like(activeMembers, type, 1) : t.like(init, type);
      }
      SmallVector<int64_t, 2> dims{tile.rows};
      if (op->getNumOperands() == 3)
        dims.push_back(domain.valueWidth);
      return t.like(init, t.shaped(dims, init.getType()));
    }
    if (name == "kir.slice") {
      auto input = emit(op->getOperand(0));
      if (!input.value)
        return {};
      return {input.value, op->getAttrOfType<StringAttr>("layout") == "an" ? 0 : 1};
    }
    if (name == "kir.transpose")
      return {emit(op->getOperand(0)).value, -1, true};
    if (name == "kir.reduce") {
      auto &combine = op->getRegion(0).front().front();
      auto code = combine.getAttrOfType<StringAttr>("opcode");
      if (code == "logical_or") {
        if (domain.completeMembers && op->getOperand(0) == domain.completeMembers) {
          // Only nonempty physical intervals invoke the summary. The
          // zero-length fold returns the supplied initial record unchanged.
          Value yes = b.create<arith::ConstantIntOp>(loc, 1, 1);
          return t.like(yes, t.shaped({tile.rows}, b.getI1Type()));
        }
        // Analysis checks the false seed, reduction axis and exact
        // absolute-coordinate predicate. The padded end is never a witness.
        Value predicate = domain.band ? domain.band->predicate : domain.inclusivePrefixTest();
        if (!memberStart || op->getOperand(0) != predicate)
          return reject(op, "unproved segment membership reduction");
        if (coversEveryRow()) {
          Value yes = b.create<arith::ConstantIntOp>(loc, 1, 1);
          return t.like(yes, t.shaped({tile.rows}, b.getI1Type()));
        }
        Value limit = domain.indexed ? lastMember : row;
        Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                             limit, t.like(memberStart, limit.getType()));
        if (domain.band) {
          // [s,e) has a witness in (i - w,i] iff s <= i < e + w - 1.
          // Padded keys in the last physical tile cannot be witnesses.
          Value end = b.create<arith::AddIOp>(loc, memberStart, t.integer(tile.members));
          end = b.create<arith::MinSIOp>(loc, end, t.integer(domain.members));
          end = b.create<arith::AddIOp>(loc, end, t.integer(domain.band->extent - 1));
          Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, limit,
                                               t.like(end, limit.getType()));
          valid = b.create<arith::AndIOp>(loc, valid, live);
        }
        return valid;
      }
      auto input = emit(op->getOperand(0)).value;
      auto seed = emit(op->getOperand(1)).value;
      if (!input || !seed)
        return {};
      if (domain.rowCoordinate) {
        if (activeMembers)
          input = where(activeMembers, input, t.like(seed, input.getType()));
        StringRef algebra = code == "add" ? "sum" : code == "minimum" ? "min" : "max";
        // Include the padding identity and both arms of every select.
        // Min and max are closed over the signed input interval. Sums
        // need a distinct proof of accumulator range and are excluded.
        auto loop = dyn_cast_or_null<scf::ForOp>(b.getInsertionBlock()->getParentOp());
        if (algebra != "sum" && t.fn->hasAttr("block.narrow_extrema") &&
            fitsSignedExtremum(input, loop)) {
          auto narrow = cast<RankedTensorType>(input.getType()).clone(b.getI32Type());
          Value lanes = b.create<arith::TruncIOp>(loc, narrow, input);
          Value result = t.reduce(lanes, algebra, 0);
          return b.create<arith::ExtSIOp>(loc, b.getI64Type(), result).getResult();
        }
        return t.reduce(input, algebra, 0);
      }
      bool add = code == "add";
      if (activeMembers)
        input = where(extend(activeMembers, input.getType(), 1), input,
                      t.like(seed, input.getType()));
      return t.reduce(input, add ? "sum" : "max");
    }
    if (name == "kir.tensor_contract") {
      auto a = emit(op->getOperand(0)), bval = emit(op->getOperand(1));
      if (!a.value || !bval.value || a.transposed)
        return reject(op, "expected matrix panels");
      auto lhs = dyn_cast<RankedTensorType>(a.value.getType());
      auto rhs = dyn_cast<RankedTensorType>(bval.value.getType());
      if (!lhs || !rhs || lhs.getRank() != 2 || rhs.getRank() != 2 ||
          lhs.getDimSize(1) != rhs.getDimSize(bval.transposed ? 1 : 0) ||
          lhs.getElementType() != rhs.getElementType())
        return reject(op, "incompatible product tiles");
      // A tail is absence, not a multiplication by a zero-padded value.
      // Only the contracted member axis needs neutralization here.
      if (!bval.transposed && activeMembers)
        a.value = where(extend(activeMembers, lhs, 1), a.value,
                        t.like(b.create<arith::ConstantOp>(loc, b.getZeroAttr(lhs.getElementType())),
                               lhs));
      t.sourceDot = op;
      Value result;
      if (t.fn->hasAttr("block.split_segment_product") && !bval.transposed &&
          lhs.getElementType().getIntOrFloatBitWidth() == 16 && rhs.getDimSize(1) >= 32 &&
          rhs.getDimSize(1) == domain.valueWidth &&
          !kir::requiresSourceDot(op, lhs.getElementType())) {
        // Partition independent output columns only. The two products
        // share one narrow weight tile, a complete reduction axis and
        // disjoint columns of the incoming FP32 accumulator.
        int64_t cols = rhs.getDimSize(1), half = cols / 2;
        auto part = [&](Value v, int side) {
          auto matrix = cast<RankedTensorType>(v.getType());
          return t.op("tile_half", v,
                      t.shaped({matrix.getDimSize(0), half}, matrix.getElementType()),
                      {b.getNamedAttr("side", b.getI64IntegerAttr(side)),
                       b.getNamedAttr("width", b.getI64IntegerAttr(half))})->getResult(0);
        };
        SmallVector<Value, 2> halves;
        for (int side : {0, 1}) {
          Value acc = accumulator ? part(accumulator, side) : Value{};
          halves.push_back(t.dot(a.value, part(bval.value, side), false, acc));
        }
        result = t.op("tile_cat", halves, t.shaped({lhs.getDimSize(0), cols}, b.getF32Type()))
                     ->getResult(0);
      } else {
        result = t.dot(a.value, bval.value, bval.transposed, accumulator);
      }
      t.sourceDot = nullptr;
      return result;
    }
    return reject(op, "unmapped segment expression");
  }

  Fragment emit(Value value) {
    auto found = values.find(value);
    if (found != values.end())
      return found->second;
    // Load a member panel at first use. In a chain of two contractions
    // the second right operand need not occupy registers during the first.
    if (auto arg = dyn_cast<BlockArgument>(value);
        domain.hasMatrixInput() && arg && arg.getOwner() == &domain.fold->getRegion(0).front() &&
        domain.inputs[arg.getArgNumber()].role == SegmentInput::Members)
      return values[value] = load(domain.inputs[arg.getArgNumber()]);
    // A scalar function argument dominates every row and both scopes of
    // a split publication. A nested block argument must still be bound by
    // its own region, never mistaken for a uniform kernel parameter.
    if (auto arg = dyn_cast<BlockArgument>(value);
        arg && arg.getOwner() == &t.fn.front() &&
        ((domain.rowCoordinate && arg.getType().isIntOrFloat()) ||
         (domain.indexed && domain.indexed->intervalWidth && arg.getType().isInteger(32))))
      return arg;
    auto *producer = value.getDefiningOp();
    if (!producer)
      return reject(domain.fold, "unbound segment operand");
    auto result = expression(producer);
    values[value] = result;
    return result;
  }

  Record pack(Block &body) {
    auto *op = body.back().getOperand(0).getDefiningOp();
    auto names = op->getAttrOfType<ArrayAttr>("names");
    Record fields;
    for (auto key : domain.keys) {
      auto it = llvm::find(names, key);
      if (it == names.end()) {
        reject(op, "missing segment field");
        return {};
      }
      fields.push_back(emit(op->getOperand(it - names.begin())).value);
      if (failed)
        return {};
    }
    return fields;
  }

  void bindMembers(Value offset, int64_t width, bool mask) {
    memberStart = offset;
    if (rectangles && domain.hasMatrixInput())
      memberBlock = blockIndex ? blockIndex : t.integer(0);
    member = t.stepped(offset, width);
    if (domain.indexed) {
      values[domain.indexed->memberLane] = member;
      activeMembers = mask ? Value(b.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, member, t.like(domainEnd, member.getType()))) : Value{};
    } else
      activeMembers = mask ? less(member, domain.members) : Value{};
    auto &body = domain.fold->getRegion(0).front();
    for (auto [arg, input] : llvm::zip_equal(body.getArguments(), domain.inputs)) {
      if (domain.rowCoordinate && input.role != SegmentInput::Scalar) {
        auto v = rowMember(input.value, member, activeMembers);
        if (!v) {
          reject(domain.fold, "cannot project member conversion");
          return;
        }
        values[arg] = values[input.value] = v;
      } else if ((!domain.hasMatrixInput() && input.role == SegmentInput::Members) ||
                 input.role == SegmentInput::MemberCoordinates) {
        values[arg] = load(input);
      }
    }
  }

  Record summarize(Value offset, int64_t width, bool mask) {
    bindMembers(offset, width, mask);
    return pack(domain.fold->getRegion(0).front());
  }

  Record merge(ValueRange state, Record summary) {
    if (failed)
      return {};
    auto &combine = domain.fold->getRegion(1).front();
    records[combine.getArgument(0)] = Record(state.begin(), state.end());
    records[combine.getArgument(1)] = std::move(summary);
    return pack(combine);
  }

  // In a complete prefix followed by exactly one boundary panel, the
  // next score contraction reads independent input only. It may overlap
  // the current weighted product without reordering a single merge.
  Operation *independentScore() {
    if (!t.fn->hasAttr("block.segment_score_lookahead") ||
        !t.fn->hasAttr("block.segment_pipeline") ||
        !t.fn->hasAttr("block.fold_segment_validity") ||
        t.fn->hasAttr("block.split_segment_product") || t.fn->hasAttr("kir.strict_numerics") ||
        !joint || !joint->memberValidity || domain.indexed || domain.products != 2 ||
        domain.vectorFields != 1 || domain.initial.size() != 4 || domain.elementBits != 16 ||
        domain.members % tile.members || domain.featureWidth != domain.valueWidth ||
        tile.rows != tile.members || tile.members > domain.valueWidth)
      return nullptr;
    auto &body = domain.fold->getRegion(0).front();
    auto input = [&](Value v, SegmentInput::Role role) {
      auto arg = dyn_cast<BlockArgument>(v);
      return arg && arg.getOwner() == &body && domain.inputs[arg.getArgNumber()].role == role;
    };
    auto payload = joint->product->getOperand(1);
    if (!input(payload, SegmentInput::Members) || !payload.hasOneUse())
      return nullptr;
    for (auto &op : body) {
      if (op.getName().getStringRef() != "kir.tensor_contract" || &op == joint->product)
        continue;
      auto *transpose = op.getOperand(1).getDefiningOp();
      if (transpose && transpose->getName().getStringRef() == "kir.transpose" &&
          input(op.getOperand(0), SegmentInput::Rows) &&
          input(transpose->getOperand(0), SegmentInput::Members) &&
          transpose->getOperand(0).hasOneUse() && transpose->hasOneUse())
        return &op;
    }
    return nullptr;
  }

  Value issueScore(Operation *op, Value offset, Value block) {
    auto key = cast<BlockArgument>(op->getOperand(1).getDefiningOp()->getOperand(0));
    auto &input = domain.inputs[key.getArgNumber()];
    auto base = input.value.getDefiningOp()->getOperand(0);
    Value panel;
    if (!rectangle(base, block, offset, tile.members, input.payload, input.groups, panel, false)) {
      auto indices = t.stepped(offset, tile.members);
      auto addr = address(base, indices, t.lanes(input.payload), input.groups);
      panel = t.read(base, addr);
    }
    t.sourceDot = op;
    auto score = t.dot(values.lookup(op->getOperand(0)).value, panel, true);
    t.sourceDot = nullptr;
    return score;
  }

  // Only the location of the internal weight origin changes. Keep the
  // uncast mass reduction and the authored cast feeding the local dot.
  // A masked row must not consume a dot contaminated by 0 * NaN.
  Record advance(ValueRange state, Value offset, int64_t width, bool mask,
                 Operation *prefetch = nullptr) {
    if (!joint)
      return merge(state, summarize(offset, width, mask));
    bindMembers(offset, width, mask);
    auto &p = *joint;
    auto &combine = domain.fold->getRegion(1).front();
    Record current(state.size());
    current[p.valid] = emit(p.localValidity).value;
    current[p.center] = emit(p.localCenter).value;
    records[combine.getArgument(0)] = Record(state.begin(), state.end());
    records[combine.getArgument(1)] = current;
    Record next(state.size());
    next[p.center] = emit(p.mergedCenter).value;
    next[p.valid] = emit(p.mergedValidity).value;
    Value carry = emit(p.scaledOldMoment).value;
    if (failed) return {};
    auto original = values;
    values[p.localCenter] = next[p.center];
    unsigned translations = 0;
    // In the unguarded product the scaled carry is consumed directly.
    // Keep the full-precision weights through the product only if they
    // fit in the additional output storage budgeted for a guarded update.
    bool covered = p.memberValidity && coversEveryRow();
    bool late = covered && satisfied && !prefetch && !domain.indexed &&
                t.fn->hasAttr("block.segment_late_mass") &&
                !t.fn->hasAttr("block.split_segment_product") &&
                domain.elementBits == 16 && domain.products == 2 &&
                domain.initial.size() == 4 && domain.vectorFields == 1 &&
                tile.members <= domain.valueWidth && p.rebased.size() == 1 &&
                p.rebased.front().index == p.mass;
    Value fused;
    if (late) {
      fused = expression(p.product, carry).value;
      if (failed) return {};
      t.program->setAttr("block.segment_late_mass", b.getUnitAttr());
    }
    for (const auto &field : p.rebased) {
      auto i = field.index;
      Value old = emit(field.carry).value;
      Value partial = emit(p.local[i]).value;
      if (failed) return {};
      next[i] = b.create<arith::AddFOp>(loc, old, partial);
      compiler::propagateNumericalFlags({p.merged[i].getDefiningOp()}, next[i].getDefiningOp());
      translations += field.translated;
    }
    Value upcoming;
    if (prefetch) {
      // Finish the narrow probability first. K and V have the same
      // shape, and the next score is no larger than the output tile.
      // The direct, unguarded product consumes its scaled carry in place.
      emit(p.product->getOperand(0));
      auto start = b.create<arith::AddIOp>(loc, offset, t.integer(width));
      Value nextBlock = rectangles
                            ? Value(b.create<arith::AddIOp>(loc, memberBlock, t.integer(1)))
                            : Value{};
      upcoming = issueScore(prefetch, start, nextBlock);
    }
    if (!late)
      fused = expression(p.product, carry).value;
    if (failed) return {};
    // A peak comparison can fail even in a fully visible segment. Drop
    // the post-MMA select only for a proven OR of the membership predicate.
    next[p.moment] = covered ? fused :
        where(extend(current[p.valid], carry.getType(), 0), fused, carry);
    values = std::move(original);
    for (auto [i, v] : llvm::enumerate(next))
      if (!v) next[i] = emit(p.merged[i]).value;
    t.program->setAttr("block.rebased_reductions", b.getI64IntegerAttr(p.rebased.size()));
    t.program->setAttr("block.translated_reductions", b.getI64IntegerAttr(translations));
    t.program->setAttr("block.joint_moment", b.getUnitAttr());
    if (upcoming)
      next.push_back(upcoming);
    return next;
  }

  // Keep a separate SSA map for each instantiation of the author regions.
  // Only capture bindings dominate both the loop and its peeled tail.
  Record partition(bool splitIndexed = false) {
    const int64_t width = tile.members;
    if (domain.indexed) {
      // Preserve zero-trip domains, including empty interior splits. The
      // last member is count-1 by construction. For every executed step,
      // offset < count proves membership for every row of the group.
      Record state;
      for (auto init : domain.initial)
        state.push_back(emit(init).value);
      if (failed)
        return {};
      auto captures = values;
      bool exact = domain.indexed->intervalWidth &&
                   !domain.indexed->clipped &&
                   !(domain.indexed->intervalWidth % width) &&
                   !(domain.indexed->intervalExtent % domain.indexed->intervalWidth);
      auto sweep = [&](Value lo, Value hi, bool complete) {
        Value step = t.integer(exact ? 1 : width);
        auto loop = b.create<scf::ForOp>(loc, lo, hi, step, state);
        // A known number of intervals still carries one matrix across
        // the sweep. Never duplicate the body at every member.
        loop->setAttr("block.runtime_range", b.getUnitAttr());
        if (exact)
          loop->setAttr("block.complete_intervals", b.getUnitAttr());
        b.setInsertionPointToStart(loop.getBody());
        Value offset = loop.getInductionVar();
        if (exact)
          offset = b.create<arith::MulIOp>(loc, offset, t.integer(width));
        if (complete)
          satisfied = domain.inclusivePrefixTest();
        auto next = advance(loop.getRegionIterArgs(), offset, width, !complete);
        satisfied = {};
        if (failed)
          return;
        b.create<scf::YieldOp>(loc, next);
        b.setInsertionPointAfter(loop);
        records.clear();
        values = captures;
        state.assign(loop.getResults().begin(), loop.getResults().end());
      };
      auto &index = *domain.indexed;
      Value zero = t.integer(0);
      if (splitIndexed && !index.intervalWidth && !index.memberPredicate &&
          domain.inclusivePrefixTest() && domain.hasMatrixInput() &&
          domain.members / index.estimatedPartitions >= 2 * width) {
        // The estimated length only controls code size. Legality uses
        // the actual, nonnegative run length, even for repeated physical
        // indices. Each full logical tile ends before count, whose last
        // index was proved to be the inclusive bound of every query.
        Value end = b.create<arith::MaxSIOp>(loc, domainEnd, zero);
        Value tail = b.create<arith::RemUIOp>(loc, end, t.integer(width));
        Value split = b.create<arith::SubIOp>(loc, end, tail);
        sweep(zero, split, true);
        if (!failed)
          sweep(split, end, false);
      } else {
        sweep(zero, exact ? t.integer(index.intervalWidth / width) : domainEnd, exact);
      }
      return state;
    }
    const int64_t n = domain.members;
    if (n <= width)
      return summarize(t.integer(0), width, n != width);
    const int64_t remainder = n % width;
    const int64_t minimum = domain.hasMatrixInput() ? 16 : 32;
    const int64_t tail = std::max<int64_t>(minimum, llvm::PowerOf2Ceil(remainder));
    // The tail changes the physical register extent, never the logical
    // partition. Matrix panels retain their native contraction shape.
    bool peel = !domain.hasMatrixInput() && remainder && tail < width;
    int64_t stop = peel ? n - remainder : n;
    auto captures = values;
    Record state;
    if (stop == width) {
      state = summarize(t.integer(0), width, false);
    } else {
      for (auto value : domain.initial)
        state.push_back(emit(value).value);
      if (failed)
        return {};
      auto idx = [&](int64_t i) { return b.create<arith::ConstantIndexOp>(loc, i); };
      Value upper = idx(stop);
      if (t.fn->hasAttr("block.identity_suffix")) {
        // A segment starting at or after the exclusive end of this row
        // tile contributes the identity for every published field.
        Value limit = b.create<arith::AddIOp>(loc, rowBase, t.integer(tile.rows));
        if (stop < int64_t(llvm::alignTo(domain.rows, tile.rows)))
          limit = b.create<arith::MinSIOp>(loc, limit, t.integer(stop));
        upper = b.create<arith::IndexCastOp>(loc, b.getIndexType(), limit);
        t.program->setAttr("block.prefix_bound", b.getUnitAttr());
      }
      auto traverse = [&](Value begin, Value end, Value proved, Operation *prefetch = nullptr) {
        // Count complete tile indices. The prefix may stop inside the
        // final tile, but its starting index is always aligned.
        bool counted = rectangles && domain.hasMatrixInput() &&
                       std::max(domain.rows, domain.members) <= INT32_MAX - tile.rows;
        Value step = idx(width);
        if (counted) {
          auto narrow = [&](Value v) -> Value {
            return b.create<arith::IndexCastOp>(loc, b.getI32Type(), v);
          };
          begin = narrow(b.create<arith::DivUIOp>(loc, begin, step));
          auto top = b.create<arith::AddIOp>(loc, end, idx(width-1));
          end = narrow(b.create<arith::DivUIOp>(loc, top, step));
          step = b.create<arith::ConstantIntOp>(loc, 1, 32);
        }
        if (prefetch)
          state.push_back(issueScore(prefetch, t.integer(0), t.integer(0)));
        auto loop = b.create<scf::ForOp>(loc, begin, end, step, state);
        loop->setAttr("block.runtime_range", b.getUnitAttr());
        b.setInsertionPointToStart(loop.getBody());
        Value iv = loop.getInductionVar();
        if (counted)
          blockIndex = b.create<arith::ExtUIOp>(loc, b.getI64Type(), iv);
        Value offset = counted
                           ? Value(b.create<arith::MulIOp>(loc, blockIndex, t.integer(width)))
                           : Value(b.create<arith::IndexCastOp>(loc, b.getI64Type(), iv));
        if (rectangles && !counted)
          blockIndex = b.create<arith::DivUIOp>(loc, offset, t.integer(width));
        satisfied = proved;
        ValueRange args = loop.getRegionIterArgs();
        if (prefetch) {
          values[prefetch->getResult(0)] = args.back();
          args = args.drop_back();
        }
        auto updated = advance(args, offset, width, !proved && stop % width, prefetch);
        blockIndex = {};
        satisfied = {};
        if (failed) return;
        b.create<scf::YieldOp>(loc, updated);
        b.setInsertionPointAfter(loop);
        state.assign(loop.getResults().begin(), loop.getResults().end());
      };
      Value lower = idx(0);
      if (interval) {
        // All intervals contain a whole number of complete member tiles.
        // Retain the original member coordinate for projections in the body.
        Value start = b.create<arith::IndexCastOp>(loc, b.getIndexType(), interval);
        Value length = idx(stop / intervals.count);
        lower = b.create<arith::MulIOp>(loc, start, length);
        upper = b.create<arith::AddIOp>(loc, lower, length);
      }
      int64_t lastBase = (domain.rows - 1) / tile.rows * tile.rows;
      // When an aligned row interval can span more than one member tile,
      // the mixed region must remain a loop. A shorter stream can also
      // leave no mixed tile at all, so it cannot be peeled unconditionally.
      const bool oneBoundary = domain.hasMatrixInput() && width % tile.rows == 0 &&
                               stop >= domain.rows;
      bool bounded = t.fn->hasAttr("block.identity_suffix") && lastBase >= width;
      if (bounded && domain.band) {
        // The union of all row windows starts at rowBase + 1 - w. The
        // intersection starts at rowBase + rows - w. Preserve author order
        // and round the former down, the latter up, to physical key tiles.
        auto start = [&](int64_t delta) -> Value {
          Value cut = b.create<arith::AddIOp>(loc, rowBase, t.integer(delta - domain.band->extent));
          cut = b.create<arith::MaxSIOp>(loc, cut, t.integer(0));
          cut = b.create<arith::DivUIOp>(loc, cut, t.integer(width));
          cut = b.create<arith::MulIOp>(loc, cut, t.integer(width));
          return b.create<arith::IndexCastOp>(loc, b.getIndexType(), cut);
        };
        lower = start(1);
        t.program->setAttr("block.member_band", b.getI64IntegerAttr(domain.band->extent));
        // Aligned powers of two divide one another. At least the larger
        // tile of history keeps the lower and upper edges disjoint. An
        // owner tile can span multiple key tiles on either edge.
        bounded = stop >= domain.rows && domain.band->extent >= std::max(width, tile.rows);
        if (bounded) {
          Value firstFull = start(tile.rows + width - 1);
          traverse(lower, firstFull, {});
          if (failed) return {};
          values = captures;
          records.clear();
          lower = firstFull;
        }
      }
      if (bounded) {
        if (Value test = domain.band ? domain.band->predicate : domain.inclusivePrefixTest()) {
          // Every complete segment ending at or before rowBase is
          // entirely visible. The mixed region retains the original test.
          Value count = b.create<arith::DivUIOp>(loc, rowBase, t.integer(width));
          Value end = b.create<arith::MulIOp>(loc, count, t.integer(width));
          if (stop < domain.rows)
            end = b.create<arith::MinSIOp>(loc, end, t.integer(stop / width * width));
          Value split = b.create<arith::IndexCastOp>(loc, b.getIndexType(), end);
          t.program->setAttr("block.prefix_split", b.getUnitAttr());
          auto *prefetch = oneBoundary && !domain.band ? independentScore() : nullptr;
          traverse(lower, split, test, prefetch);
          if (failed) return {};
          values = captures;
          records.clear();
          if (oneBoundary) {
            if (prefetch) {
              // When the prefix is empty, the seed is the boundary.
              // Otherwise the last iteration fetched it exactly once.
              values[prefetch->getResult(0)] = state.pop_back_val();
              t.program->setAttr("block.segment_score_lookahead", b.getUnitAttr());
            }
            blockIndex = count;
            onDiagonal = bool(domain.band);
            auto result = advance(state, end, width, stop % width);
            onDiagonal = false;
            blockIndex = {};
            return result;
          }
          lower = split;
        }
      }
      traverse(lower, upper, {});
      if (failed) return {};
    }
    if (!peel || failed)
      return state;
    values = std::move(captures);
    records.clear();
    return merge(state, summarize(t.integer(stop), tail, tail != remainder));
  }

  void owners() {
    auto *dest = domain.stores.front();
    int64_t count = domain.rows;
    for (int64_t n : domain.outer)
      count *= n;
    auto set = [&](StringRef key, int64_t n) {
      t.program->setAttr(key, b.getI64IntegerAttr(n));
    };
    set("block.owners", count);
    set("block.owner_tile", tile.rows);
    set("block.token_span", tile.members);
    set("block.pair_axis", domain.indexed ? domain.indexed->rowAxis : domain.outer.size());
    if (domain.indexed)
      set("block.group_rows", domain.rows);
    if (domain.hasMatrixInput()) {
      if (domain.products > 2)
        set("block.segment_products", domain.products);
      for (StringRef key : {"block.segment_transfers", "block.segment_pipeline"})
        t.program->setAttr(key, b.getBoolAttr(t.fn->hasAttr(key)));
    }
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < t.program->getNumOperands(); ++i)
      axes.push_back(i);
    t.program->setAttr("axes", b.getDenseI64ArrayAttr(axes));
    auto arg = cast<BlockArgument>(dest->getOperand(0));
    t.fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(arg.getArgNumber()));
    Value group = t.pid(0);
    int64_t blocks = llvm::divideCeil(domain.rows, tile.rows);
    // Segment analysis proved disjoint outputs and no input/output alias.
    // A causal prefix makes later row tiles more expensive. Only permute
    // independent programs. The member loop and its merge order stay intact.
    const bool prefix = !domain.indexed && !domain.rowCoordinate && blocks > 1 &&
                        domain.hasMatrixInput() && !t.fn->hasAttr("kir.strict_numerics") &&
                        t.fn->hasAttr("block.identity_suffix") && domain.inclusivePrefixTest();
    rowBlock = group;
    if (!domain.outer.empty()) {
      const int64_t groups = prefix && domain.rows > 0 ? count / domain.rows : 0;
      auto width = t.fn->getAttrOfType<IntegerAttr>("block.segment_outer_width");
      if (prefix && width && width.getInt() > 1 && width.getInt() < groups &&
          groups % width.getInt() == 0) {
        // Split the group into (band, lane). Visit lane first, then row
        // block, then band. All bands have equal width, including the last.
        auto lanes = t.integer(width.getInt());
        auto lane = b.create<arith::RemUIOp>(loc, group, lanes);
        auto index = b.create<arith::DivUIOp>(loc, group, lanes);
        rowBlock = b.create<arith::RemUIOp>(loc, index, t.integer(blocks));
        auto band = b.create<arith::DivUIOp>(loc, index, t.integer(blocks));
        group = b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, band, lanes), lane);
        t.program->setAttr("block.segment_outer_width", width);
      } else if (prefix && groups > 1 && (t.fn->hasAttr("block.segment_outer_fast") ||
                                         (width && width.getInt() == groups))) {
        // A grid of groups * ceil(rows / tile.rows) covers the tail in
        // every group. Move the quotient and remainder to the other axis.
        rowBlock = b.create<arith::DivUIOp>(loc, group, t.integer(groups));
        group = b.create<arith::RemUIOp>(loc, group, t.integer(groups));
        t.program->setAttr("block.segment_outer_fast", b.getUnitAttr());
      } else {
        rowBlock = b.create<arith::RemUIOp>(loc, group, t.integer(blocks));
        group = b.create<arith::DivUIOp>(loc, group, t.integer(blocks));
      }
      outer.resize(domain.outer.size());
      for (int i = int(outer.size()) - 1; i >= 0; --i) {
        outer[i] = i == 0 ? group : Value(b.create<arith::RemUIOp>(loc, group, t.integer(domain.outer[i])));
        if (i)
          group = b.create<arith::DivUIOp>(loc, group, t.integer(domain.outer[i]));
      }
    }
    if (prefix && t.fn->hasAttr("block.segment_longest_first")) {
      rowBlock = b.create<arith::SubIOp>(loc, t.integer(blocks - 1), rowBlock);
      t.program->setAttr("block.segment_longest_first", b.getUnitAttr());
    }
    rowBase = b.create<arith::MulIOp>(loc, rowBlock, t.integer(tile.rows));
    if (domain.rowCoordinate)
      return;
    row = t.stepped(rowBase, tile.rows);
    if (domain.rows % tile.rows)
      activeRows = less(row, domain.rows);
  }

  // One flat workspace, with a plane for each field. Both stages address
  // it by (interval, logical row, column), independent of their row tiles.
  // Scalar and vector planes start on a whole tile boundary because each
  // plane contains a whole number of owner groups.
  Record exchange(Value part, ValueRange state = {}) {
    bool publish = !state.empty();
    Value ws = t.fn.getArguments().back();
    int64_t rows = intervals.groups * intervals.count;
    auto layout = t.program->getAttrOfType<DenseI64ArrayAttr>("block.segment_intervals");
    int64_t producerRows = layout[2];
    int64_t groups = intervals.groups * producerRows / tile.rows;
    auto block = b.create<arith::AddIOp>(
        loc, t.pid(0), b.create<arith::MulIOp>(loc, part, t.integer(groups)));
    Record result;
    // Lay out wide fields first. A scalar field must not shift the next
    // matrix plane off its natural transfer boundary.
    result.resize(domain.initial.size());
    int64_t offset = 0;
    for (bool matrix : {true, false}) {
      for (auto [i, init] : llvm::enumerate(domain.initial)) {
        auto *full = init.getDefiningOp();
        if ((full->getNumOperands() == 3) != matrix)
          continue;
        bool flag = full->getOperand(0).getType().isInteger(1);
        SmallVector<int64_t, 2> dims{tile.rows};
        if (matrix)
          dims.push_back(domain.valueWidth);
        auto type = t.shaped(dims, b.getF32Type());
        int64_t n = cast<RankedTensorType>(type).getNumElements();
        Value index = b.create<arith::AddIOp>(loc, block, t.integer(offset / n));
        Value data;
        if (publish) {
          data = state[i];
          if (flag)
            data = where(data, t.like(t.scalar(1), type), t.like(t.scalar(0), type));
          data = t.reshapeTile(data, {n});
        }
        if (rectangles) {
          if (publish)
            t.op("rect_write", {ws, data, index});
          else
            data = t.op("rect_read", {ws, index}, t.shaped({n}, b.getF32Type()),
                        b.getNamedAttr("allow_tma", b.getBoolAttr(false)))->getResult(0);
        } else {
          auto base = b.create<arith::MulIOp>(loc, index, t.integer(n));
          auto addr = t.address(ws, t.stepped(base, n), {0});
          if (publish)
            t.write(ws, addr, data);
          else
            data = t.read(ws, addr);
        }
        if (!publish) {
          data = t.reshapeTile(data, dims);
          if (flag)
            data = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, data,
                                           t.like(t.scalar(1), type));
          result[i] = data;
        }
        offset += rows * producerRows * (matrix ? domain.valueWidth : 1);
      }
    }
    return result;
  }

  Record combineIntervals() {
    // The first partial already contains the author's identity. Keep
    // subsequent SSA combines in increasing interval order. Never mix
    // non-adjacent intervals or narrow the record to the output dtype.
    Record state = exchange(t.integer(0));
    auto loop = b.create<scf::ForOp>(loc, t.integer(1), t.integer(intervals.count),
                                     t.integer(1), state);
    loop->setAttr("block.runtime_range", b.getUnitAttr());
    b.setInsertionPointToStart(loop.getBody());
    auto captures = values;
    auto next = merge(loop.getRegionIterArgs(), exchange(loop.getInductionVar()));
    if (failed)
      return {};
    b.create<scf::YieldOp>(loc, next);
    b.setInsertionPointAfter(loop);
    records.clear();
    values = std::move(captures);
    return Record(loop.getResults().begin(), loop.getResults().end());
  }

  LogicalResult lowerScalarRows() {
    values[domain.rowCoordinate] = rowBase;
    for (auto v : domain.rowReads) {
      auto base = v.getDefiningOp()->getOperand(0);
      values[v] = t.read(base, rowAddress(base));
    }
    auto &body = domain.fold->getRegion(0).front();
    for (auto [arg, input] : llvm::zip_equal(body.getArguments(), domain.inputs))
      if (input.role == SegmentInput::Scalar)
        values[arg] = emit(input.value);
    auto captured = values;
    auto state = partition();
    if (failed)
      return failure();
    // Results produced inside the reduction loop are not visible at the
    // publication site. Keep the original tile if it covers the entire row.
    bool resident = domain.members <= tile.members;
    if (!resident)
      values = std::move(captured);
    records.clear();
    records[domain.fold->getResult(0)] = std::move(state);
    for (auto *store : domain.stores) {
      auto dst = store->getOperand(0);
      Value expression = store->getOperand(1);
      if (!isa<ShapedType>(expression.getType())) {
        auto out = emit(expression).value;
        if (!out) return failure();
        t.write(dst, rowAddress(dst), out, {});
        continue;
      }
      // An indexed scalar capture may address any column of an InOut row.
      // Read it once, before the first column is overwritten.
      for (auto &op : domain.fold->getBlock()->without_terminator())
        if (op.getName().getStringRef() == "kir.slice" && !emit(op.getResult(0)).value)
          return failure();
      OpBuilder::InsertionGuard saved(b);
      if (!resident) {
        auto idx = [&](int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); };
        auto loop = b.create<scf::ForOp>(loc, idx(0), idx(domain.members), idx(tile.members));
        loop->setAttr("block.runtime_range", b.getUnitAttr());
        b.setInsertionPointToStart(loop.getBody());
        auto offset = b.create<arith::IndexCastOp>(loc, b.getI64Type(), loop.getInductionVar());
        bindMembers(offset, tile.members, domain.members % tile.members != 0);
      }
      auto out = emit(expression).value;
      if (!out) return failure();
      t.write(dst, rowAddress(dst, member), out, activeMembers);
    }
    t.op("end");
    return success();
  }

public:
  SegmentEmitter(const SegmentReduction &d, SegmentTile plan, ValueRange axes,
                 const MatrixTarget *matrix)
      : domain(d), tile(plan), t(d.function, "owners", "", "block", axes),
        b(t.b), loc(t.loc),
        rectangles(matrix && matrix->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular),
        descriptors(matrix && matrix->globalTransfer == MatrixTarget::GlobalTransfer::Descriptor &&
                    matrix->allowTensorMemory && t.fn->hasAttr("block.segment_transfers")) {
    t.blockFragments = true;
  }

  LogicalResult lower(SegmentIntervals plan, bool producer = false, bool splitIndexed = false) {
    intervals = plan;
    if (t.fn->hasAttr("block.merged_reference")) {
      joint = shared::NormalizedMoment::match(domain);
      if (!joint)
        return domain.fold->emitError("unproved merged-reference schedule");
    }
    owners();
    if (plan.count > 1) {
      int64_t producerRows = cast<IntegerAttr>(t.program->getAttr("block.owners")).getInt() /
                             plan.groups;
      t.program->setAttr("block.segment_intervals", b.getDenseI64ArrayAttr(
          {plan.count, plan.groups, producerRows, plan.mergeRows, plan.words}));
      if (producer) {
        interval = t.pid(1);
        t.program->setAttr("block.fold_split", b.getI64IntegerAttr(plan.count));
      }
    }
    if (domain.rowCoordinate)
      return lowerScalarRows();
    if (domain.indexed) {
      for (auto [iv, coordinate] : llvm::zip_equal(domain.indexed->owners, outer))
        values[iv] = coordinate;
      values[domain.indexed->rowLane] = row;
      bool complete = domain.indexed->intervalWidth &&
                      !domain.indexed->clipped &&
                      domain.indexed->intervalExtent % domain.indexed->intervalWidth == 0;
      domainEnd = complete ? t.integer(domain.indexed->intervalWidth)
                           : emit(domain.indexed->count).value;
      if (!domainEnd)
        return failure();
      lastMember = t.like(b.create<arith::SubIOp>(loc, domainEnd, t.integer(1)), row.getType());
    }
    Record state;
    if (plan.count > 1 && !producer) {
      state = combineIntervals();
    } else {
      auto &summary = domain.fold->getRegion(0).front();
      for (auto [arg, input] : llvm::zip_equal(summary.getArguments(), domain.inputs))
        if (input.role != SegmentInput::Members && input.role != SegmentInput::MemberCoordinates)
          values[arg] = load(input);
      state = partition(splitIndexed);
    }
    if (failed)
      return failure();
    if (producer) {
      exchange(interval, state);
      t.op("end");
      return success();
    }
    records[domain.fold->getResult(0)] = std::move(state);
    for (auto *store : domain.stores) {
      auto output = emit(store->getOperand(domain.indexed ? 3 : 1)).value;
      if (!output)
        return failure();
      auto base = store->getOperand(0);
      if (domain.indexed) {
        bool matrix = cast<RankedTensorType>(output.getType()).getRank() == 2;
        if (intervalRectangle(store, false, matrix ? domain.valueWidth : 0, output, true))
          continue;
        auto addr = indexedAddress(store);
        if (!addr)
          return failure();
        bool vector = cast<RankedTensorType>(addr.getType()).getRank() == 2;
        auto mask = activeRows && vector ? extend(activeRows, addr.getType(), 0) : activeRows;
        t.write(base, addr, output, mask);
        continue;
      }
      bool vector = cast<MemRefType>(base.getType()).getRank() == domain.outer.size() + 2;
      if (domain.hasMatrixInput() &&
          rectangle(base, rowBlock, rowBase, tile.rows, vector ? domain.valueWidth : 0, {}, output, true))
        continue;
      Value addr = address(base, row, vector ? t.lanes(domain.valueWidth) : Value());
      auto mask = activeRows && vector ? extend(activeRows, addr.getType(), 0) : activeRows;
      t.write(base, addr, output, mask);
    }
    t.op("end");
    return success();
  }
};

} // namespace

llvm::Error materializeSegments(const SegmentReduction &stream, SegmentTile tile,
                                const compiler::TargetProfile &target) {
  auto fn = stream.function;
  auto *facts = target.services.get<CallFacts>();
  Builder b(fn.getContext());
  for (auto arg : fn.getArguments()) {
    if (!isa<MemRefType>(arg.getType()))
      continue;
    auto *info = facts->arguments[arg.getArgNumber()].getAsObject();
    for (StringRef key : {"shape", "strides"}) {
      auto *attrs = info ? info->getArray(key) : nullptr;
      if (!attrs)
        return llvm::createStringError("missing layout information");
      SmallVector<int64_t> members;
      for (auto &a : *attrs) {
        if (!a.getAsInteger())
          return llvm::createStringError("invalid axis binding");
        members.push_back(*a.getAsInteger());
      }
      fn.setArgAttr(arg.getArgNumber(), ("block." + key).str(), b.getDenseI64ArrayAttr(members));
    }
    if (auto group = info->getInteger("alias_group"))
      fn.setArgAttr(arg.getArgNumber(), "block.alias_group", b.getI64IntegerAttr(*group));
  }
  auto &body = fn.front();
  // Paged groups collapse an outer owner and a local row into one axis.
  // Independent interval owners retain their own output dimension.
  bool separateRows = !stream.indexed || !stream.indexed->groupedRows;
  SmallVector<Value> axes(stream.outer.size() + separateRows, stream.stores.front()->getOperand(0));
  auto *matrix = target.services.get<MatrixTarget>();
  auto plan = planSegmentIntervals(stream, tile, target);
  if (plan.count > 1) {
    unsigned slot = fn.getNumArguments();
    auto loc = fn.getLoc();
    auto ws = MemRefType::get({ShapedType::kDynamic}, b.getF32Type());
    fn.insertArgument(slot, ws, {}, loc);
    fn.setArgAttr(slot, "block.shape", b.getDenseI64ArrayAttr({plan.words}));
    fn.setArgAttr(slot, "block.strides", b.getDenseI64ArrayAttr({1}));
    // Build against the existing SSA graph, then outline just the
    // producer tile program. Both entries have identical view slots.
    SegmentEmitter producer(stream, tile, axes, matrix);
    if (failed(producer.lower(plan, true)))
      return llvm::createStringError("unable to materialize interval summaries");
    OpBuilder builder(fn);
    auto pre = builder.create<func::FuncOp>(loc, "segment_partials", fn.getFunctionType());
    for (StringRef key : {"denormal-fp-math", "kir.fp_contract", "kir.matmul_precision",
                          "kir.normalization", "kir.division", "intent.semantics", "kir.domain_arg"})
      if (auto attr = fn->getAttr(key))
        pre->setAttr(key, attr);
    pre->setAttr("block.entry", b.getStringAttr(pre.getName()));
    pre.addEntryBlock();
    IRMapping mapping;
    for (auto arg : fn.getArguments()) {
      unsigned i = arg.getArgNumber();
      if (auto attr = fn.getArgAttrDict(i))
        pre.setArgAttrs(i, attr);
      mapping.map(arg, pre.getArgument(i));
    }
    builder.setInsertionPointToEnd(&pre.front());
    builder.clone(body.front(), mapping);
    builder.create<func::ReturnOp>(loc);
    body.front().erase();
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").str());
    if (!abi)
      return abi.takeError();
    abi->getAsArray()->push_back(llvm::json::Object{
        {"name", "intervals"}, {"dtype", "f32"}, {"direction", "Out"},
        {"dims", llvm::json::Array{plan.words}}});
    std::string text;
    llvm::raw_string_ostream(text) << *abi;
    pre->setAttr("kir.abi", b.getStringAttr(text));
    llvm::json::Array slots;
    for (unsigned i = 0; i < slot; ++i)
      slots.push_back(i);
    std::string manifest;
    llvm::raw_string_ostream(manifest) << llvm::json::Value(llvm::json::Object{
        {"entry", pre.getName().str()}, {"arg_slots", std::move(slots)},
        {"workspace", llvm::json::Object{{"shape", llvm::json::Array{plan.words}}, {"dtype", "f32"}}},
        {"grid", llvm::json::Array{plan.groups, plan.count, 1}},
        {"rows", tile.rows}, {"width", 1}, {"native", llvm::json::Object(matrix->segmentPartialLaunch)}});
    fn->setAttr("block.pre_stage", b.getStringAttr(manifest));
    tile.rows = plan.mergeRows;
  }
  SegmentEmitter emitter(stream, tile, axes, matrix);
  bool splitIndexed = target.features.count("indexed-full-tiles") &&
                      !fn->hasAttr("kir.strict_numerics");
  if (failed(emitter.lower(plan, false, splitIndexed)))
    return llvm::createStringError("unable to materialize segment expression");
  while (body.back().getPrevNode() != &body.front())
    body.back().getPrevNode()->erase();
  // A completed register panel can reuse the per-row reciprocal. Never
  // widen intermediates inside the traversal, where widening would compete
  // with live inputs, reduction state and the next contraction.
  if (!fn->hasAttr("kir.strict_numerics") &&
      target.features.count("wide-broadcast-division") &&
      target.features.count("native-binary64-math")) {
    auto *file = target.services.facts.find("register_file");
    int64_t words = file ? file->value.getAsInteger().value_or(0) : 0;
    body.front().walk([&](arith::DivFOp div) {
      if (div->getParentOp() != &body.front() || !div.getLhs().hasOneUse())
        return;
      auto *rhs = div.getRhs().getDefiningOp();
      if (rhs && rhs->getName().getStringRef() == "block.tile_broadcast" &&
          rhs->getAttrOfType<IntegerAttr>("axis").getInt() == 0)
        widenHalfQuotient(div, words);
    });
  }
  fn->removeAttr("kir.structured");
  return llvm::Error::success();
}
} // namespace intentdsl::block
