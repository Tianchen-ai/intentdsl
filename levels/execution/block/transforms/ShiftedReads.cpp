// SPDX-License-Identifier: Apache-2.0
// Retain overlapping samples of a short stencil across adjacent owners.
#include "OwnerTiles.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::block {
namespace {
bool is(Value value, StringRef name) {
  auto *op = value.getDefiningOp();
  return op && op->getName().stripDialect() == name;
}

// The projected rectangular map has coordinates [owner, member]. An output
// transpose makes the owner coordinate contiguous on the write. Generate
// one lane per group of consecutive owners, then interleave the results
// before that write. Only the operand of that single write is replaced.
struct Stencil {
  OwnerTiles &t;
  int64_t owners, members, factor;
  Stencil(OwnerTiles &t, int64_t rows, int64_t cols)
      : t(t), owners(rows), members(cols), factor(1) {}
  Value origin, base;
  DenseMap<Value, int64_t> shifts;
  DenseMap<int64_t, Value> positions;
  DenseMap<Value, Value> memo;

  std::optional<int64_t> shift(Value v) {
    if (v == origin)
      return 0;
    if (auto found = shifts.find(v); found != shifts.end())
      return found->second;
    auto *op = v.getDefiningOp();
    if (!op || !isa<arith::AddIOp, arith::SubIOp>(op))
      return {};
    auto flags = isa<arith::AddIOp>(op) ? cast<arith::AddIOp>(op).getOverflowFlags()
                                        : cast<arith::SubIOp>(op).getOverflowFlags();
    if (flags != arith::IntegerOverflowFlags::none)
      return {};
    auto rhs = op->getOperand(1);
    if (!is(rhs, "tile_broadcast"))
      return {};
    auto n = getConstantIntValue(rhs.getDefiningOp()->getOperand(0));
    auto prev = shift(op->getOperand(0));
    int64_t sum;
    if (!n || !prev ||
        (isa<arith::AddIOp>(op) ? llvm::AddOverflow(*prev, *n, sum)
                                : llvm::SubOverflow(*prev, *n, sum)) ||
        sum < -owners || sum > owners)
      return {};
    shifts[v] = sum;
    return sum;
  }

  bool match(Value output, Block &body, const OwnerMachine &machine) {
    if (!is(output, "tile_address"))
      return false;
    auto *addr = output.getDefiningOp();
    auto axes = addr->getAttrOfType<DenseI64ArrayAttr>("projection");
    if (!axes || llvm::count(axes.asArrayRef(), 1) != 1)
      return false;
    origin = addr->getOperand(1 + std::distance(axes.asArrayRef().begin(), llvm::find(axes.asArrayRef(), 1)));
    auto start = origin.getDefiningOp<arith::AddIOp>();
    if (!start || !is(start.getRhs(), "tile_axis") || !is(start.getLhs(), "tile_broadcast") ||
        !start.getLhs().getDefiningOp()->getOperand(0).getType().isInteger(64))
      return false;
    Value view;
    SmallVector<Value> fixed;
    SmallVector<int64_t> offsets;
    for (auto &op : body) {
      if (op.getName().stripDialect() != "tile_read")
        continue;
      auto *read = op.getOperand(1).getDefiningOp();
      if (!read || !is(op.getOperand(1), "tile_address"))
        return false;
      auto shape = dyn_cast<RankedTensorType>(op.getResult(0).getType());
      if (!shape || shape.getRank() != 2)
        continue;
      auto p = read->getAttrOfType<DenseI64ArrayAttr>("projection");
      if (!p || llvm::count(p.asArrayRef(), 0) != 1)
        return false;
      SmallVector<Value> common;
      for (auto [axis, coord] : llvm::zip_equal(p.asArrayRef(), read->getOperands().drop_front())) {
        if (axis != 0) {
          common.push_back(coord);
          continue;
        }
        auto delta = shift(coord);
        if (!delta)
          return false;
        offsets.push_back(*delta);
      }
      if (view && (view != op.getOperand(0) || common != fixed))
        return false;
      view = op.getOperand(0);
      fixed = common;
    }
    llvm::sort(offsets);
    if (offsets.size() < 2 || offsets.size() > machine.maxGroupReads)
      return false;
    for (size_t i = 1; i < offsets.size(); ++i)
      if (offsets[i] != offsets[i-1] + 1)
        return false;
    // A group of G adjacent owners uses G + taps - 1 samples, and
    // keeps at most G output and G arithmetic fragments alongside them.
    factor = std::min<int64_t>(4, llvm::PowerOf2Ceil(offsets.size()));
    // A register gather can feed a whole contiguous vector store. Double
    // the group when both sides of the transpose have a full vector and
    // the shared strip fits the issue limit. Merging two groups adds a
    // join, so demand more than one saved load from their shared halo.
    auto strides = addr->getAttrOfType<DenseI64ArrayAttr>("strides");
    auto dst = dyn_cast<MemRefType>(addr->getOperand(0).getType());
    if (machine.nativeTileGather && dst && machine.ownerVectorBytes &&
        strides && strides.size() == axes.size() && axes.asArrayRef().back() == 1 &&
        strides.asArrayRef().back() == 1) {
      int64_t bits = dst.getElementTypeBitWidth();
      int64_t wide = factor * 2;
      if (bits * wide == 8 * machine.ownerVectorBytes && offsets.size() - 1 > 1 &&
          int64_t(offsets.size()) >= factor &&
          wide + int64_t(offsets.size()) - 1 <= machine.maxGroupReads &&
          owners % wide == 0 && owners / wide >= wide && members >= wide)
        factor = wide;
    }
    int64_t live = factor * 3 + offsets.size() - 1;
    return owners % factor == 0 && owners / factor >= 4 &&
           live * (owners / factor) * members <= machine.residentRegisters;
  }

  Value row(int64_t delta) {
    if (auto it = positions.find(delta); it != positions.end())
      return it->second;
    Value index = base;
    if (delta)
      index = t.b.create<arith::AddIOp>(t.loc, base, t.like(t.integer(delta), base.getType()));
    return positions[delta] = index;
  }

  // Project only pointwise operations. Broadcast and address projections
  // state which vector denotes owners, even when the two lengths coincide.
  Value project(Value v, int64_t lane) {
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty)
      return v;
    if (Value prior = memo.lookup(v))
      return prior;
    auto *op = v.getDefiningOp();
    if (!op || op->getNumRegions() || op->getNumResults() != 1 ||
        (ty.getRank() != 1 && ty.getRank() != 2) || ty.getDimSize(0) != owners ||
        (ty.getRank() == 2 && ty.getDimSize(1) != members))
      return {};
    if (ty.getRank() == 1 && ty.getElementType().isInteger(64))
      if (auto delta = shift(v))
        return row(*delta + lane);
    auto name = op->getName().stripDialect();
    IRMapping map;
    auto axes = op->getAttrOfType<DenseI64ArrayAttr>("projection");
    if (name != "tile_broadcast" && name != "tile_read" && name != "tile_address" &&
        !(op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)))
      return {};
    if (name == "tile_address" && !axes)
      return {};
    for (auto [i, value] : llvm::enumerate(op->getOperands())) {
      if (!isa<RankedTensorType>(value.getType()))
        continue;
      if ((name == "tile_address" && i && axes[i - 1] == 1) ||
          (name == "tile_broadcast" && op->getAttrOfType<IntegerAttr>("axis").getInt() == 1))
        continue;
      auto next = project(value, lane);
      if (!next)
        return {};
      map.map(value, next);
    }
    auto *clone = t.b.clone(*op, map);
    auto dims = llvm::to_vector(ty.getShape());
    dims[0] /= factor;
    clone->getResult(0).setType(ty.clone(dims));
    return memo[v] = clone->getResult(0);
  }

  bool apply(Operation *write) {
    if (!is(write->getOperand(2), "transpose"))
      return false;
    auto *trans = write->getOperand(2).getDefiningOp();
    OpBuilder::InsertionGuard restore(t.b);
    Block scratch;
    t.b.setInsertionPointToStart(&scratch);
    Value axis = t.lanes(owners / factor);
    Value start = origin.getDefiningOp()->getOperand(0).getDefiningOp()->getOperand(0);
    Value stride = t.like(t.integer(factor), axis.getType());
    Value offset = t.b.create<arith::MulIOp>(t.loc, axis, stride);
    base = t.b.create<arith::AddIOp>(t.loc, t.like(start, axis.getType()), offset);
    SmallVector<Value> planes;
    int64_t total = members * (owners / factor);
    auto type = t.elem(write->getOperand(2).getType());
    for (int64_t i = 0; i < factor; ++i) {
      memo.clear();
      Value data = project(trans->getOperand(0), i);
      if (!data)
        return false;
      Value byMember = t.op("transpose", data, t.shaped({members, owners / factor}, type))
                           ->getResult(0);
      planes.push_back(t.reshapeTile(byMember, {total, 1}));
    }
    for (int64_t n = 2; n <= factor; n *= 2) {
      SmallVector<Value> pairs;
      for (size_t i = 0; i < planes.size(); i += 2)
        pairs.push_back(t.op("tile_cat", {planes[i], planes[i+1]},
                             t.shaped({total, n}, type))->getResult(0));
      planes = std::move(pairs);
    }
    Value interleaved = t.reshapeTile(planes.front(), {members, owners});
    write->getBlock()->getOperations().splice(write->getIterator(), scratch.getOperations());
    write->setOperand(2, interleaved);
    return true;
  }
};
} // namespace

bool OwnerTiles::reuseShiftedReads(const OwnerMachine &machine) {
  auto width = program->getAttrOfType<IntegerAttr>("block.map_strip");
  if (!width || !exactOwners || rows < 8 || width.getInt() < 2 ||
      machine.residentRegisters <= 0)
    return false;
  Block &body = program->getRegion(0).front();
  Operation *write = nullptr;
  for (auto &op : body.without_terminator()) {
    if (op.getName().stripDialect() == "tile_write") {
      if (write || op.getNumOperands() != 3)
        return false;
      write = &op;
    } else if (op.getNumRegions() ||
               (!isMemoryEffectFree(&op) && op.getName().stripDialect() != "tile_read"))
      return false;
  }
  Stencil plan{*this, rows, width.getInt()};
  return write && plan.match(write->getOperand(1), body, machine) && plan.apply(write);
}
} // namespace intentdsl::block
