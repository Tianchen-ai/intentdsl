// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/structured/shared/ir/SegmentReduction.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringSwitch.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
bool named(Operation *op, StringRef kind) {
  return op && op->getName().getStringRef() == kind;
}

bool isMap(Operation *op, StringRef code) {
  return named(op, "kir.map") && op->getAttrOfType<StringAttr>("opcode") == code;
}

std::optional<int64_t> literal(Value v) {
  auto *op = v.getDefiningOp();
  if (!named(op, "kir.constant"))
    return {};
  auto n = op->getAttrOfType<IntegerAttr>("value");
  if (!n || n.getValue().getBitWidth() > 64)
    return {};
  return n.getInt();
}

Value extent(Value range) {
  auto *op = range.getDefiningOp();
  if (!named(op, "kir.domain") || literal(op->getOperand(0)) != 0 ||
      literal(op->getOperand(2)) != 1)
    return {};
  return op->getOperand(1);
}

Value indices(Value v) {
  auto *op = v.getDefiningOp();
  return named(op, "kir.indices") ? extent(op->getOperand(0)) : Value{};
}

Value projection(Value v, StringRef layout) {
  auto *op = v.getDefiningOp();
  if (!named(op, "kir.slice") || op->getAttrOfType<StringAttr>("layout") != layout ||
      op->getNumOperands() != 1)
    return {};
  return op->getOperand(0);
}

// The owner basis is the product of the outer loops and a local row.
// An output may permute that basis and collapse one pair into
// owner * rows + lane. No output can depend on a gathered coordinate.
struct IndexedDomain {
  func::FuncOp fn;
  const CallFacts &facts;
  SegmentReduction out;
  SegmentReduction::Indexed &grid;
  unsigned payloadLimit;
  bool shifted, interval, selected = false, masked = false;
  Value selectedIndex;
  int64_t selectedExtent = 0;
  Value grouped, tableIndex;
  int64_t tableExtent = 0, groupSpan = 0;
  DenseSet<Value> destinations;
  IndexedDomain(func::FuncOp fn, const CallFacts &facts, unsigned limit, bool offsets,
                bool intervals)
      : fn(fn), facts(facts), grid(out.indexed.emplace(SegmentReduction::Indexed{})),
        payloadLimit(limit), shifted(offsets), interval(intervals) {
    out.function = fn;
  }

  std::optional<int64_t> dim(Value base, unsigned i) const {
    auto *shape = facts.shapeOf(base);
    return shape && i < shape->size() ? (*shape)[i].getAsInteger() : std::nullopt;
  }

  bool layouts() {
    llvm::SmallSet<int64_t, 4> reads, writes;
    for (auto v : fn->getRegion(0).front().getArguments()) {
      auto type = dyn_cast<MemRefType>(v.getType());
      if (!type)
        continue;
      bool write = destinations.contains(v);
      auto *info = facts.arguments[v.getArgNumber()].getAsObject();
      auto group = info ? info->getInteger("alias_group") : std::nullopt;
      auto *strides = info ? info->getArray("strides") : nullptr;
      if (!group || *group < 0 || !strides || strides->size() != size_t(type.getRank()) ||
          fn.getArgAttr(v.getArgNumber(), "kir.indexing") ||
          (write && (reads.count(*group) || !writes.insert(*group).second)) ||
          (!write && writes.count(*group)))
        return false;
      if (write && !llvm::all_of(v.getUsers(), [&](Operation *op) {
            return llvm::is_contained(out.stores, op) && op->getOperand(0) == v;
          }))
        return false;
      if (!write)
        reads.insert(*group);
      int64_t span = 1;
      for (int64_t i = type.getRank(); i-- > 0;) {
        auto size = dim(v, i), stride = (*strides)[i].getAsInteger();
        if (!size || *size <= 0 || *size > INT32_MAX || !stride || *stride < 0 ||
            (write && *size > 1 &&
             (*stride < span || __builtin_mul_overflow(*stride, *size, &span))))
          return false;
      }
    }
    return true;
  }

  bool argument(Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == &fn.front() && !destinations.contains(v);
  }

  bool scan(Block *body) {
    Operation *nested = nullptr;
    for (auto &op : body->without_terminator()) {
      if (named(&op, "kir.forall")) {
        if (nested || op.getNumOperands() != 1)
          return false;
        nested = &op;
      } else if (named(&op, "kir.region_fold")) {
        if (out.fold)
          return false;
        out.fold = &op;
      } else if (named(&op, "kir.scatter_unique")) {
        if (!out.fold || !destinations.insert(op.getOperand(0)).second)
          return false;
        out.stores.push_back(&op);
      } else if (named(&op, "kir.map")) {
        auto code = op.getAttrOfType<StringAttr>("opcode");
        if ((selected || masked) && (code == "ge" || code == "bit_and") && !op.hasAttr("saturate") &&
            getElementTypeOrSelf(op.getResult(0)).isInteger(1))
          continue;
        if (!code || op.hasAttr("saturate") ||
            (!(shifted && code == "ceildiv") && !llvm::StringSwitch<bool>(code.getValue())
                 .Cases("cast", "add", "sub", "mul", "select", true)
                 .Cases("lt", "le", "maximum", "minimum", "negate", true)
                 .Cases("log", "log2", "fdiv", "floordiv", "rem", true).Default(false)))
          return false;
      } else if (!named(&op, "kir.domain") && !named(&op, "kir.indices") &&
                 !named(&op, "kir.view_load") && !named(&op, "kir.gather") &&
                 !named(&op, "kir.slice") && !named(&op, "kir.pack") &&
                 !named(&op, "kir.project") && !named(&op, "kir.constant") &&
                 !named(&op, "kir.full"))
        return false;
    }
    if (!nested)
      return out.fold && !out.stores.empty() && layouts();
    auto bound = extent(nested->getOperand(0));
    auto size = bound ? literal(bound) : std::nullopt;
    if (out.fold || !size || *size <= 0 || *size > INT32_MAX)
      return false;
    auto &inner = nested->getRegion(0).front();
    grid.owners.push_back(inner.getArgument(0));
    out.outer.push_back(*size);
    return scan(&inner);
  }

  // Only read-only scalar metadata can set a loop bound. Page offsets
  // may shift the member lane on targets with signed address arithmetic.
  // Every divisor must be a positive constant.
  bool coordinate(Value v, bool member) {
    if (llvm::is_contained(grid.owners, v) || (member && v == grid.memberLane))
      return true;
    if (interval && !member && argument(v) && v.getType().isInteger(32))
      return true;
    auto *op = v.getDefiningOp();
    if (named(op, "kir.constant"))
      return true;
    if (named(op, "kir.view_load"))
      return argument(op->getOperand(0)) && op->getAttrOfType<StringAttr>("layout") == "i" &&
             op->getNumOperands() == 2 && coordinate(op->getOperand(1), false);
    if (named(op, "kir.gather") && member) {
      auto base = op->getOperand(0);
      if (masked) {
        // The table load itself is unconditional for each logical member.
        // Only the final subscript varies along the member domain.
        auto *pack = op->getOperand(1).getDefiningOp();
        if (!argument(base) || !getElementTypeOrSelf(base).isInteger(32) ||
            !named(pack, "kir.pack") || !pack->getNumOperands() ||
            pack->getNumOperands() != unsigned(cast<MemRefType>(base.getType()).getRank()) ||
            literal(op->getOperand(2)) != -1)
          return false;
        for (auto [axis, index] : llvm::enumerate(pack->getOperands().drop_back())) {
          auto owner = llvm::find(grid.owners, index);
          if (owner == grid.owners.end() ||
              dim(base, axis) != out.outer[owner - grid.owners.begin()])
            return false;
        }
        if (!coordinate(pack->getOperands().back(), true))
          return false;
        tableExtent = std::max(tableExtent, *dim(base, pack->getNumOperands() - 1));
        return true;
      }
      if (!argument(base) || cast<MemRefType>(base.getType()).getRank() != 1 ||
          !op->getOperand(2).getDefiningOp() || literal(op->getOperand(2)) != -1 ||
          !coordinate(op->getOperand(1), true))
        return false;
      tableExtent = std::max(tableExtent, *dim(base, 0));
      tableIndex = op->getOperand(1);
      return true;
    }
    if (!named(op, "kir.map"))
      return false;
    if (masked && !getElementTypeOrSelf(v).isIndex() &&
        !getElementTypeOrSelf(v).isInteger(1))
      return false;
    if (isMap(op, "ceildiv")) {
      auto n = literal(op->getOperand(1));
      return shifted && n && *n > 0 && *n <= INT32_MAX &&
             coordinate(op->getOperand(0), false);
    }
    if (isMap(op, "floordiv") || isMap(op, "rem")) {
      auto n = literal(op->getOperand(1));
      Value lane = op->getOperand(0);
      auto *sum = lane.getDefiningOp();
      if (shifted && isMap(sum, "add") && coordinate(sum->getOperand(0), false))
        lane = sum->getOperand(1);
      if (!member || lane != grid.memberLane || !n || *n <= 0 || *n > INT32_MAX)
        return false;
      groupSpan = std::max(groupSpan, *n);
      return true;
    }
    return llvm::all_of(op->getOperands(), [&](Value x) { return coordinate(x, member); });
  }

  // Recognize table[offset[i] + ...] with a count derived from
  // offset[i+1] - offset[i]. Only owner axes that actually index the
  // offsets partition the work. Other axes reuse the same slice.
  int64_t estimatePartitions() const {
    if (!tableIndex)
      return 1;
    auto *index = tableIndex.getDefiningOp();
    if (!isMap(index, "add"))
      return 1;
    auto offset = [](Value v) -> Operation * {
      auto *op = v.getDefiningOp();
      if (isMap(op, "cast"))
        op = op->getOperand(0).getDefiningOp();
      return named(op, "kir.view_load") ? op : nullptr;
    };
    auto subscript = [](Operation *load) {
      Value i = load->getOperand(1);
      // Account for Python's negative-index normalization.
      auto *op = i.getDefiningOp();
      if (isMap(op, "select") && isMap(op->getOperand(0).getDefiningOp(), "lt"))
        return op->getOperand(2);
      return i;
    };
    DenseSet<Value> seen;
    SmallVector<Value> pending{grid.count};
    while (!pending.empty()) {
      auto v = pending.pop_back_val();
      auto *op = v.getDefiningOp();
      if (!op || !seen.insert(v).second || !named(op, "kir.map"))
        continue;
      llvm::append_range(pending, op->getOperands());
      if (!isMap(op, "sub") || !llvm::is_contained(index->getOperands(), op->getOperand(1)))
        continue;
      auto *start = offset(op->getOperand(1)), *end = offset(op->getOperand(0));
      if (!start || !end || start->getOperand(0) != end->getOperand(0))
        continue;
      auto *next = subscript(end).getDefiningOp();
      auto i = subscript(start);
      if (!isMap(next, "add") || next->getOperand(0) != i || literal(next->getOperand(1)) != 1)
        continue;
      DenseSet<Value> axes;
      SmallVector<Value> work{i};
      while (!work.empty()) {
        auto x = work.pop_back_val();
        if (axes.insert(x).second)
          if (auto *expr = x.getDefiningOp())
            llvm::append_range(work, expr->getOperands());
      }
      int64_t partitions = 1;
      for (auto [axis, owner] : llvm::enumerate(grid.owners))
        if (axes.contains(owner) &&
            (__builtin_mul_overflow(partitions, out.outer[axis], &partitions) ||
             partitions >= INT32_MAX))
          return 1;
      if (dim(start->getOperand(0), 0) == partitions + 1)
        return partitions;
    }
    return 1;
  }

  // count = min(width, extent - owner * width). The grid must cover
  // exactly ceil(extent/width) owners. This establishes a nonempty final
  // slice, and avoids deriving a loop bound from a physical capacity.
  bool partition() {
    auto *cap = grid.count.getDefiningOp();
    std::optional<int64_t> width, n;
    Value base, origin;
    if (isMap(cap, "minimum")) {
      width = literal(cap->getOperand(0));
      auto *tail = cap->getOperand(1).getDefiningOp();
      if (!isMap(tail, "sub"))
        return false;
      n = literal(tail->getOperand(0));
      base = origin = tail->getOperand(1);
    } else if (isMap(cap, "sub")) {
      // A live interval can be a suffix of a disjoint partition. Clamping
      // the origin between base and end proves 0 <= count <= width. The
      // origin itself need not be aligned, nor the interval nonempty.
      auto *end = cap->getOperand(0).getDefiningOp();
      auto *begin = cap->getOperand(1).getDefiningOp();
      if (!isMap(end, "minimum") || !isMap(begin, "minimum") ||
          begin->getOperand(0) != end->getResult(0))
        return false;
      auto *stop = end->getOperand(0).getDefiningOp();
      auto *start = begin->getOperand(1).getDefiningOp();
      if (!isMap(stop, "add") || !isMap(start, "maximum") ||
          start->getOperand(0) != stop->getOperand(0) ||
          !coordinate(start->getOperand(1), false))
        return false;
      width = literal(stop->getOperand(1));
      n = literal(end->getOperand(1));
      base = stop->getOperand(0);
      origin = begin->getResult(0);
      grid.clipped = true;
    } else {
      return false;
    }
    if (!width || *width <= 0 || *width > INT32_MAX)
      return false;
    auto *offset = base.getDefiningOp();
    if (!n || *n <= 0 || *n > INT32_MAX || !isMap(offset, "mul") ||
        literal(offset->getOperand(1)) != width)
      return false;
    auto owner = llvm::find(grid.owners, offset->getOperand(0));
    if (owner == grid.owners.end() ||
        out.outer[owner - grid.owners.begin()] != (*n + *width - 1) / *width)
      return false;
    grid.intervalWidth = *width;
    grid.intervalExtent = *n;
    grid.intervalBase = origin;
    return true;
  }

  // A table owner selects a sequence of rows. Keep its metadata lane
  // distinct from the selected row: duplicates count, and a hole has
  // no contribution. Check the complete signed domain before agreeing
  // to use this one predicate for every member panel.
  bool selection(Value predicate) {
    auto *both = predicate.getDefiningOp();
    if (!isMap(both, "bit_and") || !getElementTypeOrSelf(predicate).isInteger(1))
      return false;
    auto *lo = both->getOperand(0).getDefiningOp();
    auto *hi = both->getOperand(1).getDefiningOp();
    if (!isMap(lo, "ge") || !isMap(hi, "lt") || literal(lo->getOperand(1)) != 0 ||
        lo->getOperand(0) != hi->getOperand(0))
      return false;
    selectedIndex = lo->getOperand(0);
    auto *castOp = selectedIndex.getDefiningOp();
    auto limit = literal(hi->getOperand(1));
    if (!isMap(castOp, "cast") || !getElementTypeOrSelf(selectedIndex).isIndex() ||
        !limit || *limit < 1 || *limit > INT32_MAX)
      return false;
    auto *read = castOp->getOperand(0).getDefiningOp();
    if (!named(read, "kir.gather") || !argument(read->getOperand(0)) ||
        !getElementTypeOrSelf(read->getResult(0)).isInteger(32) ||
        literal(read->getOperand(2)) != -1)
      return false;
    Value table = read->getOperand(0);
    auto *coords = read->getOperand(1).getDefiningOp();
    if (!named(coords, "kir.pack") || coords->getNumOperands() != 2 ||
        cast<MemRefType>(table.getType()).getRank() != 2)
      return false;
    auto owner = llvm::find(grid.owners, coords->getOperand(0));
    if (owner == grid.owners.end() ||
        dim(table, 0) != out.outer[owner - grid.owners.begin()])
      return false;
    grid.memberLane = coords->getOperand(1);
    grid.count = indices(grid.memberLane);
    auto span = dim(table, 1);
    if (!grid.count || !span || *span <= 0 || *span > INT32_MAX ||
        literal(grid.count) != span)
      return false;
    out.members = *span;
    selectedExtent = *limit;
    grid.memberPredicate = predicate;
    return true;
  }

  // Recover the logical lane independently of the physical index. A
  // repeated lookup still contributes once per occurrence. No metadata
  // lookup can extend the loop or be evaluated beyond its final lane.
  bool maskedDomain(Value predicate, unsigned slot) {
    if (!getElementTypeOrSelf(predicate).isInteger(1))
      return false;
    DenseSet<Value> seen;
    SmallVector<Value> pending{predicate};
    while (!pending.empty()) {
      auto v = pending.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (auto n = indices(v)) {
        if (grid.memberLane || !coordinate(n, false))
          return false;
        grid.memberLane = v;
        grid.count = n;
      } else if (auto *op = v.getDefiningOp())
        llvm::append_range(pending, op->getOperands());
    }
    if (!grid.memberLane || !coordinate(predicate, true) || !tableExtent)
      return false;
    auto &body = out.fold->getRegion(0).front();
    if (slot >= body.getNumArguments())
      return false;
    // A broadcast of a single member mask is independent of the query.
    // Only an all-true expansion of exactly the score axes is neutral.
    for (auto &op : body.without_terminator()) {
      if (!isMap(&op, "bit_and") || op.hasAttr("saturate") ||
          projection(op.getOperand(1), "na") != body.getArgument(slot))
        continue;
      auto *full = op.getOperand(0).getDefiningOp();
      if (!named(full, "kir.full") || full->getNumOperands() != 3 ||
          literal(full->getOperand(0)) != -1 || grid.broadcastMask)
        return false;
      Value scores;
      for (auto [i, axis] : llvm::enumerate(full->getOperands().drop_front())) {
        auto *dim = axis.getDefiningOp();
        if (!named(dim, "kir.dim") || dim->getAttrOfType<IntegerAttr>("axis").getInt() != int64_t(i) ||
            (scores && scores != dim->getOperand(0)))
          return false;
        scores = dim->getOperand(0);
      }
      if (!llvm::any_of(op.getUsers(), [&](Operation *user) {
            return isMap(user, "select") && user->getOperand(0) == op.getResult(0) &&
                   user->getOperand(1) == scores;
          }))
        return false;
      grid.broadcastMask = op.getResult(0);
    }
    grid.memberPredicate = predicate;
    grid.memberGroup = groupSpan;
    out.members = std::min<int64_t>(INT32_MAX, tableExtent * std::max<int64_t>(1, groupSpan));
    return bool(grid.broadcastMask);
  }

  bool guardedIndex(Value predicate, Value index, int64_t extent, bool upper) {
    auto *op = predicate.getDefiningOp();
    if (isMap(op, "bit_and"))
      return guardedIndex(op->getOperand(0), index, extent, upper) ||
             guardedIndex(op->getOperand(1), index, extent, upper);
    return isMap(op, upper ? "lt" : "ge") && op->getOperand(0) == index &&
           literal(op->getOperand(1)) == (upper ? extent : 0);
  }

  bool access(Operation *op, bool write, bool member, unsigned &width) {
    auto base = op->getOperand(0);
    auto arg = dyn_cast<BlockArgument>(base);
    auto *pack = op->getOperand(1).getDefiningOp();
    auto type = dyn_cast<RankedTensorType>((write ? op->getOperand(3) : op->getResult(0)).getType());
    if (!arg || arg.getOwner() != &fn.front() || destinations.contains(base) != write ||
        !type || (type.getRank() != 2 && (!write || type.getRank() != 1)) ||
        !named(pack, "kir.pack") ||
        (!((selected || masked) && member) && literal(op->getOperand(2)) != -1) ||
        pack->getNumOperands() != unsigned(cast<MemRefType>(base.getType()).getRank()))
      return false;
    bool vector = type.getRank() == 2;
    if (vector) {
      auto n = *dim(base, pack->getNumOperands() - 1);
      auto col = projection(pack->getOperands().back(), "na");
      auto stop = col ? indices(col) : Value{};
      if (!stop || literal(stop) != n || n > payloadLimit)
        return false;
      width = n;
    }
    if ((selected || masked) && member) {
      auto *fill = op->getOperand(3).getDefiningOp();
      if (isMap(fill, "cast"))
        fill = fill->getOperand(0).getDefiningOp();
      auto zero = named(fill, "kir.constant") ? fill->getAttrOfType<FloatAttr>("value") : FloatAttr{};
      if (!vector || projection(op->getOperand(2), "an") != grid.memberPredicate ||
          !zero || !zero.getValue().isZero() || zero.getValue().isNegative())
        return false;
      if (selected)
        return pack->getNumOperands() == 2 &&
               projection(pack->getOperand(0), "an") == selectedIndex &&
               dim(base, 0) == selectedExtent;
    }
    DenseSet<Value> seen;
    bool hasRows = false;
    for (auto [axis, v] : llvm::enumerate(pack->getOperands().drop_back(vector))) {
      Value lane = vector ? projection(v, "an") : (isa<ShapedType>(v.getType()) ? v : Value{});
      if (interval && member) {
        if (lane) {
          auto *sum = lane.getDefiningOp();
          if (hasRows || !isMap(sum, "add") || sum->getOperand(0) != grid.intervalBase ||
              sum->getOperand(1) != grid.memberLane || dim(base, axis) != grid.intervalExtent)
            return false;
          hasRows = true;
        } else {
          auto owner = llvm::find(grid.owners, v);
          if (owner == grid.owners.end() ||
              dim(base, axis) != out.outer[owner - grid.owners.begin()])
            return false;
        }
        continue;
      }
      if (member) {
        if (masked) {
          if (lane) {
            if (hasRows || !guardedIndex(grid.memberPredicate, lane, *dim(base, axis), false) ||
                !guardedIndex(grid.memberPredicate, lane, *dim(base, axis), true))
              return false;
          } else {
            auto owner = llvm::find(grid.owners, v);
            if (owner == grid.owners.end() ||
                dim(base, axis) != out.outer[owner - grid.owners.begin()])
              return false;
          }
        }
        if (!coordinate(lane ? lane : v, bool(lane)))
          return false;
        hasRows |= bool(lane);
        continue;
      }
      int64_t factor = 1;
      Value owner = v;
      if (interval && grid.groupedRows && !write && !lane &&
          literal(v) == 0 && dim(base, axis) == 1)
        continue;
      if ((interval || selected) && lane && indices(lane)) {
        auto stop = indices(lane);
        if (hasRows || grid.groupedRows || !stop ||
            literal(stop) != out.rows || dim(base, axis) != out.rows ||
            (grid.rowLane && lane != grid.rowLane))
          return false;
        grid.rowLane = lane;
        if (write && op == out.stores.front())
          grid.rowAxis = axis;
        hasRows = true;
        continue;
      }
      if (lane) {
        auto *add = lane.getDefiningOp();
        if (hasRows || (grid.rowLane && !grid.groupedRows) ||
            (grouped && grouped != lane) || !isMap(add, "add"))
          return false;
        auto *mul = add->getOperand(0).getDefiningOp();
        auto ordinal = add->getOperand(1);
        auto stop = indices(ordinal);
        if (!isMap(mul, "mul") || literal(mul->getOperand(1)) != out.rows ||
            !stop || literal(stop) != out.rows)
          return false;
        grouped = lane;
        grid.groupedRows = true;
        grid.rowLane = ordinal;
        if (write && op == out.stores.front())
          grid.rowAxis = axis;
        hasRows = true;
        factor = out.rows;
        owner = mul->getOperand(0);
      }
      auto it = llvm::find(grid.owners, owner);
      if (it == grid.owners.end() || !seen.insert(owner).second ||
          dim(base, axis) != factor * out.outer[it - grid.owners.begin()])
        return false;
    }
    return hasRows && (!write || seen.size() == grid.owners.size());
  }

  bool analyze() {
    if (!scan(&fn.front()) || out.fold->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
      return false;
    auto *init = out.fold->getOperands().back().getDefiningOp();
    if (!named(init, "kir.pack"))
      return false;
    auto names = init->getAttrOfType<ArrayAttr>("names");
    if (!names || names.size() != init->getNumOperands() || names.empty())
      return false;
    out.keys.assign(names.begin(), names.end());
    for (auto v : init->getOperands()) {
      auto *full = v.getDefiningOp();
      if (!named(full, "kir.full") || full->getNumOperands() < 2 ||
          full->getNumOperands() > 3 || !named(full->getOperand(0).getDefiningOp(), "kir.constant"))
        return false;
      auto rows = literal(full->getOperand(1));
      if (!rows || *rows < 1 || *rows > INT32_MAX || (out.rows && *rows != out.rows))
        return false;
      out.rows = *rows;
      if (full->getNumOperands() == 3) {
        auto n = literal(full->getOperand(2));
        if (!n || *n < 1 || *n > payloadLimit || (out.valueWidth && out.valueWidth != *n))
          return false;
        out.valueWidth = *n;
        ++out.vectorFields;
      }
      out.initial.push_back(v);
    }
    int64_t owners = out.rows;
    for (auto n : out.outer)
      if (__builtin_mul_overflow(owners, n, &owners) || owners > INT32_MAX)
        return false;
    unsigned count = out.fold->getAttrOfType<IntegerAttr>("sources").getInt();
    if (masked && (count < 2 || count >= out.fold->getNumOperands() ||
                   !maskedDomain(out.fold->getOperand(count - 1), count - 1)))
      return false;
    if (selected) {
      if (count < 2 || count >= out.fold->getNumOperands() ||
          !selection(out.fold->getOperand(count - 1)))
        return false;
    }
    for (auto v : out.fold->getOperands().take_front(count))
      if (auto n = indices(v)) {
        if (grid.memberLane || !coordinate(n, false))
          return false;
        grid.memberLane = v;
        grid.count = n;
      }
    if (!grid.memberLane || (interval && !partition()))
      return false;
    for (auto *op : out.stores) {
      unsigned width = 0;
      if (!access(op, true, false, width) || (width && width != out.valueWidth))
        return false;
    }
    for (auto [slot, v] : llvm::enumerate(out.fold->getOperands().drop_back())) {
      auto *op = v.getDefiningOp();
      bool member = slot < count;
      if (v == grid.memberLane || v == grid.memberPredicate)
        out.inputs.push_back({SegmentInput::MemberCoordinates, v});
      else if (!member && named(op, "kir.full") && op->getNumOperands() == 2 &&
               literal(op->getOperand(1)) == out.rows) {
        // The repeated row endpoint must be exactly the last member of
        // this same domain. A comparison against any other bound may
        // leave a row empty and cannot justify an unguarded accumulation.
        auto *sub = op->getOperand(0).getDefiningOp();
        if (!isMap(sub, "sub") || sub->getOperand(0) != grid.count ||
            literal(sub->getOperand(1)) != 1)
          return false;
        out.inputs.push_back({SegmentInput::RowCoordinates, v});
      } else if (named(op, "kir.gather")) {
        unsigned width = 0;
        auto element = getElementTypeOrSelf(v);
        if ((!element.isF16() && !((interval || selected || masked) && element.isBF16())) ||
            !access(op, false, member, width))
          return false;
        if (!member)
          out.featureWidth = std::max(out.featureWidth, width);
        out.elementBits = 16;
        out.inputs.push_back({member ? SegmentInput::Members : SegmentInput::Rows, v, width});
      } else if (!member && argument(v) && v.getType().isF32())
        out.inputs.push_back({SegmentInput::Scalar, v});
      else
        return false;
    }
    if (selected || masked)
      return out.featureWidth && out.valueWidth && out.inspectRegions();
    if (interval) {
      if (!out.featureWidth || !out.valueWidth)
        return false;
      out.members = std::min(grid.intervalWidth, grid.intervalExtent);
      return out.inspectRegions() && out.inclusivePrefixTest();
    }
    if (!tableExtent || !groupSpan || !out.featureWidth || !out.valueWidth)
      return false;
    // No run-time bound is inferred from physical capacity. Repeated
    // indices are legal and the scalar domain always controls iteration.
    out.members = std::min<int64_t>(INT32_MAX, tableExtent * groupSpan);
    grid.estimatedPartitions = estimatePartitions();
    return out.inspectRegions() && out.inclusivePrefixTest();
  }
};
} // namespace

std::optional<SegmentReduction> SegmentReduction::analyzeIndexed(
    func::FuncOp fn, const CallFacts &facts, unsigned payloadLimit, bool allowOffsets,
    bool contiguousIntervals, Selection selection) {
  if (!fn || fn->hasAttr("kir.strict_numerics") || fn->hasAttr("kir.iteration") ||
      !fn->hasAttrOfType<StringAttr>("kir.normalization") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      facts.arguments.size() != fn.getNumArguments())
    return {};
  IndexedDomain domain(fn, facts, payloadLimit, allowOffsets, contiguousIntervals);
  domain.selected = selection == Selection::FlatTable;
  domain.masked = selection == Selection::Masked;
  if (!domain.analyze())
    return {};
  return std::move(domain.out);
}
} // namespace intentdsl::shared
