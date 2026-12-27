#include "BoundExtent.h"
#include "OwnerAssembly.h"
#include <algorithm>
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
IntegerAttr literal(Value v) {
  auto *op = v.getDefiningOp();
  return op && op->getName().getStringRef() == "kir.constant"
             ? op->getAttrOfType<IntegerAttr>("value")
             : IntegerAttr{};
}
IntegerAttr foldMap(Operation &op, llvm::function_ref<IntegerAttr(Value)> lookup) {
  Type out = op.getResult(0).getType();
  if (!out.isIntOrIndex())
    return {};
  auto name = op.getAttrOfType<StringAttr>("opcode").getValue();
  SmallVector<APInt> args;
  for (Value v : op.getOperands()) {
    auto attr = lookup(v);
    if (!attr)
      return {};
    args.push_back(attr.getValue());
  }
  APInt x = args.front();
  bool u =
      op.getOperand(0).getType().isUnsignedInteger() || x.getBitWidth() == 1;
  if (name == "cast") {
    if (out.isInteger(1))
      return IntegerAttr::get(out, !x.isZero());
    unsigned bits = out.isIndex() ? IndexType::kInternalStorageBitWidth
                                  : out.getIntOrFloatBitWidth();
    return IntegerAttr::get(out, u ? x.zextOrTrunc(bits) : x.sextOrTrunc(bits));
  }
  if (name == "select")
    return IntegerAttr::get(out, args[x.isZero() ? 2 : 1]);
  if (args.size() != 2)
    return {};
  auto y = args[1];
  bool lt = u ? x.ult(y) : x.slt(y);
  if (name == "eq")
    return IntegerAttr::get(out, x == y);
  if (name == "ne")
    return IntegerAttr::get(out, x != y);
  if (name == "lt")
    return IntegerAttr::get(out, lt);
  if (name == "le")
    return IntegerAttr::get(out, lt || x == y);
  if (name == "gt")
    return IntegerAttr::get(out, !lt && x != y);
  if (name == "ge")
    return IntegerAttr::get(out, !lt);
  if (name == "add")
    x += y;
  else if (name == "sub")
    x -= y;
  else if (name == "mul")
    x *= y;
  else if (name == "bit_and" || name == "logical_and")
    x &= y;
  else if (name == "bit_or" || name == "logical_or")
    x |= y;
  else if (name == "bit_xor")
    x ^= y;
  else if (name == "shl" || name == "shr") {
    // A negative or out-of-range shift cannot prove a call precondition.
    if (y.uge(x.getBitWidth()))
      return {};
    unsigned distance = y.getZExtValue();
    x = name == "shl" ? x.shl(distance)
                      : u ? x.lshr(distance) : x.ashr(distance);
  }
  else if (name == "minimum")
    x = lt ? x : y;
  else if (name == "maximum")
    x = lt ? y : x;
  else if (name == "floordiv" || name == "ceildiv" ||
           name == "rem" || name == "floor_mod") {
    if (y.isZero() || (!u && x.isMinSignedValue() && y.isAllOnes()))
      return {};
    auto rem = u ? x.urem(y) : x.srem(y);
    bool negative = !u && x.isNegative() != y.isNegative();
    x = (name == "rem" || name == "floor_mod") ? rem : u ? x.udiv(y) : x.sdiv(y);
    if (!rem.isZero() && name == "floor_mod" && negative)
      x += y;
    if (!rem.isZero() && name == "floordiv" && negative)
      --x;
    if (!rem.isZero() && name == "ceildiv" && !negative)
      ++x;
  } else
    return {};
  return IntegerAttr::get(out, x);
}
// Consult bound scalars only while evaluating the backward slice of a call
// precondition. Other consumers keep their original runtime ABI operands.
IntegerAttr boundCondition(Value value, const CallFacts *facts,
                           DenseMap<Value, IntegerAttr> &cache) {
  if (auto it = cache.find(value); it != cache.end())
    return it->second;
  IntegerAttr attr = literal(value);
  if (!attr && value.getType().isIntOrIndex()) {
    if (auto arg = dyn_cast<BlockArgument>(value);
        arg && facts && isa<func::FuncOp>(arg.getOwner()->getParentOp()) &&
        arg.getArgNumber() < facts->arguments.size()) {
      if (auto *record = facts->arguments[arg.getArgNumber()].getAsObject())
        if (auto n = record->getInteger("scalar"))
          attr = IntegerAttr::get(value.getType(), *n);
    } else if (auto *op = value.getDefiningOp();
               op && op->getName().getStringRef() == "kir.map") {
      attr = foldMap(*op, [&](Value v) { return boundCondition(v, facts, cache); });
    }
  }
  cache.try_emplace(value, attr);
  return attr;
}
// Dynamic extents are not a proof of broadcast compatibility. Reuse the
// scalar evaluator to find contradictions at known, reachable coordinates.
// These facts are diagnostics only: never specialize an instruction or
// assume that agreement at the endpoints proves agreement in the interior.
struct SliceWitness {
  DenseMap<Value, IntegerAttr> known;
  std::optional<int64_t> number(Value v) {
    auto n = boundCondition(v, nullptr, known);
    if (!n || !n.getType().isIndex()) return {};
    return n.getInt();
  }

  std::optional<int64_t> extent(Value domain) {
    auto slice = domain.getDefiningOp<SliceDomain>();
    if (!slice) return {};
    auto size = number(slice.getExtent());
    if (!size || *size < 0) return {};
    int64_t lo = 0, hi = *size, step = 1;
    for (auto [kind, bound] : llvm::zip(slice.getBounds(), slice.getLimits())) {
      auto index = number(bound);
      if (!index) return {};
      if (kind == 's') {
        if (*index <= 0) return {};
        step = *index;
      } else {
        int64_t n = *index < 0 ? *size + *index : *index;
        (kind == 'l' ? lo : hi) = std::clamp<int64_t>(n, 0, *size);
      }
    }
    return hi <= lo ? 0 : 1 + (hi - lo - 1) / step;
  }

  LogicalResult verify(Block &body) {
    DenseMap<Value, SmallVector<int64_t>> shapes;
    for (auto &op : body) {
      if (isa<view_load, buffer_load, slice>(op)) {
        auto type = dyn_cast<RankedTensorType>(op.getResult(0).getType());
        if (!type || type.hasStaticShape()) continue;
        auto dims = llvm::to_vector(type.getShape());
        unsigned i = 1, axis = 0;
        for (char kind : op.getAttrOfType<StringAttr>("layout").getValue()) {
          if (kind == 'd')
            if (auto n = extent(op.getOperand(i))) dims[axis] = *n;
          if (kind == 'i' || kind == 'd') ++i;
          if (kind != 'i') ++axis;
        }
        shapes.try_emplace(op.getResult(0), std::move(dims));
        continue;
      }
      auto map = dyn_cast<Map>(op);
      if (!map || llvm::none_of(map.getInputs(), [&](Value x) { return shapes.count(x); }))
        continue;
      auto out = cast<RankedTensorType>(map.getValue().getType());
      SmallVector<int64_t> dims(out.getRank(), 1);
      for (Value v : map.getInputs()) {
        auto t = dyn_cast<RankedTensorType>(v.getType());
        if (!t) continue;
        auto found = shapes.find(v);
        ArrayRef<int64_t> shape = found == shapes.end() ? t.getShape() : found->second;
        unsigned k = dims.size() - shape.size();
        for (int64_t n : shape) {
          int64_t &d = dims[k++];
          if (n == 1) continue;
          if (d == 1 || ShapedType::isDynamic(d)) d = n;
          else if (!ShapedType::isDynamic(n) && d != n)
            return map.emitOpError("incompatible slice broadcast on axis ")
                   << k - 1 << ": extents " << d << " and " << n;
        }
      }
      shapes.try_emplace(map.getValue(), std::move(dims));
    }
    return success();
  }
};

// Only enter unconditional, nonempty top-level loops. A signed range is
// expressed as ordinals over domain_size plus a coordinate operation.
LogicalResult checkLoopSlices(scf::ForOp loop) {
  if (loop->hasAttr("unsignedCmp") || loop.getBody()->getOps<SliceDomain>().empty())
    return success();
  SliceWitness bounds;
  auto lo = bounds.number(loop.getLowerBound()), hi = bounds.number(loop.getUpperBound());
  auto step = bounds.number(loop.getStep());
  if (!lo || step != 1) return success();
  auto size = loop.getUpperBound().getDefiningOp<DomainSize>();
  if (size) {
    auto range = size.getDomain().getDefiningOp<Range>();
    if (!range || *lo != 0) return success();
    lo = bounds.number(range.getLo());
    hi = bounds.number(range.getHi());
    step = bounds.number(range.getStep());
  }
  if (!lo || !hi || (step != 1 && step != -1) ||
      (*step > 0 ? *lo >= *hi : *lo <= *hi))
    return success();
  for (int64_t index : {*lo, *hi - *step}) {
    SliceWitness w;
    if (size) {
      for (auto pos : loop.getBody()->getOps<Coordinate>())
        if (pos.getDomain() == size.getDomain() && pos.getOrdinal() == loop.getInductionVar())
          w.known[pos->getResult(0)] = IntegerAttr::get(loop.getInductionVar().getType(), index);
    } else {
      auto iv = loop.getInductionVar();
      w.known[iv] = IntegerAttr::get(iv.getType(), index);
    }
    if (failed(w.verify(*loop.getBody()))) return failure();
    if (*lo == *hi - *step) break;
  }
  return success();
}

LogicalResult specialize(Block &block, const CallFacts *facts, bool unconditional) {
  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      auto pred = literal(branch.getCondition());
      if (!pred && facts && branch.walk([](Operation *inner) {
            return inner->getName().getStringRef() == "kir.require"
                       ? WalkResult::interrupt() : WalkResult::advance();
          }).wasInterrupted()) {
        DenseMap<Value, IntegerAttr> cache;
        pred = boundCondition(branch.getCondition(), facts, cache);
      }
      if (pred) {
        auto &chosen = pred.getValue().isZero() ? branch.getElseRegion()
                                                : branch.getThenRegion();
        if (!chosen.empty()) {
          auto &body = chosen.front();
          if (failed(specialize(body, facts, unconditional)))
            return failure();
          auto *yield = body.getTerminator();
          branch.replaceAllUsesWith(yield->getOperands());
          yield->erase();
          block.getOperations().splice(op.getIterator(), body.getOperations());
        }
        op.erase();
        continue;
      }
    }
    for (Region &region : op.getRegions())
      for (Block &body : region)
        if (failed(specialize(body, facts, false)))
          return failure();
    auto name = op.getName().getStringRef();
    IntegerAttr val;
    if (name == "kir.dim") {
      auto n =
          boundExtent(op.getOperand(0),
                      op.getAttrOfType<IntegerAttr>("axis").getInt(), facts);
      if (n) {
        val = IntegerAttr::get(op.getResult(0).getType(), *n);
        // Retain the view which defines the dispatch extent even when two
        // arguments happen to have the same bound at this call.
        if (auto arg = dyn_cast<BlockArgument>(op.getOperand(0));
            arg && isa<func::FuncOp>(arg.getOwner()->getParentOp()))
          for (auto &use : op.getResult(0).getUses())
            if (use.getOperandNumber() == 1 &&
                use.getOwner()->getName().getStringRef() == "kir.domain")
              use.getOwner()->setAttr(
                  "kir.bound_axis",
                  Builder(op.getContext())
                      .getDenseI64ArrayAttr(
                          {int64_t(arg.getArgNumber()),
                           op.getAttrOfType<IntegerAttr>("axis").getInt()}));
      }
    } else if (name == "kir.map") {
      if (op.getAttrOfType<StringAttr>("opcode") == "select") {
        if (auto cond = literal(op.getOperand(0))) {
          auto x = op.getOperand(cond.getValue().isZero() ? 2 : 1);
          if (x.getType() == op.getResult(0).getType()) {
            op.getResult(0).replaceAllUsesWith(x);
            op.erase();
            continue;
          }
        }
      }
      val = foldMap(op, literal);
    } else if (name == "kir.require") {
      DenseMap<Value, IntegerAttr> cache;
      if (auto pred = boundCondition(op.getOperand(0), facts, cache)) {
        if (!pred.getValue().isZero())
          op.erase();
        else if (unconditional)
          return op.emitError("call precondition failed");
      }
    }
    if (val) {
      OpBuilder b(&op);
      OperationState state(op.getLoc(), "kir.constant");
      state.addAttribute("value", val);
      state.addTypes(val.getType());
      auto constant = b.create(state)->getResult(0);
      op.getResult(0).replaceAllUsesWith(constant);
    }
  }
  for (Operation *op = &block.back(), *prev; op; op = prev) {
    prev = op->getPrevNode();
    if (isOpTriviallyDead(op))
      op->erase();
  }
  return success();
}
} // namespace
LogicalResult specializeShapes(func::FuncOp fn, const CallFacts *facts) {
  SliceWitness top;
  if (failed(specialize(fn.front(), facts, true)) || failed(top.verify(fn.front())))
    return failure();
  for (auto loop : fn.front().getOps<scf::ForOp>())
    if (failed(checkLoopSlices(loop))) return failure();
  return success();
}
} // namespace intentdsl::kir
