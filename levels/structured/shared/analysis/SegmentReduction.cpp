#include "intentdsl/levels/structured/shared/ir/SegmentReduction.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/SmallSet.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}

std::optional<int64_t> integer(Value v) {
  auto *op = v.getDefiningOp();
  if (!named(op, "kir.constant"))
    return {};
  auto value = op->getAttrOfType<IntegerAttr>("value");
  if (!value || value.getValue().getBitWidth() > 64)
    return {};
  return value.getInt();
}

bool verb(Operation *op, StringRef code) {
  return named(op, "kir.map") && op->getAttrOfType<StringAttr>("opcode") == code;
}

// Python indexing allows negative subscripts. For an induction variable in
// [0,n), its canonical select(i < 0, i+n, i) is just i.
bool isCoordinate(Value value, Value iv) {
  if (value == iv)
    return true;
  auto *select = value.getDefiningOp();
  if (!verb(select, "select") || select->getOperand(2) != iv)
    return false;
  auto *cmp = select->getOperand(0).getDefiningOp();
  return verb(cmp, "lt") && cmp->getOperand(0) == iv && integer(cmp->getOperand(1)) == 0;
}

struct Layout {
  const CallFacts &facts;
  func::FuncOp fn;
  SmallVector<Value> loops;
  SmallVector<int64_t> extents;

  std::optional<int64_t> size(Value v) const {
    auto *op = v.getDefiningOp();
    if (!named(op, "kir.dim"))
      return integer(v);
    auto *shape = facts.shapeOf(op->getOperand(0));
    auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
    if (!shape || axis < 0 || size_t(axis) >= shape->size())
      return {};
    return (*shape)[axis].getAsInteger();
  }

  std::optional<int64_t> domain(Value d) const {
    auto *range = d.getDefiningOp();
    if (!named(range, "kir.domain") || integer(range->getOperand(0)) != 0 ||
        integer(range->getOperand(2)) != 1)
      return {};
    return size(range->getOperand(1));
  }

  std::optional<SmallVector<int64_t>> view(Operation *op, unsigned first,
                                           bool allowScalar = false,
                                           SmallVectorImpl<int64_t> *groups = nullptr) const {
    auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
    if (!arg || arg.getOwner()->getParentOp() != fn ||
        arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    auto *shape = info ? info->getArray("shape") : nullptr;
    auto *strides = info ? info->getArray("strides") : nullptr;
    auto layout = op->getAttrOfType<StringAttr>("layout");
    if (!layout || !shape || !strides || shape->size() != strides->size() ||
        layout.size() != shape->size() || shape->size() < loops.size() ||
        (!allowScalar && shape->size() == loops.size()) ||
        op->getNumOperands() != first + loops.size())
      return {};
    SmallVector<int64_t> dims;
    for (unsigned i = 0; i < shape->size(); ++i) {
      auto n = (*shape)[i].getAsInteger(), stride = (*strides)[i].getAsInteger();
      if (!n || *n < 1 || *n > INT32_MAX || !stride || *stride < 0)
        return {};
      if (i < loops.size()) {
        if (layout.getValue()[i] != 'i')
          return {};
        Value index = op->getOperand(first + i);
        int64_t group = 1;
        if (groups && *n == 1 && integer(index) == 0) {
          // A read-only singleton view broadcasts across this complete
          // owner axis. Keep the existing grouped address representation,
          // including its rank and physical strides. Stores never pass
          // groups and still require distinct owner coordinates.
          group = extents[i];
        } else if (!isCoordinate(index, loops[i])) {
          if (!groups || extents[i] % *n) return {};
          group = extents[i] / *n;
          Value q = index;
          if (verb(index.getDefiningOp(), "select"))
            q = index.getDefiningOp()->getOperand(2);
          auto *div = q.getDefiningOp();
          if (group < 1 || !verb(div, "floordiv") ||
              div->getOperand(0) != loops[i] || integer(div->getOperand(1)) != group ||
              !isCoordinate(index, q))
            return {};
        } else if (*n != extents[i])
          return {};
        if (groups) groups->push_back(group);
      } else {
        if (layout.getValue()[i] != 'a')
          return {};
        dims.push_back(*n);
      }
    }
    return dims;
  }
};

bool scalarMap(Operation *op) {
  auto code = op->getAttrOfType<StringAttr>("opcode");
  if (code && (code == "bit_and" || code == "bit_or"))
    return !op->hasAttr("saturate") && getElementTypeOrSelf(op->getResult(0)).isInteger(1);
  return code && !op->hasAttr("saturate") &&
      llvm::StringSwitch<bool>(code.getValue())
          .Cases("add", "mul", "sub", "fdiv", "cast", true)
          .Cases("negate", "exp", "exp2", "log", "log2", true)
          .Cases("select", "maximum", "maximum_num", "minimum", true)
          .Cases("logical_or", "logical_and", "lt", "le", "gt", "ge", true)
          .Cases("eq", "ne", true).Default(false);
}

// Recognize the operator, including its identity, without relying on the
// Python spelling of a reduction. Masked lanes must be filled with that same
// identity. Propagating maximum and maxnum are distinct reductions.
bool supportedReduction(Operation *op, bool scalarRows, Value inclusive = {}) {
  auto type = getElementTypeOrSelf(op->getOperand(0));
  if (op->getAttrOfType<IntegerAttr>("axis").getInt() != (scalarRows ? 0 : 1))
    return false;
  auto &block = op->getRegion(0).front();
  if (block.getNumArguments() != 2 || block.getOperations().size() != 2)
    return false;
  auto &combine = block.front();
  if (combine.getNumOperands() != 2 || combine.getOperand(0) != block.getArgument(0) ||
      combine.getOperand(1) != block.getArgument(1) ||
      block.back().getOperand(0) != combine.getResult(0))
    return false;
  auto *seed = op->getOperand(1).getDefiningOp();
  if (inclusive && op->getOperand(0) == inclusive && type.isInteger(1))
    return verb(&combine, "logical_or") && integer(op->getOperand(1)) == 0;
  if (scalarRows && (type.isInteger(32) || type.isInteger(64))) {
    auto init = named(seed, "kir.constant") ? seed->getAttrOfType<IntegerAttr>("value") : IntegerAttr();
    return init && verb(&combine, "minimum") && init.getValue().isMaxSignedValue();
  }
  if (!type.isF32())
    return false;
  bool negative = verb(seed, "negate");
  if (negative)
    seed = seed->getOperand(0).getDefiningOp();
  auto value = named(seed, "kir.constant") ? seed->getAttrOfType<FloatAttr>("value") : FloatAttr();
  if (!value)
    return false;
  auto fp = value.getValue();
  if (verb(&combine, "add"))
    return fp.isZero() && !negative && !fp.isNegative();
  return verb(&combine, "maximum_num") && fp.isInfinity() && fp.isNegative() != negative;
}

// A segment mask may be constructed from the shape of a score. Check
// the source axes of that shape, not just equal integer extents: a key
// dimension and a member interval can coincide on one call.
bool completeMask(Operation &full, SegmentReduction &out) {
  if (full.getNumOperands() != 3 || !full.getOperand(0).getType().isInteger(1))
    return false;
  auto *init = full.getOperand(0).getDefiningOp();
  if (!named(init, "kir.constant") || !init->getAttrOfType<BoolAttr>("value") ||
      !init->getAttrOfType<BoolAttr>("value").getValue())
    return false;
  auto *members = full.getOperand(2).getDefiningOp();
  if (!named(members, "kir.dim") || members->getAttrOfType<IntegerAttr>("axis").getInt() != 1)
    return false;
  Value score = members->getOperand(0);
  if (integer(full.getOperand(1)) != out.rows) {
    auto *rows = full.getOperand(1).getDefiningOp();
    if (!named(rows, "kir.dim") || rows->getAttrOfType<IntegerAttr>("axis").getInt() != 0 ||
        rows->getOperand(0) != score)
      return false;
  }
  auto hasRole = [&](Value v, SegmentInput::Role role) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == full.getBlock() &&
           arg.getArgNumber() < out.inputs.size() && out.inputs[arg.getArgNumber()].role == role;
  };
  SmallVector<Value> inputs{score};
  DenseSet<Value> seen;
  bool product = false;
  while (!inputs.empty()) {
    auto x = inputs.pop_back_val();
    if (!seen.insert(x).second) continue;
    auto *op = x.getDefiningOp();
    if (named(op, "kir.map")) {
      for (Value arg : op->getOperands())
        if (isa<RankedTensorType>(arg.getType()))
          inputs.push_back(arg);
      continue;
    }
    if (!named(op, "kir.tensor_contract") || op->getNumOperands() != 2 ||
        !hasRole(op->getOperand(0), SegmentInput::Rows))
      return false;
    auto *transpose = op->getOperand(1).getDefiningOp();
    if (!named(transpose, "kir.transpose") ||
        !hasRole(transpose->getOperand(0), SegmentInput::Members))
      return false;
    product = true;
  }
  return product;
}

bool inspectRegion(Block &body, SegmentReduction &out, bool summary, Value inclusive = {}) {
  auto *mask = summary && out.indexed && out.indexed->broadcastMask
                   ? out.indexed->broadcastMask.getDefiningOp() : nullptr;
  for (Operation &op : body.without_terminator()) {
    if (mask) {
      auto *full = mask->getOperand(0).getDefiningOp();
      if (&op == mask || &op == full ||
          (named(&op, "kir.dim") && llvm::is_contained(full->getOperands(), op.getResult(0))))
        continue;
    }
    if (named(&op, "kir.map") && (scalarMap(&op) ||
        (summary && out.band && out.band->predicate.getDefiningOp() == &op)))
      continue;
    if (summary && out.indexed && out.indexed->intervalWidth &&
        (verb(&op, "tanh") || verb(&op, "abs")) &&
        op.getNumOperands() == 1 && op.getResult(0).getType() == op.getOperand(0).getType() &&
        getElementTypeOrSelf(op.getResult(0)).isF32() && !op.hasAttr("saturate"))
      continue;
    if (named(&op, "kir.slice")) {
      StringRef layout = op.getAttrOfType<StringAttr>("layout");
      if (layout == "an" || layout == "na")
        continue;
    }
    if (named(&op, "kir.constant") || named(&op, "kir.pack") || named(&op, "kir.project"))
      continue;
    if (!summary)
      return false;
    if (out.completeMembers &&
        (&op == out.completeMembers.getDefiningOp() ||
         (named(&op, "kir.dim") && llvm::all_of(op.getUsers(), [&](Operation *user) {
            return user == out.completeMembers.getDefiningOp();
          }))))
      continue;
    if (named(&op, "kir.transpose") &&
        op.getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef() == ArrayRef<int64_t>{1, 0})
      continue;
    if (named(&op, "kir.tensor_contract") && op.getNumOperands() == 2 &&
        op.getAttrOfType<DenseI64ArrayAttr>("axes_lhs").asArrayRef() == ArrayRef<int64_t>{1} &&
        op.getAttrOfType<DenseI64ArrayAttr>("axes_rhs").asArrayRef() == ArrayRef<int64_t>{0} &&
        getElementTypeOrSelf(op.getResult(0)).isF32()) {
      ++out.products;
      continue;
    }
    if (named(&op, "kir.reduce") && supportedReduction(&op, bool(out.rowCoordinate), inclusive)) {
      ++out.reductions;
      continue;
    }
    return false;
  }
  return named(body.back().getOperand(0).getDefiningOp(), "kir.pack");
}

Value underlyingSource(Value v) {
  while (verb(v.getDefiningOp(), "cast"))
    v = v.getDefiningOp()->getOperand(0);
  return v;
}

// A published statistic can depend on an unpublished one through a later
// merge. Close the set of observed fields under both sides of the combiner
// before dropping a reduction or its carried value.
void retainObservedFields(SegmentReduction &out) {
  auto &body = out.fold->getRegion(1).front();
  auto *merge = body.back().getOperand(0).getDefiningOp();
  auto names = merge->getAttrOfType<ArrayAttr>("names");
  if (!names || names.size() != out.keys.size()) return;
  DenseSet<Attribute> required;
  SmallVector<Value> work;
  auto include = [&](Operation *op) {
    auto key = op->getAttr("key");
    auto it = llvm::find(names, key);
    if (!named(op, "kir.project") || it == names.end()) return false;
    if (required.insert(key).second)
      work.push_back(merge->getOperand(it - names.begin()));
    return true;
  };
  for (auto *use : out.fold->getUsers())
    if (!include(use)) return;
  DenseSet<Value> seen;
  while (!work.empty()) {
    auto v = work.pop_back_val();
    if (!seen.insert(v).second) continue;
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != &body) return;
    if (named(op, "kir.project")) {
      if (!include(op)) return;
    } else {
      llvm::append_range(work, op->getOperands());
    }
  }
  if (required.empty() || required.size() == out.keys.size()) return;
  for (size_t i = out.keys.size(); i-- > 0;)
    if (!required.contains(out.keys[i])) {
      out.initial.erase(out.initial.begin() + i);
      out.keys.erase(out.keys.begin() + i);
    }
}

// Prove an independent complete row. The scalar stores must precede any
// vector overwrite, and no other argument may alias a published view.
bool scalarRecordRows(SegmentReduction &out, const Layout &layout, Block &body,
                      Operation &identity) {
  if (layout.loops.size() != 1 || out.reductionAxis != 0)
    return false;
  out.rows = layout.extents.front();
  out.rowCoordinate = layout.loops.front();
  out.outer.clear();
  auto group = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &layout.fn->getRegion(0).front())
      return {};
    auto *obj = layout.facts.arguments[arg.getArgNumber()].getAsObject();
    return obj ? obj->getInteger("alias_group") : std::nullopt;
  };
  for (Value init : identity.getOperands()) {
    auto type = init.getType();
    if (!type.isF32() && !type.isInteger(32) && !type.isInteger(64))
      return false;
    out.initial.push_back(init);
  }
  unsigned count = out.fold->getAttrOfType<IntegerAttr>("sources").getInt();
  for (auto [slot, v] : llvm::enumerate(out.fold->getOperands().drop_back())) {
    auto raw = underlyingSource(v);
    auto *op = raw.getDefiningOp();
    if (slot >= count) {
      if (!named(op, "kir.constant") || !v.getType().isIntOrIndexOrFloat())
        return false;
      out.inputs.push_back({SegmentInput::Scalar, v});
      continue;
    }
    std::optional<int64_t> extent;
    SegmentInput input{SegmentInput::Members, v};
    if (named(op, "kir.indices")) {
      input.role = SegmentInput::MemberCoordinates;
      extent = layout.domain(op->getOperand(0));
    } else if (named(op, "kir.view_load") && op->getBlock() == &body) {
      auto dims = layout.view(op, 1);
      auto type = getElementTypeOrSelf(raw);
      if (!dims || dims->size() != 1 || !(type.isF16() || type.isBF16() || type.isF32()))
        return false;
      extent = dims->front();
      out.elementBits = std::max(out.elementBits, type.getIntOrFloatBitWidth());
    } else {
      return false;
    }
    if (!extent || *extent <= 0 || *extent > INT32_MAX ||
        (out.members && *extent != out.members))
      return false;
    out.members = *extent;
    out.inputs.push_back(input);
  }
  if (!out.members || !out.elementBits)
    return false;
  auto source = [&](Value v) {
    return llvm::any_of(out.inputs, [&](const SegmentInput &input) {
      return input.role != SegmentInput::Scalar &&
             underlyingSource(input.value) == underlyingSource(v);
    });
  };
  for (auto &op : body.without_terminator()) {
    if (named(&op, "kir.view_load")) {
      auto dims = layout.view(&op, 1, true);
      if (!dims) return false;
      auto v = op.getResult(0);
      if (dims->empty())
        out.rowReads.push_back(v);
      else if (!source(v))
        return false;
    }
    if (named(&op, "kir.slice") &&
        (op.getAttrOfType<StringAttr>("layout") != "i" || op.getNumOperands() != 2 ||
         !source(op.getOperand(0)) ||
         !named(underlyingSource(op.getOperand(0)).getDefiningOp(), "kir.view_load")))
      return false;
    if (named(&op, "kir.dim") && !source(op.getOperand(0)))
      return false;
    if (named(&op, "kir.indices") && !source(op.getResult(0)))
      return false;
  }
  llvm::SmallSet<int64_t, 4> writes;
  for (auto *store : out.stores) {
    Value dst = store->getOperand(0);
    auto dims = layout.view(store, 2, true);
    auto id = group(dst);
    if (!dims || !id || *id < 0 || !writes.insert(*id).second ||
        (!dims->empty() && (store != out.stores.back() || dims->size() != 1 ||
                            dims->front() != out.members)))
      return false;
    for (Value arg : layout.fn->getRegion(0).front().getArguments()) {
      if (arg == dst || !isa<MemRefType>(arg.getType())) continue;
      auto other = group(arg);
      if (!other || *other < 0 || other == id) return false;
    }
    auto *args = layout.facts.arguments[cast<BlockArgument>(dst).getArgNumber()].getAsObject();
    auto *strides = args->getArray("strides");
    int64_t span = 1;
    if (!dims->empty()) {
      int64_t inner = *(*strides)[1].getAsInteger();
      if (inner < 1 || __builtin_mul_overflow(inner, out.members, &span)) return false;
    }
    if (out.rows > 1 && *(*strides)[0].getAsInteger() < span)
      return false;
    // A row scalar cannot serve as both a dynamic input and a destination.
    for (auto v : out.rowReads)
      if (v.getDefiningOp()->getOperand(0) == dst) return false;
  }
  return inspectRegion(out.fold->getRegion(0).front(), out, true) &&
         inspectRegion(out.fold->getRegion(1).front(), out, false) &&
         out.reductions && !out.products;
}
} // namespace

std::optional<SegmentReduction>
SegmentReduction::analyze(func::FuncOp fn, const CallFacts &facts,
                          unsigned payloadLimit, bool recognizeFullMask, bool allowUniformInputs) {
  if (!fn || facts.arguments.size() != fn.getNumArguments() ||
      fn->hasAttr("kir.strict_numerics") || fn->hasAttr("kir.iteration") ||
      !fn->hasAttrOfType<StringAttr>("kir.normalization") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
    return {};
  SegmentReduction out;
  out.function = fn;
  Layout layout{facts, fn};
  SmallVector<Operation *, 2> captures;
  Block *body = &fn.front();
  while (true) {
    Operation *nested = nullptr;
    for (Operation &op : body->without_terminator()) {
      if (named(&op, "kir.forall")) {
        if (nested || op.getNumOperands() != 1)
          return {};
        nested = &op;
      } else if (named(&op, "kir.region_fold")) {
        if (out.fold)
          return {};
        out.fold = &op;
      } else if (named(&op, "kir.view_store")) {
        out.stores.push_back(&op);
      } else if (named(&op, "kir.view_load") && op.getResult(0).getType().isIntOrFloat()) {
        captures.push_back(&op);
      } else if (!named(&op, "kir.view_load") && !named(&op, "kir.indices") &&
                 !named(&op, "kir.domain") && !named(&op, "kir.dim") &&
                 !named(&op, "kir.constant") && !named(&op, "kir.full") &&
                 !named(&op, "kir.pack") && !named(&op, "kir.project") &&
                 !named(&op, "kir.slice") && !(named(&op, "kir.map") && scalarMap(&op)) &&
                 !(verb(&op, "floordiv") && op.getResult(0).getType().isIndex() &&
                   llvm::is_contained(layout.loops, op.getOperand(0)) &&
                   integer(op.getOperand(1)).value_or(0) > 0))
        return {};
    }
    if (!nested)
      break;
    if (out.fold || !out.stores.empty())
      return {};
    auto count = layout.domain(nested->getOperand(0));
    if (!count || *count < 1 || *count > INT32_MAX)
      return {};
    body = &nested->getRegion(0).front();
    layout.loops.push_back(body->getArgument(0));
    layout.extents.push_back(*count);
  }
  auto *fold = out.fold;
  if (!fold || out.stores.empty() || out.stores.front()->isBeforeInBlock(fold))
    return {};
  out.outer = layout.extents;
  auto *identity = fold->getOperands().back().getDefiningOp();
  if (!named(identity, "kir.pack"))
    return {};
  auto names = identity->getAttrOfType<ArrayAttr>("names");
  if (!names || names.size() != identity->getNumOperands() || names.empty())
    return {};
  out.keys.assign(names.begin(), names.end());
  out.reductionAxis = fold->getAttrOfType<IntegerAttr>("axis").getInt();
  if (identity->getOperand(0).getType().isIntOrIndexOrFloat()) {
    if (!scalarRecordRows(out, layout, *body, *identity))
      return {};
    retainObservedFields(out);
    return out;
  }
  for (Value v : identity->getOperands()) {
    auto *init = v.getDefiningOp();
    if (!named(init, "kir.full") || (init->getNumOperands() != 2 && init->getNumOperands() != 3))
      return {};
    auto m = layout.size(init->getOperand(1));
    if (!m || *m <= 0 || (out.rows && out.rows != *m))
      return {};
    out.rows = *m;
    if (init->getNumOperands() == 3) {
      auto width = layout.size(init->getOperand(2));
      if (!width || *width < 1 || *width > payloadLimit ||
          (out.valueWidth && out.valueWidth != *width))
        return {};
      out.valueWidth = *width;
      ++out.vectorFields;
    }
    out.initial.push_back(v);
  }
  if (out.reductionAxis > 1 || out.reductionAxis < 0)
    return {};
  unsigned count = fold->getAttrOfType<IntegerAttr>("sources").getInt();
  llvm::SmallSet<int64_t, 8> reads, writes;
  // A scalar read can project a subset of immutable outer coordinates.
  // Account for the capture as a read before proving destination
  // disjointness, including when it only reaches an epilogue operation.
  for (auto *op : captures) {
    if (!allowUniformInputs || !out.hasMatrixInput())
      return {};
    auto value = op->getResult(0);
    auto type = value.getType();
    auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
    auto roles = op->getAttrOfType<StringAttr>("layout");
    if (!(type.isF16() || type.isBF16() || type.isF32()) || !arg ||
        arg.getOwner() != &fn.front() || fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
        !roles || roles.empty() || roles.size() + 1 != op->getNumOperands())
      return {};
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    auto *sizes = info ? info->getArray("shape") : nullptr;
    auto *strides = info ? info->getArray("strides") : nullptr;
    auto group = info ? info->getInteger("alias_group") : std::nullopt;
    if (!sizes || !strides || !group || *group < 0 ||
        sizes->size() != roles.size() || strides->size() != roles.size())
      return {};
    OwnerScalar capture{value, {}};
    for (auto [axis, index] : llvm::enumerate(op->getOperands().drop_front())) {
      auto it = llvm::find_if(layout.loops, [&](Value iv) { return isCoordinate(index, iv); });
      if (it == layout.loops.end() || roles.getValue()[axis] != 'i' ||
          (*strides)[axis].getAsInteger().value_or(-1) < 0 ||
          (*sizes)[axis].getAsInteger() != layout.extents[it - layout.loops.begin()])
        return {};
      capture.axes.push_back(it - layout.loops.begin());
    }
    reads.insert(*group);
    out.ownerScalars.push_back(std::move(capture));
  }
  for (auto [slot, operand] : llvm::enumerate(fold->getOperands().drop_back())) {
    bool member = slot < count;
    auto *op = operand.getDefiningOp();
    SegmentInput input{member ? SegmentInput::Members : SegmentInput::Rows, operand};
    std::optional<int64_t> extent;
    if (!member && (llvm::is_contained(captures, op) ||
                    (allowUniformInputs && out.hasMatrixInput() &&
                     operand.getType().isIndex() && named(op, "kir.constant")))) {
      input.role = SegmentInput::Scalar;
      out.inputs.push_back(input);
      continue;
    } else if (named(op, "kir.view_load")) {
      auto dims = layout.view(op, 1, false, &input.groups);
      if (!dims || dims->size() != 2 || op->getBlock() != body)
        return {};
      auto elem = getElementTypeOrSelf(operand);
      if (!elem.isF32() && !elem.isF16() && !elem.isBF16())
        return {};
      auto arg = cast<BlockArgument>(op->getOperand(0));
      auto group = facts.arguments[arg.getArgNumber()].getAsObject()->getInteger("alias_group");
      if (!group)
        return {};
      reads.insert(*group);
      extent = (*dims)[member ? out.reductionAxis : 0];
      if (out.reductionAxis == 1) {
        if (!member || (*dims)[0] != out.rows)
          return {};
      } else {
        if ((*dims)[1] < 1 || (*dims)[1] > payloadLimit)
          return {};
        input.payload = (*dims)[1];
        if (!member)
          out.featureWidth = std::max<unsigned>(out.featureWidth, input.payload);
      }
      out.elementBits = std::max(out.elementBits, elem.getIntOrFloatBitWidth());
    } else if (named(op, "kir.indices") && out.reductionAxis == 0) {
      input.role = member ? SegmentInput::MemberCoordinates : SegmentInput::RowCoordinates;
      extent = layout.domain(op->getOperand(0));
    } else if (!member && isa<BlockArgument>(operand) &&
               (operand.getType().isF32() ||
                (out.hasMatrixInput() && (operand.getType().isInteger(32) ||
                                          operand.getType().isInteger(64)))) &&
               cast<BlockArgument>(operand).getOwner() == &fn.front()) {
      input.role = SegmentInput::Scalar;
      out.inputs.push_back(input);
      continue;
    } else
      return {};
    if (!extent || *extent <= 0 || *extent > INT32_MAX ||
        (!member && *extent != out.rows) || (member && out.members && out.members != *extent))
      return {};
    if (member)
      out.members = *extent;
    out.inputs.push_back(input);
  }
  for (auto *store : out.stores) {
    auto dims = layout.view(store, 2);
    if (!dims || (dims->size() != 1 && dims->size() != 2) || (*dims)[0] != out.rows ||
        (dims->size() == 2 && (*dims)[1] != out.valueWidth))
      return {};
    auto arg = cast<BlockArgument>(store->getOperand(0));
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = info->getInteger("alias_group");
    if (!group || (!captures.empty() && *group < 0) ||
        reads.contains(*group) || !writes.insert(*group).second)
      return {};
    // Output tiles must not overlap. In a packed or padded view each outer
    // stride covers all inner dimensions of the previous slice.
    int64_t span = 1;
    auto *shape = info->getArray("shape"), *strides = info->getArray("strides");
    for (size_t i = shape->size(); i-- > 0;) {
      int64_t stride = *(*strides)[i].getAsInteger(), size = *(*shape)[i].getAsInteger();
      if (size > 1 && (stride < span || __builtin_mul_overflow(stride, size, &span)))
        return {};
    }
  }
  if (recognizeFullMask && out.hasMatrixInput())
    for (auto &op : fold->getRegion(0).front().without_terminator())
      if (named(&op, "kir.full") && completeMask(op, out))
        out.completeMembers = op.getResult(0);
  if (allowUniformInputs && out.hasMatrixInput()) {
    out.band = out.constantBand();
    if (!out.band && llvm::any_of(out.inputs, [](const SegmentInput &i) {
          return i.role == SegmentInput::Scalar && i.value.getType().isIndex();
        }))
      return {};
  }
  if (!out.inspectRegions())
    return {};
  return out;
}

bool SegmentReduction::inspectRegions() {
  Value inclusive;
  if (hasMatrixInput() && members > 0)
    inclusive = band ? band->predicate : inclusivePrefixTest();
  if (completeMembers)
    inclusive = completeMembers;
  if (indexed && indexed->broadcastMask)
    inclusive = indexed->broadcastMask;
  if (!inspectRegion(fold->getRegion(0).front(), *this, true, inclusive) ||
      !inspectRegion(fold->getRegion(1).front(), *this, false))
    return false;
  return hasMatrixInput() ? featureWidth && valueWidth && products >= 2
                          : !products && !valueWidth;
}
} // namespace intentdsl::shared
