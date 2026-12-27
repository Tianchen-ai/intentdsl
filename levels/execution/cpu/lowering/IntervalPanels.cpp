// SPDX-License-Identifier: Apache-2.0
// Normalized folds over aligned token intervals. A head (or other payload
// owner) traverses all of its intervals in source order. The interval may
// come from two offsets or from a start and a length. Membership is an SSA
// graph over row/member indices and uniform integer parameters.
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Projection.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
StringRef kind(Operation *op) { return op ? op->getName().getStringRef() : StringRef{}; }
Operation *def(Value v, StringRef name) {
  auto *op = v ? v.getDefiningOp() : nullptr;
  return kind(op) == name ? op : nullptr;
}
StringRef code(Value v) {
  auto *op = def(v, "kir.map");
  return op ? op->getAttrOfType<StringAttr>("opcode").getValue() : StringRef{};
}
bool axes(Operation *op, StringRef key, ArrayRef<int64_t> axes) {
  auto attr = op->getAttrOfType<DenseI64ArrayAttr>(key);
  return attr && attr.asArrayRef() == axes;
}
struct IntervalPlan {
  func::FuncOp fn;
  const CallFacts &facts;
  shared::SegmentReduction d;
  shared::ProductBinding binding;
  SmallVector<shared::ProductBinding::ScoreTerm> terms;
  SmallVector<shared::ProductBinding::ScoreStep> scoreSteps;
  SmallVector<Value> ownerBounds;
  SmallVector<int64_t> ownerAxes;
  Value owner, interval, first, last, length, offsets, lengths, domain;
  Value condition, memberArg, rowArg;
  SmallVector<Value> mask, parameters;
  DenseSet<Value> seen;
  int64_t count, total, inputs, owners, depth, columns, divisor, rows, width;
  unsigned qSlot, kSlot, vSlot, rowSlot, memberSlot;
  bool relative = false, prefix = false;
  bool panelMoment = false;

  std::optional<int64_t> num(Value v) const {
    return shared::panel::integer(v, facts);
  }
  bool same(Value a, Value b) const {
    return a == b || (num(a) && num(a) == num(b));
  }
  bool view(Value v, ArrayRef<int64_t> dims, Type t, bool pitchedRows = false) {
    auto a = dyn_cast<BlockArgument>(v);
    if (!a || a.getOwner() != &fn.front() || !isa<MemRefType>(v.getType()) ||
        getElementTypeOrSelf(v) != t)
      return false;
    auto *info = facts.arguments[a.getArgNumber()].getAsObject();
    auto *shape = info ? info->getArray("shape") : nullptr;
    auto *strides = info ? info->getArray("strides") : nullptr;
    if (!shape || !strides || shape->size() != dims.size() || shape->size() != strides->size())
      return false;
    int64_t span = 1;
    for (size_t i = dims.size(); i-- > 0;) {
      auto stride = (*strides)[i].getAsInteger();
      int64_t offset;
      if (dims[i] <= 0 || dims[i] > INT32_MAX || (*shape)[i].getAsInteger() != dims[i] ||
          !stride || *stride < span ||
          ((!pitchedRows || i + 1 == dims.size()) && *stride != span) ||
          __builtin_mul_overflow(*stride, dims[i] - 1, &offset) ||
          __builtin_add_overflow(offset, span, &span))
        return false;
    }
    return true;
  }
  Value unsignedIndex(Value v) const {
    // A subscript normalized by the frontend as x < 0 ? n+x : x.
    if (code(v) != "select")
      return v;
    auto *op = v.getDefiningOp();
    auto test = op->getOperand(0);
    if (code(test) != "lt" || num(test.getDefiningOp()->getOperand(1)) != 0 ||
        test.getDefiningOp()->getOperand(0) != op->getOperand(2))
      return {};
    return op->getOperand(2);
  }
  bool table(Value x, Value &table, int64_t delta) {
    if (code(x) != "cast")
      return false;
    auto *load = def(x.getDefiningOp()->getOperand(0), "kir.view_load");
    if (!load || load->getAttrOfType<StringAttr>("layout") != "i")
      return false;
    auto ix = unsignedIndex(load->getOperand(1));
    if (delta) {
      if (code(ix) != "add" || num(ix.getDefiningOp()->getOperand(1)) != delta)
        return false;
      ix = ix.getDefiningOp()->getOperand(0);
    }
    auto base = load->getOperand(0);
    if (ix != interval || (table && table != base))
      return false;
    table = base;
    return view(base, {count + delta}, IntegerType::get(fn.getContext(), 32)) ||
           (!delta && view(base, {count + 1}, IntegerType::get(fn.getContext(), 32)));
  }
  bool positions(Value v) {
    if (code(v) == "sub") {
      if (v.getDefiningOp()->getOperand(1) != first)
        return false;
      relative = true;
      v = v.getDefiningOp()->getOperand(0);
    }
    auto *ix = def(v, "kir.indices");
    if (!ix)
      return false;
    auto span = ix->getOperand(0);
    if (domain)
      return domain == span;
    auto *range = def(span, "kir.domain");
    return range && num(range->getOperand(0)) == 0 && num(range->getOperand(1)) == total &&
           num(range->getOperand(2)) == 1;
  }
  bool maskExpr(Value v, Block &body) {
    if (v == memberArg || v == rowArg || llvm::is_contained(parameters, v))
      return true;
    if (!seen.insert(v).second)
      return true;
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != &body)
      return false;
    auto type = getElementTypeOrSelf(v);
    if (!type.isIndex() && !type.isInteger(1))
      return false;
    if (kind(op) == "kir.slice") {
      auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
      if (layout != "an" && layout != "na")
        return false;
      auto x = op->getOperand(0);
      // Only a vector from the correct logical coordinate may be expanded.
      auto role = layout == "an" ? memberArg : rowArg;
      DenseSet<Value> visited;
      auto uses = [&](auto &self, Value y) -> bool {
        if (y == role) return true;
        auto *a = y.getDefiningOp();
        return a && visited.insert(y).second &&
               llvm::any_of(a->getOperands(), [&](Value t) { return self(self, t); });
      };
      if (uses(uses, x))
        return false;
    } else if (kind(op) == "kir.map") {
      if (!llvm::StringSwitch<bool>(code(v))
               .Cases("sub", "add", "floordiv", "select", true)
               .Cases("eq", "ne", "ge", "gt", "lt", "le", true)
               .Cases("logical_or", "bit_or", "logical_and", "bit_and", true)
               .Default(false))
        return false;
    } else if (kind(op) != "kir.constant")
      return false;
    for (auto x : op->getOperands())
      if (!maskExpr(x, body))
        return false;
    mask.push_back(v);
    return true;
  }
  bool bindViews(Operation *store) {
    auto *fold = d.fold;
    bool fixed = store->getAttrOfType<StringAttr>("layout") == "iaia";
    if (!fixed && store->getAttrOfType<StringAttr>("layout") != "dia")
      return false;
    auto dst = store->getOperand(0);
    auto *shape = facts.shapeOf(dst);
    if (!shape || shape->size() != (fixed ? 4u : 3u) ||
        unsignedIndex(store->getOperand(3)) != owner)
      return false;
    total = (*shape)[fixed].getAsInteger().value_or(0);
    columns = (*shape)[2 + fixed].getAsInteger().value_or(0);
    if (fixed) {
      if (unsignedIndex(store->getOperand(2)) != interval)
        return false;
    } else {
      domain = store->getOperand(2);
      auto *s = def(domain, "kir.domain");
      if (!s || num(s->getOperand(2)) != 1)
        return false;
      first = s->getOperand(0);
      last = s->getOperand(1);
      if (!table(first, offsets, 0))
        return false;
      if (code(last) == "add") {
        auto *sum = last.getDefiningOp();
        length = sum->getOperand(1);
        if (sum->getOperand(0) != first || !table(length, lengths, 0))
          return false;
      } else if (!table(last, offsets, 1))
        return false;
    }
    if (fold->getOperand(memberSlot) != fold->getOperand(rowSlot) ||
        !positions(fold->getOperand(memberSlot)))
      return false;
    auto *q = def(fold->getOperand(qSlot), "kir.view_load");
    auto *k = def(fold->getOperand(kSlot), "kir.view_load");
    if (!q || !k)
      return false;
    auto *qs = facts.shapeOf(q->getOperand(0)), *ks = facts.shapeOf(k->getOperand(0));
    if (!qs || !ks || qs->size() != shape->size() || ks->size() != shape->size())
      return false;
    depth = (*qs)[2 + fixed].getAsInteger().value_or(0);
    inputs = (*ks)[1 + fixed].getAsInteger().value_or(0);
    if (columns < 1 || columns > 1024 || depth < 1 || depth > 1024 ||
        inputs <= 0 || owners % inputs)
      return false;
    divisor = owners / inputs;
    auto dimensions = [&](bool kv, int64_t features) {
      SmallVector<int64_t> dims;
      if (fixed)
        dims.push_back(count);
      dims.append({total, kv ? inputs : owners, features});
      return dims;
    };
    auto type = Float16Type::get(fn.getContext());
    if (!view(dst, dimensions(false, columns), type))
      return false;
    for (auto slot : {kSlot, vSlot, qSlot}) {
      auto *load = def(fold->getOperand(slot), "kir.view_load");
      if (!load || load->getAttr("layout") != store->getAttr("layout") ||
          !view(load->getOperand(0), dimensions(slot != qSlot, slot == vSlot ? columns : depth), type))
        return false;
      Value plane = load->getOperand(1);
      if (fixed ? unsignedIndex(plane) != interval : plane != domain)
        return false;
      auto axis = unsignedIndex(load->getOperand(2));
      if (slot != qSlot && code(axis) == "floordiv") {
        auto *div = axis.getDefiningOp();
        if (num(div->getOperand(1)) != divisor)
          return false;
        axis = div->getOperand(0);
      } else if (slot != qSlot && divisor != 1)
        return false;
      if (axis != owner)
        return false;
    }
    auto *result = facts.arguments[cast<BlockArgument>(dst).getArgNumber()].getAsObject();
    auto group = result->getInteger("alias_group");
    if (!group || *group < 0)
      return false;
    for (auto a : fn.getArguments())
      if (a != dst && isa<MemRefType>(a.getType())) {
        auto *info = facts.arguments[a.getArgNumber()].getAsObject();
        auto input = info ? info->getInteger("alias_group") : std::nullopt;
        if (!input || *input < 0 || *input == *group)
          return false;
      }
    return true;
  }
  // Indirect addresses are guarded before copying a contiguous feature
  // strip. Bounded widening suffices even without general vector copies.
  static bool supportsIndexed(const RowMachine &machine) {
    return !machine.panelProduct.empty() &&
           (machine.vectorPrivateTransfers || (machine.boundWidening && machine.wideningPanel));
  }
  // Use logical ordinals for all indirectly addressed panels. Their
  // projected addresses may differ, including the table and page span.
  // The count is read at run time. No capacity estimate bounds a walk.
  bool indexed(const RowMachine &machine, bool joint) {
    if (!supportsIndexed(machine))
      return false;
    auto fold = shared::SegmentReduction::analyzeIndexed(
        fn, facts, /*payloadLimit=*/512, /*allowOffsets=*/true);
    if (!fold)
      fold = shared::SegmentReduction::analyzeIndexed(
          fn, facts, /*payloadLimit=*/512, /*allowOffsets=*/false, /*contiguousIntervals=*/true);
    if (!fold)
      fold = shared::SegmentReduction::analyzeIndexed(
          fn, facts, /*payloadLimit=*/512, /*allowOffsets=*/true,
          /*contiguousIntervals=*/false, shared::SegmentReduction::Selection::Masked);
    if (!fold || fold->outer.empty() || fold->products < 2 ||
        fold->initial.size() != 4 || fold->vectorFields != 1)
      return false;
    auto proof = shared::NormalizedMoment::match(*fold);
    auto mask = fold->indexed->broadcastMask;
    if (!proof || !proof->memberValidity ||
        proof->member != (mask ? mask : fold->inclusivePrefixTest()))
      return false;
    // The indexed analysis has proved exclusive writes to distinct views.
    // Bind the matrix by result rank even when the author writes its log first.
    if (fold->stores.size() == 2 &&
        cast<RankedTensorType>(fold->stores.front()->getOperand(3).getType()).getRank() == 1)
      std::swap(fold->stores.front(), fold->stores.back());
    auto bind = shared::ProductBinding::get(*fold, *proof, &terms, &scoreSteps);
    if (!bind || !(bind->element.isF16() || bind->element.isBF16()) ||
        terms.size() + 1 != fold->products)
      return false;
    for (auto v : fn.getArguments()) {
      if (!isa<MemRefType>(v.getType()))
        continue;
      auto *shape = facts.shapeOf(v);
      if (!shape)
        return false;
      SmallVector<int64_t> dims;
      for (auto &dim : *shape)
        dims.push_back(dim.getAsInteger().value_or(0));
      // The indexed path projects each logical row through the original
      // memref coordinates. Only the final feature packet is vectorized.
      // In particular, removing a prefix of a member view can leave a
      // gap between heads. Keep the dense publication contract unchanged.
      bool input = llvm::none_of(fold->stores, [&](Operation *store) {
        return store->getOperand(0) == v;
      });
      if (!view(v, dims, getElementTypeOrSelf(v), input))
        return false;
    }
    for (auto [i, iv] : llvm::enumerate(fold->indexed->owners)) {
      Operation *parallel = cast<BlockArgument>(iv).getOwner()->getParentOp();
      auto *range = def(parallel->getOperand(0), "kir.domain");
      auto axis = range->getAttrOfType<DenseI64ArrayAttr>("kir.bound_axis");
      if (!axis || axis.size() != 2 || axis[0] < 0 ||
          size_t(axis[0]) >= fn.getNumArguments() || axis[1] < 0)
        return false;
      Value v = fn.getArgument(axis[0]);
      auto *shape = facts.shapeOf(v);
      if (!shape || size_t(axis[1]) >= shape->size() ||
          (*shape)[axis[1]].getAsInteger() != fold->outer[i])
        return false;
      ownerAxes.push_back(axis[1]);
      ownerBounds.push_back(v);
    }
    auto payload = cast<BlockArgument>(proof->product->getOperand(1)).getArgNumber();
    if (fold->inputs[payload].payload != fold->valueWidth)
      return false;
    binding = *bind;
    d = std::move(*fold);
    columns = d.valueWidth;
    depth = 0;
    for (auto &term : terms)
      depth = std::max(depth, term.depth);
    return sizePanels(machine, joint);
  }
  // Dense segmented products share the member domain even when the
  // feature dimensions are different. Layout and ownership come from
  // SegmentReduction. The CPU additionally needs contiguous packets.
  bool complete(const RowMachine &machine, bool joint) {
    if (!machine.vectorPrivateTransfers || machine.panelProduct.empty() ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    auto fold = shared::SegmentReduction::analyze(
        fn, facts, /*payloadLimit=*/512, /*recognizeFullMask=*/true);
    if (!fold || fold->outer.empty() ||
        fold->products < 3 || fold->stores.size() != 1 || fold->initial.size() != 4 ||
        fold->vectorFields != 1 || fold->members <= 0 || fold->members > INT32_MAX)
      return false;
    auto proof = shared::NormalizedMoment::match(*fold);
    if (!proof || !proof->memberValidity)
      return false;
    if (fold->completeMembers) {
      if (proof->member != fold->completeMembers)
        return false;
    } else {
      if (!fn->getParentOfType<ModuleOp>()->hasAttr("kir.request_segment_bounds") ||
          fold->band || !proof->member || proof->member != fold->inclusivePrefixTest() ||
          !fold->hasIdentitySuffix())
        return false;
      prefix = true;
    }
    auto bind = shared::ProductBinding::get(*fold, *proof, &terms);
    if (!bind || !bind->element.isF16() || !bind->reciprocal ||
        bind->groups.size() != fold->outer.size() ||
        terms.size() + 1 != fold->products)
      return false;
    binding = *bind;
    d = std::move(*fold);
    auto check = [&](Value data, bool members, int64_t features,
                     ArrayRef<int64_t> groups = {}) {
      SmallVector<int64_t> shape(d.outer.begin(), d.outer.end());
      if (members && groups.size() != shape.size())
        return false;
      if (members)
        for (auto [i, g] : llvm::enumerate(groups)) {
          if (g < 1 || shape[i] % g)
            return false;
          shape[i] /= g;
        }
      shape.append({members ? d.members : d.rows, features});
      return view(data, shape, binding.element);
    };
    columns = d.valueWidth;
    if (!check(binding.result, false, columns) ||
        !check(binding.values, true, columns, binding.groups))
      return false;
    depth = 0;
    for (auto &term : terms) {
      if (!check(term.rows, false, term.depth) ||
          !check(term.keys, true, term.depth, term.groups))
        return false;
      depth = std::max(depth, term.depth);
    }
    return sizePanels(machine, joint);
  }

  bool stagesKeys() const {
    return d.indexed && llvm::any_of(terms, [&](const auto &term) {
      return term.keys != binding.values;
    });
  }

  // Match the separately aligned private allocations in completeRows.
  // The payload can serve a score term only for identical projections.
  int64_t panelBytes(int64_t m, int64_t w, bool joint) const {
    auto bytes = [](int64_t n) -> int64_t { return llvm::alignTo(n, 64); };
    auto fp = [&](int64_t n) { return bytes(n * 4); };
    int64_t total = (stagesKeys() ? 2 : 1) * fp(w * depth) + fp(w * columns) +
                    (terms.size() > 1 ? 2 : 1) * fp(m * w) +
                    (joint ? 1 : 2) * fp(m * columns) + (joint ? 3 : 4) * fp(m);
    for (auto &term : terms)
      total += fp(m * term.depth);
    if (d.indexed && d.indexed->broadcastMask)
      total += bytes(w) + bytes(m);
    return total;
  }
  bool sizePanels(const RowMachine &machine, bool joint) {
    int64_t stack = machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    if (machine.l2CacheBytes)
      stack = std::min(stack, machine.l2CacheBytes / 2);
    // With no parallelism across the rows of one owner, a wider block
    // saves a second gather of the same indirect members. Leave the
    // other half of the private budget for cache lines brought in by
    // the indirect reads. Do not reduce the logical span to make it fit.
    for (int64_t m : {128, 64, 32, 16, 8, 4, 2, 1}) {
      if (d.rows % m || (m > 64 && (!d.indexed || !machine.l2CacheBytes)))
        continue;
      for (int64_t w : {128, 64, 32, 16, 8, 4, 2, 1}) {
        // A diagonal cut must leave at least one live member for each
        // row. Otherwise a zero-weight product could carry a NaN into
        // the previous state of a row with no members in this segment.
        if (prefix && w % m)
          continue;
        if ((facts.segmentWidth && facts.segmentWidth != w) ||
            (!facts.segmentWidth && w < 16) || (!d.indexed && d.members % w))
          continue;
        // Do not expand a short indirect run into a larger private
        // transpose. A forced width still permits controlled comparisons.
        if (!facts.segmentWidth && d.indexed && d.indexed->memberGroup >= 16 &&
            w > d.indexed->memberGroup)
          continue;
        int64_t bytes = panelBytes(m, w, joint);
        if (m > 64 && bytes > stack / 2)
          break;
        if (bytes > stack)
          continue;
        rows = m;
        width = w;
        return true;
      }
    }
    return false;
  }

  bool match(const RowMachine &machine, bool phaseTiles) {
    if (!fn->hasAttr("kir.structured") || facts.arguments.size() != fn.getNumArguments() ||
        !machine.vectorPrivateTransfers)
      return false;
    auto *store = static_cast<Operation *>(nullptr);
    Block *scope = &fn.front();
    d.function = fn;
    for (unsigned level = 0; level <= 2; ++level) {
      Operation *nested = nullptr;
      for (auto &op : scope->without_terminator()) {
        if (level < 2 && !nested && kind(&op) == "kir.forall")
          nested = &op;
        else if (level == 2 && !d.fold && kind(&op) == "kir.region_fold")
          d.fold = &op;
        else if (level == 2 && !store && kind(&op) == "kir.view_store")
          store = &op;
        else if (op.getNumRegions() || kind(&op) == "kir.require" ||
                 (!isMemoryEffectFree(&op) && kind(&op) != "kir.view_load"))
          return false;
      }
      if (level == 2)
        break;
      if (!nested || nested->getNumOperands() != 1)
        return false;
      auto *dom = def(nested->getOperand(0), "kir.domain");
      if (!dom || num(dom->getOperand(0)) != 0 || num(dom->getOperand(2)) != 1)
        return false;
      auto n = num(dom->getOperand(1)).value_or(0);
      if (n < 1 || n > INT32_MAX)
        return false;
      scope = &nested->getRegion(0).front();
      (level ? count : owners) = n;
      (level ? interval : owner) = scope->getArgument(0);
    }
    auto *fold = d.fold;
    if (!store || !fold || fold->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
      return false;
    auto *pack = def(fold->getOperands().back(), "kir.pack");
    if (!pack)
      return false;
    auto names = pack->getAttrOfType<ArrayAttr>("names");
    if (!names || names.size() != pack->getNumOperands())
      return false;
    d.keys.assign(names.begin(), names.end());
    d.initial.assign(pack->getOperands().begin(), pack->getOperands().end());
    d.stores.push_back(store);
    auto &body = fold->getRegion(0).front();
    unsigned sources = fold->getAttrOfType<IntegerAttr>("sources").getInt();
    if (fold->getNumOperands() != body.getNumArguments() + 1)
      return false;
    using SI = shared::SegmentInput;
    for (auto [i, arg] : llvm::enumerate(body.getArguments())) {
      auto value = fold->getOperand(i);
      auto t = dyn_cast<RankedTensorType>(arg.getType());
      SI::Role role = SI::Scalar;
      if (t && t.getRank() == 2)
        role = i < sources ? SI::Members : SI::Rows;
      else if (t && t.getRank() == 1 && t.getElementType().isIndex()) {
        if (i < sources) {
          if (memberArg)
            return false;
          memberSlot = i;
          memberArg = arg;
          role = SI::MemberCoordinates;
        } else {
          if (rowArg)
            return false;
          rowSlot = i;
          rowArg = arg;
          role = SI::RowCoordinates;
        }
      } else if (arg.getType().isIndex())
        parameters.push_back(arg);
      else if (!arg.getType().isF32())
        return false;
      d.inputs.push_back({role, value});
    }
    if (!rowArg || !memberArg)
      return false;
    for (auto &op : body.without_terminator())
      if (kind(&op) == "kir.tensor_contract") {
        if (!axes(&op, "axes_lhs", {1}) || !axes(&op, "axes_rhs", {0}) ||
            !axes(&op, "batch_lhs", {}) || !axes(&op, "batch_rhs", {}) ||
            op.getNumOperands() != 2 || !getElementTypeOrSelf(op.getResult(0)).isF32() ||
            op.hasAttr("denormal-fp-math") || op.hasAttr("fastmath"))
          return false;
        ++d.products;
      } else if (kind(&op) == "kir.transpose" && !axes(&op, "axes", {1, 0}))
        return false;
    if (d.products != 2)
      return false;
    auto moment = shared::NormalizedMoment::match(d);
    if (!moment || !moment->memberValidity)
      return false;
    auto matched = shared::ProductBinding::get(d, *moment);
    if (!matched || !matched->element.isF16() || !matched->reciprocal)
      return false;
    binding = *matched;
    unsigned n = d.inputs.size();
    auto slotOf = [&](Value base, SI::Role role) {
      unsigned slot = n;
      for (auto [i, input] : llvm::enumerate(d.inputs))
        if (auto *load = def(input.value, "kir.view_load");
            input.role == role && load && load->getOperand(0) == base) {
          if (slot != n) return n;
          slot = i;
        }
      return slot;
    };
    qSlot = slotOf(binding.rows, SI::Rows);
    kSlot = slotOf(binding.keys, SI::Members);
    vSlot = slotOf(binding.values, SI::Members);
    // Every segmented source must use the same interval. In particular an
    // unused extra source still carries an alignment obligation.
    if (sources != 3 || qSlot == n || kSlot == n || vSlot == n || kSlot == vSlot ||
        !bindViews(store))
      return false;
    auto extent = [&](Value x) {
      if (!domain)
        return num(x) == total;
      if (length)
        return x == length;
      return code(x) == "sub" && x.getDefiningOp()->getOperand(0) == last &&
             x.getDefiningOp()->getOperand(1) == first;
    };
    for (auto [i, v] : llvm::enumerate(d.initial)) {
      auto *fill = def(v, "kir.full");
      bool panel = i == moment->moment;
      if (!fill || fill->getNumOperands() != (panel ? 3u : 2u) ||
          !extent(fill->getOperand(1)) || (panel && num(fill->getOperand(2)) != columns))
        return false;
    }
    for (auto x : parameters) {
      auto actual = fold->getOperand(cast<BlockArgument>(x).getArgNumber());
      if (num(actual))
        continue;
      auto *op = actual.getDefiningOp();
      if (code(actual) != "floordiv" || !extent(op->getOperand(0)) ||
          num(op->getOperand(1)).value_or(0) < 1)
        return false;
    }
    condition = moment->member;
    if (!maskExpr(condition, body))
      return false;
    auto source = [](Value v) {
      auto *op = def(v, "kir.slice");
      return op ? op->getOperand(0) : Value{};
    };
    auto *test = condition.getDefiningOp();
    prefix = code(condition) == "le" && source(test->getOperand(0)) == memberArg &&
             source(test->getOperand(1)) == rowArg;
    auto lanes = machine.vectorBits / 32;
    width = facts.segmentWidth ? facts.segmentWidth : (prefix && lanes >= 8 ? lanes * 2 : lanes);
    if (width < 1 || width > 128)
      return false;
    if (prefix && domain && phaseTiles && !machine.panelMoment.empty() &&
        lanes >= 4 && lanes <= 16 &&
        llvm::isPowerOf2_64(lanes) && width % lanes == 0 &&
        2 * (width / lanes) + 8 <= machine.ownerRegisters)
      panelMoment = true;
    rows = std::min<int64_t>(width, 16);
    auto bytes = [&] {
      return 4 * ((depth + 2 * columns + 2 * width + 5) * rows +
                  std::max(depth, columns) * width);
    };
    auto stack = machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    // On the full prefix, QK consumes query rows, PV consumes running
    // value rows, and the two use the same K/V packing slot. The diagonal
    // may need an additional partial product. Keep *all* storage within
    // private capacity, but test the two hot phases separately against L1.
    if (phaseTiles && prefix && domain && !facts.segmentWidth &&
        machine.privatePanelBytes > 0 && machine.l1CacheBytes > 1024 &&
        width > rows && depth % lanes == 0 && columns % lanes == 0) {
      int64_t small = rows;
      rows = width;
      int64_t pitch = std::max(depth, columns);
      int64_t active = 4 * (rows * (pitch + 2 * width + 5) + pitch * width);
      if (bytes() <= std::min(stack, machine.privatePanelBytes) &&
          active <= machine.l1CacheBytes - 1024) {
        // Pair adjacent groups only if the expected savings in K and V
        // packing cover the extra work on the diagonal. For 2q complete
        // groups, pairing saves q^2 packed strips and issues q additional
        // square products. One product has width times as many FMAs as
        // the strip has converted elements. Actual lengths still control
        // every load and every publication, including empty intervals.
        if (panelMoment && 3 * (width / lanes) + 8 <= machine.ownerRegisters &&
            total / count / width / 2 > width) {
          int64_t strip = pitch * width;
          // Keep the stationary K/V panel, one SIMD strip of Q or output
          // and all weights, predicates and scaling factors hot.
          rows = 2 * width;
          int64_t hot = 4 * (strip + lanes * pitch + rows * (2 * width + 5));
          if (bytes() > std::min(stack, machine.privatePanelBytes) ||
              hot > machine.l1CacheBytes - 1024)
            rows = width;
        }
        return true;
      }
      rows = small;
    }
    while (rows > 1 && (bytes() > stack ||
           (machine.l1CacheBytes && bytes() > machine.l1CacheBytes - 1024)))
      rows /= 2;
    return bytes() <= stack;
  }
};

// One private accumulator per free row, and a compact score tile. All
// positions and membership decisions remain outside the typed dot kernels.
struct IntervalEmitter {
  IntervalPlan &p;
  bool joined, clip;
  OpBuilder b;
  Location loc;
  int64_t m, w, d, n;
  Value zero, one, blank, unit, neg, head, kv, batch, start, size, scale;
  Value query, keys, scores, flags, acc, peak, mass, part, active;
  IRMapping locals;
  IntervalEmitter(IntervalPlan &plan, bool joined, bool clip)
      : p(plan), joined(joined), clip(clip), b(&p.fn.front().front()), loc(p.fn.getLoc()),
        m(p.rows), w(p.width), d(p.depth), n(p.columns) {}
  Value idx(int64_t i) { return b.create<arith::ConstantIndexOp>(loc, i); }
  Value fp(float x) { return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x)); }
  Value add(Value a, Value c) { return b.createOrFold<arith::AddIOp>(loc, a, c); }
  Value offset(Value i, int64_t stride) {
    return b.createOrFold<arith::MulIOp>(loc, i, idx(stride));
  }
  Value valid(Value i) { return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, i, size); }
  Value select(Value pred, Value x, Value y) {
    return b.createOrFold<arith::SelectOp>(loc, pred, x, y);
  }
  Value either(Value a, Value c) { return b.createOrFold<arith::OrIOp>(loc, a, c); }
  Value both(Value a, Value c) { return b.createOrFold<arith::AndIOp>(loc, a, c); }
  Value exp(Value x) {
    if (p.d.indexed && p.binding.naturalExponent)
      return b.create<math::ExpOp>(loc, x);
    auto op = b.create<math::Exp2Op>(loc, x, arith::FastMathFlags::afn);
    op->setAttr("denormal-fp-math", b.getStringAttr("preserve-sign"));
    return op;
  }
  Value buffer(int64_t count, bool mask = false) {
    Type t = mask ? Type(b.getI1Type()) : Type(b.getF32Type());
    return b.create<memref::AllocaOp>(loc, MemRefType::get({count}, t));
  }
  Value read(Value buf, Value at) {
    return b.create<memref::LoadOp>(loc, buf, ValueRange{at});
  }
  void store(Value buf, Value at, Value v) {
    b.create<memref::StoreOp>(loc, v, buf, ValueRange{at});
  }
  template <class F>
  scf::ForOp loop(Value bound, Value step, F body, StringRef mark = {}) {
    auto l = b.create<scf::ForOp>(loc, zero, bound, step);
    if (!mark.empty())
      l->setAttr(mark, b.getUnitAttr());
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPointToStart(l.getBody());
    body(l.getInductionVar());
    return l;
  }
  template <class F>
  void cols(int64_t count, F fn) {
    loop(idx(count), one, fn, "cpu.carry_columns");
  }
  template <class F>
  Value reduce(int64_t count, Value init, F update) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(count), one, ValueRange{init});
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPointToStart(l.getBody());
    Value v = update(l.getInductionVar(), l.getRegionIterArgs().front());
    b.create<scf::YieldOp>(loc, v);
    return l.getResult(0);
  }
  template <class F>
  void when(Value cond, F then) {
    auto branch = b.create<scf::IfOp>(loc, cond, false);
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPointToStart(&branch.getThenRegion().front());
    then();
  }
  SmallVector<Value> coords(Value h, Value pos, Value col) {
    SmallVector<Value> args;
    if (!p.domain)
      args.push_back(batch);
    args.append({pos, h, col});
    return args;
  }

  void pack(Value panel, Value input, Value h, Value row, int64_t count, int64_t columns,
            bool transpose = false) {
    auto first = add(start, row);
    loop(idx(count), one, [&](Value i) {
      auto at = add(first, i);
      auto base = offset(i, columns);
      auto copy = [&](bool present) {
        loop(idx(columns), one, [&](Value j) {
          Value x = blank;
          if (present) {
            auto v = b.create<memref::LoadOp>(loc, input, coords(h, at, j));
            x = b.create<arith::ExtFOp>(loc, b.getF32Type(), v.getResult());
          }
          store(panel, transpose ? add(offset(j, count), i) : add(base, j), x);
        }, transpose ? "" : "cpu.carry_columns");
      };
      auto branch = b.create<scf::IfOp>(loc, valid(add(row, i)), true);
      b.setInsertionPointToStart(&branch.getThenRegion().front());
      copy(true);
      b.setInsertionPointToStart(&branch.getElseRegion().front());
      copy(false);
    });
  }

  Value membership(Value row, Value key) {
    DenseSet<Value> positive;
    locals.map(p.memberArg, p.relative ? key : add(start, key));
    locals.map(p.rowArg, p.relative ? row : add(start, row));
    for (auto v : p.mask) {
      auto *op = v.getDefiningOp();
      auto args = llvm::map_to_vector(op->getOperands(), [&](Value x) { return locals.lookup(x); });
      Value x;
      if (kind(op) == "kir.slice")
        x = args.front();
      else if (kind(op) == "kir.constant")
        x = b.create<arith::ConstantOp>(loc, cast<TypedAttr>(op->getAttr("value")));
      else
        x = kir::projectIndex(b, loc, code(v), getElementTypeOrSelf(v), args, positive);
      locals.map(v, x);
    }
    return both(both(valid(row), valid(key)), locals.lookup(p.condition));
  }

  Value classify(Value row, Value first) {
    auto empty = b.create<arith::ConstantIntOp>(loc, 0, 1);
    return reduce(m, empty, [&](Value i, Value seen) {
      auto base = offset(i, w);
      auto r = add(row, i);
      Value any = reduce(w, empty, [&](Value j, Value prior) {
        auto included = membership(r, add(first, j));
        store(flags, add(base, j), included);
        return either(prior, included);
      });
      store(active, i, any);
      return either(seen, any);
    });
  }

  // Both reductions were identified as kir.reduce (including the exact
  // combiner, identity and membership) by the normalized product proof.
  void markReduction(Value result) {
    auto *loop = result.getDefiningOp();
    loop->setAttr("kir.reassociate", b.getUnitAttr());
    loop->setAttr("kir.permutable_reduction", b.getUnitAttr());
  }

  // For a fully visible tile, every row has a valid local moment. Splitting
  // this edge removes all predicate traffic, exposes a register transpose,
  // and permits the incoming scaled accumulator as the PV destination.
  void completePrefix(Value first, bool diagonal = false, int64_t origin = 0) {
    // Only the row suffix having at least one member may touch its state.
    // In particular a skipped value panel can contain NaN or infinity.
    const int64_t height = m - origin;
    auto firstKey = add(start, first);
    loop(idx(w), one, [&](Value i) {
      auto token = add(firstKey, i);
      loop(idx(d), one, [&](Value j) {
        auto x = b.create<memref::LoadOp>(loc, p.binding.keys, coords(kv, token, j));
        auto y = b.create<arith::ExtFOp>(loc, b.getF32Type(), x.getResult());
        store(keys, add(offset(j, w), i), y);
      });
    }, "cpu.transpose_columns");
    auto qk = b.create<PanelMatmul>(loc, query, keys, scores, height, w, d, false, false, false);
    if (origin)
      qk.setRowOriginAttr(b.getI64IntegerAttr(origin));
    if (p.panelMoment) {
      // Seed the per-row scales in the PV factor buffer. The operation
      // consumes these before publishing its new origin factors.
      loop(idx(height), one, [&](Value i) {
        store(factor, origin ? add(i, idx(origin)) : i, scale);
      });
      auto update = b.create<PanelMoment>(loc, scores, peak, mass, factor, history,
                                           height, w, origin, diagonal);
      update->setAttr("kir.reassociate", b.getUnitAttr());
      update->setAttr("kir.permutable_reduction", b.getUnitAttr());
      update->setAttr("fastmath", arith::FastMathFlagsAttr::get(
          b.getContext(), arith::FastMathFlags::afn));
      update->setAttr("denormal-fp-math", b.getStringAttr("preserve-sign"));
    } else {
      finishScores(first, true);
    }
    loop(idx(w), one, [&](Value i) {
      auto token = add(firstKey, i);
      auto base = offset(i, n);
      cols(n, [&](Value j) {
        auto x = b.create<memref::LoadOp>(loc, p.binding.values, coords(kv, token, j));
        store(keys, add(base, j), b.create<arith::ExtFOp>(loc, b.getF32Type(), x.getResult()));
      });
    });
    auto pv = b.create<PanelMatmul>(loc, scores, keys, acc, height, n, w, false, false, true, factor);
    if (origin)
      pv.setRowOriginAttr(b.getI64IntegerAttr(origin));
  }
  Value localFactor;
  void finishScores(Value first, bool joint, bool tail = false, Value row = {}) {
    if (!p.scoreSteps.empty())
      cols(m * w, [&](Value at) {
        Value x = read(scores, at);
        for (auto [op, parameter] : p.scoreSteps) {
          IRMapping args;
          args.map(op->getOperand(0), x);
          if (parameter)
            args.map(op->getOperand(1), parameter);
          x = b.clone(*op, args)->getResult(0);
          x.setType(b.getF32Type());
        }
        store(scores, at, x);
      });
    Value initial = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, first, zero);
    auto present = b.create<arith::ConstantIntOp>(loc, 1, 1);
    loop(idx(m), one, [&](Value i) {
      auto base = offset(i, w);
      auto prior = read(peak, i);
      Value firstActive = initial;
      if (p.d.indexed && p.d.indexed->broadcastMask)
        firstActive = b.create<arith::XOrIOp>(loc, read(history, i), present);
      auto included = [&](Value j) -> Value {
        if (p.d.indexed && p.d.indexed->broadcastMask)
          return read(flags, j);
        auto key = add(first, j);
        if (row)
          return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, key, add(row, i));
        return valid(key);
      };
      auto center = reduce(w, joint ? prior : neg, [&](Value j, Value old) -> Value {
        Value x = b.create<arith::MulFOp>(loc, read(scores, add(base, j)), scale);
        if (tail)
          x = select(included(j), x, neg);
        return b.create<arith::MaxNumFOp>(loc, old, x);
      });
      markReduction(center);
      Value next = center, beta;
      if (!joint) {
        next = select(firstActive, center, b.create<arith::MaxNumFOp>(loc, prior, center));
        beta = exp(b.create<arith::SubFOp>(loc, center, next));
        store(localFactor, i, beta);
      }
      auto alpha = select(firstActive, blank, exp(b.create<arith::SubFOp>(loc, prior, next)));
      store(peak, i, next);
      if (history)
        store(history, i, present);
      cols(w, [&](Value j) {
        auto at = add(base, j);
        auto x = b.create<arith::MulFOp>(loc, read(scores, at), scale);
        Value weight = exp(b.create<arith::SubFOp>(loc, x, center));
        if (tail)
          weight = select(included(j), weight, blank);
        store(scores, at, weight);
      });
      Value sum = reduce(w, blank, [&](Value j, Value old) -> Value {
        return b.create<arith::AddFOp>(loc, old, read(scores, add(base, j)));
      });
      markReduction(sum);
      if (!joint)
        sum = b.create<arith::MulFOp>(loc, beta, sum);
      auto old = b.create<arith::MulFOp>(loc, alpha, read(mass, i));
      store(mass, i, b.create<arith::AddFOp>(loc, old, sum));
      // The denominator sees the unrounded probabilities. Only the panel
      // consumed by the second product crosses the author dtype boundary.
      cols(w, [&](Value j) {
        auto at = add(base, j);
        auto x = b.create<arith::TruncFOp>(loc, p.binding.element, read(scores, at));
        store(scores, at, b.create<arith::ExtFOp>(loc, b.getF32Type(), x.getResult()));
      });
      store(factor, i, alpha);
    });
  }
  void step(Value first) {
    pack(keys, p.binding.keys, kv, first, w, d, true);
    b.create<PanelMatmul>(loc, query, keys, scores, m, w, d, false, false, false);
    loop(idx(m), one, [&](Value i) {
      Value base = offset(i, w);
      auto maximum = reduce(w, neg, [&](Value j, Value old) -> Value {
        Value at = add(base, j);
        auto x = b.create<arith::MulFOp>(loc, read(scores, at), scale);
        auto masked = select(read(flags, at), x, neg);
        store(scores, at, masked);
        return b.create<arith::MaxNumFOp>(loc, old, masked);
      });
      Value prior = read(peak, i);
      Value present = read(active, i);
      Value next = select(present, b.create<arith::MaxNumFOp>(loc, prior, maximum), prior);
      Value origin = select(present, joined ? next : maximum, blank);
      // A valid segment can have zero mass only if all weights are zero.
      // Keep the validity bit independent of the numerical payload.
      auto seen = read(history, i);
      auto alpha = select(present, select(seen, exp(b.create<arith::SubFOp>(loc, prior, next)), blank), unit);
      Value beta = unit;
      if (!joined) {
        beta = select(present, exp(b.create<arith::SubFOp>(loc, maximum, next)), blank);
        store(factor, i, beta);
      }
      auto sum = reduce(w, blank, [&](Value j, Value z) -> Value {
        Value at = add(base, j);
        Value x = exp(b.create<arith::SubFOp>(loc, read(scores, at), origin));
        x = select(read(flags, at), x, blank);
        auto low = b.create<arith::TruncFOp>(loc, b.getF16Type(), x);
        store(scores, at, b.create<arith::ExtFOp>(loc, b.getF32Type(), low.getResult()));
        return b.create<arith::AddFOp>(loc, z, x);
      });
      store(history, i, either(seen, present));
      store(peak, i, next);
      auto old = b.create<arith::MulFOp>(loc, read(mass, i), alpha);
      store(mass, i, b.create<arith::AddFOp>(loc, old, b.create<arith::MulFOp>(loc, beta, sum)));
      Value target = offset(i, n);
      cols(n, [&](Value j) {
        Value at = add(target, j);
        store(acc, at, b.create<arith::MulFOp>(loc, alpha, read(acc, at)));
      });
    });
    pack(keys, p.binding.values, kv, first, w, n);
    // An empty row may share a tile with a nonempty row. Preserve its
    // previous accumulator even if a zero-weight product read a NaN.
    b.create<PanelMatmul>(loc, scores, keys, part, m, n, w, false, false, false);
    loop(idx(m), one, [&](Value i) {
      when(read(active, i), [&] {
        Value base = offset(i, n);
        Value beta = joined ? unit : read(factor, i);
        cols(n, [&](Value j) {
          Value at = add(base, j);
          auto x = b.create<arith::MulFOp>(loc, beta, read(part, at));
          store(acc, at, b.create<arith::AddFOp>(loc, read(acc, at), x));
        });
      });
    });
  }
  Value history, factor;
  // Project only the SSA checked by analyzeIndexed. Metadata is read
  // before the contiguous feature loop and only for a live member.
  Value project(Value value, IRMapping &map) {
    if (auto hit = map.lookupOrNull(value))
      return hit;
    if (auto arg = dyn_cast<BlockArgument>(value); arg && arg.getOwner() == &p.fn.front())
      return value;
    auto *op = value.getDefiningOp();
    Value result;
    auto tag = kind(op);
    if (tag == "kir.constant")
      result = b.create<arith::ConstantOp>(loc, op->getAttrOfType<TypedAttr>("value"));
    else if (tag == "kir.slice")
      result = project(op->getOperand(0), map);
    else if (tag == "kir.gather" || tag == "kir.view_load") {
      SmallVector<Value> coords;
      auto append = [&](Value index) {
        Value at = project(index, map);
        if (!at.getType().isIndex())
          at = b.create<arith::IndexCastOp>(loc, b.getIndexType(), at);
        coords.push_back(at);
      };
      if (auto *tuple = def(op->getOperand(1), "kir.pack"))
        for (Value index : tuple->getOperands())
          append(index);
      else
        append(op->getOperand(1));
      result = b.create<memref::LoadOp>(loc, op->getOperand(0), coords);
    } else {
      auto args = llvm::map_to_vector(op->getOperands(), [&](Value x) { return project(x, map); });
      Type type = getElementTypeOrSelf(value);
      DenseSet<Value> known;
      if (code(value) == "cast" && type.isIndex() && !args[0].getType().isIndex())
        result = b.create<arith::IndexCastOp>(loc, type, args[0]);
      else if (type.isIndex() && code(value) == "minimum")
        result = b.create<arith::MinSIOp>(loc, args[0], args[1]);
      else if (type.isIndex() && code(value) == "maximum")
        result = b.create<arith::MaxSIOp>(loc, args[0], args[1]);
      else
        result = kir::projectIndex(b, loc, code(value), type, args, known);
      if (!result) {
        auto *scalar = b.clone(*op, map);
        result = scalar->getResult(0);
        result.setType(type);
      }
    }
    map.map(value, result);
    return result;
  }
  SmallVector<Value> address(Operation *op, Value i, bool member, bool vector = true) {
    IRMapping map = locals;
    map.map(member ? p.d.indexed->memberLane : p.d.indexed->rowLane, i);
    return address(op, map, vector);
  }
  SmallVector<Value> address(Operation *op, IRMapping &map, bool vector = true) {
    auto *pack = op->getOperand(1).getDefiningOp();
    SmallVector<Value> at;
    for (Value x : pack->getOperands().drop_back(vector)) {
      Value coord = project(x, map);
      if (!coord.getType().isIndex())
        coord = b.create<arith::IndexCastOp>(loc, b.getIndexType(), coord);
      at.push_back(coord);
    }
    return at;
  }
  void completeRows() {
    auto &entry = p.fn.front();
    auto out = p.binding.result;
    p.fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(cast<BlockArgument>(out).getArgNumber()));
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < p.d.outer.size(); ++i)
      axes.push_back(i);
    SmallVector<Value> bases(axes.size(), out);
    bool indexed = p.d.indexed.has_value();
    if (indexed) {
      axes = p.ownerAxes;
      bases = p.ownerBounds;
    }
    auto space = b.create<OrderedOwnerSpace>(loc, bases, axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(n));
    space->setAttr("cpu.segment_terms", b.getI64IntegerAttr(p.terms.size()));
    auto &body = space.getBody().emplaceBlock();
    SmallVector<Value> owners, sources;
    SmallVector<SmallVector<Value>> keyOwners(p.terms.size());
    for (size_t i = 0; i < axes.size(); ++i)
      owners.push_back(body.addArgument(b.getIndexType(), loc));
    b.setInsertionPointToStart(&body);
    for (auto [i, value] : llvm::enumerate(owners)) {
      if (indexed) {
        locals.map(p.d.indexed->owners[i], value);
        continue;
      }
      auto g = p.binding.groups[i];
      sources.push_back(g == 1 ? value :
                        b.create<arith::DivUIOp>(loc, value, idx(g)).getResult());
      for (auto [term, coords] : llvm::zip_equal(p.terms, keyOwners)) {
        int64_t group = term.groups[i];
        coords.push_back(group == 1 ? value :
                         b.create<arith::DivUIOp>(loc, value, idx(group)).getResult());
      }
    }
    zero = idx(0);
    one = idx(1);
    blank = fp(0);
    unit = fp(1);
    neg = fp(-std::numeric_limits<float>::infinity());
    size = indexed ? project(p.d.indexed->count, locals) : idx(p.d.members);
    scale = b.create<arith::MulFOp>(loc, p.binding.scale,
                                     b.create<arith::ConstantOp>(loc, p.binding.factor));
    SmallVector<Value> queries;
    for (auto &term : p.terms)
      queries.push_back(buffer(m * term.depth));
    keys = buffer(w * d);
    scores = buffer(m * w);
    Value extra = p.terms.size() > 1 ? buffer(m * w) : Value{};
    Value payload = buffer(w * n);
    Value staged = p.stagesKeys() ? buffer(w * d) : Value{};
    bool masked = indexed && p.d.indexed->broadcastMask;
    if (masked) {
      flags = buffer(w, true);
      history = buffer(m, true);
    }
    peak = buffer(m);
    mass = buffer(m);
    factor = buffer(m);
    acc = buffer(m * n);
    if (!joined) {
      part = buffer(m * n);
      localFactor = buffer(m);
    }
    auto copyRow = [&](Value data, Value target, Value pos, Value i, int64_t features,
                       bool members, IRMapping *projection = nullptr) {
      auto base = offset(i, features);
      auto at = members ? sources : owners;
      Value input = data;
      if (indexed) {
        auto *access = data.getDefiningOp();
        at = projection ? address(access, *projection) : address(access, pos, members);
        input = access->getOperand(0);
      } else
        at.push_back(pos);
      cols(features, [&](Value j) {
        at.push_back(j);
        auto low = b.create<memref::LoadOp>(loc, input, at);
        store(target, add(base, j), b.create<arith::ExtFOp>(loc, b.getF32Type(), low.getResult()));
      });
    };
    auto clearRow = [&](Value target, Value i, int64_t features) {
      auto base = offset(i, features);
      cols(features, [&](Value j) { store(target, add(base, j), blank); });
    };
    auto copy = [&](Value data, Value target, Value first, bool members, int64_t features) {
      loop(idx(members ? w : m), one, [&](Value i) {
        Value pos = add(first, i);
        if (!indexed || !members)
          return copyRow(data, target, pos, i, features, members);
        auto branch = b.create<scf::IfOp>(loc, masked ? read(flags, i) : valid(pos), true);
        OpBuilder::InsertionGuard save(b);
        b.setInsertionPointToStart(branch.thenBlock());
        copyRow(data, target, pos, i, features, members);
        b.setInsertionPointToStart(branch.elseBlock());
        clearRow(target, i, features);
      });
    };
    loop(idx(p.d.rows), idx(m), [&](Value row) {
      for (auto [i, term] : llvm::enumerate(p.terms))
        copy(term.rows, queries[i], row, false, term.depth);
      loop(idx(m), one, [&](Value i) {
        store(peak, i, neg);
        store(mass, i, blank);
        if (masked)
          store(history, i, b.create<arith::ConstantIntOp>(loc, 0, 1));
      });
      cols(m * n, [&](Value i) { store(acc, i, blank); });
      Value limit = size;
      if (p.prefix)
        limit = b.create<arith::MinSIOp>(loc, size, add(row, idx(m)));
      auto sweep = loop(limit, idx(w), [&](Value first) {
        // Test logical bounds before loading the index table. Both
        // contractions and the membership reduction use this one mask.
        // A wholly empty panel leaves the previous basis untouched.
        OpBuilder::InsertionGuard restore(b);
        // Payload and one score operand fit the two existing staging
        // buffers. Project their common index in the predicate's scope.
        // Additional operands reuse the score buffer one term at a time.
        bool packPair = masked && p.terms.size() == 1;
        if (masked) {
          Value absent = b.create<arith::ConstantIntOp>(loc, 0, 1);
          Value any = reduce(w, absent, [&](Value j, Value seen) {
            Value pos = add(first, j);
            auto branch = b.create<scf::IfOp>(loc, valid(pos), true);
            auto clear = [&] {
              if (!packPair)
                return;
              clearRow(payload, j, n);
              if (p.terms.front().keys != p.binding.values)
                clearRow(staged, j, p.terms.front().depth);
            };
            {
              OpBuilder::InsertionGuard save(b);
              b.setInsertionPoint(branch.thenYield());
              IRMapping map = locals;
              map.map(p.d.indexed->memberLane, pos);
              Value live = project(p.d.indexed->memberPredicate, map);
              store(flags, j, live);
              if (packPair) {
                auto take = b.create<scf::IfOp>(loc, live, true);
                b.setInsertionPoint(take.thenYield());
                copyRow(p.binding.values, payload, pos, j, n, true, &map);
                auto &term = p.terms.front();
                if (term.keys != p.binding.values)
                  copyRow(term.keys, staged, pos, j, term.depth, true, &map);
                b.setInsertionPoint(take.elseYield());
                clear();
              }
              b.setInsertionPoint(branch.elseYield());
              store(flags, j, absent);
              clear();
            }
            return either(seen, read(flags, j));
          });
          auto live = b.create<scf::IfOp>(loc, any, false);
          b.setInsertionPoint(live.thenYield());
        }
        // The untransposed value may serve a score term only when the
        // projection is also identical, including grouped broadcasts.
        if (!packPair)
          copy(p.binding.values, payload, first, true, n);
        for (auto [i, term] : llvm::enumerate(p.terms)) {
          if (indexed && !packPair && term.keys != p.binding.values)
            copy(term.keys, staged, first, true, term.depth);
          loop(idx(w), one, [&](Value j) {
            auto at = keyOwners[i];
            at.push_back(add(first, j));
            auto base = offset(j, term.depth);
            loop(idx(term.depth), one, [&](Value k) {
              Value x;
              if (term.keys == p.binding.values && (indexed || term.groups == p.binding.groups))
                x = read(payload, add(base, k));
              else if (indexed)
                x = read(staged, add(base, k));
              else {
                at.push_back(k);
                auto low = b.create<memref::LoadOp>(loc, term.keys, at);
                x = b.create<arith::ExtFOp>(loc, b.getF32Type(), low.getResult());
              }
              store(keys, add(offset(k, w), j), x);
            });
          }, "cpu.transpose_columns");
          b.create<PanelMatmul>(loc, queries[i], keys, i ? extra : scores,
                                m, w, term.depth, false, false, false);
          if (i)
            cols(m * w, [&](Value j) {
              store(scores, j, b.create<arith::AddFOp>(loc, read(scores, j), read(extra, j)));
            });
        }
        if (masked)
          finishScores(first, joined, /*tail=*/true);
        else if (indexed || p.prefix) {
          Value bound = p.prefix ? add(row, one) : size;
          auto full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                              add(first, idx(w)), bound);
          auto branch = b.create<scf::IfOp>(loc, full, true);
          OpBuilder::InsertionGuard save(b);
          b.setInsertionPointToStart(branch.thenBlock());
          finishScores(first, joined);
          b.setInsertionPointToStart(branch.elseBlock());
          finishScores(first, joined, true, p.prefix ? row : Value{});
        } else
          finishScores(first, joined);
        if (joined)
          b.create<PanelMatmul>(loc, scores, payload, acc, m, n, w, false, false, true, factor);
        else {
          b.create<PanelMatmul>(loc, scores, payload, part, m, n, w, false, false, false);
          loop(idx(m), one, [&](Value i) {
            auto a = read(factor, i), c = read(localFactor, i), base = offset(i, n);
            cols(n, [&](Value j) {
              auto at = add(base, j);
              auto old = b.create<arith::MulFOp>(loc, a, read(acc, at));
              auto local = b.create<arith::MulFOp>(loc, c, read(part, at));
              store(acc, at, b.create<arith::AddFOp>(loc, old, local));
            });
          });
        }
      }, "cpu.segment_panel");
      sweep->setAttr("cpu.score_panel", b.getDenseI64ArrayAttr({m, w}));
      loop(idx(m), one, [&](Value i) {
        auto at = owners;
        auto ordinal = add(row, i);
        if (indexed)
          at = address(p.d.stores.front(), ordinal, false);
        else
          at.push_back(ordinal);
        auto base = offset(i, n);
        Value denominator = read(mass, i);
        if (indexed) {
          Value live = masked ? read(history, i) : valid(zero);
          denominator = select(live, denominator, unit);
          if (auto *logarithm = p.binding.logarithm) {
            auto *log = p.d.stores[1];
            IRMapping args;
            args.map(logarithm->getOperand(0), denominator);
            Value term = b.clone(*logarithm, args)->getResult(0);
            term.setType(b.getF32Type());
            if (auto scale = p.binding.logScale)
              term = b.create<arith::MulFOp>(loc, term, b.create<arith::ConstantOp>(loc, scale));
            Value value = b.create<arith::AddFOp>(loc, read(peak, i), term);
            auto publish = b.create<memref::StoreOp>(loc, select(live, value, neg), log->getOperand(0),
                                                      address(log, ordinal, false, false));
            publish->setAttr("kir.disjoint_write", b.getUnitAttr());
          }
        }
        Value inverse;
        if (p.binding.reciprocal)
          inverse = b.create<arith::DivFOp>(loc, unit, denominator);
        cols(n, [&](Value j) {
          at.push_back(j);
          Value x = read(acc, add(base, j));
          if (inverse)
            x = b.create<arith::MulFOp>(loc, x, inverse);
          else
            x = b.create<arith::DivFOp>(loc, x, denominator);
          auto target = getElementTypeOrSelf(out);
          if (target.isF16() || target.isBF16())
            x = b.create<arith::TruncFOp>(loc, target, x);
          auto publish = b.create<memref::StoreOp>(loc, x, out, at);
          // Preserve scatter_unique only for the bijective projection
          // checked by analyzeIndexed, never for rectangular publications.
          if (indexed)
            publish->setAttr("kir.disjoint_write", b.getUnitAttr());
        });
      });
    });
    b.create<end>(loc);
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    p.fn->removeAttr("kir.structured");
  }
  void run() {
    auto &entry = p.fn.front();
    auto out = p.binding.result;
    p.fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(cast<BlockArgument>(out).getArgNumber()));
    auto space = b.create<OrderedOwnerSpace>(loc, ValueRange{out}, ArrayRef<int64_t>{p.domain ? 1 : 2});
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(n));
    auto &body = space.getBody().emplaceBlock();
    head = body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    zero = idx(0);
    one = idx(1);
    blank = fp(0);
    unit = fp(1);
    neg = fp(-std::numeric_limits<float>::infinity());
    kv = b.create<arith::DivSIOp>(loc, head, idx(p.divisor));
    scale = b.create<arith::MulFOp>(loc, p.binding.scale,
                                     b.create<arith::ConstantOp>(loc, p.binding.factor));
    query = buffer(m * d);
    keys = buffer(w * std::max(n, d));
    scores = buffer(m * w);
    flags = buffer(m * w, true);
    peak = buffer(m);
    mass = buffer(m);
    history = buffer(m, true);
    active = buffer(m, true);
    acc = buffer(m * n);
    part = buffer(m * n);
    if (!joined || (p.prefix && clip && p.domain))
      factor = buffer(m);
    auto absent = b.create<arith::ConstantIntOp>(loc, 0, 1);
    auto position = [&](Value table, Value i) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), read(table, i));
    };
    loop(idx(p.count), one, [&](Value s) {
      batch = s;
      start = zero;
      size = idx(p.total);
      if (p.domain) {
        start = position(p.offsets, s);
        size = p.lengths ? position(p.lengths, s)
                         : b.create<arith::SubIOp>(loc, position(p.offsets, add(s, one)), start);
      }
      for (auto x : p.parameters) {
        auto actual = p.d.fold->getOperand(cast<BlockArgument>(x).getArgNumber());
        if (auto c = p.num(actual))
          locals.map(x, idx(*c));
        else
          locals.map(x, b.create<arith::DivSIOp>(
              loc, size, idx(*p.num(actual.getDefiningOp()->getOperand(1)))).getResult());
      }
      loop(size, idx(m), [&](Value row) {
        pack(query, p.binding.rows, head, row, m, d);
        loop(idx(m), one, [&](Value i) {
          store(peak, i, neg);
          store(mass, i, blank);
          store(history, i, absent);
        });
        cols(m * n, [&](Value j) { store(acc, j, blank); });
        Value end = size;
        if (p.prefix && clip)
          end = b.create<arith::MinSIOp>(loc, size, add(row, idx(m)));
        auto sweep = loop(end, idx(w), [&](Value first) {
          if (p.prefix && joined && clip && p.domain) {
            auto fullKeys = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                                    add(first, idx(w)), add(row, one));
            auto fullRows = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                                    add(row, idx(m)), size);
            auto full = b.create<scf::IfOp>(loc, both(fullKeys, fullRows), true);
            b.setInsertionPointToStart(&full.getThenRegion().front());
            completePrefix(first);
            b.setInsertionPointToStart(&full.getElseRegion().front());
            if (p.panelMoment && m == 2 * w) {
              // Both origins are aligned to w. After the full prefix a
              // complete row pair has exactly two more member strips.
              // Partial pairs keep the general membership proof below.
              auto pair = b.create<scf::IfOp>(loc, fullRows, true);
              b.setInsertionPointToStart(&pair.getThenRegion().front());
              Value leading = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, first, row);
              auto edge = b.create<scf::IfOp>(loc, leading, true);
              b.setInsertionPointToStart(&edge.getThenRegion().front());
              completePrefix(first, true);
              b.setInsertionPointToStart(&edge.getElseRegion().front());
              completePrefix(first, true, w);
              b.setInsertionPointToStart(&pair.getElseRegion().front());
            }
          }
          Value any = classify(row, first);
          if (clip)
            when(any, [&] { step(first); });
          else
            step(first);
        }, "cpu.segment_panel");
        sweep->setAttr("cpu.score_panel", b.getDenseI64ArrayAttr({m, w}));
        loop(idx(m), one, [&](Value i) {
          auto r = add(row, i);
          when(valid(r), [&] {
            Value base = offset(i, n);
            Value token = add(start, r);
            auto den = select(read(history, i), read(mass, i), unit);
            auto inv = b.create<arith::DivFOp>(loc, unit, den);
            cols(n, [&](Value j) {
              auto y = b.create<arith::MulFOp>(loc, inv, read(acc, add(base, j)));
              auto x = b.create<arith::TruncFOp>(loc, b.getF16Type(), y);
              b.create<memref::StoreOp>(loc, x, out, coords(head, token, j));
            });
          });
        });
      }, "cpu.interval_panel");
    });
    b.create<end>(loc);
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    p.fn->removeAttr("kir.structured");
  }
};

struct FormIntervals : PassWrapper<FormIntervals, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormIntervals)
  const CallFacts &facts;
  const RowMachine &machine;
  bool phaseTiles;
  FormIntervals(const CallFacts &facts, const RowMachine &machine, bool phaseTiles)
      : facts(facts), machine(machine), phaseTiles(phaseTiles) {}
  void runOnOperation() final {
    auto mod = getOperation();
    if (!machine.vectorPrivateTransfers && !IntervalPlan::supportsIndexed(machine))
      return;
    for (auto fn : mod.getOps<func::FuncOp>()) {
      if (!machine.vectorPrivateTransfers &&
          !fn.walk([](Operation *op) {
            return kind(op) == "kir.scatter_unique" ? WalkResult::interrupt() : WalkResult::advance();
          }).wasInterrupted())
        continue;
      if (!fn->hasAttr("kir.structured") ||
          !fn.walk([](Operation *op) {
            return kind(op) == "kir.region_fold" ? WalkResult::interrupt() : WalkResult::advance();
          }).wasInterrupted())
        continue;
      if (failed(kir::specializeShapes(fn, &facts)))
        return signalPassFailure();
      bool joint = mod->hasAttr("kir.request_joint_moment");
      IntervalPlan complete{fn, facts};
      if (complete.complete(machine, joint)) {
        IntervalEmitter(complete, joint, false).completeRows();
        continue;
      }
      IntervalPlan indexed{fn, facts};
      if (indexed.indexed(machine, joint)) {
        IntervalEmitter(indexed, joint, false).completeRows();
        continue;
      }
      IntervalPlan plan{fn, facts};
      bool clip = mod->hasAttr("kir.request_segment_bounds");
      if (plan.match(machine, phaseTiles && joint && clip))
        IntervalEmitter(plan, joint, clip).run();
    }
  }
};
} // namespace

void addIntervalOwners(OpPassManager &pm, const CallFacts *facts, const RowMachine *machine,
                       bool phaseTiles) {
  if (facts && machine)
    pm.addPass(std::make_unique<FormIntervals>(*facts, *machine, phaseTiles));
}
} // namespace intentdsl::cpu
