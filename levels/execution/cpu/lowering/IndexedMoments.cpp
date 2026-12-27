// SPDX-License-Identifier: Apache-2.0
// A normalized pair of contractions over a gathered member axis. The center
// must precede the visible rounding of weights, so use two ordered sweeps.
// Rows with the same index projection share the read and its private packing.
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Projection.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
StringRef name(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef{};
}
Operation *def(Value v, StringRef name) {
  auto *op = v ? v.getDefiningOp() : nullptr;
  return op && op->getName().getStringRef() == name ? op : nullptr;
}
Operation *map(Value v, StringRef code) {
  auto *op = def(v, "kir.map");
  return op && op->getAttrOfType<StringAttr>("opcode") == code &&
                 !op->hasAttr("saturate")
             ? op
             : nullptr;
}
Value arg(Operation *op, unsigned i = 0) {
  return op && i < op->getNumOperands() ? op->getOperand(i) : Value{};
}
Value slice(Value v, StringRef layout) {
  auto *op = def(v, "kir.slice");
  return op && op->getNumOperands() == 1 &&
                 op->getAttrOfType<StringAttr>("layout") == layout
             ? arg(op)
             : Value{};
}
bool always(Value x) {
  auto *c = def(x, "kir.constant");
  auto f = c ? c->getAttrOfType<BoolAttr>("value") : BoolAttr{};
  return f && f.getValue();
}
bool literal(Value x, bool negInf = false) {
  if (auto *cast = map(x, "cast"))
    x = arg(cast);
  auto *neg = negInf ? map(x, "negate") : nullptr;
  auto *c = def(neg ? arg(neg) : x, "kir.constant");
  auto f = c ? c->getAttrOfType<FloatAttr>("value") : FloatAttr{};
  return f && (negInf ? f.getValue().isInfinity() &&
                            f.getValue().isNegative() != bool(neg)
                      : f.getValue().isPosZero());
}
bool reduction(Operation *op, StringRef combine, bool negInf = false) {
  if (!op || !literal(arg(op, 1), negInf) ||
      op->getAttrOfType<IntegerAttr>("axis").getInt() != 1 ||
      !getElementTypeOrSelf(arg(op)).isF32())
    return false;
  auto &body = op->getRegion(0).front();
  return body.getOperations().size() == 2 &&
         map(arg(&body.back()), combine) == &body.front() &&
         llvm::equal(body.front().getOperands(), body.getArguments()) &&
         !body.front().hasAttr("denormal-fp-math");
}
bool matrix(Operation *op) {
  if (!op || op->getNumOperands() != 2 ||
      !getElementTypeOrSelf(op->getResult(0)).isF32() ||
      op->hasAttr("denormal-fp-math") || op->hasAttr("fastmath"))
    return false;
  auto lhs = op->getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
  auto rhs = op->getAttrOfType<DenseI64ArrayAttr>("axes_rhs");
  auto a = op->getAttrOfType<DenseI64ArrayAttr>("batch_lhs");
  auto b = op->getAttrOfType<DenseI64ArrayAttr>("batch_rhs");
  return lhs && lhs.asArrayRef() == ArrayRef<int64_t>{1} && rhs &&
         rhs.asArrayRef() == ArrayRef<int64_t>{0} && a && a.empty() && b &&
         b.empty();
}
struct Panel {
  Value data;
  SmallVector<Value> prefix;
};
struct IndexedMoment {
  func::FuncOp fn;
  const CallFacts &facts;
  SmallVector<Value> owners;
  SmallVector<int64_t> outer;
  Panel keys, values;
  Value group, members, count, valid, query, dst, scale, normalizer;
  int64_t rows = 0, groupAxis = 0, depth = 0, columns = 0, width = 0,
          capacity = 0, staticCount = 0;
  Operation *exponent = nullptr, *sum = nullptr;
  DenseSet<Value> visited;
  SmallVector<Value> projection;
  std::optional<int64_t> number(Value x) const {
    return x ? shared::panel::integer(x, facts) : std::nullopt;
  }
  bool captured(Value x) {
    auto a = dyn_cast_if_present<BlockArgument>(x);
    return a && a.getOwner() == &fn.front();
  }
  // All accesses in this lowering preserve the original view. Unit last
  // stride is needed for vector transfers. Require a dense output to prove
  // noninterference between adjacent owners.
  int64_t extent(Value x, unsigned i) const {
    return (*facts.shapeOf(x))[i].getAsInteger().value_or(-1);
  }
  bool layout(Value x) {
    if (!captured(x))
      return false;
    auto m = dyn_cast<MemRefType>(x.getType());
    auto *entry =
        facts.arguments[cast<BlockArgument>(x).getArgNumber()].getAsObject();
    auto *dims = entry ? entry->getArray("shape") : nullptr;
    auto *steps = entry ? entry->getArray("strides") : nullptr;
    if (!m || !dims || !steps || dims->size() != m.getRank() ||
        steps->size() != dims->size())
      return false;
    int64_t pitch = 1;
    for (size_t i = dims->size(); i-- > 0;) {
      auto n = extent(x, i);
      if (n <= 0 || n > INT32_MAX ||
          (!m.isDynamicDim(i) && m.getDimSize(i) != n) ||
          (*steps)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, n, &pitch))
        return false;
    }
    return true;
  }
  // The only admitted occurrence of the innermost owner in a member
  // expression is its quotient. A nested gather retains its own projected
  // coordinates, so two inputs need not share a table or physical shape.
  bool index(Value x) {
    if (!x)
      return false;
    if (llvm::is_contained(owners, x))
      return x != owners.back();
    if (!visited.insert(x).second)
      return true;
    auto *op = x.getDefiningOp();
    auto tag = name(op);
    if (table.data && tag != "kir.constant" && tag != "kir.map")
      return false;
    if (tag == "kir.indices") {
      auto *range = def(arg(op), "kir.domain");
      if ((members && members != x) || !range || number(arg(range)) != 0 ||
          number(arg(range, 2)) != 1 || !arg(range, 1).getType().isIndex() ||
          !index(arg(range, 1)))
        return false;
      members = x;
      count = arg(range, 1);
      return true;
    } else if (tag == "kir.map") {
      if (map(x, "floordiv") && arg(op) == owners.back() &&
          number(arg(op, 1)) == rows)
        return x == group;
      if (!isMemoryEffectFree(op) ||
          !llvm::all_of(op->getOperands(), [&](Value a) { return index(a); }))
        return false;
    } else if (tag == "kir.view_load" || tag == "kir.gather") {
      if (!layout(arg(op)) ||
          !getElementTypeOrSelf(arg(op)).isSignlessInteger(32))
        return false;
      int64_t rank = cast<MemRefType>(arg(op).getType()).getRank();
      if (tag == "kir.view_load") {
        if (op->getAttrOfType<StringAttr>("layout") != std::string(rank, 'i') ||
            !llvm::all_of(op->getOperands().drop_front(),
                          [&](Value a) { return index(a); }))
          return false;
      } else {
        if (!always(arg(op, 2)))
          return false;
        auto *pack = def(arg(op, 1), "kir.pack");
        if (pack ? (pack->getNumOperands() != rank ||
                    !llvm::all_of(pack->getOperands(),
                                  [&](Value a) { return index(a); }))
                 : (rank != 1 || !index(arg(op, 1))))
          return false;
      }
    } else if (tag != "kir.constant" || isa<ShapedType>(x.getType()))
      return false;
    projection.push_back(x);
    return true;
  }
  bool panel(Operation *read, Panel &p, int64_t n, Type type) {
    auto *pack = def(arg(read, 1), "kir.pack");
    p.data = arg(read);
    if (!pack || pack->getNumOperands() < 2 || !layout(p.data))
      return false;
    auto m = cast<MemRefType>(p.data.getType());
    auto *range =
        def(arg(def(slice(pack->getOperands().back(), "na"), "kir.indices")),
            "kir.domain");
    if (m.getElementType() != type || m.getRank() != pack->getNumOperands() ||
        extent(p.data, m.getRank() - 1) != n || !range ||
        number(arg(range)) != 0 || number(arg(range, 1)) != n ||
        number(arg(range, 2)) != 1)
      return false;
    if (!group) {
      for (auto [i, v] : llvm::enumerate(pack->getOperands().drop_back())) {
        auto *div = map(v, "floordiv");
        if (!div || arg(div) != owners.back())
          continue;
        rows = number(arg(div, 1)).value_or(0);
        groupAxis = i;
        group = v;
        if (rows <= 0 || rows > INT32_MAX || outer.back() % rows ||
            outer.back() / rows != extent(p.data, i))
          return false;
        break;
      }
      if (!group)
        return false;
    }
    for (auto v : pack->getOperands().drop_back()) {
      if (isa<ShapedType>(v.getType()))
        v = slice(v, "an");
      if (!index(v))
        return false;
      p.prefix.push_back(v);
    }
    if (valid)
      return slice(arg(read, 2), "an") == valid && literal(arg(read, 3));
    return always(arg(read, 2));
  }
  bool view(Operation *op, bool write) {
    unsigned base = write ? 2 : 1;
    if (!op || !layout(arg(op)) ||
        op->getNumOperands() != base + outer.size() ||
        op->getAttrOfType<StringAttr>("layout") !=
            std::string(outer.size(), 'i') + (write ? "a" : "na"))
      return false;
    auto dims = cast<MemRefType>(arg(op).getType()).getShape();
    if (dims.size() != outer.size() + 1)
      return false;
    for (auto [i, x] : llvm::enumerate(owners))
      if (extent(arg(op), i) != outer[i] ||
          !shared::panel::coord(arg(op, base + i), x, facts))
        return false;
    return true;
  }
  // Keep scalar arithmetic from the author, including the zero-mass
  // publication and any local reciprocal and denormal permissions.
  bool scalar(Value x, Value input = {}, bool row = false) {
    if (!x)
      return false;
    if (x == input || (row && x == origin && input != peakValue))
      return true;
    if (captured(x) || def(x, "kir.constant"))
      return x.getType().isF32();
    if (row && def(x, "kir.view_load")) {
      auto *load = x.getDefiningOp();
      if (!layout(arg(load)) || !isa<FloatType>(x.getType()))
        return false;
      auto view = shared::panel::rectangularView(load, owners, outer, facts);
      if (!view || view->shape.rows)
        return false;
      rowLoads[x] = std::move(*view);
      return true;
    }
    auto *op = def(x, "kir.map");
    return op && isMemoryEffectFree(op) &&
           llvm::all_of(op->getOperands(),
                        [&](Value a) { return scalar(a, input, row); });
  }
  bool findPeak(Value x, DenseSet<Value> &seen) {
    if (!x)
      return false;
    if (!seen.insert(x).second)
      return true;
    if (def(x, "kir.reduce")) {
      if (peakValue && x != peakValue)
        return false;
      peakValue = x;
      return true;
    }
    auto *op = def(x, "kir.map");
    return !op || llvm::all_of(op->getOperands(),
                               [&](Value a) { return findPeak(a, seen); });
  }
  // A sum of separately rounded dot products over a common member axis.
  // No concatenation of K dimensions: even (A@B + C@D) has a visible
  // rounding boundary between its two accumulations and the addition.
  using Rect = shared::panel::RectangularView;
  struct Term {
    Rect rows, keys;
    int64_t depth;
  };
  SmallVector<Term, 2> terms;
  Rect destination, payload, logs, centers, table;
  Value origin, peakValue, address;
  DenseMap<Value, Rect> rowLoads{};
  SmallVector<Operation *> transform;
  Value window;
  int64_t fixedRow = -1, partition = -1, rowGroup = 1;
  bool singleton = false;
  SmallVector<Value> bounds;
  SmallVector<int64_t> axes;
  SmallVector<Operation *> statistics;
  bool causal = false;
  bool dense() const { return !terms.empty(); }

  bool rectangular(Operation *op, Type type, Rect &view, bool vector = false) {
    if (!op || !layout(arg(op)) || getElementTypeOrSelf(arg(op)) != type)
      return false;
    auto result = shared::panel::rectangularView(op, owners, outer, facts);
    if (!result || !result->shape.rows)
      return false;
    if (vector ? result->shape.columns != 0
               : (!result->shape.columns || result->axes.back().lane != 1 ||
                  result->axes.back().owner >= 0))
      return false;
    view = std::move(*result);
    return true;
  }

  bool ordinal(Value x, int64_t extent) const {
    auto *d = def(arg(def(x, "kir.indices")), "kir.domain");
    return d && number(arg(d)) == 0 && number(arg(d, 1)) == extent &&
           number(arg(d, 2)) == 1;
  }

  // A common table can index every term and the payload. Establish its
  // domain independently of the size of each backing matrix. Retain its
  // logical order, repetitions, and the exact predicate used for all of
  // the gathers, the maximum and the rounded weights.
  bool indexedRows(Operation *read, Type type, Rect &view) {
    auto *pair = def(arg(read, 1), "kir.pack");
    if (!pair || pair->getNumOperands() != 2 || !layout(arg(read)) ||
        getElementTypeOrSelf(arg(read)) != type ||
        cast<MemRefType>(arg(read).getType()).getRank() != 2 ||
        !literal(arg(read, 3)) || !valid || slice(arg(read, 2), "an") != valid)
      return false;
    Value pos = slice(arg(pair), "an");
    if (!address) {
      auto *castOp = map(pos, "cast");
      auto *load = def(arg(castOp), "kir.view_load");
      if (!load || !getElementTypeOrSelf(pos).isIndex() ||
          !rectangular(load, IntegerType::get(fn.getContext(), 32), table, true))
        return false;
      address = pos;
      members = arg(castOp);
      visited.insert(members);
      if (!index(pos) || !index(valid))
        return false;
    }
    view.data = arg(read);
    view.shape.rows = table.shape.rows;
    view.shape.columns = extent(view.data, 1);
    return pos == address && ordinal(slice(arg(pair, 1), "na"), view.shape.columns);
  }

  // Prove the contiguous interval on both sides of the score mask. The
  // ordinal of a split read must be the exact slice used by the payload.
  bool interval(Value predicate, Operation *read) {
    auto *both = map(predicate, "bit_and");
    auto upper = both ? arg(both) : predicate;
    auto *ge = map(upper, "ge");
    auto *le = map(upper, "le");
    if (!ge && !le)
      return false;
    Value r = ge ? arg(ge) : arg(le, 1);
    Value c = ge ? arg(ge, 1) : arg(le);
    if (both) {
      auto *lower = map(arg(both, 1), "ge");
      auto *offset = map(arg(lower, 1), "sub");
      auto *convert = map(arg(offset, 1), "cast");
      if (!lower || arg(lower) != c || !offset || arg(offset) != r ||
          !convert || !captured(arg(convert)) ||
          !arg(convert).getType().isInteger(32) || !arg(offset, 1).getType().isIndex())
        return false;
      window = arg(convert);
    }
    if (singleton) {
      auto *d = def(arg(def(slice(c, "na"), "kir.indices")), "kir.domain");
      auto *sliceDomain = def(read->getOperands().back(), "kir.slice_domain");
      fixedRow = number(r).value_or(-1);
      if (!window || fixedRow < 0 || fixedRow > INT32_MAX || !d || !sliceDomain ||
          number(arg(d, 2)) != 1 || arg(d) != arg(sliceDomain, 1) ||
          arg(d, 1) != arg(sliceDomain, 2))
        return false;
      for (auto a : payload.axes)
        if (a.lane == 0)
          partition = a.owner;
      if (partition < 0)
        return false;
    } else if (!ordinal(slice(r, "an"), destination.shape.rows) ||
               !ordinal(slice(c, "na"), staticCount))
      return false;
    causal = true;
    return true;
  }
  // Promote the owner coordinate shared by all quotient reads to the
  // row of a local panel. Invariant axes stay fixed; other occurrences
  // must be invertible in the new group and local row.
  bool groupRows() {
    if (partition < 0 || !rowLoads.empty())
      return false;
    for (auto [i, a] : llvm::enumerate(payload.axes)) {
      if (a.owner < 0 || a.owner == partition || a.divisor <= 1 || a.lane >= 0)
        continue;
      int64_t owner = a.owner;
      rowGroup = a.divisor;
      auto promote = [&](Rect &v, bool isRow) {
        bool seen = false;
        for (auto &coord : v.axes) {
          if (coord.owner != owner) {
            if (isRow && coord.lane == 0) {
              if (coord.width != 1 || coord.owner >= 0)
                return false;
              coord.lane = -1;
            }
            continue;
          }
          if (coord.lane >= 0 || coord.divisor != (isRow ? 1 : rowGroup))
            return false;
          coord.divisor = 1;
          if (isRow) {
            coord.lane = 0;
            coord.width = rowGroup;
          }
          seen = true;
        }
        if (isRow)
          v.shape.rows = rowGroup;
        return seen || !isRow;
      };
      if (!promote(destination, true) || !promote(payload, false) ||
          (logs.data && !promote(logs, true)))
        return false;
      for (auto &term : terms)
        if (!promote(term.rows, true) || !promote(term.keys, false))
          return false;
      bounds[owner] = payload.data;
      axes[owner] = i;
      return true;
    }
    return false;
  }

  bool panelSources(Value score, Operation *weighted, Value predicate,
                    Type type, const RowMachine &machine) {
    if (!machine.vectorPrivateTransfers || machine.panelProduct.empty() ||
        bounds.size() != outer.size())
      return false;
    if (auto *read = def(arg(weighted, 1), "kir.gather")) {
      if (!indexedRows(read, type, payload))
        return false;
    } else if (!rectangular(def(arg(weighted, 1), "kir.view_load"), type, payload))
      return false;
    auto dims = destination.shape;
    staticCount = payload.shape.rows;
    columns = payload.shape.columns;
    if (columns != dims.columns || columns > 4096)
      return false;
    if (predicate && !table.data && !interval(predicate, def(arg(weighted, 1), "kir.view_load")))
      return false;
    for (auto *publicationLog : statistics) {
      if (arg(publicationLog, 1) == origin) {
        if (centers.data ||
            !rectangular(publicationLog, Float32Type::get(fn.getContext()), centers, true) ||
            centers.shape.rows != dims.rows)
          return false;
        continue;
      }
      auto expr = arg(publicationLog, 1);
      if (singleton) {
        auto *extract = def(expr, "kir.slice");
        if (!extract || extract->getAttrOfType<StringAttr>("layout") != "i" ||
            number(arg(extract, 1)) != 0 || logs.data ||
            !layout(arg(publicationLog)) || !getElementTypeOrSelf(arg(publicationLog)).isF32())
          return false;
        auto v = shared::panel::rectangularView(publicationLog, owners, outer, facts);
        if (!v || v->shape.rows)
          return false;
        logs = std::move(*v);
        expr = arg(extract);
      } else if (logs.data ||
                 !rectangular(publicationLog, Float32Type::get(fn.getContext()), logs, true) ||
                 logs.shape.rows != dims.rows)
        return false;
      auto *add = map(expr, "add");
      auto *log = map(arg(add, 1), "log2");
      if (!add || !log || arg(add) != origin ||
          arg(log) != sum->getResult(0) || add->hasAttr("denormal-fp-math") ||
          log->hasAttr("denormal-fp-math") || log->hasAttr("fastmath"))
        return false;
    }
    // Preserve all elementwise steps and their order. Never move a
    // nonlinear operation across a sum of contractions.
    while (auto *op = def(score, "kir.map")) {
      if (map(score, "add"))
        break;
      if (op->hasAttr("denormal-fp-math") || op->hasAttr("fastmath") ||
          !getElementTypeOrSelf(score).isF32() || !machine.uniformPanelMath ||
          !(map(score, "tanh") ||
            ((map(score, "mul") || map(score, "sub") || map(score, "fdiv")) &&
             scalar(arg(op, 1)) && arg(op, 1).getType().isF32())))
        return false;
      transform.push_back(op);
      score = arg(op);
    }
    if (!map(score, "add") && !window && rowLoads.empty())
      return false;
    SmallVector<Value> dots;
    while (auto *plus = map(score, "add")) {
      if (plus->hasAttr("denormal-fp-math") || plus->hasAttr("fastmath"))
        return false;
      dots.push_back(arg(plus, 1));
      score = arg(plus);
    }
    dots.push_back(score);
    int64_t features = 0;
    for (Value value : llvm::reverse(dots)) {
      auto *op = def(value, "kir.tensor_contract");
      auto *tr = def(arg(op, 1), "kir.transpose");
      auto perm = tr ? tr->getAttrOfType<DenseI64ArrayAttr>("axes")
                     : DenseI64ArrayAttr{};
      Term term;
      if (!matrix(op) || !perm || perm.asArrayRef() != ArrayRef<int64_t>{1, 0} ||
          !rectangular(def(arg(op), "kir.view_load"), type, term.rows) ||
          !(table.data ? indexedRows(def(arg(tr), "kir.gather"), type, term.keys)
                       : rectangular(def(arg(tr), "kir.view_load"), type, term.keys)) ||
          term.rows.shape.rows != dims.rows || term.keys.shape.rows != staticCount ||
          term.rows.shape.columns != term.keys.shape.columns)
        return false;
      term.depth = term.rows.shape.columns;
      if (term.depth > 4096)
        return false;
      features += term.depth;
      depth = std::max(depth, term.depth);
      terms.push_back(std::move(term));
    }
    query = terms.front().rows.data;
    if (singleton && (!groupRows() || centers.data))
      return false;
    dims = destination.shape;
    auto budget = (machine.ownerStackBytes ? machine.ownerStackBytes : 1 << 20) / 4;
    if (machine.l2CacheBytes)
      budget = std::min<int64_t>(budget, machine.l2CacheBytes / 8);
    // Query slabs remain live while the two ordered sweeps reuse the
    // same K/V packing buffers. Prefer caching the entire FP32 score row.
    for (bool complete : {true, false})
      for (int64_t m : {64, 32, 16, 8, 4, 2, 1}) {
        if (dims.rows % m || (singleton && m != rowGroup))
          continue;
        for (int64_t n : {64, 32, 16}) {
          if (!table.data && staticCount % n)
            continue;
          auto live = m * (features + columns + 3 * n + 2) +
                      n * (depth + std::max(depth, columns)) +
                      (table.data ? staticCount : 0);
          auto padded = int64_t(llvm::alignTo(staticCount, n));
          if (live > budget || (complete && live + m * padded > budget))
            continue;
          rows = m;
          width = n;
          capacity = std::min<int64_t>(padded, (budget - live) / m / n * n);
          return true;
        }
      }
    return false;
  }

  bool match(const RowMachine &machine) {
    if (!fn->hasAttr("kir.structured") || fn->hasAttr("kir.strict_numerics") ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    Block *scope = &fn.front();
    Operation *publication = nullptr;
    while (!publication) {
      Operation *loop = nullptr;
      for (auto &op : scope->without_terminator()) {
        auto k = name(&op);
        if (!loop && !publication && k == "kir.forall")
          loop = &op;
        else if (!loop && k == "kir.view_store") {
          if (getElementTypeOrSelf(arg(&op)).isF32() && statistics.size() < 2)
            statistics.push_back(&op);
          else if (!publication)
            publication = &op;
          else
            return false;
        }
        else if (k != "kir.view_load" && k != "kir.gather" &&
                 ((op.getNumRegions() && k != "kir.reduce") ||
                  !isMemoryEffectFree(&op)))
          return false;
      }
      if (publication)
        break;
      if (!statistics.empty())
        return false;
      auto *dom = def(arg(loop), "kir.domain");
      if (!dom || loop->getNumOperands() != 1 || number(arg(dom)) != 0 ||
          number(arg(dom, 2)) != 1)
        return false;
      auto n = number(arg(dom, 1)).value_or(0);
      if (n <= 0 || n > INT32_MAX)
        return false;
      if (auto axis = dom->getAttrOfType<DenseI64ArrayAttr>("kir.bound_axis");
          axis && axis.size() == 2 && axis[0] >= 0 &&
          size_t(axis[0]) < facts.arguments.size() && axis[1] >= 0) {
        Value ref = fn.getArgument(axis[0]);
        if (auto *shape = facts.shapeOf(ref);
            shape && size_t(axis[1]) < shape->size() && extent(ref, axis[1]) == n) {
          axes.push_back(axis[1]);
          bounds.push_back(ref);
        }
      }
      outer.push_back(n);
      scope = &loop->getRegion(0).front();
      owners.push_back(scope->getArgument(0));
    }
    if (owners.empty())
      return false;
    dst = arg(publication);
    auto type = getElementTypeOrSelf(dst);
    if (!type.isF16() && !type.isBF16())
      return false;
    Value result = arg(map(arg(publication, 1), "cast"));
    auto *out = def(result, "kir.slice");
    if (out && !statistics.empty()) {
      if (out->getAttrOfType<StringAttr>("layout") != "ia" ||
          number(arg(out, 1)) != 0 || !rectangular(publication, type, destination, true) ||
          destination.axes.back().lane != 0 || destination.axes.back().owner >= 0)
        return false;
      singleton = true;
      destination.axes.back().lane = 1;
      destination.shape = {1, destination.shape.rows};
      result = arg(out);
    } else if (out) {
      if (!statistics.empty() || !view(publication, true) ||
          out->getAttrOfType<StringAttr>("layout") != "ia" ||
          number(arg(out, 1)) != 0)
        return false;
      result = arg(out);
    } else if (!rectangular(publication, type, destination))
      return false;
    auto *publish = map(result, "mul");
    auto *weighted = def(arg(publish), "kir.tensor_contract");
    if (!matrix(weighted) || publish->hasAttr("denormal-fp-math"))
      return false;
    normalizer = slice(arg(publish, 1), "an");
    auto *round = map(arg(weighted), "cast");
    if (!round || getElementTypeOrSelf(arg(weighted)) != type)
      return false;
    auto weight = arg(round);
    for (auto *u : weight.getUsers())
      if (name(u) == "kir.reduce" && reduction(u, "add"))
        sum = u;
    if (!sum || !normalizer || !getElementTypeOrSelf(normalizer).isF32())
      return false;
    bool broadcast = (out && !singleton) || def(arg(weighted, 1), "kir.gather");
    if (auto *select = map(weight, "select")) {
      valid = broadcast ? slice(arg(select), "na") : arg(select);
      if (!valid || !literal(arg(select, 2)))
        return false;
      weight = arg(select, 1);
    }
    exponent = map(weight, "exp2");
    auto *sub = map(arg(exponent), "sub");
    origin = slice(arg(sub, 1), "an");
    DenseSet<Value> seen;
    if (!findPeak(origin, seen))
      return false;
    auto *peak = def(peakValue, "kir.reduce");
    if (!sub || sub->hasAttr("denormal-fp-math") ||
        !reduction(peak, "maximum_num", true) || !scalar(origin, peakValue, true) ||
        !scalar(normalizer, sum->getResult(0), true))
      return false;
    auto score = arg(sub);
    if (valid) {
      auto *mask = map(arg(peak), "select");
      if (!mask || (broadcast ? slice(arg(mask), "na") : arg(mask)) != valid ||
          arg(mask, 1) != score ||
          !literal(arg(mask, 2), true))
        return false;
    } else if (arg(peak) != score)
      return false;
    auto *times = map(score, "mul");
    auto *dot = def(arg(times), "kir.tensor_contract");
    if (!times || times->hasAttr("denormal-fp-math") ||
        !scalar(scale = arg(times, 1)) || !scale.getType().isF32())
      return false;
    if (!out || singleton) {
      if (!panelSources(arg(times), weighted, valid, type, machine))
        return false;
      DenseSet<int64_t> writes;
      for (Value view : {dst, logs.data, centers.data}) {
        if (!view)
          continue;
        auto *meta = facts.arguments[cast<BlockArgument>(view).getArgNumber()].getAsObject();
        auto group = meta->getInteger("alias_group");
        if (!group || *group < 0 || !writes.insert(*group).second)
          return false;
      }
      for (auto x : fn.getArguments()) {
        if (!isa<MemRefType>(x.getType()) || x == dst || x == logs.data || x == centers.data)
          continue;
        auto *meta = facts.arguments[x.getArgNumber()].getAsObject();
        auto group = meta ? meta->getInteger("alias_group") : std::nullopt;
        if (!group || *group < 0 || writes.contains(*group))
          return false;
      }
      return true;
    }
    if (!matrix(dot) || origin != peakValue || !rowLoads.empty())
      return false;
    auto *transpose = def(arg(dot, 1), "kir.transpose");
    auto axes = transpose ? transpose->getAttrOfType<DenseI64ArrayAttr>("axes")
                          : DenseI64ArrayAttr{};
    auto *q = def(arg(dot), "kir.view_load");
    if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{1, 0} ||
        !view(q, false) || getElementTypeOrSelf(arg(q)) != type)
      return false;
    query = arg(q);
    depth = extent(query, outer.size());
    columns = extent(dst, outer.size());
    if (!panel(def(arg(transpose), "kir.gather"), keys, depth, type) ||
        !panel(def(arg(weighted, 1), "kir.gather"), values, columns, type) ||
        !members || (valid && !index(valid)))
      return false;
    auto *entry =
        facts.arguments[cast<BlockArgument>(dst).getArgNumber()].getAsObject();
    auto id = entry->getInteger("alias_group");
    if (!id || *id < 0)
      return false;
    for (auto x : fn.getArguments()) {
      if (x == dst || !isa<MemRefType>(x.getType()))
        continue;
      auto *meta = facts.arguments[x.getArgNumber()].getAsObject();
      auto a = meta ? meta->getInteger("alias_group") : std::nullopt;
      if (!a || *a < 0 || *a == *id)
        return false;
    }
    staticCount = number(count).value_or(0);
    if ((valid && !staticCount) || staticCount < 0 || staticCount > INT32_MAX)
      return false;
    // The optional prefix cache only avoids recomputing scores. Its size
    // never bounds the logical interval, including on long dynamic rows.
    int64_t budget =
        (machine.ownerStackBytes ? machine.ownerStackBytes : 1 << 20) / 4;
    if (machine.l2CacheBytes)
      budget = std::min(budget, machine.l2CacheBytes / 8);
    if (rows > budget || depth > budget || columns > budget)
      return false;
    for (width = 32; width >= 4; width /= 2) {
      auto live = rows * (depth + columns + 2 * width + 2) +
                  width * (depth + std::max(depth, columns)) +
                  (valid ? staticCount : 0);
      if (live > budget)
        continue;
      capacity = (budget - live) / rows / width * width;
      if (staticCount)
        capacity =
            std::min<int64_t>(capacity, llvm::alignTo(staticCount, width));
      return true;
    }
    return false;
  }
};

struct Owner {
  IndexedMoment &p;
  OpBuilder b;
  Location loc;
  Type type;
  bool packetTransfers;
  Value zero, one, blank, minusInf, group, start, limit, factor;
  Value firstBlock, offset, radius;
  SmallVector<Value> parameters;
  Value query, packed, transposed, weights, work, output, peak, mass, locations,
      cache;
  SmallVector<Value> prefix;
  IRMapping common;
  Owner(IndexedMoment &p, const RowMachine &machine)
      : p(p), b(&p.fn.front().front()), loc(p.fn.getLoc()),
        type(getElementTypeOrSelf(p.query)),
        packetTransfers(machine.vectorPrivateTransfers) {}
  Value idx(int64_t x) { return b.create<arith::ConstantIndexOp>(loc, x); }
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value times(Value a, int64_t n) {
    return b.create<arith::MulIOp>(loc, a, idx(n));
  }
  Value alloc(int64_t n, Type t = {}) {
    return b.create<memref::AllocaOp>(
        loc, MemRefType::get({n}, t ? t : b.getF32Type()));
  }
  Value load(Value a, Value i) {
    return b.create<memref::LoadOp>(loc, a, ValueRange{i});
  }
  void store(Value a, Value i, Value x) {
    b.create<memref::StoreOp>(loc, x, a, ValueRange{i});
  }
  Value widen(Value v) {
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), v);
  }
  Value round(Value v) { return b.create<arith::TruncFOp>(loc, type, v); }
  Value castIndex(Value v) {
    if (v.getType().isIndex())
      return v;
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  }
  Value lt(Value a, Value c) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, a, c);
  }
  void loop(int64_t n, llvm::function_ref<void(Value)> f, bool vector = false) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(n), one);
    if (vector && packetTransfers)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    f(l.getInductionVar());
  }
  Value fold(Value n, Value init, llvm::function_ref<Value(Value, Value)> f) {
    auto l = b.create<scf::ForOp>(loc, zero, n, one, ValueRange{init});
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    auto next = f(l.getInductionVar(), l.getRegionIterArgs().front());
    b.create<scf::YieldOp>(loc, next);
    return l.getResult(0);
  }
  void branch(Value condition, llvm::function_ref<void()> emit,
              llvm::function_ref<void()> other = nullptr) {
    auto op = b.create<scf::IfOp>(loc, condition, bool(other));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(op.thenBlock());
    emit();
    if (other) {
      b.setInsertionPointToStart(op.elseBlock());
      other();
    }
  }
  // Project the original index DAG at a logical member. Owner-only terms
  // are computed once, including the dynamic limit and table origins.
  IRMapping project(Value member = {}) {
    auto bound = common;
    DenseSet<Value> nonnegative;
    nonnegative.insert(prefix.begin(), prefix.end());
    if (group)
      nonnegative.insert(group);
    if (member) {
      if (p.table.data) {
        auto at = position(p.table, member);
        bound.map(p.members, b.create<memref::LoadOp>(loc, p.table.data, at).getResult());
      } else
        bound.map(p.members, member);
      nonnegative.insert(member);
    }
    for (auto x : p.projection) {
      if (bound.contains(x) || (!member && isa<RankedTensorType>(x.getType())))
        continue;
      auto *op = x.getDefiningOp();
      auto tag = name(op);
      Value y;
      if (tag == "kir.constant") {
        y = b.create<arith::ConstantOp>(loc,
                                        op->getAttrOfType<TypedAttr>("value"));
      } else if (tag == "kir.gather" || tag == "kir.view_load") {
        SmallVector<Value> at;
        if (tag == "kir.view_load") {
          for (auto a : op->getOperands().drop_front())
            at.push_back(castIndex(bound.lookup(a)));
        } else if (auto *pack = def(arg(op, 1), "kir.pack")) {
          for (auto a : pack->getOperands())
            at.push_back(castIndex(bound.lookup(a)));
        } else
          at.push_back(castIndex(bound.lookup(arg(op, 1))));
        y = b.create<memref::LoadOp>(loc, arg(op), at);
      } else {
        auto code = op->getAttrOfType<StringAttr>("opcode").getValue();
        auto ty = getElementTypeOrSelf(x);
        auto args = llvm::map_to_vector(
            op->getOperands(), [&](Value a) { return bound.lookup(a); });
        if (code == "cast" && ty.isIndex())
          y = castIndex(args.front());
        else
          y = kir::projectIndex(b, loc, code, ty, args, nonnegative);
        if (!y) {
          y = b.clone(*op, bound)->getResult(0);
          y.setType(ty);
          continue;
        }
      }
      bound.map(x, y);
    }
    return bound;
  }
  Value scalar(Value x, Value sum = {}, Value maximum = {}) {
    if (x == p.sum->getResult(0))
      return sum;
    if (sum && x == p.origin)
      return maximum;
    if (x == p.peakValue)
      return maximum;
    if (isa<BlockArgument>(x))
      return x;
    auto *op = x.getDefiningOp();
    if (auto read = p.rowLoads.find(x); read != p.rowLoads.end())
      return b.create<memref::LoadOp>(loc, read->second.data, position(read->second, zero));
    if (name(op) == "kir.constant")
      return b.create<arith::ConstantOp>(loc,
                                         op->getAttrOfType<TypedAttr>("value"));
    IRMapping bindings;
    for (auto a : op->getOperands())
      bindings.map(a, scalar(a, sum, maximum));
    auto value = b.clone(*op, bindings)->getResult(0);
    value.setType(getElementTypeOrSelf(x));
    return value;
  }
  // Stable compaction removes only simultaneous identities: -inf for
  // maximum_num and +0 for both the sum and the zero-filled contraction.
  // Repeated logical members are retained, in increasing logical order.
  Value compact(Value count) {
    if (!locations)
      return count;
    return fold(count, zero, [&](Value i, Value n) -> Value {
      auto valid = project(i).lookup(p.valid);
      branch(valid, [&] {
        store(locations, n,
              b.create<arith::IndexCastOp>(loc, b.getI32Type(), i));
      });
      return b.create<arith::SelectOp>(loc, valid, add(n, one), n);
    });
  }
  void row(Value dst, Value i, int64_t n, Value data, SmallVector<Value> at) {
    auto base = times(i, n);
    loop(
        n,
        [&](Value j) {
          at.push_back(j);
          store(dst, add(base, j),
                widen(b.create<memref::LoadOp>(loc, data, at)));
        },
        true);
  }
  void pack(Panel &panel, Value first, Value length, int64_t width) {
    loop(p.width, [&](Value j) {
      branch(
          lt(j, length),
          [&] {
            auto pos = add(first, j);
            auto mapped =
                project(locations ? castIndex(load(locations, pos)) : pos);
            auto at = llvm::map_to_vector(panel.prefix, [&](Value x) {
              return castIndex(mapped.lookup(x));
            });
            row(packed, j, width, panel.data, at);
          },
          [&] {
            auto base = times(j, width);
            loop(
                width, [&](Value d) { store(packed, add(base, d), blank); },
                true);
          });
    });
  }
  using Rect = IndexedMoment::Rect;
  SmallVector<Value> queryTiles;
  Value extra;

  SmallVector<Value> position(const Rect &view, Value ordinal) {
    SmallVector<Value> indices;
    for (auto axis : view.axes) {
      if (axis.lane == 1)
        continue; // Contiguous feature axis belongs to the packet loop.
      Value i;
      if (axis.owner >= 0) {
        i = prefix[axis.owner];
        if (axis.divisor != 1)
          i = b.create<arith::DivUIOp>(loc, i, idx(axis.divisor));
        if (axis.lane == 0)
          i = add(times(i, axis.width), ordinal);
      } else
        i = axis.lane == 0 ? ordinal : idx(axis.offset);
      indices.push_back(i);
    }
    return indices;
  }

  void rows(const Rect &view, Value to, Value first, int64_t count) {
    loop(count, [&](Value i) {
      row(to, i, view.shape.columns, view.data, position(view, add(first, i)));
    });
  }

  void readRows(const Rect &view, Value first, Value length) {
    if (p.table.data) {
      Panel tableRows{view.data, {p.address}};
      pack(tableRows, first, length, view.shape.columns);
    } else
      rows(view, packed, first, p.width);
  }

  void combinedScores(Value first, Value length) {
    for (auto [j, term] : llvm::enumerate(p.terms)) {
      readRows(term.keys, first, length);
      transpose(term.depth);
      b.create<PanelMatmul>(loc, queryTiles[j], transposed, j ? extra : work,
                            p.rows, p.width, term.depth, false, false, false);
      if (j)
        loop(p.rows * p.width, [&](Value at) {
          store(work, at, b.create<arith::AddFOp>(loc, load(work, at), load(extra, at)));
        }, true);
    }
  }
  // A zero coefficient does not remove a NaN or infinity from the source
  // value product. Skip whole suffix panels only after a per-plane check.
  Value finiteValues() {
    auto yes = b.create<arith::ConstantIntOp>(loc, 1, 1);
    return fold(idx(p.staticCount), yes, [&](Value i, Value good) {
      auto where = position(p.payload, i);
      return fold(idx(p.columns), good, [&](Value j, Value valid) -> Value {
        where.push_back(j);
        Value a = widen(b.create<memref::LoadOp>(loc, p.payload.data, where));
        Value test = b.create<arith::SubFOp>(loc, a, a);
        Value finite = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                              test, blank);
        return b.create<arith::AndIOp>(loc, valid, finite);
      });
    });
  }
  Value coordinate(Value i) {
    return p.fixedRow >= 0 ? idx(p.fixedRow) : add(start, i);
  }
  std::pair<Value, Value> live(Value i, Value first, Value length) {
    if (!p.causal)
      return {zero, length};
    Value row = coordinate(i);
    auto local = [&](Value n, Value max) -> Value {
      Value diff = b.create<arith::SubIOp>(loc, n, add(offset, first));
      auto positive = b.create<arith::MaxSIOp>(loc, zero, diff);
      return b.create<arith::MinSIOp>(loc, positive, max);
    };
    auto hi = local(add(row, one), length);
    auto lo = radius ? local(b.create<arith::SubIOp>(loc, row, radius), hi) : zero;
    return {lo, hi};
  }

  void affineBody() {
    auto space = b.create<OrderedOwnerSpace>(loc, p.bounds, p.axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(p.columns));
    space->setAttr("cpu.score_terms", b.getI64IntegerAttr(p.terms.size()));
    if (p.table.data)
      space->setAttr("cpu.indexed_rows", b.getUnitAttr());
    if (p.window)
      space->setAttr("cpu.bounded_rows", b.getI64IntegerAttr(p.rowGroup));
    auto &body = space.getBody().emplaceBlock();
    for (size_t i = 0; i < p.axes.size(); ++i)
      prefix.push_back(body.addArgument(b.getIndexType(), loc));
    b.setInsertionPointToStart(&body);
    for (auto &term : p.terms)
      queryTiles.push_back(alloc(p.rows * term.depth));
    extra = alloc(p.rows * p.width);
    buffers();
    factor = scalar(p.scale);
    for (auto *op : llvm::reverse(p.transform))
      parameters.push_back(op->getNumOperands() > 1 ? scalar(arg(op, 1)) : Value{});
    offset = p.partition >= 0 ? times(prefix[p.partition], p.staticCount) : zero;
    if (p.window)
      radius = castIndex(p.window);
    Value full = idx(p.staticCount);
    if (p.table.data) {
      for (auto [logical, physical] : llvm::zip_equal(p.owners, prefix))
        common.map(logical, physical);
      common = project();
      full = compact(full);
    }
    Value finite = p.causal ? finiteValues() : Value{};
    auto n = p.destination.shape.rows;
    auto tasks = b.create<scf::ForOp>(loc, zero, idx(n), idx(p.rows));
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(tasks.getBody());
      start = tasks.getInductionVar();
      limit = full;
      firstBlock = zero;
      if (p.causal) {
        auto [lo, unused] = live(zero, zero, full);
        auto [ignored, end] = live(idx(p.rows - 1), zero, full);
        Value rounded = times(b.create<arith::DivUIOp>(
            loc, add(end, idx(p.width - 1)), idx(p.width)), p.width);
        auto clip = b.create<arith::MinSIOp>(loc, full, rounded);
        limit = b.create<arith::SelectOp>(loc, finite, clip, full);
        if (radius) {
          auto floor = times(b.create<arith::DivUIOp>(loc, lo, idx(p.width)), p.width);
          firstBlock = b.create<arith::SelectOp>(loc, finite, floor, zero);
        }
      }
      for (auto [i, term] : llvm::enumerate(p.terms))
        rows(term.rows, queryTiles[i], start, p.rows);
      loop(p.rows, [&](Value i) {
        store(peak, i, minusInf);
        store(mass, i, blank);
      });
      loop(p.rows * p.columns, [&](Value i) { store(output, i, blank); }, true);
      sweep(false);
      if (p.origin != p.peakValue)
        loop(p.rows, [&](Value i) {
          store(peak, i, scalar(p.origin, {}, load(peak, i)));
        });
      sweep(true);
      loop(p.rows, [&](Value i) {
        auto total = load(mass, i);
        auto inverse = scalar(p.normalizer, total, load(peak, i));
        // A promoted singleton group is exactly one complete tile.
        // Expose owner * group + lane to the ownership verifier.
        auto ordinal = p.singleton ? i : add(start, i);
        auto at = position(p.destination, ordinal);
        if (p.centers.data)
          b.create<memref::StoreOp>(loc, load(peak, i), p.centers.data,
                                   position(p.centers, ordinal));
        if (p.logs.data) {
          auto log = b.create<math::Log2Op>(loc, total);
          auto sum = b.create<arith::AddFOp>(loc, load(peak, i), log);
          b.create<memref::StoreOp>(loc, sum, p.logs.data, position(p.logs, ordinal));
        }
        auto base = times(i, p.columns);
        loop(p.columns, [&](Value j) {
          auto y = b.create<arith::MulFOp>(loc, load(output, add(base, j)), inverse);
          at.push_back(j);
          b.create<memref::StoreOp>(loc, round(y), p.dst, at);
        }, true);
      });
    }
    b.create<end>(loc);
  }

  void buffers() {
    packed = alloc(p.width * std::max(p.depth, p.columns));
    transposed = alloc(p.width * p.depth);
    weights = alloc(p.rows * p.width);
    work = alloc(p.rows * p.width);
    output = alloc(p.rows * p.columns);
    peak = alloc(p.rows);
    mass = alloc(p.rows);
    if (p.capacity)
      cache = alloc(p.capacity * p.rows);
    if ((!p.dense() && p.valid) || p.table.data)
      locations = alloc(p.staticCount, b.getI32Type());
    zero = idx(0);
    one = idx(1);
    blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    minusInf = b.create<arith::ConstantOp>(
        loc, b.getF32FloatAttr(-std::numeric_limits<float>::infinity()));
  }
  void transpose(int64_t depth) {
    auto sweep = b.create<scf::ForOp>(loc, zero, idx(p.width), one);
    if (packetTransfers)
      sweep->setAttr("cpu.transpose_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(sweep.getBody());
    auto j = sweep.getInductionVar();
    loop(depth, [&](Value d) {
      store(transposed, add(times(d, p.width), j),
            load(packed, add(times(j, depth), d)));
    });
  }
  void scores(Value first, Value length) {
    if (p.dense())
      combinedScores(first, length);
    else {
      pack(p.keys, first, length, p.depth);
      transpose(p.depth);
      b.create<PanelMatmul>(loc, query, transposed, work, p.rows, p.width,
                            p.depth, false, false, false);
    }
    loop(
        p.rows * p.width,
        [&](Value at) {
          Value x = load(work, at);
          for (auto [op, a] : llvm::zip_equal(llvm::reverse(p.transform), parameters)) {
            auto code = op->getAttrOfType<StringAttr>("opcode");
            if (code == "tanh")
              x = b.create<math::TanhOp>(loc, x);
            else if (code == "fdiv")
              x = b.create<arith::DivFOp>(loc, x, a);
            else if (code == "sub")
              x = b.create<arith::SubFOp>(loc, x, a);
            else
              x = b.create<arith::MulFOp>(loc, x, a);
          }
          store(work, at, b.create<arith::MulFOp>(loc, x, factor));
        },
        true);
  }
  void sweep(bool centered) {
    OpBuilder::InsertionGuard guard(b);
    auto l = b.create<scf::ForOp>(loc, firstBlock ? firstBlock : zero, limit, idx(p.width));
    b.setInsertionPointToStart(l.getBody());
    auto first = l.getInductionVar();
    auto remaining = b.create<arith::SubIOp>(loc, limit, first);
    Value length = b.create<arith::MinSIOp>(loc, remaining, idx(p.width));
    bool fits = p.staticCount && p.staticCount <= p.capacity;
    auto copy = [&](Value from, Value to, bool save) {
      auto base = times(first, p.rows);
      loop(
          p.rows * p.width,
          [&](Value i) {
            auto pos = add(base, i);
            store(to, save ? pos : i, load(from, save ? i : pos));
          },
          true);
    };
    if (!centered) {
      scores(first, length);
      if (cache) {
        auto save = [&] { copy(work, cache, true); };
        if (fits)
          save();
        else
          branch(lt(first, idx(p.capacity)), save);
      }
      loop(p.rows, [&](Value i) {
        auto base = times(i, p.width);
        auto [lo, hi] = live(i, first, length);
        Value size = b.create<arith::SubIOp>(loc, hi, lo);
        auto best =
            fold(size, load(peak, i), [&](Value j, Value prior) -> Value {
              return b.create<arith::MaxNumFOp>(loc, prior,
                                                load(work, add(base, add(lo, j))));
            });
        store(peak, i, best);
      });
      return;
    }
    if (!cache)
      scores(first, length);
    else if (fits)
      copy(cache, work, false);
    else
      branch(
          lt(first, idx(p.capacity)), [&] { copy(cache, work, false); },
          [&] { scores(first, length); });
    loop(p.rows, [&](Value i) {
      auto best = load(peak, i), base = times(i, p.width);
      loop(
          p.width,
          [&](Value j) {
            auto at = add(base, j);
            auto diff = b.create<arith::SubFOp>(loc, load(work, at), best);
            auto exp = b.create<math::Exp2Op>(
                loc, diff, kir::getFastMathFlags(p.exponent));
            if (auto mode = p.exponent->getAttr("denormal-fp-math"))
              exp->setAttr("denormal-fp-math", mode);
            store(work, at, exp);
          },
          true);
      auto [lo, hi] = live(i, first, length);
      Value active = b.create<arith::SubIOp>(loc, hi, lo);
      auto next =
          fold(active, load(mass, i), [&](Value j, Value prior) -> Value {
            return b.create<arith::AddFOp>(loc, prior,
                                           load(work, add(base, add(lo, j))));
          });
      store(mass, i, next);
      loop(p.width, [&](Value j) {
        auto at = add(base, j);
        auto rounded = widen(round(load(work, at)));
        if (p.dense() && !p.causal && !p.table.data)
          store(weights, at, rounded);
        else {
          Value valid = lt(j, hi);
          if (p.window)
            valid = b.create<arith::AndIOp>(loc, valid,
                b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, j, lo));
          store(weights, at,
                b.create<arith::SelectOp>(loc, valid, rounded, blank));
        }
      }, p.dense() && !p.causal && !p.table.data);
    });
    if (p.dense())
      readRows(p.payload, first, length);
    else
      pack(p.values, first, length, p.columns);
    b.create<PanelMatmul>(loc, weights, packed, output, p.rows, p.columns,
                          p.width, false, false, true);
  }
  void run() {
    auto &entry = p.fn.front();
    p.fn->setAttr(
        "kir.domain_arg",
        b.getI64IntegerAttr(cast<BlockArgument>(p.dst).getArgNumber()));
    if (p.dense()) {
      affineBody();
      finish(entry);
      return;
    }
    SmallVector<int64_t> axes;
    for (size_t i = 0; i + 1 < p.outer.size(); ++i)
      axes.push_back(i);
    SmallVector<Value> views(axes.size(), p.dst);
    axes.push_back(p.groupAxis);
    views.push_back(p.keys.data);
    auto space = b.create<OrderedOwnerSpace>(loc, views, axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(p.columns));
    auto &body = space.getBody().emplaceBlock();
    for (size_t i = 0; i + 1 < axes.size(); ++i) {
      prefix.push_back(body.addArgument(b.getIndexType(), loc));
      common.map(p.owners[i], prefix.back());
    }
    group = body.addArgument(b.getIndexType(), loc);
    common.map(p.group, group);
    b.setInsertionPointToStart(&body);
    query = alloc(p.rows * p.depth);
    buffers();
    start = times(group, p.rows);
    factor = scalar(p.scale);
    common = project();
    limit = compact(common.lookup(p.count));
    loop(p.rows, [&](Value i) {
      auto at = prefix;
      at.push_back(add(start, i));
      row(query, i, p.depth, p.query, at);
      store(peak, i, minusInf);
      store(mass, i, blank);
    });
    loop(p.rows * p.columns, [&](Value i) { store(output, i, blank); }, true);
    sweep(false);
    sweep(true);
    loop(p.rows, [&](Value i) {
      auto inverse = scalar(p.normalizer, load(mass, i), load(peak, i));
      auto base = times(i, p.columns);
      auto at = prefix;
      at.push_back(add(start, i));
      loop(
          p.columns,
          [&](Value j) {
            auto x = b.create<arith::MulFOp>(loc, load(output, add(base, j)),
                                             inverse);
            at.push_back(j);
            b.create<memref::StoreOp>(loc, round(x), p.dst, at);
          },
          true);
    });
    b.create<end>(loc);
    finish(entry);
  }
  void finish(Block &entry) {
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    p.fn->removeAttr("kir.structured");
  }
};
} // namespace
bool formIndexedMoments(func::FuncOp fn, const CallFacts &facts,
                        const RowMachine &machine) {
  IndexedMoment p{fn, facts};
  if (!p.match(machine))
    return false;
  Owner(p, machine).run();
  return true;
}
} // namespace intentdsl::cpu
