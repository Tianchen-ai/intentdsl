#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
using Shape = PanelSolve::Shape;
using panel::integer;
StringRef name(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef{};
}
StringRef code(Operation *op) {
  return name(op) == "kir.map"
             ? op->getAttrOfType<StringAttr>("opcode").getValue()
             : StringRef{};
}
Operation *map(Value x, StringRef opcode) {
  auto *op = x ? x.getDefiningOp() : nullptr;
  return code(op) == opcode ? op : nullptr;
}
Value arg(Operation *op, unsigned i = 0) {
  return op && op->getNumOperands() > i ? op->getOperand(i) : Value{};
}
Operation *slice(Value v, StringRef layout) {
  auto *op = v ? v.getDefiningOp() : nullptr;
  return name(op) == "kir.slice" &&
                 op->getAttrOfType<StringAttr>("layout") == layout
             ? op
             : nullptr;
}
bool zero(Value x) {
  auto *def = x ? x.getDefiningOp() : nullptr;
  if (name(def) != "kir.constant")
    return false;
  auto value = def->getAttrOfType<FloatAttr>("value");
  return value && value.getValue().isPosZero();
}
bool permitted(Operation *op) {
  using FM = arith::FastMathFlags;
  return kir::hasFastMath(op, FM::reassoc | FM::contract) &&
         !op->hasAttr("denormal-fp-math");
}

struct Analysis {
  const CallFacts &facts;
  explicit Analysis(const CallFacts &facts) : facts(facts) {}
  PanelSolve p;
  SmallVector<Value> owners;
  DenseSet<int64_t> reads, writes;
  DenseSet<Operation *> visited;
  bool products = false, tiled = false, contracted = false;

  // Only a complete partition may replace a (possibly clipped) domain
  // by a fixed local extent. In particular a ragged final slab must keep
  // the original bound and the corresponding reduction length.
  using Coord = PanelSolve::Coordinate;
  bool partition(Value lo, Value hi, Coord &out) {
    auto *mul = map(lo, "mul");
    if (!mul)
      return false;
    auto width = integer(arg(mul, 1), facts).value_or(0);
    auto it = llvm::find(owners, arg(mul));
    if (it == owners.end() || width < 1 || width > INT32_MAX)
      return false;
    auto owner = it - owners.begin();
    auto total = p.outer[owner] * width;
    if (auto *clip = map(hi, "minimum")) {
      if (integer(arg(clip, 1), facts) != total)
        return false;
      hi = arg(clip);
    }
    auto *end = map(hi, "add");
    if (!end || arg(end) != lo || integer(arg(end, 1), facts) != width)
      return false;
    out.owner = owner;
    out.width = width;
    return true;
  }

  int64_t localLength(Value hi) {
    if (auto n = integer(hi, facts))
      return *n;
    Coord chunk;
    auto *sub = map(hi, "sub");
    if (sub && partition(arg(sub, 1), arg(sub), chunk))
      return chunk.width;
    return 0;
  }

  bool domain(Value v, int64_t n, Coord &out) {
    auto *d = v.getDefiningOp();
    Value lo, hi;
    if (name(d) == "kir.domain" && integer(arg(d, 2), facts) == 1) {
      lo = arg(d);
      hi = arg(d, 1);
    } else if (name(d) == "kir.slice_domain" &&
               d->getAttrOfType<StringAttr>("bounds") == "lu" &&
               integer(arg(d), facts) == n) {
      lo = arg(d, 1);
      hi = arg(d, 2);
    } else
      return false;
    if (integer(lo, facts) == 0) {
      out.width = localLength(hi);
      return out.width == n;
    }
    if (!partition(lo, hi, out) || p.outer[out.owner] * out.width != n)
      return false;
    tiled = true;
    return true;
  }

  bool fixedIndex(Value index, int64_t n, Coord &out) {
    if (auto c = integer(index, facts)) {
      out.offset = *c;
      return *c >= 0 && *c < n;
    }
    Value v = index;
    if (auto *select = map(index, "select"))
      v = arg(select, 2);
    if (!panel::coord(index, v, facts))
      return false;
    if (auto *div = map(v, "floordiv")) {
      out.divisor = integer(arg(div, 1), facts).value_or(0);
      if (out.divisor < 1 || out.divisor > INT32_MAX)
        return false;
      v = arg(div);
    }
    auto it = llvm::find(owners, v);
    if (it == owners.end())
      return false;
    out.owner = it - owners.begin();
    return p.outer[out.owner] == n * out.divisor;
  }

  bool projectedView(Operation *op, bool store, Shape &s,
                     const llvm::json::Array &sizes, ValueRange ix) {
    auto layout = op->getAttrOfType<StringAttr>("layout");
    if (!layout || layout.size() != sizes.size())
      return false;
    auto &view = p.views[op];
    DenseSet<int64_t> distinct;
    int64_t lane = 0;
    for (auto [axis, kind] : llvm::enumerate(layout.getValue())) {
      int64_t n = sizes[axis].getAsInteger().value_or(0);
      if (n < 1 || n > INT32_MAX)
        return false;
      Coord coord;
      if (kind == 'a')
        coord.width = n;
      else {
        if (ix.empty())
          return false;
        auto x = ix.front();
        ix = ix.drop_front();
        if (kind == 'i') {
          if (!fixedIndex(x, n, coord))
            return false;
        } else if (kind != 'd' || !domain(x, n, coord))
          return false;
      }
      if (kind != 'i') {
        if (lane >= 2)
          return false;
        (lane ? s.columns : s.rows) = coord.width;
        coord.lane = lane++;
      }
      if (coord.owner >= 0 && coord.divisor == 1)
        distinct.insert(coord.owner);
      view.push_back(coord);
    }
    // Every parallel owner must be recovered from the output address.
    return ix.empty() && (!store || distinct.size() == owners.size());
  }
  int64_t lanes(Value x) {
    auto *def = x ? x.getDefiningOp() : nullptr;
    if (name(def) != "kir.indices")
      return 0;
    auto *d = arg(def).getDefiningOp();
    if (name(d) != "kir.domain" || integer(arg(d), facts) != 0 ||
        integer(arg(d, 2), facts) != 1)
      return 0;
    return products ? localLength(arg(d, 1))
                    : integer(arg(d, 1), facts).value_or(0);
  }
  bool sum(Operation *op) {
    if (!op || (name(op) != "kir.reduce" && name(op) != "kir.scan") ||
        !zero(arg(op, 1)) || op->getAttrOfType<IntegerAttr>("axis").getInt() ||
        !getElementTypeOrSelf(arg(op)).isF32())
      return false;
    auto &r = op->getRegion(0).front();
    if (r.getOperations().size() != 2 || code(&r.front()) != "add" ||
        !llvm::equal(r.front().getOperands(), r.getArguments()) ||
        !llvm::equal(r.back().getOperands(), r.front().getResults()))
      return false;
    p.reassociate &= permitted(&r.front());
    return true;
  }
  // Prove X starts at I and each iteration replaces exactly row r with
  // I[r,:] - sum_{j<r} L[r,j] X[j,:]. None of the identities depend on
  // the numerical magnitude of L or the expressions producing L.
  bool inverse(scf::ForOp l, Shape &shape) {
    if (l.getNumResults() != 1 || integer(l.getLowerBound(), facts) != 1 ||
        integer(l.getStep(), facts) != 1 ||
        !getElementTypeOrSelf(l.getResult(0)).isF32())
      return false;
    Value iv = l.getInductionVar(), state = l.getRegionIterArgs()[0];
    Value init = l.getInitArgs()[0];
    auto *diag = map(arg(map(init, "cast")), "eq");
    Value rows = arg(slice(arg(diag), "an"));
    auto n = lanes(rows);
    if (n < 1 || n > 128 || integer(l.getUpperBound(), facts) != n ||
        arg(slice(arg(diag, 1), "na")) != rows)
      return false;
    auto *select = map(l.getYieldedValues()[0], "select");
    auto *eq = map(arg(slice(arg(select), "an")), "eq");
    auto *sub = map(arg(select, 1), "sub");
    auto *basis = slice(arg(sub), "ia");
    if (arg(eq) != rows || arg(eq, 1) != iv || arg(select, 2) != state ||
        arg(basis) != init || !panel::coord(arg(basis, 1), iv, facts))
      return false;
    auto *reduce = arg(sub, 1).getDefiningOp();
    if (!sum(reduce) || name(reduce) != "kir.reduce")
      return false;
    auto *mul = map(arg(reduce), "mul");
    auto *prior = map(arg(slice(arg(mul), "an")), "select");
    auto *lt = map(arg(prior), "lt");
    auto *row = slice(arg(prior, 1), "ia");
    if (arg(mul, 1) != state || arg(lt) != rows || arg(lt, 1) != iv ||
        !zero(arg(prior, 2)) || !row || !panel::coord(arg(row, 1), iv, facts))
      return false;
    for (auto &op : l.getBody()->without_terminator()) {
      auto k = name(&op);
      if (&op != reduce && k != "kir.map" && k != "kir.dim" &&
          k != "kir.constant" && k != "kir.slice")
        return false;
    }
    Value a = arg(row);
    shape = {n, n};
    if (!getElementTypeOrSelf(a).isF32() || !visit(a) ||
        p.shapes.lookup(a) != shape)
      return false;
    p.reassociate &= permitted(sub) && permitted(mul);
    p.lower[l] = a;
    return true;
  }
  bool view(Operation *op, bool store, Shape &shape) {
    auto base = dyn_cast<BlockArgument>(arg(op));
    if (!base || base.getOwner() != &p.function.front())
      return false;
    auto *info = facts.arguments[base.getArgNumber()].getAsObject();
    if (!info)
      return false;
    auto *sizes = info->getArray("shape"), *strides = info->getArray("strides");
    auto group = info->getInteger("alias_group");
    auto rank = owners.size();
    auto indices = op->getOperands().drop_front(store ? 2 : 1);
    if (!sizes || !strides || !group || *group < 0 ||
        sizes->size() != strides->size())
      return false;
    if (!products && (indices.size() != rank ||
        (sizes->size() != rank && sizes->size() != rank + 2) ||
        op->getAttrOfType<StringAttr>("layout") !=
            std::string(rank, 'i') + std::string(sizes->size() - rank, 'a')))
      return false;
    int64_t pitch = 1;
    for (size_t i = sizes->size(); i-- > 0;) {
      auto n = (*sizes)[i].getAsInteger();
      if (!n || *n <= 0 || *n > INT32_MAX ||
          (*strides)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, *n, &pitch))
        return false;
      if (!products && i < rank &&
          (*n != p.outer[i] || !panel::coord(indices[i], owners[i], facts)))
        return false;
    }
    if (products) {
      if (!projectedView(op, store, shape, *sizes, indices) ||
          shape.rows > 256 || shape.columns > 256 || (store && !shape.columns))
        return false;
    } else if (rank != sizes->size())
      shape = {*(*sizes)[rank].getAsInteger(),
               *(*sizes)[rank + 1].getAsInteger()};
    if (store) {
      if (!writes.insert(*group).second)
        return false;
      if (!p.destination)
        p.destination = base;
    } else
      reads.insert(*group);
    return true;
  }
  bool visit(Value v) {
    if (p.shapes.count(v))
      return true;
    if (auto base = dyn_cast<BlockArgument>(v)) {
      if (base.getOwner() != &p.function.front() || !v.getType().isF32())
        return false;
      p.shapes[v] = {};
      return true;
    }
    auto *op = v.getDefiningOp();
    if (!op || op->getNumResults() != 1 || op->hasAttr("saturate") ||
        op->hasAttr("denormal-fp-math"))
      return false;
    auto k = name(op);
    Shape shape;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (products || !inverse(loop, shape))
        return false;
    } else if (k == "kir.view_load") {
      if (!view(op, false, shape))
        return false;
    } else if (k == "kir.gather") {
      auto win =
          PanelWindow::analyze(op, owners.front(), p.outer.front(),
                               ArrayRef<Value>(owners).drop_front(),
                               ArrayRef<int64_t>(p.outer).drop_front(), facts);
      Value fill = arg(op, 3);
      if (products || !win || !(zero(fill) || zero(arg(map(fill, "cast")))))
        return false;
      reads.insert(win->alias);
      p.windows[op] = *win;
      shape = {win->rows, win->columns};
    } else if (k == "kir.indices") {
      shape = {lanes(v), 0};
      if (!shape.rows)
        return false;
    } else if (k == "kir.constant") {
      if (!v.getType().isF32())
        return false;
    } else if (k == "kir.slice") {
      if (!visit(arg(op)))
        return false;
      auto src = p.shapes.lookup(arg(op));
      if (src.columns || !src.rows)
        return false;
      if (slice(v, "an"))
        shape = src;
      else if (slice(v, "na"))
        shape = {0, src.rows};
      else if (slice(v, "i")) {
        auto *add = map(arg(op, 1), "add");
        auto *dim = add ? arg(add).getDefiningOp() : nullptr;
        auto *neg = map(arg(add, 1), "negate");
        bool last = name(dim) == "kir.dim" && arg(dim) == arg(op) &&
                    dim->getAttrOfType<IntegerAttr>("axis").getInt() == 0;
        if ((!last && (!add || integer(arg(add), facts) != src.rows)) || !neg ||
            integer(arg(neg), facts) != 1)
          return false;
      } else
        return false;
    } else if (k == "kir.scan") {
      if (!sum(op) || !op->getAttrOfType<BoolAttr>("inclusive").getValue() ||
          op->getAttrOfType<BoolAttr>("reverse").getValue() || !visit(arg(op)))
        return false;
      shape = p.shapes.lookup(arg(op));
      if (!shape.rows || shape.columns)
        return false;
    } else if (k == "kir.transpose") {
      auto axes = op->getAttrOfType<DenseI64ArrayAttr>("axes");
      if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{1, 0} ||
          !visit(arg(op)))
        return false;
      auto a = p.shapes.lookup(arg(op));
      shape = {a.columns, a.rows};
    } else if (k == "kir.tensor_contract") {
      auto lhs = op->getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
      auto rhs = op->getAttrOfType<DenseI64ArrayAttr>("axes_rhs");
      auto type = getElementTypeOrSelf(arg(op));
      if (op->getNumOperands() != 2 || !lhs || !rhs ||
          lhs.asArrayRef() != ArrayRef<int64_t>{1} ||
          rhs.asArrayRef() != ArrayRef<int64_t>{0} ||
          !(type.isBF16() || type.isF16() || type.isF32()) ||
          type != getElementTypeOrSelf(arg(op, 1)) ||
          !getElementTypeOrSelf(v).isF32() || !visit(arg(op)) ||
          !visit(arg(op, 1)))
        return false;
      auto a = p.shapes.lookup(arg(op)), b = p.shapes.lookup(arg(op, 1));
      if (!a.rows || !b.columns || !a.columns || a.columns != b.rows)
        return false;
      shape = {a.rows, b.columns};
      contracted = true;
      p.sourceDot |= kir::requiresSourceDot(op, type);
    } else if (k == "kir.map") {
      auto tag = code(op);
      auto type = getElementTypeOrSelf(v);
      if (tag == "cast") {
        auto input = getElementTypeOrSelf(arg(op));
        if (!(products && type == input &&
              (type.isF16() || type.isBF16() || type.isF32())) &&
            !((type.isF32() && (input.isF16() || input.isBF16())) ||
              (input.isF32() && (type.isF16() || type.isBF16()))))
          return false;
      } else if (tag == "ge") {
        if (!getElementTypeOrSelf(arg(op)).isIndex())
          return false;
      } else if (products && tag == "mul" && (type.isF16() || type.isBF16())) {
        if (getElementTypeOrSelf(arg(op)) != type ||
            getElementTypeOrSelf(arg(op, 1)) != type)
          return false;
      } else if (!type.isF32() ||
                 (tag != "sub" && tag != "add" && tag != "mul" &&
                  tag != "exp" && tag != "select" && !(products && tag == "minimum")))
        return false;
      for (auto x : op->getOperands()) {
        if (!visit(x))
          return false;
        // Vector operands must use explicit singleton insertion before
        // broadcasting across matrices. A bare vector aligns on the right.
        if (products && isa<RankedTensorType>(v.getType()) &&
            cast<RankedTensorType>(v.getType()).getRank() == 2 &&
            isa<RankedTensorType>(x.getType()) &&
            cast<RankedTensorType>(x.getType()).getRank() == 1)
          return false;
        auto a = p.shapes.lookup(x);
        if ((a.rows && shape.rows && a.rows != shape.rows) ||
            (a.columns && shape.columns && a.columns != shape.columns))
          return false;
        shape = {std::max(a.rows, shape.rows),
                 std::max(a.columns, shape.columns)};
      }
    } else
      return false;
    if (shape.rows < 0 || shape.columns < 0 || shape.rows > 256 ||
        shape.columns > 256)
      return false;
    p.shapes[v] = shape;
    p.body.push_back(op);
    visited.insert(op);
    return true;
  }
  bool run(func::FuncOp fn) {
    p.function = fn;
    p.reassociate = !fn->hasAttr("kir.strict_numerics") &&
                    fn->getAttrOfType<StringAttr>("kir.fp_contract") == "on";
    Block *scope = &fn.front();
    while (true) {
      Operation *nest = nullptr;
      for (auto &op : scope->without_terminator())
        if (name(&op) == "kir.forall") {
          nest = &op;
          break;
        }
      if (!nest)
        break;
      for (Operation &op : scope->without_terminator())
        if (&op != nest && name(&op) != "kir.constant" &&
            name(&op) != "kir.dim" && name(&op) != "kir.domain" &&
            name(&op) != "kir.map")
          return false;
      auto *d = arg(nest).getDefiningOp();
      if (name(d) != "kir.domain" || integer(arg(d), facts) != 0 ||
          integer(arg(d, 2), facts) != 1)
        return false;
      auto n = integer(arg(d, 1), facts).value_or(0);
      if (n < 1 || n > INT32_MAX)
        return false;
      if (products) {
        auto bound = d->getAttrOfType<DenseI64ArrayAttr>("kir.bound_axis");
        if (!bound || bound.size() != 2 || bound[0] < 0 ||
            size_t(bound[0]) >= facts.arguments.size() || bound[1] < 0)
          return false;
        Value view = fn.getArgument(bound[0]);
        auto *shape = facts.shapeOf(view);
        if (!shape || size_t(bound[1]) >= shape->size() ||
            (*shape)[bound[1]].getAsInteger() != n)
          return false;
        p.domainViews.push_back(view);
        p.domainAxes.push_back(bound[1]);
      }
      p.outer.push_back(n);
      scope = &nest->getRegion(0).front();
      owners.push_back(scope->getArgument(0));
    }
    bool hasSolveLoop = !scope->getOps<scf::ForOp>().empty();
    if (owners.empty() || (products ? hasSolveLoop : !hasSolveLoop))
      return false;
    for (Operation &op : scope->without_terminator()) {
      if (name(&op) != "kir.view_store")
        continue;
      Shape shape;
      if (!view(&op, true, shape) || !visit(arg(&op, 1)) ||
          shape != p.shapes.lookup(arg(&op, 1)) ||
          getElementTypeOrSelf(arg(&op, 1)) != getElementTypeOrSelf(arg(&op)))
        return false;
      p.body.push_back(&op);
      visited.insert(&op);
    }
    for (auto &op : scope->without_terminator())
      if (!visited.contains(&op) && !isMemoryEffectFree(&op))
        return false;
    return (products ? tiled && contracted : !p.lower.empty()) && p.destination &&
           llvm::none_of(writes, [&](auto i) { return reads.contains(i); });
  }
};
} // namespace
std::optional<panel::RectangularView>
panel::rectangularView(Operation *op, ArrayRef<Value> owners,
                       ArrayRef<int64_t> extents, const CallFacts &facts) {
  bool store = name(op) == "kir.view_store";
  if ((!store && name(op) != "kir.view_load") ||
      owners.size() != extents.size() ||
      llvm::any_of(extents, [](auto n) { return n <= 0 || n > INT32_MAX; }))
    return {};
  auto *sizes = facts.shapeOf(arg(op));
  Analysis a(facts);
  a.owners.assign(owners.begin(), owners.end());
  a.p.outer.assign(extents.begin(), extents.end());
  PanelSolve::Shape shape;
  if (!sizes || !a.projectedView(op, store, shape, *sizes,
                                 op->getOperands().drop_front(store ? 2 : 1)))
    return {};
  return RectangularView{arg(op), shape, std::move(a.p.views[op])};
}
std::optional<PanelSolve> PanelSolve::analyze(func::FuncOp fn,
                                              const CallFacts &facts) {
  if (!fn->hasAttr("kir.structured") ||
      facts.arguments.size() != fn.getNumArguments())
    return {};
  Analysis a{facts};
  if (!a.run(fn))
    return {};
  return std::move(a.p);
}
std::optional<PanelSolve> PanelSolve::analyzeProducts(func::FuncOp fn,
                                                     const CallFacts &facts) {
  if (!fn->hasAttr("kir.structured") ||
      facts.arguments.size() != fn.getNumArguments())
    return {};
  Analysis a{facts};
  a.products = true;
  if (!a.run(fn))
    return {};
  return std::move(a.p);
}
} // namespace intentdsl::shared
