#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::shared {
using namespace mlir;
namespace panel {
StringRef kind(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef();
}
StringRef code(Operation *op) {
  if (kind(op) != "kir.map")
    return {};
  return op->getAttrOfType<StringAttr>("opcode").getValue();
}
std::optional<int64_t> integer(Value v, const CallFacts &facts) {
  auto *op = v.getDefiningOp();
  if (kind(op) == "kir.constant" || kind(op) == "arith.constant") {
    auto attr = op->getAttrOfType<IntegerAttr>("value");
    if (attr && attr.getValue().getBitWidth() <= 64)
      return attr.getInt();
  }
  if (kind(op) == "kir.dim") {
    auto *a = facts.shapeOf(op->getOperand(0));
    auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
    if (a && axis >= 0 && size_t(axis) < a->size())
      return (*a)[axis].getAsInteger();
  }
  return {};
}
bool coord(Value v, Value iv, const CallFacts &facts) {
  if (v == iv)
    return true;
  auto *sel = v.getDefiningOp();
  if (code(sel) != "select" || sel->getOperand(2) != iv)
    return false;
  auto *cmp = sel->getOperand(0).getDefiningOp();
  return code(cmp) == "lt" && cmp->getOperand(0) == iv &&
         integer(cmp->getOperand(1), facts) == 0;
}
} // namespace panel
using namespace panel;

std::optional<PanelWindow> PanelWindow::analyze(Operation *op, Value step,
                                                int64_t count,
                                                ValueRange owners,
                                                ArrayRef<int64_t> extents,
                                                const CallFacts &facts) {
  auto base = dyn_cast<BlockArgument>(op->getOperand(0));
  auto *pack = op->getOperand(1).getDefiningOp();
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!base || base.getOwner() != &fn.front() ||
      base.getArgNumber() >= facts.arguments.size() || kind(pack) != "kir.pack")
    return {};
  auto *info = facts.arguments[base.getArgNumber()].getAsObject();
  if (!info)
    return {};
  auto *sizes = info->getArray("shape"), *strides = info->getArray("strides");
  auto group = info->getInteger("alias_group");
  if (!sizes || !strides || !group || *group < 0 ||
      sizes->size() != strides->size() ||
      sizes->size() != pack->getNumOperands() ||
      (sizes->size() != owners.size() + 1 &&
       sizes->size() != owners.size() + 2))
    return {};
  int64_t pitch = 1;
  for (size_t i = sizes->size(); i-- > 0;) {
    auto n = (*sizes)[i].getAsInteger();
    if (!n || *n <= 0 || *n > INT32_MAX ||
        (*strides)[i].getAsInteger() != pitch ||
        __builtin_mul_overflow(pitch, *n, &pitch))
      return {};
  }
  auto extent = [&](size_t i) { return *(*sizes)[i].getAsInteger(); };
  auto slice = [](Value x, StringRef layout) -> Value {
    auto *def = x.getDefiningOp();
    return kind(def) == "kir.slice" &&
                   def->getAttrOfType<StringAttr>("layout") == layout
               ? def->getOperand(0)
               : Value{};
  };
  auto lanes = [&](Value x) -> int64_t {
    if (!x || kind(x.getDefiningOp()) != "kir.indices")
      return 0;
    auto *dom = x.getDefiningOp()->getOperand(0).getDefiningOp();
    if (kind(dom) != "kir.domain" || integer(dom->getOperand(0), facts) != 0 ||
        integer(dom->getOperand(2), facts) != 1)
      return 0;
    return integer(dom->getOperand(1), facts).value_or(0);
  };
  auto ix = pack->getOperands();
  Value mask = op->getOperand(2);
  int64_t columns = 0;
  if (sizes->size() == owners.size() + 2) {
    columns = extent(sizes->size() - 1);
    if (lanes(slice(ix.back(), "na")) != columns || !(mask = slice(mask, "an")))
      return {};
    ix = ix.drop_back();
  }
  auto *lt = mask.getDefiningOp();
  if (code(lt) != "lt")
    return {};
  Value row = lt->getOperand(0);
  auto *add = row.getDefiningOp();
  if (code(add) != "add")
    return {};
  auto *mul = add->getOperand(0).getDefiningOp();
  int64_t span = lanes(add->getOperand(1));
  if (span <= 0 || span > INT32_MAX || code(mul) != "mul" ||
      mul->getOperand(0) != step || integer(mul->getOperand(1), facts) != span)
    return {};
  int64_t axis = -1;
  size_t owner = 0;
  for (auto [i, v] : llvm::enumerate(ix)) {
    if ((columns ? slice(v, "an") : v) == row) {
      if (axis >= 0 || integer(lt->getOperand(1), facts) != extent(i) ||
          llvm::divideCeil(extent(i), span) != uint64_t(count))
        return {};
      axis = i;
    } else {
      if (owner == owners.size() || owners[owner] != v ||
          extents[owner] != extent(i))
        return {};
      ++owner;
    }
  }
  if (axis < 0 || owner != owners.size())
    return {};
  return PanelWindow{axis, extent(axis), span, columns, *group};
}

std::optional<PanelCarry> PanelCarry::analyze(func::FuncOp fn,
                                              const CallFacts &facts) {
  if (!fn->hasAttr("kir.structured") || fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.fp_contract") != "on" ||
      facts.arguments.size() != fn.getNumArguments())
    return {};
  PanelCarry p;
  p.function = fn;
  Block *scope = &fn.front();
  SmallVector<Value> owners;
  Operation *publish = nullptr;
  while (true) {
    Operation *nest = nullptr;
    for (Operation &op : scope->without_terminator()) {
      auto k = kind(&op);
      if (k == "kir.forall" || isa<scf::ForOp>(op)) {
        if (nest)
          return {};
        nest = &op;
      } else if (k == "kir.view_store") {
        if (publish || !isa_and_nonnull<scf::ForOp>(nest))
          return {};
        publish = &op;
      } else if (k != "kir.dim" && k != "kir.constant" && k != "kir.domain" &&
                 k != "kir.full" && k != "kir.map" &&
                 !isa<arith::ConstantOp>(op))
        return {};
    }
    if (!nest)
      return {};
    if ((p.loop = dyn_cast<scf::ForOp>(nest)))
      break;
    auto *d = nest->getOperand(0).getDefiningOp();
    if (kind(d) != "kir.domain" || integer(d->getOperand(0), facts) != 0 ||
        integer(d->getOperand(2), facts) != 1)
      return {};
    int64_t n = integer(d->getOperand(1), facts).value_or(0);
    if (n <= 0 || n > INT32_MAX)
      return {};
    p.outer.push_back(n);
    scope = &nest->getRegion(0).front();
    owners.push_back(scope->getArgument(0));
  }
  auto l = p.loop;
  if (!publish || owners.empty() || l.getNumResults() != 1 ||
      !l.getResult(0).hasOneUse() || publish->getOperand(1) != l.getResult(0) ||
      integer(l.getLowerBound(), facts) != 0 ||
      integer(l.getStep(), facts) != 1)
    return {};
  auto *init = l.getInitArgs()[0].getDefiningOp();
  if (kind(init) != "kir.full" || init->getNumOperands() != 3)
    return {};
  auto *zero = init->getOperand(0).getDefiningOp();
  if (kind(zero) != "kir.constant")
    return {};
  auto seed = zero->getAttrOfType<FloatAttr>("value");
  if (!seed || !seed.getType().isF32() || !seed.getValue().isPosZero())
    return {};
  p.rows = integer(init->getOperand(1), facts).value_or(0);
  p.columns = integer(init->getOperand(2), facts).value_or(0);
  p.steps = integer(l.getUpperBound(), facts).value_or(-1);
  if (p.rows <= 0 || p.columns <= 0 || p.rows > 4096 || p.columns > INT32_MAX ||
      p.steps < 0 || p.steps > INT32_MAX)
    return {};
  DenseSet<int64_t> reads, writes;
  auto view = [&](Operation *op, bool store,
                  bool final = false) -> std::optional<Shape> {
    auto base = dyn_cast<BlockArgument>(op->getOperand(0));
    if (!base || base.getOwner() != &fn.front())
      return {};
    auto *info = facts.arguments[base.getArgNumber()].getAsObject();
    if (!info)
      return {};
    auto *sizes = info->getArray("shape"), *strides = info->getArray("strides");
    auto alias = info->getInteger("alias_group");
    auto indices = op->getOperands().drop_front(store ? 2 : 1);
    if (!alias || *alias < 0 || !sizes || !strides ||
        sizes->size() != strides->size() ||
        indices.size() != owners.size() + !final ||
        (indices.size() + 2 != sizes->size() &&
         (store || indices.size() != sizes->size())))
      return {};
    bool scalar = sizes->size() == indices.size();
    auto layout = op->getAttrOfType<StringAttr>("layout");
    if (!layout || layout.getValue() !=
                       std::string(indices.size(), 'i') + (scalar ? "" : "aa"))
      return {};
    if (store) {
      if (!writes.insert(*alias).second)
        return {};
    } else
      reads.insert(*alias);
    for (auto [i, iv] : llvm::enumerate(indices)) {
      Value expected = !final && !i ? l.getInductionVar() : owners[i - !final];
      int64_t n = !final && !i ? p.steps : p.outer[i - !final];
      if (!coord(iv, expected, facts) || (*sizes)[i].getAsInteger() != n)
        return {};
    }
    int64_t pitch = 1;
    for (size_t i = sizes->size(); i-- > 0;) {
      auto n = (*sizes)[i].getAsInteger();
      if (!n || *n <= 0 || (*strides)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, *n, &pitch))
        return {};
    }
    if (scalar) {
      if (!getElementTypeOrSelf(base).isF32())
        return {};
      return Shape{0, 0, false};
    }
    int64_t m = *(*sizes)[indices.size()].getAsInteger();
    int64_t n = *(*sizes)[indices.size() + 1].getAsInteger();
    return Shape{m, n, true};
  };
  Shape state{p.rows, p.columns, true};
  if (view(publish, true, true) != state)
    return {};
  p.destination = publish->getOperand(0);
  if (!getElementTypeOrSelf(p.destination).isF32())
    return {};
  p.shapes[l.getRegionIterArgs()[0]] = state;
  // Only matrix operands that contribute the contraction dimension may
  // be shared. Splitting the free dimension must commute with every use.
  DenseSet<Value> left;
  for (Operation &op : l.getBody()->without_terminator()) {
    if (kind(&op) != "kir.tensor_contract")
      continue;
    auto v = op.getOperand(0);
    if (kind(v.getDefiningOp()) == "kir.transpose") {
      left.insert(v);
      v = v.getDefiningOp()->getOperand(0);
    }
    if (kind(v.getDefiningOp()) != "kir.view_load")
      return {};
    left.insert(v);
  }
  if (left.empty())
    return {};
  for (Operation &op : l.getBody()->without_terminator()) {
    auto k = kind(&op);
    if (k == "kir.scatter_unique") {
      auto win = PanelWindow::analyze(&op, l.getInductionVar(), p.steps, owners,
                                      p.outer, facts);
      auto x = op.getOperand(3);
      if (!win || win->columns != p.columns ||
          !writes.insert(win->alias).second ||
          p.shapes.lookup(x) != Shape{win->rows, p.columns, true} ||
          getElementTypeOrSelf(x) != getElementTypeOrSelf(op.getOperand(0)))
        return {};
      p.windows[&op] = *win;
      p.body.push_back(&op);
      continue;
    }
    if (k == "kir.view_store") {
      auto shape = view(&op, true);
      if (!shape || !p.shapes.count(op.getOperand(1)) ||
          p.shapes.lookup(op.getOperand(1)) != *shape ||
          shape->columns != p.columns)
        return {};
      p.body.push_back(&op);
      continue;
    }
    if (op.getNumResults() != 1 || op.getNumRegions() || op.hasAttr("saturate"))
      return {};
    auto v = op.getResult(0);
    if (k == "kir.dim" || k == "kir.constant" || k == "kir.domain" ||
        k == "kir.indices" || k == "kir.pack" ||
        ((k == "kir.map" || k == "kir.slice") &&
         getElementTypeOrSelf(v).isIntOrIndex()))
      continue;
    Shape z{};
    if (k == "kir.view_load") {
      auto a = view(&op, false);
      if (!a)
        return {};
      z = *a;
      if (left.contains(v))
        z.split = false;
      if (z.split && z.columns != p.columns)
        return {};
    } else {
      if (!llvm::all_of(op.getOperands(),
                        [&](Value x) { return p.shapes.count(x); }))
        return {};
      auto a = p.shapes.lookup(op.getOperand(0));
      if (k == "kir.transpose") {
        auto axes = op.getAttrOfType<DenseI64ArrayAttr>("axes");
        if (!left.contains(v) || !axes ||
            axes.asArrayRef() != ArrayRef<int64_t>{1, 0})
          return {};
        z = {a.columns, a.rows, false};
      } else if (k == "kir.tensor_contract") {
        auto right = p.shapes.lookup(op.getOperand(1));
        auto lhs = op.getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
        auto rhs = op.getAttrOfType<DenseI64ArrayAttr>("axes_rhs");
        auto type = getElementTypeOrSelf(op.getOperand(0));
        if (op.getNumOperands() != 2 || !lhs || !rhs ||
            lhs.asArrayRef() != ArrayRef<int64_t>{1} ||
            rhs.asArrayRef() != ArrayRef<int64_t>{0} || a.split ||
            !right.split || a.columns != right.rows ||
            !getElementTypeOrSelf(v).isF32() ||
            !(type.isF16() || type.isBF16()) ||
            type != getElementTypeOrSelf(op.getOperand(1)))
          return {};
        z = {a.rows, right.columns, true};
      } else if (k == "kir.map") {
        auto tag = code(&op);
        if (!a.split || op.hasAttr("denormal-fp-math"))
          return {};
        z = a;
        if (tag == "cast") {
          auto from = getElementTypeOrSelf(op.getOperand(0)),
               to = getElementTypeOrSelf(v);
          if (!((from.isF32() && (to.isF16() || to.isBF16())) ||
                (to.isF32() && (from.isF16() || from.isBF16()))))
            return {};
        } else {
          if (!getElementTypeOrSelf(v).isF32() ||
              (tag != "mul" && tag != "sub" && tag != "add"))
            return {};
          auto other = p.shapes.lookup(op.getOperand(1));
          if (other != a && other.rows)
            return {};
        }
      } else
        return {};
    }
    p.shapes[v] = z;
    p.body.push_back(&op);
  }
  if (p.shapes.lookup(l.getYieldedValues()[0]) != state ||
      llvm::any_of(writes, [&](auto i) { return reads.contains(i); }))
    return {};
  return p;
}
} // namespace intentdsl::shared
