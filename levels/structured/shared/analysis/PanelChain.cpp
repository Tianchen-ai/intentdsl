#include "intentdsl/levels/structured/shared/ir/PanelChain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
using Shape = PanelChain::Shape;
constexpr int64_t row = PanelChain::Row, member = PanelChain::Member;
StringRef name(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef{};
}
StringRef code(Operation *op) {
  return name(op) == "kir.map"
             ? op->getAttrOfType<StringAttr>("opcode").getValue()
             : StringRef{};
}
bool product(Operation *op) {
  if (name(op) != "kir.tensor_contract" || op->getNumOperands() != 2 ||
      op->hasAttr("denormal-fp-math") ||
      !getElementTypeOrSelf(op->getResult(0)).isF32())
    return false;
  auto a = op->getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
  auto c = op->getAttrOfType<DenseI64ArrayAttr>("axes_rhs");
  auto input = getElementTypeOrSelf(op->getOperand(0));
  return a && c && a.asArrayRef() == ArrayRef<int64_t>{1} &&
         c.asArrayRef() == ArrayRef<int64_t>{0} &&
         (input.isF16() || input.isBF16()) &&
         getElementTypeOrSelf(op->getOperand(1)) == input;
}
struct Analyze {
  const CallFacts &facts;
  PanelChain p;
  SmallVector<Value> owners;
  DenseSet<int64_t> reads, writes;
  scf::ForOp sweep;
  bool nestedDot = false;
  explicit Analyze(const CallFacts &facts) : facts(facts) {}
  std::optional<int64_t> number(Value v) {
    auto *op = v.getDefiningOp();
    if (code(op) == "floordiv") {
      auto a = panel::integer(op->getOperand(0), facts);
      auto n = panel::integer(op->getOperand(1), facts);
      if (a && n && *a > 0 && *n > 0 && !(*a % *n))
        return *a / *n;
    }
    return panel::integer(v, facts);
  }
  int64_t extent(int64_t axis) {
    return axis == row ? p.rows : axis == member ? p.members : axis;
  }
  bool global(Value x) {
    auto arg = dyn_cast<BlockArgument>(x);
    return arg && arg.getOwner() == &p.function.front();
  }
  bool view(Operation *op, Shape s, bool store) {
    Value v = op->getOperand(0);
    if (!global(v))
      return false;
    auto slot = cast<BlockArgument>(v).getArgNumber();
    auto *info = facts.arguments[slot].getAsObject();
    if (!info)
      return false;
    auto id = info->getInteger("alias_group");
    auto *sizes = info->getArray("shape"), *strides = info->getArray("strides");
    auto indices = op->getOperands().drop_front(store ? 2 : 1);
    auto axes = owners.size();
    if (!id || *id < 0 || !sizes || !strides ||
        sizes->size() != strides->size() ||
        sizes->size() != axes + 1 + bool(s.n) || indices.size() != axes ||
        op->getAttrOfType<StringAttr>("layout") !=
            std::string(axes, 'i') + (s.n ? "aa" : "a"))
      return false;
    int64_t stride = 1;
    for (size_t i = sizes->size(); i-- > 0;) {
      auto n = (*sizes)[i].getAsInteger();
      if (!n || *n < 1 || *n > INT32_MAX ||
          (*strides)[i].getAsInteger() != stride ||
          __builtin_mul_overflow(stride, *n, &stride))
        return false;
    }
    int64_t divisor = 1;
    bool advance = false;
    for (auto [i, x] : llvm::enumerate(indices)) {
      auto n = *(*sizes)[i].getAsInteger();
      if (panel::coord(x, owners[i], facts) && p.outer[i] == n)
        continue;
      if (store || i + 1 != owners.size())
        return false;
      if (sweep && panel::coord(x, sweep.getInductionVar(), facts) &&
          p.outer[i] * p.group == n) {
        advance = true;
        continue;
      }
      auto *norm = x.getDefiningOp();
      auto d = code(norm) == "select" ? norm->getOperand(2) : x;
      auto *div = d.getDefiningOp();
      if (!panel::coord(x, d, facts) || code(div) != "floordiv" ||
          div->getOperand(0) != owners[i] || p.outer[i] % n ||
          number(div->getOperand(1)) != p.outer[i] / n)
        return false;
      divisor = p.outer[i] / n;
    }
    if ((*sizes)[axes].getAsInteger() != extent(s.m) ||
        (s.n && sizes->back().getAsInteger() != extent(s.n)))
      return false;
    if (store)
      return writes.insert(*id).second;
    p.reads[op->getResult(0)] = {v, divisor, advance};
    reads.insert(*id);
    return true;
  }
  bool visit(Value v, Shape s) {
    if (p.shapes.count(v))
      return p.shapes.lookup(v) == s;
    if (global(v))
      return v.getType().isF32() && s == Shape{0, 0};
    auto *op = v.getDefiningOp();
    if (!op || op->getNumRegions() || op->getNumResults() != 1 ||
        op->hasAttr("saturate"))
      return false;
    auto k = name(op);
    auto tag = code(op);
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (t) {
      if (!t.hasStaticShape() || t.getRank() > 2 || !t.getRank())
        return false;
      if (t.getRank() == 2 &&
          (t.getDimSize(0) != std::max<int64_t>(1, extent(s.m)) ||
           t.getDimSize(1) != std::max<int64_t>(1, extent(s.n))))
        return false;
      if (t.getRank() == 1 && ((s.m != 0) == (s.n != 0) ||
                               t.getDimSize(0) != extent(s.m ? s.m : s.n)))
        return false;
    } else if (s.m || s.n)
      return false;
    auto ty = getElementTypeOrSelf(v);
    if (k == "kir.view_load") {
      if (!s.m || !view(op, s, false))
        return false;
    } else if (k == "kir.constant") {
      if (!ty.isF32())
        return false;
    } else if (k == "kir.indices") {
      auto *d = op->getOperand(0).getDefiningOp();
      if (name(d) != "kir.domain" || number(d->getOperand(0)) != 0 ||
          number(d->getOperand(1)) != extent(s.m ? s.m : s.n) ||
          number(d->getOperand(2)) != 1)
        return false;
    } else if (k == "kir.slice") {
      auto l = op->getAttrOfType<StringAttr>("layout");
      if ((s.m ? l != "an" : l != "na") || !visit(op->getOperand(0), s))
        return false;
    } else if (k == "kir.transpose") {
      auto perm = op->getAttrOfType<DenseI64ArrayAttr>("axes");
      if (!s.m || !s.n || !perm ||
          perm.asArrayRef() != ArrayRef<int64_t>{1, 0} ||
          !visit(op->getOperand(0), {s.n, s.m}))
        return false;
    } else if (product(op)) {
      auto lhs = cast<RankedTensorType>(op->getOperand(0).getType());
      int64_t depth = lhs.getDimSize(1);
      if (depth < 1 || depth > 256 || !s.m || !s.n ||
          !visit(op->getOperand(0), {s.m, depth}) ||
          !visit(op->getOperand(1), {depth, s.n}))
        return false;
      nestedDot = true;
    } else if (k == "kir.map") {
      if (tag == "exp2") {
        if (!kir::hasFastMath(op, arith::FastMathFlags::afn) ||
            !kir::allowsSignedFtz(op))
          return false;
      } else if (op->hasAttr("denormal-fp-math"))
        return false;
      else if (tag == "cast") {
        auto src = getElementTypeOrSelf(op->getOperand(0));
        if (!src.isF32() || !(ty.isF16() || ty.isBF16()))
          return false;
      } else if (tag == "le" || tag == "ge") {
        if (!getElementTypeOrSelf(op->getOperand(0)).isIndex())
          return false;
      } else if (!ty.isF32() || (tag != "mul" && tag != "add" && tag != "sub" &&
                                 tag != "select"))
        return false;
      for (auto x : op->getOperands()) {
        Shape a{};
        if (auto in = dyn_cast<RankedTensorType>(x.getType())) {
          if (in.getRank() != 2)
            return false;
          a = {in.getDimSize(0) == 1 ? 0 : s.m,
               in.getDimSize(1) == 1 ? 0 : s.n};
        }
        if (!visit(x, a))
          return false;
      }
    } else
      return false;
    p.shapes[v] = s;
    return true;
  }
  bool publish(Operation *op) {
    auto x = op->getOperand(1);
    auto *narrow = x.getDefiningOp();
    if (code(narrow) != "cast" || narrow->hasAttr("saturate") ||
        getElementTypeOrSelf(x) != getElementTypeOrSelf(op->getOperand(0)))
      return false;
    x = narrow->getOperand(0);
    Value scale;
    if (auto *mul = x.getDefiningOp(); code(mul) == "mul") {
      scale = mul->getOperand(1);
      if (!global(scale) || !scale.getType().isF32() ||
          mul->hasAttr("denormal-fp-math"))
        return false;
      x = mul->getOperand(0);
    }
    if (sweep) {
      auto result = dyn_cast<OpResult>(x);
      if (!result || result.getOwner() != sweep || !x.hasOneUse())
        return false;
      size_t i = result.getResultNumber();
      auto *init = sweep.getInitArgs()[i].getDefiningOp();
      if (name(init) != "kir.full" || init->getNumOperands() != 3)
        return false;
      auto *zero = init->getOperand(0).getDefiningOp();
      auto attr = zero ? zero->getAttrOfType<FloatAttr>("value") : FloatAttr{};
      if (name(zero) != "kir.constant" || !attr || !attr.getValue().isPosZero())
        return false;
      auto *update = sweep.getYieldedValues()[i].getDefiningOp();
      if (code(update) != "add" ||
          update->getOperand(0) != sweep.getRegionIterArgs()[i] ||
          update->hasAttr("denormal-fp-math"))
        return false;
      x = update->getOperand(1);
    }
    auto *dot = x.getDefiningOp();
    if (!product(dot))
      return false;
    auto y = dyn_cast<RankedTensorType>(x.getType());
    auto a = dyn_cast<RankedTensorType>(dot->getOperand(0).getType());
    if (!y || !a || !y.hasStaticShape() || !a.hasStaticShape() ||
        a.getRank() != 2 || y.getRank() != 2)
      return false;
    if (!p.rows) {
      p.rows = y.getDimSize(0);
      p.members = a.getDimSize(1);
    }
    auto n = y.getDimSize(1);
    if (p.rows != y.getDimSize(0) || p.members != a.getDimSize(1) ||
        p.rows < 1 || p.members < 1 || n <= 0 || n > 256 ||
        !view(op, {row, n}, true) ||
        !visit(dot->getOperand(0), {row, member}) ||
        !visit(dot->getOperand(1), {member, n}))
      return false;
    p.outputs.push_back({dot->getOperand(0), dot->getOperand(1),
                         op->getOperand(0), scale, dot, n});
    return true;
  }
  bool run(func::FuncOp fn) {
    p.function = fn;
    if (!fn->hasAttr("kir.structured") || fn->hasAttr("kir.strict_numerics") ||
        fn->getAttrOfType<StringAttr>("kir.fp_contract") != "on" ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    Block *scope = &fn.front();
    for (;;) {
      Operation *next = nullptr;
      for (auto &op : scope->without_terminator())
        if (name(&op) == "kir.forall") {
          if (next)
            return false;
          next = &op;
        }
      if (!next)
        break;
      for (auto &op : scope->without_terminator())
        if (&op != next && (!isMemoryEffectFree(&op) || op.getNumRegions()))
          return false;
      auto *d = next->getOperand(0).getDefiningOp();
      if (name(d) != "kir.domain" || number(d->getOperand(0)) != 0 ||
          number(d->getOperand(2)) != 1)
        return false;
      auto n = number(d->getOperand(1)).value_or(0);
      if (n <= 0 || n > INT32_MAX)
        return false;
      p.outer.push_back(n);
      scope = &next->getRegion(0).front();
      owners.push_back(scope->getArgument(0));
    }
    if (owners.empty())
      return false;
    for (auto &op : scope->without_terminator()) {
      if (auto l = dyn_cast<scf::ForOp>(op)) {
        if (sweep || !l.getNumResults() || number(l.getStep()) != 1)
          return false;
        sweep = l;
        auto *lo = l.getLowerBound().getDefiningOp(),
             *hi = l.getUpperBound().getDefiningOp();
        if (code(lo) != "mul" || code(hi) != "mul" ||
            lo->getOperand(0) != owners.back())
          return false;
        auto *next = hi->getOperand(0).getDefiningOp();
        p.group = number(lo->getOperand(1)).value_or(0);
        if (p.group <= 0 || p.group > INT32_MAX ||
            number(hi->getOperand(1)) != p.group || code(next) != "add" ||
            next->getOperand(0) != owners.back() ||
            number(next->getOperand(1)) != 1)
          return false;
        for (auto &inst : l.getBody()->without_terminator())
          if ((name(&inst) != "kir.view_load" && !isMemoryEffectFree(&inst)) ||
              inst.getNumRegions())
            return false;
      } else if (name(&op) != "kir.view_store" &&
                 name(&op) != "kir.view_load" &&
                 (!isMemoryEffectFree(&op) || op.getNumRegions()))
        return false;
    }
    for (auto &op : scope->without_terminator())
      if (name(&op) == "kir.view_store" && !publish(&op))
        return false;
    return nestedDot && !p.outputs.empty() &&
           (!sweep || p.outputs.size() == sweep.getNumResults()) &&
           llvm::none_of(writes, [&](int64_t g) { return reads.contains(g); });
  }
};
} // namespace
std::optional<PanelChain> PanelChain::analyze(func::FuncOp fn,
                                              const CallFacts &facts) {
  Analyze candidate(facts);
  if (!candidate.run(fn))
    return {};
  return std::move(candidate.p);
}
} // namespace intentdsl::shared
