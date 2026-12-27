#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/MapVector.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using shared::panel::integer;
StringRef name(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef();
}
bool named(Value v, StringRef k) { return v && name(v.getDefiningOp()) == k; }
StringRef code(Operation *op) {
  if (name(op) != "kir.map")
    return {};
  return op->getAttrOfType<StringAttr>("opcode").getValue();
}
bool zero(Value x) {
  if (!named(x, "kir.constant"))
    return false;
  auto a = x.getDefiningOp()->getAttrOfType<FloatAttr>("value");
  return a && a.getValue().isPosZero();
}
// Negative symbols are coordinates of the abstract panel, not the
// physical extents. A feature of length S is distinct from a time axis
// even when both happen to have equal size in this invocation.
constexpr int64_t segment = -1, freeColumn = -2;
struct Shape {
  int64_t rows, cols;
  bool operator==(const Shape &) const = default;
  Shape concrete(int64_t members, int64_t width) const {
    auto value = [&](int64_t axis) {
      return axis == segment ? members : axis == freeColumn ? width : axis;
    };
    return {value(rows), value(cols)};
  }
};
struct Scan {
  struct Input {
    Value arg, scalar;
    int64_t axis;
    bool scale, reverse;
  };
  func::FuncOp fn;
  scf::ForOp sweep;
  int64_t length, depth, columns, step, width;
  SmallVector<int64_t> outer;
  llvm::MapVector<Value, Input> inputs;
  llvm::MapVector<Value, Shape> shapes;
  SmallVector<Operation *> body;
  Value initial, output, final, emission, scale;
  bool reverse = false;
  int64_t timeAxis;
  Value state() const { return sweep->getRegion(0).front().getArgument(1); }
};

struct Analyze {
  const CallFacts &facts;
  Scan p;
  SmallVector<Scan, 1> plans;
  int64_t active = 0;
  SmallVector<Value> owners;
  DenseSet<int64_t> reads, writes;
  DenseMap<Value, SmallVector<int64_t>> extents;
  explicit Analyze(const CallFacts &facts) : facts(facts) {}
  bool sizes(Value base) {
    if (extents.count(base))
      return true;
    auto arg = dyn_cast<BlockArgument>(base);
    if (!arg || arg.getOwner() != &p.fn.front())
      return false;
    auto *obj = facts.arguments[arg.getArgNumber()].getAsObject();
    if (!obj)
      return false;
    auto *shape = obj->getArray("shape"), *stride = obj->getArray("strides");
    auto alias = obj->getInteger("alias_group");
    if (!shape || !stride || shape->size() != owners.size() + 2 ||
        stride->size() != shape->size() || !alias || *alias < 0)
      return false;
    SmallVector<int64_t> ds(shape->size());
    int64_t pitch = 1;
    for (size_t i = ds.size(); i-- > 0;) {
      ds[i] = (*shape)[i].getAsInteger().value_or(0);
      if (ds[i] <= 0 || ds[i] > INT32_MAX ||
          (*stride)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, ds[i], &pitch))
        return false;
    }
    extents[base] = std::move(ds);
    return true;
  }
  // Resolve tensor.dim and the unit-axis broadcasts retained when panel
  // formation ran on a dynamically typed author signature.
  std::optional<int64_t> number(Value v) {
    if (auto n = integer(v, facts))
      return n;
    if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
      auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
        return {};
      auto x = number(cmp.getLhs()), y = number(cmp.getRhs());
      if (!x || !y)
        return {};
      return number(*x == *y ? sel.getTrueValue() : sel.getFalseValue());
    }
    int64_t i;
    Value tensor;
    if (auto d = v.getDefiningOp<tensor::DimOp>()) {
      if (!d.getConstantIndex())
        return {};
      i = *d.getConstantIndex();
      tensor = d.getSource();
    } else if (named(v, "kir.dim")) {
      auto *d = v.getDefiningOp();
      i = d->getAttrOfType<IntegerAttr>("axis").getInt();
      tensor = d->getOperand(0);
    } else
      return {};
    if (p.sweep && tensor == p.state())
      tensor = p.sweep.getInitArgs()[0];
    auto *source = tensor.getDefiningOp();
    while (code(source) == "cast" ||
           (code(source) == "mul" && source->getOperand(1).getType().isF32()))
      source = source->getOperand(0).getDefiningOp();
    if (name(source) == "kir.indices" && i == 0) {
      auto *range = source->getOperand(0).getDefiningOp();
      if (name(range) == "kir.domain" &&
          integer(range->getOperand(0), facts) == 0 &&
          integer(range->getOperand(2), facts) == 1)
        return number(range->getOperand(1));
    }
    if (active && i == 0 && name(source) == "kir.slice" &&
        source->getAttrOfType<StringAttr>("layout") == "an")
      source = source->getOperand(0).getDefiningOp();
    if (name(source) == "kir.full" && i >= 0 &&
        size_t(i + 1) < source->getNumOperands())
      return number(source->getOperand(i + 1));
    if (name(source) == "tensor.extract_slice") {
      auto dims = cast<tensor::ExtractSliceOp>(source).getMixedSizes();
      if (i >= 0 && size_t(i) < dims.size()) {
        if (auto x = dyn_cast<Value>(dims[i])) {
          if (active && i == 0 && validSize(x))
            return active;
          return number(x);
        }
        return getConstantIntValue(dims[i]);
      }
    }
    if (name(source) == "kir.gather" && (i == 0 || i == 1) &&
        sizes(source->getOperand(0))) {
      auto *pack = source->getOperand(1).getDefiningOp();
      if (name(pack) == "kir.pack") {
        for (auto [axis, v] : llvm::enumerate(pack->getOperands())) {
          if (!isa<RankedTensorType>(v.getType()))
            continue;
          if (i-- == 0) {
            auto t = cast<RankedTensorType>(v.getType());
            auto *slice = v.getDefiningOp();
            auto &dims = extents[source->getOperand(0)];
            if (t.getRank() != 2 || name(slice) != "kir.slice" ||
                axis >= dims.size())
              return {};
            Value indicesValue = slice->getOperand(0);
            auto *sub = indicesValue.getDefiningOp();
            if (code(sub) == "sub")
              indicesValue = sub->getOperand(1);
            if (indices(indicesValue, dims[axis]))
              return dims[axis];
            return {};
          }
        }
      }
      return {};
    }
    if (name(source) != "kir.view_load" || !sizes(source->getOperand(0)))
      return {};
    auto layout = source->getAttrOfType<StringAttr>("layout").getValue();
    for (auto [axis, c] : llvm::enumerate(layout))
      if (c == 'a' && i-- == 0)
        return extents[source->getOperand(0)][axis];
    return {};
  }
  bool check(Operation *op) {
    if (name(op) != "kir.require")
      return isMemoryEffectFree(op);
    auto cmp = op->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
      return false;
    auto a = number(cmp.getLhs()), b = number(cmp.getRhs());
    return a && b && *a == *b;
  }
  bool validSize(Value active) {
    auto min = active.getDefiningOp<arith::MinSIOp>();
    if (!min || number(min.getLhs()) != p.step)
      return false;
    auto sub = min.getRhs().getDefiningOp<arith::SubIOp>();
    return sub && sub.getLhs() == p.sweep.getUpperBound() &&
           sub.getRhs() == p.sweep.getInductionVar();
  }
  std::optional<int64_t> view(Operation *op, bool store, bool state,
                              bool complete = false) {
    auto base = op->getOperand(0);
    if (!sizes(base))
      return {};
    auto alias = *facts.arguments[cast<BlockArgument>(base).getArgNumber()]
                      .getAsObject()
                      ->getInteger("alias_group");
    if (store) {
      if (!writes.insert(alias).second)
        return {};
    } else
      reads.insert(alias);
    auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
    auto &dims = extents[base];
    size_t j = 0, index = store ? 2 : 1;
    int64_t axis = -1;
    if (layout.size() != dims.size() || layout.back() != 'a')
      return {};
    for (auto [i, c] : llvm::enumerate(layout.drop_back())) {
      if (c == 'i') {
        if (j >= owners.size() || index >= op->getNumOperands() ||
            dims[i] != p.outer[j] ||
            !shared::panel::coord(op->getOperand(index++), owners[j++], facts))
          return {};
      } else {
        if (axis != -1 || c != (store && !state && !complete ? 'd' : 'a'))
          return {};
        axis = i;
        if (state && i != dims.size() - 2)
          return {};
        if (!state && dims[i] != p.length)
          return {};
        if (c == 'd') {
          if (index >= op->getNumOperands())
            return {};
          auto *d = op->getOperand(index++).getDefiningOp();
          auto iv = p.sweep.getInductionVar();
          if (name(d) != "kir.domain" || d->getOperand(0) != iv ||
              number(d->getOperand(2)) != 1)
            return {};
          auto end = d->getOperand(1).getDefiningOp<arith::AddIOp>();
          if (!end || end.getLhs() != iv || !validSize(end.getRhs()))
            return {};
        }
      }
    }
    if (j != owners.size() || index != op->getNumOperands() || axis < 0)
      return {};
    return axis;
  }
  bool indices(Value v, int64_t n) {
    if (!named(v, "kir.indices"))
      return false;
    auto *d = v.getDefiningOp()->getOperand(0).getDefiningOp();
    return name(d) == "kir.domain" && number(d->getOperand(0)) == 0 &&
           number(d->getOperand(1)) == n && number(d->getOperand(2)) == 1;
  }
  // A full-domain gather or unique scatter through a reversed unit ramp
  // is a bijection. Keep the time order of the scan and invert only the
  // physical row coordinate, including the last partial segment.
  std::optional<int64_t> reversed(Operation *op, bool store) {
    auto base = op->getOperand(0);
    if (!sizes(base))
      return {};
    auto *pack = op->getOperand(1).getDefiningOp();
    auto *mask = op->getOperand(2).getDefiningOp();
    auto &dims = extents[base];
    if (name(pack) != "kir.pack" || pack->getNumOperands() != dims.size() ||
        name(mask) != "kir.constant")
      return {};
    auto valid = mask->getAttrOfType<IntegerAttr>("value");
    if (!valid || !valid.getValue().isOne())
      return {};
    int64_t axis = -1;
    size_t j = 0;
    for (auto [i, x] : llvm::enumerate(pack->getOperands())) {
      auto *slice = x.getDefiningOp();
      if (name(slice) != "kir.slice") {
        if (j >= owners.size() || dims[i] != p.outer[j] ||
            !shared::panel::coord(x, owners[j++], facts))
          return {};
        continue;
      }
      auto layout = slice->getAttrOfType<StringAttr>("layout");
      auto vec = slice->getOperand(0);
      if (i + 1 == dims.size()) {
        if (layout != "na" || !indices(vec, dims[i]))
          return {};
      } else {
        auto *sub = vec.getDefiningOp();
        if (layout != "an" || dims[i] != p.length || axis != -1 ||
            code(sub) != "sub" || !indices(sub->getOperand(1), p.length))
          return {};
        auto last = sub->getOperand(0);
        auto *dec = last.getDefiningOp();
        if (number(last) != p.length - 1 &&
            (code(dec) != "sub" || number(dec->getOperand(0)) != p.length ||
             number(dec->getOperand(1)) != 1))
          return {};
        axis = i;
      }
    }
    if (axis < 0 || j != owners.size())
      return {};
    auto alias = *facts.arguments[cast<BlockArgument>(base).getArgNumber()]
                      .getAsObject()
                      ->getInteger("alias_group");
    if (store) {
      if (!writes.insert(alias).second)
        return {};
    } else
      reads.insert(alias);
    return axis;
  }
  bool input(tensor::ExtractSliceOp x, Value &positions) {
    auto offsets = x.getMixedOffsets(), dims = x.getMixedSizes();
    if (!x.hasUnitStride() || offsets.empty() || offsets.size() > 2 ||
        dyn_cast<Value>(offsets.front()) != p.sweep.getInductionVar() ||
        !isa<Value>(dims.front()) || !validSize(cast<Value>(dims.front())))
      return false;
    Value v = x.getSource();
    if (dims.size() == 1) {
      if (!named(v, "kir.indices") || positions)
        return false;
      auto *d = v.getDefiningOp()->getOperand(0).getDefiningOp();
      if (name(d) != "kir.domain" || number(d->getOperand(0)) != 0 ||
          number(d->getOperand(1)) != p.length || number(d->getOperand(2)) != 1)
        return false;
      positions = x.getResult();
      return true;
    }
    if (getConstantIntValue(offsets[1]) != 0)
      return false;
    Value scale;
    auto tag = code(v.getDefiningOp());
    if (tag == "cast") {
      if (!getElementTypeOrSelf(v).isF16())
        return false;
      auto *mul = v.getDefiningOp()->getOperand(0).getDefiningOp();
      if (code(mul) != "mul" ||
          !getElementTypeOrSelf(mul->getResult(0)).isF32())
        return false;
      scale = mul->getOperand(1);
      auto *widen = mul->getOperand(0).getDefiningOp();
      if (code(widen) != "cast" ||
          !getElementTypeOrSelf(widen->getOperand(0)).isF16() ||
          !scale.getType().isF32() || !isa<BlockArgument>(scale) ||
          scale.getParentBlock() != &p.fn.front())
        return false;
      v = widen->getOperand(0);
    }
    bool reverse = named(v, "kir.gather");
    if (!reverse && !named(v, "kir.view_load"))
      return false;
    auto *load = v.getDefiningOp();
    auto type = getElementTypeOrSelf(v);
    if (!(type.isF32() || type.isF16()))
      return false;
    auto axis = reverse ? reversed(load, false) : view(load, false, false);
    if (!axis)
      return false;
    auto extent = isa<Value>(dims[1]) ? number(cast<Value>(dims[1]))
                                      : getConstantIntValue(dims[1]);
    if (extent != extents[load->getOperand(0)].back())
      return false;
    p.inputs[x.getResult()] = {load->getOperand(0), scale, *axis, bool(scale),
                               reverse};
    return true;
  }
  bool tryColumns(Value split, Value positions) {
    p.shapes.clear();
    p.body.clear();
    p.shapes[p.state()] = {p.depth, freeColumn};
    for (auto [v, input] : p.inputs) {
      auto n = extents[input.arg].back();
      if (v == split && n != p.columns)
        return false;
      p.shapes[v] = {segment, v == split ? freeColumn : n};
    }
    auto lookup = [&](Value x) { return p.shapes.lookup(x); };
    auto member = [&](Value x, StringRef layout) {
      auto *op = x.getDefiningOp();
      return name(op) == "kir.slice" && op->getOperand(0) == positions &&
             op->getAttrOfType<StringAttr>("layout") == layout;
    };
    bool product = false;
    for (auto &op : p.sweep.getBody()->without_terminator()) {
      auto k = name(&op);
      if (isa<tensor::ExtractSliceOp, tensor::InsertSliceOp, tensor::DimOp>(
              op) ||
          k == "kir.view_store" || k == "kir.constant" || k == "kir.domain" ||
          op.getName().getDialectNamespace() == "arith")
        continue;
      if (!isMemoryEffectFree(&op) || op.getNumResults() != 1 ||
          op.getNumRegions() || op.hasAttr("denormal-fp-math") ||
          op.hasAttr("saturate") || !op.getNumOperands())
        return false;
      auto v = op.getResult(0);
      if (k == "kir.slice" || code(&op) == "ge")
        continue;
      auto x = op.getOperand(0);
      Shape a = lookup(x), s = a;
      auto ty = getElementTypeOrSelf(v);
      if (!(ty.isF32() || ty.isF16()))
        return false;
      if (k == "kir.transpose") {
        auto perm = op.getAttrOfType<DenseI64ArrayAttr>("axes");
        if (!perm || perm.asArrayRef() != ArrayRef<int64_t>{1, 0} ||
            a.cols == freeColumn)
          return false;
        s = {a.cols, a.rows};
      } else if (k == "kir.tensor_contract") {
        auto lhs = op.getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
        auto rhs = op.getAttrOfType<DenseI64ArrayAttr>("axes_rhs");
        if (op.getNumOperands() != 2 || !lhs || !rhs ||
            lhs.asArrayRef() != ArrayRef<int64_t>{1} ||
            rhs.asArrayRef() != ArrayRef<int64_t>{0} || !ty.isF32() ||
            a.cols == freeColumn)
          return false;
        Shape b = lookup(op.getOperand(1));
        if (a.cols != b.rows)
          return false;
        product = true;
        s = {a.rows, b.cols};
      } else if (code(&op) == "cast") {
        auto prev = getElementTypeOrSelf(x);
        if (!((prev.isF16() && ty.isF32()) || (prev.isF32() && ty.isF16())))
          return false;
      } else if (code(&op) == "add" || code(&op) == "sub") {
        if (!ty.isF32() || a != lookup(op.getOperand(1)))
          return false;
      } else if (code(&op) == "select") {
        auto *cmp = x.getDefiningOp();
        if (!positions || code(cmp) != "ge" ||
            !member(cmp->getOperand(0), "an") ||
            !member(cmp->getOperand(1), "na") || !zero(op.getOperand(2)) ||
            lookup(op.getOperand(1)) != Shape{segment, segment})
          return false;
        s = {segment, segment};
      } else
        return false;
      if (!s.rows || !s.cols)
        return false;
      p.shapes[v] = s;
      p.body.push_back(&op);
    }
    return product && lookup(p.emission) == Shape{segment, freeColumn} &&
           lookup(p.sweep.getYieldedValues()[0]) == Shape{p.depth, freeColumn};
  }
  // A scan with no final-state consumer can expose the sequence as a
  // tensor.insert_slice chain. Prove all writes are disjoint and cover
  // the entire result before bypassing that temporary in the owner.
  bool project(Operation *publish) {
    auto l = p.sweep;
    auto ins = l.getYieldedValues()[1].getDefiningOp<tensor::InsertSliceOp>();
    if (!ins || !ins.hasUnitStride() ||
        !l.getInitArgs()[1].getDefiningOp<tensor::EmptyOp>() ||
        ins.getDest() != l.getRegionIterArgs()[1] ||
        !l.getRegionIterArgs()[1].hasOneUse() || !l.getResult(0).hasOneUse() ||
        !l.getResult(1).hasOneUse())
      return false;
    auto data = publish->getOperand(p.reverse ? 3 : 1);
    if (auto *mul = data.getDefiningOp(); code(mul) == "mul") {
      if (mul->hasAttr("denormal-fp-math"))
        return false;
      p.scale = mul->getOperand(1);
      if (!p.scale.getType().isF32() || !isa<BlockArgument>(p.scale) ||
          p.scale.getParentBlock() != &p.fn.front())
        return false;
      data = mul->getOperand(0);
    }
    auto *project = data.getDefiningOp();
    if (name(project) != "kir.project" ||
        project->getAttrOfType<IntegerAttr>("key").getInt() != 0)
      return false;
    auto *pack = project->getOperand(0).getDefiningOp();
    if (name(pack) != "kir.pack" || pack->getNumOperands() != 2 ||
        pack->getOperand(0) != l.getResult(1) ||
        pack->getOperand(1) != l.getResult(0) ||
        !pack->getResult(0).hasOneUse())
      return false;
    auto axis =
        p.reverse ? reversed(publish, true) : view(publish, true, false, true);
    if (!axis)
      return false;
    p.output = publish->getOperand(0);
    p.timeAxis = *axis;
    p.emission = ins.getSource();
    p.columns = extents[p.output].back();
    auto *init = l.getInitArgs()[0].getDefiningOp();
    if (name(init) != "kir.full" || init->getNumOperands() != 3 ||
        !getElementTypeOrSelf(p.output).isF32())
      return false;
    p.depth = number(init->getOperand(1)).value_or(-1);
    auto offsets = ins.getMixedOffsets(), dims = ins.getMixedSizes();
    if (offsets.size() != 2 ||
        dyn_cast<Value>(offsets[0]) != l.getInductionVar() ||
        getConstantIntValue(offsets[1]) != 0 || !isa<Value>(dims[0]))
      return false;
    auto width = isa<Value>(dims[1]) ? number(cast<Value>(dims[1]))
                                     : getConstantIntValue(dims[1]);
    if (width != p.columns)
      return false;
    for (auto count : {p.step, p.length % p.step}) {
      if (!count)
        continue;
      active = count;
      auto size = number(cast<Value>(dims[0]));
      active = 0;
      if (size != count)
        return false;
    }
    return true;
  }
  bool run(func::FuncOp fn, const RowMachine &machine) {
    p.fn = fn;
    if (!fn->hasAttr("kir.structured") || fn->hasAttr("kir.strict_numerics") ||
        !intentdsl::kir::permitsContraction(fn) ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    Block *scope = &fn.front();
    SmallVector<scf::ForOp> loops;
    SmallVector<Operation *> stores;
    while (true) {
      Operation *nested = nullptr;
      for (auto &op : scope->without_terminator()) {
        auto k = name(&op);
        if (k == "kir.forall") {
          if (nested)
            return false;
          nested = &op;
        } else if (auto loop = dyn_cast<scf::ForOp>(op))
          loops.push_back(loop);
        else if (k == "kir.view_store" || k == "kir.scatter_unique")
          stores.push_back(&op);
        else if (k != "kir.view_load" && k != "kir.gather" && !check(&op))
          return false;
      }
      if (!nested)
        break;
      if (!loops.empty() || !stores.empty())
        return false;
      auto *d = nested->getOperand(0).getDefiningOp();
      if (name(d) != "kir.domain" || number(d->getOperand(0)) != 0 ||
          number(d->getOperand(2)) != 1)
        return false;
      auto n = number(d->getOperand(1)).value_or(0);
      if (n <= 0 || n > INT32_MAX)
        return false;
      p.outer.push_back(n);
      scope = &nested->getRegion(0).front();
      owners.push_back(scope->getArgument(0));
    }
    if (owners.empty() || loops.empty() || loops.size() != stores.size())
      return false;
    auto outer = p.outer;
    for (auto [loop, publish] : llvm::zip(loops, stores)) {
      p = Scan{};
      p.fn = fn;
      p.outer = outer;
      p.sweep = loop;
      if (!analyzeScan(publish, machine))
        return false;
      plans.push_back(std::move(p));
    }
    return true;
  }
  bool analyzeScan(Operation *publish, const RowMachine &machine) {
    auto l = p.sweep;
    if (number(l.getLowerBound()) != 0)
      return false;
    p.length = number(l.getUpperBound()).value_or(-1);
    p.step = number(l.getStep()).value_or(0);
    if (p.length <= 0 || p.length > INT32_MAX || p.step <= 0 || p.step > 256)
      return false;
    p.reverse = name(publish) == "kir.scatter_unique";
    if (l.getNumResults() == 2) {
      if (!project(publish))
        return false;
    } else {
      if (p.reverse || l.getNumResults() != 1 || !l.getResult(0).hasOneUse() ||
          publish->getOperand(1) != l.getResult(0) ||
          !view(publish, true, true))
        return false;
      p.final = publish->getOperand(0);
      auto &shape = extents[p.final];
      p.depth = shape[shape.size() - 2];
      p.columns = shape.back();
      if (!getElementTypeOrSelf(p.final).isF32())
        return false;
    }
    if (p.depth <= 0 || p.depth > 4096)
      return false;
    auto *init = l.getInitArgs()[0].getDefiningOp();
    if (name(init) == "kir.full") {
      if (init->getNumOperands() != 3 || !zero(init->getOperand(0)) ||
          number(init->getOperand(1)) != p.depth ||
          number(init->getOperand(2)) != p.columns)
        return false;
    } else if (p.final && name(init) == "kir.view_load" &&
               view(init, false, true)) {
      p.initial = init->getOperand(0);
      if (extents[p.initial] != extents[p.final] ||
          !getElementTypeOrSelf(p.initial).isF32())
        return false;
    } else
      return false;
    Value positions;
    for (auto &op : l.getBody()->without_terminator()) {
      if (auto x = dyn_cast<tensor::ExtractSliceOp>(op)) {
        if (!input(x, positions))
          return false;
      } else if (name(&op) == "kir.view_store") {
        auto axis = view(&op, true, false);
        if (!axis || p.output)
          return false;
        p.output = op.getOperand(0);
        p.emission = op.getOperand(1);
        p.timeAxis = *axis;
        if (extents[p.output].back() != p.columns ||
            !getElementTypeOrSelf(p.output).isF32())
          return false;
      } else if (!isMemoryEffectFree(&op))
        return false;
    }
    if (!p.output ||
        llvm::any_of(writes, [&](auto group) { return reads.contains(group); }))
      return false;
    bool matched = false;
    for (auto [v, in] : p.inputs)
      if (tryColumns(v, positions)) {
        matched = true;
        break;
      }
    if (!matched)
      return false;
    int64_t limit =
        machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    auto bytes = [&](int64_t width) {
      int64_t n = 0;
      for (auto [x, abstract] : p.shapes) {
        auto s = abstract.concrete(p.step, width);
        n += 4 * s.rows * s.cols;
      }
      return n;
    };
    p.width = std::min<int64_t>(64, p.columns);
    while (p.width > 1 && (p.columns % p.width || bytes(p.width) > limit))
      --p.width;
    return bytes(p.width) <= limit;
  }
};

struct ScanOwner {
  Scan &p;
  OpBuilder b;
  Location loc;
  Value zero, one, column, start, blank;
  Block *body;
  DenseMap<Value, Value> slots;
  explicit ScanOwner(Scan &p)
      : p(p), b(&p.fn.front().front()), loc(p.fn.getLoc()) {}
  Value idx(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value add(Value i, Value j) { return b.create<arith::AddIOp>(loc, i, j); }
  Value row(Value i, int64_t pitch) {
    return b.create<arith::MulIOp>(loc, i, idx(pitch));
  }
  Value widen(Value x) {
    if (x.getType().isF32())
      return x;
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), x);
  }
  Value half(Value x) {
    return b.create<arith::TruncFOp>(loc, b.getF16Type(), x);
  }
  Value get(Value x, Value at) {
    return b.create<memref::LoadOp>(loc, slots.lookup(x), ValueRange{at});
  }
  void put(Value x, Value at, Value v) {
    b.create<memref::StoreOp>(loc, v, slots.lookup(x), ValueRange{at});
  }
  template <typename F>
  void loop(int64_t n, int64_t stride, F emit, bool vector = false) {
    auto l = b.create<scf::ForOp>(loc, zero, idx(n),
                                  stride == 1 ? one : idx(stride));
    if (vector)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    emit(l.getInductionVar());
  }
  template <typename F> void each(Shape s, F emit) {
    loop(s.rows, 1, [&](Value i) {
      auto pos = row(i, s.cols);
      loop(s.cols, 1, [&](Value j) { emit(i, j, add(pos, j)); }, true);
    });
  }
  SmallVector<Value> coordinates(Value i, Value j, int64_t time, bool split,
                                 bool reversed = false) {
    SmallVector<Value> ix(body->getArguments());
    if (time < 0)
      ix.push_back(i);
    else {
      Value at = add(start, i);
      if (reversed)
        at = b.create<arith::SubIOp>(loc, idx(p.length - 1), at);
      ix.insert(ix.begin() + time, at);
    }
    ix.push_back(split ? add(column, j) : j);
    return ix;
  }
  void tick(Value time, int64_t members) {
    start = time;
    auto shape = [&](Value v) {
      return p.shapes.lookup(v).concrete(members, p.width);
    };
    for (auto [x, input] : p.inputs) {
      bool split = p.shapes.lookup(x).cols == freeColumn;
      each(shape(x), [&](Value i, Value j, Value at) {
        auto coords = coordinates(i, j, input.axis, split, input.reverse);
        Value v = widen(b.create<memref::LoadOp>(loc, input.arg, coords));
        if (input.scale)
          v = widen(half(b.create<arith::MulFOp>(loc, v, input.scalar)));
        put(x, at, v);
      });
    }
    for (auto *op : p.body) {
      Value v = op->getResult(0), lhs = op->getOperand(0);
      auto s = shape(v);
      auto k = name(op);
      if (k == "kir.tensor_contract") {
        b.create<PanelMatmul>(loc, slots.lookup(lhs),
                              slots.lookup(op->getOperand(1)), slots.lookup(v),
                              s.rows, s.cols, shape(lhs).cols, false, false,
                              false);
        continue;
      }
      auto tag = code(op);
      each(s, [&](Value i, Value j, Value at) {
        Value result;
        if (k == "kir.transpose") {
          result = get(lhs, add(row(j, s.rows), i));
        } else if (tag == "select") {
          auto keep =
              b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, i, j);
          result = b.create<arith::SelectOp>(loc, keep,
                                             get(op->getOperand(1), at), blank);
        } else if (tag == "cast") {
          auto a = get(lhs, at);
          result = getElementTypeOrSelf(v).isF16() ? widen(half(a)) : a;
        } else {
          auto a = get(lhs, at), c = get(op->getOperand(1), at);
          auto flags = kir::getFastMathFlags(op);
          if (tag == "sub")
            result = b.create<arith::SubFOp>(loc, a, c, flags);
          else
            result = b.create<arith::AddFOp>(loc, a, c, flags);
        }
        put(v, at, result);
      });
    }
    // The emission reads the incoming state. Publish the update only
    // after every use of that old state, including the last live segment.
    each(shape(p.emission), [&](Value i, Value j, Value at) {
      Value v = get(p.emission, at);
      if (p.scale)
        v = b.create<arith::MulFOp>(loc, v, p.scale);
      b.create<memref::StoreOp>(loc, v, p.output,
                                coordinates(i, j, p.timeAxis, true, p.reverse));
    });
    auto next = p.sweep.getYieldedValues()[0];
    loop(
        p.depth * p.width, 1,
        [&](Value ix) { put(p.state(), ix, get(next, ix)); }, true);
  }
  using Order = SmallVector<std::pair<Value, int64_t>>;
  static Order sortedSlots(Scan &scan) {
    Order slots;
    for (auto [v, abstract] : scan.shapes) {
      auto s = abstract.concrete(scan.step, scan.width);
      slots.emplace_back(v, s.rows * s.cols);
    }
    llvm::stable_sort(slots,
                      [](auto a, auto b) { return a.second > b.second; });
    return slots;
  }
  // Independent scans run consecutively in each owner. Reuse private slots
  // by decreasing capacity, accounting for the shared peak across all scans.
  bool run(MutableArrayRef<Scan> plans, const RowMachine &machine) {
    auto limit =
        machine.ownerStackBytes ? int64_t(machine.ownerStackBytes) : (1 << 20);
    SmallVector<int64_t> peak;
    while (true) {
      peak.clear();
      for (auto &scan : plans) {
        auto order = sortedSlots(scan);
        peak.resize(std::max(peak.size(), order.size()), 0);
        for (auto [i, entry] : llvm::enumerate(order))
          peak[i] = std::max(peak[i], entry.second);
      }
      int64_t total = 0;
      for (auto n : peak)
        total += n * 4;
      if (total <= limit)
        break;
      auto it = llvm::max_element(
          plans, [](auto &a, auto &b) { return a.width < b.width; });
      if (it->width <= 1)
        return false;
      do {
        --it->width;
      } while (it->columns % it->width);
    }
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < p.outer.size(); i++)
      axes.push_back(!p.final && int64_t(i) >= p.timeAxis ? i + 1 : i);
    auto dest = cast<BlockArgument>(p.final ? p.final : p.output);
    p.fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dest.getArgNumber()));
    auto space = b.create<OrderedOwnerSpace>(
        loc, SmallVector<Value>(axes.size(), dest), axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(p.width));
    body = &space.getBody().emplaceBlock();
    for (auto n : p.outer) {
      (void)n;
      body->addArgument(b.getIndexType(), loc);
    }
    b.setInsertionPointToStart(body);
    SmallVector<Value> scratch;
    for (auto n : peak)
      scratch.push_back(b.create<memref::AllocaOp>(
          loc, MemRefType::get({n}, b.getF32Type())));
    for (auto &plan : plans) {
      ScanOwner next(plan);
      next.body = body;
      next.b.setInsertionPointToEnd(body);
      for (auto [i, entry] : llvm::enumerate(sortedSlots(plan)))
        next.slots[entry.first] = scratch[i];
      next.emit();
    }
    b.setInsertionPointToEnd(body);
    b.create<end>(loc);
    auto &entry = p.fn.front();
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    p.fn->removeAttr("kir.structured");
    return true;
  }
  void emit() {
    zero = idx(0);
    one = idx(1);
    blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    loop(p.columns, p.width, [&](Value first) {
      column = first;
      each({p.depth, p.width}, [&](Value i, Value j, Value at) {
        Value init = blank;
        if (p.initial)
          init = b.create<memref::LoadOp>(loc, p.initial,
                                          coordinates(i, j, -1, true));
        put(p.state(), at, init);
      });
      int64_t tail = p.length % p.step;
      if (p.length > tail)
        loop(p.length - tail, p.step, [&](Value t) { tick(t, p.step); });
      if (tail)
        tick(idx(p.length - tail), tail);
      if (p.final)
        each({p.depth, p.width}, [&](Value i, Value j, Value at) {
          b.create<memref::StoreOp>(loc, get(p.state(), at), p.final,
                                    coordinates(i, j, -1, true));
        });
    });
  }
};

struct ScalarPanels : PassWrapper<ScalarPanels, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScalarPanels)
  void runOnOperation() final {
    getOperation().walk([](PanelMatmul op) {
      if (op->hasAttr("cpu.register_panel") || op->hasAttr("cpu.prepared_panel"))
        return;
      auto loc = op.getLoc();
      OpBuilder b(op);
      auto idx = [&](int64_t n) {
        return b.create<arith::ConstantIndexOp>(loc, n);
      };
      Value zero = idx(0), one = idx(1);
      auto offset = [&](Value i, Value j, int64_t pitch) {
        return b.create<arith::AddIOp>(
            loc, b.create<arith::MulIOp>(loc, i, idx(pitch)), j);
      };
      auto load = [&](Value base, Value at) {
        return b.create<memref::LoadOp>(loc, base, ValueRange{at});
      };
      auto rows = b.create<scf::ForOp>(loc, zero, idx(op.getM()), one);
      b.setInsertionPointToStart(rows.getBody());
      auto cols = b.create<scf::ForOp>(loc, zero, idx(op.getN()), one);
      b.setInsertionPointToStart(cols.getBody());
      Value i = rows.getInductionVar(), j = cols.getInductionVar();
      if (op.getRowOrigin())
        i = b.create<arith::AddIOp>(loc, i, idx(op.getRowOrigin()));
      Value at = offset(i, j, op.getN());
      if (Value column = op.getDstColumn())
        at = offset(column, at, op.getM());
      Value seed;
      if (op.getAccumulate()) {
        seed = load(op.getDst(), at);
        if (auto scale = op.getRowScale())
          seed = b.create<arith::MulFOp>(loc, load(scale, i), seed);
      } else
        seed = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
      auto dot = b.create<scf::ForOp>(
          loc, zero, idx(op.getK()), one, ValueRange{seed},
          [&](OpBuilder &inner, Location, Value k, ValueRange acc) {
            OpBuilder::InsertionGuard guard(b);
            b.restoreInsertionPoint(inner.saveInsertionPoint());
            auto a = load(op.getLhs(), op.getTransposeLhs()
                                           ? offset(k, i, op.getM())
                                           : offset(i, k, op.getK()));
            auto y = load(op.getRhs(), op.getTransposeRhs()
                                           ? offset(j, k, op.getK())
                                           : offset(k, j, op.getN()));
            auto product = b.create<arith::MulFOp>(loc, a, y);
            Value sum = b.create<arith::AddFOp>(loc, acc.front(), product);
            b.create<scf::YieldOp>(loc, sum);
          });
      b.create<memref::StoreOp>(loc, dot.getResult(0), op.getDst(),
                                ValueRange{at});
      op.erase();
    });
  }
};
} // namespace

bool formPanelScan(func::FuncOp fn, const CallFacts &facts,
                   const RowMachine &machine) {
  Analyze plan(facts);
  if (!plan.run(fn, machine))
    return false;
  return ScanOwner(plan.plans.front()).run(plan.plans, machine);
}

void addPanelMatmulKernels(OpPassManager &, const compiler::TargetProfile &);
void addPanelScanProducts(OpPassManager &pm,
                          const compiler::TargetProfile &profile) {
  addPanelMatmulKernels(pm, profile);
  pm.addPass(std::make_unique<ScalarPanels>());
}
} // namespace intentdsl::cpu
