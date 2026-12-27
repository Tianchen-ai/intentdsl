#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"
#include "intentdsl/levels/structured/shared/ir/SegmentReduction.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

#include <map>
#include <vector>

namespace intentdsl::shared {
using namespace mlir;
namespace {
kir::Map map(Value value, StringRef code) {
  auto op = value ? value.getDefiningOp<kir::Map>() : kir::Map();
  return op && op.getOpcode() == code && !op->hasAttr("saturate") ? op
                                                                  : kir::Map();
}

Value row(Value column) {
  auto slice = column.getDefiningOp<kir::slice>();
  return slice && slice.getLayout() == "an" ? slice->getOperand(0) : Value{};
}

bool zero(Value v) {
  if (auto fill = v.getDefiningOp<kir::full>())
    v = fill->getOperand(0);
  auto c = v.getDefiningOp<kir::Constant>();
  if (!c)
    return false;
  if (auto flag = dyn_cast<BoolAttr>(c.getValue()))
    return !flag.getValue();
  auto f = dyn_cast<FloatAttr>(c.getValue());
  return f && f.getValue().isZero() && !f.getValue().isNegative();
}

bool negativeInfinity(Value v) {
  auto minus = map(v, "negate");
  auto c = (minus ? minus->getOperand(0) : v).getDefiningOp<kir::Constant>();
  auto f = c ? dyn_cast<FloatAttr>(c.getValue()) : FloatAttr();
  return f && f.getValue().isInfinity() &&
         f.getValue().isNegative() != bool(minus);
}

bool projected(Value v, Value source, Attribute key) {
  auto op = v ? v.getDefiningOp<kir::Project>() : kir::Project();
  return op && op.getAggregate() == source && op.getKey() == key;
}

SmallVector<Value> fields(Block &region, ArrayRef<Attribute> keys) {
  auto pack = region.back().getOperand(0).getDefiningOp<kir::Pack>();
  if (!pack || !pack.getNamesAttr())
    return {};
  auto names = pack.getNamesAttr();
  SmallVector<Value> result;
  for (auto key : keys) {
    auto it = llvm::find(names, key);
    if (it == names.end())
      return {};
    result.push_back(pack->getOperand(it - names.begin()));
  }
  return result;
}

bool reduction(Value result, StringRef code, Value source) {
  auto op = result.getDefiningOp<kir::reduce>();
  if (!op || op.getAxis() != 1 || op->getOperand(0) != source)
    return false;
  auto &body = op.getCombine().front();
  auto combine = map(body.back().getOperand(0), code);
  return combine && llvm::equal(combine->getOperands(), body.getArguments()) &&
         (code == "maximum_num" ? negativeInfinity(op->getOperand(1))
                                : zero(op->getOperand(1)));
}

bool sameExponent(kir::Map op, kir::Map other) {
  return op && other && op.getOpcode() == other.getOpcode() &&
         op->getAttr("fastmath") == other->getAttr("fastmath") &&
         op->getAttr("denormal-fp-math") == other->getAttr("denormal-fp-math");
}

// Prove the local and incoming coefficients independently. It is not
// sufficient that both record fields merely multiply by some scalar.
bool rescale(Value scale, Value side, Value merged, Attribute valid,
             Attribute center, kir::Map exponent) {
  auto choose = map(scale, "select");
  if (!choose || !projected(choose->getOperand(0), side, valid) ||
      !zero(choose->getOperand(2)))
    return false;
  auto e = map(choose->getOperand(1), exponent.getOpcode());
  if (!sameExponent(e, exponent))
    return false;
  auto sub = map(e->getOperand(0), "sub");
  if (!sub || sub->getOperand(1) != merged)
    return false;
  auto old = map(sub->getOperand(0), "select");
  return old && projected(old->getOperand(0), side, valid) &&
         projected(old->getOperand(1), side, center) &&
         old->getOperand(2) == merged;
}

bool maximum(Value merged, Block &combine, Attribute valid, Attribute center) {
  auto outer = map(merged, "select");
  Value left = combine.getArgument(0), right = combine.getArgument(1);
  if (!outer || !projected(outer->getOperand(0), right, valid))
    return false;
  auto init = map(outer->getOperand(2), "select");
  auto peak = map(outer->getOperand(1), "maximum_num");
  if (!peak)
    peak = map(outer->getOperand(1), "maximum");
  return init && projected(init->getOperand(0), left, valid) &&
         projected(init->getOperand(1), left, center) &&
         projected(init->getOperand(2), right, center) && peak &&
         peak->getOperand(0) == init.getValue() &&
         projected(peak->getOperand(1), right, center);
}

// A term has a degree in (weight, centered coordinate, scale, shift)
// and a count of independent reductions. Products of sums are nonlinear
// and cannot be moved under a reduction. Coefficients count repeated terms.
// The remaining dimensions are opaque, origin-independent SSA factors.
// Keep each distinct value separate even if their types or shapes agree.
using Powers = std::vector<unsigned>;
using Polynomial = std::map<Powers, uint64_t>;
using Expression = std::optional<Polynomial>;
Polynomial atom(unsigned axis) {
  Powers term(std::max(5u, axis + 1), 0);
  term[axis] = 1;
  return {{term, 1}};
}

Expression compose(const Expression &a, const Expression &b, bool product) {
  if (!a || !b)
    return {};
  Polynomial result;
  // Bound work on pathological SSA DAGs. A failed proof leaves this field
  // on the original basis, including the entire authored merge.
  if (a->size() * b->size() > 256)
    return {};
  if (!product) {
    result = *a;
    for (auto &[key, n] : *b)
      if (__builtin_add_overflow(result[key], n, &result[key]))
        return {};
  } else {
    for (auto &[x, m] : *a)
      for (auto &[y, n] : *b) {
        Powers key = x;
        key.resize(std::max(x.size(), y.size()), 0);
        for (unsigned i = 0; i < y.size(); ++i)
          if (__builtin_add_overflow(key[i], y[i], &key[i]))
            return {};
        uint64_t coeff;
        if (key[4] > 1 || __builtin_mul_overflow(m, n, &coeff) ||
            __builtin_add_overflow(result[key], coeff, &result[key]))
          return {};
      }
  }
  return result;
}

struct Algebra {
  DenseMap<Value, Expression> known;
  Expression evaluate(Value v) {
    if (auto it = known.find(v); it != known.end())
      return it->second;
    auto times = map(v, "mul");
    auto op = times ? times : map(v, "add");
    Expression result;
    if (op)
      result = compose(evaluate(op->getOperand(0)), evaluate(op->getOperand(1)),
                       bool(times));
    known[v] = result;
    return result;
  }
  Expression sumOf(Value field) {
    auto sum = field.getDefiningOp<kir::reduce>();
    if (!sum || !reduction(field, "add", sum->getOperand(0)))
      return {};
    return compose(evaluate(sum->getOperand(0)), atom(4), true);
  }
};

// Prove the commuting diagram for a change of reference. Evaluate the
// summary at w' = a*w and x' = x+delta, then compare with *both* sides
// of the actual merge using their own SSA definitions of a and delta.
SmallVector<NormalizedMoment::Field>
classify(const SegmentReduction &d, ArrayRef<Value> part, ArrayRef<Value> next,
         Value weight, Value centered, Value shift, Value origin,
         ArrayRef<Value> factors) {
  Algebra local, rebased;
  local.known[weight] = atom(0);
  rebased.known[weight] = compose(atom(0), atom(2), true);
  local.known[centered] = local.known[shift] = atom(1);
  rebased.known[centered] = rebased.known[shift] =
      compose(atom(1), atom(3), false);
  // A mask, score or payload can multiply any power. Treat the factor as
  // unchanged only if no path reaches the origin being substituted. Never
  // hide dependencies captured by region bodies in an opaque factor.
  DenseSet<Value> dependent{origin};
  unsigned axis = 5;
  auto &summary = d.fold->getRegion(0).front();
  for (auto arg : summary.getArguments())
    local.known[arg] = rebased.known[arg] = atom(axis++);
  for (auto &op : summary.without_terminator()) {
    if (op.getNumRegions() || llvm::any_of(op.getOperands(), [&](Value v) {
          return dependent.contains(v);
        })) {
      dependent.insert(op.getResults().begin(), op.getResults().end());
      continue;
    }
    for (Value v : op.getResults())
      if (!dependent.contains(v) && !local.known.count(v))
        local.known[v] = rebased.known[v] = atom(axis++);
  }
  // A zero-filled selection is linear in the selected contribution if
  // its predicate is invariant under the change of origin. Use a formal
  // independent factor only in the proof. Keep the select in execution:
  // multiplying a NaN by zero would change its meaning.
  for (auto &op : summary.without_terminator()) {
    if (op.getNumResults() != 1 || !map(op.getResult(0), "select") ||
        !dependent.contains(op.getResult(0)) || dependent.contains(op.getOperand(0)))
      continue;
    Value v = op.getResult(0);
    if (local.known.count(v))
      continue;
    for (unsigned side : {1u, 2u}) {
      if (!zero(op.getOperand(3 - side)))
        continue;
      auto selector = atom(axis++);
      for (auto *basis : {&local, &rebased})
        basis->known[v] = compose(selector, basis->evaluate(op.getOperand(side)), true);
      break;
    }
  }
  Algebra merge[2];
  auto &body = d.fold->getRegion(1).front();
  for (unsigned side : {0u, 1u}) {
    auto factor = factors[side];
    merge[side].known[factor] = atom(2);
    auto exp = factor.getDefiningOp()->getOperand(1).getDefiningOp();
    merge[side].known[exp->getOperand(0)] = atom(3);
    for (auto *use : body.getArgument(side).getUsers()) {
      auto field = dyn_cast<kir::Project>(use);
      if (!field)
        continue;
      auto it = llvm::find(d.keys, field.getKey());
      if (it != d.keys.end())
        merge[side].known[use->getResult(0)] =
            local.sumOf(part[it - d.keys.begin()]);
    }
  }
  SmallVector<NormalizedMoment::Field> fields;
  for (auto [i, v] : llvm::enumerate(part)) {
    auto add = map(next[i], "add");
    auto expected = rebased.sumOf(v);
    if (!add || !expected || !zero(d.initial[i]))
      continue;
    // Each term must vanish on excluded members, including any translated
    // coordinate whose fill does not undergo the change of reference.
    if (llvm::any_of(*expected, [](const auto &t) { return !t.first[0]; }))
      continue;
    bool translated =
        llvm::any_of(*expected, [](const auto &t) { return t.first[3]; });
    for (unsigned lhs : {0u, 1u}) {
      if (merge[0].evaluate(add->getOperand(lhs)) != expected ||
          merge[1].evaluate(add->getOperand(1 - lhs)) != expected)
        continue;
      fields.push_back({unsigned(i), translated, add->getOperand(lhs)});
      break;
    }
  }
  return fields;
}
} // namespace

std::optional<NormalizedMoment>
NormalizedMoment::match(const SegmentReduction &d, bool unmasked, bool allowUnrounded) {
  auto fold = dyn_cast_or_null<kir::RegionFold>(d.fold);
  auto fn = d.function;
  if (!fold || (!unmasked && !fold.getNormalized().value_or(false)) ||
      !d.hasMatrixInput() || fn->hasAttr("kir.strict_numerics") ||
      fn->getAttr("kir.normalization") != StringAttr::get(fn.getContext(), "online-eligible") ||
      fn->getAttr("kir.fp_contract") != StringAttr::get(fn.getContext(), "on") ||
      d.initial.size() != d.keys.size())
    return {};
  auto &combine = fold.getCombine().front();
  auto part = fields(fold.getSummarize().front(), d.keys);
  auto next = fields(combine, d.keys);
  unsigned count = d.keys.size();
  if (part.size() != count || next.size() != count)
    return {};

  // Recover roles from dependencies. A row guard protects empty summaries
  // even when a masked product would read a nonfinite payload.
  auto find = [&](Value field) {
    return unsigned(llvm::find(part, field) - part.begin());
  };
  unsigned moment = count;
  for (auto [i, value] : llvm::enumerate(part)) {
    auto t = dyn_cast<RankedTensorType>(value.getType());
    if (t && t.getRank() == 2 && t.getElementType().isF32())
      moment = i;
  }
  if (moment == count)
    return {};
  auto guard = map(part[moment], "select");
  if (!guard || !zero(guard->getOperand(2)))
    return {};
  Value present = row(guard->getOperand(0));
  unsigned valid = find(present);
  auto product = guard->getOperand(1).getDefiningOp<kir::tensor_contract>();
  if (valid == count || !product || product.getInit() ||
      !product.getValue().hasOneUse() || !isa<BlockArgument>(product.getRhs()))
    return {};
  auto cast = map(product.getLhs(), "cast");
  Value weight = cast ? cast->getOperand(0) : product.getLhs();
  if (!getElementTypeOrSelf(weight).isF32() ||
      (!cast && (!allowUnrounded || d.elementBits != 32)) ||
      (cast && !(getElementTypeOrSelf(cast.getValue()).isF16() ||
                 getElementTypeOrSelf(cast.getValue()).isBF16())))
    return {};
  auto mask = map(weight, "select");
  if (unmasked ? bool(mask) : (!mask || !zero(mask->getOperand(2))))
    return {};
  auto exponent = map(unmasked ? weight : mask->getOperand(1), "exp2");
  if (!exponent)
    exponent = map(unmasked ? weight : mask->getOperand(1), "exp");
  if (!exponent)
    return {};
  Value centered = exponent->getOperand(0);
  auto guarded = map(centered, "select");
  if (guarded && (unmasked || guarded->getOperand(0) != mask->getOperand(0) ||
                  !zero(guarded->getOperand(2))))
    return {};
  auto shift = map(guarded ? guarded->getOperand(1) : centered, "sub");
  if (!shift)
    return {};
  Value origin = row(shift->getOperand(1));
  unsigned center = find(origin);
  auto local = map(origin, "select");
  if (center == count || !local || local->getOperand(0) != present ||
      !zero(local->getOperand(2)))
    return {};
  auto peak = local->getOperand(1).getDefiningOp<kir::reduce>();
  if (!peak)
    return {};
  Value score = peak->getOperand(0);
  auto masked = map(score, "select");
  if (unmasked) {
    if (masked || shift->getOperand(0) != score)
      return {};
  } else if (!masked || masked->getOperand(0) != mask->getOperand(0) ||
             !negativeInfinity(masked->getOperand(2)) ||
             (shift->getOperand(0) != score &&
              (!guarded || shift->getOperand(0) != masked->getOperand(1))))
    return {};
  auto test = map(present, "gt");
  bool peakValid = test && test->getOperand(0) == local->getOperand(1) &&
                   negativeInfinity(test->getOperand(1));
  // Membership must be the very same predicate that guards the score
  // and weight. A comparison of the peak with -inf is data-dependent.
  bool anyMember = !unmasked && reduction(present, "logical_or", mask->getOperand(0));
  if ((!peakValid && !anyMember) ||
      !reduction(local->getOperand(1), "maximum_num", score))
    return {};
  unsigned mass = count;
  for (auto [i, value] : llvm::enumerate(part))
    if (reduction(value, "add", weight))
      mass = i;
  if (mass == count || !zero(d.initial[moment]) || !zero(d.initial[valid]) ||
      !zero(d.initial[center]) || !zero(d.initial[mass]))
    return {};
  auto any = map(next[valid], "logical_or");
  if (!any ||
      !projected(any->getOperand(0), combine.getArgument(0), d.keys[valid]) ||
      !projected(any->getOperand(1), combine.getArgument(1), d.keys[valid]) ||
      !maximum(next[center], combine, d.keys[valid], d.keys[center]))
    return {};

  auto addMass = map(next[mass], "add"), addMoment = map(next[moment], "add");
  if (!addMass || !addMoment)
    return {};
  SmallVector<Value> factors;
  for (unsigned side : {0u, 1u}) {
    auto a = map(addMass->getOperand(side), "mul");
    auto b = map(addMoment->getOperand(side), "mul");
    auto source = combine.getArgument(side);
    if (!a || !b || !projected(a->getOperand(1), source, d.keys[mass]) ||
        !projected(b->getOperand(1), source, d.keys[moment]) ||
        row(b->getOperand(0)) != a->getOperand(0) ||
        !rescale(a->getOperand(0), source, next[center], d.keys[valid],
                 d.keys[center], exponent))
      return {};
    factors.push_back(a->getOperand(0));
  }
  auto roles = classify(d, part, next, weight, centered, shift.getValue(),
                        origin, factors);
  if (llvm::none_of(roles, [&](auto r) { return r.index == mass; }))
    return {};
  return NormalizedMoment{valid,
                          center,
                          mass,
                          moment,
                          unmasked ? Value{} : mask->getOperand(0),
                          score,
                          weight,
                          origin,
                          present,
                          anyMember,
                          next[center],
                          next[valid],
                          addMoment->getOperand(0),
                          product,
                          std::move(part),
                          std::move(next),
                          std::move(roles)};
}

// Intersections of half-open bounds on the logical member axis. Do not
// infer a member coordinate from the shape of a row or from the score.
// Keep signed scalar slots, not the values observed at specialization.
static ArrayAttr memberBounds(const SegmentReduction &d, Value predicate) {
  auto &body = d.fold->getRegion(0).front();
  auto fn = d.function;
  Builder b(fn.getContext());
  auto input = [&](Value v, SegmentInput::Role role) -> Value {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &body || arg.getArgNumber() >= d.inputs.size())
      return {};
    auto &source = d.inputs[arg.getArgNumber()];
    return source.role == role ? source.value : Value{};
  };
  SmallVector<Attribute> result;
  SmallVector<Value> work{predicate};
  DenseSet<Value> seen;
  while (!work.empty()) {
    auto v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (!getElementTypeOrSelf(v).isInteger(1))
      return {};
    if (auto slice = v.getDefiningOp<kir::slice>()) {
      if (slice.getLayout() != "na")
        return {};
      work.push_back(slice->getOperand(0));
      continue;
    }
    auto op = v.getDefiningOp<kir::Map>();
    if (!op || op->hasAttr("saturate") || op->getNumOperands() != 2)
      return {};
    auto code = op.getOpcode();
    if (code == "logical_and" || code == "bit_and") {
      llvm::append_range(work, op->getOperands());
      continue;
    }
    bool flipped = code == "le" || code == "gt";
    if ((!flipped && code != "ge" && code != "lt") ||
        !input(op->getOperand(flipped), SegmentInput::MemberCoordinates))
      return {};
    auto bound = map(op->getOperand(!flipped), "cast");
    if (!bound || !bound.getValue().getType().isIndex())
      return {};
    Value value = input(bound->getOperand(0), SegmentInput::Scalar);
    auto arg = dyn_cast_if_present<BlockArgument>(value);
    if (!arg || arg.getOwner() != &fn.front() ||
        !(arg.getType().isInteger(32) || arg.getType().isInteger(64)))
      return {};
    bool lower = code == "ge" || code == "le";
    result.push_back(b.getArrayAttr({b.getStringAttr(lower ? "ge" : "lt"),
                                     b.getI64IntegerAttr(arg.getArgNumber())}));
  }
  return result.empty() ? ArrayAttr{} : b.getArrayAttr(result);
}

// Preserve scalar dependencies across the projection boundary. The leaves
// name proven algebraic roles, never author field names. Only a closed
// pure FP32 expression may move into the shared score sweep.
static ArrayAttr fieldExpressions(const SegmentReduction &d,
                                  const NormalizedMoment &p,
                                  Value denominator) {
  auto fn = d.function;
  Builder b(fn.getContext());
  DenseMap<Value, Attribute> inputs;
  SmallVector<Attribute> nodes, local, carry, outputs;
  DenseMap<Value, Attribute> cache;
  auto ref = [&](int64_t i) { return b.getI64IntegerAttr(i); };
  auto leaf = [&](StringRef role) { return b.getStringAttr(role); };
  auto expr = [&](auto &self, Value v) -> Attribute {
    if (auto x = inputs.lookup(v))
      return x;
    if (auto x = cache.lookup(v))
      return x;
    if (!getElementTypeOrSelf(v).isF32())
      return {};
    if (auto c = v.getDefiningOp<kir::Constant>())
      return dyn_cast<FloatAttr>(c.getValue());
    auto op = v.getDefiningOp<kir::Map>();
    if (op && op.getOpcode() == "select" && !op->hasAttr("saturate") &&
        op->getBlock() == &d.fold->getRegion(0).front() && zero(op->getOperand(2))) {
      auto bounds = memberBounds(d, op->getOperand(0));
      auto term = self(self, op->getOperand(1));
      if (!bounds || !term)
        return {};
      auto index = ref(nodes.size());
      nodes.push_back(b.getArrayAttr({leaf("restrict"), term, bounds}));
      return cache[v] = index;
    }
    if (!op || op->hasAttr("saturate") || op->hasAttr("denormal-fp-math") ||
        op->hasAttr("fastmath") ||
        !llvm::is_contained(
            ArrayRef<StringRef>{"add", "sub", "mul", "fdiv", "log"},
            op.getOpcode()))
      return {};
    SmallVector<Attribute> args{leaf(op.getOpcode())};
    for (Value x : op->getOperands()) {
      auto term = self(self, x);
      if (!term)
        return {};
      args.push_back(term);
    }
    auto index = ref(nodes.size());
    nodes.push_back(b.getArrayAttr(args));
    return cache[v] = index;
  };
  SmallVector<unsigned> fields{p.mass};
  for (auto &r : p.rebased)
    if (r.index != p.mass)
      fields.push_back(r.index);
  if (fields.size() + 3 != p.local.size())
    return {};
  auto mask = map(p.weight, "select");
  if (!mask)
    return {};
  auto centered = mask->getOperand(1).getDefiningOp()->getOperand(0);
  // A masked-out centered coordinate has an explicitly defined zero.
  // Do not infer that 0 * -infinity is zero.
  if (map(centered, "select"))
    inputs[centered] = leaf("centered");
  inputs[p.weight] = leaf("weight");
  auto section = [&](ArrayRef<Attribute> roots) {
    auto result =
        b.getArrayAttr({b.getArrayAttr(nodes), b.getArrayAttr(roots)});
    nodes.clear();
    inputs.clear();
    cache.clear();
    return result;
  };
  for (unsigned i : fields) {
    auto sum = p.local[i].getDefiningOp<kir::reduce>();
    if (!sum)
      return {};
    auto term = expr(expr, sum->getOperand(0));
    if (!term)
      return {};
    local.push_back(term);
  }
  auto partial = section(local);
  auto &region = d.fold->getRegion(1).front();
  auto factor =
      map(map(p.merged[p.mass], "add")->getOperand(0), "mul")->getOperand(0);
  inputs[factor] = leaf("scale");
  inputs[factor.getDefiningOp()->getOperand(1).getDefiningOp()->getOperand(0)] =
      leaf("shift");
  auto bind = [&](Value source) {
    for (auto *op : source.getUsers()) {
      auto read = dyn_cast<kir::Project>(op);
      if (!read)
        continue;
      for (auto [n, i] : llvm::enumerate(fields))
        if (read.getKey() == d.keys[i])
          inputs[op->getResult(0)] = ref(-1 - int64_t(n));
    }
  };
  bind(region.getArgument(0));
  for (unsigned i : fields) {
    auto r =
        llvm::find_if(p.rebased, [&](const auto &f) { return f.index == i; });
    if (r == p.rebased.end())
      return {};
    auto term = expr(expr, r->carry);
    if (!term)
      return {};
    carry.push_back(term);
  }
  auto update = section(carry);
  bind(d.fold->getResult(0));
  inputs[denominator] = leaf("denominator");
  for (auto *store : llvm::drop_begin(d.stores)) {
    auto arg = dyn_cast<BlockArgument>(store->getOperand(0));
    if (!arg || arg.getOwner() != &fn.front() ||
        !getElementTypeOrSelf(arg).isF32() ||
        cast<MemRefType>(arg.getType()).getRank() !=
            int64_t(d.outer.size() + 1))
      return {};
    auto value = expr(expr, store->getOperand(1));
    if (!value)
      return {};
    outputs.push_back(b.getArrayAttr({ref(arg.getArgNumber()), value}));
  }
  return b.getArrayAttr({partial, update, section(outputs)});
}

std::optional<ProductBinding> ProductBinding::get(
    const SegmentReduction &d, const NormalizedMoment &p,
    SmallVectorImpl<ScoreTerm> *terms, SmallVectorImpl<ScoreStep> *steps) {
  if (!d.fold || d.stores.empty() || (d.indexed && !terms))
    return {};
  auto fn = d.function;
  auto &body = d.fold->getRegion(0).front();
  SmallVector<int64_t> groups;
  auto input = [&](Value value, SegmentInput::Role role) -> Value {
    auto arg = dyn_cast<BlockArgument>(value);
    if (!arg || arg.getOwner() != &body || arg.getArgNumber() >= d.inputs.size())
      return {};
    auto &in = d.inputs[arg.getArgNumber()];
    if (in.role != role)
      return {};
    if (role == SegmentInput::Members) {
      if (groups.empty() || (terms && !d.indexed))
        groups.assign(in.groups.begin(), in.groups.end());
      if (!llvm::equal(in.groups, groups))
        return {};
    } else if (llvm::any_of(in.groups, [](auto n) { return n != 1; }))
      return {};
    if (role == SegmentInput::Scalar)
      return in.value;
    if (d.indexed && in.value.getDefiningOp<kir::Gather>())
      return in.value;
    auto load = in.value.getDefiningOp<kir::view_load>();
    return load ? load->getOperand(0) : Value{};
  };
  auto masked = map(p.score, "select");
  auto scaled = map(masked ? masked->getOperand(1) : p.score, "mul");
  auto type = getElementTypeOrSelf(p.product->getOperand(0));
  Value power = p.member ? map(p.weight, "select")->getOperand(1) : p.weight;
  bool natural = type.isF32() || (d.indexed && map(power, "exp"));
  auto exponent = map(power, natural ? "exp" : "exp2");
  if (!scaled || !exponent || (natural && (!p.memberValidity || !p.member)) ||
      (!natural && (kir::getDenormalFpMath(exponent) != "preserve-sign" ||
                    !kir::hasFastMath(exponent, arith::FastMathFlags::afn))))
    return {};
  SmallVector<Value> products;
  Value dot = scaled->getOperand(0);
  SmallVector<ScoreStep> chain;
  if (steps) {
    // Peel only a single data path. The consumer clones each map in
    // source order, including its local math and denormal attributes.
    // None of these permissions apply to a contraction, another map
    // or the final scale. Do not fold scales together or commute an
    // operation through a sum, a mask, or a precision change.
    while (auto point = dot.getDefiningOp<kir::Map>()) {
      auto code = point->getAttrOfType<StringAttr>("opcode").getValue();
      if (point->hasAttr("saturate") || !getElementTypeOrSelf(dot).isF32())
        return {};
      Value param;
      if (code == "mul" || code == "fdiv" || code == "add" || code == "sub") {
        param = input(point->getOperand(1), SegmentInput::Scalar);
        if (!param)
          break; // A sum of contractions is bound separately below.
        if (!param.getType().isF32() || !isa<BlockArgument>(param) ||
            param.getParentBlock() != &fn.front())
          return {};
      } else if (code != "tanh" && code != "negate" && code != "abs")
        return {};
      if (point->getNumOperands() != (param ? 2u : 1u) ||
          !getElementTypeOrSelf(point->getOperand(0)).isF32())
        return {};
      chain.push_back({point, param});
      dot = point->getOperand(0);
    }
  }
  if (terms) {
    while (auto add = map(dot, "add")) {
      if (add->hasAttr("fastmath") || add->hasAttr("denormal-fp-math") ||
          !getElementTypeOrSelf(dot).isF32())
        return {};
      products.push_back(add->getOperand(1));
      dot = add->getOperand(0);
    }
  }
  products.push_back(dot);
  auto scale = map(scaled->getOperand(1), "mul");
  if (!natural && !scale)
    return {};
  Builder b(fn.getContext());
  FloatAttr factor = b.getF32FloatAttr(1);
  auto scalar = input(natural ? scaled->getOperand(1) : scale->getOperand(0), SegmentInput::Scalar);
  if (!natural) {
    auto c = scale->getOperand(1).getDefiningOp<kir::Constant>();
    if (!c || !(factor = dyn_cast<FloatAttr>(c.getValue())))
      return {};
  }
  SmallVector<ScoreTerm> bound;
  for (auto product : llvm::reverse(products)) {
    auto score = product.getDefiningOp<kir::tensor_contract>();
    if (!score || score.getInit())
      return {};
    auto transpose = score.getRhs().getDefiningOp<kir::transpose>();
    if (!transpose)
      return {};
    auto rows = input(score.getLhs(), SegmentInput::Rows);
    auto keys = input(transpose->getOperand(0), SegmentInput::Members);
    if (!rows || !keys)
      return {};
    unsigned slot = cast<BlockArgument>(score.getLhs()).getArgNumber();
    auto depth = d.inputs[slot].payload;
    if (terms) {
      unsigned rhs = cast<BlockArgument>(transpose->getOperand(0)).getArgNumber();
      if (!depth || depth != d.inputs[rhs].payload ||
          !getElementTypeOrSelf(product).isF32() || score->hasAttr("fastmath") ||
          score->hasAttr("denormal-fp-math"))
        return {};
    }
    bound.push_back({rows, keys, depth, groups});
  }
  auto rows = bound.front().rows, keys = bound.front().keys;
  auto values = input(p.product->getOperand(1), SegmentInput::Members);
  auto result = d.stores.front()->getOperand(0);
  if (!scalar || !rows || !keys || !values ||
      scalar.getParentBlock() != &fn.front() || !isa<BlockArgument>(scalar) ||
      !scalar.getType().isF32())
    return {};
  Value record = d.fold->getResult(0);
  auto published = d.stores.front()->getOperand(d.indexed ? 3 : 1);
  bool reciprocalProduct = false;
  if (d.indexed) {
    // Local probability precision and published partial precision are
    // independent. Only a final conversion of the FP32 result may move
    // to the output store. A conversion inside the division cannot.
    auto storage = getElementTypeOrSelf(result);
    if (!storage.isF32() && !storage.isF16() && !storage.isBF16())
      return {};
    if (getElementTypeOrSelf(published) != storage)
      return {};
    if (auto castOut = map(published, "cast"))
      published = castOut->getOperand(0);
    if (!getElementTypeOrSelf(published).isF32())
      return {};
  } else if (natural) {
    auto guard = map(published, "select");
    if (!guard || !zero(guard->getOperand(2)) ||
        !projected(row(guard->getOperand(0)), record, d.keys[p.valid]))
      return {};
    published = guard->getOperand(1);
  } else {
    auto castOut = map(published, "cast");
    if (!castOut)
      return {};
    published = castOut->getOperand(0);
  }
  auto quotient = map(published, "fdiv");
  Value divisor;
  if (quotient && projected(quotient->getOperand(0), record, d.keys[p.moment]))
    divisor = row(quotient->getOperand(1));
  else if (terms && p.memberValidity) {
    // An authored reciprocal may be multiplied into the moment behind
    // the very same presence predicate. Preserve its original placement.
    auto guard = map(published, "select");
    if (!guard || !zero(guard->getOperand(2)) ||
        !projected(row(guard->getOperand(0)), record, d.keys[p.valid]))
      return {};
    Value body = guard->getOperand(1);
    if (auto direct = map(body, "fdiv"); d.indexed && direct &&
        projected(direct->getOperand(0), record, d.keys[p.moment])) {
      quotient = direct;
      divisor = row(quotient->getOperand(1));
    } else {
      auto product = map(body, "mul");
      if (!product || !projected(product->getOperand(0), record, d.keys[p.moment]))
        return {};
      quotient = map(row(product->getOperand(1)), "fdiv");
      if (!quotient)
        return {};
      auto unity = quotient->getOperand(0).getDefiningOp<kir::Constant>();
      if (!unity || unity.getValue() != b.getF32FloatAttr(1))
        return {};
      divisor = quotient->getOperand(1);
      reciprocalProduct = d.indexed.has_value();
    }
  } else
    return {};
  auto denom = map(divisor, "select");
  if (!denom || !projected(denom->getOperand(0), record, d.keys[p.valid]) ||
      !projected(denom->getOperand(1), record, d.keys[p.mass]))
    return {};
  auto empty = denom->getOperand(2).getDefiningOp<kir::Constant>();
  if (!empty || empty.getValue() != Builder(fn.getContext()).getF32FloatAttr(1))
    return {};
  Operation *logarithm = nullptr;
  FloatAttr logScale;
  if (d.indexed) {
    // A second publication may consume the log mass at the final origin.
    // Require the same denominator SSA and the matching exponential base.
    if (d.stores.size() > 2)
      return {};
    if (d.stores.size() == 2) {
      auto *store = d.stores[1];
      auto guard = map(store->getOperand(3), "select");
      if (!guard || !getElementTypeOrSelf(store->getOperand(0)).isF32() ||
          !projected(guard->getOperand(0), record, d.keys[p.valid]) ||
          !negativeInfinity(guard->getOperand(2)))
        return {};
      auto add = map(guard->getOperand(1), "add");
      if (!add || !projected(add->getOperand(0), record, d.keys[p.center]))
        return {};
      auto log = map(add->getOperand(1), natural ? "log" : "log2");
      if (!log && !natural) {
        // A change of base is a separate multiplication in the source.
        // Replacing it with log2 changes the rounded partial.
        auto convert = map(add->getOperand(1), "mul");
        if (!convert)
          return {};
        auto scale = convert->getOperand(1).getDefiningOp<kir::Constant>();
        logScale = b.getF32FloatAttr(1.4426950408889634);
        if (!scale || scale.getValue() != logScale)
          return {};
        log = map(convert->getOperand(0), "log");
      }
      if (!log || log->getOperand(0) != denom.getValue())
        return {};
      logarithm = log;
    }
  }
  if (terms)
    terms->assign(bound.begin(), bound.end());
  if (steps)
    steps->assign(chain.rbegin(), chain.rend());
  return ProductBinding{rows, keys, values, result, scalar, denom.getValue(), factor,
                        std::move(groups), type,
                        reciprocalProduct ||
                            (kir::hasFastMath(quotient, arith::FastMathFlags::arcp) &&
                             kir::allowsSignedFtz(quotient)), natural, logarithm, logScale};
}

// Recover operand roles and the publication before lazy projection splits
// a row reduction into one scalar loop and one loop per output coordinate.
// Only a complete dense reduction panel can use this representation.
void SegmentProducts::expose(const SegmentReduction &d,
                             const NormalizedMoment &p, const CallFacts &facts,
                             int64_t width, bool bounded, bool joined) {
  if (width <= 0 || d.members <= width || d.stores.empty() || d.products != 2 ||
      (d.elementBits != 16 && d.elementBits != 32) ||
      (p.member &&
       (!d.hasIdentitySuffix() || d.inclusivePrefixTest() != p.member)))
    return;
  auto binding = ProductBinding::get(d, p);
  if (!binding)
    return;
  auto &[rows, keys, values, result, scalar, denom, factor, groups, type, reciprocal,
         natural, logarithm, logScale] = *binding;
  auto fn = d.function;
  Builder b(fn.getContext());
  SmallVector<int64_t> args;
  for (auto v : {rows, keys, values, result}) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() ||
        getElementTypeOrSelf(v) != type)
      return;
    auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
    if (!info)
      return;
    auto *shape = info->getArray("shape"), *strides = info->getArray("strides");
    if (!shape || !strides || shape->size() != d.outer.size() + 2 ||
        shape->size() != strides->size())
      return;
    SmallVector<int64_t> expected = d.outer;
    if (args.size() == 1 || args.size() == 2) {
      if (groups.size() != expected.size())
        return;
      for (auto [i, n] : llvm::enumerate(groups)) {
        if (n < 1 || expected[i] % n)
          return;
        expected[i] /= n;
      }
    }
    expected.push_back(args.empty() || args.size() == 3 ? d.rows : d.members);
    expected.push_back(args.size() < 2 ? d.featureWidth : d.valueWidth);
    int64_t pitch = 1;
    for (size_t i = shape->size(); i-- > 0;) {
      auto size = (*shape)[i].getAsInteger();
      if (!size || *size <= 0 || *size != expected[i] ||
          (*strides)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, *size, &pitch))
        return;
    }
    args.push_back(arg.getArgNumber());
  }
  if (!type.isF16() && !type.isBF16() && !type.isF32())
    return;
  args.push_back(cast<BlockArgument>(scalar).getArgNumber());
  if (d.stores.size() > 1) {
    auto stats = fieldExpressions(d, p, denom);
    if (!stats)
      return;
    fn->setAttr("shared.product_fields", stats);
  }
  if (!p.member)
    fn->setAttr("shared.product_groups", b.getDenseI64ArrayAttr(groups));
  else if (llvm::any_of(groups, [](int64_t x) { return x != 1; }))
    fn->setAttr("shared.product_prefix_groups", b.getDenseI64ArrayAttr(groups));
  fn->setAttr("shared.product_views", b.getDenseI64ArrayAttr(args));
  if (reciprocal)
    fn->setAttr("shared.product_reciprocal", b.getUnitAttr());
  if (p.memberValidity)
    fn->setAttr("shared.product_membership", b.getUnitAttr());
  fn->setAttr("shared.product_segments",
              b.getDenseI64ArrayAttr({d.rows, d.members, d.featureWidth,
                                      d.valueWidth, width, bounded, joined}));
  fn->setAttr("shared.product_factor", factor);
}

bool FieldMaps::check(func::FuncOp fn, int64_t rank) {
  count = 1;
  if (!input)
    return true;
  llvm::SmallDenseSet<unsigned> destinations;
  if (input.size() != 3)
    return false;
  for (auto [phase, a] : llvm::enumerate(input)) {
    auto section = dyn_cast<ArrayAttr>(a);
    if (!section || section.size() != 2)
      return false;
    auto nodes = dyn_cast<ArrayAttr>(section[0]),
         roots = dyn_cast<ArrayAttr>(section[1]);
    if (!nodes || !roots || roots.empty())
      return false;
    if (!phase)
      count = roots.size();
    if (phase < 2 && int64_t(roots.size()) != count)
      return false;
    int64_t length = 0;
    auto valid = [&](Attribute v) {
      if (auto i = dyn_cast<IntegerAttr>(v))
        return i.getType().isInteger(64) && i.getInt() >= (phase ? -count : 0) && i.getInt() < length;
      if (auto f = dyn_cast<FloatAttr>(v))
        return f.getType().isF32();
      auto s = dyn_cast<StringAttr>(v);
      return s && (!phase       ? (s == "weight" || s == "centered")
                   : phase == 1 ? (s == "scale" || s == "shift")
                                : s == "denominator");
    };
    for (auto attr : nodes) {
      auto n = dyn_cast<ArrayAttr>(attr);
      if (!n || n.empty())
        return false;
      auto code = dyn_cast<StringAttr>(n[0]);
      if (code && code == "restrict") {
        if (phase || n.size() != 3 || !valid(n[1]))
          return false;
        auto bounds = dyn_cast<ArrayAttr>(n[2]);
        if (!bounds || bounds.empty())
          return false;
        for (auto entry : bounds) {
          auto edge = dyn_cast<ArrayAttr>(entry);
          if (!edge || edge.size() != 2)
            return false;
          auto test = dyn_cast<StringAttr>(edge[0]);
          auto slot = dyn_cast<IntegerAttr>(edge[1]);
          if (!test || (test != "ge" && test != "lt") || !slot ||
              !slot.getType().isInteger(64) || slot.getInt() < 0 ||
              slot.getInt() >= fn.getNumArguments())
            return false;
          auto type = fn.getArgument(slot.getInt()).getType();
          if (!type.isInteger(32) && !type.isInteger(64))
            return false;
        }
        ++length;
        continue;
      }
      if (!code ||
          !llvm::is_contained(
              ArrayRef<StringRef>{"mul", "add", "sub", "fdiv", "log"},
              code.getValue()) ||
          n.size() != (code == "log" ? 2u : 3u) ||
          !llvm::all_of(n.getValue().drop_front(), valid))
        return false;
      ++length;
    }
    for (auto root : roots) {
      if (phase == 2) {
        auto out = dyn_cast<ArrayAttr>(root);
        if (!out || out.size() != 2)
          return false;
        auto slot = dyn_cast<IntegerAttr>(out[0]);
        if (!slot || !slot.getType().isInteger(64) || slot.getInt() < 0 ||
            slot.getInt() >= fn.getNumArguments() ||
            !destinations.insert(unsigned(slot.getInt())).second)
          return false;
        auto t =
            dyn_cast<MemRefType>(fn.getArgument(slot.getInt()).getType());
        if (!t || !t.getElementType().isF32() || t.getRank() != rank)
          return false;
        root = out[1];
      }
      if (!valid(root))
        return false;
    }
  }
  return true;
}

SmallVector<Value> FieldMaps::apply(unsigned phase, Value first, Value second,
                                    ValueRange fields, Restrict restrictTerm) {
  if (!input) {
    if (!phase)
      return {first};
    if (phase == 1)
      return {b.create<arith::MulFOp>(loc, first, fields.front())};
    return {};
  }
  auto section = cast<ArrayAttr>(input[phase]);
  SmallVector<Value> values, results;
  auto resolve = [&](Attribute v) -> Value {
    if (auto leaf = dyn_cast<StringAttr>(v))
      return (leaf == "centered" || leaf == "shift") ? second : first;
    if (auto f = dyn_cast<FloatAttr>(v)) {
      if (auto packet = dyn_cast<VectorType>(first.getType()))
        return b.create<arith::ConstantOp>(loc, DenseElementsAttr::get(packet, f));
      return b.create<arith::ConstantOp>(loc, f);
    }
    int64_t i = cast<IntegerAttr>(v).getInt();
    return i < 0 ? fields[-i - 1] : values[i];
  };
  for (auto attr : cast<ArrayAttr>(section[0])) {
    auto n = cast<ArrayAttr>(attr);
    auto tag = cast<StringAttr>(n[0]);
    Value x = resolve(n[1]), result;
    if (tag == "restrict")
      result = restrictTerm(x, cast<ArrayAttr>(n[2]));
    else if (tag == "log")
      result = b.create<math::LogOp>(loc, x);
    else {
      Value y = resolve(n[2]);
      if (tag == "mul")
        result = b.create<arith::MulFOp>(loc, x, y);
      if (tag == "add")
        result = b.create<arith::AddFOp>(loc, x, y);
      if (tag == "sub")
        result = b.create<arith::SubFOp>(loc, x, y);
      if (tag == "fdiv")
        result = b.create<arith::DivFOp>(loc, x, y);
    }
    values.push_back(result);
  }
  for (auto root : cast<ArrayAttr>(section[1]))
    results.push_back(resolve(phase == 2 ? cast<ArrayAttr>(root)[1] : root));
  return results;
}

Value FieldMaps::destination(func::FuncOp fn, unsigned i) {
  auto results = cast<ArrayAttr>(cast<ArrayAttr>(input[2])[1]);
  return fn.getArgument(
      cast<IntegerAttr>(cast<ArrayAttr>(results[i])[0]).getInt());
}

std::optional<SegmentProducts> SegmentProducts::get(func::FuncOp fn,
                                                    Operation &space,
                                                    bool acceptFields) {
  auto args = fn->getAttrOfType<DenseI64ArrayAttr>("shared.product_views");
  auto shape = fn->getAttrOfType<DenseI64ArrayAttr>("shared.product_segments");
  auto factor = fn->getAttrOfType<FloatAttr>("shared.product_factor");
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!args || !shape || !factor || !axes || !axes.size() || args.size() != 5 ||
      shape.size() != 7 || shape[4] <= 0 ||
      space.getRegion(0).front().getNumArguments() != axes.size())
    return {};
  for (auto [i, axis] : llvm::enumerate(axes.asArrayRef()))
    if (axis != int64_t(i))
      return {};
  SmallVector<Value> operands;
  for (auto index : args.asArrayRef()) {
    if (index < 0 || index >= fn.getNumArguments())
      return {};
    auto v = fn.getArgument(index);
    if (operands.size() < 4) {
      auto view = dyn_cast<MemRefType>(v.getType());
      if (!view || view.getRank() != int64_t(axes.size() + 1) ||
          (!view.getElementType().isF16() &&
           !(space.getName().getDialectNamespace() == "cpu" &&
             (view.getElementType().isF32() || view.getElementType().isBF16()))) ||
          (!operands.empty() && view.getElementType() != getElementTypeOrSelf(operands[0])))
        return {};
    } else if (!v.getType().isF32())
      return {};
    operands.push_back(v);
  }
  auto fields = fn->getAttrOfType<ArrayAttr>("shared.product_fields");
  auto groups = fn->getAttrOfType<DenseI64ArrayAttr>("shared.product_groups");
  bool membership = fn->hasAttr("shared.product_membership");
  auto prefix = fn->getAttrOfType<DenseI64ArrayAttr>("shared.product_prefix_groups");
  if (prefix && (!membership || space.getName().getDialectNamespace() != "cpu" ||
                 prefix.size() + 1 != axes.size() ||
                 llvm::any_of(prefix.asArrayRef(), [](int64_t g) { return g < 1; })))
    return {};
  if (membership && (groups || shape[1] <= 0))
    return {};
  if (fields && !acceptFields)
    return {};
  // A dense member domain has no prefix clipping. Each input coordinate
  // is projected by an independently proved, positive outer-axis divisor.
  if (groups && (groups.size() + 1 != axes.size() || shape[5] ||
                 llvm::any_of(groups.asArrayRef(), [](int64_t g) { return g < 1; })))
    return {};
  return SegmentProducts{
      operands[0], operands[1],    operands[2],    operands[3], operands[4],
      shape[0],    shape[1],       shape[2],       shape[3],    shape[4],
      factor,      bool(shape[5]), bool(shape[6]), membership, fields, groups, prefix,
      fn->hasAttr("shared.product_reciprocal")};
}
} // namespace intentdsl::shared
