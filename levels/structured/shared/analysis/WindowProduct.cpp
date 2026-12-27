// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/structured/shared/analysis/WindowProduct.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/structured/shared/analysis/PanelViews.h"
#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
// Follow the SSA indexing DAG. The same proof works for a gather spelled
// by hand, an unfold, or a window followed by a permutation of its taps.
AffineExpr linear(Value v, Value position, Value tap, DenseMap<Value, AffineExpr> &known) {
  if (auto it = known.find(v); it != known.end()) return it->second;
  auto *ctx = v.getContext();
  if (v == position) return getAffineDimExpr(0, ctx);
  if (v == tap) return getAffineDimExpr(1, ctx);
  if (auto n = getConstantIntValue(v))
    return getAffineConstantExpr(*n, ctx);
  auto *op = v.getDefiningOp();
  if (auto product = dyn_cast_or_null<arith::MulIOp>(op)) {
    Value term = product.getLhs();
    auto scale = getConstantIntValue(product.getRhs());
    if (!scale) {
      term = product.getRhs();
      scale = getConstantIntValue(product.getLhs());
    }
    if (!scale || *scale <= 0 || *scale > INT32_MAX)
      return {};
    auto expr = linear(term, position, tap, known);
    if (!expr)
      return {};
    return known[v] = expr * *scale;
  }
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp>(op)) return {};
  auto a = linear(op->getOperand(0), position, tap, known);
  if (!a) return {};
  auto b = linear(op->getOperand(1), position, tap, known);
  if (!b) return {};
  return known[v] = isa<arith::AddIOp>(op) ? a + b : a - b;
}

AffineExpr linear(Value v, Value position, Value tap) {
  DenseMap<Value, AffineExpr> known;
  return linear(v, position, tap, known);
}

bool hasBounds(Value cond, memref::LoadOp input, WindowProduct &p) {
  SmallVector<bool> lower(p.axes.size(), false), upper(p.axes.size(), false);
  DenseSet<Value> seen;
  auto visit = [&](auto &self, Value v) -> bool {
    if (!seen.insert(v).second) return true;
    if (matchPattern(v, m_One())) return true;
    if (auto both = v.getDefiningOp<arith::AndIOp>())
      return self(self, both.getLhs()) && self(self, both.getRhs());
    auto cmp = v.getDefiningOp<arith::CmpIOp>();
    if (!cmp) return false;
    for (auto [i, axis] : llvm::enumerate(p.axes)) {
      if (input.getIndices()[i + 2] != cmp.getLhs()) continue;
      auto n = getConstantIntValue(cmp.getRhs());
      if (cmp.getPredicate() == arith::CmpIPredicate::sge && n == 0)
        return lower[i] = true;
      if (cmp.getPredicate() == arith::CmpIPredicate::slt && n == axis.input)
        return upper[i] = true;
    }
    return false;
  };
  if (cond && !visit(visit, cond)) return false;
  for (auto [i, a] : llvm::enumerate(p.axes)) {
    if (a.before > 0 && !lower[i]) return false;
    if (a.lastSample() >= a.input && !upper[i]) return false;
  }
  return true;
}

bool dense(const panel::Layout &layout) {
  int64_t size = 1;
  for (unsigned i = layout.shape.size(); i-- > 0;) {
    if (layout.strides[i] != size || layout.shape[i] < 1 || layout.shape[i] > INT32_MAX / size)
      return false;
    size *= layout.shape[i];
  }
  return true;
}
} // namespace

std::optional<WindowProduct> analyzeWindowProduct(Operation &space, const CallFacts &facts) {
  auto fn = space.getParentOfType<func::FuncOp>();
  if (!fn || !kir::permitsContraction(fn) || fn->hasAttr("kir.strict_numerics") ||
      fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.matmul_precision") == "high" ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      space.getNumRegions() != 1 || !llvm::hasSingleElement(space.getRegion(0)))
    return {};
  auto &body = space.getRegion(0).front();
  unsigned rank = body.getNumArguments();
  auto stores = body.getOps<memref::StoreOp>();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (rank < 3 || !axes || axes.size() != rank || space.getNumOperands() != rank ||
      !llvm::hasSingleElement(stores)) return {};
  auto store = *stores.begin();
  WindowProduct p;
  p.output = store.getMemRef();
  for (unsigned d = 0; d < rank; ++d)
    if (axes[d] != d || space.getOperand(d) != p.output) return {};
  if (!store.getValue().getType().isF32() ||
      !llvm::equal(store.getIndices(), body.getArguments())) return {};
  panel::Views views(fn, facts);
  if (!views.readLayouts() || !views.layouts.contains(p.output)) return {};
  auto &out = views.layouts.find(p.output)->second;
  if (!dense(out) || out.shape.size() != rank) return {};
  auto input = [&](Value v, unsigned dims) -> const panel::Layout * {
    auto it = views.layouts.find(v);
    if (it == views.layouts.end() || it->second.shape.size() != dims ||
        it->second.alias == out.alias || !getElementTypeOrSelf(v).isF32() ||
        !dense(it->second)) return nullptr;
    return &it->second;
  };
  p.batches = out.shape[0];
  p.filters = out.shape[1];
  Value value = store.getValue();
  auto *post = value.getDefiningOp();
  if (isa_and_nonnull<arith::AddFOp>(post) || panel::code(post, "add")) {
    if (post->hasAttr("denormal-fp-math") || post->hasAttr("saturate")) return {};
    auto bias = post->getOperand(1).getDefiningOp<memref::LoadOp>();
    if (!bias || !llvm::equal(bias.getIndices(), ValueRange{body.getArgument(1)}))
      return {};
    p.bias = bias.getMemRef();
    auto *shape = input(p.bias, 1);
    if (!shape || shape->shape[0] != p.filters) return {};
    p.shift = post;
    value = post->getOperand(0);
  }
  SmallVector<Value> members;
  SmallVector<int64_t> sizes;
  Value initial;
  Block *scope = &body;
  for (unsigned d = 1; d < rank; ++d) {
    auto loop = value.getDefiningOp<scf::ForOp>();
    if (!loop || loop->getBlock() != scope || loop.getNumResults() != 1 ||
        loop->hasAttr("kir.sequential_state") ||
        (loop->hasAttr("kir.reassociate") && !loop->hasAttr("kir.permutable_reduction")) ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        (initial ? loop.getInitArgs()[0] != initial :
                   !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat())))
      return {};
    members.push_back(loop.getInductionVar());
    sizes.push_back(getConstantIntValue(loop.getUpperBound()).value_or(0));
    initial = loop.getRegionIterArgs()[0];
    scope = loop.getBody();
    value = scope->getTerminator()->getOperand(0);
  }
  auto sum = value.getDefiningOp<arith::AddFOp>();
  if (!sum || sum.getLhs() != initial || !initial.hasOneUse()) return {};
  p.product = sum.getRhs().getDefiningOp<arith::MulFOp>();
  auto flags = arith::FastMathFlags::contract | arith::FastMathFlags::reassoc;
  if (!p.product || !arith::bitEnumContainsAll(p.product.getFastmath(), flags) ||
      !arith::bitEnumContainsAll(sum.getFastmath(), flags) ||
      sum->hasAttr("denormal-fp-math") || p.product->hasAttr("denormal-fp-math"))
    return {};
  auto weights = p.product.getRhs().getDefiningOp<memref::LoadOp>();
  if (!weights || weights.getIndices().size() != rank ||
      weights.getIndices().front() != body.getArgument(1) ||
      !llvm::equal(weights.getIndices().drop_front(), members))
    return {};
  p.weights = weights.getMemRef();
  auto *w = input(p.weights, rank);
  if (!w || w->shape[0] != p.filters ||
      !llvm::equal(ArrayRef<int64_t>(w->shape).drop_front(), sizes))
    return {};
  p.channels = sizes.front();

  Value left = p.product.getLhs(), valid;
  if (auto guard = left.getDefiningOp<scf::IfOp>()) {
    if (!guard.elseBlock() || guard.getNumResults() != 1 ||
        !matchPattern(guard.elseYield().getOperand(0), m_PosZeroFloat())) return {};
    valid = guard.getCondition();
    left = guard.thenYield().getOperand(0);
  }
  auto read = left.getDefiningOp<memref::LoadOp>();
  if (!read || read.getIndices().size() != rank ||
      read.getIndices()[0] != body.getArgument(0)) return {};
  p.source = read.getMemRef();
  auto *x = input(p.source, rank);
  if (!x || x->shape[0] != p.batches || x->shape[1] != p.channels) return {};
  auto i = getAffineDimExpr(0, space.getContext());
  auto channel = linear(read.getIndices()[1], members.front(), {});
  if (!channel || simplifyAffineExpr(channel, 2, 0) != i) return {};
  for (unsigned d = 2; d < rank; ++d) {
    auto coord = linear(read.getIndices()[d], body.getArgument(d), members[d - 1]);
    // Recover the coefficients from the actual SSA index. There is no
    // dependency on the frontend spelling of a window or a convolution.
    SmallVector<int64_t, 3> coefficients;
    if (!coord || failed(getFlattenedAffineExpr(coord, 2, 0, &coefficients)) ||
        coefficients.size() != 3)
      return {};
    auto stride = coefficients[0], dilation = coefficients[1], shift = coefficients[2];
    if (stride < 1 || stride > INT32_MAX || dilation < 1 || dilation > INT32_MAX ||
        shift > 0 || shift < -x->shape[d])
      return {};
    WindowAxis axis{x->shape[d], out.shape[d], sizes[d - 1], -shift, stride, dilation};
    if (axis.lastSample() + axis.before > INT32_MAX)
      return {};
    p.axes.push_back(axis);
  }
  if (!hasBounds(valid, read, p)) return {};
  for (Operation &op : body.without_terminator()) {
    if (&op == store.getOperation()) continue;
    auto effects = getEffectsRecursively(&op);
    if (!effects || llvm::any_of(*effects, [](const auto &effect) {
          return !isa<MemoryEffects::Read>(effect.getEffect());
        })) return {};
  }
  return p;
}
} // namespace intentdsl::shared
