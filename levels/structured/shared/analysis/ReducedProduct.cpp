// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/structured/shared/analysis/PanelViews.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

namespace intentdsl::shared {
using namespace mlir;
llvm::Error bindProductSharing(compiler::TargetProfile &profile,
                               const llvm::json::Object &options) {
  auto share = options.getBoolean("reuse_symmetric_products");
  if (!share && options.get("reuse_symmetric_products"))
    return llvm::createStringError("reuse_symmetric_products requires a boolean");
  if (share.value_or(true))
    profile.features.insert("reuse-symmetric-products");
  return llvm::Error::success();
}

std::optional<ProjectionMath> projectionMath(Operation *op) {
  if (!op || op->getNumResults() != 1 || !op->getResult(0).getType().isF32() ||
      op->hasAttr("denormal-fp-math") || op->hasAttr("saturate") ||
      !llvm::all_of(op->getOperandTypes(), [](Type t) { return t.isF32(); }))
    return {};
  if (isa<arith::SubFOp>(op)) return ProjectionMath::Sub;
  if (isa<arith::AddFOp>(op)) return ProjectionMath::Add;
  if (isa<arith::MulFOp>(op)) return ProjectionMath::Mul;
  if (isa<math::AbsFOp>(op)) return ProjectionMath::Abs;
  if (auto map = dyn_cast<kir::Map>(op)) {
    auto name = map.getOpcode();
    if (name == "cast") return ProjectionMath::Identity;
    if (name == "add") return ProjectionMath::Add;
    if (name == "sub") return ProjectionMath::Sub;
    if (name == "mul") return ProjectionMath::Mul;
    if (name == "abs") return ProjectionMath::Abs;
  }
  return {};
}
bool isScalarProjection(Operation *op) {
  return op && !op->getNumRegions() && op->getNumResults() == 1 &&
         (isa<arith::ConstantOp>(op) ||
          (op->hasTrait<OpTrait::Elementwise>() &&
           (op->getName().getDialectNamespace() == "arith" ||
            op->getName().getDialectNamespace() == "math") &&
           op->getResult(0).getType().isIntOrIndexOrFloat() &&
           isSpeculatable(op)));
}

static Value sumTerm(scf::ForOp loop, int64_t &size) {
  if (!loop || loop.getNumResults() != 1 ||
      !loop.getResult(0).getType().isF32() ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()))
    return {};
  size = getConstantIntValue(loop.getUpperBound()).value_or(0);
  auto carry = loop.getRegionIterArgs().front();
  auto add = loop.getBody()->getTerminator()->getOperand(0)
                 .getDefiningOp<arith::AddFOp>();
  if (size < 1 || size > INT32_MAX || !add || !carry.hasOneUse() ||
      !shared::isReorderableSum(add, loop) || add->hasAttr("denormal-fp-math"))
    return {};
  if (add.getLhs() == carry) return add.getRhs();
  return add.getRhs() == carry ? add.getLhs() : Value();
}

std::optional<ReducedProduct> analyzeReducedProduct(
    Operation &space, int64_t owners, llvm::function_ref<bool(memref::LoadOp)> readOnly,
    llvm::function_ref<bool(Operation *)> pointwise, StringRef nativeProduct) {
  auto fn = space.getParentOfType<func::FuncOp>();
  if (!fn || !kir::permitsContraction(fn) || fn->hasAttr("kir.strict_numerics") ||
      fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      fn->getAttrOfType<StringAttr>("kir.matmul_precision") == "high" ||
      space.getNumOperands() != 1 || space.getNumRegions() != 1 ||
      !llvm::hasSingleElement(space.getRegion(0)))
    return {};
  auto &body = space.getRegion(0).front();
  auto stores = body.getOps<memref::StoreOp>();
  if (body.getNumArguments() != 1 || !llvm::hasSingleElement(stores))
    return {};
  ReducedProduct p;
  p.store = *stores.begin();
  auto out = p.store.getMemRef();
  if (out != space.getOperand(0) || !getElementTypeOrSelf(out).isF32() ||
      !llvm::equal(p.store.getIndices(), body.getArguments()))
    return {};
  if (owners < 1 || owners > INT32_MAX) return {};
  p.full = owners == 1;
  p.m = owners;
  p.row = body.getArgument(0);
  Value sum = p.store.getValue();
  Block *scope = &body;
  if (p.full) {
    auto outer = sum.getDefiningOp<scf::ForOp>();
    sum = sumTerm(outer, p.m);
    if (!sum || outer->getBlock() != scope) return {};
    while (projectionMath(sum.getDefiningOp()) == ProjectionMath::Identity)
      sum = sum.getDefiningOp()->getOperand(0);
    p.row = outer.getInductionVar();
    scope = outer.getBody();
  }
  auto inner = sum.getDefiningOp<scf::ForOp>();
  p.term = sumTerm(inner, p.n);
  if (!p.term || inner->getBlock() != scope ||
      !llvm::hasSingleElement(inner.getBody()->getOps<scf::ForOp>()))
    return {};
  p.column = inner.getInductionVar();
  p.dot = *inner.getBody()->getOps<scf::ForOp>().begin();
  if (!p.dot->hasAttr("kir.contract_fold") &&
      (nativeProduct.empty() || !p.dot->hasAttr(nativeProduct)))
    return {};
  Value product = sumTerm(p.dot, p.k);
  if (!product) return {};
  auto mul = product.getDefiningOp<arith::MulFOp>();
  auto flags = arith::FastMathFlags::reassoc | arith::FastMathFlags::contract;
  auto add = p.dot.getBody()->getTerminator()->getOperand(0)
                 .getDefiningOp<arith::AddFOp>();
  if (!mul || mul->hasAttr("denormal-fp-math") ||
      !arith::bitEnumContainsAll(mul.getFastmath(), flags) ||
      !arith::bitEnumContainsAll(add.getFastmath(), flags))
    return {};
  Value a = mul.getLhs(), b = mul.getRhs();
  if (auto x = a.getDefiningOp<arith::ExtFOp>()) {
    auto y = b.getDefiningOp<arith::ExtFOp>();
    Type narrow = x.getIn().getType();
    if (!y || y.getIn().getType() != narrow ||
        (!narrow.isF16() && !narrow.isBF16()) ||
        kir::requiresSourceDot(p.dot, narrow))
      return {};
    a = x.getIn();
    b = y.getIn();
  }
  p.a = a.getDefiningOp<memref::LoadOp>();
  p.b = b.getDefiningOp<memref::LoadOp>();
  auto depth = p.dot.getInductionVar();
  if (!p.a || !p.b || !readOnly(p.a) || !readOnly(p.b) ||
      !llvm::equal(p.a.getIndices(), ValueRange{p.row, depth}))
    return {};
  p.transpose = llvm::equal(p.b.getIndices(), ValueRange{p.column, depth});
  if (!p.transpose && !llvm::equal(p.b.getIndices(), ValueRange{depth, p.column}))
    return {};
  // Only identical views of the *same* value can share products. Do not
  // propagate that symmetry through an epilogue which may be asymmetric.
  p.symmetric = p.full && p.transpose && p.m == p.n &&
                p.a.getMemRef() == p.b.getMemRef();
  DenseSet<Value> seen;
  auto check = [&](auto &self, Value v) -> bool {
    if (!seen.insert(v).second || v == p.dot.getResult(0)) return true;
    if (auto read = v.getDefiningOp<memref::LoadOp>()) {
      if (!readOnly(read) ||
          !llvm::equal(read.getIndices(), ValueRange{p.row, p.column}))
        return false;
      p.sides.push_back(read);
      return true;
    }
    auto *op = v.getDefiningOp();
    return op && pointwise(op) && llvm::all_of(op->getOperands(),
                                  [&](Value x) { return self(self, x); });
  };
  if (!check(check, p.term) || !seen.contains(p.dot.getResult(0))) return {};
  for (Operation &op : body.without_terminator()) {
    if (&op == p.store.getOperation()) continue;
    auto effects = getEffectsRecursively(&op);
    if (!effects || llvm::any_of(*effects, [](const auto &effect) {
          return !isa<MemoryEffects::Read>(effect.getEffect());
        }))
      return {};
  }
  return p;
}

std::optional<ReducedProduct> denseReducedProduct(
    Operation &space, const CallFacts &facts,
    llvm::function_ref<bool(Operation *)> pointwise, StringRef nativeProduct) {
  if (space.getNumOperands() != 1)
    return {};
  auto fn = space.getParentOfType<func::FuncOp>();
  panel::Views views(fn, facts);
  if (!views.readLayouts())
    return {};
  auto dense = [&](Value v, ArrayRef<int64_t> shape) {
    auto pos = views.layouts.find(v);
    if (pos == views.layouts.end() || !getElementTypeOrSelf(v).isF32() ||
        pos->second.shape != shape)
      return false;
    int64_t stride = 1;
    for (unsigned i = shape.size(); i-- > 0;) {
      if (pos->second.strides[i] != stride || shape[i] > INT32_MAX / stride)
        return false;
      stride *= shape[i];
    }
    return true;
  };
  auto out = space.getOperand(0);
  auto dest = views.layouts.find(out);
  if (dest == views.layouts.end() || dest->second.shape.size() != 1 ||
      !dense(out, dest->second.shape))
    return {};
  auto available = [&](memref::LoadOp read) {
    auto pos = views.layouts.find(read.getMemRef());
    return pos != views.layouts.end() && pos->second.alias != dest->second.alias;
  };
  auto p = analyzeReducedProduct(space, dest->second.shape.front(), available, pointwise,
                                 nativeProduct);
  if (!p || !dense(p->a.getMemRef(), {p->m, p->k}) ||
      !dense(p->b.getMemRef(), {p->transpose ? p->n : p->k, p->transpose ? p->k : p->n}))
    return {};
  for (auto read : p->sides)
    if (!dense(read.getMemRef(), {p->m, p->n}))
      return {};
  return p;
}
} // namespace intentdsl::shared
