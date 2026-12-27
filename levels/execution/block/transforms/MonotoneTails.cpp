#include "OwnerPredication.h"
#include "OwnerTiles.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include <cmath>
#include <limits>

namespace intentdsl::block {
using namespace mlir;
namespace {

// A small induction polynomial built by positive sums and products.
// The tail starts after iteration zero. Limiting the upper endpoint to
// exactly representable integers proves positivity and monotonicity
// without depending on real-algebra reassociation.
static std::optional<double> increasing(Value v, Value iv, double high, unsigned depth = 0) {
  if (depth > 12 || !getElementTypeOrSelf(v).isF64()) return {};
  auto *op = v.getDefiningOp();
  if (!op) return {};
  auto child = [&](Value x) { return increasing(x, iv, high, depth + 1); };
  if (op->getName().stripDialect() == "tile_broadcast")
    return child(op->getOperand(0));
  if (auto cvt = dyn_cast<arith::SIToFPOp>(op); cvt && cvt.getIn() == iv)
    return high;
  double n = 0;
  if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    auto x = dyn_cast<FloatAttr>(c.getValue());
    if (!x) return {};
    n = x.getValueAsDouble();
  } else if (isa<arith::AddFOp, arith::MulFOp>(op)) {
    auto a = child(op->getOperand(0)), b = child(op->getOperand(1));
    if (!a || !b) return {};
    n = isa<arith::AddFOp>(op) ? *a + *b : *a * *b;
  }
  if (!(n >= 1 && n < 0x1p53) || n != std::floor(n)) return {};
  return n;
}

// On the nonnegative cone, the next term is monotone in the current
// term and antitone in the iteration. Nonnegative invariant multipliers
// are checked at run time. Never infer monotonicity from two samples.
struct TermOrder {
  scf::ForOp loop;
  Value term;
  int64_t high;
  llvm::SmallSetVector<Value, 4> factors;
  bool divides = false;

  bool prove(Value v, unsigned depth = 0) {
    if (v == term) return true;
    if (depth > 12 || v.getType() != term.getType()) return false;
    if (loop.isDefinedOutsideOfLoop(v)) {
      factors.insert(v);
      return true;
    }
    if (auto product = v.getDefiningOp<arith::MulFOp>())
      return prove(product.getLhs(), depth + 1) && prove(product.getRhs(), depth + 1);
    if (auto div = v.getDefiningOp<arith::DivFOp>()) {
      divides = true;
      return increasing(div.getRhs(), loop.getInductionVar(), high) &&
             prove(div.getLhs(), depth + 1);
    }
    return false;
  }
};

static void guardTail(OwnerTiles &t, scf::ForOp loop, int64_t checkpoint) {
  auto hi = getConstantIntValue(loop.getUpperBound());
  if (loop.getNumResults() != 2 || loop->hasAttr("unsignedCmp") ||
      !loop.getInductionVar().getType().isInteger(64) ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 || !hi ||
      *hi < 2 * checkpoint || *hi > INT32_MAX)
    return;
  unsigned term = loop.getResult(0).use_empty() ? 0 : 1, sum = 1 - term;
  auto type = dyn_cast<RankedTensorType>(loop.getResult(term).getType());
  if (!type || type.getRank() != 1 || !type.getElementType().isF64() ||
      type.getDimSize(0) < 2 || !llvm::isPowerOf2_64(type.getDimSize(0)) ||
      loop.getResult(sum).getType() != type || loop.getResult(sum).use_empty() ||
      !loop.getResult(term).use_empty())
    return;
  auto args = loop.getRegionIterArgs();
  auto yield = loop.getBody()->getTerminator()->getOperands();
  auto *update = yield[sum].getDefiningOp();
  if (!isa_and_nonnull<arith::AddFOp, arith::SubFOp>(update) ||
      update->getOperand(0) != args[sum] || update->getOperand(1) != args[term])
    return;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
        (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
              arith::SIToFPOp, arith::ConstantOp>(op) &&
         op.getName().stripDialect() != "tile_broadcast"))
      return;
    if (kir::getFastMathFlags(&op) != arith::FastMathFlags::none)
      return;
  }
  TermOrder order{loop, args[term], *hi, {}};
  if (!order.prove(yield[term]) || !order.divides) return;

  // One checkpoint at the target's short-loop limit. Preserve the exact
  // sequence and rounding, including the checked iteration itself.
  auto &b = t.b;
  auto loc = loop.getLoc();
  OpBuilder::InsertionGuard save(b);
  b.setInsertionPoint(loop);
  Value index = t.integer(checkpoint - 1);
  auto prefix = cast<scf::ForOp>(b.clone(*loop));
  prefix.setUpperBound(index);
  IRMapping map;
  map.map(loop.getInductionVar(), index);
  map.map(args, prefix.getResults());
  for (Operation &op : loop.getBody()->without_terminator())
    b.clone(op, map);
  SmallVector<Value> state;
  for (auto v : yield) state.push_back(map.lookupOrDefault(v));

  // At the checkpoint both terms are finite with 0 <= t' <= t. Thus
  // every later term is between 0 and t' by induction. For a strictly
  // positive finite sum s, RN(s +/- t) == s then implies RN(s +/- u) == s
  // for every 0 <= u <= t. No epsilon, reciprocal rewrite or reassociation.
  auto constant = [&](double value) {
    return t.like(b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(value)), type);
  };
  Value zero = constant(0.), inf = constant(std::numeric_limits<double>::infinity());
  Value valid;
  auto require = [&](arith::CmpFPredicate p, Value lhs, Value rhs) {
    Value test = b.create<arith::CmpFOp>(loc, p, lhs, rhs);
    valid = valid ? Value(b.create<arith::AndIOp>(loc, valid, test)) : test;
  };
  using P = arith::CmpFPredicate;
  for (auto f : order.factors) {
    require(P::OGE, f, zero);
    require(P::OLT, f, inf);
  }
  require(P::OGE, state[term], zero);
  require(P::OLE, state[term], prefix.getResult(term));
  require(P::OLT, prefix.getResult(term), inf);
  require(P::OGT, state[sum], zero);
  require(P::OLT, state[sum], inf);
  require(P::OEQ, state[sum], prefix.getResult(sum));
  auto done = t.reduce(valid, "min", 0);
  loop.setLowerBound(t.integer(checkpoint));
  loop.getInitArgsMutable().assign(state);
  auto guard = b.create<scf::IfOp>(loc, TypeRange{type}, done, true);
  loop.getResult(sum).replaceAllUsesWith(guard.getResult(0));
  b.setInsertionPointToEnd(guard.thenBlock());
  b.create<scf::YieldOp>(loc, state[sum]);
  loop->moveBefore(guard.elseBlock(), guard.elseBlock()->end());
  b.setInsertionPointToEnd(guard.elseBlock());
  b.create<scf::YieldOp>(loc, loop.getResult(sum));
}
} // namespace

void guardMonotoneTails(OwnerTiles &tiles, int64_t checkpoint) {
  if (checkpoint < 2 || checkpoint > INT32_MAX || tiles.fn->hasAttr("kir.strict_numerics") ||
      kir::getDenormalFpMath(tiles.fn) != "ieee" ||
      tiles.fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
    return;
  auto &body = tiles.program->getRegion(0).front();
  for (auto loop : llvm::to_vector(body.getOps<scf::ForOp>()))
    guardTail(tiles, loop, checkpoint);
}
} // namespace intentdsl::block
