#include "GroupedExtrema.h"
#include "IndexedCarries.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
using namespace mlir;
namespace {
bool isNaNTest(Value condition, Value v) {
  auto cmp = condition.getDefiningOp<arith::CmpFOp>();
  return cmp && cmp.getPredicate() == arith::CmpFPredicate::UNE &&
         cmp.getLhs() == v && cmp.getRhs() == v;
}

// Recover max(abs(x)) with first-NaN propagation. The input rounding must
// precede the widening. Arbitrary FP32 values lack spare low bits.
math::AbsFOp magnitude(scf::ForOp loop) {
  if (loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
      !matchPattern(loop.getInitArgs()[0], m_NegInfFloat()) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return {};
  auto *body = loop.getBody();
  Value old = loop.getRegionIterArgs()[0];
  auto left = body->getTerminator()->getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!left || left.getTrueValue() != old || !isNaNTest(left.getCondition(), old))
    return {};
  auto right = left.getFalseValue().getDefiningOp<arith::SelectOp>();
  if (!right || !isNaNTest(right.getCondition(), right.getTrueValue()))
    return {};
  auto op = right.getFalseValue().getDefiningOp<arith::MaximumFOp>();
  auto term = right.getTrueValue().getDefiningOp<math::AbsFOp>();
  if (!op || !term || term->getBlock() != body ||
      op.getLhs() != old || op.getRhs() != term.getResult())
    return {};
  auto wide = term.getOperand().getDefiningOp<arith::ExtFOp>();
  if (!wide || (!wide.getIn().getType().isF16() && !wide.getIn().getType().isBF16()))
    return {};
  // Only the matched selection and maximum may observe the incoming state.
  for (auto *user : old.getUsers())
    if (user->getBlock() != body || !term->isBeforeInBlock(user) ||
        (user != left && user != op && user != left.getCondition().getDefiningOp()))
      return {};
  auto effects = getEffectsRecursively(loop);
  if (!effects || llvm::any_of(*effects, [](const auto &effect) {
        return !isa<MemoryEffects::Read>(effect.getEffect());
      }))
    return {};
  return term;
}

// Widening f16 or bf16 to f32 leaves at least 13 zero low bits. The
// unsigned magnitude then fits in 19 bits and its integer order is the
// floating order for non-negative numbers. Give only NaNs a positive
// high field, with larger ranks for earlier positions. The highest key
// therefore retains the first NaN payload. All keys fit signed i32.
void projectMagnitude(scf::ForOp loop, math::AbsFOp abs, int64_t extent) {
  OpBuilder b(loop);
  auto loc = loop.getLoc();
  auto c = [&](int64_t n) -> Value { return b.create<arith::ConstantIntOp>(loc, n, 32); };
  Value zero = c(0), shift = c(13), rankBits = c(19);
  auto reduce = b.create<scf::ForOp>(loc, loop.getLowerBound(), loop.getUpperBound(),
                                     loop.getStep(), ValueRange{zero});
  reduce->setAttr("block.magnitude_key", b.getUnitAttr());
  b.setInsertionPointToStart(reduce.getBody());
  IRMapping map;
  map.map(loop.getInductionVar(), reduce.getInductionVar());
  for (Operation &op : loop.getBody()->without_terminator()) {
    b.clone(op, map);
    if (&op == abs.getOperation())
      break;
  }
  Value bits = b.create<arith::BitcastOp>(loc, b.getI32Type(), map.lookup(abs.getResult()));
  auto payload = b.create<arith::ShRUIOp>(loc, bits, shift);
  auto nan = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, bits, c(0x7f800000));
  auto index = b.create<arith::IndexCastOp>(loc, b.getI32Type(), reduce.getInductionVar());
  auto rank = b.create<arith::SubIOp>(loc, c(extent), index);
  auto priority = b.create<arith::ShLIOp>(loc, rank, rankBits);
  auto high = b.create<arith::SelectOp>(loc, nan, priority, zero);
  auto key = b.create<arith::OrIOp>(loc, payload, high);
  auto best = b.create<arith::MaxSIOp>(loc, reduce.getRegionIterArgs()[0], key);
  b.create<scf::YieldOp>(loc, best.getResult());
  b.setInsertionPointAfter(reduce);
  auto restored = b.create<arith::ShLIOp>(loc, reduce.getResult(0), shift);
  auto peak = b.create<arith::BitcastOp>(loc, b.getF32Type(), restored);
  loop.getResult(0).replaceAllUsesWith(peak);
  loop.erase();
}
} // namespace

// Full rows of equal-sized groups form one contiguous member strip.
// A masked read/store can use that transfer only when every enclosing
// predicate is precisely the upper bound of the same physical column.
static void markContiguousGroups(func::FuncOp fn, Operation &space, int64_t width,
                                 const compiler::TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!facts || !axes || axes.size() != 2 || space.getNumOperands() != 2 ||
      !llvm::isPowerOf2_64(width))
    return;
  auto rows = orderedArgDim(fn, facts, space.getOperand(0), axes[0]);
  auto groups = orderedArgDim(fn, facts, space.getOperand(1), axes[1]);
  if (!rows || !groups || *rows <= 0 || *groups <= 0 || *groups > INT32_MAX / width)
    return;
  auto &scope = space.getRegion(0).front();
  for (auto loop : scope.getOps<scf::ForOp>()) {
    if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        getConstantIntValue(loop.getUpperBound()) != width)
      continue;
    llvm::SmallSetVector<Operation *, 4> complete;
    loop.walk([&](Operation *op) {
      if (!isa<memref::LoadOp, memref::StoreOp>(op))
        return;
      auto args = op->getOperands().drop_front(isa<memref::StoreOp>(op));
      if (args.size() != 3 || args[1] != scope.getArgument(0))
        return;
      auto arg = dyn_cast<BlockArgument>(args[0]);
      auto add = args[2].getDefiningOp<arith::AddIOp>();
      if (!arg || arg.getOwner() != &fn.front() || fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
          !add || add.getRhs() != loop.getInductionVar())
        return;
      auto mul = add.getLhs().getDefiningOp<arith::MulIOp>();
      int64_t columns = *groups * width;
      if (!mul || mul.getLhs() != scope.getArgument(1) ||
          getConstantIntValue(mul.getRhs()) != width ||
          orderedArgDim(fn, facts, arg, 0) != rows ||
          orderedArgDim(fn, facts, arg, 1) != columns)
        return;
      SmallVector<Operation *, 2> guards;
      for (Operation *p = op; p->getParentOp() != loop; p = p->getParentOp()) {
        auto branch = dyn_cast<scf::IfOp>(p->getParentOp());
        if (!branch || p->getBlock() != branch.thenBlock())
          return;
        auto test = branch.getCondition().getDefiningOp<arith::CmpIOp>();
        if (!test || test.getPredicate() != arith::CmpIPredicate::slt ||
            test.getLhs() != args[2] || getConstantIntValue(test.getRhs()) != columns)
          return;
        guards.push_back(branch);
      }
      complete.insert(guards.begin(), guards.end());
      Builder b(fn.getContext());
      op->setAttr("block.complete_group", b.getI64IntegerAttr(width));
      if (profile.features.count("rectangular-tiles"))
        op->setAttr("block.contiguous_rectangle", b.getUnitAttr());
    });
    // For every logical owner g and loop member j,
    //   0 <= g * width + j < groups * width == columns.
    // Drop the guarded value selection too. Only then-blocks on the
    // proven path are inlined. Owner and tile tails have separate guards.
    IRRewriter rw(fn.getContext());
    for (Operation *op : complete) {
      auto branch = cast<scf::IfOp>(op);
      Operation *test = branch.getCondition().getDefiningOp();
      auto *yield = branch.thenBlock()->getTerminator();
      SmallVector<Value, 2> results(yield->getOperands());
      rw.eraseOp(yield);
      rw.inlineBlockBefore(branch.thenBlock(), branch);
      rw.replaceOp(branch, results);
      if (test->use_empty())
        rw.eraseOp(test);
    }
  }
}

// Prove that every lane stores a different physical member. The offset
// is invariant within a group, and groups are contiguous, disjoint and
// cannot overflow the signed coordinate type. Aliasing is checked again
// against all other reads and publications by independentMap.
Value groupedMemberBase(func::FuncOp fn, Operation &space, scf::ForOp loop,
                        const CallFacts *facts) {
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto width = getConstantIntValue(loop.getUpperBound());
  if (!axes || !width || *width <= 0 || loop->getParentOp() != &space)
    return {};
  SmallVector<memref::StoreOp, 2> stores;
  loop.walk([&](memref::StoreOp op) { stores.push_back(op); });
  if (stores.size() != 1 || stores.front().getIndices().empty())
    return {};
  auto store = stores.front();
  auto base = dyn_cast<BlockArgument>(store.getMemRef());
  if (!base || base.getOwner() != &fn.front() ||
      !injectiveSliceLayout(fn, base, facts))
    return {};
  auto add = store.getIndices().back().getDefiningOp<arith::AddIOp>();
  if (!add)
    return {};
  Value start = add.getLhs() == loop.getInductionVar() ? add.getRhs()
                : add.getRhs() == loop.getInductionVar() ? add.getLhs() : Value{};
  if (!start || !loop.isDefinedOutsideOfLoop(start))
    return {};
  auto mul = start.getDefiningOp<arith::MulIOp>();
  if (!mul)
    return {};
  auto group = dyn_cast<BlockArgument>(mul.getLhs());
  if (!group || group.getOwner() != &space.getRegion(0).front() ||
      getConstantIntValue(mul.getRhs()) != width)
    return {};
  unsigned i = group.getArgNumber();
  auto groups = orderedArgDim(fn, facts, space.getOperand(i), axes[i]);
  return groups && *groups > 0 && *groups <= INT64_MAX / *width ? start : Value{};
}

LogicalResult projectGroupedExtrema(func::FuncOp fn, const compiler::TargetProfile &profile) {
  if (fn->hasAttr("kir.strict_numerics") || !profile.features.count("register-segments") ||
      fn.empty() || fn.front().empty())
    return success();
  Operation &space = fn.front().front();
  if (space.getName().getStringRef() != "block.owner_space" ||
      space.hasAttr("block.row_projection"))
    return success();
  SmallVector<scf::ForOp, 2> loops(space.getRegion(0).front().getOps<scf::ForOp>());
  if (loops.size() != 2 || loops[1].getNumResults() ||
      !matchPattern(loops[1].getLowerBound(), m_Zero()) ||
      !matchPattern(loops[1].getStep(), m_One()))
    return success();
  auto n = getConstantIntValue(loops[0].getUpperBound());
  if (!n || *n < 16 || *n > 4095 || getConstantIntValue(loops[1].getUpperBound()) != n)
    return success();
  auto term = magnitude(loops[0]);
  if (!term || !groupedMemberBase(fn, space, loops[1], profile.services.get<CallFacts>()))
    return success();
  projectMagnitude(loops[0], term, *n);
  markContiguousGroups(fn, space, *n, profile);
  Builder b(fn.getContext());
  space.setAttr("block.row_projection", b.getI64IntegerAttr(*n));
  return success();
}
} // namespace intentdsl::block
