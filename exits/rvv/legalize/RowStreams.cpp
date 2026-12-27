#include "OwnerOperations.h"
#include "../emit/Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::rvv_pipeline {
namespace {
using namespace mlir;

bool neutral(Value value) {
  if (auto fill = value.getDefiningOp<vector::BroadcastOp>())
    value = fill.getSource();
  return matchPattern(value, m_AnyZeroFloat());
}

bool readOnlyBody(scf::ForOp loop) {
  return llvm::all_of(loop.getBody()->without_terminator(), [](Operation &op) {
    return isa<vector::TransferReadOp, scf::ForOp>(op) || isMemoryEffectFree(&op);
  });
}

// Reconstitute a contiguous reduction from the explicit scalar/vector loops.
// Every inner loop must visit exactly its parent's interval, in order.
// A non-unit vector tail uses the ordinary lowering.
struct RowReduction {
  vector::ReductionOp horizontal;
  Value input, point;
  int64_t length;

  static std::optional<RowReduction> match(scf::ForOp loop) {
    if (!loop || loop.getNumResults() != 1 || !loop->hasOneUse() ||
        !matchPattern(loop.getLowerBound(), m_Zero()))
      return {};
    auto reduce = dyn_cast<vector::ReductionOp>(*loop->getUsers().begin());
    if (!reduce || reduce.getKind() != vector::CombiningKind::ADD ||
        !reduce.getResult().getType().isF32() || reduce.getVector() != loop.getResult(0) ||
        !reduce.getAcc() || !neutral(reduce.getAcc()) ||
        !kir::hasFastMath(reduce, arith::FastMathFlags::reassoc))
      return {};
    auto length = getConstantIntValue(loop.getUpperBound());
    if (!length || *length <= 0)
      return {};
    int64_t bound = *length;
    for (;;) {
      auto step = getConstantIntValue(loop.getStep());
      if (!step || *step <= 0 || bound % *step != 0 ||
          loop.getInitArgs().size() != 1 || !neutral(loop.getInitArgs().front()) ||
          !readOnlyBody(loop))
        return {};
      auto *yield = loop.getBody()->getTerminator();
      auto update = yield->getOperand(0).getDefiningOp<arith::AddFOp>();
      if (!update)
        return {};
      auto acc = loop.getRegionIterArgs().front();
      Value term = update.getLhs() == acc ? update.getRhs() :
                   update.getRhs() == acc ? update.getLhs() : Value{};
      if (!term || !acc.hasOneUse()) return {};
      auto children = loop.getBody()->getOps<scf::ForOp>();
      if (children.empty()) {
        auto type = dyn_cast<VectorType>(acc.getType());
        if (!type || type.getRank() != 1 || type.isScalable() ||
            type.getNumElements() != *step ||
            !kir::hasFastMath(update, arith::FastMathFlags::reassoc))
          return {};
        return RowReduction{reduce, term, loop.getInductionVar(), *length};
      }
      if (!llvm::hasSingleElement(children)) return {};
      auto child = *children.begin();
      auto end = child.getUpperBound().getDefiningOp<arith::AddIOp>();
      if (child.getNumResults() != 1 || child.getResult(0) != term ||
          child.getLowerBound() != loop.getInductionVar() || !end ||
          end.getLhs() != loop.getInductionVar() || end.getRhs() != loop.getStep())
        return {};
      loop = child;
      bound = *step;
    }
  }
};

struct RowMatch {
  OrderedLowerer &ctx;
  const CallFacts &facts;
  DenseSet<Operation *> &consumed;

  bool matrix(Value ref, int64_t width, int rank = 2) {
    auto arg = dyn_cast<BlockArgument>(ref);
    auto t = dyn_cast<MemRefType>(ref.getType());
    return arg && arg.getOwner() == &ctx.fn.front() && t && t.getRank() == rank &&
           t.getElementType().isF32() && ctx.values.count(ref) &&
           ctx.dimOf(ref, "cpu.shape", rank - 1) == width &&
           ctx.dimOf(ref, "cpu.strides", rank - 1) == 1;
  }

  bool disjoint(Value a, Value b) {
    auto alias = [&](Value v) -> std::optional<int64_t> {
      unsigned i = cast<BlockArgument>(v).getArgNumber();
      if (i >= facts.arguments.size()) return {};
      auto *desc = facts.arguments[i].getAsObject();
      return desc ? desc->getInteger("alias_group") : std::nullopt;
    };
    auto x = alias(a), y = alias(b);
    return x && y && *x >= 0 && *y >= 0 && *x != *y;
  }

  Value source(Value v, Value row, Value col, int64_t width) {
    auto read = v.getDefiningOp<vector::TransferReadOp>();
    if (!read || read.getMask() || !read.getPermutationMap().isMinorIdentity() ||
        !read.isDimInBounds(0) || !matrix(read.getSource(), width, row ? 2 : 1))
      return {};
    auto at = read.getIndices();
    if (at.back() != col || (row && at.front() != row))
      return {};
    return read.getSource();
  }

  bool square(scf::ForOp loop, Value row) {
    auto sum = RowReduction::match(loop);
    if (!sum) return false;
    auto product = sum->input.getDefiningOp<arith::MulFOp>();
    if (!product || product.getLhs() != product.getRhs()) return false;
    Value src = source(product.getLhs(), row, sum->point, sum->length);
    if (!src) return false;
    auto dot = ctx.b.create<rvvhost::TaskRowSquaredNormOp>(
        loop.getLoc(), ctx.b.getF32Type(), ctx.values.at(src).v, ctx.values.at(row).v);
    ctx.values[sum->horizontal.getResult()] = {dot.getSum(), "f32"};
    consumed.insert(sum->horizontal);
    return true;
  }

  std::pair<Value, Value> exponential(Value v, Value row, Value col, int64_t width) {
    auto exp = v.getDefiningOp<math::ExpOp>();
    if (!exp || !kir::hasFastMath(exp, arith::FastMathFlags::afn))
      return {};
    auto shift = exp.getOperand().getDefiningOp<arith::SubFOp>();
    if (!shift) return {};
    auto splat = shift.getRhs().getDefiningOp<vector::BroadcastOp>();
    if (!splat || !ctx.values.count(splat.getSource())) return {};
    return {source(shift.getLhs(), row, col, width), splat.getSource()};
  }

  bool publication(scf::ForOp loop, Value row) {
    auto stores = loop.getBody()->getOps<vector::TransferWriteOp>();
    if (loop.getNumResults() != 0 || !llvm::hasSingleElement(stores) ||
        !matchPattern(loop.getLowerBound(), m_Zero()))
      return false;
    auto write = *stores.begin();
    auto n = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    auto type = write.getVectorType();
    Value dst = write.getSource(), col = loop.getInductionVar();
    if (!n || *n <= 0 || !step || *step <= 0 || *n % *step ||
        type.getRank() != 1 || type.isScalable() || type.getNumElements() != *step ||
        write.getMask() || !write.getPermutationMap().isMinorIdentity() ||
        !write.isDimInBounds(0) || !matrix(dst, *n) ||
        write.getIndices().front() != row || write.getIndices().back() != col)
      return false;
    for (auto &op : loop.getBody()->without_terminator())
      if (&op != write && !isa<vector::TransferReadOp>(op) && !isMemoryEffectFree(&op))
        return false;
    auto bound = [&](Value v) { return ctx.values.at(v).v; };
    auto [src, shift] = exponential(write.getVector(), row, col, *n);
    if (src && disjoint(src, dst)) {
      auto *after = loop->getNextNode();
      while (after && isPure(after) && !isa<scf::ForOp>(after))
        after = after->getNextNode();
      auto reduce = dyn_cast_or_null<scf::ForOp>(after);
      auto sum = RowReduction::match(reduce);
      if (!sum || sum->length != *n ||
          exponential(sum->input, row, sum->point, *n) != std::pair{src, shift})
        return false;
      auto fused = ctx.b.create<rvvhost::TaskRowExpSumOp>(
          loop.getLoc(), ctx.b.getF32Type(), bound(src), bound(dst), bound(row), bound(shift),
          arith::FastMathFlags::afn);
      ctx.values[sum->horizontal.getResult()] = {fused.getSum(), "f32"};
      consumed.insert(reduce);
      consumed.insert(sum->horizontal);
      return true;
    }
    auto scale = write.getVector().getDefiningOp<arith::MulFOp>();
    if (!scale) return false;
    Value weight = source(scale.getRhs(), {}, col, *n);
    if (weight) {
      if (!disjoint(weight, dst)) return false;
      scale = scale.getLhs().getDefiningOp<arith::MulFOp>();
      if (!scale) return false;
    }
    auto factor = scale.getRhs().getDefiningOp<vector::BroadcastOp>();
    auto data = source(scale.getLhs(), row, col, *n);
    if (!data || !factor || !ctx.values.count(factor.getSource()) || !disjoint(data, dst))
      return false;
    ctx.b.create<rvvhost::TaskRowScaleOp>(
        loop.getLoc(), bound(data), bound(dst), bound(row), bound(factor.getSource()),
        weight ? bound(weight) : Value());
    return true;
  }
};
} // namespace

bool lowerRowStream(OrderedLowerer &lowerer, Operation &op, const CallFacts &facts,
                    DenseSet<Operation *> &consumed) {
  if (consumed.contains(&op)) return true;
  auto loop = dyn_cast<scf::ForOp>(op);
  auto &body = lowerer.space.getRegion(0).front();
  if (!loop || body.getNumArguments() != 1 ||
      !lowerer.values.count(body.getArgument(0)) ||
      lowerer.fn->hasAttr("kir.strict_numerics"))
    return false;
  RowMatch match{lowerer, facts, consumed};
  auto row = body.getArgument(0);
  return match.square(loop, row) || match.publication(loop, row);
}
} // namespace intentdsl::rvv_pipeline
