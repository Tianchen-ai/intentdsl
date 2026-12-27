#include "StreamMaterialization.h"
#include "intentdsl/Analysis/Contract.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
// In a batch of independent dense rows each successive pass can extend a
// previously reduced prefix. A map with a row-specific scalar still needs
// one instruction per row. All other maps operate on the complete panel.
struct Pass {
  scf::ForOp loop;
  SmallVector<Operation *> maps;
  Operation *combiner = nullptr;
  unsigned carry = 0;
};

bool sameMap(Operation *lhs, Operation *rhs) {
  if (lhs->getName() != rhs->getName() ||
      lhs->getResultTypes() != rhs->getResultTypes() ||
      lhs->getOperands().drop_front() != rhs->getOperands().drop_front())
    return false;
  // Ignore placement alone. In particular AFN and the denormal mode
  // belong to the expression, even if its SSA operands are identical.
  auto semantic = [](Operation *op) {
    auto attrs = llvm::to_vector(op->getAttrs());
    llvm::erase_if(attrs, [](NamedAttribute a) {
      return a.getName().strref().starts_with("dsa.");
    });
    return attrs;
  };
  return semantic(lhs) == semantic(rhs);
}

struct Chain {
  Value input, output;
  int64_t width = 0;
  bool compact = false;
  SmallVector<Pass, 3> passes;

  bool matchPass(scf::ForOp loop, Value owner) {
    if (loop.getNumResults() > 1 ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getUpperBound()) != width ||
        getConstantIntValue(loop.getStep()) != 1)
      return false;
    Pass pass{loop, {}};
    if (loop.getNumResults()) {
      if (!loop->hasAttr("kir.reassociate") ||
          !loop.getResult(0).getType().isF32())
        return false;
      pass.combiner = loop.getBody()->back().getOperand(0).getDefiningOp();
      if (!isa_and_nonnull<arith::MaxNumFOp, arith::AddFOp>(pass.combiner) ||
          pass.combiner->getBlock() != loop.getBody())
        return false;
    }
    Value lane;
    auto row = [&](ValueRange indices) {
      return indices.size() == 2 && indices[0] == owner &&
             indices[1] == loop.getInductionVar();
    };
    bool done = false;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (done)
        return false;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (lane || load.getMemref() != input || !row(load.getIndices()))
          return false;
        lane = load;
        continue;
      }
      if (!lane)
        return false;
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (pass.combiner || store.getMemref() != output ||
            store.getValue() != lane || !row(store.getIndices()))
          return false;
        done = true;
        continue;
      }
      if (&op == pass.combiner) {
        Value carry = loop.getRegionIterArgs().front();
        pass.carry = op.getOperand(0) == carry ? 0 : 1;
        if (op.getOperand(pass.carry) != carry ||
            op.getOperand(1 - pass.carry) != lane)
          return false;
        done = true;
        continue;
      }
      if (!isa<arith::ExtFOp, arith::TruncFOp, arith::AddFOp, arith::SubFOp,
               arith::MulFOp, arith::DivFOp, math::ExpOp, math::Exp2Op>(op) ||
          op.getOperand(0) != lane ||
          (op.getNumOperands() == 2 &&
           !loop.isDefinedOutsideOfLoop(op.getOperand(1))))
        return false;
      auto type = op.getResult(0).getType();
      if (!type.isF32() && !(isa<arith::TruncFOp>(op) && type.isF16()))
        return false;
      if (isa<arith::TruncFOp>(op) &&
          (pass.combiner || !isa<memref::StoreOp>(op.getNextNode())))
        return false;
      lane = op.getResult(0);
      pass.maps.push_back(&op);
    }
    if (!done || pass.maps.empty())
      return false;
    if (!passes.empty()) {
      const auto &prev = passes.back();
      if (!prev.combiner || prev.maps.size() > pass.maps.size() ||
          !std::equal(prev.maps.begin(), prev.maps.end(), pass.maps.begin(),
                      sameMap))
        return false;
    }
    passes.push_back(std::move(pass));
    return true;
  }

  bool match(Block &source, const OwnerBatch &batch, int64_t scalarOffset) {
    if (source.getNumArguments() != 1 ||
        batch.views.size() != 2 || batch.batch < 1 ||
        batch.owners % batch.batch)
      return false;
    // A map chain needs a value panel and an independent scratch panel.
    // Reserve another value panel whenever one of the implementations
    // needs to revisit the original inputs after writing a result.
    width = batch.views.front().width;
    if (width < 64 || width % 64 ||
        width > scalarOffset / 8 / batch.batch)
      return false;
    compact = width > scalarOffset / 12 / batch.batch;
    for (auto view : batch.views) {
      auto type = cast<MemRefType>(view.value.getType());
      if (view.invariant || view.width != width ||
          !type.getElementType().isF16())
        return false;
      (view.output ? output : input) = view.value;
    }
    // ownerBatchFacts established dense strides and disjoint output views.
    if (!input || !output || input == output)
      return false;
    for (Operation &op : source.without_terminator()) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (!matchPass(loop, source.getArgument(0)))
          return false;
        // A scalar divisor has a visible rounding point. Leave room for
        // the certified quotient's five temporary rows, in addition to
        // the two live panels. Reuse this scratch for successive rows.
        for (auto *map : passes.back().maps) {
          // An in-place SFU invocation reads each argument exactly once.
          // Polynomials and certified division can revisit their inputs.
          if (compact &&
              (isa<arith::DivFOp, math::ExpOp>(map) ||
               (isa<math::Exp2Op>(map) &&
                (!compiler::hasFastMath(map, arith::FastMathFlags::afn) ||
                 !compiler::allowsSubnormalFlush(map)))))
            return false;
          if (isa<arith::DivFOp>(map) &&
              (scalarOffset - 8 * width * batch.batch < 20 * width ||
               !map->getOperand(1).getType().isF32()))
            return false;
        }
      } else if (!isa<arith::ConstantOp>(op) &&
                 !(isa<arith::AddFOp, arith::SubFOp, arith::MulFOp,
                       arith::DivFOp>(op) &&
                   op.getResult(0).getType().isF32()))
        return false;
    }
    return passes.size() >= 2 && !passes.back().combiner;
  }
};
} // namespace

int64_t batchPrefixSavings(Block &source, const OwnerBatch &batch) {
  Chain chain;
  if (!chain.match(source, batch, batch.scalarOffset))
    return 0;
  // Every pass except the final store is a prefix of the next pass.
  int64_t saved = 0;
  for (const Pass &pass : ArrayRef(chain.passes).drop_back())
    saved += chain.width * int64_t(pass.maps.size());
  return saved;
}

int64_t batchScalarOffset(Block &source, const OwnerBatch &batch, int64_t available) {
  // A workspace sized for a single pass can force redundant widening and
  // recomputation even when there is room for all rows. Keep the existing
  // in-place or two-panel layout whenever the chain already fits.
  int64_t current = batch.scalarOffset;
  if (batch.views.size() != 2 || batch.batch < 2 || batch.batch > 16 ||
      available <= current || batchPrefixSavings(source, batch))
    return current;
  int64_t width = batch.views.front().width;
  if (width <= 0 || width > available / (12 * batch.batch))
    return current;
  // Two live value panels plus one scratch panel, with enough temporary
  // rows for a certified quotient ending in a rounded binary16 store.
  int64_t expanded = (2 * batch.batch + std::max<int64_t>(batch.batch, 6)) *
                     width * sizeof(float);
  if (expanded <= current || expanded > available)
    return current;
  auto larger = batch;
  larger.scalarOffset = expanded;
  return batchPrefixSavings(source, larger) ? expanded : current;
}

bool emitBatchStreams(OpBuilder &b, Block &source, const OwnerBatch &batch,
                      const StreamBuffers &buffers,
                      llvm::function_ref<BatchViews()> views,
                      llvm::function_ref<void()> drainPrevious) {
  Chain chain;
  if (!buffers.pool || !chain.match(source, batch, buffers.scalarOffset))
    return false;
  auto pool = buffers.pool.getDefiningOp<LocalAllocOp>();
  if (!pool || buffers.scalarOffset + batch.batch * 4 > pool.getElements())
    return false;

  // Every earlier pass only reads the input and works in the FP32 pool.
  // The store pass alone narrows into the disjoint output bank. Issue a
  // pending write here, after all failure paths, so its only extra fence
  // is immediately before the next write to that bank.
  const bool overlap = batch.depth == 2 && batch.batch > 1 && !chain.compact &&
                       isa<arith::TruncFOp>(chain.passes.back().maps.back());
  if (overlap)
    drainPrevious();

  const auto loc = source.getParentOp()->getLoc();
  auto number = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIntOp>(loc, v, 64);
  };
  auto panel = [&](int64_t offset) -> Value {
    auto ptr = MemRefType::get({ShapedType::kDynamic}, b.getF32Type(),
                               AffineMap{}, b.getStringAttr("private"));
    return b.create<LocalViewOp>(loc, ptr, buffers.pool, number(offset));
  };
  Value cols = number(chain.width), rows = number(batch.batch);
  int64_t cells = batch.batch * chain.width;
  Value lanes = number(cells), data = panel(0);
  Value planes[] = {data, chain.compact ? data : panel(cells * 4)};
  Value scratch = panel(cells * (chain.compact ? 4 : 8));
  Value totals = panel(buffers.scalarOffset);
  auto storage = views();
  Value current = storage.lookup(chain.input);
  auto row = [&](Value base, int64_t i) -> Value {
    return b.create<LinearAddressOp>(loc, base.getType(), base, number(i),
                                     cols);
  };
  SmallVector<IRMapping, 2> scalars(batch.batch);
  unsigned passIndex = 0, prefix = 0;
  for (Operation &op : source.without_terminator()) {
    if (isa<arith::ConstantOp>(op)) {
      if (op.getResult(0).getType().isF32()) {
        Value c = b.clone(op)->getResult(0);
        for (auto &mapping : scalars)
          mapping.map(op.getResult(0), c);
      }
      continue;
    }
    if (!isa<scf::ForOp>(op)) {
      for (auto &mapping : scalars)
        b.clone(op, mapping);
      continue;
    }
    auto &pass = chain.passes[passIndex++];
    for (Operation *map : ArrayRef(pass.maps).drop_front(prefix)) {
      // The target may implement the two author roundings in one private
      // map. Keep the unrounded result inaccessible outside that region.
      auto div = dyn_cast<arith::DivFOp>(map);
      auto castOp = dyn_cast_or_null<arith::TruncFOp>(map->getNextNode());
      int64_t bytes = buffers.halfQuotientScratchBytesPerLane;
      if (div && castOp && !pass.combiner && castOp == pass.maps.back() &&
          div->hasOneUse() && castOp.getIn() == div && !castOp.getRoundingmodeAttr() &&
          div.getFastmath() == arith::FastMathFlags::none &&
          chain.width >= 256 && chain.width % 128 == 0 && bytes > 0 &&
          buffers.scalarOffset - 8 * cells >= bytes * chain.width) {
        if (overlap)
          b.create<FenceOp>(loc, FenceScope::Transfer);
        for (int64_t i = 0; i < batch.batch; ++i)
          emitLocalExpression(b, {map, castOp}, div->getOperands(),
              {row(current, i), scalars[i].lookupOrDefault(div.getRhs())},
              row(storage.lookup(chain.output), i), cols, {}, true, cols, scratch);
        break;
      }
      if (overlap && isa<arith::TruncFOp>(map))
        b.create<FenceOp>(loc, FenceScope::Transfer);
      Value dst = isa<arith::TruncFOp>(map) ? storage.lookup(chain.output)
                                            : planes[prefix % 2];
      if (map->getNumOperands() == 1) {
        auto work = isa<math::ExpOp, math::Exp2Op>(map) ? scratch : Value{};
        emitLocalMap(b, *map, dst, lanes, true, {current}, {}, work);
      } else {
        Value rhs = map->getOperand(1);
        if (isa<arith::DivFOp>(map)) {
          for (int64_t i = 0; i < batch.batch; ++i)
            emitLocalMap(b, *map, row(dst, i), cols, true,
                         {row(current, i), scalars[i].lookupOrDefault(rhs)}, {}, scratch);
        } else if (rhs.getDefiningOp<arith::ConstantOp>()) {
          emitLocalMap(b, *map, dst, lanes, true,
                       {current, scalars.front().lookupOrDefault(rhs)});
        } else {
          for (int64_t i = 0; i < batch.batch; ++i)
            emitLocalMap(b, *map, row(dst, i), cols, true,
                         {row(current, i), scalars[i].lookupOrDefault(rhs)});
        }
      }
      ++prefix;
      current = dst;
    }
    if (!pass.combiner)
      continue;
    emitPanelReduction(b, *pass.combiner, totals, scratch, current, rows, cols,
                       cols, {}, pass.carry);
    // Retain the author's initial value and original operand order.
    for (int64_t i = 0; i < batch.batch; ++i) {
      Value part =
          b.create<LoadElementOp>(loc, b.getF32Type(), totals, number(i));
      IRMapping args;
      args.map(pass.combiner->getOperand(pass.carry),
               scalars[i].lookupOrDefault(pass.loop.getInitArgs().front()));
      args.map(pass.combiner->getOperand(1 - pass.carry), part);
      scalars[i].map(pass.loop.getResult(0),
                     b.clone(*pass.combiner, args)->getResult(0));
    }
    b.create<FenceOp>(loc, FenceScope::Compute);
  }
  return true;
}
} // namespace intentdsl::dsa
