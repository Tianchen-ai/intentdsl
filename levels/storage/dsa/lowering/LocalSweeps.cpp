#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
// Scalar arithmetic legalization expands minimum into minnum plus two
// NaN guards. Recover the IEEE operator only when both guards agree.
Value nanAlternative(Value v) {
  auto sel = v.getDefiningOp<arith::SelectOp>();
  if (!sel)
    return {};
  auto cmp = sel.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpFPredicate::UNE ||
      cmp.getLhs() != cmp.getRhs() || sel.getTrueValue() != cmp.getLhs())
    return {};
  return sel.getFalseValue();
}
arith::MinNumFOp minimum(Value v) {
  auto a = nanAlternative(v);
  if (!a)
    return {};
  auto b = nanAlternative(a);
  auto m = b ? b.getDefiningOp<arith::MinNumFOp>() : arith::MinNumFOp{};
  if (!m || m.getLhs() != v.getDefiningOp()->getOperand(1) ||
      m.getRhs() != a.getDefiningOp()->getOperand(1))
    return {};
  return m;
}

struct Step {
  enum Kind { Scalar, Input, Map, Minimum, Prefix };
  Kind kind;
  Value result;
  SmallVector<Value, 2> args;
  bool inclusive = false;
};

struct Sweep {
  scf::ForOp loop;
  StoreElementOp store;
  int64_t width;
  DenseSet<Value> panel, visited;
  SmallVector<Step> steps;
  bool lane(Value v) {
    auto ext = v.getDefiningOp<arith::IndexCastOp>();
    return ext && ext.getIn() == loop.getInductionVar();
  }

  bool collect(Value v) {
    if (loop.isDefinedOutsideOfLoop(v) || !visited.insert(v).second)
      return true;
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != loop.getBody() || op->getNumResults() != 1)
      return false;
    if (auto load = dyn_cast<LoadElementOp>(op)) {
      auto source = load.getSource();
      if (!source.getDefiningOp<LocalAllocOp>() ||
          source == store.getDestination())
        return false;
      if (!lane(load.getIndex())) {
        auto index = load.getIndex().getDefiningOp<arith::IndexCastOp>();
        if (!index || !loop.isDefinedOutsideOfLoop(index.getIn()))
          return false;
        steps.push_back({Step::Scalar, v, {source, index.getIn()}});
      } else {
        steps.push_back({Step::Input, v, {source}});
        panel.insert(v);
      }
      return true;
    }
    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      if (auto m = minimum(v)) {
        if (!collect(m.getLhs()) || !panel.contains(m.getLhs()) ||
            !loop.isDefinedOutsideOfLoop(m.getRhs()) || !v.getType().isF32())
          return false;
        steps.push_back({Step::Minimum, v, {m.getLhs(), m.getRhs()}});
      } else {
        auto test = sel.getCondition().getDefiningOp<arith::CmpIOp>();
        if (!test || !loop.isDefinedOutsideOfLoop(sel.getFalseValue()) ||
            !matchPattern(sel.getFalseValue(), m_PosZeroFloat()) ||
            !v.getType().isF32() || !collect(sel.getTrueValue()) ||
            !panel.contains(sel.getTrueValue()))
          return false;
        Value iv = loop.getInductionVar();
        using P = arith::CmpIPredicate;
        auto pred = test.getPredicate();
        bool forward =
            test.getLhs() == iv && (pred == P::slt || pred == P::sle);
        bool reverse =
            test.getRhs() == iv && (pred == P::sgt || pred == P::sge);
        if (!forward && !reverse)
          return false;
        Value limit = forward ? test.getRhs() : test.getLhs();
        if (!loop.isDefinedOutsideOfLoop(limit))
          return false;
        steps.push_back({Step::Prefix,
                         v,
                         {sel.getTrueValue(), limit, sel.getFalseValue()},
                         pred == P::sle || pred == P::sge});
      }
      panel.insert(v);
      return true;
    }
    if (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::ExtFOp,
             arith::TruncFOp, math::ExpOp, math::Exp2Op>(op))
      return false;
    auto type = v.getType();
    if (!type.isF32() && !type.isF16() && !type.isBF16())
      return false;
    for (Value operand : op->getOperands())
      if (!collect(operand))
        return false;
    if (llvm::none_of(op->getOperands(),
                      [&](Value x) { return panel.contains(x); }))
      return false;
    if (!type.isF32() && !isa<arith::TruncFOp>(op))
      return false;
    steps.push_back({Step::Map, v, llvm::to_vector<2>(op->getOperands())});
    panel.insert(v);
    return true;
  }

  bool match() {
    if (loop.getNumResults() ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return false;
    width = getConstantIntValue(loop.getUpperBound()).value_or(0);
    if (width < 64 || width > 4096 || width % 64)
      return false;
    auto stores = loop.getBody()->getOps<StoreElementOp>();
    if (!llvm::hasSingleElement(stores))
      return false;
    store = *stores.begin();
    if (!store.getDestination().getDefiningOp<LocalAllocOp>() ||
        !lane(store.getIndex()))
      return false;
    for (auto &op : loop.getBody()->without_terminator())
      if (&op != store && !isa<LoadElementOp>(op) &&
          (op.getNumRegions() || !isPure(&op)))
        return false;
    return collect(store.getValue()) && panel.contains(store.getValue());
  }

  void lower(scf::ForOp jobs, LocalMemory &memory, unsigned &serial) {
    auto loc = loop.getLoc();
    OpBuilder b(loop);
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto toLong = [&](Value n) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), n);
    };
    auto fence = [&]() { b.create<FenceOp>(loc, FenceScope::All); };
    auto allocate = [&](Type type) -> Value {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(jobs);
      memory.privateBuffer("local_map_" + std::to_string(serial++), type,
                           width);
      auto ptr = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                 b.getStringAttr("private"));
      return b.create<LocalAllocOp>(loc, ptr, width);
    };
    Value lanes = number(width), scratch, bits;
    IRMapping mapped;
    fence();
    for (auto &step : steps) {
      auto source = step.result;
      auto *op = source.getDefiningOp();
      SmallVector<Value> inputs;
      for (auto x : step.args)
        inputs.push_back(mapped.lookupOrDefault(x));
      if (step.kind == Step::Input) {
        if (source == store.getValue()) {
          b.create<TransferOp>(loc, store.getDestination(), inputs.front(),
                               lanes, false);
          fence();
        }
        mapped.map(source, inputs.front());
        continue;
      }
      if (step.kind == Step::Scalar) {
        auto read = b.create<LoadElementOp>(loc, source.getType(), inputs[0],
                                            toLong(inputs[1]));
        mapped.map(source, read.getResult());
        continue;
      }
      Value dst = source == store.getValue() ? store.getDestination()
                                             : allocate(source.getType());
      if (step.kind == Step::Prefix) {
        // Clip in signed index space before adding the inclusive endpoint.
        Value stop = b.create<arith::MinSIOp>(loc, toLong(inputs[1]), lanes);
        if (step.inclusive)
          stop = b.create<arith::AddIOp>(loc, stop, number(1));
        Value count = b.create<arith::MinSIOp>(loc, stop, lanes);
        b.create<LocalFillOp>(loc, dst, lanes, inputs[2]);
        fence();
        Value some = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                             count, number(0));
        b.create<scf::IfOp>(loc, some, [&](OpBuilder &at, Location here) {
          at.create<TransferOp>(here, dst, inputs[0], count, false);
          at.create<scf::YieldOp>(here);
        });
      } else {
        Value temp;
        if (step.kind == Step::Minimum || isa<math::ExpOp, math::Exp2Op>(op)) {
          if (!scratch)
            scratch = allocate(b.getF32Type());
          temp = scratch;
        } else if (source.getType().isBF16()) {
          if (!bits)
            bits = allocate(b.getBF16Type());
          temp = bits;
        }
        if (step.kind == Step::Minimum) {
          auto m = minimum(source);
          auto a = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
          auto restored = b.create<arith::MinimumFOp>(loc, a, m.getRhs());
          emitLocalMap(b, *restored, dst, lanes, true, inputs, {}, temp);
          restored.erase();
          a.erase();
        } else {
          emitLocalMap(b, *op, dst, lanes, true, inputs, {}, temp);
        }
      }
      fence();
      mapped.map(source, dst);
    }
    loop.erase();
  }
};
} // namespace

void liftLocalMaps(scf::ForOp jobs, LocalMemory &memory, int64_t &remaining,
                   unsigned &serial, int64_t align) {
  SmallVector<scf::ForOp> loops;
  jobs.getRegion().walk([&](scf::ForOp loop) { loops.push_back(loop); });
  for (auto loop : loops) {
    Sweep s{loop, {}, 0, {}, {}, {}};
    if (!s.match())
      continue;
    int64_t bytes = (s.steps.size() + 2) * llvm::alignTo(4 * s.width, align);
    if (bytes > remaining)
      continue;
    remaining -= bytes;
    s.lower(jobs, memory, serial);
  }
}
} // namespace intentdsl::dsa
