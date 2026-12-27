#include "OwnerConversion.h"
#include "llvm/ADT/SetVector.h"
#include "IndexedCarries.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
namespace {
// A guarded neighborhood may request the same member reduction from
// several adjacent output positions. Stage the shared value in its own
// coordinates. The consumer still applies the original guard, padding,
// iteration order, denominator and epilogue.
struct Neighborhood {
  scf::IfOp sample;
  SmallVector<Value> position;
  SmallVector<int64_t> dims;
  DenseMap<Value, Value> terms;
  llvm::SetVector<Value> inputs;
  int64_t batches = 0, members = 0, positions = 1, span = 0;
};

static bool analyze(Neighborhood &p, func::FuncOp fn, Operation &space,
                    const CallFacts &facts, const OwnerMachine &machine) {
  auto sample = p.sample;
  if (!sample.elseBlock() || sample.getNumResults() != 1 ||
      !sample.getResult(0).getType().isF32()) return false;
  int64_t repetitions = 1;
  for (Operation *op = sample->getParentOp(); op != &space; op = op->getParentOp()) {
    auto f = dyn_cast<scf::ForOp>(op);
    if (!f || getConstantIntValue(f.getLowerBound()) != 0 ||
        getConstantIntValue(f.getStep()) != 1) return false;
    auto n = getConstantIntValue(f.getUpperBound());
    if (!n || *n <= 0 || *n > 512 / repetitions) return false;
    repetitions *= *n;
  }
  auto stores = space.getRegion(0).front().getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores)) return false;
  auto store = *stores.begin();
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  if (!owners || owners.getInt() <= 0) return false;
  auto pure = [&](auto &self, Value v, scf::ForOp fold) -> bool {
    if (p.terms.contains(v)) return !fold;
    auto *op = v.getDefiningOp();
    if (!op) return false;
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto arg = dyn_cast<BlockArgument>(read.getMemRef());
      if (!fold || !read.getType().isF32() || !arg || arg.getOwner() != &fn.front() ||
          fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
          !orderedViewsDisjoint(fn, &facts, store.getMemRef(), arg)) return false;
      auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
      auto pos = read.getIndices();
      if (!dims || dims.size() < 3 || pos.size() != dims.size() ||
          dims[1] != p.members || pos[1] != fold.getInductionVar()) return false;
      if (p.position.empty()) {
        p.batches = dims[0];
        if (p.batches <= 0 || p.batches > 65535) return false;
        for (auto n : dims.asArrayRef().drop_front(2)) {
          if (n <= 0 || n > INT32_MAX / p.positions) return false;
          p.positions *= n;
        }
        if (p.positions > INT32_MAX / p.batches) return false;
        llvm::append_range(p.dims, dims.asArrayRef());
        llvm::append_range(p.position, pos);
      }
      if (!llvm::equal(p.dims, dims.asArrayRef())) return false;
      for (auto [i, coordinate] : llvm::enumerate(pos))
        if (i != 1 && (coordinate != p.position[i] ||
                       sample.getThenRegion().isAncestor(coordinate.getParentRegion())))
          return false;
      p.inputs.insert(arg);
      return true;
    }
    if (isa<arith::ConstantOp>(op)) return v.getType().isF32();
    if (op->getNumRegions() || op->getNumResults() != 1 ||
        !op->hasTrait<OpTrait::Elementwise>() || !isPure(op) ||
        (!v.getType().isF32() && !v.getType().isInteger(1))) return false;
    return llvm::all_of(op->getOperands(), [&](Value x) { return self(self, x, fold); });
  };
  for (auto f : sample.thenBlock()->getOps<scf::ForOp>()) {
    auto n = getConstantIntValue(f.getUpperBound());
    if (!n || *n < machine.warpSize || !llvm::isPowerOf2_64(*n) ||
        (p.members && p.members != *n) ||
        getConstantIntValue(f.getLowerBound()) != 0 ||
        getConstantIntValue(f.getStep()) != 1 ||
        !f->hasAttr("kir.permutable_reduction") || f.getNumResults() != 1 ||
        !f.getResult(0).getType().isF32() || !matchPattern(f.getInitArgs()[0], m_PosZeroFloat()))
      return false;
    p.members = *n;
    auto add = f.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
    auto carry = f.getRegionIterArgs()[0];
    if (!add || !carry.hasOneUse() || !shared::isReorderableSum(add, f) ||
        add->hasAttr("denormal-fp-math")) return false;
    auto value = add.getLhs() == carry ? add.getRhs() : add.getLhs();
    if ((add.getLhs() != carry && add.getRhs() != carry) || !pure(pure, value, f))
      return false;
    p.terms[f.getResult(0)] = value;
  }
  if (p.terms.size() < 2 || p.position.empty() ||
      !pure(pure, sample.thenYield().getOperand(0), {}) ||
      owners.getInt() > INT64_MAX / repetitions ||
      owners.getInt() * repetitions <= p.positions * p.batches) return false;
  int64_t words = p.members * (p.inputs.size() + 2);
  if (machine.warpSize < 1 || p.members > machine.residentRegisters ||
      words > machine.residentRegisters / machine.warpSize ||
      p.positions % machine.warpSize) return false;
  p.span = machine.warpSize;
  // A write, atomic or unknown effect could invalidate staged values.
  return !space.walk([&](Operation *op) {
    if (op == &space || op == store || isa<memref::LoadOp, scf::IfOp, scf::ForOp>(op) ||
        op->hasTrait<OpTrait::IsTerminator>() || isPure(op))
      return WalkResult::advance();
    return WalkResult::interrupt();
  }).wasInterrupted();
}
} // namespace

void stageRepeatedMembers(func::FuncOp fn, Operation &space, StringRef unit,
                          const compiler::TargetProfile &profile) {
  auto *machine = profile.services.get<OwnerMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (!machine || !facts || fn->hasAttr("block.pre_stage") || fn->hasAttr("block.owner_scratch") ||
      fn->hasAttr("kir.strict_numerics") || fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      space.hasAttr("block.column_fold")) return;
  Neighborhood p;
  space.walk([&](scf::IfOp branch) {
    if (branch.thenBlock()->getOps<scf::ForOp>().empty()) return WalkResult::advance();
    p.sample = branch;
    return WalkResult::interrupt();
  });
  if (!p.sample || !analyze(p, fn, space, *facts, *machine)) return;
  auto slot = fn.getNumArguments();
  auto pre = columnStage(fn, unit, p.batches, p.positions, p.members, p.span, false);
  auto ws = pre.getArgument(slot);
  Tiles t(pre, "column_partials", unit, space.getName().getDialectNamespace(), ws);
  auto &b = t.b;
  auto at = t.loc;
  auto layout = b.getDenseI64ArrayAttr({p.batches * p.members, p.positions, p.members, p.span});
  t.program->setAttr("block.column_fold", layout);
  space.setAttr("block.column_fold", layout);
  auto group = t.pid(1);
  auto packet = t.pid(0);
  auto position = t.stepped(b.create<arith::MulIOp>(at, packet, t.integer(p.span)), p.span);
  SmallVector<Value> coords(p.dims.size());
  SmallVector<int64_t> axes(p.dims.size(), 1);
  coords[0] = group;
  coords[1] = t.lanes(p.members);
  axes[0] = -1;
  axes[1] = 0;
  auto current = position;
  for (int i = int(p.dims.size()) - 1; i >= 2; --i) {
    auto stride = t.like(t.integer(p.dims[i]), current.getType());
    coords[i] = i > 2 ? b.create<arith::RemSIOp>(at, current, stride).getResult() : current;
    if (i > 2) current = b.create<arith::DivSIOp>(at, current, stride);
  }
  // A complete suffix panel has a single rectangular address for all
  // terms, even when the consumer uses overlapping, padded neighborhoods.
  // Decompose the packet number once. Keep the general coordinates when
  // a packet would straddle a row or the target prefers pointer tiles.
  SmallVector<int64_t> sizes{1, p.members};
  SmallVector<Value> ids{group, t.integer(0)};
  if (!appendColumnTile(t, packet, ArrayRef<int64_t>(p.dims).drop_front(2),
                        p.span, ids, sizes))
    ids.clear();
  DenseMap<Value, Value> operands;
  for (Value input : p.inputs) {
    auto base = pre.getArgument(cast<BlockArgument>(input).getArgNumber());
    operands[input] = ids.empty() ? t.read(base, t.address(base, coords, axes)) :
        t.reshapeTile(tileRead(t, base, ids, sizes), {p.members, p.span});
  }
  DenseMap<Value, Value> cache;
  auto lower = [&](auto &self, Value v, bool inside) -> Value {
    if (auto value = cache.lookup(v)) return value;
    if (auto term = p.terms.lookup(v))
      return cache[v] = t.reduce(self(self, term, true), "sum", 0);
    if (auto read = v.getDefiningOp<memref::LoadOp>()) return operands.lookup(read.getMemRef());
    auto *op = v.getDefiningOp();
    SmallVector<int64_t> shape{p.span};
    if (inside) shape.insert(shape.begin(), p.members);
    auto ty = t.shaped(shape, v.getType());
    if (isa<arith::ConstantOp>(op)) return t.like(b.clone(*op)->getResult(0), ty);
    SmallVector<Value> args;
    for (auto x : op->getOperands()) args.push_back(self(self, x, inside));
    OperationState s(at, op->getName());
    s.addOperands(args);
    s.addTypes(ty);
    s.addAttributes(op->getAttrs());
    return b.create(s)->getResult(0);
  };
  auto value = lower(lower, p.sample.thenYield().getOperand(0), false);
  storeRow(t, ws, value, packet, p.span, group);
  t.op("end");
  auto &region = *p.sample.thenBlock();
  b.setInsertionPointToStart(&region);
  Value pos = p.position[2];
  for (unsigned i = 3; i < p.position.size(); ++i) {
    auto product = b.create<arith::MulIOp>(at, pos, b.create<arith::ConstantIndexOp>(at, p.dims[i]));
    pos = b.create<arith::AddIOp>(at, product, p.position[i]);
  }
  Value staged = b.create<memref::LoadOp>(at, fn.getArgument(slot), ValueRange{p.position[0], pos});
  auto end = p.sample.thenYield();
  end->setOperand(0, staged);
  while (end->getPrevNode() != staged.getDefiningOp()) end->getPrevNode()->erase();
}
} // namespace intentdsl::block
