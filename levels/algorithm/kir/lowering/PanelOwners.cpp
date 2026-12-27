#include "Combine.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Projection.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "BoundExtent.h"
#include "IntegerMap.h"
#include "OwnerAssembly.h"
#include "PrefixRow.h"
#include "OwnerDomains.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Philox.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "mlir/Transforms/RegionUtils.h"

#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include <cmath>
#include <limits>
#include <map>

namespace intentdsl::kir {
using namespace mlir;
void widenMemberLoops(func::FuncOp, StringRef, const CallFacts *, int64_t, bool);
void fusePrivateReduction(func::FuncOp, Operation &, const CallFacts *);
void fuseIndependentDomains(func::FuncOp);
Operation *partitionIndirectStore(Operation *);
Value field(Operation *pack, Attribute key);
void promoteSlotLoops(func::FuncOp);
void flattenState(Operation *, bool memberMoments = false, bool keepReducer = false);
Value projectIndex(OpBuilder &b, Location loc, StringRef k, Type t,
                   ValueRange args, DenseSet<Value> &nonnegative) {
  if (args.empty() || !(args.front().getType().isIndex() || args.front().getType().isInteger(1)))
    return {};
  Value x = args[0], y = args.size() > 1 ? args[1] : Value();
  if (k == "cast" && t == x.getType())
    return x;
  if (k == "add")
    return b.createOrFold<arith::AddIOp>(loc, x, y);
  if (k == "sub")
    return b.createOrFold<arith::SubIOp>(loc, x, y);
  if (k == "mul")
    return b.createOrFold<arith::MulIOp>(loc, x, y);
  if (k == "floordiv") {
    auto value = b.createOrFold<arith::FloorDivSIOp>(loc, x, y);
    APInt divisor;
    if (nonnegative.contains(x) &&
        matchPattern(y, m_ConstantInt(&divisor)) &&
        divisor.isStrictlyPositive())
      nonnegative.insert(value);
    return value;
  }
  if (k == "ceildiv")
    return b.createOrFold<arith::CeilDivSIOp>(loc, x, y);
  if (k == "rem")
    return b.createOrFold<arith::RemSIOp>(loc, x, y);
  if (k == "floor_mod")
    return floorRemainder(b, loc, x, y, nonnegative.contains(x));
  if (k == "select")
    return b.createOrFold<arith::SelectOp>(loc, x, y, args[2]);
  if (k == "bit_and" || k == "logical_and")
    return b.createOrFold<arith::AndIOp>(loc, x, y);
  if (k == "bit_or" || k == "logical_or")
    return b.createOrFold<arith::OrIOp>(loc, x, y);
  auto pred = llvm::StringSwitch<std::optional<arith::CmpIPredicate>>(k)
                  .Case("lt", arith::CmpIPredicate::slt)
                  .Case("le", arith::CmpIPredicate::sle)
                  .Case("gt", arith::CmpIPredicate::sgt)
                  .Case("ge", arith::CmpIPredicate::sge)
                  .Case("eq", arith::CmpIPredicate::eq)
                  .Case("ne", arith::CmpIPredicate::ne)
                  .Default({});
  if (pred) {
    APInt z;
    if (k == "lt" && nonnegative.contains(x) &&
        matchPattern(y, m_ConstantInt(&z)) && z.isZero())
      return b.create<arith::ConstantIntOp>(loc, 0, 1);
    return b.createOrFold<arith::CmpIOp>(loc, *pred, x, y);
  }
  return {};
}

namespace {
using Coords = SmallVector<Value>;

// I.reduce grants permutation of its members. Association of contiguous
// segments alone never licenses interleaved SIMD lanes. A local numerical
// restriction can still prohibit regrouping within a permitted reduction.
bool permitsInterleavedReduction(func::FuncOp fn, Operation *source) {
  return isa<reduce>(source) && !fn->hasAttr("kir.strict_numerics") &&
         fn->getAttrOfType<StringAttr>("kir.normalization") != "source";
}

// Interchange a pointwise carried vector with a full trailing-axis store.
// The sole carried use is pointwise and no intervening effect may observe
// either evaluation. The Out binding is disjoint from every input read.
bool independentMemberCarry(scf::ForOp loop, func::FuncOp fn) {
  if (!loop || loop.getNumResults() != 1 || !loop.getResult(0).hasOneUse())
    return false;
  auto tensor = dyn_cast<RankedTensorType>(loop.getResult(0).getType());
  auto *store = *loop.getResult(0).getUsers().begin();
  if (!tensor || tensor.getRank() != 1 || !tensor.getElementType().isF32() ||
      store->getName().getStringRef() != "kir.view_store" ||
      store->getBlock() != loop->getBlock() || !loop->isBeforeInBlock(store) ||
      store->getOperand(1) != loop.getResult(0) ||
      !store->getAttrOfType<StringAttr>("layout").getValue().ends_with("a"))
    return false;
  Value state = loop.getRegionIterArgs().front();
  auto *update = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
  if (!state.hasOneUse() || !update || update->getNumOperands() != 2 ||
      update->getName().getStringRef() != "kir.map" ||
      update->getAttrOfType<StringAttr>("opcode") != "add" ||
      update->getOperand(0) != state)
    return false;
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return false;
  }
  auto direction = [&](Value v, StringRef expected) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == &fn.front() &&
           (*abi->getAsArray())[arg.getArgNumber()].getAsObject()->getString("direction") == expected;
  };
  if (!direction(store->getOperand(0), "Out") ||
      !llvm::all_of(llvm::make_range(std::next(loop->getIterator()), store->getIterator()),
                    [](Operation &v) { return isMemoryEffectFree(&v); }))
    return false;
  return !loop.walk([&](Operation *v) {
    if (v == loop || isMemoryEffectFree(v))
      return WalkResult::advance();
    return v->getName().getStringRef() == "kir.view_load" && direction(v->getOperand(0), "In")
               ? WalkResult::advance() : WalkResult::interrupt();
  }).wasInterrupted();
}
int rank(Value v) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  return t ? t.getRank() : 0;
}
Value readView(Operation *op) {
  if (auto load = dyn_cast<memref::LoadOp>(op))
    return load.getMemref();
  if (op->getName().stripDialect() == "slice_read")
    return op->getOperand(0);
  return {};
}

struct Element {
  OpBuilder b;
  Location loc;
  func::FuncOp fn;
  const CallFacts *facts;
  StringRef dialect;
  int64_t residentMembers;
  RecordBuilder recordBuilder = nullptr;
  bool mappedRowGuards = false;
  bool invalid = false;
  struct Binding {
    Value scalar;
    Coords coords;
  };
  DenseMap<Value, Binding> env;
  struct PublishedRow { Value view, owner; };
  DenseMap<Value, PublishedRow> published;
  // Projected tuple/record members at the current scalar iteration. Keys use
  // the source field identity, independent of dictionary ordering.
  DenseMap<std::pair<Value, Attribute>, Value> projected;
  // SCF builds a region before its enclosing operation is inserted. Keep its
  // logical parent for reuse of values already emitted at a dominating point.
  DenseMap<Block *, Block *> parent;
  void enter(OpBuilder &nested, Block *enclosing) {
    parent[nested.getInsertionBlock()] = enclosing;
    b.restoreInsertionPoint(nested.saveInsertionPoint());
  }

  using CoordinateKey = std::pair<bool, const void *>;
  using ElementKey = std::tuple<Block *, void *, std::vector<CoordinateKey>>;
  std::map<ElementKey, Value> cache;
  static ElementKey key(Block *block, Value v, ArrayRef<Value> coords) {
    std::vector<CoordinateKey> ids;
    for (Value x : coords) {
      // Broadcast and slice projection can create a fresh literal for
      // each use of a unit dimension. Equal typed constants denote the
      // same coordinate even when their defining operations differ.
      if (auto c = x.getDefiningOp<arith::ConstantOp>())
        ids.emplace_back(true, c.getValue().getAsOpaquePointer());
      else
        ids.emplace_back(false, x.getAsOpaquePointer());
    }
    return {block, v.getAsOpaquePointer(), std::move(ids)};
  }
  Element(Operation *root, func::FuncOp fn, const CallFacts *facts,
          StringRef dialect, int64_t residentMembers = 0)
      : b(root), loc(root->getLoc()), fn(fn), facts(facts), dialect(dialect),
        residentMembers(residentMembers) {}
  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value error(Value v, StringRef msg) {
    if (!invalid)
      emitError(v.getLoc(), msg) << " for " << v;
    invalid = true;
    Type t = getElementTypeOrSelf(v.getType());
    if (!t.isIntOrIndexOrFloat())
      t = b.getIndexType();
    return b.create<arith::ConstantOp>(loc, b.getZeroAttr(t));
  }
  Value viewDim(Value base, unsigned axis) {
    if (auto it = locals.find(base); it != locals.end())
      return index(it->second.shape[axis]);
    auto arg = dyn_cast<BlockArgument>(base);
    if (arg && facts && arg.getArgNumber() < facts->arguments.size())
      if (auto *obj = facts->arguments[arg.getArgNumber()].getAsObject())
        if (auto *s = obj->getArray("shape"); s && axis < s->size())
          if (auto n = (*s)[axis].getAsInteger())
            return index(*n);
    return b.create<memref::DimOp>(loc, base, axis);
  }
  Value folded(OpFoldResult f) {
    if (auto a = dyn_cast<Attribute>(f))
      return index(cast<IntegerAttr>(a).getInt());
    return get(cast<Value>(f), {});
  }
  static bool equivalent(Value x, Value y) {
    if (x == y)
      return true;
    APInt a, d;
    return matchPattern(x, m_ConstantInt(&a)) &&
           matchPattern(y, m_ConstantInt(&d)) && a == d;
  }
  // max(s, 0) is a singleton exactly when s is. Dynamic domain lengths
  // and record initializers can express the same extent in these two ways.
  // Only compare the singleton predicates: the two sizes are not generally
  // interchangeable for negative s.
  static Value singletonSource(Value x) {
    while (auto m = x.getDefiningOp<arith::MaxSIOp>()) {
      if (matchPattern(m.getLhs(), m_Zero()))
        x = m.getRhs();
      else if (matchPattern(m.getRhs(), m_Zero()))
        x = m.getLhs();
      else
        break;
    }
    return x;
  }
  static bool sameSingleton(Value x, Value y) {
    if (x.getType() != y.getType())
      return false;
    x = singletonSource(x);
    y = singletonSource(y);
    if (equivalent(x, y))
      return true;
    auto a = x.getDefiningOp<arith::SubIOp>();
    auto b = y.getDefiningOp<arith::SubIOp>();
    return a && b && equivalent(a.getLhs(), b.getLhs()) &&
           equivalent(a.getRhs(), b.getRhs());
  }
  static Value testedSingleton(Value cond) {
    auto cmp = cond.getDefiningOp<arith::CmpIOp>();
    return cmp && cmp.getPredicate() == arith::CmpIPredicate::eq &&
           matchPattern(cmp.getRhs(), m_One()) ? cmp.getLhs() : Value{};
  }
  Value choose(Value condition, Value yes, Value no) {
    if (equivalent(yes, no))
      return yes;
    if (auto size = testedSingleton(condition)) {
      if (sameSingleton(size, no) && (matchPattern(yes, m_One()) || sameSingleton(size, yes)))
        return no;
      // Projecting an already-broadcast coordinate on the very same
      // singleton axis is idempotent. Keep the original SSA coordinate.
      if (auto previous = no.getDefiningOp<arith::SelectOp>())
        if (auto original = testedSingleton(previous.getCondition()))
          if (equivalent(yes, previous.getTrueValue()) && sameSingleton(size, original))
            return no;
    }
    return b.createOrFold<arith::SelectOp>(loc, condition, yes, no);
  }
  Value unit(Value size) {
    if (auto lower = minimumTileLength(size, facts); lower && *lower > 1)
      return b.create<arith::ConstantIntOp>(loc, 0, 1);
    return b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size,
                                         index(1));
  }
  static SmallVector<int64_t> axes(Operation *op, StringRef name) {
    return llvm::to_vector(
        op->getAttrOfType<DenseI64ArrayAttr>(name).asArrayRef());
  }
  // For each input coordinate, record either an output dimension, or the
  // negative ordinal of its contracted dimension.
  static std::pair<SmallVector<int>, SmallVector<int>>
  projectProduct(Operation *op) {
    int next = axes(op, "batch_lhs").size();
    auto mapping = [&](int side) {
      SmallVector<int> m(rank(op->getOperand(side)), INT_MIN);
      for (auto [i, d] :
           llvm::enumerate(axes(op, side ? "batch_rhs" : "batch_lhs")))
        m[d] = i;
      for (auto [i, d] :
           llvm::enumerate(axes(op, side ? "axes_rhs" : "axes_lhs")))
        m[d] = -int(i) - 1;
      for (int &j : m)
        if (j == INT_MIN)
          j = next++;
      return m;
    };
    auto left = mapping(0);
    return {left, mapping(1)};
  }
  DenseSet<Value> nonnegative;
  // The parent scf.for is not attached while the SCF builder invokes
  // the region callback. Record proven bounds for just that region.
  DenseMap<Value, int64_t> inductionLimits;
  DenseMap<Value, Operation *> pointwiseReads;
  Operation *publishing = nullptr;
  Value publicationIndex;
  DenseSet<Operation *> memberCarries;
  DenseMap<Operation *, Value> carriedPublications;

  bool formLaneCarry(scf::ForOp loop);
  // SSA slots for owner-private buffers; loop and conditional yields carry
  // their contents alongside the source program's explicit state.
  struct Local {
    SmallVector<int64_t> shape;
    Coords slots;
    Value storage;
    // A whole immutable tensor snapshot may be addressed directly.
    // Mutable DSL buffers retain their target-specific access operations.
    bool snapshot = false;
    bool indexed() const {
      return slots.size() == 1 && isa<RankedTensorType>(slots.front().getType());
    }
  };
  Value privateRead(Value storage, Value at) {
    return b.create<PrivateLoad>(loc, getElementTypeOrSelf(storage), storage, at);
  }
  void privateWrite(Value storage, Value at, Value value) {
    b.create<PrivateStore>(loc, value, storage, at);
  }
  Value allocatePrivate(Block &owner, int64_t count, Type element, Value init) {
    Value storage;
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&owner);
      storage = b.create<memref::AllocaOp>(loc, MemRefType::get({count}, element));
    }
    if (!init)
      return storage;
    auto fill = b.create<scf::ForOp>(loc, index(0), index(count), index(1));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(fill.getBody());
    privateWrite(storage, fill.getInductionVar(), init);
    return storage;
  }

  // A complete splat can be stored with one loop. General slice assignment
  // may have overlapping sources and needs the original snapshot semantics.
  static Value splatUpdate(Operation *store) {
    auto layout = store->getAttrOfType<StringAttr>("layout").getValue();
    if (layout.empty() || layout.find_first_not_of('a') != StringRef::npos)
      return {};
    auto *full = store->getOperand(1).getDefiningOp();
    return full && full->getName().getStringRef() == "kir.full"
               ? full->getOperand(0)
               : Value{};
  }

  // A final tensor read observes the last writer. Earlier scalar reads are
  // captured on the spot. Overlapping tensor snapshots retain the SSA path.
  static bool canBufferize(Value buf) {
    Block *scope = buf.getDefiningOp()->getBlock();
    SmallVector<Operation *> writes, reads;
    for (Operation *user : buf.getUsers()) {
      auto name = user->getName().getStringRef();
      if (name == "kir.dim")
        continue;
      if (name == "kir.buffer_store") {
        auto layout = user->getAttrOfType<StringAttr>("layout").getValue();
        if (layout.empty() || layout.find_first_not_of('i') != StringRef::npos) {
          // A complete input copy has a distinct source from the private
          // allocation. A partial or self-referential copy needs a snapshot.
          auto input = user->getOperand(1).getDefiningOp<view_load>();
          if (!splatUpdate(user) &&
              (!input || layout.empty() || layout.find_first_not_of('a') != StringRef::npos ||
               input.getLayout() != layout || input->getNumOperands() != 1 ||
               getElementTypeOrSelf(input.getValue()) != getElementTypeOrSelf(buf)))
            return false;
        }
        writes.push_back(scope->findAncestorOpInBlock(*user));
      } else if (name == "kir.buffer_load") {
        if (rank(user->getResult(0))) {
          if (user->getBlock() != scope)
            return false;
          reads.push_back(user);
        }
      } else
        return false;
    }
    return !writes.empty() && llvm::all_of(writes, [&](Operation *store) {
      return store && llvm::all_of(reads, [&](Operation *read) {
        return store->isBeforeInBlock(read);
      });
    });
  }
  static bool nativePrivateElement(Type t) {
    return t.isF16() || t.isBF16() || t.isF32() || t.isF64() ||
           t.isInteger(8) || t.isInteger(16) || t.isInteger(32) || t.isInteger(64);
  }

  // A dense elementwise epilogue consumes every bucket. Visit the inputs
  // once and keep each bucket's accumulator in its original dtype and order.
  bool materializeKeys(Operation &op, Block &owner) {
    Value result = op.getResult(0), keys = op.getOperand(0);
    Type elem = getElementTypeOrSelf(result);
    if (dialect != "cpu" || rank(keys) != 1 || !nativePrivateElement(elem) ||
        result.use_empty() || !llvm::all_of(result.getUsers(), [](Operation *u) {
          return u->getName().getStringRef() == "kir.map";
        }))
      return false;
    Value size = get(op.getOperand(2), {});
    auto bins = getConstantIntValue(size);
    if (!bins || *bins <= 0 || *bins > 4096)
      return false;
    Value storage = allocatePrivate(owner, *bins, elem, get(op.getOperand(4), {}));
    auto *outer = b.getInsertionBlock();
    b.create<scf::ForOp>(loc, index(0), extent(keys, 0), index(1), ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value key = get(keys, {i});
          if (!key.getType().isIndex())
            key = b.create<arith::IndexCastOp>(l, b.getIndexType(), key);
          Value valid = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key, size);
          Value mask = op.getOperand(3);
          valid = b.createOrFold<arith::AndIOp>(l, valid, get(mask, broadcast(mask, {i})));
          auto branch = b.create<scf::IfOp>(l, valid, false);
          {
            OpBuilder::InsertionGuard nested(b);
            parent[branch.thenBlock()] = b.getInsertionBlock();
            b.setInsertionPoint(branch.thenYield());
            Block &combine = op.getRegion(0).front();
            Value source = op.getOperand(1);
            env[combine.getArgument(0)] = {privateRead(storage, key), {}};
            env[combine.getArgument(1)] = {get(source, broadcast(source, {i})), {}};
            privateWrite(storage, key, get(combine.getTerminator()->getOperand(0), {}));
            for (Value arg : combine.getArguments())
              env.erase(arg);
          }
          b.create<scf::YieldOp>(l);
        });
    tensors[result] = Local{{*bins}, {}, storage};
    return true;
  }
  llvm::MapVector<Value, Local> locals;
  DenseMap<Value, Local> snapshots;
  DenseMap<Value, Local> tensors;
  // Preserve a computed vector at its defining iteration when a nested
  // parallel loop consumes it repeatedly. Shape-only operations continue
  // to project coordinates without allocating another copy.
  bool packLoopInput(Operation &op, Block &owner, ArrayRef<Operation *> distributed) {
    if (dialect != "cpu" || op.getNumResults() != 1 ||
        (op.getName().getStringRef() != "kir.map" &&
         op.getName().getStringRef() != "kir.reduce"))
      return false;
    Value result = op.getResult(0);
    auto ty = dyn_cast<RankedTensorType>(result.getType());
    if (!ty || ty.getRank() != 1 || !ty.hasStaticShape() ||
        ty.getDimSize(0) < 2 || ty.getDimSize(0) > residentMembers ||
        !nativePrivateElement(ty.getElementType()))
      return false;
    bool repeated = llvm::any_of(result.getUsers(), [&](Operation *user) {
      auto *nested = op.getBlock()->findAncestorOpInBlock(*user);
      return nested && nested->getName().getStringRef() == "kir.forall" &&
             !llvm::is_contained(distributed, nested);
    });
    if (!repeated)
      return false;
    Value storage;
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&owner);
      storage = b.create<memref::AllocaOp>(loc, MemRefType::get(ty.getShape(), ty.getElementType()));
    }
    auto *outer = b.getInsertionBlock();
    b.create<scf::ForOp>(loc, index(0), index(ty.getDimSize(0)), index(1), ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          privateWrite(storage, i, get(result, {i}));
          b.create<scf::YieldOp>(l);
        });
    tensors[result] = Local{{ty.getDimSize(0)}, {}, storage};
    return true;
  }
  Coords elementCoords(const Local &t, int64_t flat) {
    Coords at;
    for (auto size : llvm::reverse(t.shape)) {
      at.push_back(index(flat % size));
      flat /= size;
    }
    std::reverse(at.begin(), at.end());
    return at;
  }
  bool streamPrefixRow(Block &block) {
    auto plan = PrefixRow::match(block, fn, facts);
    if (!plan)
      return false;
    auto prefix = plan->prefix;
    auto &region = prefix->getRegion(0).front();
    auto fields = plan->source->getAttrOfType<ArrayAttr>("names");
    bool reverse = prefix->getAttrOfType<BoolAttr>("reverse").getValue();
    bool inclusive = prefix->getAttrOfType<BoolAttr>("inclusive").getValue();
    SmallVector<Attribute> keys;
    Coords seed, rows;
    for (unsigned i = 0; i < plan->source->getNumOperands(); ++i) {
      Attribute key = fields ? fields[i] : Attribute(b.getI64IntegerAttr(i));
      keys.push_back(key);
      seed.push_back(get(field(plan->seed, key), {}));
    }
    for (view_store store : plan->stores)
      rows.push_back(get(store.getCoordinates().front(), {}));
    auto *outer = b.getInsertionBlock();
    b.create<scf::ForOp>(
        loc, index(0), index(plan->width), index(1), seed,
        [&](OpBuilder &at, Location l, Value iv, ValueRange state) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value pos = reverse ? Value(b.create<arith::SubIOp>(l, index(plan->width - 1), iv)) : iv;
          for (auto [i, key] : llvm::enumerate(keys)) {
            projected[{region.getArgument(0), key}] = state[i];
            projected[{region.getArgument(1), key}] = get(field(plan->source, key), {pos});
          }
          Coords next;
          for (auto key : keys)
            next.push_back(get(field(plan->result, key), {}));
          for (auto [i, key] : llvm::enumerate(keys))
            projected[{prefix->getResult(0), key}] = inclusive ? next[i] : state[i];
          for (auto [i, store] : llvm::enumerate(plan->stores)) {
            Value value = get(store.getValue(), {pos});
            if (value.getType().isIndex())
              value = b.create<arith::IndexCastOp>(l, b.getI64Type(), value);
            b.create<memref::StoreOp>(l, value, store.getBase(), ValueRange{rows[i], pos});
          }
          for (auto key : keys) {
            for (auto arg : region.getArguments())
              projected.erase({arg, key});
            projected.erase({prefix->getResult(0), key});
          }
          b.create<scf::YieldOp>(l, next);
        });
    return true;
  }

  // Interchange pointwise slice publications and their member loop when
  // separate lanes cannot observe one another's writes. Materialize all
  // values of a lane before publishing any of them, retaining lexical
  // snapshots without building a register array and a dynamic select chain.
  bool publishPointwiseSlices(Block &block) {
    bool canProjectMembers = dialect == "cpu" ||
                             (dialect == "block" && residentMembers);
    if (!canProjectMembers || !facts ||
        block.getParentOp()->getName().getStringRef() != "kir.forall")
      return false;
    SmallVector<Operation *> stores, reads;
    for (auto &op : block.without_terminator()) {
      auto name = op.getName().getStringRef();
      if (name == "kir.view_store") {
        stores.push_back(&op);
      } else if (name == "kir.view_load") {
        if (!stores.empty()) return false;
        reads.push_back(&op);
      } else if (name != "kir.map" && name != "kir.constant" &&
                 name != "kir.dim" && name != "kir.slice_domain" && name != "kir.domain") {
        return false;
      }
    }
    if (stores.size() < 2 || reads.empty()) return false;
    Value dst = stores.front()->getOperand(0);
    auto binding = dyn_cast<BlockArgument>(dst);
    if (!binding || binding.getOwner() != &fn.front() ||
        binding.getArgNumber() >= facts->arguments.size()) return false;
    auto *desc = facts->arguments[binding.getArgNumber()].getAsObject();
    auto *strides = desc ? desc->getArray("strides") : nullptr;
    if (!strides || strides->empty() || !strides->back().getAsInteger().value_or(0))
      return false;
    DenseSet<int64_t> groups;
    for (auto arg : fn.getArguments()) {
      if (!isa<MemRefType>(arg.getType())) continue;
      if (arg.getArgNumber() >= facts->arguments.size()) return false;
      auto *info = facts->arguments[arg.getArgNumber()].getAsObject();
      auto group = info ? info->getInteger("alias_group") : std::nullopt;
      if (!group || *group < 0 || !groups.insert(*group).second) return false;
    }
    DenseSet<Value> visited;
    auto pointwise = [&](auto &self, Value v) -> bool {
      if (!isa<ShapedType>(v.getType())) return true;
      if (rank(v) != 1) return false;
      if (!visited.insert(v).second) return true;
      auto *op = v.getDefiningOp();
      if (!op) return false;
      if (op->getName().getStringRef() == "kir.map")
        return llvm::all_of(op->getOperands(), [&](Value x) { return self(self, x); });
      if (op->getName().getStringRef() != "kir.view_load") return false;
      if (op->getBlock() != &block) {
        auto source = dyn_cast<BlockArgument>(op->getOperand(0));
        if (!source || source.getOwner() != &fn.front() || source == dst ||
            !llvm::all_of(source.getUsers(), [](Operation *user) {
              return isa<memref::LoadOp>(user) ||
                     user->getName().getStringRef() == "kir.view_load" ||
                     user->getName().getStringRef() == "kir.dim";
            })) return false;
        reads.push_back(op);
      }
      return true;
    };
    for (auto *store : stores)
      if (store->getOperand(0) != dst || rank(store->getOperand(1)) != 1 ||
          !pointwise(pointwise, store->getOperand(1))) return false;

    Coords prefix;
    SmallVector<int64_t> starts;
    SmallVector<int64_t> writeStarts;
    int64_t width = 0;
    SmallVector<Operation *> accesses(stores);
    llvm::append_range(accesses, reads);
    for (auto *op : accesses) {
      auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
      if (!layout.ends_with("d") || layout.drop_back().find_first_not_of("i") != StringRef::npos)
        return false;
      auto domain = op->getOperands().back();
      auto *def = domain.getDefiningOp();
      if (!def || (def->getName().getStringRef() != "kir.slice_domain" &&
                   def->getName().getStringRef() != "kir.domain")) return false;
      auto source = dyn_cast<BlockArgument>(op->getOperand(0));
      if (!source || source.getOwner() != &fn.front()) return false;
      auto r = range(domain);
      auto lo = getConstantIntValue(r.start), hi = getConstantIntValue(r.stop);
      if (!lo || !hi || *lo < 0 || *hi <= *lo || getConstantIntValue(r.step) != 1 ||
          (width && *hi - *lo != width)) return false;
      width = *hi - *lo;
      if (op->getOperand(0) != dst) continue;
      bool store = op->getName().getStringRef() == "kir.view_store";
      Coords row;
      for (Value v : op->getOperands().drop_front(store ? 2 : 1).drop_back())
        row.push_back(get(v, {}));
      if (!starts.empty() && !llvm::equal(row, prefix, equivalent)) return false;
      for (int64_t other : starts)
        if (*lo != other && std::abs(*lo - other) < width) return false;
      prefix = std::move(row);
      starts.push_back(*lo);
      if (store) writeStarts.push_back(*lo);
    }
    auto *outer = b.getInsertionBlock();
    b.create<scf::ForOp>(loc, index(0), index(width), index(1), ValueRange{},
        [&](OpBuilder &at, Location loc, Value lane, ValueRange) {
      OpBuilder::InsertionGuard guard(b);
      enter(at, outer);
      Coords values;
      for (auto *store : stores)
        values.push_back(get(store->getOperand(1), {lane}));
      for (auto [value, start] : llvm::zip(values, writeStarts)) {
        Coords coordinates(prefix);
        coordinates.push_back(b.createOrFold<arith::AddIOp>(loc, index(start), lane));
        if (value.getType().isIndex() && !cast<MemRefType>(dst.getType()).getElementType().isIndex())
          value = b.create<arith::IndexCastOp>(loc, b.getI64Type(), value);
        b.create<memref::StoreOp>(loc, value, dst, coordinates);
      }
      b.create<scf::YieldOp>(loc);
    });
    return true;
  }

  Value privateSeed(Type elem, int64_t size, Attribute fill = {}) {
    auto type = RankedTensorType::get({size}, elem);
    return b.create<arith::ConstantOp>(
        loc, type, DenseElementsAttr::get(type, fill ? fill : b.getZeroAttr(elem)));
  }
  bool indexedStorage(Type elem, int64_t count) const {
    // Preserve a logical tensor when the target supports resident member
    // values. The execution level chooses how many owners can coexist.
    return dialect == "block" && residentMembers && count >= 64 &&
           (elem.isF32() || elem.isInteger(32));
  }
  FailureOr<Local> capture(Value v, bool allowIndexed = false,
                           llvm::function_ref<Block *(int64_t, bool)> placement = nullptr) {
    Local result;
    Coords sizes;
    int64_t count = 1;
    for (int axis = 0; axis < rank(v); ++axis) {
      Value size = extent(v, axis);
      sizes.push_back(size);
      APInt fixed;
      int64_t bound = -1;
      if (matchPattern(size, m_ConstantInt(&fixed))) {
        bound = fixed.getSExtValue();
      } else if (v.getDefiningOp<reduce>()) {
        bound = projectedVectorBound(v, facts).value_or(-1);
      } else if (auto *read = v.getDefiningOp();
                 read && isa<view_load, buffer_load>(read)) {
        int source = 0, logical = 0;
        for (char c : read->getAttrOfType<StringAttr>("layout").getValue()) {
          if (c != 'i' && logical++ == axis) {
            if (c == 'a' || c == 'd') {
              auto local = locals.find(read->getOperand(0));
              if (local != locals.end() && size_t(source) < local->second.shape.size())
                bound = local->second.shape[source];
              else
                bound = boundExtent(read->getOperand(0), source, facts).value_or(-1);
            }
            break;
          }
          source += c != 'n';
        }
      }
      if (bound < 0 || __builtin_mul_overflow(count, bound, &count) ||
          count > 4096)
        return failure();
      result.shape.push_back(bound);
    }
    bool dynamic = llvm::any_of(sizes, [](Value n) { return !getConstantIntValue(n); });
    Block *backing = placement ? placement(count, dynamic) : nullptr;
    if (backing && dynamic) {
      // A moving submatrix has a fixed physical row pitch but a shrinking
      // live rectangle. Never read the padded coordinates of its source.
      OpBuilder::InsertionGuard guard(b);
      auto type = getElementTypeOrSelf(v);
      auto zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(type));
      result.storage = allocatePrivate(*backing, count, type, zero);
      Coords at;
      for (auto [axis, n] : llvm::enumerate(sizes)) {
        auto *outer = b.getInsertionBlock();
        auto cap = index(result.shape[axis]);
        Value hi = b.createOrFold<arith::MinSIOp>(loc, n, cap);
        auto part = b.create<scf::ForOp>(loc, index(0), hi, index(1));
        parent[part.getBody()] = outer;
        b.setInsertionPointToStart(part.getBody());
        at.push_back(part.getInductionVar());
      }
      privateWrite(result.storage, linear(result, at), get(v, at));
      return result;
    }
    if (backing || (allowIndexed && indexedStorage(getElementTypeOrSelf(v), count) &&
        (sizes.size() == 1 ||
         llvm::all_of(sizes, [](Value n) { return getConstantIntValue(n).has_value(); })))) {
      SmallVector<Value, 1> seed;
      if (backing)
        result.storage = allocatePrivate(*backing, count, getElementTypeOrSelf(v), {});
      else
        seed.push_back(privateSeed(getElementTypeOrSelf(v), count));
      // The logical size of a rank-one slice may shrink each iteration.
      // Keep its physical bound as the tensor extent. Initialize padding
      // once and issue reads only for the live prefix, including size zero.
      Value limit = index(count);
      if (sizes.size() == 1 && !getConstantIntValue(sizes.front())) {
        auto shorter = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                sizes.front(), limit);
        limit = b.create<arith::SelectOp>(loc, shorter, sizes.front(), limit);
      }
      auto *outer = b.getInsertionBlock();
      auto copy = b.create<scf::ForOp>(
          loc, index(0), limit, index(1), seed,
          [&](OpBuilder &at, Location where, Value pos, ValueRange previous) {
            OpBuilder::InsertionGuard guard(b);
            enter(at, outer);
            Coords coordinates;
            Value linear = pos;
            for (auto [axis, size] : llvm::enumerate(llvm::reverse(result.shape))) {
              if (axis + 1 == result.shape.size())
                coordinates.push_back(linear);
              else {
                coordinates.push_back(b.createOrFold<arith::RemUIOp>(loc, linear, index(size)));
                linear = b.createOrFold<arith::DivUIOp>(loc, linear, index(size));
              }
            }
            std::reverse(coordinates.begin(), coordinates.end());
            if (result.shape.size() == 1)
              inductionLimits[pos] = count;
            Value value = get(v, coordinates);
            inductionLimits.erase(pos);
            if (backing) {
              privateWrite(result.storage, pos, value);
              b.create<scf::YieldOp>(where);
              return;
            }
            Value next = b.create<tensor::InsertOp>(loc, value, previous.front(), pos);
            b.create<scf::YieldOp>(where, next);
          });
      if (!backing)
        result.slots.push_back(copy.getResult(0));
      return result;
    }
    for (int64_t i = 0; i < count; ++i) {
      Coords at = elementCoords(result, i);
      Value valid;
      for (auto [j, size] : llvm::enumerate(sizes)) {
        APInt known;
        if (matchPattern(size, m_ConstantInt(&known)))
          continue;
        Value in = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                           at[j], size);
        valid = valid ? Value(b.create<arith::AndIOp>(loc, valid, in)) : in;
      }
      if (!valid) {
        result.slots.push_back(get(v, at));
        continue;
      }
      auto *outer = b.getInsertionBlock();
      auto branch = b.create<scf::IfOp>(
          loc, valid,
          [&](OpBuilder &inner, Location l) {
            OpBuilder::InsertionGuard guard(b);
            enter(inner, outer);
            b.create<scf::YieldOp>(l, get(v, at));
          },
          [&](OpBuilder &inner, Location l) {
            auto zero = inner.create<arith::ConstantOp>(
                l, inner.getZeroAttr(getElementTypeOrSelf(v)));
            inner.create<scf::YieldOp>(l, zero.getResult());
          });
      result.slots.push_back(branch.getResult(0));
    }
    return result;
  }
  Coords slots() {
    Coords out;
    for (auto &it : locals)
      llvm::append_range(out, it.second.slots);
    return out;
  }
  void restoreSlots(ValueRange state) {
    for (auto &it : locals) {
      unsigned n = it.second.slots.size();
      it.second.slots.assign(state.begin(), state.begin() + n);
      state = state.drop_front(n);
    }
  }
  Value linear(Local &buf, ArrayRef<Value> coords) {
    Value off = index(0);
    for (auto [n, x] : llvm::zip(buf.shape, coords))
      off = b.createOrFold<arith::AddIOp>(
          loc, b.createOrFold<arith::MulIOp>(loc, off, index(n)), x);
    return off;
  }
  struct Range {
    Value start, stop, step;
  };
  bool withinLocalExtent(Value v, int64_t size) const {
    if (auto it = inductionLimits.find(v); it != inductionLimits.end())
      return it->second <= size;
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      auto it = inductionLimits.find(add.getLhs());
      auto offset = getConstantIntValue(add.getRhs());
      if (offset && *offset >= 0 && *offset < size && it != inductionLimits.end())
        return it->second <= size - *offset;
    }
    auto n = getConstantIntValue(v);
    return n && *n >= 0 && *n < size;
  }
  bool withinLocalShape(const Local &buf, ArrayRef<Value> coordinates) const {
    if (coordinates.size() != buf.shape.size())
      return false;
    for (auto [coord, dim] : llvm::zip(coordinates, buf.shape))
      if (!withinLocalExtent(coord, dim))
        return false;
    return true;
  }
  // A fixed coordinate of an owner-local tensor rules out every value
  // outside that slice. Avoid constructing a full dynamic mux per element.
  // Preserve the general linear lookup for unproven dynamic bounds.
  Value readSlot(Local &buf, ArrayRef<Value> coords) {
    Value off = linear(buf, coords);
    if (buf.indexed()) {
      Value data = buf.slots.front();
      auto size = cast<RankedTensorType>(data.getType()).getDimSize(0);
      auto valid = b.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ult, off, index(size));
      return b.create<tensor::ExtractOp>(loc, data, choose(valid, off, index(0)));
    }
    if (auto flat = getConstantIntValue(off))
      return buf.slots[*flat >= 0 && size_t(*flat) < buf.slots.size() ? *flat : 0];
    SmallVector<int64_t> known;
    bool bounded = coords.size() == buf.shape.size();
    bool anyFixed = false;
    for (auto [at, size] : llvm::zip(coords, buf.shape)) {
      if (!withinLocalExtent(at, size)) {
        bounded = false;
        break;
      }
      known.push_back(getConstantIntValue(at).value_or(-1));
      anyFixed |= known.back() >= 0;
    }
    auto possible = [&](int64_t i) {
      if (bounded && anyFixed) {
        for (size_t d = buf.shape.size(); d > 0; --d) {
          int64_t n = buf.shape[d - 1], k = known[d - 1];
          if (k >= 0 && i % n != k)
            return false;
          i /= n;
        }
      }
      return true;
    };
    Value val = buf.slots.front();
    for (unsigned i = 1; i < buf.slots.size(); ++i)
      if (possible(i))
        val = choose(b.createOrFold<arith::CmpIOp>(
                         loc, arith::CmpIPredicate::eq, off, index(i)),
                     buf.slots[i], val);
    return val;
  }
  // Upper bound for a nonnegative index built from rectangular owner axes.
  // Checked arithmetic keeps this proof valid even for full-width indices.
  static std::optional<int64_t> ownerMaximum(Value v, const CallFacts *facts,
                                             unsigned depth = 0) {
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)) && !c.isNegative())
      return c.getSExtValue();
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto *space = arg.getOwner()->getParentOp();
      if (auto loop = dyn_cast_or_null<scf::ForOp>(space);
          loop && v == loop.getInductionVar() && depth < 8) {
        auto lo = ownerMaximum(loop.getLowerBound(), facts, depth + 1);
        auto hi = ownerMaximum(loop.getUpperBound(), facts, depth + 1);
        if (lo && hi && *hi > 0 && getConstantIntValue(loop.getStep()) == 1)
          return *hi - 1;
      }
      if (space && space->getName().stripDialect() == "owner_space") {
        unsigned i = arg.getArgNumber();
        auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
        if (axes && i < axes.size() && i < space->getNumOperands()) {
          auto n = boundExtent(space->getOperand(i), axes[i], facts);
          if (n && *n > 0)
            return *n - 1;
        }
      }
    }
    auto *op = v.getDefiningOp();
    if (depth >= 8 || !op || !isa<arith::AddIOp, arith::MulIOp>(op))
      return {};
    auto a = ownerMaximum(op->getOperand(0), facts, depth + 1);
    auto d = ownerMaximum(op->getOperand(1), facts, depth + 1);
    int64_t result;
    if (!a || !d || (isa<arith::AddIOp>(op) ? llvm::AddOverflow(*a, *d, result)
                                            : llvm::MulOverflow(*a, *d, result)))
      return {};
    return result;
  }
  // A clipped unit-stride tile has length min(width, extent - start).
  static std::optional<int64_t> minimumTileLength(Value size, const CallFacts *facts) {
    auto min = size.getDefiningOp<arith::MinSIOp>();
    if (!min)
      return {};
    for (unsigned i : {0u, 1u}) {
      auto rest = min->getOperand(i).getDefiningOp<arith::SubIOp>();
      APInt width, extent;
      if (!rest || !matchPattern(rest.getLhs(), m_ConstantInt(&extent)) ||
          extent.isNegative() ||
          !matchPattern(min->getOperand(1 - i), m_ConstantInt(&width)) ||
          width.isNegative())
        continue;
      auto start = ownerMaximum(rest.getRhs(), facts);
      if (start && *start <= extent.getSExtValue())
        return std::min(width.getSExtValue(), extent.getSExtValue() - *start);
    }
    return {};
  }
  static bool sameOwnerIndex(Value a, Value d, unsigned depth = 0) {
    if (equivalent(a, d))
      return true;
    auto *x = a.getDefiningOp(), *y = d.getDefiningOp();
    if (depth == 8 || !x || !y || x->getName() != y->getName() ||
        !isa<arith::AddIOp, arith::MulIOp>(x))
      return false;
    return sameOwnerIndex(x->getOperand(0), y->getOperand(0), depth + 1) &&
           sameOwnerIndex(x->getOperand(1), y->getOperand(1), depth + 1);
  }
  Range range(Value domain) {
    auto *op = domain.getDefiningOp();
    if (!op) {
      error(domain, "expected a domain definition");
      return {index(0), index(0), index(1)};
    }
    auto arg = [&](unsigned i) { return get(op->getOperand(i), {}); };
    if (op->getName().getStringRef() == "kir.domain") {
      // Align explicitly clipped coordinates with the corresponding
      // clipped slices. A whole-interval proof removes a redundant
      // singleton-broadcast test before the two axes are combined.
      if (auto clip = op->getOperand(1).getDefiningOp<Map>();
          clip && clip.getOpcode() == "minimum") {
        for (unsigned i : {0u, 1u}) {
          Value candidate = get(clip.getInputs()[i], {});
          Value bound = get(clip.getInputs()[1 - i], {});
          auto top = ownerMaximum(candidate, facts);
          auto limit = getConstantIntValue(bound);
          if (top && limit && *top <= *limit)
            return {arg(0), candidate, arg(2)};
        }
      }
      return {arg(0), arg(1), arg(2)};
    }
    if (op->getName().getStringRef() != "kir.slice_domain") {
      error(domain, "unsupported index domain");
      return {index(0), index(0), index(1)};
    }
    Value size = arg(0), lo = index(0), hi = size, step = index(1);
    unsigned p = 1;
    auto clip = [&](Value x) {
      if (auto upper = ownerMaximum(x, facts)) {
        APInt n;
        if (matchPattern(size, m_ConstantInt(&n)) && *upper <= n.getSExtValue())
          return x;
        return Value(b.createOrFold<arith::MinSIOp>(loc, size, x));
      }
      auto neg = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                               x, index(0));
      Value v = choose(neg, b.createOrFold<arith::AddIOp>(loc, size, x), x);
      return b.createOrFold<arith::MinSIOp>(
          loc, size, b.createOrFold<arith::MaxSIOp>(loc, index(0), v));
    };
    for (char ch : op->getAttrOfType<StringAttr>("bounds").getValue()) {
      Value coord = op->getOperand(p++);
      // The slice already clips to its extent. Removing an identical
      // explicit upper clip exposes the partition's raw width without
      // changing negative subscript normalization or a short final tile.
      if (auto bound = coord.getDefiningOp<Map>();
          ch == 'u' && bound && bound.getOpcode() == "minimum" &&
          sameOwnerIndex(get(bound.getInputs()[1], {}), size))
        coord = bound.getInputs()[0];
      Value v = get(coord, {});
      if (ch == 'l')
        lo = clip(v);
      else if (ch == 'u')
        hi = clip(v);
      else
        step = v;
    }
    return {lo, hi, step};
  }
  Value length(Value domain) {
    auto [lo, hi, step] = range(domain);
    APInt s;
    if (!matchPattern(step, m_ConstantInt(&s)) || s.isZero() || s.isMinSignedValue()) {
      error(domain, "expected a nonzero, representable constant range step");
      return index(0);
    }
    // Domain traversal is always a forward loop over ordinal positions.
    // coordinate() applies the signed step to each ordinal. Slice domains
    // retain their own clipping convention and require a positive step.
    if (s.isNegative()) {
      if (domain.getDefiningOp()->getName().getStringRef() != "kir.domain") {
        error(domain, "a slice requires a positive range step");
        return index(0);
      }
      auto distance = b.createOrFold<arith::SubIOp>(loc, lo, hi);
      return b.createOrFold<arith::CeilDivSIOp>(
          loc, b.createOrFold<arith::MaxSIOp>(loc, distance, index(0)),
          index(-s.getSExtValue()));
    }
    Value limit, candidate = hi;
    if (auto clipped = hi.getDefiningOp<arith::MinSIOp>()) {
      for (unsigned i : {0u, 1u})
        if (clipped->getOperand(i).getDefiningOp<arith::AddIOp>()) {
          candidate = clipped->getOperand(i);
          limit = clipped->getOperand(1 - i);
          break;
        }
    }
    if (auto end = candidate.getDefiningOp<arith::AddIOp>(); end && matchPattern(step, m_One())) {
      for (unsigned i : {0u, 1u})
        if (sameOwnerIndex(end->getOperand(i), lo) && ownerMaximum(end->getOperand(1 - i), facts) &&
            ownerMaximum(candidate, facts)) {
          Value width = end->getOperand(1 - i);
          if (!limit)
            return width;
          auto maxStart = ownerMaximum(lo, facts);
          APInt n;
          if (maxStart && matchPattern(limit, m_ConstantInt(&n)) && *maxStart <= n.getSExtValue()) {
            auto rest = b.createOrFold<arith::SubIOp>(loc, limit, lo);
            return b.createOrFold<arith::MinSIOp>(loc, width, rest);
          }
        }
    }
    if (s.isOne() && matchPattern(lo, m_Zero()) && ownerMaximum(hi, facts))
      return hi;
    auto delta = b.createOrFold<arith::SubIOp>(loc, hi, lo);
    return b.createOrFold<arith::CeilDivSIOp>(
        loc, b.createOrFold<arith::MaxSIOp>(loc, delta, index(0)), step);
  }
  Value coordinate(Value domain, Value pos, bool boundedPosition = false) {
    auto [lo, hi, step] = range(domain);
    Value delta = matchPattern(step, m_One())
                      ? pos
                      : b.createOrFold<arith::MulIOp>(loc, pos, step);
    Value coord = matchPattern(lo, m_Zero())
               ? delta
               : b.createOrFold<arith::AddIOp>(loc, delta, lo);
    APInt stride;
    if (boundedPosition && matchPattern(step, m_ConstantInt(&stride)) &&
        stride.isStrictlyPositive() && ownerMaximum(lo, facts) &&
        ownerMaximum(hi, facts))
      nonnegative.insert(coord);
    return coord;
  }
  Value sliceExtent(Operation *op, int axis) {
    int out = 0, src = 0, operand = 1;
    Value base = op->getOperand(0);
    for (char ch : op->getAttrOfType<StringAttr>("layout").getValue()) {
      if (ch != 'i' && out++ == axis) {
        if (ch == 'n')
          return index(1);
        if (ch == 'd')
          return length(op->getOperand(operand));
        return isa<MemRefType>(base.getType()) ? viewDim(base, src)
                                               : extent(base, src);
      }
      src += ch != 'n';
      operand += ch == 'i' || ch == 'd';
    }
    error(base, "invalid slice axis");
    return index(0);
  }
  Coords address(Operation *op, ArrayRef<Value> c, unsigned first) {
    Coords addr;
    unsigned d = 0;
    for (char ch : op->getAttrOfType<StringAttr>("layout").getValue()) {
      if (ch == 'i')
        addr.push_back(get(op->getOperand(first++), {}));
      else if (ch == 'a')
        addr.push_back(c[d++]);
      else if (ch == 'd')
        addr.push_back(coordinate(op->getOperand(first++), c[d++]));
      else
        ++d;
    }
    return addr;
  }
  Coords keys(Value v) {
    if (auto *p = v.getDefiningOp();
        p && p->getName().getStringRef() == "kir.pack")
      return llvm::to_vector(p->getOperands());
    return {v};
  }
  Value keyExtent(Value key, int axis, int resultRank) {
    Value dim = index(1);
    for (Value part : keys(key)) {
      int d = axis + rank(part) - resultRank;
      if (d >= 0)
        dim = choose(unit(dim), extent(part, d), dim);
    }
    return dim;
  }
  Value keyIndex(Value key, ArrayRef<Value> c) {
    Value v = get(key, broadcast(key, c));
    if (v.getType().isIndex())
      return v;
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  }
  Value extent(Value v, int axis) {
    // A captured view has an allocation bound as well as a logical
    // extent. Only the original domain defines the reduction trip count.
    if (auto it = tensors.find(v);
        it != tensors.end() && !v.getDefiningOp<scf::ForOp>() &&
        !isa_and_nonnull<view_load, buffer_load, reduce>(v.getDefiningOp()))
      return index(it->second.shape[axis]);
    auto type = cast<RankedTensorType>(v.getType());
    if (!type.isDynamicDim(axis))
      return index(type.getDimSize(axis));
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
          loop && arg.getArgNumber())
        return extent(loop.getInitArgs()[arg.getArgNumber() - 1], axis);
      error(v, "unknown panel state extent");
      return index(0);
    }
    Operation *op = v.getDefiningOp();
    StringRef n = op->getName().getStringRef();
    if (n == "kir.project") {
      auto *producer = op->getOperand(0).getDefiningOp();
      if (producer && isa<reduce, scan>(producer)) {
        auto *pack = producer->getOperand(0).getDefiningOp();
        if (pack && pack->getName().getStringRef() == "kir.pack") {
          auto d = producer->getAttrOfType<IntegerAttr>("axis").getInt();
          return extent(field(pack, op->getAttr("key")), axis + (isa<reduce>(producer) && axis >= d));
        }
      }
    }
    Value a = op->getNumOperands() ? op->getOperand(0) : Value();
    if (n == "kir.view_load" || n == "kir.buffer_load" || n == "kir.slice")
      return sliceExtent(op, axis);
    if (n == "kir.indices")
      return length(a);
    if (n == "kir.gather" || n == "kir.tensor_gather")
      return keyExtent(op->getOperand(1), axis, rank(v));
    if (n == "kir.random_bits" || n == "kir.philox_uniform")
      return extent(op->getOperand(1), axis);
    if (n == "kir.sparse_contract" || n == "kir.tensor_scaled_contract")
      return axis == 0 ? extent(a, 0)
                       : extent(op->getOperand(2),
                                n == "kir.sparse_contract" ? 1 : 2);
    if (n == "kir.reduce_by_key")
      return get(op->getOperand(2), {});
    if (n == "kir.join") {
      if (axis != op->getAttrOfType<IntegerAttr>("axis").getInt())
        return extent(a, axis);
      Value total = index(0);
      for (Value part : op->getOperands())
        total = b.createOrFold<arith::AddIOp>(loc, total, extent(part, axis));
      return total;
    }
    if (n == "kir.reshape")
      return get(op->getOperand(axis + 1), {});
    if (n == "kir.full" || n == "kir.broadcast")
      return get(op->getOperand(axis + 1), {});
    if (n == "kir.transpose")
      return extent(a, axes(op, "axes")[axis]);
    if (n == "kir.slice") {
      auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
      return layout[axis] == 'n'
                 ? index(1)
                 : extent(a, llvm::count(layout.take_front(axis), 'a'));
    }
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op))
      return folded(slice.getMixedSizes()[axis]);
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(op))
      return extent(insert.getDest(), axis);
    if (auto empty = dyn_cast<tensor::EmptyOp>(op))
      return folded(empty.getMixedSizes()[axis]);
    if (auto loop = dyn_cast<scf::ForOp>(op))
      return extent(loop.getInitArgs()[cast<OpResult>(v).getResultNumber()],
                    axis);
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      auto yield =
          branch.thenYield().getOperand(cast<OpResult>(v).getResultNumber());
      return extent(yield, axis);
    }
    if (n == "kir.reduce")
      return extent(
          a, axis + (axis >= op->getAttrOfType<IntegerAttr>("axis").getInt()));
    if (n == "kir.axis_indices" || n == "kir.scan")
      return extent(a, axis);
    if (n == "kir.tensor_contract") {
      auto [l, r] = projectProduct(op);
      auto i = llvm::find(l, axis);
      if (i != l.end())
        return extent(a, i - l.begin());
      return extent(op->getOperand(1), llvm::find(r, axis) - r.begin());
    }
    if (n == "kir.map") {
      Value dim = index(1);
      for (Value arg : op->getOperands()) {
        int d = axis + rank(arg) - rank(v);
        if (d >= 0)
          dim = choose(unit(dim), extent(arg, d), dim);
      }
      return dim;
    }
    error(v, "unsupported panel extent");
    return index(0);
  }
  Value get(Value v, ArrayRef<Value> coords);
  Value requestProjection(Value v, ArrayRef<Value> coords, PatternRewriter &rw);
  void registerProjectionRules();
  std::optional<FrozenRewritePatternSet> projectionRules;
  std::unique_ptr<PatternApplicator> applyProjections;
  // A prefix and a scalar fold of its pointwise image can share one
  // traversal. Carry both values through the original callbacks, with
  // their original rounding and inclusive/exclusive convention. The
  // output remains write-only, including on targets without coherent reads.
  bool publishPrefix(view_store store, Operation *ownerSpace) {
    Value result = store.getValue(), dest = store.getBase();
    auto layout = store.getLayout();
    // A reshape changes the coordinates of publication, not the order of a
    // flat prefix. Projecting the scan once per result element instead would
    // replay every preceding update. Only cross a full, single-use view.
    auto view = result.getDefiningOp<reshape>();
    Value value = view ? view->getOperand(0) : result;
    // A single pointwise publication conversion (including an identity
    // cast) does not require reprojecting all preceding members. Keep the
    // scan state in its declared type, also for strict and reverse scans.
    auto publication = result.getDefiningOp<Map>();
    if (publication) {
      if (publication.getOpcode() != "cast" || !result.hasOneUse() ||
          publication.getInputs().size() != 1 ||
          !publication.getInputs()[0].hasOneUse() ||
          publication->getBlock() != store->getBlock())
        return false;
      value = publication.getInputs()[0];
    }
    auto op = value.getDefiningOp<scan>();
    auto first = layout.find('a');
    // A contiguous slice can publish a prefix after a header. A stride,
    // clipped extent or aliased publication still needs its own proof.
    bool sliced = layout == "d" && value == result;
    if (sliced) first = 0;
    if (!op || rank(value) != 1 || op->getBlock() != store->getBlock() ||
        first == StringRef::npos || layout.take_front(first).find_first_not_of('i') != StringRef::npos ||
        (!sliced && layout.drop_front(first).find_first_not_of('a') != StringRef::npos) ||
        layout.size() - first != unsigned(rank(result)) ||
        (view && (!value.hasOneUse() || !result.hasOneUse() ||
                  view->getBlock() != store->getBlock())) ||
        !disjointDestination(fn, dest, facts) || published.count(value))
      return false;
    SmallVector<int64_t> shape;
    int64_t width = 1, origin = 0;
    for (size_t axis = first; axis < layout.size(); ++axis) {
      auto n = boundExtent(dest, axis, facts);
      if (sliced) {
        if (!n || store.getCoordinates().size() != 1)
          return false;
        auto [begin, end, step] = range(store.getCoordinates().front());
        auto lo = getConstantIntValue(begin), hi = getConstantIntValue(end);
        if (!lo || !hi || *lo < 0 || *hi <= *lo || *hi > *n || getConstantIntValue(step) != 1)
          return false;
        origin = *lo;
        n = *hi - *lo;
      }
      if (!n || *n <= 0 || *n > std::numeric_limits<int64_t>::max() / width ||
          getConstantIntValue(extent(result, axis - first)) != n)
        return false;
      width *= *n;
      shape.push_back(*n);
    }
    if (getConstantIntValue(extent(value, 0)) != width)
      return false;
    // The destination must be write-once and may not occur in a source,
    // including an index, scalar capture or a later independently emitted row.
    for (auto *user : dest.getUsers()) {
      if (sliced) {
        // A preceding scalar publication can have both its KIR operation
        // and an already projected store in the owner under construction.
        Value index;
        if (auto slot = dyn_cast<view_store>(user); slot && slot.getBase() == dest &&
            slot.getLayout() == "i" && slot.getCoordinates().size() == 1)
          index = slot.getCoordinates().front();
        if (auto slot = dyn_cast<memref::StoreOp>(user); slot && slot.getMemRef() == dest &&
            slot.getIndices().size() == 1)
          index = slot.getIndices().front();
        if (index) {
          auto at = getConstantIntValue(index);
          if (auto *c = index.getDefiningOp(); c && c->getName().getStringRef() == "kir.constant")
            if (auto v = c->getAttrOfType<IntegerAttr>("value"))
              at = v.getInt();
          if (at && *at >= 0 && (*at < origin || *at >= origin + width))
            continue;
        }
      }
      if (user != store.getOperation() && user != ownerSpace &&
          user->getName().getStringRef() != "kir.dim")
        return false;
    }
    // A final scalar observation of an inclusive scan is its carried
    // result. Resolve only shape-derived scalar indices. In particular,
    // never speculate a load out of a conditional user of the prefix.
    bool reverse = op->getAttrOfType<BoolAttr>("reverse").getValue();
    bool inclusive = op->getAttrOfType<BoolAttr>("inclusive").getValue();
    SmallVector<Value> terminal;
    if (inclusive && !value.hasOneUse() && !publication && !view) {
      std::function<bool(Value, unsigned)> invariant = [&](Value x, unsigned depth) {
        auto *def = x.getDefiningOp();
        if (!def || depth > 12) return false;
        if (def->getName().getStringRef() == "kir.constant") return true;
        if (def->getName().getStringRef() == "kir.dim") {
          Value base = def->getOperand(0);
          auto arg = dyn_cast<BlockArgument>(base);
          return base == value || (arg && arg.getOwner() == &fn.front());
        }
        auto map = dyn_cast<Map>(def);
        if (!map || !llvm::is_contained(ArrayRef<StringRef>{"add", "sub", "lt", "select"},
                                         map.getOpcode()))
          return false;
        return llvm::all_of(map.getInputs(), [&](Value t) { return invariant(t, depth + 1); });
      };
      for (auto *user : value.getUsers()) {
        if (user == store.getOperation() || user->getName().getStringRef() == "kir.dim")
          continue;
        auto *root = store->getBlock()->findAncestorOpInBlock(*user);
        if (!root || !store->isBeforeInBlock(root) || user->getName().getStringRef() != "kir.slice" ||
            user->getNumOperands() != 2 || user->getOperand(0) != value ||
            user->getAttrOfType<StringAttr>("layout") != "i" ||
            !invariant(user->getOperand(1), 0) ||
            getConstantIntValue(get(user->getOperand(1), {})) != (reverse ? 0 : width - 1)) {
          terminal.clear();
          break;
        }
        terminal.push_back(user->getResult(0));
      }
    }
    // Only scalar invariants may enter a pointwise chain. A second shaped
    // input, an effect or a different index mapping needs a separate proof.
    Operation *fold = nullptr;
    if (!value.hasOneUse() && terminal.empty()) {
      Value cursor = value;
      for (;;) {
        Operation *consumer = nullptr;
        for (auto *u : cursor.getUsers()) {
          if (u == store.getOperation()) continue;
          if (consumer && consumer != u) return false;
          consumer = u;
        }
        if (!consumer || consumer->getBlock() != store->getBlock() ||
            !store->isBeforeInBlock(consumer))
          return false;
        if (isa<reduce>(consumer)) {
          if (!binaryCombine(consumer->getRegion(0).front()) ||
              !consumer->getResult(0).getType().isIntOrIndexOrFloat())
            return false;
          fold = consumer;
          break;
        }
        if (!isa<Map>(consumer) || consumer->getNumResults() != 1 ||
            llvm::any_of(consumer->getOperands(), [&](Value operand) {
              if (operand == cursor) return false;
              if (rank(operand) != 0) return true;
              auto *def = operand.getDefiningOp();
              return def && def->getBlock() == store->getBlock() &&
                     store->isBeforeInBlock(def) && def->getName().getStringRef() != "kir.constant";
            }))
          return false;
        cursor = consumer->getResult(0);
      }
      auto *init = fold->getOperand(1).getDefiningOp();
      if (init && init->getBlock() == store->getBlock() &&
          store->isBeforeInBlock(init) && init->getName().getStringRef() != "kir.constant")
        return false;
    }
    auto &body = op->getRegion(0).front();
    if (body.getNumArguments() != 2 || body.back().getNumOperands() != 1 ||
        !llvm::all_of(body.without_terminator(),
                      [](Operation &x) { return isMemoryEffectFree(&x); }))
      return false;
    // A left-to-right consumer must not silently become a right fold.
    if (reverse && fold)
      return false;
    Coords prefix;
    if (!sliced)
      for (Value coord : store.getCoordinates())
        prefix.push_back(get(coord, {}));
    Coords seed{get(op->getOperand(1), {})};
    if (fold)
      seed.push_back(get(fold->getOperand(1), {}));
    auto *outer = b.getInsertionBlock();
    auto loop = b.create<scf::ForOp>(
        loc, index(0), index(width), index(1), seed,
        [&](OpBuilder &at, Location l, Value iv, ValueRange carry) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value pos = reverse ? Value(b.create<arith::SubIOp>(l, index(width - 1), iv)) : iv;
          env[body.getArgument(0)] = {carry.front(), {}};
          env[body.getArgument(1)] = {get(op->getOperand(0), {pos}), {}};
          Value next = get(body.back().getOperand(0), {});
          env.erase(body.getArgument(0));
          env.erase(body.getArgument(1));
          Coords address(prefix);
          // Logical row-major order is independent of the view strides.
          // Keep the memref indices so a strided destination remains valid.
          address.resize(layout.size());
          Value rest = pos;
          for (size_t d = shape.size() - 1; d > 0; --d) {
            Value size = index(shape[d]);
            address[first + d] = b.createOrFold<arith::RemUIOp>(l, rest, size);
            rest = b.createOrFold<arith::DivUIOp>(l, rest, size);
          }
          address[first] = origin ? b.createOrFold<arith::AddIOp>(l, rest, index(origin)) : rest;
          Value output = inclusive ? next : carry.front();
          if (publication) {
            env[value] = {output, {pos}};
            output = get(result, {pos});
            env.erase(value);
          }
          b.create<memref::StoreOp>(l, output, dest, address);
          Coords update{next};
          if (fold) {
            auto &combine = fold->getRegion(0).front();
            env[value] = {output, {pos}};
            env[combine.getArgument(0)] = {carry[1], {}};
            env[combine.getArgument(1)] = {get(fold->getOperand(0), {pos}), {}};
            update.push_back(get(combine.back().getOperand(0), {}));
            env.erase(combine.getArgument(0));
            env.erase(combine.getArgument(1));
            env.erase(value);
          }
          b.create<scf::YieldOp>(l, update);
        });
    if (fold)
      env[fold->getResult(0)] = {loop.getResult(1), {}};
    for (Value end : terminal)
      env[end] = {loop.getResult(0), {}};
    return true;
  }

  // Histogram and prefix values frequently have an explicit public row.
  // Use that storage for subsequent publications only while all terminal
  // uses see the same contents. Alias facts are required even for InOut.
  bool publishReductionRow(Operation &store, Operation *parallel) {
    Value dest = store.getOperand(0), v = store.getOperand(1);
    auto *op = v.getDefiningOp();
    if (!op || !parallel || store.getParentOp() != parallel || !facts ||
        parallel->getName().getStringRef() != "kir.forall" ||
        store.getAttrOfType<StringAttr>("layout") != "ia" ||
        !getElementTypeOrSelf(v).isSignlessInteger(32))
      return false;
    auto kind = op->getName().getStringRef();
    bool keyed = kind == "kir.reduce_by_key";
    if (!(keyed || kind == "kir.scan") || rank(op->getOperand(0)) != 1 ||
        op->getBlock() != store.getBlock() || !op->isBeforeInBlock(&store))
      return false;
    auto &region = op->getRegion(0).front();
    if (!binaryCombine(region, "add"))
      return false;
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi) {
      llvm::consumeError(abi.takeError());
      return false;
    }
    auto destArg = dyn_cast<BlockArgument>(dest);
    if (!destArg || destArg.getOwner() != &fn.front() ||
        (*abi->getAsArray())[destArg.getArgNumber()].getAsObject()->getString("direction") != "InOut")
      return false;
    auto alias = [&](Value view) -> std::optional<int64_t> {
      auto arg = dyn_cast<BlockArgument>(view);
      if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts->arguments.size())
        return {};
      auto *info = facts->arguments[arg.getArgNumber()].getAsObject();
      return info ? info->getInteger("alias_group") : std::nullopt;
    };
    auto group = alias(dest);
    if (!group || *group < 0) return false;
    for (auto arg : fn.getArguments()) {
      if (arg == dest || !isa<MemRefType>(arg.getType())) continue;
      auto other = alias(arg);
      if (!other || *other < 0 || *other == *group) return false;
    }
    Value owner = get(store.getOperand(2), {});
    auto mapped = env.find(parallel->getRegion(0).front().getArgument(0));
    if (mapped == env.end() || owner != mapped->second.scalar) return false;
    // Reading the destination to compute any source would make the
    // initialization below destructive. A read *after* the scan is fine.
    Block *bb = store.getBlock();
    for (auto *u : dest.getUsers()) {
      auto *ancestor = bb->findAncestorOpInBlock(*u);
      if (ancestor && ancestor != &store && ancestor->isBeforeInBlock(&store) &&
          u->getName().getStringRef() != "kir.dim")
        return false;
    }
    auto bins = boundExtent(dest, 1, facts);
    if (!bins || *bins <= 0 || getConstantIntValue(extent(v, 0)) != *bins)
      return false;
    if (keyed && !getElementTypeOrSelf(op->getOperand(0)).isIntOrIndex())
      return false;
    if (!keyed && (!published.count(op->getOperand(0)) ||
                   op->getAttrOfType<BoolAttr>("reverse").getValue()))
      return false;
    Operation *last = &store;
    DenseSet<Operation *> seen;
    SmallVector<Operation *> work{op};
    while (!work.empty()) {
      for (auto *u : work.pop_back_val()->getUsers()) {
        if (!seen.insert(u).second) continue;
        if (u->getBlock() != bb) return false;
        if (u->getName().getStringRef() == "kir.view_store") {
          if (last->isBeforeInBlock(u)) last = u;
        } else if (u->getName().getStringRef() == "kir.scan") work.push_back(u);
        else return false;
      }
    }
    for (auto *u : dest.getUsers()) {
      auto *ancestor = bb->findAncestorOpInBlock(*u);
      if (u != &store && ancestor && store.isBeforeInBlock(ancestor) &&
          !last->isBeforeInBlock(ancestor) && u->getName().getStringRef() != "kir.dim")
        return false;
    }
    // The input and output of the scan can be bufferized independently. The
    // lexical order of additions and the inclusive/exclusive choice are kept.
    Value zero = index(0), one = index(1), count = index(*bins);
    Block *outer = b.getInsertionBlock();
    Value init = get(op->getOperand(keyed ? 4 : 1), {});
    auto storeAt = [&](Value i, Value x) {
      b.create<memref::StoreOp>(loc, x, dest, ValueRange{owner, i});
    };
    if (!keyed) {
      bool inclusive = op->getAttrOfType<BoolAttr>("inclusive").getValue();
      b.create<scf::ForOp>(loc, zero, count, one, ValueRange{init},
        [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value next = b.create<arith::AddIOp>(l, carry[0], get(op->getOperand(0), {i}));
          storeAt(i, inclusive ? next : carry[0]);
          b.create<scf::YieldOp>(l, next);
        });
    } else {
      b.create<scf::ForOp>(loc, zero, count, one, ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          storeAt(i, init);
          b.create<scf::YieldOp>(l);
        });
      Value keys = op->getOperand(0);
      b.create<scf::ForOp>(loc, zero, extent(keys, 0), one, ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value key = get(keys, {i});
          if (!key.getType().isIndex()) key = b.create<arith::IndexCastOp>(l, b.getIndexType(), key);
          auto inRange = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key, count);
          // The keyed reduction requires active keys to be in range. Keep
          // the defensive check separate from the author's activity mask.
          inRange->setAttr("kir.precondition", b.getUnitAttr());
          Value valid = inRange;
          Value mask = op->getOperand(3);
          valid = b.createOrFold<arith::AndIOp>(l, valid, get(mask, broadcast(mask, {i})));
          auto *enclosing = b.getInsertionBlock();
          b.create<scf::IfOp>(l, valid, [&](OpBuilder &nested, Location l) {
            OpBuilder::InsertionGuard guard(b);
            enter(nested, enclosing);
            Value source = op->getOperand(1);
            auto value = get(source, broadcast(source, {i}));
            auto prev = b.create<memref::LoadOp>(l, dest, ValueRange{owner, key});
            storeAt(key, b.create<arith::AddIOp>(l, prev, value));
            b.create<scf::YieldOp>(l);
          });
          b.create<scf::YieldOp>(l);
        });
    }
    published[v] = {dest, owner};
    return true;
  }
  Coords broadcast(Value v, ArrayRef<Value> coords) {
    Coords out;
    for (auto [i, c] : llvm::enumerate(coords.take_back(rank(v)))) {
      Value size = extent(v, i);
      auto arg = dyn_cast<BlockArgument>(c);
      auto loop = arg ? dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp()) : scf::ForOp{};
      if (loop && loop.getInductionVar() == c && matchPattern(loop.getLowerBound(), m_Zero()) &&
          matchPattern(loop.getStep(), m_One()) && equivalent(size, loop.getUpperBound()))
        out.push_back(c);
      else
        out.push_back(choose(unit(size), index(0), c));
    }
    return out;
  }
  Value projectFor(scf::ForOp loop, unsigned result, ArrayRef<Value> coords,
                   ArrayRef<unsigned> live, ValueRange operands) {
    auto *enclosing = b.getInsertionBlock();
    auto init = operands.take_front(live.size());
    auto bounds = operands.drop_front(live.size());
    Value lb = bounds[0], ub = bounds[1], step = bounds[2];
    // The summary of every later segment is the identity for this row.
    // Bound the loop on segment starts only. Inside the boundary segment
    // retain its original member count, predicates and evaluation order.
    if (loop->hasAttr("kir.segment_prefix") && !coords.empty()) {
      auto one = b.create<arith::ConstantIndexOp>(loc, 1);
      auto end = b.createOrFold<arith::AddIOp>(loc, coords.front(), one);
      ub = b.createOrFold<arith::MinSIOp>(loc, ub, end);
    }
    auto dest = b.create<scf::ForOp>(
        loc, lb, ub, step, init,
        [&](OpBuilder &at, Location l, Value i, ValueRange state) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, enclosing);
          env[loop.getInductionVar()] = {i, {}};
          APInt lower, stride;
          if (matchPattern(lb, m_ConstantInt(&lower)) && !lower.isNegative() &&
              matchPattern(step, m_ConstantInt(&stride)) && stride.isStrictlyPositive())
            nonnegative.insert(i);
          for (auto [slot, s] : llvm::zip(live, state))
            env[loop.getRegionIterArgs()[slot]] = {
                s, llvm::to_vector(
                       coords.take_front(rank(loop.getInitArgs()[slot])))};
          Coords updates;
          for (auto slot : live)
            updates.push_back(
                get(loop.getBody()->getTerminator()->getOperand(slot),
                    coords.take_front(rank(loop.getInitArgs()[slot]))));
          b.create<scf::YieldOp>(l, updates);
          env.erase(loop.getInductionVar());
          for (auto slot : live)
            env.erase(loop.getRegionIterArgs()[slot]);
        });
    if (memberCarries.contains(loop))
      dest->setAttr("kir.ordered_members", b.getUnitAttr());
    if (loop->hasAttrOfType<UnitAttr>("kir.partitioned_dot"))
      dest->setAttr("kir.partitioned_dot", b.getUnitAttr());
    if (dialect == "block" && loop->hasAttr("kir.indexed_reduction"))
      dest->setAttr("block.indexed_reduction", b.getUnitAttr());
    // The aggregate was scalarized per output coordinate. Its outer
    // sequence still carries state between adjacent segments.
    if (loop->hasAttr("kir.segment_fold") || loop->hasAttr("kir.sequential_state") ||
        memberCarries.contains(loop))
      dest->setAttr("kir.sequential_state", b.getUnitAttr());
    for (auto [i, slot] : llvm::enumerate(live))
      cache[key(b.getInsertionBlock(), loop.getResult(slot),
                coords.take_front(rank(loop.getResult(slot))))] =
          dest.getResult(i);
    for (auto [i, slot] : llvm::enumerate(live))
      if (slot == result)
        return dest.getResult(i);
    llvm_unreachable("requested result is live");
  }
  // Keep an entire member axis in SSA when a sum consumes the product of
  // immutable full-axis reads. Only the sum may reassociate. An enclosing
  // ordered recurrence keeps its induction order and carry.
  Value memberDot(Operation &sum, ArrayRef<Value> output) {
    auto *mul = sum.getOperand(0).getDefiningOp();
    auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
    auto isMap = [](Operation *op, StringRef code) {
      return op && op->getName().getStringRef() == "kir.map" &&
             op->getAttrOfType<StringAttr>("opcode") == code;
    };
    if (!residentMembers || fn->hasAttr("kir.strict_numerics") ||
        mode == "source" || sum.getAttrOfType<IntegerAttr>("axis").getInt() != rank(sum.getOperand(0)) - 1 ||
        !getElementTypeOrSelf(sum.getResult(0)).isF32() || !isMap(mul, "mul") ||
        !getElementTypeOrSelf(mul->getResult(0)).isF32() ||
        !llvm::all_of(
            mul->getOperands(),
            [](Value v) { return getElementTypeOrSelf(v).isF32(); }) ||
        mul->hasAttr("denormal-fp-math"))
      return {};
    auto &merge = sum.getRegion(0).front();
    auto *add = binaryCombine(merge, "add");
    auto *init = sum.getOperand(1).getDefiningOp();
    if (!init || init->getName().getStringRef() != "kir.constant")
      return {};
    auto ident = init->getAttrOfType<FloatAttr>("value");
    if (!ident || !ident.getValue().isPosZero() || !permitsReassociatedCombine(add))
      return {};
    SmallVector<Coords, 2> prefixes;
    for (Value v : mul->getOperands()) {
      if (!rank(v) || unsigned(rank(v) - 1) > output.size()) return {};
      auto *read = v.getDefiningOp();
      if (isMap(read, "cast")) read = read->getOperand(0).getDefiningOp();
      if (!read || (read->getName().getStringRef() != "kir.view_load" &&
                    read->getName().getStringRef() != "kir.gather"))
        return {};
      Coords prefix;
      for (auto [i, coord] : llvm::enumerate(output.take_back(rank(v) - 1)))
        prefix.push_back(choose(unit(extent(v, i)), index(0), coord));
      prefixes.push_back(std::move(prefix));
    }
    return readDot(*mul, mul->getOperands(), prefixes, true);
  }

  // Each prefix supplies the free coordinates of one operand; the complete
  // trailing axis is the contraction domain. Bounds of preceding slices are
  // evaluated with the same normalization as scalar owner loads.
  Value readDot(Operation &op, ValueRange inputs, ArrayRef<Coords> prefixes,
                bool explicitCasts) {
    if (!residentMembers || op.getNumOperands() != 2 ||
        op.hasAttr("denormal-fp-math") || fn->hasAttr("kir.strict_numerics") ||
        fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
      return {};
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi) {
      llvm::consumeError(abi.takeError());
      return {};
    }
    if (llvm::any_of(*abi->getAsArray(), [](const llvm::json::Value &arg) {
          return arg.getAsObject()->getString("direction") == "InOut";
        }))
      return {};
    SmallVector<Operation *, 2> reads;
    const llvm::json::Array *memberShape = nullptr;
    for (auto [x, prefix] : llvm::zip(inputs, prefixes)) {
      auto *read = x.getDefiningOp();
      if (explicitCasts && read &&
          read->getName().getStringRef() == "kir.map" &&
          read->getAttrOfType<StringAttr>("opcode") == "cast" &&
          getElementTypeOrSelf(x).isF32() && !read->hasAttr("saturate") &&
          !read->hasAttr("denormal-fp-math"))
        read = read->getOperand(0).getDefiningOp();
      if (!read || tensors.count(read->getResult(0)))
        return {};
      bool gather = read->getName().getStringRef() == "kir.gather";
      if (!gather && read->getName().getStringRef() != "kir.view_load") return {};
      auto base = dyn_cast<BlockArgument>(read->getOperand(0));
      if (!base || base.getOwner() != &fn.front()) return {};
      if (gather) {
        auto ks = keys(read->getOperand(1));
        auto mem = cast<MemRefType>(base.getType());
        auto *valid = read->getOperand(2).getDefiningOp();
        auto mask = valid && valid->getName().getStringRef() == "kir.constant"
                        ? valid->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
        if (ks.empty() || ks.size() != size_t(mem.getRank()) || prefix.size() != 1)
          return {};
        auto slice = [](Value v, StringRef layout) -> Operation * {
          auto *s = v.getDefiningOp();
          return s && s->getName().getStringRef() == "kir.slice" &&
                 s->getAttrOfType<StringAttr>("layout") == layout ? s : nullptr;
        };
        auto *tail = slice(ks.back(), "na");
        // A predicate projected along the free row selects the entire
        // feature vector. Keep all indirect address computations in its
        // taken arm. An arbitrary per-feature mask is not a row guard.
        if ((!mask || !mask.getType().isInteger(1) || !mask.getValue().isOne()) &&
            !((dialect == "cpu" || mappedRowGuards) &&
              slice(read->getOperand(2), "an") &&
              !rank(read->getOperand(3))))
          return {};
        auto *iota = tail ? tail->getOperand(0).getDefiningOp() : nullptr;
        auto *domain = iota && iota->getName().getStringRef() == "kir.indices"
                           ? iota->getOperand(0).getDefiningOp() : nullptr;
        auto literal = [](Value v, int64_t n) {
          auto *op = v.getDefiningOp();
          return op && op->getName().getStringRef() == "kir.constant" &&
                 cast<IntegerAttr>(op->getAttr("value")).getInt() == n;
        };
        if (!domain || domain->getName().getStringRef() != "kir.domain" ||
            !literal(domain->getOperand(0), 0) || !literal(domain->getOperand(2), 1) ||
            !matchesExtent(domain->getOperand(1), base, ks.size()-1, facts) ||
            !llvm::all_of(ArrayRef<Value>(ks).drop_back(), [&](Value v) {
              return !rank(v) || slice(v, "an") != nullptr;
            })) return {};
      } else {
        auto layout = read->getAttrOfType<StringAttr>("layout").getValue();
        if (!layout.ends_with("a") ||
          layout.find_first_not_of("iadn") != StringRef::npos ||
          layout.count('a') + layout.count('d') + layout.count('n') != prefix.size() + 1)
          return {};
      }
      auto type = getElementTypeOrSelf(base);
      auto *arg = (*abi->getAsArray())[base.getArgNumber()].getAsObject();
      auto *dims = arg->getArray("dims");
      auto extent = boundExtent(base, dims->size() - 1, facts);
      if ((!type.isF32() && !type.isF16() && !type.isBF16()) ||
          arg->getString("direction") != "In" || !extent || *extent <= 0 ||
          *extent > residentMembers ||
          (memberShape && (dialect == "block" ? memberShape->back() != dims->back()
                                               : !sameLastMember(*memberShape, *dims))))
        return {};
      memberShape = dims;
      reads.push_back(read);
    }
    auto f32 = RankedTensorType::get({ShapedType::kDynamic}, b.getF32Type());
    Coords values;
    for (auto [read, prefix] : llvm::zip(reads, prefixes)) {
      Value base = read->getOperand(0);
      Coords operands{base};
      unsigned operand = 1, free = 0;
      auto axis = cast<MemRefType>(base.getType()).getRank() - 1;
      auto vector = f32.clone(getElementTypeOrSelf(base));
      auto attrs = SmallVector<NamedAttribute>{b.getNamedAttr("axis", b.getI64IntegerAttr(axis))};
      if (read->getName().getStringRef() == "kir.gather") {
        Coords at = prefix;
        at.push_back(index(0));
        auto ks = keys(read->getOperand(1));
        auto mask = read->getOperand(2);
        if (rank(mask)) {
          auto *scope = b.getInsertionBlock();
          auto active = get(mask, broadcast(mask, at));
          auto arm = [&](OpBuilder &nested, Location l, bool load) {
            OpBuilder::InsertionGuard guard(b);
            enter(nested, scope);
            Value value;
            if (load) {
              Coords addr{base};
              for (Value key : ArrayRef<Value>(ks).drop_back())
                addr.push_back(keyIndex(key, at));
              value = b.create<OrderedSliceRead>(l, TypeRange{vector}, addr, attrs)->getResult(0);
            } else {
              auto scalar = get(read->getOperand(3), {});
              value = b.create<OrderedLaneSplat>(l, TypeRange{vector}, ValueRange{scalar, base},
                                                  attrs)->getResult(0);
            }
            b.create<scf::YieldOp>(l, value);
          };
          Value v = b.create<scf::IfOp>(
              loc, active, [&](OpBuilder &at, Location l) { arm(at, l, true); },
              [&](OpBuilder &at, Location l) { arm(at, l, false); }).getResult(0);
          values.push_back(v.getType() == f32 ? v : Value(b.create<arith::ExtFOp>(loc, f32, v)));
          continue;
        }
        for (Value key : ArrayRef<Value>(ks).drop_back())
          operands.push_back(keyIndex(key, at));
      } else {
        auto layout = read->getAttrOfType<StringAttr>("layout").getValue();
        for (char axis : layout.drop_back()) {
          if (axis == 'n')
            ++free;
          else if (axis == 'i')
            operands.push_back(get(read->getOperand(operand++), {}));
          else if (axis == 'd')
            operands.push_back(coordinate(read->getOperand(operand++), prefix[free++]));
          else
            operands.push_back(prefix[free++]);
        }
      }
      Value v = b.create<OrderedSliceRead>(read->getLoc(),
                    TypeRange{vector}, operands, attrs)
                    ->getResult(0);
      values.push_back(
          v.getType() == f32 ? v : Value(b.create<arith::ExtFOp>(loc, f32, v)));
    }
    auto product = b.create<arith::MulFOp>(loc, values[0], values[1]);
    if (auto flags = op.getAttrOfType<arith::FastMathFlagsAttr>("fastmath"))
      product.setFastmathAttr(flags);
    auto flags = arith::FastMathFlagsAttr::get(b.getContext(),
                                             arith::FastMathFlags::reassoc);
    return b.create<OrderedLaneSum>(op.getLoc(), TypeRange{b.getF32Type()},
               ValueRange{product}, ArrayRef<NamedAttribute>{b.getNamedAttr("fastmath", flags)})
        ->getResult(0);
  }
  Value contract(Operation &dot, ArrayRef<Value> output) {
    auto type = getElementTypeOrSelf(dot.getResult(0));
    auto integer = dyn_cast<IntegerType>(type);
    if (integer)
      type = b.getIntegerType(integer.getWidth());
    for (Value operand : dot.getOperands().take_front(2)) {
      auto elem = getElementTypeOrSelf(operand);
      if (!(integer ? isa<IntegerType>(elem)
                    : isa<FloatType>(type) && isa<FloatType>(elem)) ||
          elem.getIntOrFloatBitWidth() > type.getIntOrFloatBitWidth())
        return error(dot.getResult(0),
                     "unsupported contraction accumulation type");
    }
    Value initializer = contractionInitializer(&dot);
    Value initial =
        initializer
            ? get(initializer, output)
            : Value(b.create<arith::ConstantOp>(loc, b.getZeroAttr(type)));
    auto [left, right] = projectProduct(&dot);
    auto reduction = axes(&dot, "axes_lhs");
    Coords bounds, members;
    auto checkPair = [&](int64_t l, int64_t r) {
      auto lhs = extent(dot.getOperand(0), l),
           rhs = extent(dot.getOperand(1), r);
      APInt a, b;
      if (matchPattern(lhs, m_ConstantInt(&a)) &&
          matchPattern(rhs, m_ConstantInt(&b)) && a != b)
        error(dot.getResult(0), "incompatible bound contraction dimensions");
      return lhs;
    };
    for (auto [l, r] : llvm::zip(reduction, axes(&dot, "axes_rhs")))
      bounds.push_back(checkPair(l, r));
    for (auto [l, r] :
         llvm::zip(axes(&dot, "batch_lhs"), axes(&dot, "batch_rhs")))
      checkPair(l, r);
    auto flags = dot.getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
    if (residentMembers && type.isF32() && !initializer &&
        reduction.size() == 1 &&
        (!flags || arith::bitEnumContainsAll(flags.getValue(),
                                             arith::FastMathFlags::reassoc))) {
      SmallVector<Coords, 2> prefixes;
      Coords inputs;
      for (unsigned side : {0u, 1u}) {
        Value input = dot.getOperand(side);
        auto mapping = side ? right : left;
        if (auto *tr = input.getDefiningOp();
            tr && tr->getName().getStringRef() == "kir.transpose") {
          auto original = mapping;
          for (auto [i, axis] : llvm::enumerate(axes(tr, "axes")))
            original[axis] = mapping[i];
          mapping = std::move(original);
          input = tr->getOperand(0);
        }
        if (mapping.back() != -1)
          break;
        Coords prefix;
        for (int axis : ArrayRef<int>(mapping).drop_back())
          prefix.push_back(output[axis]);
        prefixes.push_back(std::move(prefix));
        inputs.push_back(input);
      }
      // Preserve both independent output axes of a matrix contraction
      // until block planning. Eagerly forming a horizontal member sum
      // would prevent the target from choosing a two-dimensional panel.
      auto result = dyn_cast<RankedTensorType>(dot.getResult(0).getType());
      // An explicitly transposed dense input begins with a contracted
      // axis before projection. Look through that transpose only for
      // complete two-dimensional reads. Slices in a larger owner domain
      // still need the resident member path and its range guards.
      auto denseInput = [](Value input) {
        auto read = input.getDefiningOp<view_load>();
        return read && read->getNumOperands() == 1 &&
               read->getAttrOfType<StringAttr>("layout") == "aa";
      };
      // A dynamic result can have two non-unit axes at specialization.
      // Only trust the full argument extent for a complete view.
      auto panelAxis = [&](int axis) {
        if (!result.isDynamicDim(axis))
          return result.getDimSize(axis) > 1;
        if (!denseInput(inputs[axis]))
          return false;
        auto view = inputs[axis].getDefiningOp<view_load>();
        return boundExtent(view->getOperand(0), 0, facts).value_or(0) > 1;
      };
      // Keep the reduction of a dense contraction available to every
      // execution model. A horizontal slice here would discard the second
      // matrix dimension before the consumer can select a register panel.
      bool independentPanels =
          inputs.size() == 2 && left.size() == 2 && right.size() == 2 &&
          ((left[0] >= 0 && right[0] >= 0 && left[0] != right[0]) ||
           (prefixes[0].size() == 1 && prefixes[1].size() == 1 &&
            prefixes[0].front() != prefixes[1].front() &&
            denseInput(inputs[0]) && denseInput(inputs[1]))) &&
          result && result.getRank() == 2 &&
          panelAxis(0) && panelAxis(1) &&
          !dot.hasAttr("denormal-fp-math") && !flags &&
          intentdsl::kir::permitsContraction(fn) &&
          ((dialect == "block" && mappedRowGuards) ||
           (denseInput(inputs[0]) && denseInput(inputs[1]) &&
            prefixes[0].front() != prefixes[1].front()));
      if (inputs.size() == 2 && !independentPanels)
        if (auto v = readDot(dot, inputs, prefixes, false))
          return v;
    }
    auto load = [&](Value input, ArrayRef<int> projection) -> Value {
      Coords indices;
      for (int dim : projection)
        indices.push_back(dim < 0 ? members[-1 - dim] : output[dim]);
      Value val = get(input, indices);
      if (val.getType() == type)
        return val;
      Type source = getElementTypeOrSelf(input);
      if (type.isF32() && val.getType().isInteger(8) &&
          isa<Float8E4M3FNType, Float8E5M2Type>(source))
        return expandPackedFloat(b.create<arith::ExtUIOp>(loc, b.getI32Type(), val),
                                 isa<Float8E4M3FNType>(source) ? 3 : 2);
      if (!integer)
        return b.create<arith::ExtFOp>(loc, type, val);
      if (getElementTypeOrSelf(input).isUnsignedInteger())
        return b.create<arith::ExtUIOp>(loc, type, val);
      return b.create<arith::ExtSIOp>(loc, type, val);
    };
    std::function<Value(unsigned, Value)> fold = [&](unsigned axis,
                                                     Value acc) -> Value {
      if (axis == bounds.size()) {
        Value a = load(dot.getOperand(0), left),
              r = load(dot.getOperand(1), right);
        if (integer)
          return b.create<arith::AddIOp>(loc, acc,
                                         b.create<arith::MulIOp>(loc, a, r));
        auto mul = b.create<arith::MulFOp>(loc, a, r);
        auto add = b.create<arith::AddFOp>(loc, acc, mul);
        auto flags = dot.getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        auto contract = fn->getAttrOfType<StringAttr>("kir.fp_contract");
        if (!flags && !fn->hasAttr("kir.strict_numerics") &&
            (!contract || contract != "off"))
          flags = arith::FastMathFlagsAttr::get(b.getContext(),
                                                arith::FastMathFlags::contract);
        if (residentMembers &&
            !fn->hasAttr("kir.strict_numerics") &&
            fn->getAttrOfType<StringAttr>("kir.normalization") != "source" &&
            !dot.hasAttr("fastmath")) {
          auto reassoc = arith::FastMathFlags::reassoc;
          flags = arith::FastMathFlagsAttr::get(
              b.getContext(), flags ? flags.getValue() | reassoc : reassoc);
        }
        if (flags) {
          mul.setFastmathAttr(flags);
          add.setFastmathAttr(flags);
        }
        if (auto mode = dot.getAttr("denormal-fp-math")) {
          mul->setAttr("denormal-fp-math", mode);
          add->setAttr("denormal-fp-math", mode);
        }
        return add;
      }
      auto outer = b.getInsertionBlock();
      auto loop = b.create<scf::ForOp>(
          loc, index(0), bounds[axis], index(1), ValueRange{acc},
          [&](OpBuilder &at, Location l, Value member, ValueRange carry) {
            OpBuilder::InsertionGuard guard(b);
            enter(at, outer);
            members.push_back(member);
            auto next = fold(axis + 1, carry.front());
            members.pop_back();
            b.create<scf::YieldOp>(l, next);
          });
      if (residentMembers && reduction.size() == 1 && !integer &&
          intentdsl::kir::permitsResidentDotRegrouping(fn, &dot))
        loop->setAttr("kir.contract_fold", b.getUnitAttr());
      if (dialect == "block" && !integer && reduction.size() == 1 &&
          (type.isF32() || type.isF64()) &&
          !fn->hasAttr("kir.strict_numerics") && fn->getAttrOfType<StringAttr>("kir.normalization") != "source" &&
          !dot.hasAttr("fastmath") && !dot.hasAttr("denormal-fp-math"))
        loop->setAttr("block.native_product", b.getUnitAttr());
      return loop.getResult(0);
    };
    return fold(0, initial);
  }

  // Ordered contractions use byte storage for packed inputs. Decode before
  // arithmetic so the target never interprets a narrow float as an integer.
  Value expandPackedFloat(Value raw, unsigned mb, Value k = {}) {
    auto i32 = [&](uint32_t x) -> Value {
      return b.create<arith::ConstantIntOp>(loc, x, 32);
    };
    auto number = [&](float x) -> Value {
      return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x));
    };
    auto bits = [&](Value x) -> Value {
      return b.create<arith::BitcastOp>(loc, b.getF32Type(), x);
    };
    auto eq = [&](Value x, int n) {
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, x, i32(n));
    };
    auto shift = [&](Value x, unsigned n) -> Value {
      return b.create<arith::ShLIOp>(loc, x, i32(n));
    };
    unsigned eb = mb == 1 ? 2 : mb == 3 ? 4 : 5;
    unsigned bias = (1u << (eb - 1)) - 1;
    if (mb == 1) {
      Value pair = b.create<arith::IndexCastOp>(loc, b.getI32Type(), k);
      Value count = shift(b.create<arith::AndIOp>(loc, pair, i32(1)), 2);
      raw = b.create<arith::AndIOp>(
          loc, b.create<arith::ShRUIOp>(loc, raw, count), i32(15));
    }
    Value magnitude =
        b.create<arith::AndIOp>(loc, raw, i32((1u << (mb + eb)) - 1));
    Value exp = b.create<arith::ShRUIOp>(loc, magnitude, i32(mb));
    Value mant = b.create<arith::AndIOp>(loc, magnitude, i32((1u << mb) - 1));
    Value sign =
        shift(b.create<arith::AndIOp>(loc, raw, i32(1u << (mb + eb))),
              31 - mb - eb);
    Value normal = b.create<arith::OrIOp>(
        loc, shift(b.create<arith::AddIOp>(loc, exp, i32(127 - bias)), 23),
        shift(mant, 23 - mb));
    if (mb == 2)
      normal = choose(
          eq(exp, 31),
          b.create<arith::OrIOp>(loc, i32(0x7f800000), shift(mant, 23 - mb)),
          normal);
    if (mb == 3)
      normal = choose(eq(magnitude, 127), i32(0x7fc00000), normal);
    Value sub = b.create<arith::MulFOp>(
        loc, b.create<arith::SIToFPOp>(loc, b.getF32Type(), mant),
        number(std::ldexp(1.f, 1 - int(bias) - int(mb))));
    return bits(b.create<arith::OrIOp>(
        loc, sign,
        choose(eq(exp, 0),
               b.create<arith::BitcastOp>(loc, b.getI32Type(), sub),
               normal)));
  }

  Value scaledProduct(Operation &dot, ArrayRef<Value> c) {
    auto i32 = [&](uint32_t x) -> Value {
      return b.create<arith::ConstantIntOp>(loc, x, 32);
    };
    auto number = [&](float x) -> Value {
      return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x));
    };
    auto bits = [&](Value x) -> Value {
      return b.create<arith::BitcastOp>(loc, b.getF32Type(), x);
    };
    auto eq = [&](Value x, int n) {
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, x, i32(n));
    };
    auto byte = [&](Value x) -> Value {
      if (!x.getType().isInteger(8))
        x = b.create<arith::BitcastOp>(loc, b.getI8Type(), x);
      return b.create<arith::ExtUIOp>(loc, b.getI32Type(), x);
    };
    auto shift = [&](Value x, unsigned n) -> Value {
      return b.create<arith::ShLIOp>(loc, x, i32(n));
    };
    auto scale = [&](Value x) {
      Value e = byte(x);
      return bits(choose(eq(e, 255), i32(0x7fc00000),
                         choose(eq(e, 0), i32(0x00400000), shift(e, 23))));
    };
    auto decode = [&](Value x, Type format, Value k) {
      unsigned mb = isa<E2M1Type>(format) ? 1 : isa<E4M3Type>(format) ? 3 : 2;
      return expandPackedFloat(byte(x), mb, k);
    };
    auto group = dot.getAttrOfType<IntegerAttr>("group_size").getInt();
    Type format[] = {dot.getAttrOfType<TypeAttr>("lhs_format").getValue(),
                     dot.getAttrOfType<TypeAttr>("rhs_format").getValue()};
    auto *parent = b.getInsertionBlock();
    return b
        .create<scf::ForOp>(
            loc, index(0), extent(dot.getOperand(0), 1), index(1),
            ValueRange{number(0)},
            [&](OpBuilder &at, Location l, Value g, ValueRange total) {
              OpBuilder::InsertionGuard guard(b);
              enter(at, parent);
              auto *body = b.getInsertionBlock();
              Value sa = scale(get(dot.getOperand(1), {c[0], g})),
                    sb = scale(get(dot.getOperand(3), {c[1], g}));
              Value acc =
                  b.create<scf::ForOp>(
                       l, index(0), index(group), index(1), total,
                       [&](OpBuilder &inner, Location l, Value k,
                           ValueRange state) {
                         OpBuilder::InsertionGuard guard(b);
                         enter(inner, body);
                         auto offset = [&](Type fmt) -> Value {
                           return isa<E2M1Type>(fmt)
                                      ? Value(b.create<arith::DivUIOp>(
                                            l, k, index(2)))
                                      : k;
                         };
                         Value lhs = decode(get(dot.getOperand(0),
                                                {c[0], g, offset(format[0])}),
                                            format[0], k);
                         Value rhs = decode(get(dot.getOperand(2),
                                                {g, offset(format[1]), c[1]}),
                                            format[1], k);
                         auto product = b.create<arith::MulFOp>(
                             l, b.create<arith::MulFOp>(l, lhs, sa),
                             b.create<arith::MulFOp>(l, rhs, sb));
                         b.create<scf::YieldOp>(
                             l, Value(b.create<arith::AddFOp>(l, state[0],
                                                              product)));
                       })
                      .getResult(0);
              b.create<scf::YieldOp>(l, acc);
            })
        .getResult(0);
  }
  FailureOr<Coords>
  whileState(scf::WhileOp loop,
             llvm::function_ref<LogicalResult(Block &)> convertEffects) {
    if (!convertEffects) {
      for (auto &region : loop->getRegions())
        if (region
                .walk([](Operation *p) {
                  return isMemoryEffectFree(p) || isa<scf::IfOp>(p) ||
                                 p->getName().getStringRef() == "kir.view_load"
                             ? WalkResult::advance()
                             : WalkResult::interrupt();
                })
                .wasInterrupted())
          return loop.emitError(
                     "top-level while needs an owner for memory effects"),
                 failure();
    }
    auto &before = loop.getBefore().front(), &after = loop.getAfter().front();
    Coords in;
    for (auto x : loop.getInits()) {
      if (rank(x))
        return loop.emitError(
                   "while tensor carry needs a bound scalar projection"),
               failure();
      in.push_back(get(x, {}));
    }
    auto compute = [&](Block &block, ValueRange binding) -> FailureOr<Coords> {
      cache.clear();
      block.walk([&](Operation *op) {
        for (auto v : op->getResults()) {
          env.erase(v);
          snapshots.erase(v);
        }
      });
      for (auto [arg, value] : llvm::zip_equal(block.getArguments(), binding))
        env[arg] = {value, {}};
      if (convertEffects && failed(convertEffects(block)))
        return failure();
      Coords out;
      for (auto value : block.back().getOperands())
        out.push_back(get(value, {}));
      for (auto arg : block.getArguments())
        env.erase(arg);
      return out;
    };
    auto initial = compute(before, in);
    if (failed(initial))
      return failure();
    auto visible = initial->size();
    llvm::append_range(*initial, slots());
    auto *enclosing = b.getInsertionBlock();
    auto result =
        b.create<scf::WhileOp>(loc, ValueRange(*initial).getTypes(), *initial);
    {
      OpBuilder::InsertionGuard g(b);
      SmallVector<Location> locations(initial->size(), loc);
      auto *test = b.createBlock(&result.getBefore(), {},
                                 result.getResultTypes(), locations);
      b.create<scf::ConditionOp>(loc, test->getArgument(0),
                                 test->getArguments());
      auto *body = b.createBlock(&result.getAfter(), {},
                                 result.getResultTypes(), locations);
      parent[body] = enclosing;
      restoreSlots(body->getArguments().drop_front(visible));
      auto next = compute(after, body->getArguments().slice(1, visible - 1));
      if (failed(next))
        return failure();
      auto update = compute(before, *next);
      if (failed(update))
        return failure();
      llvm::append_range(*update, slots());
      b.create<scf::YieldOp>(loc, *update);
    }
    cache.clear();
    restoreSlots(result.getResults().drop_front(visible));
    Coords out;
    for (auto [i, x] : llvm::enumerate(loop.getResults())) {
      out.push_back(result.getResult(i + 1));
      cache[key(enclosing, x, {})] = out.back();
      if (convertEffects)
        env[x] = {out.back(), {}};
    }
    return out;
  }
  // Bindings already represented by owner-local SSA state do not need an
  // elemental conversion.
  Value lookupState(Value v, ArrayRef<Value> c) {
    // Values already in the converted owner dominate any projections in its
    // nested regions. In particular, a transferred SCF body uses its actual IV
    // and carried block arguments directly.
    if (c.empty() && !isa<RankedTensorType>(v.getType()))
      for (auto *block = b.getInsertionBlock(); block; block = parent.lookup(block))
        if (block == v.getParentBlock())
          return v;
    if (auto it = tensors.find(v); it != tensors.end()) {
      auto &s = it->second;
      if (s.snapshot)
        return b.create<memref::LoadOp>(loc, s.storage, c);
      if (s.storage)
        return privateRead(s.storage, linear(s, c));
      if (s.slots.empty())
        return b.create<arith::ConstantOp>(
            loc, b.getZeroAttr(getElementTypeOrSelf(v)));
      return readSlot(s, c);
    }
    if (auto it = env.find(v); it != env.end()) {
      if (c.size() != it->second.coords.size() ||
          !std::equal(c.begin(), c.end(), it->second.coords.begin(),
                      equivalent))
        return error(v, "loop state depends on another output coordinate");
      return it->second.scalar;
    }
    if (auto arg = dyn_cast<BlockArgument>(v))
      return arg.getOwner() == &fn.front() ? v
                                           : error(v, "unbound panel argument");
    return {};
  }

  Value projectField(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    auto *op = v.getDefiningOp();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    Attribute name = op->getAttr("key");
    if (auto found = projected.lookup({a(0), name}))
      return found;
    auto *source = a(0).getDefiningOp();
    if (source && isa<reduce, scan>(source)) {
      auto *inputs = source->getOperand(0).getDefiningOp();
      auto *seed = source->getOperand(1).getDefiningOp();
      auto &region = source->getRegion(0).front();
      auto *result = region.back().getOperand(0).getDefiningOp();
      auto pack = [](Operation *p) {
        return p && isa<Pack>(p);
      };
      if (!pack(inputs) || !pack(seed) || !pack(result))
        return error(v, "expected aggregate reduction fields");
      SmallVector<Attribute> keys;
      Coords init;
      auto names = inputs->getAttrOfType<ArrayAttr>("names");
      unsigned slot = 0;
      for (unsigned i = 0; i < inputs->getNumOperands(); ++i) {
        Attribute key = names ? names[i] : Attribute(b.getI64IntegerAttr(i));
        keys.push_back(key);
        if (key == name)
          slot = i;
        Value x = field(seed, key);
        init.push_back(get(x, broadcast(x, c)));
      }
      unsigned axis = source->getAttrOfType<IntegerAttr>("axis").getInt();
      // A non-pointwise consumer may request arbitrary positions of a
      // prefix, e.g. the last element only. Project just that interval.
      bool prefix = isa<scan>(source);
      bool reverse = prefix && source->getAttrOfType<BoolAttr>("reverse").getValue();
      Value first = index(0), end = extent(inputs->getOperand(0), axis);
      if (prefix) {
        bool inclusive = source->getAttrOfType<BoolAttr>("inclusive").getValue();
        Value limit = b.createOrFold<arith::AddIOp>(loc, c[axis], index(inclusive != reverse));
        (reverse ? first : end) = limit;
      }
      auto loop = b.create<scf::ForOp>(
          loc, first, end, index(1), init,
          [&](OpBuilder &at, Location l, Value iv, ValueRange carry) {
            OpBuilder::InsertionGuard guard(b);
            enter(at, enclosing);
            Coords pos(c);
            if (prefix)
              pos[axis] = reverse
                  ? b.createOrFold<arith::SubIOp>(l, b.createOrFold<arith::SubIOp>(l, end, index(1)),
                                                 b.createOrFold<arith::SubIOp>(l, iv, first))
                  : iv;
            else
              pos.insert(pos.begin() + axis, iv);
            Coords member;
            for (auto key : keys)
              member.push_back(get(field(inputs, key), pos));
            ValueRange left = carry, right = member;
            Operation *merge = nullptr;
            if (recordBuilder && permitsInterleavedReduction(fn, source) &&
                llvm::all_of(region.without_terminator(), [](Operation &op) {
                  return isa<Pack, Project, Constant>(op) ||
                         (isa<Map>(op) && permitsReassociatedCombine(&op));
                }))
              merge = recordBuilder(b, l, left, right);
            if (merge) {
              auto &body = merge->getRegion(0).front();
              parent[&body] = b.getInsertionBlock();
              b.setInsertionPointToStart(&body);
              left = body.getArguments().take_front(keys.size());
              right = body.getArguments().drop_front(keys.size());
            }
            for (auto [i, key] : llvm::enumerate(keys)) {
              projected[{region.getArgument(0), key}] = left[i];
              projected[{region.getArgument(1), key}] = right[i];
            }
            Coords next;
            for (auto key : keys) {
              Value x = field(result, key);
              next.push_back(get(x, broadcast(x, c)));
            }
            for (auto key : keys)
              for (Value x : region.getArguments())
                projected.erase({x, key});
            if (merge) {
              merge->getRegion(0).front().back().setOperands(next);
              b.setInsertionPointAfter(merge);
              next.assign(merge->result_begin(), merge->result_end());
            }
            b.create<scf::YieldOp>(l, next);
          });
      for (auto *use : source->getUsers()) {
        if (use->getName().getStringRef() != "kir.project")
          continue;
        auto it = llvm::find(keys, use->getAttr("key"));
        if (it != keys.end())
          cache[key(enclosing, use->getResult(0), c)] =
              loop.getResult(it - keys.begin());
      }
      return loop.getResult(slot);
    }
    return error(v, "unsupported aggregate projection");
  }

  Value projectConstant(Value v, ArrayRef<Value>) {
    auto *op = v.getDefiningOp();
    auto attr = cast<TypedAttr>(op->getAttr("value"));
    if (auto i = dyn_cast<IntegerAttr>(attr);
        i && i.getType().isUnsignedInteger())
      attr = b.getIntegerAttr(b.getIntegerType(i.getValue().getBitWidth()),
                              i.getValue());
    return b.create<arith::ConstantOp>(loc, attr);
  }

  Value projectExtent(Value v, ArrayRef<Value>) {
    auto dim = v.getDefiningOp<Extent>();
    Value input = dim.getInput();
    return isa<RankedTensorType>(input.getType()) ? extent(input, dim.getAxis())
                                                : viewDim(input, dim.getAxis());
  }

  Value projectBufferLoad(Value v, ArrayRef<Value> c) {
    auto *op = v.getDefiningOp();
    auto snapshot = snapshots.find(v);
    if (snapshot == snapshots.end())
      return error(v, "missing lexical buffer snapshot");
    auto &buf = snapshot->second;
    if (buf.storage) {
      // A proved same-cell operand is a read of the old destination.
      // Reuse its already bounded address, including dynamic slice
      // origins. Intermediate broadcast masks need not be inverted.
      if (publicationIndex && pointwiseReads.lookup(v) == publishing)
        return privateRead(buf.storage, publicationIndex);
      auto indices = address(op, c, 1);
      Value off = linear(buf, indices);
      if (withinLocalShape(buf, indices))
        return privateRead(buf.storage, off);
      auto size = index(cast<MemRefType>(buf.storage.getType()).getNumElements());
      Value valid = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, off, size);
      return privateRead(buf.storage, choose(valid, off, index(0)));
    }
    if (buf.slots.empty())
      return error(v, "read of an empty local buffer");
    return readSlot(buf, address(op, c, 1));
  }

  Value projectViewLoad(Value v, ArrayRef<Value> c) {
    auto *op = v.getDefiningOp();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    Type t = getElementTypeOrSelf(v);
    Value val = b.create<memref::LoadOp>(loc, a(0), address(op, c, 1));
    return t.isIndex() && !val.getType().isIndex()
               ? Value(b.create<arith::IndexCastOp>(loc, t, val))
               : val;
  }

  Value projectCoordinate(Value v, ArrayRef<Value>) {
    auto *op = v.getDefiningOp();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    auto iv = dyn_cast<BlockArgument>(a(1));
    auto loop = iv ? dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp())
                   : scf::ForOp{};
    // Only an induction over this domain's positions bounds lo + step * iv.
    // An arbitrary position passed to kir.coordinate has no such guarantee.
    auto *size = loop ? loop.getUpperBound().getDefiningOp() : nullptr;
    bool bounded = size && size->getName().getStringRef() == "kir.domain_size" &&
                   size->getOperand(0) == a(0) && iv == loop.getInductionVar() &&
                   matchPattern(get(loop.getLowerBound(), {}), m_Zero()) &&
                   matchPattern(get(loop.getStep(), {}), m_One());
    return coordinate(a(0), get(a(1), {}), bounded);
  }

  Value projectGather(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    auto *op = v.getDefiningOp();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    Value cond = get(a(2), broadcast(a(2), c));
    auto element = [&](bool load) -> Value {
      if (!load)
        return get(a(3), broadcast(a(3), c));
      Coords addr;
      for (Value key : keys(a(1)))
        addr.push_back(keyIndex(key, c));
      if (isa<TensorGather>(op))
        return get(a(0), addr);
      return b.create<memref::LoadOp>(loc, a(0), addr);
    };
    APInt known;
    if (matchPattern(cond, m_ConstantInt(&known)))
      return element(!known.isZero());
    auto arm = [&](OpBuilder &at, Location l, bool load) {
      OpBuilder::InsertionGuard g(b);
      enter(at, enclosing);
      b.create<scf::YieldOp>(l, element(load));
    };
    return b
        .create<scf::IfOp>(
            loc, cond, [&](OpBuilder &at, Location l) { arm(at, l, true); },
            [&](OpBuilder &at, Location l) { arm(at, l, false); })
        .getResult(0);
  }

  Value projectPhilox(Value v, ArrayRef<Value> c) {
    auto *op = v.getDefiningOp();
    StringRef n = op->getName().getStringRef();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    return emitPhilox(
        b, loc, get(a(0), {}), get(a(1), c), n == "kir.random_bits",
        [&](Value cond, Value yes, Value no) { return choose(cond, yes, no); });
  }

  Value projectSparseContract(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    auto *op = v.getDefiningOp();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    Type t = getElementTypeOrSelf(v);
    auto *pack = a(1).getDefiningOp();
    if (!pack || pack->getName().getStringRef() != "kir.pack" ||
        !isa<FloatType>(t))
      return error(v,
                   "requires a two-position record and floating accumulator");
    auto first = field(pack, b.getStringAttr("first")),
         second = field(pack, b.getStringAttr("second"));
    Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(t));
    return b
        .create<scf::ForOp>(
            loc, index(0), extent(a(0), 1), index(1), ValueRange{zero},
            [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
              OpBuilder::InsertionGuard guard(b);
              enter(at, enclosing);
              Value g = b.create<arith::DivUIOp>(l, i, index(2)),
                    j = b.create<arith::RemUIOp>(l, i, index(2));
              Value pos =
                  choose(b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                                 j, index(0)),
                         get(first, {c[0], g}), get(second, {c[0], g}));
              Value k = b.create<arith::AddIOp>(
                  l, b.create<arith::MulIOp>(l, g, index(4)), pos);
              Value x = get(a(0), {c[0], i}), y = get(a(2), {k, c[1]});
              auto widen = [&](Value x) -> Value {
                if (x.getType() == t)
                  return x;
                if (!isa<FloatType>(x.getType()) ||
                    x.getType().getIntOrFloatBitWidth() >=
                        t.getIntOrFloatBitWidth())
                  return error(v, "unsupported sparse product type");
                return b.create<arith::ExtFOp>(l, t, x);
              };
              auto mul = b.create<arith::MulFOp>(l, widen(x), widen(y));
              auto add = b.create<arith::AddFOp>(l, carry[0], mul);
              // As for a dense contraction, copy the local permission to
              // both SSA operations. A sparse position list is still
              // consumed in storage order. Never grant reassociation here.
              auto mode = op->getAttr("denormal-fp-math");
              if (mode) {
                mul->setAttr("denormal-fp-math", mode);
                add->setAttr("denormal-fp-math", mode);
              }
              using FM = arith::FastMathFlags;
              if (fn->getAttrOfType<StringAttr>("kir.fp_contract") == "on" &&
                  !fn->hasAttr("kir.strict_numerics") && !mode &&
                  (!op->hasAttr("fastmath") || hasFastMath(op, FM::contract)) &&
                  x.getType().isF16() && y.getType().isF16() && t.isF32()) {
                // A binary16 product fits binary32 exactly, including the
                // smallest subnormal product. No rounded term is lost.
                auto flags = arith::FastMathFlagsAttr::get(b.getContext(), FM::contract);
                mul.setFastmathAttr(flags);
                add.setFastmathAttr(flags);
              }
              b.create<scf::YieldOp>(l, add.getResult());
            })
        .getResult(0);
  }

  Value projectKeyFold(Value v, ArrayRef<Value> c) {
    auto *op = v.getDefiningOp();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    auto keys = a(0);
    Value val = get(a(4), {});
    Coords at;
    std::function<Value(int, Value)> reduce = [&](int d,
                                                  Value carry) -> Value {
      if (d == rank(keys)) {
        Value key = get(keys, at);
        if (!key.getType().isIndex())
          key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
        Value selected =
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, key, c[0]);
        selected = b.create<arith::AndIOp>(loc, selected,
                                           get(a(3), broadcast(a(3), at)));
        auto &bb = op->getRegion(0).front();
        env[bb.getArgument(0)] = {carry, {}};
        env[bb.getArgument(1)] = {get(a(1), broadcast(a(1), at)), {}};
        auto next = get(bb.back().getOperand(0), {});
        env.erase(bb.getArgument(0));
        env.erase(bb.getArgument(1));
        return choose(selected, next, carry);
      }
      Block *parent = b.getInsertionBlock();
      return b
          .create<scf::ForOp>(
              loc, index(0), extent(keys, d), index(1), ValueRange{carry},
              [&](OpBuilder &nested, Location l, Value i, ValueRange state) {
                OpBuilder::InsertionGuard guard(b);
                enter(nested, parent);
                at.push_back(i);
                auto r = reduce(d + 1, state.front());
                at.pop_back();
                b.create<scf::YieldOp>(l, r);
              })
          .getResult(0);
    };
    return reduce(0, val);
  }

  Value projectInsertSlice(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    auto s = v.getDefiningOp<tensor::InsertSliceOp>();
    Coords local;
    Value inside = b.create<arith::ConstantIntOp>(loc, 1, 1);
    for (auto [i, x] : llvm::enumerate(c)) {
      if (!isConstantIntValue(s.getMixedStrides()[i], 1))
        return error(v, "non-unit panel insertion stride");
      Value offset = folded(s.getMixedOffsets()[i]),
            size = folded(s.getMixedSizes()[i]);
      Value delta = b.createOrFold<arith::SubIOp>(loc, x, offset);
      Value valid = b.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ult, delta, size);
      inside = b.createOrFold<arith::AndIOp>(loc, inside, valid);
      local.push_back(delta);
    }
    auto arm = [&](OpBuilder &at, Location l, Value source,
                   ArrayRef<Value> indices) {
      OpBuilder::InsertionGuard guard(b);
      enter(at, enclosing);
      b.create<scf::YieldOp>(l, get(source, indices));
    };
    return b
        .create<scf::IfOp>(
            loc, inside,
            [&](OpBuilder &at, Location l) {
              arm(at, l, s.getSource(), local);
            },
            [&](OpBuilder &at, Location l) { arm(at, l, s.getDest(), c); })
        .getResult(0);
  }

  Value projectWhile(Value v, ArrayRef<Value>) {
    auto loop = v.getDefiningOp<scf::WhileOp>();
    auto out = whileState(loop, {});
    if (failed(out))
      return error(v, "invalid while state projection");
    return (*out)[cast<OpResult>(v).getResultNumber()];
  }

  Value projectJoin(Value v, ArrayRef<Value> coords) {
    Operation *op = v.getDefiningOp();
    unsigned axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
    // Independent owner lanes may select different source views. For
    // nonempty static full reads, the zero index is a safe address for
    // each inactive lane. Keep the selection visible to vector formation.
    if (llvm::all_of(op->getOperands(), [&](Value part) {
          auto load = part.getDefiningOp<view_load>();
          auto ty = cast<RankedTensorType>(part.getType());
          return load && load->getNumOperands() == 1 &&
                 llvm::all_of(load.getLayout(), [](char c) { return c == 'a'; }) &&
                 ty.getDimSize(axis) > 0;
        })) {
      Coords at(coords.begin(), coords.end());
      Value pos = coords[axis], value;
      for (Value part : op->getOperands()) {
        Value length = extent(part, axis);
        Value take = b.createOrFold<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ult, pos, length);
        at[axis] = choose(take, pos, index(0));
        Value loaded = get(part, at);
        value = value ? choose(take, loaded, value) : loaded;
        pos = b.createOrFold<arith::SubIOp>(loc, pos, length);
      }
      return value;
    }
    // Project the selected branch only. Eagerly reading both operands would
    // create out-of-bounds accesses on every nonempty concatenation.
    std::function<Value(unsigned, Value)> part = [&](unsigned i,
                                                     Value pos) -> Value {
      Value input = op->getOperand(i);
      auto read = [&]() {
        Coords at(coords.begin(), coords.end());
        at[axis] = pos;
        return get(input, at);
      };
      if (i + 1 == op->getNumOperands())
        return read();
      Value stop = extent(input, axis);
      auto next = [&]() {
        return part(i + 1, b.createOrFold<arith::SubIOp>(loc, pos, stop));
      };
      Value take = b.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ult, pos, stop);
      APInt flag;
      if (matchPattern(take, m_ConstantInt(&flag)))
        return flag.isZero() ? next() : read();
      auto *enclosing = b.getInsertionBlock();
      auto emit = [&](OpBuilder &nested, Location l, auto &selected) {
        OpBuilder::InsertionGuard guard(b);
        enter(nested, enclosing);
        b.create<scf::YieldOp>(l, selected());
      };
      return b.create<scf::IfOp>(
          loc, take,
          [&](OpBuilder &at, Location l) { emit(at, l, read); },
          [&](OpBuilder &at, Location l) { emit(at, l, next); }).getResult(0);
    };
    return part(0, coords[axis]);
  }

  Value projectIf(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    auto branch = v.getDefiningOp<scf::IfOp>();
    Value test = get(branch.getCondition(), {});
    auto slot = cast<OpResult>(v).getResultNumber();
    APInt condition;
    if (matchPattern(test, m_ConstantInt(&condition)))
      return get((condition.isZero() ? branch.elseYield() : branch.thenYield())
                     .getOperand(slot), c);
    auto arm = [&](bool yes, OpBuilder &at, Location l) {
      OpBuilder::InsertionGuard guard(b);
      enter(at, enclosing);
      b.create<scf::YieldOp>(
          l, get((yes ? branch.thenYield() : branch.elseYield())
                     .getOperand(slot),
                 c));
    };
    return b
        .create<scf::IfOp>(
            loc, test, [&](OpBuilder &at, Location l) { arm(true, at, l); },
            [&](OpBuilder &at, Location l) { arm(false, at, l); })
        .getResult(0);
  }

  Value projectFold(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    auto *op = v.getDefiningOp();
    StringRef n = op->getName().getStringRef();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    bool scan = n == "kir.scan";
    if (!scan)
      if (auto result = memberDot(*op, c))
        return result;
    int k = op->getAttrOfType<IntegerAttr>("axis").getInt();
    Value init = get(a(1), {});
    Value stop = extent(a(0), k);
    bool reverse = false;
    Value first = index(0);
    if (scan) {
      reverse = op->getAttrOfType<BoolAttr>("reverse").getValue();
      bool inclusive = op->getAttrOfType<BoolAttr>("inclusive").getValue();
      Value bound = b.createOrFold<arith::AddIOp>(
          loc, c[k], index(inclusive != reverse));
      if (reverse)
        first = bound;
      else
        stop = bound;
    }
    auto loop = b.create<scf::ForOp>(
        loc, first, stop, index(1), ValueRange{init},
        [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, enclosing);
          Coords indices(c);
          if (scan) {
            indices[k] =
                reverse
                    ? b.createOrFold<arith::SubIOp>(
                          l, b.createOrFold<arith::SubIOp>(l, stop, index(1)),
                          b.createOrFold<arith::SubIOp>(l, i, first))
                    : i;
          } else
            indices.insert(indices.begin() + k, i);
          auto &region = op->getRegion(0).front();
          env[region.getArgument(0)] = {carry.front(), {}};
          // A reduction visits exactly [0, stop). Record that fact while
          // projecting its inputs, just as for explicit owner loops. A scan
          // has a potentially different first index and direction.
          if (!scan)
            if (auto bound = getConstantIntValue(stop); bound && *bound > 0)
              inductionLimits[i] = *bound;
          env[region.getArgument(1)] = {get(a(0), indices), {}};
          inductionLimits.erase(i);
          Value next = get(region.back().getOperand(0), {});
          env.erase(region.getArgument(0));
          env.erase(region.getArgument(1));
          b.create<scf::YieldOp>(l, next);
        });
    if (scan) {
      loop->setAttr("kir.sequential_state", b.getUnitAttr());
      if (!reverse && op->getAttrOfType<BoolAttr>("inclusive").getValue())
        loop->setAttr("kir.inclusive_scan", b.getUnitAttr());
    }
    if (dialect == "block" && residentMembers && permitsInterleavedReduction(fn, op))
      if (auto code = propagatingExtreme(op, k); !code.empty())
        loop->setAttr("kir.propagating_max", b.getBoolAttr(code == "maximum"));
    Type accum = loop.getResult(0).getType();
    if ((dialect == "cpu" || residentMembers) && permitsInterleavedReduction(fn, op) &&
        (accum.isF32() || (dialect == "block" && accum.isF64()))) {
      auto *yield = loop.getBody()->getTerminator();
      auto *combine = yield->getOperand(0).getDefiningOp();
      auto iter = loop.getRegionIterArgs()[0];
      if (combine && combine->getName().getStringRef() == "kir.map" &&
          combine->getOperand(0) == iter && iter.hasOneUse() &&
          combine->hasOneUse()) {
        auto code = combine->getAttrOfType<StringAttr>("opcode").getValue();
        auto flags =
            combine->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        if ((code == "add" ||
             (accum.isF32() && (code == "maximum_num" || code == "minimum_num"))) &&
            permitsReassociatedCombine(combine)) {
          OpBuilder at(combine);
          auto loc = combine->getLoc();
          auto x = combine->getOperand(0), y = combine->getOperand(1);
          auto fm = flags ? flags.getValue() : arith::FastMathFlags::reassoc;
          Operation *replacement;
          if (code == "add")
            replacement = at.create<arith::AddFOp>(loc, x, y, fm);
          else if (code == "maximum_num")
            replacement = at.create<arith::MaxNumFOp>(loc, x, y, fm);
          else
            replacement = at.create<arith::MinNumFOp>(loc, x, y, fm);
          if (auto denorm = combine->getAttr("denormal-fp-math"))
            replacement->setAttr("denormal-fp-math", denorm);
          combine->replaceAllUsesWith(replacement);
          combine->erase();
          loop->setAttr("kir.reduce_fold", at.getUnitAttr());
        }
      }
    }
    return loop.getResult(0);
  }

  std::pair<Value, Coords> projectTensorExtract(Value v, ArrayRef<Value>) {
    auto extract = v.getDefiningOp<tensor::ExtractOp>();
    Coords indices;
    for (auto x : extract.getIndices())
      indices.push_back(get(x, {}));
    return {extract.getTensor(), std::move(indices)};
  }

  std::pair<Value, Coords> projectReshape(Value v, ArrayRef<Value> c) {
    auto input = v.getDefiningOp()->getOperand(0);
    Coords src(rank(input));
    // Equal contiguous products preserve an independent index boundary.
    // In [a,b,c,d] -> [a*b,c*d], unflattening the second coordinate
    // must not introduce a dependency on the first. Dynamic or overflowing
    // products keep the original linearization of the remaining suffix.
    unsigned first = 0, start = 0;
    auto project = [&](unsigned end, unsigned stop) {
      Value linear = start == stop ? index(0) : c[start];
      for (unsigned d = start + 1; d < stop; ++d)
        linear = b.createOrFold<arith::AddIOp>(
            loc, b.createOrFold<arith::MulIOp>(loc, linear, extent(v, d)), c[d]);
      for (unsigned d = end; d-- > first;) {
        if (d == first) {
          src[d] = linear;
          break;
        }
        auto n = extent(input, d);
        src[d] = b.createOrFold<arith::RemUIOp>(loc, linear, n);
        linear = b.createOrFold<arith::DivUIOp>(loc, linear, n);
      }
      first = end;
      start = stop;
    };
    int64_t lhs = 1, rhs = 1;
    unsigned i = 0, j = 0;
    while (i < src.size() && j < c.size()) {
      bool extendInput = lhs < rhs || (lhs == rhs && i == first);
      auto size = getConstantIntValue(extendInput ? extent(input, i++) : extent(v, j++));
      int64_t &product = extendInput ? lhs : rhs;
      if (!size || *size < 1 || __builtin_mul_overflow(product, *size, &product))
        break;
      if (lhs == rhs && i > first && j > start && i < src.size() && j < c.size()) {
        project(i, j);
        lhs = rhs = 1;
      }
    }
    project(src.size(), c.size());
    return {input, std::move(src)};
  }

  std::pair<Value, Coords> projectTranspose(Value v, ArrayRef<Value> c) {
    auto *op = v.getDefiningOp();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    Coords inner(c.size());
    for (auto [i, axis] : llvm::enumerate(axes(op, "axes")))
      inner[axis] = c[i];
    return {a(0), std::move(inner)};
  }

  std::pair<Value, Coords> projectExtractSlice(Value v, ArrayRef<Value> c) {
    auto s = v.getDefiningOp<tensor::ExtractSliceOp>();
    Coords src;
    for (auto [i, x] : llvm::enumerate(c))
      src.push_back(b.createOrFold<arith::AddIOp>(
          loc, folded(s.getMixedOffsets()[i]),
          b.createOrFold<arith::MulIOp>(loc, x,
                                        folded(s.getMixedStrides()[i]))));
    return {s.getSource(), std::move(src)};
  }

  Value projectIndices(Value v, ArrayRef<Value> c) {
    return coordinate(v.getDefiningOp<Indices>().getDomain(), c.front());
  }
  Value projectDomainSize(Value v, ArrayRef<Value>) {
    return length(v.getDefiningOp<DomainSize>().getDomain());
  }
  Value projectAxisIndices(Value v, ArrayRef<Value> c) {
    return c[v.getDefiningOp<AxisIndices>().getAxis()];
  }
  Value projectScaledContract(Value v, ArrayRef<Value> c) {
    return scaledProduct(*v.getDefiningOp(), c);
  }
  Value projectContract(Value v, ArrayRef<Value> c) {
    return contract(*v.getDefiningOp(), c);
  }
  Value projectEmpty(Value v, ArrayRef<Value>) {
    return b.create<arith::ConstantOp>(loc, b.getZeroAttr(getElementTypeOrSelf(v)));
  }
  Value projectTensorDim(Value v, ArrayRef<Value>) {
    auto dim = v.getDefiningOp<tensor::DimOp>();
    return extent(dim.getSource(), *dim.getConstantIndex());
  }
  std::pair<Value, Coords> projectFull(Value v, ArrayRef<Value>) {
    return {v.getDefiningOp<full>().getInputs().front(), {}};
  }
  std::pair<Value, Coords> projectBroadcast(Value v, ArrayRef<Value> c) {
    auto input = v.getDefiningOp<kir::broadcast>().getInputs().front();
    return {input, broadcast(input, c)};
  }
  std::pair<Value, Coords> projectSlice(Value v, ArrayRef<Value> c) {
    auto op = v.getDefiningOp<slice>();
    return {op.getBase(), address(op, c, 1)};
  }

  // Round binary32 directly to the target grid, ties to even. The bias for
  // subnormals has one binary32 ulp equal to the smallest target subnormal.
  Value packFloat8(Value x, Type format) {
    bool finiteOnly = isa<Float8E4M3FNType>(format);
    int mb = finiteOnly ? 3 : 2, bias8 = finiteOnly ? 7 : 15;
    int shift = 23 - mb, maxFinite = finiteOnly ? 126 : 123;
    auto word = [&](int32_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 32);
    };
    auto bits = [&](Value f) -> Value {
      return b.create<arith::BitcastOp>(loc, b.getI32Type(), f);
    };
    Value raw = bits(x);
    Value mag = b.create<arith::AndIOp>(loc, raw, word(0x7fffffff));
    Value sign = b.create<arith::AndIOp>(
        loc, b.create<arith::ShRUIOp>(loc, raw, word(24)), word(128));
    Value lsb = b.create<arith::AndIOp>(
        loc, b.create<arith::ShRUIOp>(loc, mag, word(shift)), word(1));
    Value rounded = b.create<arith::AddIOp>(
        loc, b.create<arith::AddIOp>(loc, mag, word((1 << (shift - 1)) - 1)), lsb);
    Value normal = b.create<arith::SubIOp>(
        loc, b.create<arith::ShRUIOp>(loc, rounded, word(shift)), word((127 - bias8) << mb));
    float offset = std::ldexp(1.f, 24 - bias8 - mb);
    Value bias = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(offset));
    Value magnitude = b.create<arith::BitcastOp>(loc, b.getF32Type(), mag);
    Value sub = b.create<arith::SubIOp>(
        loc, bits(b.create<arith::AddFOp>(loc, magnitude, bias)), bits(bias));
    auto small = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, mag, word((128 - bias8) << 23));
    auto overflow = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, normal, word(maxFinite));
    Value code = choose(small, sub, choose(overflow, word(maxFinite + 1), normal));
    if (!finiteOnly) {
      auto nan = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, mag, word(0x7f800000));
      code = choose(nan, word(127), code);
    }
    return b.create<arith::TruncIOp>(loc, b.getI8Type(), b.create<arith::OrIOp>(loc, sign, code));
  }

  Value storeElement(Value dst, Value value, ArrayRef<Value> coords) {
    auto convert = value.getDefiningOp<Map>();
    if (convert && convert.getOpcode() == "cast" && !convert->hasAttr("saturate") &&
        getElementTypeOrSelf(dst).isInteger(8) &&
        isa<Float8E4M3FNType, Float8E5M2Type>(getElementTypeOrSelf(value)) &&
        getElementTypeOrSelf(convert->getOperand(0)).isF32()) {
      Value input = convert->getOperand(0);
      return packFloat8(get(input, broadcast(input, coords)), getElementTypeOrSelf(value));
    }
    return get(value, broadcast(value, coords));
  }

  Value scalarArithmetic(Value v, ArrayRef<Value> args) {
    auto *op = v.getDefiningOp();
    Type t = getElementTypeOrSelf(v);
    if (auto map = dyn_cast<Map>(op); map && map.getOpcode() == "cast" &&
        !map->hasAttr("saturate")) {
      if (isa<Float8E4M3FNType, Float8E5M2Type>(t) && args[0].getType().isF32())
        return packFloat8(args[0], t);
      Type src = getElementTypeOrSelf(op->getOperand(0));
      if (isa<Float8E4M3FNType, Float8E5M2Type>(src) && t.isF32() && args[0].getType().isInteger(8))
        return expandPackedFloat(b.create<arith::ExtUIOp>(loc, b.getI32Type(), args[0]),
                                 isa<Float8E4M3FNType>(src) ? 3 : 2);
    }
    if (isa<Map>(op))
      if (auto v = integerMap(b, op, args))
        return v;
    if (isa<Map>(op) && isa<FloatType>(args.front().getType())) {
      auto code = op->getAttrOfType<StringAttr>("opcode");
      APFloat literal(0.f);
      if (matchPattern(args.front(), m_ConstantFloat(&literal))) {
        if (code == "isnan")
          return b.create<arith::ConstantIntOp>(loc, literal.isNaN(), 1);
        if (literal.isInfinity() && ((code == "gt" && literal.isNegative()) ||
                                     (code == "lt" && !literal.isNegative())))
          return b.create<arith::ConstantIntOp>(loc, 0, 1);
      }
    }
    if (isa<Map>(op) && (args.front().getType().isIndex() ||
                         args.front().getType().isInteger(1))) {
      auto k = op->getAttrOfType<StringAttr>("opcode").getValue();
      if (k == "select")
        return choose(args[0], args[1], args[2]);
      if (auto value = projectIndex(b, loc, k, t, args, nonnegative)) {
        if (t.isIndex() && k == "add" && withinLocalExtent(value, INT32_MAX))
          nonnegative.insert(value);
        return value;
      }
    }
    if (isa<Map>(op) && t.isUnsignedInteger())
      t = b.getIntegerType(t.getIntOrFloatBitWidth());
    if (isa<Map>(op) &&
        op->getAttrOfType<StringAttr>("opcode") == "bitcast" &&
        args[0].getType() == t)
      return args[0];
    SmallVector<Value> folded;
    Operation *created;
    if (isa<Map>(op)) {
      created = b.create<Map>(loc, TypeRange{t}, args, op->getAttrs());
    } else {
      created = op->clone();
      created->setLoc(loc);
      created->setOperands(args);
      created->getResult(0).setType(t);
      b.insert(created);
    }
    if (succeeded(b.tryFold(created, folded)) && !folded.empty()) {
      created->erase();
      return folded.front();
    }
    return created->getResult(0);
  }
};

// A temporary materialization connects the aggregate and its coordinates to
// a scalar consumer. Its final operands are projections already requested
// by the selected rule. Resolve those dependencies before their users so
// coordinate calculation and guarded reads keep their original order.
using ProjectionOp = UnrealizedConversionCastOp;

Value projectionSource(ProjectionOp request) { return request.getInputs().front(); }

ValueRange projectionCoordinates(ProjectionOp request) {
  return request.getInputs().slice(1, rank(projectionSource(request)));
}

ValueRange projectedOperands(ProjectionOp request) {
  return request.getInputs().drop_front(1 + rank(projectionSource(request)));
}

template <typename Op, auto Lower>
struct ProjectProducer : OpRewritePattern<ProjectionOp> {
  explicit ProjectProducer(Element &element)
      : OpRewritePattern(element.b.getContext()), element(element) {}

  LogicalResult matchAndRewrite(ProjectionOp request,
                                PatternRewriter &rw) const override {
    Value source = projectionSource(request);
    if (!source.getDefiningOp<Op>())
      return failure();
    Coords coordinates = llvm::to_vector(projectionCoordinates(request));
    rw.replaceOp(request, (element.*Lower)(source, coordinates));
    return success();
  }

  Element &element;
};

template <typename Op, auto Transfer>
struct TransferProjection : OpRewritePattern<ProjectionOp> {
  explicit TransferProjection(Element &element)
      : OpRewritePattern(element.b.getContext()), element(element) {}

  LogicalResult matchAndRewrite(ProjectionOp request,
                                PatternRewriter &rw) const override {
    Value source = projectionSource(request);
    if (!source.getDefiningOp<Op>())
      return failure();
    if (auto operands = projectedOperands(request); !operands.empty()) {
      rw.replaceOp(request, operands.front());
      return success();
    }
    Coords coordinates = llvm::to_vector(projectionCoordinates(request));
    auto [input, at] = (element.*Transfer)(source, coordinates);
    Value projected = element.requestProjection(input, at, rw);
    rw.modifyOpInPlace(request, [&] {
      request->insertOperands(request->getNumOperands(), projected);
    });
    return success();
  }

  Element &element;
};

// An observed result keeps only the state reached through the loop's SSA
// yields. An LSE result, for example, needs no value-channel coordinate.
SmallVector<unsigned> liveCarriedValues(scf::ForOp loop, unsigned result) {
  llvm::SmallDenseSet<unsigned> live{result};
  llvm::SmallDenseSet<Value> seen;
  auto yield = loop.getBody()->getTerminator()->getOperands();
  SmallVector<Value> work{yield[result]};
  while (!work.empty()) {
    Value value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (arg.getOwner() == loop.getBody() && arg.getArgNumber()) {
        unsigned slot = arg.getArgNumber() - 1;
        if (live.insert(slot).second)
          work.push_back(yield[slot]);
      }
      continue;
    }
    auto *def = value.getDefiningOp();
    if (!loop->isAncestor(def))
      continue;
    llvm::append_range(work, def->getOperands());
    for (auto &region : def->getRegions())
      for (auto &block : region)
        llvm::append_range(work, block.getTerminator()->getOperands());
  }
  SmallVector<unsigned> slots(live.begin(), live.end());
  llvm::sort(slots);
  return slots;
}

struct ProjectForResult : OpRewritePattern<ProjectionOp> {
  explicit ProjectForResult(Element &element)
      : OpRewritePattern(element.b.getContext()), element(element) {}

  LogicalResult matchAndRewrite(ProjectionOp request,
                                PatternRewriter &rw) const override {
    Value source = projectionSource(request);
    auto loop = source.getDefiningOp<scf::ForOp>();
    if (!loop)
      return failure();
    unsigned result = cast<OpResult>(source).getResultNumber();
    auto live = liveCarriedValues(loop, result);
    auto args = projectedOperands(request);
    Coords coords = llvm::to_vector(projectionCoordinates(request));
    unsigned slot = args.size();
    if (slot == live.size() + 3) {
      rw.replaceOp(request, element.projectFor(loop, result, coords, live, args));
      return success();
    }

    Value input;
    if (slot < live.size()) {
      input = loop.getInitArgs()[live[slot]];
      if (rank(input) > int(coords.size())) {
        rw.replaceOp(request, element.error(source, "incompatible panel state projection"));
        return success();
      }
    } else {
      input = loop->getOperand(slot - live.size());
    }
    Value projected = element.requestProjection(
        input, ArrayRef<Value>(coords).take_front(rank(input)), rw);
    rw.modifyOpInPlace(request, [&] {
      request->insertOperands(request->getNumOperands(), projected);
    });
    return success();
  }

  Element &element;
};

struct ProjectArithmetic : OpRewritePattern<ProjectionOp> {
  explicit ProjectArithmetic(Element &element)
      : OpRewritePattern(element.b.getContext(), PatternBenefit(0)), element(element) {}

  LogicalResult matchAndRewrite(ProjectionOp request,
                                PatternRewriter &rw) const override {
    Value source = projectionSource(request);
    auto *op = source.getDefiningOp();
    if (!isa<Map>(op) && op->getName().getDialectNamespace() != "arith")
      return failure();
    Coords args = llvm::to_vector(projectedOperands(request));
    if (args.size() == op->getNumOperands()) {
      rw.replaceOp(request, element.scalarArithmetic(source, args));
      return success();
    }
    Coords coordinates = llvm::to_vector(projectionCoordinates(request));
    Value input = op->getOperand(args.size());
    Value projected = element.requestProjection(input, element.broadcast(input, coordinates), rw);
    rw.modifyOpInPlace(request, [&] {
      request->insertOperands(request->getNumOperands(), projected);
    });
    return success();
  }

  Element &element;
};

void Element::registerProjectionRules() {
  RewritePatternSet patterns(b.getContext());
  patterns.add<ProjectProducer<Constant, &Element::projectConstant>,
               ProjectProducer<arith::ConstantOp, &Element::projectConstant>,
               ProjectProducer<Extent, &Element::projectExtent>,
               ProjectProducer<Project, &Element::projectField>,
               ProjectProducer<buffer_load, &Element::projectBufferLoad>,
               ProjectProducer<view_load, &Element::projectViewLoad>,
               ProjectProducer<Gather, &Element::projectGather>,
               ProjectProducer<TensorGather, &Element::projectGather>,
               ProjectProducer<Coordinate, &Element::projectCoordinate>,
               ProjectProducer<DomainSize, &Element::projectDomainSize>,
               ProjectProducer<Indices, &Element::projectIndices>,
               ProjectProducer<AxisIndices, &Element::projectAxisIndices>,
               ProjectProducer<random_bits, &Element::projectPhilox>,
               ProjectProducer<philox_uniform, &Element::projectPhilox>,
               ProjectProducer<tensor_scaled_contract, &Element::projectScaledContract>,
               ProjectProducer<sparse_contract, &Element::projectSparseContract>,
               ProjectProducer<tensor_contract, &Element::projectContract>,
               ProjectProducer<reduce_by_key, &Element::projectKeyFold>,
               ProjectProducer<reduce, &Element::projectFold>,
               ProjectProducer<scan, &Element::projectFold>,
               ProjectProducer<tensor::DimOp, &Element::projectTensorDim>,
               ProjectProducer<tensor::EmptyOp, &Element::projectEmpty>,
               ProjectProducer<tensor::InsertSliceOp, &Element::projectInsertSlice>,
               ProjectProducer<scf::WhileOp, &Element::projectWhile>,
               ProjectProducer<scf::IfOp, &Element::projectIf>,
               ProjectProducer<kir::join, &Element::projectJoin>,
               ProjectForResult,
               TransferProjection<full, &Element::projectFull>,
               TransferProjection<kir::broadcast, &Element::projectBroadcast>,
               TransferProjection<slice, &Element::projectSlice>,
               TransferProjection<reshape, &Element::projectReshape>,
               TransferProjection<transpose, &Element::projectTranspose>,
               TransferProjection<tensor::ExtractOp, &Element::projectTensorExtract>,
               TransferProjection<tensor::ExtractSliceOp, &Element::projectExtractSlice>,
               ProjectArithmetic>(*this);
  projectionRules.emplace(std::move(patterns));
  applyProjections = std::make_unique<PatternApplicator>(*projectionRules);
  applyProjections->applyDefaultCostModel();
}

Value Element::requestProjection(Value v, ArrayRef<Value> coords, PatternRewriter &rw) {
  if (rank(v) != int(coords.size()))
    return error(v, "panel rank and access coordinates disagree");
  if (auto row = published.find(v); row != published.end())
    return b.create<memref::LoadOp>(loc, row->second.view,
                                    ValueRange{row->second.owner, coords.front()});
  auto *block = b.getInsertionBlock();
  for (Block *scope = block; scope; scope = parent.lookup(scope)) {
    auto it = cache.find(key(scope, v, coords));
    if (it != cache.end())
      return it->second;
  }
  if (auto bound = lookupState(v, coords)) {
    cache[key(block, v, coords)] = bound;
    return bound;
  }
  Coords inputs{v};
  llvm::append_range(inputs, coords);
  return rw.create<ProjectionOp>(loc, TypeRange{getElementTypeOrSelf(v)}, inputs)
      .getResult(0);
}

Value Element::get(Value v, ArrayRef<Value> coords) {
  struct Worklist : RewriterBase::Listener {
    SmallVector<ProjectionOp> pending;
    Value result;
    void notifyOperationInserted(Operation *op, OpBuilder::InsertPoint) override {
      pending.push_back(cast<ProjectionOp>(op));
    }
    void notifyOperationReplaced(Operation *, ValueRange values) override {
      result = values.front();
    }
  } work;
  PatternRewriter rw(b.getContext());
  rw.setListener(&work);
  rw.restoreInsertionPoint(b.saveInsertionPoint());
  Value result = requestProjection(v, coords, rw);
  if (work.pending.empty())
    return result;
  if (!applyProjections)
    registerProjectionRules();
  OpBuilder::InsertionGuard guard(b);
  while (!work.pending.empty()) {
    auto request = work.pending.back();
    auto cacheKey = key(request->getBlock(), projectionSource(request),
                        llvm::to_vector(projectionCoordinates(request)));
    b.setInsertionPoint(request);
    rw.setInsertionPoint(request);
    work.result = {};
    if (failed(applyProjections->matchAndRewrite(request, rw)))
      rw.replaceOp(request, error(projectionSource(request),
                                  "unsupported elemental panel operation"));
    if (work.result) {
      work.pending.pop_back();
      result = cache[std::move(cacheKey)] = work.result;
    }
  }
  return result;
}

// Transfer the source time loop's SSA body only if the member state can
// remain whole and each scalar publication observes that same iteration.
view_store laneCarryPublication(scf::ForOp loop, const CallFacts *facts,
                                 int64_t residentMembers, bool finalOnly) {
  if (loop.getNumResults() != 1 || !loop.getResult(0).hasOneUse())
    return {};
  auto publication = dyn_cast<view_store>(*loop.getResult(0).getUsers().begin());
  auto init = loop.getInitArgs().front().getDefiningOp<full>();
  if (!init || init.getInputs().size() != 2 || !publication ||
      publication->getBlock() != loop->getBlock() ||
      publication.getValue() != loop.getResult(0))
    return {};
  auto layout = publication.getLayout();
  if (layout.count('a') != 1 || layout.find_first_not_of("ia") != StringRef::npos)
    return {};
  unsigned axis = layout.find('a');
  Value dest = publication.getBase();
  auto extent = boundExtent(dest, axis, facts);
  // A final-only fold can keep its member axis intact through the ordered
  // loop. No intermediate publication or cross-member reduction is needed.
  if (finalOnly &&
      (axis + 1 != layout.size() || !loop->isBeforeInBlock(publication) ||
       !disjointDestination(loop->getParentOfType<func::FuncOp>(), dest, facts)))
    return {};
  if (!extent || *extent < 2 || *extent > residentMembers ||
      !getElementTypeOrSelf(dest).isF32() ||
      !matchesExtent(init.getInputs()[1], dest, axis, facts) ||
      !init.getInputs()[0].getType().isF32())
    return {};

  auto &body = *loop.getBody();
  auto member = [&](Value v) {
    return rank(v) && v.getParentBlock() == &body;
  };
  bool publishes = false;
  for (Operation &op : body.without_terminator()) {
    if (auto store = dyn_cast<view_store>(op)) {
      if (finalOnly || store.getLayout().find_first_not_of("i") != StringRef::npos ||
          rank(store.getValue()) ||
          store.getValue().getType() != getElementTypeOrSelf(store.getBase()))
        return {};
      publishes = true;
      continue;
    }
    if (op.getNumResults() != 1)
      return {};
    Value v = op.getResult(0);
    if (finalOnly) {
      if (auto read = dyn_cast<view_load>(op); read && read.getBase() == dest)
        return {};
      if (isa<reduce>(op) || (rank(v) && !getElementTypeOrSelf(v).isF32()))
        return {};
    }
    if (auto fold = dyn_cast<reduce>(op)) {
      auto &combine = fold.getCombine().front();
      auto seed = fold.getInputs()[1].getDefiningOp<Constant>();
      auto zero = seed ? dyn_cast<FloatAttr>(seed.getValue()) : FloatAttr{};
      if (!member(fold.getInputs()[0]) || !v.getType().isF32() || !zero ||
          !zero.getValue().isPosZero() || combine.getNumArguments() != 2)
        return {};
      SmallVector<Operation *> combiners;
      Value term = matchReduction(combine.getArguments().take_front(1), 0, combiners);
      if (term != combine.getArgument(1) || combiners.size() != 1)
        return {};
      auto add = dyn_cast<Map>(combiners.front());
      if (!add || add.getOpcode() != "add" ||
          add.getInputs().front() != combine.getArgument(0) ||
          add->hasAttr("denormal-fp-math") ||
          (add->hasAttr("fastmath") && !hasFastMath(add, arith::FastMathFlags::reassoc)) ||
          llvm::any_of(combine.without_terminator(), [&](Operation &other) {
            return &other != add && (other.getNumRegions() || !isPure(&other));
          }))
        return {};
      continue;
    }
    if (!rank(v)) {
      if (!v.getType().isIntOrIndexOrFloat() ||
          !isa<Constant, Extent, Map, view_load>(op) ||
          llvm::any_of(op.getOperands(), member))
        return {};
      continue;
    }
    if (auto load = dyn_cast<view_load>(op)) {
      auto layout = load.getLayout();
      if (layout.count('a') != 1 || layout.find_first_not_of("ia") != StringRef::npos ||
          boundExtent(load.getBase(), layout.find('a'), facts) != extent)
        return {};
      continue;
    }
    auto map = dyn_cast<Map>(op);
    if (!map)
      return {};
    auto type = getElementTypeOrSelf(v);
    auto floatMember = [](Type t) { return t.isF32() || t.isF16() || t.isBF16(); };
    auto inputs = map.getInputs();
    auto code = map.getOpcode();
    if (!floatMember(type) || map->hasAttr("saturate") ||
        (code != "cast" && (!type.isF32() || llvm::any_of(inputs, [&](Value x) {
          return getElementTypeOrSelf(x) != type;
        }))) ||
        !llvm::is_contained(ArrayRef<StringRef>{"cast", "add", "sub", "mul"}, code) ||
        llvm::any_of(inputs, [&](Value x) {
          return !floatMember(getElementTypeOrSelf(x)) || (rank(x) && !member(x));
        }))
      return {};
  }
  return (finalOnly || publishes) && member(body.back().getOperand(0))
             ? publication : view_store{};
}

struct LaneCarryBody {
  Element &element;
  Block &body;
  Value dest;
  unsigned axis;
  Location loc;

  static RankedTensorType type(Type t) {
    return RankedTensorType::get({ShapedType::kDynamic}, t);
  }
  Value splat(Value scalar) {
    return element.b.create<OrderedLaneSplat>(loc, type(scalar.getType()), scalar,
                                              dest, axis);
  }
  Value scalar(Value v) {
    return v.getParentBlock() == &body ? v : element.get(v, {});
  }
  Coords scalars(ValueRange values) {
    return llvm::map_to_vector(values, [&](Value v) { return scalar(v); });
  }

  void lower(Constant constant, PatternRewriter &rw) {
    rw.replaceOp(constant, element.projectConstant(constant.getResult(), {}));
  }
  void lower(Extent extent, PatternRewriter &rw) {
    rw.replaceOp(extent, element.projectExtent(extent.getResult(), {}));
  }
  void lower(view_load load, PatternRewriter &rw) {
    auto coords = scalars(load.getCoordinates());
    auto result = load.getValue();
    if (rank(result)) {
      auto read = rw.create<OrderedSliceRead>(loc, type(getElementTypeOrSelf(result)),
                                               load.getBase(), coords,
                                               load.getLayout().find('a'));
      rw.replaceOp(load, read.getResult());
      return;
    }
    Value value = element.b.create<memref::LoadOp>(element.loc, load.getBase(), coords);
    if (result.getType().isIndex() && !value.getType().isIndex())
      value = element.b.create<arith::IndexCastOp>(element.loc, result.getType(), value);
    rw.replaceOp(load, value);
  }
  void lower(view_store store, PatternRewriter &rw) {
    auto coords = scalars(store.getCoordinates());
    Value value = scalar(store.getValue());
    rw.replaceOpWithNewOp<memref::StoreOp>(store, value, store.getBase(), coords);
  }
  void lower(reduce fold, PatternRewriter &rw) {
    auto *add = fold.getCombine().front().back().getOperand(0).getDefiningOp();
    auto sum = rw.create<OrderedLaneSum>(fold.getLoc(), fold->getResultTypes().front(),
                                         fold.getInputs().front());
    setFastMathFlags(sum, getFastMathFlags(add) | arith::FastMathFlags::reassoc);
    rw.replaceOp(fold, sum.getResult());
  }
  void lower(Map map, PatternRewriter &rw) {
    auto result = map.getValue();
    if (!rank(result)) {
      rw.replaceOp(map, element.scalarArithmetic(result, scalars(map.getInputs())));
      return;
    }
    Coords args = llvm::map_to_vector(map.getInputs(), [&](Value v) {
      return rank(v) ? v : splat(scalar(v));
    });
    auto out = type(getElementTypeOrSelf(result));
    auto code = map.getOpcode();
    if (code == "cast") {
      Value value = args.front();
      if (value.getType() != out) {
        if (!getElementTypeOrSelf(value).isF32())
          value = rw.create<arith::ExtFOp>(map.getLoc(), type(rw.getF32Type()), value);
        if (value.getType() != out)
          value = rw.create<arith::TruncFOp>(map.getLoc(), out, value);
      }
      rw.replaceOp(map, value);
      return;
    }
    Operation *op;
    if (code == "add")
      op = rw.create<arith::AddFOp>(map.getLoc(), out, args[0], args[1]);
    else if (code == "sub")
      op = rw.create<arith::SubFOp>(map.getLoc(), out, args[0], args[1]);
    else
      op = rw.create<arith::MulFOp>(map.getLoc(), out, args[0], args[1]);
    for (StringRef key : {"fastmath", "denormal-fp-math"})
      if (auto attr = map->getAttr(key))
        op->setAttr(key, attr);
    rw.replaceOp(map, op->getResults());
  }
};

template <typename Op>
struct ConvertLaneCarryOp : OpRewritePattern<Op> {
  ConvertLaneCarryOp(MLIRContext *ctx, LaneCarryBody &body)
      : OpRewritePattern<Op>(ctx), body(body) {}
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    body.element.b.setInsertionPoint(op);
    body.lower(op, rw);
    return success();
  }

  LaneCarryBody &body;
};

bool Element::formLaneCarry(scf::ForOp loop) {
  if (!loop || (dialect != "block" && dialect != "cpu") || !residentMembers ||
      fn->hasAttr("kir.strict_numerics"))
    return false;
  auto store = laneCarryPublication(loop, facts, residentMembers, dialect == "cpu");
  if (!store)
    return false;
  auto where = loop.getLoc();
  auto dest = store.getBase();
  unsigned axis = store.getLayout().find('a');
  auto seed = loop.getInitArgs().front().getDefiningOp<full>().getInputs().front();
  Value initial = get(seed, {});
  Value init = b.create<OrderedLaneSplat>(where, LaneCarryBody::type(initial.getType()),
                                          initial, dest, axis);
  auto *outer = b.getInsertionBlock();
  auto carried = b.create<scf::ForOp>(
      where, get(loop.getLowerBound(), {}), get(loop.getUpperBound(), {}),
      get(loop.getStep(), {}), init,
      [&](OpBuilder &at, Location, Value i, ValueRange state) {
        OpBuilder::InsertionGuard guard(b);
        enter(at, outer);
        APInt lower;
        if (matchPattern(get(loop.getLowerBound(), {}), m_ConstantInt(&lower)) &&
            !lower.isNegative())
          nonnegative.insert(i);

        auto &target = *at.getInsertionBlock();
        PatternRewriter rw(b.getContext());
        rw.inlineBlockBefore(loop.getBody(), &target, target.end(),
                             ValueRange{i, state.front()});
        LaneCarryBody conversion{*this, target, dest, axis, where};
        RewritePatternSet patterns(b.getContext());
        patterns.add<ConvertLaneCarryOp<Constant>, ConvertLaneCarryOp<Extent>,
                     ConvertLaneCarryOp<view_load>, ConvertLaneCarryOp<view_store>,
                     ConvertLaneCarryOp<reduce>, ConvertLaneCarryOp<Map>>(
            b.getContext(), conversion);
        FrozenRewritePatternSet frozen(std::move(patterns));
        PatternApplicator apply(frozen);
        apply.applyDefaultCostModel();
        for (auto &op : llvm::make_early_inc_range(target.without_terminator())) {
          rw.setInsertionPoint(&op);
          (void)apply.matchAndRewrite(&op, rw);
        }
      });
  if (dialect == "cpu")
    carried->setAttr("kir.sequential_state", b.getUnitAttr());
  carriedPublications[store] = carried.getResult(0);
  return true;
}

struct FoldOwnerSelect : OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp select,
                                PatternRewriter &rw) const override {
    Value yes = select.getTrueValue();
    Value no = select.getFalseValue();
    Value test = select.getCondition();
    if (getConstantIntValue(test) || yes == no) {
      SmallVector<Value> folded;
      if (succeeded(rw.tryFold(select, folded)) && !folded.empty()) {
        rw.replaceOp(select, folded);
        return success();
      }
    }
    auto eq = test.getDefiningOp<arith::CmpIOp>();
    bool equality = eq && eq.getPredicate() == arith::CmpIPredicate::eq;
    if (equality && ((eq.getLhs() == no && eq.getRhs() == yes) ||
                     (eq.getRhs() == no && eq.getLhs() == yes))) {
      rw.replaceOp(select, no);
      return success();
    }
    if (auto nested = no.getDefiningOp<arith::SelectOp>();
        nested && nested.getCondition() == test && nested.getTrueValue() == yes) {
      rw.replaceOp(select, nested.getResult());
      return success();
    }
    if (!select.getType().isIndex() || !matchPattern(yes, m_Zero()) ||
        !equality)
      return failure();
    auto iv = dyn_cast<BlockArgument>(no);
    auto loop = iv ? dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp())
                   : scf::ForOp{};
    if (!loop || iv != loop.getInductionVar() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return failure();
    if ((eq.getLhs() != loop.getUpperBound() ||
         !matchPattern(eq.getRhs(), m_One())) &&
        (eq.getRhs() != loop.getUpperBound() ||
         !matchPattern(eq.getLhs(), m_One())))
      return failure();
    rw.replaceOp(select, iv);
    return success();
  }
};

struct FoldNegativeOwnerIndex : OpRewritePattern<arith::CmpIOp> {
  FoldNegativeOwnerIndex(MLIRContext *ctx, const CallFacts *facts)
      : OpRewritePattern(ctx), facts(facts) {}

  LogicalResult matchAndRewrite(arith::CmpIOp cmp,
                                PatternRewriter &rw) const override {
    if (!cmp.getLhs().getType().isIndex() ||
        cmp.getPredicate() != arith::CmpIPredicate::slt ||
        !matchPattern(cmp.getRhs(), m_Zero()) ||
        !Element::ownerMaximum(cmp.getLhs(), facts))
      return failure();
    rw.replaceOpWithNewOp<arith::ConstantIntOp>(cmp, 0, 1);
    return success();
  }

  const CallFacts *facts;
};

template <typename Op>
struct FoldOwnerLimit : OpRewritePattern<Op> {
  FoldOwnerLimit(MLIRContext *ctx, const CallFacts *facts)
      : OpRewritePattern<Op>(ctx), facts(facts) {}

  LogicalResult matchAndRewrite(Op limit, PatternRewriter &rw) const override {
    if (!limit.getType().isIndex())
      return failure();
    Value replacement;
    for (unsigned i : {0u, 1u}) {
      auto bound = getConstantIntValue(limit->getOperand(1 - i));
      auto upper = Element::ownerMaximum(limit->getOperand(i), facts);
      if (bound && upper &&
          (std::is_same_v<Op, arith::MinSIOp> ? *upper <= *bound : *bound <= 0))
        replacement = limit->getOperand(i);
    }
    if (!replacement)
      return failure();
    rw.replaceOp(limit, replacement);
    return success();
  }

  const CallFacts *facts;
};

struct PromoteSingleOwnerIteration : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    if (loop.getNumResults() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getUpperBound(), m_One()) ||
        !matchPattern(loop.getStep(), m_One()))
      return failure();
    return loop.promoteIfSingleIteration(rw);
  }
};

struct FoldEmptyOwnerIf : OpRewritePattern<scf::IfOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::IfOp branch,
                                PatternRewriter &rw) const override {
    if (!branch.getNumResults() || !branch.thenBlock() || !branch.elseBlock() ||
        !branch.thenBlock()->without_terminator().empty() ||
        !branch.elseBlock()->without_terminator().empty())
      return failure();
    SmallVector<Value> values;
    for (auto [yes, no] : llvm::zip(branch.thenYield().getOperands(),
                                   branch.elseYield().getOperands()))
      values.push_back(yes == no ? yes : rw.createOrFold<arith::SelectOp>(
                                            branch.getLoc(),
                                            branch.getCondition(), yes, no));
    rw.replaceOp(branch, values);
    return success();
  }
};

struct FoldPackedField : OpRewritePattern<Project> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(Project project,
                                PatternRewriter &rw) const override {
    auto pack = project.getAggregate().getDefiningOp<Pack>();
    if (!pack)
      return failure();
    Value value = field(pack, project.getKey());
    if (!value || value.getType() != project.getType())
      return failure();
    rw.replaceOp(project, value);
    return success();
  }
};

// These pattern groups run at specific points in owner formation. Keep their
// original walk order relative to LICM and CSE.
template <typename Root>
void applyOwnerPatterns(Operation *scope, RewritePatternSet rules) {
  FrozenRewritePatternSet patterns(std::move(rules));
  PatternApplicator apply(patterns);
  apply.applyDefaultCostModel();
  PatternRewriter rw(scope->getContext());
  scope->walk([&](Root root) {
    rw.setInsertionPoint(root);
    (void)apply.matchAndRewrite(root, rw);
  });
}

void foldPanelFields(Operation *scope) {
  RewritePatternSet patterns(scope->getContext());
  patterns.add<FoldPackedField>(scope->getContext());
  applyOwnerPatterns<Project>(scope, std::move(patterns));
  // A region argument can forget static extents. During owner conversion
  // recover the producer, without dropping a cast that asserts a new extent.
  scope->walk([](tensor::CastOp op) {
    auto from = dyn_cast<RankedTensorType>(op.getSource().getType());
    auto to = dyn_cast<RankedTensorType>(op.getType());
    if (!from || !to || from.getRank() != to.getRank() || from.getEncoding() != to.getEncoding())
      return;
    for (int64_t i = 0; i < from.getRank(); ++i)
      if (!to.isDynamicDim(i) && to.getDimSize(i) != from.getDimSize(i))
        return;
    op.getResult().replaceAllUsesWith(op.getSource());
    op.erase();
  });
}

// Adjacent publications can share a loop only when no read observes either
// write and writes to a common view cannot alias across iterations.
struct FuseOwnerPublications : OpRewritePattern<scf::ForOp> {
  FuseOwnerPublications(MLIRContext *ctx, const llvm::json::Array &args)
      : OpRewritePattern(ctx), args(args) {}

  LogicalResult matchAndRewrite(scf::ForOp next,
                                PatternRewriter &rw) const override {
    auto fn = next->getParentOfType<func::FuncOp>();
    auto out = [&](Value v) {
      auto a = dyn_cast<BlockArgument>(v);
      return a && a.getOwner() == &fn.front() &&
             args[a.getArgNumber()].getAsObject()->getString(
                 "direction") == "Out";
    };
    auto publication = [&](scf::ForOp loop) -> memref::StoreOp {
      if (!loop || loop.getNumResults())
        return {};
      memref::StoreOp store;
      for (auto &op : loop.getBody()->without_terminator()) {
        if (auto st = dyn_cast<memref::StoreOp>(op);
            st && !store && out(st.getMemref()))
          store = st;
        else if (auto ld = dyn_cast<memref::LoadOp>(op);
                 ld && !out(ld.getMemref()))
          continue;
        else if (op.getNumRegions() || !isMemoryEffectFree(&op))
          return {};
      }
      return store;
    };
    auto shift = [](Value v, Value iv) -> std::optional<int64_t> {
      if (v == iv)
        return 0;
      auto add = v.getDefiningOp<arith::AddIOp>();
      if (!add)
        return {};
      APInt offset;
      for (unsigned i : {0u, 1u})
        if (add->getOperand(i) == iv &&
            matchPattern(add->getOperand(1 - i), m_ConstantInt(&offset)))
          return offset.getSExtValue();
      return {};
    };
    auto prev = dyn_cast_or_null<scf::ForOp>(next->getPrevNode());
    if (!prev || prev.getLowerBound() != next.getLowerBound() ||
        prev.getUpperBound() != next.getUpperBound() ||
        prev.getStep() != next.getStep())
      return failure();
    auto a = publication(prev), b = publication(next);
    if (!a || !b)
      return failure();
    if (a.getMemref() == b.getMemref()) {
      APInt hi;
      if (!matchPattern(next.getLowerBound(), m_Zero()) ||
          !matchPattern(next.getUpperBound(), m_ConstantInt(&hi)) ||
          hi.isNegative())
        return failure();
      bool disjoint = false;
      for (auto [x, y] : llvm::zip(a.getIndices(), b.getIndices())) {
        auto sx = shift(x, prev.getInductionVar()),
             sy = shift(y, next.getInductionVar());
        if (!sx || !sy || *sx < 0 || *sy < 0 ||
            std::max(*sx, *sy) > INT64_MAX - hi.getSExtValue())
          continue;
        disjoint |= *sx == *sy || std::max(*sx, *sy) - std::min(*sx, *sy) >=
                                      hi.getSExtValue();
      }
      if (!disjoint)
        return failure();
    }
    auto insert = next.getBody()->begin();
    rw.eraseOp(prev.getBody()->getTerminator());
    rw.inlineBlockBefore(prev.getBody(), next.getBody(), insert,
                         ValueRange{next.getInductionVar()});
    rw.moveOpBefore(a, b);
    rw.eraseOp(prev);
    return success();
  }

  const llvm::json::Array &args;
};

struct PanelOwners : PassWrapper<PanelOwners, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PanelOwners)
  std::string dialect;
  std::optional<CallFacts> facts;
  bool integerNarrowCarry;
  int64_t residentMembers;
  int64_t foldMembers;
  bool selectIndexed;
  RecordBuilder recordBuilder;
  bool mappedRowGuards;
  int64_t privateElements;
  int64_t addressableBytes;
  PanelOwners(StringRef d, const CallFacts *f, bool integerNarrowCarry,
              int64_t residentMembers, int64_t foldMembers, bool selectIndexed,
              RecordBuilder recordBuilder, bool mappedRowGuards, int64_t privateElements,
              int64_t addressableBytes)
      : dialect(d), integerNarrowCarry(integerNarrowCarry),
        residentMembers(residentMembers), foldMembers(foldMembers),
        selectIndexed(selectIndexed), recordBuilder(recordBuilder),
        mappedRowGuards(mappedRowGuards), privateElements(privateElements),
        addressableBytes(addressableBytes) {
    if (f)
      facts = *f;
  }

  Block &ownerBody(OpBuilder &b, Location loc, ValueRange views,
                   ArrayRef<int64_t> axes) {
    return b.create<OrderedOwnerSpace>(loc, TypeRange{}, views,
               ArrayRef<NamedAttribute>{b.getNamedAttr("axes", b.getDenseI64ArrayAttr(axes))})
        ->getRegion(0).emplaceBlock();
  }
  void physicalIndices(func::FuncOp fn) {
    Builder b(fn.getContext());
    SmallVector<Type> types;
    for (auto a : fn.getArguments()) {
      auto mem = dyn_cast<MemRefType>(a.getType());
      if (mem && mem.getElementType().isIndex())
        a.setType(mem.clone(mem.getShape(), b.getI64Type()));
      else if (mem &&
               isa<Float8E4M3FNType, Float8E5M2Type>(mem.getElementType()) &&
               llvm::all_of(a.getUsers(), [](Operation *op) {
                 if (isa<view_store, ScatterUnique>(op)) {
                   auto castOp = op->getOperand(isa<view_store>(op) ? 1 : 3).getDefiningOp<Map>();
                   return castOp && castOp.getOpcode() == "cast" &&
                          isa<Float8E4M3FNType, Float8E5M2Type>(getElementTypeOrSelf(castOp.getValue())) &&
                          !castOp->hasAttr("saturate") &&
                          getElementTypeOrSelf(castOp->getOperand(0)).isF32();
                 }
                 return op->getName().getStringRef() == "kir.dim" ||
                        (op->getName().getStringRef() == "kir.view_load" &&
                         llvm::all_of(op->getUsers(), [](Operation *v) {
                           auto floatProduct = [](Operation *use) {
                             return isa<kir::tensor_contract>(use) &&
                                    getElementTypeOrSelf(use->getResult(0)).isF32();
                           };
                           return isa<kir::tensor_scaled_contract>(v) || floatProduct(v) ||
                                  (isa<kir::transpose>(v) &&
                                   llvm::all_of(v->getUsers(), floatProduct));
                         }));
               }))
        a.setType(mem.clone(mem.getShape(), b.getI8Type()));
      else if (mem && mem.getElementType().isUnsignedInteger())
        a.setType(mem.clone(mem.getShape(),
                            b.getIntegerType(mem.getElementTypeBitWidth())));
      else if (a.getType().isUnsignedInteger())
        a.setType(b.getIntegerType(a.getType().getIntOrFloatBitWidth()));
      types.push_back(a.getType());
    }
    fn.setType(b.getFunctionType(types, {}));
  }
  void optimizeOwner(func::FuncOp fn) {
    if (fn.walk([&](Operation *op) {
            auto outer = dyn_cast_or_null<scf::ForOp>(op->getParentOp());
            return (isa<OrderedLaneSum>(op) ||
                    (dialect == "block" && op->hasAttr("kir.reduce_fold") && outer &&
                     !outer.getNumResults() &&
                     llvm::hasSingleElement(outer.getBody()->getOps<memref::StoreOp>())))
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          }).wasInterrupted())
      exposePanelArithmetic(fn);
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi)
      llvm::consumeError(abi.takeError());
    auto disjointWrites = [&](const DenseSet<Value> &written, Value read) {
      auto isOutput = [&](Value v) {
        auto arg = dyn_cast<BlockArgument>(v);
        return abi && arg && arg.getOwner() == &fn.front() &&
               (*abi->getAsArray())[arg.getArgNumber()]
                       .getAsObject()
                       ->getString("direction") == "Out";
      };
      if (llvm::all_of(written,
                       [&](Value v) { return v != read && isOutput(v); }))
        return true;
      auto group = [&](Value view) -> std::optional<int64_t> {
        auto arg = dyn_cast<BlockArgument>(view);
        if (!arg || !facts || arg.getArgNumber() >= facts->arguments.size())
          return {};
        auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
        return desc ? desc->getInteger("alias_group") : std::nullopt;
      };
      auto r = group(read);
      return r && *r >= 0 && llvm::all_of(written, [&](Value v) {
               auto w = group(v);
               return w && *w >= 0 && w != r;
             });
    };
    IRRewriter rw(fn.getContext());
    if (residentMembers) {
      RewritePatternSet patterns(fn.getContext());
      patterns.add<PromoteSingleOwnerIteration>(fn.getContext());
      applyOwnerPatterns<scf::ForOp>(fn, std::move(patterns));
    }
    DominanceInfo dom(fn);
    eliminateCommonSubExpressions(rw, dom, fn);
    // SCF builds its body before attaching the loop to the parent. Resolve
    // slice clipping and singleton broadcasts once every induction has bounds.
    RewritePatternSet indexPatterns(fn.getContext());
    indexPatterns.add<FoldOwnerSelect>(fn.getContext());
    indexPatterns.add<FoldNegativeOwnerIndex, FoldOwnerLimit<arith::MinSIOp>,
                      FoldOwnerLimit<arith::MaxSIOp>>(
        fn.getContext(), facts ? &*facts : nullptr);
    applyOwnerPatterns<Operation *>(fn, std::move(indexPatterns));
    eliminateCommonSubExpressions(rw, dom, fn);
    // A source-order peak or mass is invariant in the subsequent reduction.
    // Hoist read-only subreductions only from nonempty, store-free loops, so
    // a zero-trip loop and a guarded partial panel never speculate a load.
    fn.walk([&](scf::ForOp loop) {
      APInt lb, ub;
      bool nonempty = matchPattern(loop.getLowerBound(), m_ConstantInt(&lb)) &&
                      matchPattern(loop.getUpperBound(), m_ConstantInt(&ub)) &&
                      lb.slt(ub);
      if (!nonempty && matchPattern(loop.getLowerBound(), m_Zero())) {
        auto lower = Element::minimumTileLength(loop.getUpperBound(), facts ? &*facts : nullptr);
        if (lower && *lower > 0)
          nonempty = true;
      }
      if (!nonempty && matchPattern(loop.getLowerBound(), m_Zero())) {
        // Tile count = min(width, end - outerIV). In the body, outerIV < end.
        if (auto min = loop.getUpperBound().getDefiningOp<arith::MinSIOp>()) {
          APInt width;
          auto sub = min.getRhs().getDefiningOp<arith::SubIOp>();
          auto iv =
              sub ? dyn_cast<BlockArgument>(sub.getRhs()) : BlockArgument();
          auto outer = iv ? dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp())
                          : scf::ForOp();
          nonempty = outer && outer.getInductionVar() == iv &&
                     outer.getUpperBound() == sub.getLhs() &&
                     matchPattern(min.getLhs(), m_ConstantInt(&width)) &&
                     width.isStrictlyPositive();
        }
      }
      DenseSet<Value> written;
      bool unknownWrite = loop.walk([&](Operation *op) {
                                if (auto st = dyn_cast<memref::StoreOp>(op))
                                  written.insert(st.getMemref());
                                else if (!readView(op) &&
                                         !isa<scf::ForOp, scf::IfOp,
                                              scf::WhileOp>(op) &&
                                         !isMemoryEffectFree(op))
                                  return WalkResult::interrupt();
                                return WalkResult::advance();
                              })
                              .wasInterrupted();
      moveLoopInvariantCode(
          {&loop.getRegion()},
          [&](Value x, Region *) { return loop.isDefinedOutsideOfLoop(x); },
          [&](Operation *inst, Region *) {
            if (inst->hasTrait<OpTrait::IsTerminator>())
              return false;
            llvm::SetVector<Value> captured;
            getUsedValuesDefinedAbove(inst->getRegions(), captured);
            if (!llvm::all_of(captured, [&](Value x) {
                  return loop.isDefinedOutsideOfLoop(x);
                }))
              return false;
            if (!inst->getNumRegions() && isPure(inst))
              return true;
            auto inner = dyn_cast<scf::ForOp>(inst);
            bool sameTripRange = inner && inner.getLowerBound() == loop.getLowerBound() &&
                                 inner.getUpperBound() == loop.getUpperBound() && inner.getStep() == loop.getStep();
            if (unknownWrite)
              return false;
            if (!nonempty && !sameTripRange) {
              // A complete row of a bound input is readable on a zero-trip
              // path if its owner coordinates are within that input's shape.
              // Keep indirect reads and local allocations under their guards.
              if (dialect != "block" ||
                  !isa<OrderedSliceRead>(inst))
                return false;
              Value view = inst->getOperand(0);
              auto arg = dyn_cast<BlockArgument>(view);
              auto axis = inst->getAttrOfType<IntegerAttr>("axis");
              auto mem = dyn_cast<MemRefType>(view.getType());
              if (!arg || arg.getOwner() != &fn.front() || !axis || !mem ||
                  axis.getInt() != mem.getRank() - 1 ||
                  inst->getNumOperands() != mem.getRank())
                return false;
              auto *bound = facts ? &*facts : nullptr;
              if (boundExtent(view, axis.getInt(), bound).value_or(0) <= 0)
                return false;
              for (auto [dim, coord] :
                   llvm::enumerate(inst->getOperands().drop_front())) {
                auto end = boundExtent(view, dim, bound);
                auto last = Element::ownerMaximum(coord, bound);
                if (!end || !last || *last >= *end)
                  return false;
              }
            }
            return !inst->walk([&](Operation *nested) {
                          if (auto view = readView(nested)) {
                            if (!written.empty() &&
                                (written.contains(view) ||
                                 !disjointWrites(written, view)))
                              return WalkResult::interrupt();
                            return WalkResult::advance();
                          }
                          return isa<memref::LoadOp, scf::ForOp, scf::IfOp,
                                     scf::YieldOp>(nested) ||
                                         isMemoryEffectFree(nested)
                                     ? WalkResult::advance()
                                     : WalkResult::interrupt();
                        })
                        .wasInterrupted();
          },
          [&](Operation *inst, Region *) { inst->moveBefore(loop); });
    });
    dom.invalidate();
    eliminateCommonSubExpressions(rw, dom, fn);
    if (abi) {
      RewritePatternSet patterns(fn.getContext());
      patterns.add<FuseOwnerPublications>(fn.getContext(), *abi->getAsArray());
      applyOwnerPatterns<scf::ForOp>(fn, std::move(patterns));
    }
    dom.invalidate();
    eliminateCommonSubExpressions(rw, dom, fn);
    widenMemberLoops(fn, dialect, facts ? &*facts : nullptr,
                     std::max(residentMembers, foldMembers), mappedRowGuards);
    if (dialect == "block" && residentMembers) {
      RewritePatternSet patterns(fn.getContext());
      patterns.add<FoldEmptyOwnerIf>(fn.getContext());
      applyOwnerPatterns<scf::IfOp>(fn, std::move(patterns));
    }
    fn.walk([&](scf::ForOp loop) {
      // Keep the contraction provenance for CPU dot selection. Widened
      // f32 arithmetic alone does not identify an authored narrow dot.
      if (dialect != "cpu")
        loop->removeAttr("kir.contract_fold");
      loop->removeAttr("kir.ordered_members");
    });
    dom.invalidate();
    eliminateCommonSubExpressions(rw, dom, fn);
  }
  // Rules consume effects in lexical order. Their source operands remain live
  // until the owner is complete so subsequent reads and projections retain
  // the original SSA dependencies.
  struct OrderedBody {
    PanelOwners &pass;
    Element &e;
    Block &owner;
    Operation *loop;
    ArrayRef<Operation *> parallelNest;
    const llvm::SmallDenseSet<Operation *> &tileStores;
    const DenseMap<unsigned, Value> &freeCoordinates;
    const OwnerDomain::Partition *partition;
    Value partitionPosition, partitionMember;
    const llvm::SmallDenseSet<Operation *> &slicePublications;
    OpBuilder &b = e.b;
    Location l = e.loc;
    func::FuncOp fn = e.fn;
    const CallFacts *facts = e.facts;
    StringRef dialect = e.dialect;
    int64_t residentMembers = e.residentMembers;
    bool integerNarrowCarry = pass.integerNarrowCarry;
    DenseMap<Operation *, SmallVector<Value>> beforePublication{};
    DenseSet<Operation *> projectedReads{};
    DenseSet<Operation *> overwrittenInitializers{};

    struct RuleState {
      OrderedBody &body;
      LogicalResult status = success();
    } state{*this};

    template <typename Op>
    struct OrderedRule : OpRewritePattern<Op> {
      OrderedRule(MLIRContext *ctx, RuleState &state)
          : OpRewritePattern<Op>(ctx), state(state) {}
      LogicalResult matchAndRewrite(Op op, PatternRewriter &) const override {
        state.status = state.body.lower(op);
        return success();
      }
      RuleState &state;
    };

    FrozenRewritePatternSet rules = populateRules();
    PatternApplicator apply{rules};

    FrozenRewritePatternSet populateRules() {
      RewritePatternSet patterns(b.getContext());
      patterns.add<OrderedRule<Buffer>, OrderedRule<buffer_load>,
                   OrderedRule<buffer_store>, OrderedRule<view_store>,
                   OrderedRule<view_load>, OrderedRule<Gather>,
                   OrderedRule<kir::load>, OrderedRule<kir::store>,
                   OrderedRule<kir::rmw>, OrderedRule<kir::compare_exchange>,
                   OrderedRule<scatter_reduce>, OrderedRule<ScatterUnique>,
                   OrderedRule<Forall>, OrderedRule<scf::ForOp>,
                   OrderedRule<scf::IfOp>, OrderedRule<scf::WhileOp>,
                   OrderedRule<Require>, OrderedRule<Assume>, OrderedRule<Map>,
                   OrderedRule<reduce>, OrderedRule<reduce_by_key>>(b.getContext(), state);
      return FrozenRewritePatternSet(std::move(patterns));
    }

    // An immutable snapshot of a changing slice must stay available
    // after subsequent writes. For an ordered singleton, place repeated
    // dynamic extractions in a bounded, addressable working array.
    // This changes only storage. The copy remains at its source position.
    Type snapshotElement;
    // A launch has one homogeneous backing allocation. Double-precision
    // state can share it with double-precision projections but never with
    // single-precision tables or indexed accumulators.
    bool acceptsBacking(Type elem) {
      if (snapshotElement && elem != snapshotElement) return false;
      if (!elem.isF64()) return elem.isF32();
      return !fn.walk([&](Operation *op) {
        if (isa<reduce_by_key>(op) ||
            (isa<Buffer>(op) && getElementTypeOrSelf(op->getResult(0)) != elem))
          return WalkResult::interrupt();
        return WalkResult::advance();
      }).wasInterrupted();
    }
    FailureOr<Element::Local> captureSnapshot(Value value) {
      auto ty = dyn_cast<RankedTensorType>(value.getType());
      if (!ty || dialect != "block" || (loop && !singletonDomain()) ||
          value.getParentBlock() == &fn.front() || !residentMembers)
        return e.capture(value, true);
      Type elem = ty.getElementType();
      // A short vector can still be expensive to expand when each
      // entry evaluates an entire reduction. Retain one counted loop
      // instead of replicating the reduction body for every entry.
      auto projectsFold = [&](auto &self, Value v, unsigned depth) -> bool {
        auto *def = v.getDefiningOp();
        if (!def || depth > 5)
          return false;
        if (isa<reduce>(def))
          return true;
        return def->getNumRegions() == 0 && isMemoryEffectFree(def) &&
               llvm::any_of(def->getOperands(), [&](Value x) {
                 return isa<RankedTensorType>(x.getType()) && self(self, x, depth + 1);
               });
      };
      auto placement = [&](int64_t count, bool dynamic) -> Block * {
        // Keep bounded vector-only slices in their compact register form.
        // A row of a matrix also feeds cross-axis uses where repeated
        // scalar extraction would serialize a whole panel.
        auto local = value.getDefiningOp<buffer_load>();
        auto external = value.getDefiningOp<view_load>();
        if (local && ty.getRank() == 1 && !dynamic && elem.isF32() &&
            local.getLayout().contains('d') &&
            local->getParentOp()->getBlock() == &fn.front()) return nullptr;
        bool boundedSlice = local || (ty.getRank() == 1 &&
            ((external && external.getBase().getType().getRank() > 1) ||
             value.getDefiningOp<reduce>()));
        if ((dynamic && ty.getRank() != 2 && !boundedSlice) || count < 2 ||
            (count < 32 && !projectsFold(projectsFold, value, 0)) ||
            !acceptsBacking(elem) ||
            count > INT32_MAX - privateWords ||
            count * (elem.isF64() ? 2 : 1) > pass.privateElements - displacedWords)
          return nullptr;
        snapshotElement = elem;
        displacedWords += count * (elem.isF64() ? 2 : 1);
        return &owner;
      };
      return e.capture(value, true, placement);
    }

    LogicalResult convert(Block &block) {
      if (e.streamPrefixRow(block) || e.publishPointwiseSlices(block))
        return success(!e.invalid);
      size_t locals = e.locals.size();
      PatternRewriter rw(b.getContext());
      for (auto &op : block.without_terminator()) {
        if (&op == owner.getParentOp())
          continue;
        if (succeeded(apply.matchAndRewrite(&op, rw))) {
          if (failed(state.status))
            return failure();
        } else if (!isMemoryEffectFree(&op)) {
          return op.emitError("unsupported ordered side effect");
        }
        if (projectedReads.erase(&op)) {
          Value result = op.getResult(0);
          if (rank(result)) {
            auto snapshot = captureSnapshot(result);
            if (failed(snapshot))
              return op.emitError("projected snapshot requires a bound owner-local shape");
            e.tensors[result] = std::move(*snapshot);
          } else {
            e.env[result] = {e.get(result, {}), {}};
          }
        }
      }
      while (e.locals.size() > locals)
        e.locals.pop_back();
      return success();
    }

    void publish(Operation &op, Element::Local *privateView = nullptr) {
      if (!privateView && (!tileStores.contains(&op) || freeCoordinates.empty()) &&
          e.publishPrefix(cast<view_store>(op), owner.getParentOp()))
        return;
      if (!privateView && e.publishReductionRow(op, loop))
        return;
      Value dest = op.getOperand(0), value = op.getOperand(1);
      auto layout = op.getAttrOfType<StringAttr>("layout").getValue();
      if (auto vector = e.carriedPublications.lookup(&op)) {
        Coords indices;
        for (auto x : op.getOperands().drop_front(2))
          indices.push_back(e.get(x, {}));
        b.create<OrderedSliceWrite>(op.getLoc(), vector, dest, indices,
                                    layout.find('a'));
        return;
      }
      Coords cs, logical;
      std::function<void(unsigned, unsigned)> nest = [&](unsigned d,
                                                         unsigned p) {
        if (d == layout.size()) {
          if (privateView && e.withinLocalShape(*privateView, cs)) {
            Value pos = e.linear(*privateView, cs);
            e.publishing = &op;
            e.publicationIndex = pos;
          }
          auto val = e.storeElement(dest, value, logical);
          Value known = e.publicationIndex;
          e.publishing = nullptr;
          e.publicationIndex = {};
          if (val.getType().isIndex() &&
              !cast<MemRefType>(dest.getType()).getElementType().isIndex())
            val = b.create<arith::IndexCastOp>(l, b.getI64Type(), val);
          if (privateView) {
            if (known) {
              e.privateWrite(privateView->storage, known, val);
              return;
            }
            auto pos = e.linear(*privateView, cs);
            auto size = cast<MemRefType>(privateView->storage.getType()).getNumElements();
            auto valid = b.createOrFold<arith::CmpIOp>(l, arith::CmpIPredicate::ult,
                                                       pos, e.index(size));
            auto branch = b.create<scf::IfOp>(l, valid, false);
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPoint(branch.thenYield());
            e.privateWrite(privateView->storage, pos, val);
            return;
          }
          auto store = b.create<memref::StoreOp>(l, val, dest, cs);
          if (slicePublications.contains(&op))
            store->setAttr("kir.disjoint_write", b.getUnitAttr());
          return;
        }
        if (partition && partition->positions.count(&op) &&
            partition->positions.lookup(&op) == d) {
          cs.push_back(partitionPosition);
          logical.push_back(partitionMember);
          nest(d + 1, p + 1);
          logical.pop_back();
          cs.pop_back();
          return;
        }
        if (tileStores.contains(&op) && freeCoordinates.count(d)) {
          Value i = freeCoordinates.lookup(d);
          cs.push_back(i);
          logical.push_back(i);
          nest(d + 1, p);
          logical.pop_back();
          cs.pop_back();
          return;
        }
        if (layout[d] == 'i') {
          cs.push_back(e.get(op.getOperand(p), {}));
          nest(d + 1, p + 1);
          cs.pop_back();
          return;
        }
        if (layout[d] == 'n') {
          logical.push_back(e.index(0));
          nest(d + 1, p);
          logical.pop_back();
          return;
        }
        bool slice = layout[d] == 'd';
        Value n =
            slice ? e.length(op.getOperand(p)) : e.viewDim(dest, cs.size());
        auto *outer = b.getInsertionBlock();
        b.create<scf::ForOp>(
            l, e.index(0), n, e.index(1), ValueRange{},
            [&](OpBuilder &at, Location loc, Value i, ValueRange) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(at, outer);
              e.nonnegative.insert(i);
              // A complete publication iterates over its destination
              // extent. Preserve this proof for both sides of a self-map.
              if (privateView && !slice)
                e.inductionLimits[i] = privateView->shape[cs.size()];
              Value physical = slice ? e.coordinate(op.getOperand(p), i) : i;
              if (privateView && slice) {
                auto range = op.getOperand(p).getDefiningOp<SliceDomain>();
                int64_t bound = privateView->shape[cs.size()];
                if (range && bound > 0 &&
                    getConstantIntValue(e.get(range.getExtent(), {})) == bound) {
                  e.inductionLimits[physical] = bound;
                  e.inductionLimits[i] = bound;
                }
              }
              cs.push_back(physical);
              logical.push_back(i);
              nest(d + 1, p + slice);
              if (physical != i) e.inductionLimits.erase(physical);
              e.inductionLimits.erase(i);
              logical.pop_back();
              cs.pop_back();
              b.create<scf::YieldOp>(loc);
            });
      };
      nest(0, 2);
    }

    // The first complete definition dominates every read, including
    // those in nested regions. Larger tables still need a complete
    // source view to bound backing storage by the input footprint.
    bool startsWithDefinition(Operation &allocation, Value buffer, bool compact) {
      SmallVector<Operation *> fills;
      for (auto *op = allocation.getNextNode(); op; op = op->getNextNode()) {
        if (!llvm::any_of(buffer.getUsers(), [&](Operation *user) {
              return allocation.getBlock()->findAncestorOpInBlock(*user) == op;
            }))
          continue;
        if (isa<Extent>(op))
          continue;
        if (!isa<buffer_store>(op) || op->getOperand(0) != buffer ||
            op->getAttrOfType<StringAttr>("layout").getValue().find_first_not_of('a') !=
                StringRef::npos)
          return false;
        if (Element::splatUpdate(op)) {
          fills.push_back(op);
          continue;
        }
        auto input = op->getOperand(1).getDefiningOp<view_load>();
        if (!compact && (!input || input.getLayout().find_first_not_of('a') != StringRef::npos ||
            getElementTypeOrSelf(input.getValue()) != getElementTypeOrSelf(buffer)))
          return false;
        overwrittenInitializers.insert(fills.begin(), fills.end());
        return true;
      }
      return false;
    }

    // After the last mutation even a slice is an immutable snapshot.
    // Compare enclosing blocks, so a read in a loop with a later
    // iteration's store is never mistaken for a terminal read.
    bool terminalRead(Operation *read) {
      bool local = isa<buffer_load>(read);
      auto base = read->getOperand(0);
      if (!local && (!isa<view_load>(read) ||
          !independentOwnerStorage(fn, base, cast<MemRefType>(base.getType()).getRank(), facts)))
        return false;
      auto *scope = base.getParentBlock();
      auto *end = scope->findAncestorOpInBlock(*read);
      if (!end)
        return false;
      for (Operation *use : base.getUsers()) {
        if (isa<buffer_load, view_load, Gather, Extent>(use))
          continue;
        auto *prior = scope->findAncestorOpInBlock(*use);
        // Operations already emitted into this owner represent the same
        // preceding KIR statements. Only the source operations determine
        // whether the remaining program can still mutate the view.
        if (!local && prior == owner.getParentOp()) continue;
        if (!(local ? isa<buffer_store>(use) : isa<view_store>(use)) || !prior || prior == end ||
            !prior->isBeforeInBlock(end))
          return false;
      }
      return true;
    }

    // Scalar outputs can have a single explicit parallel coordinate.
    // Only a singleton domain can share a single launch-private range.
    bool singletonDomain() {
      auto *space = owner.getParentOp();
      auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
      return axes && axes.size() == 1 && space->getNumOperands() == 1 &&
             parallelNest.size() == 1 &&
             boundExtent(space->getOperand(0), axes[0], facts) == 1;
    }
    bool singletonScope(Operation &allocation) {
      if (!loop)
        return allocation.getBlock() == &fn.front();
      return singletonDomain() && allocation.getBlock() == &loop->getRegion(0).front();
    }

    // Large scalar arrays require a bound from the input footprint.
    // Compact layouts can also include bounded, captured slices.
    int64_t privateWords = 0;
    int64_t privateBytes = 0;
    bool canBackScalarState(Value buf, int64_t count, bool compact) {
      auto *scope = buf.getParentBlock();
      bool initialized = false;
      for (Operation *user : buf.getUsers()) {
        if (isa<Extent>(user))
          continue;
        if (!isa<buffer_load, buffer_store>(user))
          return false;
        auto layout = user->getAttrOfType<StringAttr>("layout").getValue();
        // A directly addressed matrix initialized by a whole fill can
        // also provide complete row/column vectors to eager reductions.
        // Such reads require no matrix snapshot. Retain the input-size
        // bound below and reject unsupported partial writes.
        bool reductionInput = isa<buffer_load>(user) && layout.count('a') == 1 &&
                              layout.find_first_not_of("ia") == StringRef::npos &&
                              consumedByEagerFold(*user);
        if (layout.find_first_not_of('i') == StringRef::npos ||
            reductionInput ||
            (compact && (terminalRead(user) ||
                         (layout.find_first_not_of(isa<buffer_load>(user) ? "aidn" : "aid") == StringRef::npos &&
                          (isa<buffer_load>(user) || !Element::splatUpdate(user))))))
          continue;
        if (!isa<buffer_store>(user) || !Element::splatUpdate(user) ||
            user->getBlock() != scope || initialized)
          return false;
        for (Operation *other : buf.getUsers()) {
          if (other == user || isa<Extent>(other))
            continue;
          auto *top = scope->findAncestorOpInBlock(*other);
          if (!top || !user->isBeforeInBlock(top))
            return false;
        }
        initialized = true;
      }
      if (!initialized || count > INT32_MAX - privateWords)
        return false;
      if (compact)
        return true;
      int64_t needed = count + privateWords;
      for (BlockArgument arg : fn.getArguments()) {
        auto type = dyn_cast<MemRefType>(arg.getType());
        if (!type || !type.getElementType().isF32() ||
            !llvm::any_of(arg.getUsers(), [](Operation *op) { return isa<view_load>(op); }))
          continue;
        int64_t words = 1;
        for (int d = 0; d < type.getRank(); ++d) {
          auto dim = boundExtent(arg, d, e.facts);
          if (!dim || *dim <= 0 || __builtin_mul_overflow(words, *dim, &words)) {
            words = 0;
            break;
          }
        }
        if (words >= needed)
          return true;
        needed -= words;
      }
      return false;
    }

    // A dynamically addressed update to a carried tensor replaces an
    // entire register tile on each iteration. With nested scalar or
    // row/column updates, address the elements directly instead. A
    // slice that survives a store must still be captured at its read.
    int64_t displacedWords = 0;
    // A table constructed slice by slice can be a matrix operand even
    // when its only whole read is after the loop. Keep the addressable
    // table across pointwise preprocessing and view-only shape changes.
    // The execution layer still checks layout, permits and tile capacity.
    static bool feedsProduct(Operation *read) {
      SmallVector<Operation *> inputs{read};
      DenseSet<Operation *> seen;
      while (!inputs.empty()) {
        for (Operation *user : inputs.pop_back_val()->getUsers()) {
          if (user->getBlock() != read->getBlock() || !seen.insert(user).second)
            continue;
          if (isa<tensor_contract>(user)) return true;
          if (isa<Map, transpose, slice, reshape, broadcast>(user))
            inputs.push_back(user);
        }
      }
      return false;
    }

    bool nestedState(Value buf, int64_t count) {
      if (count < 32 || count > pass.privateElements - displacedWords)
        return false;
      auto *scope = buf.getParentBlock();
      bool reads = false, writes = false;
      for (auto *op : buf.getUsers()) {
        if (isa<Extent>(op))
          continue;
        if (!isa<buffer_load, buffer_store>(op))
          return false;
        auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
        if (layout.find_first_not_of(isa<buffer_load>(op) ? "aidn" : "aid") != StringRef::npos)
          return false;
        // A table filled in one loop and indexed by a later one has
        // the same selection cost as a loop-carried array. A terminal
        // read cannot observe an intervening mutation or need a snapshot.
        if (op->getBlock() == scope && isa<buffer_load>(op) &&
            layout.find_first_not_of("an") == StringRef::npos && terminalRead(op)) {
          reads |= feedsProduct(op);
          continue;
        }
        if (layout.contains('a') && op->getBlock() != scope && terminalRead(op)) {
          reads = true;
          continue;
        }
        if (layout.find_first_not_of('a') == StringRef::npos) {
          if (terminalRead(op))
            continue;
          if (op->getBlock() != scope &&
              (isa<buffer_load>(op) || !Element::splatUpdate(op))) {
            reads |= isa<buffer_load>(op);
            writes |= isa<buffer_store>(op);
            continue;
          }
          if (!isa<buffer_store>(op) || op->getBlock() != scope)
            return false;
          continue;
        }
        if (op->getBlock() == scope)
          continue;
        // A full vector read remains a full read after indexing away
        // singleton axes. Carrying it as an insert/extract table across
        // the loop can turn each vector update into one loop per lane.
        // Only use this fact for storage choice, never to drop a subscript.
        auto load = dyn_cast<buffer_load>(op);
        auto type = load ? dyn_cast<RankedTensorType>(load->getResult(0).getType())
                         : RankedTensorType{};
        bool fullRead = type && type.hasStaticShape() && type.getNumElements() == count &&
                        layout.contains('a') && layout.find_first_not_of("ain") == StringRef::npos;
        // A single inner extraction may still require a full tensor
        // multiplexer when the live array exceeds a resident fragment.
        // Moving slices also feed a fold over the dynamic interval.
        reads |= isa<buffer_load>(op) &&
                 (fullRead || op->getParentOp()->getBlock() != scope ||
                  count > residentMembers || layout.contains('d') ||
                  consumedByEagerFold(*op));
        writes |= isa<buffer_store>(op);
      }
      return reads && writes;
    }

    LogicalResult lower(Buffer source) {
      Operation &op = *source;
      auto buf = op.getResult(0);
      auto &local = e.locals[buf];
      int64_t count = 1;
      for (auto dim : op.getOperands()) {
        APInt n;
        if (!matchPattern(e.get(dim, {}), m_ConstantInt(&n)) ||
            n.isNegative() ||
            __builtin_mul_overflow(count, n.getSExtValue(), &count))
          return op.emitError(
              "private SSA buffer requires small bound extents");
        local.shape.push_back(n.getSExtValue());
      }
      // Keep the scalar-expansion bound independent from the capacity
      // of a compact tensor. Require supported access maps before lifting it.
      auto elem = cast<MemRefType>(buf.getType()).getElementType();
      // Addressable memory has a byte budget independent of the number of
      // SSA values a target can afford to carry through a loop.
      if (pass.addressableBytes > 0 && count > 16 && Element::nativePrivateElement(elem) &&
          Element::canBufferize(buf)) {
        auto bytes = elem.getIntOrFloatBitWidth() / 8;
        if (count > (pass.addressableBytes - privateBytes) / bytes)
          return op.emitError("private working set exceeds the local storage budget");
        privateBytes += count * bytes;
        Value init;
        if (!startsWithDefinition(op, buf, false))
          init = b.create<arith::ConstantOp>(l, b.getZeroAttr(elem));
        local.storage = e.allocatePrivate(owner, count, elem, init);
        return success();
      }
      bool indexed = e.indexedStorage(elem, count) &&
                     llvm::all_of(buf.getUsers(), [](Operation *use) {
                       if (!isa<buffer_store>(use))
                         return true;
                       auto layout = use->getAttrOfType<StringAttr>("layout").getValue();
                       return layout.find_first_not_of("ai") == StringRef::npos;
                     });
      bool exceeds = count > 4096 && (!indexed || count > pass.privateElements ||
                                      llvm::PowerOf2Ceil(count) > uint64_t(pass.privateElements));
      // A single ordered owner can keep a private working copy of a
      // complete input in device storage. Other owner geometries still
      // need a disjoint backing range per active owner.
      int64_t words = count * (elem.isF64() ? 2 : 1);
      // An element type without a register-table representation would
      // otherwise turn a matrix into thousands of loop arguments and a
      // selection tree per access. Keep such explicitly allocated arrays
      // in the owner's typed backing store. Bound each allocation by the
      // private working-set limit, and keep the separate snapshot budget
      // for values that actually coexist with these tables in a strip.
      bool table = dialect == "block" && residentMembers && count >= 64 &&
                   !e.indexedStorage(elem, count) && acceptsBacking(elem) &&
                   words <= pass.privateElements && words <= INT32_MAX - privateWords &&
                   singletonScope(op) && !exceeds &&
                   llvm::all_of(buf.getUsers(), [](Operation *u) {
                     return isa<buffer_load, buffer_store, Extent>(u);
                   });
      if (table) {
        Value init;
        if (!startsWithDefinition(op, buf, /*compact=*/true) &&
            !canBackScalarState(buf, count, /*compact=*/true))
          init = b.create<arith::ConstantOp>(l, b.getZeroAttr(elem));
        privateWords += words;
        snapshotElement = elem;
        local.storage = e.allocatePrivate(owner, count, elem, init);
        return success();
      }
      bool compact = !exceeds && dialect == "block" && acceptsBacking(elem) &&
                     words <= pass.privateElements - displacedWords &&
                     residentMembers && singletonScope(op) && nestedState(buf, count);
      bool backed = ((exceeds && elem.isF32()) || compact) && dialect == "block" &&
                    words <= INT32_MAX - privateWords && singletonScope(op) &&
                    (startsWithDefinition(op, buf, compact) || canBackScalarState(buf, count, compact));
      // Histories accumulated one entry at a time have no initial whole
      // write. A later reduction over a moving prefix still benefits from
      // addressable slices. Reproduce the zero seed of the SSA tuple.
      Value seed;
      if (compact && !backed && words <= INT32_MAX - privateWords &&
          llvm::any_of(buf.getUsers(), [&](Operation *use) {
            auto load = dyn_cast<buffer_load>(use);
            return load && load.getLayout().contains('d') && consumedByEagerFold(*use);
          })) {
        seed = b.create<arith::ConstantOp>(l, b.getZeroAttr(elem));
        backed = true;
      }
      if (exceeds && !backed)
        return op.emitError("private SSA buffer exceeds the target capacity");
      if (backed) {
        snapshotElement = elem;
        privateWords += words;
        if (compact)
          displacedWords += words;
        local.storage = e.allocatePrivate(owner, count, elem, seed);
        return success();
      }
      auto zero = b.create<arith::ConstantOp>(
          l, b.getZeroAttr(elem));
      // A short register tuple permits selection and insertion networks to
      // fold constant positions. Larger, dynamically indexed arrays would
      // carry one SSA argument per element through every enclosing loop.
      if (indexed)
        local.slots.push_back(e.privateSeed(zero.getType(), count));
      else
        local.slots.assign(count, zero);
      return success();
    }

    // A private slice can be streamed through its single pointwise
    // consumer. Equal varying subscripts are injective in the local
    // layout. Fixed coordinates may pick different rows: even when
    // they coincide dynamically, no point can overwrite another point.
    bool pointwisePublication(Operation &read, const Element::Local &local) {
      auto layout = read.getAttrOfType<StringAttr>("layout");
      auto dimensions = rank(read.getResult(0));
      if (!layout || layout.getValue().find_first_not_of("iad") != StringRef::npos ||
          layout.getValue().count('a') + layout.getValue().count('d') != dimensions || !dimensions)
        return false;
      // A pointwise expression may use its old operand more than once
      // (for example, in both the candidate and the identity arm).
      // Require convergence at one publication, not one path to it.
      SmallVector<Operation *> work{&read};
      DenseSet<Operation *> seen;
      Operation *write = nullptr;
      while (!work.empty()) {
        auto *producer = work.pop_back_val();
        for (Operation *use : producer->getUsers()) {
          if (use->getBlock() != read.getBlock()) return false;
          if (isa<buffer_store>(use)) {
            if ((write && write != use) || use->getOperand(1) != producer->getResult(0))
              return false;
            write = use;
            continue;
          }
          if (!seen.insert(use).second) continue;
          if (!isa<Map>(use) || use->getNumResults() != 1 ||
              !isa<RankedTensorType>(use->getResult(0).getType()) ||
              cast<RankedTensorType>(use->getResult(0).getType()).getRank() != dimensions)
            return false;
          work.push_back(use);
        }
      }
      if (!write || write->getOperand(0) != read.getOperand(0) ||
          write->getAttr("layout") != layout)
        return false;
      // Out-of-bounds fixed indices could map multiple reads to the
      // padding address. Never use a padding cell as an independence proof.
      unsigned position = 1;
      for (auto [d, axis] : llvm::enumerate(layout.getValue())) {
        if (axis == 'a') continue;
        if (axis == 'i' && !e.withinLocalExtent(e.get(read.getOperand(position), {}),
                                                local.shape[d]))
          return false;
        // Match each varying coordinate independently. A full axis
        // consumes no subscript, so use the operand position, not d.
        if (axis == 'd') {
          Value sub = read.getOperand(position);
          if (!sub.getDefiningOp<SliceDomain>() ||
              !sameCoordinate(sub, write->getOperand(position + 1)))
            return false;
        }
        ++position;
      }
      for (auto *op = read.getNextNode(); op != write; op = op->getNextNode())
        if (op->getNumRegions() || isa<buffer_store>(op) ||
            (!isa<buffer_load, view_load>(op) && !isMemoryEffectFree(op))) return false;
      if (layout.getValue().contains('d') &&
          llvm::equal(read.getOperands().drop_front(), write->getOperands().drop_front(2),
                      sameCoordinate))
        e.pointwiseReads[read.getResult(0)] = write;
      return true;
    }

    // A scalar reduction is bound eagerly at its IR position. Its source
    // slice can stream from the original private state if every use
    // feeds that one fold and there is no write on the way to it.
    bool consumedByEagerFold(Operation &read) {
      if (rank(read.getResult(0)) != 1) return false;
      Operation *current = &read;
      while (current->getNumResults() == 1 && !current->use_empty()) {
        auto *user = *current->getUsers().begin();
        if (user->getBlock() != read.getBlock() ||
            !llvm::all_of(current->getUsers(), [&](Operation *op) { return op == user; }))
          return false;
        for (auto *op = current->getNextNode(); op != user; op = op->getNextNode())
          if (op->getNumRegions() || (!isa<buffer_load, view_load>(op) &&
                                     !isMemoryEffectFree(op)))
            return false;
        if (isa<reduce>(user))
          return user->getNumResults() == 1 &&
                 user->getResult(0).getType().isIntOrIndexOrFloat();
        if (!isa<Map>(user) || user->getNumResults() != 1 ||
            rank(user->getResult(0)) != 1)
          return false;
        current = user;
      }
      return false;
    }

    // A private view used only to produce other values in this iteration
    // need not be copied if it is consumed before its next mutation.
    // Follow through lazy tensor expressions, stopping at eager stores.
    bool consumedInIteration(Operation &read) {
      SmallVector<Operation *> work{&read};
      DenseSet<Operation *> seen;
      auto *last = &read;
      auto buffer = read.getOperand(0);
      while (!work.empty()) {
        for (auto *use : work.pop_back_val()->getUsers()) {
          if (!seen.insert(use).second)
            continue;
          if (use->getBlock() != read.getBlock())
            return false;
          if (last->isBeforeInBlock(use))
            last = use;
          if (isa<buffer_store, view_store>(use)) {
            if (use->getOperand(0) == buffer)
              return false;
            continue;
          }
          if (!isa<Map, reduce>(use) && use->getName().getStringRef() != "kir.slice")
            return false;
          work.push_back(use);
        }
      }
      if (last == &read)
        return false;
      for (auto *op = read.getNextNode(); op != last; op = op->getNextNode())
        if (isa<buffer_store>(op) ? op->getOperand(0) == buffer
                                  : !isa<buffer_load, view_load, view_store>(op) &&
                                        !isMemoryEffectFree(op))
          return false;
      return true;
    }

    LogicalResult lower(buffer_load source) {
      Operation &op = *source;
      auto it = e.locals.find(op.getOperand(0));
      if (it == e.locals.end())
        return op.emitError("buffer is outside its lexical scope");
      e.snapshots[op.getResult(0)] = it->second;
      if (!rank(op.getResult(0))) {
        auto result = e.get(op.getResult(0), {});
        e.env[op.getResult(0)] = {result, {}};
      } else if (dialect == "block" && it->second.storage && !terminalRead(&op) &&
                 !consumedByEagerFold(op) && !pointwisePublication(op, it->second)) {
        SmallVector<Operation *> projected;
        if (projectedReadsBeforeWrite(op, facts, projected)) {
          projectedReads.insert(projected.begin(), projected.end());
          return success();
        }
        if (consumedInIteration(op))
          return success();
        // This read may be used after a write to its source slice.
        // Snapshot the smaller read here, never the whole backing store.
        Value value = op.getResult(0);
        auto snapshot = op.getBlock() != &fn.front()
                            ? captureSnapshot(value)
                            : e.capture(value, /*allowIndexed=*/true);
        if (failed(snapshot))
          return op.emitError("private read needs a bounded snapshot");
        e.tensors[value] = std::move(*snapshot);
      }
      return success();
    }

    // A full slice with proven scalar subscripts writes each logical
    // coordinate exactly once. Evaluate it once from the old snapshots
    // and route the result to the selected register. Dynamic ranges and
    // unproven subscripts retain the guarded projection.
    bool assignFullSlice(Operation &op, Element::Local &local, StringRef layout) {
      if (layout.size() != local.shape.size() ||
          layout.find_first_not_of("ai") != StringRef::npos)
        return false;
      SmallVector<Value> indices(layout.size());
      Element::Local slice;
      unsigned p = 2;
      for (auto [d, ch] : llvm::enumerate(layout)) {
        if (ch == 'a') {
          slice.shape.push_back(local.shape[d]);
          continue;
        }
        indices[d] = e.get(op.getOperand(p++), {});
        if (!e.withinLocalExtent(indices[d], local.shape[d]))
          return false;
      }
      DenseMap<int64_t, Value> updates;
      Value rhs = op.getOperand(1);
      for (auto [flat, slot] : llvm::enumerate(local.slots)) {
        int64_t position = flat, key = 0, stride = 1;
        Value valid;
        for (size_t d = layout.size(); d > 0; --d) {
          int64_t extent = local.shape[d - 1], at = position % extent;
          position /= extent;
          if (Value idx = indices[d - 1]) {
            Value eq = b.createOrFold<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                                     idx, e.index(at));
            valid = valid ? b.createOrFold<arith::AndIOp>(l, valid, eq) : eq;
          } else {
            key += stride * at;
            stride *= extent;
          }
        }
        Value &update = updates[key];
        if (!update) {
          Coords logical = e.elementCoords(slice, key);
          update = e.get(rhs, e.broadcast(rhs, logical));
        }
        slot = e.choose(valid, update, slot);
      }
      return true;
    }

    // Keep the old value as an immutable loop operand for every source
    // read, including an overlapping assignment. Build the next value
    // using one indexed update per logical element.
    Value insertSlice(Operation &op, Element::Local &local, StringRef layout) {
      Coords coordinates;
      Value live;
      unsigned p = 2;
      for (auto [d, ch] : llvm::enumerate(layout)) {
        if (ch == 'i') {
          Value i = e.get(op.getOperand(p++), {});
          if (!e.withinLocalExtent(i, local.shape[d])) {
            Value in = b.createOrFold<arith::CmpIOp>(
                l, arith::CmpIPredicate::ult, i, e.index(local.shape[d]));
            live = live ? b.createOrFold<arith::AndIOp>(l, live, in) : in;
          }
        }
      }
      auto insert = [&](auto &&self, Value state, unsigned d) -> Value {
        while (d < layout.size() && layout[d] == 'i')
          ++d;
        if (d == layout.size()) {
          Value idx = e.linear(local, e.address(&op, coordinates, 2));
          Value src = op.getOperand(1);
          Value x = e.get(src, e.broadcast(src, coordinates));
          return b.create<tensor::InsertOp>(l, x, state, idx);
        }
        auto *outer = b.getInsertionBlock();
        auto loop = b.create<scf::ForOp>(
            l, e.index(0), e.index(local.shape[d]), e.index(1), state,
            [&](OpBuilder &at, Location loc, Value i, ValueRange iter) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(at, outer);
              coordinates.push_back(i);
              Value next = self(self, iter.front(), d + 1);
              coordinates.pop_back();
              b.create<scf::YieldOp>(loc, next);
            });
        return loop.getResult(0);
      };
      Value previous = local.slots.front();
      if (!live)
        return insert(insert, previous, 0);
      auto *outer = b.getInsertionBlock();
      auto branch = b.create<scf::IfOp>(
          l, live, [&](OpBuilder &at, Location loc) {
            OpBuilder::InsertionGuard guard(b);
            e.enter(at, outer);
            b.create<scf::YieldOp>(loc, insert(insert, previous, 0));
          }, [&](OpBuilder &at, Location loc) {
            at.create<scf::YieldOp>(loc, previous);
          });
      return branch.getResult(0);
    }

    LogicalResult lower(buffer_store source) {
      Operation &op = *source;
      if (overwrittenInitializers.erase(&op))
        return success();
      auto &local = e.locals[op.getOperand(0)];
      auto layout = op.getAttrOfType<StringAttr>("layout").getValue();
      if (local.indexed()) {
        // A constant fill replaces the whole value in one operation.
        // A loop of per-index insertions is quadratic in the tile size.
        if (Value fill = Element::splatUpdate(&op)) {
          auto c = e.get(fill, {}).getDefiningOp<arith::ConstantOp>();
          auto type = cast<RankedTensorType>(local.slots.front().getType());
          if (c && c.getType() == type.getElementType()) {
            local.slots.front() = e.privateSeed(c.getType(), type.getDimSize(0), c.getValue());
            return success();
          }
        }
        local.slots.front() = insertSlice(op, local, layout);
        return success();
      }
      if (local.storage) {
        if (auto splat = Element::splatUpdate(&op)) {
          Value value = e.get(splat, {});
          auto size = e.index(cast<MemRefType>(local.storage.getType()).getNumElements());
          auto fill = b.create<scf::ForOp>(l, e.index(0), size, e.index(1));
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToStart(fill.getBody());
          e.privateWrite(local.storage, fill.getInductionVar(), value);
          return success();
        }
        if (layout.find_first_not_of('i') != StringRef::npos) {
          publish(op, &local);
          return success(!e.invalid);
        }
        auto coordinates = e.address(&op, {}, 2);
        Value at = e.linear(local, coordinates);
        if (e.withinLocalShape(local, coordinates)) {
          e.privateWrite(local.storage, at, e.get(op.getOperand(1), {}));
          return success(!e.invalid);
        }
        auto size = e.index(cast<MemRefType>(local.storage.getType()).getNumElements());
        auto valid = b.createOrFold<arith::CmpIOp>(l, arith::CmpIPredicate::ult, at, size);
        Value value = e.get(op.getOperand(1), {});
        auto branch = b.create<scf::IfOp>(l, valid, false);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPoint(branch.thenYield());
        e.privateWrite(local.storage, at, value);
        return success();
      }
      if (llvm::all_of(layout, [](char c) { return c == 'a'; })) {
        for (unsigned i = 0; i < local.slots.size(); ++i) {
          Coords cs;
          int64_t p = i;
          for (auto d : llvm::reverse(local.shape)) {
            cs.push_back(e.index(p % d));
            p /= d;
          }
          std::reverse(cs.begin(), cs.end());
          local.slots[i] =
              e.get(op.getOperand(1), e.broadcast(op.getOperand(1), cs));
        }
      } else if (llvm::all_of(layout, [](char c) { return c == 'i'; })) {
        auto pos = e.linear(local, e.address(&op, {}, 2));
        auto val = e.get(op.getOperand(1), {});
        for (auto [i, slot] : llvm::enumerate(local.slots))
          slot = e.choose(b.createOrFold<arith::CmpIOp>(
                              l, arith::CmpIPredicate::eq, pos, e.index(i)),
                          val, slot);
      } else if (!assignFullSlice(op, local, layout)) {
        // Project each physical slot through the destination slice. The
        // guard dominates the RHS loads, including empty or clipped slices.
        for (auto [flat, slot] : llvm::enumerate(local.slots)) {
          SmallVector<int64_t> coords(local.shape.size());
          int64_t linear = flat;
          for (int d = int(coords.size()) - 1; d >= 0; --d) {
            coords[d] = linear % local.shape[d];
            linear /= local.shape[d];
          }
          Coords logical;
          Value active = b.create<arith::ConstantIntOp>(l, 1, 1);
          unsigned input = 0, p = 2;
          auto require = [&](arith::CmpIPredicate pred, Value a, Value c) {
            active = b.createOrFold<arith::AndIOp>(
                l, active, b.createOrFold<arith::CmpIOp>(l, pred, a, c));
          };
          for (char dim : layout) {
            if (dim == 'n') {
              logical.push_back(e.index(0));
              continue;
            }
            auto coord = e.index(coords[input++]);
            if (dim == 'a') {
              logical.push_back(coord);
              continue;
            }
            auto bound = op.getOperand(p++);
            if (dim == 'i') {
              require(arith::CmpIPredicate::eq, coord, e.get(bound, {}));
              continue;
            }
            auto r = e.range(bound);
            APInt step;
            if (!matchPattern(r.step, m_ConstantInt(&step)) ||
                !step.isStrictlyPositive())
              return op.emitError("local slice requires a positive step");
            require(arith::CmpIPredicate::sge, coord, r.start);
            require(arith::CmpIPredicate::slt, coord, r.stop);
            auto offset = b.createOrFold<arith::SubIOp>(l, coord, r.start);
            require(arith::CmpIPredicate::eq,
                    b.createOrFold<arith::RemSIOp>(l, offset, r.step),
                    e.index(0));
            logical.push_back(
                b.createOrFold<arith::DivSIOp>(l, offset, r.step));
          }
          auto value = [&]() {
            auto source = op.getOperand(1);
            return e.get(source, e.broadcast(source, logical));
          };
          APInt enabled;
          if (matchPattern(active, m_ConstantInt(&enabled))) {
            if (!enabled.isZero())
              slot = value();
            continue;
          }
          auto *parent = b.getInsertionBlock();
          slot = b.create<scf::IfOp>(
                      l, active,
                      [&](OpBuilder &at, Location loc) {
                        OpBuilder::InsertionGuard guard(b);
                        e.enter(at, parent);
                        b.create<scf::YieldOp>(loc, value());
                      },
                      [&](OpBuilder &at, Location loc) {
                        at.create<scf::YieldOp>(loc, slot);
                      })
                     .getResult(0);
        }
      }
      return success();
    }

    LogicalResult lower(scf::IfOp source) {
      Operation &op = *source;
      auto cond = source;
      if (e.locals.empty() && isMemoryEffectFree(cond))
        return success();
      auto test = e.get(cond.getCondition(), {});
      auto saved = e.slots();
      auto *outer = b.getInsertionBlock();
      LogicalResult ok = success();
      auto arm = [&](OpBuilder &at, Location loc, Block *src) {
        OpBuilder::InsertionGuard guard(b);
        e.enter(at, outer);
        e.restoreSlots(saved);
        Coords yield;
        if (src && succeeded(ok)) {
          ok = convert(*src);
          if (succeeded(ok))
            for (auto v : src->back().getOperands())
              yield.push_back(e.get(v, {}));
        }
        llvm::append_range(yield, e.slots());
        b.create<scf::YieldOp>(loc, yield);
      };
      auto branch = b.create<scf::IfOp>(
          l, test,
          [&](OpBuilder &at, Location loc) {
            arm(at, loc, cond.thenBlock());
          },
          [&](OpBuilder &at, Location loc) {
            arm(at, loc,
                cond.getElseRegion().empty() ? nullptr : cond.elseBlock());
          });
      if (failed(ok))
        return failure();
      for (auto [orig, v] : llvm::zip(op.getResults(), branch.getResults()))
        e.env[orig] = {v, {}};
      e.restoreSlots(branch.getResults().drop_front(op.getNumResults()));
      return success();
    }

    // A single execution owner may apply non-observable relaxed additions
    // directly. Iterate over the input coordinates, including repeated keys,
    // without materializing old values or scanning all destination elements.
    LogicalResult serialAdd(Operation &op) {
      Value dest = op.getOperand(0), tuple = op.getOperand(1), src = op.getOperand(2);
      if (loop || !op.use_empty() ||
          op.getAttrOfType<StringAttr>("ordering") != "relaxed" ||
          !disjointDestination(fn, dest, facts) ||
          llvm::any_of(dest.getUsers(), [&](Operation *use) {
            return use != &op && (isa<view_load, Gather>(use) || !isMemoryEffectFree(use));
          }))
        return op.emitError("floating atomic add requires an isolated relaxed update");
      auto keys = e.keys(tuple);
      unsigned dims = 0;
      for (Value key : keys)
        dims = std::max(dims, unsigned(rank(key)));
      Coords at;
      std::function<void(unsigned)> emit = [&](unsigned d) {
        if (d == dims) {
          Coords address;
          for (Value key : keys)
            address.push_back(e.keyIndex(key, at));
          Value x = e.get(src, e.broadcast(src, at));
          Value old = b.create<memref::LoadOp>(l, dest, address);
          Value sum = b.create<arith::AddFOp>(l, old, x);
          b.create<memref::StoreOp>(l, sum, dest, address);
          return;
        }
        auto *outer = b.getInsertionBlock();
        b.create<scf::ForOp>(
            l, e.index(0), e.keyExtent(tuple, d, dims), e.index(1), ValueRange{},
            [&](OpBuilder &inner, Location loc, Value i, ValueRange) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(inner, outer);
              at.push_back(i);
              emit(d + 1);
              at.pop_back();
              b.create<scf::YieldOp>(loc);
            });
      };
      emit(0);
      return success(!e.invalid);
    }

    LogicalResult atomic(Operation &op, StringRef kind) {
      auto base = op.getOperand(0);
      auto element = getElementTypeOrSelf(base);
      if (kind == "add" && (element.isF32() || element.isF16()))
        return serialAdd(op);
      if (!getElementTypeOrSelf(base).isSignlessInteger(32))
        return op.emitError("owner atomic requires an i32 view");
      auto tuple = op.getOperand(1);
      auto keys = e.keys(tuple);
      unsigned dims = 0;
      for (auto k : keys)
        dims = std::max(dims, unsigned(rank(k)));
      Element::Local layout;
      int64_t count = 1;
      for (unsigned d = 0; d < dims; ++d) {
        APInt size;
        if (!matchPattern(e.keyExtent(tuple, d, dims),
                          m_ConstantInt(&size)) ||
            size.isNegative() ||
            __builtin_mul_overflow(count, size.getSExtValue(), &count) ||
            count > 4096)
          return op.emitError("owner-local atomic results require bound "
                              "coordinate extents");
        layout.shape.push_back(size.getSExtValue());
      }
      SmallVector<std::pair<Value, bool>> results;
      if (kind == "compare_exchange") {
        for (auto *user : op.getUsers()) {
          if (user->getName().getStringRef() != "kir.project")
            return op.emitError("CAS record must be projected");
          auto key = user->getAttrOfType<StringAttr>("key");
          if (!key || (key != "success" && key != "old_value"))
            return op.emitError("invalid CAS projection");
          results.emplace_back(user->getResult(0), key == "success");
        }
      } else if (op.getNumResults())
        results.emplace_back(op.getResult(0), false);
      for (auto [result, flag] : results)
        if (rank(result))
          e.tensors[result] = layout;
      for (int64_t i = 0; i < count; ++i) {
        auto at = e.elementCoords(layout, i);
        Coords operands{base};
        for (Value k : keys)
          operands.push_back(e.keyIndex(k, at));
        for (Value data : op.getOperands().drop_front(2))
          operands.push_back(e.get(data, e.broadcast(data, at)));
        Value old = b.create<OrderedOwnerAtomic>(l, TypeRange{b.getI32Type()},
                        operands,
                        ArrayRef<NamedAttribute>{b.getNamedAttr("kind", b.getStringAttr(kind)),
                         b.getNamedAttr("ordering", op.getAttr("ordering"))})
                        ->getResult(0);
        for (auto [result, flag] : results) {
          Value value = flag ? Value(b.create<arith::CmpIOp>(
                                   l, arith::CmpIPredicate::eq, old,
                                   operands[operands.size() - 2]))
                             : old;
          if (rank(result))
            e.tensors[result].slots.push_back(value);
          else
            e.env[result] = {value, {}};
        }
      }
      return success();
    }

    LogicalResult lower(kir::load source) { return atomic(*source, "load"); }
    LogicalResult lower(kir::store source) { return atomic(*source, "store"); }
    LogicalResult lower(kir::rmw source) {
      return atomic(*source, source->getAttrOfType<StringAttr>("mode").getValue());
    }
    LogicalResult lower(kir::compare_exchange source) {
      return atomic(*source, "compare_exchange");
    }

    LogicalResult lower(scatter_reduce source) {
      Operation &op = *source;
      Value dest = op.getOperand(0);
      auto abi =
          llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
      if (!abi)
        return op.emitError() << llvm::toString(abi.takeError());
      bool inout =
          (*abi->getAsArray())[cast<BlockArgument>(dest).getArgNumber()]
              .getAsObject()
              ->getString("direction") == "InOut";
      Coords owners;
      auto rank = cast<MemRefType>(dest.getType()).getRank();
      std::function<void()> each = [&]() {
        if (owners.size() == rank) {
          pass.scatterMember(e, &op, dest, owners, inout, true);
          return;
        }
        auto *outer = b.getInsertionBlock();
        b.create<scf::ForOp>(
            l, e.index(0), e.viewDim(dest, owners.size()), e.index(1),
            ValueRange{},
            [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(at, outer);
              owners.push_back(iv);
              each();
              owners.pop_back();
              b.create<scf::YieldOp>(loc);
            });
      };
      each();
      return success();
    }

    LogicalResult lower(ScatterUnique source) {
      Operation &op = *source;
      Value dest = op.getOperand(0), tuple = op.getOperand(1);
      auto keys = e.keys(tuple);
      unsigned dims = 0;
      for (Value k : keys)
        dims = std::max(dims, unsigned(rank(k)));
      Coords at;
      std::function<void(unsigned)> scatter = [&](unsigned d) {
        auto *outer = b.getInsertionBlock();
        if (d < dims) {
          auto size = e.keyExtent(tuple, d, dims);
          b.create<scf::ForOp>(
              l, e.index(0), size, e.index(1), ValueRange{},
              [&](OpBuilder &inner, Location loc, Value i, ValueRange) {
                OpBuilder::InsertionGuard guard(b);
                e.enter(inner, outer);
                at.push_back(i);
                scatter(d + 1);
                at.pop_back();
                b.create<scf::YieldOp>(loc);
              });
          return;
        }
        auto valid = op.getOperand(2);
        b.create<scf::IfOp>(
            l, e.get(valid, e.broadcast(valid, at)),
            [&](OpBuilder &inner, Location loc) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(inner, outer);
              Coords indices;
              for (Value k : keys)
                indices.push_back(e.keyIndex(k, at));
              auto src = op.getOperand(3);
              auto x = e.storeElement(dest, src, at);
              if (x.getType().isIndex())
                x = b.create<arith::IndexCastOp>(loc, b.getI64Type(), x);
              // The source is a typed scatter_unique. Preserve its global
              // disjointness contract after projecting each valid address.
              auto store = b.create<memref::StoreOp>(loc, x, dest, indices);
              store->setAttr("kir.disjoint_write", b.getUnitAttr());
              b.create<scf::YieldOp>(loc);
            });
      };
      scatter(0);
      return success();
    }

    LogicalResult lower(view_store op) {
      if (auto found = beforePublication.find(op); found != beforePublication.end())
        for (auto scalar : found->second)
          e.get(scalar, {});
      publish(*op);
      return success();
    }
    LogicalResult lower(Require op) {
      APInt c;
      if (!matchPattern(e.get(op.getCondition(), {}), m_ConstantInt(&c)) || c.isZero())
        return op.emitError("unproven bound call requirement");
      return success();
    }
    LogicalResult lower(Assume) { return success(); }
    LogicalResult lower(Forall op) {
      if (loop && llvm::is_contained(parallelNest, op.getOperation()))
        return convert(op.getBody().front());
      return formLoop(*op, {});
    }

    // Project all consumers of a record reduction at the same coordinate.
    // One field can be published while another feeds the next iteration.
    // Capturing the yield as separate scalar slots instead would rebuild
    // the reduction per slot, independently of the published projection.
    bool formPublishedCarry(scf::ForOp time) {
      if (dialect != "cpu" || partition || !freeCoordinates.empty() ||
          time.getNumResults() != 1 || rank(time.getResult(0)) != 1 ||
          !Element::nativePrivateElement(getElementTypeOrSelf(time.getResult(0))))
        return false;
      auto input = time.getInitArgs().front().getDefiningOp<view_load>();
      auto trailing = [](StringRef layout) {
        return layout.ends_with("a") && layout.drop_back().find_first_not_of('i') == StringRef::npos;
      };
      if (!input || !trailing(input.getLayout()))
        return false;
      auto width = boundExtent(input.getBase(), input.getLayout().size() - 1, facts);
      if (!width || *width <= 1 || *width > 4096)
        return false;
      view_store output;
      reduce fold;
      auto &body = *time.getBody();
      for (auto &op : body.without_terminator()) {
        if (auto store = dyn_cast<view_store>(op)) {
          if (output || !trailing(store.getLayout()) || rank(store.getValue()) != 1 ||
              boundExtent(store.getBase(), store.getLayout().size() - 1, facts) != width ||
              !disjointDestination(fn, store.getBase(), facts) ||
              getElementTypeOrSelf(store.getValue()) != getElementTypeOrSelf(store.getBase()))
            return false;
          output = store;
        } else if (auto r = dyn_cast<reduce>(op)) {
          if (fold || !r->getOperand(0).getDefiningOp<Pack>() ||
              !r->getOperand(1).getDefiningOp<Pack>() || !isMemoryEffectFree(r))
            return false;
          fold = r;
        } else if (!isa<view_load>(op) && (op.getNumRegions() || !isMemoryEffectFree(&op))) {
          return false;
        }
      }
      if (!fold || !output || input.getBase() == output.getBase() ||
          llvm::any_of(output.getBase().getUsers(), [&](Operation *user) {
            return user != output && time->isProperAncestor(user);
          }))
        return false;
      Value state = time.getRegionIterArgs().front(), update = time.getYieldedValues().front();
      // Only elementwise projections preserve the destination coordinate.
      // A slice, gather or scan between the fold and either sink must keep
      // its original evaluation domain.
      auto shares = [&](auto &&self, Value x) -> bool {
        if (auto project = x.getDefiningOp<Project>())
          return project->getOperand(0).getDefiningOp() == fold;
        auto map = x.getDefiningOp<Map>();
        return map && rank(x) == 1 && llvm::any_of(map.getInputs(), [&](Value v) {
          return self(self, v);
        });
      };
      if (!shares(shares, output.getValue()) || !shares(shares, update) ||
          getConstantIntValue(e.extent(update, 0)) != width ||
          getConstantIntValue(e.extent(output.getValue(), 0)) != width)
        return false;
      auto loc = time.getLoc();
      auto elem = getElementTypeOrSelf(state);
      auto row = MemRefType::get({*width}, elem);
      Value current, next;
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(&owner);
        current = b.create<memref::AllocaOp>(loc, row);
        next = b.create<memref::AllocaOp>(loc, row);
      }
      auto each = [&](auto emit) {
        auto *outer = b.getInsertionBlock();
        auto columns = b.create<scf::ForOp>(loc, e.index(0), e.index(*width), e.index(1));
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(columns.getBody());
        e.parent[columns.getBody()] = outer;
        Value j = columns.getInductionVar();
        e.nonnegative.insert(j);
        emit(j);
      };
      each([&](Value j) {
        b.create<memref::StoreOp>(loc, e.get(time.getInitArgs().front(), {j}), current, j);
      });
      auto *outer = b.getInsertionBlock();
      auto steps = b.create<scf::ForOp>(loc, e.get(time.getLowerBound(), {}),
          e.get(time.getUpperBound(), {}), e.get(time.getStep(), {}));
      steps->setAttr("kir.sequential_state", b.getUnitAttr());
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(steps.getBody());
        e.parent[steps.getBody()] = outer;
        e.env[time.getInductionVar()] = {steps.getInductionVar(), {}};
        e.tensors[state] = Element::Local{{*width}, {}, current, true};
        Coords prefix;
        for (Value v : output.getCoordinates())
          prefix.push_back(e.get(v, {}));
        each([&](Value j) {
          Value value = e.storeElement(output.getBase(), output.getValue(), {j});
          Value carried = e.get(update, {j});
          prefix.push_back(j);
          b.create<memref::StoreOp>(output.getLoc(), value, output.getBase(), prefix);
          prefix.pop_back();
          b.create<memref::StoreOp>(loc, carried, next, j);
        });
        // Reads of the old state can depend on any coordinate. Commit
        // only after the complete next row has been evaluated.
        each([&](Value j) {
          Value carried = b.create<memref::LoadOp>(loc, next, j);
          b.create<memref::StoreOp>(loc, carried, current, j);
        });
        e.env.erase(time.getInductionVar());
        e.tensors.erase(state);
      }
      e.tensors[time.getResult(0)] = Element::Local{{*width}, {}, current, true};
      return true;
    }

    LogicalResult lower(scf::ForOp op) {
      // The fold is a pure tensor producer. Its input views have already
      // been bound at the original program point. ProjectForResult selects
      // the transitive live fields of the requested publication coordinate.
      if (op->hasAttr("kir.segment_fold") && isMemoryEffectFree(op))
        return success();
      if (formPublishedCarry(op))
        return success(!e.invalid);
      if (e.formLaneCarry(op))
        return success();
      if (e.memberCarries.contains(op)) return success();
      if (dialect == "block" && residentMembers && independentMemberCarry(op, fn)) {
        e.memberCarries.insert(op);
        return success();
      }
      return formLoop(*op, op);
    }
    LogicalResult formLoop(Operation &op, scf::ForOp scfLoop) {
      if (!scfLoop && op.getNumOperands() != 1)
        return op.emitError("expected a single nested domain");
      Element::Range r =
          scfLoop ? Element::Range{e.get(scfLoop.getLowerBound(), {}),
                                   e.get(scfLoop.getUpperBound(), {}),
                                   e.get(scfLoop.getStep(), {})}
                  : e.range(op.getOperand(0));
      auto *outer = b.getInsertionBlock();
      LogicalResult ok = success();
      Coords init;
      SmallVector<Element::Local> layouts;
      // Carry narrow floating storage as raw bits. This preserves signed
      // zeros and NaN payloads across scalar loop-result transport.
      auto packBits = [&](Value x) -> Value {
        if (!integerNarrowCarry ||
            (!x.getType().isBF16() && !x.getType().isF16()))
          return x;
        return b.create<arith::ExtUIOp>(
            l, b.getI32Type(),
            b.create<arith::BitcastOp>(l, b.getI16Type(), x));
      };
      if (scfLoop)
        for (auto x : scfLoop.getInitArgs()) {
          auto t = e.capture(x);
          if (failed(t))
            return op.emitError(
                "carried tensor requires a bound owner-local shape");
          for (Value slot : t->slots)
            init.push_back(packBits(slot));
          layouts.push_back(std::move(*t));
        }
      unsigned carried = init.size();
      auto bind = [&](ValueRange values, ValueRange state) {
        for (auto [x, t] : llvm::zip(values, layouts)) {
          unsigned size = t.slots.size();
          Coords slots;
          auto type = getElementTypeOrSelf(x);
          for (Value s : state.take_front(size))
            slots.push_back(
                integerNarrowCarry && (type.isF16() || type.isBF16())
                    ? Value(b.create<arith::BitcastOp>(
                          l, type,
                          b.create<arith::TruncIOp>(l, b.getI16Type(), s)))
                    : s);
          if (rank(x)) {
            auto &snapshot = e.tensors[x];
            snapshot.shape = t.shape;
            snapshot.slots = std::move(slots);
          } else {
            e.env[x] = {slots.front(), {}};
          }
          state = state.drop_front(size);
        }
      };
      llvm::append_range(init, e.slots());
      auto loopOut = b.create<scf::ForOp>(
          l, r.start, r.stop, r.step, init,
          [&](OpBuilder &at, Location loc, Value i, ValueRange states) {
            OpBuilder::InsertionGuard g(b);
            e.enter(at, outer);
            if (scfLoop)
              bind(scfLoop.getRegionIterArgs(), states);
            e.restoreSlots(states.drop_front(carried));
            auto &inner = op.getRegion(0).front();
            auto iv = inner.getArgument(0);
            e.env[iv] = {i, {}};
            auto positiveStart = [&]() {
              auto add = r.start.getDefiningOp<arith::AddIOp>();
              if (!add)
                return false;
              auto bound = e.inductionLimits.find(add.getLhs());
              return bound != e.inductionLimits.end() && bound->second <= INT32_MAX &&
                     getConstantIntValue(add.getRhs()) == 1;
            };
            APInt lb;
            if ((matchPattern(r.start, m_ConstantInt(&lb)) &&
                 !lb.isNegative()) || positiveStart()) {
              e.nonnegative.insert(i);
              if (auto stop = getConstantIntValue(r.stop);
                  stop && *stop > 0 && getConstantIntValue(r.step) == 1)
                e.inductionLimits[i] = *stop;
            }
            ok = convert(inner);
            Coords yield;
            if (succeeded(ok))
              for (auto [x, t] :
                   llvm::zip(inner.back().getOperands(), layouts))
                for (unsigned j = 0; j < t.slots.size(); ++j)
                  yield.push_back(
                      packBits(e.get(x, e.elementCoords(t, j))));
            llvm::append_range(yield, e.slots());
            e.inductionLimits.erase(i);
            e.env.erase(iv);
            b.create<scf::YieldOp>(loc, yield);
          });
      if (failed(ok))
        return failure();
      // Keep the original free axis when a parallel domain is initially
      // serialized. A target must still prove independent publications
      // before distributing it. An ordered induction has no such axis.
      if (!scfLoop && loop && dialect == "block")
        loopOut->setAttr("kir.parallel_member", b.getUnitAttr());
      if (!scfLoop && !loop)
        if (auto *source = op.getOperand(0).getDefiningOp())
          if (auto axis = source->getAttrOfType<DenseI64ArrayAttr>("kir.bound_axis"))
            loopOut->setAttr("kir.parallel_axis", axis);
      // A built-in commutative scalar operator does not change the
      // traversal requested by an ordered loop. Outer owner and column
      // vectorization remain independent of this recurrence.
      if (scfLoop && scfLoop.getNumRegionIterArgs() && !scfLoop->hasAttr("kir.moments"))
        loopOut->setAttr("kir.sequential_state", b.getUnitAttr());
      if (dialect == "block" && scfLoop && scfLoop->hasAttr("kir.indexed_reduction"))
        loopOut->setAttr("block.indexed_reduction", b.getUnitAttr());
      if (scfLoop && scfLoop->hasAttr("kir.moments") &&
          loopOut.getNumResults() == 3) {
        loopOut->setAttr((Twine(dialect) + ".moments").str(), b.getUnitAttr());
        for (auto delta : loopOut.getBody()->getOps<arith::SubFOp>())
          if (delta->removeAttr("kir.moment_sample"))
            delta->setAttr((Twine(dialect) + ".moment_sample").str(), b.getUnitAttr());
      }
      bind(op.getResults(), loopOut.getResults());
      e.restoreSlots(loopOut.getResults().drop_front(carried));
      return success();
    }
    LogicalResult lower(view_load source) { return snapshot(*source); }
    LogicalResult lower(Gather source) { return snapshot(*source); }
    LogicalResult snapshot(Operation &op) {
      auto base = dyn_cast<BlockArgument>(op.getOperand(0));
      if (!base || base.getOwner() != &fn.front())
        return op.emitError("expected external input");
      // A deferred load can only be scalarized across stores when its
      // captured view is immutable over this execution.
      if (!consumedBeforeStore(op, facts) && !terminalRead(&op) &&
          llvm::any_of(base.getUsers(), [](Operation *use) {
            auto n = use->getName().getStringRef();
            return n == "kir.view_store" || n.starts_with("kir.atomic.") ||
                   n.starts_with("kir.scatter_");
          })) {
        auto v = op.getResult(0);
        if (rank(v)) {
          SmallVector<Value> scalars;
          if (auto *final = finalPointwiseWrite(op, owner.getParentOp(), facts, scalars)) {
            beforePublication.try_emplace(final, std::move(scalars));
            return success();
          }
          SmallVector<Operation *> projected;
          if (dialect == "block" && residentMembers &&
              projectedReadsBeforeWrite(op, facts, projected)) {
            projectedReads.insert(projected.begin(), projected.end());
            return success();
          }
          auto copy = captureSnapshot(v);
          if (failed(copy))
            return op.emitError(
                "snapshot requires a bound owner-local shape");
          e.tensors[v] = std::move(*copy);
        } else {
          e.env[v] = {e.get(v, {}), {}};
        }
      }
      return success();
    }
    LogicalResult lower(scf::WhileOp op) {
      auto body = [&](Block &block) { return convert(block); };
      return success(succeeded(e.whileState(op, body)) && !e.invalid);
    }
    // A reduced vector broadcast over a second axis costs a fold per
    // destination cell when projected lazily. Bound the surviving axis
    // from the captured inputs, including singleton broadcast operands.
    // The capacity is not the extent of a shrinking window.
    int64_t projectionCapacity(Value v, int axis, unsigned depth = 0) {
      auto type = dyn_cast<RankedTensorType>(v.getType());
      if (!type || axis < 0 || axis >= type.getRank() || depth > 6)
        return -1;
      if (!type.isDynamicDim(axis))
        return type.getDimSize(axis);
      auto saved = e.tensors.find(v);
      if (saved != e.tensors.end())
        return saved->second.shape[axis];
      auto map = v.getDefiningOp<Map>();
      if (!map)
        return -1;
      int64_t bound = 1;
      for (Value input : map->getOperands()) {
        int d = axis + rank(input) - rank(v);
        if (d < 0)
          continue;
        int64_t size = projectionCapacity(input, d, depth + 1);
        if (size < 0)
          return -1;
        bound = std::max(bound, size);
      }
      return bound;
    }

    void saveBroadcast(reduce op) {
      if (dialect != "block" || !residentMembers || !displacedWords ||
          (loop && !singletonDomain()) || !op->getParentOfType<scf::ForOp>() ||
          projectedReads.count(op) || op->getNumResults() != 1)
        return;
      Value v = op->getResult(0), source = op->getOperand(0);
      Type element = getElementTypeOrSelf(v);
      if (rank(v) != 1 || rank(source) != 2 || !acceptsBacking(element))
        return;
      auto expanded = [&](Operation *user) {
        if (user->getBlock() != op->getBlock() || user->getNumResults() != 1 ||
            rank(user->getResult(0)) != 2)
          return false;
        if (isa<Map>(user))
          return true;
        if (user->getName().getStringRef() != "kir.slice")
          return false;
        auto axes = user->getAttrOfType<StringAttr>("layout").getValue();
        return (axes == "na" || axes == "an") &&
               llvm::any_of(user->getUsers(), [](Operation *use) { return isa<Map>(use); });
      };
      if (!llvm::any_of(v.getUsers(), expanded))
        return;
      int64_t axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
      int64_t n = projectionCapacity(source, 1 - axis);
      // The scratch budget counts 32-bit words. The allocation and its
      // index remain in units of the original reduction result type.
      if (n < 2 || n > 4096) return;
      int64_t words = n * (element.isF64() ? 2 : 1);
      if (words > pass.privateElements - displacedWords || words > INT32_MAX - privateWords)
        return;
      snapshotElement = element;
      displacedWords += words;
      Value storage = e.allocatePrivate(owner, n, snapshotElement, {});
      Value length = e.extent(v, 0);
      auto *outer = b.getInsertionBlock();
      b.create<scf::ForOp>(l, e.index(0), length, e.index(1), ValueRange{},
          [&](OpBuilder &at, Location where, Value i, ValueRange) {
            OpBuilder::InsertionGuard guard(b);
            e.enter(at, outer);
            e.privateWrite(storage, i, e.get(v, {i}));
            b.create<scf::YieldOp>(where);
          });
      e.tensors[v] = Element::Local{{n}, {}, storage};
    }

    LogicalResult lower(reduce op) {
      if (!op->use_empty() && op.getValues().front().getType().isIntOrIndexOrFloat()) {
        // Bind scalar reductions in source order before later publications.
        e.get(op.getValues().front(), {});
        return success();
      }
      saveBroadcast(op);
      (void)e.packLoopInput(*op, owner, parallelNest);
      return success();
    }
    LogicalResult lower(Map op) {
      (void)e.packLoopInput(*op, owner, parallelNest);
      return success();
    }
    LogicalResult lower(reduce_by_key op) {
      (void)e.materializeKeys(*op, owner);
      return success();
    }

  };

  LogicalResult formOrderedOwners(func::FuncOp fn, Operation *loop) {
    if (loop && dialect == "block" && residentMembers && facts) {
      auto stores = loop->getRegion(0).front().without_terminator();
      for (Operation &op : llvm::make_early_inc_range(stores))
        if (op.getName().getStringRef() == "kir.view_store" &&
            independentBuckets(fn, op, &*facts))
          fusePrivateReduction(fn, op, &*facts);
    }
    if (dialect == "block" && residentMembers)
      promoteSlotLoops(fn);
    flattenState(fn, (dialect == "cpu" || (dialect == "block" && residentMembers)) &&
                         !fn->hasAttr("kir.strict_numerics") &&
                         fn->getAttrOfType<StringAttr>("kir.normalization") != "source",
                 recordBuilder != nullptr);
    foldPanelFields(fn);
    // Multiple owners could race on floating updates. Keep a single owner
    // unless a preceding transformation already proved a private partition.
    if (loop && loop->walk([](kir::rmw update) {
          auto element = getElementTypeOrSelf(update->getOperand(0));
          return (element.isF32() || element.isF16())
                     ? WalkResult::interrupt() : WalkResult::advance();
        }).wasInterrupted())
      loop = nullptr;
    auto domain = analyzeOwnerDomain(fn, dyn_cast_or_null<Forall>(loop),
                                     dialect == "block", facts ? &*facts : nullptr);
    if (failed(domain))
      return failure();
    loop = domain->serial ? nullptr : domain->parallel.front().getOperation();
    auto parallelNest = llvm::map_to_vector(domain->parallel, [](Forall axis) {
      return axis.getOperation();
    });
    Coords bases;
    SmallVector<int64_t> axes;
    for (auto [base, axis] : domain->axes) {
      bases.push_back(base);
      axes.push_back(axis);
    }
    const auto &tileStores = domain->tiledStores;
    auto &freeAxes = domain->freeAxes;
    bool bucketFirst = domain->bucketFirst;
    SmallVector<Operation *> old;
    for (auto &op : fn.front().without_terminator())
      old.push_back(&op);
    Element e(old.front(), fn, facts ? &*facts : nullptr, dialect,
              residentMembers);
    e.memberCarries.insert(domain->pointwiseCarries.begin(), domain->pointwiseCarries.end());
    e.mappedRowGuards = mappedRowGuards;
    e.recordBuilder = recordBuilder;
    auto &b = e.b;
    auto l = e.loc;
    physicalIndices(fn);
    auto &bb = ownerBody(b, l, bases, axes);
    b.setInsertionPointToStart(&bb);
    auto &body = loop ? loop->getRegion(0).front() : fn.front();
    DenseMap<unsigned, Value> freeCoordinates;
    auto *partition = domain->partition ? &*domain->partition : nullptr;
    Value partitionPosition, partitionMember;
    if (bucketFirst) {
      Value row = bb.addArgument(b.getIndexType(), l);
      freeCoordinates[freeAxes.front()] = row;
      e.nonnegative.insert(row);
    }
    if (loop)
      for (auto *axisLoop : parallelNest) {
        auto iv = axisLoop->getRegion(0).front().getArgument(0);
        if (auto &flat = domain->linear) {
          SmallVector<Value> digits;
          Value ordinal;
          for (auto radix : flat->radices) {
            Value digit = bb.addArgument(b.getIndexType(), l);
            digits.push_back(digit);
            e.nonnegative.insert(digit);
            ordinal = ordinal ? b.createOrFold<arith::AddIOp>(l,
                b.createOrFold<arith::MulIOp>(l, ordinal, e.index(radix)), digit) : digit;
          }
          for (auto [value, d] : flat->digits)
            e.env[value] = {digits[d], {}};
          e.env[iv] = {ordinal, {}};
          e.nonnegative.insert(ordinal);
          continue;
        }
        Value mapped = bb.addArgument(b.getIndexType(), l);
        if (partition && partition->loop == axisLoop) {
          Value width = e.index(partition->width);
          partitionPosition = mapped;
          partitionMember = b.create<arith::RemUIOp>(l, mapped, width);
          mapped = b.create<arith::DivUIOp>(l, mapped, width);
          e.nonnegative.insert(partitionPosition);
          e.nonnegative.insert(partitionMember);
        }
        e.env[iv] = {mapped, {}};
        e.nonnegative.insert(mapped);
      }
    for (auto axis : freeAxes) {
      if (bucketFirst) break;
      Value v = bb.addArgument(b.getIndexType(), l);
      freeCoordinates[axis] = v;
      e.nonnegative.insert(v);
    }
    scf::IfOp leader;
    if (!loop) {
      auto iv = bb.addArgument(b.getIndexType(), l);
      // Only a declared singleton is also a singleton when the owner IR
      // is replayed without call facts. A runtime binding of one still
      // needs the guard that proves unique publication to the verifier.
      if (bases.size() != 1 || boundExtent(bases.front(), axes.front(), nullptr) != 1) {
        Value first =
            b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, iv, e.index(0));
        leader = b.create<scf::IfOp>(l, first, false);
        e.parent[leader.thenBlock()] = &bb;
        b.setInsertionPoint(leader.thenYield());
      }
    }
    OrderedBody conversion{*this, e, bb, loop, parallelNest, tileStores,
                           freeCoordinates, partition, partitionPosition,
                           partitionMember, domain->slicePublications};
    conversion.apply.applyDefaultCostModel();
    if (!loop) {
      if (failed(conversion.convert(body)))
        return failure();
      if (leader)
        b.setInsertionPointAfter(leader);
    } else
      for (auto *op : old) {
        if (op == loop) {
          if (failed(conversion.convert(body)))
            return failure();
        } else if (auto require = dyn_cast<Require>(op)) {
          if (failed(conversion.lower(require)))
            return failure();
        } else if (!isMemoryEffectFree(op) && !isa<view_load, Assume>(op))
          return op->emitError("multiple effectful owner domains");
      }
    if (e.invalid)
      return failure();
    b.create<OwnerEnd>(l);
    fn->setAttr(
        "kir.domain_arg",
        b.getI64IntegerAttr(cast<BlockArgument>(bases[0]).getArgNumber()));
    for (auto *op : llvm::reverse(old))
      op->erase();
    fn->removeAttr("kir.structured");
    optimizeOwner(fn);
    return success();
  }
  // A full key tensor supplies the parallel iteration domain for an associative
  // integer update. Read-only sources must remain independent of the writes.
  FailureOr<bool> scatterAtomics(func::FuncOp fn, Operation &scatter,
                                 ArrayRef<Operation *> originals) {
    auto dst = cast<BlockArgument>(scatter.getOperand(0));
    if (!facts || !getElementTypeOrSelf(dst).isSignlessInteger(32))
      return false;
    auto &combine = scatter.getRegion(0).front();
    auto *binary = binaryCombine(combine);
    if (!binary)
      return false;
    auto code = binary->getAttrOfType<StringAttr>("opcode").getValue();
    auto kind = llvm::StringSwitch<StringRef>(code)
                    .Case("add", "add")
                    .Case("minimum", "min")
                    .Case("maximum", "max")
                    .Case("bit_and", "and")
                    .Case("bit_or", "or")
                    .Case("bit_xor", "xor")
                    .Default("");
    if (kind.empty())
      return false;
    auto alias = [&](Value view) -> std::optional<int64_t> {
      auto arg = dyn_cast<BlockArgument>(view);
      if (!arg || arg.getArgNumber() >= facts->arguments.size())
        return {};
      auto *obj = facts->arguments[arg.getArgNumber()].getAsObject();
      return obj ? obj->getInteger("alias_group") : std::nullopt;
    };
    auto group = alias(dst);
    if (!group || *group < 0)
      return false;
    for (auto *op : originals) {
      if (op->getName().getStringRef() != "kir.view_load")
        continue;
      auto other = alias(op->getOperand(0));
      if (!other || *other < 0 || *other == *group)
        return false;
    }
    Element e(originals.front(), fn, &*facts, dialect);
    e.mappedRowGuards = mappedRowGuards;
    auto &b = e.b;
    auto loc = e.loc;
    auto keys = e.keys(scatter.getOperand(1));
    auto *source = keys.front().getDefiningOp();
    if (!source || source->getName().getStringRef() != "kir.view_load" ||
        !llvm::all_of(source->getAttrOfType<StringAttr>("layout").getValue(),
                      [](char c) { return c == 'a'; }))
      return false;
    Value base = source->getOperand(0);
    auto *shape = facts->shapeOf(base);
    if (!shape || shape->empty())
      return false;
    if (keys.size() != 1)
      return false;
    physicalIndices(fn);
    Coords captures(shape->size(), base);
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < shape->size(); ++i)
      axes.push_back(i);
    auto &body = ownerBody(b, loc, captures, axes);
    Coords coords;
    for (size_t i = 0; i < shape->size(); ++i)
      coords.push_back(body.addArgument(b.getIndexType(), loc));
    b.setInsertionPointToStart(&body);
    auto valid = scatter.getOperand(2);
    auto mask = e.get(valid, e.broadcast(valid, coords));
    b.create<scf::IfOp>(loc, mask, [&](OpBuilder &at, Location l) {
      OpBuilder::InsertionGuard guard(b);
      e.enter(at, &body);
      auto key = e.keyIndex(keys.front(), coords);
      Value inside = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key,
                                             e.viewDim(dst, 0));
      auto *outer = b.getInsertionBlock();
      b.create<scf::IfOp>(l, inside, [&](OpBuilder &inner, Location l) {
        OpBuilder::InsertionGuard guard(b);
        e.enter(inner, outer);
        auto src = scatter.getOperand(3);
        Value term = e.get(src, e.broadcast(src, coords));
        b.create<OrderedOwnerAtomic>(l, TypeRange{b.getI32Type()},
            ValueRange{dst, key, term},
            ArrayRef<NamedAttribute>{b.getNamedAttr("ordering", b.getStringAttr("relaxed")),
             b.getNamedAttr("kind", b.getStringAttr(kind))});
        b.create<scf::YieldOp>(l);
      });
      b.create<scf::YieldOp>(l);
    });
    b.create<OwnerEnd>(loc);
    if (e.invalid)
      return failure();
    fn->setAttr("kir.domain_arg",
                b.getI64IntegerAttr(cast<BlockArgument>(base).getArgNumber()));
    fn->removeAttr("kir.structured");
    for (auto *op : llvm::reverse(originals))
      op->erase();
    return true;
  }

  // Each destination owner combines its matching updates in source order.
  // A destination without a contribution is never written.
  void scatterMember(Element &e, Operation *op, Value dest,
                     ArrayRef<Value> owners, bool inout, bool accumulate) {
    auto &b = e.b;
    auto l = e.loc;
    auto mem = cast<MemRefType>(dest.getType());
    Value init = accumulate
                     ? (inout ? Value(b.create<memref::LoadOp>(l, dest, owners))
                              : e.get(op->getOperand(4), {}))
                     : Value(b.create<arith::ConstantOp>(
                           l, b.getZeroAttr(mem.getElementType())));
    Coords cs;
    auto key = op->getOperand(1);
    auto keys = e.keys(key);
    int dims = 0;
    for (Value k : keys)
      dims = std::max(dims, rank(k));
    // A complete iota key is injective along its source axis. For an
    // owner-computes scatter, only that owner's coordinate can contribute.
    SmallVector<Value> fixed(dims);
    for (auto [destAxis, part] : llvm::enumerate(keys)) {
      int sourceAxis = dims - rank(part);
      auto *indices = part.getDefiningOp();
      if (indices && indices->getName().getStringRef() == "kir.slice") {
        auto layout = indices->getAttrOfType<StringAttr>("layout").getValue();
        if (layout.count('a') != 1 ||
            layout.find_first_not_of("an") != StringRef::npos)
          continue;
        sourceAxis += layout.find('a');
        indices = indices->getOperand(0).getDefiningOp();
      }
      if (!indices || indices->getName().getStringRef() != "kir.indices")
        continue;
      auto *domain = indices->getOperand(0).getDefiningOp();
      if (!domain || domain->getName().getStringRef() != "kir.domain")
        continue;
      auto r = e.range(domain->getResult(0));
      auto size = boundExtent(dest, destAxis, e.facts);
      if (!size || *size <= 1 || !e.equivalent(r.start, e.index(0)) ||
          !e.equivalent(r.step, e.index(1)) ||
          !e.equivalent(r.stop, e.index(*size)) ||
          !e.equivalent(e.keyExtent(key, sourceAxis, dims), e.index(*size)))
        continue;
      fixed[sourceAxis] = owners[destAxis];
    }
    std::function<Coords(int, ValueRange)> fold = [&](int d,
                                                      ValueRange st) -> Coords {
      auto *parent = b.getInsertionBlock();
      if (d < dims) {
        if (fixed[d]) {
          cs.push_back(fixed[d]);
          auto next = fold(d + 1, st);
          cs.pop_back();
          return next;
        }
        auto loop = b.create<scf::ForOp>(
            l, e.index(0), e.keyExtent(key, d, dims), e.index(1), st,
            [&](OpBuilder &at, Location loc, Value i, ValueRange state) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(at, parent);
              cs.push_back(i);
              auto next = fold(d + 1, state);
              cs.pop_back();
              b.create<scf::YieldOp>(loc, next);
            });
        return Coords(loop.getResults().begin(), loop.getResults().end());
      }
      Value valid =
          e.get(op->getOperand(2), e.broadcast(op->getOperand(2), cs));
      for (auto [k, owner] : llvm::zip(keys, owners))
        valid = b.create<arith::AndIOp>(
            l, valid,
            b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                    e.keyIndex(k, cs), owner));
      auto update = b.create<scf::IfOp>(
          l, valid,
          [&](OpBuilder &at, Location loc) {
            OpBuilder::InsertionGuard guard(b);
            e.enter(at, parent);
            auto x = op->getOperand(3);
            Value val = e.get(x, e.broadcast(x, cs));
            if (accumulate) {
              auto &combine = op->getRegion(0).front();
              e.env[combine.getArgument(0)] = {st[0], {}};
              e.env[combine.getArgument(1)] = {val, {}};
              val = e.get(combine.back().getOperand(0), {});
            }
            b.create<scf::YieldOp>(loc, val);
          },
          [&](OpBuilder &at, Location loc) {
            at.create<scf::YieldOp>(loc, st[0]);
          });
      return {update.getResult(0), b.create<arith::OrIOp>(l, st[1], valid)};
    };
    auto result =
        fold(0, Coords{init, b.create<arith::ConstantIntOp>(l, 0, 1)});
    b.create<scf::IfOp>(l, result[1], [&](OpBuilder &at, Location loc) {
      at.create<memref::StoreOp>(loc, result[0], dest, owners);
      at.create<scf::YieldOp>(loc);
    });
  }
  // In a Cartesian scatter, an identity key is an independent output
  // partition. Traverse the indirect key once per feature, rather than
  // searching every key separately for each destination cell.
  bool featureScatter(func::FuncOp fn, Operation *op, ArrayRef<Operation *> old) {
    if (!facts || fn->hasAttr("kir.strict_numerics"))
      return false;
    Value dst = op->getOperand(0);
    auto *pair = op->getOperand(1).getDefiningOp();
    bool atomic = isa<kir::rmw>(op);
    auto *src = op->getOperand(atomic ? 2 : 3).getDefiningOp();
    auto is = [](Operation *v, StringRef n) { return v && v->getName().getStringRef() == n; };
    if (!is(pair, "kir.pack") || pair->getNumOperands() != 2 ||
        !is(src, "kir.view_load") || src->getAttrOfType<StringAttr>("layout") != "aa" ||
        !cast<MemRefType>(dst.getType()).getElementType().isF32())
      return false;
    if (atomic) {
      // A private feature owner may serialize relaxed updates when neither
      // their order nor their individual return values can be observed.
      if (!op->use_empty() || op->getAttrOfType<StringAttr>("mode") != "add" ||
          op->getAttrOfType<StringAttr>("ordering") != "relaxed")
        return false;
    } else {
      auto *valid = op->getOperand(2).getDefiningOp();
      auto *add = binaryCombine(op->getRegion(0).front(), "add");
      if (!is(valid, "kir.constant") ||
          valid->getAttrOfType<IntegerAttr>("value") != BoolAttr::get(fn.getContext(), true) ||
          !add || add->hasAttr("denormal-fp-math") ||
          (add->hasAttr("fastmath") && !hasFastMath(add, arith::FastMathFlags::reassoc)))
        return false;
    }
    auto plane = [&](unsigned i, StringRef layout) -> Operation * {
      auto *s = pair->getOperand(i).getDefiningOp();
      return is(s, "kir.slice") && s->getAttrOfType<StringAttr>("layout") == layout
                 ? s->getOperand(0).getDefiningOp() : nullptr;
    };
    auto *keys = plane(0, "an"), *cols = plane(1, "na");
    if (!is(keys, "kir.view_load") || keys->getAttrOfType<StringAttr>("layout") != "a" ||
        !is(cols, "kir.indices"))
      return false;
    auto *range = cols->getOperand(0).getDefiningOp();
    auto lit = [&](Value v, int64_t i) {
      auto *def = v.getDefiningOp();
      return is(def, "kir.constant") && def->getAttrOfType<IntegerAttr>("value").getInt() == i;
    };
    Value values = src->getOperand(0), key = keys->getOperand(0);
    auto elem = cast<MemRefType>(key.getType()).getElementType();
    if (!is(range, "kir.domain") || !lit(range->getOperand(0), 0) ||
        !lit(range->getOperand(2), 1) ||
        !matchesExtent(range->getOperand(1), dst, 1, &*facts) ||
        !matchesExtent(range->getOperand(1), values, 1, &*facts) ||
        !cast<MemRefType>(values.getType()).getElementType().isF32() ||
        (!elem.isSignlessInteger(32) && !elem.isSignlessInteger(64)))
      return false;
    auto n = boundExtent(key, 0, &*facts);
    auto group = [&](Value v) -> std::optional<int64_t> {
      auto arg = dyn_cast<BlockArgument>(v);
      if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts->arguments.size())
        return {};
      auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
      return desc ? desc->getInteger("alias_group") : std::nullopt;
    };
    if (!n || n != boundExtent(values, 0, &*facts) || !group(dst) || !group(key) ||
        !group(values) || *group(key) < 0 || *group(dst) < 0 || *group(values) < 0 ||
        group(key) == group(dst) || group(values) == group(dst))
      return false;
    OpBuilder b(old.front());
    Location loc = op->getLoc();
    auto &body = ownerBody(b, loc, dst, {1});
    Value feature = body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    Value rows = b.createOrFold<memref::DimOp>(loc, dst, 0);
    auto loop = b.create<scf::ForOp>(loc, b.create<arith::ConstantIndexOp>(loc, 0),
        b.create<arith::ConstantIndexOp>(loc, *n), b.create<arith::ConstantIndexOp>(loc, 1),
        ValueRange{}, [&](OpBuilder &at, Location l, Value i, ValueRange) {
          Value k = at.create<arith::IndexCastOp>(l, at.getIndexType(), at.create<memref::LoadOp>(l, key, i));
          Value x = at.create<memref::LoadOp>(l, values, ValueRange{i,feature});
          Value live = at.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult,k,rows);
          at.create<scf::IfOp>(l,live,[&](OpBuilder &nested, Location pos) {
            SmallVector<Value> address{k,feature};
            Value previous = nested.create<memref::LoadOp>(pos,dst,address);
            auto flags = atomic ? arith::FastMathFlags::none : arith::FastMathFlags::reassoc;
            auto sum = nested.create<arith::AddFOp>(pos, previous, x, flags);
            nested.create<memref::StoreOp>(pos,sum,dst,address);
            nested.create<scf::YieldOp>(pos);
          });
          at.create<scf::YieldOp>(l);
        });
    if (!atomic && dialect == "block")
      loop->setAttr("block.scatter_fold", b.getUnitAttr());
    b.create<OwnerEnd>(loc);
    fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(cast<BlockArgument>(dst).getArgNumber()));
    fn->removeAttr("kir.structured");
    for (auto *v : llvm::reverse(old)) v->erase();
    return true;
  }

  // A forward integer count of the validity bits is a stable, injective
  // publication index on the selected subset. The rank is the carry *before*
  // the current bit. For a live bit this also equals the inclusive sum - 1.
  // Restrict speculative payload evaluation to pure total pointwise reads.
  // Neither rank equality nor the order of the scan is inferred from data.
  std::optional<int64_t> compactExtent(Operation *op, BlockArgument dest) {
    if (dialect != "block" || !isa<ScatterUnique>(op) ||
        cast<MemRefType>(dest.getType()).getRank() != 1 ||
        !disjointDestination(op->getParentOfType<func::FuncOp>(), dest,
                             facts ? &*facts : nullptr))
      return {};
    Value bits = op->getOperand(2);
    auto type = dyn_cast<RankedTensorType>(bits.getType());
    if (!type || type.getRank() != 1 || !type.getElementType().isInteger(1))
      return {};
    int64_t n = type.getDimSize(0);
    if (n <= 0 || n > INT32_MAX)
      return {};
    auto castFrom = [](Value v) -> Value {
      auto map = v.getDefiningOp<Map>();
      return map && map.getOpcode() == "cast" ? map->getOperand(0) : Value();
    };
    auto literal = [&](Value v, int64_t expected) {
      if (Value src = castFrom(v); src && src.getType() == v.getType())
        v = src;
      auto *def = v.getDefiningOp();
      if (!def || def->getName().getStringRef() != "kir.constant" ||
          !v.getType().isInteger(32))
        return false;
      auto integer = def->getAttrOfType<IntegerAttr>("value");
      return integer && integer.getInt() == expected;
    };
    Value key = op->getOperand(1);
    if (getElementTypeOrSelf(key).isIndex())
      key = castFrom(key);
    if (!key || !getElementTypeOrSelf(key).isInteger(32))
      return {};
    auto sub = key.getDefiningOp<Map>();
    bool inclusive = sub && sub.getOpcode() == "sub" && literal(sub->getOperand(1), 1);
    if (inclusive)
      key = sub->getOperand(0);
    auto prefix = key.getDefiningOp<scan>();
    // Two textual full reads of an immutable mask are the same prefix
    // source. Never infer equality from the tensor shape alone or from a
    // pair of snapshots of a mutable view.
    auto sameMask = [&](Value other) {
      if (other == bits) return true;
      if (!other || other.getType() != bits.getType()) return false;
      auto a = other.getDefiningOp<view_load>();
      auto b = bits.getDefiningOp<view_load>();
      if (!a || !b || a->getNumOperands() != 1 || b->getNumOperands() != 1 ||
          a.getBase() != b.getBase() || a->getBlock() != b->getBlock() ||
          a->getAttrOfType<StringAttr>("layout") != "a" ||
          b->getAttrOfType<StringAttr>("layout") != "a")
        return false;
      auto fn = op->getParentOfType<func::FuncOp>();
      auto base = dyn_cast<BlockArgument>(a.getBase());
      if (!base || base.getOwner() != &fn.front()) return false;
      auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").str());
      if (!abi) {
        llvm::consumeError(abi.takeError());
        return false;
      }
      auto *args = abi->getAsArray();
      if (!args || base.getArgNumber() >= args->size()) return false;
      auto *input = (*args)[base.getArgNumber()].getAsObject();
      if (!input || input->getString("direction") != "In") return false;
      for (const auto &arg : *args)
        if (auto *entry = arg.getAsObject();
            !entry || entry->getString("direction") == "InOut")
          return false;
      return true;
    };
    if (!prefix || prefix->getAttrOfType<BoolAttr>("reverse").getValue() ||
        prefix->getAttrOfType<BoolAttr>("inclusive").getValue() != inclusive ||
        prefix->getAttrOfType<IntegerAttr>("axis").getInt() != 0 ||
        !literal(prefix->getOperand(1), 0) || !sameMask(castFrom(prefix->getOperand(0))) ||
        !binaryCombine(prefix->getRegion(0).front(), "add"))
      return {};
    DenseSet<Value> seen;
    auto pointwise = [&](auto &self, Value v) -> bool {
      if (!seen.insert(v).second)
        return true;
      if (auto t = dyn_cast<ShapedType>(v.getType());
          t && (!t.hasRank() || t.getRank() != 1 || t.getDimSize(0) != n))
        return false;
      auto *def = v.getDefiningOp();
      if (!def)
        return !isa<ShapedType>(v.getType());
      if (isa<view_load>(def))
        return def->getNumOperands() == 1 &&
               def->getAttrOfType<StringAttr>("layout") == "a";
      if (def->getName().getStringRef() == "kir.constant")
        return true;
      if (!isa<Map>(def))
        return false;
      // An unselected member may not execute a partial integer operation.
      auto opcode = cast<Map>(def).getOpcode();
      Type result = getElementTypeOrSelf(v);
      if (!result.isIntOrIndexOrFloat() ||
          (!isa<FloatType>(result) && opcode != "add" && opcode != "sub" &&
           opcode != "mul" && opcode != "select" && opcode != "neg" &&
           !result.isInteger(1) &&
           !(opcode == "cast" && !isa<FloatType>(getElementTypeOrSelf(def->getOperand(0))))))
        return false;
      return llvm::all_of(def->getOperands(), [&](Value arg) { return self(self, arg); });
    };
    if (!pointwise(pointwise, bits) || !pointwise(pointwise, op->getOperand(3)))
      return {};
    return n;
  }

  void publishRanks(Element &e, Operation *op, Value dest, Value owner, int64_t n) {
    auto &b = e.b;
    Location loc = e.loc;
    Value zero = e.index(0), one = e.index(1), end = e.index(n);
    Value size = b.createOrFold<memref::DimOp>(loc, dest, 0);
    Value seed = b.create<arith::ConstantIntOp>(loc, 0, 32);
    auto first = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, owner, zero);
    Block *outer = b.getInsertionBlock();
    b.create<scf::IfOp>(loc, first, [&](OpBuilder &at, Location l) {
      at.create<scf::ForOp>(l, zero, end, one, ValueRange{seed},
          [&](OpBuilder &inner, Location pos, Value iv, ValueRange carry) {
            OpBuilder::InsertionGuard guard(b);
            e.enter(inner, outer);
            Value live = e.get(op->getOperand(2), {iv});
            Value payload = op->getOperand(3);
            Value value = e.get(payload, rank(payload) ? Coords{iv} : Coords{});
            Value bit = b.create<arith::ExtUIOp>(pos, b.getI32Type(), live);
            Value next = b.create<arith::AddIOp>(pos, carry[0], bit);
            Value key = b.create<arith::IndexCastOp>(pos, b.getIndexType(), carry[0]);
            Value fits = b.create<arith::CmpIOp>(pos, arith::CmpIPredicate::ult, key, size);
            Value valid = b.create<arith::AndIOp>(pos, live, fits);
            b.create<scf::IfOp>(pos, valid, [&](OpBuilder &write, Location where) {
              auto store = write.create<memref::StoreOp>(where, value, dest, key);
              store->setAttr("kir.disjoint_write", write.getUnitAttr());
              write.create<scf::YieldOp>(where);
            });
            b.create<scf::YieldOp>(pos, next);
          });
      at.create<scf::YieldOp>(l);
    });
  }

  // A precomputed ticket per source element does not require a search
  // from the destination. Use the read-only source domain when a complete
  // rank-one input supplies the trip count and every dependency is a map
  // or a reshape. A scan is deliberately not a map: its carry needs a
  // separate plan. Repeated-address updates stay with scatter_reduce.
  BlockArgument ticketDomain(func::FuncOp fn, Operation *op, BlockArgument dest) {
    if (dialect != "block" || !facts || !isa<ScatterUnique>(op) ||
        cast<MemRefType>(dest.getType()).getRank() != 1 ||
        !disjointDestination(fn, dest, &*facts))
      return {};
    auto keys = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    if (!keys || keys.getRank() != 1 || keys.getDimSize(0) <= 0)
      return {};
    BlockArgument origin;
    DenseSet<Value> seen;
    auto projected = [&](auto &self, Value x) -> bool {
      if (!seen.insert(x).second)
        return true;
      auto *producer = x.getDefiningOp();
      if (!producer)
        return !isa<ShapedType>(x.getType());
      if (auto load = dyn_cast<view_load>(producer)) {
        auto base = dyn_cast<BlockArgument>(load.getBase());
        if (!base || base.getOwner() != &fn.front() ||
            load.getLayout().find_first_not_of('a') != StringRef::npos)
          return false;
        if (load.getLayout() == "a" &&
            boundExtent(base, 0, &*facts) == keys.getDimSize(0))
          origin = base;
        return true;
      }
      if (isa<Constant>(producer))
        return true;
      if (!isa<Map>(producer) && producer->getName().getStringRef() != "kir.reshape")
        return false;
      return llvm::all_of(producer->getOperands(), [&](Value item) { return self(self, item); });
    };
    for (auto x : op->getOperands().drop_front())
      if (!projected(projected, x))
        return {};
    return origin;
  }

  void publishTicket(Element &e, Operation *op, Value dest, Value i) {
    auto &b = e.b;
    auto l = e.loc;
    Value mask = op->getOperand(2), payload = op->getOperand(3);
    Value selected = e.get(mask, e.broadcast(mask, {i}));
    Value key = e.keyIndex(op->getOperand(1), {i});
    Value n = b.createOrFold<memref::DimOp>(l, dest, 0);
    auto fits = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key, n);
    auto active = b.create<arith::AndIOp>(l, selected, fits);
    auto *outer = b.getInsertionBlock();
    b.create<scf::IfOp>(l, active, [&](OpBuilder &at, Location loc) {
      OpBuilder::InsertionGuard guard(b);
      e.enter(at, outer);
      Value v = e.get(payload, e.broadcast(payload, {i}));
      if (v.getType().isIndex() &&
          cast<MemRefType>(dest.getType()).getElementType().isInteger(64))
        v = b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
      auto store = b.create<memref::StoreOp>(loc, v, dest, key);
      store->setAttr("kir.disjoint_write", b.getUnitAttr());
      b.create<scf::YieldOp>(loc);
    });
  }

  LogicalResult scatter(func::FuncOp fn, Operation *op) {
    foldPanelFields(fn);
    auto dest = cast<BlockArgument>(op->getOperand(0));
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi)
      return op->emitError() << llvm::toString(abi.takeError());
    bool accumulate = isa<scatter_reduce>(op);
    bool inout =
        (*abi->getAsArray())[dest.getArgNumber()].getAsObject()->getString(
            "direction") == "InOut";
    SmallVector<Operation *> old;
    for (auto &i : fn.front().without_terminator()) {
      if (&i != op && !isMemoryEffectFree(&i) && !isa<view_load, Assume>(i))
        return i.emitError("scatter ownership requires an isolated update");
      if (isa<view_load, Gather>(i) && i.getOperand(0) == dest)
        return i.emitError("scatter input aliases its publication");
      old.push_back(&i);
    }
    if (accumulate && inout) {
      if (featureScatter(fn, op, old))
        return success();
      auto selected = scatterAtomics(fn, *op, old);
      if (failed(selected))
        return failure();
      if (*selected)
        return success();
    }
    Element e(old.front(), fn, facts ? &*facts : nullptr, dialect);
    e.mappedRowGuards = mappedRowGuards;
    auto &b = e.b;
    Location l = e.loc;
    auto mem = cast<MemRefType>(dest.getType());
    BlockArgument origin = ticketDomain(fn, op, dest);
    auto domain = origin ? origin : dest;
    Coords views(mem.getRank(), domain);
    SmallVector<int64_t> axes;
    for (int i = 0; i < mem.getRank(); ++i)
      axes.push_back(i);
    auto &body = ownerBody(b, l, views, axes);
    Coords owners;
    for (auto axis : axes)
      owners.push_back(body.addArgument(b.getIndexType(), l));
    b.setInsertionPointToStart(&body);
    if (origin)
      publishTicket(e, op, dest, owners.front());
    else if (auto extent = compactExtent(op, dest))
      publishRanks(e, op, dest, owners.front(), *extent);
    else
      scatterMember(e, op, dest, owners, inout, accumulate);
    b.create<OwnerEnd>(l);
    if (e.invalid)
      return failure();
    fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(domain.getArgNumber()));
    fn->removeAttr("kir.structured");
    for (auto *i : llvm::reverse(old))
      i->erase();
    return success();
  }
  LogicalResult lower(func::FuncOp fn, Operation *program) {
    flattenState(program, false, recordBuilder != nullptr);
    foldPanelFields(program);
    physicalIndices(fn);
    SmallVector<Operation *> stores;
    auto signature =
        llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!signature)
      return fn.emitError() << llvm::toString(signature.takeError());
    auto &args = *signature->getAsArray();
    auto dims = [&](Operation *store) -> const llvm::json::Array & {
      return *args[cast<BlockArgument>(store->getOperand(0)).getArgNumber()]
                  .getAsObject()
                  ->getArray("dims");
    };
    // A top-level scalar carry may read immutable inputs. Project it
    // once in the publishing owner and retain its sequential state.
    // Never replay a conditional effect or a read of mutable storage.
    auto readOnlyCarry = [&](scf::ForOp loop) {
      if (!loop.getNumResults() || !llvm::all_of(loop.getResultTypes(),
              [](Type t) { return t.isIntOrIndexOrFloat(); }))
        return false;
      for (auto &inner : loop.getBody()->without_terminator()) {
        if (isa<view_load, Gather>(inner)) {
          auto base = dyn_cast<BlockArgument>(inner.getOperand(0));
          if (!base || base.getOwner() != &fn.front() || base.getArgNumber() >= args.size())
            return false;
          auto *entry = args[base.getArgNumber()].getAsObject();
          if (!entry || entry->getString("direction") != "In")
            return false;
        } else if (inner.getNumRegions() || !isMemoryEffectFree(&inner))
          return false;
      }
      return true;
    };
    for (auto &op : program->getRegion(0).front().without_terminator()) {
      auto n = op.getName().getStringRef();
      if (n == "kir.view_store")
        stores.push_back(&op);
      else if (auto loop = dyn_cast<scf::ForOp>(op); loop && readOnlyCarry(loop)) {
        loop->setAttr("kir.sequential_state", UnitAttr::get(fn.getContext()));
        continue;
      } else if (n == "kir.view_load" || n=="kir.gather") {
        auto base = dyn_cast<BlockArgument>(op.getOperand(0));
        if (!base || args[base.getArgNumber()].getAsObject()->getString(
                         "direction") != "In")
          return op.emitError("panel input must be read-only");
      } else if (n != "kir.require" && n!="kir.assume_in_bounds" && !isa<scf::WhileOp>(op) &&
                 !isMemoryEffectFree(&op))
        return op.emitError(
            "panel execution requires pure values and explicit publications");
    }
    if (stores.empty())
      return fn.emitError("panel lacks an output domain");
    auto *domain = *llvm::min_element(stores, [&](Operation *a, Operation *b) {
      return dims(a).size() < dims(b).size();
    });
    unsigned shared = dims(domain).size();
    for (auto *s : stores) {
      auto layout = s->getAttrOfType<StringAttr>("layout").getValue();
      if (!llvm::all_of(layout, [](char ch) { return ch == 'a' || ch == 'i'; }))
        return s->emitError("unsupported output slice");
      // Storing at zero along a statically singleton axis still covers
      // the full output. Keep the preceding free axes independent.
      unsigned pos = 2;
      for (auto [axis, kind] : llvm::enumerate(layout))
        if (kind == 'i') {
          Value index = s->getOperand(pos++);
          auto c = index.getDefiningOp<Constant>();
          auto literal = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr();
          if (dims(s)[axis].getAsInteger() != 1 || !literal || literal.getInt() != 0)
            shared = 0;
        }
      unsigned d = 0;
      while (d < shared && dims(s)[d] == dims(domain)[d])
        ++d;
      shared = d;
    }
    if (residentMembers && shared >= 3 && shared == dims(domain).size() &&
        llvm::all_of(stores, [&](Operation *s) {
          auto layout = s->getAttrOfType<StringAttr>("layout").getValue();
          auto bound = boundExtent(s->getOperand(0), shared - 1, facts ? &*facts : nullptr);
          if (!bound || *bound <= 1 || *bound > residentMembers ||
              dims(s).size() != shared || layout.find_first_not_of("a") != StringRef::npos)
            return false;
          // A full row of a contraction consuming another contraction shares
          // the inner product across its free output columns.
          DenseSet<Value> beforeProduct, insideProduct;
          std::function<bool(Value, bool)> chain = [&](Value v, bool product) {
            if (!(product ? insideProduct : beforeProduct).insert(v).second) return false;
            auto *def = v.getDefiningOp();
            if (!def) return false;
            auto name = def->getName().getStringRef();
            if (name == "kir.tensor_contract" && product) return true;
            if (name != "kir.tensor_contract" && name != "kir.map" && name != "kir.transpose" &&
                name != "kir.slice") return false;
            return llvm::any_of(def->getOperands(), [&](Value x) {
              return chain(x, product || name == "kir.tensor_contract");
            });
          };
          return chain(s->getOperand(1), false);
        }))
      --shared;
    // Writes to fixed planes, e.g. out[0, :, :] and out[1, :, :],
    // share the remaining coordinates. Retain the fixed indices in each
    // store. Disjointness across owners follows from the full axes, never
    // from the values of data-dependent subscripts.
    SmallVector<int64_t> planeAxes;
    if (!shared && dialect == "block") {
      auto layout = domain->getAttrOfType<StringAttr>("layout").getValue();
      bool planes = llvm::all_of(stores, [&](Operation *store) {
        if (store->getOperand(0) != domain->getOperand(0) ||
            store->getAttrOfType<StringAttr>("layout").getValue() != layout)
          return false;
        unsigned pos = 2;
        for (auto [d, kind] : llvm::enumerate(layout)) {
          if (kind == 'a')
            continue;
          auto c = store->getOperand(pos++).getDefiningOp<Constant>();
          auto literal = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr();
          auto size = dims(store)[d].getAsInteger();
          if (!size || !literal || literal.getInt() < 0 || literal.getInt() >= *size)
            return false;
        }
        return true;
      });
      if (planes)
        for (auto [d, kind] : llvm::enumerate(layout))
          if (kind == 'a')
            planeAxes.push_back(d);
    }
    if (!shared && planeAxes.empty()) {
      auto it = llvm::find_if(stores, [&](Operation *store) {
        return dims(store).size() == 1 && dims(store)[0].getAsInteger() == 1;
      });
      if (it == stores.end())
        return domain->emitError("no shared independent publication axis");
      domain = *it;
    }
    Element e(program, fn, facts ? &*facts : nullptr, dialect, residentMembers);
    e.mappedRowGuards = mappedRowGuards;
    e.recordBuilder = recordBuilder;
    auto &b = e.b;
    auto l = e.loc;
    SmallVector<int64_t> axes(planeAxes);
    if (axes.empty())
      for (unsigned d = 0; d < std::max(1u, shared); ++d)
        axes.push_back(d);
    Coords views(axes.size(), domain->getOperand(0));
    auto &body = ownerBody(b, l, views, axes);
    for (auto d : axes)
      body.addArgument(b.getIndexType(), l);
    b.setInsertionPointToStart(&body);
    for (auto &op : program->getRegion(0).front().without_terminator())
      if (op.getName().getStringRef() == "kir.require") {
        Value pred = e.get(op.getOperand(0), {});
        APInt val;
        if (!matchPattern(pred, m_ConstantInt(&val)) || !val.getBoolValue())
          return op.emitError(
              "panel source extents must agree at the bound call");
      }
    for (auto *store : stores) {
      Value dest = store->getOperand(0);
      auto owners = body.getArguments().take_front(shared);
      Coords cs(owners.begin(), owners.end());
      auto layout = store->getAttrOfType<StringAttr>("layout").getValue();
      if (!planeAxes.empty()) {
        unsigned iv = 0, pos = 2;
        for (char kind : layout) {
          if (kind == 'a')
            cs.push_back(body.getArgument(iv++));
          else
            cs.push_back(e.get(store->getOperand(pos++), {}));
        }
      }
      std::function<void()> publish = [&] {
        if (cs.size() == dims(store).size()) {
          Coords at;
          for (auto [i, x] : llvm::enumerate(cs))
            if (layout[i] == 'a') {
              auto d = dims(store)[i].getAsInteger();
              at.push_back(d && *d == 1 ? e.index(0) : x);
            }
          Value val = e.get(store->getOperand(1), at);
          if (val.getType().isIndex() &&
              !cast<MemRefType>(dest.getType()).getElementType().isIndex())
            val = b.create<arith::IndexCastOp>(l, b.getI64Type(), val);
          b.create<memref::StoreOp>(l, val, dest, cs);
          return;
        }
        if (layout[cs.size()] == 'i') {
          auto pos = llvm::count(layout.take_front(cs.size()), 'i');
          cs.push_back(e.get(store->getOperand(2 + pos), {}));
          publish();
          cs.pop_back();
          return;
        }
        auto *enclosing = b.getInsertionBlock();
        Value ub = e.viewDim(dest, cs.size());
        b.create<scf::ForOp>(
            l, e.index(0), ub, e.index(1), ValueRange{},
            [&](OpBuilder &nested, Location l, Value i, ValueRange) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(nested, enclosing);
              cs.push_back(i);
              publish();
              cs.pop_back();
              b.create<scf::YieldOp>(l);
            });
      };
      publish();
      if (e.invalid)
        return failure();
    }
    b.create<OwnerEnd>(l);
    fn->setAttr("kir.domain_arg",
                b.getI64IntegerAttr(
                    cast<BlockArgument>(domain->getOperand(0)).getArgNumber()));
    program->erase();

    optimizeOwner(fn);
    return success();
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<KirDialect, memref::MemRefDialect, scf::SCFDialect, arith::ArithDialect,
                    math::MathDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn->hasAttr("kir.structured")) {
        fuseIndependentDomains(fn);
        Operation *parallel = nullptr, *indirect = nullptr;
        bool algebra = false, sequence = false;
        for (auto &op : fn.front().without_terminator()) {
          if (isa<kir::load, kir::store, kir::rmw, kir::compare_exchange, Buffer>(op))
            sequence = true;
          if (isa<scf::WhileOp, scf::ForOp, scf::IfOp>(op)) {
            algebra = true;
            sequence |= !isMemoryEffectFree(&op) && op.walk([](Operation *nested) {
              if (auto effects = dyn_cast<MemoryEffectOpInterface>(nested);
                  effects && effects.hasEffect<MemoryEffects::Write>())
                return WalkResult::interrupt();
              return WalkResult::advance();
            }).wasInterrupted();
          }
          if (isa<Forall>(op)) {
            sequence |= parallel != nullptr;
            parallel = &op;
          }
          if (auto store = dyn_cast<view_store>(op);
              store && store.getLayout().contains('d'))
            sequence = true;
          if (isa<scatter_reduce, ScatterUnique>(op))
            indirect = &op;
          if (isa<reduce, scan, reduce_by_key, Gather, TensorGather, tensor_contract,
                  kir::join, reshape, kir::broadcast, full, slice,
                  Require, Assume, sparse_contract, tensor_scaled_contract,
                  philox_uniform, random_bits>(op))
            algebra = true;
          if (isa<transpose>(op) && !op.getOperand(0).getDefiningOp<view_load>())
            algebra = true;
          if (auto load = dyn_cast<view_load>(op);
              load && load.getLayout().contains('i'))
            algebra = true;
        }
        // Full publications with a common prefix and different inner
        // domains cannot share one elementwise coordinate tuple. Reuse
        // the panel projector, which emits one suffix per destination.
        if (!algebra && !parallel && !indirect && !sequence && facts) {
          auto stores = fn.front().getOps<view_store>();
          if (!stores.empty() && !llvm::hasSingleElement(stores)) {
            auto first = cast<MemRefType>((*stores.begin()).getBase().getType());
            bool different = false;
            bool compatible = llvm::all_of(stores, [&](view_store store) {
              auto dst = store.getBase();
              auto view = cast<MemRefType>(dst.getType());
              different |= view.getShape() != first.getShape();
              return first.getRank() && view.getRank() && first.hasStaticShape() &&
                     view.hasStaticShape() && view.getDimSize(0) == first.getDimSize(0) &&
                     store.getLayout().find_first_not_of("a") == StringRef::npos &&
                     independentOwnerStorage(fn, dst, view.getRank(), &*facts);
            });
            algebra = compatible && different;
          }
        }
        // The pure panel path requires read-only inputs. A read/modify
        // computation must preserve lexical snapshots even when its
        // author wrote a single tensor assignment without a loop.
        if (algebra && !parallel && !indirect && !sequence && dialect == "block")
          for (auto &op : fn.front().without_terminator())
            if (isa<view_load, Gather>(op) &&
                llvm::any_of(op.getOperand(0).getUsers(),
                             [](Operation *user) { return isa<view_store>(user); })) {
              sequence = true;
              break;
            }
        if (sequence) {
          SmallVector<Operation *> originals;
          Operation *update = nullptr;
          bool isolated = true;
          for (auto &op : fn.front().without_terminator()) {
            originals.push_back(&op);
            if (isa<kir::rmw>(op) && !update)
              update = &op;
            else if (!isMemoryEffectFree(&op) && !isa<view_load>(op))
              isolated = false;
          }
          if (isolated && update && featureScatter(fn, update, originals))
            continue;
          if (failed(formOrderedOwners(fn, nullptr)))
            return signalPassFailure();
          continue;
        }
        if (parallel) {
          if (!(selectIndexed &&
                selectIndexedRows(fn, parallel, dialect, facts ? &*facts : nullptr)) &&
              failed(formOrderedOwners(fn, partitionIndirectStore(parallel))))
            return signalPassFailure();
          continue;
        }
        if (indirect) {
          if (failed(scatter(fn, indirect)))
            return signalPassFailure();
          continue;
        }
        if (algebra) {
          OpBuilder b(&fn.front().front());
          auto *program =
              b.create<PanelProgram>(fn.getLoc()).getOperation();
          auto &body = program->getRegion(0).emplaceBlock();
          body.getOperations().splice(body.end(), fn.front().getOperations(),
                                      std::next(program->getIterator()),
                                      fn.front().back().getIterator());
          b.setInsertionPointToEnd(&body);
          b.create<OwnerEnd>(fn.getLoc());
          fn->removeAttr("kir.structured");
        }
      }
      auto *root = &fn.front().front();
      if (root->getName().stripDialect() == "panel_program" &&
          failed(lower(fn, root)))
        return signalPassFailure();
    }
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      auto &root = fn.front().front();
      if (root.getName().stripDialect() != "owner_space" ||
          root.hasAttr("kir.member_projection") ||
          !llvm::any_of(fn.getArgumentTypes(),
                        [](Type t) { return t.isIndex(); }))
        continue;
      OpBuilder b = OpBuilder::atBlockBegin(&root.getRegion(0).front());
      auto signature = fn->getAttrOfType<StringAttr>("kir.abi");
      auto physical = llvm::json::parse(signature);
      if (!physical) {
        fn.emitError() << llvm::toString(physical.takeError());
        return signalPassFailure();
      }
      for (auto arg : fn.getArguments()) {
        if (!arg.getType().isIndex())
          continue;
        arg.setType(b.getI64Type());
        auto asIndex =
            b.create<arith::IndexCastOp>(arg.getLoc(), b.getIndexType(), arg);
        arg.replaceAllUsesExcept(asIndex, asIndex);
        // CPU host frames have a full-width integer slot. Preserve the
        // author's signed index bits across that slot, including negatives.
        if (dialect == "cpu")
          (*(*physical->getAsArray())[arg.getArgNumber()]
                .getAsObject())["dtype"] = "u64";
      }
      if (dialect == "cpu") {
        fn->setAttr("kir.public_abi", signature);
        std::string encoded;
        llvm::raw_string_ostream(encoded) << *physical;
        fn->setAttr("kir.abi", b.getStringAttr(encoded));
      }
      fn.setType(b.getFunctionType(fn.front().getArgumentTypes(),
                                   fn.getResultTypes()));
    }
  }
};
} // namespace
void lowerPanelOwners(OpPassManager &pm, StringRef dialect,
                      const CallFacts *facts, bool integerNarrowCarry,
                      int64_t residentMembers, int64_t foldMembers,
                      bool selectIndexed, RecordBuilder recordBuilder, bool mappedRowGuards,
                      int64_t privateElements, int64_t addressableBytes) {
  pm.addPass(std::make_unique<PanelOwners>(dialect, facts, integerNarrowCarry,
                                           residentMembers, foldMembers,
                                           selectIndexed, recordBuilder, mappedRowGuards,
                                           privateElements, addressableBytes));
}
} // namespace intentdsl::kir
