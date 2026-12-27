#include "OwnerConversion.h"
#include "IndexedCarries.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
namespace {
// A row program consists of successive independent folds of pointwise
// terms and a final pointwise publication. Each term may read earlier
// scalars. In particular, a centered sum must observe the merged center;
// we never replace it with a difference of raw moments.
struct RowStage {
  Value result, term;
  StringRef operation = "sum";
  Value identity, index;
};
struct DistributedRows {
  SmallVector<RowStage> phases;
  SmallVector<int64_t> shape;
  int64_t rows, length, width, parts;
  memref::StoreOp store;
  bool scalar = false, integerCarrier = false;
  int64_t group = 1, groups = 1;
};

// Factor a physical coordinate into (group, member). Accept only the
// group base floor(channel / n) * n and the *current* member of that
// reduction. When publishing, the member must recover the source channel.
static bool groupIndex(Value index, Value channel, Value member, int64_t n) {
  if (member == channel && index == channel) return true;
  auto add = index.getDefiningOp<arith::AddIOp>();
  if (!add) return false;
  auto mul = add.getLhs().getDefiningOp<arith::MulIOp>();
  if (!mul || getConstantIntValue(mul.getRhs()) != n) return false;
  auto div = mul.getLhs().getDefiningOp<arith::DivUIOp>();
  if (!div || div.getLhs() != channel || getConstantIntValue(div.getRhs()) != n)
    return false;
  if (member != channel) return add.getRhs() == member;
  auto rem = add.getRhs().getDefiningOp<arith::RemUIOp>();
  return rem && rem.getLhs() == channel && getConstantIntValue(rem.getRhs()) == n;
}

static std::optional<DistributedRows>
planRows(func::FuncOp fn, Operation &space, const OwnerMachine &machine,
         const CallFacts &facts) {
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto width = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  bool grouped = axes && axes.size() == 2 && axes[1] == 1;
  if (!axes || (!grouped && axes.size() != 1) || axes[0] || !width ||
      (!grouped && width.getInt() != 1) || space.getNumOperands() != axes.size() ||
      (grouped && (space.getOperand(0) != space.getOperand(1) ||
                   space.hasAttr("block.pair_axis") || space.hasAttr("block.group_axis"))) ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      fn->hasAttr("block.pre_stage") || fn->hasAttr("block.owner_scratch") ||
      fn->hasAttr("kir.strict_numerics") || fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      !machine.residentRegisters || !machine.parallelMembers)
    return {};
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != axes.size()) return {};
  auto out = dyn_cast<BlockArgument>(space.getOperand(0));
  if (!out || out.getOwner() != &fn.front() ||
      !injectiveSliceLayout(fn, out, &facts)) return {};
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(out.getArgNumber(), "block.shape");
  if (!shape || shape.empty() || shape[0] <= 0 || shape[0] > 65535 ||
      (!grouped && shape[0] * 4 > facts.participants)) return {};
  DistributedRows p;
  p.rows = shape[0];
  if (grouped) {
    auto loops = body.getOps<scf::ForOp>();
    if (shape.size() < 3 || shape[1] <= 0 || shape[1] > INT32_MAX / shape[0] ||
        loops.empty() || !(*loops.begin()).getNumResults()) return {};
    auto n = getConstantIntValue((*loops.begin()).getUpperBound());
    if (!n || *n < 2 || shape[1] % *n || *n > machine.residentRegisters ||
        shape[0] * (shape[1] / *n) > 65535) return {};
    p.group = *n;
    p.groups = shape[1] / p.group;
    p.rows *= p.groups;
  }
  p.scalar = shape.size() == 1 && p.rows == 1;
  if (!p.scalar && (!space.hasAttr("block.project_nested_rows") || shape.size() < 2))
    return {};
  if (p.scalar) {
    auto loops = body.getOps<scf::ForOp>();
    if (loops.empty()) return {};
    // Single binary32 sums already have the scalar partials route.
    // A wide reduction needs the same typed staging as a dependent row.
    auto first = *loops.begin();
    if (llvm::hasSingleElement(loops) &&
        (first.getNumResults() != 1 || !first.getResult(0).getType().isF64()))
      return {};
    auto n = getConstantIntValue(first.getUpperBound());
    if (!n || *n < 1 || *n > INT32_MAX) return {};
    shape = DenseI64ArrayAttr::get(fn.getContext(), {*n});
  }
  p.length = 1;
  for (auto [i, dim] : llvm::enumerate(shape.asArrayRef().drop_front(p.scalar ? 0 : 1))) {
    int64_t size = grouped && !i ? p.group : dim;
    if (size < 1 || size > INT32_MAX / p.length) return {};
    p.shape.push_back(size);
    p.length *= size;
  }
  if (p.length < machine.residentRegisters) return {};
  int64_t capacity = std::min<int64_t>(machine.residentRegisters / 8,
                                       machine.parallelMembers * 8);
  if (capacity < machine.warpSize) return {};
  p.width = llvm::bit_floor<uint64_t>(capacity);
  if (grouped && ((p.length / p.group) % p.width ||
                  !llvm::isPowerOf2_64(p.length))) return {};
  p.parts = llvm::PowerOf2Ceil(llvm::divideCeil(p.length, p.width));
  if (p.parts < 4 || p.parts > machine.residentRegisters / 4 ||
      p.parts * p.width > INT32_MAX)
    return {};

  // All reads in a phase use the same logical position. Only an
  // earlier aggregate may be referenced outside the pointwise DAG.
  DenseSet<Value> scalars;
  auto expression = [&](auto &self, Value value, ArrayRef<Value> indices,
                        DenseSet<Value> &seen) -> bool {
    if (!seen.insert(value).second || scalars.contains(value)) return true;
    if (p.scalar && indices.size() == 1 && value == indices[0]) return true;
    Operation *op = value.getDefiningOp();
    if (!op) return false;
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto v = dyn_cast<BlockArgument>(read.getMemRef());
      if (!v || v.getOwner() != &fn.front() ||
          fn.getArgAttr(v.getArgNumber(), "kir.indexing") ||
          !orderedViewsDisjoint(fn, &facts, out, v)) return false;
      auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(v.getArgNumber(), "block.shape");
      auto pos = read.getIndices();
      if (!grouped) return dims == shape && llvm::equal(pos, indices);
      Value channel = body.getArgument(1);
      if (pos.size() == 1)
        return p.store && dims && dims.size() == 1 && dims[0] == shape[1] &&
               groupIndex(pos[0], channel, channel, p.group);
      return dims == shape && pos.size() == indices.size() && pos[0] == indices[0] &&
             groupIndex(pos[1], channel, indices[1], p.group) &&
             llvm::equal(pos.drop_front(2), indices.drop_front(2));
    }
    if (isa<arith::ConstantOp>(op)) return value.getType().isIntOrFloat();
    return !op->getNumRegions() && op->getNumResults() == 1 &&
           op->hasTrait<OpTrait::Elementwise>() && isPure(op) &&
           (isa<FloatType>(value.getType()) || value.getType().isInteger(1) ||
            (p.scalar && (value.getType().isInteger(32) || value.getType().isInteger(64)))) &&
           llvm::all_of(op->getOperands(), [&](Value v) {
             return self(self, v, indices, seen);
           });
  };
  for (auto outer : body.getOps<scf::ForOp>()) {
    if (p.store) return {};
    bool map = !outer.getNumResults();
    if (p.scalar && map) return {};
    auto loop = outer;
    SmallVector<Value> ix;
    if (!p.scalar) ix.push_back(body.getArgument(0));
    Value term;
    StringRef operation = "sum";
    for (auto [axis, size] : llvm::enumerate(p.shape)) {
      if (map && grouped && !axis) {
        ix.push_back(body.getArgument(1));
        continue;
      }
      if (!loop || getConstantIntValue(loop.getLowerBound()) != 0 ||
          getConstantIntValue(loop.getUpperBound()) != size ||
          getConstantIntValue(loop.getStep()) != 1 || loop.getNumResults() != !map)
        return {};
      ix.push_back(loop.getInductionVar());
      if (map) {
        if (axis + 1 == p.shape.size()) {
          auto stores = loop.getBody()->getOps<memref::StoreOp>();
          if (!llvm::hasSingleElement(stores)) return {};
          p.store = *stores.begin();
          if (p.store.getMemRef() != out || !llvm::equal(p.store.getIndices(), ix))
            return {};
          term = p.store.getValue();
        } else {
          auto next = loop.getBody()->getOps<scf::ForOp>();
          if (!llvm::hasSingleElement(next)) return {};
          loop = *next.begin();
        }
      } else {
        bool wide = p.scalar && loop.getResult(0).getType().isF64();
        if (p.scalar && !wide && !loop.getResult(0).getType().isF32()) {
          auto root = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
          auto carry = loop.getRegionIterArgs().front();
          if (!root || root->getNumOperands() != 2 || !carry.hasOneUse() ||
              loop->hasAttr("kir.sequential_state") ||
              !isa_and_nonnull<arith::ConstantOp>(loop.getInitArgs()[0].getDefiningOp()) ||
              (root->getOperand(0) != carry && root->getOperand(1) != carry)) return {};
          // The ordinal key is already an exact signed integer reduction
          // with NaN priority and stable payload encoded in the key. Never
          // treat an arbitrary floating maximum as the same operation.
          Type type = loop.getResult(0).getType();
          if (type.isInteger(64) && loop->hasAttr("block.ordinal_key") &&
              isa<arith::MaxSIOp>(root) && getConstantIntValue(loop.getInitArgs()[0]) == INT32_MIN)
            operation = "max";
          else if (type.isInteger(1) && isa<arith::OrIOp>(root) &&
                   matchPattern(loop.getInitArgs()[0], m_Zero()))
            operation = "max";
          else if (type.isInteger(1) && isa<arith::AndIOp>(root) &&
                   matchPattern(loop.getInitArgs()[0], m_One()))
            operation = "min";
          else return {};
          term = root->getOperand(root->getOperand(0) == carry ? 1 : 0);
          p.integerCarrier = true;
          continue;
        }
        if (!loop->hasAttr("kir.permutable_reduction") ||
            (!wide && !loop.getResult(0).getType().isF32()) ||
            !matchPattern(loop.getInitArgs().front(), m_PosZeroFloat()))
          return {};
        p.integerCarrier |= wide;
        auto add = loop.getBody()->getTerminator()->getOperand(0)
                       .getDefiningOp<arith::AddFOp>();
        auto carry = loop.getRegionIterArgs().front();
        if (!add || !carry.hasOneUse() || !shared::isReorderableSum(add, loop) ||
            add->hasAttr("denormal-fp-math") ||
            (add.getLhs() != carry && add.getRhs() != carry))
          return {};
        term = add.getLhs() == carry ? add.getRhs() : add.getLhs();
        if (axis + 1 < p.shape.size()) {
          auto nested = term.getDefiningOp<scf::ForOp>();
          if (!nested || nested->getBlock() != loop.getBody()) return {};
          loop = nested;
        }
      }
    }
    DenseSet<Value> seen;
    if (!term || !expression(expression, term, ix, seen)) return {};
    if (!map) {
      scalars.insert(outer.getResult(0));
      p.phases.push_back({outer.getResult(0), term, operation, outer.getInitArgs()[0],
                          outer.getInductionVar()});
    }
  }
  if (p.scalar) {
    auto stores = body.getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(stores)) return {};
    p.store = *stores.begin();
    DenseSet<Value> seen;
    if (p.store.getMemRef() != out ||
        !llvm::equal(p.store.getIndices(), body.getArguments()) ||
        !expression(expression, p.store.getValue(), {}, seen))
      return {};
  }
  if (!p.store || p.phases.empty() || (grouped && p.phases.size() < 2) ||
      int64_t(p.phases.size()) * p.rows > INT32_MAX / p.parts) return {};
  // Unused values may be dropped, but no additional effect is permitted.
  if (body.walk([&](Operation *op) {
        if (op == p.store.getOperation() || isa<scf::ForOp, memref::LoadOp>(op) ||
            op->hasTrait<OpTrait::IsTerminator>() || isPure(op))
          return WalkResult::advance();
        return WalkResult::interrupt();
      }).wasInterrupted())
    return {};
  return p;
}

struct RowFragment {
  OwnerTiles &t;
  DistributedRows &p;
  Value row, part, workspace;
  Value valid;
  SmallVector<Value> coordinates;
  DenseMap<Value, Value> values;
  SmallVector<Value> ids{};
  SmallVector<int64_t> sizes{};

  bool exactVector() const {
    return p.scalar && !p.integerCarrier && p.width * p.parts == p.length &&
           t.unit == "exits/cutile";
  }

  void indices() {
    auto &b = t.b;
    auto at = t.loc;
    auto offset = b.create<arith::MulIOp>(at, part, t.integer(p.width));
    Value lane = t.stepped(offset, p.width);
    if (p.width * p.parts != p.length) {
      valid = b.create<arith::CmpIOp>(at, arith::CmpIPredicate::slt, lane,
                                      t.like(t.integer(p.length), lane.getType()));
      lane = t.select(valid, lane, t.like(t.integer(0), lane.getType()));
    }
    coordinates.resize(p.shape.size() + 1);
    coordinates.front() = row;
    Value x = t.castElement(lane, b.getI32Type());
    for (int i = int(p.shape.size()) - 1; i > 0; --i) {
      auto divisor = t.like(b.create<arith::ConstantIntOp>(at, p.shape[i], 32), x.getType());
      auto quotient = b.create<arith::DivSIOp>(at, x, divisor);
      auto whole = b.create<arith::MulIOp>(at, quotient, divisor);
      coordinates[i + 1] = t.widen(b.create<arith::SubIOp>(at, x, whole));
      x = quotient;
    }
    coordinates[1] = t.widen(x);
    if (p.group > 1) {
      auto groups = t.integer(p.groups);
      coordinates[0] = b.create<arith::DivSIOp>(at, row, groups);
      auto group = b.create<arith::RemSIOp>(at, row, groups);
      auto start = b.create<arith::MulIOp>(at, group, t.integer(p.group));
      // Packet width divides the trailing volume, so every lane shares
      // both this parameter and the row's aggregate.
      auto local = b.create<arith::DivSIOp>(at, part, t.integer(p.parts / p.group));
      coordinates[1] = b.create<arith::AddIOp>(at, start, local);
    }
    if (exactVector()) {
      ids.push_back(part);
      sizes.push_back(p.width);
    } else if (!valid && !p.scalar && !p.integerCarrier && t.unit == "exits/cutile") {
      unsigned prefix = p.group > 1 ? 2 : 1;
      sizes.assign(prefix, 1);
      llvm::append_range(ids, ArrayRef<Value>(coordinates).take_front(prefix));
      Value packet = part;
      if (p.group > 1)
        packet = b.create<arith::RemUIOp>(at, part, t.integer(p.parts / p.group));
      if (!appendColumnTile(t, packet, ArrayRef<int64_t>(p.shape).drop_front(prefix - 1),
                            p.width, ids, sizes))
        ids.clear();
    }
  }
  Value address(Value base) {
    if (p.scalar)
      return t.address(base, coordinates.back(), {0});
    SmallVector<int64_t> axes(coordinates.size(), 0);
    axes.front() = -1;
    if (p.group > 1) {
      if (cast<MemRefType>(base.getType()).getRank() == 1)
        return t.address(base, coordinates[1], {-1});
      axes[1] = -1;
    }
    return t.address(base, coordinates, axes);
  }
  Value vector(Value v) {
    return t.like(v, t.shaped({p.width}, t.elem(v.getType())));
  }
  Value slot(unsigned phase) {
    return t.b.create<arith::AddIOp>(t.loc, row, t.integer(phase * p.rows));
  }
  Value lower(Value v) {
    if (auto known = values.lookup(v)) return known;
    for (auto [i, phase] : llvm::enumerate(p.phases)) {
      if (v != phase.result) continue;
      // The final scalar sink reads the same complete workspace rows but
      // does not materialize input coordinates of its own.
      Value data = ids.empty() && !exactVector() ?
          t.read(workspace, t.address(workspace, {slot(i), t.lanes(p.parts)}, {-1, 0})) :
          t.reshapeTile(tileRead(t, workspace, {slot(i), t.integer(0)}, {1, p.parts}), {p.parts});
      if (p.integerCarrier && (v.getType().isF32() || v.getType().isF64())) {
        if (v.getType().isF32()) data = t.castElement(data, t.b.getI32Type());
        data = t.b.create<arith::BitcastOp>(t.loc, t.shaped({p.parts}, v.getType()), data);
      }
      Value merged = t.reduce(data, phase.operation, 0);
      return values[v] = t.castElement(merged, v.getType());
    }
    auto *op = v.getDefiningOp();
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      Value base = t.fn.getArgument(cast<BlockArgument>(load.getMemRef()).getArgNumber());
      if (!ids.empty()) {
        if (p.group > 1 && cast<MemRefType>(base.getType()).getRank() == 1)
          return values[v] = tileRead(t, base, coordinates[1], {1});
        return values[v] = t.reshapeTile(tileRead(t, base, ids, sizes), {p.width});
      }
      auto addr = address(base);
      return values[v] = t.read(base, addr, isa<ShapedType>(addr.getType()) ? valid : Value());
    }
    if (isa<arith::ConstantOp>(op))
      return values[v] = t.b.clone(*op)->getResult(0);
    SmallVector<Value> args;
    for (auto operand : op->getOperands())
      args.push_back(lower(operand));
    Type ty = v.getType();
    if (llvm::any_of(args, [](Value a) { return isa<ShapedType>(a.getType()); })) {
      ty = t.shaped({p.width}, ty);
      for (auto &arg : args) arg = vector(arg);
    }
    return values[v] = buildTileElementwise(t, *op, args, ty);
  }
  void emit(unsigned phase) {
    if (p.scalar && phase == p.phases.size()) {
      auto dst = p.store.getMemRef();
      auto result = lower(p.store.getValue());
      auto out = t.like(result, t.shaped({1}, result.getType()));
      if (exactVector())
        storeRow(t, dst, out, t.integer(0), 1);
      else
        t.write(dst, t.address(dst, t.lanes(1), {0}), out);
      t.op("end");
      return;
    }
    indices();
    if (phase < p.phases.size()) {
      auto &stage = p.phases[phase];
      if (p.scalar) values[stage.index] = coordinates.back();
      Value term = vector(lower(stage.term));
      if (valid) term = t.select(valid, term, vector(lower(stage.identity)));
      if (t.elem(term.getType()).isInteger(1)) term = t.castElement(term, t.b.getI64Type());
      Value sum = t.reduce(term, stage.operation, 0);
      // Use an exact carrier across heterogeneous stage boundaries. No
      // conversion through a floating representation of an ordinal key.
      if (p.integerCarrier && (sum.getType().isF32() || sum.getType().isF64())) {
        Type bits = t.b.getIntegerType(sum.getType().getIntOrFloatBitWidth());
        sum = t.b.create<arith::BitcastOp>(t.loc, bits, sum);
        if (bits.isInteger(32)) sum = t.castElement(sum, t.b.getI64Type());
      }
      auto result = t.like(sum, t.shaped({1}, sum.getType()));
      if (ids.empty())
        t.write(workspace, t.address(workspace, {slot(phase), t.stepped(part, 1)}, {-1, 0}), result);
      else
        storeRow(t, workspace, result, part, 1, slot(phase));
    } else {
      auto result = vector(lower(p.store.getValue()));
      auto dst = p.store.getMemRef();
      if (ids.empty()) {
        t.write(dst, address(dst), result, valid);
      } else {
        SmallVector<Value> args{dst, t.reshapeTile(result, sizes)};
        llvm::append_range(args, ids);
        t.op("rect_write", args);
      }
    }
    t.op("end");
  }
};
} // namespace

bool distributeLongRows(func::FuncOp fn, Operation &space, StringRef unit,
                        OwnerAccess access, const compiler::TargetProfile &profile) {
  auto *machine = profile.services.get<OwnerMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (!machine || !facts) return false;
  auto plan = planRows(fn, space, *machine, *facts);
  if (!plan) return false;
  auto &p = *plan;
  unsigned slot = fn.getNumArguments();
  auto first = columnStage(fn, unit, p.rows, p.parts, p.width, 1, false,
                           4, 1, p.phases.size(), p.integerCarrier);
  OpBuilder b(fn);
  SmallVector<func::FuncOp> stages{first};
  for (unsigned i = 1; i < p.phases.size(); ++i) {
    auto next = cast<func::FuncOp>(b.clone(*first));
    auto name = "column_partials_" + std::to_string(i);
    next.setName(name);
    next->setAttr("block.entry", b.getStringAttr(name));
    stages.push_back(next);
  }
  auto layout = b.getDenseI64ArrayAttr({p.rows * p.width, p.parts, p.width, 1});
  for (auto [i, f] : llvm::enumerate(stages)) {
    auto ws = f.getArgument(slot);
    OwnerTiles t(f, space, unit, access, ws);
    t.program->setAttr("block.column_fold", layout);
    t.program->setAttr("block.partial_phase", b.getI64IntegerAttr(i));
    RowFragment{t, p, t.pid(1), t.pid(0), ws, {}, {}, DenseMap<Value, Value>()}.emit(i);
  }
  OwnerTiles t(fn, space, unit, access);
  t.program->removeAttr("block.project_nested_rows");
  t.program->removeAttr("block.reuse_member_reads");
  t.program->setAttr("block.column_fold", layout);
  if (p.group > 1)
    t.program->setAttr("block.owner_tile", b.getI64IntegerAttr(p.group));
  if (!p.scalar)
    t.program->setAttr("block.fold_split", b.getI64IntegerAttr(p.parts));
  else
    t.program->removeAttr("block.token_span");
  RowFragment{t, p, t.pid(0), t.pid(1), fn.getArgument(slot), {}, {},
              DenseMap<Value, Value>()}.emit(p.phases.size());
  space.erase();
  return true;
}
} // namespace intentdsl::block
