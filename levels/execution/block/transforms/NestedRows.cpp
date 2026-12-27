#include "MatrixTransfers.h"
#include "OwnerConversion.h"
#include "StripProjection.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
struct Phase {
  scf::ForOp rows;
  Value term;
  arith::AddFOp merge;
};

struct Plan {
  int64_t extent = 0, width = 0, panel = 0;
  bool carryPanels = false, reversePanels = false;
  SmallVector<Phase> folds;
  // Inner sums that leave the resident panel as one FP32 value per row.
  DenseMap<Value, Value> rowSums;
  SmallVector<memref::StoreOp> outputs;
  SmallVector<int64_t> axes;
  DenseMap<Value, Axis> lanes;
  DenseSet<Value> reads, writes, matrices;
};

// Both axes must independently allow a tree. In particular, an outer
// ordered recurrence enclosing a legal row sum cannot be collapsed.
static Value contribution(scf::ForOp loop) {
  if (loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32())
    return {};
  FloatAttr seed;
  if (!matchPattern(loop.getInitArgs()[0], m_Constant(&seed)) ||
      !seed.getValue().isZero() || seed.getValue().isNegative())
    return {};
  auto add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  auto carry = loop.getRegionIterArgs().front();
  if (!add || !carry.hasOneUse() || !shared::isReorderableSum(add, loop))
    return {};
  if (add.getLhs() == carry) return add.getRhs();
  if (add.getRhs() == carry) return add.getLhs();
  return {};
}

static std::optional<Plan> analyze(func::FuncOp fn, Operation &space, const OwnerMachine &caps,
                                   int64_t l2Bytes) {
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto dims = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!tile || tile.getInt() != 1 || !dims || dims.size() != space.getNumOperands() ||
      space.hasAttr("block.token_span") || space.hasAttr("block.group_axis") ||
      space.hasAttr("block.row_projection") || fn->hasAttr("kir.strict_numerics") ||
      caps.residentRegisters < 1)
    return {};
  auto &body = space.getRegion(0).front();
  if (dims.size() != body.getNumArguments()) return {};
  Plan p;
  for (auto [i, dim] : llvm::enumerate(dims.asArrayRef())) {
    auto n = orderedArgDim(fn, nullptr, space.getOperand(i), dim);
    if (!n || *n <= 0) return {};
    p.axes.push_back(*n);
  }
  auto step = [](scf::ForOp loop) {
    if (loop->hasAttr("kir.sequential_state") ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return int64_t(0);
    return getConstantIntValue(loop.getUpperBound()).value_or(0);
  };
  auto loops = body.getOps<scf::ForOp>();
  if (loops.empty()) return {};
  bool map = false, permutable = true, strided = true;
  for (auto outer : loops) {
    auto nested = outer.getBody()->getOps<scf::ForOp>();
    scf::ForOp inner;
    int64_t m = step(outer), n = 0;
    Value vectorTerm, published;
    if (llvm::hasSingleElement(nested)) {
      inner = *nested.begin();
      n = step(inner);
    } else if (nested.empty()) {
      // A target can already have projected a member contraction as
      // slice reads and a lane sum. Keep its original product rounding.
      auto sum = contribution(outer);
      if (!outer.getNumResults()) {
        auto stores = outer.getBody()->getOps<memref::StoreOp>();
        if (!llvm::hasSingleElement(stores)) return {};
        published = (*stores.begin()).getValue();
        sum = published;
      }
      auto fold = sum ? sum.getDefiningOp<kir::OwnerLaneSum>() : kir::OwnerLaneSum();
      if (!fold || !sum.hasOneUse() || fold->getBlock() != outer.getBody() ||
          (published && (!sum.getType().isF32() ||
                         !compiler::hasFastMath(fold, arith::FastMathFlags::reassoc))))
        return {};
      // A lane_sum fixes the commutative combiner, but changing its
      // tree still needs explicit numerical permission.
      permutable &= compiler::hasFastMath(fold, arith::FastMathFlags::reassoc);
      vectorTerm = fold.getMembers();
      for (auto &op : outer.getBody()->without_terminator())
        if (auto read = dyn_cast<kir::OwnerSlice>(op)) {
          auto axis = read.getMemberAxis();
          int64_t width = orderedArgDim(fn, nullptr, read.getOwnerView(), axis).value_or(0);
          if (read.getStoredMember() || axis != int64_t(read.getOwnerIndices().size()) ||
              width < 1 || (n && n != width))
            return {};
          n = width;
        }
    } else return {};
    if (m < 2 || n < caps.warpSize || m > INT32_MAX || n > caps.residentRegisters ||
        !llvm::isPowerOf2_64(m) || !llvm::isPowerOf2_64(n) ||
        (p.extent && (m != p.extent || n != p.width)))
      return {};
    p.extent = m;
    p.width = n;
    p.lanes[outer.getInductionVar()] = Axis::Owner;
    if (inner) p.lanes[inner.getInductionVar()] = Axis::Member;
    if (inner && !outer.getNumResults() && !inner.getNumResults()) {
      if (!llvm::hasSingleElement(inner.getBody()->getOps<memref::StoreOp>()))
        return {};
      map = true;
      continue;
    }
    auto term = inner ? contribution(inner) : vectorTerm;
    if (!outer.getNumResults() && term) {
      auto stores = outer.getBody()->getOps<memref::StoreOp>();
      if (inner) published = inner.getResult(0);
      if (!llvm::hasSingleElement(stores) || !published || !published.hasOneUse() ||
          (*stores.begin()).getValue() != published)
        return {};
      // This is a publication, not another outer reduction. Keep row
      // coordinates and require a resident panel, like a dense map.
      p.rowSums[published] = term;
      p.lanes[published] = Axis::Owner;
      map = true;
      continue;
    }
    if (!term || (inner && (contribution(outer) != inner.getResult(0) ||
                            !inner.getResult(0).hasOneUse())))
      return {};
    auto reorder = [](scf::ForOp loop) {
      return loop && loop->hasAttrOfType<UnitAttr>("kir.permutable_reduction") &&
             loop->hasAttrOfType<UnitAttr>("kir.reassociate");
    };
    permutable &= reorder(outer) && (!inner || reorder(inner));
    p.folds.push_back({outer, term,
        outer.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>()});
  }
  if (p.folds.empty() || (p.folds.size() == 1 && !map)) return {};

  auto check = [&](Operation *access, Value view, ValueRange coords, bool slice = false) {
    auto base = dyn_cast<BlockArgument>(view);
    if (!base || base.getOwner() != &fn.front() || fn.getArgAttr(base.getArgNumber(), "kir.indexing"))
      return false;
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.shape");
    auto pitch = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.strides");
    auto group = fn.getArgAttrOfType<IntegerAttr>(base.getArgNumber(), "block.alias_group");
    if (!group || group.getInt() < 0 || !shape || !pitch ||
        shape.size() != coords.size() + slice || pitch.size() != shape.size() ||
        coords.empty() || shape.size() > 5 || pitch.asArrayRef().back() != 1 ||
        llvm::any_of(shape.asArrayRef(), [](int64_t v) { return v < 1; }) ||
        llvm::any_of(pitch.asArrayRef(), [](int64_t v) { return v < 1; }))
      return false;
    bool row = false, member = false;
    int64_t rowStride = 0;
    for (auto [i, v] : llvm::enumerate(coords)) {
      auto axis = p.lanes.lookup(v);
      if (axis == Axis::Scalar) continue;
      if (axis == Axis::Member) {
        if (!row || i + 1 != coords.size() || shape[i] != p.width || !isa<BlockArgument>(v))
          return false;
        member = true;
      } else if (axis == Axis::Owner && !row && shape[i] % p.extent == 0) {
        // Only a direct row or a translation by complete groups.
        if (auto add = v.getDefiningOp<arith::AddIOp>()) {
          Value iv = add.getLhs(), start = add.getRhs();
          if (p.lanes.lookup(iv) == Axis::Scalar) std::swap(iv, start);
          auto mul = start.getDefiningOp<arith::MulIOp>();
          if (!isa<BlockArgument>(iv) || !mul || p.lanes.lookup(start) != Axis::Scalar ||
              getConstantIntValue(mul.getRhs()) != p.extent)
            return false;
        } else if (!isa<BlockArgument>(v)) return false;
        rowStride = pitch[i];
        row = true;
      } else return false;
    }
    if (slice) {
      if (!row || member || shape.asArrayRef().back() != p.width) return false;
      member = true;
    }
    if (auto store = dyn_cast<memref::StoreOp>(access)) {
      bool summary = p.rowSums.count(store.getValue());
      // A direct [owners..., row] store need not carry the translated
      // slice marker. Check each dimension and its physical stride.
      auto directRows = [&] {
        if (!summary || coords.size() != p.axes.size() + 1 ||
            !isa<BlockArgument>(coords.back()) || shape.asArrayRef().back() != p.extent)
          return false;
        for (unsigned i = 0; i < p.axes.size(); ++i)
          if (coords[i] != body.getArgument(i) || shape[i] != p.axes[i] ||
              pitch[i] / shape[i + 1] < pitch[i + 1])
            return false;
        return true;
      };
      if (summary != (row && !member) ||
          (summary && p.lanes.lookup(coords.back()) != Axis::Owner) ||
          (access->getBlock() != &body && !member && !summary) ||
          ((member || summary) && !access->hasAttr("kir.disjoint_write") && !directRows()) ||
          !p.writes.insert(base).second)
        return false;
    } else {
      p.reads.insert(base);
      if (member) {
        p.matrices.insert(base);
        strided &= rowStride > p.width;
      }
    }
    return true;
  };

  // Never interchange dependent sweeps or move an effect across an
  // aliased publication. Scalar postprocessing can consume any fold.
  DenseSet<Value> dependent;
  auto unsupported = space.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == &space || op->hasTrait<OpTrait::IsTerminator>())
      return WalkResult::advance();
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (!p.lanes.count(loop.getInductionVar())) return WalkResult::interrupt();
      if (loop->getBlock() == &body && loop.getNumResults())
        dependent.insert(loop.getResult(0));
      return WalkResult::advance();
    }
    if (llvm::any_of(op->getOperands(), [&](Value v) { return dependent.contains(v); })) {
      if (auto loop = op->getParentOfType<scf::ForOp>(); loop && loop.getNumResults())
        return WalkResult::interrupt();
      dependent.insert(op->getResults().begin(), op->getResults().end());
    }
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      bool summary = p.rowSums.count(store.getValue());
      if (auto loop = store->getParentOfType<scf::ForOp>(); loop &&
          (loop.getNumResults() || p.lanes.lookup(loop.getInductionVar()) !=
                                   (summary ? Axis::Owner : Axis::Member)))
        return WalkResult::interrupt();
      if (!check(store, store.getMemRef(), store.getIndices())) return WalkResult::interrupt();
      p.outputs.push_back(store);
    } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (!check(load, load.getMemRef(), load.getIndices())) return WalkResult::interrupt();
    } else if (auto slice = dyn_cast<kir::OwnerSlice>(op)) {
      if (slice.getStoredMember() || slice.getMemberAxis() != int64_t(slice.getOwnerIndices().size()) ||
          !check(slice, slice.getOwnerView(), slice.getOwnerIndices(), true))
        return WalkResult::interrupt();
      p.lanes[op->getResult(0)] = Axis::Both;
      return WalkResult::advance();
    } else if (auto sum = dyn_cast<kir::OwnerLaneSum>(op)) {
      if (p.rowSums.count(sum->getResult(0)))
        return WalkResult::advance();
      bool whole = llvm::any_of(p.folds, [&](Phase &fold) {
        return fold.term == sum.getMembers() && contribution(fold.rows) == sum->getResult(0);
      });
      return whole ? WalkResult::advance() : WalkResult::interrupt();
    } else if (op->getNumResults() != 1 ||
               !getElementTypeOrSelf(op->getResult(0)).isIntOrIndexOrFloat() ||
               (isa<arith::ConstantOp>(op) && isa<ShapedType>(op->getResult(0).getType())) ||
               (!isa<arith::ConstantOp>(op) &&
                (!op->hasTrait<OpTrait::Elementwise>() || !isPure(op) || op->getNumRegions())))
      return WalkResult::interrupt();
    if (op->getNumResults()) {
      Axis axis = Axis::Scalar;
      for (Value v : op->getOperands())
        axis = StripProjection::join(axis, p.lanes.lookup(v));
      p.lanes[op->getResult(0)] = axis;
    }
    return WalkResult::advance();
  });
  if (unsupported.wasInterrupted() || p.matrices.empty() || p.outputs.empty())
    return {};
  for (Value dst : p.writes) {
    for (Value src : p.reads)
      if (!orderedViewsDisjoint(fn, nullptr, src, dst)) return {};
    for (Value other : p.writes)
      if (other != dst && !orderedViewsDisjoint(fn, nullptr, other, dst)) return {};
  }
  // Keep each distinct input and two FP32 intermediates per lane.
  int64_t bits = 0;
  for (auto v : p.matrices)
    bits += cast<MemRefType>(v.getType()).getElementTypeBitWidth();
  int64_t available = caps.residentRegisters / (2 + llvm::divideCeil(bits, 32)) / p.width;
  if (available < 2 || (map && available < p.extent)) return {};
  p.panel = std::min<int64_t>(p.extent, llvm::bit_floor<uint64_t>(available));
  // For interleaved rows, accumulate independent lanes across panels
  // before either horizontal reduction. This permutes the outer terms
  // and needs one extra live FP32 tile per fold. A publication consuming
  // any individual row still requires the whole original panel.
  if (!map && permutable && strided && p.extent > p.panel) {
    int64_t words = 2 + llvm::divideCeil(bits, 32) + p.folds.size();
    int64_t rows = caps.residentRegisters / words / p.width;
    if (rows >= 2) {
      p.panel = llvm::bit_floor<uint64_t>(rows);
      p.carryPanels = true;
      // Traverse recent high addresses first when two sweeps of the
      // inputs would exceed L2. Preserve row order within each transfer.
      double bytes = double(p.extent) * p.width * bits / 8;
      for (auto size : p.axes)
        bytes *= size;
      p.reversePanels = l2Bytes > 0 && 2 * bytes > l2Bytes;
    }
  }
  return p;
}

struct Emitter {
  OwnerTiles &t;
  Plan &p;
  const MatrixTarget &caps;
  DenseMap<Value, Value> values;

  Type type(Axis axis, Type element) {
    element = getElementTypeOrSelf(element);
    if (element.isIndex()) element = t.b.getI64Type();
    if (axis == Axis::Owner) return t.shaped({p.panel}, element);
    if (axis == Axis::Member) return t.shaped({p.width}, element);
    if (axis == Axis::Both) return t.shaped({p.panel, p.width}, element);
    return element;
  }
  Value expand(Value v, Axis axis) {
    auto source = p.lanes.lookup(v);
    return t.like(get(v), type(axis, v.getType()),
                  source == Axis::Scalar ? -1 : source == Axis::Member ? 1 : 0);
  }
  Value memory(Value base, ValueRange indices, Value stored = {}, bool slice = false) {
    SmallVector<Value> coordinates;
    SmallVector<int64_t> axes;
    for (Value i : indices) {
      auto axis = p.lanes.lookup(i);
      axes.push_back(axis == Axis::Scalar ? -1 : axis == Axis::Owner ? 0 : 1);
      coordinates.push_back(get(i));
    }
    if (slice) {
      axes.push_back(1);
      coordinates.push_back(memberLane);
    }
    if (caps.globalTransfer == MatrixTarget::GlobalTransfer::Rectangular &&
        (axes.back() == 1 || (stored && axes.back() == 0))) {
      SmallVector<int64_t> dims(axes.size(), 1);
      for (auto [i, a] : llvm::enumerate(axes)) {
        if (a < 0) continue;
        dims[i] = a == 0 ? p.panel : p.width;
        // Each lane vector starts at an aligned offset. Recover that
        // offset directly, without reducing the vector to one lane.
        coordinates[i] = t.integer(0);
        if (a == 1) continue;
        Value v = indices[i];
        if (auto add = v.getDefiningOp<arith::AddIOp>()) {
          auto start = p.lanes.lookup(add.getLhs()) == Axis::Scalar ? add.getLhs() : add.getRhs();
          coordinates[i] = get(start);
        }
        if (rowStart)
          coordinates[i] = t.b.create<arith::AddIOp>(t.loc, coordinates[i], rowStart);
        coordinates[i] = t.b.create<arith::ShRUIOp>(t.loc, coordinates[i],
                                                  t.integer(llvm::Log2_64(p.panel)));
      }
      if (stored) {
        t.b.create<iblock::MatrixRectWrite>(t.loc, base, reshapeMatrixTile(t, stored, dims), coordinates);
        return {};
      }
      // The register budget above already covers every input and both
      // working values. These reductions consume the whole tile directly,
      // without a staged matrix consumer to hide a shared-memory transfer.
      auto result = readMatrixRectangle(t, base, coordinates, dims, /*allowTma=*/false);
      return reshapeMatrixTile(t, result, {p.panel, p.width});
    }
    auto addr = t.address(base, coordinates, axes);
    if (!stored) {
      auto value = t.read(base, addr);
      if (p.carryPanels && axes.back() == 1)
        value.getDefiningOp()->setAttr("eviction_policy", t.b.getStringAttr("evict_first"));
      return value;
    }
    t.write(base, addr, stored);
    return {};
  }
  Value rowStart, rowLane, memberLane;
  Value get(Value v) {
    if (auto x = values.lookup(v)) return x;
    auto *op = v.getDefiningOp();
    if (!op) {
      if (p.lanes.lookup(v) == Axis::Owner) return rowLane;
      if (p.lanes.lookup(v) == Axis::Member) return memberLane;
      return v;
    }
    if (auto load = dyn_cast<memref::LoadOp>(op))
      return values[v] = memory(load.getMemRef(), load.getIndices());
    if (auto slice = dyn_cast<kir::OwnerSlice>(op))
      return values[v] = memory(slice.getOwnerView(), slice.getOwnerIndices(), {}, true);
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (v.getType().isIndex()) return values[v] = t.integer(cast<IntegerAttr>(c.getValue()).getInt());
      return values[v] = t.b.clone(*c)->getResult(0);
    }
    auto axis = p.lanes.lookup(v);
    SmallVector<Value> args;
    for (Value x : op->getOperands()) args.push_back(expand(x, axis));
    return values[v] = buildTileElementwise(t, *op, args, type(axis, v.getType()));
  }
  void emit() {
    t.blockFragments = true;
    Value owner = t.pid(0);
    auto &body = t.space.getRegion(0).front();
    for (int i = int(p.axes.size()) - 1; i >= 0; --i) {
      auto size = t.integer(p.axes[i]);
      values[body.getArgument(i)] = t.b.create<arith::RemUIOp>(t.loc, owner, size);
      if (i) owner = t.b.create<arith::DivUIOp>(t.loc, owner, size);
    }
    auto captures = values;
    scf::ForOp loop;
    if (p.panel != p.extent) {
      Value zero = t.scalar(0);
      if (p.carryPanels)
        zero = t.like(zero, type(Axis::Both, zero.getType()));
      SmallVector<Value> init(p.folds.size(), zero);
      loop = t.b.create<scf::ForOp>(t.loc, t.integer(0), t.integer(p.extent), t.integer(p.panel), init);
      loop->setAttr("block.runtime_range", t.b.getUnitAttr());
      rowStart = loop.getInductionVar();
      t.b.setInsertionPointToStart(loop.getBody());
      if (p.reversePanels)
        rowStart = t.b.create<arith::SubIOp>(t.loc, t.integer(p.extent - p.panel), rowStart);
    }
    rowLane = rowStart ? t.stepped(rowStart, p.panel) : t.lanes(p.panel);
    memberLane = t.lanes(p.width);
    auto sumPanel = [&](Value tile) {
      return t.reduce(t.reduce(tile, "sum", 1), "sum", 0);
    };
    SmallVector<Value> results;
    for (auto [i, phase] : llvm::enumerate(p.folds)) {
      auto terms = expand(phase.term, Axis::Both);
      Value sum = p.carryPanels ? terms : sumPanel(terms);
      if (loop)
        sum = t.b.create<arith::AddFOp>(t.loc, loop.getRegionIterArgs()[i], sum,
                                        phase.merge.getFastmath());
      results.push_back(sum);
    }
    if (loop) {
      t.b.create<scf::YieldOp>(t.loc, results);
      t.b.setInsertionPointAfter(loop);
      values = std::move(captures);
    }
    for (auto [i, phase] : llvm::enumerate(p.folds)) {
      auto result = loop ? loop.getResult(i) : results[i];
      values[phase.rows.getResult(0)] = p.carryPanels ? sumPanel(result) : result;
    }
    // Evaluate the small projections before issuing any store. The
    // disjointness proof lets CSE share their reads with the full-panel
    // reductions, instead of reloading a tile after its output is visible.
    for (auto write : p.outputs)
      if (auto term = p.rowSums.lookup(write.getValue()))
        values[write.getValue()] = t.reduce(expand(term, Axis::Both), "sum", 1);
    for (auto write : p.outputs) {
      if (p.rowSums.count(write.getValue())) {
        memory(write.getMemRef(), write.getIndices(), values.lookup(write.getValue()));
        continue;
      }
      auto axis = p.lanes.lookup(write.getIndices().back()) == Axis::Member ? Axis::Both : Axis::Scalar;
      memory(write.getMemRef(), write.getIndices(), expand(write.getValue(), axis));
    }
    t.op("end");
    t.blockFragments = false;
    IRRewriter rw(t.fn.getContext());
    DominanceInfo dom(t.program);
    eliminateCommonSubExpressions(rw, dom, t.program);
  }
};
} // namespace

bool projectNestedRows(func::FuncOp fn, Operation &space, StringRef unit, OwnerAccess access,
                       const compiler::TargetProfile &profile) {
  auto *caps = profile.services.get<OwnerMachine>();
  auto *matrix = profile.services.get<MatrixTarget>();
  if (!caps || !matrix) return false;
  auto plan = analyze(fn, space, *caps, matrix->l2CacheBytes);
  if (!plan) return false;
  OwnerTiles t(fn, space, unit, access);
  t.program->removeAttr("block.reuse_member_reads");
  t.program->setAttr("block.reduction_panel", t.b.getDenseI64ArrayAttr({plan->panel, plan->width}));
  Emitter{t, *plan, *matrix, DenseMap<Value, Value>(), {}, {}, {}}.emit();
  space.erase();
  return true;
}
} // namespace intentdsl::block
