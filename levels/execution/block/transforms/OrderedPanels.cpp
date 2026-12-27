#include "PanelProjection.h"
#include "MatrixTransfers.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "intentdsl/levels/execution/block/ir/OrderedPanel.h"
#include "mlir/Pass/Pass.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::block {
namespace {
using namespace projection;

// Matrix updates from independent inner products. An ordered carry stays
// ordered. Only an unobserved relaxed atomic add may also distribute the
// split axis. Both forms preserve each visible narrow rounding point.
struct OrderedPanels : Views {
  using Views::Views;
  scf::ForOp updates;
  Operation *dot = nullptr, *store = nullptr;
  Value a, b, output;
  SmallVector<Value, 2> factors;
  int64_t rows, columns, groups, count, depth;
  int64_t tm = 0, tn = 0, tk = 0;
  bool arrays = false, descriptors = false, fp8 = false, promote = false;
  const AtomicPanelIssue *distributed = nullptr;
  int64_t band = 0;

  // Concurrent updates to one tile serialize at its destination. A complete
  // output sweep can instead evict the tile before its next contribution.
  // Pick the smallest power-of-two row band containing a wave of distinct
  // tiles. Charge the right view once, all left slices and the live outputs.
  int64_t publicationBand(const MatrixTarget &matrix) const {
    if (!distributed || matrix.l2CacheBytes <= 0 || facts.participants <= 0)
      return 0;
    const int64_t across = columns / tn, down = rows / tm;
    const double concurrent = double(facts.participants) * distributed->occupancy;
    int64_t height = 1;
    while (height < down && height * across < concurrent)
      height *= 2;
    if (height >= down || down % height)
      return 0;
    const double bytes = double(groups) * count * depth * (fp8 ? 1 : 2);
    const double perRow = bytes + 2. * columns;
    const double free = matrix.l2CacheBytes - bytes * columns;
    return height * tm * perRow <= free && rows * perRow > free ? height : 0;
  }

  bool match(const TargetProfile &profile) {
    auto *machine = profile.services.get<OwnerMachine>();
    auto *matrix = profile.services.get<MatrixTarget>();
    if (!machine || !matrix || !matrix->smMmaOpsPerNs ||
        !profile.features.count("register-segments") || !fn->hasAttr("kir.structured") ||
        fn->hasAttr("kir.strict_numerics") ||
        fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
        fn->getAttrOfType<StringAttr>("kir.fp_contract") != "on")
      return false;
    SmallVector<Operation *, 2> loops;
    if (fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
          auto name = op->getName().getStringRef();
          if (name == "kir.forall") {
            loops.push_back(op);
          } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
            if (updates) return WalkResult::interrupt();
            updates = loop;
          } else if (name == "kir.tensor_contract") {
            if (dot) return WalkResult::interrupt();
            dot = op;
          } else if (name == "kir.view_store" || name == "kir.atomic.rmw") {
            if (store) return WalkResult::interrupt();
            store = op;
          } else if (!llvm::StringSwitch<bool>(name)
                         .Cases("func.func", "func.return", "kir.constant", "kir.yield", true)
                         .Cases("kir.dim", "kir.domain", "kir.map", "kir.view_load", "scf.yield", true)
                         .Case("kir.pack", true)
                         .Default(false)) {
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        }).wasInterrupted() || !dot || !store || !readLayouts())
      return false;
    const bool atomic = named(store, "kir.atomic.rmw");
    if (loops.size() != (atomic ? 3u : 2u) || loops.front()->getParentOp() != fn ||
        loops[1]->getParentOp() != loops[0] || store->getParentOp() != loops.back())
      return false;
    output = store->getOperand(0);
    if (!layouts.count(output))
      return false;
    Value row, column, step, narrow;
    Operation *initial = nullptr, *rowLoop = nullptr, *columnLoop = nullptr;
    std::optional<int64_t> updateCount;
    auto outType = getElementTypeOrSelf(output);
    if (atomic) {
      // The old value must be dead, the update must be the only access to
      // its alias set, and every output element must be addressed directly.
      // Private ownership then implements one allowed serial interleaving
      // on targets without a suitable atomic publication.
      auto *coords = store->getOperand(1).getDefiningOp();
      if (updates || loops[2]->getParentOp() != loops[1] || dot->getParentOp() != loops[2] ||
          !store->use_empty() || store->getAttrOfType<StringAttr>("mode") != "add" ||
          store->getAttrOfType<StringAttr>("ordering") != "relaxed" ||
          !named(coords, "kir.pack") || coords->getNumOperands() != 2)
        return false;
      row = coords->getOperand(0);
      column = coords->getOperand(1);
      for (auto *loop : loops) {
        auto iv = loop->getRegion(0).front().getArgument(0);
        if (iv == row)
          rowLoop = loop;
        else if (iv == column)
          columnLoop = loop;
        else {
          step = iv;
          updateCount = extent(loop);
        }
      }
      if (!rowLoop || !columnLoop || !step || !updateCount)
        return false;
      narrow = store->getOperand(2);
    } else {
      if (!updates || updates->getParentOp() != loops[1] || dot->getParentOp() != updates ||
          updates.getNumResults() != 1 || constant(updates.getLowerBound()) != 0 ||
          constant(updates.getStep()) != 1 || store->getOperand(1) != updates.getResult(0))
        return false;
      rowLoop = loops[0];
      columnLoop = loops[1];
      row = rowLoop->getRegion(0).front().getArgument(0);
      column = columnLoop->getRegion(0).front().getArgument(0);
      step = updates.getInductionVar();
      updateCount = length(updates.getUpperBound());
      initial = updates.getInitArgs()[0].getDefiningOp();
      auto same = [&](Operation *op, unsigned start) {
        return op->getAttrOfType<StringAttr>("layout") == "ii" &&
               coordinate(op->getOperand(start), row) && coordinate(op->getOperand(start + 1), column);
      };
      if (!named(initial, "kir.view_load") || initial->getOperand(0) != output ||
          !same(initial, 1) || !same(store, 2))
        return false;
      auto *add = updates.getYieldedValues()[0].getDefiningOp();
      if (!code(add, "add") || !plain(add) || add->getOperand(0) != updates.getRegionIterArgs()[0])
        return false;
      narrow = add->getOperand(1);
    }
    auto &out = layouts[output];
    if ((!outType.isF16() && !outType.isBF16()) || out.shape.size() != 2 ||
        out.strides[1] != 1 || out.strides[0] < out.shape[1])
      return false;
    for (auto &item : layouts)
      if (item.first != output && item.second.alias == out.alias)
        return false;
    for (auto *use : output.getUsers())
      if (use != store && use != initial && !named(use, "kir.dim"))
        return false;
    rows = out.shape[0];
    columns = out.shape[1];
    if (extent(rowLoop) != rows || extent(columnLoop) != columns)
      return false;

    auto *castOp = narrow.getDefiningOp();
    if (!code(castOp, "cast") || !plain(castOp) || !castOp->getOperand(0).getType().isF32())
      return false;
    Value value = castOp->getOperand(0);
    while (auto *mul = value.getDefiningOp()) {
      if (!code(mul, "mul"))
        break;
      auto scale = dyn_cast<BlockArgument>(mul->getOperand(1));
      if (!plain(mul) || !scale || scale.getOwner() != &fn.front() || !scale.getType().isF32())
        return false;
      factors.push_back(scale);
      value = mul->getOperand(0);
    }
    if (value != dot->getResult(0) || dot->getNumOperands() != 2)
      return false;
    auto axes = [&](StringRef name, ArrayRef<int64_t> expected) {
      auto v = dot->getAttrOfType<DenseI64ArrayAttr>(name);
      return v && v.asArrayRef() == expected;
    };
    if (!axes("batch_lhs", {}) || !axes("batch_rhs", {}) ||
        !axes("axes_lhs", {0, 1}) || !axes("axes_rhs", {0, 1}))
      return false;
    auto operand = [&](unsigned slot, StringRef layout, Value j, Value k) -> Value {
      auto *read = dot->getOperand(slot).getDefiningOp();
      if (!named(read, "kir.view_load") || !layouts.count(read->getOperand(0)) ||
          read->getAttrOfType<StringAttr>("layout") != layout ||
          !coordinate(read->getOperand(1), j) || !coordinate(read->getOperand(2), k))
        return {};
      return read->getOperand(0);
    };
    a = operand(0, "iaia", row, step);
    b = operand(1, "aiai", step, column);
    if (!a || !b || getElementTypeOrSelf(a) != getElementTypeOrSelf(b) ||
        !nativeProduct(fn, dot, getElementTypeOrSelf(a), profile))
      return false;
    fp8 = isa<Float8E4M3FNType>(getElementTypeOrSelf(a));
    auto &left = layouts[a], &right = layouts[b];
    if (left.shape.size() != 4 || right.shape.size() != 4 ||
        left.strides.back() != 1 || right.strides.back() != 1)
      return false;
    groups = left.shape[1];
    count = left.shape[2];
    depth = left.shape[3];
    if (left.shape[0] != rows || updateCount != count ||
        ArrayRef<int64_t>(right.shape) != ArrayRef<int64_t>{groups, count, depth, columns})
      return false;
    arrays = matrix->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular &&
             llvm::all_of(left.strides, [](int64_t s) { return s > 0; }) &&
             llvm::all_of(right.strides, [](int64_t s) { return s > 0; });
    auto completePanels = [&](int64_t m, int64_t n, int64_t k, int64_t bytes) {
      return rows % m == 0 && columns % n == 0 && depth % k == 0 &&
             (rows / m) * (columns / n) <= INT32_MAX && groups * (depth / k) <= INT32_MAX &&
             matrixDescriptorCompatible(left.shape, left.strides, {m, 1, 1, k}, bytes) &&
             matrixDescriptorCompatible(right.shape, right.strides, {1, 1, k, n}, bytes) &&
             matrixDescriptorCompatible(out.shape, out.strides, {m, n}, 2);
    };
    if (auto *issue = profile.services.get<AtomicPanelIssue>();
        atomic && count > 1 && arrays && outType.isF16() && issue &&
        issue->fits(*matrix, *machine, fp8 ? 8 : 16)) {
      auto m = issue->rows, n = issue->columns, k = issue->depth(fp8 ? 8 : 16);
      if (completePanels(m, n, k, fp8 ? 1 : 2) &&
          (rows / m) * (columns / n) <= INT32_MAX / count &&
          rows * columns <= INT64_MAX / count) {
        tm = m;
        tn = n;
        tk = k;
        distributed = issue;
        band = publicationBand(*matrix);
        return true;
      }
    }
    // A complete rectangular transfer may have a different preferred
    // orientation from a free-standing GEMM. Leave the author's split
    // traversal, scaling and narrow addition in their original order.
    if (auto *issue = profile.services.get<OrderedPanelIssue>();
        arrays && issue && issue->operandBits == (fp8 ? 8 : 16) &&
        issue->fits(*matrix, *machine)) {
      auto m = issue->rows, n = issue->columns, k = issue->depth;
      auto bytes = issue->operandBits / 8;
      if (completePanels(m, n, k, bytes)) {
        tm = m;
        tn = n;
        tk = k;
        return true;
      }
    }
    // Hold the incoming narrow tile across the whole inner product and
    // reserve another FP32 tile for its epilogue. No padding or transposed
    // interpretation of a ragged contracted axis is allowed.
    // For rectangular transfers, a wider RHS reuses the entire captured
    // LHS and halves the number of in-place programs. Require a matching
    // native width and the same live register and staging budget as the
    // smaller shapes. Unmatched or incomplete views keep the narrow tile.
    int64_t span = 64;
    const bool staged = matrix->globalTransfer == MatrixTarget::GlobalTransfer::Descriptor &&
                        matrix->allowTensorMemory && profile.services.get<StagedMatrixTransfer>();
    if (arrays || staged)
      for (const auto &issue : matrix->tiles)
        if (issue.m == 64 && !issue.accepts &&
            (issue.operation.empty() || issue.operation == "contract") &&
            (!issue.maxOperandBytes || issue.maxOperandBytes >= (fp8 ? 1 : 2)))
          span = std::max(span, issue.n);
    for (int64_t m : {64, 32, 16})
      for (int64_t n : {128, 64, 32, 16})
        for (int64_t k : {128, 64, 32}) {
          int64_t panels = (m + n) * k * (fp8 ? 1 : 2);
          int64_t words = panels / 4 + 3 * m * n;
          if (n > span || rows % m || columns % n || depth % k ||
              (rows / m) * (columns / n) > INT32_MAX || groups * (depth / k) > INT32_MAX ||
              panels * 2 > machine->panelBytes || words > machine->residentRegisters)
            continue;
          bool compatible = matrix->globalTransfer == MatrixTarget::GlobalTransfer::Descriptor &&
                            matrix->allowTensorMemory &&
                            matrixDescriptorCompatible(left.shape, left.strides, {m, 1, 1, k}, fp8 ? 1 : 2) &&
                            matrixDescriptorCompatible(right.shape, right.strides, {1, 1, k, n}, fp8 ? 1 : 2);
          // A wider descriptor tile must use a real issue geometry,
          // including the contracted axis. A masked or misaligned operand
          // falls back to the original independent owner rectangle.
          if (n > 64 && !arrays &&
              (!compatible || !llvm::any_of(matrix->tiles, [&](const auto &issue) {
                return issue.m == m && issue.n == n && issue.k == k && !issue.accepts &&
                       (issue.operation.empty() || issue.operation == "contract") &&
                       (!issue.maxOperandBytes || issue.maxOperandBytes >= (fp8 ? 1 : 2));
              })))
            continue;
          // Each finite E4M3FN input is exact and normal or zero in FP16.
          // Keep packed operands in the transfers, widening at the dot to
          // make the full-precision accumulation eligible for warp groups.
          // The staging budget includes the wider RHS layout conversion.
          bool widen = fp8 && staged && compatible && m == 64 &&
                       profile.features.count("warp-group-mma") &&
                       fn->getAttrOfType<StringAttr>("kir.fp8_dot") == "unspecified" &&
                       !kir::requiresSourceDot(dot, Float16Type::get(fn.getContext())) &&
                       nativeProduct(fn, dot, Float16Type::get(fn.getContext()), profile) &&
                       3 * panels + 2 * k * n + 1024 <= machine->panelBytes;
          tm = m; tn = n; tk = k;
          descriptors = compatible;
          promote = widen;
          return true;
        }
    return false;
  }
};

void materialize(OrderedPanels &p) {
  auto fn = p.fn;
  SmallVector<Value, 2> axes(2, p.output);
  if (p.distributed)
    axes.push_back(p.a);
  Tiles t(fn, "owners", "", "block", axes);
  t.blockFragments = true;
  auto &b = t.b;
  auto loc = t.loc;
  publish(p, p.output, b);
  t.program->setAttr("axes", p.distributed ? b.getDenseI64ArrayAttr({0, 1, 2})
                                           : b.getDenseI64ArrayAttr({0, 1}));
  int64_t owners = p.rows * p.columns * (p.distributed ? p.count : 1);
  t.program->setAttr("block.owners", b.getI64IntegerAttr(owners));
  t.program->setAttr("block.owner_tile", b.getI64IntegerAttr(p.tm * p.tn));
  if (p.distributed)
    t.program->setAttr("block.atomic_panels", b.getDenseI64ArrayAttr(
        {p.tm, p.tn, p.tk, p.distributed->warps, p.distributed->occupancy}));
  else
    t.program->setAttr("block.ordered_panels", b.getDenseI64ArrayAttr({p.tm, p.tn, p.tk}));
  t.program->setAttr("block.token_span", b.getI64IntegerAttr(p.tk));
  if (p.descriptors)
    t.program->setAttr("block.segment_transfers", b.getBoolAttr(true));
  auto tick = [&](int64_t n) { return b.create<arith::ConstantIntOp>(loc, n, 32); };
  Value group = t.pid(0), rowBlocks = t.integer(p.rows / p.tm);
  Value ib, jb, s;
  if (p.distributed) {
    // Only permute independent contributions. Adjacent blocks still
    // stream consecutive columns, and each split keeps its own K loop.
    auto columns = t.integer(p.columns / p.tn);
    jb = b.create<arith::RemUIOp>(loc, group, columns);
    auto line = b.create<arith::DivUIOp>(loc, group, columns);
    if (p.band) {
      t.program->setAttr("block.atomic_sweep_rows", b.getI64IntegerAttr(p.band * p.tm));
      auto height = t.integer(p.band), splits = t.integer(p.count);
      auto sweep = b.create<arith::DivUIOp>(loc, line, height);
      auto base = b.create<arith::DivUIOp>(loc, sweep, splits);
      auto offset = b.create<arith::RemUIOp>(loc, line, height);
      ib = b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, base, height), offset);
      s = b.create<arith::RemUIOp>(loc, sweep, splits);
    } else {
      ib = b.create<arith::RemUIOp>(loc, line, rowBlocks);
      s = b.create<arith::DivUIOp>(loc, line, rowBlocks);
    }
  } else {
    ib = b.create<arith::RemUIOp>(loc, group, rowBlocks);
    jb = b.create<arith::DivUIOp>(loc, group, rowBlocks);
  }
  Value i, j, dst, initial;
  if (p.arrays && !p.distributed) {
    initial = readMatrixRectangle(t, p.output, {ib, jb}, {p.tm, p.tn}, false);
    initial.getDefiningOp()->setAttr("block.complete_rectangle", b.getUnitAttr());
  } else if (!p.arrays) {
    i = t.stepped(b.create<arith::MulIOp>(loc, ib, t.integer(p.tm)), p.tm);
    j = t.stepped(b.create<arith::MulIOp>(loc, jb, t.integer(p.tn)), p.tn);
    dst = t.address(p.output, {i, j}, {0, 1});
    initial = t.read(p.output, dst);
  }
  auto outType = RankedTensorType::get({p.tm, p.tn}, getElementTypeOrSelf(p.output));
  Value zero = t.like(t.scalar(0), outType.clone(b.getF32Type()));
  scf::ForOp outer;
  if (!p.distributed) {
    outer = b.create<scf::ForOp>(loc, tick(0), tick(p.count), tick(1), ValueRange{initial});
    outer->setAttr("block.runtime_range", b.getUnitAttr());
    if (p.arrays)
      outer->setAttr("block.token_span", b.getI64IntegerAttr(p.tk));
    b.setInsertionPointToStart(outer.getBody());
    s = b.create<arith::ExtUIOp>(loc, b.getI64Type(), outer.getInductionVar());
  }
  auto inner = b.create<scf::ForOp>(loc, tick(0), tick(p.groups * (p.depth / p.tk)),
                                    tick(1), ValueRange{zero});
  inner->setAttr("block.runtime_range", b.getUnitAttr());
  b.setInsertionPointToStart(inner.getBody());
  Value iv = b.create<arith::ExtUIOp>(loc, b.getI64Type(), inner.getInductionVar());
  Value chunks = t.integer(p.depth / p.tk);
  Value g = b.create<arith::DivUIOp>(loc, iv, chunks);
  Value z = b.create<arith::RemUIOp>(loc, iv, chunks);
  Value left, right;
  if (p.arrays || p.descriptors) {
    auto panel = [&](Value view, ValueRange at, ArrayRef<int64_t> dims, int64_t m, int64_t n) {
      Value part;
      if (p.descriptors) {
        SmallVector<Value> offsets(at);
        for (auto [axis, extent] : llvm::enumerate(dims))
          if (extent > 1)
            offsets[axis] = b.create<arith::MulIOp>(loc, offsets[axis], t.integer(extent));
        auto &layout = p.layouts[view];
        part = readMatrixDescriptor(t, view, offsets, layout.shape, layout.strides, dims);
      } else {
        part = readMatrixRectangle(t, view, at, dims, false);
        part.getDefiningOp()->setAttr("block.complete_rectangle", b.getUnitAttr());
      }
      return t.reshapeTile(part, {m, n});
    };
    left = panel(p.a, {ib, g, s, z}, {p.tm, 1, 1, p.tk}, p.tm, p.tk);
    right = panel(p.b, {g, s, z, jb}, {1, 1, p.tk, p.tn}, p.tk, p.tn);
  } else {
    Value k = t.stepped(b.create<arith::MulIOp>(loc, z, t.integer(p.tk)), p.tk);
    left = t.read(p.a, t.address(p.a, {i, g, s, k}, {0, -1, -1, 1}));
    right = t.read(p.b, t.address(p.b, {g, s, k, j}, {-1, -1, 0, 1}));
  }
  if (p.promote) {
    auto widen = [&](Value v) -> Value {
      auto type = cast<RankedTensorType>(v.getType()).clone(b.getF16Type());
      return b.create<arith::ExtFOp>(loc, type, v);
    };
    left = widen(left);
    right = widen(right);
  }
  t.sourceDot = p.dot;
  Value partial = t.dot(left, right, false, inner.getRegionIterArgs()[0]);
  if (p.fp8)
    partial.getDefiningOp()->setAttr("block.exact_acc", b.getUnitAttr());
  b.create<scf::YieldOp>(loc, partial);
  b.setInsertionPointAfter(inner);
  Value updated = inner.getResult(0);
  for (auto factor : llvm::reverse(p.factors))
    updated = b.create<arith::MulFOp>(loc, updated, t.like(factor, updated.getType()));
  Value narrow = b.create<arith::TruncFOp>(loc, outType, updated);
  if (p.distributed) {
    b.create<iblock::MatrixRectAdd>(loc, p.output, narrow, ib, jb);
  } else {
    Value next = b.create<arith::AddFOp>(loc, outer.getRegionIterArgs()[0], narrow);
    b.create<scf::YieldOp>(loc, next);
    b.setInsertionPointAfter(outer);
    if (p.arrays)
      b.create<iblock::MatrixRectWrite>(loc, p.output, outer.getResult(0), ValueRange{ib, jb});
    else
      t.write(p.output, dst, outer.getResult(0));
  }
  t.op("end");
  auto &body = fn.front();
  while (body.back().getPrevNode() != &body.front())
    body.back().getPrevNode()->erase();
  fn->removeAttr("kir.structured");
}

struct FormOrderedPanels : PassWrapper<FormOrderedPanels, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormOrderedPanels)
  const TargetProfile *target;
  explicit FormOrderedPanels(const TargetProfile &p) : target(&p) {}
  void runOnOperation() override {
    if (auto *facts = target->services.get<CallFacts>()) {
      OrderedPanels p{getOperation(), *facts};
      if (p.match(*target))
        materialize(p);
    }
  }
};
} // namespace
void registerOrderedPanels(compiler::Pipeline &unit) {
  unit.contributions.push_back({
      "ordered-panel-products", "block@segments",
      [](mlir::OpPassManager &pm, const compiler::TargetProfile &target) {
        pm.addNestedPass<mlir::func::FuncOp>(std::make_unique<FormOrderedPanels>(target));
        return llvm::Error::success();
      }});
}
} // namespace intentdsl::block
