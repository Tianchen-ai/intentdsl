#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "MemberAccess.h"
#include "OwnerBuilder.h"
#include "NaturalExp.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/PreparedPanel.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include <cmath>
#include <set>
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::mojo_pipeline {
using namespace intentdsl::compiler;
using namespace mlir;

void registerOwnerMemberPatterns(Pipeline &, DialectGate &);

namespace {
void bindOwnerOperations(func::FuncOp fn, OpBuilder &b,
                         llvm::iterator_range<Block::iterator> source,
                         IRMapping &mapping) {
  for (Operation &op : source)
    b.clone(op, mapping);
  for (auto [input, output] : mapping.getValueMap()) {
    auto oldType = dyn_cast<RankedTensorType>(input.getType());
    if (!oldType || oldType.hasStaticShape() || !intentdsl::kir::memberAxis(input))
      continue;
    int64_t extent = intentdsl::kir::memberExtent(fn, input, "cpu.shape");
    int64_t width = llvm::PowerOf2Ceil(uint64_t(std::max<int64_t>(1, extent)));
    output.setType(oldType.cloneWith(ArrayRef<int64_t>{width}, oldType.getElementType()));
  }
}

} // namespace

// Capture the physical product sites after CPU vectorization and after
// checking the worker plan. A requested BRGEMM may have been declined.
static void describeProducts(Operation &space, func::FuncOp fn, int64_t owners,
                             Builder &b) {
  auto extent = space.getAttrOfType<DenseI64ArrayAttr>("cpu.projection_extent");
  auto tile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.projected_product");
  StringRef layout = "projected";
  if (!tile) {
    tile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.slice_panel");
    layout = "sliced";
  }
  if (!tile) {
    extent = space.getAttrOfType<DenseI64ArrayAttr>("cpu.indexed_extent");
    tile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.indexed_tile");
    layout = space.hasAttr("cpu.projected_panel") ? "indexed-columns" : "indexed-rows";
  }
  if (!extent || !tile)
    return;
  SmallVector<Attribute> sites;
  space.walk([&](Operation *op) {
    if (auto mm = dyn_cast<cpu::PanelMatmul>(op)) {
      if (mm->hasAttr("cpu.prepared_panel"))
        sites.push_back(b.getDenseI64ArrayAttr({
            int64_t(mm.getM()), int64_t(mm.getN()), int64_t(mm.getK()),
            int64_t(mm.getAccumulate())}));
      return;
    }
    auto shape = op->getAttrOfType<DenseI64ArrayAttr>("cpu.register_panel");
    auto block = op->getAttrOfType<DenseI64ArrayAttr>("cpu.register_extent");
    if (shape && block && shape.size() == 3 && block.size() == 3)
      sites.push_back(b.getDenseI64ArrayAttr({
          block[0], block[1], block[2], shape[0], shape[1], shape[2]}));
  });
  if (sites.empty())
    return;
  auto reuse = space.getAttrOfType<IntegerAttr>("cpu.projection_reuse");
  fn->setAttr("cpu.product_plan", b.getDictionaryAttr({
      b.getNamedAttr("layout", b.getStringAttr(layout)),
      b.getNamedAttr("owners", b.getI64IntegerAttr(owners)),
      b.getNamedAttr("extent", extent), b.getNamedAttr("tile", tile),
      b.getNamedAttr("reuse", b.getI64IntegerAttr(reuse ? reuse.getInt() : 1)),
      b.getNamedAttr("invariant_rhs", b.getBoolAttr(space.hasAttr("cpu.invariant_projection_rhs"))),
      b.getNamedAttr("sites", b.getArrayAttr(sites))}));
}

static LogicalResult lowerMojoOrdered(Operation &task, RewriterBase &b,
                                      const TargetProfile &profile) {
  auto fn = task.getParentOfType<func::FuncOp>();
  auto &space = task.getRegion(0).front().front();
  Location loc = space.getLoc();

  auto partitions = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
  int64_t owners =
      partitions ? partitions.getInt()
                 : space.getAttrOfType<IntegerAttr>("cpu.owners").getInt();
  auto ownerSpan = space.getAttrOfType<IntegerAttr>("cpu.task_owner_span");
  auto workerGrain = space.getAttrOfType<IntegerAttr>("cpu.worker_grain");
  auto cyclicWorkers = space.getAttrOfType<BoolAttr>("cpu.cyclic_workers");
  auto workerBatch = space.getAttrOfType<IntegerAttr>("cpu.worker_batch");
  if (!workerGrain || !cyclicWorkers || !workerBatch)
    return space.emitError("missing CPU worker schedule");
  int64_t grain = workerGrain.getInt();
  bool useCyclic = cyclicWorkers.getValue();
  int64_t ownerStep = workerBatch.getInt();
  bool projected = space.hasAttr("cpu.explicit_owner_group");
  // Carry geometry from realized loops, separately from the schedule
  // requested by the caller. Omit work counts for unresolved placements.
  if (projected && !partitions) {
    SmallVector<Attribute> sweeps;
    space.walk([&](Operation *loop) {
      auto inputs = loop->getAttrOfType<DenseI64ArrayAttr>("cpu.member_inputs");
      auto panel = loop->getAttrOfType<DenseI64ArrayAttr>("cpu.score_panel");
      if (!inputs || inputs.size() != 5 || !panel || panel.size() != 2 ||
          panel[0] <= 0 || panel[1] <= 0 || owners % panel[0] || inputs[0] % panel[1])
        return;
      SmallVector<Attribute> products;
      loop->walk([&](Operation *local) {
        auto shape = local->getAttrOfType<DenseI64ArrayAttr>("cpu.register_panel");
        auto extent = local->getAttrOfType<DenseI64ArrayAttr>("cpu.register_extent");
        if (shape && extent && shape.size() == 3 && extent.size() == 3)
          products.push_back(b.getDenseI64ArrayAttr({
              extent[0], extent[1], extent[2], shape[0], shape[1], shape[2]}));
      });
      if (!products.empty())
        sweeps.push_back(b.getDictionaryAttr({
            b.getNamedAttr("owners", b.getI64IntegerAttr(owners)),
            b.getNamedAttr("panel", panel), b.getNamedAttr("inputs", inputs),
            b.getNamedAttr("products", b.getArrayAttr(products))}));
    });
    if (!sweeps.empty())
      fn->setAttr("cpu.member_sweeps", b.getArrayAttr(sweeps));
  }
  auto windowAttr = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto foldTile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_tile");
  auto decoded = space.getAttrOfType<DenseI64ArrayAttr>("cpu.decoded_panel");
  auto vectors = space.getAttrOfType<DenseI64ArrayAttr>("cpu.decoded_vectors");
  if (ownerStep > 1 && !projected)
    return space.emitError("missing explicit CPU owner group for Mojo");
  if (projected && !foldTile) {
    auto width = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    if (ownerStep < 1 || !width || width.getInt() != ownerStep || grain % ownerStep != 0)
      return space.emitError("worker stride or grain disagrees with materialized owner group");
  }
  VectorType foldPanel;
  if (decoded || vectors) {
    auto dimensions = decoded ? decoded : vectors;
    auto *target = profile.services.get<cpu::RowMachine>();
    if (!target || (decoded && vectors) || !profile.features.count("decoded-panels") ||
        bool(profile.features.count("decoded-brgemm")) != bool(decoded) ||
        !projected || foldTile || owners <= 0 || ownerStep < 1 || grain < ownerStep ||
        dimensions.size() != 3 || dimensions[0] <= 0 || dimensions[1] != ownerStep ||
        dimensions[2] <= 0 || dimensions[2] % 32 || owners % ownerStep ||
        !intentdsl::kir::permitsContraction(fn))
      return space.emitError("invalid decoded panel geometry or target");
    auto m = dimensions[0], n = dimensions[1], k = dimensions[2];
    if (m > 256 || n > 64 || k > target->privatePanelBytes ||
        k > target->privatePanelBytes / 4 / n - m ||
        (target->ownerStackBytes > 0 && k > target->ownerStackBytes / 4 / n - m) ||
        k > (target->l2CacheBytes - 4 * m * n) / (4 * n + 2 * m))
      return space.emitError("decoded panel exceeds the worker's private capacity");
    bool right = false, destination = false;
    space.walk([&](memref::AllocaOp alloc) {
      auto type = alloc.getType();
      if (type.getLayout().isIdentity()) {
        right |= type.getElementType().isBF16() && type.getShape() == ArrayRef<int64_t>({n, k});
        destination |= type.getElementType().isF32() && type.getShape() == ArrayRef<int64_t>({m, n});
      }
    });
    if (!right || !destination)
      return space.emitError("incomplete private decoded panel storage");
  }
  if (decoded) {
    auto *target = profile.services.get<cpu::RowMachine>();
    auto status = space.walk([&](vector::ContractionOp op) {
      auto lhs = op.getLhsType(), rhs = op.getRhsType();
      if (foldPanel || !lhs.getElementType().isBF16() || !rhs.getElementType().isBF16() ||
          !intentdsl::kir::hasFastMath(op, arith::FastMathFlags::contract) ||
          !intentdsl::kir::hasFastMath(op, arith::FastMathFlags::reassoc) ||
          !matchPattern(op.getAcc(), m_PosZeroFloat()) ||
          lhs.getShape() != ArrayRef<int64_t>({decoded[0],decoded[2]}) ||
          rhs.getShape() != ArrayRef<int64_t>({decoded[1],decoded[2]}) ||
          op->getAttrOfType<StringAttr>("intent.implementation") != target->foldBF16 ||
          !intentdsl::kir::permitsBf16Dot(op))
        return WalkResult::interrupt();
      foldPanel = lhs;
      return WalkResult::advance();
    });
    if (!foldPanel || status.wasInterrupted())
      return space.emitError("invalid decoded panel contraction");
    if (auto error = profile.checkImplementation(target->foldBF16))
      return space.emitError() << llvm::toString(std::move(error));
  }
  if (foldTile)
    space.walk([&](vector::ContractionOp op) {
      foldPanel = op.getLhsType();
      return WalkResult::interrupt();
    });
  if (foldTile && !foldPanel)
    return space.emitError("selected weighted fold has no CPU panel");

  auto dimOf = [&](Value view, unsigned axis) {
    auto slot = cast<BlockArgument>(view).getArgNumber();
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape")[axis];
  };
  auto projection = intentdsl::cpu::readProjectionOperands(space);
  auto &panel = projection.scores;
  bool matrixScores = panel && panel->dot->hasAttr("cpu.group_score_load");
  // Recheck the selection when resuming a CPU checkpoint. The worker ABI
  // has exactly one host-prepared plan and a private scratchpad per worker.
  cpu::PanelMatmul prepared;
  const auto *plan = profile.services.get<cpu::PreparedPanel>();
  auto bound = space.walk([&](cpu::PanelMatmul mm) {
    if (!intentdsl::kir::permitsContraction(fn) || mm->hasAttr("cpu.separate_product")) {
      mm.emitError("invalid prepared panel without contraction permission");
      return WalkResult::interrupt();
    }
    if (!plan || mm->getAttrOfType<StringAttr>("cpu.prepared_panel") != plan->implementation ||
        mm.getRowScale() || mm.getRowOrigin() || mm->hasAttr("cpu.register_panel") ||
        mm.getAccumulate() != mm->hasAttr("cpu.prepared_accumulate") ||
        (mm.getAccumulate() && !plan->canAddPartial(mm)) ||
        !plan->accepts(mm.getM(), mm.getN(), mm.getK()) || matrixScores || foldPanel ||
        (prepared && (prepared.getM() != mm.getM() || prepared.getK() != mm.getK() ||
                      prepared.getN() != mm.getN() ||
                      prepared.getAccumulate() != mm.getAccumulate()))) {
      mm.emitError("invalid prepared panel geometry or conflicting worker plan");
      return WalkResult::interrupt();
    }
    if (auto err = profile.checkImplementationForOp(
            profile.services.get<cpu::RowMachine>()->panelProduct, mm)) {
      mm.emitError() << llvm::toString(std::move(err));
      return WalkResult::interrupt();
    }
    prepared = mm;
    return WalkResult::advance();
  });
  if (bound.wasInterrupted())
    return failure();
  describeProducts(space, fn, owners, b);
  bool brg = matrixScores || bool(foldPanel) || bool(prepared);
  auto valuePanel = brg && projection.valueContract ? projection.values : std::nullopt;
  if (brg && projection.valueContract && !valuePanel)
    return space.emitError("weighted contraction has no proven value view");
  bool pv = bool(valuePanel);
  bool packedPV = pv && panel->element.isBF16();
  bool checkFinite =
      pv && llvm::any_of(space.getRegion(0).front(), [](Operation &op) {
        return op.getName().getStringRef() == "cpu.all_finite";
      });
  if (space.hasAttr("cpu.value_width") && !pv)
    return space.emitError("selected value panel has no explicit contraction");
  // Resuming from a CPU artifact must respect the current target's
  // memory budget as well. Do not silently turn a workspace into a
  // stack allocation when the capability is disabled.
  int64_t workspaceLimit = profile.services.get<cpu::RowMachine>()->taskWorkspaceBytes;
  if (space.walk([&](Operation *op) {
        if (!op->hasAttr("cpu.task_workspace"))
          return WalkResult::advance();
        auto alloc = dyn_cast<memref::AllocaOp>(op);
        if (!alloc || !op->getAttrOfType<UnitAttr>("cpu.task_workspace") ||
            !alloc.getType().hasStaticShape() || !alloc.getType().getElementType().isF32() ||
            alloc.getType().getNumElements() > workspaceLimit / 4)
          return WalkResult::interrupt();
        workspaceLimit = 0;
        return WalkResult::advance();
      }).wasInterrupted())
    return space.emitError("private task workspace exceeds the owner budget");
  bool usesStack = space.walk([](Operation *op) {
    return isa<memref::AllocaOp>(op) || op->getName().getStringRef() == "cpu.local_buffer"
        ? WalkResult::interrupt() : WalkResult::advance();
  }).wasInterrupted();

  OperationState progState(loc, "mojo_row.ordered_program");
  progState.addAttribute("grain", b.getI64IntegerAttr(grain));
  if (windowAttr) {
    progState.addAttribute("owner_batch", b.getI64IntegerAttr(ownerStep));
    progState.addAttribute("window_slots", windowAttr);
  }
  progState.addRegion();
  progState.addRegion();
  Operation *prog = b.create(progState);

  // Region 0: row.mojo
  Block &kOuter = prog->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&kOuter);
  SmallVector<Attribute> hostArgTypes;
  auto privateColumns =
      space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  for (auto arg : fn.getArguments())
    hostArgTypes.push_back(TypeAttr::get(arg.getType()));

  auto *ownerFn =
      makeOp(b, loc, "owner_fn", {}, {},
             {b.getNamedAttr("user_arity",
                             b.getI64IntegerAttr(fn.getNumArguments())),
              b.getNamedAttr("uses_stack", b.getBoolAttr(usesStack)),
              b.getNamedAttr("owners", b.getI64IntegerAttr(owners))},
             1);
  makeOp(b, loc, "end");

  Block &fnBb = ownerFn->getRegion(0).emplaceBlock();
  SmallVector<Value> paramVals;
  for (auto arg : fn.getArguments())
    paramVals.push_back(fnBb.addArgument(arg.getType(), loc));
  Value loArg = fnBb.addArgument(b.getI64Type(), loc);
  Value hiArg = fnBb.addArgument(b.getI64Type(), loc);
  if (brg) {
    prog->setAttr("brgemm", b.getUnitAttr());
    ownerFn->setAttr("brgemm", b.getUnitAttr());
    fnBb.addArgument(b.getIndexType(), loc);
    fnBb.addArgument(b.getIndexType(), loc);
    if (packedPV || checkFinite) {
      ownerFn->setAttr("packed_values", b.getUnitAttr());
      if (!packedPV)
        ownerFn->setAttr("value_type", TypeAttr::get(panel->element));
      fnBb.addArgument(b.getIndexType(), loc);
      if (checkFinite) {
        ownerFn->setAttr("check_finite", b.getUnitAttr());
        auto slot = cast<BlockArgument>(valuePanel->read->getOperand(0));
        ownerFn->setAttr("finite_value_slot", b.getI64IntegerAttr(slot.getArgNumber()));
        fnBb.addArgument(b.getI32Type(), loc);
      }
    }
  }

  b.setInsertionPointToEnd(&fnBb);

  Block &ownerBody = space.getRegion(0).front();
  auto *setupEnd = intentdsl::cpu::taskSetupEnd(ownerBody);
  IRMapping taskValues;
  taskValues.map(fn.getArguments(), paramVals);
  Value loInt = b.create<arith::IndexCastOp>(loc, b.getIndexType(), loArg);
  Value hiInt = b.create<arith::IndexCastOp>(loc, b.getIndexType(), hiArg);
  auto setup = ownerBody.begin();
  if (auto *interval = intentdsl::cpu::taskInterval(ownerBody)) {
    taskValues.map(interval->getResult(0), loInt);
    taskValues.map(interval->getResult(1), hiInt);
    ++setup;
  }
  if (setup != setupEnd->getIterator()) {
    if (ownerSpan) {
      Value cursor = loInt;
      auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
      for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
        int64_t extent = partitions ? owners : std::max<int64_t>(1,
            dimOf(space.getOperand(ax), axes[ax]));
        Value radix = constIdx(b, loc, extent);
        Value rem = b.create<arith::RemSIOp>(loc, cursor, radix);
        taskValues.map(ownerBody.getArgument(ax), rem);
        cursor = b.create<arith::DivSIOp>(loc, cursor, radix);
      }
    }
    bindOwnerOperations(fn, b, llvm::make_range(setup, setupEnd->getIterator()),
                        taskValues);
  }

  if (setupEnd != ownerBody.getTerminator()) {
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto *ownerLoop = makeOp(
        b, loc, "for_range", {loInt, hiInt, constIdx(b, loc, ownerStep)}, {}, {}, 1);
    Block &oBb = ownerLoop->getRegion(0).emplaceBlock();
    Value owner = oBb.addArgument(b.getIndexType(), loc);

    b.setInsertionPointToEnd(&oBb);
    int64_t pitch = 1;
    for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
      // The induction variable names a private reduction partition,
      // whose count can exceed the number of physical output columns.
      int64_t ext = partitions ? owners : std::max<int64_t>(
          1, dimOf(space.getOperand(ax), axes[ax]));
      auto padded = pitch == 1 && innerAttr && ax == unsigned(innerAttr.getInt())
                        ? space.getAttrOfType<IntegerAttr>("cpu.owner_pitch")
                        : IntegerAttr{};
      if (padded)
        ext = padded.getInt();
      Value base =
          pitch == 1
              ? owner
              : (llvm::isPowerOf2_64(uint64_t(pitch))
                     ? b.create<arith::ShRUIOp>(
                            loc, owner,
                            constIdx(b, loc, llvm::Log2_64(uint64_t(pitch))))
                           .getResult()
                     : b.create<arith::DivSIOp>(loc, owner, constIdx(b, loc, pitch))
                           .getResult());
      Value coord =
          ext <= 1
              ? constIdx(b, loc, 0)
              : (llvm::isPowerOf2_64(uint64_t(ext))
                     ? b.create<arith::AndIOp>(loc, base, constIdx(b, loc, ext - 1))
                           .getResult()
                     : b.create<arith::RemSIOp>(loc, base, constIdx(b, loc, ext))
                           .getResult());
      taskValues.map(ownerBody.getArgument(ax), coord);
      pitch *= ext;
    }

    bindOwnerOperations(fn, b, llvm::make_range(setupEnd->getIterator(),
                                                ownerBody.getTerminator()->getIterator()), taskValues);
    makeOp(b, loc, "end");
  }
  b.setInsertionPointToEnd(&fnBb);
  if (brg)
    makeOp(b, loc, "panel_return", {}, {},
           {b.getNamedAttr("code", b.getI32IntegerAttr(0))});
  makeOp(b, loc, "end");

  // Region 1: entry.c (structured C host function + OpenMP loop + kernel call)
  Block &hBb = prog->getRegion(1).emplaceBlock();
  b.setInsertionPointToEnd(&hBb);
  std::set<std::pair<std::string, std::string>> atomics;
  space.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "owner_atomic")
      atomics.emplace(op->getAttrOfType<StringAttr>("kind").str(),
                      op->getAttrOfType<StringAttr>("ordering").str());
  });
  SmallVector<Attribute> atomicKinds, atomicOrderings;
  for (const auto &[kind, ordering] : atomics) {
    atomicKinds.push_back(b.getStringAttr(kind));
    atomicOrderings.push_back(b.getStringAttr(ordering));
  }
  SmallVector<NamedAttribute, 6> cFnAttrs{
      b.getNamedAttr("arg_types", b.getArrayAttr(hostArgTypes))};
  if (space.walk([](cpu::RelaxedAccumulate) { return WalkResult::interrupt(); }).wasInterrupted())
    cFnAttrs.push_back(b.getNamedAttr("f32_accumulate", b.getUnitAttr()));
  if (!atomicKinds.empty()) {
    cFnAttrs.push_back(
        b.getNamedAttr("atomic_kinds", b.getArrayAttr(atomicKinds)));
    cFnAttrs.push_back(
        b.getNamedAttr("atomic_orderings", b.getArrayAttr(atomicOrderings)));
  }
  if (checkFinite)
    cFnAttrs.push_back(b.getNamedAttr("check_finite", b.getUnitAttr()));
  if (pv && space.hasAttr("cpu.worker_output_ftz"))
    cFnAttrs.push_back(b.getNamedAttr("worker_output_ftz", b.getUnitAttr()));
  auto *cFn = makeOp(b, loc, "c_host_fn", {}, {}, cFnAttrs, 1);
  makeOp(b, loc, "end");

  Block &cFnBb = cFn->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&cFnBb);
  if (brg) {
    cFn->setAttr("brgemm", b.getUnitAttr());
    auto *handle = makeOp(b, loc, "owner_brgemm_plan", {}, {},
           {b.getNamedAttr(
                "rows", b.getI64IntegerAttr(prepared ? prepared.getM()
                                            : decoded ? decoded[0] : foldTile ? ownerStep : panel->tokens)),
            b.getNamedAttr("cols",
                           b.getI64IntegerAttr(prepared ? prepared.getN()
                                               : foldTile ? foldTile[1] : ownerStep)),
            b.getNamedAttr("dtype",
                           b.getI64IntegerAttr(
                               prepared ? 0
                               : foldPanel ? (foldPanel.getElementType().isBF16() ? 1 : 2)
                               : panel->element.isF32() ? 0
                               : panel->element.isF16() ? 2
                                                        : 1)),
            b.getNamedAttr("depth", b.getI64IntegerAttr(
                                        prepared ? prepared.getK()
                                        : foldPanel ? foldPanel.getDimSize(1)
                                        : panel->element.isF32()
                                            ? panel->depth
                                            : panel->depth & ~int64_t(1)))});
    if (prepared && prepared.getAccumulate())
      handle->setAttr("accumulate", b.getUnitAttr());
  }
  if (packedPV || checkFinite) {
    auto &value = *valuePanel;
    IntegerAttr magnitudeLimit;
    for (auto &op : space.getRegion(0).front())
      if (op.getName().getStringRef() == "cpu.all_finite")
        magnitudeLimit = op.getAttrOfType<IntegerAttr>("magnitude_limit");
    cFn->setAttr("packed_values", b.getUnitAttr());
    auto arg = cast<BlockArgument>(value.read->getOperand(0));
    auto i64 = [&](int64_t v) { return b.getI64IntegerAttr(v); };
    auto slot = i64(arg.getArgNumber());
    int64_t rows = value.elements / value.columns;
    if (!packedPV) {
      cFn->setAttr("borrowed_values", b.getUnitAttr());
      auto check = b.create<intentdsl::rowmojo::MojoCheckValueTable>(
          loc, slot, i64(rows), i64(value.columns), i64(value.tokens),
          TypeAttr::get(panel->element));
      check->setAttr("intent.implementation", b.getStringAttr("exits/mojo::check-value-rows"));
      if (magnitudeLimit)
        check->setAttr("magnitude_limit", magnitudeLimit);
    } else {
      int64_t allocationRows = rows;
      IntegerAttr packedPlaneRows;
      if (value.tokens % 2) {
        int64_t pitch;
        if (__builtin_add_overflow(value.tokens, int64_t(1), &pitch) ||
            __builtin_mul_overflow(rows / value.tokens, pitch, &allocationRows))
          return space.emitError("packed value table exceeds the index range");
        packedPlaneRows = i64(pitch);
      }
      auto pack = b.create<intentdsl::rowmojo::MojoPackValueTable>(
          loc, slot, i64(rows), i64(value.columns), i64(value.tokens),
          i64(allocationRows), packedPlaneRows, checkFinite ? b.getUnitAttr() : UnitAttr());
      pack->setAttr("intent.implementation", b.getStringAttr("exits/mojo::pack-bf16-rows"));
      if (magnitudeLimit)
        pack->setAttr("magnitude_limit", magnitudeLimit);
    }
  }
  bool direct = !brg && !privateColumns && owners > 0 && owners <= grain;
  auto *ompFor = direct ? nullptr : makeOp(
      b, loc, "c_omp_for", {}, {},
      {b.getNamedAttr("count", b.getI64IntegerAttr(owners)),
       b.getNamedAttr("grain", b.getI64IntegerAttr(grain))},
      1);
  if (ompFor) {
    if (useCyclic) {
      int64_t chunks = owners / grain + (owners % grain != 0);
      ompFor->setAttr("dynamic_chunks", b.getI64IntegerAttr(chunks));
      // Preserve locality of the contiguous index and value streams across
      // variable-length gathers. A full round of probes per worker must
      // cost at most one probe per useful chunk, even for a balanced input.
      auto *machine = profile.services.get<cpu::RowMachine>();
      int64_t team = machine->workers;
      if (!brg && !privateColumns && team > 1 &&
          team <= intentdsl::rowmojo::MojoCOmpFor::maxLocalQueues &&
          team * 64 <= machine->l1CacheBytes && chunks >= team * team &&
          space.walk([](vector::GatherOp) {
            return WalkResult::interrupt();
          }).wasInterrupted())
        ompFor->setAttr("local_queues", b.getI64IntegerAttr(team));
    }
    makeOp(b, loc, "end");
    if (privateColumns)
      ompFor->setAttr("private_columns", privateColumns);
    if (brg)
      ompFor->setAttr("brgemm", b.getUnitAttr());
    b.setInsertionPointToEnd(&ompFor->getRegion(0).emplaceBlock());
  }
  SmallVector<NamedAttribute, 6> callAttrs{
      b.getNamedAttr("arity", b.getI64IntegerAttr(fn.getNumArguments())),
      b.getNamedAttr("cyclic", b.getBoolAttr(useCyclic)),
      b.getNamedAttr("count", b.getI64IntegerAttr(owners)),
      b.getNamedAttr("grain", b.getI64IntegerAttr(grain))};
  if (privateColumns)
    callAttrs.push_back(
        b.getNamedAttr("private_slot", b.getI64IntegerAttr(privateColumns[0])));
  auto *invoke = makeOp(b, loc, "c_owner_call", {}, {}, callAttrs);
  if (direct)
    invoke->setAttr("direct", b.getUnitAttr());
  if (brg)
    invoke->setAttr("brgemm", b.getUnitAttr());
  if (packedPV || checkFinite)
    invoke->setAttr("packed_values", b.getUnitAttr());
  if (checkFinite)
    invoke->setAttr("check_finite", b.getUnitAttr());
  if (pv && space.hasAttr("cpu.worker_output_ftz"))
    invoke->setAttr("flush_output_denormals", b.getUnitAttr());
  makeOp(b, loc, "end");

  bindNaturalExp(*prog, b, profile.features.count("guarded-bf16-round"));
  return success();
}

namespace {
struct RealizeOwnerTask : RewritePattern {
  RealizeOwnerTask(MLIRContext *ctx, const TargetProfile &profile)
      : RewritePattern("cpu.owner_task", 1, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *facts = profile.services.get<intentdsl::CallFacts>();
    auto *machine = profile.services.get<intentdsl::cpu::RowMachine>();
    if (!facts || !machine)
      return rw.notifyMatchFailure(op, "missing Mojo call facts or CPU machine");
    if (failed(memberAccesses(op->getParentOfType<func::FuncOp>(), true)) ||
        failed(lowerMojoOrdered(*op, rw, profile)))
      return failure();
    rw.setInsertionPoint(op);
    auto done = rw.create<arith::ConstantIndexOp>(op->getLoc(), 0);
    done->setAttr("cpu.synchronous_completion", rw.getUnitAttr());
    rw.replaceOp(op, done.getResult());
    return success();
  }

  const TargetProfile &profile;
};
} // namespace

void registerOwnerTaskPatterns(Pipeline &unit, DialectGate &gate) {
  gate.illegalOps.insert("cpu.owner_task");
  gate.illegalOps.insert("cpu.join");
  registerOwnerMemberPatterns(unit, gate);
  intentdsl::compiler::PatternContribution ownerTaskPattern;
  ownerTaskPattern.name = "owner-task";
  ownerTaskPattern.at = "mojo@realized";
  ownerTaskPattern.kind = PatternKind::Rewrite;
  ownerTaskPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
        patterns.add<RealizeOwnerTask>(patterns.getContext(), profile);
        patterns.add<intentdsl::cpu::JoinSynchronousTask>(patterns.getContext());
      };
  ownerTaskPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<intentdsl::rowmojo::RowMojoDialect, arith::ArithDialect,
                 math::MathDialect, scf::SCFDialect>();
      };
  unit.patterns.push_back(std::move(ownerTaskPattern));
}
} // namespace intentdsl::mojo_pipeline
