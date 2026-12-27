#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/OwnerChoice.h"
#include "../decisions/OwnerPlanning.h"
#include "../transforms/GroupReads.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "intentdsl/Compiler/OptimizationOverrides.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/SharedReads.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using intentdsl::iblock::OwnerChoiceAttr;
using intentdsl::iblock::OwnerMode;

namespace intentdsl::block_pipeline {
using namespace intentdsl::compiler;

// Reuse placement on a private copy of the candidate. A shifted but
// complete interval may retain its scores even if the parent view is far
// larger. Only remove the first pass from traffic when all its member
// reads have the same addresses in the second pass.
static bool retainedInterval(mlir::Operation *op, OwnerChoiceAttr choice,
                             CostContext &ctx, int64_t &length) {
  using namespace mlir;
  auto *options = ctx.target.services.get<OptimizationOverrides>();
  if (options &&
      (options->disabled.count("levels/execution/block::online-reduction") ||
       options->disabled.count("levels/execution/block::place-value-bounds")))
    return false;
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!fn || &fn.front().front() != op)
    return false;
  OwningOpRef<func::FuncOp> copy(fn.clone());
  auto &space = copy->front().front();
  IRRewriter rewriter(fn.getContext());
  if (auto err = applyOwnerTile(&space, choice, ctx.target, rewriter)) {
    llvm::consumeError(std::move(err));
    return false;
  }
  if (failed(markOnlineReduction(*copy, ctx.target)) ||
      failed(placeValueBounds(*copy, ctx.target)) ||
      !space.hasAttr("block.retain_dense_scores"))
    return false;
  if (auto *machine = ctx.target.services.get<block::OwnerMachine>())
    if (auto count = block::repeatedPanelLength(space, *machine)) {
      length = *count;
      return true;
    }
  auto loops = llvm::to_vector(space.getRegion(0).front().getOps<scf::ForOp>());
  if (loops.size() != 2 || loops[0].getLowerBound() != loops[1].getLowerBound())
    return false;
  auto n = block::fullFoldLength(loops[0]);
  if (!n || n != block::fullFoldLength(loops[1]))
    return false;
  length = *n;
  bool reused = false;
  for (auto &inst : loops[0].getBody()->without_terminator()) {
    if (isa<memref::LoadOp>(inst))
      return false;
    auto read = dyn_cast<kir::OwnerSlice>(inst);
    if (!read || read.getStoredMember())
      continue;
    if (llvm::all_of(read.getOwnerIndices(), [&](Value v) {
          return loops[0].isDefinedOutsideOfLoop(v);
        }))
      continue;
    if (!block::rectangularTokenLoad(read, loops[0]))
      return false;
    if (!llvm::any_of(loops[1].getBody()->without_terminator(), [&](Operation &other) {
          return OperationEquivalence::isEquivalentTo(
              &inst, &other, [&](Value a, Value b) {
                return success(a == b || (a == loops[0].getInductionVar() &&
                                           b == loops[1].getInductionVar()));
              }, nullptr, OperationEquivalence::IgnoreLocations);
        }))
      return false;
    reused = true;
  }
  return reused;
}

// Score the transfers that survive placement. A literal, retained score
// panel has neither a guard launch nor a pair of conditional load loops.
// In particular, the rectangular target can issue asynchronous transfers
// here even when conditional TMA is unavailable. Reuse the real placement
// proofs on a private copy. Never annotate the input to another candidate.
static bool estimatePlacedPanels(mlir::Operation *op, OwnerChoiceAttr choice,
                                   CostContext &ctx, CostEstimate &cost) {
  using namespace mlir;
  auto *machine = ctx.target.services.get<block::OwnerMachine>();
  auto *matrix = ctx.target.services.get<block::MatrixTarget>();
  auto *facts = ctx.target.services.get<CallFacts>();
  auto *options = ctx.target.services.get<OptimizationOverrides>();
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!machine || !machine->operandGroupRows || !matrix || !facts ||
      !matrix->allowTensorMemory || matrix->smMmaOpsPerNs <= 0 ||
      (!matrix->panelTransfer &&
       matrix->globalTransfer != block::MatrixTarget::GlobalTransfer::Rectangular) ||
      !fn || &fn.front().front() != op || fn->hasAttr("kir.iteration") ||
      !fn->hasAttrOfType<StringAttr>("kir.normalization") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") != "online-eligible" ||
      (options && (options->disabled.count("levels/execution/block::online-reduction") ||
                   options->disabled.count("levels/execution/block::place-value-bounds"))))
    return false;
  const int64_t rows = choice.getWidth().getInt(), span = choice.getSpan().getInt();
  bool descriptors = matrix->panelTransfer != nullptr;
  if (rows < machine->operandGroupRows || rows % machine->operandGroupRows || span <= 0)
    return false;
  int64_t members = 0;
  bool bounded = false;
  for (auto loop : op->getRegion(0).front().getOps<scf::ForOp>()) {
    auto end = getConstantIntValue(loop.getUpperBound());
    if (!end || *end <= 0 || *end > INT32_MAX ||
        (!descriptors && (*end > machine->contributionLimit / rows ||
                          *end / span > machine->fullUnrollTrips)) ||
        *end % span ||
        (members && members != *end))
      return false;
    members = *end;
    if (loop->hasAttr("kir.reassociate")) {
      auto range = block::guardedOwnerRange(loop);
      bounded |= bool(range.upper.value) || bool(range.lower.value);
    }
  }
  if (!members || !bounded)
    return false;
  OwningOpRef<func::FuncOp> copy(fn.clone());
  auto &space = copy->front().front();
  IRRewriter rewriter(fn.getContext());
  if (auto err = applyOwnerTile(&space, choice, ctx.target, rewriter)) {
    llvm::consumeError(std::move(err));
    return false;
  }
  if (failed(markOnlineReduction(*copy, ctx.target)) ||
      failed(placeValueBounds(*copy, ctx.target)))
    return false;
  if (descriptors) {
    auto placement = space.getAttrOfType<StringAttr>("block.value_bounds_placement");
    // The causal cap already limits the traversal. Splitting away the
    // comparison for complete tiles does not change these transfers.
    if (!placement || placement.getValue() != "shared" || members % rows ||
        !llvm::isPowerOf2_64(rows) || !llvm::isPowerOf2_64(span))
      return false;
  } else if (!space.hasAttr("block.retain_dense_scores"))
    return false;
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  if (owners <= 0 || owners % rows)
    return false;
  double jobs = owners / rows;
  double reads = 0., writes = 0.;
  int64_t depth = 0;
  unsigned updates = 0, scoreDots = 0;
  double unique = 0., requests = 0.;
  // For the inclusive upper triangle boundary, the last query of
  // each row tile determines the number of whole key tiles loaded.
  // Summing ceil((i+1)*rows/span) over a complete owner domain gives
  // this exact mean for mutually divisible panel dimensions.
  double visited = (members + std::max(rows, span)) / 2.;
  unsigned reductions = 0;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (descriptors) {
      auto guard = block::guardedOwnerRange(loop);
      auto row = dyn_cast_if_present<BlockArgument>(guard.upper.value);
      auto axis = space.getAttrOfType<IntegerAttr>("block.pair_axis");
      if (!row || row.getOwner() != loop->getBlock() || !axis ||
          !guard.upper.inclusive || guard.lower.value ||
          row.getArgNumber() != axis.getInt() || !loop->hasAttr("block.online_normalization") ||
          !loop->hasAttr("block.full_panels") || getConstantIntValue(loop.getLowerBound()) != 0 ||
          getConstantIntValue(loop.getStep()) != 1)
        return false;
      ++reductions;
    }
    unsigned products = 0;
    for (auto &inst : *loop.getBody())
      products += inst.hasAttr("block.pair_dot");
    scoreDots = std::max(scoreDots, products);
  }
  SmallVector<kir::OwnerSlice> panels;
  auto walk = space.walk([&](Operation *inst) {
    if (inst->hasAttr("block.masked_dot_update"))
      ++updates;
    auto slice = dyn_cast<kir::OwnerSlice>(inst);
    if (!slice)
      return WalkResult::advance();
    auto view = dyn_cast<BlockArgument>(slice.getOwnerView());
    if (!view || view.getOwner() != &copy->front())
      return WalkResult::interrupt();
    auto shape = (*copy).getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.shape");
    auto strides = (*copy).getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.strides");
    auto elem = cast<MemRefType>(view.getType()).getElementType();
    if (!shape || !strides || shape.empty() || shape.size() != strides.size() ||
        slice.getMemberAxis() != shape.size() - 1 || strides.asArrayRef().back() != 1 ||
        !(elem.isBF16() || elem.isF16()) || kir::requiresSourceDot(inst, elem) ||
        llvm::any_of(strides.asArrayRef().drop_back(), [](int64_t v) { return v <= 0 || v % 8; }))
      return WalkResult::interrupt();
    int64_t width = shape.asArrayRef().back();
    if (width <= 0 || (depth && depth != width))
      return WalkResult::interrupt();
    depth = width;
    if (inst->hasAttr("block.owner_rectangle")) {
      if (descriptors && (shape.size() < 2 || shape[shape.size() - 2] != members))
        return WalkResult::interrupt();
      (slice.getStoredMember() ? writes : reads) += double(owners) * width * 2.;
      return WalkResult::advance();
    }
    auto loop = dyn_cast<scf::ForOp>(inst->getParentOp());
    auto indices = slice.getOwnerIndices();
    if (!loop || !inst->hasAttr("block.rectangular_tokens") || slice.getStoredMember() ||
        indices.empty() || indices.back() != loop.getInductionVar())
      return WalkResult::interrupt();
    if (descriptors && !matrix->panelTransfer(inst, *copy, matrix->allowTensorMemory))
      return WalkResult::interrupt();
    // Retention reuses a score across its two reductions. Deduplicate
    // only identical views and outer coordinates with the same member axis.
    if (!llvm::any_of(panels, [&](kir::OwnerSlice prev) {
          return prev.getOwnerView() == view &&
                 llvm::equal(prev.getOwnerIndices().drop_back(), indices.drop_back());
        })) {
      panels.push_back(slice);
      if (descriptors) {
        double size = 2.;
        for (int64_t dim : shape.asArrayRef()) {
          if (dim <= 0)
            return WalkResult::interrupt();
          size *= dim;
        }
        unique += size;
        requests += jobs * visited * width * 2.;
      } else {
        reads += jobs * members * width * 2.;
      }
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted() || !scoreDots || !updates || !writes || panels.empty())
    return false;
  auto startup = quantity(ctx, "launch", "ns");
  auto read = quantity(ctx, "read_1", "B/ns"), write = quantity(ctx, "write_1", "B/ns");
  if (!startup || !read || !write || *read <= 0 || *write <= 0)
    return false;
  double sms = std::max<int64_t>(1, facts->participants);
  double occupancy = std::min(1., jobs / sms);
  if (descriptors) {
    if (reductions != 2 || scoreDots != 1 || updates != 1 || panels.size() != 2 ||
        owners % members || unique <= 0 || requests < unique ||
        matrix->l2CacheBytes <= 0 || unique + reads + writes > matrix->l2CacheBytes)
      return false;
    cost.terms["prefix_panel_members"] = {visited, "count"};
    cost.terms["prefix_requested_bytes"] = {requests, "B"};
    cost.terms["prefix_input_footprint"] = {unique, "B"};
    cost.terms["prefix_owner_bytes"] = {reads + writes, "B"};
    double ops = 4. * owners * depth * visited;
    cost.terms["prefix_product_ops"] = {ops, "count"};
    // A single, short cache-sized read includes the launch itself and
    // cannot price sustained requests to an already visited panel.
    if (!ctx.target.services.facts.find("read_1_reused_bw") ||
        machine->residentRegisters <= 0 || machine->panelBytes <= 0)
      return false;
    auto reuse = quantity(ctx, "read_1_reused_bw", "B/ns");
    auto policy = space.getAttrOfType<DictionaryAttr>("block.value_bounds_cost");
    auto summary = policy ? policy.getAs<DictionaryAttr>("shared") : DictionaryAttr();
    auto check = summary ? summary.getAs<FloatAttr>("ns") : FloatAttr();
    if (!reuse || *reuse <= 0 || !check || !std::isfinite(check.getValueAsDouble()))
      return false;
    // Count each distinct panel once on the cold path. Subsequent CTAs
    // consume the same read-only footprint at the measured reuse rate.
    double cold = ((reads + unique) / *read + writes / *write) / occupancy;
    double repeated = (requests - unique) / (*reuse * occupancy);
    double issue = std::ceil(jobs / sms) * ops / (jobs * matrix->smMmaOpsPerNs);
    // Use the single-update live fragment budget from the matrix fold:
    // packed operands, score and weight planes, and the FP32 carry. The
    // target publishes a per-resident-CTA allowance. Do not credit a
    // second independent CTA just because its shared storage would fit.
    double live = (rows + span) * double(depth) / 2. + 2. * rows * span + double(rows) * depth;
    double stage = 2. * (rows + 2. * span) * depth + 8. * rows * span;
    if (live > 2. * machine->residentRegisters || stage > machine->panelBytes)
      return false;
    double slots = std::min({2., std::floor(2. * machine->residentRegisters / live),
                             std::floor(machine->panelBytes / stage), jobs / sms});
    // The overlapping estimate is the larger service time. For a lone
    // CTA, charge the serial upper estimate. Fractional coverage uses
    // the fraction of SMs with a second independent owner available.
    double overlap = std::clamp(slots - 1., 0., 1.);
    double serial = repeated + issue;
    double parallel = std::max(repeated, issue);
    double work = serial - overlap * (serial - parallel);
    cost.terms["prefix_cold_ns"] = {cold, "ns"};
    cost.terms["prefix_repeated_ns"] = {repeated, "ns"};
    cost.terms["prefix_mma_ns"] = {issue, "ns"};
    cost.terms["prefix_check_ns"] = {check.getValueAsDouble(), "ns"};
    cost.terms["live_fragment_words"] = {live, "reg32"};
    cost.terms["prefix_stage_bytes"] = {stage, "B"};
    cost.terms["prefix_resident_ctas"] = {slots, "count"};
    cost.terms["prefix_serial_ns"] = {serial, "ns"};
    cost.terms["prefix_overlap_ns"] = {parallel, "ns"};
    cost.bottleneck = "checked panel issue and repeated reads";
    cost.timeNs = *startup + check.getValueAsDouble() + cold + work;
    return true;
  }
  double flops = 2. * (scoreDots + updates) * rows * members * depth;
  double issue = std::ceil(jobs / sms) * flops / matrix->smMmaOpsPerNs;
  double traffic = (reads / *read + writes / *write) / occupancy;
  cost.bottleneck = "retained rectangular scores";
  cost.terms["retained_score_words"] = {double(rows) * members, "reg32"};
  cost.terms["retained_read_bytes"] = {reads, "B"};
  cost.terms["retained_write_bytes"] = {writes, "B"};
  cost.terms["retained_product_ops"] = {jobs * flops, "count"};
  cost.terms["retained_panel_ns"] = {traffic, "ns"};
  cost.terms["retained_mma_ns"] = {issue, "ns"};
  cost.timeNs = *startup + std::max(issue, traffic);
  return true;
}

// A streamed recurrence has no synchronization with the host between
// groups. Count a broadcast operand per CTA and the remaining traffic per
// independent lane. Use one uncovered issue of the first operand per
// serial group as a ranking estimate, not a measurement of device latency.
static bool estimateStream(mlir::Operation *op, OwnerChoiceAttr choice,
                           CostContext &ctx, CostEstimate &cost, double launch,
                           int64_t owners, int64_t participants) {
  if (owners <= 0 || participants <= 0 ||
      (choice.getMode() != OwnerMode::Prefetch && choice.getMode() != OwnerMode::Direct))
    return false;
  auto stream = block::orderedStream(op, ctx.target);
  if (!stream)
    return false;
  auto width = choice.getWidth().getInt();
  auto group = choice.getPrefetch() ? choice.getPrefetch().getInt() : 1;
  if (width <= 0 || width > stream->maxWidth(group))
    return false;
  auto read = quantity(ctx, "read_1", "B/ns");
  auto write = quantity(ctx, "write_1", "B/ns");
  if (!read || !write || *read <= 0 || *write <= 0)
    return false;
  auto machine = ctx.target.services.get<block::OwnerMachine>();
  double blocks = llvm::divideCeil(owners, width);
  double active = std::min<double>(blocks, participants);
  double waves = std::ceil(blocks / participants);
  double steps = stream->steps / group;
  double shared = blocks * stream->uniformBytes;
  double supply = (owners * double(stream->readBytes) + shared) / *read;
  double output = owners * double(stream->writeBytes) / *write;
  double payload = std::min<int64_t>(width, machine->parallelMembers) * stream->laneBytes;
  double first = waves * steps * participants * payload / *read;
  double words = stream->liveWords(width, group);
  cost.bottleneck = "ordered stream transfers";
  cost.terms["stream_input_bytes"] = {owners * double(stream->readBytes), "B"};
  cost.terms["stream_output_bytes"] = {owners * double(stream->writeBytes), "B"};
  cost.terms["stream_uniform_bytes"] = {shared, "B"};
  cost.terms["stream_live_words"] = {words, "reg32"};
  cost.terms["stream_read_groups"] = {steps, "count"};
  cost.terms["stream_first_issue_ns"] = {first, "ns"};
  cost.timeNs = launch + (supply + output) * participants / active + first;
  return true;
}

// A scalar map over an entire dense view issues one CTA grid. There is
// no dependent loop or host rendezvous between adjacent groups of lanes.
// Require the actual indices, shape and pitch for *each* access. A view
// with a displacement, a permutation or an indexed row has different traffic.
static bool priceDenseMap(mlir::Operation *op, const CallFacts &facts,
                          const block::OwnerMachine &machine, int64_t owners,
                          int64_t width, double launch, CostContext &ctx,
                          CostEstimate &cost) {
  using namespace mlir;
  auto fn = op->getParentOfType<func::FuncOp>();
  auto &body = op->getRegion(0).front();
  if (owners <= 0 || facts.participants < 1 || machine.parallelMembers <= 0 ||
      machine.warpSize <= 0 || !body.getNumArguments() || fn->hasAttr("kir.iteration"))
    return false;
  double reads = 0, writes = 0;
  unsigned accesses = 0;
  auto visit = [&](Value ref, ValueRange indices, double &bytes) {
    auto arg = dyn_cast<BlockArgument>(ref);
    auto shape = facts.shapeOf(ref);
    if (!arg || arg.getOwner() != &fn.front() || !shape ||
        fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
        fn.getArgAttr(arg.getArgNumber(), "kir.source") ||
        shape->size() != indices.size() || !llvm::equal(indices, body.getArguments()))
      return false;
    auto *strides = facts.arguments[arg.getArgNumber()].getAsObject()->getArray("strides");
    if (!strides || strides->size() != shape->size())
      return false;
    int64_t pitch = 1;
    for (int i = int(shape->size()) - 1; i >= 0; --i) {
      auto n = (*shape)[i].getAsInteger().value_or(0);
      if (n <= 0 || (*strides)[i].getAsInteger() != pitch || llvm::MulOverflow(pitch, n, pitch))
        return false;
    }
    if (pitch != owners)
      return false;
    bytes += llvm::divideCeil(cast<MemRefType>(ref.getType()).getElementTypeBitWidth(), 8u);
    ++accesses;
    return true;
  };
  for (auto &inst : body.without_terminator()) {
    if (auto load = dyn_cast<memref::LoadOp>(inst)) {
      if (!visit(load.getMemref(), load.getIndices(), reads))
        return false;
    } else if (auto store = dyn_cast<memref::StoreOp>(inst)) {
      if (!visit(store.getMemref(), store.getIndices(), writes))
        return false;
    } else if (inst.getName().getDialectNamespace() != "arith" || inst.getNumRegions()) {
      return false;
    }
  }
  if (!writes || !reads)
    return false;
  auto read = quantity(ctx, "read_1", "B/ns");
  auto write = quantity(ctx, "write_1", "B/ns");
  auto local = quantity(ctx, "read_1_private_bw", "B/ns");
  if (!read || !write || !local || *read <= 0 || *write <= 0 || *local <= 0)
    return false;
  double waves = std::ceil(double(llvm::divideCeil(owners, width)) / facts.participants);
  double fill = double(owners) / (waves * facts.participants * width);
  double lanes = std::min<int64_t>(width, machine.parallelMembers);
  double warps = std::ceil(lanes / machine.warpSize);
  double address = waves * warps * accesses * sizeof(int64_t);
  double traffic = owners * (reads / *read + writes / *write);
  cost.bottleneck = "direct dense map";
  cost.terms["map_read_bytes"] = {owners * reads, "B"};
  cost.terms["map_write_bytes"] = {owners * writes, "B"};
  cost.terms["map_grid_fill"] = {fill, "ratio"};
  cost.terms["map_issuing_warps"] = {warps, "count"};
  cost.terms["map_address_bytes_per_sm"] = {address, "B"};
  cost.terms["member_issue_groups"] = {std::ceil(width / lanes), "count"};
  cost.timeNs = launch + traffic / fill + address / *local;
  return true;
}

// Loop results can carry product types until the target flattens the state.
// An index in such state is a logical position, not a narrowed byte offset.
static double stateBits(mlir::Type t, int64_t lanes = 1) {
  if (auto shape = mlir::dyn_cast<mlir::ShapedType>(t))
    return lanes * stateBits(shape.getElementType());
  if (auto tuple = mlir::dyn_cast<mlir::TupleType>(t)) {
    double bits = 0;
    for (auto field : tuple.getTypes())
      bits += stateBits(field, lanes);
    return bits;
  }
  if (auto record = mlir::dyn_cast<intentdsl::kir::RecordType>(t)) {
    double bits = 0;
    for (auto field : record.getFields())
      bits += stateBits(mlir::cast<mlir::TypeAttr>(field.getValue()).getValue(),
                        lanes);
    return bits;
  }
  if (t.isIndex())
    return mlir::IndexType::kInternalStorageBitWidth;
  if (mlir::isa<mlir::IntegerType, mlir::FloatType>(t))
    return t.getIntOrFloatBitWidth();
  return 0; // Non-data state, e.g. a sequencing token.
}

void orderedCost(Pipeline &u) {
  u.costModels.push_back(
      {"owner-issue", u.qualify("ordered-owners"), "27",
        [](mlir::Operation *op, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto f = ctx.target.services.get<intentdsl::CallFacts>();
          auto n = intentdsl::block::ownerCount(op, *f);
          auto choice = mlir::cast<OwnerChoiceAttr>(c.value);
          auto w = choice.getWidth().getInt();
          auto caps = ctx.target.services.get<intentdsl::block::OwnerMachine>();
          int64_t lanes = 1;
          op->walk([&](mlir::Operation *inst) {
            for (auto v : inst->getResults())
              if (auto axis = intentdsl::kir::memberAxis(v)) {
                if (auto *sh = f->shapeOf(axis->first))
                  lanes = std::max(
                      lanes, (*sh)[axis->second].getAsInteger().value_or(1));
              }
          });
          int64_t carryLanes = 1;
          for (auto loop : op->getRegion(0).front().getOps<mlir::scf::ForOp>())
            if (auto extent =
                    loop->getAttrOfType<mlir::IntegerAttr>("block.expanded_carry"))
              carryLanes = std::max<int64_t>(
                  carryLanes, llvm::PowerOf2Ceil(extent.getInt()));
          int64_t foldLanes = intentdsl::block::foldGeometry(*op, *f).lanes;
          auto issue = caps ? caps->parallelMembers : 1;
          double blocks = llvm::divideCeil(n, w),
                 waves =
                     std::ceil(blocks / std::max<int64_t>(1, f->participants));
          CostEstimate e;
          e.scope = "full_call";
          e.bottleneck = "sequential work per owner";
          e.terms["independent_blocks"] = {blocks, "count"};
          e.terms["issue_waves"] = {waves, "count"};
          if (auto panel = op->getAttrOfType<mlir::DenseI64ArrayAttr>("block.window_shape");
              panel && choice.getMode() == OwnerMode::Direct && w == panel[0]) {
            auto taps = op->getAttrOfType<mlir::IntegerAttr>("block.window_taps").getInt();
            e.terms["time_groups"] = {double(panel[1]), "count"};
            e.terms["serial_updates"] = {double(panel[2]), "count"};
            e.terms["window_reads_per_block"] = {
                double(w * panel[1] * (panel[2] + taps - 1)), "count"};
          }
          if (choice.getMode() == OwnerMode::MatrixFold && choice.getSpan() &&
              estimatePlacedPanels(op, choice, ctx, e))
            return e;
          auto launch = intentdsl::quantity(ctx, "launch", "ns");
          if (launch && op->hasAttr("block.projected_product")) {
            auto shape = block::mappedProductShape(*op, f);
            auto read = quantity(ctx, "read_1", "B/ns");
            auto write = quantity(ctx, "write_1", "B/ns");
            auto shared = quantity(ctx, "read_1_shared_bw", "B/ns");
            if (shape && read && *read > 0 && write && *write > 0) {
              // A register panel never pays a host fence per depth step.
              // Count operand transfers per CTA. A scalar strip can share
              // one input among its columns; only a matrix panel can also
              // share the other across rows. Charge idle SMs on short grids.
              auto [m, ncols] = shape->tile(w, caps);
              bool tiled = choice.getMode() == OwnerMode::Direct && m;
              if (tiled) {
                blocks = shape->blocks(m, ncols);
                e.terms["independent_blocks"] = {blocks, "count"};
                e.terms["padded_output_lanes"] = {blocks * w - n, "count"};
              }
              auto depth = tiled ? shape->depth(m, ncols, caps) : 1;
              double passes = llvm::divideCeil(shape->k, depth);
              double sm = std::max<int64_t>(1, f->participants);
              auto parts = tiled ? shape->depthParts(m, ncols, caps, f->participants) : 1;
              double active = std::max(1., std::min(blocks * parts, sm));
              double bytes = shape->projectedF32 ? 4. : 2.;
              double perStep = tiled ? m + ncols : w + 1;
              double traffic = blocks * passes * depth * perStep * bytes;
              double supply = traffic / std::max(*read, shared.value_or(*read)) * sm / active;
              auto *target = ctx.target.services.get<block::MatrixTarget>();
              double compute = 0.;
              if (tiled && !shape->projectedF32 && target && target->smMmaOpsPerNs > 0)
                compute = 2. * blocks * w * passes * depth / (active * target->smMmaOpsPerNs);
              double outBytes = getElementTypeOrSelf(op->getOperand(0))
                                    .getIntOrFloatBitWidth() / 8.;
              e.bottleneck = compute > supply ? "projected matrix issue" : "projected operand traffic";
              e.terms["operand_bytes"] = {traffic, "B"};
              e.terms["contraction_steps"] = {passes, "count"};
              e.terms["active_sms"] = {active, "count"};
              e.timeNs = *launch + std::max(compute, supply) + n * outBytes / *write;
              if (parts > 1) {
                double partialBytes = double(n) * parts * 4;
                e.terms["partial_bytes"] = {partialBytes, "B"};
                e.terms["depth_parts"] = {double(parts), "count"};
                e.timeNs = *e.timeNs + *launch + partialBytes / *read + partialBytes / *write;
              }
              return e;
            }
          }
          if (launch && estimateStream(op, choice, ctx, e, *launch, n, f->participants))
            return e;
          if (auto strips = op->getAttrOfType<mlir::DenseI64ArrayAttr>("block.strip_products");
              strips && strips.size() == 4 && choice.getMode() == OwnerMode::Direct &&
              w >= 16 && w <= strips[3] && launch) {
            // All products execute in the same CTA. The calibrated host
            // stream synchronization is never a cost per inner K iteration.
            auto *target = ctx.target.services.get<block::MatrixTarget>();
            auto read = quantity(ctx, "read_1", "B/ns");
            auto write = quantity(ctx, "write_1", "B/ns");
            auto traffic = block::stripTraffic(*op, *f, strips[0], w, ctx.target);
            if (target && target->smMmaOpsPerNs > 0 && read && write && traffic) {
              double sms = std::max<int64_t>(1, f->participants);
              double issued = waves * sms;
              double product = waves * 2. * w * strips[1] * strips[2] / target->smMmaOpsPerNs;
              double supply = issued * traffic->sourceBytes / *read;
              double store = issued * traffic->resultBytes / *write;
              if (traffic->independentLiveWords && caps && caps->residentRegisters > 0 &&
                  caps->operandGroupRows > 0 && caps->maxWarpgroups > 1) {
                // Compare one independently scheduled native row group
                // against a CTA that binds several groups to one K loop.
                // Scale the exposed service only on a full grid. This is
                // a concurrency estimate, not a predicted spill count.
                double budget = double(caps->residentRegisters) / caps->maxWarpgroups;
                double groups = std::ceil(double(w) / caps->operandGroupRows);
                double pressure = std::clamp(traffic->independentLiveWords / budget,
                                             1., groups);
                if (blocks < sms)
                  pressure = 1.;
                e.terms["strip_live_words"] = {double(traffic->independentLiveWords), "reg32"};
                e.terms["strip_group_budget"] = {budget, "reg32"};
                e.terms["strip_group_pressure"] = {pressure, "ratio"};
                supply *= pressure;
              }
              if (traffic->independentLiveWords && caps && caps->residentRegisters > 0 &&
                  target->fragments.warps) {
                int64_t extra = traffic->duplicateWords;
                if (extra) {
                  // The per-CTA allocation budget already reserves space
                  // for indices and epilogues at two resident CTAs. Losing
                  // the second CTA exposes reads only on a multi-wave grid.
                  double demand = traffic->residentWords;
                  double seats = std::clamp(std::floor(2. * caps->residentRegisters / demand),
                                            1., 2.);
                  double pressure = std::clamp(blocks / sms, 1., 2.) / seats;
                  e.terms["strip_live_words"] = {double(traffic->independentLiveWords), "reg32"};
                  e.terms["strip_duplicate_words"] = {double(extra), "reg32"};
                  e.terms["strip_resident_ctas"] = {seats, "count"};
                  e.terms["strip_fragment_pressure"] = {std::max(1., pressure), "ratio"};
                  supply *= std::max(1., pressure);
                }
              }
              e.bottleneck = "projected matrix streams";
              e.terms["panel_bytes"] = {blocks * traffic->sourceBytes, "B"};
              e.terms["strip_output_bytes"] = {blocks * traffic->resultBytes, "B"};
              e.terms["contraction_steps"] = {double(traffic->steps), "count"};
              e.terms["strip_issue_ns"] = {product, "ns"};
              e.terms["strip_read_ns"] = {supply, "ns"};
              e.terms["strip_write_ns"] = {store, "ns"};
              e.timeNs = *launch + std::max(product, supply) + store;
              return e;
            }
          }
          if (launch && caps && choice.getMode() == OwnerMode::Direct &&
              priceDenseMap(op, *f, *caps, n, w, *launch, ctx, e))
            return e;
          auto sync = intentdsl::quantity(ctx, "sync", "ns");
          auto span = choice.getSpan();
          if (auto fold = intentdsl::block::ownerColumnFold(*op, *f);
              fold && launch && (!fold->flat || choice.getMode() == OwnerMode::SplitColumn)) {
            auto bw = intentdsl::quantity(ctx, "read_1", "B/ns");
            if (bw) {
              auto h = choice.getHeight();
              int64_t parts = h ? fold->rows / h.getInt() : 1;
              double groups = blocks * parts;
              double sm = std::max<int64_t>(1, f->participants);
              auto utilization = [&](double grid) {
                return std::min(1., grid / (4 * sm));
              };
              double bytes = fold->readBytes(parts, llvm::divideCeil(n, w));
              // A single resident panel has no partial workspace or second
              // launch. Price its actual sectors and the reduction tree in
              // each CTA. The ordinary gather may require several strips.
              if (parts == 1 && caps && (h || fold->modular)) {
                auto *rows = ctx.target.services.get<intentdsl::RowCapacity>();
                auto local = quantity(ctx, "read_1_private_bw", "B/ns");
                if (rows && rows->storeSectorBytes && local && *local > 0 &&
                    caps->warpSize > 0 && *bw > 0.) {
                  auto loop = *op->getRegion(0).front().getOps<mlir::scf::ForOp>().begin();
                  auto strip = h ? h.getInt() : std::max<int64_t>(1,
                      block::memberStripWidth(loop, *op, fold->rows, w, ctx.target));
                  double steps = std::ceil(double(fold->rows) / strip);
                  double payload = w * fold->narrowestMatrixElement;
                  double sectorBytes = rows->storeSectorBytes;
                  double expansion = std::ceil(payload / sectorBytes) * sectorBytes / payload;
                  double transferred = bytes * expansion;
                  double privateBytes = double(strip) * w * fold->matrixBytes;
                  double levels = std::log2(double(strip));
                  double shuffleBytes = levels * caps->warpSize * sizeof(float);
                  // A gather materializes an index for each member. Direct
                  // rectangular reads use the two scalar tile coordinates.
                  double indices = h ? 0. : double(strip) * w * sizeof(int32_t);
                  double issueTime = waves * steps *
                      (privateBytes * expansion + shuffleBytes + indices) / *local;
                  e.timeNs = *launch + std::max(transferred / *bw, issueTime);
                  e.bottleneck = "column panel transfer and reduction";
                  e.terms["column_sector_bytes"] = {transferred, "B"};
                  e.terms["column_fragment_bytes"] = {privateBytes, "B"};
                  e.terms["column_index_bytes"] = {indices, "B"};
                  e.terms["column_reduction_steps"] = {steps, "count"};
                  fold->record(e, parts);
                  return e;
                }
              }
              // Count contiguous 32-bit load words covered by a warp for
              // each matrix, before converting the narrow elements to FP32.
              double sector = fold->flat ? 1. :
                  std::min(1., double(w * fold->narrowestMatrixElement) /
                                   (caps->warpSize * sizeof(float)));
              double partialBytes = fold->partialBytes(parts);
              double active = utilization(groups);
              if (h) {
                if (auto regs =
                        intentdsl::quantity(ctx, "register_file", "reg32")) {
                  // A resident tile holds its expanded inputs and partial sum.
                  double tileRegisters =
                      double(h.getInt()) * w * block::columnLiveWords(*fold);
                  active = std::min(
                      active,
                      std::clamp(std::floor(*regs / tileRegisters), 1., 4.) /
                          4.);
                }
              }
              e.timeNs =
                  *launch + (bytes / sector + partialBytes) / (*bw * active);
              if (h) {
                // Indexed folds reload one winning element per partial
                // from separate addresses. Charge an entire sector per read.
                double reload = 0.;
                if (fold->indexed) {
                  auto *rows = ctx.target.services.get<intentdsl::RowCapacity>();
                  reload = parts * (rows && rows->storeSectorBytes
                                        ? rows->storeSectorBytes
                                        : caps->warpSize * sizeof(float));
                  e.terms["selected_value_bytes"] = {reload, "B"};
                }
                *e.timeNs += *launch + (partialBytes + n * 4 + reload) /
                                           (*bw * utilization(blocks));
              } else if (!span)
                *e.timeNs += fold->rows * waves * sync.value_or(1.);
              fold->record(e, parts);
              return e;
            }
          }
          bool isMatrixFoldEarly =
              choice.getMode() == OwnerMode::MatrixFold;
          double issueGroups = std::ceil(
              double(w) *
              (span && !isMatrixFoldEarly ? foldLanes
                                          : std::max(lanes, carryLanes)) /
              issue);
          double dependency = 1;
          int64_t residentWidth = 0;
          // A slice indexed by the fold induction variable is loaded once per
          // visited token per tile of owners. Use its actual access dimension,
          // not the number of tokens in a single issue packet.
          double sweepBytesPerOwner = 0, maxTokenBytes = 0,
                 maxExpectedVisits = 0;
          bool anyPartitionedSegments = false;
          auto fnForSweeps = op->getParentOfType<mlir::func::FuncOp>();
          bool relaxedNormCost =
              intentdsl::block::hasReassociativeNormalization(*op);
          llvm::SmallVector<mlir::scf::ForOp, 4> reassociateLoops;
          for (auto loop :
               op->getRegion(0).front().getOps<mlir::scf::ForOp>())
            if (loop->hasAttr("kir.reassociate"))
              reassociateLoops.push_back(loop);
          bool fuseTwoPassNorm =
              bool(span) && relaxedNormCost && reassociateLoops.size() == 2 &&
              reassociateLoops[0].getNumResults() == 1 &&
              !mlir::isa<mlir::ShapedType>(
                  reassociateLoops[0].getResultTypes()[0]) &&
              llvm::any_of(reassociateLoops[1].getResultTypes(),
                           [](mlir::Type t) {
                             return mlir::isa<mlir::ShapedType>(t);
                           });
          int64_t retainedMembers = 0;
          bool keepsInterval =
              isMatrixFoldEarly && span && reassociateLoops.size() == 2 &&
              (!mlir::getConstantIntValue(reassociateLoops[0].getLowerBound()) ||
               mlir::getConstantIntValue(reassociateLoops[0].getUpperBound())) &&
              retainedInterval(op, choice, ctx, retainedMembers);
          if (keepsInterval) {
            fuseTwoPassNorm = true;
            e.terms["retained_score_words"] = {
                double(std::max<int64_t>(w, 16)) * retainedMembers, "reg32"};
          }
          for (auto [loopIdx, loop] : llvm::enumerate(reassociateLoops)) {
            if (fuseTwoPassNorm && loopIdx == 0)
              continue;
            double tokenBytes = 0;
            int64_t extent = 0;
            bool partitionedSegments = false;
            for (auto &inst : loop.getBody()->without_terminator()) {
              bool slice = inst.getName().stripDialect() == "slice_read";
              if (!slice && !mlir::isa<mlir::memref::LoadOp>(inst))
                continue;
              auto sh = f->shapeOf(inst.getOperand(0));
              if (!sh)
                continue;
              if (slice) {
                if (int64_t page =
                        intentdsl::block::pageStreamExtent(mlir::dyn_cast<intentdsl::kir::OwnerSlice>(&inst), loop, *f)) {
                  int64_t depth =
                      (*sh)[inst.getAttrOfType<mlir::IntegerAttr>("axis")
                                .getInt()]
                          .getAsInteger()
                          .value_or(1);
                  tokenBytes +=
                      depth *
                      mlir::cast<mlir::MemRefType>(inst.getOperand(0).getType())
                          .getElementTypeBitWidth() /
                      8.;
                  int64_t batches =
                      (*f->shapeOf(op->getOperand(0)))[0]
                          .getAsInteger()
                          .value_or(1);
                  extent = std::max(
                      extent,
                      std::max<int64_t>(
                          1, (*sh)[0].getAsInteger().value_or(0) * page /
                                 std::max<int64_t>(1, batches)));
                  continue;
                }
              }
              int64_t depth = 1;
              if (slice)
                depth = (*sh)[inst.getAttrOfType<mlir::IntegerAttr>("axis")
                                  .getInt()]
                            .getAsInteger()
                            .value_or(1);
              double accessBytes =
                  depth *
                  mlir::cast<mlir::MemRefType>(inst.getOperand(0).getType())
                      .getElementTypeBitWidth() /
                  8.;
              bool matchedStream = false;
              bool variesWithToken = false;
              unsigned at = 0;
              for (mlir::Value index : inst.getOperands().drop_front()) {
                if (slice &&
                    at == static_cast<unsigned>(
                              inst.getAttrOfType<mlir::IntegerAttr>("axis")
                                  .getInt()))
                  ++at;
                if (!loop.isDefinedOutsideOfLoop(index))
                  variesWithToken = true;
                bool isTranslatedIv = false;
                if (index != loop.getInductionVar()) {
                  if (auto add = index.getDefiningOp<mlir::arith::AddIOp>()) {
                    mlir::Value baseOffset;
                    if (add.getLhs() == loop.getInductionVar() &&
                        loop.isDefinedOutsideOfLoop(add.getRhs()))
                      baseOffset = add.getRhs();
                    else if (add.getRhs() == loop.getInductionVar() &&
                             loop.isDefinedOutsideOfLoop(add.getLhs()))
                      baseOffset = add.getLhs();
                    if (baseOffset && !mlir::getConstantIntValue(baseOffset))
                      isTranslatedIv = true;
                  }
                }
                if (index == loop.getInductionVar() || isTranslatedIv) {
                  matchedStream = true;
                  if (isTranslatedIv)
                    partitionedSegments = true;
                  tokenBytes += accessBytes;
                  extent =
                      std::max(extent, (*sh)[at].getAsInteger().value_or(0));
                }
                ++at;
              }
              if (!matchedStream && variesWithToken)
                tokenBytes += accessBytes;
            }
            if (!extent)
              continue;
            maxTokenBytes = std::max(maxTokenBytes, tokenBytes);
            // For a causal one-to-one owner axis the mean prefix or suffix
            // length is (L+1)/2. For dynamic per-owner segments partitioning
            // a flat buffer of extent Z across n owners, the mean segment
            // length is Z / n. Otherwise count the full sweep.
            double visits = extent;
            // An owner may span a fixed subinterval of a larger view.
            // Charge its actual K depth, independent of the number of
            // batches, query rows, and other owners sharing that interval.
            std::optional<int64_t> fixed;
            if (mlir::getConstantIntValue(loop.getStep()) == 1) {
              if (auto end = loop.getUpperBound().getDefiningOp<mlir::arith::AddIOp>()) {
                if (end.getLhs() == loop.getLowerBound())
                  fixed = mlir::getConstantIntValue(end.getRhs());
              } else if (partitionedSegments &&
                         mlir::getConstantIntValue(loop.getLowerBound()) == 0)
                fixed = mlir::getConstantIntValue(loop.getUpperBound());
            }
            auto iv = mlir::dyn_cast<mlir::BlockArgument>(loop.getLowerBound());
            if (!iv)
              iv = mlir::dyn_cast_if_present<mlir::BlockArgument>(
                  intentdsl::block::causalPrefixOwner(loop));
            if (!iv && relaxedNormCost)
              iv = mlir::dyn_cast_if_present<mlir::BlockArgument>(
                  intentdsl::block::causalMaskOwner(loop));
            if (!iv) {
              auto range = intentdsl::block::guardedOwnerRange(loop);
              iv = mlir::dyn_cast_if_present<mlir::BlockArgument>(
                  range.upper.value ? range.upper.value : range.lower.value);
            }
            if (fixed && *fixed > 0) {
              visits = *fixed;
              e.terms["partition_members"] = {visits, "count"};
            } else if (iv && iv.getOwner() == loop->getBlock()) {
              auto axes = op->getAttrOfType<mlir::DenseI64ArrayAttr>("axes");
              auto sh = f->shapeOf(op->getOperand(iv.getArgNumber()));
              if (axes && sh &&
                  (*sh)[axes[iv.getArgNumber()]].getAsInteger() == extent &&
                  (!span || span.getInt() < extent))
                visits = (extent + 1.) / 2;
            } else if (!intentdsl::block::orderedStaticLoopExtent(
                           loop, fnForSweeps, f) &&
                       (partitionedSegments ||
                        !mlir::matchPattern(loop.getLowerBound(),
                                            mlir::m_Zero())) &&
                       n > 1) {
              anyPartitionedSegments = true;
              visits = std::max(1.0, double(extent) / double(n));
            }
            maxExpectedVisits = std::max(maxExpectedVisits, visits);
            sweepBytesPerOwner += visits * tokenBytes;
          }
          if (auto resident = intentdsl::block::residentRow(*op, ctx.target);
              resident && (choice.getMode() == OwnerMode::Direct || choice.getMode() == OwnerMode::Token)) {
            bool complete = !span && w == 1;
            // An online pair streams its input once for the two statistics;
            // a nonresident publication must still load the row again.
            auto norm = fnForSweeps->getAttrOfType<mlir::StringAttr>("kir.normalization");
            auto *flags = ctx.target.services.get<OptimizationOverrides>();
            bool online = norm && norm.getValue() == "online-eligible" &&
                          !(flags && flags->disabled.count("levels/execution/block::online-reduction"));
            auto folds = online && resident->onlinePair && resident->folds == 2
                             ? 1 : resident->folds;
            double loads = complete ? 1. : double(folds + resident->publications);
            sweepBytesPerOwner = loads * resident->readBytes + resident->epilogueReadBytes +
                                 resident->writeBytes;
            e.terms["row_input_sweeps"] = {loads, "count"};
            e.terms["row_epilogue_read_bytes"] = {double(resident->epilogueReadBytes), "B"};
            if (complete)
              e.terms["row_panel_words"] = {double(resident->panelWords), "reg32"};
            e.terms["row_publication_bytes"] = {double(resident->writeBytes), "B"};
          }
          if (sweepBytesPerOwner)
            e.terms["sweep_bytes_per_owner"] = {sweepBytesPerOwner, "B"};
          bool isSharedMode = choice.getMode() == OwnerMode::Shared;
          bool isMatrixFold =
              choice.getMode() == OwnerMode::MatrixFold;
          double rawSweepUnits = (isSharedMode || isMatrixFold) ? blocks : n;
          double effectiveSweepUnits =
              sweepBytesPerOwner
                  ? std::max<double>(rawSweepUnits,
                                     std::max<int64_t>(1, f->participants))
                  : rawSweepUnits;
          double panelBytes = sweepBytesPerOwner * effectiveSweepUnits,
                 spillBytes = 0;
          if (span) {
            auto lanesPerPanel = span.getInt() * foldLanes;
            if (!isMatrixFold) {
              int64_t warpW = caps && caps->warpSize > 0 ? caps->warpSize : 32;
              int64_t panelLanes = std::max<int64_t>(warpW, lanesPerPanel);
              double ctasPerSm = std::clamp(
                  std::floor(double(std::max(1, issue)) / double(panelLanes)),
                  1.0, 4.0);
              waves = std::ceil(
                  blocks /
                  (std::max<double>(1, f->participants) * ctasPerSm));
              e.terms["issue_waves"] = {waves, "count"};
            }
            // Independent contributions issue as a tile. Working sets wider
            // than a warp's register budget add register-pressure cost, and
            // token panels wider than the expected trip count evaluate masked
            // inactive lanes without reducing panel iterations.
            double effectiveSpan =
                (!isMatrixFold && maxExpectedVisits > 0.0)
                    ? std::min<double>(span.getInt(), maxExpectedVisits)
                    : double(span.getInt());
            double overshoot =
                double(span.getInt()) / std::max(1.0, effectiveSpan);
            dependency *= (1. + std::max(0., lanesPerPanel / 4096. - 1.)) *
                          overshoot / std::max(1.0, effectiveSpan);
            if (choice.getMode() == OwnerMode::MatrixFold) {
              issueGroups =
                  std::ceil(double(w) / 16.) * std::ceil(double(lanes) / 32.);
              double physicalRows = std::max<int64_t>(w, 16);
              double live = physicalRows * lanes +
                            double(span.getInt()) * lanes +
                            physicalRows * span.getInt();
              double effectiveBlocks = std::max<double>(
                  blocks, std::max<int64_t>(1, f->participants));
              panelBytes = effectiveBlocks * sweepBytesPerOwner;
              // A register-resident literal strip has no double-buffered
              // transfer loop. Wider packets do not increase its traffic.
              if (!keepsInterval && caps && caps->panelBytes > 0 &&
                  blocks >= 2.0 * std::max<int64_t>(1, f->participants) &&
                  2.0 * span.getInt() * maxTokenBytes > caps->panelBytes / 2.0)
                panelBytes *= 1.25;
              dependency =
                  (1. + std::max(0., live / 32768. - 1.)) / span.getInt();
              // Independent matrix updates compete for resident accumulator
              // fragments and exchange score columns between issue groups.
              unsigned carries = 0, projections = 0;
              double operandWords = 1.;
              bool indirectSlice = false;
              for (auto loop :
                   op->getRegion(0).front().getOps<mlir::scf::ForOp>()) {
                if (!loop->hasAttr("kir.reassociate"))
                  continue;
                for (auto &inst : loop.getBody()->without_terminator())
                  if (auto slice = mlir::dyn_cast<intentdsl::kir::OwnerSlice>(&inst);
                      slice && !slice.getStoredMember()) {
                    operandWords = std::min(
                        operandWords,
                        mlir::cast<mlir::MemRefType>(slice.getOwnerView().getType())
                                .getElementTypeBitWidth() /
                            32.);
                    if (!intentdsl::block::rectangularTokenLoad(slice, loop) &&
                        !intentdsl::block::shiftedTokenAxis(slice, loop, *f, span.getInt()) &&
                        !intentdsl::block::alignedPageExtent(slice, loop, *f,
                                                             span.getInt()))
                      indirectSlice = true;
                  }
                carries = std::max<unsigned>(
                    carries,
                    llvm::count_if(loop.getResultTypes(), [](mlir::Type t) {
                      return mlir::isa<mlir::ShapedType>(t);
                    }));
                llvm::SmallPtrSet<mlir::Operation *, 4> scores;
                for (auto &s : loop.getBody()->without_terminator()) {
                  if (s.getName().stripDialect() != "lane_sum")
                    continue;
                  auto *consumer =
                      s.hasOneUse() ? *s.getUsers().begin() : nullptr;
                  // Dot products summed directly produce one live score.
                  scores.insert(consumer &&
                                        mlir::isa<mlir::arith::AddFOp>(consumer)
                                    ? consumer
                                    : &s);
                }
                projections = std::max<unsigned>(projections, scores.size());
              }
              auto streams = caps->operandGroupRows
                                 ? projections
                                 : std::max(carries, projections);
              if (sweepBytesPerOwner) {
                // An operand issue group streams both score products through
                // the same staging area. Independent register-fed streams
                // otherwise retain their own pair of operand fragments and
                // narrowed weight fragment.
                double operandStreams =
                    caps->operandGroupRows ? 1. : std::max(1u, streams);
                double scoreSlots = (!caps->operandGroupRows && projections > 1)
                                        ? double(projections + 1u)
                                        : double(std::max(2u, carries));
                // The retained score plane must stay live across all
                // panels until the maximum is known. As panels drain,
                // the probability fragments reuse those registers.
                double scoreColumns = scoreSlots * span.getInt();
                if (keepsInterval)
                  scoreColumns = std::max(scoreColumns, double(retainedMembers));
                double slots =
                    operandWords * operandStreams *
                        (physicalRows + span.getInt()) * lanes +
                    physicalRows * scoreColumns +
                    carries * physicalRows * lanes +
                    (indirectSlice ? double(span.getInt()) * lanes : 0.);
                auto file =
                    ctx.target.services.facts.find("register_file")
                        ? intentdsl::quantity(ctx, "register_file", "reg32")
                        : std::nullopt;
                double budget = caps->residentRegisters
                                    ? caps->residentRegisters
                                    : file.value_or(0) / 2;
                if (budget && physicalRows >= 128 &&
                    caps->maxWarpgroups >= 2 && carries <= 1 &&
                    projections <= 1)
                  budget *= 1.75;
                // Resident matrix A/B operands, two score intermediates,
                // and each live FP32 accumulator occupy the CTA register file.
                // Excess live words need a store and reload per issue.
                double spill = budget ? std::max(0., slots - budget) : 0.;
                spillBytes =
                    panelBytes * 8. * spill / (span.getInt() * lanes * 4.);
                e.terms["live_fragment_words"] = {slots, "reg32"};
                e.terms["excess_fragment_bytes"] = {spillBytes, "B"};
              }
              if (streams > 1 && caps->exchangeWidth &&
                  caps->residentRegisters) {
                auto rowGroup = caps->operandGroupRows ? caps->operandGroupRows
                                                       : caps->exchangeWidth;
                double packets =
                    std::ceil(double(span.getInt()) / caps->exchangeWidth);
                double slots =
                    operandWords * streams * (physicalRows + span.getInt()) *
                        lanes +
                    streams * physicalRows * span.getInt() +
                    carries * physicalRows * lanes;
                issueGroups = std::ceil(physicalRows / rowGroup) *
                              std::ceil(double(lanes) / 32.);
                dependency *= (1. + (packets - 1.) * streams) *
                              std::max(1., slots / caps->residentRegisters);
                e.terms["concurrent_accumulator_slots"] = {slots, "reg32"};
                e.terms["score_exchange_packets"] = {packets, "count"};
              }
              e.terms["matrix_issue_groups"] = {issueGroups, "count"};
              e.terms["shared_panel_read_bytes"] = {panelBytes, "B"};
            }
          }
          if (auto gain = op->getAttrOfType<mlir::FloatAttr>("block.forward_candidate");
              gain && choice.getMode() != OwnerMode::Forward)
            dependency *= gain.getValueAsDouble();
          e.terms["member_issue_groups"] = {issueGroups, "count"};
          if (intentdsl::block::canGroupReads(op, ctx.target, 4)) {
            auto fnOp = op->getParentOfType<mlir::func::FuncOp>();
            auto fetch = choice.getPrefetch();
            double span = fetch ? fetch.getInt() : 1;
            double independentLoads = 0, wordsPerStep = 0, carryWords = 0;
            double commonWords = 0, carriedSteps = 0;
            int reductions = 0;
            double loopSteps = 16.0;
            double maxOwnerCoalesce = 1.0;
            bool hasPrefixCandidate = false;
            auto &ownerBlock = op->getRegion(0).front();
            mlir::Value innerOwner = ownerBlock.getNumArguments()
                                         ? ownerBlock.getArguments().back()
                                         : mlir::Value{};
            for (auto loop : ownerBlock.getOps<mlir::scf::ForOp>()) {
              if (auto extent = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f))
                if (*extent > 0)
                  carriedSteps = double(*extent);
              if (loop->hasAttr("block.prefix_candidate")) {
                hasPrefixCandidate = true;
                if (auto ext = intentdsl::block::orderedStaticLoopExtent(
                        loop, fnOp, f);
                    ext && *ext > 0)
                  loopSteps = std::max(loopSteps, double(*ext));
              } else if (auto bd = loop.getUpperBound()
                                       .getDefiningOp<mlir::memref::DimOp>();
                         bd && bd.getConstantIndex()) {
                if (auto *sh = f->shapeOf(bd.getSource()))
                  if (auto ext = (*sh)[*bd.getConstantIndex()].getAsInteger();
                      ext && *ext > 0)
                    loopSteps = std::max(loopSteps, double(*ext));
              }
              for (auto value : loop.getResults()) {
                auto elements = intentdsl::kir::privateMemberCount(value);
                carryWords += stateBits(value.getType(), elements ?
                    llvm::PowerOf2Ceil(elements) : lanes) / 32.0;
              }
              loop.walk([&](mlir::Operation *v) {
                if (v->getName().stripDialect() == "lane_sum")
                  ++reductions;
                if (v->getName().stripDialect() == "slice_read") {
                  ++independentLoads;
                  double elemWords = stateBits(v->getResult(0).getType()) / 32.0;
                  wordsPerStep += lanes * elemWords;
                  if (innerOwner && llvm::all_of(v->getOperands().drop_front(), [&](mlir::Value x) {
                        return x == loop.getInductionVar() ||
                               (llvm::is_contained(ownerBlock.getArguments(), x) && x != innerOwner);
                      }))
                    commonWords += lanes * elemWords;
                } else if (auto load = mlir::dyn_cast<mlir::memref::LoadOp>(v)) {
                  ++independentLoads;
                  double elemBits = stateBits(load.getType());
                  wordsPerStep += elemBits / 32.0;
                  if (lanes == 1 && innerOwner) {
                    if (auto view = mlir::dyn_cast<mlir::BlockArgument>(
                            load.getMemRef());
                        view && view.getOwner() == &fnOp.front()) {
                      for (auto [ax, idx] :
                           llvm::enumerate(load.getIndices())) {
                        if (idx != innerOwner)
                          continue;
                        auto stride =
                            f->axisStride(op, view.getArgNumber(), ax);
                        if (!stride) {
                          llvm::consumeError(stride.takeError());
                          continue;
                        }
                        double strideBytes =
                            std::abs(*stride) * (elemBits / 8.0);
                        if (strideBytes > 0)
                          maxOwnerCoalesce = std::max(
                              maxOwnerCoalesce,
                              std::max(1.0, 32.0 / strideBytes));
                      }
                    }
                  }
                }
              });
            }
            double live = w * (carryWords + span * wordsPerStep);
            double sms = std::max<double>(1.0, f->participants);
            double residentPerSm = std::clamp(
                std::floor(double(issue) /
                           std::max<double>(1.0, double(w) * lanes)),
                1.0, 4.0);
            double concurrentCtas = std::max<double>(1.0, sms * residentPerSm);
            waves = std::ceil(blocks / concurrentCtas);
            e.terms["issue_waves"] = {waves, "count"};
            double targetCtas = std::min<double>(double(n), sms);
            double activeCtas = std::min<double>(blocks, sms);
            double smUnderutil = targetCtas / std::max<double>(1.0, activeCtas);
            double coalescedOwners =
                std::min<double>(double(w), maxOwnerCoalesce);
            double sectorPenalty =
                lanes == 1 ? (maxOwnerCoalesce / coalescedOwners) : 1.0;
            double effectiveSteps =
                (hasPrefixCandidate && choice.getMode() == OwnerMode::Direct &&
                 w == 1)
                    ? 1.0
                    : (hasPrefixCandidate ? loopSteps : (loopSteps / 16.0));
            // Model serial loop latency, concurrent narrow-CTA residency per
            // SM, and SM underutilization when widening owners drops CTAs below
            // SM count.
            dependency = effectiveSteps * smUnderutil * sectorPenalty *
                         (1.0 + independentLoads / span) *
                         (1.0 + std::max(0., live - 6144.) / 2048.);
            e.terms["grouped_read_elements"] = {live, "count"};
            if (caps && caps->residentRegisters && commonWords && carryWords &&
                lanes > 1 && reductions && !hasPrefixCandidate && innerOwner) {
              // An owner strip advances w independent columns. Each reduction
              // has one serial tree per step, shared by all columns issued
              // together. The repeated reads occupy one prefetched strip.
              auto axis = op->getAttrOfType<mlir::DenseI64ArrayAttr>("axes");
              auto *sh = f->shapeOf(op->getOperands().back());
              auto last = axis && !axis.empty() ? axis[axis.size() - 1] : -1;
              auto extent = sh && last >= 0 && size_t(last) < sh->size()
                                ? (*sh)[last].getAsInteger() : std::nullopt;
              if (extent && *extent % w == 0) {
                double resident = w * carryWords + span *
                    (commonWords + w * (wordsPerStep - commonWords));
                double slots = std::clamp(std::floor(caps->residentRegisters / resident), 1., 4.);
                waves = std::ceil(blocks / (sms * slots));
                double tree = reductions * llvm::Log2_64_Ceil(lanes);
                // Co-resident blocks can cover one another's dependency
                // latency, but they share the SM's instruction issue lanes.
                // Charge every block's member work and prefetch instructions
                // once, spreading them over the active SMs in each wave.
                double active = std::min(sms, blocks);
                double perWave = blocks / (active * waves);
                double issueSteps = std::ceil(double(w) * lanes / issue) * perWave;
                // Pointer panels retain the contiguous reduction axis and
                // software-pipeline the next inputs. A single warp can issue
                // several independent columns. Overlap their shuffle chains
                // with co-resident blocks up to the warp issue width. A
                // grouped tile read instead synchronizes the member panel.
                double overlap = 1., exchangeFill = 1.;
                if (caps->warpSize > 0 &&
                    ctx.target.features.count("register-segments") &&
                    !fnOp->hasAttr("kir.strict_numerics") && w <= 16 &&
                    lanes > w && lanes >= caps->warpSize) {
                  if (caps->groupedPanelReads) {
                    // In a member-major array the last pairwise exchange
                    // feeds two lanes per output column. Unused lanes in
                    // that warp cannot serve another block. Account for
                    // one partially filled exchange per dependent level.
                    exchangeFill = std::min(1., 2. * w / caps->warpSize);
                  } else {
                    overlap = std::max(1., std::min({perWave, double(w),
                                                     double(issue) / caps->warpSize}));
                  }
                }
                double exchanges = tree / overlap + tree * (1. - exchangeFill);
                dependency = (carriedSteps ? carriedSteps : loopSteps) *
                    (exchanges + issueSteps + perWave * independentLoads / span) *
                    std::max(1., resident / caps->residentRegisters);
                issueGroups = 1;
                e.terms["issue_waves"] = {waves, "count"};
                e.terms["carry_blocks_per_active_sm"] = {perWave, "count"};
                e.terms["carry_reduction_overlap"] = {overlap, "count"};
                e.terms["carry_exchange_fill"] = {exchangeFill, "ratio"};
                e.terms["carry_panel_words"] = {resident, "count"};
                e.terms["carry_columns"] = {double(w), "count"};
                e.terms["member_issue_groups"] = {issueSteps, "count"};
              }
            }
          }
          double readCost = 0;
          if (auto r = intentdsl::block::sharedReads(op, *f)) {
            bool innerUniform =
                w > 1 &&
                r->axis + 1 ==
                    op->getRegion(0).front().getNumArguments() &&
                r->group % w == 0;
            auto shared = isSharedMode || isMatrixFold || innerUniform;
            for (auto *load : r->slices) {
              auto loop = load->getParentOfType<mlir::scf::ForOp>();
              if (loop && loop->hasAttr("kir.reassociate") && sweepBytesPerOwner)
                continue;
              auto v = load->getResult(0);
              auto axis = intentdsl::kir::memberAxis(v);
              const auto *shape = f->shapeOf(axis->first);
              auto bytes = (*shape)[axis->second].getAsInteger().value() *
                           mlir::cast<mlir::ShapedType>(v.getType())
                               .getElementTypeBitWidth() /
                           8.;
              auto bound =
                  loop.getUpperBound().getDefiningOp<mlir::memref::DimOp>();
              if (bound && bound.getConstantIndex())
                bytes *=
                    (*f->shapeOf(bound.getSource()))[*bound.getConstantIndex()]
                        .getAsInteger()
                        .value();
              readCost += bytes * (shared ? blocks : n);
            }
            e.terms["group_input_bytes"] = {readCost, "B"};
          }
          double waveSetup = 0;
          auto memory = choice.getMode();
          auto mapInfo =
              intentdsl::block::tiledMapInfo(*op, ctx.target);
          if (mapInfo &&
              (memory == OwnerMode::TiledMap || memory == OwnerMode::Direct)) {
            if (mapInfo->packedRows && launch) {
              auto bw = intentdsl::quantity(ctx, "read_1", "B/ns");
              auto local = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns");
              if (bw && *bw > 0 && local && *local > 0) {
                bool tiled = memory == OwnerMode::TiledMap;
                auto loop = *op->getRegion(0).front().getOps<mlir::scf::ForOp>().begin();
                auto strip = intentdsl::block::classifyMemberStrip(
                    fnForSweeps, *op, w, loop, ctx.target, f);
                auto width = tiled ? choice.getSpan().getInt() : strip ? strip->width : 1;
                auto panels = llvm::divideCeil(mapInfo->extent, width);
                double count = blocks * (tiled ? panels : 1);
                double steps = tiled ? 1 : panels;
                double sms = std::max<int64_t>(1, f->participants);
                double rounds = std::ceil(count / sms);
                double fill = count / (rounds * sms);
                double sharing = !mapInfo->broadcastBytes || mapInfo->packedRows % w ? 1 : w;
                // Snapshots precede the loop. A split launch duplicates
                // them per panel, a serial strip loop keeps them live.
                double coefficients = double(n) * (tiled ? panels : 1) * mapInfo->rowBytes;
                double bytes = double(n) * mapInfo->extent *
                    (mapInfo->bytesPerPoint - mapInfo->broadcastBytes +
                     mapInfo->broadcastBytes / sharing) + coefficients;
                // Even a CTA-uniform view base and panel offset are
                // consumed by every issuing warp. Count them once per
                // warp rather than once per element.
                double activeWarps = std::ceil(std::min<double>(issue, double(w) * width) /
                                               std::max<int64_t>(1, caps->warpSize));
                // A warp can issue lanes from several distinct row bases.
                // Count at least one coordinate per unshared row, even
                // when a packed group issues fewer warp instructions.
                double origins = mapInfo->parallelStrip ? std::max(activeWarps, double(w))
                                                        : activeWarps;
                double addressBytes =
                    rounds * steps * origins * mapInfo->accesses * 2 * sizeof(int64_t);
                e.terms["independent_blocks"] = {count, "count"};
                e.terms["issue_waves"] = {rounds, "count"};
                e.terms["map_strip_width"] = {double(width), "count"};
                e.terms["map_strip_steps"] = {steps, "count"};
                e.terms["member_issue_groups"] = {std::ceil(double(w) * width / issue), "count"};
                e.terms["map_shared_rows"] = {sharing, "count"};
                e.terms["map_coefficient_bytes"] = {coefficients, "B"};
                if (mapInfo->indexedRows)
                  e.terms["map_indexed_rows"] = {double(n), "count"};
                e.terms["map_issuing_warps"] = {activeWarps, "count"};
                e.terms["map_address_bytes_per_sm"] = {addressBytes, "B"};
                e.terms["map_transfer_bytes"] = {bytes, "B"};
                if (mapInfo->parallelStrip && caps->residentRegisters > 0) {
                  double elements = double(w) * width;
                  double slots = std::clamp(
                      std::floor(caps->residentRegisters / elements), 1.,
                      std::max(1., double(issue) / std::max<int64_t>(1, caps->warpSize)));
                  e.terms["map_resident_waves"] = {std::ceil(count / (sms * slots)), "count"};
                  e.terms["map_cta_slots_per_sm"] = {slots, "count"};
                  e.terms["map_member_issue_groups"] = {steps * std::ceil(elements / issue), "count"};
                }
                e.timeNs = *launch + bytes / (*bw * fill) + addressBytes / *local;
                e.bottleneck = "contiguous panel transfers";
                return e;
              }
            }
            int64_t warpW =
                caps && caps->warpSize > 0 ? caps->warpSize : 32;
            int64_t stripW =
                memory == OwnerMode::TiledMap
                    ? choice.getSpan().getInt()
                    : std::max<int64_t>(16, 512 / std::max<int64_t>(1, w));
            int64_t split =
                memory == OwnerMode::TiledMap
                    ? llvm::divideCeil(mapInfo->extent, stripW)
                    : 1;
            double totalBlocks = blocks * double(split);
            double serialSteps =
                memory == OwnerMode::TiledMap
                    ? 1.0
                    : std::ceil(double(mapInfo->extent) / double(stripW));
            double sms = std::max<double>(1.0, f->participants);
            double tileElems = double(w) * double(stripW);
            double residentPerSm = std::clamp(
                std::floor(2048.0 / std::max(128.0, tileElems)), 1.0, 4.0);
            double concurrentBlocks = std::max(1.0, sms * residentPerSm);
            waves = std::ceil(totalBlocks / concurrentBlocks);
            issueGroups =
                std::ceil(tileElems / std::max<double>(1, issue));
            e.terms["independent_blocks"] = {totalBlocks, "count"};
            e.terms["issue_waves"] = {waves, "count"};
            e.terms["member_issue_groups"] = {issueGroups, "count"};
            double activeSms = std::min(totalBlocks, sms);
            double ownerSector =
                32.0 / std::min(32.0, double(w) * mapInfo->minElemBytes);
            double memberSector =
                32.0 / std::min(32.0, double(stripW) * mapInfo->minElemBytes);
            double warpCoalesce = std::pow(
                std::max(1.0, double(warpW) / double(w)) *
                    std::max(1.0, double(warpW) / double(stripW)),
                1.25);
            dependency = (totalBlocks * serialSteps /
                          std::max(1.0, waves * activeSms)) *
                         warpCoalesce;
            waveSetup = 0.2 * waves;
            readCost = double(n) * double(mapInfo->extent) *
                       mapInfo->bytesPerPoint * 0.5 *
                       (ownerSector + memberSector);
            panelBytes = 0;
          }
          int64_t foldExtent = intentdsl::block::atomicFoldExtent(op);
          if (memory == OwnerMode::ScatterFold || (foldExtent && memory == OwnerMode::Direct)) {
            auto splitAttr = choice.getSplit();
            int64_t split = splitAttr ? splitAttr.getInt() : 1;
            double totalBlocks = blocks * double(split);
            double residentPerSm =
                std::clamp(1024.0 / std::max<int64_t>(32, w), 2.0, 8.0);
            double concurrentBlocks = std::max<double>(
                1.0, std::max<int64_t>(1, f->participants) * residentPerSm);
            waves = std::ceil(totalBlocks / concurrentBlocks);
            e.terms["independent_blocks"] = {totalBlocks, "count"};
            e.terms["issue_waves"] = {waves, "count"};
            double itemsPerCta =
                std::ceil(double(std::max<int64_t>(1, foldExtent)) /
                          double(split));
            double panelN = (w >= 16 && foldExtent >= 32) ? 8.0 : 1.0;
            double stepsPerCta = std::ceil(itemsPerCta / panelN);
            double activeSlots = std::min<double>(totalBlocks, concurrentBlocks);
            double smUnderutil = concurrentBlocks / activeSlots;
            double sectorPenalty =
                32.0 / std::min<double>(32.0, double(w) * 4.0);
            dependency = stepsPerCta * smUnderutil * sectorPenalty;
            waveSetup = 0.8 * waves;
            double atomicBytes =
                double(foldExtent) *
                (double(n) * 4.0 * sectorPenalty * 2.0 + 4.0 * blocks);
            readCost += atomicBytes;
            panelBytes = 0;
          }
          if (!mapInfo && !span && choice.getMode() == OwnerMode::Direct) {
            if (anyPartitionedSegments && w > 1) {
              double segSector = std::clamp(
                  std::max(1.0, maxExpectedVisits) * 4.0 / 32.0, 1.0, 8.0);
              dependency *= 1.5 * segSector;
              panelBytes *= segSector;
            }
            auto fnOp = op->getParentOfType<mlir::func::FuncOp>();
            if (auto width = intentdsl::block::projectedRowStripWidth(*op, w, ctx.target);
                width && *width) {
              auto extent = intentdsl::block::projectedRowFoldExtent(*op);
              auto panels = llvm::divideCeil(*extent, *width);
              dependency *= panels;
              e.terms["row_member_panels"] = {double(panels), "count"};
              if (panels == 1 && op->hasAttr("block.row_projection"))
                residentWidth = *width;
            }
            auto memberLoops = op->getRegion(0).front().getOps<mlir::scf::ForOp>();
            if (caps && llvm::hasSingleElement(memberLoops)) {
              auto loop = *memberLoops.begin();
              auto extent = mlir::getConstantIntValue(loop.getUpperBound());
              if (extent && *extent > 0 &&
                  intentdsl::block::preferMemberCountStrip(loop, *caps)) {
                // A bin vector is resident per owner. The member-strip
                // lowering requires one owner for a histogram carry.
                auto bins = mlir::cast<mlir::RankedTensorType>(loop.getResult(0).getType()).getDimSize(0);
                int64_t width = caps->hasCountStrip(bins, *extent)
                                    ? caps->histogramPanelWidth
                                    : caps->minHistogramPanelWidth;
                auto panels = llvm::divideCeil(
                    *extent, w == 1 ? std::max<int64_t>(1, width) : 1);
                dependency *= panels;
                e.terms["indexed_count_panels"] = {double(panels), "count"};
              }
            }
            std::optional<double> mapSetup;
            if (!op->hasAttr("block.row_projection") &&
                llvm::hasSingleElement(memberLoops)) {
              auto loop = *memberLoops.begin();
              auto extent = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
              if (!loop.getNumResults() && extent && *extent > 1 &&
                  mlir::matchPattern(loop.getLowerBound(), mlir::m_Zero()) &&
                  mlir::matchPattern(loop.getStep(), mlir::m_One()) &&
                  llvm::any_of(loop.getBody()->getOps<mlir::memref::StoreOp>(),
                               [&](mlir::memref::StoreOp store) {
                                 return !store.getIndices().empty() &&
                                        store.getIndices().back() ==
                                            loop.getInductionVar();
                               })) {
                // A row publication issues all members of each packed owner.
                // Counting only owners can put the whole grid on one SM.
                double groups = std::ceil(double(w) * *extent / issue);
                // Use the same independence proof and strip as lowering.
                // Each CTA issues even the masked last panel and advances a
                // serial loop. Other CTAs can overlap that advance, but not
                // the issue cost of the panels themselves.
                if (caps && caps->warpSize > 0 && issue >= caps->warpSize &&
                    caps->residentRegisters > 0 && f->participants > 0) {
                  auto strip = intentdsl::block::classifyMemberStrip(
                      fnOp, *op, w, loop, ctx.target, f);
                  if (strip && !strip->reduction && strip->width > 0) {
                    double steps = llvm::divideCeil(*extent, strip->width);
                    double elements = double(w) * strip->width;
                    groups = steps * std::ceil(elements / issue);
                    // Bound concurrent progress by warp issue slots and
                    // storage for at least one live register per member.
                    double slots = std::clamp(
                        std::floor(caps->residentRegisters / elements), 1.,
                        double(issue / caps->warpSize));
                    double rounds = std::ceil(blocks / (f->participants * slots));
                    mapSetup = rounds * (1. + steps);
                    e.terms["map_strip_width"] = {double(strip->width), "count"};
                    e.terms["map_strip_steps"] = {steps, "count"};
                    e.terms["map_cta_slots_per_sm"] = {slots, "count"};
                    e.terms["map_resident_waves"] = {rounds, "count"};
                  }
                }
                dependency *= std::max(1., groups / issueGroups);
                e.terms["map_member_issue_groups"] = {groups, "count"};
              }
            }
            // Count serial member panels per owner tile. Narrower owner
            // tiles can cover the entire reduction and occupy more SMs.
            double memberSteps = 1.;
            double mapVisits = 0., mapPanels = 0., mapGroups = 0., mapBranches = 0.;
            double maxElements = 0.;
            op->walk([&](mlir::scf::ForOp loop) {
              auto outer = loop->getParentOfType<mlir::scf::ForOp>();
              if (!loop.getNumResults() && outer) {
                auto extent = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
                auto visits = intentdsl::block::orderedStaticLoopExtent(outer, fnOp, f);
                if (!extent || *extent <= 0 || !visits || *visits <= 0)
                  return;
                auto strip = intentdsl::block::classifyMemberStrip(fnOp, *op, w, loop,
                                                                  ctx.target, f);
                if (!strip || strip->width <= 0)
                  return;
                double panels = llvm::divideCeil(*extent, strip->width);
                auto unit = [](mlir::scf::ForOp body) {
                  return mlir::matchPattern(body.getLowerBound(), mlir::m_Zero()) &&
                         mlir::matchPattern(body.getStep(), mlir::m_One());
                };
                if (caps && ctx.target.features.count("register-segments") && caps->warpSize > 0 &&
                    issue >= caps->warpSize && caps->residentRegisters > 0 && f->participants > 0 &&
                    !outer.getNumResults() && outer->getParentOp() == op &&
                    loop->getParentOp() == outer && unit(loop) && unit(outer) &&
                    !strip->reduction && !loop.getBody()->getOps<mlir::memref::StoreOp>().empty()) {
                  // A full strip loses its inner back edge. Both a partial
                  // strip and its back edge execute on every outer visit,
                  // even when there are already enough CTAs to cover all SMs.
                  double elements = double(w) * strip->width;
                  maxElements = std::max(maxElements, elements);
                  mapVisits += *visits;
                  mapPanels += *visits * panels;
                  mapGroups += *visits * panels * std::ceil(elements / issue);
                  mapBranches += *visits * (1. + (panels > 1. ? panels : 0.));
                } else if (blocks < f->participants) {
                  memberSteps += *visits * panels;
                }
                return;
              }
              // A stable (value, position) reduction issues one selection
              // tree per member strip. Packing more rows narrows the strip
              // and serializes these trees, even with a fully coalesced read.
              // Query the lowering's width and account for the optional
              // leading sample used as an initial carry.
              if (!outer && memory == OwnerMode::Direct &&
                  (loop->hasAttr("block.ordinal_key") ||
                   (loop.getNumResults() >= 2 && intentdsl::block::stableExtreme(loop)))) {
                auto lo = mlir::getConstantIntValue(loop.getLowerBound());
                auto hi = mlir::getConstantIntValue(loop.getUpperBound());
                if (lo && hi && *lo >= 0 && *hi > *lo) {
                  auto strip = intentdsl::block::classifyMemberStrip(
                      fnOp, *op, w, loop, ctx.target, f);
                  if (strip && strip->reduction && strip->width > 0) {
                    memberSteps += llvm::divideCeil(*hi - *lo, strip->width);
                    e.terms["selection_strip_members"] = {double(strip->width), "count"};
                  }
                }
                return;
              }
              if (loop.getNumResults() != 1 ||
                  !loop.getRegionIterArgs()[0].hasOneUse() ||
                  !mlir::matchPattern(loop.getLowerBound(), mlir::m_Zero()) ||
                  !mlir::matchPattern(loop.getStep(), mlir::m_One()))
                return;
              auto *add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
              if (!add ||
                  !llvm::is_contained(add->getOperands(), loop.getRegionIterArgs()[0]) ||
                  loop.getBody()->getOps<mlir::memref::LoadOp>().empty())
                return;
              auto type = loop.getResult(0).getType();
              bool integerSum =
                  type.isSignlessInteger(32) &&
                  (mlir::isa<mlir::arith::AddIOp>(add) ||
                   (add->getName().getStringRef() == "kir.map" &&
                    add->getAttrOfType<mlir::StringAttr>("opcode") == "add"));
              bool nestedFloatSum =
                  mlir::isa<mlir::FloatType>(type) &&
                  loop->getParentOfType<mlir::scf::ForOp>() &&
                  intentdsl::shared::isReorderableSum(add, loop);
              if (!integerSum && !nestedFloatSum)
                return;
              auto extent = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
              if (extent && *extent >= 16 &&
                  *extent <= (nestedFloatSum ? INT32_MAX : 4096)) {
                auto width = intentdsl::block::memberStripWidth(
                    loop, *op, *extent, w, ctx.target);
                if (width >= 4)
                  memberSteps += llvm::divideCeil(*extent, width);
              }
            });
            if (mapPanels > 0.) {
              double slots = std::clamp(std::floor(caps->residentRegisters / maxElements), 1.,
                                        double(issue / caps->warpSize));
              // Count one dispatch per physical group, retaining the
              // back edges between slabs sharing a coefficient panel.
              auto maps = op->hasAttr("block.distribute_maps")
                  ? intentdsl::block::planParallelMaps(fnOp, *op, ctx.target, *f, w, n)
                  : intentdsl::block::ParallelMaps{};
              auto &sizes = maps.extents;
              double partitions = sizes.empty() ? 1. : mapVisits / maps.grain;
              if (!sizes.empty())
                mapBranches -= partitions;
              waves = std::ceil(blocks * partitions / (f->participants * slots));
              dependency *= std::max(1., mapGroups / (issueGroups * partitions));
              // Count only the tests reached by each uniform branch.
              double tests = 0.;
              for (auto [i, count] : llvm::enumerate(sizes))
                tests += double(count / maps.grain) * std::min(i + 1, sizes.size() - 1);
              mapSetup = waves * (mapBranches + tests) / partitions;
              e.terms["nested_map_visits"] = {mapVisits, "count"};
              e.terms["nested_map_panels"] = {mapPanels, "count"};
              e.terms["nested_map_back_edges"] = {mapBranches, "count"};
              e.terms["nested_map_groups"] = {mapGroups, "count"};
              e.terms["nested_map_slots_per_sm"] = {slots, "count"};
              e.terms["issue_waves"] = {waves, "count"};
            }
            if (memberSteps > 1.) {
              auto processors = std::max<int64_t>(1, f->participants);
              auto active = std::min<double>(blocks, processors);
              dependency *= memberSteps * processors / std::max(1., active);
              e.terms["serial_member_panels"] = {memberSteps - 1., "count"};
            }
            dependency *= 1. + std::max(0., double(w) * std::max(lanes, carryLanes) /
                                                4096. -
                                                1.);
            double panelBucketSteps = 0;
            bool hasPanelBucket = false;
            for (auto loop :
                 op->getRegion(0).front().getOps<mlir::scf::ForOp>()) {
              if (loop->hasAttr("block.selection_capacity")) {
                int64_t extent = *mlir::getConstantIntValue(loop.getUpperBound());
                auto width = intentdsl::block::selectionStripWidth(loop, w);
                double slots = loop.getNumRegionIterArgs() / 2;
                if (width) {
                  auto panels = llvm::divideCeil(extent, width);
                  double rounds = slots * (1 + llvm::Log2_64(width));
                  if (panels > 1)
                    rounds += slots * (slots + 1) / 2;
                  dependency *= panels * rounds;
                  e.terms["selection_panels"] = {double(panels), "count"};
                } else {
                  dependency *= extent * slots;
                }
                continue;
              }
              if (auto extent =
                      loop->getAttrOfType<mlir::IntegerAttr>("block.expanded_carry")) {
                int64_t carryExtent = extent.getInt();
                double regBudget = (caps && caps->residentRegisters)
                                       ? double(caps->residentRegisters)
                                       : 32768.0;
                double residentPerSm = std::clamp(
                    regBudget /
                        std::max(1.0, double(w) * double(carryLanes) * 2.0),
                    1.0, 4.0);
                double sms = std::max<double>(1.0, f->participants);
                double concurrentBlocks =
                    std::max<double>(1.0, sms * residentPerSm);
                double activeCtas = std::min<double>(blocks, concurrentBlocks);
                double latencyHide = std::min<double>(
                    2.0, std::max<double>(1.0, activeCtas / sms));
                bool hasNativeGather = caps && caps->nativeTileGather;
                bool uniformExtract = caps && caps->nativeUniformColumnExtract;
                // Without native tile gather, each step reduces a full [w, K]
                // tile per CTA; fewer CTAs halve both reduction barriers and
                // shared column loads. With native gather, extra resident CTAs
                // per SM hide serial loop latency directly.
                double reduceOverhead = hasNativeGather
                                            ? (1.0 / latencyHide)
                                            : (1.0 + 4.0 / double(std::max<int64_t>(1, w))) /
                                                  std::sqrt(latencyHide);
                waves = std::ceil(blocks / sms);
                if (uniformExtract) {
                  // A uniform column extract bypasses the full-tile masked
                  // reduction. Resident blocks can overlap the serial steps,
                  // while a grid smaller than the device leaves SMs idle.
                  waves = std::ceil(blocks / concurrentBlocks);
                  reduceOverhead = 1.0 / (latencyHide * std::min(1.0, blocks / sms));
                }
                e.terms["issue_waves"] = {waves, "count"};
                dependency *=
                    std::max<double>(1.0, double(carryExtent) / 64.0) *
                    reduceOverhead;
                double sharedBatches = std::min<double>(
                    blocks,
                    hasNativeGather
                        ? std::max<double>(1.0, double(n) / 64.0)
                        : blocks);
                double coeffBytes = 0.5 * double(carryExtent) *
                                    double(carryExtent + 1) * 4.0 *
                                    sharedBatches;
                double sectorPenalty =
                    32.0 / std::min<double>(32.0, double(w) * 4.0);
                double stateBytes =
                    2.0 * double(carryExtent) * 4.0 * double(n) *
                    sectorPenalty;
                readCost += coeffBytes + stateBytes;
                continue;
              }
              auto payload = loop->getAttrOfType<mlir::IntegerAttr>("block.carry_payload");
              bool memoryAtomic = loop->hasAttr("block.memory_atomic_strip");
              if (payload || memoryAtomic || loop->hasAttr("block.prefix_candidate")) {
                auto ext = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
                if (ext) {
                  int64_t width = 1;
                  if (w == 1) {
                    width = intentdsl::block::memberStripWidth(loop, *op, *ext, w, ctx.target);
                    if (memoryAtomic && caps) {
                      width = std::min<int64_t>(width,
                                                std::max<int64_t>(1, caps->histogramPanelWidth));
                    } else if (payload && caps) {
                      int64_t bins = payload.getInt();
                      int64_t available = std::max<int64_t>(0, caps->residentRegisters - bins);
                      if (caps->hasCountStrip(bins, *ext) &&
                          loop->hasAttr("block.unit_count_carry") &&
                          !loop->hasAttr("block.prefix_candidate")) {
                        width = std::min<int64_t>(
                            width,
                            std::min<int64_t>(caps->histogramPanelWidth,
                                              std::max<int64_t>(1, available / 4)));
                      } else {
                        width = std::min<int64_t>(
                            width, llvm::bit_floor<uint64_t>(available / (2 * bins)));
                      }
                    }
                  }
                  hasPanelBucket = true;
                  panelBucketSteps += llvm::divideCeil(*ext, std::max<int64_t>(1, width));
                  continue;
                }
              }
              if (lanes == 1 && carryLanes == 1 &&
                  loop.getNumRegionIterArgs() == 0 &&
                  !intentdsl::block::classifyMemberStrip(
                      fnOp, *op, w, loop, ctx.target, f)) {
                bool hasIndirectStore = false;
                loop.walk([&](mlir::memref::StoreOp st) {
                  if (st->getParentOfType<mlir::scf::ForOp>() == loop &&
                      (st.getIndices().empty() ||
                       st.getIndices().back() != loop.getInductionVar()))
                    hasIndirectStore = true;
                });
                if (hasIndirectStore) {
                  if (auto ext = intentdsl::block::orderedStaticLoopExtent(
                          loop, fnOp, f);
                      ext && *ext >= 64) {
                    double warpsInCta = std::ceil(double(w) / 32.0);
                    double activeSm = std::min<double>(
                        blocks, std::max<int64_t>(1, f->participants));
                    double smUnderutil =
                        std::max<double>(1, f->participants) / activeSm;
                    double sectorPenalty =
                        16.0 / std::min<double>(16.0, double(w) * 4.0);
                    dependency *= warpsInCta * smUnderutil * sectorPenalty *
                                  (loop->hasAttr("kir.reassociate") || loop->hasAttr("block.scatter_fold")
                                       ? double(*ext)
                                       : double(*ext) / 64.0);
                  }
                }
              }
            }
            if (hasPanelBucket)
              dependency *= std::max<double>(1.0, panelBucketSteps);
            waveSetup = mapSetup.value_or(waves);
          }
          if (ctx.target.name == "triton" || ctx.target.name == "cutile") {
            if (auto splitInfo =
                    intentdsl::block::splitMappedProductInfo(*op, ctx.target)) {
              auto mt =
                  ctx.target.services.get<intentdsl::block::MatrixTarget>();
              auto bw = intentdsl::quantity(ctx, "read_1", "B/ns"),
                   wbw = intentdsl::quantity(ctx, "write_1", "B/ns"),
                   sbw = intentdsl::quantity(ctx, "read_1_shared_bw", "B/ns"),
                   swbw = intentdsl::quantity(ctx, "write_1_shared_bw", "B/ns"),
                   startup = intentdsl::quantity(ctx, "launch", "ns");
              auto [rows, cols] = splitInfo->shape.tile(w);
              bool isSplitChoice = choice.getMode() == OwnerMode::SplitRhs;
              bool isDirectProduct =
                  choice.getMode() == OwnerMode::Direct && rows > 0;
              if (mt && bw && startup && (isSplitChoice || isDirectProduct)) {
                double dramR = *bw;
                double dramW = wbw.value_or(dramR);
                double l2R = std::max(sbw.value_or(dramR), dramR);
                double l2W = std::max(swbw.value_or(dramW), dramW);
                double sms = std::max<double>(1.0, f->participants);
                double M = splitInfo->shape.m, N = splitInfo->shape.n,
                       K = splitInfo->shape.k;
                double B_packed = splitInfo->packedRhsBytes;
                double B_unpacked = K * N * splitInfo->lhsElemBytes;
                double B_lhs = M * K * splitInfo->lhsElemBytes;
                double B_out = M * N * splitInfo->outElemBytes;
                double flops = 2.0 * M * N * K;
                double smMma =
                    mt->smMmaOpsPerNs > 0.0 ? mt->smMmaOpsPerNs : 2000.0;
                CostEstimate pe;
                pe.scope = "full_call";
                if (isSplitChoice) {
                  bool isSplitLib = choice.getSplit().getInt() == 2;
                  double tm = choice.getWidth().getInt();
                  double tn = choice.getHeight().getInt();
                  double tk = choice.getSpan().getInt();
                  bool fitsL2 = mt->l2CacheBytes > 0 &&
                                B_unpacked <= 0.85 * double(mt->l2CacheBytes);
                  double stage1WriteBw = fitsL2 ? l2W : dramW;
                  double dqWriteScale = mt->splitDequantWriteScale > 0.0
                                            ? mt->splitDequantWriteScale
                                            : 1.0;
                  double dqNs = *startup + B_packed / dramR +
                                B_unpacked * dqWriteScale / stage1WriteBw;
                  double gemmNs = 0.0, jobs = 0.0;
                  if (isSplitLib) {
                    double libMma = mt->librarySmMmaOpsPerNs > 0.0
                                        ? mt->librarySmMmaOpsPerNs
                                        : smMma * 1.15;
                    double sDram =
                        (B_lhs + (fitsL2 ? 0.0 : B_unpacked)) / dramR +
                        B_out / dramW;
                    double sL2 = (B_unpacked + B_lhs) / l2R;
                    double sMma = flops / (sms * libMma);
                    gemmNs = *startup + sDram + std::max(sL2, sMma) +
                             0.25 * std::min(sL2, sMma);
                    pe.bottleneck = "split dequant + library contraction";
                  } else {
                    double mBlocks = std::ceil(M / tm);
                    double nBlocks = std::ceil(N / tn);
                    jobs = mBlocks * nBlocks;
                    double panels = std::ceil(K / tk);
                    double pWaves = std::ceil(jobs / sms);
                    double activeSms = jobs / pWaves;
                    double sDram =
                        (B_lhs + (fitsL2 ? 0.0 : B_unpacked)) / dramR +
                        B_out / dramW;
                    double sL2 =
                        (B_unpacked *
                             (1.0 + 0.25 * std::max(0.0, mBlocks - 1.0)) +
                         B_lhs) /
                        l2R;
                    double sMma = flops / (activeSms * smMma);
                    double waveBias = pWaves * panels * 16.0;
                    gemmNs = *startup + sDram + std::max(sL2, sMma) +
                             0.35 * std::min(sL2, sMma) + waveBias;
                    pe.bottleneck = "split dequant + dense contraction";
                  }
                  pe.terms["dequant_stage_ns"] = {dqNs, "ns"};
                  pe.terms["gemm_stage_ns"] = {gemmNs, "ns"};
                  pe.terms["workspace_bytes"] = {B_unpacked, "B"};
                  pe.terms["output_tiles"] = {jobs, "count"};
                  pe.timeNs = dqNs + gemmNs;
                  return pe;
                }
                double mBlocks = std::ceil(M / rows);
                double nBlocks = std::ceil(N / cols);
                double jobs = mBlocks * nBlocks;
                double panels = std::ceil(K / 32.0);
                double pWaves = std::ceil(jobs / sms);
                double activeSms = std::min(jobs, sms);
                double fMem =
                    (B_lhs + B_packed * mBlocks) / dramR + B_out / dramW;
                double fMma = flops / (activeSms * smMma);
                double fDequant = (B_unpacked * mBlocks) / (0.45 * l2R);
                double waveBias = pWaves * panels * 16.0;
                pe.bottleneck = "fused mapped-RHS contraction";
                pe.terms["operand_bytes"] = {B_lhs + B_packed * mBlocks, "B"};
                pe.terms["output_tiles"] = {jobs, "count"};
                pe.terms["contraction_steps"] = {panels, "count"};
                pe.timeNs = *startup + fMem + std::max(fMma, fDequant) +
                            0.5 * std::min(fMma, fDequant) + waveBias;
                return pe;
              }
            }
            if (auto product = intentdsl::block::mappedProductShape(*op, f)) {
              auto [rows, cols] = product->tile(w, caps);
              bool native = choice.getMode() == OwnerMode::Direct && rows;
              auto stages = native ? int64_t(llvm::divideCeil(product->k, product->depth(rows, cols, caps)))
                                   : product->k;
              dependency = stages;
              issueGroups = native ? 1. : std::max<double>(1, w / 32);
              if (native)
                panelBytes = double(blocks) * product->k * (rows + cols) *
                             (product->projectedF32 ? 4. : 2.);
              e.terms["contraction_steps"] = {double(stages), "count"};
            }
          }
          if (launch && sync)
            e.timeNs = *launch + *sync * (waves * issueGroups * dependency +
                                          waveSetup +
                                          blocks / std::max<double>(1, n));
          // A short whole row can finish in one issue group. Splitting
          // it into smaller spans introduces a dependent exchange on
          // each back edge. Price this at private bandwidth, as for
          // resident rows, without charging a host synchronization.
          if (e.timeNs && span && !isMatrixFold && caps && caps->warpSize > 0 &&
              !reassociateLoops.empty() && maxExpectedVisits <= issue &&
              maxExpectedVisits > span.getInt() && !anyPartitionedSegments) {
            auto local = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns");
            if (local && *local > 0) {
              double edges = std::ceil(maxExpectedVisits / span.getInt()) - 1.;
              double exchange = edges * waves * caps->warpSize * sizeof(float) / *local;
              e.terms["short_row_exchange_ns"] = {exchange, "ns"};
              *e.timeNs += exchange;
            }
          }
          // A fully projected row stays inside a CTA through its epilogue.
          // There is no host synchronization between levels of its tree.
          // Price the dependent exchanges using a warp of private words
          // per level. The sweep traffic below is still charged in full.
          if (launch && caps && residentWidth && sweepBytesPerOwner > 0 &&
              issueGroups == 1 && dependency == 1) {
            auto local = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns");
            if (local && *local > 0) {
              double exchange = waves * std::log2(double(residentWidth)) *
                                caps->warpSize * sizeof(float) / *local;
              // A short grid cannot fill every resident slot. Use the
              // same four-CTA ceiling as the independent column estimate,
              // bounded by the register footprint of the complete rows.
              double footprint = double(residentWidth) * w;
              double slots = std::clamp(std::floor(caps->residentRegisters /
                                                   footprint), 1., 4.);
              double utilization = std::min(
                  1., blocks / (slots * std::max<int64_t>(1, f->participants)));
              panelBytes /= utilization;
              e.terms["row_grid_fill"] = {utilization, "ratio"};
              e.terms["resident_exchange_ns"] = {exchange, "ns"};
              e.timeNs = *launch + exchange;
            }
          }
          if (e.timeNs && readCost)
            if (auto rate = intentdsl::quantity(ctx, "read_1", "B/ns"))
              *e.timeNs += readCost / *rate;
          if (e.timeNs && panelBytes)
            if (auto rate = intentdsl::quantity(ctx, "read_1", "B/ns"))
              *e.timeNs += panelBytes / intentdsl::quantity(
                                            ctx, "read_1_shared_bw", "B/ns")
                                            .value_or(*rate) +
                           spillBytes / *rate;
          auto *matrix = ctx.target.services.get<intentdsl::block::MatrixTarget>();
          // Two independent owner CTAs let a dependent bounds load overlap
          // another CTA's matrix issue. With a short grid the cost of an
          // unoccupied issue slot is visible for the duration of its panel.
          if (e.timeNs && launch && isMatrixFold && caps && caps->panelBytes &&
              matrix &&
              op->getParentOfType<mlir::func::FuncOp>()
                      ->getAttrOfType<mlir::StringAttr>("kir.normalization") ==
                  "online-eligible") {
            bool masked = false;
            for (auto loop : reassociateLoops) {
              auto range = intentdsl::block::guardedOwnerRange(loop);
              masked |= bool(range.upper.value) || bool(range.lower.value);
            }
            if (masked) {
              double sms = std::max<int64_t>(1, f->participants);
              double m = std::max<int64_t>(16, w), k = span.getInt();
              double staging = 2. * (m + 2. * k) * lanes + 8. * m * k;
              double slots =
                  std::clamp(std::floor(caps->panelBytes / staging), 1., 2.);
              double overlap = std::min(slots, blocks / sms);
              // Limit scheduling bubbles to the fill/drain waves. A long
              // grid has many independent batches available to the device.
              double exposed = std::max(0., 2. - overlap) / waves;
              if (auto bw =
                      intentdsl::quantity(ctx, "read_1_shared_bw", "B/ns")) {
                double fill = 2. * sms * staging / *bw;
                *e.timeNs += exposed * fill;
                e.terms["bounds_panel_fill_ns"] = {exposed * fill, "ns"};
                e.terms["bounds_panel_residency"] = {overlap, "count"};
              }
            }
          }
          if (e.timeNs && isMatrixFold && matrix && matrix->simtFoldFmas > 0 &&
              op->getParentOfType<mlir::func::FuncOp>()->getAttrOfType<mlir::StringAttr>("kir.matmul_precision") != "high") {
            bool simt = false;
            for (auto loop : op->getRegion(0).front().getOps<mlir::scf::ForOp>())
              for (auto &inst : loop.getBody()->without_terminator())
                if (auto product = intentdsl::block::tileDot(mlir::dyn_cast<intentdsl::kir::OwnerLaneSum>(&inst), loop))
                  simt |= mlir::getElementTypeOrSelf(product->tokens).isF32();
            if (simt) {
              double pressure = std::max(1., std::max<int64_t>(16, w) * double(span.getInt()) *
                                             foldLanes / matrix->simtFoldFmas);
              *e.timeNs *= pressure;
              e.terms["simt_tile_pressure"] = {pressure, "ratio"};
            }
          }
          return e;
        }});
}
} // namespace intentdsl::block_pipeline
