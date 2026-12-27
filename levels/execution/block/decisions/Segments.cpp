#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/SegmentTiles.h"
#include "intentdsl/levels/execution/block/ir/MatrixTransferLayout.h"
#include "intentdsl/Compiler/OptimizationOverrides.h"
#include "intentdsl/levels/execution/block/ir/FoldIssue.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Pass/Pass.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace intentdsl::block {
using namespace mlir;
using namespace compiler;
using shared::SegmentReduction;
bool formCarryTiles(func::FuncOp, const TargetProfile &, const CallFacts &);

std::string SegmentTile::str() const {
  return std::to_string(rows) + "x" + std::to_string(members);
}

// The same SSA panel may occur once as a transposed score operand and
// again as the direct payload. No independent value transfer is needed.
// Restrict that proof to a direct, complete member domain. A gather, a
// conversion, or another consumer could require a separate resident copy.
static bool sharedMemberPayload(const SegmentReduction &stream) {
  bool interval = stream.indexed && stream.indexed->intervalWidth;
  if ((!interval && (!stream.completeMembers || stream.indexed)) || stream.products < 3 ||
      stream.vectorFields != 1)
    return false;
  auto moment = shared::NormalizedMoment::match(stream);
  if (!moment || !moment->memberValidity)
    return false;
  auto &summary = stream.fold->getRegion(0).front();
  auto payload = dyn_cast<BlockArgument>(moment->product->getOperand(1));
  if (!payload || payload.getOwner() != &summary ||
      stream.inputs[payload.getArgNumber()].role != shared::SegmentInput::Members ||
      !llvm::hasNItems(payload.getUses(), 2))
    return false;
  for (auto *use : payload.getUsers()) {
    if (use->getName().getStringRef() != "kir.transpose" || !use->hasOneUse())
      continue;
    auto *consumer = *use->getUsers().begin();
    if (consumer->getName().getStringRef() == "kir.tensor_contract" &&
        consumer != moment->product && consumer->getOperand(1) == use->getResult(0))
      return true;
  }
  return false;
}

// Distinguish a disjoint value bank from a key panel that is used again
// as a value. All other panels must die at a direct score product. The
// evidence is the summary's use graph, independent of the score algebra.
static bool separateMemberProducts(const SegmentReduction &stream) {
  if (stream.indexed || stream.products < 3 || stream.vectorFields != 1)
    return false;
  auto moment = shared::NormalizedMoment::match(stream);
  if (!moment)
    return false;
  auto &body = stream.fold->getRegion(0).front();
  if (stream.inputs.size() != body.getNumArguments())
    return false;
  bool value = false;
  llvm::SmallPtrSet<Operation *, 4> rowProducts, keyProducts;
  for (auto [arg, input] : llvm::zip_equal(body.getArguments(), stream.inputs)) {
    bool row = input.role == shared::SegmentInput::Rows;
    if (!row && input.role != shared::SegmentInput::Members)
      continue;
    if (!arg.hasOneUse())
      return false;
    auto *op = *arg.getUsers().begin();
    if (op == moment->product) {
      if (row || op->getOperand(1) != arg || input.payload != stream.valueWidth)
        return false;
      value = true;
      continue;
    }
    Value panel = arg;
    if (!row) {
      if (op->getName().getStringRef() != "kir.transpose" || !op->hasOneUse())
        return false;
      panel = op->getResult(0);
      op = *op->getUsers().begin();
    }
    if (op == moment->product || op->getName().getStringRef() != "kir.tensor_contract" ||
        op->getOperand(row ? 0 : 1) != panel)
      return false;
    (row ? rowProducts : keyProducts).insert(op);
  }
  return value && rowProducts.size() + 1 == stream.products && rowProducts == keyProducts;
}

bool denseSegmentView(func::FuncOp fn, Value base, const CallFacts &facts) {
  auto arg = dyn_cast<BlockArgument>(base);
  if (!arg || arg.getOwner() != &fn.front() || fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
    return false;
  auto *shape = facts.shapeOf(base);
  if (!shape || arg.getArgNumber() >= facts.arguments.size())
    return false;
  auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
  auto *strides = desc ? desc->getArray("strides") : nullptr;
  if (!strides || strides->size() != shape->size())
    return false;
  int64_t stride = 1;
  for (size_t i = shape->size(); i-- > 0;) {
    auto n = (*shape)[i].getAsInteger().value_or(0);
    if (n <= 0 || (n != 1 && (*strides)[i].getAsInteger() != stride) ||
        __builtin_mul_overflow(stride, n, &stride))
      return false;
  }
  return true;
}

std::optional<SegmentFootprint> segmentFootprint(
    const SegmentReduction &stream, SegmentTile tile, const TargetProfile &profile) {
  auto *machine = profile.services.get<OwnerMachine>();
  if (!machine || !stream.hasMatrixInput() || stream.elementBits != 16 ||
      stream.products < 2 || stream.vectorFields != 1)
    return {};
  if (stream.products > 2) {
    // Multiple score products may have different contraction depths. A
    // member panel reused as a payload stays live, but is read only once.
    // Retain all operand layouts unless the summary proves that key and
    // value reads have distinct lifetimes.
    int64_t queries = 0, members = 0;
    unsigned projections = 0;
    for (const auto &input : stream.inputs) {
      if (input.role == shared::SegmentInput::Rows) {
        ++projections;
        queries += input.payload;
      } else if (input.role == shared::SegmentInput::Members)
        members += input.payload;
    }
    if (projections + 1 != stream.products || !members)
      return {};
    int64_t operands = (tile.rows * queries + tile.members * members) / 2;
    int64_t scores = tile.rows * tile.members;
    int64_t output = tile.rows * stream.valueWidth;
    int64_t carry = output + tile.rows * (stream.initial.size() - 1);
    if (separateMemberProducts(stream)) {
      // The payload is loaded on first use after the score reductions.
      // Retain every score and their combined result while forming the
      // logits. No reassociation or dot-accumulator fusion is assumed.
      bool staged = machine->operandGroupRows > 0 && tile.rows % machine->operandGroupRows == 0;
      int64_t q = tile.rows * queries / 2;
      int64_t v = tile.members * stream.valueWidth / 2;
      int64_t k = operands - q - v;
      int64_t retained = staged ? 0 : q;
      return SegmentFootprint{carry + retained + k + (projections + 1) * scores,
                              carry + retained + 2 * scores,
                              carry + retained + scores / 2 + v + output, 4 * operands};
    }
    // A transposed score operand can require a different register
    // layout from the later direct payload. Charge the layout at the
    // product boundary, while keeping a single global transfer.
    bool reused = sharedMemberPayload(stream);
    int64_t layout = 0;
    if (profile.features.count("shared-product-layout") && reused) {
      // A transposed score presents members on the hardware M axis.
      // Its issued fragment covers the entire operand group even when
      // fewer logical rows were read. The second layout can be narrower.
      auto issued = std::max(tile.members, machine->operandGroupRows);
      layout = issued * stream.valueWidth / 2;
    }
    // The layout conversion can overlap all invariant queries and
    // two views of the same member panel. It consumes shared memory,
    // while still issuing only one global load for the panel.
    int64_t conversion = 0;
    if (reused && profile.features.count("transposed-member-staging"))
      conversion = 2 * (tile.rows * queries + 2 * tile.members * stream.valueWidth);
    return SegmentFootprint{carry + operands + (projections + 1) * scores,
                            carry + operands + 2 * scores,
                            carry + operands + scores / 2 + output + layout,
                            4 * operands, conversion};
  }
  // Do not use the three-panel lifetime bound for additional operands.
  SmallVector<int64_t, 2> depths;
  unsigned queries = 0;
  for (const auto &input : stream.inputs) {
    if (input.role == shared::SegmentInput::Rows)
      ++queries;
    if (input.role == shared::SegmentInput::Members)
      depths.push_back(input.payload);
  }
  if (queries != 1 || depths.size() != 2 ||
      !llvm::is_contained(depths, stream.featureWidth) ||
      depths[0] + depths[1] != stream.featureWidth + stream.valueWidth)
    return {};
  int64_t q = tile.rows * stream.featureWidth / 2;
  int64_t k = tile.members * stream.featureWidth / 2;
  int64_t v = tile.members * stream.valueWidth / 2;
  int64_t score = tile.rows * tile.members;
  int64_t output = tile.rows * stream.valueWidth;
  int64_t carry = output + tile.rows * (stream.initial.size() - 1);
  // A row operand group can keep its invariant panel in the operand
  // staging area across products. Otherwise budget it in registers too.
  bool staged = machine->operandGroupRows > 0 && tile.rows % machine->operandGroupRows == 0;
  int64_t retained = staged ? 0 : q;
  // K dies after the first product. FP32 scores can overlap FP32 weights
  // until the reductions finish. Only narrow weights enter the second
  // product. Reserve a separate result there even for a guarded update.
  return SegmentFootprint{carry + q + k + score,
                          carry + retained + 2 * score,
                          carry + retained + score / 2 + v + output,
                          4 * (q + k + v)};
}

static uint64_t fragmentLimit(const SegmentReduction &stream, const RowCapacity &rows) {
  return rows.maxExpandedReductionLanes / std::max<unsigned>(8, stream.reductions);
}

// Scalar record folds can publish a pointwise image of the same row. In
// that case a single segment saves a second sweep. Unlike a matrix panel,
// the persistent state is just the record: a succession of reductions
// does not retain one copy of every lane per field.
static bool fitsResidentSegment(const SegmentReduction &stream,
                                const TargetProfile &profile,
                                const CallFacts &facts, double registerWords) {
  auto fn = stream.function;
  if (!stream.rowCoordinate || stream.indexed || !stream.members ||
      !profile.features.count("resident-row-reduction") ||
      fn->hasAttr("kir.strict_numerics") || !llvm::isPowerOf2_64(stream.members) ||
      stream.stores.empty() || stream.vectorFields || stream.elementBits > 32)
    return false;
  auto dst = stream.stores.back()->getOperand(0);
  auto type = cast<MemRefType>(dst.getType());
  if (type.getRank() != 2 || type.getElementTypeBitWidth() > 32 ||
      !denseSegmentView(fn, dst, facts))
    return false;
  // Reserve one expanded word for each input and a second live image
  // for its local computation. Coordinates can be rematerialized. The
  // provider must supply a wide launch even for a single resident CTA.
  unsigned inputs = 0;
  for (const auto &input : stream.inputs) {
    if (input.role != shared::SegmentInput::Members)
      continue;
    auto *op = input.value.getDefiningOp();
    while (op && op->getName().getStringRef() == "kir.map")
      op = op->getOperand(0).getDefiningOp();
    if (!op || op->getName().getStringRef() != "kir.view_load" ||
        !denseSegmentView(fn, op->getOperand(0), facts))
      return false;
    ++inputs;
  }
  return inputs && stream.members <= registerWords / (inputs + 1);
}

SmallVector<SegmentTile> legalSegmentTiles(const SegmentReduction &stream,
                                           const TargetProfile &profile) {
  SmallVector<SegmentTile> result;
  auto *machine = profile.services.get<OwnerMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (!machine || !facts || !profile.features.count("register-segments"))
    return result;
  int64_t width = facts->segmentWidth;
  auto *file = profile.services.facts.find("register_file");
  double registerWords = file ? file->value.getAsNumber().value_or(0) : 0;
  auto eligible = [&](int64_t step) {
    if (stream.indexed)
      return !width || step == width;
    if (width)
      return step == width || (width >= stream.members &&
                               step == int64_t(llvm::PowerOf2Ceil(stream.members)));
    return step <= std::max<int64_t>(16, llvm::PowerOf2Ceil(stream.members));
  };
  if (!stream.hasMatrixInput()) {
    auto *rows = profile.services.get<RowCapacity>();
    if (!rows)
      return result;
    // Register fragments use the collective expansion budget, independent
    // of rectangular memory transfers offered by the pointwise row path.
    int64_t maxSpan = fragmentLimit(stream, *rows);
    for (int64_t span = 16; span <= maxSpan; span *= 2)
      if (eligible(span) && (width || span >= 1024 || span >= stream.members))
        result.push_back({1, span});
    if (stream.members > maxSpan && eligible(stream.members) &&
        fitsResidentSegment(stream, profile, *facts, registerWords))
      result.push_back({1, stream.members});
    return result;
  }
  auto matrix = profile.services.get<MatrixTarget>();
  if (!matrix || !matrix->smMmaOpsPerNs || stream.elementBits != 16 ||
      !llvm::isPowerOf2_64(stream.featureWidth) || !llvm::isPowerOf2_64(stream.valueWidth) ||
      stream.featureWidth < 16 || stream.valueWidth < 16)
    return result;
  for (const auto &input : stream.inputs)
    if ((input.role == shared::SegmentInput::Rows ||
         input.role == shared::SegmentInput::Members) &&
        (input.payload < 16 || !llvm::isPowerOf2_64(input.payload)))
      return result;
  bool staging = profile.features.count("transposed-member-staging") &&
                 sharedMemberPayload(stream);
  bool sharedLayout = profile.features.count("shared-product-layout") &&
                      matrix->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular &&
                      sharedMemberPayload(stream);
  int64_t retainedColumns = 0;
  if (sharedLayout)
    for (const auto &input : stream.inputs)
      if (input.role == shared::SegmentInput::Rows)
        retainedColumns += input.payload;
  for (int64_t rows : {16, 32, 64, 128}) {
    if (rows > std::max<int64_t>(16, llvm::PowerOf2Ceil(stream.rows)))
      continue;
    for (int64_t span : {16, 32, 64, 128}) {
      FoldIssueUsage usage{std::max(stream.featureWidth, stream.valueWidth),
                           int64_t(stream.elementBits), int64_t(stream.vectorFields), false};
      if (!eligible(span))
        continue;
      int64_t words = rows * (stream.valueWidth * stream.vectorFields +
                               stream.initial.size() - stream.vectorFields);
      // Invariant query panels and loop-carried state compete for the
      // owner reserve, even before staging the next score operand.
      if (sharedLayout && machine->residentRegisters &&
          words + rows * retainedColumns / 2 > machine->residentRegisters)
        continue;
      // The ordinary issue cap targets multiple resident programs. A
      // single resident program must instead fit the physical register
      // file, including the original reserve for indices and predicates.
      bool ordinary = pairedFoldIssueFits(*machine, rows, span, usage) &&
                      (!machine->contributionLimit ||
                       words + rows * span <= machine->contributionLimit);
      // The ordinary issue estimate assumes separate key and value panels.
      // A shared member needs just one transfer, including when its two
      // register layouts overlap. Keep staging for scores and weights.
      bool reuse = sharedLayout && rows <= machine->warpSize &&
                   span > machine->warpSize && stream.valueWidth > machine->residentElements;
      if (stream.products > 2 && stream.completeMembers && !ordinary && !reuse)
        continue;
      if (!ordinary || sharedLayout || staging || (stream.products > 2 && stream.completeMembers)) {
        auto live = segmentFootprint(stream, {rows, span}, profile);
        auto extra = reuse && !ordinary ? 8 * rows * span : 0;
        if (!live || registerWords <= 0 || live->staging() + extra > machine->panelBytes ||
            live->peak() > registerWords * 7 / 8)
          continue;
      }
      result.push_back({rows, span});
    }
  }
  return result;
}

namespace {
constexpr StringLiteral domain = "block.segment_domain";
constexpr StringLiteral schedule = "block.segment_tile";

struct FormSegments : PassWrapper<FormSegments, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormSegments)
  const TargetProfile *target;
  explicit FormSegments(const TargetProfile &p) : target(&p) {}
  void runOnOperation() override {
    auto fn = getOperation();
    auto *facts = target->services.get<CallFacts>();
    if (!facts || !fn->hasAttr("kir.structured"))
      return;
    if (formCarryTiles(fn, *target, *facts) || !target->features.count("register-segments"))
      return;
    bool hasFold = fn.walk([](Operation *op) {
      return op->getName().getStringRef() == "kir.region_fold"
                 ? WalkResult::interrupt() : WalkResult::advance();
    }).wasInterrupted();
    if (!hasFold)
      return;
    if (failed(kir::specializeShapes(fn, facts)))
      return signalPassFailure();
    auto stream = analyzeSegmentDomain(fn, *facts);
    if (!stream || legalSegmentTiles(*stream, *target).empty())
      return;
    fn->setAttr(domain, Builder(fn.getContext()).getDenseI64ArrayAttr(
        {stream->rows, stream->members, stream->featureWidth, stream->valueWidth}));
  }
};

// Keeping this proof as a separate contribution lets the same legal
// partition run with a full traversal as a control.
struct BoundSegments : PassWrapper<BoundSegments, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BoundSegments)
  const TargetProfile *target;
  explicit BoundSegments(const TargetProfile &p) : target(&p) {}
  void runOnOperation() override {
    auto fn = getOperation();
    auto *facts = target->services.get<CallFacts>();
    if (!facts || !fn->hasAttr(domain))
      return;
    auto stream = analyzeSegmentDomain(fn, *facts);
    if (stream && stream->hasIdentitySuffix())
      fn->setAttr("block.identity_suffix", UnitAttr::get(fn.getContext()));
  }
};

struct JoinMoments : PassWrapper<JoinMoments, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(JoinMoments)
  const TargetProfile *target;
  explicit JoinMoments(const TargetProfile &p) : target(&p) {}
  void runOnOperation() override {
    auto fn = getOperation();
    auto *facts = target->services.get<CallFacts>();
    if (!facts || !fn->hasAttr(domain))
      return;
    auto stream = analyzeSegmentDomain(fn, *facts);
    if (stream && shared::NormalizedMoment::match(*stream))
      fn->setAttr("block.merged_reference", UnitAttr::get(fn.getContext()));
  }
};

struct SegmentPolicy : PassWrapper<SegmentPolicy, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SegmentPolicy)
  StringRef attribute;
  explicit SegmentPolicy(StringRef attribute) : attribute(attribute) {}
  void runOnOperation() override {
    auto fn = getOperation();
    auto shape = fn->getAttrOfType<DenseI64ArrayAttr>(domain);
    // Scalar row summaries have no matrix feature width.
    if (shape && (shape[2] > 0 || attribute == "block.narrow_extrema"))
      fn->setAttr(attribute, UnitAttr::get(fn.getContext()));
  }
};

std::optional<SegmentTile> decode(Attribute value) {
  auto shape = dyn_cast_or_null<DenseI64ArrayAttr>(value);
  if (!shape || shape.size() != 2)
    return {};
  return SegmentTile{shape[0], shape[1]};
}

std::optional<SegmentReduction> getStream(Operation *op, const TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  if (!facts || !isa<func::FuncOp>(op))
    return {};
  return analyzeSegmentDomain(cast<func::FuncOp>(op), *facts);
}

// Sweep rows together across independent owners only while the member
// views can stay in cache. A complete exchange with a dense group of
// owners needs both projected views plus one wave of input/output rows.
// The physical view extents already account for proven quotient maps.
struct PrefixSweep {
  int64_t owners, width, sharing;
};

enum class Sweep { Staged, Replicated, Balance };

std::optional<PrefixSweep> cacheSweep(const SegmentReduction &stream, SegmentTile tile,
                                      const TargetProfile &profile, Sweep kind = Sweep::Staged) {
  auto *machine = profile.services.get<OwnerMachine>();
  auto *matrix = profile.services.get<MatrixTarget>();
  auto *facts = profile.services.get<CallFacts>();
  if (!machine || !matrix || !facts)
    return {};
  int64_t group = kind == Sweep::Staged ? machine->operandGroupRows : machine->warpSize;
  if (group <= 0 ||
      matrix->l2CacheBytes <= 0 || facts->participants <= 0 ||
      tile.rows % group || (kind == Sweep::Replicated && tile.rows % tile.members) ||
      (kind == Sweep::Staged && tile.rows != tile.members) ||
      stream.indexed || !stream.hasMatrixInput() || stream.outer.empty() ||
      stream.rows <= tile.rows || stream.members < stream.rows ||
      stream.stores.empty() ||
      (kind == Sweep::Staged && (stream.stores.size() != 1 || stream.initial.size() != 4)) ||
      !segmentFootprint(stream, tile, profile))
    return {};
  int64_t owners = 1;
  for (auto n : stream.outer)
    if (n <= 0 || __builtin_mul_overflow(owners, n, &owners))
      return {};
  double blocks = double(owners) * llvm::divideCeil(stream.rows, tile.rows);
  if (owners <= 1 || blocks <= facts->participants ||
      (kind == Sweep::Balance && blocks > 2. * facts->participants))
    return {};

  // A padded or projected source may touch more cache lines than its
  // logical size suggests. Keep its original traversal.
  auto dense = [&](Value base) { return denseSegmentView(stream.function, base, *facts); };
  // A vector output and any companion row observables share the same
  // query owners. Charge the bound views, independently of field order
  // and element width. A non-dense projection invalidates this estimate.
  double outputBytes = 0;
  for (Operation *store : stream.stores) {
    auto view = store->getOperand(0);
    if (!dense(view))
      return {};
    auto bytes = facts->viewBytes(view);
    if (bytes <= 0)
      return {};
    outputBytes += bytes;
  }
  int64_t sharing = 0;
  double views = 0;
  for (const auto &input : stream.inputs) {
    if (input.role != shared::SegmentInput::Members && input.role != shared::SegmentInput::Rows)
      continue;
    auto base = input.value.getDefiningOp()->getOperand(0);
    if (!dense(base))
      return {};
    if (input.role == shared::SegmentInput::Rows)
      continue;
    // A band must not split a set of owners using the same physical
    // view. Only an innermost quotient makes those sets contiguous.
    if (input.groups.size() != stream.outer.size() ||
        llvm::any_of(ArrayRef<int64_t>(input.groups).drop_back(),
                     [](int64_t n) { return n != 1; }) ||
        (sharing && sharing != input.groups.back()))
      return {};
    sharing = input.groups.back();
    views += facts->viewBytes(base);
  }
  if (!sharing || owners % sharing || views <= 0)
    return {};
  double rowBytes = double(stream.featureWidth) * stream.elementBits / 8 +
                    outputBytes / (double(owners) * stream.rows);
  double available = matrix->l2CacheBytes - rowBytes * tile.rows * facts->participants;
  int64_t width = owners;
  while (views > available && width % 2 == 0 && (width / 2) % sharing == 0) {
    width /= 2;
    views /= 2;
  }
  if (width < 2 || views > available)
    return {};
  return PrefixSweep{owners, width, sharing};
}
} // namespace

void registerSegments(Pipeline &pipeline) {
  pipeline.contributions.push_back({
      "segment-tiles", "block@segments",
      [](OpPassManager &pm, const TargetProfile &target) {
        pm.addNestedPass<func::FuncOp>(std::make_unique<FormSegments>(target));
        return llvm::Error::success();
      }});
  pipeline.contributions.push_back({
      "bound-segments", "block@segments",
      [](OpPassManager &pm, const TargetProfile &profile) {
        pm.addNestedPass<func::FuncOp>(std::make_unique<BoundSegments>(profile));
        return llvm::Error::success();
      }, {pipeline.qualify("segment-tiles")}});
  pipeline.contributions.push_back({
      "joint-moment", "block@segments",
      [](OpPassManager &pm, const TargetProfile &profile) {
        pm.addNestedPass<func::FuncOp>(std::make_unique<JoinMoments>(profile));
        return llvm::Error::success();
      }, {pipeline.qualify("segment-tiles")}});
  auto policy = [&](StringRef name, StringRef attribute, bool enabled = true) {
    pipeline.contributions.push_back({
        name.str(), "block@segments",
        [attribute](OpPassManager &pm, const TargetProfile &) {
          pm.addNestedPass<func::FuncOp>(std::make_unique<SegmentPolicy>(attribute));
          return llvm::Error::success();
        }, {pipeline.qualify("segment-tiles")}, {}, enabled});
  };
  policy("fold-segment-validity", "block.fold_segment_validity");
  policy("segment-reciprocal", "block.segment_reciprocal");
  policy("segment-transfers", "block.segment_transfers");
  policy("segment-pipeline", "block.segment_pipeline");
  policy("parallel-segments", "block.parallel_segments");
  policy("narrow-extrema", "block.narrow_extrema", false);
  policy("segment-outer-fast", "block.segment_outer_fast", false);
  policy("segment-longest-first", "block.segment_longest_first", false);
  policy("segment-score-lookahead", "block.segment_score_lookahead", false);
  policy("segment-cache-order", "block.segment_cache_order", false);
  policy("segment-cache-band", "block.segment_cache_band", false);
  policy("segment-late-mass", "block.segment_late_mass", false);
  policy("split-segment-product", "block.split_segment_product", false);
  DecisionFamily family;
  family.name = "segment-partition";
  family.applies = [](Operation *op) { return isa<func::FuncOp>(op) && op->hasAttr(domain); };
  family.read = [](Operation *op) { return op->getAttr(schedule); };
  family.write = [](Operation *op, Attribute value) {
    op->setAttr(schedule, value);
    return llvm::Error::success();
  };
  family.verify = [](Operation *op, Attribute value, const TargetProfile &target) -> llvm::Error {
    auto stream = getStream(op, target);
    auto tile = decode(value);
    if (!stream || !tile || !llvm::is_contained(legalSegmentTiles(*stream, target), *tile))
      return llvm::createStringError("segment tile violates shape or resource constraints");
    return llvm::Error::success();
  };
  family.verifyCandidate = [](Operation *, const StructuralCandidate &candidate,
                              const TargetProfile &) -> llvm::Error {
    auto tile = decode(candidate.value);
    if (!tile || tile->str() != candidate.id || candidate.topology != "persistent-row")
      return llvm::createStringError("inconsistent segment schedule");
    return llvm::Error::success();
  };
  pipeline.families.push_back({std::move(family), "block@segments", "block@segments"});
  auto id = pipeline.qualify("segment-partition");
  Strategy strategy;
  strategy.name = "resident-segments";
  strategy.family = id;
  strategy.enumerate = [](Operation *op, const TargetProfile &profile, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    auto stream = getStream(op, profile);
    if (!stream)
      return llvm::createStringError("expected verified segment domain");
    std::vector<StructuralCandidate> candidates;
    for (auto tile : legalSegmentTiles(*stream, profile))
      candidates.push_back({tile.str(), "persistent-row",
          Builder(op->getContext()).getDenseI64ArrayAttr({tile.rows, tile.members}),
          {"disjoint-outputs", "contiguous-segments", "ordered-combine"}, {}});
    return candidates;
  };
  pipeline.strategies.push_back(std::move(strategy));
  pipeline.costModels.push_back({"segment-traffic", id, "5", estimateSegments});
  pipeline.realizers.push_back({"map-segments", id, [](Operation *op, Attribute value,
      const TargetProfile &profile, RewriterBase &) -> llvm::Error {
    auto stream = getStream(op, profile);
    auto tile = decode(value);
    if (!stream || !tile)
      return llvm::createStringError("missing segment state or schedule");
    if (op->hasAttr("block.identity_suffix") && !stream->hasIdentitySuffix())
      return llvm::createStringError("unproved identity of excluded segment");
    // A warp-local product reads the panels repeatedly into registers.
    // If a full pair occupies more than half a register file, reserve
    // its staging area for ordinary pipelined loads. Reorder independent
    // owners only when the shared member views fit together in cache.
    auto *layout = profile.services.get<ReplicatedOperand>();
    auto *overrides = profile.services.get<OptimizationOverrides>();
    bool prescribed = overrides && llvm::any_of(
        ArrayRef<StringRef>{"segment-transfers", "segment-longest-first", "segment-outer-fast",
                            "segment-cache-order", "segment-cache-band"},
        [&](StringRef name) {
          return overrides->names.count(("levels/execution/block::" + name).str());
        });
    // Under descriptor staging distinct row owners can share a member
    // view in L2. Only switch traversal when the whole physical set fits
    // alongside the live query/output tiles. Explicit interventions must
    // never change a second, unspecified scheduling factor.
    bool explicitIssue = overrides && llvm::any_of(
        ArrayRef<StringRef>{"segment-late-mass", "segment-score-lookahead",
                            "segment-pipeline", "split-segment-product",
                            "bound-segments", "joint-moment"},
        [&](StringRef name) {
          return overrides->names.count(("levels/execution/block::" + name).str());
        });
    auto *staged = profile.services.get<StagedMatrixTransfer>();
    bool automatic = (staged && staged->chooseTransfers) || (layout && layout->chooseTransfers);
    bool prefix = !prescribed && !explicitIssue && !stream->indexed && stream->products == 2 &&
                  op->hasAttr("block.identity_suffix") && op->hasAttr("block.merged_reference") &&
                  op->hasAttr("block.segment_pipeline") && op->hasAttr("block.segment_transfers") &&
                  !op->hasAttr("kir.strict_numerics") && stream->inclusivePrefixTest();
    bool complete = stream->rows % tile->rows == 0 && stream->members % tile->members == 0;
    bool clipped = stream->band && complete &&
                   stream->band->extent >= std::max(tile->rows, tile->members);
    // If even the busiest row fits in the first grid wave, a wide
    // member strip and narrow payload can use direct loads without
    // serializing a descriptor transfer at the diagonal. A later grid
    // wave or a partial packet keeps the ordinary staged pipeline.
    if (automatic && prefix && !stream->band && complete &&
        tile->members > tile->rows && tile->members > stream->featureWidth &&
        tile->members > stream->valueWidth && stream->members > tile->members) {
      auto *facts = profile.services.get<CallFacts>();
      double blocks = stream->rows / tile->rows;
      for (int64_t n : stream->outer)
        blocks *= n;
      if (facts && blocks > 0 && blocks <= facts->participants)
        op->removeAttr("block.segment_transfers");
    }
    if (prefix && staged && (!stream->band || (clipped && staged->chooseTransfers)) &&
        stream->rows % tile->rows == 0 && op->hasAttr("block.segment_transfers")) {
      if (auto plan = cacheSweep(*stream, *tile, profile);
          plan && plan->sharing > 1 && plan->width == plan->owners) {
        Builder b(op->getContext());
        if (stream->band) {
          // Both edges of the interval need predication. Leave the
          // original row order intact and reuse cacheable packets.
          op->removeAttr("block.segment_transfers");
        } else if (staged->chooseTransfers) {
          // Adjacent workers consume the same member view, then advance
          // one row tile. Do not sweep unrelated views before reusing it.
          op->setAttr("block.segment_outer_width", b.getI64IntegerAttr(plan->sharing));
          op->setAttr("block.segment_longest_first", b.getUnitAttr());
        } else {
          op->setAttr("block.segment_outer_fast", b.getUnitAttr());
          op->setAttr("block.segment_longest_first", b.getUnitAttr());
          op->setAttr("block.segment_late_mass", b.getUnitAttr());
        }
      }
    }
    if (prefix && layout && layout->chooseTransfers && (!stream->band || clipped) &&
        op->hasAttr("block.segment_transfers") && !op->hasAttr("block.segment_outer_fast") &&
        !op->hasAttr("block.segment_longest_first") && !op->hasAttr("block.segment_cache_order") &&
        !op->hasAttr("block.segment_cache_band")) {
      auto live = segmentFootprint(*stream, *tile, profile);
      auto *file = profile.services.facts.find("register_file");
      auto capacity = file ? file->value.getAsNumber().value_or(0) : 0;
      if (live && capacity > 0 && 2 * live->peak() > capacity)
        if (auto plan = cacheSweep(*stream, *tile, profile, Sweep::Replicated);
            plan && (!stream->band || (plan->sharing > 1 && plan->width == plan->owners))) {
          op->removeAttr("block.segment_transfers");
          if (plan->sharing > 1 && plan->width == plan->owners) {
            Builder b(op->getContext());
            op->setAttr("block.segment_outer_fast", b.getUnitAttr());
            op->setAttr("block.segment_longest_first", b.getUnitAttr());
          }
        }
    }
    // With one full wave and at most one wave left, a late long prefix
    // can keep a whole launch waiting. Start the longest rows across all
    // independent views, so short rows fill the remaining slots. Preserve
    // the selected transfer path and the order within every reduction.
    if (prefix && !stream->band && !stream->rowCoordinate &&
        !op->hasAttr("block.segment_outer_fast") && !op->hasAttr("block.segment_outer_width"))
      if (auto plan = cacheSweep(*stream, *tile, profile, Sweep::Balance);
          plan && plan->sharing == 1 && plan->width == plan->owners) {
        Builder b(op->getContext());
        op->setAttr("block.segment_outer_fast", b.getUnitAttr());
        op->setAttr("block.segment_longest_first", b.getUnitAttr());
      }
    if (op->hasAttr("block.identity_suffix") && op->hasAttr("block.merged_reference") &&
        !op->hasAttr("kir.strict_numerics") && !op->hasAttr("block.segment_outer_fast") &&
        (op->hasAttr("block.segment_cache_order") || op->hasAttr("block.segment_cache_band")) &&
        stream->inclusivePrefixTest()) {
      if (auto plan = cacheSweep(*stream, *tile, profile)) {
        Builder b(op->getContext());
        if (op->hasAttr("block.segment_cache_order") && plan->sharing > 1 &&
            plan->width == plan->owners) {
          op->setAttr("block.segment_outer_fast", b.getUnitAttr());
          op->setAttr("block.segment_longest_first", b.getUnitAttr());
        } else if (op->hasAttr("block.segment_cache_band")) {
          op->setAttr("block.segment_outer_width", b.getI64IntegerAttr(plan->width));
        }
      }
    }
    auto *bounds = profile.services.get<RowCapacity>();
    bool resident = stream->rowCoordinate && bounds && tile->members == stream->members &&
                    uint64_t(tile->members) > fragmentLimit(*stream, *bounds);
    if (resident && !(overrides && overrides->disabled.count(
                        "levels/execution/block::narrow-extrema")))
      op->setAttr("block.narrow_extrema", UnitAttr::get(op->getContext()));
    if (auto e = materializeSegments(*stream, *tile, profile))
      return e;
    if (resident) {
      // A single scalar row contains no paired sweep. Select the existing
      // resident launch, and share pure subexpressions between the summary
      // and its pointwise publication while both are in the same scope.
      auto &program = cast<func::FuncOp>(op).front().front();
      program.removeAttr("block.pair_axis");
      program.setAttr("block.resident_row", UnitAttr::get(op->getContext()));
      IRRewriter rw(op->getContext());
      DominanceInfo dom(&program);
      eliminateCommonSubExpressions(rw, dom, &program);
    }
    op->removeAttr("block.identity_suffix");
    op->removeAttr("block.merged_reference");
    op->removeAttr("block.fold_segment_validity");
    op->removeAttr("block.segment_reciprocal");
    op->removeAttr("block.segment_transfers");
    op->removeAttr("block.segment_pipeline");
    op->removeAttr("block.parallel_segments");
    op->removeAttr("block.narrow_extrema");
    op->removeAttr("block.segment_outer_fast");
    op->removeAttr("block.segment_longest_first");
    op->removeAttr("block.segment_score_lookahead");
    op->removeAttr("block.segment_cache_order");
    op->removeAttr("block.segment_cache_band");
    op->removeAttr("block.segment_outer_width");
    op->removeAttr("block.segment_late_mass");
    op->removeAttr("block.split_segment_product");
    op->removeAttr(domain);
    op->removeAttr(schedule);
    return llvm::Error::success();
  }});
}
} // namespace intentdsl::block
