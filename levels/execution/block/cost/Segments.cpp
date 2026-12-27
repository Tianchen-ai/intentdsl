#include "intentdsl/levels/execution/block/ir/SegmentTiles.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include <cmath>

namespace intentdsl::block {
using namespace mlir;
using namespace compiler;

namespace {
// For tile i (one-based), the upper bound is min(i*M, K). M and N
// are powers of two. Sum ceil(min(i*M,K)/N) without iterating over K.
void meanPrefix(int64_t rowCount, int64_t memberCount, SegmentTile tile,
                double &rounds, double &members) {
  const auto [m, n] = tile;
  int64_t count = llvm::divideCeil(rowCount, m);
  int64_t full = std::min(count, memberCount / m);
  double blocks = count, tail = count - full;
  auto triangular = [](double n) { return n * (n + 1) / 2; };
  double steps;
  if (m >= n)
    steps = triangular(full) * (m / n);
  else {
    int64_t group = n / m;
    steps = triangular(full / group) * group + double(full % group) * (1 + full / group);
  }
  rounds = (steps + tail * rounds) / blocks;
  members = (triangular(full) * m + tail * memberCount) / blocks;
}
} // namespace

SegmentIntervals planSegmentIntervals(const shared::SegmentReduction &s, SegmentTile tile,
                                     const TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  auto *matrix = profile.services.get<MatrixTarget>();
  auto fn = s.function;
  if (!facts || !matrix || matrix->segmentPartialLaunch.empty() ||
      !fn->hasAttr("block.parallel_segments") || !fn->hasAttr("block.segment_pipeline") ||
      !fn->hasAttr("block.merged_reference") || fn->hasAttr("kir.strict_numerics") ||
      fn->hasAttr("block.identity_suffix") || fn->hasAttr("block.split_segment_product") ||
      s.indexed || s.band || !s.completeMembers || !s.hasMatrixInput() ||
      !s.vectorFields || s.elementBits != 16 || s.rows % tile.rows ||
      s.members % tile.members || !llvm::isPowerOf2_64(s.valueWidth))
    return {};
  // Only regroup adjacent complete summaries. The two passes reuse the
  // original combine, so neither commutativity nor a particular field
  // name is needed. The workspace only promises lossless f32 and i1.
  for (Value init : s.initial) {
    auto type = init.getDefiningOp()->getOperand(0).getType();
    if (!type.isF32() && !type.isInteger(1))
      return {};
  }
  int64_t groups = s.rows / tile.rows;
  for (int64_t d : s.outer) {
    if (d <= 0 || groups > INT32_MAX / d)
      return {};
    groups *= d;
  }
  // Keep long serial sweeps only when their row owners already fill the
  // device. Amortize each partial over at least eight matrix steps and
  // bound the cost of the final ordered merge by the local sweep length.
  int64_t rounds = s.members / tile.members;
  int64_t parts = 1;
  if (groups <= 0 || groups * 2 > facts->participants || rounds < 32)
    return {};
  while (groups * parts < facts->participants && parts < 16 &&
         rounds % (parts * 2) == 0 && rounds / (parts * 2) >= std::max<int64_t>(8, parts * 2))
    parts *= 2;
  if (parts == 1)
    return {};
  int64_t stride = s.initial.size() + int64_t(s.vectorFields) * (s.valueWidth - 1);
  if (stride <= 0 || groups > INT32_MAX / stride / parts / tile.rows)
    return {};
  int64_t words = groups * tile.rows * stride * parts;
  // An additional write and read per field must remain a small fraction
  // of the swept payload. Keep the exchange within the shared cache.
  if (matrix->l2CacheBytes <= 0 || words > matrix->l2CacheBytes / 8 ||
      8. * stride * parts * tile.rows > 0.5 * s.members * s.valueWidth * (s.elementBits / 8))
    return {};
  int64_t mergeRows = tile.rows;
  while (mergeRows > 1 && groups * (tile.rows / mergeRows) < facts->participants)
    mergeRows /= 2;
  return {parts, mergeRows, words, groups};
}

llvm::Expected<CostEstimate> estimateSegments(Operation *op,
                                             const StructuralCandidate &candidate,
                                             CostContext &ctx) {
  const auto &profile = ctx.target;
  auto *facts = profile.services.get<CallFacts>();
  auto stream = analyzeSegmentDomain(cast<func::FuncOp>(op), *facts);
  if (!stream)
    return llvm::createStringError("invalid segment cost domain");
  auto tile = cast<DenseI64ArrayAttr>(candidate.value);
  double rows = tile[0], span = tile[1];
  double outer = 1;
  for (auto d : stream->outer)
    outer *= d;
  double blocks = outer * std::ceil(stream->rows / rows);
  double partitions = stream->indexed ? stream->indexed->estimatedPartitions : 1;
  double members = std::ceil(stream->members / partitions);
  double rounds = std::ceil(members / span);
  double longest = 0;
  if (stream->band && op->hasAttr("block.identity_suffix") && stream->rows > span) {
    // Both tile extents are powers of two. At most ceil((w-1)/span)
    // complete or partial tiles precede the tile containing the first row.
    // The row tile touches ceil(rows/span) more, even for rows < span.
    double window = stream->band->extent;
    double extent = std::ceil((window - 1) / span) + std::ceil(rows / span);
    rounds = std::min(rounds, extent);
    members = std::min(members, rounds * span);
  } else if (!stream->band && !stream->indexed && stream->hasMatrixInput() &&
             stream->rows > 0 && stream->members > span && op->hasAttr("block.identity_suffix") &&
             stream->inclusivePrefixTest()) {
    meanPrefix(stream->rows, stream->members, {tile[0], tile[1]}, rounds, members);
    longest = std::ceil(std::min<double>(stream->rows, stream->members) / span);
  }
  double parallel = std::max<int64_t>(1, facts->participants);
  double waves = std::ceil(blocks / parallel);
  double utilization = blocks / (waves * parallel);
  double bytes = 0, queryDepth = 0, memberBytes = 0;
  // Indirect rows can still supply whole contiguous feature vectors.
  // Their addresses need not be consecutive across different rows.
  bool groupedAccess = stream->indexed && partitions > 1;
  bool contiguous = stream->hasMatrixInput() && (!stream->indexed || groupedAccess) &&
                    stream->rowReads.empty() && stream->ownerScalars.empty();
  for (auto &input : stream->inputs) {
    double elements = 0;
    if (input.role == shared::SegmentInput::Rows) {
      queryDepth += input.payload;
      elements = input.payload * rows;
    } else if (input.role == shared::SegmentInput::Members)
      elements = stream->hasMatrixInput() ? members * input.payload
                                         : stream->members * rows;
    if (elements > 0) {
      auto source = input.value;
      if (contiguous) {
        auto *def = source.getDefiningOp();
        contiguous = def && def->getNumOperands() &&
                     denseSegmentView(stream->function, def->getOperand(0), *facts);
        if (contiguous && groupedAccess) {
          auto *shape = facts->shapeOf(def->getOperand(0));
          contiguous = shape && !shape->empty() && shape->back().getAsInteger() == input.payload &&
                       input.payload * stream->elementBits >= 128 * 8;
        }
      }
      if (stream->rowCoordinate)
        while (auto *op = source.getDefiningOp()) {
          if (op->getName().getStringRef() != "kir.map") break;
          source = op->getOperand(0);
        }
      double traffic = elements * getElementTypeOrSelf(source).getIntOrFloatBitWidth() / 8;
      bytes += traffic;
      if (input.role == shared::SegmentInput::Members)
        memberBytes += traffic;
    }
  }
  for (auto value : stream->rowReads)
    bytes += rows * value.getType().getIntOrFloatBitWidth() / 8;
  for (const auto &read : stream->ownerScalars)
    bytes += read.value.getType().getIntOrFloatBitWidth() / 8;
  for (auto *op : stream->stores) {
    contiguous = contiguous && denseSegmentView(stream->function, op->getOperand(0), *facts);
    auto type = cast<MemRefType>(op->getOperand(0).getType());
    bool vector = stream->indexed ? cast<RankedTensorType>(op->getOperand(3).getType()).getRank() == 2
                                  : type.getRank() == stream->outer.size() + 2;
    double width = stream->rowCoordinate ? stream->members : stream->valueWidth;
    bytes += rows * (vector ? width : 1) * type.getElementTypeBitWidth() / 8;
    if (stream->rowCoordinate && vector && rounds > 1)
      bytes += rows * width * stream->elementBits / 8;
  }
  double ops = 2 * rows * span * (queryDepth + stream->valueWidth);
  double words = rows * (stream->vectorFields * stream->valueWidth +
                         stream->keys.size() - stream->vectorFields);
  // Calibration measures device-wide sustained traffic. Account for partial
  // waves and the serialized dependence between consecutive summaries.
  auto *bw = ctx.fact(contiguous ? "read_1_dram_bw" : "read_16_dram_bw", "B/ns");
  double bandwidth = bw ? bw->value.getAsNumber().value_or(0) : 0;
  if (!(bandwidth > 0))
    bandwidth = 8.0 * parallel;
  auto *matrix = profile.services.get<MatrixTarget>();
  double rate = matrix ? matrix->smMmaOpsPerNs : 0;
  double transfer = bytes * blocks / (bandwidth * utilization);
  // A full-row fold can forward the input to its final map. The usual
  // two images (input and local result) leave no headroom at the file
  // limit. Account for the extra words of wide coordinates shared by
  // both phases on targets which do not rematerialize them cheaply.
  // Estimate one write and reload per excess word. Keep this separate
  // from compulsory traffic and never use it as a legality condition.
  double excessBytes = 0, rowWords = 0;
  if (stream->rowCoordinate && !stream->hasMatrixInput() &&
      profile.features.count("materialized-wide-coordinates")) {
    int64_t images = 1, extraWords = 0;
    for (const auto &input : stream->inputs) {
      if (input.role == shared::SegmentInput::Members)
        ++images;
      if (input.role == shared::SegmentInput::MemberCoordinates &&
          getElementTypeOrSelf(input.value).isInteger(64) &&
          llvm::any_of(input.value.getUsers(), [&](Operation *user) {
            return user->getBlock() == stream->fold->getBlock() &&
                   stream->fold->isBeforeInBlock(user);
          }))
        ++extraWords;
    }
    if (extraWords) {
      if (auto *file = ctx.fact("register_file", "reg32")) {
        double available = file->value.getAsNumber().value_or(0);
        rowWords = rows * span * (images + extraWords);
        if (available > 0)
          excessBytes = 8 * blocks * rounds * std::max(0., rowWords - available);
        transfer += excessBytes / (bandwidth * utilization);
      }
    }
  }
  double compute = rate > 0 ? ops * rounds * waves / rate : 0;
  double combine = (rounds - 1) * waves * (8 + words / 64);
  double collectives = waves * rounds * stream->reductions * std::log2(span);
  CostEstimate cost;
  auto plan = planSegmentIntervals(*stream, {tile[0], tile[1]}, profile);
  double total = bytes * blocks, extra = 0, shared = 0, exposed = 0;
  if (plan.count > 1) {
    double partialWaves = std::ceil(blocks * plan.count / parallel);
    double mergeWaves = std::ceil(blocks * rows / (plan.mergeRows * parallel));
    double subtotal = rounds / plan.count;
    extra = plan.words * 8.0 + (plan.count - 1) * blocks * queryDepth * rows *
                                   stream->elementBits / 8.;
    utilization = blocks * plan.count / (parallel * partialWaves);
    // Adjacent CTAs enumerate the row tiles of one owner before the next
    // owner. Their member views have no row coordinate. Charge one DRAM
    // fill only when both live member panels and the workspace fit L2.
    double stepBytes = memberBytes / rounds;
    double active = std::min(blocks * plan.count, parallel);
    if (contiguous && 2 * active * stepBytes + 4. * plan.words <= matrix->l2CacheBytes)
      shared = memberBytes * (blocks - outer);
    // A register-fed engine cannot double-buffer the input panels when
    // they exceed half the CTA staging capacity. In that case the second
    // transfer is exposed on the critical path, even on a cache hit.
    auto *machine = profile.services.get<OwnerMachine>();
    if (machine && matrix->fragments.warps && 2 * stepBytes > machine->panelBytes)
      exposed = memberBytes * blocks;
    transfer = ((total - shared + exposed) / utilization + extra) / bandwidth;
    compute = rate > 0 ? ops * subtotal * partialWaves / rate : 0;
    combine = (subtotal - 1) * partialWaves * (8 + words / 64) +
              (plan.count - 1) * mergeWaves * (8 + words * plan.mergeRows / rows / 64);
    collectives = partialWaves * subtotal * stream->reductions * std::log2(span);
  }
  cost.scope = plan.count > 1 ? "program" : "kernel";
  cost.terms = {{"bytes", {total + extra, "B"}},
                {"arithmetic", {ops * blocks * rounds, "FLOP"}},
                {"live_state", {words, "words"}},
                {"segments", {rounds, "count"}},
                {"visited_members", {members, "count"}},
                {"panel_bandwidth", {bandwidth, "B/ns"}},
                {"blocks", {blocks, "count"}},
                {"wave_utilization", {utilization, "ratio"}},
                {"traffic", {transfer, "ns"}},
                {"matrix", {compute, "ns"}},
                {"carry", {combine, "ns"}},
                {"collectives", {collectives, "ns"}}};
  if (plan.count == 1 && longest > rounds)
    cost.terms["longest_prefix"] = {longest, "count"};
  if (rowWords) {
    cost.terms["row_panel_words"] = {rowWords, "words"};
    cost.terms["estimated_spill_bytes"] = {excessBytes, "B"};
  }
  if (plan.count > 1) {
    cost.terms["intervals"] = {double(plan.count), "count"};
    cost.terms["workspace"] = {4.0 * plan.words, "B"};
    cost.terms["extra_traffic"] = {extra, "B"};
    cost.terms["shared_member_bytes"] = {shared, "B"};
    cost.terms["unhidden_transfer"] = {exposed / (bandwidth * utilization), "ns"};
    cost.terms["merge_blocks"] = {blocks * rows / plan.mergeRows, "count"};
    cost.terms["partial_blocks"] = {blocks * plan.count, "count"};
  }
  if (auto live = segmentFootprint(*stream, {tile[0], tile[1]}, profile)) {
    if (groupedAccess) {
      cost.terms["estimated_partitions"] = {partitions, "count"};
      // A dependent lookup precedes both products. If two independent
      // double-buffered workers cannot reside together, expose one
      // worker's compute share instead of assuming perfect overlap.
      auto *machine = profile.services.get<OwnerMachine>();
      if (machine && machine->panelBytes > 0 && live->panelBytes > 0 && rounds > 1) {
        int64_t workers = machine->panelBytes / (2 * live->panelBytes);
        double dependency = std::min(transfer, compute) * (1 - 1 / rounds) *
                            (1 - std::min<int64_t>(workers, 2) / 2.);
        cost.terms["dependent_panel_time"] = {dependency, "ns"};
        combine += dependency;
      }
    }
    // These terms estimate allocation pressure, not elapsed time.
    // In particular, spilling fewer registers does not imply fewer
    // cycles when a reduction has to be issued in two passes.
    auto *layout = profile.services.get<ReplicatedOperand>();
    if (layout && stream->products == 2 && stream->featureWidth > 0 &&
        stream->featureWidth <= 256 && stream->valueWidth <= 256) {
      auto words = layout->words(tile[0], tile[1], stream->featureWidth, stream->valueWidth);
      cost.terms["warp_peak_words"] = {double(words.peak()), "words"};
      cost.terms["warp_rhs_words"] = {double(words.replicated), "words"};
      cost.terms["warp_limit_words"] = {double(layout->laneLimit), "words"};
    }
    cost.terms["score_live"] = {double(live->score), "words"};
    cost.terms["normalize_live"] = {double(live->normalize), "words"};
    cost.terms["accumulate_live"] = {double(live->accumulate), "words"};
    cost.terms["peak_live"] = {double(live->peak()), "words"};
    // A short launch with only one register-resident owner may expose
    // latency that a nearby grid with two resident owners can hide.
    // This is a register bound, not an assertion of actual occupancy.
    if (plan.count == 1 && live->peak() > 0) {
      if (auto *file = ctx.fact("register_file", "reg32")) {
        double available = file->value.getAsNumber().value_or(0);
        if (available > 0) {
          cost.terms["grid_waves"] = {waves, "count"};
          cost.terms["register_blocks"] = {std::floor(available / live->peak()), "count"};
        }
      }
    }
    cost.terms["operand_panels"] = {double(live->panelBytes), "B"};
    if (live->conversionBytes) {
      cost.terms["layout_conversion"] = {double(live->conversionBytes), "B"};
      cost.terms["peak_staging"] = {double(live->staging()), "B"};
    }
  }
  cost.timeNs = std::max(transfer, compute) + combine + collectives;
  // Distinct owners read the same dense member panels. Keep the cold
  // estimate for ranking, but do not screen out an alternative solely
  // because it requests more bytes from a cache-resident working set.
  // As in the ordered panel model the first read is charged to DRAM.
  if (plan.count == 1 && contiguous && !stream->indexed && !stream->band &&
      stream->products == 2 && matrix && matrix->l2CacheBytes > 0 && rounds > 1 &&
      profile.services.facts.find("read_1_reused_bw")) {
    double footprint = 0, membersOnce = 0;
    bool known = true;
    for (const auto &input : stream->inputs) {
      if (input.role != shared::SegmentInput::Members &&
          input.role != shared::SegmentInput::Rows)
        continue;
      auto volume = facts->viewBytes(input.value.getDefiningOp()->getOperand(0));
      known &= volume > 0;
      footprint += volume;
      if (input.role == shared::SegmentInput::Members)
        membersOnce += volume;
    }
    for (auto *store : stream->stores) {
      auto volume = facts->viewBytes(store->getOperand(0));
      known &= volume > 0;
      footprint += volume;
    }
    double repeated = memberBytes * blocks - membersOnce;
    if (known && membersOnce > 0 && footprint <= matrix->l2CacheBytes &&
        repeated > 0 && repeated < total) {
      auto *reuse = ctx.fact("read_1_reused_bw", "B/ns");
      double rate = reuse ? reuse->value.getAsNumber().value_or(0) : 0;
      if (rate > bandwidth) {
        double cached = ((total - repeated) / bandwidth + repeated / rate) / utilization;
        cost.terms["resident_panel_ns"] =
            {std::max(cached, compute) + combine + collectives, "ns"};
      }
    }
  }
  cost.bottleneck = transfer >= compute ? "memory" : "matrix";
  return cost;
}
} // namespace intentdsl::block
