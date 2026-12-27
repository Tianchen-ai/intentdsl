#include "../analysis/Fragments.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/MatrixTransferLayout.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OrderedPanel.h"
#include "intentdsl/levels/execution/block/ir/SegmentWorkers.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include <numeric>
namespace intentdsl::block {
bool OrderedPanelIssue::fits(const MatrixTarget &target, const OwnerMachine &owner) const {
  if (!target.allowTensorMemory ||
      target.globalTransfer != MatrixTarget::GlobalTransfer::Rectangular)
    return false;
  const int64_t bytes = (rows + columns) * depth * operandBits / 8;
  const int64_t output = rows * columns, carry = output / 2;
  // At issue, budget two packed operand panels, extra register copies
  // across warps, the incoming narrow carry and a full FP32 accumulator.
  // Scaling can use two FP32 tiles but no longer consumes either operand.
  const int64_t duplicate = block_pipeline::duplicateFragmentWords(
      target, rows, columns, depth, operandBits, workerWarps);
  const int64_t issue = carry + output + 2 * (bytes / 4) + duplicate;
  const int64_t scale = carry + 2 * output;
  int64_t budget = owner.residentRegisters;
  if (workerWarps) {
    if (owner.parallelMembers <= 0 || owner.warpSize <= 0)
      return false;
    budget = budget * workerWarps * owner.warpSize / owner.parallelMembers;
  }
  return 2 * bytes <= owner.panelBytes && std::max(issue, scale) <= budget;
}

bool AtomicPanelIssue::fits(const MatrixTarget &target, const OwnerMachine &owner,
                            int64_t bits) const {
  if ((bits != 8 && bits != 16) || !target.allowTensorMemory ||
      target.globalTransfer != MatrixTarget::GlobalTransfer::Rectangular ||
      warps < 1 || occupancy < 1 || owner.warpSize < 1)
    return false;
  // There is no narrow carry across updates. Price the resident MMA
  // fragments (one packed pair plus replication), and the narrow store
  // after scaling. The input pipeline and output staging can reuse
  // storage since the store follows the last contraction. The target
  // supplies the issue depth and non-payload shared memory allowance.
  int64_t bytes = (rows + columns) * depthBytes;
  int64_t duplicate = block_pipeline::duplicateFragmentWords(
      target, rows, columns, depth(bits), bits, warps);
  int64_t tile = rows * columns;
  int64_t live = tile + std::max(tile / 2, bytes / 4 + duplicate);
  return occupancy * (std::max(stages * bytes, 2 * tile) + overheadBytes) <= owner.panelBytes &&
         live <= owner.residentRegisters && live <= 255 * warps * owner.warpSize;
}
} // namespace intentdsl::block

namespace intentdsl::block_pipeline {
using namespace intentdsl::compiler;
namespace {
// One simultaneous tile per SM. M is the fastest grid axis. A wave
// boundary inside a column requests that RHS panel again. One inside a
// batch can revisit at most one complete set of LHS panels. Every
// span/gcd(span, SMs)-th boundary is aligned and incurs no revisit.
double batchWaveBytes(int64_t batches, int64_t mTiles, int64_t nTiles,
                      int64_t sms, int64_t waves, double tm, double tn,
                      double depth) {
  auto splits = [&](int64_t span) {
    return waves - 1 - (waves - 1) / (span / std::gcd(span, sms));
  };
  double a = mTiles * (batches + double(splits(mTiles * nTiles)));
  double b = nTiles * double(batches) + splits(mTiles);
  return (std::min(a, double(batches) * mTiles * nTiles) * tm + b * tn) *
         2. * depth;
}

// Match exactly the direct rectangular transfers used for both panels and
// the word-valued publication. The cost pass runs before block.shape is
// attached, so obtain the same invocation strides from the bound arguments.
bool directRectangle(mlir::Value view, mlir::func::FuncOp fn, const CallFacts &facts,
                     int64_t rows, int64_t cols, int64_t tm, int64_t tn) {
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(view);
  auto type = mlir::dyn_cast<mlir::MemRefType>(view.getType());
  if (!type || type.getRank() != 2 || !arg || arg.getOwner() != &fn.front() ||
      fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
      fn.getArgAttr(arg.getArgNumber(), "kir.source") ||
      arg.getArgNumber() >= facts.arguments.size())
    return false;
  auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
  auto *strides = desc ? desc->getArray("strides") : nullptr;
  auto *shape = facts.shapeOf(view);
  return shape && shape->size() == 2 && (*shape)[0].getAsInteger() == rows &&
         (*shape)[1].getAsInteger() == cols && strides && strides->size() == 2 &&
         (*strides)[0].getAsInteger() == cols && (*strides)[1].getAsInteger() == 1 &&
         block::matrixDescriptorCompatible({rows, cols}, {cols, 1}, {tm, tn},
                                           type.getElementTypeBitWidth() / 8);
}

bool priceStagedProduct(mlir::Operation *domain, mlir::Operation *dot,
                        const kir::ContractionShape &s, llvm::ArrayRef<int64_t> tile,
                        const CallFacts &facts, CostContext &ctx, double jobs,
                        double requests, double panelBytes, double launch,
                        double read, double write, CostEstimate &cost) {
  auto *transfer = ctx.target.services.get<block::StagedMatrixTransfer>();
  auto *machine = ctx.target.services.get<block::OwnerMachine>();
  auto *target = ctx.target.services.get<block::MatrixTarget>();
  if (!transfer || transfer->overlap <= 0 || !transfer->stages || !machine ||
      !target || !target->allowTensorMemory ||
      target->globalTransfer != block::MatrixTarget::GlobalTransfer::Descriptor ||
      s.routed || s.grouped || s.batches != 1 || jobs <= 0 || facts.participants <= 0 ||
      machine->panelBytes <= 0 || machine->residentRegisters <= 0)
    return false;
  auto fn = domain->getParentOfType<mlir::func::FuncOp>();
  auto output = domain->getOperand(0);
  if (!mlir::cast<mlir::MemRefType>(output.getType()).getElementType().isSignlessInteger(32) ||
      dot->getAttrOfType<mlir::IntegerAttr>("lhs_k").getInt() != 1 ||
      dot->getAttrOfType<mlir::IntegerAttr>("rhs_k").getInt() != 0 ||
      !directRectangle(dot->getOperand(0), fn, facts, s.m, s.k, tile[0], tile[2]) ||
      !directRectangle(dot->getOperand(1), fn, facts, s.k, s.n, tile[2], tile[1]) ||
      !directRectangle(output, fn, facts, s.m, s.n, tile[0], tile[1]))
    return false;
  double unique = facts.viewBytes(dot->getOperand(0)) + facts.viewBytes(dot->getOperand(1));
  double writes = facts.viewBytes(output);
  if (unique + writes > target->l2CacheBytes)
    return false;
  // Two independent step sizes on the same high-reuse chain separate
  // iteration overhead from the component proportional to dot work.
  // A pointer load and a descriptor transfer have different pipelines.
  bool desc = block::amortizesMatrixDescriptor(s.k, tile);
  auto stepKey = desc ? "byte_panel_descriptor" : "byte_panel_pointer";
  auto opKey = desc ? "byte_product_descriptor" : "byte_product_pointer";
  auto &db = ctx.target.services.facts;
  if (!db.find(stepKey) || !db.find(opKey) || (desc && !db.find("read_1_reused_bw")))
    return false;
  auto stepNs = quantity(ctx, stepKey, "ns");
  auto opNs = quantity(ctx, opKey, "ns/op");
  if (!stepNs || !opNs || *stepNs <= 0 || *opNs <= 0)
    return false;
  double words = double(tile[0]) * tile[1];
  double perSm = jobs / facts.participants;
  double steps = std::ceil(perSm) * std::ceil(double(s.k) / tile[2]);
  double issue = steps * (*stepNs + 2. * words * tile[2] * *opNs);
  if (!desc) {
    // Without a staged store, retain the ordinary panel supply bound.
    double supply = (requests + steps * panelBytes * facts.participants) / read +
                    writes / write;
    cost.bottleneck = "direct integer matrix panels";
    cost.terms["matrix_issue_ns"] = {issue, "ns"};
    cost.terms["matrix_supply_ns"] = {supply, "ns"};
    cost.timeNs = launch + supply + issue;
    return true;
  }
  auto *row = block::findMatrixTile(domain, tile, ctx.target);
  auto stages = row ? transfer->stages(row->parameters(domain->getContext())) : 0;
  auto reuse = quantity(ctx, "read_1_reused_bw", "B/ns");
  if (!reuse || *reuse <= 0 || stages <= 0)
    return false;
  // The store reuses shared memory after the last read. The accumulator
  // stays live through the epilogue. These bounds estimate possible
  // overlap, not the allocation observed in a particular compiled image.
  double stage = std::max(stages * panelBytes, words * sizeof(int32_t));
  double limit = transfer->overlap;
  double slots = std::max(
      1., std::min({limit, std::floor(machine->panelBytes / stage),
                    std::floor(limit * machine->residentRegisters / words)}));
  double cold = (unique / read + writes / write) / std::min(1., perSm);
  double utilization = std::min(perSm, slots) / limit;
  double repeated = (requests - unique) / (*reuse * utilization);
  // As in the checked panel pipeline, credit overlap only on SMs
  // with an independent CTA able to advance the next read.
  double overlap = std::clamp(std::min(perSm, slots) - 1., 0., 1.);
  double hidden = overlap * std::min(repeated, issue);
  cost.bottleneck = "staged integer matrix panels";
  cost.terms["input_footprint"] = {unique, "B"};
  cost.terms["output_bytes"] = {writes, "B"};
  cost.terms["accumulator_words"] = {words, "reg32"};
  cost.terms["matrix_stage_bytes"] = {stage, "B"};
  cost.terms["matrix_resident_ctas"] = {slots, "count"};
  cost.terms["matrix_reuse_utilization"] = {utilization, "ratio"};
  cost.terms["matrix_cold_ns"] = {cold, "ns"};
  cost.terms["matrix_repeated_ns"] = {repeated, "ns"};
  cost.terms["matrix_issue_ns"] = {issue, "ns"};
  cost.terms["matrix_hidden_ns"] = {hidden, "ns"};
  cost.timeNs = launch + cold + issue + repeated - hidden;
  return true;
}
} // namespace

void matrixCost(Pipeline &u) {
  u.costModels.push_back(
      {"tile-supply", u.qualify("contraction"), "11",
        [](mlir::Operation *op, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto f = ctx.target.services.get<intentdsl::CallFacts>();
          auto shape = intentdsl::block::matrixShape(op, *f);
          if (!shape)
            return shape.takeError();
          auto tile = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          double tm = tile[0], tn = tile[1], tk = tile[2];
          bool records = false, nativeNarrow = false, batchPanels = false;
          int64_t lhsPacket = 8, rhsPacket = 8;
          mlir::Operation *byteDot = nullptr;
          unsigned contracts = 0;
          int64_t windowGroup = 0;
          bool windowMma = false, encodedWindow = false;
          bool simt = intentdsl::block::simtF32Contract(op, tk, *f);
          double recordBytes = 144.0, recordElems = 256.0;
          double outElemBytes = 2.0;
          int64_t minimumGrid = 0;
          if (auto omem = mlir::dyn_cast<mlir::MemRefType>(
                  op->getOperand(0).getType()))
            outElemBytes =
                llvm::divideCeil(omem.getElementTypeBitWidth(), 8u);
          const intentdsl::kir::QuantFormatSpec *qSpec = nullptr;
          for (mlir::Operation &o : op->getRegion(0).front()) {
            auto k = o.getName().stripDialect();
            if (k == "window_contract") {
              windowGroup = o.getAttrOfType<mlir::IntegerAttr>("head_group").getInt();
              encodedWindow = o.hasAttr("block.encoded_panel");
              auto elem = mlir::cast<mlir::MemRefType>(o.getOperand(0).getType())
                              .getElementType();
              windowMma = !intentdsl::kir::requiresSourceDot(&o, elem);
            }
            if (k == "contract") {
              ++contracts;
              if (auto minimum = o.getAttrOfType<mlir::IntegerAttr>("block.row_worker_min_grid"))
                minimumGrid = minimum.getInt();
              auto elem =
                  mlir::cast<mlir::ShapedType>(o.getOperand(0).getType())
                      .getElementType();
              if (elem.isSignlessInteger(8) &&
                  mlir::cast<mlir::ShapedType>(o.getOperand(1).getType())
                      .getElementType().isSignlessInteger(8))
                byteDot = &o;
              // This supply estimate assumes contiguous K-runs in both
              // operands. A K-strided RHS has a different transfer geometry.
              auto contiguousK = [&](unsigned slot, llvm::StringRef axis) {
                auto stride = f->axisStride(
                    &o, slot,
                    o.getAttrOfType<mlir::IntegerAttr>(axis).getInt());
                if (!stride) {
                  llvm::consumeError(stride.takeError());
                  return false;
                }
                return *stride == 1;
              };
              nativeNarrow = (elem.isF16() || elem.isBF16()) &&
                             !intentdsl::kir::requiresSourceDot(&o, elem) &&
                             contiguousK(shape->lhs, "lhs_k") &&
                             contiguousK(shape->rhs, "rhs_k");
              if (nativeNarrow && shape->batches == 1 && !shape->grouped && !shape->routed) {
                // Even with unit K stride, the next row need not start
                // on a 16-byte boundary. Measure the physical pitch: a
                // padded view can retain full packets at an odd logical K.
                auto packet = [&](unsigned slot, llvm::StringRef axis) -> int64_t {
                  auto *arg = slot < f->arguments.size() ? f->arguments[slot].getAsObject() : nullptr;
                  auto *strides = arg ? arg->getArray("strides") : nullptr;
                  auto k = o.getAttrOfType<mlir::IntegerAttr>(axis).getInt();
                  if (!strides || strides->size() != 2 || k < 0 || k > 1)
                    return 8;
                  auto pitch = (*strides)[1 - k].getAsInteger().value_or(0);
                  return std::gcd(pitch % 8, int64_t(8));
                };
                lhsPacket = packet(shape->lhs, "lhs_k");
                rhsPacket = packet(shape->rhs, "rhs_k");
              }
              // A direct unbatched matrix has the same wave boundary
              // reuse as one plane of a batched product. A broadcast,
              // transpose or indexed projection has different traffic.
              auto *target = ctx.target.services.get<block::MatrixTarget>();
              // A short grid also has a single stream submission. Its
              // operands can be revisited at the cache rate if the whole
              // footprint fits, even on an exit without a wide TMA policy.
              bool resident = target && target->l2CacheBytes > 0 &&
                              2. * shape->k * (double(shape->m) + shape->n) +
                                      outElemBytes * shape->m * shape->n <= target->l2CacheBytes;
              bool wave = target && target->denseWaveElements > 0 &&
                          double(shape->m) * shape->n >=
                              double(f->participants) * target->denseWaveElements;
              bool plane = shape->batches == 1 && !shape->grouped && (wave || resident);
              batchPanels = (shape->batches > 1 || plane) &&
                            block::directHalfPanels(o, *f, plane ? 2 : 3) &&
                            !intentdsl::kir::requiresSourceDot(&o, elem);
            }
            if (k == "q4k_dot") {
              records = true;
            } else if (k == "quant_contract") {
              qSpec = intentdsl::kir::quantFormatSpec(o);
              if (qSpec &&
                  qSpec->roleLayout == intentdsl::kir::QuantRoleLayout::RecordGemv) {
                records = true;
                recordBytes = qSpec->recordBytes;
                recordElems = qSpec->blockElements;
              }
            }
          }
          if (contracts != 1)
            byteDot = nullptr;
          auto mt = ctx.target.services.get<intentdsl::block::MatrixTarget>();
          auto bw = intentdsl::quantity(ctx, "read_1", "B/ns"),
               wbw = intentdsl::quantity(ctx, "write_1", "B/ns"),
               sbw = intentdsl::quantity(ctx, "read_1_shared_bw", "B/ns"),
               startup = intentdsl::quantity(ctx, "launch", "ns");
          double jobs = shape->batches * std::ceil(shape->m / tm) *
                        std::ceil(shape->n / tn);
          double launched = jobs, fullGrid = jobs;
          int64_t workers = intentdsl::block::segmentWorkers(
              shape->m, shape->n, shape->batches, tile[0], tile[1], minimumGrid);
          if (workers)
            launched = double(workers) * shape->batches * std::ceil(shape->n / tn);
          if (shape->routed && shape->m > 0 && shape->batches > 0) {
            // Estimate operations for offsets partitioning the array. Each
            // nonempty segment can add one partial tile. With arbitrary
            // overlapping intervals the full rectangle remains the bound.
            double rowTiles = std::min<double>(
                shape->m, std::ceil(shape->m / tm) +
                              std::min(shape->m, shape->batches) - 1);
            jobs = rowTiles * std::ceil(shape->n / tn);
          }
          double panels = records ? std::ceil(shape->k / recordElems)
                                  : std::ceil(shape->k / tk);
          double panelBytes =
              records ? (tm * recordBytes + recordElems * 4.0)
              : (qSpec && qSpec->roleLayout ==
                              intentdsl::kir::QuantRoleLayout::BlockScaledPair)
                  ? ((tm + tn) * tk * (qSpec->packBits / 8.0 +
                                       1.0 / std::max(1, qSpec->blockElements)))
                  : ((tm + tn) * tk * (simt ? sizeof(float) : byteDot ? 1. : 2.));
          if (shape->routed) {
            auto fn = op->getParentOfType<mlir::func::FuncOp>();
            auto bytes = [&](unsigned slot) {
              return mlir::cast<mlir::MemRefType>(fn.getArgument(slot).getType())
                         .getElementTypeBitWidth() / 8.;
            };
            panelBytes = (tm * bytes(shape->lhs) + tn * bytes(shape->rhs)) * tk;
          }
          double mBlocks = shape->batches * std::ceil(shape->m / tm);
          double read =
              records ? (panels * (shape->batches * shape->m * recordBytes +
                                   mBlocks * recordElems * 4.0))
                      : (jobs * panels * panelBytes);
          double waves =
              std::ceil(jobs / std::max<int64_t>(1, f->participants));
          CostEstimate e;
          e.scope = "full_call";
          e.bottleneck = "matrix tile supply";
          e.terms["operand_bytes"] = {read, "B"};
          e.terms["output_tiles"] = {jobs, "count"};
          e.terms["matrix_panel_waves"] = {waves * panels, "count"};
          // A panel has two issue operations even when widening K leaves the
          // number of operand bytes unchanged; record dots amortize activation
          // quantization collectives across tm rows per CTA panel.
          double issues = records ? 0.0 : (2 * waves * panels);
          e.terms["panel_load_issues"] = {issues, "count"};
          // Dense SIMT and byte dots advance their panels inside one CTA launch.
          // The calibrated stream synchronization is a host round trip.
          batchPanels = batchPanels && contracts == 1 && !shape->routed && !workers &&
                        jobs > 0 && jobs <= INT32_MAX && mt && mt->smMmaOpsPerNs > 0 &&
                        sbw && *sbw > 0 && f->participants > 0 && shape->k > 0 &&
                        ((shape->batches == 1 && mt->denseWaveElements > 0 && mt->allowTensorMemory) ||
                         2. * shape->k * (double(shape->m) + shape->n) <= mt->l2CacheBytes);
          auto sync = windowGroup || batchPanels || ((simt || byteDot) && !shape->routed)
                          ? std::nullopt
                          : intentdsl::quantity(ctx, "sync", "ns");
          double waveBytes =
              records ? (tm * recordBytes *
                             std::max<int64_t>(1, f->participants) +
                         recordElems * 4.0)
                      : (panelBytes * std::max<int64_t>(1, f->participants));
          if (bw && startup) {
            if (windowGroup) {
              // The verified projection reads two BF16 panels and two FP32
              // member vectors. Its endpoint load is once per output tile and
              // aliases the prefix. Do not charge a stream sync for a K step.
              double members = double(shape->batches) * shape->k;
              double vectors = 2. * sizeof(float) * shape->k;
              double endpoint = shape->k ? sizeof(float) : 0.;
              double unique = members * (2. * shape->m + 2. * shape->n / windowGroup +
                                         2. * sizeof(float));
              double requests = 2. * members * (shape->m * std::ceil(shape->n / tn) +
                                               shape->n * std::ceil(shape->m / tm)) +
                                jobs * (vectors + endpoint);
              auto row = intentdsl::block::findMatrixTile(op, tile.asArrayRef(), ctx.target);
              double requested = row ? std::max(1u, row->pipelineResidentCTAs) : 1;
              auto *pipeline = ctx.target.services.get<block::WindowDescriptorPipeline>();
              if (encodedWindow && windowMma && pipeline && row &&
                  shape->k > 0 && shape->k % tile[2] == 0 && pipeline->sharedPerSM > 0) {
                auto bytes = pipeline->sharedBytes(tile[0], tile[1], tile[2], outElemBytes,
                                                   row->parameters(op->getContext()));
                if (bytes > 0) {
                  requested = std::clamp<int64_t>(pipeline->sharedPerSM / bytes, 1,
                                                  pipeline->overlap);
                  e.terms["window_staged_bytes"] = {double(bytes), "B"};
                }
              }
              double residency = requested;
              auto owners = ctx.target.services.get<block::OwnerMachine>();
              if (windowMma && mt && mt->fragments.warps && owners &&
                  owners->residentRegisters > 0 && requested > 1.) {
                // The mapped panel remains FP32 until its explicit cast.
                // Account for the packed operands, mapped values, both
                // coefficient vectors and output fragment, plus duplicated
                // register operands. The occupancy request is an upper bound.
                auto extra = duplicateFragmentWords(*mt, tile[0], tile[1], tile[2]);
                double words = tm * tn + (tm + tn) * tk / 2. + tk * tn + 2. * tk + extra;
                residency = std::clamp(std::floor(2. * owners->residentRegisters / words),
                                       1., requested);
                e.terms["window_duplicate_words"] = {double(extra), "reg32"};
                e.terms["window_live_words"] = {words, "reg32"};
              }
              double sms = std::max<int64_t>(1, f->participants);
              double rounds = std::ceil(jobs / (sms * residency));
              // Independent resident CTAs can hide a panel dependency, not
              // increase memory bandwidth or reduce the number of MMA waves.
              // Compare the footprint floor with the longest chain of full
              // tile transfers at one SM's share of bandwidth. These bounds
              // overlap; neither is additive with the CTA request volume.
              double chain = rounds * (panels * (panelBytes + 2. * sizeof(float) * tk) +
                                       endpoint);
              double output = double(shape->batches) * shape->m * shape->n * outElemBytes;
              double mmaNs = windowMma && mt && mt->smMmaOpsPerNs > 0
                                 ? waves * 2. * tm * tn * tk * panels / mt->smMmaOpsPerNs
                                 : 0.;
              e.bottleneck = "mapped matrix panels";
              e.terms["operand_bytes"] = {requests, "B"};
              e.terms["input_footprint"] = {unique, "B"};
              e.terms["output_bytes"] = {output, "B"};
              e.terms["member_read_bytes"] = {jobs * (vectors + endpoint), "B"};
              e.terms["panel_load_issues"] = {waves * (4 * panels + (shape->k ? 1 : 0)), "count"};
              e.terms["pipeline_residency_hint"] = {requested, "count"};
              e.terms["window_resident_ctas"] = {residency, "count"};
              e.terms["serial_panel_bytes_per_sm"] = {chain, "B"};
              e.terms["wave_mma_ns"] = {mmaNs, "ns"};
              e.timeNs = *startup + output / wbw.value_or(*bw) +
                         std::max({unique / *bw, chain * sms / *bw, mmaNs});
            } else if (shape->routed) {
              // Rectangular launch slots beyond a segment's end execute its
              // offset guard, but never enter the dot-product loop.
              auto fn = op->getParentOfType<mlir::func::FuncOp>();
              double uniqueBytes = f->viewBytes(fn.getArgument(shape->lhs)) +
                                   f->viewBytes(fn.getArgument(shape->rhs));
              double outputBytes = f->viewBytes(fn.getArgument(shape->dst));
              double sharedBw = std::max(*bw, sbw.value_or(*bw));
              double dramNs = uniqueBytes / *bw + outputBytes / wbw.value_or(*bw);
              double panelNs = read / sharedBw;
              double ops = 2. * jobs * tm * tn * tk * panels;
              double active = std::max(1., std::min<double>(f->participants, jobs));
              double mmaNs = mt->smMmaOpsPerNs > 0 ? ops / (active * mt->smMmaOpsPerNs) : 0.;
              auto *row = block::findMatrixTile(op, tile.asArrayRef(), ctx.target);
              double resident = row ? std::max(1u, row->pipelineResidentCTAs) : 1.;
              // Additional CTAs can cover the latency of a dependent
              // route lookup. They cannot increase either bandwidth or
              // MMA throughput. Keep those floors unchanged.
              double rounds = std::ceil(jobs / (active * resident));
              double routeBytes = tm * sizeof(int32_t);
              double chainNs = rounds * active * (routeBytes + panels * panelBytes) / sharedBw;
              panelNs += jobs * routeBytes / sharedBw;
              e.terms["route_bytes"] = {jobs * routeBytes, "B"};
              e.terms["route_residency_hint"] = {resident, "count"};
              e.terms["route_dependent_rounds"] = {rounds, "count"};
              e.terms["launched_tiles"] = {launched, "count"};
              e.terms["active_tile_upper_bound"] = {fullGrid, "count"};
              e.terms["partition_tile_estimate"] = {jobs, "count"};
              e.terms["routed_matrix_ops"] = {ops, "count"};
              e.timeNs = *startup + std::max({dramNs, panelNs, chainNs, mmaNs}) +
                         launched * 2 * sizeof(int32_t) / sharedBw;
            } else if (byteDot && !workers &&
                       priceStagedProduct(op, byteDot, *shape, tile.asArrayRef(), *f, ctx,
                                          jobs, read, panelBytes, *startup, *bw,
                                          wbw.value_or(*bw), e)) {
              // The transfer estimate already includes the complete invocation.
            } else if (batchPanels) {
              double supply = batchWaveBytes(
                  shape->batches, std::ceil(shape->m / tm), std::ceil(shape->n / tn),
                  f->participants, waves, tm, tn, panels * tk);
              double mma = waves * 2. * tm * tn * panels * tk / mt->smMmaOpsPerNs;
              double output = double(shape->batches) * shape->m * shape->n * outElemBytes;
              double cold = 2. * shape->batches * shape->k * (double(shape->m) + shape->n);
              // Each panel has one compulsory read. Only repeat visits at
              // wave boundaries are served at the shared read rate. A
              // panel step has no host synchronization.
              double transfer = cold / *bw + (supply - cold) / *sbw;
              // Even when a deeper K tile transfers the same payload, it
              // advances the two operand addresses fewer times. Account
              // for one pair of address words per CTA step on the critical
              // SM, at the same local rate used for independent maps.
              double address = waves * panels * 2 * sizeof(int64_t);
              auto local = quantity(ctx, "read_1_private_bw", "B/ns");
              double setup = local && *local > 0 ? address / *local : 0.;
              e.bottleneck = shape->batches == 1 ? "dense matrix waves" :
                                                   "dense batched matrix waves";
              e.terms["panel_address_bytes_per_sm"] = {address, "B"};
              e.terms["input_footprint"] = {cold, "B"};
              e.terms["wave_panel_bytes"] = {supply, "B"};
              e.terms["wave_mma_ns"] = {mma, "ns"};
              e.terms["matrix_supply_ns"] = {transfer, "ns"};
              e.timeNs = *startup + output / wbw.value_or(*bw) + transfer + mma + setup;
            } else if (nativeNarrow && jobs > 0 && mt &&
                       mt->smMmaOpsPerNs > 0 && mt->l2CacheBytes > 0 && sbw &&
                       2. * shape->k * (shape->m + shape->n) <=
                           mt->l2CacheBytes) {
              // The X launch dimension traverses M. CTAs in a wave share a
              // column panel, and each new band revisits the same row panels.
              double sms = std::max<int64_t>(1, f->participants);
              double rowTiles = std::ceil(shape->m / tm);
              double cohort = std::min({jobs, sms, rowTiles});
              double panelTraffic =
                  waves * panels * tk * 2. *
                  (cohort * tm + std::ceil(std::min(jobs, sms) / cohort) * tn);
              double mmaNs =
                  waves * 2. * tm * tn * panels * tk / mt->smMmaOpsPerNs;
              double supplyNs = panelTraffic / *sbw;
              double outputNs =
                  jobs * tm * tn * outElemBytes / wbw.value_or(*bw);
              double issueNs = sync.value_or(0.) / sms * waves * panels;
              e.bottleneck = "cache-resident matrix waves";
              e.terms["wave_panel_bytes"] = {panelTraffic, "B"};
              e.terms["wave_mma_ns"] = {mmaNs, "ns"};
              e.timeNs = *startup + outputNs + issueNs +
                         std::max(mmaNs, supplyNs) +
                         0.25 * std::min(mmaNs, supplyNs);
              if (auto *owner = ctx.target.services.get<block::OwnerMachine>();
                  owner && contracts == 1 && owner->warpSize > 0 && owner->residentRegisters > 0 &&
                  (lhsPacket < 8 || rhsPacket < 8)) {
                // Each CTA still has to issue its own narrower loads on
                // cache hits. Charge one extra lane access (two bytes)
                // for each load beyond the full-packet issue count.
                // Two operand buffers overlap the accumulator. Independent
                // CTAs hide issue latency only to the extent the grid and
                // register file can keep them resident.
                double extra = jobs * panels * tk * 2. *
                               (tm * (1. / lhsPacket - 1. / 8.) + tn * (1. / rhsPacket - 1. / 8.));
                double words = tm * tn + (tm + tn) * tk;
                double slots = std::max(1., std::floor(owner->residentRegisters / words));
                double warps = double(owner->parallelMembers) / owner->warpSize;
                double parallel = std::min(slots, jobs / sms);
                double scalarNs = extra / *sbw * std::max(1., warps / parallel);
                e.terms["lhs_packet_elements"] = {double(lhsPacket), "count"};
                e.terms["rhs_packet_elements"] = {double(rhsPacket), "count"};
                e.terms["matrix_resident_ctas"] = {slots, "count"};
                e.terms["narrow_load_issue_ns"] = {scalarNs, "ns"};
                *e.timeNs += scalarNs;
              }
            } else {
              e.timeNs = *startup + read / *bw +
                         waves * panels * waveBytes / *bw +
                         (sync ? issues * *sync : 0);
            }
          }
          const auto &est =
              ctx.target.services.get<intentdsl::block::MatrixTarget>()
                  ->estimate;
          if (!est.empty()) {
            auto local = ctx.local(est);
            if (!local)
              return local.takeError();
            e.terms.insert(local->terms.begin(), local->terms.end());
            if (local->timeNs && e.timeNs)
              *e.timeNs += waves * panels * *local->timeNs;
          }
          if (e.timeNs && mt->simtTileFmas && simt) {
            // For SIMT the live multiply-add schedule grows with the volume
            // of the tile. Excess work spills or serializes register fragments.
            double tileOps = tm * tn * tk + (tm + tn) * tk;
            double pressure = std::max(1., tileOps / mt->simtTileFmas);
            *e.timeNs *= pressure;
            e.terms["simt_tile_pressure"] = {pressure, "ratio"};
          }
          return e;
        }});
}
} // namespace intentdsl::block_pipeline
