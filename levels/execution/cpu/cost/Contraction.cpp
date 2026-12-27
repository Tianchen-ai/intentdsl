#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/PanelResidency.h"
namespace intentdsl::cpu_pipeline {
using namespace intentdsl::compiler;
void matrixCost(Pipeline &u) {
  u.costModels.push_back(
      {"matrix-work", u.qualify("matrix-partition"), "9",
        [](mlir::Operation *op, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto f = ctx.target.services.get<intentdsl::CallFacts>();
          auto &dot = intentdsl::cpu::calculation(*op);
          auto g = intentdsl::kir::contractionShape(dot, op->getOperand(0), *f);
          if (!g)
            return g.takeError();
          auto t = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          auto *caps = ctx.target.services.get<intentdsl::cpu::MatrixMachine>();
          double rowBlocks = intentdsl::cpu::matrixRowBlocks(*g, t[0]);
          double mb = rowBlocks / std::max<int64_t>(1, g->batches);
          double nc = std::ceil(double(g->n) / t[1]);
          double jobs = rowBlocks * nc;
          auto *machine = ctx.target.services.get<intentdsl::cpu::RowMachine>();
          auto workers = machine->workers;
          int64_t packCode = t[4];
          bool stationary = t.size() == 6 && packCode == 1 && caps->contracts[t[5]].brgemm &&
                            caps->contracts[t[5]].dtype == "f32" &&
                            cpu::stationaryColumnTeam(dot, *g, *machine, t[0], t[1]);
          bool transpose = packCode == 4 && t.size() == 6 && caps->contracts[t[5]].brgemm &&
                           caps->contracts[t[5]].dtype == "bf16" &&
                           cpu::transposeLeftWords(dot, *g, *f);
          cpu::StreamedPanels stream;
          if (t.size() == 6 && packCode == 3 && caps->contracts[t[5]].brgemm &&
              caps->contracts[t[5]].dtype == "f32")
            stream = cpu::streamingPanels(dot, *g, *f, *machine, t[0], t[1]);
          bool tlsPanelStream = stream.group > 0;
          // Offsets cut one shared left matrix into intervals. Each cut
          // can add at most one tail microtile. The right bank changes
          // at every boundary, even when two slices have equal lengths.
          if (tlsPanelStream && g->grouped)
            mb = std::min<double>(g->m, mb + g->batches - 1);
          double waves = jobs > 0
                             ? (tlsPanelStream ? (std::ceil(nc / workers) * mb)
                                               : std::ceil(jobs / workers))
                             : 0.;
          double elemReadBytes = packCode == 3 ? 4. : 2.;
          if (dot.getName().stripDialect() == "contract") {
            auto inBytes =
                mlir::cast<mlir::MemRefType>(dot.getOperand(0).getType())
                    .getElementTypeBitWidth() /
                8.;
            elemReadBytes = packCode == 3 ? 4. : inBytes;
          } else if (dot.getName().stripDialect() == "scaled_contract") {
            elemReadBytes = 4.;
          } else if (dot.getName().stripDialect() == "quant_contract") {
            auto fmt = dot.getAttrOfType<mlir::StringAttr>("format");
            const auto *spec =
                fmt ? intentdsl::kir::lookupQuantFormat(fmt.getValue())
                    : nullptr;
            if (spec && spec->roleLayout !=
                            intentdsl::kir::QuantRoleLayout::RecordGemv)
              elemReadBytes = 4.;
          }
          double effM = std::min<double>(std::max<int64_t>(1, g->m), t[0]);
          double reads = waves * (effM + t[1]) * g->k * elemReadBytes;
          double ops = waves * effM * std::ceil(double(t[1]) / t[3]) * g->k;
          if (packCode == 2) {
            ops /= 4.;
          } else if (t.size() == 6) {
            const auto &impl = caps->contracts[t[5]];
            auto engine = impl.selectedEngine();
            bool usesMatrixUnit =
                engine == intentdsl::cpu::MatrixEngine::Brgemm ||
                engine == intentdsl::cpu::MatrixEngine::MatrixBFloat;
            if (impl.dtype == "s8")
              ops /= usesMatrixUnit ? caps->i8DotRate : 4.;
            else if (impl.dtype == "bf16")
              ops /= usesMatrixUnit ? caps->bf16DotRate : 2.;
            else if (impl.dtype == "f16")
              ops /= usesMatrixUnit ? caps->f16DotRate : 1.;
          }
          double packBytes = 0, translationBytes = 0, scatteredBytes = 0;
          double widenOps = 0, streamWrites = 0, streamConversions = 0;
          double lhsBanks = double(g->batches), rhsBanks = double(g->batches);
          bool scaled = dot.getName().stripDialect() == "scaled_contract";
          if (scaled) {
            // Both schedules widen once. In an unpacked K-by-N result,
            // consecutive BRGEMM rows can touch a new page on every step.
            double values = (double(g->m) + g->n) * g->k;
            packBytes = values * (1. + 1. / kir::MX8Block::group + elemReadBytes);
            if (!packCode && g->n * elemReadBytes >= 4096. && nc > 1)
              translationBytes = jobs * g->k * 64.;
          }
          if (dot.getName().stripDialect() == "window_contract") {
            auto slot = mlir::cast<mlir::BlockArgument>(dot.getOperand(0))
                            .getArgNumber();
            auto stride =
                (*f->arguments[slot].getAsObject()->getArray("strides"))[1]
                    .getAsInteger()
                    .value();
            double line =
                std::min(64., std::max(2., std::abs(double(stride)) * 2.));
            if (packCode) {
              packBytes =
                  double(g->batches) * g->k * ((line + 4) * g->m + 6 * g->n);
            } else {
              double colBlocks = std::ceil(double(g->n) / t[1]);
              packBytes = double(g->batches) * g->k * 4. * g->n;
              scatteredBytes =
                  double(g->batches) * g->m * g->k * line * colBlocks;
              if (t.size() < 6)
                widenOps = waves * g->k *
                           (std::ceil(double(t[1]) / t[3]) + t[0]) * t[3];
            }
          }
          if (dot.getName().stripDialect() == "contract") {
            auto b = dot.getOperand(1);
            auto slot = mlir::cast<mlir::BlockArgument>(b).getArgNumber();
            int k = dot.getAttrOfType<mlir::IntegerAttr>("rhs_k").getInt();
            int batch =
                dot.getAttrOfType<mlir::IntegerAttr>("rhs_batch").getInt();
            int lhsBatch =
                dot.getAttrOfType<mlir::IntegerAttr>("lhs_batch").getInt();
            int column = 0;
            while (column == k || column == batch)
              ++column;
            auto strides = f->arguments[slot].getAsObject()->getArray("strides");
            auto step = (*strides)[k].getAsInteger().value();
            auto bytes = mlir::cast<mlir::MemRefType>(b.getType())
                             .getElementTypeBitWidth() /
                         8;
            lhsBanks = lhsBatch < 0 ? 1. : double(g->batches);
            rhsBanks = batch < 0 ? 1. : double(g->batches);
            double colStride =
                std::abs(double((*strides)[column].getAsInteger().value()));
            double extraOnce =
                std::max(0., std::min(64., colStride * bytes) - bytes);
            // The u16 panel helpers read contiguous depth vectors and
            // transpose locally, even when consecutive columns are pages apart.
            if ((packCode == 1 || packCode == 3) && bytes == 2 && step == 1)
              extraOnce = 0.;
            if (tlsPanelStream) {
              // Both input conversions are inside each worker's column loop.
              // The last partial group still traverses the entire left matrix.
              double lhsValues = double(stream.sweeps) * g->m * g->k;
              double rhsValues =
                  std::min(double(g->n), double(stream.columnsPerWorker) * t[1]) * g->k * rhsBanks;
              streamConversions = lhsValues + rhsValues;
              streamWrites = streamConversions * elemReadBytes;
              scatteredBytes = rhsValues * workers * extraOnce;
            } else if (packCode == 3) {
              double lhsPack =
                  g->routed ? double(g->m) * g->k * std::max(0., 4. - bytes)
                            : lhsBanks * g->m * g->k * (bytes + 4.);
              packBytes =
                  lhsPack + rhsBanks * g->n * g->k * (bytes + 4. + extraOnce);
            } else if (packCode) {
              packBytes = rhsBanks * g->n * g->k * (2. * bytes + extraOnce);
              if (transpose)
                packBytes += lhsBanks * g->m * g->k * 2. * bytes;
            } else if (step * bytes >= 4096) {
              translationBytes = jobs * g->k * 64.;
            }
            if (!packCode) {
              double columnStride =
                  std::abs(double((*strides)[column].getAsInteger().value()));
              double extra =
                  std::max(0., std::min(64., columnStride * bytes) - bytes);
              double rowBlocks = std::ceil(double(g->m) / t[0]);
              scatteredBytes = rowBlocks * g->k * g->n * extra *
                               (g->grouped ? 1. : double(g->batches));
            }
          }
          double lhsReads = waves * effM * g->k * elemReadBytes;
          double rhsReads = waves * double(t[1]) * g->k * elemReadBytes;
          double kPrivateL2Bytes = machine->l2CacheBytes;
          double kSharedL3Bytes = machine->l3CacheBytes;
          bool contiguousUnpacked =
              !packCode && scatteredBytes == 0. && translationBytes == 0.;
          if (t.size() == 6) {
            double rhsPanelBytes = double(t[1]) * g->k * elemReadBytes;
            double lhsTileBytes = effM * g->k * elemReadBytes;
            double colGroup = 1.;
            bool hasPanelPack =
                (packCode != 0 && (scaled || dot.getName().stripDialect() == "contract")) ||
                (dot.getName().stripDialect() == "quant_contract" &&
                 [&]() {
                   auto fmt = dot.getAttrOfType<mlir::StringAttr>("format");
                   const auto *sp =
                       fmt ? intentdsl::kir::lookupQuantFormat(fmt.getValue())
                           : nullptr;
                   return sp && sp->roleLayout !=
                                    intentdsl::kir::QuantRoleLayout::RecordGemv;
                 }());
            if (tlsPanelStream) {
              colGroup = stream.group;
            } else if (hasPanelPack && !g->grouped) {
              double kL2TileBudget = kPrivateL2Bytes * 7. / 8.;
              int64_t ncInt = int64_t(nc);
              if (ncInt >= 4 && 4. * rhsPanelBytes + lhsTileBytes <= kL2TileBudget)
                colGroup = 4.;
              else if (ncInt >= 3 &&
                       3. * rhsPanelBytes + lhsTileBytes <= kL2TileBudget)
                colGroup = 3.;
              else if (ncInt >= 2 &&
                       2. * rhsPanelBytes + lhsTileBytes <= kL2TileBudget)
                colGroup = 2.;
            }
            if (!tlsPanelStream && (packCode != 0 || contiguousUnpacked) &&
                colGroup * rhsPanelBytes <= kPrivateL2Bytes) {
              double workerPanels =
                  waves > 0
                      ? std::min(nc * g->batches,
                                 colGroup *
                                     (std::ceil(waves /
                                                std::max(1., mb * colGroup)) +
                                      1.))
                      : 0.;
              rhsReads = workerPanels * rhsPanelBytes;
            }
            if (tlsPanelStream) {
              // Each column belongs to one worker. Account for the last
              // incomplete group, including its extra sweep of A.
              lhsReads = double(stream.sweeps) * g->m * g->k * 2.;
              double source = std::min(double(g->n), double(stream.columnsPerWorker) * t[1]) *
                              g->k * 2. * rhsBanks;
              bool resident = machine->l2CacheBytes > 0 &&
                              stream.workspaceBytes <= machine->l2CacheBytes;
              rhsReads = source + (resident ? 0. : rhsReads);
            } else if (stationary) {
              // One complete traversal of A for each owned B panel, with
              // no row split, repeated B fills or partial row overcharge.
              rhsReads = (nc / workers) * rhsPanelBytes;
              lhsReads = (nc / workers) * g->m * g->k * elemReadBytes;
            } else if (colGroup > 1.)
              lhsReads /= colGroup;
            reads = lhsReads + rhsReads;
          }
          CostEstimate e;
          e.scope = "full_call";
          e.bottleneck = "output block parallelism";
          e.terms["task_waves"] = {waves, "count"};
          if (stationary) {
            e.terms["stationary_rhs_panels_per_worker"] = {nc / workers, "count"};
            e.terms["stationary_rhs_bytes_per_worker"] = {rhsReads, "B"};
          }
          if (transpose)
            e.terms["transpose_left_bytes"] = {lhsBanks * g->m * g->k * 4., "B"};
          if (tlsPanelStream) {
            e.terms["stream_column_group"] = {double(stream.group), "count"};
            e.terms["stream_lhs_sweeps"] = {double(stream.sweeps), "count"};
            e.terms["stream_workspace_bytes"] = {stream.workspaceBytes, "B"};
            e.terms["stream_writes_per_worker"] = {streamWrites, "B"};
            e.terms["stream_conversions_per_worker"] = {streamConversions, "count"};
          }
          e.terms["operand_bytes_per_worker"] = {reads, "B"};
          e.terms["vector_products"] = {ops, "count"};
          e.terms["shared_pack_bytes"] = {packBytes, "B"};
          e.terms["repeated_bf16_widen"] = {widenOps, "FLOP"};
          e.terms["page_walk_bytes"] = {translationBytes, "B"};
          e.terms["strided_column_bytes"] = {scatteredBytes, "B"};
          auto bw = intentdsl::quantity(ctx, "read_1", "B/ns"),
               rate = intentdsl::quantity(ctx, "vector", "FLOP/ns");
          if (bw) {
            if (t.size() == 6) {
              auto midBw = intentdsl::quantity(ctx, "read_1_mid_bw", "B/ns");
              auto sharedBw =
                  intentdsl::quantity(ctx, "read_1_shared_bw", "B/ns");
              auto syncNs = intentdsl::quantity(ctx, "sync", "ns");
              auto launchNs = intentdsl::quantity(ctx, "launch", "ns");
              double lhsFootprint =
                  lhsBanks * double(g->m) * g->k * (tlsPanelStream ? 2. : elemReadBytes);
              double totalFootprint =
                  lhsFootprint + rhsBanks * double(g->n) * g->k * elemReadBytes;
              bool rhsInCache = !tlsPanelStream &&
                                (packCode != 0 || (contiguousUnpacked &&
                                                   totalFootprint <= kPrivateL2Bytes));
              double rhsBw = rhsInCache && midBw ? *midBw : *bw;
              double lhsBw = *bw;
              if (packCode != 0 || contiguousUnpacked) {
                if ((tlsPanelStream ? lhsFootprint + stream.workspaceBytes <= machine->l2CacheBytes
                                    : lhsFootprint <= 2. * kPrivateL2Bytes) && midBw)
                  lhsBw = *midBw;
                else if (lhsFootprint <= kSharedL3Bytes && sharedBw)
                  lhsBw = *sharedBw;
              }
              bool isWindow = dot.getName().stripDialect() == "window_contract";
              double prepSteps =
                  scaled ? 2. : isWindow
                      ? (packCode ? 2. : 1.)
                      : ((packCode == 3 ? (g->routed ? 1. : 2.)
                                        : (packCode ? 1. : 0.)) +
                         (g->routed || transpose ? 1. : 0.));
              double prepTime = 0.;
              if (tlsPanelStream)
                prepTime = streamWrites * workers / (midBw ? *midBw : *bw) +
                           (rate ? streamConversions * 2. * workers / *rate : 0.);
              if (packBytes > 0.) {
                auto writeBw = intentdsl::quantity(ctx, "write_1", "B/ns");
                double copyBw =
                    writeBw ? (2. / (1. / *bw + 1. / *writeBw)) : *bw;
                double oneCoreBw =
                    midBw ? std::min(copyBw,
                                     *midBw / std::max<int64_t>(1, workers))
                          : (copyBw / std::max<int64_t>(1, workers));
                double widenElems =
                    packCode == 3
                        ? (lhsBanks * double(g->m) + rhsBanks * double(g->n)) *
                              g->k
                        : 0.;
                double seqPrep =
                    (syncNs ? prepSteps * *syncNs * 0.5 : 0.) +
                    packBytes / std::max(1., oneCoreBw) +
                    (rate ? widenElems * 2. * workers / *rate : 0.);
                double parPrep =
                    prepSteps * ((launchNs ? *launchNs : 0.) +
                                 (syncNs ? *syncNs : 0.)) +
                    packBytes / copyBw +
                    (rate ? widenElems * 2. / *rate : 0.);
                prepTime = std::min(seqPrep, parPrep);
              }
              double tileDispatch =
                  (jobs > 1. && launchNs) ? *launchNs : 0.;
              e.timeNs = tileDispatch + prepTime +
                         (lhsReads * workers) / lhsBw +
                         (rhsReads * workers) / rhsBw +
                         (translationBytes + scatteredBytes) / *bw +
                         (rate ? (ops * t[3] * 2. * workers +
                                  widenOps * workers) /
                                     *rate
                               : 0.);
            } else {
              e.timeNs = (reads * workers + packBytes + translationBytes +
                          scatteredBytes) /
                             *bw +
                         (rate ? (ops * t[3] + widenOps * workers) / *rate : 0);
            }
          }
          if (bw) {
            int64_t recBlk = 0, recBytes = 0;
            if (dot.getName().stripDialect() == "q4k_dot") {
              recBlk = 256;
              recBytes = 144;
            } else if (dot.getName().stripDialect() == "quant_contract") {
              auto fmt = dot.getAttrOfType<mlir::StringAttr>("format");
              if (const auto *spec =
                      fmt ? intentdsl::kir::lookupQuantFormat(fmt.getValue())
                          : nullptr;
                  spec && spec->roleLayout ==
                              intentdsl::kir::QuantRoleLayout::RecordGemv) {
                recBlk = spec->blockElements > 0 ? spec->blockElements : 256;
                recBytes = spec->recordBytes;
              }
            }
            if (recBlk > 0 && recBytes > 0) {
              double bytes = waves * t[0] * (g->k / recBlk) * recBytes;
              auto dispatch = intentdsl::quantity(ctx, "launch", "ns");
              auto syncNs = intentdsl::quantity(ctx, "sync", "ns");
              e.terms["record_bytes_per_worker"] = {bytes, "B"};
              e.timeNs =
                  bytes * workers / *bw +
                  ((jobs > 1. && dispatch) ? *dispatch : 0.) +
                  (syncNs ? waves * *syncNs * 0.02 : 0.);
            }
          }
          const std::string &name =
              t.size() == 6 ? caps->contracts[t[5]].estimator : caps->estimate;
          if (!name.empty()) {
            auto local = ctx.local(name);
            if (!local)
              return local.takeError();
            e.terms.insert(local->terms.begin(), local->terms.end());
            if (local->timeNs && e.timeNs)
              *e.timeNs += waves * *local->timeNs;
            else if (local->timeNs)
              e.timeNs = waves * *local->timeNs;
          }
          return e;
        }});
}
} // namespace intentdsl::cpu_pipeline
