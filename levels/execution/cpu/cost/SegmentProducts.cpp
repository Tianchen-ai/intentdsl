// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/Compiler/OptimizationOverrides.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/SegmentLayout.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include <cmath>
#include <queue>

namespace intentdsl::cpu {
using namespace compiler;
using namespace mlir;
namespace {
// Strip i is absent from the first i * width / rows groups of a plane.
// The last (possibly padded) group still computes a complete score panel.
double prefixSweeps(int64_t groups, int64_t groupsPerStrip, int64_t levels) {
  double used = std::min<int64_t>(llvm::divideCeil(groups, groupsPerStrip), levels);
  return used * (groups - groupsPerStrip * (used - 1) / 2);
}

double sweeps(const shared::SegmentProducts &p, int64_t rows, int64_t width,
              int64_t owners) {
  double groups = owners / rows;
  if (!p.bounded)
    return groups * llvm::divideCeil(p.memberCount, width);
  int64_t plane = llvm::divideCeil(p.rowCount, rows);
  int64_t levels = llvm::divideCeil(p.memberCount, width);
  return groups / plane * prefixSweeps(plane, width / rows, levels);
}

// For compact task lists, model schedule(dynamic, 1) in dispatch order.
// The bound alone can badly overestimate imbalance for short repeating
// planes. Measure work in complete strip visits, including padded rows.
double dispatchedSweeps(const shared::SegmentProducts &p, int64_t rows, int64_t width,
                        int64_t physical, int64_t grain, int64_t workers) {
  int64_t plane = llvm::divideCeil(p.rowCount, rows);
  int64_t levels = llvm::divideCeil(p.memberCount, width);
  double full = prefixSweeps(plane, width / rows, levels);
  auto until = [&](int64_t end) {
    int64_t groups = end / rows;
    return (groups / plane) * full + prefixSweeps(groups % plane, width / rows, levels);
  };
  std::priority_queue<double, std::vector<double>, std::greater<double>> ready;
  double last = 0., before = 0.;
  for (int64_t start = 0; start < physical;) {
    double time = 0.;
    if (int64_t(ready.size()) == workers) {
      time = ready.top();
      ready.pop();
    }
    start += std::min(grain, physical - start);
    double next = until(start);
    time += next - before;
    before = next;
    last = std::max(last, time);
    ready.push(time);
  }
  return last;
}

// Prefix work is nondecreasing within a plane. Any contiguous task with
// the same span as t full planes plus r groups costs at most those planes
// and the r heaviest groups in one plane. This also bounds tasks that
// cross a plane boundary. No walk over the invocation domain is needed.
double taskSweepBound(const shared::SegmentProducts &p, int64_t rows,
                      int64_t width, int64_t span) {
  int64_t plane = llvm::divideCeil(p.rowCount, rows);
  int64_t length = span / rows;
  int64_t levels = llvm::divideCeil(p.memberCount, width);
  auto strips = [&](int64_t n) { return prefixSweeps(n, width / rows, levels); };
  return (length / plane) * strips(plane) +
         (strips(plane) - strips(plane - length % plane));
}
} // namespace

bool priceSegmentProducts(Operation &space, OwnerChoiceAttr choice,
                          CostContext &ctx, int64_t owners, double launch,
                          double rate, double bandwidth, CostEstimate &e) {
  auto fn = space.getParentOfType<func::FuncOp>();
  if (!fn || !fn->hasAttr("shared.product_segments") || owners <= 0 ||
      choice.getWindow() || choice.getFoldTile() || choice.getColumnPartitions() ||
      choice.getScores() || choice.getEngine() || choice.getValueWidth())
    return false;
  auto *flags = ctx.target.services.get<OptimizationOverrides>();
  if (flags && flags->disabled.count("levels/execution/cpu::segment-products"))
    return false;
  auto p = shared::SegmentProducts::get(fn, space, /*acceptFields=*/true);
  if (!p || p->memberCount <= 0 || p->rowCount <= 0 || owners % p->rowCount)
    return false;
  auto &facts = *ctx.target.services.get<CallFacts>();
  auto &machine = *ctx.target.services.get<RowMachine>();
  // The bandwidth below measures contiguous packets. Targets with scalar
  // private transfers need a separate packing model for the two products.
  // Keep the entire decision on one scale, including its one-row option.
  auto elementType = cast<MemRefType>(p->rows.getType()).getElementType();
  int64_t packet = machine.vectorBits / 32;
  if (!machine.vectorPrivateTransfers || elementType.isF32() || packet < 4 ||
      packet > 16 || !llvm::isPowerOf2_64(packet) || p->width % packet ||
      p->depth % packet || p->columns % packet)
    return false;
  auto grain = choice.getGrain().getInt();
  auto axis = choice.getInner();
  int64_t batch = axis ? choice.getBatch().getInt() : 1;
  if (axis) {
    auto reuse = sharedInterval(&space, facts, machine, axis.getInt());
    if (!reuse || batch <= 0 || reuse->extent % batch)
      return false; // Owner materialization would require a padded pitch.
  }
  OpBuilder builder(&space);
  shared::FieldMaps fields{p->fields, builder, space.getLoc()};
  int64_t rank = space.getRegion(0).front().getNumArguments();
  if (!fields.check(fn, rank))
    return false;
  auto plan = planSegmentLayout(*p, space, machine, grain, !facts.segmentWidth,
                                owners, axis, batch, fields.count);
  if (!plan)
    return false;
  int64_t m = plan->rows, w = plan->members;
  int64_t physical = plan->paddedOwners ? plan->paddedOwners : owners;
  if (physical % m || (p->bounded && (w % m || (axis && axis.getInt() != rank - 1))))
    return false;

  double visits = sweeps(*p, m, w, physical);
  // A short vector strip stops at the last member. Packed K replicates
  // the boundary row and packed V zero-fills it. A widened diagonal
  // strip reads V only through the end of the last logical segment.
  double last = 0;
  if (p->memberCount % w && (!p->bounded || (p->memberCount / w) * w < p->rowCount)) {
    double lastGroups = physical / m;
    if (p->bounded)
      lastGroups -= double(owners / p->rowCount) * ((p->memberCount / w) * (w / m));
    last = lastGroups * (w - p->memberCount % w);
  }
  double keys = visits * w - (plan->matrix ? 0 : last);
  double values = visits * w - last;
  if (w > p->width)
    values = sweeps(*p, m, std::max(p->width, m), physical) * std::max(p->width, m);
  double pairs = keys * m;
  double element = elementType.getIntOrFloatBitWidth() / 8.;
  double inputs = element * (keys * p->depth + values * p->columns +
                             double(physical) * p->depth);
  double outputs = element * owners * p->columns;
  double products = 2. * pairs * (p->depth + p->columns);
  double lanes = packet;
  double horizontal = 0., state = 0., pressure = 0., pack = 0.;
  if (plan->matrix) {
    // K and V are packed one after the other into the same FP32 slot.
    // Neither copy overlaps its consuming product.
    pack = sizeof(float) * (visits * w * (p->depth + p->columns) +
                            double(physical) * p->depth);
    if (w > p->width && m > p->width) {
      // One diagonal per group of rows within the finite member span.
      double diagonals = double(physical / p->rowCount) *
                         (std::min(p->rowCount, p->memberCount) / m);
      double cleared = diagonals * (m - p->width) * p->columns * sizeof(float);
      pack += cleared;
      e.terms["segment_diagonal_clear_bytes"] = {cleared, "B"};
    }
    // Running output, local product for a separate merge, and saved state
    // for potentially empty multi-field updates, each written and read.
    state = visits * m * 2. * sizeof(float) * p->columns *
            (1 + !p->joined + 2 * bool(p->fields));
  } else {
    // One horizontal vector reduction per score. The validity select keeps
    // the incoming row alive even for a joined product. Charge excess
    // cold packets once per strip, hot partials once per member.
    horizontal = pairs * lanes * std::ceil(std::log2(lanes));
    double packets = m * (p->columns / lanes);
    double hot = packets + m + 1;
    pressure = hot + packets;
    double excess = std::max(0., hot - machine.ownerRegisters);
    double saved = std::min(packets, std::max(0., pressure - machine.ownerRegisters));
    state = 2. * lanes * sizeof(float) * (saved * visits + excess * keys);
  }
  if (p->bounded)
    grain = variableTaskGrain(physical, m, grain, plan->paddedOwners != 0);
  double tasks = llvm::divideCeil(physical, grain);
  double waves = std::ceil(tasks / machine.workers);
  double busy = waves * machine.workers / tasks;
  double local = quantity(ctx, plan->privateBytes <= machine.l1CacheBytes
                                     ? "read_1_private_bw" : "read_1_mid_bw",
                          "B/ns").value_or(bandwidth);
  double compute = (products + horizontal) / rate;
  double transfer = (inputs + outputs) / bandwidth;
  double work = std::max(compute, transfer) + (state + pack) / local;
  if (p->bounded) {
    // Dynamic dispatch assigns the next contiguous task to a free worker.
    // Price the remaining unfinished task by the list-scheduling bound.
    // Throughputs are aggregate, so the extra term is (workers - 1) times
    // the largest task's fraction of total work, measured in strip visits.
    double peak = taskSweepBound(*p, m, w, std::min(physical, grain));
    double fraction = peak / visits;
    double bound = tasks <= machine.workers ? machine.workers * fraction
                                             : 1. + (machine.workers - 1.) * fraction;
    busy = bound;
    // Bound compile-time work independently of the physical tensor size.
    // Large queues use the analytic upper estimate without allocating a heap.
    if (tasks <= 16384 && machine.workers > 0) {
      double load = dispatchedSweeps(*p, m, w, physical, grain, machine.workers);
      busy = load * machine.workers / visits;
      e.terms["segment_worker_sweeps"] = {load, "count"};
    }
    e.terms["segment_task_sweep_bound"] = {peak, "count"};
    e.terms["segment_tail_bound_ns"] = {(bound - 1.) * work, "ns"};
    e.terms["segment_tail_ns"] = {(busy - 1.) * work, "ns"};
  }
  e.timeNs = launch + busy * work + tasks / rate;
  e.bottleneck = plan->matrix ? "segmented matrix panels" : "segmented horizontal products";
  e.terms["native_tasks"] = {tasks, "count"};
  e.terms["worker_waves"] = {waves, "count"};
  e.terms["segment_query_rows"] = {double(m), "count"};
  e.terms["segment_worker_grain"] = {double(grain), "count"};
  e.terms["segment_width"] = {double(w), "count"};
  e.terms["segment_sweeps"] = {visits, "count"};
  e.terms["segment_live_bytes"] = {double(plan->privateBytes), "B"};
  e.terms["segment_input_bytes"] = {inputs, "B"};
  e.terms["segment_state_bytes"] = {state, "B"};
  e.terms["segment_pack_bytes"] = {pack, "B"};
  e.terms["segment_products_flops"] = {products, "FLOP"};
  if (!plan->matrix)
    e.terms["segment_value_packets"] = {pressure, "count"};
  return true;
}
} // namespace intentdsl::cpu
