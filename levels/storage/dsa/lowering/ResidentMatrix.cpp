#include "intentdsl/levels/storage/dsa/ir/ResidentMatrix.h"
#include "PlacedMatrix.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"

namespace intentdsl::dsa {
using namespace mlir;
static bool directHalfProduct(block::MatrixAccess &a, const MatrixStorage &ms) {
  using FM = arith::FastMathFlags;
  if (!ms.isCooperative(a.tile[0], a.tile[1]) ||
      a.dot.getName().stripDialect() != "contract" ||
      a.domain.getNumOperands() != 1 || a.offsets() || a.routed() ||
      a.axis("lhs_k") != 1 || a.axis("rhs_k") != 0 ||
      a.axis("lhs_batch") >= 0 || a.axis("rhs_batch") >= 0 ||
      !kir::hasFastMath(&a.dot, FM::reassoc | FM::contract) ||
      projectionPair(a))
    return false;
  auto *convert = a.fold.getNextNode();
  auto *pub = convert ? convert->getNextNode() : nullptr;
  auto dst = a.domain.getOperand(0);
  if (&a.domain.getRegion(0).front().front() != &a.fold || !pub ||
      convert->getName().stripDialect() != "convert_matrix" ||
      convert->getOperand(0) != a.fold.getResult(0) ||
      !cast<ShapedType>(a.fold.getResult(0).getType())
           .getElementType()
           .isF32() ||
      pub->getName().stripDialect() != "publish_matrix" ||
      pub->getNumOperands() != 2 || pub->getOperand(0) != dst ||
      pub->getOperand(1) != convert->getResult(0) ||
      (pub->getNextNode() &&
       !pub->getNextNode()->hasTrait<OpTrait::IsTerminator>()))
    return false;

  int64_t m = a.shape[0], n = a.shape[1], k = a.shape[2];
  if (m <= 0 || n <= 0 || k <= 0 || m > INT32_MAX || n > INT32_MAX ||
      k > INT32_MAX || a.shape[3] != 1)
    return false;
  auto direct = [&](Value v, int64_t rows, int64_t cols) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &a.fn.front() || a.rank(v) != 2 ||
        !cast<MemRefType>(v.getType()).getElementType().isF16())
      return false;
    auto dims =
        a.fn.getArgAttrOfType<DenseI64ArrayAttr>(a.slot(v), "block.shape");
    return dims && dims.asArrayRef() == ArrayRef<int64_t>{rows, cols} &&
           a.stride(v, 1) == 1 && a.stride(v, 0) >= cols &&
           a.stride(v, 0) <= INT32_MAX / 2;
  };
  if (!direct(a.dot.getOperand(0), m, k) ||
      !direct(a.dot.getOperand(1), k, n) || !direct(dst, m, n))
    return false;
  return true;
}

std::optional<ResidentLhsPlan>
ResidentLhsPlan::get(block::MatrixAccess &a, const MatrixStorage &ms,
                     int64_t privateBudget) {
  if (!directHalfProduct(a, ms))
    return std::nullopt;
  auto &grid = ms.coreGrid;
  int64_t cores = ms.coresPerCluster;
  if (!llvm::isPowerOf2_64(cores) || grid.rows <= 0 || grid.columns <= 0 ||
      grid.rows * grid.columns != cores || a.tile[0] % grid.rows ||
      a.tile[1] % grid.columns || grid.filterColumns <= 0)
    return std::nullopt;
  int64_t rows = a.tile[0] / grid.rows, cols = a.tile[1] / grid.columns;
  int64_t step = a.tile[2], depth = a.shape[2], width = a.shape[1];
  // Flatten the logical output rectangle over the core grid. Require
  // exact panels, two or more depth steps and a fully populated cluster
  // wave. The last raw filter slot must fit the narrowed result.
  if (rows <= 0 || cols <= 0 || step < rows || step % 64 ||
      cols % grid.filterColumns || cols % 64 || width != cores * cols ||
      depth % step || depth / step < 2 || a.shape[0] % rows ||
      a.shape[0] / rows < ms.clusters || step > ms.wramBytes / 2 / cols ||
      a.stride(a.dot.getOperand(0), 0) != depth ||
      a.stride(a.dot.getOperand(1), 0) != width)
    return std::nullopt;
  ResidentLhsPlan plan{rows, cols, step, depth, width, a.shape[0] / rows};
  if (plan.sharedBytes() > ms.sramBytes || plan.privateBytes() > privateBudget)
    return std::nullopt;
  return plan;
}

std::optional<SharedRhsPlan>
SharedRhsPlan::get(block::MatrixAccess &a, const MatrixStorage &ms,
                   int64_t privateBudget) {
  if (!directHalfProduct(a, ms))
    return std::nullopt;
  int64_t m = a.tile[0], n = a.tile[1], k = a.tile[2];
  int64_t cores = ms.coresPerCluster, channels = ms.coreGrid.filterColumns;
  int64_t depth = a.shape[2];
  // One core owns each M tile. Keep edge tiles on the partitioned path
  // unless every row and column and the last physical filter are exact.
  if (cores <= 0 || !llvm::isPowerOf2_64(cores) || channels <= 0 ||
      m <= 0 || n <= 0 || k <= 0 || m > INT32_MAX / cores || n > INT32_MAX ||
      k > INT32_MAX || a.shape[0] % (cores * m) || a.shape[1] % n ||
      n % channels || n % 64 || k % 64 || depth % 64 || depth / k < 2 ||
      m > privateBudget / 4 / n || k > privateBudget / 4 / (m + n) ||
      m * n > (m + n) * k || k + depth % k > ms.wramBytes / 2 / n)
    return std::nullopt;
  // Double-buffer the largest power-of-two number of K tiles leaving at
  // least two independent slabs. A short final slab carries its real K.
  int64_t limit = std::min(depth / 2, ms.sramBytes / 4 / n);
  if (limit < k)
    return std::nullopt;
  int64_t slab = k;
  while (slab <= limit / 2)
    slab *= 2;
  int64_t groups = (a.shape[0] / (cores * m)) * (a.shape[1] / n);
  SharedRhsPlan result{m, n, k, slab, depth % k, groups};
  if (groups < ms.clusters || result.privateBytes() > privateBudget)
    return std::nullopt;
  return result;
}

std::optional<ResidentFilterPlan>
ResidentFilterPlan::get(block::MatrixAccess &a, const MatrixStorage &ms,
                        int64_t privateBudget) {
  if (!ms.panelLookahead || !directHalfProduct(a, ms))
    return std::nullopt;
  int64_t m = a.shape[0], n = a.shape[1], k = a.shape[2];
  int64_t cores = ms.coresPerCluster;
  if (cores <= 0 ||
      !llvm::isPowerOf2_64(cores) || a.tile[1] % cores || n % a.tile[1] ||
      n / a.tile[1] < ms.clusters || k % a.tile[2] || k / a.tile[2] < 2 ||
      ms.filterDepth <= 0 || k % ms.filterDepth)
    return std::nullopt;
  // One core retains multiple complete filter banks. Two activation
  // stages also serve as the raw and transposed views during preparation.
  int64_t columns = a.tile[1] / cores, bank = ms.coreGrid.filterColumns;
  if (bank <= 0 || columns % bank || columns / bank < 2 ||
      k > ms.wramBytes / 2 / columns)
    return std::nullopt;
  int64_t rows = std::min({privateBudget / (4 * k + 6 * columns),
                           ms.sramBytes / (4 * k), a.tile[0], m / 2});
  rows -= rows % cores;
  if (rows <= 0 || m < 2 * rows || rows * k < columns * ms.filterDepth)
    return std::nullopt;
  int64_t slice = ms.filterDepth;
  while (k % (2 * slice) == 0 && 2 * slice <= rows * k / columns)
    slice *= 2;
  ResidentFilterPlan plan{rows, columns, k, slice};
  // Each compute core owns a different consecutive column range. The
  // memory core can issue one wider strided transfer per depth slice.
  if (cores > 1 && k > slice &&
      a.tile[1] <= (ms.sramBytes - plan.sharedBytes()) / 4 / slice)
    plan.sharedColumns = a.tile[1];
  return plan;
}

namespace matrix {
LogicalResult materializeResidentLhs(block::MatrixAccess &p, MatrixSetup setup,
                                     const MatrixStorage &storage, RewriterBase &b) {
  auto spec = setup->getAttrOfType<DenseI64ArrayAttr>("dsa.resident_lhs");
  int64_t rows = spec[0], cols = spec[1], step = spec[2], depth = spec[3];
  int64_t width = spec[4], groups = spec[5], panels = depth / step;
  bool overlap = setup->getAttrOfType<IntegerAttr>("dsa.panel_lookahead").getInt();
  auto loc = p.dot.getLoc();
  Value a = p.dot.getOperand(0), rhs = p.dot.getOperand(1), dst = p.domain.getOperand(0);
  auto mode = b.getStringAttr(kir::getDenormalFpMath(&p.dot));
  b.setInsertionPoint(&p.domain);
  auto launch = b.create<MatrixLaunchOp>(loc, b.getDenseI64ArrayAttr({rows, width, step}),
      p.shape, b.getI64IntegerAttr(groups), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(), mode, b.getUnitAttr());
  b.createBlock(&launch.getBody());
  PlacedMatrix s{b, p.fn, loc, launch.getBody().front()};
  auto i64 = b.getI64Type();
  auto team = b.create<ClusterRangeOp>(loc, i64, i64, i64, i64, b.getI1Type());
  Value core = b.create<arith::AndIOp>(loc, team.getCore(), s.number(storage.coresPerCluster - 1));
  Value col = s.mul(core, s.number(cols)), zero = s.number(0);
  Value compute = b.create<arith::XOrIOp>(
      loc, team.getMemoryCore(), b.create<arith::ConstantIntOp>(loc, 1, 1));
  Value sharedA = s.buffer("shared_left"), left = s.buffer("left");
  Value sharedB[] = {s.buffer("shared_right"), s.buffer("shared_right", 1)};
  Value raw = s.buffer("right"), transposed = s.buffer("transposed");
  Value filter = s.buffer("filters"), acc = s.buffer("accumulators");
  auto branch = [&](Value cond, llvm::function_ref<void()> body) {
    b.create<scf::IfOp>(loc, cond, [&](OpBuilder &at, Location) {
      OpBuilder::InsertionGuard saved(b);
      b.restoreInsertionPoint(at.saveInsertionPoint());
      body();
      b.create<scf::YieldOp>(loc);
    });
  };
  s.loop(team.getId(), team.getLimit(), team.getStride(), [&](Value job) {
    Value row = s.mul(job, s.number(rows));
    auto loadRight = [&](int bank, Value first) {
      b.create<TransferOp>(loc, sharedB[bank], s.address(rhs, first, {width}),
                           s.number(step * width), true);
    };
    branch(team.getMemoryCore(), [&] {
      loadRight(0, zero);
      b.create<TransferOp>(loc, sharedA, s.address(a, row, {depth}),
                           s.number(rows * depth), true);
      s.fence(FenceScope::All);
    });
    s.fence(FenceScope::Cluster);
    auto advance = [&](int bank, Value first, bool last) {
      auto prefetch = [&] {
        branch(team.getMemoryCore(), [&] {
          loadRight(1 - bank, s.add(first, s.number(step)));
          s.fence(FenceScope::All);
        });
      };
      if (!last && overlap)
        prefetch();
      branch(compute, [&] {
        // Only the column owner transposes its slice. Overlap the
        // independent activation read with that local transformation.
        s.transfer(raw, s.address(sharedB[bank], col, {1}), s.number(cols),
                   cols, width, s.number(step), true);
        s.fence(FenceScope::SharedRead);
        s.transfer(left, s.address(sharedA, first, {1}), s.number(step),
                   step, depth, s.number(rows), true);
        if (!overlap)
          s.fence(FenceScope::SharedRead);
        b.create<TransposePanelOp>(loc, transposed, raw, s.number(step), s.number(cols));
        s.fence(FenceScope::Compute);
        if (overlap)
          s.fence(FenceScope::SharedRead);
        Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, first, zero);
        b.create<FilterSliceOp>(loc, filter, transposed, cols, step, 0, step);
        auto product = b.create<PanelContractOp>(loc, acc, left, transposed, filter,
                                                  carry, rows, cols, step, false);
        product->setAttr("denormal-fp-math", mode);
        s.fence(FenceScope::Compute);
      });
      if (!last && !overlap) {
        s.fence(FenceScope::Cluster);
        prefetch();
      }
      if (!last)
        s.fence(FenceScope::Cluster);
    };
    // Alternate two statically distinct buffers. Do not speculatively
    // fetch past the last depth interval, including odd panel counts.
    int64_t pairs = (panels - 1) / 2;
    if (pairs)
      s.loop(zero, s.number(2 * step * pairs), s.number(2 * step), [&](Value first) {
        advance(0, first, false);
        advance(1, s.add(first, s.number(step)), false);
      });
    if (panels % 2 == 0)
      advance(0, s.number(depth - 2 * step), false);
    advance((panels - 1) % 2, s.number(depth - step), true);
    branch(compute, [&] {
      b.create<NarrowF16AccumulatorOp>(loc, raw, acc, s.number(rows * cols));
      s.fence(FenceScope::Compute);
      s.transfer(s.address(dst, {row, col}, s.strides(dst)), raw,
                 s.number(cols), s.pitch(dst), cols, s.number(rows));
    });
    // A subsequent job replaces both shared inputs.
    if (groups > storage.clusters)
      s.fence(FenceScope::Cluster);
  });
  b.eraseOp(&p.domain);
  return success();
}

// SPDX-License-Identifier: Apache-2.0
// Cluster supply and local staging have independent lifetimes. The memory
// core advances the shared RHS slabs, and each compute core advances its
// own pair of local panels. The inner prefetch alone is an intervention.
LogicalResult materializeSharedRhs(block::MatrixAccess &p, MatrixSetup setup,
                                   const MatrixStorage &storage, RewriterBase &b) {
  auto spec = setup->getAttrOfType<DenseI64ArrayAttr>("dsa.rhs_slab");
  int64_t m = spec[0], n = spec[1], k = spec[2], slab = spec[3], depth = p.shape[2];
  int64_t cores = storage.coresPerCluster, columns = p.shape[1] / n;
  bool overlap = setup->getAttrOfType<IntegerAttr>("dsa.panel_lookahead").getInt();
  Value lhs = p.dot.getOperand(0), rhs = p.dot.getOperand(1), dst = p.domain.getOperand(0);
  auto loc = p.dot.getLoc();
  auto mode = b.getStringAttr(kir::getDenormalFpMath(&p.dot));
  b.setInsertionPoint(&p.domain);
  // The launch owns all M stripes in the cluster. Each local product
  // below still owns exactly the original [m,n] contraction tile.
  auto launch = b.create<MatrixLaunchOp>(loc, b.getDenseI64ArrayAttr({m * cores, n, k}), p.shape,
      b.getI64IntegerAttr(spec[5]), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(), mode, b.getUnitAttr());
  b.createBlock(&launch.getBody());
  PlacedMatrix s{b, p.fn, loc, launch.getBody().front()};
  auto i64 = b.getI64Type();
  auto group = b.create<ClusterRangeOp>(loc, i64, i64, i64, i64, b.getI1Type());
  Value zero = s.number(0);
  Value core = b.create<arith::AndIOp>(loc, group.getCore(), s.number(cores - 1));
  Value compute = b.create<arith::XOrIOp>(
      loc, group.getMemoryCore(), b.create<arith::ConstantIntOp>(loc, 1, 1));
  Value shared[] = {s.buffer("shared_right"), s.buffer("shared_right", 1)};
  Value stage[] = {s.buffer("stage"), s.buffer("stage", 1)};
  Value inputs[] = {s.address(stage[0], s.number(m * k), {1}),
                    s.address(stage[1], s.number(m * k), {1})};
  Value transposed = s.buffer("transposed"), acc = s.buffer("accumulators");
  Value filter = s.buffer("filters"), tail = s.buffer("tail_filter");
  auto branch = [&](Value cond, llvm::function_ref<void()> action) {
    b.create<scf::IfOp>(loc, cond, [&](OpBuilder &at, Location) {
      OpBuilder::InsertionGuard saved(b);
      b.restoreInsertionPoint(at.saveInsertionPoint());
      action();
      b.create<scf::YieldOp>(loc);
    });
  };
  s.loop(group.getId(), group.getLimit(), group.getStride(), [&](Value job) {
    Value row = s.mul(s.add(s.mul(s.quotient(job, columns), s.number(cores)), core),
                      s.number(m));
    Value col = s.mul(b.create<arith::RemSIOp>(loc, job, s.number(columns)), s.number(n));
    auto publish = [&](int slot, Value first, int64_t live) {
      branch(group.getMemoryCore(), [&] {
        s.transfer(shared[slot], s.address(rhs, {first, col}, s.strides(rhs)),
                   s.number(n), n, s.pitch(rhs), s.number(live));
        s.fence(FenceScope::All);
      });
    };
    // A short last stage has its own compact K pitch and WRAM filter.
    // Do not add zero products to a partial accumulator.
    auto consume = [&](int slot, Value first, int64_t live) {
      branch(compute, [&] {
        auto fetch = [&](int bank, Value inner, int64_t count) {
          Value base = s.address(lhs, {row, s.add(first, inner)}, s.strides(lhs));
          s.transfer(stage[bank], base, s.number(count), count, s.pitch(lhs),
                     s.number(m), overlap);
          s.transfer(inputs[bank], s.address(shared[slot], inner, {n}),
                     s.number(count * n), n, n, s.number(1), overlap);
        };
        auto update = [&](int bank, Value inner, int64_t count) {
          b.create<TransposePanelOp>(loc, transposed, inputs[bank], s.number(count), s.number(n));
          s.fence(FenceScope::Compute);
          Value packed = count == k ? filter : tail;
          Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                               s.add(first, inner), zero);
          b.create<FilterSliceOp>(loc, packed, transposed, n, count, 0, count);
          auto product = b.create<PanelContractOp>(loc, acc, stage[bank], transposed,
                                                    packed, carry, m, n, count, false);
          product->setAttr("denormal-fp-math", mode);
          s.fence(FenceScope::All);
        };
        int64_t tiles = live / k;
        int64_t remainder = live % k;
        if (!overlap) {
          if (tiles)
            s.loop(zero, s.number(tiles * k), s.number(k), [&](Value offset) {
              fetch(0, offset, k);
              s.fence(FenceScope::All);
              update(0, offset, k);
            });
          if (remainder) {
            Value last = s.number(tiles * k);
            fetch(0, last, remainder);
            s.fence(FenceScope::All);
            update(0, last, remainder);
          }
          return;
        }
        fetch(0, zero, std::min(k, live));
        s.fence(FenceScope::All);
        // At the start of each pair bank 0 is ready. Peel the final
        // one or two products so prefetch never crosses a slab boundary.
        int64_t total = tiles + (remainder != 0);
        int64_t pairs = (total - 1) / 2;
        if (pairs)
          s.loop(zero, s.number(2 * k * pairs), s.number(2 * k), [&](Value base) {
            Value next = s.add(base, s.number(k));
            fetch(1, next, k);
            update(0, base, k);
            Value after = s.add(next, s.number(k));
            if (remainder && total % 2 == 1) {
              Value last = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                    after, s.number(tiles * k));
              branch(last, [&] { fetch(0, after, remainder); });
              Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                    after, s.number(tiles * k));
              branch(full, [&] { fetch(0, after, k); });
            } else
              fetch(0, after, k);
            update(1, next, k);
          });
        Value base = s.number(2 * k * pairs);
        int64_t last = remainder ? remainder : k;
        if (total % 2 == 0) {
          Value next = s.add(base, s.number(k));
          fetch(1, next, last);
          update(0, base, k);
          update(1, next, last);
        } else
          update(0, base, last);
      });
      s.fence(FenceScope::Cluster);
    };
    publish(0, zero, slab);
    s.fence(FenceScope::Cluster);
    int64_t slabs = llvm::divideCeil(depth, slab);
    int64_t pairs = (slabs - 1) / 2;
    int64_t last = depth - (slabs - 1) * slab;
    if (pairs)
      s.loop(zero, s.number(2 * slab * pairs), s.number(2 * slab), [&](Value first) {
        Value second = s.add(first, s.number(slab));
        publish(1, second, slab);
        consume(0, first, slab);
        Value next = s.add(second, s.number(slab));
        if (last != slab && slabs % 2 == 1) {
          Value final = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                               next, s.number(depth - last));
          branch(final, [&] { publish(0, next, last); });
          Value more = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                              next, s.number(depth - last));
          branch(more, [&] { publish(0, next, slab); });
        } else
          publish(0, next, slab);
        consume(1, second, slab);
      });
    Value first = s.number(2 * slab * pairs);
    if (slabs % 2 == 0) {
      Value second = s.add(first, s.number(slab));
      publish(1, second, last);
      consume(0, first, slab);
      consume(1, second, last);
    } else
      consume(0, first, last);
    branch(compute, [&] {
      // No stage remains live after the last compute and cluster fence.
      b.create<NarrowF16AccumulatorOp>(loc, stage[0], acc, s.number(m * n));
      s.fence(FenceScope::Compute);
      s.transfer(s.address(dst, {row, col}, s.strides(dst)), stage[0],
                 s.number(n), s.pitch(dst), n, s.number(m));
      s.fence(FenceScope::All);
    });
    s.fence(FenceScope::Cluster);
  });
  b.eraseOp(&p.domain);
  return success();
}

LogicalResult materializeResidentMatrix(block::MatrixAccess &p,
                                        MatrixSetup setup,
                                        const MatrixStorage &storage,
                                        RewriterBase &b) {
  auto spec = setup->getAttrOfType<DenseI64ArrayAttr>("dsa.resident_filter");
  int64_t rows = spec[0], columns = spec[1], k = spec[2], slice = spec[3];
  int64_t stripe = spec[4];
  int64_t cores = storage.coresPerCluster, m = p.shape[0];
  Value lhs = p.dot.getOperand(0), rhs = p.dot.getOperand(1),
        out = p.domain.getOperand(0);
  auto fn = p.fn;
  auto loc = p.dot.getLoc();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  auto launch = b.create<MatrixLaunchOp>(
      loc, b.getDenseI64ArrayAttr({m, p.tile[1], k}), p.shape,
      layout.getAs<IntegerAttr>("launch_tiles"), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(),
      b.getStringAttr(kir::getDenormalFpMath(&p.dot)), b.getUnitAttr());
  b.createBlock(&launch.getBody());
  PlacedMatrix s{b, fn, loc, launch.getBody().front()};
  auto i64 = b.getI64Type();
  auto group = b.create<ClusterRangeOp>(loc, i64, i64, i64, i64, b.getI1Type());
  Value zero = s.number(0), end = s.number(m), step = s.number(rows);
  Value core =
      b.create<arith::AndIOp>(loc, group.getCore(), s.number(cores - 1));
  Value compute = b.create<arith::XOrIOp>(
      loc, group.getMemoryCore(), b.create<arith::ConstantIntOp>(loc, 1, 1));
  Value shared[] = {s.buffer("shared_left"), s.buffer("shared_left", 1)};
  Value local[] = {s.buffer("left"), s.buffer("left", 1)};
  Value filter = s.buffer("filters"), acc = s.buffer("accumulators");
  Value rounded = s.buffer("rounded");
  Value rhsBanks[2];
  if (stripe)
    for (int bank : {0, 1})
      rhsBanks[bank] = s.buffer("shared_right", bank);
  auto branch = [&](Value cond, llvm::function_ref<void()> action) {
    b.create<scf::IfOp>(loc, cond, [&](OpBuilder &at, Location) {
      OpBuilder::InsertionGuard saved(b);
      b.restoreInsertionPoint(at.saveInsertionPoint());
      action();
      b.create<scf::YieldOp>(loc);
    });
  };
  auto valid = [&](Value row) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, row, end);
  };
  auto live = [&](Value row) -> Value {
    return b.create<arith::MinSIOp>(loc, step,
                                    b.create<arith::SubIOp>(loc, end, row));
  };
  auto fetch = [&](Value row, int slot) {
    s.transfer(shared[slot], s.address(lhs, row, {s.pitch(lhs)}), s.number(k),
               k, s.pitch(lhs), live(row));
    s.fence(FenceScope::All);
  };
  s.loop(group.getId(), group.getLimit(), group.getStride(), [&](Value job) {
    Value col =
        s.mul(s.add(s.mul(job, s.number(cores)), core), s.number(columns));
    auto logical = MemRefType::get(
        {columns, k}, b.getF16Type(),
        StridedLayoutAttr::get(b.getContext(), 0, {1, s.pitch(rhs)}),
        b.getStringAttr("external"));
    Value right =
        b.create<LinearAddressOp>(loc, logical, rhs, col, s.number(1));
    auto pack = [&](int64_t first, Value panel, int64_t pitch, FenceScope read) {
      s.transfer(local[0], panel, s.number(columns), columns, pitch, s.number(slice));
      s.fence(read);
      b.create<TransposePanelOp>(loc, local[1], local[0], s.number(slice),
                                 s.number(columns));
      s.fence(FenceScope::Compute);
      b.create<FilterSliceOp>(loc, filter, local[1], columns, k, first, slice);
    };
    auto prime = [&] {
      fetch(zero, 0);
      fetch(step, 1);
    };
    if (stripe) {
      Value firstColumn = s.mul(job, s.number(stripe));
      Value localColumn = s.mul(core, s.number(columns));
      auto stageRhs = [&](int64_t first, int bank) {
        Value from = s.address(rhs, {s.number(first), firstColumn}, s.strides(rhs));
        s.transfer(rhsBanks[bank], from, s.number(stripe), stripe, s.pitch(rhs),
                   s.number(slice), true);
        s.fence(FenceScope::All);
      };
      branch(group.getMemoryCore(), [&] { stageRhs(0, 0); });
      s.fence(FenceScope::Cluster);
      for (int64_t first = 0; first < k; first += slice) {
        int bank = (first / slice) % 2;
        branch(group.getMemoryCore(), [&] {
          if (first + slice < k)
            stageRhs(first + slice, 1 - bank);
          else
            prime();
        });
        branch(compute, [&] {
          Value from = s.address(rhsBanks[bank], localColumn, {1});
          pack(first, from, stripe, FenceScope::SharedRead);
        });
        // Both the producer and the previous readers finish before reuse.
        s.fence(FenceScope::Cluster);
      }
    } else {
      branch(compute, [&] {
        for (int64_t first = 0; first < k; first += slice) {
          Value from = s.address(rhs, {s.number(first), col}, s.strides(rhs));
          pack(first, from, s.pitch(rhs), FenceScope::GlobalRead);
        }
      });
      branch(group.getMemoryCore(), prime);
      s.fence(FenceScope::Cluster);
    }
    branch(compute, [&] {
      s.transfer(local[0], shared[0], s.number(rows * k), k, k, s.number(1));
      s.fence(FenceScope::SharedRead);
    });
    s.fence(FenceScope::Cluster);

    auto publish = [&](Value row, int64_t count, bool asynchronous) {
      s.transfer(s.address(out, {row, col}, s.strides(out)), rounded,
                 s.number(columns), s.pitch(out), columns, s.number(count), asynchronous);
    };
    // The memory core refills the released shared slot while compute
    // cores prefetch the other slot and consume their current local rows.
    // The cluster fence protects both next-stage reads and next-stage writes.
    auto stage = [&](Value row, int slot, int64_t count, bool nextStage) {
      Value next = s.add(row, step), following = s.add(next, step);
      if (nextStage)
        branch(valid(following), [&] {
          branch(group.getMemoryCore(), [&] { fetch(following, slot); });
        });
      branch(compute, [&] {
        if (nextStage)
          branch(valid(next), [&] {
            s.transfer(local[1 - slot], shared[1 - slot], s.number(k), k, k,
                       live(next), true);
          });
        // A successor implies the preceding panel was full. Its narrow
        // output is disjoint from both activation slots and the FP32
        // accumulator. Drain it while the next product is in flight.
        branch(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, row, zero), [&] {
          publish(b.create<arith::SubIOp>(loc, row, step), rows, true);
        });
        auto product =
            b.create<PanelContractOp>(loc, acc, local[slot], right, filter,
                                      Value{}, count, columns, k, false);
        product->setAttr("denormal-fp-math",
                         b.getStringAttr(kir::getDenormalFpMath(&p.dot)));
        s.fence(FenceScope::Compute);
        s.fence(FenceScope::Transfer);
        b.create<NarrowF16AccumulatorOp>(loc, rounded, acc,
                                         s.number(count * columns));
        s.fence(FenceScope::Compute);
      });
      s.fence(FenceScope::Cluster);
    };
    int64_t full = m - m % (2 * rows), tail = m - full;
    s.loop(zero, s.number(full), s.number(2 * rows), [&](Value row) {
      stage(row, 0, rows, true);
      stage(s.add(row, step), 1, rows, true);
    });
    // Execute only live rows. No synthetic zero products or tail stores.
    if (tail)
      stage(s.number(full), 0, std::min(tail, rows), tail > rows);
    if (tail > rows)
      stage(s.number(full + rows), 1, tail - rows, false);
    // Publish the final full or partial result exactly once per column
    // group before its filter storage is recycled.
    int64_t last = ((m - 1) / rows) * rows;
    branch(compute, [&] {
      publish(s.number(last), m - last, false);
      s.fence(FenceScope::All);
    });
    s.fence(FenceScope::Cluster);
  });
  b.eraseOp(&p.domain);
  return success();
}
} // namespace matrix
} // namespace intentdsl::dsa
