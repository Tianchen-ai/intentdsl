#include "PanelTiling.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::dsa {
using namespace mlir;
using namespace intentdsl::dsa::panel;
namespace {
// Lift independent owners across a carried lane vector. The time axis
// keeps its original order. A reduction eliminates the lane axis but does
// not eliminate the owner axis. A broadcast has the opposite role.
enum Axes { Uniform = 0, Column = 1, Lane = 2, Rectangle = 3 };
struct Recurrence {
  func::FuncOp fn;
  Operation &space;
  Block &body;
  scf::ForOp loop;
  iblock::OrderedSliceWrite publish;
  DenseMap<Value, unsigned> axes;
  SmallVector<Value> slots;
  // A complete bank of lanes can be shared by a column group. Keep
  // whole time strips private when all their addresses are affine.
  SmallVector<Value> streams;
  memref::StoreOp output;
  int64_t stripBytes = 0;
  SmallVector<Value> repeated;
  SmallVector<Operation *> sharedDots;
  int64_t depth, columns, steps, batch, total;
  Recurrence(func::FuncOp f)
      : fn(f), space(f.front().front()), body(space.getRegion(0).front()) {}

  DenseI64ArrayAttr layout(Value v, StringRef key) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front())
      return {};
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), key);
  }
  bool match(const LocalSupply &caps) {
    auto dims = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    auto launch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
    auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
    auto loops = body.getOps<scf::ForOp>();
    auto stores = body.getOps<iblock::OrderedSliceWrite>();
    if (!dims || dims.size() < 2 || dims.size() != body.getNumArguments() ||
        (!launch && !owners) || (launch && launch[1] != 1) ||
        !llvm::hasSingleElement(loops) || !llvm::hasSingleElement(stores) ||
        space.hasAttr("dsa.product_tile"))
      return false;
    loop = *loops.begin();
    publish = *stores.begin();
    if (loop.getNumResults() != 1 ||
        !isa<RankedTensorType>(loop.getResult(0).getType()) ||
        !loop.getResult(0).hasOneUse() ||
        publish->getOperand(0) != loop.getResult(0) ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return false;
    steps = getConstantIntValue(loop.getUpperBound()).value_or(0);
    auto init = loop.getInitArgs()[0].getDefiningOp<OrderedLaneSplat>();
    Value dst = publish->getOperand(1);
    auto shape = layout(dst, "block.shape");
    if (!init || !matchPattern(init->getOperand(0), m_PosZeroFloat()) ||
        !getElementTypeOrSelf(loop.getResult(0)).isF32() ||
        !getElementTypeOrSelf(dst).isF32() || !shape ||
        shape.size() != dims.size() + 1 ||
        publish.getAxis() != dims.size() - 1 ||
        !llvm::equal(publish->getOperands().drop_front(2), body.getArguments()))
      return false;
    depth = shape[dims.size() - 1];
    columns = shape[dims.size()];
    total = launch ? launch[0] : owners.getInt();
    if (steps <= 0 || steps > INT32_MAX || depth < 32 || depth % 32 || depth > 1024 ||
        columns < 32 || columns % 32 || columns > INT32_MAX ||
        total % columns || caps.alignment <= 0)
      return false;
    for (auto [i, axis] : llvm::enumerate(dims.asArrayRef())) {
      auto source = layout(space.getOperand(i), "block.shape");
      if (!source || axis < 0 || size_t(axis) >= source.size() ||
          source[axis] != shape[i + (i + 1 == dims.size())])
        return false;
    }
    DenseSet<int64_t> groups;
    for (auto arg : fn.getArguments()) {
      axes[arg] = Uniform;
      if (!isa<MemRefType>(arg.getType()))
        continue;
      auto alias = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                    "block.alias_group");
      auto sh = layout(arg, "block.shape"), st = layout(arg, "block.strides");
      if (!alias || alias.getInt() < 0 ||
          !groups.insert(alias.getInt()).second || !sh || !st ||
          sh.size() != st.size())
        return false;
      int64_t pitch = 1;
      for (size_t i = sh.size(); i-- > 0;)
        if (sh[i] <= 0 || st[i] != pitch ||
            llvm::MulOverflow(pitch, sh[i], pitch))
          return false;
    }
    for (auto &op : body.without_terminator()) {
      if (&op == loop || &op == publish)
        continue;
      if (isa<arith::ConstantOp>(op))
        axes[op.getResult(0)] = Uniform;
      else if (auto splat = dyn_cast<OrderedLaneSplat>(op)) {
        if (splat->getOperand(1) != dst || splat.getAxis() != publish.getAxis())
          return false;
        axes[op.getResult(0)] = Uniform;
      } else
        return false;
    }
    auto lane = body.getArguments().back();
    auto iv = loop.getInductionVar();
    auto state = loop.getRegionIterArgs().front();
    axes[state] = Rectangle;
    slots.push_back(state);
    unsigned writes = 0, sums = 0;
    bool stage = true, sharedReduction = false;
    auto timeRows = [&](ValueRange indices, bool slice) {
      auto end = indices.size() - (slice ? 0 : 1);
      return end && indices[end - 1] == iv && llvm::count(indices, iv) == 1;
    };
    auto access = [&](Value view, ValueRange indices, bool slice) {
      auto sh = layout(view, "block.shape");
      if (!sh || sh.size() != int64_t(indices.size() + slice) ||
          indices.empty() || (slice && sh[indices.size()] != depth))
        return false;
      for (auto [i, v] : llvm::enumerate(indices)) {
        if (v == iv) {
          if (sh[i] != steps)
            return false;
        } else if (v == lane) {
          if (slice || i + 1 != indices.size() || sh[i] != columns)
            return false;
        } else {
          auto owner = llvm::find(body.getArguments(), v);
          if (owner == body.getArguments().end() ||
              sh[i] != shape[owner - body.getArguments().begin()])
            return false;
        }
      }
      return true;
    };
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        auto ix = store.getIndices();
        if (!access(store.getMemRef(), ix, false) || ix.back() != lane ||
            axes.lookup(store.getValue()) != Column ||
            store.getMemRef() == dst || llvm::count(ix, iv) != 1)
          return false;
        for (auto arg : body.getArguments())
          if (llvm::count(ix, arg) != 1)
            return false;
        for (auto *user : store.getMemRef().getUsers())
          if (user != &op && user != &space)
            return false;
        stage &= timeRows(ix, false);
        output = store;
        ++writes;
        continue;
      }
      if (op.getNumResults() != 1)
        return false;
      Value out = op.getResult(0);
      unsigned kind = Uniform;
      if (auto read = dyn_cast<OrderedSliceRead>(op)) {
        if (read.getView() == dst ||
            read.getAxis() != read.getIndices().size() ||
            !access(read.getView(), read.getIndices(), true))
          return false;
        kind = Lane;
        stage &= timeRows(read.getIndices(), true);
        streams.push_back(out);
      } else if (auto read = dyn_cast<memref::LoadOp>(op)) {
        if (read.getMemRef() == dst ||
            !access(read.getMemRef(), read.getIndices(), false))
          return false;
        kind = read.getIndices().back() == lane ? Column : Uniform;
        stage &= kind == Column && timeRows(read.getIndices(), false);
        streams.push_back(out);
      } else if (auto splat = dyn_cast<OrderedLaneSplat>(op)) {
        if (op.getOperand(1) != dst || splat.getAxis() != publish.getAxis())
          return false;
        axes[out] = axes.lookup(op.getOperand(0));
        continue;
      } else if (isa<OrderedLaneSum>(op)) {
        if (!kir::hasFastMath(&op, arith::FastMathFlags::reassoc))
          return false;
        auto arg = op.getOperand(0);
        if (axes.lookup(arg) == Lane && depth == 32 && arg.hasOneUse() &&
            getElementTypeOrSelf(arg).isF32()) {
          sharedReduction = true;
          kind = Uniform;
        } else if (axes.lookup(arg) == Rectangle)
          kind = Column;
        else
          return false;
        ++sums;
      } else if (isa<arith::MulFOp, arith::AddFOp, arith::SubFOp, arith::ExtFOp,
                     arith::TruncFOp, math::ExpOp>(op)) {
        for (Value x : op.getOperands()) {
          if (!axes.count(x))
            return false;
          kind |= axes.lookup(x);
        }
        if ((isa<math::ExpOp>(op) && kind != Uniform) ||
            (isa<arith::TruncFOp>(op) && kind != Column))
          return false;
        if (kind == Rectangle && op.getNumOperands() == 2 &&
            axes.lookup(op.getOperand(0)) != axes.lookup(op.getOperand(1)) &&
            axes.lookup(op.getOperand(0)) && axes.lookup(op.getOperand(1)) &&
            !isa<arith::MulFOp>(op))
          return false;
      } else
        return false;
      auto e = getElementTypeOrSelf(out);
      if (!(e.isF32() || e.isBF16() || e.isF16()) ||
          (kind == Uniform && isa<RankedTensorType>(out.getType())))
        return false;
      axes[out] = kind;
      if (kind)
        slots.push_back(out);
    }
    if (!sums || writes != 1 ||
        axes.lookup(loop.getYieldedValues().front()) != Rectangle)
      return false;
    // Periodic scale consumes complete cycles. Two adjacent 32-wide rows
    // share one 64-element cycle. The single-row sum is evaluated once,
    // even when every column uses it.
    if (depth % 64 && (depth != 32 || !sharedReduction))
      return false;
    for (batch = 64; batch >= 32; batch /= 2) {
      if (columns % batch || (!sharedReduction && total / batch < caps.consumers))
        continue;
      auto bytesFor = [&](int64_t elements, int64_t bytes) {
        return int64_t(llvm::alignTo(elements * bytes, caps.alignment));
      };
      int64_t bytes = 2 * bytesFor(batch * depth, 4) + bytesFor(batch, 2);
      if (depth == 32)
        bytes += bytesFor(depth * 2, 4);
      for (auto x : slots)
        bytes += llvm::alignTo(
            elements(axes.lookup(x)) *
                getElementTypeOrSelf(x).getIntOrFloatBitWidth() / 8,
            caps.alignment);
      auto limit = std::min(caps.budget, caps.capacity);
      if (stage && bytes <= limit && steps <= limit / batch) {
        int64_t strips = bytesFor(steps * batch, output.getValue().getType().getIntOrFloatBitWidth() / 8);
        for (auto x : streams)
          strips += bytesFor(steps * elements(axes.lookup(x)),
                             getElementTypeOrSelf(x).getIntOrFloatBitWidth() / 8);
        if (strips <= limit - bytes) {
          stripBytes = strips;
          if (depth == 32) {
            // The two copies form a legal native scale period. Prepare
            // each repeated input once for the entire strip if it fits.
            for (auto x : streams) {
              auto size = bytesFor(steps * 2 * depth, 4);
              if (axes.lookup(x) == Lane && getElementTypeOrSelf(x).isF32() &&
                  size <= limit - bytes - stripBytes &&
                  llvm::any_of(x.getUsers(), [&](Operation *op) {
                    return isa<arith::MulFOp>(op) && axes.lookup(op->getResult(0)) == Rectangle;
                  })) {
                repeated.push_back(x);
                stripBytes += size;
              }
            }
            // Move only dots of two unmodified streams. The incoming
            // state and all functions of that state stay in time order.
            for (auto sum : loop.getBody()->getOps<OrderedLaneSum>()) {
              Value arg = sum->getOperand(0);
              auto *op = arg.getDefiningOp();
              auto size = bytesFor(steps, 4) +
                          (sharedDots.empty() ? 2 * bytesFor(steps * depth, 4) : 0);
              if (steps % 32 || axes.lookup(arg) != Lane ||
                  !op || !isa<arith::MulFOp>(op) || !arg.hasOneUse() ||
                  !llvm::all_of(op->getOperands(), [&](Value v) {
                    return llvm::is_contained(streams, v) && axes.lookup(v) == Lane;
                  }) || size > limit - bytes - stripBytes)
                continue;
              sharedDots.push_back(sum);
              stripBytes += size;
            }
          }
          return true;
        }
      }
      if (bytes <= limit && total / batch >= caps.consumers)
        return true;
    }
    return false;
  }

  int64_t elements(unsigned k) const {
    return (k & Column ? batch : 1) * (k & Lane ? depth : 1);
  }

  LogicalResult emit(RewriterBase &b, const TargetProfile &profile) {
    panel::PanelTiling t(fn, profile, b);
    auto loc = t.loc;
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(&space);
    auto schedule = b.create<OwnerScheduleOp>(
        loc, total, batch, profile.services.get<LocalSupply>()->consumers, 0,
        0);
    b.createBlock(&schedule.getBody());
    auto i64 = b.getI64Type();
    auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
    t.constantAnchor = range;
    LocalMemory memory(fn);
    unsigned slot = 0;
    auto local = [&](Type e, int64_t count) -> Value {
      memory.privateBuffer("carry_" + std::to_string(slot++), e, count);
      return b.create<LocalAllocOp>(
          loc, t.pointer(e, b.getStringAttr("private")), count);
    };
    IRMapping map;
    for (Value x : slots)
      map.map(x, local(getElementTypeOrSelf(x), elements(axes.lookup(x))));
    auto scratch = local(b.getF32Type(), depth * batch);
    auto narrow = local(b.getBF16Type(), batch);
    auto packed = local(b.getF32Type(), depth * batch);
    Value cycle;
    if (depth == 32)
      cycle = local(b.getF32Type(), depth * 2);
    DenseMap<Value, Value> saved;
    DenseMap<Value, Value> cycles;
    DenseMap<Operation *, Value> folded;
    DenseSet<Operation *> lifted;
    Value terms, temporary;
    for (auto x : repeated)
      cycles[x] = local(b.getF32Type(), steps * depth * 2);
    if (!sharedDots.empty()) {
      terms = local(b.getF32Type(), steps * depth);
      temporary = local(b.getF32Type(), steps * depth);
      for (auto *sum : sharedDots) {
        lifted.insert(sum->getOperand(0).getDefiningOp());
        folded[sum] = local(b.getF32Type(), steps);
      }
    }
    Value results;
    if (stripBytes) {
      for (Value x : streams)
        saved[x] = local(getElementTypeOrSelf(x), steps * elements(axes.lookup(x)));
      results = local(output.getValue().getType(), steps * batch);
    }
    auto finalView = publish->getOperand(1);
    auto dims = layout(finalView, "block.shape");
    auto zero = t.cI64(0), one = t.cI64(1), m = t.cI64(batch),
         k = t.cI64(depth), cells = t.cI64(batch * depth);
    for (auto &op : body.without_terminator()) {
      if (isa<arith::ConstantOp>(op))
        b.clone(op, map);
      if (isa<OrderedLaneSplat>(op))
        map.map(op.getResult(0), map.lookupOrDefault(op.getOperand(0)));
    }
    // Defer a pure, single-use next-state add until all consumers of
    // the incoming state have read it. Only the final add writes in place.
    auto next = loop.getYieldedValues().front();
    auto *advance = next.getDefiningOp();
    auto incoming = loop.getRegionIterArgs().front();
    if (!stripBytes || !advance || !isa<arith::AddFOp>(advance) || !next.hasOneUse() ||
        !llvm::is_contained(advance->getOperands(), incoming) ||
        axes.lookup(advance->getOperand(0)) != Rectangle ||
        axes.lookup(advance->getOperand(1)) != Rectangle)
      advance = nullptr;
    SmallVector<Operation *> program;
    for (auto &op : loop.getBody()->without_terminator())
      if (&op != advance && !lifted.contains(&op))
        program.push_back(&op);
    if (advance)
      program.push_back(advance);
    Value publication = output.getValue();
    bool direct = stripBytes && publication.hasOneUse() &&
                  publication.getDefiningOp<arith::AddFOp>() &&
                  publication.getType().isF32();
    t.forLoop(
        range.getId(), range.getLimit(), range.getStride(), [&](Value job) {
          Value first = t.mul(job, m);
          auto args = body.getArguments();
          int64_t pitch = 1;
          for (size_t i = args.size(); i-- > 0;) {
            int64_t size = dims[i + (i + 1 == args.size())];
            auto index = b.create<arith::RemSIOp>(
                loc, b.create<arith::DivSIOp>(loc, first, t.cI64(pitch)),
                t.cI64(size));
            map.map(args[i], t.toIdx(index));
            pitch *= size;
          }
          auto address = [&](Value view, ValueRange ix, int skip = -1) {
            SmallVector<Value> coords, strides;
            for (auto [i, x] : llvm::enumerate(ix)) {
              coords.push_back(t.toI64(map.lookup(x)));
              strides.push_back(t.cI64(t.dimAttr(
                  view, "block.strides", i + (int(i) >= skip && skip >= 0))));
            }
            return t.makeAddr(view, coords, strides);
          };
          auto state = map.lookup(loop.getRegionIterArgs().front());
          auto strip = [&](Value view, ValueRange ix, Value slab, int64_t width, bool write) {
            map.map(loop.getInductionVar(), t.toIdx(zero));
            Value base = address(view, ix);
            size_t time = llvm::find(ix, loop.getInductionVar()) - ix.begin();
            int64_t stride = layout(view, "block.strides")[time];
            Value src = write ? slab : base, dst = write ? base : slab;
            if (width == stride)
              t.transfer(dst, src, t.cI64(width * steps));
            else
              b.create<StridedTransferOp>(loc, dst, src, t.cI64(width),
                  t.cI64(write ? stride : width), t.cI64(write ? width : stride),
                  t.cI64(steps - 1), false);
          };
          if (stripBytes)
            for (auto x : streams) {
              if (auto read = x.getDefiningOp<OrderedSliceRead>())
                strip(read.getView(), read.getIndices(), saved.lookup(x), depth, false);
              else {
                auto load = x.getDefiningOp<memref::LoadOp>();
                strip(load.getMemRef(), load.getIndices(), saved.lookup(x), batch, false);
              }
            }
          t.fillVec(state, cells, t.cF32(0));
          t.fence(FenceScope::All);
          for (auto x : repeated) {
            auto pair = cycles.lookup(x);
            for (Value to : {pair, t.offset(pair, k)})
              b.create<StridedTransferOp>(loc, to, saved.lookup(x), k,
                  t.cI64(depth * 2), k, t.cI64(steps - 1), false);
          }
          for (auto *sum : sharedDots) {
            auto *mul = sum->getOperand(0).getDefiningOp();
            emitLocalMap(b, *mul, terms, t.cI64(depth * steps), true,
                         {saved.lookup(mul->getOperand(0)), saved.lookup(mul->getOperand(1))});
            b.create<TransposePanelOp>(loc, temporary, terms, t.cI64(steps), k);
            b.create<ColumnSumOp>(loc, folded.lookup(sum), temporary, k, t.cI64(steps));
          }
          if (!repeated.empty() || !sharedDots.empty())
            t.fence(FenceScope::All);
          t.forLoop(zero, t.cI64(steps), one, [&](Value pos) {
            map.map(loop.getInductionVar(), t.toIdx(pos));
            bool usedScratch = false;
            for (auto *instruction : program) {
              auto &op = *instruction;
              if (auto write = dyn_cast<memref::StoreOp>(op)) {
                if (direct)
                  continue;
                if (stripBytes) {
                  t.fence(FenceScope::Compute);
                  t.transfer(t.offset(results, t.mul(pos, m)), map.lookup(write.getValue()), m);
                  continue;
                }
                t.fence(FenceScope::Compute);
                t.transfer(address(write.getMemRef(), write.getIndices()),
                           map.lookup(write.getValue()), m);
                t.fence(FenceScope::Transfer);
                continue;
              }
              Value out = op.getResult(0);
              unsigned kind = axes.lookup(out);
              if (isa<OrderedLaneSplat>(op)) {
                map.map(out, map.lookupOrDefault(op.getOperand(0)));
                continue;
              }
              if (stripBytes && saved.count(out)) {
                auto pitch = kind == Lane ? k : m;
                map.map(out, t.offset(saved.lookup(out), t.mul(pos, pitch)));
                continue;
              }
              if (!kind && isa<OrderedLaneSum>(op)) {
                if (auto sums = folded.lookup(&op)) {
                  map.map(out, t.loadAt(sums, pos));
                  continue;
                }
                auto sum = b.create<FragmentSumOp>(
                    loc, b.getF32Type(), map.lookup(op.getOperand(0)), k);
                map.map(out, sum.getResult());
                continue;
              }
              if (!kind) {
                b.clone(op, map);
                continue;
              }
              Value dst = map.lookup(out);
              if (&op == advance)
                dst = state;
              else if (direct && out == publication)
                dst = t.offset(results, t.mul(pos, m));
              if (auto read = dyn_cast<OrderedSliceRead>(op)) {
                t.transfer(dst, address(read.getView(), read.getIndices()), k);
                t.fence(FenceScope::Transfer);
              } else if (auto read = dyn_cast<memref::LoadOp>(op)) {
                t.transfer(dst, address(read.getMemRef(), read.getIndices()),
                           m);
                t.fence(FenceScope::Transfer);
              } else if (isa<OrderedLaneSum>(op)) {
                auto input = map.lookup(op.getOperand(0));
                usedScratch = true;
                if (stripBytes && depth == 32) {
                  // Complete strips have no live tail or incoming seed.
                  // Keep the reduction and its consumers on the compute
                  // queue instead of materializing a scalar handoff.
                  b.create<TransposePanelOp>(loc, scratch, input, m, k);
                  b.create<ColumnSumOp>(loc, dst, scratch, k, m);
                } else {
                  auto add = b.create<arith::AddFOp>(
                      loc, t.cF32(0), t.cF32(1), arith::FastMathFlags::reassoc);
                  emitPanelReduction(b, *add, dst, scratch, input, m, k, k, {}, 0);
                  b.eraseOp(add);
                  t.fence(FenceScope::Compute);
                }
              } else {
                SmallVector<Value> inputs;
                for (auto x : op.getOperands())
                  inputs.push_back(map.lookupOrDefault(x));
                auto lhs = axes.lookup(op.getOperand(0));
                auto rhs = op.getNumOperands() == 2
                               ? axes.lookup(op.getOperand(1))
                               : lhs;
                if (kind == Rectangle && depth == 32 &&
                    (lhs == Lane || rhs == Lane)) {
                  Value scale = inputs[lhs != Lane], data = inputs[lhs == Lane];
                  Value pattern = cycle;
                  if (auto pair = cycles.lookup(op.getOperand(lhs != Lane)))
                    pattern = t.offset(pair, t.mul(pos, t.cI64(2 * depth)));
                  else {
                    t.fence(FenceScope::All);
                    b.create<StridedTransferOp>(loc, cycle, scale, k, k, zero, one, false);
                  }
                  if (lhs == Column || rhs == Column) {
                    // Repeat the column vector over lanes, then transpose
                    // as in a grouped normalized projection.
                    // A staged column is read-only. Before the first use
                    // the previous step's fence covers all scratch users.
                    if (!saved.count(op.getOperand(lhs == Lane)) || usedScratch)
                      t.fence(FenceScope::All);
                    usedScratch = true;
                    b.create<StridedTransferOp>(loc, scratch, data, m, m, zero,
                                                t.cI64(depth - 1), false);
                    t.fence(FenceScope::All);
                    b.create<TransposePanelOp>(loc, packed, scratch, k, m);
                    data = packed;
                  }
                  if (pattern == cycle)
                    t.fence(FenceScope::All);
                  b.create<PeriodicScaleOp>(loc, dst, data, pattern, cells, t.cI64(depth * 2));
                } else if (kind == Rectangle && (lhs == Column || rhs == Column)) {
                  t.fence(FenceScope::All);
                  t.forLoop(zero, m, one, [&](Value i) {
                    auto part = [&](Value a, unsigned axis) {
                      if (axis == Column)
                        return t.loadAt(a, i);
                      return axis == Lane ? a : t.offset(a, t.mul(i, k));
                    };
                    emitLocalMap(b, op, t.offset(dst, t.mul(i, k)), k, true,
                                 {part(inputs[0], lhs), part(inputs[1], rhs)});
                  });
                } else if (kind == Rectangle && (lhs == Lane || rhs == Lane)) {
                  b.create<PeriodicScaleOp>(loc, dst, inputs[lhs == Lane],
                                            inputs[lhs != Lane], cells, k);
                } else {
                  emitLocalMap(
                      b, op, dst, t.cI64(elements(kind)), true, inputs, {},
                      getElementTypeOrSelf(out).isBF16() ? narrow : Value{});
                }
              }
            }
            t.fence(FenceScope::All);
            if (!advance) {
              t.transfer(state, map.lookup(next), cells);
              t.fence(FenceScope::All);
            }
          });
          if (stripBytes)
            strip(output.getMemRef(), output.getIndices(), results, batch, true);
          b.create<TransposePanelOp>(loc, packed, state, m, k);
          t.fence(FenceScope::All);
          b.create<StridedTransferOp>(
              loc, address(finalView, args, publish.getAxis()), packed, m,
              t.cI64(columns), m, t.cI64(depth - 1), false);
          t.fence(FenceScope::Transfer);
        });
    b.eraseOp(&space);
    return memory.bind(fn, true);
  }
};
} // namespace

std::optional<RecurrenceTraffic>
recurrenceTraffic(func::FuncOp fn, const TargetProfile &profile) {
  auto caps = profile.services.get<LocalSupply>();
  Recurrence rec(fn);
  if (!caps || !rec.match(*caps))
    return {};
  RecurrenceTraffic t{rec.batch, rec.depth, rec.steps, 0, 0, 0};
  t.stripBytes = rec.stripBytes;
  for (auto &op : rec.loop.getBody()->without_terminator()) {
    if (auto store = dyn_cast<memref::StoreOp>(op))
      t.columnBytes += store.getValue().getType().getIntOrFloatBitWidth() / 8;
    else if (isa<OrderedSliceRead, memref::LoadOp>(op)) {
      auto out = op.getResult(0);
      auto bytes = getElementTypeOrSelf(out).getIntOrFloatBitWidth() / 8;
      auto role = rec.axes.lookup(out);
      if (role == Column)
        t.columnBytes += bytes;
      else
        t.sharedBytes += bytes * (role == Lane ? rec.depth : 1);
    } else
      continue;
    ++t.requests;
  }
  return t;
}

LogicalResult groupLaneRecurrence(func::FuncOp fn, const TargetProfile &profile,
                                  RewriterBase &b) {
  auto caps = profile.services.get<LocalSupply>();
  Recurrence rec(fn);
  if (!caps || !rec.match(*caps))
    return success();
  return rec.emit(b, profile);
}
} // namespace intentdsl::dsa
