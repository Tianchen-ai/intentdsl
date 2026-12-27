#include "PanelTiling.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
// Bind a register-panel program to private activation and weight storage.
// Only rectangle reads and publications reach external memory. A loop
// argument denotes a private slot that survives the ordered back edge.
struct CarryStorage {
  func::FuncOp fn;
  Operation &program;
  OpBuilder b;
  Location loc;
  LocalMemory memory;
  IRMapping map;
  scf::ForOp jobs;
  unsigned serial = 0;
  Value temp, work, partial;
  DenseMap<Type, Value> filters, packed;
  bool solve;
  struct Slot {
    Value ptr;
    int64_t elements;
    Operation *end;
  };
  SmallVector<Slot> slots;
  CarryStorage(func::FuncOp f)
      : fn(f), program(f.front().front()), b(&program), loc(fn.getLoc()),
        memory(f), solve(program.hasAttr("block.panel_solve")) {}
  Value num(int64_t x) { return b.create<arith::ConstantIntOp>(loc, x, 64); }
  Value idx(Value v) {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  }
  void fence() { b.create<FenceOp>(loc, FenceScope::All); }
  Value alloc(Type type, int64_t n, StringRef where = "private") {
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPoint(jobs);
    memory.add("panel_" + std::to_string(serial++), where, type, n);
    auto ptr = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                               b.getStringAttr(where));
    return b.create<LocalAllocOp>(loc, ptr, n);
  }
  Value alloc(RankedTensorType t) {
    return alloc(t.getElementType(), t.getNumElements());
  }
  // Reshapes and broadcasts are views. A physical slot cannot be reused
  // before the last consumer of any view. A carried value has a back edge
  // and stays private for the whole job.
  Operation *lastUse(Value value) {
    auto *end = value.getDefiningOp();
    for (auto *use : value.getUsers()) {
      auto k = use->getName().stripDialect();
      auto *until = k == "reshape" || k == "tile_broadcast" || k == "transpose"
                        ? lastUse(use->getResult(0))
                        : use;
      if (end->isBeforeInBlock(until))
        end = until;
    }
    return end;
  }
  Value buffer(Value value) {
    auto t = cast<RankedTensorType>(value.getType());
    if (!solve)
      return alloc(t);
    auto *end = lastUse(value);
    for (auto &slot : slots) {
      if (slot.elements < t.getNumElements() ||
          getElementTypeOrSelf(slot.ptr) != t.getElementType() ||
          !slot.end->isBeforeInBlock(value.getDefiningOp()))
        continue;
      slot.end = end;
      return slot.ptr;
    }
    auto ptr = alloc(t);
    slots.push_back({ptr, t.getNumElements(), end});
    return ptr;
  }
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value mul(Value a, int64_t n) {
    return b.create<arith::MulIOp>(loc, a, num(n));
  }
  Value offset(Value base, Value index) {
    return b.create<LinearAddressOp>(loc, base.getType(), base,
                                     ValueRange{index}, ValueRange{num(1)});
  }
  Value fp(float x) {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x));
  }
  template <typename F> void loop(Value upper, F body) {
    auto l = b.create<scf::ForOp>(loc, idx(num(0)), idx(upper), idx(num(1)));
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPointToStart(l.getBody());
    body(b.create<arith::IndexCastOp>(loc, b.getI64Type(), l.getInductionVar())
             .getResult());
  }
  template <typename Op>
  void binary(Value dst, Value x, Value y, int64_t width) {
    auto n = num(width);
    auto apply = b.create<LocalMapOp>(loc, dst, n, n, b.getUnitAttr(),
                                      DenseI64ArrayAttr{}, DenseI64ArrayAttr{},
                                      Value{}, ValueRange{x, y});
    OpBuilder::InsertionGuard save(b);
    auto *body = b.createBlock(&apply.getBody());
    Value a = body->addArgument(b.getF32Type(), loc);
    Value c = body->addArgument(b.getF32Type(), loc);
    emitLocalYield(b, loc, b.create<Op>(loc, a, c));
  }
  // Supply complete filter banks. Only a narrow output needs repacking
  // from the native bank pitch to the author's row pitch.
  void dot(Operation &op, Value dst, Value lhs, Value rhs, int64_t m, int64_t n,
           int64_t k, bool transposed = false) {
    auto element = getElementTypeOrSelf(lhs);
    auto filter = filters.lookup(element), weights = packed.lookup(element);
    if (!transposed) {
      b.create<TransposePanelOp>(loc, weights, rhs, num(k), num(n));
      fence();
    } else
      weights = rhs;
    for (int64_t j = 0; j < n; j += 64) {
      auto matrix = j ? offset(weights, num(j * k)) : weights;
      b.create<TransferOp>(loc, filter, matrix, num(64 * k), false);
      emitPanelContract(b, op, n == 64 ? dst : partial, lhs, matrix, filter, m,
                        64, k, false, false);
      fence();
      if (n != 64) {
        b.create<StridedTransferOp>(loc, offset(dst, num(j)), partial, num(64),
                                    num(n), num(64), num(m - 1), false);
        fence();
      }
    }
  }
  // Each diagonal leaf owns a contiguous, vector-aligned row. Forward
  // substitution reads only solved rows of the same leaf. The off-diagonal
  // block uses two FP32 bank products and never leaves private storage.
  void inverse(Operation &op, Value src, Value dst, int64_t n, int64_t leaf) {
    auto z = fp(0), unit = fp(1);
    b.create<LocalFillOp>(loc, dst, num(n * n), z);
    fence();
    loop(num(n), [&](Value i) {
      b.create<StoreElementOp>(loc, dst, mul(i, n + 1), unit);
    });
    fence();
    Value term = alloc(b.getF32Type(), leaf);
    Value left = alloc(b.getF32Type(), n * n / 4);
    Value right = alloc(b.getF32Type(), n * 32);
    Value middle = alloc(b.getF32Type(), n * 32);
    auto copy = [&](Value out, Value in, int64_t width, int64_t p, int64_t q,
                    int64_t rows) {
      b.create<StridedTransferOp>(loc, out, in, num(width), num(p), num(q),
                                  num(rows - 1), false);
      fence();
    };
    auto solvePart = [&](auto &&self, int64_t first, int64_t size) -> void {
      int64_t base = first * (n + 1);
      if (size == leaf) {
        loop(num(size), [&](Value i) {
          auto at = add(num(base), mul(i, n));
          auto row = offset(dst, at);
          loop(i, [&](Value j) {
            Value a =
                b.create<LoadElementOp>(loc, b.getF32Type(), src, add(at, j));
            Value prior = offset(dst, add(num(base), mul(j, n)));
            binary<arith::MulFOp>(term, prior, a, leaf);
            binary<arith::SubFOp>(row, row, term, leaf);
          });
        });
        fence();
        return;
      }
      int64_t h = size / 2;
      self(self, first, h);
      self(self, first + h, h);
      // The extra columns are padding of the RHS only. They never
      // contribute to the h live result columns.
      auto below = num(base + h * n);
      copy(left, offset(src, below), h, h, n, h);
      b.create<LocalFillOp>(loc, right, num(h * 64), z);
      fence();
      copy(right, offset(dst, num(base)), h, 64, n, h);
      dot(op, middle, left, right, h, 64, h);
      copy(left, offset(dst, num(base + h * (n + 1))), h, h, n, h);
      dot(op, right, left, middle, h, 64, h);
      binary<arith::MulFOp>(right, right, fp(-1), h * 64);
      fence();
      copy(offset(dst, below), right, h, n, 64, h);
    };
    solvePart(solvePart, 0, n);
  }
  LogicalResult select(mlir::arith::SelectOp op, Value dst) {
    auto cmp = op.getCondition().getDefiningOp<arith::CmpIOp>();
    auto axis = [](Value v, int64_t expected) {
      auto d = v.getDefiningOp<iblock::TileBroadcast>();
      return d && d.getAxisAttr().getInt() == expected &&
             d.getValue().getDefiningOp<iblock::TileAxis>();
    };
    auto fill = map.lookup(op.getFalseValue());
    auto dims = cast<RankedTensorType>(op.getType());
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sge ||
        !axis(cmp.getLhs(), 0) || !axis(cmp.getRhs(), 1) ||
        !matchPattern(fill, m_PosZeroFloat()) || dims.getRank() != 2 ||
        dims.getDimSize(0) != dims.getDimSize(1))
      return op.emitError("expected a zero-filled inclusive lower panel");
    auto src = map.lookup(op.getTrueValue());
    int64_t n = dims.getDimSize(0);
    b.create<LocalFillOp>(loc, dst, num(n * n), fill);
    fence();
    loop(num(n), [&](Value i) {
      auto begin = mul(i, n);
      b.create<TransferOp>(loc, offset(dst, begin), offset(src, begin),
                           add(i, num(1)), false);
    });
    fence();
    return success();
  }
  void pointwise(Operation &op, RankedTensorType ty, Value dst) {
    SmallVector<int64_t> axes;
    for (auto x : op.getOperands()) {
      auto bcast = x.getDefiningOp<iblock::TileBroadcast>();
      axes.push_back(bcast ? bcast.getAxisAttr().getInt() : -2);
    }
    bool rows = llvm::any_of(axes, [](auto x) { return x >= 0; });
    int64_t width = rows ? ty.getDimSize(1) : ty.getNumElements();
    auto issue = [&](Value row) {
      SmallVector<Value> inputs;
      auto start = row ? mul(row, width) : Value{};
      for (auto [x, axis] : llvm::zip(op.getOperands(), axes)) {
        auto input = map.lookup(x);
        if (axis == 0)
          input =
              b.create<LoadElementOp>(loc, getElementTypeOrSelf(x), input, row);
        else if (row && axis == -2)
          input = offset(input, start);
        inputs.push_back(input);
      }
      Value scratch = ty.getElementType().isBF16() ? temp
                      : isa<math::ExpOp>(op)       ? work
                                                   : Value{};
      emitLocalMap(b, op, row ? offset(dst, start) : dst, num(width), true,
                   inputs, {}, scratch);
    };
    if (rows)
      loop(num(ty.getDimSize(0)), issue);
    else
      issue({});
    fence();
  }
  Value address(Value view, ValueRange coords, ArrayRef<int64_t> dims) {
    auto slot = cast<BlockArgument>(view).getArgNumber();
    auto strides =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
    SmallVector<Value> indices, pitch;
    for (auto [i, v] : llvm::enumerate(coords)) {
      indices.push_back(map.lookup(v));
      pitch.push_back(num(strides[i] * (dims.empty() ? 1 : dims[i])));
    }
    auto ptr =
        MemRefType::get({ShapedType::kDynamic}, getElementTypeOrSelf(view),
                        AffineMap{}, b.getStringAttr("external"));
    return b.create<LinearAddressOp>(loc, ptr, view, indices, pitch);
  }
  LogicalResult rect(Operation &op, bool write) {
    Value v = write ? op.getOperand(1) : op.getResult(0),
          base = op.getOperand(0);
    auto t = cast<RankedTensorType>(v.getType());
    auto dims = t.getShape();
    auto slot = cast<BlockArgument>(base).getArgNumber();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto strides =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
    if (!shape || !strides || dims.size() != shape.size() || dims.size() < 2 ||
        strides.asArrayRef().back() != 1)
      return op.emitError("expected a panel with a contiguous inner axis");
    int64_t row = -1;
    for (auto [axis, extent] : llvm::enumerate(dims.drop_back()))
      if (extent > 1) {
        if (row >= 0)
          return op.emitError("expected one outer panel dimension");
        row = axis;
      }
    if (row < 0)
      row = dims.size() - 2;
    int64_t n = dims.back(), m = dims[row], pitch = strides[row];
    if (n <= 0 || m <= 0 || pitch < n || shape[dims.size() - 1] % n)
      return op.emitError("expected complete independent panel columns");
    auto ix = op.getOperands().drop_front(write ? 2 : 1);
    auto ext = address(base, ix, dims);
    Value local = write ? map.lookup(v) : buffer(v);
    Value dst = write ? ext : local, src = write ? local : ext;
    Value active = num(m);
    if (shape[row] % m) {
      auto start = b.create<arith::MulIOp>(loc, map.lookup(ix[row]), active);
      auto available = b.create<arith::SubIOp>(loc, num(shape[row]), start);
      active = b.create<arith::MinSIOp>(loc, active, available);
      if (!write) {
        auto zero =
            b.create<arith::ConstantOp>(loc, b.getZeroAttr(t.getElementType()));
        b.create<LocalFillOp>(loc, local, num(m * n), zero);
        fence();
      }
    }
    if (pitch == n)
      b.create<TransferOp>(loc, dst, src,
                           b.create<arith::MulIOp>(loc, active, num(n)), false);
    else
      b.create<StridedTransferOp>(
          loc, dst, src, num(n), num(write ? pitch : n), num(write ? n : pitch),
          b.create<arith::SubIOp>(loc, active, num(1)), false);
    fence();
    if (!write)
      map.map(v, local);
    return success();
  }
  LogicalResult emit(Block &body) {
    for (Operation &op : body.without_terminator()) {
      auto name = op.getName().stripDialect();
      if (name == "tile_pid")
        continue;
      if (name == "rect_read" || name == "rect_write") {
        if (failed(rect(op, name == "rect_write")))
          return failure();
        continue;
      }
      if (name == "tile_write" && op.getNumOperands() == 3 &&
          !isa<ShapedType>(op.getOperand(2).getType())) {
        b.create<StoreElementOp>(loc, map.lookup(op.getOperand(1)), num(0),
                                 map.lookup(op.getOperand(2)));
        continue;
      }
      if (op.getNumResults() != 1)
        return op.emitError("expected one panel result");
      auto v = op.getResult(0);
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      auto get = [&](unsigned i) { return map.lookup(op.getOperand(i)); };
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        Value state = get(3);
        auto sweep =
            b.create<scf::ForOp>(loc, idx(get(0)), idx(get(1)), idx(get(2)));
        {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToStart(sweep.getBody());
          Value i = b.create<arith::IndexCastOp>(loc, b.getI32Type(),
                                                 sweep.getInductionVar());
          map.map(loop.getInductionVar(), i);
          map.map(loop.getRegionIterArgs()[0], state);
          if (failed(emit(*loop.getBody())))
            return failure();
          auto next = map.lookup(loop.getYieldedValues()[0]);
          if (state != next)
            b.create<TransferOp>(loc, state, next, num(ty.getNumElements()),
                                 false);
          fence();
        }
        map.map(v, state);
      } else if (name == "tile_address") {
        map.map(v,
                address(op.getOperand(0), op.getOperands().drop_front(), {}));
      } else if (name == "tile_read" && !ty) {
        map.map(v, b.create<LoadElementOp>(loc, v.getType(), get(1), num(0))
                       .getResult());
      } else if (!ty && (op.getName().getDialectNamespace() == "arith" ||
                         isa<math::ExpOp>(op))) {
        b.clone(op, map);
      } else if (auto element = dyn_cast<iblock::PanelElement>(op)) {
        map.map(v, b.create<LoadElementOp>(loc, v.getType(), get(0),
                                           num(element.getPosition()))
                       .getResult());
      } else if (auto lower = dyn_cast<iblock::UnitLowerInverse>(op)) {
        if (ty.getDimSize(0) > 128 || lower.getLeaf() != 32)
          return op.emitError("expected vector-aligned inverse leaves and one "
                              "filter bank per update");
        auto dst = buffer(v);
        inverse(op, get(0), dst, ty.getDimSize(0), lower.getLeaf());
        map.map(v, dst);
      } else if (name == "scan_sum") {
        auto dst = buffer(v);
        auto n = num(ty.getNumElements());
        auto scan = b.create<InclusiveScanOp>(loc, dst, get(0), work, n, n);
        kir::setFastMathFlags(scan, kir::getFastMathFlags(&op));
        fence();
        map.map(v, dst);
      } else if (solve && (name == "tile_axis" || isa<arith::CmpIOp>(op) ||
                           (name == "tile_broadcast" &&
                            ty.getElementType().isInteger(64)))) {
        // The lane ramp and its comparison are folded into the transfer length.
        continue;
      } else if (auto masked = dyn_cast<arith::SelectOp>(op)) {
        auto dst = buffer(v);
        if (failed(select(masked, dst)))
          return failure();
        map.map(v, dst);
      } else if (name == "reshape") {
        map.map(v, get(0));
      } else if (name == "tile_broadcast") {
        if (!solve && &body == &program.getRegion(0).front()) {
          Value seed = alloc(ty);
          b.create<LocalFillOp>(loc, seed, num(ty.getNumElements()), get(0));
          fence();
          map.map(v, seed);
        } else
          map.map(v, get(0));
      } else if (name == "transpose") {
        if (solve && llvm::all_of(v.getUses(), [](OpOperand &use) {
              return use.getOperandNumber() == 1 &&
                     use.getOwner()->getName().stripDialect() == "tile_dot";
            })) {
          map.map(v, get(0));
          continue;
        }
        auto dst = buffer(v);
        b.create<TransposePanelOp>(loc, dst, get(0), num(ty.getDimSize(1)),
                                   num(ty.getDimSize(0)));
        fence();
        map.map(v, dst);
      } else if (name == "tile_dot") {
        auto left = cast<RankedTensorType>(op.getOperand(0).getType());
        int64_t m = ty.getDimSize(0), n = ty.getDimSize(1),
                k = left.getDimSize(1);
        if (n % 64 || k % 32 || op.getNumOperands() != 2 ||
            op.getAttrOfType<BoolAttr>("transpose_rhs").getValue())
          return op.emitError("unsupported carry contraction layout");
        auto dst = buffer(v);
        auto trans = op.getOperand(1).getDefiningOp<iblock::MatrixTranspose>();
        dot(op, dst, get(0), get(1), m, n, k,
            solve && trans &&
                llvm::all_of(trans.getResult().getUses(), [](OpOperand &use) {
                  return use.getOperandNumber() == 1 &&
                         use.getOwner()->getName().stripDialect() == "tile_dot";
                }));
        map.map(v, dst);
      } else if (ty && isa<arith::ExtFOp, arith::TruncFOp, arith::SubFOp,
                           arith::MulFOp, arith::AddFOp, math::ExpOp>(op)) {
        auto dst = buffer(v);
        pointwise(op, ty, dst);
        map.map(v, dst);
      } else
        return op.emitError("unsupported resident panel instruction");
    }
    return success();
  }
  LogicalResult run(const compiler::TargetProfile &profile) {
    auto caps = profile.services.get<LocalSupply>();
    auto tile = program.getAttrOfType<IntegerAttr>("block.owner_tile"),
         total = program.getAttrOfType<IntegerAttr>("block.owners");
    if (!caps || !tile || !total)
      return failure();
    auto sched = b.create<OwnerScheduleOp>(loc, total.getInt(), tile.getInt(),
                                           caps->consumers, 0, 0);
    b.createBlock(&sched.getBody());
    auto i64 = b.getI64Type();
    auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
    jobs = b.create<scf::ForOp>(loc, idx(range.getId()), idx(range.getLimit()),
                                idx(range.getStride()));
    b.setInsertionPointToStart(jobs.getBody());
    auto &body = program.getRegion(0).front();
    if (body.front().getName().stripDialect() != "tile_pid")
      return failure();
    map.map(body.front().getResult(0),
            b.create<arith::IndexCastOp>(loc, i64, jobs.getInductionVar())
                .getResult());
    DenseMap<Type, int64_t> banks;
    int64_t maxCast = 0, maxBank = 0;
    program.walk([&](Operation *op) {
      if (op->getName().stripDialect() == "tile_dot") {
        auto rhs = cast<RankedTensorType>(op->getOperand(1).getType());
        auto &size = banks[rhs.getElementType()];
        size = std::max(size, rhs.getNumElements());
        if (rhs.getDimSize(1) > 64)
          maxBank = std::max(
              maxBank,
              cast<RankedTensorType>(op->getResult(0).getType()).getDimSize(0) *
                  64);
      } else if (auto inv = dyn_cast<iblock::UnitLowerInverse>(op)) {
        auto &size = banks[b.getF32Type()];
        size = std::max(size, inv.getMatrix().getType().getDimSize(0) * 32);
      } else if (auto narrow = dyn_cast<arith::TruncFOp>(op)) {
        auto ty = dyn_cast<RankedTensorType>(narrow.getType());
        if (ty && ty.getElementType().isBF16())
          maxCast = std::max(maxCast, ty.getNumElements());
      }
    });
    for (auto [element, size] : banks) {
      filters[element] = alloc(element, size, "weights");
      packed[element] = alloc(element, size);
    }
    if (maxCast)
      temp = alloc(b.getBF16Type(), maxCast);
    if (maxBank)
      partial = alloc(b.getF32Type(), maxBank);
    if (solve)
      work = alloc(b.getF32Type(), 4096);
    for (auto arg : fn.getArguments())
      if (!isa<MemRefType>(arg.getType()))
        map.map(arg, arg);
    if (failed(emit(body)))
      return failure();
    program.erase();
    return memory.bind(fn, true);
  }
};
struct SupplyCarry : PassWrapper<SupplyCarry, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SupplyCarry)
  const compiler::TargetProfile *profile;
  explicit SupplyCarry(const compiler::TargetProfile &p) : profile(&p) {}
  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!fn.front().front().hasAttr("block.panel_carry"))
        continue;
      if (failed(CarryStorage(fn).run(*profile)))
        return signalPassFailure();
    }
  }
};
} // namespace
void supplyCarries(OpPassManager &pm, const compiler::TargetProfile &p) {
  pm.addPass(std::make_unique<SupplyCarry>(p));
}
} // namespace intentdsl::dsa
