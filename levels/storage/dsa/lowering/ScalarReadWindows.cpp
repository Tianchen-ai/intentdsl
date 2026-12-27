// A scalar owner may traverse the same read-only plane in several reductions
// or for every column of a product. Keep the actual computation, including its
// rounding and reduction order, and move the input plane into private memory.
#include "OwnerTransferStaging.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/structured/shared/ir/ColumnInterleave.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
void liftLocalMaps(scf::ForOp, LocalMemory &, int64_t &, unsigned &, int64_t);
namespace {
struct OwnerDomain {
  ValueRange coordinates;
  ArrayRef<int64_t> extents;

  // The interval [0, maximum] must lie in the declared view even for
  // owners which take an empty or conditional inner loop.
  std::optional<int64_t> maximum(Value v, unsigned depth = 16) const {
    if (!depth)
      return {};
    if (auto n = getConstantIntValue(v))
      return *n >= 0 ? n : std::nullopt;
    for (auto [axis, coord] : llvm::enumerate(coordinates))
      if (v == coord)
        return extents[axis] - 1;
    if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
      auto a = maximum(sel.getTrueValue(), depth - 1);
      auto b = maximum(sel.getFalseValue(), depth - 1);
      if (a && b)
        return std::max(*a, *b);
      return {};
    }
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      auto a = maximum(add.getLhs(), depth - 1);
      auto b = maximum(add.getRhs(), depth - 1);
      if (a && b && *a <= INT64_MAX - *b)
        return *a + *b;
      return {};
    }
    Operation *op = v.getDefiningOp();
    if (!op || op->getNumOperands() != 2)
      return {};
    auto x = maximum(op->getOperand(0), depth - 1);
    auto y = getConstantIntValue(op->getOperand(1));
    if (!x || !y || *y < 1)
      return {};
    if (isa<arith::DivUIOp, arith::DivSIOp, arith::FloorDivSIOp>(op))
      return *x / *y;
    if (isa<arith::RemUIOp, arith::RemSIOp>(op))
      return std::min(*x, *y - 1);
    if (isa<arith::MulIOp>(op) && *x <= INT64_MAX / *y)
      return *x * *y;
    return {};
  }
};

// The upper bound may be min(start + width, length) - start clamped to
// nonnegative. Bound the live count without assuming a full final panel.
std::optional<int64_t> stripLimit(Value upper, Value start) {
  if (auto value = getConstantIntValue(upper))
    return value;
  if (auto clamp = upper.getDefiningOp<arith::MaxSIOp>()) {
    if (getConstantIntValue(clamp.getRhs()) != 0)
      return {};
    upper = clamp.getLhs();
  }
  auto sub = upper.getDefiningOp<arith::SubIOp>();
  if (!sub || sub.getRhs() != start)
    return {};
  Value stop = sub.getLhs();
  if (auto select = stop.getDefiningOp<arith::SelectOp>()) {
    auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        cmp.getLhs() != select.getTrueValue() ||
        cmp.getRhs() != select.getFalseValue())
      return {};
    stop = cmp.getLhs();
  }
  auto add = stop.getDefiningOp<arith::AddIOp>();
  if (!add || add.getLhs() != start)
    return {};
  return getConstantIntValue(add.getRhs());
}

struct ScalarReadWindow {
  BlockArgument input;
  SmallVector<Value> origin;
  int row = -1, col = -1;
  int64_t rows = 1, width = 1, pitch = 1;
  SmallVector<memref::LoadOp> reads;

  bool sameRegion(const ScalarReadWindow &rhs) const {
    return input == rhs.input && origin == rhs.origin && row == rhs.row &&
           col == rhs.col && rows == rhs.rows && width == rhs.width;
  }
};

// Identify one or two varying axes. Other axes are proven points. A strip
// k0 + iv can use a subrange only if every owner has a complete legal strip.
std::optional<ScalarReadWindow> windowFor(func::FuncOp fn, scf::ForOp jobs,
                                          const OwnerDomain &owners,
                                          memref::LoadOp load) {
  if (load->getBlock() == jobs.getBody())
    return {};
  auto arg = dyn_cast<BlockArgument>(load.getMemRef());
  if (!arg || arg.getOwner() != &fn.front() ||
      !independentReadOnlyInput(fn, arg))
    return {};
  auto shape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                        "block.strides");
  if (!shape || !strides || shape.size() != strides.size() ||
      shape.size() != load.getIndices().size() || shape.empty())
    return {};
  auto type = load.getType();
  if (!(type.isF32() || type.isBF16() || type.isF16()))
    return {};
  ScalarReadWindow w;
  w.input = arg;
  w.origin.resize(shape.size());
  for (auto [i, value] : llvm::enumerate(load.getIndices())) {
    if (shape[i] <= 0 || shape[i] > INT32_MAX || strides[i] <= 0)
      return {};
    if (value.getParentBlock() == jobs.getBody()) {
      auto hi = owners.maximum(value);
      if (!hi || *hi >= shape[i])
        return {};
      w.origin[i] = value;
      continue;
    }
    int64_t count = shape[i];
    if (auto add = value.getDefiningOp<arith::AddIOp>()) {
      Value iv = add.getLhs(), start = add.getRhs();
      if (start.getParentBlock() != jobs.getBody())
        std::swap(iv, start);
      auto loop = scf::getForInductionVarOwner(iv);
      if (loop && loop != jobs && start.getParentBlock() == jobs.getBody() &&
          getConstantIntValue(loop.getLowerBound()) == 0) {
        auto hi = owners.maximum(start);
        auto limit = stripLimit(loop.getUpperBound(), start);
        if (hi && limit && *limit > 0 && *limit <= shape[i] &&
            *hi <= shape[i] - *limit) {
          if (*hi || *limit != shape[i])
            w.origin[i] = start;
          count = *limit;
        }
      }
    }
    if (i + 1 == shape.size() && strides[i] == 1) {
      w.col = i;
      w.width = count;
    } else if (w.row == -1) {
      w.row = i;
      w.rows = count;
      w.pitch = strides[i];
    } else {
      return {};
    }
  }
  if (w.rows * w.width < 16 || w.rows > UINT16_MAX ||
      (w.rows > 1 && (w.pitch < w.width || w.pitch > INT32_MAX / 4)))
    return {};
  w.reads.push_back(load);
  return w;
}

Value place(ScalarReadWindow &w, scf::ForOp jobs, func::FuncOp fn,
            LocalMemory &memory, unsigned ordinal,
            SmallVectorImpl<Operation *> *loads = nullptr) {
  auto loc = w.reads.front().getLoc();
  Type elem = w.reads.front().getType();
  int64_t n = w.rows * w.width;
  memory.privateBuffer("read_window_" + std::to_string(ordinal), elem, n);
  OpBuilder b(jobs);
  auto pointer = [&](StringRef space) {
    return MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{},
                           b.getStringAttr(space));
  };
  Value buffer = b.create<LocalAllocOp>(loc, pointer("private"), n);
  auto number = [&](int64_t i) -> Value {
    return b.create<arith::ConstantIntOp>(loc, i, 64);
  };
  auto asLong = [&](Value i) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getI64Type(), i);
  };
  Operation *first = jobs.getBody()->findAncestorOpInBlock(*w.reads.front());
  for (auto read : w.reads) {
    auto *site = jobs.getBody()->findAncestorOpInBlock(*read);
    if (site != first && site->isBeforeInBlock(first))
      first = site;
  }
  b.setInsertionPoint(first);
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(w.input.getArgNumber(),
                                                        "block.strides");
  SmallVector<Value> origin, pitch;
  for (auto [i, start] : llvm::enumerate(w.origin)) {
    if (!start)
      continue;
    origin.push_back(asLong(start));
    pitch.push_back(number(strides[i]));
  }
  if (origin.empty()) {
    origin.push_back(number(0));
    pitch.push_back(number(1));
  }
  Value source = b.create<LinearAddressOp>(loc, pointer("external"), w.input,
                                           origin, pitch);
  if (w.rows == 1 || w.pitch == w.width)
    b.create<TransferOp>(loc, buffer, source, number(n), false);
  else
    b.create<StridedTransferOp>(loc, buffer, source, number(w.width),
                                number(w.width), number(w.pitch),
                                number(w.rows - 1), false);
  if (loads)
    loads->push_back(first->getPrevNode());
  for (auto load : w.reads) {
    b.setInsertionPoint(load);
    loc = load.getLoc();
    auto offset = [&](int dim) -> Value {
      Value i = load.getIndices()[dim];
      if (w.origin[dim])
        i = b.create<arith::SubIOp>(loc, i, w.origin[dim]);
      return asLong(i);
    };
    Value index = w.col >= 0 ? offset(w.col) : number(0);
    if (w.row >= 0) {
      Value delta =
          b.create<arith::MulIOp>(loc, offset(w.row), number(w.width));
      index = b.create<arith::AddIOp>(loc, delta, index);
    }
    Value result = b.create<LoadElementOp>(loc, elem, buffer, index);
    load.replaceAllUsesWith(result);
    load.erase();
  }
  return buffer;
}
// Stage a read-only filter once per group of owners. An axis may reach
// a filter address only through an aligned quotient that is constant
// throughout the group. Other owner expressions stay inside the row loop.
void shareFilters(func::FuncOp fn, scf::ForOp jobs, const OwnerDomain &owners,
                  ArrayRef<Operation *> preparation,
                  ArrayRef<Operation *> windows) {
  auto schedule = jobs->getParentOfType<OwnerScheduleOp>();
  if (!schedule || schedule.getTile() != 1 || schedule.getDispatchSpan() ||
      preparation.empty() || !schedule.getParticipants())
    return;
  int64_t total = 1;
  for (int64_t extent : owners.extents)
    if (extent < 1 || __builtin_mul_overflow(total, extent, &total))
      return;
  if (total != int64_t(schedule.getOwners()))
    return;
  DenseSet<Operation *> filter(preparation.begin(), preparation.end());
  for (auto *op : preparation)
    for (auto *user : op->getUsers())
      if (!filter.contains(user))
        return;
  // Use a whole read-sharing interval when there are enough independent
  // intervals for every participant. Never merge across a ragged tail.
  int64_t pitch = 1;
  for (size_t axis = owners.extents.size(); axis-- > 0;
       pitch *= owners.extents[axis]) {
    int64_t length = owners.extents[axis];
    Value row = owners.coordinates[axis];
    for (int64_t n = llvm::bit_floor(
             std::min<uint64_t>(length, total / schedule.getParticipants()));
         n > 1; n /= 2) {
      if (length % n)
        continue;
      DenseSet<Value> proved;
      auto fixed = [&](auto &self, Value v) -> bool {
        if (v == row || v == jobs.getInductionVar())
          return false;
        if (jobs.isDefinedOutsideOfLoop(v) ||
            llvm::is_contained(owners.coordinates, v) || proved.contains(v))
          return true;
        Operation *op = v.getDefiningOp();
        if (!op || op->getBlock() != jobs.getBody())
          return false;
        if (filter.contains(op))
          return true;
        if (isa<arith::DivUIOp, arith::DivSIOp, arith::FloorDivSIOp>(op) &&
            op->getOperand(0) == row) {
          auto divisor = getConstantIntValue(op->getOperand(1));
          return divisor && *divisor > 0 && *divisor % n == 0;
        }
        if (op->getNumRegions() || !isPure(op) ||
            !llvm::all_of(op->getOperands(),
                          [&](Value x) { return self(self, x); }))
          return false;
        proved.insert(v);
        return true;
      };
      if (!llvm::all_of(preparation, [&](Operation *op) {
            return llvm::all_of(op->getOperands(),
                                [&](Value x) { return fixed(fixed, x); });
          }))
        continue;
      // The read windows were each assigned a distinct immutable local
      // destination by place(). Promote only the ones whose source address
      // and shape are invariant on this exact interval. Unrelated windows
      // must not restrict the filter's sharing interval.
      auto stable = [&](Operation *op) {
        return llvm::all_of(op->getOperands(),
                            [&](Value x) { return fixed(fixed, x); });
      };
      for (auto *op : windows)
        if (stable(op))
          filter.insert(op);
      SmallVector<memref::LoadOp> points;
      for (auto load : jobs.getBody()->getOps<memref::LoadOp>()) {
        auto arg = dyn_cast<BlockArgument>(load.getMemRef());
        if (arg && arg.getOwner() == &fn.front() &&
            independentReadOnlyInput(fn, arg) && stable(load)) {
          filter.insert(load);
          points.push_back(load);
        }
      }
      DenseSet<Operation *> prelude = filter;
      auto include = [&](auto &self, Value v) -> void {
        auto *op = v.getDefiningOp();
        if (op && op->getBlock() == jobs.getBody() && prelude.insert(op).second)
          for (Value arg : op->getOperands())
            self(self, arg);
      };
      for (auto *op : filter)
        for (Value v : op->getOperands())
          include(include, v);
      auto loc = jobs.getLoc();
      auto old =
          llvm::to_vector(llvm::map_range(jobs.getBody()->without_terminator(),
                                          [](Operation &op) { return &op; }));
      OpBuilder b(jobs.getBody()->getTerminator());
      auto idx = [&](int64_t v) -> Value {
        return b.create<arith::ConstantIndexOp>(loc, v);
      };
      Value id = jobs.getInductionVar(), stride = idx(pitch);
      Value major = b.create<arith::DivUIOp>(loc, id, stride);
      Value minor = b.create<arith::RemUIOp>(loc, id, stride);
      Value base = b.create<arith::MulIOp>(loc, major, idx(pitch * n));
      Value first = b.create<arith::AddIOp>(loc, base, minor);
      IRMapping binding;
      binding.map(id, first);
      for (auto *op : old)
        if (prelude.contains(op))
          b.clone(*op, binding);
      for (auto load : points)
        load.replaceAllUsesWith(binding.lookup(load.getResult()));
      b.create<FenceOp>(loc, FenceScope::All);
      auto sweep = b.create<scf::ForOp>(loc, idx(0), idx(n), idx(1));
      sweep->setAttr("dsa.shared_filter_rows", b.getI64IntegerAttr(n));
      b.setInsertionPointToStart(sweep.getBody());
      Value delta =
          b.create<arith::MulIOp>(loc, sweep.getInductionVar(), stride);
      Value current = b.create<arith::AddIOp>(loc, first, delta);
      for (auto *op : old)
        if (!filter.contains(op))
          op->moveBefore(sweep.getBody()->getTerminator());
      id.replaceUsesWithIf(current, [&](OpOperand &use) {
        return sweep->isProperAncestor(use.getOwner());
      });
      for (auto *op : llvm::reverse(old))
        if (filter.contains(op))
          op->erase();
      schedule.setTile(n);
      return;
    }
  }
}

// Hoist a product across contiguous, disjoint output columns. The left
// operand is an arbitrary pure expression of the reduction coordinate.
// Preserve it as SSA, including every rounding before the contraction.
// The right operand has a rectangular, independently readable footprint.
bool stageRowProducts(func::FuncOp fn, scf::ForOp jobs,
                      const OwnerDomain &owners,
                      const compiler::TargetProfile &profile,
                      LocalMemory &memory, int64_t &remaining, unsigned &count,
                      SmallVectorImpl<Operation *> &preparation) {
  auto ms = profile.services.get<MatrixStorage>();
  auto caps = profile.services.get<LocalSupply>();
  if (!ms || !caps || ms->wramBytes <= 0)
    return false;
  int64_t width = ms->coreGrid.filterColumns;
  auto columns = jobs.getBody()->getOps<scf::ForOp>();
  if (width < 1 || !llvm::hasSingleElement(columns))
    return false;
  auto outer = *columns.begin();
  if (outer.getNumResults() ||
      getConstantIntValue(outer.getLowerBound()) != 0 ||
      getConstantIntValue(outer.getStep()) != 1 ||
      getConstantIntValue(outer.getUpperBound()) != width)
    return false;
  int64_t freeWeights = ms->wramBytes;
  bool changed = false;
  for (auto inner :
       llvm::make_early_inc_range(outer.getBody()->getOps<scf::ForOp>())) {
    if (!inner->hasAttr("block.native_product") || inner.getNumResults() != 1 ||
        getConstantIntValue(inner.getLowerBound()) != 0 ||
        getConstantIntValue(inner.getStep()) != 1 ||
        !outer.isDefinedOutsideOfLoop(inner.getUpperBound()) ||
        !matchPattern(inner.getInitArgs()[0], m_PosZeroFloat()))
      continue;
    auto sum = inner.getYieldedValues()[0].getDefiningOp<arith::AddFOp>();
    if (!sum || sum.getLhs() != inner.getRegionIterArgs()[0] ||
        !sum.getType().isF32())
      continue;
    auto mul = sum.getRhs().getDefiningOp<arith::MulFOp>();
    if (!mul || !kir::hasFastMath(mul, arith::FastMathFlags::reassoc) ||
        !kir::hasFastMath(mul, arith::FastMathFlags::contract))
      continue;
    auto a = mul.getLhs().getDefiningOp<arith::ExtFOp>();
    auto b = mul.getRhs().getDefiningOp<arith::ExtFOp>();
    if (!a || !b || a.getIn().getType() != b.getIn().getType())
      continue;
    auto element = a.getIn().getType();
    if (!(element.isBF16() || element.isF16()) ||
        (element.isBF16() && !kir::permitsBf16Dot(mul)) ||
        kir::requiresSourceDot(mul, element))
      continue;
    auto cast = b.getIn().getDefiningOp<arith::TruncFOp>();
    auto rhs =
        (cast ? cast.getIn() : b.getIn()).getDefiningOp<memref::LoadOp>();
    if (!rhs || (cast && !rhs.getType().isF32()) ||
        rhs->getBlock() != inner.getBody())
      continue;
    auto view = windowFor(fn, jobs, owners, rhs);
    if (!view || view->row < 0 || view->col < 0)
      continue;
    Value col = outer.getInductionVar(), k = inner.getInductionVar();
    bool transpose = rhs.getIndices()[view->col] == col;
    int axis = transpose ? view->row : view->col;
    if ((transpose ? view->width : view->rows) != width ||
        rhs.getIndices()[transpose ? view->col : view->row] != col)
      continue;
    int64_t depth = transpose ? view->rows : view->width;
    if (depth < 32 || depth % 32)
      continue;
    Value coord = rhs.getIndices()[axis];
    auto bound = inner.getUpperBound();
    if (coord == k) {
      if (getConstantIntValue(bound) != depth)
        continue;
    } else {
      auto shifted = coord.getDefiningOp<arith::AddIOp>();
      if (!shifted || shifted.getLhs() != k)
        continue;
      Value base = shifted.getRhs();
      auto hi = owners.maximum(base);
      auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(
          view->input.getArgNumber(), "block.shape");
      if (!hi || *hi > shape[axis] - depth || stripLimit(bound, base) != depth)
        continue;
      // A clipped segment is a full rectangle only when the upper clip
      // covers the greatest possible end of every participant.
      if (!getConstantIntValue(bound)) {
        if (auto clamp = bound.getDefiningOp<arith::MaxSIOp>())
          bound = clamp.getLhs();
        auto length = bound.getDefiningOp<arith::SubIOp>();
        if (!length)
          continue;
        if (auto clip = length.getLhs().getDefiningOp<arith::SelectOp>())
          if (getConstantIntValue(clip.getFalseValue()).value_or(0) <
              *hi + depth)
            continue;
      }
    }
    DenseSet<Value> needed;
    auto pure = [&](auto &self, Value v) -> bool {
      if (v == k || outer.isDefinedOutsideOfLoop(v))
        return true;
      if (!needed.insert(v).second)
        return true;
      Operation *op = v.getDefiningOp();
      if (!op || op->getBlock() != inner.getBody() || op->getNumRegions())
        return false;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        auto arg = dyn_cast<BlockArgument>(load.getMemRef());
        if (!arg || !independentReadOnlyInput(fn, arg))
          return false;
      } else if (!isPure(op))
        return false;
      return llvm::all_of(op->getOperands(),
                          [&](Value x) { return self(self, x); });
    };
    if (!pure(pure, a.getIn()) ||
        llvm::any_of(inner.getBody()->without_terminator(), [](Operation &op) {
          return !isa<memref::LoadOp>(op) && !isPure(&op);
        }))
      continue;

    int64_t elements = depth * width;
    int64_t bytes = (cast ? 4 : 2) * elements + (cast ? 4 * elements : 0) +
                    (transpose ? 2 * elements : 0) + 2 * depth + 4 * width +
                    6 * caps->alignment;
    if (bytes > remaining || 2 * elements > freeWeights)
      continue;
    remaining -= bytes;
    freeWeights -= 2 * elements;
    auto loc = inner.getLoc();
    Operation *previous = outer->getPrevNode();
    Value matrix = place(*view, jobs, fn, memory, count++);
    OpBuilder rw(outer);
    auto num = [&](int64_t n) -> Value {
      return rw.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto alloc = [&](Type type, int64_t n,
                     StringRef space = "private") -> Value {
      OpBuilder::InsertionGuard guard(rw);
      rw.setInsertionPoint(jobs);
      memory.add("product_" + std::to_string(count++), space, type, n);
      auto ptr = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                 rw.getStringAttr(space));
      return rw.create<LocalAllocOp>(loc, ptr, n);
    };
    Value left = alloc(element, depth), result = alloc(rw.getF32Type(), width);
    Value filter = alloc(element, elements, "weights");
    Value lanes = num(elements);
    rw.create<FenceOp>(loc, FenceScope::Transfer);
    if (cast) {
      Value narrowed = alloc(element, elements);
      Value tmp = alloc(element, elements);
      emitLocalMap(rw, *cast, narrowed, lanes, true, {matrix}, {}, tmp);
      matrix = narrowed;
      rw.create<FenceOp>(loc, FenceScope::Compute);
    }
    if (transpose) {
      Value transposed = alloc(element, elements);
      rw.create<TransposePanelOp>(loc, transposed, matrix, num(depth),
                                  num(width));
      rw.create<FenceOp>(loc, FenceScope::All);
      matrix = transposed;
    }
    rw.create<TransferOp>(loc, filter, matrix, lanes, false);
    for (auto *op = previous ? previous->getNextNode()
                             : &jobs.getBody()->front();
         op != outer; op = op->getNextNode())
      preparation.push_back(op);
    auto idx = [&](int64_t n) -> Value {
      return rw.create<arith::ConstantIndexOp>(loc, n);
    };
    auto form = rw.create<scf::ForOp>(loc, idx(0), idx(depth), idx(1));
    form->setAttr("dsa.form_operand", rw.getUnitAttr());
    {
      OpBuilder::InsertionGuard guard(rw);
      rw.setInsertionPointToStart(form.getBody());
      IRMapping map;
      map.map(k, form.getInductionVar());
      for (auto &op : inner.getBody()->without_terminator())
        if (op.getNumResults() == 1 && needed.contains(op.getResult(0)))
          rw.clone(op, map);
      Value lane = rw.create<arith::IndexCastOp>(loc, rw.getI64Type(),
                                                 form.getInductionVar());
      rw.create<StoreElementOp>(loc, left, lane,
                                map.lookupOrDefault(a.getIn()));
    }
    rw.create<FenceOp>(loc, FenceScope::All);
    emitPanelContract(rw, *mul, result, left, matrix, filter, 1, width, depth,
                      false, false);
    rw.create<FenceOp>(loc, FenceScope::Compute);
    rw.setInsertionPoint(inner);
    Value lane = rw.create<arith::IndexCastOp>(loc, rw.getI64Type(), col);
    Value value = rw.create<LoadElementOp>(loc, rw.getF32Type(), result, lane);
    inner.getResult(0).replaceAllUsesWith(value);
    inner.erase();
    changed = true;
  }
  return changed;
}
// A static unit-stride sweep may be nested under a guard. Stage exactly
// the accesses inside that guard. The induction variable remains in the
// scalar body for mixed predicates and non-vectorizable arithmetic.
bool stageDenseSweep(func::FuncOp fn, scf::ForOp loop, scf::ForOp jobs,
                     LocalMemory &layout, int64_t &remaining, unsigned &serial,
                     int64_t alignment) {
  if (loop.getNumResults() || getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return false;
  auto width = getConstantIntValue(loop.getUpperBound());
  if (!width || *width < 32 || *width > remaining / 2)
    return false;
  struct Access {
    Operation *op;
    BlockArgument view;
    Type type;
    int64_t shift;
    DenseI64ArrayAttr strides;
    Value local, address;
    bool write;
  };
  SmallVector<Access> accesses;
  DenseSet<int64_t> written, read;
  int64_t bytes = 0;
  bool vectorize = true;
  Value iv = loop.getInductionVar();
  DenseSet<Value> varying;
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto load = dyn_cast<memref::LoadOp>(op);
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!load && !store) {
      if (isa<LoadElementOp>(op)) {
        vectorize = false;
        continue;
      }
      if (op.getNumRegions() || !isMemoryEffectFree(&op))
        return false;
      if (!isa<arith::MulFOp, arith::AddFOp, arith::SubFOp, arith::ExtFOp,
               arith::TruncFOp>(op) ||
          llvm::none_of(op.getOperands(),
                        [&](Value arg) { return varying.contains(arg); }) ||
          llvm::any_of(op.getOperands(), [&](Value arg) {
            return !varying.contains(arg) && !loop.isDefinedOutsideOfLoop(arg);
          })) {
        vectorize = false;
        continue;
      }
      auto type = op.getResult(0).getType();
      if (!(type.isF32() ||
            (isa<arith::TruncFOp>(op) && (type.isF16() || type.isBF16()))))
        return false;
      varying.insert(op.getResult(0));
      bytes += llvm::alignTo(4 * *width, alignment);
      continue;
    }
    auto view =
        dyn_cast<BlockArgument>(load ? load.getMemRef() : store.getMemRef());
    if (!view || view.getOwner() != &fn.front())
      return false;
    auto group = fn.getArgAttrOfType<IntegerAttr>(view.getArgNumber(),
                                                  "block.alias_group");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                          "block.strides");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                        "block.shape");
    auto at = load ? load.getIndices() : store.getIndices();
    if (!group || group.getInt() < 0 || !strides || !shape || at.empty() ||
        at.size() != strides.size() || at.size() != shape.size() ||
        strides[at.size() - 1] != 1 ||
        !llvm::all_of(at.drop_back(),
                      [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
      return false;
    int64_t shift = 0;
    if (at.back() != iv) {
      auto add = at.back().getDefiningOp<arith::AddIOp>();
      if (!add || add.getLhs() != iv)
        return false;
      shift = getConstantIntValue(add.getRhs()).value_or(-1);
    }
    if (shift < 0 || shape[at.size() - 1] < *width ||
        shift > shape[at.size() - 1] - *width)
      return false;
    int64_t id = group.getInt();
    if (written.contains(id))
      return false;
    if (load) {
      read.insert(id);
      varying.insert(load.getResult());
    } else {
      if (read.contains(id))
        return false;
      written.insert(id);
      vectorize &= varying.contains(store.getValue());
    }
    Type type = getElementTypeOrSelf(view);
    if (!(type.isF32() || type.isF16() || type.isBF16()))
      return false;
    auto size = *width * (type.getIntOrFloatBitWidth() / 8);
    if (size % alignment)
      return false;
    bytes += size;
    accesses.push_back({&op, view, type, shift, strides, {}, {}, bool(store)});
  }
  if (written.empty() || read.empty() || bytes + 4 * *width > remaining)
    return false;
  remaining -= bytes + 4 * *width;
  auto loc = loop.getLoc();
  OpBuilder b(loop);
  auto number = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIntOp>(loc, n, 64);
  };
  auto pointer = [&](Type e, StringRef tier) {
    return MemRefType::get({ShapedType::kDynamic}, e, AffineMap{},
                           b.getStringAttr(tier));
  };
  auto allocate = [&](Type e) -> Value {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(jobs);
    layout.privateBuffer("sweep_" + std::to_string(serial++), e, *width);
    return b.create<LocalAllocOp>(loc, pointer(e, "private"), *width);
  };
  Value count = number(*width);
  DenseMap<Value, Value> buffers;
  for (auto &a : accesses) {
    auto load = dyn_cast<memref::LoadOp>(a.op);
    auto at =
        load ? load.getIndices() : cast<memref::StoreOp>(a.op).getIndices();
    SmallVector<Value> origin, pitch;
    for (auto [i, index] : llvm::enumerate(at)) {
      origin.push_back(i + 1 == at.size() ? number(a.shift)
                                          : Value(b.create<arith::IndexCastOp>(
                                                loc, b.getI64Type(), index)));
      pitch.push_back(number(a.strides[i]));
    }
    a.address = b.create<LinearAddressOp>(loc, pointer(a.type, "external"),
                                          a.view, origin, pitch);
    if (load || !vectorize)
      a.local = allocate(a.type);
    if (load) {
      b.create<TransferOp>(loc, a.local, a.address, count, false);
      buffers[load.getResult()] = a.local;
    }
  }
  b.create<FenceOp>(loc, FenceScope::Transfer);
  if (vectorize) {
    Value scratch = allocate(b.getBF16Type());
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (isa<memref::LoadOp, memref::StoreOp>(op))
        continue;
      SmallVector<Value> args;
      for (Value v : op.getOperands())
        args.push_back(buffers.count(v) ? buffers.lookup(v) : v);
      Value output = allocate(op.getResult(0).getType());
      bool narrow =
          isa<arith::TruncFOp>(op) && op.getResult(0).getType().isBF16();
      emitLocalMap(b, op, output, count, true, args, {},
                   narrow ? scratch : Value{});
      buffers[op.getResult(0)] = output;
    }
    for (auto &a : accesses)
      if (auto w = dyn_cast<memref::StoreOp>(a.op))
        a.local = buffers.lookup(w.getValue());
    b.setInsertionPointAfter(loop);
    loop.erase();
  } else {
    for (auto &a : accesses) {
      b.setInsertionPoint(a.op);
      Value lane = b.create<arith::IndexCastOp>(loc, b.getI64Type(), iv);
      if (auto read = dyn_cast<memref::LoadOp>(a.op)) {
        Value v = b.create<LoadElementOp>(loc, a.type, a.local, lane);
        read.replaceAllUsesWith(v);
      } else {
        auto write = cast<memref::StoreOp>(a.op);
        b.create<StoreElementOp>(loc, a.local, lane, write.getValue());
      }
      a.op->erase();
    }
    b.setInsertionPointAfter(loop);
  }
  b.create<FenceOp>(loc, FenceScope::All);
  for (auto &a : accesses)
    if (a.write)
      b.create<TransferOp>(loc, a.address, a.local, count, false);
  b.create<FenceOp>(loc, FenceScope::All);
  return true;
}
} // namespace

LogicalResult stageScalarReadWindows(func::FuncOp fn, scf::ForOp jobs,
                                     ValueRange coordinates,
                                     ArrayRef<int64_t> extents,
                                     const compiler::TargetProfile &profile) {
  auto &caps = *profile.services.get<LocalSupply>();
  auto buffers = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  if (!buffers || !buffers.empty() || caps.alignment <= 0)
    return success();
  OwnerDomain owners{coordinates, extents};
  int64_t remaining = std::min(caps.budget, caps.capacity);
  LocalMemory memory(fn);
  if (auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout"))
    memory.layout.assign(layout.getValue());
  unsigned count = 0;
  SmallVector<Operation *> preparation;
  if (!stageRowProducts(fn, jobs, owners, profile, memory, remaining, count,
                        preparation))
    if (auto *facts = profile.services.get<CallFacts>())
      shared::interleaveColumns(*jobs.getBody(), *facts, 8);
  SmallVector<scf::ForOp> sweeps;
  jobs.getRegion().walk([&](scf::ForOp loop) { sweeps.push_back(loop); });
  for (auto loop : sweeps)
    stageDenseSweep(fn, loop, jobs, memory, remaining, count, caps.alignment);
  SmallVector<ScalarReadWindow, 4> windows;
  SmallVector<memref::LoadOp> scalar;
  jobs.walk([&](memref::LoadOp load) {
    auto w = windowFor(fn, jobs, owners, load);
    if (!w) {
      scalar.push_back(load);
      return;
    }
    auto same = llvm::find_if(
        windows, [&](const ScalarReadWindow &p) { return p.sameRegion(*w); });
    if (same != windows.end())
      same->reads.push_back(load);
    else
      windows.push_back(std::move(*w));
  });
  SmallVector<Operation *> windowLoads;
  for (ScalarReadWindow &w : windows) {
    // Require repeated reads or a nested sweep, not an isolated sparse probe.
    if (w.reads.size() == 1 &&
        !w.reads.front()->getParentOfType<scf::ForOp>()->hasAttr(
            "dsa.form_operand") &&
        w.reads.front()
                ->getParentOfType<scf::ForOp>()
                ->getParentOfType<scf::ForOp>() == jobs)
      continue;
    int64_t width = w.reads.front().getType().getIntOrFloatBitWidth() / 8;
    int64_t bytes =
        llvm::alignTo(w.rows * w.width * width, int64_t(caps.alignment));
    if (bytes > remaining)
      continue;
    remaining -= bytes;
    // Use a resident full row even when a point load appears first. Each
    // non-column operand must be identical, so those definitions dominate
    // the earliest load. The column has zero origin and unit stride.
    if (w.col >= 0 && w.row < 0 && !w.origin[w.col]) {
      llvm::erase_if(scalar, [&](memref::LoadOp load) {
        if (load.getMemRef() != w.input)
          return false;
        for (auto [i, idx] : llvm::enumerate(load.getIndices()))
          if (int(i) != w.col && w.origin[i] != idx)
            return false;
        w.reads.push_back(load);
        return true;
      });
    }
    place(w, jobs, fn, memory, count++, &windowLoads);
  }
  if (count)
    liftLocalMaps(jobs, memory, remaining, count, caps.alignment);
  shareFilters(fn, jobs, owners, preparation, windowLoads);
  return count ? memory.bind(fn, true) : success();
}
} // namespace intentdsl::dsa
