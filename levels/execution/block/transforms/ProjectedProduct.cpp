#include "ProjectedProduct.h"
#include "MatrixTransfers.h"
#include "OwnerConversion.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "intentdsl/levels/structured/shared/analysis/ReducedProduct.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/TileQuotient.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
namespace {
// A scalar reduction may remain after projection because the operands
// are not full views or its epilogue consumes several logical axes.
// Recover the two free index sets and the common depth from SSA. No
// physical intermediate tensor is allocated for the index projections.
struct Product {
  MappedProductShape shape{1, 1, 1, true, true};
  SmallVector<scf::ForOp, 3> loops;
  SmallVector<int64_t> sizes, depths;
  unsigned rowMask = 0;
  Value lhs, rhs;
  memref::StoreOp store;
};

using shared::ReducedProduct;

memref::LoadOp sample(Value v) {
  if (auto read = v.getDefiningOp<memref::LoadOp>())
    return read;
  auto branch = v.getDefiningOp<scf::IfOp>();
  if (!branch || branch.getNumResults() != 1 || !branch.elseBlock() ||
      !matchPattern(branch.elseYield().getOperand(0), m_PosZeroFloat()))
    return {};
  auto read = branch.thenYield().getOperand(0).getDefiningOp<memref::LoadOp>();
  if (!read || read->getBlock() != branch.thenBlock())
    return {};
  return read;
}

// The bit immediately above the free axes represents all depth variables.
// Disallow indirect loads inside addresses, dependent loop-carried state,
// and speculation through control flow other than zero-padded reads.
struct Dependencies {
  func::FuncOp fn;
  const CallFacts *facts;
  Value output;
  DenseMap<Value, unsigned> masks;

  bool readOnly(memref::LoadOp read) {
    auto base = dyn_cast<BlockArgument>(read.getMemRef());
    return base && base.getOwner() == &fn.front() &&
           !fn.getArgAttr(base.getArgNumber(), "kir.indexing") &&
           !read.getIndices().empty() &&
           orderedViewsDisjoint(fn, facts, base, output);
  }
  std::optional<unsigned> visit(Value value, bool allowRead = false) {
    auto found = masks.find(value);
    if (found != masks.end())
      return found->second;
    Operation *def = value.getDefiningOp();
    unsigned mask = 0;
    if (auto load = sample(value); allowRead && load) {
      if (!readOnly(load))
        return {};
      if (auto branch = dyn_cast<scf::IfOp>(def)) {
        auto guard = visit(branch.getCondition());
        if (!guard)
          return {};
        mask |= *guard;
      }
      for (Value coord : load.getIndices()) {
        auto axes = visit(coord);
        if (!axes)
          return {};
        mask |= *axes;
      }
      return mask;
    }
    // A target may have legalized a pure math leaf before product
    // formation. Admit its elementwise interface in the value DAG only.
    // Address projection continues to use the smaller coordinate grammar.
    bool leaf = allowRead && def && def->getNumResults() == 1 &&
                !def->getNumRegions() && def->getNumOperands() == 1 &&
                def->hasTrait<OpTrait::Elementwise>() &&
                def->hasTrait<OpTrait::SameOperandsAndResultType>() &&
                isa<FloatType>(value.getType()) && isPure(def);
    if (!shared::isScalarProjection(def) && !leaf)
      return {};
    for (Value operand : def->getOperands()) {
      auto axes = visit(operand, allowRead);
      if (!axes)
        return {};
      mask |= *axes;
    }
    if (!allowRead)
      masks[value] = mask;
    return mask;
  }
};

std::optional<Product> analyze(Operation &space, const CallFacts *facts) {
  auto fn = space.getParentOfType<func::FuncOp>();
  if (!kir::permitsContraction(fn) ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      fn->getAttrOfType<StringAttr>("kir.matmul_precision") == "high")
    return {};
  auto &body = space.getRegion(0).front();
  auto rank = body.getNumArguments();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto stores = body.getOps<memref::StoreOp>();
  if (rank < 2 || rank > 16 || !axes || axes.size() != rank ||
      space.getNumOperands() != rank || !llvm::hasSingleElement(stores) ||
      !llvm::hasSingleElement(body.getOps<scf::ForOp>()))
    return {};
  Product p;
  p.store = *stores.begin();
  auto out = p.store.getMemRef();
  auto outType = getElementTypeOrSelf(out);
  if (!llvm::equal(p.store.getIndices(), body.getArguments()) ||
      (!outType.isF32() && !outType.isF16() && !outType.isBF16()))
    return {};
  Dependencies deps{fn, facts, out, DenseMap<Value, unsigned>()};
  for (unsigned i = 0; i < rank; ++i) {
    if (axes[i] != i || space.getOperand(i) != out)
      return {};
    auto n = orderedArgDim(fn, facts, out, i);
    if (!n || *n < 1 || *n > INT32_MAX)
      return {};
    p.sizes.push_back(*n);
    deps.masks[body.getArgument(i)] = 1u << i;
  }
  // Every level must be a complete progression of a single accumulator.
  // Neither reassociation nor fusion is inferred from the element type.
  unsigned depthBit = 1u << rank;
  scf::ForOp loop = *body.getOps<scf::ForOp>().begin();
  Value init;
  while (true) {
    auto size = getConstantIntValue(loop.getUpperBound());
    if (loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        !size || *size < 1 || p.shape.k > INT32_MAX / *size ||
        (init ? init != loop.getInitArgs()[0]
              : !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat())))
      return {};
    p.shape.k *= *size;
    p.depths.push_back(*size);
    p.loops.push_back(loop);
    deps.masks[loop.getInductionVar()] = depthBit;
    init = loop.getRegionIterArgs()[0];
    Value update = loop.getBody()->getTerminator()->getOperand(0);
    if (auto inner = update.getDefiningOp<scf::ForOp>()) {
      if (inner->getBlock() != loop.getBody())
        return {};
      loop = inner;
      continue;
    }
    auto add = update.getDefiningOp<arith::AddFOp>();
    if (!add || (add.getLhs() != init && add.getRhs() != init))
      return {};
    auto mul = (add.getLhs() == init ? add.getRhs() : add.getLhs())
                   .getDefiningOp<arith::MulFOp>();
    auto flags = arith::FastMathFlags::reassoc | arith::FastMathFlags::contract;
    if (!mul || add->hasAttr("denormal-fp-math") || mul->hasAttr("denormal-fp-math") ||
        !arith::bitEnumContainsAll(add.getFastmath(), flags) ||
        !arith::bitEnumContainsAll(mul.getFastmath(), flags))
      return {};
    p.lhs = mul.getLhs();
    p.rhs = mul.getRhs();
    if (auto cast = p.lhs.getDefiningOp<arith::ExtFOp>()) {
      auto other = p.rhs.getDefiningOp<arith::ExtFOp>();
      auto element = cast.getIn().getType();
      if (!loop->hasAttr("block.native_product") ||
          !other || other.getIn().getType() != element ||
          (!element.isF16() && !element.isBF16()) ||
          kir::requiresSourceDot(loop, element))
        return {};
      p.lhs = cast.getIn();
      p.rhs = other.getIn();
      p.shape.projectedF32 = false;
    }
    if (!sample(p.lhs) || !sample(p.rhs))
      return {};
    break;
  }
  if (p.shape.k < 16)
    return {};
  auto left = deps.visit(p.lhs, true), right = deps.visit(p.rhs, true);
  if (!left || !right || (*left & *right) != depthBit ||
      *left == depthBit || *right == depthBit)
    return {};
  // Canonicalization can replace a unit-extent batch index by zero.
  // Every nontrivial output dimension must still select one operand.
  for (auto [i, size] : llvm::enumerate(p.sizes))
    if (size != 1 && !((*left | *right) & (1u << i)))
      return {};
  // Prefer the innermost output axis as the panel's contiguous columns.
  p.rowMask = *left & (depthBit - 1);
  if (p.rowMask & (depthBit >> 1)) {
    std::swap(p.lhs, p.rhs);
    p.rowMask = *right & (depthBit - 1);
  }
  for (auto [i, size] : llvm::enumerate(p.sizes)) {
    auto &n = (p.rowMask & (1u << i)) ? p.shape.m : p.shape.n;
    if (n > INT32_MAX / size)
      return {};
    n *= size;
  }
  p.shape.compoundDepth = p.depths.size() > 1;
  if (!p.shape.tile(256).first)
    return {};
  if (p.sizes.size() == 2 && p.loops.size() == 1 && p.rowMask == 1 &&
      !fn->hasAttr("block.pre_stage") && !fn->hasAttr("block.owner_scratch")) {
    auto a = p.lhs.getDefiningOp<memref::LoadOp>();
    auto b = p.rhs.getDefiningOp<memref::LoadOp>();
    auto depth = p.loops[0].getInductionVar();
    p.shape.rowOperands = a && b &&
        llvm::equal(a.getIndices(), ValueRange{body.getArgument(0), depth}) &&
        llvm::equal(b.getIndices(), ValueRange{body.getArgument(1), depth});
  }
  // Preserve the entire publication DAG, including independent reads.
  deps.masks[p.loops.front().getResult(0)] = depthBit * 2;
  auto published = deps.visit(p.store.getValue(), true);
  if (!published || !(*published & (2 * depthBit)))
    return {};
  for (Operation &op : body.without_terminator()) {
    if (&op == p.store.getOperation())
      continue;
    auto effects = getEffectsRecursively(&op);
    if (!effects || llvm::any_of(*effects, [](const auto &effect) {
          return !isa<MemoryEffects::Read>(effect.getEffect());
        }))
      return {};
  }
  return p;
}

// Use the same tile operations and typed dot implementation as full-view
// contractions. Keep the original SSA projection inside each operand panel.
// In particular, the two panels never have an M*N*K iteration space.
struct Projection {
  OwnerTiles &t;
  SmallVector<int64_t, 2> shape;
  DenseMap<Value, Value> bound;
  Value valid;
  Value row, column;
  Value rowId{}, colId{};
  bool allowBulk = false;

  Value splat(Value value) {
    return t.like(value, t.shaped(shape, t.elem(value.getType())));
  }
  Value readMatrix(memref::LoadOp load) {
    auto &body = t.space.getRegion(0).front();
    auto indices = load.getIndices();
    if (!row || !column)
      return {};
    auto view = load.getMemRef();
    if (llvm::equal(indices, body.getArguments())) {
      SmallVector<int64_t> dims, strides;
      if (rowId && colId && matrixDescriptorLayout(view, t.fn, dims, strides) &&
          dims.size() == 2 && strides.back() == 1 && strides.front() > 0 &&
          dims[0] > 0 && dims[1] > 0 && !(dims[0] % shape[0]) && !(dims[1] % shape[1])) {
        auto elem = cast<MemRefType>(view.getType()).getElementType();
        int64_t bytes = llvm::divideCeil(elem.getIntOrFloatBitWidth(), 8);
        bool dma = allowBulk && matrixDescriptorCompatible(dims, strides, shape, bytes);
        return readMatrixRectangle(t, view, {rowId, colId}, shape, dma);
      }
      return t.read(view, t.address(view, {row, column}, {0, 1}));
    }
    if (indices.size() == 1) {
      auto i = indices.front();
      if (auto add = i.getDefiningOp<arith::AddIOp>();
          add && getConstantIntValue(add.getRhs()) == 0)
        i = add.getLhs();
      for (unsigned dim : {0u, 1u})
        if (i == body.getArgument(dim)) {
          Value v = t.read(view, t.address(view, {dim ? column : row}, {0}));
          return t.broadcast(v, t.shaped(shape, t.elem(v.getType())), dim);
        }
    }
    return {};
  }
  Value project(Value scalar) {
    if (auto it = bound.find(scalar); it != bound.end())
      return it->second;
    Value result;
    auto *op = scalar.getDefiningOp();
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      Value v = c.getType().isIndex()
                    ? t.integer(cast<IntegerAttr>(c.getValue()).getInt())
                    : Value(t.b.create<arith::ConstantOp>(t.loc, c.getValue()));
      result = splat(v);
    } else if (auto load = sample(scalar)) {
      Value mask = valid;
      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        Value guard = project(branch.getCondition());
        mask = mask ? Value(t.b.create<arith::AndIOp>(t.loc, mask, guard)) : guard;
      }
      if (!mask)
        result = readMatrix(load);
      if (!result) {
        SmallVector<Value> coords;
        bool matrix = shape.size() == 2;
        auto flatten = [&](Value v) -> Value {
          return matrix && v ? t.reshapeTile(v, {shape[0] * shape[1]}) : v;
        };
        for (Value coord : load.getIndices())
          coords.push_back(flatten(project(coord)));
        auto view = load.getMemRef();
        auto offsets = t.address(view, coords, SmallVector<int64_t>(coords.size(), 0));
        result = t.read(view, offsets, flatten(mask));
        if (matrix)
          result = t.reshapeTile(result, shape);
      }
    } else {
      SmallVector<Value> operands;
      for (auto operand : op->getOperands())
        operands.push_back(project(operand));
      Type element = scalar.getType().isIndex() ? Type(t.b.getI64Type()) : scalar.getType();
      result = buildTileElementwise(t, *op, operands, t.shaped(shape, element));
    }
    bound[scalar] = result;
    return result;
  }
};

static std::optional<ReducedProduct>
reducedProduct(func::FuncOp fn, Operation &space, const CallFacts *facts) {
  if (fn->hasAttr("block.pre_stage") || space.getNumOperands() != 1)
    return {};
  auto out = space.getOperand(0);
  Dependencies deps{fn, facts, out, DenseMap<Value, unsigned>()};
  auto owners = orderedArgDim(fn, facts, out, 0).value_or(0);
  return shared::analyzeReducedProduct(space, owners,
      [&](memref::LoadOp op) { return deps.readOnly(op); }, shared::isScalarProjection,
      "block.native_product");
}

// Bound logical dimensions separately from physical tile extents. Partial
// panel loads use zero, but a consumer such as exp(0) need not produce zero.
// Mask the *result* of the elementwise expression before reducing it.
struct PanelBounds {
  Tiles &t;
  int64_t rows, cols;
  int64_t height, width;

  Value axis(Value id, int64_t count) const {
    return t.stepped(t.b.create<arith::MulIOp>(t.loc, id, t.integer(count)), count);
  }

  Value mask(Value r, Value c) const {
    auto guard = [&](Value coordinates, int64_t limit, int index) {
      // Both panel origins and lane offsets are nonnegative. Extents
      // fit in signed i32 and the stepping arithmetic is widened.
      auto active = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::slt,
          coordinates, t.like(t.integer(limit), coordinates.getType()));
      return t.like(active, t.shaped({rows, cols}, t.b.getI1Type()), index);
    };
    Value result;
    if (height % rows)
      result = guard(r, height, 0);
    if (width % cols) {
      auto inside = guard(c, width, 1);
      result = result ? Value(t.b.create<arith::AndIOp>(t.loc, result, inside)) : inside;
    }
    return result;
  }
};

static Value readPanel(Tiles &t, Value base, Value i, Value j,
                       int64_t rows, int64_t cols, bool rect,
                       int64_t height = 0, int64_t width = 0) {
  if (rect) {
    // A rectangular transfer pads the physical bounds. A subdomain that
    // ends inside its parent view needs an explicit logical range check.
    auto shape = t.fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(base).getArgNumber(), "block.shape");
    if ((!(height % rows) && !(width % cols)) ||
        (shape && shape.size() == 2 && shape[0] == height && shape[1] == width))
      return readMatrixRectangle(t, base, {i, j}, {rows, cols}, false);
  }
  PanelBounds panel{t, rows, cols, height, width};
  auto r = panel.axis(i, rows), c = panel.axis(j, cols);
  return t.read(base, t.address(base, {r, c}, {0, 1}), panel.mask(r, c));
}

static void packPanelBank(OwnerTiles &t, int64_t slot, int64_t size,
                          int64_t rows, int64_t depth, int64_t workers) {
  auto &b = t.b;
  auto loc = t.loc;
  Value panels = t.integer(depth / size);
  auto count = t.integer((rows / size) * (depth / size));
  auto loop = b.create<scf::ForOp>(loc, t.pid(0), count, t.integer(workers));
  loop->setAttr("block.runtime_range", b.getUnitAttr());
  b.setInsertionPointToStart(loop.getBody());
  Value i = b.create<arith::DivSIOp>(loc, loop.getInductionVar(), panels);
  Value j = b.create<arith::RemSIOp>(loc, loop.getInductionVar(), panels);
  auto x = readPanel(t, t.fn.getArgument(slot), i, j, size, size, false);
  auto y = t.op("transpose", x, x.getType())->getResult(0);
  auto ws = t.fn.getArguments().back();
  auto r = t.stepped(b.create<arith::MulIOp>(loc, j, t.integer(size)), size);
  auto c = t.stepped(b.create<arith::MulIOp>(loc, i, t.integer(size)), size);
  t.write(ws, t.address(ws, {r, c}, {0, 1}), y);
  b.setInsertionPointAfter(loop);
  t.op("end");
}

// Partial sums occupy complete rows immediately after the packed bank.
static Value packedPartialAddress(Tiles &t, Value view, Value index, const ReducedProduct &p) {
  auto pitch = t.like(t.integer(p.n), index.getType());
  auto start = t.like(t.integer(p.k), index.getType());
  auto r = t.b.create<arith::DivSIOp>(t.loc, index, pitch);
  auto c = t.b.create<arith::RemSIOp>(t.loc, index, pitch);
  auto row = t.b.create<arith::AddIOp>(t.loc, start, r);
  return t.address(view, {row, c}, {0, 0});
}

static void emitPartial(OwnerTiles &t, ReducedProduct &p, int64_t size,
                        int64_t depth, bool rect, bool packed) {
  auto &b = t.b;
  auto loc = t.loc;
  auto base = [&](Value view) {
    return t.fn.getArgument(cast<BlockArgument>(view).getArgNumber());
  };
  auto group = t.pid(0);
  Value i = group, j;
  auto zero = t.integer(0);
  if (!p.full) {
    j = t.pid(1);
  } else {
    // Fold pairs of complementary triangular rows into equal-sized strips.
    // The diagonal belongs to exactly one workgroup, with no atomics.
    // For odd counts the last strip contains just the middle triangular row.
    int64_t count = llvm::divideCeil(p.n, size);
    auto n = t.integer(count);
    auto stride = p.symmetric ? t.integer(count + 1) : n;
    i = b.create<arith::DivUIOp>(loc, group, stride);
    j = b.create<arith::RemUIOp>(loc, group, stride);
    if (p.symmetric) {
      auto rem = b.create<arith::SubIOp>(loc, n, i);
      auto front = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, j, rem);
      auto one = t.integer(1);
      j = b.create<arith::SelectOp>(loc, front, b.create<arith::AddIOp>(loc, i, j),
                                    b.create<arith::SubIOp>(loc, j, one));
      i = b.create<arith::SelectOp>(loc, front, i, b.create<arith::SubIOp>(loc, rem, one));
    }
  }
  auto ty = t.shaped({size, size}, b.getF32Type());
  auto dot = b.create<scf::ForOp>(loc, zero, t.integer(llvm::divideCeil(p.k, depth)), t.integer(1),
                                   ValueRange{t.like(t.scalar(0), ty)});
  dot->setAttr("block.runtime_range", b.getUnitAttr());
  b.setInsertionPointToStart(dot.getBody());
  Value k = dot.getInductionVar();
  auto a = readPanel(t, base(p.a.getMemRef()), i, k, size, depth, rect, p.m, p.k);
  auto rhs = packed ? t.fn.getArguments().back() : base(p.b.getMemRef());
  bool transpose = p.transpose && !packed;
  auto w = transpose ? readPanel(t, rhs, j, k, size, depth, rect, p.n, p.k)
                     : readPanel(t, rhs, k, j, depth, size, rect, p.k, p.n);
  b.create<scf::YieldOp>(loc, t.dot(a, w, transpose, dot.getRegionIterArgs()[0]));
  b.setInsertionPointAfter(dot);
  auto fold = [&](Value x, Value y, Value acc) {
    Projection epilogue{t, {size, size}, DenseMap<Value, Value>(), {}, {}, {}};
    epilogue.bound[p.dot.getResult(0)] = acc;
    for (auto side : p.sides)
      epilogue.bound[side.getResult()] =
          readPanel(t, base(side.getMemRef()), x, y, size, size, rect, p.m, p.n);
    Value term = epilogue.project(p.term);
    if (p.m % size || p.n % size) {
      PanelBounds bounds{t, size, size, p.m, p.n};
      Value valid = bounds.mask(bounds.axis(x, size), bounds.axis(y, size));
      term = b.create<arith::SelectOp>(loc, valid, term, t.like(t.scalar(0), ty));
    }
    auto sums = t.reduce(term, "sum", 1);
    return p.full ? t.reduce(sums, "sum", 0) : sums;
  };
  auto total = fold(i, j, dot.getResult(0));
  if (p.symmetric) {
    auto mirror = t.op("transpose", dot.getResult(0), ty)->getResult(0);
    auto reverse = fold(j, i, mirror);
    auto other = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, i, j);
    total = b.create<arith::SelectOp>(loc, other, b.create<arith::AddFOp>(loc, total, reverse), total);
  }
  auto ws = t.fn.getArgument(t.fn.getNumArguments() - 1);
  auto width = p.full ? 1 : size;
  auto part = p.full ? zero : j;
  if (rect) {
    Value values = p.full ? t.like(total, t.shaped({1, 1}, b.getF32Type()))
                          : t.reshapeTile(total, {1, width});
    writeMatrixRectangle(t, ws, values, {part, group});
  } else {
    auto columns = t.stepped(b.create<arith::MulIOp>(loc, group, t.integer(width)), width);
    auto address = packed ? packedPartialAddress(t, ws, columns, p)
                          : t.address(ws, {part, columns}, {-1, 0});
    t.write(ws, address,
            t.like(total, t.shaped({width}, b.getF32Type())));
  }
  t.op("end");
}

// Return the bound leading logical axis for a physically contiguous
// [free, k0, ..., kd] operand. The original projection may already have
// collapsed the depth digits into one induction variable.
static BlockArgument contiguousDepth(Product &p, OwnerTiles &t) {
  if (!p.shape.projectedF32 || !llvm::isPowerOf2_64(p.rowMask)) return {};
  auto read = p.lhs.getDefiningOp<memref::LoadOp>();
  if (!read || read.getIndices().size() < 3) return {};
  auto arg = dyn_cast<BlockArgument>(read.getMemRef());
  if (!arg || !arg.hasOneUse()) return {};
  auto ix = read.getIndices();
  auto &body = t.space.getRegion(0).front();
  if (ix.front() != body.getArgument(llvm::Log2_64(p.rowMask))) return {};
  auto shape = t.shape(arg);
  auto strides = t.fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
  if (!shape || !strides || shape.size() != ix.size() || strides.size() != ix.size() ||
      shape[0] != p.shape.m)
    return {};
  int64_t scale = 1;
  for (int i = ix.size() - 1; i >= 1; --i) {
    if (shape[i] <= 0 || shape[i] > p.shape.k / scale || strides[i] != scale)
      return {};
    scale *= shape[i];
  }
  if (scale != p.shape.k || strides[0] != scale) return {};
  if (p.loops.size() + 1 == ix.size()) {
    for (unsigned i = 1; i < ix.size(); ++i)
      if (ix[i] != p.loops[i - 1].getInductionVar() || shape[i] != p.depths[i - 1])
        return {};
    return arg;
  }
  if (p.loops.size() != 1) return {};
  Value q = ix[1];
  for (unsigned i = 2; i < ix.size(); ++i) {
    auto div = q.getDefiningOp<arith::DivUIOp>();
    auto rem = ix[i].getDefiningOp<arith::RemUIOp>();
    if (!div || !rem || div.getLhs() != rem.getLhs() ||
        getConstantIntValue(div.getRhs()) != shape[i] ||
        getConstantIntValue(rem.getRhs()) != shape[i])
      return {};
    q = div.getLhs();
  }
  return q == p.loops.front().getInductionVar() ? arg : BlockArgument{};
}

struct Emitter {
  OwnerTiles &t;
  Product &p;
  const MatrixTarget *caps;
  SmallVector<Value> free;
  int64_t m, n, k;
  BlockArgument packedLhs;

  Value expand(Value lane, int axis, int64_t height, int64_t width) {
    return t.reshapeTile(t.broadcast(lane, t.shaped({height, width}, t.elem(lane.getType())),
                                     axis), {height * width});
  }
  // Reverse a row-major collapse while all coordinates are still 1D.
  Value take(Value &coordinate, int64_t size, int64_t &remaining) {
    // A leading unit axis that survives the collapse has no varying
    // coordinate. The last non-unit digit still lives in coordinate.
    if (size == 1)
      return t.like(t.integer(0), coordinate.getType());
    // Free coordinates are clipped at the grid edge. Depth coordinates
    // can run past the end by at most k-1 in the final panel. Dividing
    // away any inner digits can only decrease that excess.
    int64_t maximum = remaining + k - 1;
    remaining /= size;
    if (remaining == 1)
      return coordinate;
    // The product and the final padded depth lane fit in signed i32.
    // Compute quotient once and recover its residue without a second divide.
    auto word = t.b.getI32Type();
    Value x = t.castElement(coordinate, word);
    Value divisor = t.like(t.b.create<arith::ConstantIntOp>(t.loc, size, 32), x.getType());
    // The bounds above prove both operands nonnegative in signed i32.
    // Prevent wide unsigned-division emulation in array-based exits.
    Value q;
    if (caps && caps->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular) {
      // Avoid lowering a proved nonnegative coordinate to signed division
      // with sign correction on both sides of the quotient.
      for (unsigned bits : {32u, 64u}) {
        auto scale = boundedQuotientScale(maximum, size, bits);
        if (!scale)
          continue;
        // On a long spatial dimension the intermediate product can
        // require more bits than either the coordinate or its quotient.
        Value dividend = bits == 32 ? x : coordinate;
        auto constant = [&](int64_t n) {
          return t.like(t.b.create<arith::ConstantIntOp>(t.loc, n, bits), dividend.getType());
        };
        if (scale->first != 1)
          dividend = t.b.create<arith::MulIOp>(t.loc, dividend, constant(scale->first));
        Value value = t.b.create<arith::ShRUIOp>(t.loc, dividend, constant(scale->second));
        q = t.castElement(value, word);
        break;
      }
    }
    if (!q)
      q = t.b.create<arith::DivSIOp>(t.loc, x, divisor);
    Value r = t.b.create<arith::SubIOp>(t.loc, x, t.b.create<arith::MulIOp>(t.loc, q, divisor));
    coordinate = t.widen(q);
    return t.widen(r);
  }
  // An unguarded two-dimensional operand needs neither flattened sample
  // coordinates nor a gather on targets with rectangular transfers.
  Value rectangle(bool left, Value depth, Value group, Value step, bool &transpose) {
    if (left && packedLhs) {
      auto panel = t.b.create<arith::DivSIOp>(t.loc, step, t.integer(k));
      return readMatrixRectangle(t, packedLhs, {group, panel}, {m, k}, false);
    }
    // A row-major bank indexed by independent depth digits is still
    // rectangular. Keep the row and depth vectors separate so that
    // pointer-based backends can coalesce complete weight rows.
    if (left && p.loops.size() > 1 && !(p.shape.k % k) &&
        caps && caps->globalTransfer != MatrixTarget::GlobalTransfer::Rectangular) {
      if (auto bank = contiguousDepth(p, t)) {
        SmallVector<Value> coords(p.depths.size() + 1);
        SmallVector<int64_t> axes(coords.size(), 1);
        coords.front() = free[llvm::Log2_64(p.rowMask)];
        axes.front() = 0;
        int64_t count = p.shape.k;
        for (int i = int(p.depths.size()) - 1; i >= 0; --i)
          coords[i + 1] = take(depth, p.depths[i], count);
        return t.read(bank, t.address(bank, coords, axes));
      }
    }
    auto read = (left ? p.lhs : p.rhs).getDefiningOp<memref::LoadOp>();
    if (!read || p.loops.size() != 1 || p.sizes.size() != 2 ||
        read.getIndices().size() != 2 || p.shape.k % k)
      return {};
    auto owner = t.space.getRegion(0).front().getArgument(!left);
    auto iv = p.loops.front().getInductionVar();
    auto coords = read.getIndices();
    bool ownerFirst = coords[0] == owner && coords[1] == iv;
    if ((!ownerFirst && (coords[0] != iv || coords[1] != owner)) ||
        (left && !ownerFirst))
      return {};
    transpose = !left && ownerFirst;
    auto view = read.getMemRef();
    if (caps && caps->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular) {
      Value panel = t.b.create<arith::DivUIOp>(t.loc, step, t.integer(k));
      // Shallow IEEE panels feed SIMT operations. The setup and
      // synchronization of an asynchronous transfer can dominate a
      // single operand fragment. Retain structured, synchronous loads.
      bool dma = caps->allowTensorMemory && !(p.shape.projectedF32 && k <= 16);
      if (ownerFirst)
        return readMatrixRectangle(t, view, {group, panel}, {left ? m : n, k},
                                   dma);
      return readMatrixRectangle(t, view, {panel, group}, {k, n}, dma);
    }
    auto axis = free[!left];
    if (ownerFirst)
      return t.read(view, t.address(view, {axis, depth}, {0, 1}));
    return t.read(view, t.address(view, {depth, axis}, {0, 1}));
  }
  Value panel(bool left, Value depth, Value live, Value side, Value group,
              Value step, bool &transpose) {
    if (!side)
      if (auto v = rectangle(left, depth, group, step, transpose))
        return v;
    int64_t height = left ? m : k, width = left ? k : n;
    Projection projection{t, {height * width}, DenseMap<Value, Value>(), {}, {}, {}};
    if (live)
      projection.valid = expand(live, left, height, width);
    if (side) {
      Value mask = expand(side, !left, height, width);
      projection.valid = projection.valid
                             ? Value(t.b.create<arith::AndIOp>(t.loc, projection.valid, mask))
                             : mask;
    }
    auto &body = t.space.getRegion(0).front();
    for (auto [i, axis] : llvm::enumerate(free))
      if (bool(p.rowMask & (1u << i)) == left)
        projection.bound[body.getArgument(i)] = expand(axis, !left, height, width);
    int64_t count = p.shape.k;
    for (int i = int(p.loops.size()) - 1; i >= 0; --i) {
      auto axis = take(depth, p.depths[i], count);
      projection.bound[p.loops[i].getInductionVar()] = expand(axis, left, height, width);
    }
    return t.reshapeTile(projection.project(left ? p.lhs : p.rhs), {height, width});
  }
  // Split the contraction only. Biases and other possibly nonlinear
  // epilogue operations execute exactly once, after the merge.
  Value depthPartials(int64_t parts, Value group) {
    bool rect = caps && caps->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular;
    auto fn = t.fn;
    unsigned slot = fn.getNumArguments();
    int64_t width = m * n, length = p.shape.m * p.shape.n;
    auto pre = columnStage(fn, rect ? "exits/cutile" : "exits/triton", parts,
                           length, k, width, false, 2, 3);
    auto layout = t.b.getDenseI64ArrayAttr({k * parts, length, k, width});
    Tiles tile(pre, "column_partials", "", "block", pre.getArgument(slot));
    tile.blockFragments = true;
    tile.program->setAttr("block.column_fold", layout);
    t.program->setAttr("block.column_fold", layout);
    auto &b = tile.b;
    auto loc = tile.loc;
    auto at = tile.pid(0), part = tile.pid(1);
    auto columns = tile.integer(p.shape.n / n);
    auto i = b.create<arith::DivUIOp>(loc, at, columns);
    auto j = b.create<arith::RemUIOp>(loc, at, columns);
    int64_t count = p.shape.k / (parts * k);
    Value start = b.create<arith::MulIOp>(loc, part, tile.integer(count));
    auto ty = tile.shaped({m, n}, b.getF32Type());
    auto acc = b.create<scf::ForOp>(loc, tile.integer(0), tile.integer(count),
        tile.integer(1), ValueRange{tile.like(tile.scalar(0), ty)});
    acc->setAttr("block.runtime_range", b.getUnitAttr());
    b.setInsertionPointToStart(acc.getBody());
    auto index = b.create<arith::AddIOp>(loc, start, acc.getInductionVar());
    auto operand = [&](Value v, Value row, int64_t height) {
      auto base = cast<BlockArgument>(sample(v).getMemRef()).getArgNumber();
      return readPanel(tile, pre.getArgument(base), row, index, height, k, rect);
    };
    auto lhs = operand(p.lhs, i, m), rhs = operand(p.rhs, j, n);
    b.create<scf::YieldOp>(loc, tile.dot(lhs, rhs, true, acc.getRegionIterArgs()[0]));
    b.setInsertionPointAfter(acc);
    // Consecutive partials for a workgroup have a fixed stride. This
    // avoids a global transpose between accumulation and reduction.
    auto scratch = pre.getArgument(slot);
    if (rect) {
      writeMatrixRectangle(tile, scratch, reshapeMatrixTile(tile, acc.getResult(0), {1, width}),
                           {part, at});
    } else {
      auto cols = tile.stepped(b.create<arith::MulIOp>(loc, at, tile.integer(width)), width);
      tile.write(scratch, tile.address(scratch, {part, cols}, {-1, 0}),
                 reshapeMatrixTile(tile, acc.getResult(0), {width}));
    }
    tile.op("end");
    auto all = readPanel(t, fn.getArgument(slot), t.integer(0), group, parts, width, rect);
    return t.reshapeTile(t.reduce(all, "sum", 0), {m, n});
  }

  Value outerOperand(bool left, Value step, Value live) {
    Projection projection{t, {left ? m : n}, DenseMap<Value, Value>(), live, {}, {}};
    auto &body = t.space.getRegion(0).front();
    for (auto [i, axis] : llvm::enumerate(free))
      if (bool(p.rowMask & (1u << i)) == left)
        projection.bound[body.getArgument(i)] = axis;
    int64_t count = p.shape.k;
    for (int i = int(p.loops.size()) - 1; i >= 0; --i) {
      auto coordinate = take(step, p.depths[i], count);
      projection.bound[p.loops[i].getInductionVar()] = projection.splat(coordinate);
    }
    return projection.project(left ? p.lhs : p.rhs);
  }

  Value partialOrProduct(int64_t parts, Value group, Value rowId, Value colId,
                         Value validRow, Value validCol) {
    if (parts > 1) return depthPartials(parts, group);
    auto &b = t.b;
    auto loc = t.loc;
    auto type = t.shaped({m, n}, b.getF32Type());
    auto end = t.integer(p.shape.k);
    auto acc = b.create<scf::ForOp>(
        loc, t.integer(0), end, t.integer(k), ValueRange{t.broadcast(t.scalar(0), type)});
    if (k > 1)
      acc->setAttr("block.runtime_range", b.getUnitAttr());
    b.setInsertionPointToStart(acc.getBody());
    if (k == 1) {
      auto a = outerOperand(true, acc.getInductionVar(), validRow);
      auto x = outerOperand(false, acc.getInductionVar(), validCol);
      auto product = b.create<arith::MulFOp>(loc, t.like(a, type, 0), t.like(x, type, 1),
                                           arith::FastMathFlags::contract);
      auto sum = b.create<arith::AddFOp>(loc, acc.getRegionIterArgs()[0], product,
                                       arith::FastMathFlags::contract);
      b.create<scf::YieldOp>(loc, sum.getResult());
      b.setInsertionPointAfter(acc);
      return acc.getResult(0);
    }
    Value depth = t.stepped(acc.getInductionVar(), k), live;
    if (p.shape.k % k)
      live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, depth,
                                     t.like(end, depth.getType()));
    bool transposed = false;
    Value lhs = panel(true, depth, live, validRow, rowId, acc.getInductionVar(), transposed);
    Value rhs = panel(false, depth, live, validCol, colId, acc.getInductionVar(), transposed);
    b.create<scf::YieldOp>(loc, t.dot(lhs, rhs, transposed, acc.getRegionIterArgs()[0]));
    b.setInsertionPointAfter(acc);
    return acc.getResult(0);
  }

  void emit(int64_t parts) {
    auto &b = t.b;
    auto loc = t.loc;
    if (caps && caps->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular &&
        parts == 1 && !(p.shape.k % k) && !(p.shape.m % m) &&
        !t.fn->hasAttr("block.native_views")) {
      packedLhs = contiguousDepth(p, t);
      if (packedLhs) {
        NamedAttrList views;
        views.set(std::to_string(packedLhs.getArgNumber()),
                  b.getDenseI64ArrayAttr({p.shape.m, p.shape.k}));
        t.fn->setAttr("block.native_views", views.getDictionary(b.getContext()));
      }
    }
    auto pid = t.pid(0), columns = t.integer(llvm::divideCeil(p.shape.n, n));
    Value rowId = b.create<arith::DivUIOp>(loc, pid, columns);
    Value colId = b.create<arith::RemUIOp>(loc, pid, columns);
    auto row = t.stepped(b.create<arith::MulIOp>(loc, rowId, t.integer(m)), m);
    auto col = t.stepped(b.create<arith::MulIOp>(loc, colId, t.integer(n)), n);
    // Test collapsed coordinates before recovering their individual
    // digits. Inactive lanes use a legal coordinate even during address
    // arithmetic, and never issue an external read or a publication.
    auto restrictAxis = [&](Value &v, int64_t size, int64_t width) -> Value {
      if (!(size % width))
        return {};
      Value mask = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, v,
                                           t.like(t.integer(size), v.getType()));
      v = t.select(mask, v, t.like(t.integer(0), v.getType()));
      return mask;
    };
    auto validRow = restrictAxis(row, p.shape.m, m);
    auto validCol = restrictAxis(col, p.shape.n, n);
    free.resize(p.sizes.size());
    int64_t rowsLeft = p.shape.m, colsLeft = p.shape.n;
    for (int i = int(free.size()) - 1; i >= 0; --i)
      free[i] = (p.rowMask & (1u << i)) ? take(row, p.sizes[i], rowsLeft)
                                        : take(col, p.sizes[i], colsLeft);
    auto result = partialOrProduct(parts, pid, rowId, colId, validRow, validCol);
    // Keep an exact matrix publication two-dimensional through the
    // epilogue, preserving the downstream accumulator's lane layout.
    bool direct = p.sizes.size() == 2 && !validRow && !validCol;
    Projection epilogue{t, {m * n}, DenseMap<Value, Value>(), {}, {}, {}};
    if (validRow)
      epilogue.valid = expand(validRow, 0, m, n);
    if (validCol) {
      Value mask = expand(validCol, 1, m, n);
      epilogue.valid = epilogue.valid
                           ? Value(b.create<arith::AndIOp>(loc, epilogue.valid, mask))
                           : mask;
    }
    if (direct) {
      epilogue.shape = {m, n};
      epilogue.row = free[0];
      epilogue.column = free[1];
      if (caps && caps->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular) {
        epilogue.rowId = rowId;
        epilogue.colId = colId;
        epilogue.allowBulk = caps->allowTensorMemory;
      }
    }
    SmallVector<Value> indices;
    auto &body = t.space.getRegion(0).front();
    for (auto [i, v] : llvm::enumerate(free)) {
      Value coord = direct ? t.broadcast(v, t.shaped({m, n}, b.getI64Type()), i)
                           : expand(v, (p.rowMask & (1u << i)) ? 0 : 1, m, n);
      epilogue.bound[body.getArgument(i)] = coord;
      indices.push_back(coord);
    }
    epilogue.bound[p.loops.front().getResult(0)] =
        direct ? result : t.reshapeTile(result, {m * n});
    auto value = epilogue.project(p.store.getValue());
    auto dst = p.store.getMemRef();
    if (direct && caps && caps->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular)
      writeMatrixRectangle(t, dst, value, {rowId, colId});
    else if (direct)
      t.write(dst, t.address(dst, free, {0, 1}), value);
    else
      t.write(dst, t.address(dst, indices, SmallVector<int64_t>(indices.size(), 0)),
              value, epilogue.valid);
    t.op("end");
  }
};
} // namespace

bool projectReducedProduct(func::FuncOp fn, Operation &space, StringRef unit,
                           OwnerAccess access, const compiler::TargetProfile &profile) {
  auto caps = profile.services.get<MatrixTarget>();
  auto machine = profile.services.get<OwnerMachine>();
  if (!caps || !machine || machine->warpSize < 16 ||
      !space.hasAttr("block.owner_tile"))
    return false;
  auto *facts = profile.services.get<CallFacts>();
  auto plan = reducedProduct(fn, space, facts);
  if (!plan) return false;
  auto &p = *plan;
  p.symmetric &= profile.features.count("reuse-symmetric-products") != 0;
  bool rect = caps->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular;
  int64_t size = machine->warpSize, depth = rect && p.a.getType().isF32() ? 16 : 32;
  if (p.k % depth && !(p.k % 16)) depth = 16;
  int64_t warps = 1, residency = 0;
  // A pointer panel with fringes keeps index, validity, accumulator and
  // side-input tiles live together. When even a full grid cannot fill
  // one wave, split the two free axes before spending additional lanes.
  // Plan from the full grid so reflecting rectangles changes only work,
  // never the local kernel in a controlled comparison.
  if (p.full && !rect && p.a.getType().isF32() && machine->projectedWarps > 1 &&
      (p.m % size || p.n % size || p.k % depth)) {
    int64_t tiles = llvm::divideCeil(p.m, size) * llvm::divideCeil(p.n, size);
    auto minTile = machine->minimumMatrixRows;
    if (facts && tiles < facts->participants && minTile > 0 && minTile < size &&
        llvm::isPowerOf2_64(minTile) && std::min(p.m, p.n) >= minTile)
      size = minTile;
    // Aim for one memory packet of outputs per lane. The thread block
    // capacity and the maximum legal producer team remain hard bounds.
    int64_t packet = std::max<int64_t>(1, machine->ownerVectorBytes / sizeof(float));
    int64_t blocks = llvm::divideCeil(size * size, packet * machine->warpSize);
    int64_t limit = std::min<int64_t>(machine->projectedWarps,
                                      machine->parallelMembers / machine->warpSize);
    if (limit > 0)
      warps = std::min(llvm::bit_floor<uint64_t>(limit), llvm::PowerOf2Ceil(blocks));
  }
  int64_t live = size * (2 * depth + size * (3 + int64_t(p.sides.size())));
  if (live > machine->residentRegisters || p.k < depth / 2 ||
      p.m < size / 2 || p.n < size / 2)
    return false;
  int64_t rows = llvm::divideCeil(p.m, size), cols = llvm::divideCeil(p.n, size);
  int64_t groups = p.symmetric ? rows * (rows + 1) / 2 : rows * cols;
  int64_t width = p.full ? 1 : size, parts = p.full ? 1 : cols;
  int64_t length = p.full ? groups : rows * size;
  int64_t merge = llvm::PowerOf2Ceil(p.full ? groups : parts);
  if (parts > 65535 ||
      merge * width > machine->residentRegisters / 4 ||
      length > INT32_MAX || groups > INT32_MAX)
    return false;
  unsigned slot = fn.getNumArguments();
  // With transposed IEEE operands, pointer panels otherwise repeat a
  // strided register exchange at every depth step. A packed bank costs
  // one read and one write, amortized over independent output rows.
  int64_t bank = -1;
  if (p.full && !rect && p.transpose && p.b.getType().isF32() &&
      rows >= 8 && p.k >= 8 * size && !(p.k % size) && !(p.n % size) &&
      p.k + int64_t(llvm::divideCeil(groups, p.n)) <= INT32_MAX / p.n) {
    auto arg = cast<BlockArgument>(p.b.getMemRef());
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
    if (dims && dims.size() == 2 && dims[0] == p.n && dims[1] == p.k)
      bank = arg.getArgNumber();
  }
  bool packed = bank >= 0;
  // The long matrix loop runs in the producer. Raising occupancy on
  // the single reduction CTA cannot hide its operand latency. Request
  // more resident producers only when the grid and register model agree.
  if (rect && p.full && p.a.getType().isF32() && facts && facts->participants > 0 &&
      machine->projectedIssueFmas && p.k / depth >= 8 && live > 0) {
    int64_t blocks = std::min<int64_t>({4, groups / facts->participants,
                                        machine->residentRegisters / live});
    if (blocks > 2 && machine->parallelMembers == 4 * size) {
      warps = machine->parallelMembers / size;
      residency = blocks;
    }
  }
  auto pre = columnStage(fn, unit, parts, length, size, width, false, warps, 3,
                         packed ? 2 : 1, false, bank, residency);
  auto layout = Builder(fn).getDenseI64ArrayAttr({size * parts, length, size, width});
  if (packed) {
    OpBuilder b(fn);
    auto next = cast<func::FuncOp>(b.clone(*pre));
    next.setName("column_partials_1");
    next->setAttr("block.entry", b.getStringAttr(next.getName()));
    OwnerTiles first(pre, space, unit, access, pre.getArgument(slot));
    first.program->setAttr("block.column_fold", layout);
    first.program->setAttr("block.partial_phase", b.getI64IntegerAttr(0));
    packPanelBank(first, bank, size, p.n, p.k, groups);
    pre = next;
  }
  OwnerTiles partial(pre, space, unit, access, pre.getArgument(slot));
  partial.program->setAttr("block.column_fold", layout);
  if (packed)
    partial.program->setAttr("block.partial_phase", partial.b.getI64IntegerAttr(1));
  emitPartial(partial, p, size, depth, rect, packed);
  Tiles t(fn, "owners", unit);
  t.program->setAttr("block.owner_tile", t.b.getI64IntegerAttr(width));
  t.program->setAttr("block.column_fold", layout);
  t.program->removeAttr("block.project_nested_rows");
  auto ws = fn.getArgument(slot);
  auto id = t.pid(0);
  Value values;
  if (p.full) {
    auto idx = t.lanes(merge);
    Value mask;
    if (merge != length)
      mask = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::ult, idx,
                                        t.like(t.integer(length), idx.getType()));
    Value address = packed ? packedPartialAddress(t, ws, idx, p)
                           : t.address(ws, {t.integer(0), idx}, {-1, 0});
    values = t.read(ws, address, mask);
  } else {
    values = readPanel(t, ws, t.integer(0), id, merge, width, rect, parts, length);
  }
  Value value = t.reduce(values, "sum", 0);
  auto indices = t.stepped(t.b.create<arith::MulIOp>(t.loc, id, t.integer(width)), width);
  auto dst = p.store.getMemRef();
  Value valid;
  if (!p.full && p.m != length)
    valid = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::ult, indices,
                                     t.like(t.integer(p.m), indices.getType()));
  t.write(dst, t.address(dst, indices, {0}),
          t.like(value, t.shaped({width}, t.b.getF32Type())), valid);
  t.op("end");
  space.erase();
  return true;
}

std::optional<MappedProductShape> projectedProductShape(Operation &space, const CallFacts *facts) {
  if (auto p = analyze(space, facts))
    return p->shape;
  return {};
}

LogicalResult materializeProjectedProduct(Operation &space, DenseI64ArrayAttr tile,
                                          const MatrixTarget *caps,
                                          const OwnerMachine *machine,
                                          int64_t participants,
                                          PatternRewriter &rw) {
  auto product = analyze(space, nullptr);
  auto width = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!product || !width)
    return rw.notifyMatchFailure(&space, "projected product lost its access proof");
  auto [rows, cols] = product->shape.tile(width.getInt(), machine);
  if (!rows || tile.asArrayRef() !=
                   ArrayRef<int64_t>{rows, cols, product->shape.depth(rows, cols, machine)})
    return rw.notifyMatchFailure(&space, "incompatible projected panel");
  OwnerTiles t(space.getParentOfType<func::FuncOp>(), space, "", {});
  t.blockFragments = true;
  t.program->removeAttr("block.mapped_panel");
  t.program->removeAttr("block.projected_product");
  t.program->removeAttr("block.project_nested_rows");
  // The tile program's launch domain includes padding at each panel
  // boundary. The original owner space and ABI keep their logical sizes.
  if (product->shape.m % rows || product->shape.n % cols)
    t.program->setAttr("block.product_extents", t.b.getDenseI64ArrayAttr(
        {product->shape.m, product->shape.n}));
  t.program->removeAttr("block.product_rows");
  t.program->removeAttr("block.compound_depth");
  auto parts = product->shape.depthParts(rows, cols, machine, participants);
  Emitter{t, *product, caps, {}, rows, cols, tile[2], {}}.emit(parts);
  rw.eraseOp(&space);
  return success();
}
} // namespace intentdsl::block
