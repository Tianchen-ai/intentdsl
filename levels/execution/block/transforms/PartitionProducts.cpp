#include "MatrixTransfers.h"
#include "PanelArithmetic.h"
#include "PanelProjection.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::block {
namespace {
using namespace projection;

// One contiguous K partition per author owner. A resident product can
// share its left tile with independent reductions of any admitted
// pointwise images of that tile. Entries in transforms are SSA nodes,
// shared across all consumers; there is no predetermined statistic.
struct Partition : Views {
  using Views::Views;
  Operation *loop = nullptr, *dot = nullptr;
  Value iv, left, right, output, source;
  SmallVector<Value> images, vectors;
  SmallVector<Operation *> transforms;
  DenseSet<Value> seen;
  int64_t parts, rows, columns, depth, span, tm, tn, tk;
  bool arrays, descriptors;

  bool pitch(Value v) {
    if (length(v) == span)
      return true;
    auto *d = v.getDefiningOp();
    return code(d, "ceildiv") && length(d->getOperand(0)) == depth &&
           length(d->getOperand(1)) == parts;
  }

  bool panel(Operation *load, StringRef layout) {
    if (!named(load, "kir.view_load") || load->getParentOp() != loop ||
        load->getAttrOfType<StringAttr>("layout") != layout ||
        !layouts.count(load->getOperand(0)))
      return false;
    auto *range = load->getOperand(1).getDefiningOp();
    if (!named(range, "kir.slice_domain") ||
        range->getAttrOfType<StringAttr>("bounds") != "lu" ||
        length(range->getOperand(0)) != depth)
      return false;
    Value begin = range->getOperand(1);
    auto *lo = begin.getDefiningOp(), *hi = range->getOperand(2).getDefiningOp();
    if (!code(lo, "mul") || lo->getOperand(0) != iv || !pitch(lo->getOperand(1)))
      return false;
    if (code(hi, "minimum") && length(hi->getOperand(1)) == depth)
      hi = hi->getOperand(0).getDefiningOp();
    return code(hi, "add") && hi->getOperand(0) == begin && pitch(hi->getOperand(1));
  }

  bool collect(Value v) {
    if (!seen.insert(v).second || v == source)
      return true;
    auto *op = v.getDefiningOp();
    if (!op)
      return v.getType().isF32() && v.getParentBlock() == &fn.front();
    if (named(op, "kir.constant"))
      return v.getType().isF32();
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!named(op, "kir.map") || !plain(op) || (ty && ty.getRank() != 2) ||
        !getElementTypeOrSelf(v).isF32())
      return false;
    auto k = op->getAttrOfType<StringAttr>("opcode").getValue();
    if (k != "cast" && k != "mul" && k != "add" && k != "sub" && k != "negate")
      return false;
    for (Value input : op->getOperands())
      if ((!getElementTypeOrSelf(input).isF32() && (k != "cast" || input != source)) ||
          !collect(input))
        return false;
    transforms.push_back(op);
    return true;
  }

  bool contribution(Operation *sum) {
    if (!named(sum, "kir.reduce") || !plain(sum) ||
        sum->getAttrOfType<IntegerAttr>("axis").getInt() != 1 ||
        !getElementTypeOrSelf(sum->getResult(0)).isF32())
      return false;
    auto &combine = sum->getRegion(0).front();
    auto *add = combine.back().getOperand(0).getDefiningOp();
    auto *init = sum->getOperand(1).getDefiningOp();
    auto seed = named(init, "kir.constant") ? init->getAttrOfType<FloatAttr>("value") : FloatAttr{};
    if (!seed || !seed.getValue().isZero() || seed.getValue().isNegative() ||
        !code(add, "add") || !plain(add) || !llvm::equal(add->getOperands(), combine.getArguments()) ||
        !collect(sum->getOperand(0)))
      return false;
    images.push_back(sum->getOperand(0));
    return true;
  }

  bool match(const TargetProfile &profile) {
    auto *machine = profile.services.get<OwnerMachine>();
    auto *target = profile.services.get<MatrixTarget>();
    if (!machine || !target || !target->smMmaOpsPerNs ||
        !profile.features.count("register-segments") || !fn->hasAttr("kir.structured") ||
        fn->hasAttr("kir.strict_numerics") ||
        fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
        fn->getAttrOfType<StringAttr>("kir.fp_contract") != "on")
      return false;
    SmallVector<Operation *> stores;
    if (fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
          if (named(op, "kir.forall")) {
            if (loop) return WalkResult::interrupt();
            loop = op;
          } else if (named(op, "kir.tensor_contract")) {
            if (dot) return WalkResult::interrupt();
            dot = op;
          } else if (named(op, "kir.view_store"))
            stores.push_back(op);
          else if (!llvm::StringSwitch<bool>(op->getName().getStringRef())
                         .Cases("func.func", "func.return", "kir.yield", "kir.reduce", true)
                         .Cases("kir.constant", "kir.domain", "kir.dim", "kir.map", true)
                         .Cases("kir.slice_domain", "kir.view_load", true)
                         .Default(false))
            return WalkResult::interrupt();
          return WalkResult::advance();
        }).wasInterrupted() || !loop || !dot || stores.size() < 2 ||
        loop->getParentOp() != fn || dot->getParentOp() != loop || !readLayouts())
      return false;
    auto axes = [&](StringRef attr, ArrayRef<int64_t> dims) {
      auto a = dot->getAttrOfType<DenseI64ArrayAttr>(attr);
      return a && a.asArrayRef() == dims;
    };
    if (!axes("axes_lhs", {1}) || !axes("axes_rhs", {0}) ||
        !axes("batch_lhs", {}) || !axes("batch_rhs", {}) || dot->getNumOperands() != 2)
      return false;
    iv = loop->getRegion(0).front().getArgument(0);
    parts = extent(loop).value_or(0);
    source = dot->getOperand(0);
    auto *a = source.getDefiningOp(), *b = dot->getOperand(1).getDefiningOp();
    if (!named(a, "kir.view_load") || !named(b, "kir.view_load") ||
        !layouts.count(a->getOperand(0)) || !layouts.count(b->getOperand(0)))
      return false;
    left = a->getOperand(0);
    right = b->getOperand(0);
    auto &x = layouts[left], &w = layouts[right];
    auto dtype = getElementTypeOrSelf(left);
    if (x.shape.size() != 2 || w.shape.size() != 2 || x.shape[1] != w.shape[0] ||
        x.strides[1] != 1 || w.strides[1] != 1 ||
        x.strides[0] < x.shape[1] || w.strides[0] < w.shape[1] ||
        getElementTypeOrSelf(right) != dtype || !(dtype.isBF16() || dtype.isF16()) ||
        !nativeProduct(fn, dot, dtype, profile))
      return false;
    rows = x.shape[0];
    depth = x.shape[1];
    columns = w.shape[1];
    if (parts <= 0 || depth % parts || columns > 128)
      return false;
    span = depth / parts;
    if (!panel(a, "ad") || !panel(b, "da"))
      return false;
    for (auto *store : stores) {
      Value dst = store->getOperand(0), src = store->getOperand(1);
      auto layout = store->getAttrOfType<StringAttr>("layout");
      if (!layouts.count(dst) || store->getParentOp() != loop ||
          (layout != "iaa" && layout != "ia") || !coordinate(store->getOperand(2), iv) ||
          !getElementTypeOrSelf(dst).isF32() ||
          !kir::independentOwnerStorage(fn, dst, layout.size(), &facts) ||
          llvm::any_of(dst.getUsers(), [&](Operation *user) {
            return user != store && !named(user, "kir.dim");
          }))
        return false;
      auto shape = ArrayRef<int64_t>(layouts[dst].shape);
      if (layout == "iaa") {
        if (shape != ArrayRef<int64_t>{parts, rows, columns} || output ||
            src != dot->getResult(0))
          return false;
        output = dst;
      } else {
        if (shape != ArrayRef<int64_t>{parts, rows} || !contribution(src.getDefiningOp()))
          return false;
        vectors.push_back(dst);
      }
    }
    if (!output || vectors.empty() || !seen.count(source))
      return false;
    arrays = target->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular;
    tn = std::max<uint64_t>(16, llvm::PowerOf2Ceil(columns));
    // Count the live FP32 accumulators and side contributions in addition
    // to both staged source panels. Each owner publishes one complete
    // product row, so no second block can duplicate a side write.
    for (int64_t m : {64, 32, 16})
      for (int64_t k : {128, 64, 32, 16}) {
        int64_t panels = (m + tn) * k * 2;
        int64_t words = panels / 4 + m * (tn + vectors.size()) +
                        m * k * std::max<size_t>(2, transforms.size());
        if (rows % m || span % k || parts * (rows / m) > INT32_MAX ||
            panels * 2 > machine->panelBytes || words > machine->residentRegisters ||
            m * k > machine->contributionLimit)
          continue;
        tm = m;
        tk = k;
        descriptors = target->globalTransfer == MatrixTarget::GlobalTransfer::Descriptor &&
                      target->allowTensorMemory &&
                      matrixDescriptorCompatible(x.shape, x.strides, {tm, tk}, 2) &&
                      matrixDescriptorCompatible(w.shape, w.strides, {tk, tn}, 2);
        return true;
      }
    return false;
  }
};

void materialize(Partition &p) {
  auto fn = p.fn;
  SmallVector<Value, 2> axes(2, p.output);
  Tiles t(fn, "owners", "", "block", axes);
  t.blockFragments = true;
  auto &b = t.b;
  auto loc = t.loc;
  publish(p, p.output, b);
  t.program->setAttr("axes", b.getDenseI64ArrayAttr({0, 1}));
  t.program->setAttr("block.owners", b.getI64IntegerAttr(p.parts * p.rows));
  t.program->setAttr("block.owner_tile", b.getI64IntegerAttr(p.tm));
  t.program->setAttr("block.partition_product",
                     b.getDenseI64ArrayAttr({p.tm, p.tn, p.tk, int64_t(p.vectors.size())}));
  t.program->setAttr("block.token_span", b.getI64IntegerAttr(p.tk));
  if (p.descriptors)
    t.program->setAttr("block.segment_transfers", b.getBoolAttr(true));
  auto tick = [&](int64_t n) { return b.create<arith::ConstantIntOp>(loc, n, 32); };
  auto mul = [&](Value v, int64_t n) {
    return b.create<arith::MulIOp>(loc, v, t.integer(n));
  };
  Value pid = t.pid(0), perPart = t.integer(p.rows / p.tm);
  Value part = b.create<arith::DivUIOp>(loc, pid, perPart);
  Value tile = b.create<arith::RemUIOp>(loc, pid, perPart);
  Value row = mul(tile, p.tm), rows = t.stepped(row, p.tm);
  Value cols = t.lanes(p.tn), live;
  auto matrixMask = [&](int64_t rows) -> Value {
    if (!live)
      return {};
    return t.like(live, t.shaped({rows, p.tn}, b.getI1Type()), 1);
  };
  if (p.tn != p.columns)
    live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, cols,
                                  t.like(t.integer(p.columns), cols.getType()));
  Value zero = t.scalar(0);
  SmallVector<Value> seeds{t.like(zero, t.shaped({p.tm, p.tn}, b.getF32Type()))};
  Value empty = t.like(zero, t.shaped({p.tm}, b.getF32Type()));
  seeds.append(p.vectors.size(), empty);
  Value start = mul(part, p.span / p.tk);
  auto loop = b.create<scf::ForOp>(loc, tick(0), tick(p.span / p.tk), tick(1), seeds);
  loop->setAttr("block.runtime_range", b.getUnitAttr());
  b.setInsertionPointToStart(loop.getBody());
  Value off = b.create<arith::ExtUIOp>(loc, b.getI64Type(), loop.getInductionVar());
  Value group = b.create<arith::AddIOp>(loc, start, off);
  Value left, right;
  if (p.arrays) {
    left = readMatrixRectangle(t, p.left, {tile, group}, {p.tm, p.tk}, false);
    right = readMatrixRectangle(t, p.right, {group, t.integer(0)}, {p.tk, p.tn}, false);
  } else if (p.descriptors) {
    Value inner = mul(group, p.tk);
    auto &x = p.layouts[p.left], &w = p.layouts[p.right];
    left = readMatrixDescriptor(t, p.left, {row, inner}, x.shape, x.strides, {p.tm, p.tk});
    right = readMatrixDescriptor(t, p.right, {inner, t.integer(0)}, w.shape, w.strides, {p.tk, p.tn});
  } else {
    Value k = t.stepped(mul(group, p.tk), p.tk);
    left = t.read(p.left, t.address(p.left, {rows, k}, {0, 1}));
    right = t.read(p.right, t.address(p.right, {k, cols}, {0, 1}), matrixMask(p.tk));
  }
  t.sourceDot = p.dot;
  auto state = loop.getRegionIterArgs();
  SmallVector<Value> next{t.dot(left, right, false, state.front())};
  DenseMap<Value, Value> values;
  values[p.source] = left;
  for (auto *op : p.transforms) {
    SmallVector<Value> args;
    for (auto src : op->getOperands()) {
      if (values.count(src)) {
        args.push_back(values.lookup(src));
        continue;
      }
      auto scalar = src;
      if (auto *c = src.getDefiningOp())
        scalar = b.create<arith::ConstantOp>(loc, cast<TypedAttr>(c->getAttr("value")));
      args.push_back(t.like(scalar, t.shaped({p.tm, p.tk}, scalar.getType())));
    }
    values[op->getResult(0)] = applyPanelMap(t, op,
        op->getAttrOfType<StringAttr>("opcode").getValue(), args);
  }
  for (auto [image, acc] : llvm::zip_equal(p.images, state.drop_front()))
    next.push_back(b.create<arith::AddFOp>(loc, acc, t.reduce(values.lookup(image), "sum", 1)));
  b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(loop);
  t.write(p.output, t.address(p.output, {part, rows, cols}, {-1, 0, 1}),
          loop.getResult(0), matrixMask(p.tm));
  for (auto [dst, result] : llvm::zip_equal(p.vectors, loop.getResults().drop_front()))
    t.write(dst, t.address(dst, {part, rows}, {-1, 0}), result);
  t.op("end");
  auto &body = fn.front();
  while (body.back().getPrevNode() != &body.front())
    body.back().getPrevNode()->erase();
  fn->removeAttr("kir.structured");
}

struct FormPartitionProducts : PassWrapper<FormPartitionProducts, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormPartitionProducts)
  const TargetProfile *target;
  explicit FormPartitionProducts(const TargetProfile &p) : target(&p) {}
  void runOnOperation() override {
    if (auto *facts = target->services.get<CallFacts>()) {
      Partition p{getOperation(), *facts};
      if (p.match(*target))
        materialize(p);
    }
  }
};
} // namespace

void registerPartitionProducts(compiler::Pipeline &unit) {
  unit.contributions.push_back({
      "partition-products", "block@segments",
      [](mlir::OpPassManager &pm, const compiler::TargetProfile &target) {
        pm.addNestedPass<mlir::func::FuncOp>(std::make_unique<FormPartitionProducts>(target));
        return llvm::Error::success();
      }});
}
} // namespace intentdsl::block
