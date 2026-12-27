#include "PanelArithmetic.h"
#include "PanelProjection.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::block {
namespace {
using namespace mlir;
using namespace compiler;

using namespace projection;

// For each owner (i,j), a dot over d yields h values. Project independent
// j into a complete column tile before scalarization. The pointwise graph
// between the dot and the h reduction, and its scalar epilogue, stay on
// their original sides of the reduction, including any scale or predicate.
struct Product : Views {
  SmallVector<Operation *> order;
  DenseSet<Value> seen;
  Operation *dot = nullptr, *sum = nullptr, *store = nullptr;
  Value i, j, lhs, rhs, output;
  int64_t rows = 0, columns = 0, members = 0, depth = 0, width = 0;
  bool fp8 = false, arrays = false;

  using Views::Views;

  bool collect(Value v) {
    if (v == i || v == j || !seen.insert(v).second)
      return true;
    auto *op = v.getDefiningOp();
    if (!op)
      return isa<BlockArgument>(v) && cast<BlockArgument>(v).getOwner() == &fn.front() &&
             (v.getType().isF32() || v.getType().isInteger(32));
    if (op == dot) {
      if (!v.hasOneUse())
        return false;
    } else if (op == sum) {
      if (!collect(op->getOperand(0)))
        return false;
    } else if (named(op, "kir.view_load")) {
      auto it = layouts.find(op->getOperand(0));
      if (it == layouts.end() || op->getNumOperands() != 2)
        return false;
      auto shape = ArrayRef<int64_t>(it->second.shape);
      auto layout = op->getAttrOfType<StringAttr>("layout");
      auto index = op->getOperand(1);
      if (layout == "ia") {
        if (!coordinate(index, i) || shape != ArrayRef<int64_t>{rows, members} ||
            !getElementTypeOrSelf(v).isF32())
          return false;
      } else if (layout != "i" || (!v.getType().isF32() && !v.getType().isInteger(32)) ||
                 !((coordinate(index, i) && shape == ArrayRef<int64_t>{rows}) ||
                   (coordinate(index, j) && shape == ArrayRef<int64_t>{columns}))) {
        return false;
      }
    } else if (named(op, "kir.map")) {
      auto opcode = op->getAttrOfType<StringAttr>("opcode").getValue();
      auto type = getElementTypeOrSelf(v);
      if (!plain(op) || !(type.isF32() || type.isInteger(1) || type.isIndex()) ||
          !llvm::StringSwitch<bool>(opcode)
               .Cases("mul", "add", "sub", "maximum", "minimum", "negate", true)
               .Cases("lt", "le", "gt", "ge", "eq", "ne", "select", true)
               .Cases("logical_and", "logical_or", "bit_and", "bit_or", true)
               .Case("cast", type.isIndex() && op->getOperand(0).getType().isInteger(32))
               .Default(false) ||
          !llvm::all_of(op->getOperands(), [&](Value arg) { return collect(arg); }))
        return false;
    } else if (!named(op, "kir.constant") ||
               !(v.getType().isF32() || v.getType().isIndex() || v.getType().isInteger(1))) {
      return false;
    }
    if (auto type = dyn_cast<RankedTensorType>(v.getType()))
      if (type.getRank() != 1 || !v.hasOneUse())
        return false;
    order.push_back(op);
    return true;
  }

  bool analyze(const TargetProfile &profile) {
    auto *machine = profile.services.get<OwnerMachine>();
    auto *matrix = profile.services.get<MatrixTarget>();
    if (!matrix || !machine || !matrix->smMmaOpsPerNs ||
        !profile.features.count("register-segments") || !fn->hasAttr("kir.structured") ||
        fn->hasAttr("kir.strict_numerics") ||
        fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
        fn->getAttrOfType<StringAttr>("kir.fp_contract") != "on")
      return false;
    SmallVector<Operation *, 2> loops;
    auto single = [](Operation *&slot, Operation *op) {
      if (slot) return WalkResult::interrupt();
      slot = op;
      return WalkResult::advance();
    };
    if (fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
          auto name = op->getName().getStringRef();
          if (name == "kir.forall") loops.push_back(op);
          else if (name == "kir.tensor_contract") return single(dot, op);
          else if (name == "kir.reduce") return single(sum, op);
          else if (name == "kir.view_store") return single(store, op);
          else if (!llvm::StringSwitch<bool>(name)
                        .Cases("func.func", "func.return", "kir.constant", "kir.yield", true)
                        .Cases("kir.dim", "kir.domain", "kir.map", "kir.view_load", true)
                        .Default(false))
            return WalkResult::interrupt();
          return WalkResult::advance();
        }).wasInterrupted() || loops.size() != 2 || !dot || !sum || !store ||
        loops[0]->getParentOp() != fn || loops[1]->getParentOp() != loops[0] ||
        dot->getParentOp() != loops[1] || sum->getParentOp() != loops[1] ||
        store->getParentOp() != loops[1] || !readLayouts())
      return false;
    i = loops[0]->getRegion(0).front().getArgument(0);
    j = loops[1]->getRegion(0).front().getArgument(0);
    output = store->getOperand(0);
    if (!layouts.count(output) || store->getAttrOfType<StringAttr>("layout") != "ii" ||
        !coordinate(store->getOperand(2), i) || !coordinate(store->getOperand(3), j) ||
        !store->getOperand(1).getType().isF32())
      return false;
    auto &out = layouts[output];
    if (out.shape.size() != 2)
      return false;
    rows = out.shape[0];
    columns = out.shape[1];
    if (extent(loops[0]) != rows || extent(loops[1]) != columns ||
        out.strides[1] != 1 || out.strides[0] < columns)
      return false;
    for (auto &entry : layouts)
      if (entry.first != output && entry.second.alias == out.alias)
        return false;
    for (auto *use : output.getUsers())
      if (use != store && !named(use, "kir.dim"))
        return false;

    auto axes = [&](StringRef key, ArrayRef<int64_t> expected) {
      auto attr = dot->getAttrOfType<DenseI64ArrayAttr>(key);
      return attr && attr.asArrayRef() == expected;
    };
    if (dot->getNumOperands() != 2 || !axes("axes_lhs", {1}) ||
        !axes("axes_rhs", {0}) || !axes("batch_lhs", {}) || !axes("batch_rhs", {}) ||
        !getElementTypeOrSelf(dot->getResult(0)).isF32())
      return false;
    auto left = dot->getOperand(0), right = dot->getOperand(1);
    auto load = [&](Value panel, StringRef layout, Value iv) -> Value {
      auto *read = panel.getDefiningOp();
      if (!named(read, "kir.view_load") || read->getAttrOfType<StringAttr>("layout") != layout ||
          !coordinate(read->getOperand(1), iv) || !layouts.count(read->getOperand(0)))
        return {};
      return read->getOperand(0);
    };
    lhs = load(left, "iaa", i);
    rhs = load(right, "ia", j);
    auto type = getElementTypeOrSelf(left);
    fp8 = isa<Float8E4M3FNType>(type);
    if (!lhs || !rhs || getElementTypeOrSelf(right) != type ||
        !nativeProduct(fn, dot, type, profile))
      return false;
    auto &a = layouts[lhs], &b = layouts[rhs];
    if (a.shape.size() != 3 || b.shape.size() != 2)
      return false;
    members = a.shape[1];
    depth = a.shape[2];
    if (a.shape[0] != rows || b.shape[0] != columns || b.shape[1] != depth ||
        a.strides.back() != 1 || b.strides.back() != 1 ||
        !llvm::isPowerOf2_64(members) || !llvm::isPowerOf2_64(depth) ||
        members < 16 || members > 128 || depth < (fp8 ? 32 : 16) || depth > 256)
      return false;
    arrays = matrix->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular &&
             llvm::all_of(a.strides, [](auto step) { return step > 0; }) &&
             llvm::all_of(b.strides, [](auto step) { return step > 0; });

    // A scalar reduction permits regrouping. Never infer this from the
    // shape of an ordered recurrence or overwrite an explicit restriction.
    auto &combine = sum->getRegion(0).front();
    auto *add = combine.back().getOperand(0).getDefiningOp();
    auto *init = sum->getOperand(1).getDefiningOp();
    auto seed = named(init, "kir.constant") ? init->getAttrOfType<FloatAttr>("value") : FloatAttr{};
    if (!plain(sum) || !sum->getResult(0).getType().isF32() ||
        sum->getAttrOfType<IntegerAttr>("axis").getInt() != 0 ||
        !code(add, "add") || !plain(add) || !llvm::equal(add->getOperands(), combine.getArguments()) ||
        !seed || !seed.getValue().isZero() || seed.getValue().isNegative() ||
        !collect(store->getOperand(1)) || !seen.count(dot->getResult(0)) ||
        !seen.count(sum->getResult(0)))
      return false;

    // Both complete depth panels, a live pair of mapped score fragments,
    // a third result tile, and the column predicates must fit together.
    for (int64_t n : {128, 64, 32, 16}) {
      int64_t panelBytes = (n + members) * depth * (fp8 ? 1 : 2);
      int64_t words = panelBytes / 4 + 3 * n * members + 4 * n;
      if (panelBytes <= machine->panelBytes && words <= machine->residentRegisters &&
          n * members <= machine->contributionLimit &&
          rows * llvm::divideCeil(columns, n) <= INT32_MAX &&
          n <= std::max<uint64_t>(16, llvm::PowerOf2Ceil(columns))) {
        width = n;
        return true;
      }
    }
    return false;
  }
};

void materialize(Product &p) {
  auto fn = p.fn;
  SmallVector<Value, 2> axes(2, p.output);
  Tiles t(fn, "owners", "", "block", axes);
  t.blockFragments = true;
  auto &b = t.b;
  auto loc = t.loc;
  publish(p, p.output, b);
  t.program->setAttr("axes", b.getDenseI64ArrayAttr({0, 1}));
  t.program->setAttr("block.owners", b.getI64IntegerAttr(p.rows * p.columns));
  t.program->setAttr("block.owner_tile", b.getI64IntegerAttr(p.width));
  t.program->setAttr("block.pair_axis", b.getI64IntegerAttr(1));
  t.program->setAttr("block.reduced_product", b.getDenseI64ArrayAttr({p.members, p.depth}));
  if (p.arrays)
    t.program->setAttr("block.token_span", b.getI64IntegerAttr(p.depth));
  Value blocks = t.integer(llvm::divideCeil(p.columns, p.width)), pid = t.pid(0);
  Value owner = b.create<arith::DivUIOp>(loc, pid, blocks);
  Value block = b.create<arith::RemUIOp>(loc, pid, blocks);
  Value columns = t.stepped(b.create<arith::MulIOp>(loc, block, t.integer(p.width)), p.width);
  Value active;
  if (p.columns % p.width)
    active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, columns,
                                     t.like(t.integer(p.columns), columns.getType()));

  DenseMap<Value, Value> values;
  values[p.i] = owner;
  values[p.j] = columns;
  auto get = [&](Value v) { return values.count(v) ? values.lookup(v) : v; };
  auto emit = [&](Operation *op) -> Value {
    if (op == p.dot) {
      Value a, r;
      if (p.arrays) {
        // The full contracted dimension is present in both arrays. The
        // only possible padding is along unpublished output columns.
        auto panel = [&](Value base, ValueRange at, ArrayRef<int64_t> dims) {
          SmallVector<Value> args{base};
          llvm::append_range(args, at);
          auto type = t.shaped(dims, getElementTypeOrSelf(base));
          return t.op("rect_read", args, type,
                      {b.getNamedAttr("allow_tma", b.getBoolAttr(false))})->getResult(0);
        };
        auto zero = t.integer(0);
        a = t.reshapeTile(panel(p.lhs, {owner, zero, zero}, {1, p.members, p.depth}),
                          {p.members, p.depth});
        r = panel(p.rhs, {block, zero}, {p.width, p.depth});
      } else {
        Value depth = t.lanes(p.depth), heads = t.lanes(p.members);
        a = t.read(p.lhs, t.address(p.lhs, {owner, heads, depth}, {-1, 0, 1}));
        Value mask = active ? t.like(active, t.shaped({p.width, p.depth}, b.getI1Type()), 0) : Value{};
        r = t.read(p.rhs, t.address(p.rhs, {columns, depth}, {0, 1}), mask);
      }
      // Store the transposed result so that the next reduction is local
      // to one column. The original depth axis stays complete and ordered.
      t.sourceDot = op;
      Value result = t.dot(r, a, true);
      if (p.fp8)
        result.getDefiningOp()->setAttr("block.exact_acc", b.getUnitAttr());
      t.sourceDot = nullptr;
      return result;
    }
    if (op == p.sum)
      return t.reduce(get(op->getOperand(0)), "sum", 1);
    if (named(op, "kir.view_load")) {
      auto base = op->getOperand(0);
      if (op->getAttrOfType<StringAttr>("layout") == "ia")
        return t.read(base, t.address(base, {owner, t.lanes(p.members)}, {-1, 0}));
      if (coordinate(op->getOperand(1), p.i))
        return t.read(base, t.address(base, owner, {-1}));
      return t.read(base, t.address(base, columns, {0}), active);
    }
    if (named(op, "kir.constant")) {
      if (op->getResult(0).getType().isIndex())
        return t.integer(*constant(op->getResult(0)));
      return b.create<arith::ConstantOp>(loc, cast<TypedAttr>(op->getAttr("value")));
    }
    bool matrix = isa<RankedTensorType>(op->getResult(0).getType());
    SmallVector<int64_t, 2> shape{p.width};
    if (matrix)
      shape.push_back(p.members);
    SmallVector<Value, 3> args;
    for (auto src : op->getOperands()) {
      auto x = get(src);
      int axis = !matrix || !isa<RankedTensorType>(x.getType()) ? -1 :
                 isa<RankedTensorType>(src.getType()) ? 1 : 0;
      args.push_back(t.like(x, t.shaped(shape, getElementTypeOrSelf(x)), axis));
    }
    return applyPanelMap(t, op, op->getAttrOfType<StringAttr>("opcode").getValue(), args);
  };
  for (auto *op : p.order)
    values[op->getResult(0)] = emit(op);
  t.write(p.output, t.address(p.output, {owner, columns}, {-1, 0}),
          get(p.store->getOperand(1)), active);
  t.op("end");
  auto &body = fn.front();
  while (body.back().getPrevNode() != &body.front())
    body.back().getPrevNode()->erase();
  fn->removeAttr("kir.structured");
}

struct FormReducedProducts : PassWrapper<FormReducedProducts, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormReducedProducts)
  const TargetProfile *target;
  explicit FormReducedProducts(const TargetProfile &p) : target(&p) {}
  void runOnOperation() override {
    if (auto *facts = target->services.get<CallFacts>()) {
      Product p{getOperation(), *facts};
      if (p.analyze(*target))
        materialize(p);
    }
  }
};
} // namespace
void registerReducedProducts(compiler::Pipeline &unit) {
  unit.contributions.push_back({
      "reduced-products", "block@segments",
      [](mlir::OpPassManager &pm, const compiler::TargetProfile &target) {
        pm.addNestedPass<mlir::func::FuncOp>(std::make_unique<FormReducedProducts>(target));
        return llvm::Error::success();
      }});
}
} // namespace intentdsl::block
