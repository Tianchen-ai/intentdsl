#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
StringRef kind(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef{};
}
bool map(Operation *op, StringRef code) {
  return kind(op) == "kir.map" &&
         op->getAttrOfType<StringAttr>("opcode") == code;
}
struct MaskedProduct {
  func::FuncOp fn;
  const CallFacts &facts;
  Value a, c, mask, dst;
  int64_t m, n, k;
  bool accumulate;
  std::optional<int64_t> number(Value v) {
    return shared::panel::integer(v, facts);
  }
  bool tile(Value v, Value owner, int64_t size, int64_t total) {
    auto *dom = v.getDefiningOp();
    if (kind(dom) != "kir.slice_domain" || dom->getNumOperands() != 3 ||
        dom->getAttrOfType<StringAttr>("bounds") != "lu" ||
        number(dom->getOperand(0)) != total)
      return false;
    auto *first = dom->getOperand(1).getDefiningOp(),
         *last = dom->getOperand(2).getDefiningOp();
    if (!map(first, "mul") || !map(last, "mul") ||
        first->getOperand(0) != owner || number(first->getOperand(1)) != size ||
        number(last->getOperand(1)) != size)
      return false;
    auto *next = last->getOperand(0).getDefiningOp();
    return map(next, "add") && next->getOperand(0) == owner &&
           number(next->getOperand(1)) == 1;
  }
  bool zeros(Value v) {
    auto *full = v.getDefiningOp();
    if (kind(full) != "kir.full" || full->getNumOperands() != 3 ||
        number(full->getOperand(1)) != m || number(full->getOperand(2)) != n)
      return false;
    auto *zero = full->getOperand(0).getDefiningOp();
    auto attr = zero ? zero->getAttrOfType<FloatAttr>("value") : FloatAttr();
    return kind(zero) == "kir.constant" && attr && attr.getType().isF32() &&
           attr.getValue().isPosZero();
  }
  bool match(const RowMachine &machine) {
    if (!fn->hasAttr("kir.structured") || fn->hasAttr("kir.strict_numerics") ||
        !intentdsl::kir::permitsContraction(fn) ||
        fn.getNumArguments() != 4 ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    SmallVector<Value> owners;
    int64_t extents[3];
    Block *scope = &fn.front();
    for (int axis = 0; axis < 2; ++axis) {
      Operation *loop = nullptr;
      for (auto &op : scope->without_terminator()) {
        if (kind(&op) == "kir.forall" && !loop)
          loop = &op;
        else if (!isMemoryEffectFree(&op) || op.getNumRegions())
          return false;
      }
      if (!loop)
        return false;
      auto *dom = loop->getOperand(0).getDefiningOp();
      if (kind(dom) != "kir.domain" || number(dom->getOperand(0)) != 0 ||
          number(dom->getOperand(2)) != 1)
        return false;
      extents[axis] = number(dom->getOperand(1)).value_or(0);
      scope = &loop->getRegion(0).front();
      owners.push_back(scope->getArgument(0));
    }
    auto loops = scope->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(loops))
      return false;
    auto l = *loops.begin();
    if (l.getNumResults() != 1 || number(l.getLowerBound()) != 0 ||
        number(l.getStep()) != 1 || !l.getResult(0).hasOneUse())
      return false;
    extents[2] = number(l.getUpperBound()).value_or(0);
    owners.push_back(l.getInductionVar());
    for (auto n : extents)
      if (n <= 0 || n > INT32_MAX)
        return false;
    auto *sum = l.getYieldedValues()[0].getDefiningOp();
    if (!map(sum, "add") || sum->getOperand(0) != l.getRegionIterArgs()[0])
      return false;
    accumulate = kir::hasFastMath(sum, arith::FastMathFlags::reassoc);
    auto condition = sum->getOperand(1).getDefiningOp<scf::IfOp>();
    if (!condition || condition.getNumResults() != 1 ||
        condition.getElseRegion().empty() || !isMemoryEffectFree(condition))
      return false;
    auto *pred = condition.getCondition().getDefiningOp();
    if (!map(pred, "ne"))
      return false;
    auto *entry = pred->getOperand(0).getDefiningOp();
    if (kind(entry) != "kir.view_load" ||
        entry->getAttrOfType<StringAttr>("layout") != "iii" ||
        number(pred->getOperand(1)) != 0)
      return false;
    mask = entry->getOperand(0);
    if (!getElementTypeOrSelf(mask).isUnsignedInteger(8))
      return false;
    for (auto [i, iv] : llvm::enumerate(owners))
      if (!shared::panel::coord(entry->getOperand(i + 1), iv, facts))
        return false;
    auto *product = condition.thenYield()->getOperand(0).getDefiningOp();
    if (kind(product) != "kir.tensor_contract" ||
        product->getNumOperands() != 2 ||
        product->getAttrOfType<DenseI64ArrayAttr>("axes_lhs").asArrayRef() !=
            ArrayRef<int64_t>{1} ||
        product->getAttrOfType<DenseI64ArrayAttr>("axes_rhs").asArrayRef() !=
            ArrayRef<int64_t>{0} ||
        !getElementTypeOrSelf(product->getResult(0)).isF32())
      return false;
    auto *left = product->getOperand(0).getDefiningOp();
    auto *right = product->getOperand(1).getDefiningOp();
    if (kind(left) != "kir.view_load" || kind(right) != "kir.view_load" ||
        left->getAttrOfType<StringAttr>("layout") != "dd" ||
        right->getAttrOfType<StringAttr>("layout") != "dd")
      return false;
    a = left->getOperand(0);
    c = right->getOperand(0);
    auto *castOut = *l.getResult(0).getUsers().begin();
    if (!map(castOut, "cast") || !castOut->hasOneUse())
      return false;
    auto *store = *castOut->getUsers().begin();
    if (kind(store) != "kir.view_store" ||
        store->getAttrOfType<StringAttr>("layout") != "dd" ||
        store->getOperand(1) != castOut->getResult(0))
      return false;
    dst = store->getOperand(0);
    DenseSet<int64_t> aliases;
    for (auto x : {a, c, mask, dst}) {
      auto arg = dyn_cast<BlockArgument>(x);
      if (!arg || arg.getOwner() != &fn.front())
        return false;
      auto *info = facts.arguments[arg.getArgNumber()].getAsObject();
      if (!info)
        return false;
      auto id = info->getInteger("alias_group");
      if (!id || *id < 0 || !aliases.insert(*id).second)
        return false;
      auto t = cast<MemRefType>(x.getType());
      if (!t.hasStaticShape() || (x != mask && !t.getElementType().isF16()))
        return false;
      auto *strides = info->getArray("strides"),
           *sizes = info->getArray("shape");
      if (!strides || !sizes || strides->size() != t.getRank() ||
          sizes->size() != t.getRank())
        return false;
      int64_t pitch = 1;
      for (int64_t i = t.getRank(); i-- > 0;) {
        if (t.getDimSize(i) < 1 ||
            (*sizes)[i].getAsInteger() != t.getDimSize(i) ||
            (*strides)[i].getAsInteger() != pitch ||
            __builtin_mul_overflow(pitch, t.getDimSize(i), &pitch))
          return false;
      }
    }
    if (cast<MemRefType>(mask.getType()).getShape() !=
        ArrayRef<int64_t>(extents))
      return false;
    auto dims = [](Value x, int64_t i) {
      return cast<MemRefType>(x.getType()).getDimSize(i);
    };
    int64_t rows = dims(a, 0), cols = dims(c, 1), depth = dims(a, 1);
    if (dims(c, 0) != depth || dims(dst, 0) != rows || dims(dst, 1) != cols ||
        rows % extents[0] || cols % extents[1] || depth % extents[2])
      return false;
    m = rows / extents[0];
    n = cols / extents[1];
    k = depth / extents[2];
    int64_t limit =
        machine.ownerStackBytes ? machine.ownerStackBytes : (1 << 20);
    if (m > 1024 || n > 1024 || k > 1024 ||
        4 * (m * k + k * n + 2 * m * n) > limit)
      return false;
    if (!zeros(l.getInitArgs()[0]) ||
        !zeros(condition.elseYield()->getOperand(0)))
      return false;
    for (auto &op : scope->without_terminator())
      if (&op != l && &op != store && !isMemoryEffectFree(&op))
        return false;
    for (auto &op : l.getBody()->without_terminator())
      if (&op != entry && &op != left && &op != right &&
          !isMemoryEffectFree(&op))
        return false;
    return tile(left->getOperand(1), owners[0], m, rows) &&
           tile(left->getOperand(2), owners[2], k, depth) &&
           tile(right->getOperand(1), owners[2], k, depth) &&
           tile(right->getOperand(2), owners[1], n, cols) &&
           tile(store->getOperand(2), owners[0], m, rows) &&
           tile(store->getOperand(3), owners[1], n, cols);
  }
  void emit() {
    OpBuilder b(&fn.front().front());
    auto loc = fn.getLoc();
    auto mt = cast<MemRefType>(mask.getType());
    mask.setType(mt.clone(mt.getShape(), b.getI8Type()));
    fn.setType(b.getFunctionType(fn.front().getArgumentTypes(), {}));
    fn->setAttr("kir.domain_arg",
                b.getI64IntegerAttr(cast<BlockArgument>(mask).getArgNumber()));
    auto space = b.create<OrderedOwnerSpace>(loc, ValueRange{mask, mask},
                                             ArrayRef<int64_t>{0, 1});
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(n));
    auto &body = space.getBody().emplaceBlock();
    auto i = body.addArgument(b.getIndexType(), loc),
         j = body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    auto alloc = [&](int64_t size) -> Value {
      return b.create<memref::AllocaOp>(
          loc, MemRefType::get({size}, b.getF32Type()));
    };
    auto x = alloc(m * k), y = alloc(k * n), acc = alloc(m * n),
         tmp = accumulate ? acc : alloc(m * n);
    auto idx = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIndexOp>(loc, n);
    };
    auto add = [&](Value a, Value c) -> Value {
      return b.create<arith::AddIOp>(loc, a, c);
    };
    auto start = [&](Value i, int64_t n) -> Value {
      return b.create<arith::MulIOp>(loc, i, idx(n));
    };
    auto load = [&](Value data, Value at) -> Value {
      return b.create<memref::LoadOp>(loc, data, ValueRange{at});
    };
    auto put = [&](Value data, Value at, Value x) {
      b.create<memref::StoreOp>(loc, x, data, ValueRange{at});
    };
    auto zero = idx(0), one = idx(1), row = start(i, m), col = start(j, n);
    Value z = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    auto loop = [&](int64_t count, auto emit, bool vector = false) {
      auto l = b.create<scf::ForOp>(loc, zero, idx(count), one);
      if (vector)
        l->setAttr("cpu.carry_columns", b.getUnitAttr());
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(l.getBody());
      emit(l.getInductionVar());
    };
    loop(m * n, [&](Value p) { put(acc, p, z); }, true);
    loop(mt.getDimSize(2), [&](Value t) {
      Value flag = b.create<memref::LoadOp>(loc, mask, ValueRange{i, j, t});
      Value enabled =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, flag,
                                  b.create<arith::ConstantIntOp>(loc, 0, 8));
      auto branch = b.create<scf::IfOp>(loc, enabled, !accumulate);
      b.setInsertionPointToStart(branch.thenBlock());
      auto copy = [&](Value input, Value output, Value r, Value c, int64_t rows,
                      int64_t cols) {
        loop(rows, [&](Value a) {
          auto ii = add(r, a), offset = start(a, cols);
          loop(
              cols,
              [&](Value f) {
                Value v = b.create<memref::LoadOp>(loc, input,
                                                  ValueRange{ii, add(c, f)});
                put(output, add(offset, f),
                    b.create<arith::ExtFOp>(loc, b.getF32Type(), v));
              },
              true);
        });
      };
      auto first = start(t, k);
      copy(a, x, row, first, m, k);
      copy(c, y, first, col, k, n);
      auto mm = b.create<PanelMatmul>(loc, x, y, tmp, m, n, k, false, false, accumulate);
      if (accumulate)
        mm->setAttr("cpu.reassoc_dot", b.getUnitAttr());
      if (!accumulate) {
        b.setInsertionPointToStart(branch.elseBlock());
        loop(m * n, [&](Value p) { put(tmp, p, z); }, true);
        b.setInsertionPointAfter(branch);
        loop(
            m * n,
            [&](Value p) {
              put(acc, p,
                  b.create<arith::AddFOp>(loc, load(acc, p), load(tmp, p)));
            },
            true);
      }
    });
    loop(m, [&](Value r) {
      auto rr = add(row, r), offset = start(r, n);
      loop(
          n,
          [&](Value s) {
            Value narrowed = b.create<arith::TruncFOp>(
                loc, b.getF16Type(), load(acc, add(offset, s)));
            b.create<memref::StoreOp>(loc, narrowed, dst,
                                      ValueRange{rr, add(col, s)});
          },
          true);
    });
    b.create<end>(loc);
    auto &entry = fn.front();
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    fn->removeAttr("kir.structured");
  }
};
} // namespace
bool formMaskedProduct(func::FuncOp fn, const CallFacts &facts,
                       const RowMachine &machine) {
  MaskedProduct p{fn, facts};
  if (!p.match(machine))
    return false;
  p.emit();
  return true;
}
} // namespace intentdsl::cpu
