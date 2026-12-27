#include "PanelTiling.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::dsa {
using namespace mlir;
using namespace intentdsl::dsa::panel;
namespace {
// A column owner reads only earlier rows of the same column.
// The other operand is constant across the entire output row. Interchange
// the disjoint column and row axes, preserving both ordered loop bounds,
// the seed, the reduction order, and the final update operation.
struct PrefixRows {
  BlockArgument coefficients, panel;
  int64_t rows, columns;
  arith::MulFOp product;
  arith::AddFOp sum;
  Operation *update;
};
std::optional<PrefixRows> analyze(func::FuncOp fn, Block &body,
                                  ArrayRef<int64_t> axes,
                                  ArrayRef<int64_t> extents,
                                  const LocalSupply &caps) {
  if (axes.empty() || axes.back() != int64_t(axes.size()) ||
      caps.alignment <= 0)
    return {};
  for (auto [i, a] : llvm::enumerate(axes.drop_back()))
    if (a != int64_t(i))
      return {};
  auto loops = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return {};
  auto outer = *loops.begin();
  for (auto &op : body.without_terminator())
    if (&op != outer && !isa<arith::ConstantOp>(op))
      return {};
  if (outer.getNumResults() || !matchPattern(outer.getLowerBound(), m_Zero()) ||
      !matchPattern(outer.getStep(), m_One()) ||
      outer.getBody()->getOperations().size() != 5)
    return {};
  auto n = getConstantIntValue(outer.getUpperBound());
  int64_t width = extents.back();
  if (!n || *n <= 1 || *n > INT32_MAX || width < 1 || width > INT32_MAX ||
      (4 * width) % caps.alignment)
    return {};
  auto limit = std::min(caps.budget, caps.capacity);
  if (*n > limit / 4 / *n || *n > limit / 4 / width ||
      llvm::alignTo(4 * *n * *n, caps.alignment) + 4 * (*n + 2) * width > limit)
    return {};
  auto inner = dyn_cast<scf::ForOp>(outer.getBody()->front());
  if (!inner || !matchPattern(inner.getLowerBound(), m_Zero()) ||
      !matchPattern(inner.getStep(), m_One()) ||
      inner.getUpperBound() != outer.getInductionVar() ||
      inner.getNumResults() != 1 || !inner.getResult(0).getType().isF32() ||
      !matchPattern(inner.getInitArgs()[0], m_PosZeroFloat()) ||
      inner.getBody()->getOperations().size() != 5)
    return {};
  auto sum = inner.getYieldedValues()[0].getDefiningOp<arith::AddFOp>();
  if (!sum || sum.getLhs() != inner.getRegionIterArgs()[0])
    return {};
  auto product = sum.getRhs().getDefiningOp<arith::MulFOp>();
  if (!product)
    return {};
  auto a = product.getLhs().getDefiningOp<memref::LoadOp>();
  auto prev = product.getRhs().getDefiningOp<memref::LoadOp>();
  auto store = dyn_cast<memref::StoreOp>(
      outer.getBody()->getTerminator()->getPrevNode());
  if (!a || !prev || !store || a->getBlock() != inner.getBody() ||
      prev->getBlock() != inner.getBody() ||
      store.getMemref() != prev.getMemref())
    return {};
  auto *update = store.getValue().getDefiningOp();
  if (!isa_and_nonnull<arith::AddFOp, arith::SubFOp>(update) ||
      update->getOperand(1) != inner.getResult(0))
    return {};
  auto current = update->getOperand(0).getDefiningOp<memref::LoadOp>();
  if (!current || current->getBlock() != outer.getBody() ||
      current.getMemref() != prev.getMemref() ||
      !llvm::equal(current.getIndices(), store.getIndices()))
    return {};
  auto first = dyn_cast<BlockArgument>(a.getMemref());
  auto second = dyn_cast<BlockArgument>(prev.getMemref());
  if (!first || !second || first.getOwner() != &fn.front() ||
      second.getOwner() != &fn.front())
    return {};
  auto group = [&](BlockArgument v) {
    return fn.getArgAttrOfType<IntegerAttr>(v.getArgNumber(),
                                            "block.alias_group");
  };
  if (!group(first) || !group(second) || group(first).getInt() < 0 ||
      group(second).getInt() < 0 || group(first) == group(second))
    return {};
  auto dense = [&](BlockArgument view, int64_t cols) {
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                        "block.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                          "block.strides");
    if (!shape || !strides || shape.size() != axes.size() + 1 ||
        shape.size() != strides.size() ||
        !llvm::equal(shape.asArrayRef().drop_back(2), extents.drop_back()) ||
        shape[axes.size() - 1] != *n || shape[axes.size()] != cols)
      return false;
    int64_t pitch = 1;
    for (size_t i = shape.size(); i-- > 0;)
      if (strides[i] != pitch ||
          __builtin_mul_overflow(pitch, shape[i], &pitch))
        return false;
    return true;
  };
  auto access = [&](memref::LoadOp read, Value row, Value column) {
    auto at = read.getIndices();
    return at.size() == axes.size() + 1 &&
           llvm::equal(at.drop_back(2), body.getArguments().drop_back()) &&
           at[axes.size() - 1] == row && at.back() == column;
  };
  Value row = outer.getInductionVar(), prior = inner.getInductionVar(),
        col = body.getArguments().back();
  if (!dense(first, *n) || !dense(second, width) || !access(a, row, prior) ||
      !access(prev, prior, col) || !access(current, row, col))
    return {};
  return PrefixRows{first, second, *n, width, product, sum, update};
}
} // namespace

FailureOr<bool> stagePrefixRows(func::FuncOp fn, const TargetProfile &profile,
                                ArrayRef<int64_t> axes,
                                ArrayRef<int64_t> extents, RewriterBase &b) {
  panel::PanelTiling t(fn, profile, b);
  auto caps = profile.services.get<LocalSupply>();
  auto plan = analyze(fn, t.space.getRegion(0).front(), axes, extents, *caps);
  if (!plan)
    return false;
  auto &p = *plan;
  auto loc = t.loc;
  auto total = t.space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[0];
  auto schedule =
      b.create<OwnerScheduleOp>(loc, total, p.columns, caps->consumers, 0, 0);
  b.createBlock(&schedule.getBody());
  auto i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  t.constantAnchor = range;
  LocalMemory layout(fn);
  auto local = [&](StringRef name, int64_t n) -> Value {
    layout.privateBuffer(name, b.getF32Type(), n);
    return b.create<LocalAllocOp>(
        loc, t.pointer(b.getF32Type(), b.getStringAttr("private")), n);
  };
  auto coeff = local("prefix_coefficients", p.rows * p.rows);
  auto panel = local("prefix_rows", p.rows * p.columns);
  auto term = local("prefix_term", p.columns);
  auto accum = local("prefix_accumulator", p.columns);
  Value width = t.cI64(p.columns), n = t.cI64(p.rows), zero = t.cI64(0),
        one = t.cI64(1);
  Value count = t.cI64(p.rows * p.columns), matrix = t.cI64(p.rows * p.rows);
  t.forLoop(range.getId(), range.getLimit(), range.getStride(), [&](Value job) {
    auto src = t.makeAddr(p.coefficients, {job}, {matrix});
    auto dst = t.makeAddr(p.panel, {job}, {count});
    t.transfer(coeff, src, matrix);
    t.transfer(panel, dst, count);
    t.fence(FenceScope::Transfer);
    t.forLoop(zero, n, one, [&](Value i) {
      t.fillVec(accum, width, t.cF32(0));
      t.forLoop(zero, i, one, [&](Value j) {
        auto scalar = t.loadAt(coeff, t.add(t.mul(i, n), j));
        auto row = t.offset(panel, t.mul(j, width));
        emitLocalMap(b, *p.product, term, width, true, {scalar, row});
        emitLocalMap(b, *p.sum, accum, width, true, {accum, term});
      });
      auto row = t.offset(panel, t.mul(i, width));
      emitLocalMap(b, *p.update, row, width, true, {row, accum});
    });
    t.fence(FenceScope::Compute);
    t.transfer(dst, panel, count);
    t.fence(FenceScope::All);
  });
  b.eraseOp(&t.space);
  if (failed(layout.bind(fn, true)))
    return failure();
  return true;
}
} // namespace intentdsl::dsa
