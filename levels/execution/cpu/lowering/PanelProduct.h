#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::cpu {
using namespace mlir;

template <typename Left, typename Right, typename Store>
bool panelProduct(OpBuilder &b, Location loc, int64_t lanes, int64_t regs,
                  int64_t rows, int64_t width, int64_t depth, Left left,
                  Right rightValue, Store store) {
  auto idx = [&](int64_t i) {
    return b.create<arith::ConstantIndexOp>(loc, i);
  };
  auto add = [&](Value x, Value y) {
    return b.create<arith::AddIOp>(loc, x, y);
  };
  Value zero = idx(0), one = idx(1);
  if (lanes < 2 || width % lanes || regs < 8)
    return false;
  int64_t nr = std::min<int64_t>(4, width / lanes);
  while (width % (nr * lanes))
    --nr;
  int64_t mr = 4;
  while (mr > 1 && (rows % mr || nr * mr + nr + 2 > regs))
    mr /= 2;
  if (nr * mr + nr + 2 > regs)
    return false;
  Value blank = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  auto block = b.create<scf::ForOp>(loc, zero, idx(rows), idx(mr));
  {
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPointToStart(block.getBody());
    Value row = block.getInductionVar();
    SmallVector<Value> rr;
    for (int64_t i = 0; i < mr; ++i)
      rr.push_back(add(row, idx(i)));
    // Every residue owns disjoint output columns. Retain executable
    // scalar semantics at owner formation, before CPU vectorization.
    auto stripes = width / nr;
    auto residue = b.create<scf::ForOp>(loc, zero, idx(stripes), one);
    residue->setAttr("cpu.product_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(residue.getBody());
    SmallVector<Value> cc;
    for (int64_t j = 0; j < nr; ++j)
      cc.push_back(add(residue.getInductionVar(), idx(j * stripes)));
    SmallVector<Value> seeds(mr * nr, blank);
    auto dot = b.create<scf::ForOp>(
        loc, zero, idx(depth), one, seeds,
        [&](OpBuilder &at, Location, Value r, ValueRange acc) {
          OpBuilder::InsertionGuard guard(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          SmallVector<Value> right, sums;
          for (Value j : cc)
            right.push_back(rightValue(r, j));
          auto flags = arith::FastMathFlags::contract;
          for (Value i : rr) {
            auto x = left(i, r);
            for (Value y : right) {
              auto term = b.create<arith::MulFOp>(loc, x, y, flags);
              sums.push_back(
                  b.create<arith::AddFOp>(loc, acc[sums.size()], term, flags));
            }
          }
          b.create<scf::YieldOp>(loc, sums);
        });
    int k = 0;
    for (Value i : rr)
      for (Value j : cc)
        store(i, j, dot.getResult(k++));
  }
  return true;
}
} // namespace intentdsl::cpu
