#pragma once
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "intentdsl/levels/structured/shared/ir/PanelCarry.h"
namespace intentdsl::block {
// Array targets use rectangular transfers with zero padding and clipped
// writes. Pointer targets carry the same bounds in their lane mask.
inline Value windowTransfer(Tiles &t, bool array, Value base,
                            const shared::PanelWindow &window,
                            ValueRange owners, Value step, Value column,
                            int64_t width, Value stored = {}) {
  auto &b = t.b;
  auto loc = t.loc;
  SmallVector<Value> ix(owners);
  int64_t rows = window.rows, axis = window.axis;
  if (array) {
    ix.insert(ix.begin() + axis, step);
    SmallVector<int64_t> dims(ix.size(), 1), flat{rows};
    dims[axis] = rows;
    if (width) {
      dims.push_back(width);
      flat.push_back(width);
      ix.push_back(column);
    }
    SmallVector<Value> args{base};
    if (stored)
      args.push_back(t.reshapeTile(stored, dims));
    llvm::append_range(args, ix);
    if (stored) {
      t.op("rect_write", args);
      return {};
    }
    auto ty = t.shaped(dims, getElementTypeOrSelf(base));
    auto *read = t.op("rect_read", args, ty,
                      {b.getNamedAttr("allow_tma", b.getBoolAttr(false))});
    return t.reshapeTile(read->getResult(0), flat);
  }
  Value pos =
      t.stepped(b.create<arith::MulIOp>(loc, step, t.integer(rows)), rows);
  ix.insert(ix.begin() + axis, pos);
  SmallVector<int64_t> projection(ix.size(), -1);
  projection[axis] = 0;
  if (width) {
    ix.push_back(t.stepped(
        b.create<arith::MulIOp>(loc, column, t.integer(width)), width));
    projection.push_back(1);
  }
  Value addr = t.address(base, ix, projection), mask;
  if (window.length % rows) {
    mask = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::slt, pos,
        t.like(t.integer(window.length), pos.getType()));
    if (width)
      mask = t.like(mask, t.shaped({rows, width}, b.getI1Type()), 0);
  }
  if (!stored)
    return t.read(base, addr, mask);
  t.write(base, addr, stored, mask);
  return {};
}
} // namespace intentdsl::block
