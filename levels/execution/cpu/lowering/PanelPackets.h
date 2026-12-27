// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace intentdsl::cpu {
// Exchange one bit of the row index and the lane index per stage. The
// caller proves a complete power-of-two square and supplies compact loads.
template <class Load, class Store>
void transposePackets(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes,
                      Load load, Store store) {
  assert(llvm::isPowerOf2_64(lanes));
  mlir::SmallVector<mlir::Value> tile;
  for (int64_t r = 0; r < lanes; ++r)
    tile.push_back(load(r));
  for (int64_t bit = 1; bit < lanes; bit *= 2) {
    mlir::SmallVector<mlir::Value> next;
    for (int64_t r = 0; r < lanes; ++r) {
      mlir::SmallVector<int64_t> mask;
      for (int64_t c = 0; c < lanes; ++c)
        mask.push_back((c & ~bit) + (r & bit) + ((c & bit) ? lanes : 0));
      next.push_back(b.create<mlir::vector::ShuffleOp>(loc, tile[r & ~bit], tile[r | bit], mask));
    }
    tile.swap(next);
  }
  for (int64_t r = 0; r < lanes; ++r)
    store(r, tile[r]);
}
} // namespace intentdsl::cpu
