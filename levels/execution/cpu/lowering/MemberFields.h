// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace intentdsl::cpu {
// The packet starts at an absolute member coordinate, even on a partial
// diagonal. The weight and centered coordinate are already causally masked.
inline llvm::SmallVector<mlir::Value>
memberFields(shared::FieldMaps &maps, mlir::func::FuncOp fn, mlir::Value first,
             mlir::Value weight, mlir::Value centered) {
  using namespace mlir;
  auto &b = maps.b;
  auto loc = maps.loc;
  return maps.apply(0, weight, centered, {}, [&](Value term, ArrayAttr bounds) {
    auto type = term.getType();
    Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(type));
    for (auto attr : bounds) {
      auto edge = cast<ArrayAttr>(attr);
      bool lower = cast<StringAttr>(edge[0]) == "ge";
      Value limit = fn.getArgument(cast<IntegerAttr>(edge[1]).getInt());
      limit = b.create<arith::IndexCastOp>(loc, b.getIndexType(), limit);
      Value before;
      if (auto packet = dyn_cast<VectorType>(type)) {
        // Clamp before subtracting. INT64_MIN is a valid signed bound.
        Value end = b.create<arith::MaxSIOp>(loc, limit, first);
        Value live = b.create<arith::SubIOp>(loc, end, first);
        auto width = b.create<arith::ConstantIndexOp>(loc, packet.getNumElements());
        live = b.create<arith::MinSIOp>(loc, live, width);
        before = b.create<vector::CreateMaskOp>(
            loc, VectorType::get(packet.getShape(), b.getI1Type()), ValueRange{live});
      } else {
        before = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, first, limit);
      }
      term = b.create<arith::SelectOp>(loc, before, lower ? zero : term, lower ? term : zero);
    }
    return term;
  });
}
} // namespace intentdsl::cpu
