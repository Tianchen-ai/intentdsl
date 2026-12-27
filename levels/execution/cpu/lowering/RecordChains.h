// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"

namespace intentdsl::cpu {
// The caller proves that regrouping and permuting members are both legal.
// Keep two independent states live between updates. Budget space for two
// states, a new record, one merged record, and the merge temporaries.
inline bool pairRecordPackets(int64_t records, int64_t width, int64_t fields,
                              int64_t registers) {
  return width > 0 && records / width >= 16 && (records / width) % 2 == 0 &&
         registers >= 4 * fields + 8;
}

// Clone a vector fold into two independent chains. The second seed is
// either another identity or the second complete packet. The caller
// supplies the first unconsumed packet, and merges both results with
// the original combiner before performing the horizontal reduction.
inline mlir::scf::ForOp pairRecordChains(mlir::OpBuilder &b, mlir::scf::ForOp fold,
                                         mlir::Value begin, mlir::ValueRange second) {
  using namespace mlir;
  Location loc = fold.getLoc();
  Value step = fold.getStep();
  Value pair = b.create<arith::AddIOp>(loc, step, step);
  SmallVector<Value> seeds(fold.getInitArgs());
  llvm::append_range(seeds, second);
  auto both = b.create<scf::ForOp>(loc, begin, fold.getUpperBound(), pair, seeds);
  both->setAttrs(fold->getAttrs());
  both->setAttr("cpu.record_chains", b.getI64IntegerAttr(2));
  b.setInsertionPointToStart(both.getBody());
  SmallVector<Value> results;
  for (unsigned i = 0; i < 2; ++i) {
    IRMapping map;
    Value pos = both.getInductionVar();
    if (i)
      pos = b.create<arith::AddIOp>(loc, pos, step);
    map.map(fold.getInductionVar(), pos);
    map.map(fold.getRegionIterArgs(),
            both.getRegionIterArgs().slice(i * second.size(), second.size()));
    for (auto &op : fold.getBody()->without_terminator())
      b.clone(op, map);
    for (auto value : fold.getBody()->getTerminator()->getOperands())
      results.push_back(map.lookupOrDefault(value));
  }
  b.create<scf::YieldOp>(loc, results);
  b.setInsertionPointAfter(both);
  return both;
}
} // namespace intentdsl::cpu
