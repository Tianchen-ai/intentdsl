// SPDX-License-Identifier: Apache-2.0
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/structured/shared/analysis/PrivateSweep.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
void placeCopy(shared::PrivateCopy &copy, Value local, RewriterBase &b) {
  b.setInsertionPoint(copy.rows);
  auto loc = copy.rows.getLoc();
  auto number = [&](int64_t v) -> Value { return b.create<arith::ConstantIntOp>(loc, v, 64); };
  auto ptr = MemRefType::get({ShapedType::kDynamic}, b.getF32Type(), AffineMap{},
                             b.getStringAttr("external"));
  Value view = b.create<LinearAddressOp>(
      loc, ptr, copy.view, ValueRange{number(0)}, ValueRange{number(1)});
  b.create<FenceOp>(loc, FenceScope::All);
  b.create<TransferOp>(loc, copy.toPrivate ? local : view, copy.toPrivate ? view : local,
                       number(copy.height * copy.width), false);
  b.create<FenceOp>(loc, FenceScope::All);
  b.eraseOp(copy.rows);
}

// Use the exact active length. Neither the prefix nor a rounded-up last
// packet may be touched. The scalar pivot and successive rows remain ordered.
void placeMap(shared::PrivateSweep &s, Value local, ValueRange scratch,
              RewriterBase &b) {
  auto loop = s.columns;
  auto loc = loop.getLoc();
  b.setInsertionPoint(loop);
  auto toLong = [&](Value v) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
  };
  Value start = loop.getLowerBound();
  Value count = toLong(b.create<arith::SubIOp>(loc, loop.getUpperBound(), start));
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  auto ptr = MemRefType::get({ShapedType::kDynamic}, b.getF32Type(), AffineMap{},
                             b.getStringAttr("private"));
  DenseMap<Value, Value> addresses;
  auto address = [&](Value base) -> Value {
    auto &addr = addresses[base];
    if (!addr) {
      Value off = toLong(b.create<arith::AddIOp>(loc, base, start));
      addr = b.create<LinearAddressOp>(loc, ptr, local, ValueRange{off}, ValueRange{one});
    }
    return addr;
  };
  IRMapping values;
  unsigned index = 0;
  Value output = address(s.map.back().base);
  Value result = s.update;
  b.create<FenceOp>(loc, FenceScope::All);
  for (auto [op, base] : llvm::drop_end(s.map)) {
    Value value = op->getResult(0);
    if (base) {
      values.map(value, address(base));
      continue;
    }
    Value dst = value == result ? output : scratch[index++];
    SmallVector<Value, 2> inputs;
    for (auto v : op->getOperands())
      inputs.push_back(values.lookupOrDefault(v));
    emitLocalMap(b, *op, dst, count, true, inputs);
    b.create<FenceOp>(loc, FenceScope::All);
    values.map(value, dst);
  }
  b.eraseOp(loop);
}
} // namespace

LogicalResult placePrivateSweeps(func::FuncOp fn, scf::ForOp jobs,
                                 const IRMapping &locals, const LocalSupply &caps,
                                 RewriterBase &b) {
  SmallVector<shared::PrivateCopy> copies;
  SmallVector<shared::PrivateSweep> maps;
  jobs.getRegion().walk([&](scf::ForOp loop) {
    auto copy = shared::analyzePrivateCopy(loop);
    if (copy && locals.contains(copy->buffer)) {
      copies.push_back(*copy);
      return;
    }
    if (!caps.countedLocalMaps || caps.alignment <= 0)
      return;
    auto s = shared::analyzePrivateSweep(loop);
    if (!s || !locals.contains(s->buffer) || s->map.size() < 3 ||
        s->pitch * int64_t(sizeof(float)) < caps.alignment)
      return;
    auto last = s->map[s->map.size() - 2];
    if (!last.base && s->update.getDefiningOp() == last.op)
      maps.push_back(*s);
  });
  for (auto &copy : copies)
    placeCopy(copy, locals.lookup(copy.buffer), b);
  if (maps.empty())
    return success();

  LocalMemory memory(fn);
  int64_t remaining = memory.inherit(fn, caps);
  unsigned serial = 0;
  for (auto &s : maps) {
    // Each lane-wise producer except the final update has one bounded
    // temporary. Lifetime is per worker, never per row or per step.
    int64_t slots = llvm::count_if(s.map, [](auto step) { return !step.base; }) - 1;
    int64_t bytes = llvm::alignTo(s.pitch * int64_t(sizeof(float)), caps.alignment);
    if (remaining < 0 || slots > remaining / bytes)
      continue;
    remaining -= slots * bytes;
    SmallVector<Value> scratch;
    b.setInsertionPoint(jobs);
    auto type = MemRefType::get({s.pitch}, b.getF32Type(), AffineMap{},
                                b.getStringAttr("private"));
    for (int64_t i = 0; i < slots; ++i) {
      memory.privateBuffer("private_map_" + std::to_string(serial++), b.getF32Type(), s.pitch);
      scratch.push_back(b.create<LocalAllocOp>(jobs.getLoc(), type, s.pitch));
    }
    placeMap(s, locals.lookup(s.buffer), scratch, b);
  }
  return memory.bind(fn, true);
}
} // namespace intentdsl::dsa
