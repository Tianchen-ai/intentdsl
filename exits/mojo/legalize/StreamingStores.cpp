// SPDX-License-Identifier: Apache-2.0
// Publish complete cache lines from a private worker, leaving short,
// aliased, subsequently read and noncontiguous outputs on ordinary stores.
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/SetVector.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::mojo_pipeline {
using namespace intentdsl::compiler;
using namespace intentdsl::rowmojo;
using namespace mlir;
namespace {
constexpr StringLiteral streaming = "exits/mojo::stream-f32";
constexpr int64_t lanes = 16;

// The run-time allocation may be displaced even for a contiguous view.
// Address alignment is rechecked on every store, including a cached launch.
bool eligible(MojoOwnerFn owner, Value dst, const TargetProfile &p) {
  auto *facts = p.services.get<CallFacts>();
  auto *machine = p.services.get<cpu::RowMachine>();
  auto arg = dyn_cast<BlockArgument>(dst);
  auto fn = owner->getParentOfType<func::FuncOp>();
  if (!facts || !machine || !fn || !arg || arg.getOwner()->getParentOp() != owner ||
      !p.features.count("streaming_stores") || !p.features.count("avx512f") ||
      machine->l3CacheBytes <= 0 || owner->hasAttr("brgemm") ||
      facts->arguments.size() != fn.getNumArguments() || arg.getArgNumber() >= fn.getNumArguments())
    return false;
  auto slot = arg.getArgNumber();
  auto abi = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!abi)
    return false;
  auto decoded = llvm::json::parse(abi.getValue());
  if (!decoded) {
    llvm::consumeError(decoded.takeError());
    return false;
  }
  auto *params = decoded->getAsArray();
  auto *item = params && slot < params->size() ? (*params)[slot].getAsObject() : nullptr;
  if (!item || item->getString("direction") != "Out")
    return false;
  auto *view = facts->arguments[slot].getAsObject();
  auto *shape = view ? view->getArray("shape") : nullptr;
  auto *strides = view ? view->getArray("strides") : nullptr;
  auto alias = view ? view->getInteger("alias_group") : std::nullopt;
  if (!alias || *alias < 0 || !shape || shape->empty() || !strides || strides->size() != shape->size())
    return false;
  int64_t count = 1;
  for (size_t i = shape->size(); i-- > 0;) {
    int64_t n = (*shape)[i].getAsInteger().value_or(0);
    if (n <= 0 || (*strides)[i].getAsInteger() != count ||
        __builtin_mul_overflow(count, n, &count))
      return false;
  }
  // The full output and an equally sized input stream must outrun the
  // last-level cache. Do not infer traffic from allocation capacity alone.
  auto owners = owner->getAttrOfType<IntegerAttr>("owners");
  auto width = shape->back().getAsInteger().value_or(0);
  if (!owners || width < 2 * lanes || count / width != owners.getInt() ||
      count <= machine->l3CacheBytes / 8)
    return false;
  bool fullInput = false;
  for (auto a : fn.getArguments()) {
    unsigned i = a.getArgNumber();
    if (i == slot || !isa<MemRefType>(a.getType()))
      continue;
    auto *other = facts->arguments[i].getAsObject();
    if (!other || other->getInteger("alias_group").value_or(-1) < 0 ||
        other->getInteger("alias_group") == alias)
      return false;
    auto *dims = other->getArray("shape");
    auto *pitch = other->getArray("strides");
    if (dims && pitch && *dims == *shape && *pitch == *strides &&
        cast<MemRefType>(a.getType()).getElementType().isF32() &&
        i < owner.getBody().front().getNumArguments()) {
      auto input = owner.getBody().front().getArgument(i);
      fullInput |= llvm::any_of(input.getUsers(), [](Operation *op) {
        return isa<MojoLoadSlice>(op);
      });
    }
  }
  return fullInput && llvm::all_of(dst.getUsers(), [](Operation *op) {
    return isa<MojoAddress, MojoStoreSlice, MojoStoreScalar, MojoStreamStore, MojoStreamHead>(op);
  });
}

bool linear(MojoAddress at, BlockArgument iv) {
  return at && !at.getIndices().empty() && at.getIndices().back() == iv &&
         at.getStrides().size() == at.getIndices().size() && at.getStrides().back() == 1 &&
         llvm::all_of(at.getIndices().drop_back(), [&](Value v) {
           return v.getParentBlock() != iv.getOwner();
         });
}

// A scalar epilogue can also execute the alignment prefix only when the
// two regions implement the same lane arithmetic and address projections.
struct LaneProof {
  BlockArgument vectorIV, scalarIV;

  bool sameAddress(Value v, Value s) const {
    auto a = v.getDefiningOp<MojoAddress>(), b = s.getDefiningOp<MojoAddress>();
    return linear(a, vectorIV) && linear(b, scalarIV) && a.getBase() == b.getBase() &&
           a.getStrides() == b.getStrides() &&
           llvm::equal(a.getIndices().drop_back(), b.getIndices().drop_back());
  }

  bool sameValue(Value v, Value s) const {
    if (auto splat = v.getDefiningOp<MojoSplatScalar>())
      return splat.getScalar() == s;
    if (auto load = v.getDefiningOp<MojoLoadSlice>()) {
      auto scalar = s.getDefiningOp<MojoLoadScalar>();
      return scalar && !load.getSliceAxisAttr() && load.getPtr() == scalar.getPtr() &&
             sameAddress(load.getOffset(), scalar.getOffset());
    }
    auto *a = v.getDefiningOp(), *b = s.getDefiningOp();
    if (!a || !b || !isa<arith::AddFOp, arith::SubFOp, arith::MulFOp>(a) ||
        a->getName() != b->getName() || a->getAttrDictionary() != b->getAttrDictionary() ||
        a->getPropertiesAsAttribute() != b->getPropertiesAsAttribute() ||
        getElementTypeOrSelf(v) != s.getType())
      return false;
    return sameValue(a->getOperand(0), b->getOperand(0)) &&
           sameValue(a->getOperand(1), b->getOperand(1));
  }
};

bool peel(MojoForRange loop, MojoStoreSlice store, int64_t width) {
  if (getConstantIntValue(loop.getLb()) != 0)
    return false;
  if (width % lanes == 0)
    return getConstantIntValue(loop.getUb()) == width;
  auto tail = dyn_cast_or_null<MojoForRange>(loop->getNextNode());
  if (!tail || tail.getLb() != loop.getUb() || getConstantIntValue(tail.getStep()) != 1 ||
      getConstantIntValue(tail.getUb()) != width)
    return false;
  auto &body = loop.getBody().front(), &rest = tail.getBody().front();
  auto scalar = dyn_cast_or_null<MojoStoreScalar>(rest.getTerminator()->getPrevNode());
  if (!scalar || scalar.getPtr() != store.getPtr())
    return false;
  for (auto *block : {&body, &rest})
    for (Operation &op : block->without_terminator())
      if (&op != store && &op != scalar &&
          !isa<MojoAddress, MojoLoadSlice, MojoSplatScalar, MojoLoadScalar,
               arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp>(op))
        return false;
  LaneProof proof{body.getArgument(0), rest.getArgument(0)};
  if (!proof.sameAddress(store.getOffset(), scalar.getOffset()) ||
      !proof.sameValue(store.getValue(), scalar.getValue()))
    return false;
  OpBuilder b(loop);
  auto loc = loop.getLoc();
  IRMapping map;
  map.map(proof.vectorIV, loop.getLb());
  auto offset = b.clone(*store.getOffset().getDefiningOp(), map)->getResult(0);
  auto first = b.create<MojoStreamHead>(loc, b.getIndexType(), store.getPtr(), offset);
  auto size = b.create<arith::ConstantIndexOp>(loc, width);
  auto mask = b.create<arith::ConstantIndexOp>(loc, -lanes);
  auto span = b.create<arith::SubIOp>(loc, size, first.getResult());
  auto full = b.create<arith::AndIOp>(loc, span, mask);
  auto stop = b.create<arith::AddIOp>(loc, full, first.getResult());
  auto prefix = cast<MojoForRange>(b.clone(*tail));
  auto oldBound = loop.getUb();
  prefix->setOperand(0, loop.getLb());
  prefix->setOperand(1, first.getResult());
  loop->setOperand(0, first.getResult());
  loop->setOperand(1, stop.getResult());
  tail->setOperand(0, stop.getResult());
  // The scalar epilogue and the vector loop used to share the same bound.
  // Drop only the dead index arithmetic, retaining any shared operands.
  llvm::SmallSetVector<Value, 8> pending;
  pending.insert(oldBound);
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    auto *op = value.getDefiningOp();
    if (op && op->getBlock() == loop->getBlock() && op->use_empty() &&
        op->getName().getDialectNamespace() == "arith") {
      pending.insert(op->operand_begin(), op->operand_end());
      op->erase();
    }
  }
  return true;
}
} // namespace

void selectStreamingStores(func::FuncOp fn, const TargetProfile &p) {
  if (!p.features.count("streaming_stores"))
    return;
  fn.walk([&](MojoOwnerFn owner) {
    SmallVector<MojoStoreSlice> stores;
    owner.walk([&](MojoStoreSlice s) { stores.push_back(s); });
    if (stores.size() != 1)
      return;
    auto s = stores.front();
    auto loop = dyn_cast<MojoForRange>(s->getParentOp());
    auto vec = dyn_cast<VectorType>(s.getValue().getType());
    if (!loop || !vec || vec.isScalable() || !vec.getElementType().isF32() ||
        vec.getShape() != ArrayRef<int64_t>{lanes} || s.getSliceAxisAttr() ||
        getConstantIntValue(loop.getStep()) != lanes ||
        !linear(s.getOffset().getDefiningOp<MojoAddress>(), loop.getBody().front().getArgument(0)) ||
        !eligible(owner, s.getPtr(), p))
      return;
    // The allocation alone says nothing about the amount written. Require
    // one complete row per worker iteration before changing cache policy.
    auto outer = dyn_cast<MojoForRange>(loop->getParentOp());
    auto slot = cast<BlockArgument>(s.getPtr()).getArgNumber();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
    if (!outer || outer->getParentOp() != owner || !shape || shape.empty() ||
        !peel(loop, s, shape.asArrayRef().back()))
      return;
    OpBuilder b(s);
    auto stream = b.create<MojoStreamStore>(s.getLoc(), s.getPtr(), s.getOffset(), s.getValue());
    stream->setAttr("intent.implementation", b.getStringAttr(streaming));
    s.erase();
    b.setInsertionPoint(owner.getBody().front().getTerminator());
    b.create<MojoStreamFence>(owner.getLoc());
  });
}

LogicalResult verifyStreamingStores(ModuleOp m, const TargetProfile &p) {
  auto result = m.walk([&](MojoStreamStore op) {
    auto owner = op->getParentOfType<MojoOwnerFn>();
    if (!owner || !eligible(owner, op.getPtr(), p) ||
        op->getAttrOfType<StringAttr>("intent.implementation") != streaming ||
        !isa_and_nonnull<MojoStreamFence>(owner.getBody().front().getTerminator()->getPrevNode())) {
      op.emitError("streaming store requires a disjoint output and worker completion fence");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}
} // namespace intentdsl::mojo_pipeline
