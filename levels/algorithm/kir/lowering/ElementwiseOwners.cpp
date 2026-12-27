#include "IntegerMap.h"
#include "OwnerAssembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/JSON.h"
#include <numeric>

namespace intentdsl::kir {
using namespace mlir;

LogicalResult formElementwiseOwners(func::FuncOp fn) {
  auto &body = fn.front();
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return fn.emitError() << llvm::toString(abi.takeError());
  auto descriptor = [&](BlockArgument view) {
    return (*abi->getAsArray())[view.getArgNumber()].getAsObject();
  };
  BlockArgument output;
  SmallVector<Operation *> stores;
  SmallVector<Operation *> originals;
  for (auto &op : body.without_terminator()) {
    originals.push_back(&op);
    auto n = op.getName().getStringRef();
    if (n == "kir.map" || n == "kir.constant")
      continue;
    if (n == "kir.transpose" && op.getOperand(0).getDefiningOp<view_load>())
      continue;
    if (n != "kir.view_load" && n != "kir.view_store")
      return op.emitError("no structured execution lowering for ") << n;
    if (!llvm::all_of(op.getAttrOfType<StringAttr>("layout").getValue(),
                      [n](char axis) { return axis == 'a' ||
                          (n == "kir.view_load" ? axis == 'n' : axis == 'i'); }))
      return op.emitError("elementwise owner formation requires a full view");
    if (n == "kir.view_store") {
      stores.push_back(&op);
      if (!output)
        output = dyn_cast<BlockArgument>(op.getOperand(0));
    }
  }
  if (!output || cast<MemRefType>(output.getType()).getRank() == 0)
    return fn.emitError("cannot derive an elementwise iteration domain");
  const auto &outputDims = *descriptor(output)->getArray("dims");
  auto layoutOf = [](Operation *op) {
    return op->getAttrOfType<StringAttr>("layout").getValue();
  };
  StringRef pattern = layoutOf(stores.front());
  if (pattern.size() != outputDims.size() || !pattern.contains('a'))
    return fn.emitError("elementwise publication needs a free axis");
  llvm::json::Array shape;
  SmallVector<int64_t> axes;
  for (auto [i, dim] : llvm::enumerate(outputDims))
    if (pattern[i] == 'a') {
      axes.push_back(i);
      shape.push_back(dim);
    }
  // Multiple outputs packed into one tensor can share the free-axis
  // domain. Prove distinct, complete slices rather than assuming that a
  // set of indexed stores constitutes a full publication.
  llvm::SmallDenseSet<int64_t> planes;
  for (Operation *store : stores) {
    if (layoutOf(store) != pattern)
      return store->emitError("inconsistent elementwise publication axes");
    if (!pattern.contains('i'))
      continue;
    if (store->getOperand(0) != output || descriptor(output)->getString("direction") != "Out")
      return store->emitError("packed publication requires a single output");
    unsigned pos = 2;
    int64_t plane = 0, count = 1;
    for (auto [axis, kind] : llvm::enumerate(pattern)) {
      if (kind != 'i')
        continue;
      auto extent = outputDims[axis].getAsInteger();
      auto c = store->getOperand(pos++).getDefiningOp<Constant>();
      auto at = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr();
      if (!extent || !at || at.getInt() < 0 || at.getInt() >= *extent ||
          __builtin_mul_overflow(count, *extent, &count))
        return store->emitError("packed publication needs in-bounds constant indices");
      plane = plane * *extent + at.getInt();
    }
    if (static_cast<size_t>(count) != stores.size() || !planes.insert(plane).second)
      return store->emitError("packed publication must write each plane once");
  }
  OpBuilder b(&body.front());
  SmallVector<Value> views(axes.size(), output);
  auto &members = b.create<OrderedOwnerSpace>(fn.getLoc(), TypeRange{}, views,
                      ArrayRef<NamedAttribute>{b.getNamedAttr("axes", b.getDenseI64ArrayAttr(axes))})
                      ->getRegion(0).emplaceBlock();
  for (auto axis : axes)
    members.addArgument(b.getIndexType(), fn.getLoc());
  b.setInsertionPointToStart(&members);
  IRMapping values;
  for (auto *op : originals) {
    auto n = op->getName().getStringRef();
    auto loc = op->getLoc();
    if (n == "kir.view_store" || n == "kir.view_load" || n == "kir.transpose") {
      auto *read = n == "kir.transpose" ? op->getOperand(0).getDefiningOp() : op;
      if (n == "kir.view_load" &&
          llvm::all_of(op->getResult(0).getUsers(), [](Operation *user) {
            return user->getName().getStringRef() == "kir.transpose";
          }))
        continue;
      auto base = dyn_cast<BlockArgument>(read->getOperand(0));
      if (!base || base.getOwner() != &body)
        return op->emitError("expected a bound view");
      const auto &dims = *descriptor(base)->getArray("dims");
      bool store = n == "kir.view_store";
      auto layout = read->getAttrOfType<StringAttr>("layout").getValue();
      if ((!store && layout.size() > axes.size()) || (store && dims != outputDims))
        return op->emitError("publication and iteration shapes disagree");
      SmallVector<unsigned> resultAxis(layout.size());
      std::iota(resultAxis.begin(), resultAxis.end(), 0);
      if (n == "kir.transpose") {
        auto perm = op->getAttrOfType<DenseI64ArrayAttr>("axes");
        if (!perm || perm.size() != layout.size())
          return op->emitError("expected a permutation of the loaded axes");
        for (auto [dest, src] : llvm::enumerate(perm.asArrayRef())) {
          if (src < 0 || size_t(src) >= layout.size())
            return op->emitError("transpose axis out of range");
          resultAxis[src] = dest;
        }
      }
      SmallVector<Value> indices;
      unsigned fixed = 0;
      for (auto [i, code] : llvm::enumerate(layout)) {
        // An inserted unit axis participates in broadcasting, but consumes
        // no coordinate in storage.
        if (code == 'n')
          continue;
        if (indices.size() >= dims.size())
          return op->emitError("layout exceeds the storage rank");
        if (code == 'i') {
          indices.push_back(values.lookupOrDefault(op->getOperand(2 + fixed++)));
          continue;
        }
        const auto &d = dims[indices.size()];
        size_t axis = store ? i - fixed : shape.size() - layout.size() + resultAxis[i];
        if (d == shape[axis])
          indices.push_back(members.getArgument(axis));
        else if (!store && d.getAsInteger() == 1)
          indices.push_back(b.create<arith::ConstantIndexOp>(loc, 0));
        else
          return op->emitError(
              "broadcast extent is not proven by the signature");
      }
      if (indices.size() != dims.size())
        return op->emitError("layout does not cover the storage rank");
      if (store)
        b.create<memref::StoreOp>(
            loc, values.lookupOrDefault(op->getOperand(1)), base, indices);
      else
        values.map(op->getResult(0),
                   b.create<memref::LoadOp>(loc, base, indices));
    } else if (n == "kir.constant") {
      auto a = dyn_cast<TypedAttr>(op->getAttr("value"));
      if (!a || isa<ShapedType>(a.getType()))
        return op->emitError("expected scalar literal");
      values.map(op->getResult(0), b.create<arith::ConstantOp>(loc, a));
    } else {
      SmallVector<Value> operands;
      for (auto v : op->getOperands())
        operands.push_back(values.lookupOrDefault(v));
      if (auto v = integerMap(b, op, operands)) {
        values.map(op->getResult(0), v);
        continue;
      }
      auto out = getElementTypeOrSelf(op->getResult(0).getType());
      if (out.isUnsignedInteger())
        out = b.getIntegerType(out.getIntOrFloatBitWidth());
      auto scalar = b.create<Map>(loc, TypeRange{out}, operands, op->getAttrs());
      StringRef opcode = op->getAttrOfType<StringAttr>("opcode").getValue();
      auto fuse = fn->getAttrOfType<StringAttr>("kir.fp_contract");
      if (!op->hasAttr("fastmath") && (!fuse || fuse.getValue() == "on") &&
          isa<FloatType>(getElementTypeOrSelf(op->getResult(0).getType())) &&
          (opcode == "add" || opcode == "mul" || opcode == "sub"))
        scalar->setAttr(
            "fastmath", arith::FastMathFlagsAttr::get(
                            fn.getContext(), arith::FastMathFlags::contract));
      values.map(op->getResult(0), scalar.getResult());
    }
  }
  b.create<OwnerEnd>(fn.getLoc());
  for (auto *op : llvm::reverse(originals))
    op->erase();
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(output.getArgNumber()));
  fn->removeAttr("kir.structured");
  IRRewriter rw(fn.getContext());
  DominanceInfo dom(fn);
  eliminateCommonSubExpressions(rw, dom, fn);
  return success();
}
} // namespace intentdsl::kir
