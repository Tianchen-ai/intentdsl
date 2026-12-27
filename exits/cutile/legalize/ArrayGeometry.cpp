#include "../capabilities/Index.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cutile_pipeline {
using namespace mlir;
std::optional<std::pair<int64_t, int64_t>> gridScale(int64_t);

// An unchecked scatter needs a proof on the *final* coordinates. The
// original strip marker is a scheduling decision, not a bounds certificate.
// Match [pid / groups, (pid % groups) * width + lane] against the actual
// launch domain and bound output. Leave other maps to checked scatter.
bool completeStripWrite(func::FuncOp fn, Operation *op,
                        const intentdsl::compiler::TargetProfile &target) {
  if (op->getNumOperands() != 3 || fn->hasAttr("ct_src.native_views"))
    return false;
  Operation *program = op->getParentOp();
  if (program->getName().getStringRef() != "ct_src.tile_program" ||
      program->getAttrOfType<StringAttr>("calling_convention") != "owners" ||
      !program->hasAttrOfType<UnitAttr>("block.complete_strip") ||
      program->hasAttr("block.fold_split") || program->hasAttr("block.map_strip") ||
      program->hasAttr("block.pair_axis") || program->hasAttr("block.group_axis"))
    return false;
  auto view = dyn_cast<BlockArgument>(op->getOperand(0));
  auto *addr = op->getOperand(1).getDefiningOp();
  auto tile = dyn_cast<RankedTensorType>(op->getOperand(2).getType());
  if (!view || view.getOwner() != &fn.front() || !addr ||
      addr->getName().getStringRef() != "ct_src.tile_address" ||
      !addr->hasAttrOfType<UnitAttr>("block.complete_strip") ||
      addr->getNumOperands() != 3 || addr->getOperand(0) != view ||
      !tile || tile.getRank() != 1 || tile.getDimSize(0) <= 0)
    return false;
  unsigned slot = view.getArgNumber();
  auto *facts = target.services.get<intentdsl::CallFacts>();
  auto *bound = facts ? facts->shapeOf(view) : nullptr;
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
  auto axes = addr->getAttrOfType<DenseI64ArrayAttr>("projection");
  if (!shape || shape.size() != 2 || !bound || bound->size() != 2 ||
      !strides || strides.size() != 2 || strides[1] != 1 ||
      strides != addr->getAttr("strides") || fn.getArgAttr(slot, "kir.indexing") ||
      !axes || axes.asArrayRef() != ArrayRef<int64_t>{-1, 0})
    return false;
  for (unsigned i : {0u, 1u})
    if (shape[i] <= 0 || shape[i] > INT32_MAX || (*bound)[i].getAsInteger() != shape[i])
      return false;
  int64_t width = tile.getDimSize(0), groups = shape[1] / width;
  auto owners = program->getAttrOfType<IntegerAttr>("block.owners");
  auto rows = program->getAttrOfType<IntegerAttr>("block.owner_tile");
  if (shape[1] % width || !rows || !owners ||
      rows.getInt() <= 0 || owners.getInt() <= 0 || owners.getInt() % rows.getInt() ||
      owners.getInt() / rows.getInt() != shape[0] * groups || shape[0] * groups > INT32_MAX)
    return false;

  Value pid = addr->getOperand(1);
  if (groups > 1) {
    auto shift = pid.getDefiningOp<arith::ShRUIOp>();
    if (!shift || !shift.getType().isInteger(64))
      return false;
    pid = shift.getLhs();
    if (llvm::isPowerOf2_64(groups)) {
      if (getConstantIntValue(shift.getRhs()) != llvm::Log2_64(groups))
        return false;
    } else {
      auto scale = gridScale(groups);
      auto product = pid.getDefiningOp<arith::MulIOp>();
      if (!scale || !product || getConstantIntValue(product.getRhs()) != scale->first ||
          getConstantIntValue(shift.getRhs()) != scale->second)
        return false;
      pid = product.getLhs();
    }
  }
  auto *id = pid.getDefiningOp();
  if (!id || !pid.getType().isInteger(64) ||
      id->getName().getStringRef() != "ct_src.tile_pid" ||
      id->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
    return false;
  Value lane = addr->getOperand(2);
  if (auto add = lane.getDefiningOp<arith::AddIOp>()) {
    auto *base = add.getLhs().getDefiningOp();
    if (!base || base->getName().getStringRef() != "ct_src.tile_broadcast")
      return false;
    Value offset = base->getOperand(0);
    if (groups > 1) {
      auto mul = offset.getDefiningOp<arith::MulIOp>();
      if (!mul || !mul.getType().isInteger(64) || getConstantIntValue(mul.getRhs()) != width)
        return false;
      auto *part = mul.getLhs().getDefiningOp();
      if (!isa_and_nonnull<arith::RemUIOp, arith::AndIOp>(part) || part->getOperand(0) != pid ||
          getConstantIntValue(part->getOperand(1)) != (isa<arith::AndIOp>(part) ? groups - 1 : groups))
        return false;
    } else if (getConstantIntValue(offset) != 0) {
      return false;
    }
    lane = add.getRhs();
  } else if (groups != 1) {
    return false;
  }
  auto *axis = lane.getDefiningOp();
  return axis && axis->getName().getStringRef() == "ct_src.tile_axis" &&
         cast<RankedTensorType>(lane.getType()).getShape() == tile.getShape();
}

LogicalResult verifyArrayGeometry(func::FuncOp fn,
                                  const intentdsl::compiler::TargetProfile &target) {
  auto cap = target.services.get<intentdsl::cutile::ArrayIndices>();
  if (!cap || fn->getAttr("ct_src.index_bits") !=
                  Builder(fn.getContext()).getI32IntegerAttr(intentdsl::cutile::indexBits(fn,target)))
    return fn.emitError("array index ABI differs from target");
  llvm::json::Object views;
  if (auto attr = fn->getAttrOfType<StringAttr>("ct_src.native_views")) {
    auto metadata = llvm::json::parse(attr.getValue());
    if (!metadata) {
      llvm::consumeError(metadata.takeError());
      return fn.emitError("invalid packed array shapes");
    }
    if (!metadata->getAsObject())
      return fn.emitError("expected packed array shapes");
    views = std::move(*metadata->getAsObject());
    for (auto &item : views) {
      unsigned slot = 0;
      if (llvm::StringRef(item.first).getAsInteger(10, slot) ||
          slot >= fn.getNumArguments())
        return fn.emitError("invalid packed array slot");
      auto s = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape"),
           strides =
               fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
      auto *shape = item.second.getAsArray();
      if (!s || s.size() < 3 || !strides || strides.size() != s.size() || !shape ||
          (shape->size() != 2 && shape->size() != 1))
        return fn.emitError("invalid packed array rank");
      if (s.size() > 3 || shape->size() == 1) {
        int64_t extent = 1;
        int start = shape->size() == 1 ? 0 : 1;
        for (int axis = s.size() - 1; axis >= start; --axis) {
          auto product = llvm::checkedMul<int64_t>(s[axis], extent);
          if (!product || s[axis] <= 0 || strides[axis] != extent)
            return fn.emitError("packed array lacks a contiguous suffix");
          extent = *product;
        }
        if ((start && ((*shape)[0].getAsInteger() != s[0] || strides[0] != extent)) ||
            shape->back().getAsInteger() != extent)
          return fn.emitError("packed array does not preserve its logical extents");
        continue;
      }
      bool match = false;
      for (int axis : {0, 1}) {
        auto adjacent =
            llvm::checkedMul<int64_t>(s[axis + 1], strides[axis + 1]);
        auto product = llvm::checkedMul<int64_t>(s[axis], s[axis + 1]);
        if (adjacent && *adjacent == strides[axis] && product &&
            (*shape)[axis].getAsInteger() == *product &&
            (*shape)[1 - axis].getAsInteger() == s[axis ? 0 : 2])
          match = true;
      }
      if (!match)
        return fn.emitError(
            "packed matrix view does not preserve the original strides");
    }
  }
  return success(
      !fn.walk([&](Operation *op) {
           auto n = op->getName().getStringRef();
           auto reject = [&](StringRef message) {
             op->emitError(message);
             return WalkResult::interrupt();
           };
           if (n == "ct_src.tile_address") {
             auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
             if (!arg || arg.getOwner() != &fn.front())
               return reject("indexed access must bind a function view");
             auto slot = arg.getArgNumber();
             auto *alias = views.getArray(std::to_string(slot));
             bool linear = alias && alias->size() == 1;
             if ((alias && !linear) || op->hasAttr("ct_src.linear_offset") != linear ||
                 (linear && (op->getAttr("strides") != fn.getArgAttr(slot, "block.strides") ||
                             !fn.front().front().hasAttr("block.product_tile"))))
               return reject("indexed transfer disagrees with packed view");
           }
           if (n == "ct_src.rect_read" || n == "ct_src.rect_write" ||
               n == "ct_src.rect_atomic_add") {
             bool write = n != "ct_src.rect_read";
             auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
             if (!arg || arg.getOwner() != &fn.front())
               return reject("rectangular access must bind a function view");
             auto view = cast<MemRefType>(arg.getType());
             auto tile =
                 cast<RankedTensorType>(write ? op->getOperand(1).getType()
                                              : op->getResult(0).getType());
             auto *alias = views.getArray(std::to_string(arg.getArgNumber()));
             int rank = alias ? alias->size() : view.getRank();
             if (alias && rank != 2) return reject("rectangle cannot use a linear offset view");
             if (tile.getRank() != rank ||
                 tile.getElementType() != view.getElementType() ||
                 op->getNumOperands() != (write ? 2 : 1) + rank ||
                 !llvm::all_of(tile.getShape(), [](int64_t n) {
                   return n > 0 && llvm::isPowerOf2_64(n);
                 }))
               return reject("array view, tile shape and indices disagree");
             if (auto latency = op->getAttrOfType<IntegerAttr>("latency");
                 latency &&
                 (write || latency.getInt() < 1 || latency.getInt() > 10))
               return reject(
                   "array load latency must be within the SDK range 1..10");
             if (!write &&
                 op->getAttrOfType<BoolAttr>("allow_tma").getValue() &&
                 !cap->permitTma)
               return reject("unsupported tiled transfer");
             if (op->hasAttr("ct_src.order")) {
               auto order = op->getAttrOfType<DenseI64ArrayAttr>("ct_src.order");
               if (write || rank < 2 || !order || order.size() != size_t(rank) ||
                   !target.features.count("ordered_product_loads") ||
                   !fn.front().front().hasAttr("block.value_bounds"))
                 return reject("invalid ordered rectangle rank");
               for (int i = 0; i < rank; ++i)
                 if (order[i] != (i == rank - 2 ? rank - 1 : i == rank - 1 ? rank - 2 : i))
                   return reject("ordered rectangle must swap its last two axes");
             }
           }
           if (n == "ct_src.reshape" || n == "ct_src.transpose" ||
               n == "ct_src.expand_scale") {
             auto from = cast<RankedTensorType>(op->getOperand(0).getType()),
                  to = cast<RankedTensorType>(op->getResult(0).getType());
             if (!from.hasStaticShape() || !to.hasStaticShape() ||
                 from.getElementType() != to.getElementType())
               return reject("incompatible tile element or extents");
             if (n == "ct_src.reshape" &&
                 from.getNumElements() != to.getNumElements())
               return reject("reshape changes tile size");
             if (n == "ct_src.transpose" &&
                 (from.getRank() != 2 || to.getRank() != 2 ||
                  from.getDimSize(0) != to.getDimSize(1) ||
                  from.getDimSize(1) != to.getDimSize(0)))
               return reject("invalid matrix transpose");
             if (n == "ct_src.expand_scale") {
               auto a = op->getAttrOfType<IntegerAttr>("axis").getInt();
               SmallVector<int64_t> shape(to.getShape());
               if (a < 0 || a >= to.getRank())
                 return reject("invalid scale replication axis");
               shape.erase(shape.begin() + a);
               if (ArrayRef<int64_t>(shape) != from.getShape())
                 return reject("scale does not cover the grouped axes");
             }
           }
           return WalkResult::advance();
         }).wasInterrupted());
}
} // namespace intentdsl::cutile_pipeline
