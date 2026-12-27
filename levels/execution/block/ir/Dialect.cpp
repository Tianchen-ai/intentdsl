#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "intentdsl/levels/execution/block/ir/OwnerChoice.h"
#define GET_ATTRDEF_CLASSES
#include "Attrs.cpp.inc"
#include "Dialect.cpp.inc"
#include "intentdsl/Analysis/Access.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "Enums.cpp.inc"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

mlir::LogicalResult intentdsl::iblock::UnitLowerInverse::verify() {
  auto type = getMatrix().getType();
  auto width = getLeafAttr().getInt();
  if (type.getRank() != 2 || !type.hasStaticShape() ||
      !type.getElementType().isF32() || type.getDimSize(0) != type.getDimSize(1) ||
      width < 1 || type.getDimSize(0) < width || type.getDimSize(0) % width ||
      !llvm::isPowerOf2_64(type.getDimSize(0) / width))
    return emitOpError("expected a square FP32 panel divisible into equal diagonal leaves");
  return mlir::success();
}

mlir::LogicalResult intentdsl::iblock::PanelElement::verify() {
  auto type = getVector().getType();
  if (type.getRank() != 1 || !type.getElementType().isF32() ||
      getPositionAttr().getInt() < 0 || getPositionAttr().getInt() >= type.getDimSize(0))
    return emitOpError("expected an in-bounds FP32 vector position");
  return mlir::success();
}

namespace {
using namespace mlir;
using namespace intentdsl::iblock;

std::optional<int64_t> resolveViewExtent(Operation *ctxOp, Value view,
                                         int64_t dim) {
  if (!view || dim < 0)
    return std::nullopt;
  if (auto st = dyn_cast<ShapedType>(view.getType());
      st && dim < st.getRank() && !st.isDynamicDim(dim))
    return st.getDimSize(dim);
  if (auto barg = dyn_cast<BlockArgument>(view)) {
    if (auto fn = ctxOp->getParentOfType<func::FuncOp>();
        fn && barg.getOwner() == &fn.front()) {
      for (StringRef attrName : {"block.shape", "kir.shape"}) {
        if (auto sh =
                fn.getArgAttrOfType<DenseI64ArrayAttr>(barg.getArgNumber(),
                                                       attrName);
            sh && static_cast<size_t>(dim) < sh.size() && sh[dim] >= 0)
          return sh[dim];
      }
    }
  }
  return std::nullopt;
}

struct OwnerSpaceIndexedRegionModel
    : public intentdsl::compiler::IndexedRegionOpInterface::ExternalModel<
          OwnerSpaceIndexedRegionModel, OrderedOwnerSpace> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   intentdsl::compiler::RegionIndexBounds &out) const {
    if (op->getNumRegions() != 1 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front())
      return failure();
    unsigned idx = arg.getArgNumber();
    auto axes = op->getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!axes || idx >= axes.size() || idx >= op->getNumOperands())
      return failure();
    auto ext = resolveViewExtent(op, op->getOperand(idx), axes[idx]);
    if (!ext)
      return failure();
    int64_t step = 1;
    if (auto pair = op->getAttrOfType<IntegerAttr>("block.pair_axis")) {
      if (auto tile = op->getAttrOfType<IntegerAttr>("block.owner_tile");
          tile && pair.getInt() == static_cast<int64_t>(idx) &&
          tile.getInt() > 1) {
        auto owners = op->getAttrOfType<IntegerAttr>("block.owners");
        if (*ext < tile.getInt() || (*ext % tile.getInt()) != 0 || !owners ||
            owners.getInt() <= 0 || (owners.getInt() % tile.getInt()) != 0)
          return failure();
        step = tile.getInt();
      }
    }
    out = intentdsl::compiler::RegionIndexBounds{};
    out.staticLower = 0;
    out.staticUpperExclusive = *ext;
    out.staticStep = step;
    return success();
  }
};

template <typename ConcreteOp, bool IsWrite>
struct SliceTiledAccessModel
    : public intentdsl::compiler::TiledAccessOpInterface::ExternalModel<
          SliceTiledAccessModel<ConcreteOp, IsWrite>, ConcreteOp> {
  LogicalResult
  getAccessedAxes(Operation *op,
                  SmallVectorImpl<intentdsl::compiler::AccessAxis> &axes) const {
    if (op->getNumOperands() < (IsWrite ? 2u : 1u))
      return failure();
    Value view = op->getOperand(IsWrite ? 1 : 0);
    Value vecVal = IsWrite ? op->getOperand(0) : op->getResult(0);
    auto mt = dyn_cast<MemRefType>(view.getType());
    auto vt = dyn_cast<RankedTensorType>(vecVal.getType());
    auto axisAttr = op->getAttrOfType<IntegerAttr>("axis");
    auto coords = op->getOperands().drop_front(IsWrite ? 2 : 1);
    if (!mt || !vt || vt.getRank() != 1 || !axisAttr)
      return failure();
    int64_t sliceAxis = axisAttr.getInt();
    if (sliceAxis < 0 || sliceAxis >= mt.getRank() ||
        coords.size() + 1 != static_cast<size_t>(mt.getRank()))
      return failure();

    Value pairArg;
    int64_t ownerTile = 1;
    if (auto space = dyn_cast_or_null<OrderedOwnerSpace>(op->getParentOp())) {
      if (auto pair = space->getAttrOfType<IntegerAttr>("block.pair_axis")) {
        if (auto tile = space->getAttrOfType<IntegerAttr>("block.owner_tile");
            tile && tile.getInt() > 1 && space.getRegion().hasOneBlock()) {
          Block &bb = space.getRegion().front();
          if (pair.getInt() >= 0 &&
              static_cast<unsigned>(pair.getInt()) < bb.getNumArguments()) {
            pairArg = bb.getArgument(pair.getInt());
            ownerTile = tile.getInt();
          }
        }
      }
    }

    size_t coordPos = 0;
    for (int64_t d = 0; d < mt.getRank(); ++d) {
      intentdsl::compiler::AccessAxis ax;
      ax.container = view;
      ax.containerDim = static_cast<unsigned>(d);
      ax.staticExtent = resolveViewExtent(op, view, d);
      if (d == sliceAxis) {
        ax.entireAxisFromZero = true;
        int64_t width = !vt.isDynamicDim(0) ? vt.getDimSize(0)
                                            : ax.staticExtent.value_or(0);
        if (width <= 0)
          return failure();
        ax.tileSize = width;
        ax.step = 1;
      } else {
        Value c = coords[coordPos++];
        ax.coord = c;
        ax.tileSize = (pairArg && c == pairArg) ? ownerTile : 1;
        ax.step = 1;
      }
      axes.push_back(ax);
    }
    return success();
  }
};

struct PanelFoldIndexedRegionModel
    : public intentdsl::compiler::IndexedRegionOpInterface::ExternalModel<
          PanelFoldIndexedRegionModel, MatrixPanelFold> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   intentdsl::compiler::RegionIndexBounds &out) const {
    if (op->getNumRegions() != 1 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front() ||
        arg.getArgNumber() != 0 ||
        !isa<IndexType, IntegerType>(arg.getType()))
      return failure();
    auto bound = op->getAttrOfType<IntegerAttr>("bound");
    auto step = op->getAttrOfType<IntegerAttr>("step");
    if (!bound || !step || bound.getInt() <= 0 || step.getInt() <= 0)
      return failure();
    out = intentdsl::compiler::RegionIndexBounds{};
    out.staticLower = 0;
    out.staticUpperExclusive = bound.getInt();
    out.staticStep = step.getInt();
    return success();
  }
};

} // namespace

void intentdsl::iblock::IblockDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Attrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  auto *ctx = getContext();
  OrderedOwnerSpace::attachInterface<OwnerSpaceIndexedRegionModel>(*ctx);
  MatrixPanelFold::attachInterface<PanelFoldIndexedRegionModel>(*ctx);
  OrderedSliceRead::attachInterface<
      SliceTiledAccessModel<OrderedSliceRead, false>>(*ctx);
  OrderedSliceWrite::attachInterface<
      SliceTiledAccessModel<OrderedSliceWrite, true>>(*ctx);
}

mlir::LogicalResult intentdsl::iblock::OwnerChoiceAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, OwnerMode mode,
    mlir::IntegerAttr width, mlir::IntegerAttr height, mlir::IntegerAttr axis,
    mlir::IntegerAttr span, mlir::IntegerAttr split, mlir::IntegerAttr prefetch) {
  if (!symbolizeOwnerMode(static_cast<uint32_t>(mode)))
    return emitError() << "invalid block owner mode";
  if (!width ||
      bool(height) !=
          (mode == OwnerMode::SplitColumn || mode == OwnerMode::SplitRhs) ||
      bool(axis) != (mode == OwnerMode::MatrixFold || mode == OwnerMode::Shared) ||
      bool(span) != (mode == OwnerMode::MatrixFold || mode == OwnerMode::Token ||
                     mode == OwnerMode::SplitRhs || mode == OwnerMode::TiledMap) ||
      bool(split) !=
          (mode == OwnerMode::ScatterFold || mode == OwnerMode::SplitRhs) ||
      bool(prefetch) != (mode == OwnerMode::Prefetch))
    return emitError() << "owner choice fields do not match its mode";
  for (auto field : {width, height, axis, span, split, prefetch})
    if (field && !field.getType().isSignlessInteger(64))
      return emitError() << "owner choice fields must be i64";
  return mlir::success();
}
