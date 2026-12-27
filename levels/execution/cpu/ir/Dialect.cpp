#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "Enums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "Attrs.cpp.inc"
#include "Dialect.cpp.inc"
#include "intentdsl/Analysis/Access.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

mlir::LogicalResult intentdsl::cpu::PanelMatmul::verify() {
  auto m = getMAttr().getInt(), n = getNAttr().getInt(), k = getKAttr().getInt();
  auto valid = [](mlir::Value x, int64_t rows, int64_t cols) {
    auto type = mlir::cast<mlir::MemRefType>(x.getType());
    return rows > 0 && cols > 0 && type.getRank() == 1 &&
           type.getElementType().isF32() && type.hasStaticShape() &&
           type.getLayout().isIdentity() && type.getDimSize(0) / rows >= cols &&
           x.getDefiningOp<mlir::memref::AllocaOp>();
  };
  int64_t first = getRowOriginAttr().getInt();
  if (first < 0 || m <= 0 || first > INT64_MAX - m ||
      (first && (getTransposeLhs() || getTransposeRhs() || getDstColumn())))
    return emitOpError("expected a bounded row origin in row-major panels");
  if (!valid(getLhs(), first + m, k) || !valid(getRhs(), k, n) ||
      !valid(getDst(), first + m, n) || getDst() == getLhs() || getDst() == getRhs())
    return emitOpError("expected sufficiently large private FP32 buffers and a distinct output");
  if (auto scale = getRowScale())
    if (!getAccumulate() || scale == getDst() || !valid(scale, first + m, 1))
      return emitOpError("row scale requires a separate FP32 row vector and a live destination");
  if (auto first = getDstColumn()) {
    auto loop = mlir::dyn_cast<mlir::scf::ForOp>((*this)->getParentOp());
    if (!loop || first != loop.getInductionVar() ||
        mlir::getConstantIntValue(loop.getLowerBound()) != 0 ||
        mlir::getConstantIntValue(loop.getStep()) != n)
      return emitOpError("panel destination requires its enclosing complete-column traversal");
    auto end = mlir::getConstantIntValue(loop.getUpperBound());
    if (!end || *end <= 0 || *end % n || !valid(getDst(), m, *end))
      return emitOpError("panel traversal exceeds the complete private destination");
  }
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::PanelMoment::verify() {
  auto fn = (*this)->getParentOfType<mlir::func::FuncOp>();
  auto rows = getRowsAttr().getInt(), width = getWidthAttr().getInt();
  auto flags = (*this)->getAttrOfType<mlir::arith::FastMathFlagsAttr>("fastmath");
  if (!fn || fn->hasAttr("kir.strict_numerics") ||
      !(*this)->hasAttrOfType<mlir::UnitAttr>("kir.reassociate") ||
      !(*this)->hasAttrOfType<mlir::UnitAttr>("kir.permutable_reduction") ||
      !flags || flags.getValue() != mlir::arith::FastMathFlags::afn ||
      (*this)->getAttrOfType<mlir::StringAttr>("denormal-fp-math") !=
          mlir::StringAttr::get(getContext(), "preserve-sign") ||
      fn->getAttrOfType<mlir::StringAttr>("kir.normalization") !=
          mlir::StringAttr::get(getContext(), "online-eligible"))
    return emitOpError("requires a permitted online normalization");
  int64_t origin = getRowOriginAttr().getInt();
  if (rows <= 0 || width <= 0 || origin < 0 || origin > INT64_MAX - rows ||
      width > INT64_MAX / (rows + origin))
    return emitOpError("expected positive bounded score dimensions");
  if ((origin && !getDiagonal()) ||
      (getDiagonal() && (origin % width || rows % width)))
    return emitOpError("expected complete aligned diagonal strips");
  rows += origin;
  llvm::SmallDenseSet<mlir::Value, 8> slots;
  for (auto [i, x] : llvm::enumerate(getOperands())) {
    auto t = mlir::cast<mlir::MemRefType>(x.getType());
    if (!slots.insert(x).second || !x.getDefiningOp<mlir::memref::AllocaOp>() ||
        !t.hasStaticShape() || t.getRank() != 1 || !t.getLayout().isIdentity() ||
        t.getDimSize(0) < (i == 0 ? rows * width : rows) ||
        !(i == 4 ? t.getElementType().isInteger(1) : t.getElementType().isF32()))
      return emitOpError("expected disjoint private score and state rows");
  }
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::IndexedPanel::verify() {
  auto fits = [](mlir::Value v, int64_t rows, int64_t cols, bool positions = false) {
    auto t = mlir::cast<mlir::MemRefType>(v.getType());
    return v.getDefiningOp<mlir::memref::AllocaOp>() && t.getRank() == 1 &&
           t.hasStaticShape() && t.getLayout().isIdentity() &&
           (positions ? t.getElementType().isInteger(32) : t.getElementType().isF32()) &&
           rows > 0 && cols > 0 && t.getDimSize(0) / rows >= cols;
  };
  if (!fits(getLhs(), getRows(), getDepth()) ||
      !fits(getOffsets(), getRows(), getDepth(), true) ||
      !fits(getRhs(), getSpan(), getWidth()) ||
      !fits(getDst(), getRows(), getPitch()) || getPitch() % getWidth() ||
      getDst() == getLhs() || getDst() == getRhs())
    return emitOpError("requires disjoint output and bounded indexed panel storage");
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::MatrixExecutable::verify() {
  auto fn = (*this)->getParentOfType<mlir::func::FuncOp>();
  if (!fn || getExtents().size() != 4 || getTile().size() != 4 ||
      getEngine() > static_cast<uint32_t>(MatrixEngine::Bf16Dot))
    return emitOpError("expects a function and a bound matrix engine and geometry");
  if (!getPanel().hasOneBlock() || !getHost().hasOneBlock() || getAxes().empty() ||
      getPanel().front().getNumArguments() < getAxes().size() + 2)
    return emitOpError("expected matrix panel parameters, M/N bounds and a host region");
  for (auto [arg, axes] : llvm::zip(getPanel().front().getArguments(), getAxes())) {
    auto type = mlir::dyn_cast<mlir::MemRefType>(arg.getType());
    auto labels = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(axes);
    if (!type || !labels || type.getRank() != labels.size())
      return emitOpError("expected an axis label for every panel dimension");
  }
  if (getHost().front().getNumArguments() != fn.getNumArguments() + 1)
    return emitOpError("expects one host binding per function argument and worker count");
  return mlir::success();
}

namespace {
using namespace mlir;
using namespace intentdsl::cpu;


std::optional<int64_t> resolveCpuViewExtent(Operation *ctxOp, Value view,
                                            int64_t dim) {
  if (!view || dim < 0)
    return std::nullopt;
  if (auto st = dyn_cast<ShapedType>(view.getType());
      st && dim < st.getRank() && !st.isDynamicDim(dim))
    return st.getDimSize(dim);
  if (auto barg = dyn_cast<BlockArgument>(view)) {
    if (auto fn = ctxOp->getParentOfType<func::FuncOp>();
        fn && barg.getOwner() == &fn.front()) {
      for (StringRef attrName : {"cpu.shape", "kir.shape"}) {
        if (auto sh = fn.getArgAttrOfType<DenseI64ArrayAttr>(
                barg.getArgNumber(), attrName);
            sh && static_cast<size_t>(dim) < sh.size() && sh[dim] >= 0)
          return sh[dim];
      }
    }
  }
  return std::nullopt;
}

std::pair<Value, int64_t> findEnclosingInnerOwnerBatch(Operation *op) {
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (auto space = dyn_cast<OrderedOwnerSpace>(p)) {
      auto inner = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner");
      auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
      if (inner && batch && batch.getInt() > 1 &&
          space.getRegion().hasOneBlock()) {
        Block &bb = space.getRegion().front();
        if (inner.getInt() >= 0 &&
            static_cast<unsigned>(inner.getInt()) < bb.getNumArguments())
          return {bb.getArgument(inner.getInt()), batch.getInt()};
      }
      break;
    }
  }
  return {{}, 1};
}

struct CpuOwnerSpaceIndexedRegionModel
    : public intentdsl::compiler::IndexedRegionOpInterface::ExternalModel<
          CpuOwnerSpaceIndexedRegionModel, OrderedOwnerSpace> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   intentdsl::compiler::RegionIndexBounds &out) const {
    if (op->getNumRegions() != 1 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front())
      return failure();
    unsigned idx = arg.getArgNumber();
    auto axes = op->getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!axes || idx >= axes.size() || idx >= op->getNumOperands())
      return failure();
    auto ext = resolveCpuViewExtent(op, op->getOperand(idx), axes[idx]);
    if (!ext || *ext <= 0)
      return failure();
    int64_t step = 1;
    int64_t upperExcl = *ext;
    if (auto inner = op->getAttrOfType<IntegerAttr>("cpu.innermost_owner")) {
      if (auto batch = op->getAttrOfType<IntegerAttr>("cpu.owner_batch");
          batch && inner.getInt() == static_cast<int64_t>(idx) &&
          batch.getInt() > 1) {
        int64_t t = batch.getInt();
        int64_t groups = (*ext + t - 1) / t;
        upperExcl = groups * t;
        step = t;
        if (op->hasAttr("cpu.clipped_owner_tail")) {
          // The final base is a regular multiple. Its stores use a shorter trip count.
          upperExcl = *ext;
        } else if (op->hasAttr("cpu.owner_pitch")) {
          // The last vector starts at extent - width, between regular starts.
          if (*ext < t)
            return failure();
          upperExcl = *ext - t + 1;
          step = 1;
        }
      }
    }
    out = intentdsl::compiler::RegionIndexBounds{};
    out.staticLower = 0;
    out.staticUpperExclusive = upperExcl;
    out.staticStep = step;
    return success();
  }
};

template <typename ConcreteOp, bool IsWrite>
struct CpuSliceTiledAccessModel
    : public intentdsl::compiler::TiledAccessOpInterface::ExternalModel<
          CpuSliceTiledAccessModel<ConcreteOp, IsWrite>, ConcreteOp> {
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

    auto [innerArg, ownerBatch] = findEnclosingInnerOwnerBatch(op);
    size_t coordPos = 0;
    for (int64_t d = 0; d < mt.getRank(); ++d) {
      intentdsl::compiler::AccessAxis ax;
      ax.container = view;
      ax.containerDim = static_cast<unsigned>(d);
      ax.staticExtent = resolveCpuViewExtent(op, view, d);
      if (d == sliceAxis) {
        ax.entireAxisFromZero = true;
        int64_t width =
            !vt.isDynamicDim(0) ? vt.getDimSize(0) : ax.staticExtent.value_or(0);
        if (width <= 0)
          return failure();
        ax.tileSize = width;
        ax.step = 1;
      } else {
        Value c = coords[coordPos++];
        ax.coord = c;
        ax.tileSize = (innerArg && c == innerArg) ? ownerBatch : 1;
        ax.step = 1;
      }
      axes.push_back(ax);
    }
    return success();
  }
};

template <typename ConcreteOp, unsigned ViewOperand, unsigned CoordStart,
          unsigned TrailingOperands = 0>
struct CpuScalarElementAccessModel
    : public intentdsl::compiler::TiledAccessOpInterface::ExternalModel<
          CpuScalarElementAccessModel<ConcreteOp, ViewOperand, CoordStart,
                                      TrailingOperands>,
          ConcreteOp> {
  LogicalResult
  getAccessedAxes(Operation *op,
                  SmallVectorImpl<intentdsl::compiler::AccessAxis> &axes) const {
    if (op->getNumOperands() < CoordStart + TrailingOperands ||
        ViewOperand >= op->getNumOperands())
      return failure();
    Value view = op->getOperand(ViewOperand);
    auto mt = dyn_cast<MemRefType>(view.getType());
    auto coords = op->getOperands()
                      .drop_front(CoordStart)
                      .drop_back(TrailingOperands);
    if (!mt || coords.size() != static_cast<size_t>(mt.getRank()))
      return failure();
    auto [innerArg, ownerBatch] = findEnclosingInnerOwnerBatch(op);
    for (auto [d, c] : llvm::enumerate(coords)) {
      if (!isa<IndexType, IntegerType>(c.getType()))
        return failure();
      intentdsl::compiler::AccessAxis ax;
      ax.container = view;
      ax.containerDim = static_cast<unsigned>(d);
      ax.staticExtent =
          resolveCpuViewExtent(op, view, static_cast<int64_t>(d));
      ax.coord = c;
      ax.tileSize = (innerArg && c == innerArg) ? ownerBatch : 1;
      ax.step = 1;
      axes.push_back(ax);
    }
    return success();
  }
};
} // namespace

mlir::LogicalResult intentdsl::cpu::TaskIntervalOp::verify() {
  auto *parent = getOperation()->getParentOp();
  if (!mlir::isa<OrderedOwnerSpace>(parent) ||
      &getOperation()->getBlock()->front() != getOperation())
    return emitOpError("must open a CPU owner space");
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::LaneVectorOp::verify() {
  auto input = getInput().getType();
  auto result = getValues().getType();
  auto view = getShapeView().getType();
  if (input.getRank() != 1 || result.getRank() != 1 ||
      getAxis() >= uint64_t(view.getRank()) ||
      result.getElementType() != input.getElementType())
    return emitOpError("requires a vector and a member with the same element type");
  for (int64_t size : {result.getDimSize(0), view.getDimSize(getAxis())})
    if (!mlir::ShapedType::isDynamic(size) && size != input.getDimSize(0))
      return emitOpError("requires vector width to match the member extent");
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::OwnerChoiceAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, OwnerMode mode,
    mlir::IntegerAttr grain, mlir::IntegerAttr columnPartitions,
    mlir::DenseI64ArrayAttr foldTile, mlir::IntegerAttr scores,
    mlir::IntegerAttr inner, mlir::IntegerAttr batch, mlir::IntegerAttr window,
    mlir::StringAttr engine, mlir::IntegerAttr scoreTile,
    mlir::IntegerAttr valueWidth) {
  if (!symbolizeOwnerMode(static_cast<uint32_t>(mode)))
    return emitError() << "invalid CPU owner mode";
  bool shared = mode == OwnerMode::Shared;
  if (!grain || bool(columnPartitions) != (mode == OwnerMode::Column) ||
      bool(foldTile) != (mode == OwnerMode::Product) ||
      bool(scores) != (mode == OwnerMode::Retained) ||
      bool(inner) != shared || bool(batch) != shared ||
      (!shared && window) || bool(engine) != bool(scoreTile) ||
      (engine && !window) || (valueWidth && !engine))
    return emitError() << "owner choice fields do not match its mode";
  for (auto field : {grain, columnPartitions, scores, inner, batch, window,
                     scoreTile, valueWidth})
    if (field && !field.getType().isSignlessInteger(64))
      return emitError() << "owner choice dimensions must be i64";
  return mlir::success();
}

void intentdsl::cpu::CpuDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Attrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  auto *ctx = getContext();
  OrderedOwnerSpace::attachInterface<CpuOwnerSpaceIndexedRegionModel>(*ctx);
  OrderedSliceRead::attachInterface<
      CpuSliceTiledAccessModel<OrderedSliceRead, false>>(*ctx);
  OrderedSliceWrite::attachInterface<
      CpuSliceTiledAccessModel<OrderedSliceWrite, true>>(*ctx);
  BufferLoad::attachInterface<CpuScalarElementAccessModel<BufferLoad, 0, 1>>(
      *ctx);
  BufferStore::attachInterface<CpuScalarElementAccessModel<BufferStore, 1, 2>>(
      *ctx);
}
