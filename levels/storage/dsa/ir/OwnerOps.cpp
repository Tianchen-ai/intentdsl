#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/FilterSlice.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;

MemRefType panelPlacement(Value value) {
  Operation *producer = value.getDefiningOp();
  unsigned result;
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    producer = argument.getOwner()->getParentOp();
    if (!isa_and_nonnull<scf::ForOp>(producer) || argument.getArgNumber() == 0)
      return {};
    result = argument.getArgNumber() - 1;
  } else {
    result = cast<OpResult>(value).getResultNumber();
  }
  auto types = producer->getAttrOfType<ArrayAttr>("dsa.panel_placement");
  if (!types || result >= types.size())
    return {};
  auto type = dyn_cast<TypeAttr>(types[result]);
  return type ? dyn_cast<MemRefType>(type.getValue()) : MemRefType{};
}

namespace {
bool hasScheduledMemorySpace(Value value, unsigned code) {
  auto memref = dyn_cast<MemRefType>(value.getType());
  if (!memref)
    return false;
  Attribute space = memref.getMemorySpace();
  if (auto id = dyn_cast_or_null<IntegerAttr>(space))
    return id.getInt() == code;
  auto label = dyn_cast_or_null<StringAttr>(space);
  return label && label == (code == 1 ? "private" : code == 3 ? "weights" : "shared");
}
} // namespace

LogicalResult FilterSliceOp::verify() {
  Builder b(getContext());
  return verifyFilterSlice<LocalViewOp, LocalAllocOp, LocalAllocOp>(
      *this, b.getStringAttr("weights"), b.getStringAttr("private"));
}

LogicalResult PanelContractOp::verify() {
  auto element = [](Value value) {
    return cast<MemRefType>(value.getType()).getElementType();
  };
  Type input = element(getLhs());
  auto rhs = cast<MemRefType>(getRhs().getType());
  auto space = dyn_cast_or_null<StringAttr>(rhs.getMemorySpace());
  bool resident = space && space == "external";
  if (resident) {
    auto layout = dyn_cast<StridedLayoutAttr>(rhs.getLayout());
    int64_t n = getColumnsAttr().getInt(), k = getDepthAttr().getInt();
    auto filter = cast<MemRefType>(getFilter().getType());
    auto view = getRhs().getDefiningOp<LinearAddressOp>();
    if (!input.isF16() || !layout || !rhs.hasStaticShape() || !view ||
        view.getCoordinates().size() != 1 || view.getStrides().size() != 1 ||
        getConstantIntValue(view.getStrides()[0]) != 1 ||
        rhs.getShape() != ArrayRef<int64_t>{n, k} || layout.getOffset() != 0 ||
        layout.getStrides()[0] != 1 || layout.getStrides()[1] < n ||
        !filter.hasStaticShape() || filter.getRank() != 1 || n <= 0 || n % 64 ||
        k <= 0 || k % 64 || k > filter.getDimSize(0) / n || getCarry() ||
        getAccumulate() || getGuarded() || getPreserveSubnormals() ||
        !hasCompleteFilter<FilterSliceOp, PanelContractOp>(
            getOperation(), getFilter(), n, k))
      return emitOpError("invalid strided view for a complete resident filter");
    auto fn = (*this)->getParentOfType<func::FuncOp>();
    auto base = dyn_cast<BlockArgument>(view.getBase());
    auto launch = (*this)->getParentOfType<MatrixLaunchOp>();
    if (!base || !fn || base.getOwner() != &fn.front() || !launch ||
        !launch.getCooperative() || launch.getExtents().size() != 4 ||
        launch.getTile().size() != 3)
      return emitOpError("requires a cooperative resident filter view");
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.strides");
    int64_t channels = launch.getExtents()[1], width = launch.getTile()[1];
    auto fits = [&](Value v, int64_t pitch) {
      auto buffer = v.getDefiningOp<LocalAllocOp>();
      auto type = cast<MemRefType>(v.getType());
      return buffer && type.getRank() == 1 && type.hasStaticShape() &&
             buffer.getElements() == type.getDimSize(0) &&
             getRowsAttr().getInt() <= type.getDimSize(0) / pitch;
    };
    if (!dims || dims.asArrayRef() != ArrayRef<int64_t>{k, channels} ||
        !strides || strides.asArrayRef() != ArrayRef<int64_t>{layout.getStrides()[1], 1} ||
        strides[0] < channels || channels <= 0 || width <= 0 || width % n ||
        channels % width || launch.getLaunchTiles() != channels / width ||
        launch.getTile()[2] != k || launch.getExtents()[2] != k ||
        !fits(getLhs(), k) || !fits(getOutput(), n))
      return emitOpError("resident filter pitch or extent exceeds its source or tile");
  }
  if (!resident && input.isF16() && getColumns() > 64 &&
      !hasFreshFilter<FilterSliceOp>(getOperation(), getFilter(), getColumns(),
                                     getDepth(), getRhs()))
    return emitOpError("a multi-bank panel requires an immediately preceding full filter");
  if ((input.isF32() || (input.isF16() &&
                          !cast<MemRefType>(getFilter().getType()).hasStaticShape())) &&
      (getColumns() > 64 || isa_and_nonnull<FilterSliceOp>((*this)->getPrevNode())) &&
      (!hasFreshFilter<FilterSliceOp>(getOperation(), getFilter(), getColumns(),
                                      getDepth(), getRhs()) ||
       !disjointPrivatePanels<LocalViewOp, LocalAllocOp>(
           getOutput(), getLhs(), getRhs(), getRows(), getColumns(), getDepth(),
           Builder(getContext()).getStringAttr("private"))))
    return emitOpError("requires a fresh filter and disjoint private panels");
  if (!hasScheduledMemorySpace(getOutput(), 1) || !element(getOutput()).isF32() ||
      !hasScheduledMemorySpace(getLhs(), 1) ||
      !(resident || hasScheduledMemorySpace(getRhs(), 1) || hasScheduledMemorySpace(getRhs(), 4)) ||
      !hasScheduledMemorySpace(getFilter(), 3) ||
      input != element(getRhs()) || input != element(getFilter()) ||
      !(input.isF16() || input.isBF16() || input.isF32()))
    return emitOpError("requires matching on-chip inputs and an f32 NRAM accumulator");
  if (getRowsAttr().getInt() <= 0 || getColumnsAttr().getInt() <= 0 ||
      getDepthAttr().getInt() <= 0)
    return emitOpError("requires positive panel dimensions");
  return success();
}

LogicalResult Int8PanelContractOp::verify() {
  auto element = [](Value value) {
    return cast<MemRefType>(value.getType()).getElementType();
  };
  if (!hasScheduledMemorySpace(getOutput(), 1) || !element(getOutput()).isInteger(32) ||
      !hasScheduledMemorySpace(getPartial(), 1) || !element(getPartial()).isF32() ||
      !hasScheduledMemorySpace(getLhs(), 1) || !element(getLhs()).isInteger(8) ||
      !(hasScheduledMemorySpace(getRhs(), 1) || hasScheduledMemorySpace(getRhs(), 4)) ||
      !element(getRhs()).isInteger(8) ||
      !hasScheduledMemorySpace(getFilter(), 3) || !element(getFilter()).isInteger(8))
    return emitOpError("requires on-chip byte operands, i32 output and f32 scratch");
  if (getRowsAttr().getInt() <= 0 || getColumnsAttr().getInt() <= 0 ||
      getDepthAttr().getInt() <= 0)
    return emitOpError("requires positive panel dimensions");
  return success();
}

LogicalResult PeriodicScaleOp::verify() {
  for (Value buffer : {getOutput(), getInput(), getScales()})
    if (!hasScheduledMemorySpace(buffer, 1) ||
        !cast<MemRefType>(buffer.getType()).getElementType().isF32())
      return emitOpError("requires private f32 panels");
  auto period = getConstantIntValue(getPeriod());
  if (period && *period <= 0)
    return emitOpError("requires a positive period");
  return success();
}

LogicalResult PanelReduceOp::verify() {
  for (Value buffer : {getOutput(), getScratch(), getInput()})
    if (!hasScheduledMemorySpace(buffer, 1) ||
        !cast<MemRefType>(buffer.getType()).getElementType().isF32())
      return emitOpError("requires f32 NRAM buffers");
  if (getCombine().empty())
    return emitOpError("requires a combiner");
  Block &body = getCombine().front();
  if (body.getNumArguments() != 2 || !llvm::hasSingleElement(body))
    return emitOpError("requires one operation combining two row elements");
  Operation &combiner = body.front();
  if (combiner.getNumOperands() != 2 || combiner.getNumResults() != 1 ||
      combiner.getNumRegions() || !isMemoryEffectFree(&combiner) ||
      !combiner.getResult(0).getType().isF32() ||
      !llvm::is_contained(combiner.getOperands(), body.getArgument(0)) ||
      !llvm::is_contained(combiner.getOperands(), body.getArgument(1)) ||
      !llvm::all_of(body.getArgumentTypes(), [](Type type) { return type.isF32(); }))
    return emitOpError("requires a pure binary f32 combiner");
  return success();
}

LogicalResult PanelMemberFoldOp::verify() {
  if (!hasScheduledMemorySpace(getOutput(), 1) ||
      !cast<MemRefType>(getOutput().getType()).getElementType().isF32())
    return emitOpError("requires an f32 NRAM output");
  if (getTerm().empty() || getTerm().front().getNumArguments() != 4 ||
      !llvm::all_of(getTerm().front().getArguments().take_front(3),
                    [](Value value) { return value.getType().isInteger(64); }) ||
      !getTerm().front().getArgument(3).getType().isF32() ||
      !isa<PanelValueOp>(getTerm().front().getTerminator()))
    return emitOpError("requires a term of row, column, depth and accumulator");
  return success();
}

LogicalResult LocalMapOp::verify() {
  auto localElement = [&](Value value) -> Type {
    if (hasScheduledMemorySpace(value, 1))
      return cast<MemRefType>(value.getType()).getElementType();
    return value.getType().isIntOrIndexOrFloat() ? value.getType() : Type{};
  };
  auto storageType = [&](Type type) -> Type {
    return type && type.isIndex() ? IntegerType::get(getContext(), 64) : type;
  };
  if (!hasScheduledMemorySpace(getOutput(), 1) || getBody().empty())
    return emitOpError("requires an NRAM output and a scalar body");
  if (getScratch() && !hasScheduledMemorySpace(getScratch(), 1))
    return emitOpError("requires NRAM scratch");
  Block &body = getBody().front();
  if (body.empty())
    return emitOpError("requires a scalar body");
  auto yield = dyn_cast_or_null<LocalYieldOp>(body.getTerminator());
  if (!yield || localElement(getOutput()) !=
                    storageType(getElementTypeOrSelf(yield.getValue())))
    return emitOpError("requires one result matching the NRAM output");
  if (body.getNumArguments() != getInputs().size())
    return emitOpError("requires scalar arguments matching the inputs");
  auto compatible = [&](Type type) {
    if (auto vector = dyn_cast<VectorType>(type)) {
      auto lanes = getConstantIntValue(getLanes());
      return vector.getRank() == 1 && !vector.isScalable() && lanes &&
             vector.getDimSize(0) == *lanes;
    }
    if (auto tensor = dyn_cast<RankedTensorType>(type))
      return tensor.getRank() == 1 && tensor.isDynamicDim(0);
    return type.isIntOrIndexOrFloat();
  };
  for (Operation &scalar : body.without_terminator())
    if (scalar.getNumRegions() || !isMemoryEffectFree(&scalar) ||
        !llvm::all_of(scalar.getResultTypes(), compatible) ||
        (llvm::any_of(scalar.getResultTypes(), llvm::IsaPred<ShapedType>) &&
         !scalar.hasTrait<OpTrait::Scalarizable>()))
      return emitOpError("requires pure lane-wise operations");
  for (auto [arg, input] : llvm::zip_equal(body.getArguments(), getInputs()))
    if (!compatible(arg.getType()) ||
        storageType(getElementTypeOrSelf(arg)) != storageType(localElement(input)))
      return emitOpError("input and lane argument types differ");
  if (auto indexed = getIndexedInputsAttr())
    for (int64_t i : indexed.asArrayRef())
      if (i < 0 || uint64_t(i) >= getInputs().size() ||
          !getInputs()[i].getType().isInteger(64))
        return emitOpError("indexed input must refer to an i64 base");
  if (auto divisors = getInputDivisorsAttr()) {
    if (divisors.size() != getInputs().size())
      return emitOpError("input divisors must match input count");
    for (auto [input, divisor] : llvm::zip_equal(getInputs(), divisors.asArrayRef()))
      if (divisor <= 0 || (divisor > 1 && !isa<MemRefType>(input.getType())))
        return emitOpError("a group divisor must address an NRAM input");
  }
  return success();
}

bool hasMatrixLaunch(func::FuncOp fn) {
  return !fn.empty() && !fn.front().empty() &&
         isa<LibraryMatmulOp, MatrixLaunchOp>(fn.front().front());
}

LogicalResult ParticipantSumOp::verify() {
  auto fn = (*this)->getParentOfType<func::FuncOp>();
  auto schedule = dyn_cast_or_null<OwnerScheduleOp>((*this)->getParentOp());
  auto slot = dyn_cast<BlockArgument>(getDestination());
  if (!fn || !schedule || schedule.getCooperative() || schedule.getDispatchSpan() ||
      !llvm::hasSingleElement(schedule.getBody().front().getOps<ParticipantSumOp>()) ||
      !slot || slot.getOwner() != &fn.front() ||
      !getElementTypeOrSelf(slot).isF32())
    return emitOpError("requires a single FP32 publication by the entire worker team");
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot.getArgNumber(), "block.shape");
  if (!shape || shape.asArrayRef() != ArrayRef<int64_t>{1})
    return emitOpError("expected a one-element result view");
  return success();
}

LogicalResult MatrixLaunchOp::verify() {
  auto fn = (*this)->getParentOfType<func::FuncOp>();
  if (!fn || &fn.front().front() != getOperation() ||
      fn.front().getOperations().size() != 2 ||
      !isa<func::ReturnOp>(fn.front().back()) || getTile().size() != 3 ||
      getExtents().size() != 4 || !getParticipants() || getBody().empty())
    return emitOpError("invalid placed matrix launch");
  auto &body = getBody().front();
  auto tasks = body.getOps<ParticipantRangeOp>();
  auto clusters = body.getOps<ClusterRangeOp>();
  if (getCooperative() ? !llvm::hasSingleElement(clusters) || !tasks.empty()
                       : !llvm::hasSingleElement(tasks) || !clusters.empty())
    return emitOpError("participant range does not match the launch geometry");
  return success();
}

LogicalResult LibraryMatmulOp::verify() {
  auto fn = (*this)->getParentOfType<func::FuncOp>();
  if (!fn || !llvm::equal(getArgs(), fn.getArguments()) ||
      &fn.front().front() != getOperation() ||
      fn.front().getOperations().size() != 2 ||
      !isa<func::ReturnOp>(fn.front().back()))
    return emitOpError("requires one library matmul over the function arguments");
  for (auto slot : {getLhsSlot(), getRhsSlot(), getDstSlot()})
    if (slot >= getArgs().size() || !isa<MemRefType>(getArgs()[slot].getType()))
      return emitOpError("matrix argument slot is invalid");
  if (getTile().size() != 3 || getExtents().size() != 4 || getLaunchTiles() == 0 ||
      getBatch() == 0 || getM() == 0 || getN() == 0 || getK() == 0)
    return emitOpError("invalid library matrix geometry");
  return success();
}

void emitLocalYield(OpBuilder &b, Location loc, Value value) {
  auto yield = b.create<LocalYieldOp>(loc, value);
  auto map = cast<LocalMapOp>(yield->getParentOp());
  Block &body = *yield->getBlock();
  // Keep expressions without an upstream shaped form lane-wise.
  if (!llvm::all_of(body.without_terminator(), [](Operation &op) {
        return OpTrait::hasElementwiseMappableTraits(&op);
      }))
    return;
  auto lanes = getConstantIntValue(map.getLanes());
  auto stripType = [&](Type element) -> Type {
    if (lanes && *lanes > 0)
      return VectorType::get({*lanes}, element);
    // MLIR vectors have a fixed shape. A dynamic strip has a ranked tensor
    // shape in the region, without a tensor allocation or a copy.
    return RankedTensorType::get({ShapedType::kDynamic}, element);
  };
  for (BlockArgument arg : body.getArguments())
    arg.setType(stripType(arg.getType()));
  for (Operation &op : body.without_terminator())
    for (OpResult result : op.getResults())
      result.setType(stripType(result.getType()));
}

void emitLocalMap(OpBuilder &b, Operation &source, Value output, Value lanes,
                    bool full, ValueRange inputs, ArrayRef<int64_t> indexed,
                    Value scratch, Value live, ArrayRef<int64_t> inputDivisors) {
  const auto loc = source.getLoc();
  auto apply = b.create<LocalMapOp>(loc, output, lanes, live ? live : lanes,
                                    full ? b.getUnitAttr() : UnitAttr{},
                                    indexed.empty() ? DenseI64ArrayAttr{}
                                                    : b.getDenseI64ArrayAttr(indexed),
                                    inputDivisors.empty() ? DenseI64ArrayAttr{}
                                                          : b.getDenseI64ArrayAttr(inputDivisors),
                                    scratch, inputs);
  OpBuilder::InsertionGuard insertion(b);
  Block *body = b.createBlock(&apply.getBody());
  SmallVector<Value> args;
  // A local predicate occupies a full word in scratch storage. Its
  // scalar SSA type inside the mapped expression remains i1.
  for (auto [i, operand] : llvm::enumerate(source.getOperands())) {
    Type type = getElementTypeOrSelf(operand);
    if (i == 0 && isa<arith::SelectOp>(source) && type.isInteger(1) &&
        getElementTypeOrSelf(inputs.front()).isInteger(32)) {
      auto mask = body->addArgument(b.getI32Type(), loc);
      args.push_back(b.create<arith::TruncIOp>(loc, type, mask));
    } else {
      args.push_back(body->addArgument(type, loc));
    }
  }
  auto *scalar = b.clone(source);
  scalar->setOperands(args);
  scalar->getResult(0).setType(getElementTypeOrSelf(source.getResult(0)));
  llvm::SmallVector<mlir::StringAttr> placement;
  for (auto attr : scalar->getAttrs())
    if (attr.getName().strref().starts_with("dsa."))
      placement.push_back(attr.getName());
  for (auto attr : placement)
    scalar->removeAttr(attr);
  Value mapped = scalar->getResult(0);
  if (isa<arith::CmpFOp>(source) && getElementTypeOrSelf(output).isInteger(32))
    mapped = b.create<arith::ExtSIOp>(loc, b.getI32Type(), mapped);
  else if (isa<arith::CmpFOp>(source) && getElementTypeOrSelf(output).isF32())
    mapped = b.create<arith::UIToFPOp>(loc, b.getF32Type(), mapped);
  emitLocalYield(b, loc, mapped);
}

void emitLocalExpression(OpBuilder &b, ArrayRef<Operation *> expression,
                         ValueRange captures, ValueRange inputs, Value output,
                        Value lanes, ArrayRef<int64_t> indexed, bool full,
                        Value live, Value scratch) {
  Location loc = expression.back()->getLoc();
  auto op = b.create<LocalMapOp>(
      loc, output, lanes, live ? live : lanes, full ? b.getUnitAttr() : UnitAttr{},
      indexed.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(indexed),
      DenseI64ArrayAttr{}, scratch, inputs);
  OpBuilder::InsertionGuard guard(b);
  Block *body = b.createBlock(&op.getBody());
  IRMapping mapping;
  for (Value capture : captures)
    mapping.map(capture, body->addArgument(capture.getType(), loc));
  for (Operation *source : expression)
    b.clone(*source, mapping);
  emitLocalYield(b, loc, mapping.lookup(expression.back()->getResult(0)));
}

void emitPanelReduction(OpBuilder &b, Operation &combiner, Value output,
                        Value scratch, Value input, Value rows, Value pitch,
                        Value live, Value initial, unsigned carryOperand) {
  auto loc = combiner.getLoc();
  auto op = b.create<PanelReduceOp>(loc, output, scratch, input, rows, pitch,
                                   live, initial);
  OpBuilder::InsertionGuard guard(b);
  auto *body = b.createBlock(&op.getCombine());
  IRMapping map;
  for (unsigned index : {carryOperand, 1 - carryOperand}) {
    Value operand = combiner.getOperand(index);
    map.map(operand, body->addArgument(operand.getType(), loc));
  }
  b.clone(combiner, map);
}

void emitPanelMemberFold(OpBuilder &b, Location loc, Value output, Value rows,
                         Value pitch, Value columns, Value depth, bool readInitial,
                         llvm::function_ref<Value(Value, Value, Value, Value)> term) {
  auto op = b.create<PanelMemberFoldOp>(
      loc, output, rows, pitch, columns, depth,
      readInitial ? b.getUnitAttr() : UnitAttr{});
  OpBuilder::InsertionGuard guard(b);
  auto *block = b.createBlock(&op.getTerm());
  for (unsigned i = 0; i < 3; ++i)
    block->addArgument(b.getI64Type(), loc);
  block->addArgument(b.getF32Type(), loc);
  Value value = term(block->getArgument(0), block->getArgument(1),
                     block->getArgument(2), block->getArgument(3));
  b.create<PanelValueOp>(loc, value);
}

void emitPanelContract(OpBuilder &b, Operation &product, Value output, Value lhs,
                       Value rhs, Value filter, int64_t rows, int64_t columns,
                       int64_t depth, bool accumulate, bool guarded,
                       bool preserveSubnormals) {
  auto dot = b.create<PanelContractOp>(
      product.getLoc(), output, lhs, rhs, filter, Value{},
      b.getI64IntegerAttr(rows), b.getI64IntegerAttr(columns),
      b.getI64IntegerAttr(depth), b.getBoolAttr(accumulate),
      guarded ? b.getUnitAttr() : UnitAttr{},
      preserveSubnormals ? b.getUnitAttr() : UnitAttr{});
  if (auto mode = product.getAttr("denormal-fp-math"))
    dot->setAttr("denormal-fp-math", mode);
}

} // namespace intentdsl::dsa
