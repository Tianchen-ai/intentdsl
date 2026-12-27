#include "TaskTypes.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "../legalize/Matrix.h"
#include "../legalize/Ordered.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/Analysis/Contract.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include <algorithm>
#include <climits>

MLIR_DEFINE_EXPLICIT_TYPE_ID(::intentdsl::rvvhost::TaskType)

#include "Dialect.h.inc"
#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

using namespace mlir;

namespace intentdsl::rvvhost {
static bool rowView(Value x) {
  auto t = dyn_cast<TaskType>(x.getType());
  return t && t.getKind() == TaskTypeKind::View && t.getElementType().isF32() &&
         t.getDims().size() == 2 && t.getDims().back() > 0;
}

// Symbol IDs belong to their original argument. Equal sized, strided
// views can have different axis IDs after specialization.
static bool sameRowShape(Value lhs, Value rhs) {
  return rowView(lhs) && rowView(rhs) &&
         cast<TaskType>(lhs.getType()).getDims() == cast<TaskType>(rhs.getType()).getDims();
}

LogicalResult TaskRowSquaredNormOp::verify() {
  if (!rowView(getSource()))
    return emitOpError("expected a matrix of float32 rows");
  return success();
}

LogicalResult TaskRowScaleOp::verify() {
  if (!sameRowShape(getSource(), getDestination()))
    return emitOpError("source and destination require matching float32 row views");
  if (auto w = getWeight()) {
    auto weight = dyn_cast<TaskType>(w.getType());
    auto src = cast<TaskType>(getSource().getType());
    if (!weight || weight.getKind() != TaskTypeKind::View || !weight.getElementType().isF32() ||
        weight.getDims().size() != 1 || weight.getDims().front() != src.getDims().back())
      return emitOpError("incompatible row weights");
  }
  return success();
}

LogicalResult TaskRowExpSumOp::verify() {
  if (!sameRowShape(getSource(), getDestination()) ||
      !arith::bitEnumContainsAll(getFastmath(), arith::FastMathFlags::afn))
    return emitOpError("expected matching float32 rows and explicit approximate exponential permission");
  return success();
}

LogicalResult TaskRecordTransformOp::verify() {
  auto a = dyn_cast<TaskType>(getSource().getType());
  auto b = dyn_cast<TaskType>(getDestination().getType());
  bool encode = isa<kir::Q8KType>(getFormat());
  if (getPreferNegative() && !encode)
    return emitOpError("only Q8_K encoding has an extremum tie rule");
  auto raw = encode ? b : a, floating = encode ? a : b;
  if (!a || !b || a.getKind() != TaskTypeKind::View || b.getKind() != TaskTypeKind::View ||
      (!encode && !isa<kir::Q4KType>(getFormat())) ||
      a.getDims().size() != getIndices().size() + 1 ||
      b.getDims().size() != a.getDims().size() ||
      a.getDims().drop_back() != b.getDims().drop_back() ||
      !raw.getElementType().isInteger(8) || !floating.getElementType().isF32() ||
      raw.getDims().back() != (encode ? kir::Q8KRecord::bytes : kir::Q4KRecord::bytes) ||
      floating.getDims().back() != kir::Q4KRecord::elements)
    return emitOpError("expected two compatible whole-record views");
  return success();
}

template <class LocalProduct>
static LogicalResult verifyRecordProduct(LocalProduct op) {
  auto w = dyn_cast<TaskType>(op.getWeights().getType());
  auto x = dyn_cast<TaskType>(op.getActivations().getType());
  if (!w || !x || w.getKind() != TaskTypeKind::View || x.getKind() != TaskTypeKind::View ||
      w.getDims().size() != 3 || x.getDims().size() != 3 ||
      !w.getElementType().isInteger(8) || !x.getElementType().isInteger(8) ||
      !isa<kir::Q4KType>(op.getLhsFormat()) || !isa<kir::Q8KType>(op.getRhsFormat()) ||
      w.getDims()[2] != kir::Q4KRecord::bytes || x.getDims()[2] != kir::Q8KRecord::bytes ||
      w.getDims()[1] != x.getDims()[1])
    return op.emitOpError("incompatible local packed dot operands");
  return success();
}
LogicalResult TaskRecordProductOp::verify() {
  return verifyRecordProduct(*this);
}
LogicalResult TaskWideningProductsOp::verify() {
  auto a = dyn_cast<TaskType>(getLhs().getType());
  auto b = dyn_cast<TaskType>(getRhs().getType());
  auto seed = dyn_cast<TaskType>(getSeed().getType());
  auto byteMatrix = [](TaskType t) {
    return t && t.getKind() == TaskTypeKind::View && t.getDims().size() == 2 &&
           t.getElementType().isSignlessInteger(8);
  };
  if (!byteMatrix(a) || !byteMatrix(b) || !seed || seed.getKind() != TaskTypeKind::Value ||
      !seed.getElementType().isSignlessInteger(32) || seed.getDims().size() != 1 ||
      seed.getDims()[0] <= 0 || seed.getDims()[0] != b.getDims()[1] ||
      getDepthAttr().getInt() <= 0 || a.getDims()[1] != getDepth() ||
      b.getDims()[0] != getDepth() || !getNumResults() || getRows().size() != getNumResults() ||
      getNumResults() > 4 || llvm::any_of(getResultTypes(), [&](Type t) { return t != seed; }))
    return emitOpError("requires complete signed byte panels and matching i32 result strips");
  auto group = getLmulAttr().getInt();
  if (group != 1 && group != 2 && group != 4)
    return emitOpError("requires a legal widening LMUL");
  auto kernel = (*this)->getParentOfType<TaskKernelOp>();
  if (!kernel || kernel.getBody().empty() || kernel.getBody().front().getNumArguments() < 2 ||
      getLhs() != kernel.getBody().front().getArgument(0) ||
      getRhs() != kernel.getBody().front().getArgument(1))
    return emitOpError("requires the two bound matrix inputs");
  return success();
}

LogicalResult TaskRegisterProductsOp::verify() {
  auto view = [](Value v) -> TaskType {
    auto type = dyn_cast<TaskType>(v.getType());
    if (type && type.getKind() == TaskTypeKind::View &&
        type.getDims().size() == 2 && type.getElementType().isF16())
      return type;
    return {};
  };
  auto x = view(getSource());
  if (!x || getDepth() <= 0 || x.getDims()[1] != getDepth() ||
      getRows().empty() || getRows().size() > 8 || getPanels().empty() ||
      getPanels().size() > 2 ||
      getProducts().size() != getRows().size() * getPanels().size())
    return emitOpError("requires a bounded set of half-precision product views");
  auto packet = dyn_cast<TaskType>(getProducts()[0].getType());
  if (!packet || packet.getKind() != TaskTypeKind::Value ||
      !packet.getElementType().isF32() || packet.getDims().size() != 1 ||
      packet.getDims()[0] <= 0 || packet.getDims()[0] > 32 ||
      !llvm::all_of(getProducts(), [&](Value v) { return v.getType() == packet; }))
    return emitOpError("expected equal FP32 accumulator packets");
  if (getJoinPanels() && (!getWideningFma() || getPanels().size() != 2))
    return emitOpError("joined products require two widening half-precision panels");
  const auto width = packet.getDims()[0];
  if (getStreamRows()) {
    if (getStreamRows() > getRows().size() || getRows().size() % getStreamRows() ||
        !getWideningFma() || !getReassocDot() || getJoinPanels() ||
        (width != 1 && width != 2 && width != 4) ||
        (getLmul() != 1 && getLmul() != 2 && getLmul() != 4))
      return emitOpError("K streams require a full regroupable widening dot tile");
  } else if (getLmul() != 1) {
    return emitOpError("column packets use one FP32 register group");
  }
  for (auto v : getPanels()) {
    auto panel = view(v);
    if (!panel || panel.getDims()[0] != getDepth() ||
        panel.getDims()[1] < width || (getStreamRows() && panel.getDims()[1] != width))
      return emitOpError("inconsistent K extent or packet width");
  }
  return success();
}
LogicalResult TaskExpU10Op::verify() {
  auto type = dyn_cast<TaskType>(getInput().getType());
  if (!type || type.getKind() != TaskTypeKind::Value ||
      !type.getElementType().isF32() || type.getDims().empty() ||
      llvm::any_of(type.getDims(), [](int64_t d) { return d <= 0; }))
    return emitOpError("expected a static nonempty FP32 value tile");
  if (getLmul() != 1 && getLmul() != 2 && getLmul() != 4)
    return emitOpError("expected an exponential LMUL of 1, 2 or 4");
  if ((*this)->getAttr("intent.implementation") !=
      StringAttr::get(getContext(), "exits/rvv::exp-u10"))
    return emitOpError("missing RVV exponential implementation");
  return success();
}
LogicalResult TaskRecordTileOp::verify() {
  if ((getColumns().size() != 4 && getColumns().size() != 1) ||
      getProducts().size() != getColumns().size())
    return emitOpError("a single or four-column tile requires one output per column");
  return verifyRecordProduct(*this);
}
LogicalResult TaskPanelMatmulOp::verify() {
  auto valid = [](Value p, int64_t rows, int64_t cols) {
    auto a = p.getDefiningOp<TaskLocalAllocOp>();
    auto type = dyn_cast<TaskType>(p.getType());
    return a && type && type.getKind() == TaskTypeKind::Pointer &&
           type.getElementType().isF32() &&
           rows > 0 && cols > 0 && a.getElementsAttr().getInt() / rows >= cols;
  };
  if (!valid(getLhs(), getM(), getK()) || !valid(getRhs(), getK(), getN()) ||
      !valid(getDst(), getM(), getN()) || getDst() == getLhs() || getDst() == getRhs())
    return emitOpError("expected distinct output and bounded private f32 panels");
  if (auto scale = getRowScale())
    if (!getAccumulate() || scale == getDst() || !valid(scale, getM(), 1))
      return emitOpError("row scale requires a separate FP32 row vector and a live destination");
  if ((getLmul() != 1 && getLmul() != 2 && getLmul() != 4) ||
      (getRows() != 1 && getRows() != 2 && getRows() != 4) ||
      getM() % getRows())
    return emitOpError("invalid register grouping for private panels");
  return success();
}
} // namespace intentdsl::rvvhost

namespace {
struct RVVTaskContractModel
    : public intentdsl::compiler::ContractOpInterface::ExternalModel<
          RVVTaskContractModel, intentdsl::rvvhost::TaskContractOp> {
  Type getAccumulatorType(Operation *op) const {
    auto acc = op->getAttrOfType<TypeAttr>("acc_type");
    if (!acc)
      return {};
    Type t = acc.getValue();
    if (t.isF32())
      return t;
    if (auto it = dyn_cast<IntegerType>(t); it && it.getWidth() == 32)
      return IntegerType::get(op->getContext(), 32);
    return {};
  }
  LogicalResult verifyShapeAndTypes(Operation *op) const {
    if (op->getNumOperands() != 2 || op->getNumResults() != 1)
      return failure();
    auto kind = op->getAttrOfType<StringAttr>("kind");
    auto acc = op->getAttrOfType<TypeAttr>("acc_type");
    if (!kind || !acc)
      return failure();
    return success(kind.getValue() == "outer_contract" ||
                   kind.getValue() == "contract");
  }
};

struct HostDefI64RangeModel
    : public InferIntRangeInterface::ExternalModel<
          HostDefI64RangeModel, intentdsl::rvvhost::HostDefI64Op> {
  void inferResultRanges(Operation *op, ArrayRef<ConstantIntRanges> argRanges,
                         SetIntRangeFn setResultRanges) const {
    intrange::detail::defaultInferResultRangesFromOptional(
        cast<InferIntRangeInterface>(op), argRanges, setResultRanges);
  }
  void inferResultRangesFromOptional(Operation *op,
                                     ArrayRef<IntegerValueRange>,
                                     SetIntLatticeFn setResultRanges) const {
    auto mb = op->getAttrOfType<IntegerAttr>("max_bound");
    if (!mb || mb.getInt() < 0) {
      setResultRanges(op->getResult(0), ConstantIntRanges::maxRange(64));
      return;
    }
    APInt loVal(64, 0, /*isSigned=*/true);
    APInt hiVal(64, uint64_t(mb.getInt()), /*isSigned=*/true);
    setResultRanges(op->getResult(0),
                    ConstantIntRanges(loVal, hiVal, loVal, hiVal));
  }
};

struct RVVTaskForLoopModel
    : intentdsl::cpu::address::SteppedLoop<RVVTaskForLoopModel, intentdsl::rvvhost::TaskForOp> {
  OperandRange getInits(Operation *op) const {
    return cast<intentdsl::rvvhost::TaskForOp>(op).getInits();
  }
  Block::BlockArgListType getRegionIterArgs(Operation *op) const {
    if (op->getRegion(0).empty() ||
        op->getRegion(0).front().getNumArguments() < 1)
      return {};
    return op->getRegion(0).front().getArguments().drop_front(1);
  }
  std::optional<MutableArrayRef<OpOperand>>
  getYieldedValuesMutable(Operation *op) const {
    if (op->getRegion(0).empty() || op->getRegion(0).front().empty())
      return std::nullopt;
    Operation *term = op->getRegion(0).front().getTerminator();
    if (!term || term->getName().getStringRef() != "rvv_host.task_yield")
      return std::nullopt;
    return term->getOpOperands();
  }
};

template <typename ConcreteOp>
struct RVVSteppedBoundsModel
    : public intentdsl::compiler::IndexedRegionOpInterface::ExternalModel<
          RVVSteppedBoundsModel<ConcreteOp>, ConcreteOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   intentdsl::compiler::RegionIndexBounds &out) const {
    if (op->getNumRegions() == 0 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front() ||
        arg.getArgNumber() != 0 || op->getNumOperands() < 3)
      return failure();
    out = intentdsl::compiler::RegionIndexBounds{};
    out.dynamicLower = op->getOperand(0);
    out.dynamicUpperExclusive = op->getOperand(1);
    out.dynamicStep = op->getOperand(2);
    return success();
  }
};

struct RVVTaskSubviewTiledAccessModel
    : public intentdsl::compiler::TiledAccessOpInterface::ExternalModel<
          RVVTaskSubviewTiledAccessModel, intentdsl::rvvhost::TaskSubviewOp> {
  LogicalResult
  getAccessedAxes(Operation *op,
                  SmallVectorImpl<intentdsl::compiler::AccessAxis> &axes) const {
    if (op->getNumOperands() < 2)
      return failure();
    auto tileAttr = op->getAttrOfType<IntegerAttr>("static_extent");
    auto extAttr = op->getAttrOfType<IntegerAttr>("container_extent");
    if (!tileAttr || tileAttr.getInt() <= 0 || !extAttr || extAttr.getInt() <= 0)
      return failure();
    intentdsl::compiler::AccessAxis ax;
    ax.container = op->getOperand(0);
    ax.containerDim = 0;
    ax.staticExtent = extAttr.getInt();
    ax.coord = op->getOperand(1);
    ax.tileSize = tileAttr.getInt();
    ax.step = 1;
    axes.push_back(ax);
    return success();
  }
};

struct RVVAddressLinearModel
    : public intentdsl::compiler::AddressOpInterface::ExternalModel<
          RVVAddressLinearModel, intentdsl::rvvhost::AddressOp> {
  LogicalResult
  getLinearAddress(Operation *op,
                   intentdsl::compiler::LinearAddressDescriptor &out) const {
    auto strides = op->getAttrOfType<DenseI64ArrayAttr>("strides");
    auto indices = op->getOperands();
    if (!strides || strides.size() != indices.size())
      return failure();
    out = intentdsl::compiler::LinearAddressDescriptor{};
    out.coordinates.assign(indices.begin(), indices.end());
    out.staticStrides.assign(strides.asArrayRef().begin(),
                             strides.asArrayRef().end());
    out.constantOffset = 0;
    return success();
  }
};
} // namespace

void intentdsl::rvvhost::RVVHostDialect::initialize() {
  addTypes<intentdsl::rvvhost::TaskType>();
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  MLIRContext *ctx = getContext();
  TaskContractOp::attachInterface<RVVTaskContractModel>(*ctx);
  using namespace intentdsl::cpu::address;
  attachRegionBranches<MatrixProgramOp, OwnerProgramOp, TaskKernelOp, TaskScanOp,
                       TaskForOp, TaskIfOp, HostFnOp, HostOwnerFnOp, HostIfOp,
                       HostOmpParallelOp, HostOmpForOp, HostForOp, HostWhileOp>(*ctx);
  TaskForOp::attachInterface<RVVTaskForLoopModel, RVVSteppedBoundsModel<TaskForOp>,
                             SteppedRange<TaskForOp>>(*ctx);
  TaskSubviewOp::attachInterface<RVVTaskSubviewTiledAccessModel>(*ctx);
  AddressOp::attachInterface<RVVAddressLinearModel>(*ctx);
  HostOmpForOp::attachInterface<RVVSteppedBoundsModel<HostOmpForOp>,
                                SteppedRange<HostOmpForOp>>(*ctx);
  HostForOp::attachInterface<RVVSteppedBoundsModel<HostForOp>, SteppedRange<HostForOp>>(*ctx);
  HostDefI64Op::attachInterface<HostDefI64RangeModel>(*ctx);
}

mlir::Type intentdsl::rvvhost::RVVHostDialect::parseType(
    mlir::DialectAsmParser &parser) const {
  StringRef spelling;
  if (parser.parseKeyword("type") || parser.parseLess() || parser.parseKeyword(&spelling))
    return {};
  if (spelling == "domain") {
    if (parser.parseGreater())
      return {};
    return TaskType::getRootDomain(getContext());
  }
  Type element;
  if (parser.parseComma() || parser.parseType(element))
    return {};
  if (!isa<IntegerType, IndexType>(element) && !element.isF16() && !element.isBF16() &&
      !element.isF32() && !element.isF64()) {
    parser.emitError(parser.getNameLoc(), "expected an RVV scalar element type");
    return {};
  }
  if (spelling == "pointer") {
    if (parser.parseGreater())
      return {};
    return TaskType::getPointer(getContext(), element);
  }
  if (spelling != "value" && spelling != "view" && spelling != "slice") {
    parser.emitError(parser.getNameLoc(), "unknown RVV task type ") << spelling;
    return {};
  }
  auto list = [&](SmallVectorImpl<int64_t> &values) {
    return parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&]() -> ParseResult {
      int64_t n;
      if (parser.parseInteger(n))
        return failure();
      values.push_back(n);
      return success();
    });
  };
  SmallVector<int64_t> dims, axes;
  if (parser.parseComma() || list(dims) || parser.parseComma() || list(axes) ||
      parser.parseGreater())
    return {};
  // Negative extents refer to runtime dimension symbols. Do not normalize
  // the original axis identities when round-tripping a slice.
  if (dims.size() != axes.size() || llvm::is_contained(dims, INT64_MIN)) {
    parser.emitError(parser.getNameLoc(), "invalid RVV task dimensions or axes");
    return {};
  }
  auto kind = spelling == "value" ? TaskTypeKind::Value :
              spelling == "view" ? TaskTypeKind::View : TaskTypeKind::Slice;
  return TaskType::get(getContext(), kind, element, dims, axes);
}

void intentdsl::rvvhost::RVVHostDialect::printType(
    mlir::Type type, mlir::DialectAsmPrinter &printer) const {
  if (auto wt = llvm::dyn_cast<intentdsl::rvvhost::TaskType>(type)) {
    printer << "type<";
    switch (wt.getKind()) {
    case TaskTypeKind::Value:
      printer << "value," << wt.getElementType() << ",["
              << joinI64List(wt.getDims()) << "],[" << joinI64List(wt.getAxes())
              << "]";
      break;
    case TaskTypeKind::View:
      printer << "view," << wt.getElementType() << ",["
              << joinI64List(wt.getDims()) << "],[" << joinI64List(wt.getAxes())
              << "]";
      break;
    case TaskTypeKind::Slice:
      printer << "slice," << wt.getElementType() << ",["
              << joinI64List(wt.getDims()) << "],[" << joinI64List(wt.getAxes())
              << "]";
      break;
    case TaskTypeKind::Pointer:
      printer << "pointer," << wt.getElementType();
      break;
    case TaskTypeKind::Domain:
      printer << "domain";
      break;
    }
    printer << ">";
    return;
  }
  llvm_unreachable("unknown rvv_host type");
}

namespace intentdsl::rvv_pipeline {
LogicalResult verifyRVVMatrix(intentdsl::rvvhost::MatrixProgramOp,
                               const intentdsl::compiler::TargetProfile &,
                               bool);
void publishRVVMatrixABI(OpPassManager &);
LogicalResult lowerHostOrigins(func::FuncOp);

void dialect(DialectRegistry &r) {
  r.insert<intentdsl::rvvhost::RVVHostDialect, arith::ArithDialect,
           math::MathDialect>();
}

namespace {
struct Lower : PassWrapper<Lower, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lower)
  std::string phase;
  intentdsl::CallFacts facts;
  RecordFields record;
  const intentdsl::compiler::TargetProfile &profile;
  Lower(StringRef p, const intentdsl::CallFacts &f, const RecordFields &r,
        const intentdsl::compiler::TargetProfile &target)
      : phase(p.str()), facts(f), record(r), profile(target) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::rvvhost::RVVHostDialect, arith::ArithDialect,
                    intentdsl::cpu::CpuDialect, math::MathDialect,
                    scf::SCFDialect>();
  }

  void runOnOperation() final {
    ModuleOp m = getOperation();
    auto f = *m.getOps<func::FuncOp>().begin();
    if (!f.empty() && !f.front().empty() &&
        isa<intentdsl::rvvhost::MatrixProgramOp,
            intentdsl::rvvhost::OwnerProgramOp>(f.front().front()))
      return;
    if (phase == "legal") {
      if (intentdsl::cpu::ownerTask(f) &&
          failed(bindRVVMemberStores(f.front().front(), record.grouped, true)))
        signalPassFailure();
      return;
    }
    if (phase != "realized")
      return;

    if (intentdsl::cpu::matrixTask(f)) {
      auto *machine = profile.services.get<intentdsl::cpu::MatrixMachine>();
      if (failed(intentdsl::cpu::bindMatrixExecutable(f, machine)) || failed(lowerHostOrigins(f)))
        signalPassFailure();
    } else if (intentdsl::cpu::ownerTask(f)) {
      return;
    } else {
      f.emitError("expected an owner or matrix task for RVV");
      return signalPassFailure();
    }
  }
};

struct PublishRVVOrderedABI
    : PassWrapper<PublishRVVOrderedABI, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PublishRVVOrderedABI)
  void runOnOperation() final {
    ModuleOp m = getOperation();
    if (!hasRVVOwnerProgram(m))
      return;
    auto fn = *m.getOps<func::FuncOp>().begin();
    auto &prog = fn.front().front();
    OpBuilder b(m.getContext());
    fn->setAttr("rvv_host.entry", b.getStringAttr("intent_entry"));
    llvm::SmallVector<char> buf;
    llvm::raw_svector_ostream os(buf);
    llvm::Error err = describeRVVOrderedPackage(fn, prog, os);
    if (err) {
      m.emitError() << llvm::toString(std::move(err));
      signalPassFailure();
      return;
    }
    m->setAttr("rvv_host.package",
               b.getStringAttr(StringRef(buf.data(), buf.size())));
  }
};
} // namespace

void lower(OpPassManager &pm, StringRef phase,
           const intentdsl::CallFacts &facts, const RecordFields &record,
           const intentdsl::compiler::TargetProfile &profile) {
  pm.addPass(std::make_unique<Lower>(phase, facts, record, profile));
  // The host projection clones the loop bounds of sibling workshares.
  // Unify equal constants after splitting the regions, including at restart.
  if (phase == "callable")
    pm.addPass(mlir::createCSEPass());
}

void publishRVVABI(OpPassManager &pm) {
  publishRVVMatrixABI(pm);
  pm.addPass(std::make_unique<PublishRVVOrderedABI>());
}

LogicalResult verifyHost(ModuleOp m, const intentdsl::compiler::TargetProfile &p,
                         StringRef phase) {
  bool callable = (phase == "callable");
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto programs = fn.getOps<intentdsl::rvvhost::MatrixProgramOp>();
  if (!programs.empty()) {
    if (phase == "legal")
      return m.emitError("unexpected rvv_host.matrix_program at rvv@legal");
    return verifyRVVMatrix(*programs.begin(), p, callable);
  }
  if (hasRVVOwnerProgram(m)) {
    if (phase == "legal")
      return m.emitError("unexpected rvv_host.owner_program at rvv@legal");
    auto *machine = p.services.get<cpu::RowMachine>();
    if (m.walk([&](rvvhost::TaskPanelMatmulOp panel) {
          if (!machine || !machine->panelRegisterGroup ||
              panel.getLmulAttr().getInt() > machine->panelRegisterGroup) {
            panel.emitError("panel LMUL exceeds the available register budget");
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        }).wasInterrupted())
      return failure();
    return verifyRVVOrdered(m, p, callable);
  }
  if (phase != "legal")
    return m.emitError("unlowered CPU task past rvv@legal");

  if (failed(intentdsl::cpu::verifyTask(m, p, "private-values")))
    return failure();
  if (intentdsl::cpu::ownerTask(fn)) {
    if (failed(bindRVVMemberStores(fn.front().front(),
                                    p.services.get<RecordFields>()->grouped,
                                    false)))
      return failure();
  }
  return success();
}
} // namespace intentdsl::rvv_pipeline
