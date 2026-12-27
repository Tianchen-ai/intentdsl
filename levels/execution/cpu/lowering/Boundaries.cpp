#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnPackets.h"
#include "intentdsl/levels/structured/shared/ir/ProjectedSegments.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
using namespace intentdsl::compiler;
using namespace mlir;
namespace intentdsl::cpu {
Operation *retainRecordMerge(OpBuilder &, Location, ValueRange, ValueRange);
void addRecordReductions(OpPassManager &, const RowMachine &, const TargetProfile &);
bool vectorizeSegmentProducts(OrderedOwnerSpace, const RowMachine &, bool);
void addCarryVectors(OpPassManager &, int64_t, bool);
void addPrivateCopies(OpPassManager &, const RowMachine &);
void addPrivateSweeps(OpPassManager &, const RowMachine &);
void addPanelScanProducts(OpPassManager &, const compiler::TargetProfile &);
llvm::Error addDecodedPanels(OpPassManager &, const compiler::TargetProfile &);
void addCarryOwners(OpPassManager &, const compiler::TargetProfile &);
void addIntervalOwners(OpPassManager &, const CallFacts *, const RowMachine *, bool);
void addOwnerCanonicalizePass(OpPassManager &);
void materializeMemberProjection(OpPassManager &, const TargetProfile &);
void addTaskInvariantValuesPass(OpPassManager &, const TargetProfile &);
void addRowDestinationPass(OpPassManager &, const TargetProfile &);
void addGrowingPrefixPattern(RewritePatternSet &, const TargetProfile &);
void addMuxedCarryBufferizePattern(RewritePatternSet &, const TargetProfile &);
void addGuardedReplayRanges(OpPassManager &, const TargetProfile &);
void addInvariantRowsPass(OpPassManager &, const CallFacts *, const RowMachine *);
void addFoldInterchangePass(OpPassManager &, const CallFacts *, const RowMachine *);
void addOnlineContractions(OpPassManager &, const TargetProfile &);
void addRegisterStripFolds(OpPassManager &, const TargetProfile &);
void addProjectedProducts(OpPassManager &, const TargetProfile &);
void addOrderedMaps(OpPassManager &, const CallFacts *, const RowMachine *);
void addIndexedCarryUnroll(RewritePatternSet &, const TargetProfile &);
LogicalResult verifyTask(ModuleOp m, const TargetProfile &profile,
                         StringRef storage) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("expected one host");
  auto fn = *funcs.begin();
  if (ownerTask(fn))
    return storage == "pending" ? verifyOwnerTask(fn, profile, storage)
                                : verifyOwnerBuffers(fn, profile, storage);
  if (matrixTask(fn))
    return storage == "pending" ? verifyMatrixTask(fn, profile, storage)
                                : verifyMatrixBuffers(fn, profile, storage);
  return fn.emitError("expected an owner or matrix task");
}
llvm::Error realizeLocalValues(Operation *op, Attribute value,
                               const TargetProfile &profile, RewriterBase &rw,
                               StringRef realization) {
  if (value != rw.getStringAttr("private-values"))
    return llvm::createStringError("unsupported storage contract");
  if (op->getName().getStringRef() == "cpu.matrix_task")
    return materializeMatrixBuffers(op->getParentOfType<func::FuncOp>(), rw,
                                    realization);
  if (op->getName().getStringRef() == "cpu.owner_task")
    return materializeOwnerBuffers(op->getParentOfType<func::FuncOp>(), rw,
                                   profile, realization);
  return llvm::createStringError("expected owner or matrix storage");
}
} // namespace intentdsl::cpu
namespace intentdsl::cpu {
void addMappedSumPattern(mlir::RewritePatternSet &, const compiler::TargetProfile &);
void addMemberVectorPattern(mlir::RewritePatternSet &,
                            const intentdsl::compiler::TargetProfile &);
}

namespace intentdsl::cpu_pipeline {
DialectGate registerPanelFormation(Pipeline &);
DialectGate registerOwnerFormation(Pipeline &);
void lowerSparseRows(OpPassManager &, const intentdsl::CallFacts *);
void markSharedInputs(OpPassManager &);
void lowerPairedContractions(OpPassManager &, const TargetProfile &);
void vectorizeProjections(OpPassManager &, const TargetProfile &);
void addPackedRecords(OpPassManager &, const intentdsl::CallFacts *);
LogicalResult lowerScalarSparseRows(func::FuncOp, const intentdsl::CallFacts *);
namespace {
bool mapIs(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == "kir.map" &&
         op->getAttrOfType<StringAttr>("opcode") == name;
}

bool zeroLiteral(Value v) {
  auto *op = v.getDefiningOp();
  auto attr = op && op->getName().getStringRef() == "kir.constant"
                  ? op->getAttrOfType<FloatAttr>("value")
                  : FloatAttr{};
  return attr && attr.getValue().isZero();
}

// Inspect tensor users while every observation of this weight is still
// visible. Its FP32 consumers must be sums, and its narrowed consumers must be
// contraction operands. Exporting the weight rules out the approximation.
bool isReducedWeight(Value weight) {
  if (weight.hasOneUse()) {
    auto *mask = *weight.getUsers().begin();
    if (mapIs(mask, "select") &&
        ((mask->getOperand(1) == weight && zeroLiteral(mask->getOperand(2))) ||
         (mask->getOperand(2) == weight && zeroLiteral(mask->getOperand(1)))))
      weight = mask->getResult(0);
  }
  bool dot = false, sum = false;
  for (OpOperand &use : weight.getUses()) {
    auto *op = use.getOwner();
    if (use.getOperandNumber() != 0)
      return false;
    if (op->getName().getStringRef() == "kir.reduce") {
      auto &body = op->getRegion(0).front();
      auto *combine = body.back().getOperand(0).getDefiningOp();
      // Only the yielded value matters in a verified pure combine region.
      if (!zeroLiteral(op->getOperand(1)) || !mapIs(combine, "add") ||
          !(llvm::equal(combine->getOperands(), body.getArguments()) ||
            llvm::equal(llvm::reverse(combine->getOperands()), body.getArguments())))
        return false;
      sum = true;
    } else if (mapIs(op, "cast") && !op->hasAttr("saturate") &&
               (getElementTypeOrSelf(op->getResult(0)).isBF16() ||
                getElementTypeOrSelf(op->getResult(0)).isF16()) &&
               !op->use_empty() &&
               llvm::all_of(op->getUsers(), [](Operation *u) {
                 return u->getName().getStringRef() == "kir.tensor_contract";
               })) {
      dot = true;
    } else {
      return false;
    }
  }
  return dot && sum;
}

struct SelectWeightExp : PassWrapper<SelectWeightExp, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectWeightExp)
  NumericalOptions numerical;
  explicit SelectWeightExp(const NumericalOptions &opts) : numerical(opts) {}
  void runOnOperation() final {
    ModuleOp m = getOperation();
    m.walk([&](Operation *op) {
      StringRef name = op->getName().getStringRef();
      if (name == "math.exp" || name == "math.exp2" || mapIs(op, "exp2")) {
        if (!op->hasAttr("kir.exp_accuracy") &&
            hasFastMath(op, arith::FastMathFlags::afn) &&
            allowsOutputSubnormalFlush(op, numerical)) {
          if (auto fn = op->getParentOfType<func::FuncOp>())
            fn->setAttr("cpu.weight_exp_enabled",
                        UnitAttr::get(&getContext()));
        }
        return;
      }
      if (!mapIs(op, "exp"))
        return;
      op->removeAttr("cpu.weight_exp");
      if (!getElementTypeOrSelf(op->getResult(0)).isF32() ||
          op->hasAttr("kir.exp_accuracy") ||
          !hasFastMath(op, arith::FastMathFlags::afn) ||
          !allowsOutputSubnormalFlush(op, numerical) ||
          !isReducedWeight(op->getResult(0)))
        return;
      op->setAttr("cpu.weight_exp", StringAttr::get(&getContext(), "fexp_u20"));
    });
  }
};

// The tensor use proof is shared by each scalar evaluation (including a
// rematerialized one). Expand at scalar width so the polynomial introduces no
// new tensor traversals or broadcast shape computations.
struct ExpandWeightExp : PassWrapper<ExpandWeightExp, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandWeightExp)
  NumericalOptions numerical;
  explicit ExpandWeightExp(const NumericalOptions &opts) : numerical(opts) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect>();
  }
  void runOnOperation() final {
    getOperation().walk([&](Operation *op) {
      auto impl = op->getAttrOfType<StringAttr>("cpu.weight_exp");
      bool base2 = mapIs(op, "exp2") || isa<math::Exp2Op>(op);
      bool natural = mapIs(op, "exp") || isa<math::ExpOp>(op);
      if ((!base2 && !natural) || op->getNumResults() != 1 ||
          !op->getResult(0).getType().isF32() || !impl || impl != "fexp_u20" ||
          !hasFastMath(op, arith::FastMathFlags::afn) ||
          !allowsOutputSubnormalFlush(op, numerical))
        return;
      OpBuilder b(op);
      auto loc = op->getLoc();
      auto contract = arith::FastMathFlagsAttr::get(
          b.getContext(), arith::FastMathFlags::contract);
      auto lit = [&](float n) -> Value {
        return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(n));
      };
      auto bin = [&](StringRef kind, Value x, Value y) -> Value {
        if (kind == "mul")
          return b.create<arith::MulFOp>(loc, x, y);
        return b.create<arith::SubFOp>(loc, x, y);
      };
      auto fma = [&](Value x, Value y, Value z) -> Value {
        Value prod = b.create<arith::MulFOp>(loc, x, y, contract);
        return b.create<arith::AddFOp>(loc, prod, z, contract);
      };
      auto cmp = [&](StringRef kind, Value x, Value y) -> Value {
        arith::CmpFPredicate pred =
            kind == "lt" ? arith::CmpFPredicate::OLT
                         : (kind == "gt" ? arith::CmpFPredicate::OGT
                                         : arith::CmpFPredicate::OGE);
        return b.create<arith::CmpFOp>(loc, pred, x, y);
      };
      auto sel = [&](Value p, Value x, Value y) -> Value {
        return b.create<arith::SelectOp>(loc, p, x, y);
      };
      auto convert = [&](Value x, StringRef kind) -> Value {
        if (kind == "bitcast")
          return b.create<arith::BitcastOp>(loc, b.getF32Type(), x);
        // fptosi is undefined outside the signed range. Discard exceptional
        // polynomial inputs before conversion, even on an eager SIMD backend.
        Value usable = b.create<arith::AndIOp>(
            loc, cmp("ge", x, lit(-0x1p31f)), cmp("lt", x, lit(0x1p31f)));
        return b.create<arith::FPToSIOp>(loc, b.getI32Type(),
                                         sel(usable, x, lit(0)));
      };
      Value result = intentdsl::cpu::reducedWeightExp(
          op->getOperand(0), lit, bin, fma, cmp, sel,
          [&](Value v) -> Value { return b.create<math::FloorOp>(loc, v); },
          convert,
          [&](Value v) -> Value {
            return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, v,
                                           v);
          },
          base2);
      result.getDefiningOp()->setAttr("cpu.weight_exp",
                                      op->getAttr("cpu.weight_exp"));
      op->getResult(0).replaceAllUsesWith(result);
      op->erase();
    });
  }
};
} // namespace
struct InterleaveColumns : PassWrapper<InterleaveColumns, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InterleaveColumns)
  const intentdsl::CallFacts *facts;
  const intentdsl::cpu::RowMachine *machine;
  bool products;
  explicit InterleaveColumns(const TargetProfile &p, bool products = false)
      : facts(p.services.get<intentdsl::CallFacts>()),
        machine(p.services.get<intentdsl::cpu::RowMachine>()), products(products) {}
  void runOnOperation() final {
    if (!facts || !machine || machine->ownerRegisters < 8) return;
    getOperation().walk([&](intentdsl::cpu::OrderedOwnerSpace space) {
      if (products) {
        intentdsl::cpu::vectorizeSegmentProducts(space, *machine, !facts->segmentWidth);
        return;
      }
      auto packets = machine->ownerRegisters / 4;
      intentdsl::cpu::interleaveColumns(space.getBody().front(), *facts,
                                        machine->vectorBits / 32, packets);
    });
  }
};

struct ScheduleVectorLoops
    : PassWrapper<ScheduleVectorLoops, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScheduleVectorLoops)
  explicit ScheduleVectorLoops(const intentdsl::cpu::MatrixMachine *matrix)
      : matrix(matrix) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::cpu::CpuDialect, scf::SCFDialect,
                    bufferization::BufferizationDialect, emitc::EmitCDialect, LLVM::LLVMDialect, vector::VectorDialect>();
  }
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (intentdsl::cpu::ownerTask(fn))
        intentdsl::cpu::lowerColumnPartition(fn);
      intentdsl::cpu::schedulePanelMaps(fn);
      if (failed(intentdsl::cpu::materializeMatrixSchedule(fn, matrix))) {
        signalPassFailure();
        return;
      }
      fn.walk([](Operation *op) { op->removeAttr("cpu.weight_exp"); });
    }
  }
  const intentdsl::cpu::MatrixMachine *matrix;
};
struct Construct : PassWrapper<Construct, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Construct)
  bool tasks;
  const intentdsl::CallFacts *facts;
  Construct(bool tasks, const intentdsl::CallFacts *facts) : tasks(tasks), facts(facts) {}
  // A nonempty set of weights centered at its own maximum contains exp(0)
  // or a NaN if that subtraction is exceptional. Its IEEE sum cannot be
  // zero. Limit the proof to identical inclusive prefixes containing lane 0.
  void simplifyNonemptyMass(Operation &space) {
    auto rep = intentdsl::cpu::repeatedScore(space);
    if (!rep || rep->second.getNumResults() < 1 ||
        !matchPattern(rep->first.getLowerBound(), m_Zero()) ||
        !matchPattern(rep->second.getInitArgs()[0], m_PosZeroFloat()))
      return;
    APInt end;
    if (!matchPattern(rep->first.getUpperBound(), m_ConstantInt(&end)) ||
        !end.isStrictlyPositive())
      return;
    auto peak = rep->first.getBody()
                    ->getTerminator()
                    ->getOperand(0)
                    .getDefiningOp<arith::MaxNumFOp>();
    auto add = rep->second.getBody()
                   ->getTerminator()
                   ->getOperand(0)
                   .getDefiningOp<arith::AddFOp>();
    APFloat init(0.f);
    if (!peak || !add ||
        !matchPattern(rep->first.getInitArgs()[0], m_ConstantFloat(&init)) ||
        !init.isNegInfinity() ||
        peak.getLhs() != rep->first.getRegionIterArgs()[0] ||
        add.getLhs() != rep->second.getRegionIterArgs()[0])
      return;
    auto a = peak.getRhs().getDefiningOp<arith::SelectOp>();
    auto b = add.getRhs().getDefiningOp<arith::SelectOp>();
    if (!a || !b || a.getTrueValue() != rep->record->getResult(0) ||
        !matchPattern(a.getFalseValue(), m_ConstantFloat(&init)) ||
        !init.isNegInfinity() ||
        !matchPattern(b.getFalseValue(), m_PosZeroFloat()))
      return;
    auto bound = [&](Value cond, scf::ForOp loop) -> Value {
      auto cmp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmp)
        return {};
      if (cmp.getPredicate() == arith::CmpIPredicate::sle &&
          cmp.getLhs() == loop.getInductionVar())
        return cmp.getRhs();
      if (cmp.getPredicate() == arith::CmpIPredicate::sge &&
          cmp.getRhs() == loop.getInductionVar())
        return cmp.getLhs();
      return {};
    };
    struct Interval {
      Value inclusive, exclusive;
    };
    auto interval = [&](Value pred, scf::ForOp loop) -> Interval {
      if (Value hi = bound(pred, loop))
        return {hi, {}};
      auto both = pred.getDefiningOp<arith::AndIOp>();
      if (!both)
        return {};
      for (unsigned i : {0u, 1u}) {
        Value hi = bound(both->getOperand(i), loop);
        auto lo = both->getOperand(1 - i).getDefiningOp<arith::CmpIOp>();
        if (hi && lo && lo.getLhs() == loop.getInductionVar() &&
            lo.getPredicate() == arith::CmpIPredicate::sgt)
          return {hi, lo.getRhs()};
      }
      return {};
    };
    auto first = interval(a.getCondition(), rep->first);
    auto second = interval(b.getCondition(), rep->second);
    Value limit = first.inclusive;
    if (!limit || limit != second.inclusive || first.exclusive != second.exclusive)
      return;
    auto owner = dyn_cast<BlockArgument>(limit);
    APInt c;
    if (!(owner && owner.getOwner() == &space.getRegion(0).front()) &&
        !(matchPattern(limit, m_ConstantInt(&c)) && !c.isNegative()))
      return;
    Value window;
    if (first.exclusive) {
      // If the row itself is in [0,K), the intersection
      // (row-window,row] contains a key exactly when window is positive.
      auto sub = first.exclusive.getDefiningOp<arith::SubIOp>();
      if (!sub || sub.getLhs() != limit || !owner || !facts)
        return;
      auto *cast = sub.getRhs().getDefiningOp();
      if (!cast || !(mapIs(cast, "cast") || isa<arith::IndexCastOp>(cast)) ||
          !cast->getOperand(0).getType().isSignlessInteger(32))
        return;
      auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
      unsigned i = owner.getArgNumber();
      auto *shape = facts->shapeOf(space.getOperand(i));
      if (!axes || !shape || axes[i] < 0 || size_t(axes[i]) >= shape->size())
        return;
      auto rows = (*shape)[axes[i]].getAsInteger();
      if (!rows || *rows < 0 || *rows > end.getSExtValue() ||
          *rows > INT64_MAX - int64_t(INT32_MAX))
        return;
      window = cast->getOperand(0);
    }
    auto *exp = b.getTrueValue().getDefiningOp();
    if (!exp || (exp->getName().getStringRef() != "math.exp" &&
                 exp->getName().getStringRef() != "math.exp2"))
      return;
    auto centered = [&](Value v) {
      auto sub = v.getDefiningOp<arith::SubFOp>();
      return sub && sub.getLhs() == rep->replay->getResult(0) &&
             sub.getRhs() == rep->first.getResult(0);
    };
    Value x = exp->getOperand(0);
    auto scale = x.getDefiningOp<arith::MulFOp>();
    if (!centered(x) &&
        !(scale && (centered(scale.getLhs()) || centered(scale.getRhs()))))
      return;
    for (auto *use :
         llvm::make_early_inc_range(rep->second.getResult(0).getUsers())) {
      if (!mapIs(use, "eq") ||
          !matchPattern(use->getOperand(1), m_AnyZeroFloat()) ||
          use->getOperand(0) != rep->second.getResult(0))
        continue;
      if (window) {
        OpBuilder builder(use);
        Value zero = builder.create<arith::ConstantIntOp>(use->getLoc(), 0, 32);
        auto empty = builder.create<arith::CmpIOp>(
            use->getLoc(), arith::CmpIPredicate::sle, window, zero);
        use->getResult(0).replaceAllUsesWith(empty);
        use->erase();
        continue;
      }
      for (auto *user :
           llvm::make_early_inc_range(use->getResult(0).getUsers()))
        if (auto sel = dyn_cast<arith::SelectOp>(user);
            sel && sel.getCondition() == use->getResult(0)) {
          sel.getResult().replaceAllUsesWith(sel.getFalseValue());
          sel.erase();
        }
      if (use->use_empty())
        use->erase();
    }
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::cpu::CpuDialect>();
  }

  void runOnOperation() final {
    if (!tasks) {
      auto fn = *getOperation().getOps<func::FuncOp>().begin();
      if (failed(lowerScalarSparseRows(fn, facts))) {
        signalPassFailure();
        return;
      }
      if (fn->hasAttr("kir.structured")) {
        if (failed(intentdsl::kir::formElementwiseOwners(fn)))
          signalPassFailure();
        return;
      }
      if (intentdsl::kir::orderedOwners(fn) &&
          !fn.front().front().hasAttr("kir.member_projection"))
        simplifyNonemptyMass(fn.front().front());
      return;
    }
    auto fn = *getOperation().getOps<func::FuncOp>().begin();
    fn->removeAttr("cpu.weight_exp_enabled");
    auto *loop = &fn.front().front();
    if (loop->getName().getStringRef() == "cpu.panel_program") {
      loop->emitError("panel tensor operations require CPU task instruction selection");
      return signalPassFailure();
    }
    OpBuilder b(loop);
    auto loc = loop->getLoc();
    bool owners = intentdsl::kir::orderedOwners(fn);
    if (owners || intentdsl::kir::matrixDomain(fn)) {
      OperationState state(loc, owners ? "cpu.owner_task" : "cpu.matrix_task");
      state.addOperands(fn.getArguments());
      state.addTypes(b.getIndexType());
      state.addRegion();
      auto *task = b.create(state);
      auto &body = task->getRegion(0).emplaceBlock();
      loop->moveBefore(&body, body.end());
      b.setInsertionPointToEnd(&body);
      b.create(OperationState(loc, "cpu.end"));
      b.setInsertionPointAfter(task);
      OperationState join(loc, "cpu.join");
      join.addOperands(task->getResult(0));
      b.create(join);
      return;
    }
    loop->emitError("expected an owner or matrix before task formation");
    signalPassFailure();
  }
};
void matrixCost(Pipeline &);
void matrixTasks(Pipeline &);
void ownerTasks(Pipeline &);
void sharedOwnerTraversal(Pipeline &);
void ownerCost(Pipeline &);
void bind(Pipeline &u) {
  intentdsl::shared::registerProjectedSegments(u, "cpu@segments");
  u.boundaries.push_back({"segments", {}, [](ModuleOp, const TargetProfile &) {
    return success();
  }});
  matrixTasks(u);
  ownerTasks(u);
  sharedOwnerTraversal(u);
  ownerCost(u);
  matrixCost(u);
  u.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::cpu::CpuDialect, affine::AffineDialect, bufferization::BufferizationDialect,
             emitc::EmitCDialect, LLVM::LLVMDialect, mlir::tensor::TensorDialect,
             mlir::vector::VectorDialect>();
  };
  DecisionFamily f;
  f.name = "storage";
  f.applies = [](Operation *op) {
    return op->getName().getStringRef() == "cpu.owner_task" ||
           op->getName().getStringRef() == "cpu.matrix_task";
  };
  f.read = [](Operation *op) { return op->getAttr("cpu.storage"); };
  f.write = [](Operation *op, Attribute a) {
    op->setAttr("cpu.storage", a);
    return llvm::Error::success();
  };
  f.verify = [](Operation *, Attribute a,
                const TargetProfile &) -> llvm::Error {
    if (!isa<StringAttr>(a) || cast<StringAttr>(a) != "private-values")
      return llvm::createStringError("invalid storage requirement");
    return llvm::Error::success();
  };
  u.families.push_back(
      {f, "cpu@tasked", "cpu@buffers"});
  u.strategies.push_back(
      {"private-values", u.qualify("storage"),
        [](Operation *op, const TargetProfile &,
           AnalysisManager &) -> llvm::Expected<Attribute> {
          return Attribute(StringAttr::get(op->getContext(), "private-values"));
        }});
  u.realizers.push_back(
      {"allocate", u.qualify("storage"),
        [](Operation *op, Attribute v, const TargetProfile &p,
           RewriterBase &rw) {
          return intentdsl::cpu::realizeLocalValues(op, v, p, rw);
        }});
  u.contributions.push_back(
      {"weight-exp",
        "cpu@panels",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (p.features.count("avx512f"))
            pm.addPass(std::make_unique<SelectWeightExp>(p.numerical));
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"shared-input", "cpu@panels", [](OpPassManager &pm, const TargetProfile &) {
          markSharedInputs(pm);
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"sparse-rows",
        "cpu@panels",
        [](OpPassManager &pm, const TargetProfile &p) {
          auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
          auto *facts = p.services.get<intentdsl::CallFacts>();
          if (machine && machine->vectorBits && facts)
            lowerSparseRows(pm, facts);
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"carry-storage",
        "cpu@panels",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (auto *facts = p.services.get<intentdsl::CallFacts>())
            intentdsl::kir::useCarryStorage(pm, *facts);
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"share-row-reductions",
        "cpu@formed",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (auto *facts = p.services.get<intentdsl::CallFacts>())
            intentdsl::cpu::addInvariantRowsPass(pm, facts, p.services.get<intentdsl::cpu::RowMachine>());
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"online-contractions", "cpu@tasked",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addOnlineContractions(pm, p);
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"owner-canonicalize",
        "cpu@buffers",
        [](OpPassManager &pm, const TargetProfile &) {
          intentdsl::cpu::addOwnerCanonicalizePass(pm);
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"guarded-replay-ranges", "cpu@buffers",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addGuardedReplayRanges(pm, p);
          return llvm::Error::success();
        },
        {}, {u.qualify("owner-canonicalize")}});
  u.contributions.push_back(
      {"task-invariant-values", "cpu@buffers",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addTaskInvariantValuesPass(pm, p);
          return llvm::Error::success();
        },
        {}, {u.qualify("guarded-replay-ranges")}});
  u.contributions.push_back(
      {"reuse-row-destination", "cpu@buffers",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addRowDestinationPass(pm, p);
          return llvm::Error::success();
        },
        {}, {u.qualify("task-invariant-values")}});
  u.contributions.push_back(
      {"fold-interchange",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (auto *facts = p.services.get<intentdsl::CallFacts>()) {
            auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
            intentdsl::cpu::addFoldInterchangePass(pm, facts, machine);
          }
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"segment-products", "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          pm.addPass(std::make_unique<InterleaveColumns>(p, true));
          intentdsl::cpu::addPanelScanProducts(pm, p);
          return llvm::Error::success();
        }, {}, {u.qualify("fold-interchange"), u.qualify("ordered-projections")}});
  u.contributions.push_back(
      {"interleave-columns", "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          pm.addPass(std::make_unique<InterleaveColumns>(p));
          return llvm::Error::success();
        }, {}, {u.qualify("fold-interchange"), u.qualify("ordered-projections"),
                u.qualify("segment-products")}});
  u.contributions.push_back(
      {"owner-loop-schedule",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addOwnerLoopSchedule(pm, p);
          return llvm::Error::success();
        },
        {},
        {u.qualify("narrow-address"), u.qualify("interleave-columns"),
         u.qualify("fold-interchange"), u.qualify("ordered-projections")}});
  u.contributions.push_back(
      {"ordered-projections",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
          if (auto err = intentdsl::cpu::addDecodedPanels(pm, p))
            return err;
          intentdsl::cpu::addOrderedProjections(pm, p);
          return llvm::Error::success();
        }});
  u.contributions.push_back(
      {"narrow-address",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &) {
          intentdsl::cpu::addNarrowAddressPass(pm);
          return llvm::Error::success();
        }});
  intentdsl::compiler::PatternContribution prefix;
  prefix.name = "carry-growing-prefix";
  prefix.at = "cpu@buffers";
  prefix.kind = PatternKind::Rewrite;
  prefix.populate = [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
    intentdsl::cpu::addGrowingPrefixPattern(patterns, p);
  };
  u.patterns.push_back(std::move(prefix));
  intentdsl::compiler::PatternContribution muxedCarries;
  muxedCarries.name = "bufferize-muxed-carries";
  muxedCarries.at = "cpu@buffers";
  muxedCarries.kind = PatternKind::Rewrite;
  muxedCarries.populate = [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
    intentdsl::cpu::addMuxedCarryBufferizePattern(patterns, p);
  };
  u.patterns.push_back(std::move(muxedCarries));
  intentdsl::compiler::PatternContribution memberVectorsPattern;
  memberVectorsPattern.name = "member-vectors";
  memberVectorsPattern.at = "cpu@vectorized";
  memberVectorsPattern.kind = PatternKind::Rewrite;
  memberVectorsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
        intentdsl::cpu::addMemberVectorPattern(patterns, p);
      };
  memberVectorsPattern.dependentDialects =
      [](DialectRegistry &registry) { registry.insert<vector::VectorDialect>(); };
  u.patterns.push_back(std::move(memberVectorsPattern));
  PatternContribution mappedSums;
  mappedSums.name = "schedule-mapped-sums";
  mappedSums.at = "cpu@vectorized";
  mappedSums.kind = PatternKind::Rewrite;
  mappedSums.populate = [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
    intentdsl::cpu::addMappedSumPattern(patterns, p);
  };
  u.patterns.push_back(std::move(mappedSums));
  intentdsl::compiler::PatternContribution indexedCarryPattern;
  indexedCarryPattern.name = "unroll-indexed-carries";
  indexedCarryPattern.at = "cpu@vectorized";
  indexedCarryPattern.kind = PatternKind::Rewrite;
  indexedCarryPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
        intentdsl::cpu::addIndexedCarryUnroll(patterns, p);
      };
  u.patterns.push_back(std::move(indexedCarryPattern));
  intentdsl::compiler::PatternContribution rankedInsertionPattern;
  rankedInsertionPattern.name = "ranked-insertion";
  rankedInsertionPattern.at = "cpu@vectorized";
  rankedInsertionPattern.kind = PatternKind::Rewrite;
  rankedInsertionPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
        intentdsl::cpu::addRankedInsertions(patterns, p);
      };
  rankedInsertionPattern.dependentDialects =
      [](DialectRegistry &registry) { registry.insert<vector::VectorDialect>(); };
  u.patterns.push_back(std::move(rankedInsertionPattern));
  auto panelGate = registerPanelFormation(u);
  auto ownerGate = registerOwnerFormation(u);
  for (StringRef phase :
       {"panels", "formed", "tasked", "buffers", "vectorized"})
    u.boundaries.push_back(
        {phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
            if (phase == "panels") {
              auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
              auto *facts = p.services.get<intentdsl::CallFacts>();
              intentdsl::kir::MatrixFeatures matrix;
              matrix.routedSlices = facts && p.services.get<intentdsl::cpu::MatrixMachine>();
              matrix.segmentedSlices = matrix.routedSlices;
              matrix.sparseRows = machine && machine->vectorBits && facts;
              matrix.pairedPanels = machine && machine->vectorBits && facts;
              matrix.pairedContiguousColumns = true;
              auto lanes = machine ? machine->vectorBits / 32 : 0;
              intentdsl::cpu::addOrderedMaps(pm, facts, machine);
              intentdsl::cpu::addIntervalOwners(pm, facts, machine,
                                                  p.features.count("interval_phase_tiles"));
              intentdsl::shared::projectSegmentLoops(pm, facts, lanes,
                  machine ? std::max<int64_t>(lanes, machine->wideningPanel) : 0);
              intentdsl::kir::buildPanels(
                  pm, "cpu", machine ? machine->vectorBits / 32 : 0, matrix,
                  facts);
            } else if (phase == "formed" || phase == "tasked") {
              if (phase == "formed") {
                auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
                addPackedRecords(pm, p.services.get<intentdsl::CallFacts>());
                lowerPairedContractions(pm, p);
                intentdsl::cpu::addCarryOwners(pm, p);
                intentdsl::kir::lowerPanelOwners(
                    pm, "cpu", p.services.get<intentdsl::CallFacts>(),
                    machine && machine->integerNarrowCarry,
                    machine ? machine->vectorBits / 32 * machine->ownerRegisters
                            : 0, 0, true,
                    machine && !machine->recordTree.empty()
                        ? intentdsl::cpu::retainRecordMerge : nullptr,
                    /*mappedRowGuards=*/false, /*privateElements=*/0,
                    /*addressableBytes=*/machine ? machine->privateTileBytes : 0);
              }
              if (p.features.count("avx512f"))
                pm.addPass(std::make_unique<ExpandWeightExp>(p.numerical));
              pm.addPass(std::make_unique<Construct>(
                  phase == "tasked", p.services.get<intentdsl::CallFacts>()));
              if (phase == "formed")
                intentdsl::cpu::materializeMemberProjection(pm, p);
            } else if (phase == "vectorized") {
              auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
              if (!machine || !machine->legalizeScalars)
                return llvm::createStringError("CPU target lacks scalar legalization");
              intentdsl::cpu::addProjectedProducts(pm, p);
              intentdsl::cpu::addRegisterStripFolds(pm, p);
              vectorizeProjections(pm, p);
              intentdsl::cpu::addPanelScanProducts(pm, p);
              intentdsl::cpu::addCarryVectors(pm, machine->vectorBits / 32,
                                              machine->uniformPanelMath);
              // Prove copy bounds before unsigned comparisons are expanded.
              // Pack arithmetic after the target has legalized its scalars.
              intentdsl::cpu::addPrivateCopies(pm, *machine);
              machine->legalizeScalars(pm);
              intentdsl::cpu::addPrivateSweeps(pm, *machine);
              intentdsl::cpu::addRecordReductions(pm, *machine, p);
              auto *matrix = p.services.get<intentdsl::cpu::MatrixMachine>();
              pm.addPass(std::make_unique<ScheduleVectorLoops>(matrix));
            }
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &p) -> LogicalResult {
            if (phase=="panels") {
              auto fn=*m.getOps<func::FuncOp>().begin();
              if (fn.front().front().getName().getStringRef()=="cpu.panel_program")
                return intentdsl::kir::verifyPanelProgram(fn,"cpu");
              return success();
            }
            if (phase != "formed")
              return intentdsl::cpu::verifyTask(
                  m, p, phase == "tasked" ? "pending" : "private-values");
            auto fn = *m.getOps<func::FuncOp>().begin();
            if (fn.front().front().getName().getStringRef() == "cpu.panel_program")
              return intentdsl::kir::verifyPanelProgram(fn,"cpu");
            if (intentdsl::kir::orderedOwners(fn))
              return intentdsl::cpu::verifyOwnerGrain(fn, fn.front().front(),
                                                      p);
            if (intentdsl::kir::matrixDomain(fn)) {
              if(failed(intentdsl::kir::verifyMatrix(fn,"cpu",true)))return failure();
              return intentdsl::cpu::verifyMatrixPartition(fn,fn.front().front(),p);
            }
            return fn.emitError("expected an owner or matrix after CPU formation");
          }, phase == "panels" ? panelGate : phase == "formed" ? ownerGate : DialectGate{},
          [phase](DialectRegistry &registry) {
            if (phase == "panels" || phase == "formed")
              registry.insert<intentdsl::cpu::CpuDialect>();
          }});
}
} // namespace intentdsl::cpu_pipeline
