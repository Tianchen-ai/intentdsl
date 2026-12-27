#include "intentdsl/levels/structured/shared/ir/ProjectedSegments.h"
#include "intentdsl/levels/structured/shared/ir/SegmentReduction.h"
#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedFold.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

namespace intentdsl::shared {
using namespace mlir;
namespace {
constexpr StringLiteral requestBounds = "kir.request_segment_bounds";
constexpr StringLiteral requestJoint = "kir.request_joint_moment";
constexpr StringLiteral requestResident = "kir.request_resident_segment";

// A full, nonempty segment has no slice boundaries or loop-carried state.
// Preserve both callbacks, including the initial record. Exposing the
// products here lets the target plan the two reductions as one panel.
void inlineResidentSegment(const SegmentReduction &domain) {
  Operation &fold = *domain.fold;
  OpBuilder b(&fold);
  Value inclusive = domain.inclusivePrefixTest();
  auto apply = [&](Region &region, ValueRange args) {
    auto &body = region.front();
    IRMapping values;
    values.map(body.getArguments(), args);
    for (Operation &op : body.without_terminator()) {
      // Every row of a full inclusive prefix contains member zero. Analysis
      // verifies both coordinate ranges and the boolean OR reduction.
      if (inclusive && isa<kir::reduce>(op) && op.getOperand(0) == inclusive) {
        auto loc = op.getLoc();
        auto one = b.create<kir::Constant>(loc, b.getI1Type(), b.getBoolAttr(true));
        auto size = b.create<kir::Constant>(loc, b.getIndexType(), b.getIndexAttr(domain.rows));
        auto all = b.create<kir::full>(loc, op.getResult(0).getType(),
                                       ValueRange{one.getResult(), size.getResult()});
        values.map(op.getResult(0), all->getResult(0));
        continue;
      }
      b.clone(op, values);
    }
    return values.lookupOrDefault(body.back().getOperand(0));
  };
  auto &summary = fold.getRegion(0);
  SmallVector<Value> args(fold.getOperands().drop_back());
  // The callback abstracts its member dimension even if JIT inputs have
  // static shapes. Preserve the declared type of every dependent expression.
  for (auto [i, arg] : llvm::enumerate(summary.front().getArguments())) {
    auto type = dyn_cast<RankedTensorType>(arg.getType());
    if (!type || args[i].getType() == type)
      continue;
    args[i] = b.create<tensor::CastOp>(fold.getLoc(), type, args[i]);
  }
  Value part = apply(summary, args);
  Value merged = apply(fold.getRegion(1), ValueRange{fold.getOperands().back(), part});
  fold.getResult(0).replaceAllUsesWith(merged);
  fold.erase();
}

// Both optimizations use the same proof as the register-tile execution
// model. Only the materialization of the per-segment step differs.
Value jointStep(const SegmentReduction &domain, const NormalizedMoment &proof,
                OpBuilder &b, ValueRange inputs, Value incoming) {
  auto &summary = domain.fold->getRegion(0).front();
  auto &combine = domain.fold->getRegion(1).front();
  auto loc = domain.fold->getLoc();
  IRMapping binding;
  binding.map(summary.getArguments(), inputs);
  binding.map(combine.getArgument(0), incoming);
  SmallVector<Value> local(domain.keys.size()), next(domain.keys.size());
  auto emit = [&](auto &self, Value value) -> Value {
    if (Value bound = binding.lookupOrNull(value))
      return bound;
    auto *op = value.getDefiningOp();
    if (!op || (op->getBlock() != &summary && op->getBlock() != &combine))
      return value;
    if (auto field = dyn_cast<kir::Project>(op);
        field && op->getOperand(0) == combine.getArgument(1)) {
      auto key = llvm::find(domain.keys, op->getAttr("key"));
      unsigned i = key - domain.keys.begin();
      if (!local[i]) local[i] = self(self, proof.local[i]);
      auto v = local[i];
      binding.map(value, v);
      return v;
    }
    for (auto arg : op->getOperands())
      self(self, arg);
    b.clone(*op, binding);
    return binding.lookup(value);
  };
  auto get = [&](Value v) { return emit(emit, v); };
  local[proof.valid] = get(proof.localValidity);
  local[proof.center] = get(proof.localCenter);
  next[proof.valid] = get(proof.mergedValidity);
  next[proof.center] = get(proof.mergedCenter);
  auto carry = get(proof.scaledOldMoment);
  auto original = binding;

  // Rebase the weight once. Preserve the author's pre-product narrowing,
  // the full-precision mass and the row guard against 0 * NaN payloads.
  binding.map(proof.localCenter, next[proof.center]);
  for (auto &field : proof.rebased) {
    auto i = field.index;
    auto sum = b.create<kir::Map>(loc, proof.merged[i].getType(),
        ValueRange{get(field.carry), get(proof.local[i])}, "add");
    compiler::propagateNumericalFlags({proof.merged[i].getDefiningOp()}, sum);
    next[i] = sum.getValue();
  }
  auto *guard = *proof.product->getUsers().begin();
  auto condition = get(guard->getOperand(0));
  auto product = get(proof.product->getResult(0)).getDefiningOp<kir::tensor_contract>();
  product.getInitMutable().append(carry);
  next[proof.moment] = b.create<kir::Map>(loc, carry.getType(),
      ValueRange{condition, product.getValue(), carry}, "select").getValue();
  // The old summary may share arbitrary intermediates with optimized
  // fields. Restore the original bindings before evaluating those paths.
  binding = std::move(original);
  for (auto [i, v] : llvm::enumerate(next))
    if (!v) next[i] = get(proof.merged[i]);
  auto *identity = domain.fold->getOperands().back().getDefiningOp();
  return b.create<kir::Pack>(loc, identity->getResultTypes(), next, identity->getAttrs())
      ->getResult(0);
}

struct Request : PassWrapper<Request, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Request)
  explicit Request(StringRef key) : key(key) {}
  StringRef key;
  void runOnOperation() override {
    getOperation()->setAttr(key, UnitAttr::get(&getContext()));
  }
};

struct ProjectLoops : PassWrapper<ProjectLoops, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProjectLoops)
  ProjectLoops(const CallFacts *facts, int64_t width, int64_t panelWidth)
      : facts(facts), width(width), panelWidth(panelWidth) {}
  const CallFacts *facts;
  int64_t width, panelWidth;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, scf::SCFDialect, tensor::TensorDialect>();
  }
  void runOnOperation() override {
    auto module = getOperation();
    bool bounds = bool(module->removeAttr(requestBounds));
    bool joint = bool(module->removeAttr(requestJoint));
    bool resident = bool(module->removeAttr(requestResident));
    if (!facts || width <= 0) return;
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (!fn->hasAttr("kir.structured") ||
          !fn.walk([](kir::RegionFold) { return WalkResult::interrupt(); }).wasInterrupted())
        continue;
      if (failed(kir::specializeShapes(fn, facts))) return signalPassFailure();
      auto extent = facts->segmentWidth ? facts->segmentWidth : width;
      auto stream = SegmentReduction::analyze(fn, *facts);
      if (!stream || !stream->hasMatrixInput() || stream->outer.empty())
        continue;
      if (resident && stream->members > 0 && stream->members <= extent) {
        inlineResidentSegment(*stream);
        continue;
      }
      bool clamp = bounds && stream->hasIdentitySuffix();
      auto proof = NormalizedMoment::match(*stream, /*unmasked=*/false,
                                           /*allowUnrounded=*/panelWidth > 0);
      // An explicit author/test cut always wins. A full-precision dot can
      // otherwise use a wider register group than a scalar member loop.
      if (!facts->segmentWidth && proof && stream->elementBits == 32 &&
          panelWidth > extent && stream->members > panelWidth &&
          stream->members % panelWidth == 0)
        extent = panelWidth;
      if (proof)
        SegmentProducts::expose(*stream, *proof, *facts, extent, clamp, joint);
      else if (auto dense = NormalizedMoment::match(*stream, true))
        SegmentProducts::expose(*stream, *dense, *facts, extent, false, false);
      if (!joint) proof.reset();
      if (!clamp && !proof) continue;
      auto step = [&](OpBuilder &b, ValueRange args, Value incoming) {
        return jointStep(*stream, *proof, b, args, incoming);
      };
      auto update = proof ? kir::FoldUpdate(step) : kir::FoldUpdate(nullptr);
      if (failed(kir::projectFold(*stream->fold, extent, *facts, clamp, update)))
        return signalPassFailure();
    }
  }
};
} // namespace

void registerProjectedSegments(compiler::Pipeline &p, StringRef boundary) {
  auto add = [&](StringRef name, StringRef key) {
    p.contributions.push_back({name.str(), boundary.str(),
        [key](OpPassManager &pm, const compiler::TargetProfile &target) {
          if (!target.features.count("register-segments") &&
              (key != requestResident || target.features.count("resident-moment-panels")))
            pm.addPass(std::make_unique<Request>(key));
          return llvm::Error::success();
        }});
  };
  add("bound-projected-segments", requestBounds);
  add("join-projected-moments", requestJoint);
  add("inline-resident-segment", requestResident);
}

void projectSegmentLoops(OpPassManager &pm, const CallFacts *facts, int64_t width,
                         int64_t panelWidth) {
  pm.addPass(std::make_unique<ProjectLoops>(facts, width, panelWidth));
}
} // namespace intentdsl::shared
