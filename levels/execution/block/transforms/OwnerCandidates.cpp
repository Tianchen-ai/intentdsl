#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "GroupReads.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/Compiler/OptimizationOverrides.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/MatrixTransferLayout.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace intentdsl::compiler;

namespace intentdsl::block_pipeline {
void lowerProjectedExtrema(Operation &space);
void collapseMemberSums(func::FuncOp, Operation &, const CallFacts &);

namespace {
// Prove the same original contiguous view required by the host ABI while
// the invocation facts are available, before stride attributes are attached.
static bool directWindowInputs(Operation *op, const TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!facts || !fn || op->getNumOperands() < 2 ||
      !llvm::hasSingleElement(fn->getParentOfType<ModuleOp>().getOps<func::FuncOp>()))
    return false;
  for (Value view : op->getOperands().take_front(2)) {
    auto arg = dyn_cast<BlockArgument>(view);
    auto type = dyn_cast<MemRefType>(view.getType());
    if (!arg || arg.getOwner() != &fn.front() || !type || type.getRank() != 4 ||
        !(type.getElementType().isBF16() || type.getElementType().isF16()) ||
        fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
        fn.getArgAttr(arg.getArgNumber(), "kir.source") ||
        arg.getArgNumber() >= facts->arguments.size())
      return false;
    auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
    auto *strides = desc ? desc->getArray("strides") : nullptr;
    auto *shape = facts->shapeOf(view);
    if (!shape || shape->size() != 4 || !strides || strides->size() != 4)
      return false;
    int64_t pitch = 1;
    for (int i = 3; i >= 0; --i) {
      auto size = (*shape)[i].getAsInteger();
      if (!size || *size <= 0 || *size > INT32_MAX ||
          (*strides)[i].getAsInteger() != pitch ||
          (i < 3 && (pitch % 8 || pitch >= (int64_t{1} << 39))) ||
          (i && llvm::MulOverflow(pitch, *size, pitch)))
        return false;
    }
  }
  return true;
}

using Analyze = void (*)(Operation &, const TargetProfile &, Builder &);

// Publish legal alternatives before the decision family is enumerated. The
// ordinary owner widths are always available, including on resumed pipelines.
struct AnalyzeOwners : PassWrapper<AnalyzeOwners, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AnalyzeOwners)
  Analyze analyze;
  TargetProfile target;
  AnalyzeOwners(Analyze analyze, const TargetProfile &target)
      : analyze(analyze), target(target) {}
  void runOnOperation() override {
    auto fn = getOperation();
    if (!fn.empty() && !fn.front().empty()) {
      Builder b(fn.getContext());
      analyze(fn.front().front(), target, b);
    }
  }
};
} // namespace

void registerOwnerCandidates(Pipeline &u) {
  using namespace intentdsl::block;
  auto add = [&](StringRef name, Analyze analyze) {
    u.contributions.push_back({name.str(), "block@decided",
        [analyze](OpPassManager &pm, const TargetProfile &p) {
          pm.addNestedPass<func::FuncOp>(std::make_unique<AnalyzeOwners>(analyze, p));
          return llvm::Error::success();
        }, {}, {}, true});
  };
  add("ordinal-extrema", [](Operation &space, const TargetProfile &p, Builder &) {
    if (space.getName().getStringRef() == "block.owner_space" &&
        p.features.count("register-segments"))
      lowerProjectedExtrema(space);
  });
  add("forward-owners", [](Operation &space, const TargetProfile &p, Builder &b) {
    double accessReduction;
    if (space.getName().getStringRef() == "block.owner_space" &&
        canForwardOwners(&space, p, &accessReduction))
      space.setAttr("block.forward_candidate", b.getF64FloatAttr(accessReduction));
  });
  add("distribute-parallel-maps", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (space.getName().getStringRef() == "block.owner_space" &&
        p.features.count("register-segments") &&
        llvm::count_if(space.getRegion(0).front().getOps<scf::ForOp>(), [](scf::ForOp loop) {
          return loop->hasAttr("kir.parallel_member");
        }) > 1)
      space.setAttr("block.distribute_maps", b.getUnitAttr());
  });
  add("group-reads", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (space.getName().getStringRef() != "block.owner_space") return;
    if (llvm::any_of(space.getRegion(0).front().getOps<scf::ForOp>(),
                    [](scf::ForOp loop) { return loop->hasAttr("block.ordinal_key"); }))
      return;
    if (p.features.count("register-segments") &&
        llvm::any_of(space.getRegion(0).front().getOps<scf::ForOp>(), [](scf::ForOp loop) {
          return !loop.getNumResults() && !loop.getBody()->getOps<scf::ForOp>().empty();
        }))
      space.setAttr("block.reuse_member_reads", b.getUnitAttr());
    SmallVector<int64_t> widths;
    // A grouped stream can finish a complete ordered interval in one
    // issue group. Keep the intermediate choice local to streams with
    // a checked live-set budget and an independent input per step.
    auto stream = block::orderedStream(&space, p);
    for (int width : {4, 16})
      if (canGroupReads(&space, p, width))
        widths.push_back(width);
    auto machine = p.services.get<OwnerMachine>();
    if (stream && machine && stream->steps > 4 &&
        stream->steps <= machine->maxGroupReads && llvm::isPowerOf2_64(stream->steps) &&
        !llvm::is_contained(widths, stream->steps) && stream->maxWidth(stream->steps) &&
        canGroupReads(&space, p, stream->steps))
      widths.push_back(stream->steps);
    if (!widths.empty()) space.setAttr("block.prefetch_widths", b.getDenseI64ArrayAttr(widths));
  });
  add("group-reduction-panels", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (p.features.count("register-segments") && space.getName().getStringRef() == "block.owner_space" &&
        llvm::any_of(space.getRegion(0).front().getOps<scf::ForOp>(), [](scf::ForOp loop) {
          return loop.getNumResults() && !loop.getBody()->getOps<scf::ForOp>().empty();
        })) {
      // With fewer independent rows than processors, flatten a single
      // rectangular sum before the width decision. Otherwise the model
      // sees just the short outer loop, packs all rows together and
      // serializes the actual multi-axis reduction on one processor.
      auto *facts = p.services.get<CallFacts>();
      auto loops = space.getRegion(0).front().getOps<scf::ForOp>();
      if (facts && llvm::hasSingleElement(loops) &&
          (*loops.begin()).getNumResults() == 1) {
        auto owners = block::ownerCount(&space, *facts);
        if (owners > 1 && owners <= facts->participants)
          collapseMemberSums(space.getParentOfType<func::FuncOp>(), space, *facts);
      }
      if (!space.hasAttr("block.row_projection"))
        space.setAttr("block.project_nested_rows", b.getUnitAttr());
    }
  });
  add("fold-tiles", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (space.getName().getStringRef() != "block.owner_space") return;
    SmallVector<Attribute> tiles;
    // A single complete reduction can use a wider register issue with
    // no next K/V panel competing for staging space.
    auto loops = space.getRegion(0).front().getOps<scf::ForOp>();
    SmallVector<int64_t> spans{32, 64, 128};
    if (!loops.empty()) {
      auto length = getConstantIntValue((*loops.begin()).getUpperBound());
      if (length && *length > spans.back() && llvm::isPowerOf2_64(*length) &&
          llvm::all_of(loops, [&](scf::ForOp loop) {
            return getConstantIntValue(loop.getLowerBound()) == 0 &&
                   getConstantIntValue(loop.getUpperBound()) == length &&
                   getConstantIntValue(loop.getStep()) == 1;
          }))
        spans.push_back(*length);
    }
    for (int rows : {4, 8, 16, 32, 64, 128})
      for (int64_t span : spans) {
        if (auto axis = issueAxis(&space, p, rows, span))
          tiles.push_back(b.getDenseI64ArrayAttr({rows, span, *axis}));
      }
    if (!tiles.empty()) space.setAttr("block.paired_tiles", b.getArrayAttr(tiles));
  });
  add("group-matrix-rows", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (p.features.count("register-segments") && space.getName().getStringRef() == "block.matrix_domain")
      space.walk([&](Operation *op) {
        if (op->getName().getStringRef() == "block.contract" && op->getNumOperands() == 2)
          op->setAttr("block.group_matrix_rows", b.getUnitAttr());
      });
  });
  add("segment-row-workers", [](Operation &space, const TargetProfile &p, Builder &b) {
    auto *facts = p.services.get<intentdsl::CallFacts>();
    if (!facts || facts->participants <= 0 || !p.features.count("register-segments") ||
        space.getName().getStringRef() != "block.matrix_domain")
      return;
    space.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "block.contract" && op->getNumOperands() >= 3)
        op->setAttr("block.row_worker_min_grid", b.getI64IntegerAttr(facts->participants));
    });
  });
  add("orient-mapped-product", [](Operation &space, const TargetProfile &p, Builder &b) {
    auto *machine = p.services.get<OwnerMachine>();
    if (!machine || machine->operandGroupRows < 1 ||
        !p.features.count("register-mapped-operand") ||
        space.getName().getStringRef() != "block.matrix_domain")
      return;
    space.walk([&](Operation *op) {
      if (op->getName().stripDialect() == "window_contract")
        op->setAttr("block.map_left", b.getI64IntegerAttr(machine->operandGroupRows));
    });
  });
  add("encoded-panels", [](Operation &space, const TargetProfile &p,
                           Builder &b) {
    auto machine = p.services.get<OwnerMachine>();
    if (machine && machine->mappedPanelProducts &&
        space.getName().getStringRef() == "block.owner_space")
      planMappedProduct(space, p.services.get<intentdsl::CallFacts>());
    // Both fixed-array transfers and pre-bound descriptors use the
    // original views. Per-CTA descriptor setup remains an explicit choice.
    auto *matrix = p.services.get<MatrixTarget>();
    auto *options = p.services.get<OptimizationOverrides>();
    bool windowTransfer =
        (matrix && matrix->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular) ||
        (options && options->names.count("levels/execution/block::encoded-panels"));
    if (space.getName().getStringRef() == "block.matrix_domain")
      space.walk([&](Operation *op) {
        if (op->getName().stripDialect() == "scaled_contract" ||
            op->getName().stripDialect() == "quant_contract" ||
            (op->getName().stripDialect() == "window_contract" &&
             (windowTransfer || (p.services.get<WindowDescriptorPipeline>() &&
                                 directWindowInputs(op, p)))))
          op->setAttr("block.encoded_panel", b.getUnitAttr());
      });
  });
  add("order-strip-products", [](Operation &space, const TargetProfile &p, Builder &b) {
    auto *machine = p.services.get<OwnerMachine>();
    auto *options = p.services.get<OptimizationOverrides>();
    auto *matrix = p.services.get<MatrixTarget>();
    if (space.hasAttr("block.strip_products") &&
        ((machine && machine->operandGroupRows > 0) ||
         (matrix && matrix->fragments.warps) ||
         (options && options->names.count("levels/execution/block::order-strip-products"))))
      space.setAttr("block.order_strip_products", b.getUnitAttr());
  });
  add("guard-zero-panels", [](Operation &space, const TargetProfile &p, Builder &b) {
    // A uniform branch avoids setup for the inactive rectangular transfers.
    // On plain pointer loads leave the loop available for software pipelining.
    auto *matrix = p.services.get<MatrixTarget>();
    auto *options = p.services.get<OptimizationOverrides>();
    if (space.hasAttr("block.strip_products") &&
        ((matrix && matrix->globalTransfer == MatrixTarget::GlobalTransfer::Rectangular) ||
         (options && options->names.count("levels/execution/block::guard-zero-panels"))))
      space.setAttr("block.guard_zero_panels", b.getUnitAttr());
  });
  add("split-zero-panels", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (!space.hasAttr("block.strip_products"))
      return;
    auto *machine = p.services.get<OwnerMachine>();
    auto *options = p.services.get<OptimizationOverrides>();
    // Single-group panels admit a regular active loop and a zero-left
    // suffix. Preserve explicit requests for the original guarded loop.
    bool explicitSplit = options && options->names.count("levels/execution/block::split-zero-panels");
    bool explicitGuard = options && options->names.count("levels/execution/block::guard-zero-panels");
    auto *matrix = p.services.get<MatrixTarget>();
    int64_t limit = 0;
    if (machine && p.features.count("warp-group-mma"))
      limit = machine->operandGroupRows;
    if (matrix && matrix->fragments.splitZeroLeft)
      limit = matrix->fragments.warps * matrix->fragments.rows;
    if (explicitSplit || (limit > 0 && !explicitGuard))
      space.setAttr("block.split_zero_panels",
                    b.getI64IntegerAttr(explicitSplit ? INT64_MAX : limit));
  });
}
} // namespace intentdsl::block_pipeline
