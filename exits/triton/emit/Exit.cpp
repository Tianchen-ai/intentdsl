#include "intentdsl/levels/execution/block/decisions/Cuda.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "intentdsl/levels/execution/block/ir/TileControl.h"
#include "../capabilities/Target.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/ApproximateExp.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/exits/triton/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/algorithm/kir/ir/Literal.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/CheckedPrefix.h"
#include "intentdsl/levels/execution/block/ir/Grid.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/TileControl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include <set>

namespace intentdsl::triton_pipeline {
mlir::LogicalResult splitWarpProducts(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyWarpProducts(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult schedulePairedMma(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
mlir::LogicalResult verifyPairedMma(mlir::func::FuncOp, const intentdsl::compiler::TargetProfile &);
void registerOwnerFragments(intentdsl::compiler::Pipeline &, intentdsl::compiler::DialectGate &);
void registerShortReduction(intentdsl::compiler::Pipeline &);
using namespace mlir;
using namespace intentdsl::compiler;
void legalize(OpPassManager &, const TargetProfile &);
intentdsl::block::OwnerAccess
tritonOwnerViews(const intentdsl::block::OwnerMachine *);
void orderPrefixPublications(func::FuncOp);
void guardEmptyPrefix(func::FuncOp);
void limitPanelHoisting(func::FuncOp, const TargetProfile &);
void schedulePanelReads(func::FuncOp, const TargetProfile &);
void isolateEmptyRange(scf::ForOp);
bool tritonOwnerPanelTma(Operation *, func::FuncOp, bool, int64_t);
bool tritonPagePermitsTma(Operation *, func::FuncOp, bool);

bool canNarrowAddress(Operation &);
void simplifyStripDivisions(OpPassManager &);
LogicalResult verifyTritonGeometry(func::FuncOp, const TargetProfile &);
static LogicalResult verifyTileProgram(func::FuncOp fn,
                                       const TargetProfile &profile) {
  if (failed(verifyTritonGeometry(fn, profile)))
    return failure();
  return intentdsl::block::verifyTileProgram(fn, profile, canNarrowAddress);
}
TerminalPrinter tritonPrinter();
void tileContracts(Pipeline &);
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &);
namespace {
ArrayAttr computeTritonRangeBounds(scf::ForOp loop) {
  Builder b(loop.getContext());
  SmallVector<Attribute, 3> bounds;
  for (Value v : {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()}) {
    if (auto i = v.getDefiningOp<arith::ConstantIndexOp>())
      bounds.push_back(b.getI64IntegerAttr(i.value()));
    else if (auto c = v.getDefiningOp<arith::ConstantIntOp>())
      bounds.push_back(b.getI64IntegerAttr(c.value()));
    else
      bounds.push_back(b.getUnitAttr());
  }
  return b.getArrayAttr(bounds);
}

void stampTritonCarryAndLoops(func::FuncOp fn) {
  intentdsl::block::stampCarryIds(fn, "triton_src");
  fn.walk([](scf::ForOp loop) {
    loop->setAttr("triton_src.range_bounds", computeTritonRangeBounds(loop));
  });
}
LogicalResult verifyTritonCarryAndLoops(func::FuncOp fn) {
  if (failed(intentdsl::block::verifyCarryIds(fn, "triton_src")))
    return failure();
  auto walk = fn.walk([](scf::ForOp loop) {
    if (loop->getAttr("triton_src.range_bounds") !=
        computeTritonRangeBounds(loop)) {
      loop.emitError(
          "missing or mismatched triton_src.range_bounds on scf.for");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!walk.wasInterrupted());
}

llvm::Error describeArtifact(func::FuncOp, const TargetProfile &,
                             llvm::raw_pwrite_stream &);

// Named entries are companion stages. The terminal publishes the unmarked
// function as "kernel" (see registerColumnRules).
func::FuncOp callableEntry(ModuleOp module) {
  func::FuncOp entry;
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (fn->hasAttrOfType<StringAttr>("block.entry"))
      continue;
    if (entry)
      return {};
    entry = fn;
  }
  return entry;
}

static bool canContract(Operation *op) {
  return !op->hasAttr("triton_src.round_nearest") &&
         !op->hasAttr("block.round_nearest") &&
         intentdsl::compiler::hasFastMath(op, arith::FastMathFlags::contract);
}

static void bindContraction(func::FuncOp f, const TargetProfile &profile) {
  bool uniform = f->getAttrOfType<StringAttr>("kir.fp_contract") == "on";
  f.walk([&](Operation *op) {
    auto n = op->getName().stripDialect();
    if (op->getNumResults() == 1 && isa<FloatType>(getElementTypeOrSelf(op->getResult(0).getType())) &&
        llvm::is_contained(ArrayRef<StringRef>{"add", "sub", "mul", "addf", "subf", "mulf"}, n))
      uniform &= canContract(op);
    if (auto id = op->getAttrOfType<StringAttr>("intent.implementation")) {
      auto it = profile.implementations.find(id.str());
      if (it != profile.implementations.end() && it->second.source == ImplementationSource::Runtime)
        uniform = false;
    }
    // Map operations and tile programs also contain generated arithmetic.
    if (n == "map" || n == "tile_program")
      uniform = false;
  });
  f->setAttr("triton_src.enable_fp_fusion", BoolAttr::get(f.getContext(), uniform));
  if (uniform)
    return;
  f.walk([&](Operation *add) {
    auto name = add->getName().getStringRef();
    if ((name != "arith.addf" && name != "triton_src.add") || !canContract(add))
      return;
    for (unsigned i = 0; i < 2; ++i) {
      auto *mul = add->getOperand(i).getDefiningOp();
      if (!mul || !canContract(mul) || (mul->getName().getStringRef() != "triton_src.mul" &&
                                        !isa<arith::MulFOp>(mul)))
        continue;
      OpBuilder b(add);
      OperationState s(add->getLoc(), "triton_src.fma");
      s.addOperands({mul->getOperand(0), mul->getOperand(1), add->getOperand(1-i)});
      s.addTypes(add->getResultTypes());
      auto *fma = b.create(s);
      add->replaceAllUsesWith(fma);
      add->erase();
      if (mul->use_empty())
        mul->erase();
      break;
    }
  });
}

// A launch slot can carry a host descriptor only if the tile program never
// also treats it as a pointer. Domain operands of the program are metadata,
// and the descriptor geometry must be the one proved for this exact view.
bool hostDescriptor(func::FuncOp fn, Operation *op,
                    const intentdsl::itsrc::TritonTarget *target) {
  auto &entry = fn.front().front();
  bool matrix = entry.getAttrOfType<StringAttr>("calling_convention") == "matrix";
  // Additional live row summaries compete with descriptor construction for
  // registers. An independent validity select on the dot result precludes
  // the empty-prefix rewrite, but does not change the descriptor geometry.
  auto sums = entry.getAttrOfType<IntegerAttr>("block.rebased_reductions");
  auto pipeline = entry.getAttrOfType<BoolAttr>("block.segment_pipeline");
  bool widePrefix = entry.hasAttr("block.prefix_split") && pipeline && pipeline.getValue() &&
                    sums && sums.getInt() > 1;
  if (!target || (!target->hostDescriptors &&
                  !(target->shiftedPanelBytes && entry.hasAttr("triton_src.shifted_panels")) &&
                  !(matrix && target->hostMatrixDescriptors) &&
                  !(target->hostPrefixDescriptors &&
                    (widePrefix || entry.hasAttr("triton_src.guarded_prefix"))) &&
                  !(target->hostWarpDescriptors && entry.hasAttr("block.prefix_split"))))
    return false;
  auto transfers = entry.getAttrOfType<BoolAttr>("block.segment_transfers");
  auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
  if (matrix) {
    // A descriptor can replace a direct matrix slot without an extra
    // pack or view. A flattened, transposed or packed physical descriptor
    // still needs its original device-side address calculation.
    auto view = arg ? dyn_cast<MemRefType>(arg.getType()) : MemRefType{};
    auto shape = op->getAttrOfType<DenseI64ArrayAttr>("view_shape");
    auto stride = op->getAttrOfType<DenseI64ArrayAttr>("view_strides");
    // The descriptor ABI requires 16-byte leading strides. Evaluate this
    // for each operand independently: integer dots can read bytes, write
    // words, and retain ordinary pointer arguments for a vector epilogue.
    if (!view)
      return false;
    auto elem = view.getElementType();
    int64_t rank = view.getRank();
    bool window = target->hostWindowDescriptors && (rank == 4 || rank == 5);
    if (!(elem.isF16() || elem.isBF16() || elem.isSignlessInteger(8) ||
          elem.isSignlessInteger(32) || (window && elem.isF32())))
      return false;
    int64_t alignment = 128 / elem.getIntOrFloatBitWidth();
    if ((rank != 2 && rank != 3 && !window) || !shape || shape.size() != rank ||
        !stride || stride.size() != rank ||
        fn->hasAttr("block.native_views") || fn->hasAttr("triton_src.native_views"))
      return false;
    int64_t pitch = 1;
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
      if (shape[axis] <= 0 || stride[axis] != pitch ||
          (axis < rank - 1 && pitch % alignment) ||
          (axis && llvm::MulOverflow(pitch, shape[axis], pitch)))
        return false;
    }
  } else if (!transfers || !transfers.getValue() ||
             !(entry.hasAttr("block.pair_axis") || entry.hasAttr("block.ordered_panels")) ||
             entry.getAttrOfType<StringAttr>("calling_convention") != "owners")
    return false;
  return op->getParentOp() == &entry && arg && arg.getOwner() == &fn.front() &&
         llvm::hasSingleElement(fn->getParentOfType<ModuleOp>().getOps<func::FuncOp>()) &&
         fn.getArgAttr(arg.getArgNumber(), "block.shape") == op->getAttr("view_shape") &&
         fn.getArgAttr(arg.getArgNumber(), "block.strides") == op->getAttr("view_strides") &&
         llvm::all_of(arg.getUsers(), [&](Operation *user) {
           return user == &entry || user == op;
         });
}

// The CTA consumes a full unmasked member tile once, the launched
// volume equals one input sweep, and the view does not fit L2. Avoid
// occupying L1 with the stream. This is a locality estimate only.
static bool streamsWholeView(Operation *read, Operation &entry,
                             const TargetProfile &profile) {
  if (read->getNumOperands() != 2 || read->getParentOp() != &entry ||
      read->hasAttr("eviction_policy") ||
      !entry.hasAttr("block.pair_axis") || entry.hasAttr("block.group_rows"))
    return false;
  auto tile = dyn_cast<RankedTensorType>(read->getResult(0).getType());
  auto owners = entry.getAttrOfType<IntegerAttr>("block.owners");
  auto width = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto span = entry.getAttrOfType<IntegerAttr>("block.token_span");
  auto *facts = profile.services.get<CallFacts>();
  auto *matrix = profile.services.get<block::MatrixTarget>();
  if (!tile || tile.getRank() != 2 || !tile.hasStaticShape() || !facts ||
      !matrix || matrix->l2CacheBytes <= 0 || !owners || !width || width.getInt() <= 0 ||
      !span || tile.getDimSize(0) != span.getInt() || owners.getInt() % width.getInt())
    return false;
  double bytes = facts->viewBytes(read->getOperand(0));
  double volume = double(owners.getInt() / width.getInt()) * tile.getNumElements() *
                  tile.getElementTypeBitWidth() / 8.;
  return bytes > matrix->l2CacheBytes && bytes == volume;
}

struct BindCallable : PassWrapper<BindCallable, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BindCallable)
  TargetProfile profile;
  explicit BindCallable(const TargetProfile &p) : profile(p) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::itsrc::ItsrcDialect, arith::ArithDialect,
                    scf::SCFDialect, math::MathDialect>();
  }

  void runOnOperation() final {
    auto module = getOperation();
    auto fn = callableEntry(module);
    if (!fn || fn.empty() || fn.front().empty()) {
      module.emitError("expected one Triton kernel entry with a body");
      signalPassFailure();
      return;
    }
    orderPrefixPublications(fn);
    auto tritonCap = profile.services.get<intentdsl::itsrc::TritonTarget>();
    Builder b(fn.getContext());
    bool matrix = fn.front().front().getAttrOfType<StringAttr>("calling_convention") == "matrix";
    for (auto f : module.getOps<func::FuncOp>()) {
      if (tritonCap && tritonCap->permitTma)
        f->setAttr("triton_src.tma", b.getUnitAttr());
      if (!matrix)
        intentdsl::block::stepDescriptorLoops(f, "triton_src.desc_read");
      if (!matrix && profile.features.count("checked-prefix"))
        if (auto prefix = intentdsl::block::splitCheckedPrefix(f))
          if (profile.features.count("guard-empty-prefix"))
            isolateEmptyRange(prefix);
      if (profile.features.count("guard-empty-prefix"))
        guardEmptyPrefix(f);
      if (profile.features.count("limit-panel-hoisting"))
        limitPanelHoisting(f, profile);
      bindContraction(f, profile);
      stampTritonCarryAndLoops(f);
      if (failed(splitWarpProducts(f, profile))) {
        signalPassFailure();
        return;
      }
      f.walk([&](Operation *op) {
        auto name = op->getName().getStringRef();
        if (name == "triton_src.make_desc" && hostDescriptor(f, op, tritonCap))
          op->setAttr("triton_src.host", b.getUnitAttr());
        if (name == "triton_src.tile_read" && streamsWholeView(op, f.front().front(), profile))
          op->setAttr("triton_src.stream_input", b.getUnitAttr());
        if (name == "triton_src.div" || isa<arith::DivFOp>(op)) {
          bool reciprocal = intentdsl::compiler::hasFastMath(op, arith::FastMathFlags::arcp) &&
                            intentdsl::kir::allowsSignedFtz(op);
          op->setAttr("triton_src.division", b.getStringAttr(reciprocal ? "reciprocal" : "rn"));
        }
        if (name == "triton_src.tile_dot") {
          bool f32 = getElementTypeOrSelf(op->getOperand(0).getType()).isF32();
          auto precision=f->getAttrOfType<StringAttr>("kir.matmul_precision");
          bool tf32 = f32 && precision && precision.getValue()=="high";
          if (f32 && profile.semanticDefaults.count("exits/triton::fp32-dot")) {
            auto sem = f->getAttrOfType<DictionaryAttr>("intent.semantics");
            auto mp = sem ? sem.getAs<DictionaryAttr>("kir.matmul_precision") : DictionaryAttr{};
            if (mp && mp.getAs<StringAttr>("source") == "author")
              f->setAttr("triton_src.input_precision",
                         b.getStringAttr(tf32 ? "tf32" : "ieee"));
            llvm::cantFail(profile.bindSemantic(
                f, "triton_src.input_precision", "exits/triton::fp32-dot"));
            op->setAttr("input_precision",
                        f->getAttrOfType<StringAttr>("triton_src.input_precision"));
          } else {
            op->setAttr("input_precision", b.getStringAttr(tf32 ? "tf32" : "ieee"));
          }
        }
      });
    }
    schedulePanelReads(fn, profile);
    if (failed(schedulePairedMma(fn, profile))) {
      signalPassFailure();
      return;
    }
    std::set<std::string> seenResources;
    SmallVector<std::string> runtimeImpls;
    module.walk([&](Operation *op) {
      if (auto attr = op->getAttrOfType<StringAttr>("intent.implementation")) {
        auto key = attr.getValue().str();
        auto it = profile.implementations.find(key);
        if (it != profile.implementations.end() &&
            it->second.source == ImplementationSource::Runtime &&
            seenResources.insert(it->second.resource).second)
          runtimeImpls.push_back(key);
      }
    });
    auto firstFn = *module.getOps<func::FuncOp>().begin();
    OpBuilder mb(firstFn);
    for (auto &impl : runtimeImpls) {
      OperationState st(firstFn.getLoc(), "triton_src.runtime_source");
      st.addAttribute("implementation",
                      FlatSymbolRefAttr::get(mb.getContext(), impl));
      mb.create(st);
    }
    llvm::SmallVector<char> metadata;
    llvm::raw_svector_ostream os(metadata);
    if (auto error = describeArtifact(fn, profile, os)) {
      fn.emitError() << llvm::toString(std::move(error));
      signalPassFailure();
      return;
    }
    module->setAttr(
        "triton_src.package",
        b.getStringAttr(StringRef(metadata.data(), metadata.size())));
  }
};
// Reducing the leading axis of one full panel lets each lane own its
// contiguous columns without a cross-warp exchange. Count all panel
// reductions in the CTA, including sibling updates to another field.
static bool fitsWarpPanel(Operation &entry, int64_t span, int64_t warpWidth,
                          int64_t words) {
  if (span <= 0 || span > warpWidth || words <= 0)
    return false;
  bool found = false;
  auto result = entry.walk([&](Operation *op) -> WalkResult {
    auto kind = op->getName().stripDialect();
    if (kind == "tile_dot" || kind == "tile_gather")
      return WalkResult::interrupt();
    if (kind != "tile_reduce")
      return WalkResult::advance();
    auto src = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!src || !src.hasStaticShape())
      return WalkResult::interrupt();
    if (src.getRank() == 1 && src.getDimSize(0) <= warpWidth)
      return WalkResult::advance();
    auto loop = op->getParentOfType<scf::ForOp>();
    auto axis = op->getAttrOfType<IntegerAttr>("axis");
    // A clipped last packet still needs the full padded register image.
    // The unchanged load masks provide the identity for inactive lanes.
    auto length = loop ? getConstantIntValue(loop.getUpperBound()) : std::nullopt;
    if (!loop || !axis || axis.getInt() != 0 || src.getRank() != 2 ||
        !src.getElementType().isF32() || src.getDimSize(0) != span ||
        src.getDimSize(1) < warpWidth || src.getDimSize(1) % warpWidth ||
        src.getDimSize(1) > words / span ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != span ||
        !length || *length < 1 || *length > span)
      return WalkResult::interrupt();
    words -= span * src.getDimSize(1);
    found = true;
    return WalkResult::advance();
  });
  return found && !result.wasInterrupted();
}

llvm::Error emitTritonOwnerDefaults(func::FuncOp fn, Operation &entry,
                                    const TargetProfile &profile,
                                    llvm::raw_pwrite_stream &out) {
  const auto *om = profile.services.get<intentdsl::block::OwnerMachine>();
  int64_t warpWidth = (om && om->warpSize > 0) ? om->warpSize : 32;
  int64_t residentEl =
      (om && om->residentElements > 0) ? om->residentElements : 256;
  int64_t histMax =
      (om && om->histogramPanelWidth > 0) ? om->histogramPanelWidth : 512;
  int64_t histMin =
      (om && om->minHistogramPanelWidth > 0) ? om->minHistogramPanelWidth : 64;
  int64_t warps = 4;
  int64_t ownerRows = 1;
  if (auto panel = entry.getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
      panel && panel.size() == 3 && om) {
    auto *target = profile.services.get<itsrc::TritonTarget>();
    int64_t words = panel[0] * panel[1];
    auto available = om->panelBytes;
    int64_t inputBytes = 0;
    bool narrow = true;
    int64_t iterations = 0;
    entry.walk([&](Operation *op) {
      if (op->getName().stripDialect() == "tile_dot" && op->getNumOperands() >= 2) {
        if (auto loop = op->getParentOfType<scf::ForOp>()) {
          auto depth = getConstantIntValue(loop.getUpperBound());
          if (depth && getConstantIntValue(loop.getLowerBound()) == 0 &&
              getConstantIntValue(loop.getStep()) == panel[2] && panel[2] > 0)
            iterations = *depth / panel[2];
        }
        for (Value operand : op->getOperands().take_front(2)) {
          narrow &= getElementTypeOrSelf(operand).isF16() ||
                    getElementTypeOrSelf(operand).isBF16();
          if (auto tile = dyn_cast<RankedTensorType>(operand.getType());
              tile && tile.hasStaticShape())
            inputBytes += tile.getNumElements() * llvm::divideCeil(tile.getElementTypeBitWidth(), 8);
        }
      }
    });
    SmallVector<llvm::json::Object, 4> launches;
    for (unsigned count : {2u, 4u, 8u}) {
      if ((target && target->maxWarps && count > target->maxWarps) ||
          words > 64 * count * warpWidth)
        continue;
      int stages = inputBytes && available >= 2 * inputBytes ? 2 : 1;
      // IEEE vector FMAs consume more instruction slots per panel.
      // Overlap the operand streams when several full depth iterations
      // remain and there is room for both operand buffers in each stage.
      if (!narrow && iterations >= 8 && inputBytes && om->maxWarpgroups > 1)
        stages = std::min<int64_t>(4, std::max<int64_t>(1, available / inputBytes));
      if (narrow && panel[2] == 64 && inputBytes > 0 &&
          available >= 5 * inputBytes && om->maxWarpgroups > 1)
        stages = 5;
      launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", stages}});
    }
    if (!launches.empty())
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  // A grouped stream has independent scalar lanes, even when the input
  // group is wide. It need not pay for a block-wide synchronization.
  if (auto words = fn->getAttrOfType<IntegerAttr>("block.stream_live_words");
      words && words.getInt() > 0 && om && words.getInt() <= om->residentRegisters) {
    auto *target = profile.services.get<itsrc::TritonTarget>();
    SmallVector<llvm::json::Object, 4> launches;
    for (unsigned count : {1u, 2u, 4u, 8u})
      if (target && count <= target->maxWarps && words.getInt() <= 255 * count * warpWidth)
        launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
    if (!launches.empty())
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  if (entry.hasAttr("block.resident_row")) {
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    if (!target || target->maxWarps < 16 || !profile.features.count("resident-row-reduction"))
      return llvm::createStringError("resident row requires a wide CTA");
    SmallVector<llvm::json::Object, 3> choices;
    for (unsigned warps : {16u, 32u, 8u})
      if (warps <= target->maxWarps)
        choices.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", 2}});
    return intentdsl::block::emitOwnerArtifact(fn, "", choices, 2, out);
  }
  if (auto map = entry.getAttrOfType<DenseI64ArrayAttr>("block.ordered_map")) {
    auto tile = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    if (!tile || map.size() != 2 || !target)
      return llvm::createStringError("invalid ordered map tile");
    int64_t words = tile.getInt() * map[0] * map[1];
    SmallVector<llvm::json::Object, 4> launches;
    for (unsigned count : {1u, 2u, 4u, 8u}) {
      if (count > target->maxWarps || count * warpWidth > words)
        break;
      launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
    }
    return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  if (entry.hasAttr("block.columns_first")) {
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    auto strip = entry.getAttrOfType<IntegerAttr>("block.map_strip");
    SmallVector<llvm::json::Object, 3> launches;
    for (unsigned count : {4u, 2u, 8u})
      if (strip && count * warpWidth <= strip.getInt() &&
          (!target || !target->maxWarps || count <= target->maxWarps))
        launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
    if (!launches.empty())
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  if (intentdsl::block::needsWideOwnerTeam(entry)) {
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    SmallVector<llvm::json::Object, 4> launches;
    for (unsigned count : {16u, 8u, 32u, 4u})
      if (target && count <= target->maxWarps)
        launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
    if (!launches.empty())
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  if (entry.hasAttr("block.reduction_panel")) {
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    SmallVector<llvm::json::Object, 3> launches;
    for (unsigned count : {4u, 8u})
      if (!target || !target->maxWarps || count <= target->maxWarps)
        launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
    if (!launches.empty())
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  if (entry.hasAttr("block.panel_chain")) {
    // A chained product streams several views at every member step.
    // Retain the one-stage control and only offer buffers that fit the
    // shared memory envelope of the actual panel operands.
    int64_t stepBytes = 0;
    entry.walk([&](Operation *op) {
      if (op->getName().stripDialect() != "tile_read" || !op->getParentOfType<scf::ForOp>())
        return;
      auto tile = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (tile && tile.hasStaticShape())
        stepBytes += tile.getNumElements() * llvm::divideCeil(tile.getElementTypeBitWidth(), 8);
    });
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    SmallVector<llvm::json::Object, 6> launches;
    for (unsigned warps : {8u, 4u})
      if (!target || !target->maxWarps || warps <= target->maxWarps)
        for (int stages : {1, 2, 3})
          if (stages == 1 || (om && stepBytes && stepBytes <= om->panelBytes / stages))
            launches.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", stages}});
    if (!launches.empty())
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  if (entry.hasAttr("block.window_panel"))
    return intentdsl::block::emitOwnerArtifact(
        fn, "", llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}}, 2, out);
  if (entry.hasAttr("block.window_group")) {
    // A small strip advances several independent products per lane.
    // Splitting it over additional warps wastes half or more of each CTA.
    auto tile = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
    if (tile && tile.getInt() >= warpWidth) {
      SmallVector<llvm::json::Object, 4> launches;
      for (int count : {1, 2, 4}) {
        if (count * warpWidth > tile.getInt())
          break;
        launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
      }
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
    }
  }
  if (auto ot = entry.getAttrOfType<IntegerAttr>("block.owner_tile"))
    ownerRows = std::max<int64_t>(1, ot.getInt());
  if (auto ts = entry.getAttrOfType<IntegerAttr>("block.token_span");
      ts && ts.getInt() >= 8 * warpWidth * 4)
    warps = 8;
  else {
    bool hasHistogram = false;
    bool selectsCarryColumn = false;
    bool reducesPanel = false;
    bool integerReduction = false;
    bool fitsOneWarp = ownerRows == 1;
    bool shortRow = ownerRows == 1;
    unsigned rowFolds = 0;
    int64_t maxAxis = 0;
    entry.walk([&](Operation *op) {
      auto k = op->getName().stripDialect();
      if (k == "tile_dot" || k == "tile_gather")
        shortRow = false;
      if (fitsOneWarp || shortRow)
        for (auto result : op->getResultTypes())
          if (auto tile = dyn_cast<RankedTensorType>(result)) {
            fitsOneWarp &= tile.hasStaticShape() && tile.getNumElements() <= warpWidth;
            shortRow &= tile.hasStaticShape() && tile.getNumElements() <= 4 * warpWidth;
          }
      if (k == "tile_reduce" && shortRow) {
        auto src = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        if (src && src.hasStaticShape() && src.getNumElements() > 1)
          ++rowFolds;
      }
      if (k == "tile_reduce" && op->getParentOfType<scf::ForOp>()) {
        auto src = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        auto axis = op->getAttrOfType<IntegerAttr>("axis");
        integerReduction |= src && isa<IntegerType>(src.getElementType());
        reducesPanel |= src && src.hasStaticShape() && src.getRank() == 2 &&
                        axis && (axis.getInt() == 0 || axis.getInt() == 1) &&
                        src.getDimSize(1 - axis.getInt()) == ownerRows &&
                        src.getElementType().isF32();
      }
      if (k == "tile_gather") {
        auto state = dyn_cast<BlockArgument>(op->getOperand(0));
        auto loop = op->getParentOfType<scf::ForOp>();
        auto axis = op->getAttrOfType<IntegerAttr>("axis");
        auto matrix = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
        if (loop && state && state.getOwner() == loop.getBody() &&
            state.getArgNumber() && axis && axis.getInt() == 1 &&
            matrix && matrix.hasStaticShape() && matrix.getRank() == 2 &&
            matrix.getElementType().isF32() && matrix.getDimSize(0) == ownerRows &&
            out && out.getRank() == 2 && out.getDimSize(0) == ownerRows &&
            out.getDimSize(1) == 1 && matrix.getNumElements() <= warpWidth * residentEl)
          selectsCarryColumn = true;
      }
      if (k == "tile_histogram")
        hasHistogram = true;
      if (k == "tile_axis")
        if (auto rt = dyn_cast<RankedTensorType>(op->getResult(0).getType());
            rt && rt.getRank() == 1)
          maxAxis = std::max(maxAxis, rt.getDimSize(0));
    });
    if ((maxAxis >= residentEl || ownerRows * maxAxis >= residentEl * 8) &&
        !(hasHistogram && maxAxis <= histMax))
      warps = 8;
    else if (auto ts = entry.getAttrOfType<IntegerAttr>("block.token_span");
             ts && ownerRows == 1 && maxAxis > 0 && maxAxis <= histMin &&
             ts.getInt() <= histMin && !hasHistogram)
      warps = std::clamp<int64_t>(
          llvm::divideCeil(maxAxis, std::max<int64_t>(1, warpWidth)), 1, 4);
    // A serial matrix update can trade operand staging for resident warps.
    if (entry.hasAttr("block.panel_carry"))
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 8}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 4}, {"num_stages", 2}}},
          2, out);
    // Spread a live inverse and its RHS strip over more register lanes.
    if (entry.hasAttr("block.panel_solve") && maxAxis >= 64)
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_warps", 8}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}}},
          2, out);
    // A dependent column selection may synchronize every warp on each
    // back edge. When the carry fits in two warps with room for the update,
    // expose smaller groups alongside the throughput-oriented launch.
    bool complete = entry.hasAttr("block.complete_strip") && !hasHistogram &&
                    ownerRows > 1 && maxAxis >= 2 * warpWidth && maxAxis <= 8 * residentEl;
    if (complete ||
        (selectsCarryColumn && !hasHistogram) ||
        (ownerRows == 1 && hasHistogram && !entry.hasAttr("block.token_span"))) {
      SmallVector<llvm::json::Object, 4> launches;
      for (int count : {2, 4, 8, 16}) {
        // For a full strip, one warp per group can shorten the dependent
        // division and conversion path while retaining vector transfers.
        if (count == 16 && (!complete || ownerRows < count || maxAxis < 2 * count * warpWidth ||
                            !profile.features.count("wide-group-workers")))
          break;
        launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
      }
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
    }
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    if (auto span = entry.getAttrOfType<IntegerAttr>("block.token_span");
        span && ownerRows == 1 && !hasHistogram && target &&
        ((shortRow && rowFolds >= 2 && span.getInt() <= 4 * warpWidth) ||
         fitsWarpPanel(entry, span.getInt(), warpWidth, target->warpPanelWords)))
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_warps", 1}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 2}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}}},
          2, out);
    if (reducesPanel && ownerRows >= 1 &&
        ownerRows <= warpWidth / 2 && maxAxis >= warpWidth &&
        ownerRows * maxAxis <= warpWidth * residentEl / 2 && !hasHistogram)
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_warps", 2}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 1}, {"num_stages", 1}}},
          2, out);
    // A single packet of integers has no work for another warp. Replicating
    // it across warps also permits unsupported vector byte swaps during NVPTX
    // instruction selection when the packet was decoded from bytes.
    if (fitsOneWarp && integerReduction && !hasHistogram && !entry.hasAttr("block.token_span"))
      return intentdsl::block::emitOwnerArtifact(
          fn, "", llvm::json::Object{{"num_warps", 1}, {"num_stages", 1}}, 2, out);
    if (ownerRows == 1 && maxAxis <= histMin && !hasHistogram &&
        !entry.hasAttr("block.token_span"))
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_warps", 1}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 2}, {"num_stages", 1}},
              llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}}},
          2, out);
  }
  auto matrix = profile.services.get<intentdsl::block::MatrixTarget>();
  bool registerFed = matrix && matrix->fragments.warps && ownerRows <= 2 * warpWidth;
  if (entry.hasAttr("block.product_streams") && warps == 8 && om &&
      ((om->operandGroupRows > 0 && ownerRows <= om->operandGroupRows) || registerFed)) {
    auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
    // Sibling K loops execute sequentially. Bound staging by the largest
    // operand pair and the largest output conversion, not their sum across
    // all siblings. Keep space for two CTAs when adding staged variants.
    int64_t stage = 0, layout = 0;
    entry.walk([&](Operation *op) {
      if (op->getName().getStringRef() != "triton_src.tile_dot")
        return;
      auto bytes = [](Value tile) -> int64_t {
        auto t = cast<RankedTensorType>(tile.getType());
        return t.getNumElements() * llvm::divideCeil(t.getElementTypeBitWidth(), 8);
      };
      stage = std::max(stage, bytes(op->getOperand(0)) + bytes(op->getOperand(1)));
      layout = std::max(layout, bytes(op->getResult(0)));
    });
    SmallVector<llvm::json::Object, 4> launches;
    for (unsigned count : {4u, 8u}) {
      if (!target || count > target->maxWarps)
        continue;
      launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", 1}});
      // A single warp group can overlap four stages without sharing
      // the accumulator with a second group. Register-fed instructions
      // instead use a double buffer for the next operand pair.
      int64_t depth = registerFed ? matrix->fragments.streamStages : 4;
      if (depth > 1 && stage > 0 && (registerFed || count == 4) &&
          depth * stage + layout <= om->panelBytes / 2)
        launches.push_back(llvm::json::Object{{"num_warps", count}, {"num_stages", depth}});
    }
    if (!launches.empty())
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
  }
  return intentdsl::block::emitOwnerArtifact(
      fn, "", llvm::json::Object{{"num_warps", warps}, {"num_stages", 1}}, 2,
      out);
}
llvm::Error describeKernel(func::FuncOp fn, const TargetProfile &profile,
                           llvm::raw_pwrite_stream &out) {
  auto &entry = fn.front().front();
  if (entry.getName().getStringRef() == "triton_src.tile_program") {
    if (fn->hasAttr("triton_src.group_issue")) {
      auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
      if (!rows || failed(verifyPairedMma(fn, profile)))
        return llvm::createStringError("invalid paired warp-group schedule");
      return intentdsl::block::emitOwnerArtifact(
          fn, "", llvm::json::Object{{"num_warps", rows.getInt() / 16}, {"num_stages", 2}}, 2,
          out);
    }
    bool coupled = false;
    int64_t members = 0;
    entry.walk([&](Operation *op) {
      auto name = op->getName().stripDialect();
      coupled |= name == "summary_reduce" || name == "summary_collect";
      if (name == "summary_collect") {
        auto counts = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        if (counts && counts.hasStaticShape())
          members = std::max(members, counts.getNumElements());
      }
    });
    if (coupled) {
      const auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
      const auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
      SmallVector<llvm::json::Object, 5> launches;
      for (unsigned warps : {4u, 8u, 16u, 32u}) {
        if (target && target->maxWarps && warps > target->maxWarps)
          continue;
        if (warps > 8 && (!target || !target->maxWarps || !machine ||
                          members < 4 * machine->warpSize * warps))
          continue;
        if (warps == 8)
          launches.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", 1}});
        launches.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", 2}});
      }
      if (launches.empty())
        return llvm::createStringError("row summaries exceed the target thread limit");
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
    }
    if (entry.getAttrOfType<StringAttr>("calling_convention") == "matrix") {
      return intentdsl::block::emitMatrixPackage(fn, "", out, 2);
    }
    if (entry.hasAttr("block.ordered_panels")) {
      auto dims = entry.getAttrOfType<DenseI64ArrayAttr>("block.ordered_panels");
      auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
      auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
      if (!dims || dims.size() != 3 || !target || !machine ||
          llvm::any_of(dims.asArrayRef(), [](int64_t x) { return x <= 0 || x > 128; }))
        return llvm::createStringError("invalid ordered product geometry");
      int64_t m = dims[0], n = dims[1], k = dims[2];
      int64_t transfer = 0, layout = 0;
      bool valid = true;
      entry.walk([&](Operation *op) {
        if (op->getName().stripDialect() != "tile_dot")
          return;
        auto lhs = cast<RankedTensorType>(op->getOperand(0).getType());
        auto rhs = cast<RankedTensorType>(op->getOperand(1).getType());
        if (transfer || lhs.getShape() != ArrayRef<int64_t>{m, k} ||
            rhs.getShape() != ArrayRef<int64_t>{k, n}) {
          valid = false;
          return;
        }
        auto storage = [&](unsigned i) {
          Value input = op->getOperand(i);
          if (auto cast = input.getDefiningOp<arith::ExtFOp>())
            input = cast.getIn();
          return getElementTypeOrSelf(input).getIntOrFloatBitWidth() / 8;
        };
        transfer = (storage(0) * m + storage(1) * n) * k;
        if (rhs.getElementType().isF16() && storage(1) == 1)
          layout = 2 * k * n + 1024;
      });
      if (!transfer || !valid || transfer / 4 + 3 * m * n > machine->residentRegisters)
        return llvm::createStringError("ordered product exceeds its register or shape contract");
      SmallVector<llvm::json::Object, 3> launches;
      for (auto [warps, stages] : {std::pair{4, 2}, {4, 3}, {8, 2}})
        if (warps <= target->maxWarps && stages * transfer + layout <= machine->panelBytes)
          launches.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", stages}});
      if (launches.empty())
        return llvm::createStringError("ordered product exceeds the thread or staging budget");
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 2, out);
    }
    if (entry.hasAttr("block.pair_axis")) {
      const auto *om = profile.services.get<intentdsl::block::OwnerMachine>();
      int64_t wideOwnerRows =
          (om && om->parallelMembers > 0) ? om->parallelMembers : 128;
      auto ownerTile = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
      if (entry.hasAttr("triton_src.shifted_panels")) {
        // The complete interval consumes both descriptors once. Deeper
        // pipelines duplicate the same launch in the absence of a loop.
        auto *cap = profile.services.get<itsrc::TritonTarget>();
        SmallVector<llvm::json::Object> options;
        for (unsigned warps : {4u, 8u})
          if (cap && warps <= cap->maxWarps)
            options.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", 1}});
        if (options.empty())
          return llvm::createStringError("shifted panel needs four available warps");
        return block::emitOwnerArtifact(fn, "", options, 2, out);
      }
      if (auto overlap = entry.getAttrOfType<BoolAttr>("block.segment_pipeline");
          overlap && !overlap.getValue()) {
        const int warps = ownerTile && ownerTile.getInt() >= wideOwnerRows ? 8 : 4;
        return intentdsl::block::emitOwnerArtifact(
            fn, "", llvm::json::Object{{"num_warps", warps}, {"num_stages", 1}}, 2, out);
      }
      // Each extra prefetch stage needs the descriptor transfers of one
      // iteration. In a grouped indirect fold, regular feature lanes
      // from masked pointer loads also feed the two native dot products.
      // Count those operand panels, excluding the scalar page table,
      // the invariant query and any peeled diagonal. Sibling loops reuse
      // the same storage.
      int64_t perStage = 0;
      if (om && om->panelBytes > 0)
        entry.walk([&](scf::ForOp loop) {
          int64_t bytes = 0;
          for (auto &op : *loop.getBody()) {
            auto kind = op.getName().getStringRef();
            bool pointerPanel = kind == "triton_src.tile_read" && entry.hasAttr("block.group_rows") &&
                llvm::any_of(op.getResult(0).getUses(), [](OpOperand &use) {
                  return use.getOperandNumber() == 1 &&
                         use.getOwner()->getName().getStringRef() == "triton_src.tile_dot";
                });
            if (kind != "triton_src.desc_read" && !pointerPanel)
              continue;
            auto view = cast<RankedTensorType>(op.getResult(0).getType());
            bytes += view.getNumElements() * llvm::divideCeil(view.getElementTypeBitWidth(), 8);
          }
          perStage = std::max(perStage, bytes);
        });
      auto issue = [&](ArrayRef<std::pair<unsigned, unsigned>> rows) {
        SmallVector<llvm::json::Object> launches;
        for (auto [warps, stages] : rows)
          if (!perStage || stages - 1 <= om->panelBytes / perStage)
            launches.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", stages}});
        if (launches.empty())
          launches.push_back(llvm::json::Object{{"num_warps", rows.front().first}, {"num_stages", 1}});
        return block::emitOwnerArtifact(fn, "", launches, 2, out);
      };
      if (ownerTile && ownerTile.getInt() >= wideOwnerRows)
        return issue({{8, 3}, {8, 2}, {4, 2}, {4, 3}});
      // Indexed folds with fewer rows than a native MMA use a padded
      // query panel. Size the worker team for the actual member strip:
      // one pair of packed operands, query, score and FP32 value tiles.
      // A smaller team leaves more independent page requests in flight.
      auto logical = entry.getAttrOfType<IntegerAttr>("block.group_rows");
      auto span = entry.getAttrOfType<IntegerAttr>("block.token_span");
      auto *target = profile.services.get<itsrc::TritonTarget>();
      if (target && om && om->warpSize > 0 && ownerTile && logical && span &&
          logical.getInt() <= ownerTile.getInt() && ownerTile.getInt() <= om->warpSize / 2 &&
          span.getInt() <= 2 * om->warpSize && !entry.hasAttr("block.segment_products")) {
        int64_t members = span.getInt(), rows = ownerTile.getInt(), words = 0;
        entry.walk([&](Operation *op) {
          if (op->getName().getStringRef() != "triton_src.tile_dot")
            return;
          auto lhs = cast<RankedTensorType>(op->getOperand(0).getType());
          auto rhs = cast<RankedTensorType>(op->getOperand(1).getType());
          if (lhs.getElementTypeBitWidth() != 16 || rhs.getElementTypeBitWidth() != 16 ||
              !lhs.hasStaticShape() || !rhs.hasStaticShape())
            return;
          auto value = cast<RankedTensorType>(op->getResult(0).getType());
          int64_t depth = std::max(lhs.getDimSize(1), value.getDimSize(1));
          words = std::max(words, members * depth + rows * (members + depth + depth / 2));
        });
        SmallVector<llvm::json::Object> options;
        for (unsigned warps : {1u, 2u})
          if (words && warps <= target->maxWarps && words <= 255 * om->warpSize * warps)
            options.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", 2}});
        if (!options.empty()) {
          for (auto [warps, stages] : {std::pair{4, 2}, {4, 3}, {4, 1}, {8, 2}, {8, 3}})
            if (warps <= target->maxWarps)
              options.push_back(llvm::json::Object{{"num_warps", warps}, {"num_stages", stages}});
          return block::emitOwnerArtifact(fn, "", options, 2, out);
        }
      }
      // Offer the two endpoints on the same team before interpolating.
      // With a small joint search the first two launches of a shape
      // must distinguish a serial traversal from a deep pipeline.
      return issue({{4, 1}, {4, 3}, {4, 2}, {8, 2}, {8, 3}});
    }
    return emitTritonOwnerDefaults(fn, entry, profile, out);
  }
  if (intentdsl::kir::orderedOwners(fn))
    return emitTritonOwnerDefaults(fn, entry, profile, out);
  auto args = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!args)
    return args.takeError();
  llvm::json::Array configs;
  for (Attribute a : fn->getAttrOfType<ArrayAttr>("block.configs")) {
    auto d = cast<DictionaryAttr>(a);
    llvm::json::Object row;
    for (StringRef k : {"id", "rows", "width"})
      row[k] = d.getAs<IntegerAttr>(k).getInt();
    auto native = llvm::json::parse(d.getAs<StringAttr>("payload").getValue());
    if (!native)
      return native.takeError();
    row["native"] = std::move(*native);
    configs.push_back(std::move(row));
  }
  out << llvm::json::Value(llvm::json::Object{
      {"version", 2},
      {"grid",
       llvm::json::Array{
           intentdsl::block::gridExpression(fn->getAttr("block.grid")),
           std::max<int64_t>(
               1, llvm::count_if(fn.front(),
                                 [](Operation &op) {
                                   return op.getName().getStringRef() ==
                                          "triton_src.output_partition";
                                 })),
           1}},
      {"entry", "kernel"},
      {"source", ""},
      {"domain", intentdsl::publishDomain(fn)},
      {"abi", std::move(*args)},
      {"rows", std::move(configs)},
      {"topology", fn->getAttrOfType<StringAttr>("block.topology").str()},
      {"guard",
       llvm::json::Object{
           {"min_width",
            fn->getAttrOfType<IntegerAttr>("triton_src.min_width").getInt()},
           {"max_width",
            fn->getAttrOfType<IntegerAttr>("triton_src.max_width").getInt() >= 0
                ? llvm::json::Value(
                      fn->getAttrOfType<IntegerAttr>("triton_src.max_width")
                          .getInt())
                : llvm::json::Value(nullptr)}}}});
  return llvm::Error::success();
}
llvm::Error describeArtifact(func::FuncOp fn, const TargetProfile &profile,
                             llvm::raw_pwrite_stream &out) {
  SmallVector<char> buffer;
  llvm::raw_svector_ostream os(buffer);
  if (auto err = describeKernel(fn, profile, os))
    return err;
  auto pkg = llvm::json::parse(StringRef(buffer.data(), buffer.size()));
  if (!pkg)
    return pkg.takeError();
  auto enabled = fn->getAttrOfType<BoolAttr>("triton_src.enable_fp_fusion");
  if (!enabled)
    return llvm::createStringError("missing Triton FP fusion binding");
  (*pkg->getAsObject())["enable_fp_fusion"] = enabled.getValue();
  if (fn->hasAttr("triton_src.group_issue"))
    (*pkg->getAsObject())["paired_warpgroup"] = true;
  llvm::json::Array descriptors;
  auto *cap = profile.services.get<intentdsl::itsrc::TritonTarget>();
  auto verified = fn.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "triton_src.make_desc")
      return WalkResult::advance();
    bool host = op->hasAttrOfType<UnitAttr>("triton_src.host");
    if (host != hostDescriptor(fn, op, cap))
      return WalkResult::interrupt();
    if (host) {
      auto slot = cast<BlockArgument>(op->getOperand(0)).getArgNumber();
      auto dims = [&](StringRef name) {
        return llvm::json::Array(op->getAttrOfType<DenseI64ArrayAttr>(name).asArrayRef());
      };
      descriptors.push_back(llvm::json::Object{
          {"slot", slot}, {"shape", dims("view_shape")},
          {"strides", dims("view_strides")}, {"block_shape", dims("block_shape")}});
    }
    return WalkResult::advance();
  });
  if (verified.wasInterrupted())
    return llvm::createStringError("Triton descriptor disagrees with its launch slot");
  if (!descriptors.empty())
    (*pkg->getAsObject())["host_descriptors"] = std::move(descriptors);
  if (auto *pre = pkg->getAsObject()->getObject("pre_stage")) {
    auto name = pre->getString("entry");
    auto functions = fn->getParentOfType<ModuleOp>().getOps<func::FuncOp>();
    auto stage = llvm::find_if(functions, [&](func::FuncOp stage) {
      auto entry = stage->getAttrOfType<StringAttr>("block.entry");
      return name && entry && entry.getValue() == *name;
    });
    if (stage == functions.end())
      return llvm::createStringError("missing Triton companion entry");
    (*pre)["enable_fp_fusion"] =
        (*stage)->getAttrOfType<BoolAttr>("triton_src.enable_fp_fusion").getValue();
  }
  out << *pkg;
  return llvm::Error::success();
}
} // namespace
static LogicalResult verifyBoundary(ModuleOp m, const TargetProfile &profile,
                                    StringRef phase) {

  SmallVector<func::FuncOp, 2> fns(m.getOps<func::FuncOp>());
  if (fns.empty())
    return failure();
  for (auto f : fns)
    if (f.empty() || f.front().empty())
      return failure();
  bool isSplitModule = fns.size() > 1;
  auto fn = callableEntry(m);
  if (!fn)
    return m.emitError("expected exactly one Triton kernel entry");
  bool blockTiles = phase == "legal" &&
                    fn.front().front().getName().getStringRef() == "block.tile_program";
  if (isSplitModule &&
      failed(intentdsl::block::verifyCompanionStages(
          fns, fn, "block.entry",
          blockTiles ? "block.tile_program" : "triton_src.tile_program")))
    return failure();
  if (phase != "callable") {
    if (std::distance(m.getBody()->begin(), m.getBody()->end()) !=
        static_cast<ptrdiff_t>(fns.size()))
      return failure();
  } else {
    if (!m->getAttrOfType<StringAttr>("triton_src.package"))
      return failure();
    std::set<std::string> declaredResources;
    bool seenFunc = false;
    for (auto &top : m.getBody()->without_terminator()) {
      if (isa<func::FuncOp>(top)) {
        seenFunc = true;
        continue;
      }
      if (seenFunc || top.getName().getStringRef() != "triton_src.runtime_source")
        return top.emitError("unexpected module-level operation"), failure();
      auto impl = top.getAttrOfType<FlatSymbolRefAttr>("implementation");
      if (!impl)
        return top.emitError("missing runtime_source implementation"),
               failure();
      if (auto err = profile.checkImplementation(impl.getValue()))
        return top.emitError() << llvm::toString(std::move(err)), failure();
      auto &c = profile.implementations.at(impl.getValue().str());
      if (c.source != ImplementationSource::Runtime ||
          !declaredResources.insert(c.resource).second)
        return top.emitError("invalid or duplicate runtime_source"), failure();
    }
    std::set<std::string> usedResources;
    m.walk([&](Operation *op) {
      if (auto attr = op->getAttrOfType<StringAttr>("intent.implementation")) {
        auto it = profile.implementations.find(attr.getValue().str());
        if (it != profile.implementations.end() &&
            it->second.source == ImplementationSource::Runtime)
          usedResources.insert(it->second.resource);
      }
    });
    if (declaredResources != usedResources)
      return fn.emitError(
                 "runtime_source declarations disagree with bound operations"),
             failure();
  }
  auto tritonCap = profile.services.get<intentdsl::itsrc::TritonTarget>();
  for (auto f : fns) {
    if (!tritonCap || f->hasAttr("triton_src.tma") != tritonCap->permitTma)
      return f.emitError("invalid Triton TMA transfer capability"), failure();
    if (phase == "callable" && failed(verifyTritonCarryAndLoops(f)))
      return failure();
    if (phase == "callable" &&
        (failed(verifyPairedMma(f, profile)) || failed(verifyWarpProducts(f, profile))))
      return failure();
  }
  if (blockTiles) {
    for (auto f : fns)
      if (failed(intentdsl::block::verifyTileProgram(f, profile, {})))
        return failure();
    return success();
  }
  if (isSplitModule) {
    for (auto f : fns)
      if (failed(verifyTileProgram(f, profile)))
        return failure();
    return success();
  }
  if (fn.front().front().getName().getStringRef() == "triton_src.tile_program")
    return phase == "callable" ? verifyTileProgram(fn, profile) : failure();
  if (intentdsl::kir::orderedOwners(fn)) {
    if (failed(intentdsl::block::verifyOwnerMap(fn, profile, "triton_src",
                                                "realized")))
      return failure();
    auto tmaWalk = fn.walk([&](Operation *op) {
      if (op->hasAttr("triton_src.panel_tma") !=
          tritonOwnerPanelTma(op, fn, tritonCap->permitTma, tritonCap->shiftedPanelBytes)) {
        op->emitError("Triton panel TMA disagrees with layout");
        return WalkResult::interrupt();
      }
      if (op->hasAttr("triton_src.page_tma") !=
          tritonPagePermitsTma(op, fn, tritonCap->permitTma)) {
        op->emitError("Triton page TMA disagrees with layout");
        return WalkResult::interrupt();
      }
      if (op->hasAttr("triton_src.owner_tma")) {
        op->emitError("outer owner rectangles do not use Triton descriptors");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return success(!tmaWalk.wasInterrupted());
  }
  return fn.emitError("expected an owner, tile, or matrix program");
}
void matrixIssues(Pipeline &);
void addressOptimization(Pipeline &);
void bind(Pipeline &unit) {
  intentdsl::kir::registerApproximateExp(unit, "triton@fragments");
  for (auto format : {"bf16", "f16", "fp8"})
    intentdsl::kir::registerDotSemantics(
        unit, "triton", format, "NVIDIA PTX matrix multiply-accumulate",
        "unspecified",
        "PTX ISA, Warp Level Matrix Multiply-Accumulate Instructions, mma "
        "Precision and rounding: accumulation order and handling of subnormal "
        "inputs unspecified; CUDA Tile mma use_fast_acc is a separate "
        "accumulation option.");
  unit.semantics.push_back({"fp32-dot", "NVIDIA f32 dot operands", "tl.dot(input_precision)", "tf32",
      "Triton language dot: default NVIDIA input_precision=tf32",
      [](const TargetProfile &, const llvm::json::Object &o) -> std::optional<SemanticChoice> {
        bool high = o.getString("float32_matmul_precision") == "high";
        return SemanticChoice{high ? "tf32" : "ieee", high ? "configuration" : "author-language default",
                              "tl.dot(input_precision)", high ? "Explicit high precision mode" :
                              "PyTorch highest requires full f32 inputs"};
      }});
  unit.semantics.push_back(
      {"fp8-fast-accum",
        "NVIDIA FP8 dot accumulation",
        "torch._scaled_mm(use_fast_accum) / Inductor USE_FAST_ACCUM",
        "false",
        "aten::_scaled_mm(..., bool use_fast_accum=False); "
        "torch._inductor.kernel.mm (use_fast_accum=False) and "
        "torch/_inductor/codegen/triton_mm.py.jinja / "
        "triton_epilogue_scaled_mm.py.jinja (USE_FAST_ACCUM=False promotes "
        "each tile accumulation to FP32). Triton SM90 "
        "triton/backends/nvidia/compiler.py defaults "
        "max_num_imprecise_acc_default=2**30; emitting "
        "tl.dot(..., max_num_imprecise_acc=0) matches the PyTorch/Inductor "
        "default.",
        [](const TargetProfile &p,
           const llvm::json::Object &) -> std::optional<SemanticChoice> {
          if (p.name != "triton")
            return std::nullopt;
          return SemanticChoice{"false", "reference",
                                "tl.dot(max_num_imprecise_acc=0)", ""};
        }});
  matrixIssues(unit);
  addressOptimization(unit);
  tileContracts(unit);
  unit.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::itsrc::ItsrcDialect>();
  };
  registerShortReduction(unit);
  for (StringRef phase : {"legal", "fragments", "callable"}) {
    if (phase == "fragments") {
      DialectGate gate;
      registerOwnerFragments(unit, gate);
      unit.boundaries.push_back(
          {"fragments",
            [](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
              auto *om = p.services.get<intentdsl::block::OwnerMachine>();
              intentdsl::block::expandOwnerPrograms(pm, "exits/triton",
                                                    tritonOwnerViews(om), p);
              return llvm::Error::success();
            },
            intentdsl::block::verifyOwnerFragments, std::move(gate)});
      continue;
    }
    unit.boundaries.push_back(
        {phase.str(),
          [phase](OpPassManager &pm,
                  const TargetProfile &profile) -> llvm::Error {
            if (phase == "legal")
              intentdsl::block::legalizeBlockMath(
                  pm, intentdsl::kir::MathTarget::Triton, profile);
            if (phase == "legal")
              legalize(pm, profile);
            else {
              pm.addPass(std::make_unique<BindCallable>(profile));
              simplifyStripDivisions(pm);
              intentdsl::kir::legalizeArithmetic(pm,intentdsl::kir::MathTarget::Triton);
            }
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &profile) {
            if (failed(verifyBoundary(m, profile, phase)))
              return failure();
            if (phase == "legal")
              return success();
            auto fn = callableEntry(m);
            llvm::SmallVector<char> expected;
            llvm::raw_svector_ostream os(expected);
            if (auto err = describeArtifact(fn, profile, os))
              return fn.emitError() << llvm::toString(std::move(err)),
                     failure();
            auto package = m->getAttrOfType<StringAttr>("triton_src.package");
            if (!package || package.getValue() !=
                                StringRef(expected.data(), expected.size()))
              return fn.emitError("Triton package disagrees with the verified "
                                  "entry ABI or launch rows"),
                     failure();
            return success();
          }});
  }
  ExitImplementation exit;
  exit.capabilities = capabilities;
  exit.terminal = tritonPrinter();
  unit.exit =
      std::move(exit);
}
} // namespace intentdsl::triton_pipeline
