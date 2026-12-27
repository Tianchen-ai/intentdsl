#include "../capabilities/Index.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OrderedPanel.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/StorageLayout.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::cutile_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;
namespace {
using intentdsl::block::validCollectiveElement;
using intentdsl::block::validMomentTuple;
using intentdsl::block::validReducedShape;
} // namespace
void registerContracts(Pipeline &unit) {
  // All functions are pure, lane-preserving maps. Let the normal terminal
  // resource pass include a helper just once, even with several call sites.
  for (StringRef name : {"erf", "erfc", "lgamma", "i0"}) {
    ImplementationContract c;
    c.name = ("math-" + name).str();
    c.operation = ("ct_src." + name).str();
    c.symbol = ("tile_" + name).str();
    c.source = ImplementationSource::Runtime;
    c.resource = name == "i0" ? "runtime/cutile/kernels/bessel.py"
                 : name == "lgamma" ? "runtime/cutile/kernels/lgamma.py"
                                    : "runtime/cutile/kernels/erf.py";
    c.operands = "one binary32 scalar or statically shaped tile";
    c.layout = "identity on logical coordinates";
    c.accumulator = name == "i0"
                        ? "FP32 positive series, FP64 Chebyshev tail"
                        : "FP32 range reduction and polynomial evaluation";
    c.effects = "register values only";
    c.numerical = "elementwise binary32 special function, no input permutation";
    c.estimator = "exits/cutile::collective-steps";
    c.costParameters = {"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::None;
    tc.shape.minOperands = tc.shape.maxOperands = 1;
    tc.shape.minResults = tc.shape.maxResults = 1;
    tc.operandTypes = tc.resultTypes = {ScalarTypeKind::F32};
    c.typed = std::move(tc);
    c.available = [](const TargetProfile &) { return llvm::Error::success(); };
    c.verify = [](Operation *op) {
      if (!isMemoryEffectFree(op) || op->getNumOperands() != 1 ||
          op->getNumResults() != 1)
        return failure();
      Type ty = op->getOperand(0).getType();
      auto tile = dyn_cast<RankedTensorType>(ty);
      return success(ty == op->getResult(0).getType() &&
                     (ty.isF32() || (tile && tile.hasStaticShape() &&
                                      tile.getElementType().isF32())));
    };
    unit.implementations.push_back(std::move(c));
  }
  for (auto [name, op, builtin] :
       {std::tuple{"native-dot", "tile_dot", "ct.mma"},
        {"scaled-mma", "scaled_mma", "ct.mma_scaled"},
        {"row-collective", "tile_reduce", "ct.sum/ct.max/ct.min"},
        {"joint-row-sums", "row_sums", "ct.reduce"},
        {"stable-row-pick", "stable_row_pick", "pick_earlier_max"},
        {"radix-counts", "tile_histogram", "count_radix_tiles"},
        {"radix-groups", "radix_groups", "radix_groups"},
        {"inclusive-scan", "scan_sum", "ct.cumsum"},
        {"sorted-run-scan", "run_length_scan", "ct.scan"},
        {"moments-collection", "summary_collect", "merge_moments"},
        {"moments-reduction", "summary_reduce", "merge_moments"},
        {"random", "uniform", "uniform_at"},
        {"random-quad", "uniform_quad", "uniform_quad"}}) {
    ImplementationContract c;
    c.name = name;
    c.operation = "ct_src." + std::string(op);
    c.symbol = builtin;
    auto n = StringRef(name);
    bool dot = n == "scaled-mma" || n == "native-dot";
    bool random = n == "random" || n == "random-quad";
    if (n == "moments-reduction" || n == "moments-collection" || random) {
      c.source = ImplementationSource::Runtime;
      c.resource = random ? "runtime/cutile/kernels/philox.py"
                          : "runtime/cutile/kernels/moments.py";
    }
    c.operands = dot ? "M x K, K x N after projected transpose"
                     : "typed fragment with the operation's declared inputs";
    c.layout = dot ? "matrix tiles; MX scales grouped on the contracted axis"
                   : "logical member order";
    c.accumulator = n == "scaled-mma" ? "FP32" : dot ? "FP32, FP64 or INT32"
                                                      : "declared element or Welford tuple";
    c.effects = "register values only";
    c.numerical =
        dot ? "signed INT8 or floating matrix accumulation; MX scales use E8M0"
            : "preserve the declared algebra, counter order and mask";
    c.estimator =
        dot ? "exits/cutile::matrix-issues" : "exits/cutile::collective-steps";
    c.costParameters = dot ? std::vector<std::string>{"M", "N", "K"}
                           : std::vector<std::string>{"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::None;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    if (dot) {
      tc = intentdsl::block::matrixTileContract(n == "scaled-mma");
    } else if (n == "radix-counts" || n == "radix-groups") {
      c.source = ImplementationSource::Runtime;
      c.resource = "runtime/cutile/kernels/radix_counts.py";
      c.operands = "signed i32 keys and parallel i1 activity";
      c.layout = "four 128-key strips, each with two 16-way radix indicators";
      c.accumulator = "int8 indicator products accumulated in int32";
      c.numerical = n == "radix-groups"
          ? "four exact i32 partials scaled by 16384, each with at most 128 votes"
          : "exact unit counts for active keys in [0,bins), at most 512 votes";
      tc.shape.minOperands = tc.shape.maxOperands = 2;
      tc.shape.operandRanks = {1, 1};
      tc.shape.resultRanks = {n == "radix-groups" ? 2 : 1};
      tc.operandTypes = {ScalarTypeKind::I32, ScalarTypeKind::I1};
      tc.resultTypes = {ScalarTypeKind::I32};
    } else if (n == "stable-row-pick") {
      c.source = ImplementationSource::Runtime;
      c.resource = "runtime/cutile/kernels/stable_pick.py";
      c.operands = "equally shaped i32 ranks and i32 payloads";
      c.layout = "complete rows in logical member order";
      c.accumulator = "rank, local position and payload";
      c.numerical = "maximum signed rank, then minimum position, preserve winner bits";
      tc.shape.minOperands = tc.shape.maxOperands = 2;
      tc.shape.minResults = tc.shape.maxResults = 2;
      tc.shape.operandRanks = {2, 2};
      tc.shape.resultRanks = {1, 1};
      tc.operandTypes = tc.resultTypes = {ScalarTypeKind::I32};
    } else if (n == "joint-row-sums") {
      c.operands = "independent equally shaped FP32 member tiles";
      c.layout = "rows by members, one output vector per input tile";
      c.accumulator = "componentwise FP32 addition";
      c.numerical = "regroup within each segment on the same axis with positive zero identities";
      tc.shape.minOperands = tc.shape.minResults = 2;
      tc.shape.maxResults.reset();
      tc.operandTypes = tc.resultTypes = {ScalarTypeKind::F32};
    } else if (n == "moments-collection") {
      tc.shape.minOperands = tc.shape.maxOperands = 3;
      tc.shape.operandRanks = {2, 2, 2};
      tc.operandTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
      tc.resultTypes = {ScalarTypeKind::Any};
    } else if (n == "moments-reduction") {
      tc.shape.minOperands = 2;
      tc.shape.maxOperands = 2;
      tc.shape.operandRanks = {2, 2};
      tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::I1};
      tc.resultTypes = {ScalarTypeKind::Any};
    } else if (random) {
      tc.shape.minOperands = 2;
      tc.shape.maxOperands = 2;
      tc.operandTypes = {ScalarTypeKind::I64};
      tc.resultTypes = {ScalarTypeKind::F32};
    } else if (n == "sorted-run-scan") {
      tc.shape.minOperands = tc.shape.maxOperands = 2;
      tc.shape.operandRanks = {1, 1};
      tc.shape.resultRanks = {1};
      tc.shape.sameFirstOperandAndResultShape = true;
      tc.operandTypes = tc.resultTypes = {ScalarTypeKind::I32};
      c.numerical = "inclusive integer sums over equal adjacent sorted keys";
    } else if (n == "inclusive-scan") {
      tc.shape.minOperands = 1;
      tc.shape.maxOperands = 1;
      tc.shape.operandRanks = {2};
      tc.shape.resultRanks = {2};
      tc.shape.sameFirstOperandAndResultShape = true;
      tc.operandTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
      tc.resultTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    } else {
      tc = intentdsl::block::collectiveTileContract();
    }
    c.typed = std::move(tc);
    c.available = [scaled = n == "scaled-mma", counts = n.starts_with("radix-")](
                      const TargetProfile &profile) -> llvm::Error {
      auto cap = profile.services.get<intentdsl::cutile::ArrayIndices>();
      if (!cap || (scaled && !cap->scaledMma))
        return llvm::createStringError("missing cuTile target capability");
      auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
      if (counts && (!machine || !machine->countStrip))
        return llvm::createStringError("unavailable cuTile radix counts");
      return llvm::Error::success();
    };
    c.verify = [dot](Operation *op) -> LogicalResult {
      if (dot)
        return intentdsl::cutile::matrixOperands.verify(op);
      if (op->getName().stripDialect() == "stable_row_pick") {
        if (!isMemoryEffectFree(op) || op->getNumOperands() != 2 ||
            op->getNumResults() != 2)
          return failure();
        auto tile = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        return success(tile && tile.hasStaticShape() && tile.getRank() == 2 &&
                       tile.getElementType().isSignlessInteger(32) &&
                       llvm::isPowerOf2_64(tile.getDimSize(0)) &&
                       llvm::isPowerOf2_64(tile.getDimSize(1)) &&
                       tile.getDimSize(1) <= INT32_MAX &&
                       op->getOperand(1).getType() == tile &&
                       op->getResult(0).getType() == op->getResult(1).getType() &&
                       validReducedShape(tile, 1, op->getResult(0).getType()));
      }
      if (op->getName().stripDialect() == "row_sums") {
        if (!isMemoryEffectFree(op) || op->getNumOperands() < 2 ||
            op->getNumOperands() != op->getNumResults())
          return failure();
        auto tile = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        return success(tile && tile.hasStaticShape() && tile.getRank() == 2 &&
                       tile.getElementType().isF32() && tile.getDimSize(0) > 0 &&
                       tile.getDimSize(1) > 0 && llvm::isPowerOf2_64(tile.getDimSize(1)) &&
                       llvm::all_of(op->getOperandTypes(), [&](Type t) { return t == tile; }) &&
                       llvm::all_of(op->getResultTypes(), [&](Type t) {
                         return validReducedShape(tile, 1, t);
                       }));
      }
      if (!isMemoryEffectFree(op) || op->getNumResults() != 1)
        return failure();
      auto n = op->getName().stripDialect();
      if (n == "tile_histogram" || n == "radix_groups") {
        if (op->getNumOperands() != 2)
          return failure();
        auto keys = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        auto mask = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
        auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
        auto bins = op->getAttrOfType<IntegerAttr>("bins");
        return success(keys && mask && out && bins &&
                       keys.getShape() == ArrayRef<int64_t>{512} &&
                       mask.getShape() == keys.getShape() &&
                       keys.getElementType().isSignlessInteger(32) &&
                       mask.getElementType().isSignlessInteger(1) &&
                       bins.getInt() >= 64 && bins.getInt() <= 256 &&
                       llvm::isPowerOf2_64(bins.getInt()) &&
                       (n == "radix_groups"
                            ? out.getShape() == ArrayRef<int64_t>{4, bins.getInt()}
                            : out.getShape() == ArrayRef<int64_t>{bins.getInt()}) &&
                       out.getElementType().isSignlessInteger(32));
      }
      if (n == "run_length_scan") {
        auto t = dyn_cast<RankedTensorType>(op->getResult(0).getType());
        auto dir = op->getAttrOfType<IntegerAttr>("reverse");
        return success(t && t.getRank() == 1 && t.hasStaticShape() &&
                       llvm::isPowerOf2_64(t.getDimSize(0)) &&
                       t.getElementType().isInteger(32) && dir &&
                       (dir.getInt() == 0 || dir.getInt() == 1) &&
                       llvm::all_of(op->getOperandTypes(),
                                    [&](Type x) { return x == t; }));
      }
      if (n == "summary_collect") {
        if (op->getNumOperands() != 3) return failure();
        auto count = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        auto mean = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
        return success(count && mean && count.getRank() == 2 &&
                       count.getElementType().isInteger(32) && mean.getElementType().isF32() &&
                       count.getShape() == mean.getShape() && op->getOperand(2).getType() == mean &&
                       validMomentTuple(op->getResult(0).getType(), count.getShape().take_front(1)));
      }
      if (n == "summary_reduce") {
        if (op->getNumOperands() != 2)
          return failure();
        auto samples = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        auto mask = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
        if (!samples || !mask || samples.getRank() != 2 ||
            !samples.getElementType().isF32() ||
            !mask.getElementType().isInteger(1) ||
            samples.getShape() != mask.getShape())
          return failure();
        return success(validMomentTuple(op->getResult(0).getType(),
                                        samples.getShape().take_front(1)));
      }
      if (n == "uniform" || n == "uniform_quad") {
        if (op->getNumOperands() != 2)
          return failure();
        Type position = op->getOperand(1).getType();
        Type value = op->getResult(0).getType();
        if (!op->getOperand(0).getType().isUnsignedInteger(64))
          return failure();
        if (auto tile = dyn_cast<RankedTensorType>(position)) {
          if (n == "uniform_quad" &&
              (tile.getRank() != 2 || !tile.hasStaticShape() ||
               tile.getDimSize(1) < 4 || tile.getDimSize(1) % 4))
            return failure();
          Type element = tile.getElementType();
          return success((element.isInteger(64) || element.isUnsignedInteger(64)) &&
                         value == tile.clone(Float32Type::get(op->getContext())));
        }
        return success(n == "uniform" && position.isInteger(64) && value.isF32());
      }
      if (op->getNumOperands() != 1)
        return failure();
      auto input = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!input || input.getRank() < 1)
        return failure();
      if (n == "scan_sum") {
        return success(input.getRank() == 2 &&
                       op->getResult(0).getType() == input &&
                       (input.getElementType().isInteger(32) ||
                        input.getElementType().isF32()));
      }
      if (n == "tile_reduce") {
        auto axAttr = op->getAttrOfType<IntegerAttr>("axis");
        auto alg = op->getAttrOfType<StringAttr>("algebra");
        if (!axAttr || !alg || !validCollectiveElement(input.getElementType()) ||
            !(alg == "min" || alg == "max" || alg == "sum"))
          return failure();
        int64_t ax = axAttr.getInt();
        if (ax < 0 || ax >= input.getRank())
          return failure();
        if (input.getDimSize(ax) <= 0 ||
            !llvm::isPowerOf2_64(input.getDimSize(ax)))
          return failure();
        return success(
            validReducedShape(input, ax, op->getResult(0).getType()));
      }
      return failure();
    };
    unit.implementations.push_back(std::move(c));
  }
  {
    ImplementationContract ac;
    ac.name = "rectangular-atomic-add";
    ac.operation = "ct_src.rect_atomic_add";
    ac.symbol = "ct.TiledView.atomic_store_add";
    ac.source = ImplementationSource::Builtin;
    ac.minimum = Reuse::Native;
    ac.operands = "FP16 destination, rounded FP16 contribution, two tile coordinates";
    ac.layout = "complete aligned rank-two tile, row-major inner axis";
    ac.accumulator = "one FP16 update per element";
    ac.effects = "device-scope atomic addition with no old-value consumer";
    ac.numerical = "parallel relaxed updates, rounding at each publication";
    ac.estimator = "exits/cutile::collective-steps";
    ac.costParameters = {"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::ReadWrite;
    tc.shape.minOperands = tc.shape.maxOperands = 4;
    tc.shape.minResults = tc.shape.maxResults = 0;
    tc.operandTypes = {ScalarTypeKind::F16, ScalarTypeKind::I64};
    tc.accumulatorTypes = {ScalarTypeKind::F16};
    ac.typed = std::move(tc);
    ac.available = [](const TargetProfile &profile) -> llvm::Error {
      if (!profile.services.get<intentdsl::block::AtomicPanelIssue>())
        return llvm::createStringError("missing rectangular atomic transfer capability");
      return llvm::Error::success();
    };
    ac.verify = [](Operation *op) {
      auto mem = dyn_cast<MemRefType>(op->getOperand(0).getType());
      auto tile = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
      return success(mem && mem.getRank() == 2 && mem.getElementType().isF16() &&
                     tile && tile.hasStaticShape() && tile.getRank() == 2 &&
                     tile.getElementType() == mem.getElementType() &&
                     op->getParentOp()->hasAttr("block.atomic_panels"));
    };
    unit.implementations.push_back(std::move(ac));
  }
  {
    ImplementationContract ac;
    ac.name = "tile-atomic-add";
    ac.operation = "ct_src.tile_atomic_add";
    ac.symbol = "ct.atomic_add";
    ac.source = ImplementationSource::Builtin;
    ac.minimum = Reuse::Native;
    ac.operands = "target array, projected coordinate tuple, f32/i32 update, optional i1 mask";
    ac.layout = "global array coordinates with relaxed device-scope atomic RMW";
    ac.accumulator = "FP32 (with reassoc) or INT32";
    ac.effects = "global read-modify-write";
    ac.numerical = "associative/commutative relaxed atomic addition";
    ac.estimator = "exits/cutile::collective-steps";
    ac.costParameters = {"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::ReadWrite;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 4;
    tc.shape.minResults = 0;
    tc.shape.maxResults = 0;
    tc.operandTypes = {ScalarTypeKind::I1, ScalarTypeKind::I32,
                       ScalarTypeKind::I64, ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    ac.typed = std::move(tc);
    ac.available = [](const TargetProfile &profile) -> llvm::Error {
      if (!profile.services.get<intentdsl::cutile::ArrayIndices>())
        return llvm::createStringError("missing cuTile target capability");
      return llvm::Error::success();
    };
    ac.verify = [](Operation *op) -> LogicalResult {
      if (op->getAttrOfType<StringAttr>("order") != "relaxed" ||
          op->getNumResults() != 0 ||
          (op->getNumOperands() != 3 && op->getNumOperands() != 4))
        return failure();
      auto mem = dyn_cast<MemRefType>(op->getOperand(0).getType());
      Type elem = getElementTypeOrSelf(op->getOperand(2).getType());
      auto shapeOf = [](Type t) -> ArrayRef<int64_t> {
        if (auto rt = dyn_cast<RankedTensorType>(t))
          return rt.getShape();
        return {};
      };
      if (!mem || mem.getElementType() != elem ||
          (!elem.isF32() && !elem.isInteger(32)) ||
          shapeOf(op->getOperand(1).getType()) !=
              shapeOf(op->getOperand(2).getType()))
        return failure();
      if (op->getNumOperands() == 4 &&
          (!getElementTypeOrSelf(op->getOperand(3).getType()).isInteger(1) ||
           shapeOf(op->getOperand(3).getType()) !=
               shapeOf(op->getOperand(1).getType())))
        return failure();
      if (elem.isF32()) {
        auto fm = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        if (!fm ||
            !bitEnumContainsAll(fm.getValue(), arith::FastMathFlags::reassoc))
          return failure();
      }
      return success();
    };
    unit.implementations.push_back(std::move(ac));
  }
  for (bool isXchg : {false, true}) {
    ImplementationContract ac;
    ac.name = isXchg ? "tile-atomic-xchg" : "tile-atomic-fetch-add";
    ac.operation = isXchg ? "ct_src.tile_atomic_xchg"
                          : "ct_src.tile_atomic_fetch_add";
    ac.symbol = isXchg ? "ct.atomic_xchg" : "ct.atomic_add";
    ac.source = ImplementationSource::Builtin;
    ac.minimum = Reuse::Native;
    ac.operands = "target array, projected coordinate tuple, f32/i32 operand, optional i1 mask";
    ac.layout = "global array coordinates with declared atomic order and scope";
    ac.accumulator = "FP32 (with reassoc) or INT32";
    ac.effects = "global read-modify-write";
    ac.numerical = isXchg ? "atomic exchange" : "atomic fetch-add";
    ac.estimator = "exits/cutile::collective-steps";
    ac.costParameters = {"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::ReadWrite;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 4;
    tc.shape.minResults = isXchg ? 0 : 1;
    tc.shape.maxResults = isXchg ? 0 : 1;
    tc.operandTypes = {ScalarTypeKind::I1, ScalarTypeKind::I32,
                       ScalarTypeKind::I64, ScalarTypeKind::F32};
    if (!isXchg)
      tc.resultTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    ac.typed = std::move(tc);
    ac.available = [](const TargetProfile &profile) -> llvm::Error {
      if (!profile.services.get<intentdsl::cutile::ArrayIndices>())
        return llvm::createStringError("missing cuTile target capability");
      return llvm::Error::success();
    };
    ac.verify = [isXchg](Operation *op) -> LogicalResult {
      if (op->getNumResults() != (isXchg ? 0u : 1u) ||
          (op->getNumOperands() != 3 && op->getNumOperands() != 4))
        return failure();
      auto ord = op->getAttrOfType<StringAttr>("order");
      auto sc = op->getAttrOfType<StringAttr>("scope");
      if (!ord || (ord != "relaxed" && ord != "acq_rel") || !sc ||
          (sc != "block" && sc != "device"))
        return failure();
      auto mem = dyn_cast<MemRefType>(op->getOperand(0).getType());
      Type elem = getElementTypeOrSelf(op->getOperand(2).getType());
      auto shapeOf = [](Type t) -> ArrayRef<int64_t> {
        if (auto rt = dyn_cast<RankedTensorType>(t))
          return rt.getShape();
        return {};
      };
      if (!mem || mem.getElementType() != elem ||
          (!elem.isF32() && !elem.isInteger(32)) ||
          shapeOf(op->getOperand(1).getType()) !=
              shapeOf(op->getOperand(2).getType()))
        return failure();
      if (!isXchg && op->getResult(0).getType() != op->getOperand(2).getType())
        return failure();
      if (op->getNumOperands() == 4 &&
          (!getElementTypeOrSelf(op->getOperand(3).getType()).isInteger(1) ||
           shapeOf(op->getOperand(3).getType()) !=
               shapeOf(op->getOperand(1).getType())))
        return failure();
      if (!isXchg && elem.isF32()) {
        auto fm = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        if (!fm ||
            !bitEnumContainsAll(fm.getValue(), arith::FastMathFlags::reassoc))
          return failure();
      }
      return success();
    };
    unit.implementations.push_back(std::move(ac));
  }
  {
    ImplementationContract lc;
    lc.name = "cublas-gemm";
    lc.operation = "ct_src.library_gemm";
    lc.symbol = "torch.matmul";
    lc.source = ImplementationSource::Builtin;
    lc.minimum = Reuse::Library;
    lc.operands = "2D contiguous lhs [M,K], materialized rhs workspace [K,N], output [M,N]";
    lc.layout = "row-major contiguous 2D device arrays";
    lc.accumulator = "FP32";
    lc.effects = "reads lhs and workspace, writes output on active CUDA stream";
    lc.numerical = "cuBLAS GEMM with FP32 accumulation";
    lc.estimator = "exits/cutile::matrix-issues";
    lc.costParameters = {"M", "N", "K"};
    TypedContract tc;
    tc.effects = EffectMask::ReadWrite;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 3;
    tc.shape.minResults = 0;
    tc.shape.maxResults = 0;
    tc.shape.operandRanks = {2, 2, 2};
    tc.operandTypes = {ScalarTypeKind::F16, ScalarTypeKind::BF16,
                       ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    lc.typed = std::move(tc);
    lc.available = [](const TargetProfile &profile) -> llvm::Error {
      if (!profile.services.get<intentdsl::block::MatrixTarget>())
        return llvm::createStringError("missing cuTile matrix capability");
      return llvm::Error::success();
    };
    lc.verify = [](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 3 || op->getNumResults() != 0)
        return failure();
      auto a = dyn_cast<MemRefType>(op->getOperand(0).getType());
      auto b = dyn_cast<MemRefType>(op->getOperand(1).getType());
      auto c = dyn_cast<MemRefType>(op->getOperand(2).getType());
      if (!a || !b || !c || a.getRank() != 2 || b.getRank() != 2 ||
          c.getRank() != 2)
        return failure();
      Type el = a.getElementType();
      return success((el.isF16() || el.isBF16() || el.isF32()) &&
                     b.getElementType() == el && c.getElementType() == el);
    };
    unit.implementations.push_back(std::move(lc));
  }
}
} // namespace intentdsl::cutile_pipeline
