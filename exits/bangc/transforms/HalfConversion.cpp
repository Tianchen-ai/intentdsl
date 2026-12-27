#include "../legalize/Rows.h"

#include "../legalize/LocalMap.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include <cmath>
#include <limits>

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::bangc_src {
using namespace mlir;
namespace {
int64_t literal(Value value) { return getConstantIntValue(value).value_or(-1); }

// Each panel occupies a disjoint subrange of one private allocation.
// Reject aliases through different descriptors as well as dynamic offsets.
bool independent(ArrayRef<Value> panels, ArrayRef<int64_t> counts) {
  Value pool;
  SmallVector<std::pair<int64_t, int64_t>> occupied;
  for (auto [view, count] : llvm::zip_equal(panels, counts)) {
    auto ptr = view.getDefiningOp<NramPtrOp>();
    if (!ptr || !cast<MemRefType>(view.getType()).getElementType().isF32())
      return false;
    auto storage = ptr.getStorage().getDefiningOp<NramBufferOp>();
    if (!storage || (pool && pool != ptr.getStorage()) ||
        !cast<MemRefType>(ptr.getStorage().getType())
             .getElementType()
             .isInteger(8))
      return false;
    pool = ptr.getStorage();
    int64_t start = literal(ptr.getByteOffset());
    if (start < 0 || start > INT32_MAX || start % 64)
      return false;
    int64_t end = start + count * sizeof(float);
    if (end > int64_t(storage.getElements()) ||
        llvm::any_of(occupied, [&](auto prior) {
          return prior.first < end && start < prior.second;
        }))
      return false;
    occupied.emplace_back(start, end);
  }
  return true;
}

// True means either NaN or a value with a clear sign bit (including +0).
// This fact is closed under add, multiply and divide, including overflow,
// Inf * 0 and 0 / 0. Negative zero itself can never seed the proof.
bool clearSignOrNaN(Value v, const DenseSet<Value> &known) {
  if (!v || !v.getType().isF32())
    return false;
  if (known.contains(v))
    return true;
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto f = dyn_cast<FloatAttr>(c.getValue()))
      return f.getValue().isNaN() || !f.getValue().isNegative();
  return false;
}

std::optional<int64_t> rowOf(Value v, Value base, int64_t rows, int64_t width) {
  auto addr = v.getDefiningOp<AddressOp>();
  if (!addr || addr.getBase() != base || addr.getCoords().size() != 1 ||
      addr.getStrides().size() != 1 ||
      literal(addr.getStrides().front()) != width ||
      addr.getPtr().getType() != base.getType())
    return {};
  int64_t row = literal(addr.getCoords().front());
  if (row < 0 || row >= rows)
    return {};
  return row;
}

// Scan the straight-line interval from a vector producer to this cast.
// Both automatic lowering and textual IR verification use this proof.
// Unknown writes, control flow, incomplete rows and a partial cast fail.
bool prove(Operation *castOp, Value src, Value dst, Value lanes,
           ConversionPatternRewriter *b = nullptr) {
  int64_t n = literal(lanes);
  auto output = dst.getDefiningOp<AddressOp>();
  if (n <= 0 || n % 64 || n > INT32_MAX / 4 ||
      !cast<MemRefType>(dst.getType()).getElementType().isF16() || !output ||
      !output.getBase().getDefiningOp<NramBufferOp>() ||
      !cast<MemRefType>(output.getBase().getType()).getElementType().isF16())
    return false;
  Operation *start = castOp->getPrevNode();
  while (start && !isa<RowExp2FtzOp, RowExpOp>(start))
    start = start->getPrevNode();
  // Both producers form a positive mantissa times positive powers of
  // two. Their underflow paths emit +0, and visible NaNs remain NaNs.
  if (!start || literal(start->getOperand(3)) != n ||
      literal(start->getOperand(4)) != n || start->getOperand(2) != src)
    return false;
  Value exponential = start->getOperand(0), scratch = start->getOperand(1);
  bool inPlace = exponential == src;
  if (inPlace && !isa<RowExp2FtzOp>(start))
    return false;
  DenseSet<Value> known;
  Value totals;
  int64_t rows = 0, width = 0;
  DenseSet<int64_t> written;
  for (Operation *op = start->getNextNode(); op != castOp;
       op = op->getNextNode()) {
    // Conversion delays erasure until the enclosing rewrite succeeds.
    // The terminal verifier takes the same path without pending rewrites.
    if (b && isa<dsa::LocalMapOp, dsa::PanelReduceOp, dsa::LoadElementOp,
                 dsa::FenceOp, dsa::LinearAddressOp>(op))
      continue;
    if (auto fold = dyn_cast<RowReduceOp>(op)) {
      rows = literal(fold.getMembers());
      width = literal(fold.getPitch());
      if (totals || fold.getReduction() != RowReduction::Sum ||
          fold.getInput() != exponential ||
          fold.getScratch() != scratch || rows <= 0 || width <= 0 ||
          width % 64 || n % rows || n / rows != width ||
          literal(fold.getLive()) != width ||
          !(inPlace ? independent({src, scratch, fold.getOut()}, {n, n, rows})
                    : independent({src, exponential, scratch, fold.getOut()},
                                  {n, n, n, rows})))
        return false;
      totals = fold.getOut();
    } else if (auto load = dyn_cast<LoadScalarOp>(op)) {
      int64_t index = literal(load.getIndex());
      if (totals && load.getPtr() == totals && index >= 0 && index < rows)
        known.insert(load.getResult());
    } else if (auto map = dyn_cast<VecScalarOp>(op)) {
      if (!totals ||
          (map.getOp() != VecScalarOpcode::Mul &&
           map.getOp() != VecScalarOpcode::Add) ||
          literal(map.getLanes()) != width ||
          !clearSignOrNaN(map.getScalar(), known) ||
          !rowOf(map.getSrc(), exponential, rows, width))
        return false;
      auto r = rowOf(map.getDst(), src, rows, width);
      // Overwriting a source row is safe only for its own unique update.
      if (!r || (inPlace && rowOf(map.getSrc(), exponential, rows, width) != r) ||
          !written.insert(*r).second)
        return false;
    } else if (auto div = dyn_cast<VecDivRnOp>(op)) {
      if (!totals || div.getMode() != DivisionOperands::VS ||
          literal(div.getLanes()) != width || literal(div.getLive()) != width ||
          div.getScratch() != scratch || !clearSignOrNaN(div.getRhs(), known) ||
          !rowOf(div.getLhs(), exponential, rows, width) ||
          !independent({src, exponential, scratch, totals},
                       {n, n, std::max(n, 5 * width), rows}))
        return false;
      auto r = rowOf(div.getDst(), src, rows, width);
      if (!r || !written.insert(*r).second)
        return false;
    } else if (isa<arith::AddFOp, arith::DivFOp, arith::MulFOp>(op)) {
      if (llvm::all_of(op->getOperands(), [&](Value val) {
            return clearSignOrNaN(b ? b->getRemappedValue(val) : val, known);
          }))
        known.insert(op->getResult(0));
    } else if (!isa<SyncOp>(op) &&
               (op->getNumRegions() || !isMemoryEffectFree(op))) {
      return false;
    }
  }
  return totals && int64_t(written.size()) == rows;
}

} // namespace

// Derive a conditional absolute bound on each private row. These facts are
// meaningful only when the checked maximum returned true. Replay must derive
// the same bounds from memory definitions, never from a user-supplied flag.
namespace {
constexpr StringLiteral checkedPeak = "exits/bangc::checked-panel-max";

bool validWidening(CheckedPanelMaxOp peak) {
  auto widen = dyn_cast_or_null<VecF16ToF32Op>(peak->getPrevNode());
  auto raw = peak.getRaw().getDefiningOp<AddressOp>();
  int64_t rows = literal(peak.getMembers()), width = literal(peak.getPitch());
  if (!widen || widen.getDst() != peak.getInput() || widen.getSrc() != peak.getRaw() ||
      !raw || !raw.getBase().getDefiningOp<NramBufferOp>() ||
      !getElementTypeOrSelf(raw.getBase()).isF16() ||
      !getElementTypeOrSelf(peak.getRaw()).isF16() ||
      rows < 2 || rows > 16 || width < 256 || width >= 65536 || width % 128 ||
      literal(widen.getLanes()) != rows * width)
    return false;
  return independent({peak.getInput(), peak.getScratch(), peak.getOut()},
                     {rows * width, rows * width, rows});
}

SmallVector<Operation *> provenUses(CheckedPanelMaxOp peak, Operation *replaced = nullptr) {
  SmallVector<Operation *> uses;
  if (!validWidening(peak))
    return uses;
  int64_t rows = literal(peak.getMembers()), width = literal(peak.getPitch());
  int64_t n = rows * width;
  Value scratch = peak.getScratch(), stats = peak.getOut();
  SmallVector<Value> buffers{peak.getInput(), scratch, stats};
  SmallVector<int64_t> sizes{n, n, rows};
  DenseMap<Value, SmallVector<double>> magnitudes;
  DenseMap<Value, double> scalars;
  // The strict bound is on binary16 inputs. At a normal power of two
  // the preceding representable value is limit * (1 - 2^-11). Keep this
  // slack when rounding subsequent arithmetic bounds outwards.
  double maximum = double(peak.getMagnitudeLimit()) * (1. - 0x1p-11);
  magnitudes[peak.getInput()].assign(rows, maximum);
  auto addPanel = [&](Value panel) {
    if (panel == scratch || panel == stats)
      return false;
    if (magnitudes.count(panel))
      return true;
    buffers.push_back(panel);
    sizes.push_back(n);
    if (!independent(buffers, sizes))
      return false;
    magnitudes[panel].assign(rows, -1.);
    return true;
  };
  auto scalarBound = [&](Value v) -> double {
    if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
      if (auto f = dyn_cast<FloatAttr>(c.getValue()); f && f.getValue().isFinite())
        return std::abs(f.getValueAsDouble());
    }
    auto known = scalars.find(v);
    return known == scalars.end() ? -1. : known->second;
  };
  auto baseOf = [](Value v) -> Value {
    auto addr = v.getDefiningOp<AddressOp>();
    return addr ? addr.getBase() : Value{};
  };
  Value positive;
  bool haveMaxima = true;
  for (auto *op = peak->getNextNode(); op; op = op->getNextNode()) {
    if (op == replaced)
      continue;
    if (auto load = dyn_cast<LoadScalarOp>(op)) {
      int64_t i = literal(load.getIndex());
      if (haveMaxima && load.getPtr() == stats && i >= 0 && i < rows)
        scalars[load.getResult()] = maximum;
    } else if (auto mx = dyn_cast<arith::MaxNumFOp>(op)) {
      auto negativeInfinity = [](Value v) {
        auto c = v.getDefiningOp<arith::ConstantOp>();
        auto f = c ? dyn_cast<FloatAttr>(c.getValue()) : FloatAttr{};
        return f && f.getValue().isInfinity() && f.getValue().isNegative();
      };
      auto a = scalarBound(mx.getLhs()), b = scalarBound(mx.getRhs());
      if (negativeInfinity(mx.getLhs())) a = b;
      if (negativeInfinity(mx.getRhs())) b = a;
      if (a >= 0 && b >= 0)
        scalars[mx.getResult()] = std::max(a, b);
    } else if (isa<VecAddNegatedScalarOp, VecShiftScaleOp, VecScalarOp>(op)) {
      auto map = dyn_cast<VecScalarOp>(op);
      if (positive || (map && map.getOp() != VecScalarOpcode::Mul &&
                       map.getOp() != VecScalarOpcode::Add))
        break;
      double scale = scalarBound(op->getOperand(2));
      if (scale < 0 || !op->getOperand(2).getType().isF32())
        break;
      auto dst = op->getOperand(0), src = op->getOperand(1);
      auto step = literal(op->getOperand(3));
      Value from = step == n ? src : baseOf(src);
      Value to = step == n ? dst : baseOf(dst);
      if (!from || !to || !magnitudes.count(from) || !addPanel(to))
        break;
      int64_t begin = 0, end = rows;
      if (step != n) {
        auto i = rowOf(src, from, rows, width);
        if (step != width || !i || i != rowOf(dst, to, rows, width))
          break;
        begin = *i;
        end = *i + 1;
      }
      for (int64_t i = begin; i < end; ++i) {
        double x = magnitudes[from][i];
        if (x < 0)
          return uses;
        double y = map && map.getOp() == VecScalarOpcode::Mul ? x * scale : x + scale;
        if (!(y <= 128.))
          return uses;
        // Round the bound outwards even if the vector instruction rounds up.
        y = std::nextafter(float(y), std::numeric_limits<float>::infinity());
        if (auto pair = dyn_cast<VecShiftScaleOp>(op)) {
          y *= std::abs(pair.getScaleAttr().getValueAsDouble());
          if (!(y <= 128.))
            return uses;
          y = std::nextafter(float(y), std::numeric_limits<float>::infinity());
        }
        magnitudes[to][i] = y;
      }
    } else if (isa<RowExpOp, RowExp2FtzOp>(op)) {
      Value src = op->getOperand(2), dst = op->getOperand(0);
      if (positive || op->getOperand(1) != scratch || !magnitudes.count(src) ||
          literal(op->getOperand(3)) != n || literal(op->getOperand(4)) != n ||
          (dst == src && !isa<RowExp2FtzOp>(op)) || !addPanel(dst))
        break;
      // exp([-16,16]) and exp2([-48,48]) are positive normals strictly
      // inside the dividend interval [2^-52, 2^52). The denominator is
      // still checked independently by the quotient microkernel.
      double limit = isa<RowExpOp>(op) ? 16. : 48.;
      if (!llvm::all_of(magnitudes[src], [=](double x) { return x >= 0 && x <= limit; }))
        break;
      positive = dst;
      uses.push_back(op);
    } else if (auto reduce = dyn_cast<RowReduceOp>(op)) {
      if (!positive || reduce.getInput() != positive || reduce.getScratch() != scratch ||
          reduce.getOut() != stats || reduce.getReduction() != RowReduction::Sum ||
          literal(reduce.getMembers()) != rows || literal(reduce.getPitch()) != width ||
          literal(reduce.getLive()) != width)
        break;
      haveMaxima = false;
    } else if (auto div = dyn_cast<VecDivHalfRnOp>(op)) {
      if (!positive || div.getScratch() != scratch || literal(div.getLanes()) != width ||
          !rowOf(div.getSrc(), positive, rows, width))
        break;
      sizes[1] = std::max(n, 6 * width);
      if (!independent(buffers, sizes))
        break;
      uses.push_back(op);
    } else if (!isa<SyncOp, AddressOp>(op) &&
               (op->getNumRegions() || !isMemoryEffectFree(op))) {
      break;
    }
  }
  return uses;
}

LogicalResult checkBound(Operation *op, Value predicate) {
  if (!predicate)
    return success();
  auto peak = predicate.getDefiningOp<CheckedPanelMaxOp>();
  if (!peak || peak->getBlock() != op->getBlock() ||
      !llvm::is_contained(provenUses(peak), op))
    return op->emitError("unproven finite panel bound");
  return success();
}
} // namespace

LogicalResult CheckedPanelMaxOp::verify() {
  if (getMagnitudeLimit() != 8 && getMagnitudeLimit() != 16)
    return emitOpError("expected a binary16 magnitude limit of 8 or 16");
  if (!validWidening(*this))
    return emitOpError("expected a complete disjoint FP16 to FP32 widening");
  return success();
}
LogicalResult ExpWorkspaceOp::verify() {
  auto type = cast<MemRefType>(getBuffer().getType());
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  if (!isa<DeviceKernelOp>((*this)->getParentOp()) || !space || space.getInt() != 1 ||
      !type.getElementType().isF32() || !type.getLayout().isIdentity() ||
      type.getShape() != ArrayRef<int64_t>{16384})
    return emitOpError("expected a private 16K-float NRAM workspace at kernel entry");
  if (getBuffer().use_empty() ||
      !llvm::all_of(getBuffer().getUses(), [](OpOperand &use) {
        return isa<RowExpOp>(use.getOwner()) && use.getOperandNumber() == 5;
      }))
    return emitOpError("expected exclusive exponential workspace use");
  return success();
}
LogicalResult RowExpOp::verify() {
  auto workspace = getWorkspace().getDefiningOp<ExpWorkspaceOp>();
  if (!workspace || workspace->getParentOp() != (*this)->getParentOfType<DeviceKernelOp>())
    return emitOpError("expected the kernel's initialized exponential workspace");
  return checkBound(*this, getBounded());
}
LogicalResult RowExp2FtzOp::verify() { return checkBound(*this, getBounded()); }

// A row of an in-place panel must designate the same private interval
// on both sides. The alignment follows from the pool and the row stride.
static std::optional<int64_t> shiftedRow(Value dst, Value src, Value base,
                                         int64_t rows, int64_t width) {
  if (!base || width <= 0 || width % 64 || rows <= 0 ||
      rows > INT32_MAX / width || !getElementTypeOrSelf(base).isF32() ||
      !independent({base}, {rows * width}))
    return {};
  auto row = rowOf(src, base, rows, width);
  return row && row == rowOf(dst, base, rows, width) ? row : std::nullopt;
}

LogicalResult VecShiftScaleOp::verify() {
  auto address = getSrc().getDefiningOp<AddressOp>();
  int64_t width = literal(getLanes());
  if (!address || address.getCoords().size() != 1 ||
      !getScaleAttr().getValue().isFinite())
    return emitOpError("expected a private row and finite scale");
  auto index = literal(address.getCoords().front());
  if (index < 0 || index >= INT32_MAX ||
      !shiftedRow(getDst(), getSrc(), address.getBase(), index + 1, width))
    return emitOpError("expected identical aligned private row intervals");
  return success();
}

// Commute the final scalar multiplication into each independent row.
// No other reads or writes may intervene, even via another descriptor.
static void combineRowScales(VecScalarOp scale) {
  if (scale.getOp() != VecScalarOpcode::Mul || scale.getSrc() != scale.getDst())
    return;
  auto c = scale.getScalar().getDefiningOp<arith::ConstantOp>();
  auto gain = c ? dyn_cast<FloatAttr>(c.getValue()) : FloatAttr{};
  int64_t elements = literal(scale.getLanes());
  if (!gain || !gain.getType().isF32() || !gain.getValue().isFinite() ||
      elements <= 0 || elements > INT32_MAX)
    return;
  SmallVector<VecAddNegatedScalarOp> rows;
  DenseSet<int64_t> seen;
  int64_t width = 0;
  for (auto *op = scale->getPrevNode(); op; op = op->getPrevNode()) {
    if (isa<AddressOp, arith::ConstantOp>(op))
      continue;
    auto sub = dyn_cast<VecAddNegatedScalarOp>(op);
    if (!sub || !sub.getScalar().getType().isF32())
      break;
    if (rows.empty())
      width = literal(sub.getLanes());
    if (width <= 0 || width != literal(sub.getLanes()) || elements % width)
      return;
    auto index = shiftedRow(sub.getDst(), sub.getSrc(), scale.getSrc(),
                            elements / width, width);
    if (!index || !seen.insert(*index).second)
      return;
    rows.push_back(sub);
    if (int64_t(rows.size()) != elements / width)
      continue;
    for (auto shift : rows) {
      OpBuilder b(shift);
      b.create<VecShiftScaleOp>(shift.getLoc(), shift.getDst(), shift.getSrc(),
                                shift.getScalar(), shift.getLanes(), gain);
      shift.erase();
    }
    scale.erase();
    return;
  }
}

void sharePanelBounds(ModuleOp module) {
  SmallVector<RowReduceOp> peaks;
  module.walk([&](RowReduceOp reduce) {
    if (reduce.getReduction() == RowReduction::MaxNum && reduce.getPitch() == reduce.getLive())
      peaks.push_back(reduce);
  });
  for (auto reduce : peaks) {
    auto widen = dyn_cast_or_null<VecF16ToF32Op>(reduce->getPrevNode());
    if (!widen)
      continue;
    OpBuilder b(reduce);
    auto checked = b.create<CheckedPanelMaxOp>(
        reduce.getLoc(), b.getI1Type(), reduce.getOut(), reduce.getScratch(),
        reduce.getInput(), widen.getSrc(), reduce.getMembers(), reduce.getPitch(), 16);
    checked->setAttr("intent.implementation", b.getStringAttr(checkedPeak));
    auto consumers = provenUses(checked, reduce);
    // Prefer the wider dynamic range. Retry with a tighter certificate
    // only if the derived interval missed the microkernel's domain.
    if (consumers.empty()) {
      checked.setMagnitudeLimit(8);
      consumers = provenUses(checked, reduce);
    }
    if (consumers.empty()) {
      checked.erase();
      continue;
    }
    reduce.erase();
    for (Operation *consumer : consumers)
      consumer->insertOperands(consumer->getNumOperands(), checked.getBounded());
  }
}

LogicalResult VecDivHalfRnOp::verify() {
  int64_t width = literal(getLanes());
  auto input = getSrc().getDefiningOp<AddressOp>();
  auto output = getDst().getDefiningOp<AddressOp>();
  if (width < 256 || width % 128 || width > INT32_MAX / 24 ||
      !input || !output || !cast<MemRefType>(getSrc().getType()).getElementType().isF32() ||
      !cast<MemRefType>(getDst().getType()).getElementType().isF16())
    return emitOpError("expected complete FP32 to FP16 rows");
  auto bank = output.getBase().getDefiningOp<AddressOp>();
  auto storage = bank ? bank.getBase().getDefiningOp<NramBufferOp>() : NramBufferOp{};
  if (!storage || !cast<MemRefType>(bank.getBase().getType()).getElementType().isF16())
    return emitOpError("expected an independent FP16 output bank");
  int64_t rows = storage.getElements() / width;
  auto i = rowOf(getSrc(), input.getBase(), rows, width);
  if (!i || i != rowOf(getDst(), output.getBase(), rows, width) ||
      !independent({input.getBase(), getScratch()}, {(*i + 1) * width, 6 * width}))
    return emitOpError("expected matching row offsets and six disjoint scratch strips");
  return checkBound(*this, getBounded());
}

LogicalResult VecHalfNoNegZeroOp::verify() {
  if (!prove(getOperation(), getSrc(), getDst(), getLanes()))
    return emitOpError(
        "cannot prove a complete FP32 panel without negative zero");
  return success();
}
} // namespace intentdsl::bangc_src

namespace intentdsl::bangc_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;
using namespace intentdsl::bangc_src;

namespace {
struct CombineRowScales
    : PassWrapper<CombineRowScales, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CombineRowScales)
  void runOnOperation() final {
    getOperation().walk([](VecScalarOp scale) { combineRowScales(scale); });
  }
};

struct SharePanelBounds
    : PassWrapper<SharePanelBounds, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SharePanelBounds)
  void runOnOperation() final { sharePanelBounds(getOperation()); }
};

struct CertifiedHalfCast : LocalMapConversion<arith::TruncFOp> {
  using LocalMapConversion::LocalMapConversion;
  LogicalResult lowerMap(arith::TruncFOp, LocalMapOp op,
                         LocalMapOp::Adaptor args,
                         ConversionPatternRewriter &b) const override {
    if (!op.getFull() || args.getScratch() || op.getIndexedInputsAttr() ||
        op.getInputDivisorsAttr() || args.getInputs().size() != 1 ||
        !isa<MemRefType>(args.getInputs()[0].getType()) ||
        !prove(op, args.getInputs()[0], args.getOutput(), args.getLanes(), &b))
      return failure();
    b.create<VecHalfNoNegZeroOp>(op.getLoc(), args.getOutput(),
                                 args.getInputs()[0], args.getLanes());
    b.eraseOp(op);
    return success();
  }
};
} // namespace

void halfConversion(Pipeline &u) {
  PatternContribution conversion;
  conversion.name = "elide-proven-half-sign-repair";
  conversion.at = "bangc@callable";
  conversion.kind = PatternKind::Conversion;
  conversion.populate = [](RewritePatternSet &patterns,
                           TypeConverter *converter, const TargetProfile &) {
    patterns.add<CertifiedHalfCast>(*converter, patterns.getContext(), 4);
  };
  u.patterns.push_back(std::move(conversion));
  u.contributions.push_back(
      {"combine-row-scales", "bangc@callable",
       [](OpPassManager &pm, const TargetProfile &) {
         pm.addPass(std::make_unique<CombineRowScales>());
         return llvm::Error::success();
       }, {}, {}, true, PassPlacement::AfterConversion});
  u.contributions.push_back(
      {"share-checked-panel-bounds", "bangc@callable",
       [](OpPassManager &pm, const TargetProfile &profile) {
         if (auto unavailable = profile.checkImplementation("exits/bangc::checked-panel-max"))
           llvm::consumeError(std::move(unavailable));
         else
           pm.addPass(std::make_unique<SharePanelBounds>());
         return llvm::Error::success();
       }, {}, {}, true, PassPlacement::AfterConversion});
}
} // namespace intentdsl::bangc_pipeline
