// Expose logical domains before projecting tensor values onto block owners.
#include "IndexedCarries.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

using namespace mlir;
namespace intentdsl::block {
namespace {
std::optional<int64_t> extent(Value value) {
  if (auto c = value.getDefiningOp<kir::Constant>())
    if (auto n = dyn_cast<IntegerAttr>(c.getValue()); n && n.getType().isIndex())
      return n.getInt();
  if (auto e = value.getDefiningOp<kir::Extent>()) {
    auto type = cast<MemRefType>(e.getInput().getType());
    if (e.getAxis() < unsigned(type.getRank()) && !type.isDynamicDim(e.getAxis()))
      return type.getDimSize(e.getAxis());
  }
  return {};
}

struct Span { int64_t lo, hi; };
std::optional<Span> unitSlice(Value v, int64_t size) {
  auto domain = v.getDefiningOp<kir::SliceDomain>();
  if (!domain || domain.getBounds().contains('s') || extent(domain.getExtent()) != size)
    return {};
  auto limits = domain.getLimits();
  int64_t lo = 0, hi = size;
  if (domain.getBounds().contains('l'))
    lo = extent(limits.front()).value_or(-1);
  if (domain.getBounds().contains('u'))
    hi = extent(limits.back()).value_or(-1);
  // Exclude clipping, empty slices and negative-index normalization.
  if (lo < 0 || hi > size || lo >= hi) return {};
  return Span{lo, hi};
}

// An exact cover by independent slice copies can be published as one
// elementwise map. The shape of each dynamic slice is proved from its
// domain, never inferred from the size of its destination.
void joinPublications(func::FuncOp fn, const CallFacts *facts) {
  auto &body = fn.front();
  auto stores = body.getOps<kir::view_store>();
  if (!facts || stores.empty() || llvm::hasSingleElement(stores)) return;
  auto first = *stores.begin();
  auto dest = dyn_cast<BlockArgument>(first.getBase());
  auto layout = first.getLayout();
  auto axis = layout.find('d');
  if (!dest || !cast<MemRefType>(dest.getType()).hasStaticShape() ||
      axis == StringRef::npos || layout.count('d') != 1 ||
      layout.count('a') + 1 != layout.size() ||
      !injectiveSliceLayout(fn, dest, facts)) return;
  auto shape = cast<MemRefType>(dest.getType()).getShape();
  for (Operation &op : body.without_terminator()) {
    if (isa<kir::Constant, kir::Extent, kir::SliceDomain, kir::view_store>(op))
      continue;
    auto read = dyn_cast<kir::view_load>(op);
    if (!read || !orderedViewsDisjoint(fn, facts, dest, read.getBase()))
      return;
  }
  struct Piece { Span span; kir::view_store store; };
  SmallVector<Piece> parts;
  for (auto store : stores) {
    auto read = store.getValue().getDefiningOp<kir::view_load>();
    if (store.getBase() != dest || store.getLayout() != layout ||
        !read || read.getLayout() != layout) return;
    auto from = cast<MemRefType>(read.getBase().getType());
    if (!from.hasStaticShape() || from.getRank() != int64_t(shape.size())) return;
    for (size_t i = 0; i < shape.size(); ++i)
      if (i != axis && shape[i] != from.getDimSize(i)) return;
    auto in = unitSlice(read.getCoordinates().front(), from.getDimSize(axis));
    auto out = unitSlice(store.getCoordinates().front(), shape[axis]);
    if (!in || !out || in->hi - in->lo != out->hi - out->lo) return;
    parts.push_back({*out, store});
  }
  llvm::sort(parts, [](const Piece &a, const Piece &b) { return a.span.lo < b.span.lo; });
  SmallVector<Value> inputs;
  int64_t cursor = 0;
  for (auto part : parts) {
    if (part.span.lo != cursor) return;
    cursor = part.span.hi;
    inputs.push_back(part.store.getValue());
  }
  if (cursor != shape[axis]) return;
  OpBuilder b(body.getTerminator());
  auto joined = b.create<kir::join>(first.getLoc(), inputs.front().getType(), inputs);
  joined->setAttr("axis", b.getI64IntegerAttr(axis));
  b.create<kir::view_store>(first.getLoc(), dest, joined.getValue(),
                            ValueRange{}, std::string(shape.size(), 'a'));
  for (auto part : parts) part.store.erase();
}

// A common suffix/prefix in increasing order already enumerates a single
// lexicographic depth. Combine adjacent digits without transposing any
// input or regrouping any arithmetic in this pass.
void collapseDepth(func::FuncOp fn, kir::tensor_contract dot) {
  if (!kir::permitsContraction(fn) || !kir::permitsResidentDotRegrouping(fn, dot))
    return;
  auto axes = [&](StringRef name) { return dot->getAttrOfType<DenseI64ArrayAttr>(name); };
  auto a = axes("axes_lhs"), b = axes("axes_rhs");
  auto ba = axes("batch_lhs"), bb = axes("batch_rhs");
  if (!a || !b || !ba || !bb || !ba.empty() || !bb.empty() ||
      a.size() < 2 || a.size() != b.size()) return;
  auto x = dyn_cast<RankedTensorType>(dot.getLhs().getType());
  auto y = dyn_cast<RankedTensorType>(dot.getRhs().getType());
  if (!x || !y || !x.hasStaticShape() || !y.hasStaticShape() ||
      x.getRank() != int64_t(a.size()+1) || y.getRank() != x.getRank() ||
      !dot.getLhs().getDefiningOp<kir::view_load>() ||
      !dot.getRhs().getDefiningOp<kir::view_load>()) return;
  int64_t depth = 1;
  for (int64_t i = 0; i < int64_t(a.size()); ++i) {
    int64_t d = x.getDimSize(i+1);
    if (a[i] != i+1 || b[i] != i || d <= 0 || y.getDimSize(i) != d ||
        depth > INT32_MAX / d) return;
    depth *= d;
  }
  auto loc = dot.getLoc();
  OpBuilder builder(dot);
  auto reshape = [&](Value value, int64_t m, int64_t n) {
    auto ty = RankedTensorType::get({m,n}, cast<ShapedType>(value.getType()).getElementType());
    auto dim = [&](int64_t z) -> Value {
      return builder.create<kir::Constant>(loc, builder.getIndexType(),
                                           builder.getIndexAttr(z)).getResult();
    };
    return builder.create<kir::reshape>(loc, ty, ValueRange{value, dim(m), dim(n)}).getValue();
  };
  dot->setOperand(0, reshape(dot.getLhs(), x.getDimSize(0), depth));
  dot->setOperand(1, reshape(dot.getRhs(), depth, y.getShape().back()));
  dot->setAttr("axes_lhs", builder.getDenseI64ArrayAttr({1}));
  dot->setAttr("axes_rhs", builder.getDenseI64ArrayAttr({0}));
}

// Promote complete private definitions in the pure suffix of a contraction.
// A read captures the most recent whole value, including when the temporary
// is overwritten later. Partial writes, indexed reads, loops and escapes
// keep their storage. No read may move across a change to another backing.
bool wholePrivate(kir::Buffer buffer) {
  auto type = buffer.getBuffer().getType();
  kir::buffer_store first;
  for (auto *user : buffer.getBuffer().getUsers()) {
    if (user->getBlock() != buffer->getBlock()) return false;
    if (auto write = dyn_cast<kir::buffer_store>(user)) {
      auto rhs = dyn_cast<RankedTensorType>(write.getValue().getType());
      if (!rhs || !rhs.hasStaticShape() || rhs.getShape() != type.getShape() ||
          write.getLayout() != std::string(type.getRank(), 'a')) return false;
      if (!first || write->isBeforeInBlock(first)) first = write;
    } else if (auto read = dyn_cast<kir::buffer_load>(user)) {
      if (!read.getCoordinates().empty()) return false;
    } else return false;
  }
  return first && llvm::all_of(buffer.getBuffer().getUsers(), [&](Operation *op) {
    return op == first || first->isBeforeInBlock(op);
  });
}

void forwardPrivateInputs(func::FuncOp fn) {
  auto &body = fn.front();
  if (body.getOps<kir::tensor_contract>().empty()) return;
  llvm::SmallDenseSet<Value> privateValues;
  for (auto buffer : body.getOps<kir::Buffer>())
    if (wholePrivate(buffer)) privateValues.insert(buffer.getBuffer());
  if (privateValues.empty()) return;

  // Do not promote a subset of the writes. If one definition precedes
  // an intervening effect, the next write to that buffer is a barrier too.
  DenseMap<Value, Value> current;
  SmallVector<Operation *> accesses;
  for (Operation &op : body.without_terminator()) {
    if (auto write = dyn_cast<kir::buffer_store>(op)) {
      if (privateValues.contains(write.getBase())) {
        accesses.push_back(&op);
        current[write.getBase()] = write.getValue();
        continue;
      }
    } else if (auto read = dyn_cast<kir::buffer_load>(op)) {
      if (current.contains(read.getBase())) accesses.push_back(&op);
      continue;
    } else if (isa<kir::view_store>(op) && op.getNextNode() == body.getTerminator()) {
      break;
    } else if (isa<kir::view_load, kir::Buffer, kir::tensor_contract, kir::Map, kir::slice,
                   kir::transpose, kir::reshape, kir::reduce, kir::Constant, kir::Extent>(op) ||
               isMemoryEffectFree(&op)) {
      continue;
    }
    for (auto &entry : current) privateValues.erase(entry.first);
    current.clear();
    accesses.clear();
  }
  current.clear();
  for (auto *op : accesses) {
    if (auto write = dyn_cast<kir::buffer_store>(op)) {
      current[write.getBase()] = write.getValue();
    } else {
      auto read = cast<kir::buffer_load>(op);
      Value v = current.lookup(read.getBase());
      if (v.getType() != read.getValue().getType()) {
        OpBuilder b(read);
        v = b.create<kir::slice>(read.getLoc(), read.getValue().getType(), v,
                                 ValueRange{}, read.getLayoutAttr()).getValue();
      }
      read.getValue().replaceAllUsesWith(v);
    }
    op->erase();
  }
  for (auto &entry : current) entry.first.getDefiningOp()->erase();
}

struct NormalizeDomains : PassWrapper<NormalizeDomains, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NormalizeDomains)
  const CallFacts *facts;
  explicit NormalizeDomains(const CallFacts *p) : facts(p) {}
  void runOnOperation() override {
    auto fn = getOperation();
    if (!fn->hasAttr("kir.structured") || !llvm::hasSingleElement(fn.getBody())) return;
    joinPublications(fn, facts);
    forwardPrivateInputs(fn);
    for (auto op : fn.front().getOps<kir::tensor_contract>())
      collapseDepth(fn,op);
  }
};
} // namespace

void normalizeDomains(OpPassManager &pm, const CallFacts *facts) {
  pm.addNestedPass<func::FuncOp>(std::make_unique<NormalizeDomains>(facts));
}
} // namespace intentdsl::block
