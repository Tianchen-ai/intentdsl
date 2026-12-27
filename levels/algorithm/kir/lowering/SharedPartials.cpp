// Project a sibling's already explicit inner reductions into a complete
// producer partition. Keep the second reduction and its traversal in place.
#include "intentdsl/Compiler/Driver.h"
#include "OwnerDomains.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/JSON.h"
#include "llvm/ADT/BitVector.h"

using namespace mlir;
namespace intentdsl {
LogicalResult verifyStructuredKernel(func::FuncOp);
namespace kir {
namespace {
using Object = llvm::json::Object;
using Array = llvm::json::Array;

std::optional<int64_t> extent(Value v) {
  if (auto c = v.getDefiningOp<Constant>()) {
    if (auto i = dyn_cast<IntegerAttr>(c.getValue()); i && i.getType().isIndex())
      return i.getInt();
  }
  if (auto d = v.getDefiningOp<Extent>()) {
    auto t = dyn_cast<MemRefType>(d.getInput().getType());
    if (t && d.getAxis() < unsigned(t.getRank()) && !t.isDynamicDim(d.getAxis()))
      return t.getDimSize(d.getAxis());
  }
  return {};
}

Map arithmetic(Value v, StringRef opcode, unsigned n = 2) {
  auto m = v.getDefiningOp<Map>();
  return m && m.getOpcode() == opcode && m.getInputs().size() == n ? m : Map{};
}

bool divisor(Value v, int64_t size) {
  if (extent(v) == size)
    return true;
  auto div = arithmetic(v, "floordiv");
  if (!div)
    return false;
  auto a = extent(div.getInputs()[0]), b = extent(div.getInputs()[1]);
  return a && b && *a > 0 && *b > 0 && *a / *b == size;
}

// Only use this equality when the returned expression is itself proved
// nonnegative (a domain coordinate, or its quotient by a positive width).
Value nonnegative(Value v) {
  auto select = arithmetic(v, "select", 3);
  if (!select)
    return v;
  auto lt = arithmetic(select.getInputs()[0], "lt");
  if (lt && lt.getInputs()[0] == select.getInputs()[2] &&
      extent(lt.getInputs()[1]) == 0)
    return select.getInputs()[2];
  return v;
}

Forall owner(Block &block) {
  auto loops = block.getOps<Forall>();
  if (!llvm::hasSingleElement(loops))
    return {};
  auto loop = *loops.begin();
  auto range = loop.getDomain().getDefiningOp<Range>();
  if (!range || extent(range.getLo()) != 0 || extent(range.getStep()) != 1 ||
      loop.getBody().front().getNumArguments() != 1)
    return {};
  return loop;
}

int64_t count(Forall loop) {
  return extent(loop.getDomain().getDefiningOp<Range>().getHi()).value_or(0);
}

struct Partition {
  Value batch, group, column;
  int64_t batches, channels, width, length;

  bool strip(Value v) const {
    auto slice = v.getDefiningOp<SliceDomain>();
    if (!slice || slice.getBounds() != "lu" || slice.getLimits().size() != 2 ||
        extent(slice.getExtent()) != channels)
      return false;
    auto low = arithmetic(slice.getLimits()[0], "mul");
    auto high = arithmetic(slice.getLimits()[1], "add");
    return low && high && low.getInputs()[0] == group &&
           high.getInputs()[0] == low.getValue() && divisor(low.getInputs()[1], width) &&
           divisor(high.getInputs()[1], width);
  }

  bool align(view_load read, view_load local) const {
    auto src = read.getCoordinates(), dst = local.getCoordinates();
    if (src.size() != 1 || dst.size() != 2 || nonnegative(dst[0]) != batch)
      return false;
    auto shape = cast<MemRefType>(read.getBase().getType()).getShape();
    if (read.getLayout() == "aia" && local.getLayout() == "ida")
      return shape == ArrayRef<int64_t>{batches, channels, length} &&
             nonnegative(src[0]) == column && strip(dst[1]);
    if (read.getLayout() == "ain" && local.getLayout() == "ii") {
      auto div = arithmetic(nonnegative(src[0]), "floordiv");
      return shape == ArrayRef<int64_t>{batches, channels / width} && div &&
             div.getInputs()[0] == column && divisor(div.getInputs()[1], width) &&
             nonnegative(dst[1]) == group;
    }
    return false;
  }
};

struct Member {
  func::FuncOp fn;
  Array abi;
  const Array *bindings;

  bool open(ModuleOp module, const Array *slots, bool single = false) {
    auto funcs = module.getOps<func::FuncOp>();
    if (!llvm::hasSingleElement(funcs))
      return false;
    fn = *funcs.begin();
    if (!llvm::hasSingleElement(fn.getBody()) || !fn->hasAttr("kir.structured") ||
        !slots || slots->size() != fn.getNumArguments() ||
        failed(intentdsl::verifyStructuredKernel(fn)))
      return false;
    auto attr = fn->getAttrOfType<StringAttr>("kir.abi");
    if (!attr)
      return false;
    auto value = llvm::json::parse(attr.getValue());
    if (!value) {
      llvm::consumeError(value.takeError());
      return false;
    }
    if (!value->getAsArray() || value->getAsArray()->size() != slots->size())
      return false;
    abi = std::move(*value->getAsArray());
    bindings = slots;
    for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
      auto *desc = abi[i].getAsObject();
      if (!desc || !(*slots)[i].getAsString() || !desc->getString("direction"))
        return false;
      StringRef dir = *desc->getString("direction");
      if (dir != "In" && dir != "Out" && dir != "Scalar")
        return false;
      if (auto t = dyn_cast<MemRefType>(arg.getType()); t && !t.hasStaticShape())
        return false;
    }
    if (single) return true; // The product partition checks its own effects.
    // Restrict this first projection to side-effect-free expressions on
    // input views, ordinary fresh output stores and isolated reductions.
    return !fn.walk([&](Operation *op) {
      if (isa<func::FuncOp, func::ReturnOp, Forall, Range, Constant, Extent, Map,
              SliceDomain, Yield, reduce>(op))
        return WalkResult::advance();
      bool store = isa<view_store>(op);
      if (!store && !isa<view_load>(op))
        return WalkResult::interrupt();
      auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
      if (!arg || arg.getOwner() != &fn.front() ||
          abi[arg.getArgNumber()].getAsObject()->getString("direction") !=
              (store ? "Out" : "In"))
        return WalkResult::interrupt();
      return WalkResult::advance();
    }).wasInterrupted();
  }

  StringRef slot(Value v) const {
    return *(*bindings)[cast<BlockArgument>(v).getArgNumber()].getAsString();
  }

  Value append(MemRefType t, Location loc, Object desc, StringRef direction) {
    desc["direction"] = direction;
    abi.push_back(std::move(desc));
    unsigned pos = fn.getNumArguments();
    fn.insertArgument(pos, t, {}, loc);
    return fn.getArgument(pos);
  }

  bool publish(Array &modules) {
    std::string spelling;
    llvm::raw_string_ostream(spelling) << llvm::json::Value(Array(abi));
    fn->setAttr("kir.abi", StringAttr::get(fn.getContext(), spelling));
    auto module = fn->getParentOfType<ModuleOp>();
    if (failed(mlir::verify(module)) || failed(intentdsl::verifyStructuredKernel(fn)))
      return false;
    std::string text;
    llvm::raw_string_ostream os(text);
    module.print(os, OpPrintingFlags().enableDebugInfo());
    modules.push_back(Object{{"source", text}, {"arguments", std::move(abi)}});
    return true;
  }
};

// If a contraction feeds both a statistic and the elementwise output,
// projecting through both paths repeats the whole reduction. Cut the last
// common tensor edge, retaining any pointwise epilogue in the producer.
// Each member remains an ordinary, independently verifiable KIR module.
struct SharedTensor {
  Value edge;
  int64_t depth, elements;
  bool parallelInput = false;
};

// A complete parallel definition of an oversized private table can
// become the producer of a fresh workspace. Prove that all its reads
// follow the covering write, with no recurrence or observable alias.
static std::optional<SharedTensor> parallelTable(Member &member, Forall loop,
                                               tensor_contract product, int64_t tile) {
  auto &body = member.fn.front();
  auto writes = loop.getBody().front().getOps<buffer_store>();
  if (!llvm::hasSingleElement(writes) || !loop->isBeforeInBlock(product)) return {};
  auto write = *writes.begin();
  Value table = write->getOperand(0);
  auto type = dyn_cast<MemRefType>(table.getType());
  if (!type || !type.hasStaticShape() || type.getRank() != 2 ||
      !table.getDefiningOp<Buffer>() || table.getParentBlock() != &body ||
      !(type.getElementType().isF32() || type.getElementType().isF16() ||
        type.getElementType().isBF16()) || write->getAttrOfType<StringAttr>("layout") != "ii" ||
      !coversRectangularDomain(loop, write->getOperands().drop_front(2), type.getShape()) ||
      type.getNumElements() <= tile) return {};
  auto input = [&](Value arg) {
    auto a = dyn_cast<BlockArgument>(arg);
    return a && a.getOwner() == &body &&
           member.abi[a.getArgNumber()].getAsObject()->getString("direction") == "In";
  };
  auto readonly = [&](Operation &op) {
    if (isa<view_load, Gather>(op)) return input(op.getOperand(0));
    if (isa<Extent>(op)) return input(op.getOperand(0));
    return isa<Constant, Map, Range, SliceDomain, Indices, Pack,
               transpose, reshape, slice, full>(op);
  };
  for (auto &op : loop.getBody().front().without_terminator())
    if (&op != write && !readonly(op)) return {};
  auto matrixBase = [](Value value) {
    while (isa_and_nonnull<transpose, reshape>(value.getDefiningOp()))
      value = value.getDefiningOp()->getOperand(0);
    return value;
  };
  auto lhs = matrixBase(product.getLhs()), rhs = matrixBase(product.getRhs());
  Value edge;
  for (Operation &op : body.without_terminator()) {
    if (&op == loop || &op == product || isa<view_store>(op) || readonly(op)) continue;
    if (isa<Buffer>(op) && op.getResult(0) == table) continue;
    if (isa<buffer_store>(op) && op.getOperand(0) == table && op.isBeforeInBlock(loop) &&
        op.getAttrOfType<StringAttr>("layout") == "aa") continue;
    if (!isa<buffer_load>(op) || op.getOperand(0) != table ||
        op.getAttrOfType<StringAttr>("layout") != "aa" || !loop->isBeforeInBlock(&op) ||
        (op.getResult(0) != lhs && op.getResult(0) != rhs)) return {};
    edge = op.getResult(0);
  }
  if (!edge) return {};
  auto axes = product->getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
  auto left = dyn_cast<RankedTensorType>(product.getLhs().getType());
  if (!axes || axes.size() != 1 || !left || !left.hasStaticShape() ||
      axes[0] < 0 || axes[0] >= left.getRank()) return {};
  return SharedTensor{edge, left.getDimSize(axes[0]), type.getNumElements(), true};
}

std::optional<SharedTensor> repeatedProduct(Member &member, int64_t tile) {
  auto fn = member.fn;
  auto &body = fn.front();
  auto products = body.getOps<tensor_contract>();
  auto stores = body.getOps<view_store>();
  auto normalization = fn->getAttrOfType<StringAttr>("kir.normalization");
  auto contract = fn->getAttrOfType<StringAttr>("kir.fp_contract");
  if (tile <= 0 || fn->hasAttr("kir.strict_numerics") ||
      (normalization && normalization.getValue() == "source") ||
      (contract && contract.getValue() == "off") ||
      !llvm::hasSingleElement(products) || !llvm::hasSingleElement(stores))
    return {};
  auto product = *products.begin();
  auto store = *stores.begin();
  if (store->getNextNode() != body.getTerminator() || !store.getCoordinates().empty())
    return {};
  auto output = dyn_cast<BlockArgument>(store.getBase());
  if (!output || output.getOwner() != &body ||
      llvm::count(*member.bindings, (*member.bindings)[output.getArgNumber()]) != 1)
    return {};
  if (auto loop = owner(body)) {
    if (member.abi[output.getArgNumber()].getAsObject()->getString("direction") != "Out")
      return {};
    return parallelTable(member, loop, product, tile);
  }
  // No ordered state, scatter, random samples, callbacks with captures
  // or writes to input views can cross this boundary. A reduction's region
  // is isolated and remains byte-for-byte the author's combiner.
  for (auto &op : body.without_terminator()) {
    if (isa<Constant, Extent, Map, Range, SliceDomain, Indices, Pack,
            tensor_contract, transpose, reshape, slice, reduce>(op))
      continue;
    if (!isa<view_load, Gather, view_store>(op)) return {};
    auto arg = dyn_cast<BlockArgument>(op.getOperand(0));
    if (!arg || arg.getOwner() != &body ||
        member.abi[arg.getArgNumber()].getAsObject()->getString("direction") !=
            (&op == store ? "Out" : "In")) return {};
  }
  auto axes = product->getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
  auto left = dyn_cast<RankedTensorType>(product.getLhs().getType());
  if (!left || !axes || axes.empty()) return {};
  int64_t depth = 1;
  for (auto i : axes.asArrayRef()) {
    if (i < 0 || i >= left.getRank()) return {};
    int64_t k = left.getDimSize(i);
    if (k < 1 || k > INT32_MAX / depth) return {};
    depth *= k;
  }
  Value edge = product.getValue();
  while (edge.hasOneUse()) {
    auto *next = *edge.getUsers().begin();
    if (!isa<Map, transpose, reshape>(next)) break;
    auto ty = dyn_cast<RankedTensorType>(next->getResult(0).getType());
    auto current = dyn_cast<RankedTensorType>(edge.getType());
    if (!ty || !current || !current.hasStaticShape() || !ty.hasStaticShape() ||
        ty.getNumElements() != current.getNumElements()) break;
    edge = next->getResult(0);
  }
  auto type = dyn_cast<RankedTensorType>(edge.getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 2 ||
      type != store.getValue().getType() || type.getShape() != cast<MemRefType>(
          store.getBase().getType()).getShape() ||
      !(type.getElementType().isF32() || type.getElementType().isF16() ||
        type.getElementType().isBF16())) return {};
  // Require both routes to reach the very same store. A scalar statistic
  // alone can keep its product in a register tile. Also avoid allocating
  // any full attention score matrix for a second matrix contraction.
  enum : unsigned { Point = 1, Reduced = 2 };
  DenseMap<Value, unsigned> paths;
  for (auto &op : body.without_terminator()) {
    if (op.getNumResults() != 1) continue;
    auto v = op.getResult(0);
    unsigned uses = 0;
    for (auto operand : op.getOperands()) uses |= paths.lookup(operand);
    if (uses && isa<reduce>(op)) uses = Reduced;
    if (v == edge) uses = Point;
    if (uses) paths[v] = uses;
  }
  if (paths.lookup(store.getValue()) != (Point | Reduced)) return {};
  // Do not spill a short resident tile. For a larger shared producer,
  // compare a lower bound on repeated MACs to a write and two reads.
  int64_t elements = 1;
  for (int64_t dim : type.getShape()) {
    if (dim <= 0 || dim > INT32_MAX / elements) return {};
    elements *= dim;
  }
  auto bytes = type.getElementTypeBitWidth() / 8;
  if (elements <= tile || depth < 4 * 3 * bytes) return {};
  return SharedTensor{edge, depth, elements};
}

Object partition(Member &source, int64_t tile) {
  auto plan = repeatedProduct(source, tile);
  if (!plan) return {};
  auto type = cast<RankedTensorType>(plan->edge.getType());
  auto *ctx = type.getContext();
  auto loc = plan->edge.getLoc();
  auto layout = StridedLayoutAttr::get(ctx, ShapedType::kDynamic,
                                       SmallVector<int64_t>(type.getRank(), ShapedType::kDynamic));
  auto workspace = MemRefType::get(type.getShape(), type.getElementType(), layout);
  auto name = "__intent_shared_value";
  for (auto &a : source.abi)
    if (a.getAsObject()->getString("name") == name) return {};
  Array shape;
  for (auto dim : type.getShape()) shape.push_back(dim);
  Object desc{{"name", name}, {"dims", std::move(shape)},
              {"dtype", type.getElementType().isF32() ? "f32" :
                        type.getElementType().isF16() ? "f16" : "bf16"}};
  Array stages;
  for (bool producer : {true, false}) {
    IRMapping mapping;
    OwningOpRef<ModuleOp> copy = cast<ModuleOp>(
        source.fn->getParentOfType<ModuleOp>()->clone(mapping));
    Member member{*copy->getOps<func::FuncOp>().begin(), Array(source.abi), nullptr};
    auto fn = member.fn;
    auto edge = mapping.lookup(plan->edge);
    auto temp = member.append(workspace, loc, desc, producer ? "Out" : "In");
    std::string axes(type.getRank(), 'a');
    if (plan->parallelInput) {
      auto loop = owner(fn.front());
      if (producer) {
        auto write = *loop.getBody().front().getOps<buffer_store>().begin();
        OpBuilder b(write);
        b.create<view_store>(write.getLoc(), temp, write->getOperand(1),
                             write->getOperands().drop_front(2), "ii");
        write.erase();
        (*fn.front().getOps<view_store>().begin()).erase();
      } else {
        loop.erase();
        for (auto read : fn.front().getOps<buffer_load>()) {
          OpBuilder b(read);
          auto load = b.create<view_load>(read.getLoc(), type, temp, ValueRange{}, axes);
          read->getResult(0).replaceAllUsesWith(load.getValue());
        }
      }
    } else if (producer) {
      auto store = *fn.front().getOps<view_store>().begin();
      OpBuilder b(store);
      b.create<view_store>(loc, temp, edge, ValueRange{}, axes);
      store.erase();
    } else {
      OpBuilder b(edge.getDefiningOp());
      auto load = b.create<view_load>(loc, type, temp, ValueRange{}, axes);
      edge.replaceAllUsesWith(load.getValue());
    }
    // Remove only dead operations from the proved pure/readonly subgraph.
    auto *end = fn.front().getTerminator();
    for (auto *op = end->getPrevNode(); op;) {
      auto *prev = op->getPrevNode();
      if (!isa<view_store, Forall>(op) && op->use_empty()) op->erase();
      op = prev;
    }
    llvm::BitVector unused(fn.getNumArguments());
    Array args, slots;
    for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
      if (arg.use_empty()) unused.set(i);
      else {
        args.push_back(std::move(member.abi[i]));
        slots.push_back(int64_t(i));
      }
    }
    fn.eraseArguments(unused);
    member.abi = std::move(args);
    if (!member.publish(stages)) return {};
    (*stages.back().getAsObject())["slots"] = std::move(slots);
  }
  return Object{{"transform", plan->parallelInput ? "materialize-parallel-input" :
                                                   "materialize-reused-product"},
                {"members", std::move(stages)}, {"temporary", std::move(desc)},
                {"elements", plan->elements}, {"depth", plan->depth}};
}

// Translate the subgraph that computes one [batch, member] value. A tensor
// varying along batch and the last axis becomes a local [strip, last] tensor.
// A [batch, 1] broadcast becomes one scalar shared by the local strip.
struct Translate {
  OpBuilder &b;
  IRMapping values;

  Value visit(Value v) {
    if (Value out = values.lookupOrNull(v))
      return out;
    if (auto c = v.getDefiningOp<Constant>())
      return b.clone(*c, values)->getResult(0);
    auto m = v.getDefiningOp<Map>();
    if (!m || !isa<RankedTensorType>(v.getType()))
      return {};
    Type elem = cast<RankedTensorType>(v.getType()).getElementType();
    Type out = elem;
    for (auto operand : m.getInputs()) {
      Value mapped = visit(operand);
      if (!mapped)
        return {};
      if (auto t = dyn_cast<RankedTensorType>(mapped.getType())) {
        auto mappedType = t.clone(elem);
        if (out != elem && out != mappedType)
          return {};
        out = mappedType;
      }
    }
    auto *copy = b.clone(*m, values);
    copy->getResult(0).setType(out);
    return copy->getResult(0);
  }
};

Object project(Member &first, Member &next, const Object &request) {
  // Moving an expression across a call must not change the author's
  // contraction, denormal, or reassociation permissions.
  auto policy = [](func::FuncOp fn) {
    SmallVector<NamedAttribute> attrs;
    for (auto a : fn->getAttrs())
      if ((a.getName().getValue().starts_with("kir.") && a.getName().getValue() != "kir.abi") ||
          a.getName().getValue() == "denormal-fp-math")
        attrs.push_back(a);
    return attrs;
  };
  if (first.fn->hasAttr("kir.strict_numerics") ||
      policy(first.fn) != policy(next.fn))
    return {};
  auto batches = owner(first.fn.front()), columns = owner(next.fn.front());
  if (!batches || !columns)
    return {};
  auto groups = owner(batches.getBody().front());
  if (!groups)
    return {};
  Block &local = groups.getBody().front(), &other = columns.getBody().front();
  if (!local.getOps<Forall>().empty() || !other.getOps<Forall>().empty())
    return {};
  auto stores = local.getOps<view_store>();
  if (stores.empty())
    return {};
  auto dst = *stores.begin();
  auto output = cast<MemRefType>(dst.getBase().getType());
  if (count(batches) <= 0 || count(groups) <= 0 || count(columns) <= 0 ||
      count(columns) % count(groups) || output.getRank() != 3)
    return {};
  Partition p{batches.getBody().front().getArgument(0), local.getArgument(0),
              other.getArgument(0), count(batches), count(columns), count(columns) / count(groups),
              output.getDimSize(2)};
  auto coords = dst.getCoordinates();
  if (p.length <= 0 || p.batches > INT64_MAX / p.channels ||
      output.getDimSize(0) != p.batches || output.getDimSize(1) != p.channels ||
      dst.getLayout() != "ida" || coords.size() != 2 ||
      nonnegative(coords[0]) != p.batch || !p.strip(coords[1]))
    return {};

  // The host binds each output to a fresh allocation. Require disjoint
  // output names across the two calls as well as the per-member ABI checks.
  for (auto *producer : {&first, &next})
    for (auto [i, entry] : llvm::enumerate(producer->abi))
      if (entry.getAsObject()->getString("direction") == "Out") {
        const auto &slot = (*producer->bindings)[i];
        if (llvm::count(*first.bindings, slot) + llvm::count(*next.bindings, slot) != 1)
          return {};
      }

  OpBuilder producer(local.getTerminator());
  Translate trans{producer, {}};
  int64_t saved = 0;
  llvm::SmallDenseSet<Value> seen;
  for (auto read : other.getOps<view_load>()) {
    for (auto load : local.getOps<view_load>()) {
      if (first.slot(load.getBase()) == next.slot(read.getBase()) &&
          load.getBase().getType() == read.getBase().getType() && p.align(read, load)) {
        trans.values.map(read.getValue(), load.getValue());
        if (read.getLayout() == "aia" && seen.insert(read.getBase()).second)
          saved += cast<MemRefType>(read.getBase().getType()).getElementTypeBitWidth();
        break;
      }
    }
    if (!trans.values.contains(read.getValue()))
      return {};
  }
  if (!saved)
    return {};

  // Cut only at a preexisting edge between two adjacent reductions.
  // The inner reduction's scalar combiner is cloned without any algebraic
  // rewrite. The outer reduction reads the same sequence of FP32 partials.
  SmallVector<reduce> inner;
  for (auto op : other.getOps<reduce>()) {
    if (op.getAxis() != 1)
      continue;
    if (op->getNumResults() != 1 || op->getNumOperands() != 2 || !op->hasOneUse())
      return {};
    auto outer = dyn_cast<reduce>(*op->getUsers().begin());
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!outer || outer.getAxis() || outer->getBlock() != &other ||
        outer->getOperand(0) != op->getResult(0) || !type ||
        type.getShape() != ArrayRef<int64_t>{p.batches} || !type.getElementType().isF32())
      return {};
    inner.push_back(op);
  }
  // A partial is both written and read. Do not trade a short shared input
  // for more transfer than it removes.
  if (inner.empty() || p.length <= int64_t(inner.size()) * 2 * 32 / saved ||
      p.batches * p.channels > INT64_MAX / 4 / int64_t(inner.size()))
    return {};
  auto limit = request.getInteger("tile_elements");
  if (!limit || p.width > *limit / p.length)
    return {};
  auto workspace = MemRefType::get(
      {p.batches, p.channels}, producer.getF32Type(),
      StridedLayoutAttr::get(producer.getContext(), ShapedType::kDynamic,
                             {ShapedType::kDynamic, ShapedType::kDynamic}));
  Array temporaries;
  for (auto op : inner) {
    auto input = trans.visit(op->getOperand(0));
    if (!input || !trans.visit(op->getOperand(1)))
      return {};
    auto type = dyn_cast<RankedTensorType>(input.getType());
    if (!type || type.getShape() != ArrayRef<int64_t>{ShapedType::kDynamic, p.length})
      return {};
    auto loc = op.getLoc();
    auto name = "__intent_partial_" + std::to_string(temporaries.size());
    for (auto *m : {&first, &next}) {
      for (auto &arg : m->abi)
        if (arg.getAsObject()->getString("name") == name)
          return {};
    }
    Object desc{{"name", name}, {"dtype", "f32"}, {"dims", Array{p.batches, p.channels}}};
    auto out = first.append(workspace, loc, desc, "Out");
    auto in = next.append(workspace, loc, desc, "In");
    temporaries.push_back(std::move(desc));
    auto *copy = producer.clone(*op, trans.values);
    copy->getResult(0).setType(RankedTensorType::get({ShapedType::kDynamic}, producer.getF32Type()));
    producer.create<view_store>(loc, out, copy->getResult(0), coords, "id");
    OpBuilder consumer(op);
    auto load = consumer.create<view_load>(loc, op->getResult(0).getType(), in,
                                           ValueRange{p.column}, "ai");
    op->getResult(0).replaceAllUsesWith(load.getValue());
    op.erase();
  }

  for (auto *op = other.getTerminator()->getPrevNode(); op;) {
    auto *previous = op->getPrevNode();
    if (op->use_empty() && (isa<view_load>(op) || isMemoryEffectFree(op)))
      op->erase();
    op = previous;
  }
  // No second access to an original tensor may remain.
  for (auto read : other.getOps<view_load>())
    if (cast<BlockArgument>(read.getBase()).getArgNumber() < next.bindings->size())
      return {};

  Array modules;
  if (!first.publish(modules) || !next.publish(modules))
    return {};
  return Object{{"transform", "share-inner-reductions"},
                {"members", std::move(modules)}, {"temporaries", std::move(temporaries)},
                {"shared_inputs", int64_t(seen.size())}, {"strip", p.width}, {"extent", p.length}};
}
} // namespace
} // namespace kir

llvm::Expected<llvm::json::Object> compiler::planProgram(const llvm::json::Object &request) {
  auto *modules = request.getArray("members"), *slots = request.getArray("bindings");
  bool single = request.getString("plan") == "reuse-product";
  if (!modules || modules->size() != (single ? 1 : 2) || !slots ||
      slots->size() != modules->size())
    return llvm::createStringError("expected two bound program members");
  MLIRContext context(MLIRContext::Threading::DISABLED);
  context.loadDialect<kir::KirDialect, func::FuncDialect, arith::ArithDialect,
                      math::MathDialect, memref::MemRefDialect, scf::SCFDialect>();
  OwningOpRef<ModuleOp> source[2];
  kir::Member member[2];
  for (unsigned i = 0; i < modules->size(); ++i) {
    auto text = (*modules)[i].getAsString();
    if (!text || !(source[i] = parseSourceString<ModuleOp>(*text, &context)) ||
        failed(mlir::verify(*source[i])))
      return llvm::createStringError("invalid program member");
    if (!member[i].open(*source[i], (*slots)[i].getAsArray(), single))
      return llvm::json::Object{};
  }
  if (single)
    return kir::partition(member[0], request.getInteger("tile_elements").value_or(0));
  return kir::project(member[0], member[1], request);
}
} // namespace intentdsl
