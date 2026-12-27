#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "StableSelection.h"
#include "StripPrefix.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::block {
// Both exits consume the same two tiles. cuTile addresses a rectangle by
// tile index; Triton addresses its elements by projected pointer offsets.
namespace {
// A single compact vector and its original positions form a total
// selection order. A block can publish only the winning position. The
// second stage reads those positions and recovers exact input bits.
struct Selection {
  BlockArgument source;
  bool maximum;
};
std::optional<Selection> vectorSelection(Operation &space) {
  auto fn = space.getParentOfType<func::FuncOp>();
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  if (body.getNumArguments() != 1 || !llvm::hasSingleElement(loops) ||
      fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
    return {};
  auto loop = *loops.begin();
  // Require reduction provenance, not just a similar-looking recurrence.
  if (!loop->hasAttr("block.indexed_reduction") || loop.getNumResults() != 2 ||
      !matchPattern(loop.getLowerBound(), m_One()) ||
      !matchPattern(loop.getStep(), m_One()))
    return {};
  auto carry = stableExtreme(loop);
  if (!carry || !matchPattern(loop.getInitArgs()[carry->index], m_Zero()))
    return {};
  auto seed = loop.getInitArgs()[carry->value].getDefiningOp<memref::LoadOp>();
  auto value = loop.getYieldedValues()[carry->value].getDefiningOp<arith::SelectOp>();
  auto term = value.getFalseValue().getDefiningOp<memref::LoadOp>();
  if (!seed || !term || seed.getMemRef() != term.getMemRef() ||
      seed.getIndices().size() != 1 || !matchPattern(seed.getIndices()[0], m_Zero()) ||
      term.getIndices().size() != 1 || term.getIndices()[0] != loop.getInductionVar() ||
      !isa<FloatType>(term.getType()) || term.getType().getIntOrFloatBitWidth() > 32)
    return {};
  auto src = dyn_cast<BlockArgument>(seed.getMemRef());
  if (!src || src.getOwner() != &fn.front())
    return {};
  for (auto &op : loop.getBody()->without_terminator())
    if (&op != term.getOperation() && (!isPure(&op) || op.getNumRegions()))
      return {};
  bool written = false;
  for (auto &op : body.without_terminator()) {
    if (&op == seed.getOperation() || &op == loop.getOperation() ||
        isa<arith::ConstantOp, arith::IndexCastOp>(op))
      continue;
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!store || store.getIndices().size() != 1 ||
        store.getIndices()[0] != body.getArgument(0))
      return {};
    auto index = store.getValue().getDefiningOp<arith::IndexCastOp>();
    if (store.getValue() != loop.getResult(carry->value) &&
        (!index || !index.getType().isInteger(64) ||
         index.getIn() != loop.getResult(carry->index)))
      return {};
    written = true;
  }
  if (!written)
    return {};
  return Selection{src, carry->maximum};
}
} // namespace

// Split a linear packet into its rectangular suffix and tile number.
// Caller-supplied leading dimensions select a batch, row or group.
bool appendColumnTile(Tiles &t, Value ordinal, ArrayRef<int64_t> domain,
                      int64_t span, SmallVectorImpl<Value> &ids,
                      SmallVectorImpl<int64_t> &sizes) {
  if (t.unit != "exits/cutile" || sizes.size() + domain.size() > 5 ||
      sizes.size() != ids.size() || domain.empty() || span < 1)
    return false;
  SmallVector<int64_t> shape(domain.size(), 1);
  for (unsigned i = domain.size(); i-- > 0;) {
    int64_t width = std::min(span, domain[i]);
    if (width < 1 || span % width || domain[i] % width)
      return false;
    shape[i] = width;
    span /= width;
  }
  if (span != 1)
    return false;
  auto prefix = ids.size();
  ids.resize(prefix + domain.size());
  llvm::append_range(sizes, shape);
  for (unsigned i = domain.size(); i-- > 0;) {
    auto blocks = domain[i] / shape[i];
    if (blocks == 1) {
      ids[prefix + i] = t.integer(0);
      continue;
    }
    ids[prefix + i] = i == 0 ? ordinal :
        Value(t.b.create<arith::RemUIOp>(t.loc, ordinal, t.integer(blocks)));
    if (i) ordinal = t.b.create<arith::DivUIOp>(t.loc, ordinal, t.integer(blocks));
  }
  return true;
}

Value tileRead(Tiles &t, Value view, ValueRange tileIds,
               ArrayRef<int64_t> sizes) {
  auto el = cast<MemRefType>(view.getType()).getElementType();
  if (t.unit == "exits/cutile") {
    SmallVector<Value> args{view};
    llvm::append_range(args, tileIds);
    return t
        .op("rect_read", args, t.shaped(sizes, el),
            t.b.getNamedAttr("allow_tma", t.b.getBoolAttr(false)))
        ->getResult(0);
  }
  SmallVector<Value> ix;
  SmallVector<int64_t> axes;
  for (auto [i, v] : llvm::enumerate(tileIds)) {
    ix.push_back(t.stepped(
        t.b.create<arith::MulIOp>(t.loc, v, t.integer(sizes[i])), sizes[i]));
    axes.push_back(i);
  }
  return t.read(view, t.address(view, ix, axes));
}
void storeRow(Tiles &t, Value view, Value value, Value col, int64_t width,
              Value part) {
  if (t.unit == "exits/cutile") {
    if (part) {
      value = t.op("reshape", value, t.shaped({1, width}, t.elem(value.getType())))
                  ->getResult(0);
      t.op("rect_write", {view, value, part, col});
    } else
      t.op("rect_write", {view, value, col});
  } else {
    auto ix = t.stepped(t.b.create<arith::MulIOp>(t.loc, col, t.integer(width)),
                        width);
    t.write(view,
            part ? t.address(view, {part, ix}, {-1, 0})
                 : t.address(view, ix, {0}),
            value);
  }
}
namespace {
Value reduceColumns(Tiles &t, func::FuncOp target, scf::ForOp loop,
                    Value part, Value col, int64_t height, int64_t width) {
  auto *combine = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
  auto term = combine->getOperand(1);
  DenseMap<Value, Value> values;
  auto lift = [&](auto &self, Value v) -> Value {
    if (auto found = values.lookup(v))
      return found;
    auto full = t.shaped({height, width}, v.getType());
    Value out;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      out = t.like(target.getArgument(arg.getArgNumber()), full);
    } else if (auto load = v.getDefiningOp<memref::LoadOp>()) {
      auto src =
          target.getArgument(cast<BlockArgument>(load.getMemRef()).getArgNumber());
      if (load.getIndices().size() == 2)
        out = tileRead(t, src, {part, col}, {height, width});
      else {
        bool byRow = load.getIndices()[0] == loop.getInductionVar();
        auto cells =
            tileRead(t, src, byRow ? part : col, {byRow ? height : width});
        out = t.like(cells, full, byRow ? 0 : 1);
      }
    } else if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
      out = t.like(t.b.clone(*c)->getResult(0), full);
    } else {
      auto *op = v.getDefiningOp();
      SmallVector<Value> args;
      for (auto a : op->getOperands())
        args.push_back(self(self, a));
      OperationState s(op->getLoc(), op->getName());
      s.addOperands(args);
      s.addTypes(full);
      s.addAttributes(op->getAttrs());
      out = t.b.create(s)->getResult(0);
    }
    return values[v] = out;
  };
  return t.reduce(lift(lift, term), "sum", 0);
}
Value finalValue(Tiles &t, scf::ForOp loop, Value result, Value folded) {
  if (result == loop.getResult(0))
    return folded;
  DenseMap<Value, Value> values{{loop.getResult(0), folded}};
  auto lift = [&](auto &self, Value v) -> Value {
    if (auto value = values.lookup(v))
      return value;
    auto *src = v.getDefiningOp();
    if (auto c = dyn_cast<arith::ConstantOp>(src))
      return values[v] = t.like(t.b.clone(*c)->getResult(0), folded.getType());
    SmallVector<Value> inputs;
    for (auto input : src->getOperands())
      inputs.push_back(self(self, input));
    OperationState op(src->getLoc(), src->getName());
    op.addOperands(inputs);
    op.addTypes(folded.getType());
    op.addAttributes(src->getAttrs());
    return values[v] = t.b.create(op)->getResult(0);
  };
  return lift(lift, result);
}
Value winningPartial(Tiles &t, Selection sel, Value part, int64_t height) {
  Value source = t.fn.getArgument(sel.source.getArgNumber());
  Value input = tileRead(t, source, part, {height});
  Value base = t.b.create<arith::MulIOp>(t.loc, part, t.integer(height));
  Value position = stablePosition(t, input, t.stepped(base, height), sel.maximum, 0);
  Value shortPos = t.b.create<arith::TruncIOp>(t.loc, t.b.getI32Type(), position);
  return t.like(shortPos, t.shaped({1}, t.b.getI32Type()));
}

void mergeSelection(Tiles &t, Selection sel, Value block, int64_t parts,
                    Value group, Block &body) {
  auto asVector = [&](int64_t length, Type elem) { return t.shaped({length}, elem); };
  Value local = t.op("reshape", block, asVector(parts, t.b.getI32Type()))->getResult(0);
  Value indices = t.b.create<arith::ExtUIOp>(t.loc, asVector(parts, t.b.getI64Type()), local);
  auto read = [&](Value pos) { return t.read(sel.source, t.address(sel.source, pos, {0})); };
  Value best = stablePosition(t, read(indices), indices, sel.maximum, 0);
  Value position = t.like(best, asVector(1, t.b.getI64Type()));
  Value value;
  for (auto store : body.getOps<memref::StoreOp>()) {
    bool outputIndex = store.getValue().getDefiningOp<arith::IndexCastOp>() != nullptr;
    if (!outputIndex && !value)
      value = read(position);
    storeRow(t, store.getMemRef(), outputIndex ? position : value, group, 1);
  }
}
} // namespace

std::optional<ColumnFold> ownerColumnFold(Operation &space, const CallFacts &facts) {
  if (auto fold = kir::columnFold(space, facts, /*allowModular=*/true, /*allowFlat=*/true))
    return fold;
  auto selection = vectorSelection(space);
  if (!selection || kir::ownerCount(&space, facts) != 1)
    return {};
  auto &body = space.getRegion(0).front();
  auto loop = *body.getOps<scf::ForOp>().begin();
  auto extent = getConstantIntValue(loop.getUpperBound());
  if (!extent || *extent < 2 || *extent > INT32_MAX)
    return {};
  DenseSet<int64_t> bindings;
  auto compact = [&](Value arg, int64_t n) {
    auto base = dyn_cast<BlockArgument>(arg);
    if (!base || base.getOwner() != &space.getParentOfType<func::FuncOp>().front() ||
        base.getArgNumber() >= facts.arguments.size())
      return false;
    auto *layout = facts.arguments[base.getArgNumber()].getAsObject();
    if (!layout)
      return false;
    auto *shape = layout->getArray("shape"), *stride = layout->getArray("strides");
    auto alias = layout->getInteger("alias_group");
    return shape && stride && shape->size() == 1 && stride->size() == 1 &&
           shape->front().getAsInteger() == n && stride->front().getAsInteger() == 1 &&
           alias && *alias >= 0 && bindings.insert(*alias).second;
  };
  if (!compact(selection->source, *extent))
    return {};
  for (auto store : body.getOps<memref::StoreOp>())
    if (!compact(store.getMemRef(), 1))
      return {};
  ColumnFold plan{*extent, 1};
  plan.flat = plan.indexed = true;
  plan.matrixReads = 1;
  plan.rowBytes = plan.narrowestMatrixElement =
      cast<MemRefType>(selection->source.getType()).getElementType().getIntOrFloatBitWidth() / 8;
  return plan;
}
func::FuncOp columnStage(func::FuncOp fn, StringRef unit, int64_t parts,
                         int64_t cols, int64_t height, int64_t width,
                         bool selection, int64_t warps, int64_t stages,
                         int64_t phases, bool integerCarrier, int64_t packedOperand,
                         int64_t residentBlocks) {
  auto loc = fn.getLoc();
  OpBuilder b(fn);
  auto pre =
      b.create<func::FuncOp>(loc, "column_partials", fn.getFunctionType());
  for (auto key :
       {"denormal-fp-math", "kir.fp_contract", "kir.matmul_precision",
        "kir.normalization", "kir.division", "intent.semantics", "kir.domain_arg"})
    if (auto a = fn->getAttr(key))
      pre->setAttr(key, a);
  pre->setAttr("block.entry", b.getStringAttr(pre.getName()));
  pre.addEntryBlock();
  for (unsigned i = 0; i < fn.getNumArguments(); ++i)
    if (auto a = fn.getArgAttrDict(i))
      pre.setArgAttrs(i, a);
  b.setInsertionPointToEnd(&pre.front());
  b.create<func::ReturnOp>(loc);
  unsigned ws = fn.getNumArguments();
  const char *dtype = integerCarrier ? "i64" : selection ? "i32" : "f32";
  Type wsElement = integerCarrier ? Type(b.getI64Type())
                                 : selection ? Type(b.getI32Type()) : Type(b.getF32Type());
  auto wsTy = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic},
                              wsElement);
  // Runtime workspace is a fresh allocation. Keep its independence
  // visible to strip formation without assuming dense user group IDs.
  DenseSet<int64_t> groups;
  for (unsigned i = 0; i < ws; ++i)
    if (auto group = fn.getArgAttrOfType<IntegerAttr>(i, "block.alias_group"))
      groups.insert(group.getInt());
  int64_t scratchGroup = 0;
  while (groups.contains(scratchGroup))
    ++scratchGroup;
  int64_t storage = parts * phases, pitch = cols;
  if (packedOperand >= 0) {
    // A transpose producer and an aggregate producer share the launch
    // envelope. Keep their live regions disjoint in the same allocation.
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(packedOperand, "block.shape");
    pitch = shape[0];
    storage = shape[1] + llvm::divideCeil(cols, pitch);
  }
  for (auto f : {fn, pre}) {
    f.insertArgument(ws, wsTy, {}, loc);
    f.setArgAttr(ws, "block.alias_group", b.getI64IntegerAttr(scratchGroup));
    f.setArgAttr(ws, "block.shape", b.getDenseI64ArrayAttr({storage, pitch}));
    f.setArgAttr(ws, "block.strides", b.getDenseI64ArrayAttr({pitch, 1}));
  }
  auto abi = llvm::cantFail(
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").str()));
  abi.getAsArray()->push_back(
      llvm::json::Object{{"name", "partials"},
                         {"dtype", dtype},
                         {"direction", phases == 1 ? "Out" : "InOut"},
                         {"dims", llvm::json::Array{storage, pitch}}});
  std::string abiText;
  llvm::raw_string_ostream(abiText) << abi;
  pre->setAttr("kir.abi", b.getStringAttr(abiText));
  llvm::json::Array slots;
  for (unsigned i = 0; i < ws; ++i)
    slots.push_back(i);
  llvm::json::Object native =
      unit == "exits/cutile"
          ? llvm::json::Object{{"num_ctas", 1},
                               {"occupancy", 2},
                               {"opt_level", 3}}
          : llvm::json::Object{{"num_warps", warps}, {"num_stages", stages}};
  if (unit == "exits/cutile" && residentBlocks > 0) {
    native["num_worker_warps"] = warps;
    native["occupancy"] = residentBlocks;
  }
  std::string manifest;
  llvm::json::Object schedule{
      {"entry", pre.getName().str()},
      {"workspace",
       llvm::json::Object{{"shape", llvm::json::Array{storage, pitch}},
                          {"dtype", dtype}}},
      {"arg_slots", std::move(slots)},
      {"grid", llvm::json::Array{cols / width, parts, 1}},
      {"rows", height},
      {"width", width},
      {"native", std::move(native)}};
  if (packedOperand >= 0) schedule["packed_operand"] = packedOperand;
  if (phases > 1) {
    llvm::json::Array entries{pre.getName().str()};
    for (int64_t i = 1; i < phases; ++i)
      entries.push_back("column_partials_" + std::to_string(i));
    schedule["entries"] = std::move(entries);
  }
  llvm::raw_string_ostream(manifest) << llvm::json::Value(std::move(schedule));
  fn->setAttr("block.pre_stage", b.getStringAttr(manifest));
  return pre;
}

// Extract the independent term of a scalar fold over rows. The producer
// keeps the nested reductions, guarded reads and an optional dense result
// together. Only the scalar term crosses the stage boundary. The consumer
// retains the original accumulator, arithmetic flags and reduction order
// permissions, even for an ordered-only sum.
func::FuncOp stageRowTerms(func::FuncOp fn, Operation &space, StringRef unit,
                          const OwnerMachine &machine) {
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto &body = space.getRegion(0).front();
  if (fn->hasAttr("block.pre_stage") || fn->hasAttr("block.owner_scratch") ||
      fn->hasAttr("kir.strict_numerics") || fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      !owners || owners.getInt() != 1 || !tile || tile.getInt() != 1 ||
      body.getNumArguments() != 1 || space.hasAttr("block.row_projection") ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      machine.parallelMembers < 2 || machine.warpSize < 1)
    return {};
  auto extent = [](scf::ForOp loop) -> int64_t {
    if (loop->hasAttr("kir.sequential_state") ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return 0;
    return getConstantIntValue(loop.getUpperBound()).value_or(0);
  };

  scf::ForOp fold, publication;
  int64_t n = 0, width = 0;
  for (auto loop : body.getOps<scf::ForOp>()) {
    auto inner = loop.getBody()->getOps<scf::ForOp>();
    if (inner.empty())
      continue;
    if (!n)
      n = extent(loop);
    if (n < machine.warpSize || n > 65535 || extent(loop) != n)
      return {};
    for (auto member : inner) {
      if (!width)
        width = extent(member);
      if (width < machine.warpSize || extent(member) != width ||
          width > machine.residentRegisters / 4 || n > INT32_MAX / width ||
          !llvm::isPowerOf2_64(width))
        return {};
    }
    if (loop.getNumResults()) {
      if (fold || loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32())
        return {};
      fold = loop;
    } else {
      if (publication)
        return {};
      publication = loop;
    }
  }
  if (!fold)
    return {};
  auto acc = fold.getRegionIterArgs().front();
  auto yield = fold.getBody()->getTerminator();
  auto combine = yield->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!combine || !acc.hasOneUse() || combine->getNextNode() != yield ||
      (combine.getLhs() != acc && combine.getRhs() != acc))
    return {};
  unsigned termSlot = combine.getLhs() == acc ? 1 : 0;
  Value term = combine.getOperand(termSlot);

  // A published row may move with the producer only if it is injective,
  // has no aliases among the other results and cannot affect any load.
  SmallVector<Value> inputs;
  memref::StoreOp mapStore, scalar;
  auto check = space.walk([&](Operation *op) {
    if (op == &space || op->hasTrait<OpTrait::IsTerminator>())
      return WalkResult::advance();
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      inputs.push_back(load.getMemRef());
      return WalkResult::advance();
    }
    if (auto s = dyn_cast<memref::StoreOp>(op)) {
      if (op->getBlock() == &body && !scalar) {
        scalar = s;
        return WalkResult::advance();
      }
      auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
      if (!publication || mapStore || !loop || loop->getParentOp() != publication ||
          loop.getNumResults() || !llvm::equal(s.getIndices(),
              ValueRange{publication.getInductionVar(), loop.getInductionVar()}))
        return WalkResult::interrupt();
      auto view = dyn_cast<BlockArgument>(s.getMemRef());
      if (!view || view.getOwner() != &fn.front())
        return WalkResult::interrupt();
      auto stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                           "block.strides");
      if (!stride || stride.size() != 2 || stride[1] != 1 || stride[0] < width ||
          orderedArgDim(fn, nullptr, view, 0) != n ||
          orderedArgDim(fn, nullptr, view, 1) != width)
        return WalkResult::interrupt();
      mapStore = s;
      return WalkResult::advance();
    }
    if (isa<scf::ForOp, scf::IfOp>(op))
      return WalkResult::advance();
    return op->getNumRegions() || !isMemoryEffectFree(op)
               ? WalkResult::interrupt() : WalkResult::advance();
  });
  if (check.wasInterrupted() || !scalar || bool(publication) != bool(mapStore))
    return {};
  if (mapStore)
    inputs.push_back(mapStore.getMemRef());
  for (Value read : inputs)
    if (!orderedViewsDisjoint(fn, nullptr, scalar.getMemRef(), read) ||
        (mapStore && read != mapStore.getMemRef() &&
         !orderedViewsDisjoint(fn, nullptr, mapStore.getMemRef(), read)))
      return {};
  if (mapStore && llvm::count(inputs, mapStore.getMemRef()) != 1)
    return {};
  // Neither the initial carry nor any scalar computed by a surrounding
  // sweep is available to the row producer.
  for (auto outer : {fold, publication}) {
    if (!outer)
      continue;
    if (outer.walk([&](Operation *op) {
          for (auto v : op->getOperands())
            if (v.getParentBlock() == &body && !v.getDefiningOp<arith::ConstantOp>())
              return WalkResult::interrupt();
          return WalkResult::advance();
        }).wasInterrupted())
      return {};
  }

  unsigned slot = fn.getNumArguments();
  auto pre = columnStage(fn, unit, 1, n, width, 1, false);
  auto loc = fold.getLoc();
  OpBuilder b(&pre.front().front());
  auto layout = b.getDenseI64ArrayAttr({width, n, width, 1});
  space.setAttr("block.column_fold", layout);
  if (shared::isReorderableSum(combine, fold))
    space.setAttr("block.row_projection", b.getI64IntegerAttr(n));
  space.removeAttr("block.reuse_member_reads");
  space.removeAttr("block.overlap_member_reads");
  OperationState state(loc, space.getName());
  state.addOperands(pre.getArgument(slot));
  state.addAttribute("axes", b.getDenseI64ArrayAttr({1}));
  state.addAttribute("block.owner_tile", b.getI64IntegerAttr(1));
  state.addAttribute("block.owners", b.getI64IntegerAttr(n));
  state.addAttribute("block.row_projection", b.getI64IntegerAttr(width));
  state.addRegion();
  Operation *part = b.create(state);
  auto *producer = b.createBlock(&part->getRegion(0));
  Value row = producer->addArgument(b.getIndexType(), loc);
  IRMapping map;
  for (unsigned i = 0; i < slot; ++i)
    map.map(fn.getArgument(i), pre.getArgument(i));
  for (auto c : body.getOps<arith::ConstantOp>())
    b.clone(*c, map);
  map.map(fold.getInductionVar(), row);
  for (auto &op : fold.getBody()->without_terminator())
    if (&op != combine)
      b.clone(op, map);
  if (publication) {
    map.map(publication.getInductionVar(), row);
    for (auto &op : publication.getBody()->without_terminator())
      b.clone(op, map);
    publication.erase();
  }
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  b.create<memref::StoreOp>(loc, map.lookupOrDefault(term), pre.getArgument(slot),
                           ValueRange{zero, row});
  b.clone(*body.getTerminator(), map);

  b.setInsertionPoint(combine);
  auto partial = b.create<memref::LoadOp>(loc, fn.getArgument(slot),
      ValueRange{fold.getLowerBound(), fold.getInductionVar()});
  combine->setOperand(termSlot, partial);
  while (auto *op = partial->getPrevNode())
    op->erase();
  return pre;
}

// Several row-wise consumers may compute the same inner reduction.
// Require equality of the entire SSA body modulo the column induction
// variable. Matching just the iteration space would conflate different
// inputs, different rounding permissions or different projections.
static bool sameStrip(scf::ForOp a, scf::ForOp b, Value aCol, Value bCol) {
  IRMapping eq;
  eq.map(aCol, bCol);
  return OperationEquivalence::isEquivalentTo(
      a, b, [&](Value x, Value y) { return success(eq.lookupOrDefault(x) == y); },
      [&](Value x, Value y) { eq.map(x, y); }, OperationEquivalence::IgnoreLocations);
}

void stageRepeatedRows(func::FuncOp fn, Operation &space, StringRef unit,
                       const OwnerMachine &machine) {
  auto &body = space.getRegion(0).front();
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (body.getNumArguments() != 1 || !owners || !tile || tile.getInt() != 1 ||
      fn->hasAttr("block.pre_stage") || fn->hasAttr("block.owner_scratch") ||
      fn->hasAttr("kir.strict_numerics") || fn->hasAttr("kir.iteration") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      space.hasAttr("block.row_projection") || machine.parallelMembers < 2 ||
      machine.residentRegisters < 1 || machine.warpSize < 1)
    return;
  int64_t rows = owners.getInt(), cols = 0, k = 0;
  if (rows < 1 || rows > 65535)
    return;
  auto extent = [](scf::ForOp loop) -> int64_t {
    if (loop->hasAttr("kir.sequential_state") ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return 0;
    return getConstantIntValue(loop.getUpperBound()).value_or(0);
  };
  Value row = body.getArgument(0);
  SmallVector<std::pair<scf::ForOp, scf::ForOp>> strips;
  memref::StoreOp output;
  for (auto loop : body.getOps<scf::ForOp>()) {
    auto nested = loop.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(nested))
      return;
    auto inner = *nested.begin();
    if (strips.empty()) {
      cols = extent(loop);
      k = extent(inner);
      if (cols < machine.warpSize || k < machine.warpSize ||
          !llvm::isPowerOf2_64(cols) || !llvm::isPowerOf2_64(k) ||
          cols > INT32_MAX / rows || k > INT32_MAX / rows || k > machine.residentRegisters)
        return;
    } else if (cols != extent(loop) ||
               !sameStrip(strips.front().second, inner,
                          strips.front().first.getInductionVar(), loop.getInductionVar()))
      return;
    if (loop.getNumResults()) {
      auto *combine = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
      if (loop.getNumResults() != 1 ||
          (!loop->hasAttr("kir.propagating_max") &&
           !shared::isReorderableSum(combine, loop)))
        return;
    } else {
      auto stores = loop.getBody()->getOps<memref::StoreOp>();
      if (output || !llvm::hasSingleElement(stores))
        return;
      output = *stores.begin();
      if (!llvm::equal(output.getIndices(), ValueRange{row, loop.getInductionVar()}))
        return;
    }
    strips.emplace_back(loop, inner);
  }
  if (strips.size() < 2 || !output)
    return;
  auto [outer, inner] = strips.front();
  if (inner.getNumResults() != 1 || !inner.getResult(0).getType().isF32() ||
      !matchPattern(inner.getInitArgs()[0], m_PosZeroFloat()) ||
      !(inner->hasAttr("block.native_product") ||
        (inner->hasAttr("kir.permutable_reduction") && inner->hasAttr("kir.reassociate"))))
    return;
  auto merge = inner.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  Value acc = inner.getRegionIterArgs()[0];
  if (!merge || !acc.hasOneUse() || !shared::isReorderableSum(merge, inner))
    return;
  Value term = merge.getLhs() == acc ? merge.getRhs() : merge.getLhs();
  Value column = outer.getInductionVar(), depth = inner.getInductionVar();
  auto pure = space.walk([&](Operation *op) {
    if (op == &space || op == output || isa<scf::ForOp>(op) ||
        op->hasTrait<OpTrait::IsTerminator>())
      return WalkResult::advance();
    if (auto load = dyn_cast<memref::LoadOp>(op))
      return orderedViewsDisjoint(fn, nullptr, output.getMemRef(), load.getMemRef())
                 ? WalkResult::advance() : WalkResult::interrupt();
    return op->getNumRegions() || !isMemoryEffectFree(op)
               ? WalkResult::interrupt() : WalkResult::advance();
  });
  if (pure.wasInterrupted())
    return;
  DenseSet<Value> dependencies;
  int64_t reads = 0;
  bool variesByColumn = false;
  auto supported = [&](auto &self, Value v) -> bool {
    if (!v.getType().isF32()) return false;
    if (!dependencies.insert(v).second || v.getDefiningOp<arith::ConstantOp>())
      return true;
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != inner.getBody()) return false;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto base = dyn_cast<BlockArgument>(load.getMemRef());
      if (!base || base.getOwner() != &fn.front() ||
          fn.getArgAttr(base.getArgNumber(), "kir.indexing"))
        return false;
      auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.shape");
      auto stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.strides");
      auto ix = load.getIndices();
      if (!shape || !stride || (ix.size() != 2 && ix.size() != 3) ||
          shape.size() != ix.size() || stride.size() != ix.size() ||
          stride.asArrayRef().back() != 1 || ix.back() != depth ||
          shape.asArrayRef().back() != k)
        return false;
      if (ix.size() == 3 && (ix[0] != row || shape[0] != rows || ix[1] != column))
        return false;
      auto coord = ix[ix.size()-2];
      if ((coord != row && coord != column) ||
          shape[ix.size()-2] != (coord == row ? rows : cols))
        return false;
      variesByColumn |= coord == column;
      ++reads;
      return true;
    }
    return op->getNumResults() == 1 && op->hasTrait<OpTrait::Elementwise>() &&
           isPure(op) && llvm::all_of(op->getOperands(), [&](Value x) { return self(self, x); });
  };
  if (!supported(supported, term) || !variesByColumn)
    return;
  // Keep explicit intermediates within the physical register budget.
  // Issue at least a warp's worth of values, in complete column groups.
  int64_t budget = std::min<int64_t>(machine.residentRegisters / (reads + 2),
                                      int64_t(machine.parallelMembers) * machine.warpSize);
  if (budget / k < 2 || cols <= budget / k)
    return;
  int64_t width = llvm::bit_floor<uint64_t>(budget / k);
  unsigned slot = fn.getNumArguments();
  auto pre = columnStage(fn, unit, rows, cols, k, width, false);
  Tiles t(pre, "column_partials", unit, space.getName().getDialectNamespace(),
          pre.getArgument(slot));
  auto layout = t.b.getDenseI64ArrayAttr({rows * k, cols, k, width});
  t.program->setAttr("block.column_fold", layout);
  space.setAttr("block.column_fold", layout);
  Value group = t.pid(0), part = t.pid(1);
  auto full = t.shaped({width, k}, t.b.getF32Type());
  DenseMap<Value, Value> values;
  auto lift = [&](auto &self, Value v) -> Value {
    if (auto found = values.lookup(v)) return found;
    if (auto c = v.getDefiningOp<arith::ConstantOp>())
      return values[v] = t.like(t.b.clone(*c)->getResult(0), full);
    if (auto load = v.getDefiningOp<memref::LoadOp>()) {
      Value src = pre.getArgument(cast<BlockArgument>(load.getMemRef()).getArgNumber());
      auto ix = load.getIndices();
      Value zero = t.integer(0);
      if (ix.size() == 2 && ix[0] == row) {
        Value frag = tileRead(t, src, {part, zero}, {1, k});
        return values[v] = t.like(t.reshapeTile(frag, {k}), full, 1);
      }
      if (ix.size() == 2)
        return values[v] = tileRead(t, src, {group, zero}, {width, k});
      if (unit == "exits/cutile") {
        auto frag = tileRead(t, src, {part, group, zero}, {1, width, k});
        return values[v] = t.reshapeTile(frag, {width, k});
      }
      auto first = t.b.create<arith::MulIOp>(t.loc, group, t.integer(width));
      auto ids = t.stepped(first, width);
      return values[v] = t.read(src, t.address(src, {part, ids, t.lanes(k)}, {-1, 0, 1}));
    }
    SmallVector<Value> operands;
    for (Value arg : v.getDefiningOp()->getOperands())
      operands.push_back(self(self, arg));
    auto *scalar = v.getDefiningOp();
    OperationState state(scalar->getLoc(), scalar->getName());
    state.addOperands(operands);
    state.addTypes(full);
    state.addAttributes(scalar->getAttrs());
    return values[v] = t.b.create(state)->getResult(0);
  };
  auto sum = t.reduce(lift(lift, term), "sum", 1);
  storeRow(t, pre.getArgument(slot), sum, group, width, part);
  t.op("end");
  // The consumer only reads a private array of scalar summaries. Retain
  // ordinary row lowering for all epilogues, including NaN-aware extrema.
  OpBuilder b(fn);
  for (auto [consumer, producer] : strips) {
    b.setInsertionPoint(producer);
    auto x = b.create<memref::LoadOp>(producer.getLoc(), fn.getArgument(slot),
                                     ValueRange{row, consumer.getInductionVar()});
    producer.getResult(0).replaceAllUsesWith(x);
    producer.erase();
  }
  space.removeAttr("block.overlap_member_reads");
  space.removeAttr("block.reuse_member_reads");
  space.setAttr("block.row_projection", b.getI64IntegerAttr(cols));
}

// A single-owner integer prefix whose contributions are exactly the
// validity bits can obtain its incoming carry from preceding block counts.
// Nothing is inferred about arbitrary scans, in particular no floating
// scan or ordered recurrence acquires permission to reorder.
BlockArgument countPublicationMask(func::FuncOp fn, Operation &space) {
  if (fn->hasAttr("block.pre_stage") || fn->hasAttr("block.owner_scratch") ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip"))
    return {};
  auto &body = space.getRegion(0).front();
  auto branches = body.getOps<scf::IfOp>();
  if (!llvm::hasSingleElement(branches))
    return {};
  auto branch = *branches.begin();
  if (!branch.getElseRegion().empty() ||
      !llvm::hasSingleElement(branch.thenBlock()->without_terminator()))
    return {};
  auto loop = dyn_cast<scf::ForOp>(branch.thenBlock()->front());
  if (!loop || loop->hasAttr("kir.sequential_state") || !loop->use_empty() ||
      loop.getNumResults() != 1 || getConstantIntValue(loop.getInitArgs()[0]) != 0 ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return {};
  auto n = getConstantIntValue(loop.getUpperBound());
  if (!n || *n < 2 || *n > INT32_MAX || !llvm::isPowerOf2_64(*n))
    return {};
  auto prefix = matchPrefixCarry(loop);
  if (!prefix || !prefix->observesOld || prefix->observesNext)
    return {};
  auto mask = prefix->term.getDefiningOp<arith::ExtUIOp>();
  if (!mask || !mask.getIn().getType().isInteger(1))
    return {};
  auto read = mask.getIn().getDefiningOp<memref::LoadOp>();
  if (!read || read.getIndices() != ValueRange{loop.getInductionVar()})
    return {};
  auto source = dyn_cast<BlockArgument>(read.getMemRef());
  if (!source || source.getOwner() != &fn.front() ||
      orderedArgDim(fn, nullptr, source, 0) != n)
    return {};
  auto stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(source.getArgNumber(), "block.strides");
  if (!stride || stride.size() != 1 || stride[0] != 1)
    return {};
  auto guards = loop.getBody()->getOps<scf::IfOp>();
  if (!llvm::hasSingleElement(guards))
    return {};
  auto guard = *guards.begin();
  if (!guard.getElseRegion().empty() ||
      !llvm::hasSingleElement(guard.thenBlock()->without_terminator()))
    return {};
  auto store = dyn_cast<memref::StoreOp>(guard.thenBlock()->front());
  if (!store || !store->hasAttr("kir.disjoint_write"))
    return {};
  for (auto &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (!orderedViewsDisjoint(fn, nullptr, store.getMemRef(), load.getMemRef()))
        return {};
    } else if (&op != guard && !isMemoryEffectFree(&op)) {
      return {};
    }
  }
  return source;
}

// Use the exact ranked strip already selected by owner lowering. One
// count per full strip, then a local scan seeded with the strict prefix
// of those counts. No inter-CTA spin waits, atomics or host scan.
void distributeMaskRanks(Tiles &t, BlockArgument mask, const OwnerMachine &caps) {
  auto loops = t.program->getRegion(0).front().getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops) || !t.program->hasAttr("block.prefix_pipeline"))
    return;
  auto loop = *loops.begin();
  auto n = getConstantIntValue(loop.getUpperBound());
  auto width = getConstantIntValue(loop.getStep());
  if (!n || !width || *width < 1 || !llvm::isPowerOf2_64(*width) ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      *n != orderedArgDim(t.fn, nullptr, mask, 0) ||
      loop.getNumResults() != 1 || !loop->use_empty() || *n % *width)
    return;
  auto init = dyn_cast<RankedTensorType>(loop.getInitArgs()[0].getType());
  int64_t parts = *n / *width;
  if (!init || init.getRank() != 1 || init.getDimSize(0) != 1 ||
      !init.getElementType().isInteger(32) || parts < 4 || parts > 65535 ||
      parts > caps.residentRegisters / 4 || parts > *width)
    return;
  unsigned ws = t.fn.getNumArguments();
  auto pre = columnStage(t.fn, t.unit, 1, parts, *width, 1, true);
  auto layout = t.b.getDenseI64ArrayAttr({*width, parts, *width, 1});
  Tiles partial(pre, "column_partials", t.unit, t.dialect, pre.getArgument(ws));
  partial.program->setAttr("block.column_fold", layout);
  auto group = partial.pid(0);
  Value bits = tileRead(partial, pre.getArgument(mask.getArgNumber()), group, {*width});
  auto words = partial.b.create<arith::ExtUIOp>(t.loc,
      partial.shaped({*width}, partial.b.getI32Type()), bits);
  auto count = partial.reduce(words, "sum", 0);
  auto scalar = partial.like(count, partial.shaped({1}, partial.b.getI32Type()));
  storeRow(partial, pre.getArgument(ws), scalar, group, 1, partial.integer(0));
  partial.op("end");

  OpBuilder::InsertionGuard guard(t.b);
  t.b.setInsertionPoint(loop);
  t.program->setAttr("block.fold_split", t.b.getI64IntegerAttr(parts));
  t.program->setAttr("block.column_fold", layout);
  Value block = t.pid(1);
  Value zero = t.integer(0);
  Value counts = tileRead(t, t.fn.getArgument(ws), {zero, zero}, {1, parts});
  counts = t.reshapeTile(counts, {parts});
  Value i = t.lanes(parts);
  Value before = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::ult, i,
                                         t.like(block, i.getType()));
  auto neutral = t.b.create<arith::ConstantIntOp>(t.loc, 0, 32);
  auto keep = t.b.create<arith::SelectOp>(t.loc, before, counts,
                                         t.like(neutral, counts.getType()));
  Value seed = t.like(t.reduce(keep, "sum", 0), init);
  IRMapping mapping;
  mapping.map(loop.getInductionVar(),
              t.b.create<arith::MulIOp>(t.loc, block, loop.getStep()));
  mapping.map(loop.getRegionIterArgs().front(), seed);
  for (auto &op : loop.getBody()->without_terminator())
    t.b.clone(op, mapping);
  loop.erase();
}

void expandColumnFold(func::FuncOp fn, Operation &space, StringRef unit) {
  auto loc = fn.getLoc();
  auto shape = space.getAttrOfType<DenseI64ArrayAttr>("block.column_fold");
  int64_t rows = shape[0], cols = shape[1], height = shape[2], width = shape[3];
  int64_t parts = rows / height;
  auto &body = space.getRegion(0).front();
  auto loop = *body.getOps<scf::ForOp>().begin();
  auto store = *body.getOps<memref::StoreOp>().begin();
  auto selection = vectorSelection(space);
  if (parts == 1) {
    Tiles panel(fn, "owners", unit);
    Value col = panel.pid(0);
    auto sum = reduceColumns(panel, fn, loop, panel.integer(0), col, height, width);
    storeRow(panel, store.getMemRef(), sum, col, width);
    panel.op("end");
    return;
  }
  unsigned ws = fn.getNumArguments();
  auto pre = columnStage(fn, unit, parts, cols, height, width, bool(selection));
  Tiles t(pre, "column_partials", unit, space.getName().getDialectNamespace(),
          pre.getArgument(ws));
  t.program->setAttr("block.column_fold", shape);
  // Process the high rows first to reuse recent lines from row-major producers.
  // Slots retain their logical row order regardless of CTA launch order.
  Value col = t.pid(0),
        part = t.b.create<arith::SubIOp>(loc, t.integer(parts - 1), t.pid(1));
  auto partial = selection ? winningPartial(t, *selection, part, height)
                           : reduceColumns(t, pre, loop, part, col, height, width);
  storeRow(t, pre.getArgument(ws), partial, col, width, part);
  t.op("end");
  Tiles merge(fn, "owners", unit);
  auto group = merge.pid(0);
  auto block = tileRead(merge, fn.getArgument(ws), {merge.integer(0), group},
                        {parts, width});
  if (selection) {
    mergeSelection(merge, *selection, block, parts, group, body);
  } else {
    auto total = merge.reduce(block, "sum", 0);
    storeRow(merge, store.getMemRef(), finalValue(merge, loop, store.getValue(), total),
             group, width);
  }
  merge.op("end");
}
} // namespace intentdsl::block
