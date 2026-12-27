#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/TileQuotient.h"
#include "OwnerTiles.h"
#include "ProjectedProduct.h"
#include "OwnerPredication.h"
#include "GroupReads.h"
#include "StripContraction.h"
#include "ValueBounds.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
namespace intentdsl::block_pipeline {
void distributeWindow(mlir::func::FuncOp, const compiler::TargetProfile &);
void lowerProjectedExtrema(mlir::Operation &);
void collapseMemberSums(mlir::func::FuncOp, mlir::Operation &, const CallFacts &);
}
namespace intentdsl::block {
void planColumnUpdates(func::FuncOp, Operation &, const compiler::TargetProfile &);
void stageRepeatedMembers(func::FuncOp, Operation &, StringRef, const compiler::TargetProfile &);
void planResidentProducts(func::FuncOp, Operation &, const OwnerMachine &, const CallFacts *);
void orientReductionCarries(OwnerTiles &);
bool distributeMaps(OwnerTiles &, const ParallelMaps &);
bool distributeLongRows(func::FuncOp, Operation &, StringRef, OwnerAccess,
                        const compiler::TargetProfile &);
bool projectNestedRows(func::FuncOp, Operation &, StringRef, OwnerAccess,
                       const compiler::TargetProfile &);
namespace {
// Peel the startup interval of an ordered window. The newest sample may
// still be padding when the run starts before its valid range. Once the
// shared induction variable reaches the invariant lower bound, every
// member of every subsequent group can issue a normal unguarded transfer.
static scf::ForOp peelWindowPadding(scf::ForOp source) {
  auto conditions = source.getBody()->getOps<scf::IfOp>();
  if (!llvm::hasSingleElement(conditions) || source->hasAttr("unsignedCmp"))
    return source;
  auto branch = *conditions.begin();
  auto test = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!test || test.getPredicate() != arith::CmpIPredicate::sge ||
      test.getLhs() != source.getInductionVar() ||
      !source.isDefinedOutsideOfLoop(test.getRhs()) ||
      !branch.getNumResults() || branch.getElseRegion().empty())
    return source;
  OpBuilder b(source);
  auto loc = source.getLoc();
  Value lo = source.getLowerBound(), hi = source.getUpperBound();
  auto less = [&](Value a, Value c) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, a, c);
  };
  Value bound = test.getRhs();
  Value first = b.create<arith::SelectOp>(loc, less(lo, bound), bound, lo);
  first = b.create<arith::SelectOp>(loc, less(first, hi), first, hi);
  auto project = [&](Value from, Value to, ValueRange seed, Block &arm) {
    auto run = b.create<scf::ForOp>(loc, from, to, source.getStep(), seed);
    run->setAttrs(source->getAttrs());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(run.getBody());
    IRMapping map;
    map.map(source.getBody()->getArguments(), run.getBody()->getArguments());
    for (Operation &op : source.getBody()->without_terminator()) {
      if (&op == test && test->hasOneUse())
        continue;
      if (&op != branch) {
        b.clone(op, map);
        continue;
      }
      for (auto &bodyOp : arm.without_terminator())
        b.clone(bodyOp, map);
      for (auto [result, yield] : llvm::zip_equal(branch.getResults(),
                                                  arm.getTerminator()->getOperands()))
        map.map(result, map.lookupOrDefault(yield));
    }
    b.clone(*source.getBody()->getTerminator(), map);
    return run;
  };
  auto head = project(lo, first, source.getInitArgs(), *branch.elseBlock());
  auto body = project(first, hi, head.getResults(), *branch.thenBlock());
  source.replaceAllUsesWith(body.getResults());
  source.erase();
  return body;
}

// Expose independent arithmetic in successive sliding updates after the
// physical owner loop has normalized its trip count. The history remains
// in SSA order. The short suffix starts with the exact last group carry,
// including when all lanes are empty or the interval is smaller than a group.
bool groupWindowUpdates(Operation *program, int64_t taps, const OwnerMachine &machine) {
  auto loops = program->getRegion(0).front().getOps<scf::ForOp>();
  if (taps < 2 || taps > machine.maxGroupReads || !llvm::hasSingleElement(loops))
    return false;
  auto source = *loops.begin();
  auto type = dyn_cast<IntegerType>(source.getInductionVar().getType());
  if (!type || type.getWidth() != 64 || source.getNumRegionIterArgs() + 1 != taps ||
      getConstantIntValue(source.getStep()) != 1)
    return false;
  int64_t factor = llvm::bit_floor<unsigned>(machine.maxGroupReads / taps);
  if (factor <= 1)
    return false;
  source = peelWindowPadding(source);
  OpBuilder b(source);
  auto loc = source.getLoc();
  auto start = source.getLowerBound(), end = source.getUpperBound();
  auto number = [&](int64_t value) -> Value {
    return b.create<arith::ConstantIntOp>(loc, value, 64);
  };
  Value active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, end, start);
  Value stop = b.create<arith::SelectOp>(loc, active, end, start);
  // Subtract only the short suffix, so the final grouped IV never wraps.
  // The modular low bits give the distance modulo the power-of-two group
  // even when the signed distance itself would not fit i64.
  Value span = b.create<arith::SubIOp>(loc, stop, start);
  Value tail = b.create<arith::AndIOp>(loc, span, number(factor - 1));
  Value aligned = b.create<arith::SubIOp>(loc, stop, tail);
  auto group = b.create<scf::ForOp>(loc, start, aligned, number(factor), source.getInitArgs());
  group->setAttrs(source->getAttrs());
  SmallVector<Value> carry(group.getRegionIterArgs());
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(group.getBody());
    for (int64_t lane = 0; lane < factor; ++lane) {
      IRMapping map;
      Value time = group.getInductionVar();
      if (lane)
        time = b.create<arith::AddIOp>(loc, time, number(lane));
      map.map(source.getInductionVar(), time);
      map.map(source.getRegionIterArgs(), carry);
      for (Operation &op : source.getBody()->without_terminator())
        b.clone(op, map);
      carry.clear();
      for (Value next : source.getYieldedValues())
        carry.push_back(map.lookupOrDefault(next));
    }
    b.create<scf::YieldOp>(loc, carry);
  }
  source.getLowerBoundMutable().assign(aligned);
  source.getUpperBoundMutable().assign(stop);
  source.getInitArgsMutable().assign(group.getResults());
  program->setAttr("block.window_group", b.getI64IntegerAttr(factor));
  return true;
}

static void foldOwnerArithmetic(Operation *program) {
  // Keep constants within the callable's tile_program. The ordinary greedy
  // folder hoists them to the function because tile_program captures views.
  program->walk([&](Operation *op) {
    if (op->getName().getDialectNamespace() != "arith" ||
        op->getNumResults() != 1 || op->getNumOperands() == 0)
      return;
    OpBuilder b(op);
    SmallVector<Value> values;
    if (succeeded(b.tryFold(op, values)) && values.size() == 1 &&
        values.front() != op->getResult(0)) {
      op->replaceAllUsesWith(values);
      op->erase();
    }
  });
}

LogicalResult simplifyProjectedOwner(Operation *program) {
  auto *ctx = program->getContext();
  foldOwnerArithmetic(program);
  RewritePatternSet patterns(ctx);
  scf::ForOp::getCanonicalizationPatterns(patterns, ctx);
  GreedyRewriteConfig config;
  config.fold = false;
  config.cseConstants = false;
  if (failed(applyPatternsGreedily(program, std::move(patterns), config)))
    return failure();
  IRRewriter rewriter(ctx);
  DominanceInfo dominance(program);
  eliminateCommonSubExpressions(rewriter, dominance, program);
  return success();
}

// Predication puts independent address calculations back inside a member
// loop. Expose its invariant coordinates before proving disjoint strips.
// A repeated guarded read may cross a publication only when the storage
// groups are distinct. Keep the test, padding and the complete address.
static void shareMemberReads(func::FuncOp fn, Operation &space, const CallFacts *facts) {
  SmallVector<scf::ForOp> maps;
  space.walk([&](scf::ForOp loop) {
    if (loop.getNumResults() || !loop->hasAttr("kir.parallel_member"))
      return;
    if (loop.walk([](memref::StoreOp op) {
          return op->hasAttr("kir.disjoint_write") ? WalkResult::interrupt()
                                                   : WalkResult::advance();
        }).wasInterrupted()) {
      hoistOwnerScalars(loop, [](Operation *) { return false; });
      maps.push_back(loop);
    }
  });
  if (maps.empty())
    return;
  foldOwnerArithmetic(&space);
  IRRewriter rw(space.getContext());
  DominanceInfo dom(&space);
  eliminateCommonSubExpressions(rw, dom, &space);
  bool changed = false;
  for (auto loop : maps) {
    SmallVector<std::pair<scf::IfOp, Value>> loads;
    for (Operation &op : llvm::make_early_inc_range(loop.getBody()->without_terminator())) {
      auto guard = dyn_cast<scf::IfOp>(&op);
      auto *effect = guardedOwnerEffect(guard);
      if (auto read = dyn_cast_or_null<memref::LoadOp>(effect)) {
        auto found = llvm::find_if(loads, [&](auto item) {
          return item.second == read.getMemRef() &&
                 item.first.getCondition() == guard.getCondition() &&
                 OperationEquivalence::isEquivalentTo(
                     guard, item.first, OperationEquivalence::IgnoreLocations);
        });
        if (found == loads.end())
          loads.emplace_back(guard, read.getMemRef());
        else {
          rw.replaceOp(guard, found->first.getResults());
          changed = true;
        }
      } else if (auto store = dyn_cast<memref::StoreOp>(effect ? effect : &op)) {
        llvm::erase_if(loads, [&](const auto &item) {
          return !orderedViewsDisjoint(fn, facts, item.second, store.getMemRef());
        });
      } else if (!isMemoryEffectFree(&op))
        loads.clear();
    }
  }
  if (changed) {
    DominanceInfo updated(&space);
    eliminateCommonSubExpressions(rw, updated, &space);
  }
}

// An immutable slice captured into scratch can feed a subsequent fold
// directly while its source is unchanged. Only consider a complete copy
// with no observable effects and prove an unbroken read-only interval.
static void forwardReductionSnapshots(Operation &space) {
  auto arrays = space.getRegion(0).front().getOps<memref::AllocaOp>();
  for (auto alloc : llvm::make_early_inc_range(arrays)) {
    if (alloc.getType().getRank() != 1 || !alloc.getType().hasStaticShape()) continue;
    kir::OwnerPrivateAccess store;
    SmallVector<kir::OwnerPrivateAccess> reads;
    bool ok = true;
    for (Operation *op : alloc->getUsers()) {
      auto access = dyn_cast<kir::OwnerPrivateAccess>(op);
      if (!access || access.getPrivateBuffer() != alloc || !access.getPrivateOffset())
        ok = false;
      else if (!access.isPrivateWrite())
        reads.push_back(access);
      else if (!store)
        store = access;
      else
        ok = false;
    }
    if (!ok || !store || reads.empty()) continue;
    auto copy = dyn_cast<scf::ForOp>(store->getParentOp());
    auto load = store.getPrivateValue().getDefiningOp<memref::LoadOp>();
    if (!copy || !load || copy.getNumResults() || !load->hasOneUse() ||
        load->getBlock() != copy.getBody() || !llvm::hasNItems(copy.getBody()->without_terminator(), 2) ||
        getConstantIntValue(copy.getLowerBound()) != 0 ||
        getConstantIntValue(copy.getStep()) != 1 ||
        getConstantIntValue(copy.getUpperBound()) != alloc.getType().getDimSize(0) ||
        store.getPrivateOffset() != copy.getInductionVar() ||
        !isa<BlockArgument>(load.getMemRef())) continue;
    auto iv = copy.getInductionVar();
    if (llvm::count(load.getIndices(), iv) != 1) continue;
    auto *scope = copy->getBlock();
    auto *end = copy.getOperation();
    for (auto read : reads) {
      auto fold = dyn_cast<scf::ForOp>(read->getParentOp());
      if (!fold || fold->getBlock() != scope || !copy->isBeforeInBlock(fold) ||
          !fold.getNumResults() || read->hasAttr("block.panel_local")) {
        ok = false;
        break;
      }
      if (end->isBeforeInBlock(fold)) end = fold;
    }
    if (!ok) continue;
    for (auto *cursor = copy->getNextNode(); cursor != end->getNextNode();
         cursor = cursor->getNextNode()) {
      auto touched = cursor->walk([](Operation *op) {
        if (isa<memref::LoadOp, scf::ForOp, scf::YieldOp, kir::OwnerPrivateAccess>(op) ||
            isPure(op))
          return WalkResult::advance();
        return WalkResult::interrupt();
      });
      if (touched.wasInterrupted()) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    for (auto read : reads) {
      OpBuilder b(read.getOperation());
      IRMapping map;
      map.map(iv, read.getPrivateOffset());
      auto mapped = b.clone(*load, map);
      read.getPrivateValue().replaceAllUsesWith(mapped->getResult(0));
      read->erase();
    }
    copy.erase();
    alloc.erase();
  }
}

// After partitioning, a single sequential owner can address one fresh
// scratch allocation using the ordinary target memory operations. Keep
// initialization inside the program so every launch starts a new lifetime.
static LogicalResult bindPrivateViews(func::FuncOp fn, Operation &space) {
  auto allocations = space.getRegion(0).front().getOps<memref::AllocaOp>();
  if (allocations.empty())
    return success();
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  auto width = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!owners || !width || owners.getInt() != 1 || width.getInt() != 1 ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.pair_axis") ||
      fn->hasAttr("block.pre_stage") || fn->hasAttr("block.owner_scratch"))
    return space.emitError("private backing storage requires one execution owner");
  DenseMap<Value, int64_t> starts;
  int64_t size = 0;
  Type element;
  for (auto allocation : allocations) {
    auto type = allocation.getType();
    if (!type.hasStaticShape() || type.getRank() != 1 ||
        (!type.getElementType().isF32() && !type.getElementType().isF64()) ||
        (element && element != type.getElementType()) || type.getDimSize(0) <= 0 ||
        type.getDimSize(0) > INT32_MAX - size)
      return allocation.emitError("unsupported private backing shape");
    element = type.getElementType();
    for (auto *use : allocation->getUsers()) {
      auto cell = dyn_cast<kir::OwnerPrivateAccess>(use);
      if (!cell || !cell.getPrivateOffset() || cell.getPrivateBuffer() != allocation)
        return use->emitError("unrecognized private storage access");
    }
    starts[allocation] = size;
    size += type.getDimSize(0);
  }
  OpBuilder b(fn);
  unsigned slot = fn.getNumArguments();
  fn.insertArgument(slot, MemRefType::get({ShapedType::kDynamic}, element),
                    {}, fn.getLoc());
  fn.setArgAttr(slot, "block.shape", b.getDenseI64ArrayAttr({size}));
  fn.setArgAttr(slot, "block.strides", b.getDenseI64ArrayAttr({1}));
  DenseSet<int64_t> groups;
  for (unsigned i = 0; i < slot; ++i)
    if (auto group = fn.getArgAttrOfType<IntegerAttr>(i, "block.alias_group"))
      groups.insert(group.getInt());
  int64_t fresh = 0;
  while (groups.contains(fresh))
    ++fresh;
  fn.setArgAttr(slot, "block.alias_group", b.getI64IntegerAttr(fresh));
  fn->setAttr("block.owner_scratch", b.getI64IntegerAttr(size));
  Value scratch = fn.getArgument(slot);
  for (auto alloc : llvm::make_early_inc_range(allocations)) {
    int64_t start = starts.lookup(alloc);
    for (auto *access : llvm::make_early_inc_range(alloc->getUsers())) {
      b.setInsertionPoint(access);
      auto loc = access->getLoc();
      auto cell = cast<kir::OwnerPrivateAccess>(access);
      Value at = cell.getPrivateOffset();
      if (start) {
        // Keep a guarded effect as one memory operation. The offset
        // belongs to the enclosing index computation, not the branch.
        OpBuilder::InsertionGuard guard(b);
        if (auto branch = dyn_cast<scf::IfOp>(access->getParentOp());
            branch && at.getParentBlock() == branch->getBlock())
          b.setInsertionPoint(branch);
        at = b.create<arith::AddIOp>(loc, at, b.create<arith::ConstantIndexOp>(loc, start));
      }
      Operation *bound;
      if (!cell.isPrivateWrite()) {
        auto value = b.create<memref::LoadOp>(loc, scratch, at);
        cell.getPrivateValue().replaceAllUsesWith(value);
        bound = value;
      } else {
        bound = b.create<memref::StoreOp>(loc, cell.getPrivateValue(), scratch, at);
      }
      if (auto slot = access->getAttr("block.panel_local"))
        bound->setAttr("block.panel_local", slot);
      if (auto slot = access->getAttr("block.panel_transition"))
        bound->setAttr("block.panel_transition", slot);
      access->erase();
    }
    alloc.erase();
  }
  return success();
}

// A reshape can make an inclusive row scan appear to compute a
// different prefix per flattened output. Recover the original rows
// only for a complete, aligned owner tile. The additive i32 scan is
// exact modulo 2^32 and keeps the left-to-right order of each row.
static bool projectContiguousScans(func::FuncOp fn, Operation &space, StringRef unit,
                                   OwnerAccess access, const OwnerMachine &machine) {
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  auto stores = body.getOps<memref::StoreOp>();
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (body.getNumArguments() != 1 || !llvm::hasSingleElement(loops) ||
      !llvm::hasSingleElement(stores) || !owners || !tile || tile.getInt() <= 0 ||
      owners.getInt() <= 0 || owners.getInt() % tile.getInt() ||
      tile.getInt() > machine.residentRegisters / 4 ||
      fn->hasAttr("block.pre_stage") || fn->hasAttr("kir.iteration") ||
      fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      space.hasAttr("block.fold_split") || space.hasAttr("block.map_strip") ||
      space.hasAttr("block.matrix_rows") || space.hasAttr("block.group_axis") ||
      space.hasAttr("block.pair_axis"))
    return false;
  auto loop = *loops.begin();
  auto output = *stores.begin();
  Value lane = body.getArgument(0);
  if (!loop->hasAttr("kir.inclusive_scan") || loop.getNumResults() != 1 ||
      !loop.getResult(0).getType().isInteger(32) ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      getConstantIntValue(loop.getInitArgs().front()) != 0 ||
      output.getValue() != loop.getResult(0) || output.getIndices() != ValueRange{lane})
    return false;
  auto stop = loop.getUpperBound().getDefiningOp<arith::AddIOp>();
  if (!stop || getConstantIntValue(stop.getRhs()) != 1)
    return false;
  auto mod = stop.getLhs().getDefiningOp<arith::RemUIOp>();
  if (!mod || mod.getLhs() != lane)
    return false;
  auto n = getConstantIntValue(mod.getRhs());
  if (!n || *n < 2 || !llvm::isPowerOf2_64(*n) || tile.getInt() % *n)
    return false;
  auto add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
      add.getLhs() != loop.getRegionIterArgs().front())
    return false;
  Value term = add.getRhs();
  auto extend = term.getDefiningOp<arith::ExtUIOp>();
  auto input = (extend ? extend.getIn() : term).getDefiningOp<memref::LoadOp>();
  if (!input || input->getBlock() != loop.getBody() || input.getIndices().size() != 1 ||
      (extend && !input.getType().isInteger(1)) ||
      !orderedViewsDisjoint(fn, nullptr, input.getMemRef(), output.getMemRef()))
    return false;
  auto address = input.getIndices().front().getDefiningOp<arith::AddIOp>();
  if (!address || address.getRhs() != loop.getInductionVar())
    return false;
  auto base = address.getLhs().getDefiningOp<arith::MulIOp>();
  if (!base || getConstantIntValue(base.getRhs()) != *n)
    return false;
  auto row = base.getLhs().getDefiningOp<arith::DivUIOp>();
  if (!row || row.getLhs() != lane || getConstantIntValue(row.getRhs()) != *n)
    return false;
  for (Value v : {input.getMemRef(), output.getMemRef()}) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() ||
        orderedArgDim(fn, nullptr, v, 0) != owners.getInt())
      return false;
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
    if (!strides || strides.size() != 1 || strides[0] != 1 ||
        fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
      return false;
  }
  for (auto &op : body.without_terminator())
    if (&op != loop && &op != output && !isPure(&op))
      return false;
  for (auto &op : loop.getBody()->without_terminator())
    if (&op != input && !isPure(&op))
      return false;
  OwnerTiles t(fn, space, unit, access);
  t.program->removeAttr("block.overlap_member_reads");
  int64_t width = tile.getInt();
  auto offset = t.b.create<arith::MulIOp>(t.loc, t.pid(0), t.integer(width));
  Value flat = t.stepped(offset, width);
  Value values = t.read(input.getMemRef(), t.address(input.getMemRef(), flat, {0}));
  if (extend)
    values = t.b.create<arith::ExtUIOp>(t.loc, t.shaped({width}, t.b.getI32Type()), values);
  Value rows = t.reshapeTile(values, {width / *n, *n});
  auto prefix = t.op("scan_sum", rows, rows.getType(),
                     {t.b.getNamedAttr("intent.implementation",
                         t.b.getStringAttr((unit + "::inclusive-scan").str()))})->getResult(0);
  t.write(output.getMemRef(), t.address(output.getMemRef(), flat, {0}),
          t.reshapeTile(prefix, {width}));
  t.op("end");
  space.erase();
  return true;
}

LogicalResult expandOwnerVersion(func::FuncOp fn, StringRef unit,
                                 OwnerAccess access,
                                 const intentdsl::compiler::TargetProfile &profile,
                                 const ValueBounds *bounds, bool literal) {
  auto &root = fn.front().front();
  if (intentdsl::kir::orderedOwners(fn)) {
    if (root.hasAttr("block.column_fold")) {
      expandColumnFold(fn, root, unit);
      root.erase();
    } else {
      if (literal)
        root.walk([](Operation *op) {
          if (op->hasAttr("block.masked_dot_update"))
            op->setAttr("block.literal_product",
                        UnitAttr::get(op->getContext()));
          op->removeAttr("block.online_normalization");
        });
      if (!literal && !bounds)
        block_pipeline::distributeWindow(fn, profile);
      if (!literal && !bounds) planColumnUpdates(fn, root, profile);
      clampGuardedOwnerRanges(root);
      if (!literal && !bounds && distributeLongRows(fn, root, unit, access, profile))
        return success();
      if (!literal && !bounds && projectReducedProduct(fn, root, unit, access, profile))
        return success();
      if (root.removeAttr("block.project_nested_rows") && !bounds && !literal) {
        if (projectNestedRows(fn, root, unit, access, profile))
          return success();
        if (auto *facts = profile.services.get<CallFacts>())
          block_pipeline::collapseMemberSums(fn, root, *facts);
        if (auto *caps = profile.services.get<OwnerMachine>()) {
          if (auto pre = stageRowTerms(fn, root, unit, *caps)) {
            block_pipeline::lowerProjectedExtrema(pre.front().front());
            if (failed(expandOwnerVersion(pre, unit, access, profile, nullptr, false)))
              return failure();
            // The companion grid contains one worker for each row term.
            auto &worker = pre.front().front();
            worker.setAttr("calling_convention", StringAttr::get(fn.getContext(), "column_partials"));
            worker.setAttr("block.column_fold", root.getAttr("block.column_fold"));
          } else {
            stageRepeatedRows(fn, root, unit, *caps);
          }
          if (root.hasAttr("block.column_fold"))
            block_pipeline::lowerProjectedExtrema(root);
        }
      }
      const OwnerMachine fallback{1, 0};
      const auto *target = profile.services.get<OwnerMachine>();
      const auto &machine = target ? *target : fallback;
      if (!literal && !bounds) stageRepeatedMembers(fn, root, unit, profile);
      if (!literal && !bounds && projectContiguousScans(fn, root, unit, access, machine))
        return success();
      ParallelMaps maps;
      if (root.removeAttr("block.distribute_maps") && !bounds && !literal)
        if (auto *facts = profile.services.get<CallFacts>())
          maps = planParallelMaps(fn, root, profile, *facts,
              root.getAttrOfType<IntegerAttr>("block.owner_tile").getInt(),
              root.getAttrOfType<IntegerAttr>("block.owners").getInt());
      auto resident = root.hasAttr("block.token_span") ? std::nullopt : residentRow(root, profile);
      // Recheck the first-coordinate proof on structural IR before
      // predication distributes the guard over individual effects.
      auto *call = profile.services.get<CallFacts>();
      bool serialGrid = call && !fn->hasAttr("kir.iteration") &&
                        kir::ownerCount(&root, *call) > 1 && ownerCount(&root, *call) == 1;
      auto rankMask = serialGrid && !literal ? countPublicationMask(fn, root) : BlockArgument();
      auto group = access.groupedPanel ? machine.groupedPanelReads : 0;
      if (root.hasAttr("block.product_tile"))
        return root.emitError("selected matrix product was not materialized at block@normalized");
      if (!literal && !bounds) forwardReductionSnapshots(root);
      planOwnerSweeps(fn, root, profile);
      if (failed(bindPrivateViews(fn, root)))
        return failure();
      {
        if (failed(normalizeOwnerControl(root)))
          return failure();
        shareMemberReads(fn, root, profile.services.get<CallFacts>());
        planOwnerStrips(fn, profile);
        // Range narrowing only applies to loops that the strip planner did
        // not already place. Normalize any newly formed point loops too.
        clampDataGuardedOwnerRanges(root, access.scatterPanelWidth);
        if (failed(normalizeOwnerControl(root, access.uniformBranch)))
          return failure();
        prepareOwnerLoops(root, machine, group);
        if (!literal && !bounds) planResidentProducts(fn, root, machine, call);
      }
      bool overlapReads = bool(root.removeAttr("block.overlap_member_reads"));
      OwnerTiles tiles(fn, root, unit, access);
      tiles.snapshotWords = machine.residentRegisters / 16;
      if (overlapReads)
        tiles.overlapRegisterWords = machine.residentRegisters;
      bool retainDenseScores = root.hasAttr("block.retain_dense_scores");
      for (auto name :
           {"block.value_bounds_placement", "block.value_bounds_cost",
            "block.guard_panel_rows", "block.retain_dense_scores"})
        tiles.program->removeAttr(name);
      tiles.groupedPanelReads = group;
      // Instruction selection consumes the candidate on the source space.
      tiles.program->removeAttr("block.mapped_panel");
      auto projected = bounds ? valueBounds(fn, root) : std::nullopt;
      if (bounds && !projected)
        return root.emitError(
            "lost bounded contraction before tile projection");
      if (projected) {
        projected->placement = bounds->placement;
        projected->suffixOwner = bounds->suffixOwner;
        projected->traversal = bounds->traversal;
        projected->commonDispatch = bounds->commonDispatch;
        projected->keysPerBlock = bounds->keysPerBlock;
      }
      if (resident && tiles.rows == 1)
        tiles.program->setAttr("block.resident_row", UnitAttr::get(fn.getContext()));
      if (failed(tiles.build(projected ? &*projected : nullptr, literal)))
        return failure();
      if (serialGrid) {
        // The Cartesian product of zero independent axes has size one.
        // The tile program retains the captured owner coordinates in
        // the body, but the artificial axis is no longer a grid extent.
        tiles.program->setOperands(ValueRange{});
        tiles.program->setAttr("axes", tiles.b.getDenseI64ArrayAttr({}));
        if (rankMask)
          distributeMaskRanks(tiles, rankMask, machine);
      }
      if (tiles.program->removeAttr("block.reuse_member_reads") && !projected && !literal)
        tiles.reuseMemberReads(machine);
      if (distributeMaps(tiles, maps) && failed(simplifyProjectedOwner(tiles.program)))
        return failure();
      bool projectedRows = root.hasAttr("block.row_projection");
      // Shifted reads require one publication. Simplifying the addresses
      // of an unrelated multi-output map can destroy the shared owner axis
      // needed for rectangular transfer legalization.
      if (root.hasAttr("block.map_strip") && tiles.exactOwners && tiles.rows >= 8 &&
          llvm::count_if(tiles.program->getRegion(0).front(), [](Operation &op) {
            return op.getName().stripDialect() == "tile_write";
          }) == 1) {
        if (failed(simplifyProjectedOwner(tiles.program)) ||
            (tiles.reuseShiftedReads(machine) && failed(simplifyProjectedOwner(tiles.program))))
          return failure();
      }
      if (root.hasAttr("block.window_panel") && failed(simplifyProjectedOwner(tiles.program)))
        return failure();
      if (auto taps = root.getAttrOfType<IntegerAttr>("block.window_taps")) {
        tiles.program->removeAttr("block.window_taps");
        if (groupWindowUpdates(tiles.program, taps.getInt(), machine) &&
            failed(simplifyProjectedOwner(tiles.program)))
          return failure();
      }
      root.erase();
      if (projectedRows) {
        tiles.program->removeAttr("block.row_projection");
        if (failed(simplifyProjectedOwner(tiles.program)))
          return failure();
        if (resident && resident->publications > 1 && tiles.rows == 1) {
          // Only the disjoint multi-output proof permits moving these
          // writes past later reads. After removing one-trip loops, sink
          // the publications in source order and share the pure row DAG.
          auto &body = tiles.program->getRegion(0).front();
          SmallVector<Operation *> writes;
          for (Operation &op : body.without_terminator())
            if (op.getName().stripDialect() == "tile_write")
              writes.push_back(&op);
          if (writes.size() == resident->publications) {
            for (auto *write : writes)
              write->moveBefore(body.getTerminator());
            if (failed(simplifyProjectedOwner(tiles.program)))
              return failure();
          }
        }
      }
      // A complete row can share its denominator without rounding the
      // reciprocal to f32. Unlike a contraction epilogue, its numerator
      // often also feeds the reduction. Use the target's row allocation
      // and restrict sharing to the single final publication.
      auto *budget = profile.services.get<RowRegisterBudget>();
      if (budget && resident && tiles.rows == 1 && resident->publications == 1 &&
          !fn->hasAttr("kir.strict_numerics") &&
          profile.features.count("native-binary64-math") &&
          profile.features.count("wide-broadcast-division")) {
        tiles.program->walk([&](arith::DivFOp div) {
          if (div->getParentOp() != tiles.program)
            return;
          auto *rhs = div.getRhs().getDefiningOp();
          if (rhs && rhs->getName().getStringRef() == "block.tile_broadcast" &&
              rhs->getAttrOfType<IntegerAttr>("axis").getInt() == 0)
            widenHalfQuotient(div, budget->words);
        });
      }
      if (failed(fuseOnlineOwnerStrips(*tiles.program)))
        return failure();
      optimizeStripContractions(tiles);
      guardExpensiveMaps(tiles, access.uniformBranch);
      if (profile.features.count("native-binary64-math"))
        guardMonotoneTails(tiles, machine.fullUnrollTrips);
      if (profile.features.count("register-segments"))
        orientReductionCarries(tiles);
      if (retainDenseScores) {
        SmallVector<scf::ForOp> panels;
        tiles.program->walk([&](scf::ForOp loop) {
          if (loop->hasAttr("block.contribution_width"))
            panels.push_back(loop);
        });
        for (auto loop : panels) {
          auto lo = getConstantIntValue(loop.getLowerBound());
          auto hi = getConstantIntValue(loop.getUpperBound());
          auto step = getConstantIntValue(loop.getStep());
          if (lo && hi && step && *step > 0 && *hi > *lo) {
            auto count = llvm::divideCeil(*hi - *lo, *step);
            if (count <= machine.fullUnrollTrips &&
                failed(loopUnrollByFactor(loop, count)))
              return failure();
          }
        }
        if (failed(simplifyProjectedOwner(tiles.program)))
          return failure();
      }
    }
  }
  return success();
}

LogicalResult expandOwnerProgram(func::FuncOp fn, StringRef unit,
                                 OwnerAccess access,
                                 const intentdsl::compiler::TargetProfile &profile) {
  if (!kir::orderedOwners(fn))
    return success();
  auto &space = fn.front().front();
  if (!needsValueBounds(space)) {
    prepareIndirectValueBounds(fn, space, unit);
    return expandOwnerVersion(fn, unit, access, profile, nullptr, false);
  }
  auto plan = valueBounds(fn, space);
  if (!plan || plan->limit < 0 ||
      !readOnlyInRegion(fn.getArgument(plan->slot), space.getRegion(0)) ||
      !llvm::all_of(plan->slots,
                    [&](unsigned s) {
                      return readOnlyInRegion(fn.getArgument(s),
                                              space.getRegion(0));
                    }) ||
      !llvm::all_of(plan->keySlots, [&](unsigned s) {
        return readOnlyInRegion(fn.getArgument(s), space.getRegion(0));
      }))
    return expandOwnerVersion(fn, unit, access, profile, nullptr, true);
  auto placement =
      space.getAttrOfType<StringAttr>("block.value_bounds_placement");
  if (placement == "dense")
    return expandOwnerVersion(fn, unit, access, profile, nullptr, true);
  if (placement == "prologue") {
    plan->placement = BoundsPlacement::Prologue;
    plan->keysPerBlock =
        space.getAttrOfType<IntegerAttr>("block.guard_panel_rows").getInt();
  }
  if (plan->placement == BoundsPlacement::Shared)
    materializeValueBounds(fn, unit, *plan);
  // Assign the same owners to both arms before specializing their loops.
  // Cheap uniform branches can load a shared summary at each use, keeping
  // its predicate out of the matrix loop's live range. A CTA-local summary
  // or a target with costly uniform branches uses a single dispatch.
  plan->commonDispatch = plan->placement == BoundsPlacement::Prologue ||
                         access.uniformBranch.control != 0;
  if (plan->commonDispatch)
    plan->traversal = ownerPanelTraversal(space);
  auto literal = fn.clone();
  literal.setName((fn.getName() + "_literal").str());
  OpBuilder(fn).insert(literal);
  if (failed(
          expandOwnerVersion(literal, unit, access, profile, &*plan, true)) ||
      failed(expandOwnerVersion(fn, unit, access, profile, &*plan, false)))
    return failure();
  auto &body = fn.front().front().getRegion(0).front();
  auto &fallback = literal.front().front().getRegion(0).front();
  IRMapping args;
  args.map(literal.getArguments(), fn.getArguments());
  OpBuilder b(body.getTerminator());
  if (plan->commonDispatch) {
    auto branches = body.getOps<scf::IfOp>();
    auto version = llvm::find_if(branches, [](scf::IfOp op) {
      return op->hasAttr("block.value_guard");
    });
    if (version == branches.end())
      return fn.emitError("missing guarded owner dispatch");
    scf::IfOp branch = *version;
    branch->removeAttr("block.value_guard");
    b.setInsertionPoint(branch.elseYield());
  }
  for (auto &op : fallback.without_terminator())
    b.clone(op, args);
  literal.erase();
  return success();
}

struct ExpandOwnerPrograms
    : PassWrapper<ExpandOwnerPrograms, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandOwnerPrograms)
  ExpandOwnerPrograms(StringRef unit, OwnerAccess access,
                      const intentdsl::compiler::TargetProfile &profile)
      : unit(unit), access(access), profile(profile) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<iblock::IblockDialect, arith::ArithDialect, scf::SCFDialect,
                    math::MathDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>())
      if (failed(expandOwnerProgram(fn, unit, access, profile)))
        return signalPassFailure();
  }

  StringRef unit;
  OwnerAccess access;
  intentdsl::compiler::TargetProfile profile;
};
} // namespace

void expandOwnerPrograms(OpPassManager &pm, StringRef unit, OwnerAccess access,
                         const intentdsl::compiler::TargetProfile &profile) {
  pm.addPass(std::make_unique<ExpandOwnerPrograms>(unit, access, profile));
}

LogicalResult verifyOwnerFragments(ModuleOp m, const intentdsl::compiler::TargetProfile &) {
  for (auto fn : m.getOps<func::FuncOp>())
    if (kir::orderedOwners(fn))
      return fn.emitOpError("ordered owner space was not expanded");
  return success();
}
} // namespace intentdsl::block
