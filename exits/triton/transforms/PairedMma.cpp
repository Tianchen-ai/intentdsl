#include "../capabilities/Target.h"
#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/execution/block/ir/PanelReads.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"

namespace intentdsl::triton_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;
namespace {
constexpr StringLiteral schedule = "triton_src.group_issue";
constexpr StringLiteral pending = "triton_src.pending_result";
constexpr StringLiteral held = "triton_src.held_panel";
constexpr StringLiteral bank = "triton_src.alternating_panel";

bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}

Operation *transfer(Value tile) {
  auto *shape = tile.getDefiningOp();
  if (!named(shape, "triton_src.reshape"))
    return nullptr;
  auto *read = shape->getOperand(0).getDefiningOp();
  return named(read, "triton_src.desc_read") ? read : nullptr;
}

bool denseDescriptor(Operation *op, int64_t n) {
  auto shape = op->getAttrOfType<DenseI64ArrayAttr>("view_shape");
  auto tile = op->getAttrOfType<DenseI64ArrayAttr>("block_shape");
  auto stride = op->getAttrOfType<DenseI64ArrayAttr>("view_strides");
  if (!op->hasAttr("triton_src.host") || !shape || !tile || !stride ||
      shape.size() < 2 || tile.size() != shape.size() || stride.size() != shape.size() ||
      shape[shape.size()-1] != n || shape[shape.size()-2] % n)
    return false;
  // Flatten only complete row-major slabs. A rank-changing host view
  // must not introduce a copy, a changed pitch, or a cross-batch tail.
  int64_t pitch = 1;
  for (int i = int(shape.size()) - 1; i >= 0; --i) {
    if (shape[i] < 1 || stride[i] != pitch ||
        tile[i] != (i + 2 >= int(shape.size()) ? n : 1) ||
        __builtin_mul_overflow(pitch, shape[i], &pitch))
      return false;
  }
  return pitch / n <= INT32_MAX;
}

bool orientation(Operation *op) {
  return op->getAttrOfType<BoolAttr>("transpose_rhs").getValue();
}

// A paired program projects every descriptor onto a dense [rows, n] view.
// Recheck that projection at replay, including the synchronous products
// around the pair. Dropping a reshape is legal only for singleton batch
// axes of a full descriptor block.
bool projection(Operation &entry, Operation *pair, scf::ForOp loop, int64_t n,
                Operation *a, Operation *b, Operation *d) {
  auto guard = dyn_cast<scf::IfOp>(loop->getParentOp());
  if (!guard || loop->getBlock() != &guard.getThenRegion().front())
    return false;
  auto test = guard.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!test || test.getPredicate() != arith::CmpIPredicate::slt ||
      test.getLhs() != loop.getLowerBound() || test.getRhs() != loop.getUpperBound())
    return false;
  auto narrow = cast<RankedTensorType>(pair->getOperand(0).getType());
  if (narrow.getDimSize(0) != n)
    return false;
  auto wide = pair->getResult(0).getType();
  Value heldDesc = a->getOperand(0), nextDesc = b->getOperand(0), bankDesc = d->getOperand(0);
  auto valid = [&](Operation *op) -> bool {
    StringRef kind = op->getName().stripDialect();
    if (op != loop.getOperation() &&
        (op->hasAttr(pending) || op->hasAttr("triton_src.pending_type")))
      return false;
    if (op->getName().getDialectNamespace() != "triton_src")
      return !op->hasAttr(bank) && !op->hasAttr(held) && !op->hasAttr(schedule);
    bool read = kind == "desc_read", write = kind == "desc_write";
    bool scheduled = read || write || kind == "reshape" || kind == "tile_axis" ||
                     kind == "tile_broadcast" || kind == "tile_dot";
    if (op->hasAttr(schedule) != scheduled)
      return false;
    if (kind == "make_desc")
      return !op->hasAttr(held) && op->hasAttr(bank) == (op->getResult(0) == bankDesc) &&
             denseDescriptor(op, n);
    if (op->hasAttr(held) != (read && op->getOperand(0) == heldDesc) ||
        op->hasAttr(bank) != (read && op->getOperand(0) == bankDesc))
      return false;
    if (read || write) {
      Value desc = op->getOperand(0);
      auto *source = desc.getDefiningOp();
      if (!named(source, "triton_src.make_desc"))
        return false;
      for (auto name : {"view_shape", "view_strides", "block_shape"})
        if (source->getAttr(name) != op->getAttr(name))
          return false;
      if (read) {
        if ((desc != heldDesc && desc != nextDesc && desc != bankDesc) ||
            (desc == heldDesc && op != a) ||
            (op->getBlock() == loop.getBody() && op != b && op != d))
          return false;
        Value panel = op->getResult(0);
        return panel.hasOneUse() && named(*panel.getUsers().begin(), "triton_src.reshape");
      }
      return !loop->isAncestor(op) && desc != heldDesc && desc != nextDesc && desc != bankDesc &&
             named(op->getOperand(1).getDefiningOp(), "triton_src.reshape");
    }
    if (kind == "reshape") {
      Value panel = op->getResult(0);
      auto *read = op->getOperand(0).getDefiningOp();
      if (named(read, "triton_src.desc_read"))
        return panel.getType() == narrow && (read == a || panel.hasOneUse()) &&
               llvm::all_of(panel.getUsers(), [&](Operation *use) {
                 return use == pair || named(use, "triton_src.tile_dot");
               });
      return panel.hasOneUse() && named(*panel.getUsers().begin(), "triton_src.desc_write") &&
             op->getOperand(0).getType() == narrow;
    }
    if (kind == "tile_dot") {
      auto *rhs = transfer(op->getOperand(1));
      if (!rhs || op->getResult(0).getType() != wide)
        return false;
      if (orientation(op))
        return op->getNumOperands() == 2 && transfer(op->getOperand(0)) == a &&
               rhs->getOperand(0) == nextDesc;
      return op->getNumOperands() == 3 && op->getOperand(0).getType() == narrow &&
             op->getOperand(2).getType() == wide && rhs->getOperand(0) == bankDesc;
    }
    if (kind == "tile_axis" || kind == "tile_broadcast" || kind == "tile_reduce") {
      auto ty = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      return ty && (ty.getShape() == ArrayRef<int64_t>{n} ||
                    (kind == "tile_broadcast" && ty.getShape() == ArrayRef<int64_t>{n, n}));
    }
    return op == pair || kind == "tile_pid" || kind == "tile_program" || kind == "end";
  };
  auto status = entry.walk([&](Operation *op) {
    return valid(op) ? WalkResult::advance() : WalkResult::interrupt();
  });
  return !status.wasInterrupted();
}

std::optional<unsigned> yieldSlot(scf::ForOp loop, Value v) {
  auto *yield = loop.getBody()->getTerminator();
  if (!v.hasOneUse() || *v.getUsers().begin() != yield)
    return {};
  return v.use_begin()->getOperandNumber();
}

bool adjacent(Value next, Value current, int64_t width) {
  auto add = next.getDefiningOp<arith::AddIOp>();
  return add && add.getLhs() == current && getConstantIntValue(add.getRhs()) == width;
}

bool compatiblePanels(Operation *a, Operation *b, Operation *d,
                      scf::ForOp loop, int64_t n) {
  if (!a || !b || !d || a->getBlock() == loop.getBody() ||
      b->getBlock() != loop.getBody() || d->getBlock() != loop.getBody() ||
      b->getNumOperands() < 3 || d->getNumOperands() < 3 ||
      b->getOperand(0) == d->getOperand(0) ||
      a->getOperand(0) == b->getOperand(0) || a->getOperand(0) == d->getOperand(0))
    return false;
  // The bank number is the parity of the *logical row tile*. Prove it
  // changes on every iteration before allowing one outstanding reader.
  Value now = d->getOperand(d->getNumOperands() - 2);
  auto cast = now.getDefiningOp<arith::IndexCastOp>();
  return cast && cast.getIn() == loop.getInductionVar() &&
         getConstantIntValue(loop.getLowerBound()) == 0 &&
         getConstantIntValue(loop.getStep()) == n &&
         adjacent(b->getOperand(b->getNumOperands() - 2), now, n);
}

bool hardware(const TargetProfile &profile, int64_t n) {
  auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>();
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  auto *file = profile.services.facts.find("register_file");
  // Two FP32 accumulator tiles, one narrowed LHS, row reductions and
  // index reserve. Shared memory retains A, B, two D buffers and barriers.
  return (n == 64 || n == 128) && profile.features.count("paired-warpgroup") &&
         profile.features.count("warp-group-mma") && target && target->permitTma &&
         target->maxWarps >= unsigned(n / 16) && machine && machine->panelBytes >= 8*n*n + 1024 &&
         file && file->value.getAsNumber().value_or(0) >= (5*n*n/2 + 64*n);
}
} // namespace

void schedulePanelReads(func::FuncOp fn, const TargetProfile &profile) {
  auto &entry = fn.front().front();
  auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto members = entry.getAttrOfType<IntegerAttr>("block.token_span");
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  if (!profile.features.count("parallel-panel-reads") || !machine ||
      !entry.hasAttr("triton_src.guarded_prefix") || !rows || rows != members ||
      fn->hasAttr("kir.strict_numerics") || entry.hasAttr("block.segment_score_lookahead") ||
      profile.features.count("paired-warpgroup"))
    return;
  entry.walk([&](scf::ForOp loop) {
    if (getConstantIntValue(loop.getLowerBound()) == 0 &&
        getConstantIntValue(loop.getStep()) == members.getInt() &&
        isa_and_nonnull<scf::IfOp>(loop->getParentOp()) &&
        intentdsl::block::issuePanelReads(
            loop, machine->panelBytes, "triton_src.desc_read", [](Operation *read) {
              auto *desc = read->getOperand(0).getDefiningOp();
              return named(desc, "triton_src.make_desc") && desc->hasAttr("triton_src.host");
            }))
      loop->setAttr("triton_src.parallel_panel_reads", UnitAttr::get(fn.getContext()));
  });
}

LogicalResult schedulePairedMma(func::FuncOp fn, const TargetProfile &profile) {
  if (!profile.features.count("paired-warpgroup"))
    return success();
  auto reject = [&]() { return fn.emitError("paired MMA needs independent full tiles, one guarded "
                                           "ordered lookahead and aligned SM90 host descriptors"),
                              failure(); };
  auto &entry = fn.front().front();
  auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto span = entry.getAttrOfType<IntegerAttr>("block.token_span");
  if (!rows || !span || rows != span || !hardware(profile, rows.getInt()) ||
      !entry.hasAttr("block.segment_score_lookahead") || !entry.hasAttr("triton_src.guarded_prefix") ||
      fn->hasAttr("kir.strict_numerics"))
    return reject();
  int64_t n = rows.getInt();
  SmallVector<scf::ForOp> loops;
  entry.walk([&](scf::ForOp loop) { loops.push_back(loop); });
  if (loops.size() != 1)
    return reject();
  auto loop = loops.front();
  Operation *first = nullptr, *second = nullptr;
  for (Operation &op : *loop.getBody()) {
    if (!named(&op, "triton_src.tile_dot"))
      continue;
    Operation *&slot = orientation(&op) ? first : second;
    if (slot)
      return reject();
    slot = &op;
  }
  if (!first || !second || first->getNumOperands() != 2 || second->getNumOperands() != 3)
    return reject();
  auto carrySlot = yieldSlot(loop, second->getResult(0));
  auto firstSlot = yieldSlot(loop, first->getResult(0));
  if (!carrySlot || !firstSlot)
    return reject();
  Value carry = loop.getRegionIterArg(*carrySlot);
  auto mul = second->getOperand(2).getDefiningOp<arith::MulFOp>();
  if (!mul || !mul->hasOneUse() || !carry.hasOneUse() ||
      (mul.getLhs() != carry && mul.getRhs() != carry))
    return reject();
  Value factor = mul.getLhs() == carry ? mul.getRhs() : mul.getLhs();
  auto *a = transfer(first->getOperand(0));
  auto *b = transfer(first->getOperand(1));
  auto *d = transfer(second->getOperand(1));
  if (!compatiblePanels(a, b, d, loop, n))
    return reject();
  auto query = a->getOperand(0), next = b->getOperand(0), values = d->getOperand(0);
  llvm::SetVector<Operation *> early;
  for (auto *read : {b, d}) {
    for (auto offset : read->getOperands().drop_front())
      if (!intentdsl::block::collectPanelIndex(offset, loop, early))
        return reject();
    early.insert(read);
  }
  OpBuilder builder(loop);
  auto flag = builder.getUnitAttr();
  auto status = entry.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    if (name == "triton_src.make_desc") {
      if (!denseDescriptor(op, n))
        return WalkResult::interrupt();
      if (op->getResult(0) == values)
        op->setAttr(bank, flag);
    } else if (name == "triton_src.desc_read") {
      if (op->getOperand(0) == query)
        op->setAttr(held, flag);
      else if (op->getOperand(0) == values)
        op->setAttr(bank, flag);
      else if (op->getOperand(0) != next)
        return WalkResult::interrupt();
      op->setAttr(schedule, flag);
    } else if (name == "triton_src.desc_write" || name == "triton_src.reshape" ||
               name == "triton_src.tile_broadcast" || name == "triton_src.tile_axis" ||
               name == "triton_src.tile_dot") {
      op->setAttr(schedule, flag);
    } else if (name == "triton_src.tile_address" || name == "triton_src.tile_read" ||
               name == "triton_src.tile_write" || name == "triton_src.transpose") {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return reject();
  // Move only descriptor coordinates and their two read-only copies. No
  // computation of scores, probabilities, scaling factors or reductions
  // changes order relative to another state update.
  for (auto *op : llvm::reverse(early))
    if (op != &loop.getBody()->front())
      op->moveBefore(&loop.getBody()->front());
  builder.setInsertionPoint(loop.getBody()->getTerminator());
  OperationState pair(loop.getLoc(), "triton_src.paired_mma");
  pair.addOperands({first->getOperand(0), first->getOperand(1), second->getOperand(0),
                    second->getOperand(1), carry, factor});
  pair.addTypes({first->getResult(0).getType(), second->getResult(0).getType()});
  pair.addAttribute("intent.implementation", builder.getStringAttr("exits/triton::paired-mma"));
  auto *op = builder.create(pair);
  first->getResult(0).replaceAllUsesWith(op->getResult(0));
  second->getResult(0).replaceAllUsesWith(op->getResult(1));
  first->erase();
  second->erase();
  mul.erase();
  loop->setAttr(pending, builder.getI64IntegerAttr(*carrySlot));
  loop->setAttr("triton_src.pending_type", TypeAttr::get(getElementTypeOrSelf(op->getOperand(2))));
  fn->setAttr(schedule, flag);
  return success();
}

LogicalResult verifyPairedMma(func::FuncOp fn, const TargetProfile &profile) {
  auto &entry = fn.front().front();
  bool enabled = fn->hasAttr(schedule);
  if (enabled != bool(profile.features.count("paired-warpgroup")))
    return fn.emitError("paired MMA capability differs from the launch");
  unsigned pairs = 0;
  auto checked = entry.walk([&](Operation *op) {
    if (!enabled && (op->hasAttr(schedule) || op->hasAttr(pending) ||
                     op->hasAttr("triton_src.pending_type") ||
                     op->hasAttr(held) || op->hasAttr(bank)))
      return WalkResult::interrupt();
    if (!named(op, "triton_src.paired_mma"))
      return WalkResult::advance();
    auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
    auto rows = entry.getAttrOfType<IntegerAttr>("block.owner_tile");
    if (!loop || !rows || entry.getAttr("block.token_span") != rows ||
        fn->hasAttr("kir.strict_numerics") || !hardware(profile, rows.getInt()) ||
        !entry.hasAttr("block.segment_score_lookahead") ||
        !entry.hasAttr("triton_src.guarded_prefix") ||
        op->getAttrOfType<StringAttr>("intent.implementation") != "exits/triton::paired-mma" ||
        failed(verifyContractOp(op, profile)))
      return WalkResult::interrupt();
    auto slot = yieldSlot(loop, op->getResult(1));
    auto drain = loop->getAttrOfType<IntegerAttr>(pending);
    auto storage = loop->getAttrOfType<TypeAttr>("triton_src.pending_type");
    if (!yieldSlot(loop, op->getResult(0)) || !slot || !drain || drain.getInt() != *slot ||
        !storage || storage.getValue() != getElementTypeOrSelf(op->getOperand(2)) ||
        op->getOperand(4) != loop.getRegionIterArg(*slot) || !op->getOperand(4).hasOneUse())
      return WalkResult::interrupt();
    auto *a = transfer(op->getOperand(0));
    auto *b = transfer(op->getOperand(1));
    auto *d = transfer(op->getOperand(3));
    if (!compatiblePanels(a, b, d, loop, rows.getInt()) ||
        !projection(entry, op, loop, rows.getInt(), a, b, d))
      return WalkResult::interrupt();
    ++pairs;
    return WalkResult::advance();
  });
  if (checked.wasInterrupted() || pairs != unsigned(enabled))
    return fn.emitError("invalid paired MMA dependency, banking or drain");
  return success();
}
} // namespace intentdsl::triton_pipeline
