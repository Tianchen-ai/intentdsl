#include "PanelArithmetic.h"
#include "PanelProjection.h"
#include "intentdsl/levels/structured/shared/analysis/OrderedMap.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/MathExtras.h"
#include <bit>

namespace intentdsl::block {
namespace {
using namespace projection;
using namespace compiler;

constexpr StringLiteral domain = "block.ordered_plane_domain";
constexpr StringLiteral schedule = "block.ordered_plane_group";

struct OrderedMaps : shared::panel::OrderedMap {
  using OrderedMap::OrderedMap;
  int64_t group, smallest, largest;
  bool arrays;

  bool matches(const TargetProfile &profile) {
    auto *machine = profile.services.get<OwnerMachine>();
    if (!machine || !profile.features.count("register-segments") ||
        !OrderedMap::matches() || rows * cols > machine->residentElements)
      return false;
    // The verified state is a dense FP32 rectangle. On a fixed-view
    // target, a full vector of adjacent columns can travel with each
    // lane. Dynamic views keep the scalar width: duplicating cells there
    // lengthens every collective on the ordered back edge.
    arrays = profile.features.count("rectangular-tiles");
    int64_t cells = rows * cols;
    int64_t minimum = std::max<int64_t>(1, machine->warpSize / cells);
    int64_t width = 1;
    if (arrays && cells <= machine->warpSize &&
        profile.features.count("contiguous-owner-rows"))
      width = std::min<int64_t>(cols, machine->ownerVectorBytes / sizeof(float));
    int64_t lanes = machine->parallelMembers * std::max<int64_t>(1, width);
    // Pad only whole independent matrices, never a reduction dimension.
    group = std::bit_floor(uint64_t(std::max<int64_t>(1, lanes / cells)));
    smallest = std::min(minimum, group);
    // In addition to a full vector per lane, offer one further vector
    // for native fixed views. This trades parallel owners for independent
    // work within a thread. Do not split a matrix to reach either limit.
    largest = width > 1 ? 2 * group : group;
    while (largest >= smallest &&
           ((machine->residentRegisters && 3 * largest * cells > machine->residentRegisters) ||
            (largest > smallest && largest > count)))
      largest /= 2;
    if (largest < smallest)
      return false;
    group = std::min(group, largest);
    // With vectorized state, one resident group per unit can leave all
    // lanes waiting for the same two dependent axis reductions. Prefer
    // enough tasks to overlap independent chains before widening again.
    int64_t concurrent = width > 1 && steps > 1 ? 2 : 1;
    while (group > minimum && count / group / concurrent < facts.participants)
      group /= 2;
    return true;
  }

  bool supports(int64_t n) const {
    return n >= smallest && n <= largest && llvm::isPowerOf2_64(n);
  }
};

std::optional<OrderedMaps> recover(Operation *op, const TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  auto fn = dyn_cast<func::FuncOp>(op);
  if (!fn || !facts)
    return std::nullopt;
  OrderedMaps p{fn, *facts};
  if (!p.matches(profile))
    return std::nullopt;
  return p;
}

void materialize(OrderedMaps &p) {
  SmallVector<Value> axes{p.output};
  Tiles t(p.fn, "owners", "", "block", axes);
  t.blockFragments = true;
  auto &b = t.b;
  auto loc = t.loc;
  publish(p, p.output, b);
  t.program->setAttr("axes", b.getDenseI64ArrayAttr({0}));
  t.program->setAttr("block.owners", b.getI64IntegerAttr(p.count));
  t.program->setAttr("block.owner_tile", b.getI64IntegerAttr(p.group));
  t.program->setAttr("block.ordered_map", b.getDenseI64ArrayAttr({p.rows, p.cols}));
  auto dims = SmallVector<int64_t>{p.group, p.rows, p.cols};
  auto type = t.shaped(dims, b.getF32Type());
  auto pid = t.pid(0), zero = t.integer(0);
  Value data, address, active;
  if (p.arrays) {
    auto read = t.op("rect_read", {p.input, pid, zero, zero}, type,
                     {b.getNamedAttr("allow_tma", b.getBoolAttr(false))});
    data = read->getResult(0);
  } else {
    auto lane = t.lanes(p.group * p.rows * p.cols);
    Value rowSize = t.like(t.integer(p.rows * p.cols), lane.getType());
    Value colSize = t.like(t.integer(p.cols), lane.getType());
    Value base = b.create<arith::MulIOp>(loc, pid, t.integer(p.group));
    Value owner = b.create<arith::AddIOp>(loc, t.like(base, lane.getType()),
                                         b.create<arith::DivUIOp>(loc, lane, rowSize));
    Value row = b.create<arith::DivUIOp>(loc, b.create<arith::RemUIOp>(loc, lane, rowSize), colSize);
    Value col = b.create<arith::RemUIOp>(loc, lane, colSize);
    address = t.address(p.input, {owner, row, col}, {0, 0, 0});
    if (p.count % p.group)
      active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, owner,
                                       t.like(t.integer(p.count), owner.getType()));
    data = t.reshapeTile(t.read(p.input, address, active), dims);
    if (p.output != p.input)
      address = t.address(p.output, {owner, row, col}, {0, 0, 0});
  }
  DenseMap<Value, Value> values;
  values[p.read->getResult(0)] = data;
  auto emit = [&](Operation &op) {
    SmallVector<Value> inputs;
    for (Value operand : op.getOperands())
      inputs.push_back(t.like(values.lookup(operand), type));
    auto result = applyPanelMap(t, &op, op.getAttrOfType<StringAttr>("opcode").getValue(), inputs);
    compiler::propagateNumericalFlags({&op}, result.getDefiningOp());
    values[op.getResult(0)] = result;
  };
  for (auto &op : p.owner->getRegion(0).front().without_terminator())
    if (named(&op, "kir.map") && p.known.count(op.getResult(0)))
      emit(op);
  auto tick = [&](int64_t n) { return b.create<arith::ConstantIntOp>(loc, n, 32); };
  auto loop = b.create<scf::ForOp>(loc, tick(0), tick(p.steps), tick(1),
                                   ValueRange{values.lookup(p.loop.getInitArgs()[0])});
  loop->setAttr("block.runtime_range", b.getUnitAttr());
  b.setInsertionPointToStart(loop.getBody());
  values[p.loop.getRegionIterArg(0)] = loop.getRegionIterArg(0);
  for (auto &op : p.loop.getBody()->without_terminator()) {
    if (named(&op, "kir.constant"))
      values[op.getResult(0)] = b.create<arith::ConstantOp>(loc, cast<TypedAttr>(op.getAttr("value")));
    else if (named(&op, "kir.reduce")) {
      int64_t axis = op.getAttrOfType<IntegerAttr>("axis").getInt();
      values[op.getResult(0)] = t.reduce(values.lookup(op.getOperand(0)), "sum", axis + 1);
    } else if (named(&op, "kir.slice")) {
      bool byRow = p.known.lookup(op.getResult(0)) == OrderedMaps::RowSlice;
      values[op.getResult(0)] = t.reshapeTile(values.lookup(op.getOperand(0)),
                                              {p.group, byRow ? p.rows : 1, byRow ? 1 : p.cols});
    } else {
      emit(op);
    }
  }
  b.create<scf::YieldOp>(loc, values.lookup(p.loop.getBody()->getTerminator()->getOperand(0)));
  b.setInsertionPointAfter(loop);
  if (p.arrays)
    t.op("rect_write", {p.output, loop.getResult(0), pid, zero, zero});
  else
    t.write(p.output, address, t.reshapeTile(loop.getResult(0), {p.group * p.rows * p.cols}), active);
  t.op("end");
  auto &body = p.fn.front();
  while (body.back().getPrevNode() != &body.front())
    body.back().getPrevNode()->erase();
  p.fn->removeAttr("kir.structured");
}

struct FormOrderedMaps : PassWrapper<FormOrderedMaps, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormOrderedMaps)
  const TargetProfile *target;
  explicit FormOrderedMaps(const TargetProfile &p) : target(&p) {}
  void runOnOperation() override {
    if (recover(getOperation(), *target))
      getOperation()->setAttr(domain, UnitAttr::get(&getContext()));
  }
};
} // namespace

void registerOrderedMaps(compiler::Pipeline &unit) {
  unit.contributions.push_back({
      "ordered-panel-maps", "block@segments",
      [](mlir::OpPassManager &pm, const compiler::TargetProfile &target) {
        pm.addNestedPass<mlir::func::FuncOp>(std::make_unique<FormOrderedMaps>(target));
        return llvm::Error::success();
      }});
  DecisionFamily family;
  family.name = "ordered-plane-group";
  family.applies = [](Operation *op) { return isa<func::FuncOp>(op) && op->hasAttr(domain); };
  family.read = [](Operation *op) { return op->getAttr(schedule); };
  family.write = [](Operation *op, Attribute value) {
    op->setAttr(schedule, value);
    return llvm::Error::success();
  };
  family.verify = [](Operation *op, Attribute value, const TargetProfile &profile) -> llvm::Error {
    auto p = recover(op, profile);
    auto n = dyn_cast_or_null<IntegerAttr>(value);
    if (!p || !n || !n.getType().isSignlessInteger(64) || !p->supports(n.getInt()))
      return llvm::createStringError("ordered plane group violates matrix or target constraints");
    return llvm::Error::success();
  };
  family.verifyCandidate = [](Operation *, const StructuralCandidate &c,
                              const TargetProfile &) -> llvm::Error {
    if (c.topology != "complete-planes" ||
        c.id != "planes-" + std::to_string(cast<IntegerAttr>(c.value).getInt()))
      return llvm::createStringError("inconsistent ordered plane group");
    return llvm::Error::success();
  };
  unit.families.push_back({std::move(family), "block@segments", "block@segments"});
  auto id = unit.qualify("ordered-plane-group");
  Strategy strategy;
  strategy.name = "complete-matrix-groups";
  strategy.family = id;
  strategy.enumerate = [](Operation *op, const TargetProfile &profile, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    auto p = recover(op, profile);
    auto *mt = profile.services.get<MatrixTarget>();
    if (!p || !mt || !mt->implementations.count("tile_reduce"))
      return llvm::createStringError("expected complete ordered planes and a native collective");
    std::vector<StructuralCandidate> choices;
    auto add = [&](int64_t n) {
      choices.push_back({"planes-" + std::to_string(n), "complete-planes",
                         Builder(op->getContext()).getI64IntegerAttr(n),
                         {"independent-owners", "complete-axes", "ordered-carry"},
                         mt->implementations.at("tile_reduce")});
    };
    add(p->group);
    // Probe the adjacent vector widths first under a bounded search.
    for (int64_t factor = 2; factor <= p->largest / p->smallest; factor *= 2) {
      if (factor <= p->largest / p->group)
        add(p->group * factor);
      if (factor <= p->group / p->smallest)
        add(p->group / factor);
    }
    return choices;
  };
  unit.strategies.push_back(std::move(strategy));
  unit.costModels.push_back({"plane-residency", id, "1", [](Operation *op,
      const StructuralCandidate &c, CostContext &ctx) -> llvm::Expected<CostEstimate> {
    auto p = recover(op, ctx.target);
    if (!p)
      return llvm::createStringError("missing ordered plane domain");
    double group = cast<IntegerAttr>(c.value).getInt();
    double cells = double(p->rows) * p->cols;
    double tasks = std::ceil(p->count / group);
    double waves = std::ceil(tasks / std::max<int64_t>(1, p->facts.participants));
    double levels = 0;
    for (auto &operation : p->loop.getBody()->without_terminator())
      if (named(&operation, "kir.reduce")) {
        int64_t axis = operation.getAttrOfType<IntegerAttr>("axis").getInt();
        levels += llvm::Log2_64(axis == 0 ? p->rows : p->cols);
      }
    CostEstimate e;
    e.scope = "full_call";
    e.bottleneck = "ordered axis collectives";
    e.terms["plane_tasks"] = {tasks, "count"};
    e.terms["plane_waves"] = {waves, "count"};
    e.terms["plane_state_words"] = {group * cells, "reg32"};
    e.terms["plane_padding"] = {tasks * group - p->count, "count"};
    e.terms["axis_tree_depth"] = {levels * p->steps, "count"};
    // A dependency count is not a timing calibration. Keep the default
    // vector-width ordering and expose all legal choices for replay.
    return e;
  }});
  unit.realizers.push_back({"place-ordered-planes", id, [](Operation *op, Attribute value,
      const TargetProfile &profile, RewriterBase &) -> llvm::Error {
    auto p = recover(op, profile);
    auto n = dyn_cast_or_null<IntegerAttr>(value);
    if (!p || !n || !p->supports(n.getInt()))
      return llvm::createStringError("cannot place an incomplete ordered matrix");
    p->group = n.getInt();
    materialize(*p);
    op->removeAttr(domain);
    op->removeAttr(schedule);
    return llvm::Error::success();
  }});
}
} // namespace intentdsl::block
