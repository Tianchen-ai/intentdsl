#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/cpu/cost/PanelLayout.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/StationaryRows.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/structured/shared/analysis/OwnerUniformity.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "intentdsl/Analysis/Access.h"
#include "mlir/IR/IRMapping.h"
#include <numeric>

#define GET_OP_CLASSES
#include "Ops.h.inc"

using namespace mlir;
namespace intentdsl::cpu {
static bool hasOwnerWrite(Value view) {
  return llvm::any_of(view.getUsers(), [](Operation *user) {
    return isa<memref::StoreOp, OrderedSliceWrite, memref::AtomicRMWOp,
               OrderedOwnerAtomic>(user);
  });
}

static bool sameInterval(Value v, BlockArgument head, Value projected,
                         int64_t alignedBatch = 0) {
  if (projected && v == projected)
    return true;
  if (v == head)
    return false;
  if (auto a = dyn_cast<BlockArgument>(v)) {
    if (auto loop = dyn_cast<scf::ForOp>(a.getOwner()->getParentOp()))
      return v == loop.getInductionVar() &&
             sameInterval(loop.getLowerBound(), head, projected, alignedBatch) &&
             sameInterval(loop.getUpperBound(), head, projected, alignedBatch) &&
             sameInterval(loop.getStep(), head, projected, alignedBatch);
    return true;
  }
  auto *p = v.getDefiningOp();
  if (auto quotient = dyn_cast_or_null<arith::FloorDivSIOp>(p);
      alignedBatch && quotient && quotient->hasAttr("cpu.owner_group_quotient"))
    if (quotient.getLhs() == head &&
        getConstantIntValue(quotient.getRhs()) == alignedBatch)
      return true;
  if (auto ld = dyn_cast<memref::LoadOp>(p))
    if (hasOwnerWrite(ld.getMemref()))
      return false;
  if (auto branch = dyn_cast<scf::IfOp>(p))
    return branch.getNumResults() == 1 &&
           sameInterval(branch.getCondition(), head, projected, alignedBatch) &&
           sameInterval(branch.thenYield().getOperand(0), head, projected,
                        alignedBatch) &&
           sameInterval(branch.elseYield().getOperand(0), head, projected,
                        alignedBatch);
  return (isa<memref::LoadOp, memref::DimOp>(p) ||
          (isa<IndexType>(v.getType()) && !p->getNumRegions() &&
           isMemoryEffectFree(p)) ||
          p->getName().stripDialect() == "slice_read" ||
          p->getName().stripDialect() == "lane_splat" ||
          p->getName().getDialectNamespace() == "arith" ||
          p->getName().getDialectNamespace() == "math") &&
         llvm::all_of(p->getOperands(), [&](Value x) {
           return sameInterval(x, head, projected, alignedBatch);
         });
}
bool invariantOwnerValue(Value v, Operation &space, const OwnerReuse &r) {
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  int64_t alignedBatch =
      batch && batch.getInt() > 1 && r.extent % batch.getInt() == 0
          ? batch.getInt()
          : 0;
  return sameInterval(v, space.getRegion(0).front().getArgument(r.axis),
                      r.quotient, alignedBatch);
}

FailureOr<llvm::DenseSet<Operation *>>
commonOwnerOperations(Operation &space, const OwnerReuse &reuse) {
  Value owner = space.getRegion(0).front().getArgument(reuse.axis);
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  int64_t lanes = batch ? batch.getInt() : 1;
  using Variation = shared::OwnerUniformity::ResultVariation;
  auto classify = [&](Operation *op) {
    if ((reuse.quotient && op == reuse.quotient.getDefiningOp()))
      return Variation::Uniform;
    if (auto div = dyn_cast<arith::FloorDivSIOp>(op);
        div && div.getLhs() == owner && lanes > 1 && reuse.extent % lanes == 0 &&
        getConstantIntValue(div.getRhs()) == lanes)
      return Variation::Uniform;
    if (auto read = dyn_cast<memref::LoadOp>(op))
      return hasOwnerWrite(read.getMemref()) ? Variation::Varying : Variation::Infer;
    if (auto read = dyn_cast<OrderedSliceRead>(op))
      return hasOwnerWrite(read.getView()) ? Variation::Varying : Variation::Infer;
    if (isa<memref::DimOp, scf::IfOp>(op) || isMemoryEffectFree(op))
      return Variation::Infer;
    return Variation::Varying;
  };
  shared::OwnerUniformity uniformity(space, ValueRange{owner}, classify);
  if (failed(uniformity.run()))
    return failure();
  llvm::DenseSet<Operation *> common;
  space.walk([&](Operation *op) {
    if (op->getNumResults() == 1 && !uniformity.varies(op->getResult(0)) &&
        classify(op) != Variation::Varying)
      common.insert(op);
  });
  return common;
}

LogicalResult markCommonOwnerOperations(Operation &space, const OwnerReuse *reuse) {
  auto common = reuse ? commonOwnerOperations(space, *reuse)
                      : FailureOr<llvm::DenseSet<Operation *>>{llvm::DenseSet<Operation *>{}};
  if (failed(common))
    return failure();
  auto mark = UnitAttr::get(space.getContext());
  space.walk([&](Operation *op) {
    if (common->contains(op))
      op->setAttr("cpu.owner_common", mark);
    else
      op->removeAttr("cpu.owner_common");
  });
  return success();
}
std::optional<OwnerReuse> sharedInterval(Operation *space,
                                         const CallFacts &facts,
                                         const RowMachine &machine,
                                         std::optional<unsigned> axis) {
  // A resident matrix owner already spans multiple columns. Interleaving
  // more owners duplicates its private panels beyond the per-worker budget.
  if (space->hasAttr("cpu.resident_columns"))
    return std::nullopt;
  if (!axis)
    if (auto inner = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner"))
      axis = inner.getInt();
  auto &body = space->getRegion(0).front();
  // Interleaving independent records would turn three coupled state
  // fields into a flat tuple before member SIMD can project them.
  if (llvm::any_of(body.getOps<scf::ForOp>(),
                   [](scf::ForOp loop) { return loop->hasAttr("cpu.moments"); }))
    return std::nullopt;
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  // Interleaving is legal for read-only folds followed by publications, and
  // for folds whose only in-loop write is a single disjoint per-(owner, step)
  // scalar publication to a write-only output view.
  auto isPrivateAlloca = [&](Value view) {
    auto alloc = view.getDefiningOp<memref::AllocaOp>();
    return alloc && space->isProperAncestor(alloc);
  };
  llvm::SmallDenseSet<Value, 8> readViews;
  llvm::DenseMap<Value, unsigned> writeSites;
  body.walk([&](Operation *op) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      if (!isPrivateAlloca(ld.getMemref()))
        readViews.insert(ld.getMemref());
    } else if (op->getName().stripDialect() == "slice_read" ||
               op->getName().stripDialect() == "all_finite")
      readViews.insert(op->getOperand(0));
    else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (!isPrivateAlloca(st.getMemref()))
        ++writeSites[st.getMemref()];
    } else if (op->getName().stripDialect() == "slice_write")
      ++writeSites[op->getOperand(1)];
  });
  auto unitTrailingStride = [&](Value view) {
    auto ba = dyn_cast<BlockArgument>(view);
    if (!ba || ba.getArgNumber() >= facts.arguments.size())
      return false;
    auto *obj = facts.arguments[ba.getArgNumber()].getAsObject();
    auto *st = obj ? obj->getArray("strides") : nullptr;
    return st && !st->empty() && (*st)[st->size() - 1].getAsInteger() == 1;
  };
  // Replaying an edge is legal for independently published pure values.
  // Private accumulation is reset for every owner. No published storage
  // may be observed as an input, including through a different argument.
  auto group = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg ||
        arg.getOwner() != &space->getParentOfType<func::FuncOp>().front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto rec = facts.arguments[arg.getArgNumber()].getAsObject();
    return rec ? rec->getInteger("alias_group") : std::nullopt;
  };
  // A displaced packet may repeat part of a read-only calculation, but
  // no earlier publication may affect it or alias another output.
  bool disjointPublications =
      !writeSites.empty() &&
      !body.walk([&](Operation *op) {
             auto n = op->getName().stripDialect();
             if (n == "buffer_load" || n == "buffer_store") {
               auto *buffer =
                   op->getOperand(n == "buffer_store").getDefiningOp();
               return buffer &&
                              buffer->getName().stripDialect() ==
                                  "local_buffer" &&
                              space->isProperAncestor(buffer)
                          ? WalkResult::advance()
                          : WalkResult::interrupt();
             }
             return isa<memref::LoadOp, memref::StoreOp, memref::AllocaOp,
                        scf::ForOp, scf::IfOp>(op) ||
                            n == "slice_read" || n == "slice_write" ||
                            n == "local_buffer" || n == "all_finite" ||
                            op->hasTrait<OpTrait::IsTerminator>() ||
                            (!op->getNumRegions() && isMemoryEffectFree(op))
                        ? WalkResult::advance()
                        : WalkResult::interrupt();
           })
           .wasInterrupted();
  for (auto [view, sites] : writeSites) {
    auto write = group(view);
    disjointPublications &= write && *write >= 0 && sites == 1 &&
                  llvm::all_of(readViews, [&](Value read) {
                    auto g = group(read);
                    return g && *g >= 0 && g != write;
                  });
    for (auto [other, count] : writeSites)
      if (view != other && group(other) == write)
        disjointPublications = false;
    if (!disjointPublications)
      break;
    // Every store projects every owner coordinate directly. Together with
    // the stride proof this makes each owner's publication disjoint.
    if (body.walk([&](Operation *op) {
              OperandRange coords = op->getOperands();
              if (auto st = dyn_cast<memref::StoreOp>(op);
                  st && st.getMemref() == view)
                coords = st.getIndices();
              else if (op->getName().stripDialect() == "slice_write" &&
                       op->getOperand(1) == view)
                coords = coords.drop_front(2);
              else
                return WalkResult::advance();
              return llvm::all_of(
                         body.getArguments(),
                         [&](Value v) { return llvm::count(coords, v) == 1; })
                         ? WalkResult::advance()
                         : WalkResult::interrupt();
            })
            .wasInterrupted()) {
      disjointPublications = false;
      break;
    }
    // Distinct projected coordinates must denote distinct physical cells.
    auto *shape = facts.shapeOf(view);
    auto *record =
        facts.arguments[cast<BlockArgument>(view).getArgNumber()].getAsObject();
    auto *strides = record->getArray("strides");
    if (!shape || !strides || shape->size() != strides->size()) {
      disjointPublications = false;
      break;
    }
    SmallVector<std::pair<int64_t, int64_t>> layout;
    for (auto [s, d] : llvm::zip(*strides, *shape))
      if (auto extent = d.getAsInteger().value_or(0); extent > 1)
        layout.emplace_back(s.getAsInteger().value_or(0), extent);
    llvm::sort(layout);
    int64_t span = 1, distance;
    for (auto [stride, extent] : layout)
      if (stride < span || llvm::MulOverflow(stride, extent - 1, distance) ||
          llvm::AddOverflow(span, distance, span)) {
        disjointPublications = false;
        break;
      }
  }
  bool repeatable = disjointPublications && machine.handlesPanelTails &&
                    repeatedScore(*space);
  auto isDisjointStepStore = [&](memref::StoreOp st) {
    auto parentFor = dyn_cast<scf::ForOp>(st->getParentOp());
    if (!parentFor || parentFor->getBlock() != &body ||
        st->getBlock() != parentFor.getBody())
      return false;
    Value dst = st.getMemref();
    if (!isa<BlockArgument>(dst) || readViews.contains(dst) ||
        writeSites.lookup(dst) != 1)
      return false;
    auto idxs = st.getIndices();
    if (!llvm::is_contained(idxs, parentFor.getInductionVar()))
      return false;
    return llvm::all_of(body.getArguments(), [&](BlockArgument ob) {
      return llvm::is_contained(idxs, Value(ob));
    });
  };
  bool simpleWrites = !body.walk([&](Operation *op) {
                             if (op->getName().stripDialect() == "slice_write")
                               return op->getBlock() == &body
                                          ? WalkResult::advance()
                                          : WalkResult::interrupt();
                             if (auto st = dyn_cast<memref::StoreOp>(op))
                               return (isPrivateAlloca(st.getMemref()) ||
                                       op->getBlock() == &body ||
                                       isDisjointStepStore(st))
                                          ? WalkResult::advance()
                                          : WalkResult::interrupt();
                             if (isa<scf::ForOp>(op) && op->getBlock() != &body)
                               return WalkResult::interrupt();
                             return WalkResult::advance();
                           })
                           .wasInterrupted();

  auto evaluateCandidate =
      [&](BlockArgument h, int64_t groupVal,
          Value quotient) -> std::optional<std::pair<OwnerReuse, double>> {
    if (groupVal < 2)
      return {};
    auto axis = h.getArgNumber();
    auto *shape = facts.shapeOf(space->getOperand(axis));
    if (!shape)
      return {};
    auto extent = (*shape)[axes[axis]].getAsInteger();
    if (!extent || *extent < 2)
      return {};
    auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
    int64_t alignedBatch =
        batch && batch.getInt() > 1 && *extent % batch.getInt() == 0
            ? batch.getInt()
            : 0;
    auto sameBound = [&](Value v) {
      return sameInterval(v, h, Value{}, alignedBatch);
    };
    if (!simpleWrites) {
      bool badBounds =
          body.walk([&](scf::ForOp loop) {
                return (sameBound(loop.getLowerBound()) &&
                        sameBound(loop.getUpperBound()) &&
                        sameBound(loop.getStep()))
                           ? WalkResult::advance()
                           : WalkResult::interrupt();
              })
              .wasInterrupted();
      if (badBounds)
        return {};
      llvm::DenseMap<Value, unsigned> ownerAxisOf;
      bool badAccess =
          body.walk([&](Operation *op) {
                Value view;
                SmallVector<Value, 4> coords;
                if (auto ld = dyn_cast<memref::LoadOp>(op)) {
                  view = ld.getMemref();
                  coords.assign(ld.getIndices().begin(), ld.getIndices().end());
                } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
                  view = st.getMemref();
                  coords.assign(st.getIndices().begin(), st.getIndices().end());
                } else if (op->getName().stripDialect() == "slice_read" ||
                           op->getName().stripDialect() == "slice_write") {
                  bool wr = op->getName().stripDialect() == "slice_write";
                  view = op->getOperand(wr ? 1 : 0);
                  auto rest = op->getOperands().drop_front(wr ? 2 : 1);
                  coords.assign(rest.begin(), rest.end());
                  int64_t ax = op->getAttrOfType<IntegerAttr>("axis").getInt();
                  coords.insert(coords.begin() + ax, Value{});
                } else {
                  return WalkResult::advance();
                }
                if (!writeSites.contains(view))
                  return WalkResult::advance();
                if (llvm::count(coords, Value(h)) != 1)
                  return WalkResult::interrupt();
                unsigned pos = llvm::find(coords, Value(h)) - coords.begin();
                auto [it, inserted] = ownerAxisOf.try_emplace(view, pos);
                return (inserted || it->second == pos)
                           ? WalkResult::advance()
                           : WalkResult::interrupt();
              })
              .wasInterrupted();
      if (badAccess)
        return {};
    }
    double bytes = 0;
    double stridedBytes = 0.;
    for (auto loop : body.getOps<scf::ForOp>()) {
      if (!sameInterval(loop.getLowerBound(), h, quotient, alignedBatch) ||
          !sameInterval(loop.getUpperBound(), h, quotient, alignedBatch) ||
          !sameInterval(loop.getStep(), h, quotient, alignedBatch)) {
        bytes = 0;
        break;
      }
      auto sharedBytes = [&](Value value) -> double {
        auto read = value.getDefiningOp<OrderedSliceRead>();
        if (!read)
          return 0.;
        auto cs = read.getIndices();
        if (quotient && !llvm::is_contained(cs, quotient))
          return 0.;
        if (!llvm::all_of(
                cs, [&](Value v) {
                  return sameInterval(v, h, quotient, alignedBatch);
                }))
          return 0.;
        auto *s = facts.shapeOf(read.getView());
        if (!s)
          return 0.;
        return (*s)[read.getAxis()].getAsInteger().value_or(0) *
               cast<ShapedType>(value.getType()).getElementTypeBitWidth() / 8.;
      };
      for (auto &op : loop.getBody()->without_terminator()) {
        if (auto read = dyn_cast<OrderedSliceRead>(op))
          bytes += sharedBytes(read.getResult());
        // A guarded tile has a full transfer on its live arm. Charge
        // the larger arm once, only for a common predicate and addresses.
        if (auto guard = dyn_cast<scf::IfOp>(op);
            guard && guard.getNumResults() == 1 &&
            sameInterval(guard.getResult(0), h, quotient, alignedBatch)) {
          auto local = [&](scf::YieldOp yield) {
            Value v = yield.getOperand(0);
            return v.getParentBlock() == yield->getBlock() ? sharedBytes(v) : 0.;
          };
          bytes += std::max(local(guard.thenYield()), local(guard.elseYield()));
        }
      }
    }
    if (bytes <= 0 && !body.getOps<scf::ForOp>().empty()) {
      bool hasDivergentMemIf = false;
      double contiguousWindowBytes = 0.;
      auto unitStep = [&](auto &self, Value index) -> bool {
        if (index == h)
          return true;
        if (auto add = index.getDefiningOp<arith::AddIOp>())
          return (self(self, add.getLhs()) &&
                  sameInterval(add.getRhs(), h, {})) ||
                 (sameInterval(add.getLhs(), h, {}) &&
                  self(self, add.getRhs()));
        if (auto sub = index.getDefiningOp<arith::SubIOp>())
          return self(self, sub.getLhs()) && sameInterval(sub.getRhs(), h, {});
        return false;
      };
      auto evalBound = [&](Value v) -> std::optional<int64_t> {
        if (auto cOp = v.getDefiningOp<arith::ConstantIndexOp>())
          return cOp.value();
        if (auto cOp = v.getDefiningOp<arith::ConstantOp>())
          if (auto ia = dyn_cast<IntegerAttr>(cOp.getValue()))
            return ia.getInt();
        if (auto dOp = v.getDefiningOp<memref::DimOp>())
          if (auto ax = dOp.getConstantIndex())
            if (auto *sh = facts.shapeOf(dOp.getSource());
                sh && *ax < sh->size())
              return (*sh)[*ax].getAsInteger();
        return std::nullopt;
      };
      auto tripOf = [&](scf::ForOp f) -> std::optional<double> {
        auto lb = evalBound(f.getLowerBound());
        auto ub = evalBound(f.getUpperBound());
        auto st = evalBound(f.getStep());
        if (lb && ub && st && *st > 0 && *ub > *lb)
          return double((*ub - *lb + *st - 1) / *st);
        return std::nullopt;
      };
      double topTrip = 1.0;
      bool badTopBounds = false;
      bool vectorPublication = false;
      for (auto loop : body.getOps<scf::ForOp>()) {
        if (!sameBound(loop.getLowerBound()) ||
            !sameBound(loop.getUpperBound()) ||
            !sameBound(loop.getStep())) {
          badTopBounds = true;
          break;
        }
        if (auto tr = tripOf(loop)) {
          topTrip = std::max(topTrip, *tr);
          if (machine.vectorBits && evalBound(loop.getStep()) == 1)
            for (auto store : loop.getBody()->getOps<memref::StoreOp>()) {
              auto indices = store.getIndices();
              if (!indices.empty() && indices.back() == loop.getInductionVar() &&
                  !isPrivateAlloca(store.getMemref()) && unitTrailingStride(store.getMemref()) &&
                  *tr * store.getValue().getType().getIntOrFloatBitWidth() >= machine.vectorBits)
                vectorPublication = true;
            }
        }
      }
      if (badTopBounds)
        return {};
      auto fn = space->getParentOfType<func::FuncOp>();
      auto stridedFraction = [&](Value view, ValueRange indices,
                                 double elemB) -> double {
        auto ba = dyn_cast<BlockArgument>(view);
        if (!ba || !fn || ba.getOwner() != &fn.front() ||
            ba.getArgNumber() >= facts.arguments.size())
          return 0.;
        auto *obj = facts.arguments[ba.getArgNumber()].getAsObject();
        auto *st = obj ? obj->getArray("strides") : nullptr;
        if (!st || st->size() != indices.size())
          return 0.;
        double maxStride = 1.;
        for (auto [ax, idx] : llvm::enumerate(indices))
          if (!sameInterval(idx, h, Value{}))
            maxStride = std::max(
                maxStride,
                std::abs(double((*st)[ax].getAsInteger().value_or(0))));
        return std::clamp((maxStride - 1.) * elemB / (15. * sizeof(float)), 0.,
                          1.);
      };
      auto innerWeight = [&](Operation *op) -> double {
        double w = 1.0;
        bool inTopLoop = false;
        for (Operation *p = op->getParentOp(); p && p != space;
             p = p->getParentOp()) {
          if (auto f = dyn_cast<scf::ForOp>(p)) {
            if (f->getBlock() == &body) {
              inTopLoop = true;
            } else {
              w *= tripOf(f).value_or(8.0);
            }
          }
        }
        return inTopLoop ? w : (w / topTrip);
      };
      body.walk([&](Operation *op) {
        if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
          if (!sameInterval(ifOp.getCondition(), h, Value{})) {
            ifOp.walk([&](Operation *inner) {
              if (isa<memref::LoadOp, memref::StoreOp>(inner))
                hasDivergentMemIf = true;
            });
          }
          return;
        }
        if (!isa<memref::LoadOp, memref::StoreOp>(op))
          return;
        double weight = innerWeight(op);
        if (auto ld = dyn_cast<memref::LoadOp>(op)) {
          if (isPrivateAlloca(ld.getMemref()))
            return;
          double elemB = ld.getType().getIntOrFloatBitWidth() / 8.0;
          auto guard = dyn_cast<scf::IfOp>(ld->getParentOp());
          bool unitContig = !ld.getIndices().empty() &&
                            unitTrailingStride(ld.getMemref()) &&
                            unitStep(unitStep, ld.getIndices().back()) &&
                            llvm::all_of(ld.getIndices().drop_back(),
                                         [&](Value i) {
                                           return sameInterval(i, h, {});
                                         });
          if (guard && !sameInterval(guard.getCondition(), h, {}) &&
              unitContig) {
            contiguousWindowBytes +=
                elemB * weight * (machine.maskedContiguousLoads ? 1.0 : 0.5);
          } else if (!writeSites.contains(ld.getMemref()) &&
                     llvm::all_of(ld.getIndices(), [&](Value v) {
                       return sameInterval(v, h, quotient);
                     })) {
            bytes += elemB * weight;
          } else if (!guard && unitContig && !(vectorPublication && ld->getBlock() == &body)) {
            // A contiguous scalar per owner (for example a row index)
            // does not make the rows it selects shared. When the inner
            // publication already fills a vector, interleaving independent
            // streams loses locality. Actual common reads still count above.
            bytes += elemB * weight;
          }
          if (double frac =
                  stridedFraction(ld.getMemref(), ld.getIndices(), elemB);
              frac > 0.)
            stridedBytes += elemB * weight * frac;
        } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
          if (isPrivateAlloca(st.getMemref()))
            return;
          double elemB = st.getValue().getType().getIntOrFloatBitWidth() / 8.0;
          if (!st.getIndices().empty() && unitTrailingStride(st.getMemref()) &&
              unitStep(unitStep, st.getIndices().back()) &&
              llvm::all_of(st.getIndices().drop_back(), [&](Value v) {
                return sameInterval(v, h, Value{});
              })) {
            bytes += elemB * weight;
          }
          if (double frac =
                  stridedFraction(st.getMemref(), st.getIndices(), elemB);
              frac > 0.)
            stridedBytes += elemB * weight * frac;
        }
      });
      if (hasDivergentMemIf)
        bytes *= 0.25;
      bytes += contiguousWindowBytes;
    }
    if (bytes <= 0)
      return {};
    // An ordered stream can use the same shifted tail as a score replay.
    // Only direct, private feature columns may be evaluated twice. The
    // overlap is confined to one task by OwnerReuse::supports.
    bool stepStream = false;
    if (simpleWrites && disjointPublications && !quotient &&
        machine.handlesPanelTails && machine.maskedContiguousLoads) {
      auto loops = body.getOps<scf::ForOp>();
      if (llvm::hasSingleElement(loops)) {
        auto loop = *loops.begin();
        auto writes = loop.getBody()->getOps<memref::StoreOp>();
        stepStream = loop->hasAttr("kir.sequential_state") && !writes.empty() &&
            llvm::all_of(writes, [&](memref::StoreOp store) {
              return isDisjointStepStore(store) && store.getIndices().back() == h &&
                     unitTrailingStride(store.getMemref());
            });
      }
    }
    return std::make_pair(
        OwnerReuse{axis, groupVal, *extent, bytes, quotient, repeatable || stepStream,
                   disjointPublications, stepStream ? int64_t(machine.ownerVectorLanes) : 0},
        stridedBytes);
  };

  auto scoreOf = [](const OwnerReuse &r, double stridedBytes) -> double {
    int64_t bestBatch = 1;
    for (int64_t w : {2, 4, 8, 16})
      if (r.supports(w, w) || r.supports(w, 2 * w))
        bestBatch = w;
    if (bestBatch <= 1)
      return 0.0;
    return double(bestBatch) * std::max(1e-6, r.readBytes - 0.5 * stridedBytes);
  };

  std::optional<OwnerReuse> best;
  double bestScore = 0.0;
  for (Operation &d : body) {
    if (!isa<arith::FloorDivSIOp, arith::DivUIOp>(d))
      continue;
    auto h = dyn_cast<BlockArgument>(d.getOperand(0));
    auto group = d.getOperand(1).getDefiningOp<arith::ConstantIndexOp>();
    if (!h || h.getOwner() != &body || (axis && h.getArgNumber() != *axis) ||
        !group || group.value() < 2 ||
        d.hasAttr("cpu.owner_group_quotient"))
      continue;
    if (auto cand = evaluateCandidate(h, group.value(), d.getResult(0))) {
      double sc = scoreOf(cand->first, cand->second);
      if (sc > bestScore) {
        bestScore = sc;
        best = cand->first;
      }
    }
  }
  for (BlockArgument h : body.getArguments()) {
    if (axis && h.getArgNumber() != *axis)
      continue;
    auto *shape = facts.shapeOf(space->getOperand(h.getArgNumber()));
    if (!shape)
      continue;
    auto ext = (*shape)[axes[h.getArgNumber()]].getAsInteger();
    if (!ext || *ext < 2)
      continue;
    if (auto cand = evaluateCandidate(h, *ext, Value{})) {
      double sc = scoreOf(cand->first, cand->second);
      if (sc > bestScore) {
        bestScore = sc;
        best = cand->first;
      }
    }
  }
  return best;
}
llvm::SmallVector<unsigned> ownerRadices(Operation &space) {
  auto group = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  llvm::SmallVector<unsigned> result;
  if (group)
    result.push_back(group.getInt());
  for (unsigned i = space.getNumOperands(); i-- > 0;)
    if (!group || group.getInt() != i)
      result.push_back(i);
  return result;
}
// The final verifier asks for the entire tiled access, including coordinates
// not interleaved by this strategy. Probe the same rule on a detached copy
// with the candidate owner geometry. A legal scalar iteration need not have
// a provable rectangular bound (e.g. offsets read from an input table).
static bool provePackedSlices(Operation *op, const CallFacts &facts,
                              const OwnerReuse &reuse, int64_t batch) {
  Value arg = op->getRegion(0).front().getArgument(reuse.axis);
  if (llvm::none_of(arg.getUsers(), [](Operation *use) {
        return isa<compiler::TiledAccessOpInterface>(use);
      }))
    return true;
  auto fn = op->getParentOfType<func::FuncOp>();
  IRMapping remap;
  OwningOpRef<func::FuncOp> scratch(fn.clone(remap));
  Operation *candidate = remap.lookup(op);
  Builder builder(op->getContext());
  for (auto input : fn.getArguments()) {
    if (!isa<MemRefType>(input.getType()))
      continue;
    auto *dims = facts.shapeOf(input);
    if (!dims)
      return false;
    SmallVector<int64_t> sizes;
    for (auto &n : *dims) {
      auto size = n.getAsInteger();
      if (!size || *size < 0)
        return false;
      sizes.push_back(*size);
    }
    scratch->setArgAttr(input.getArgNumber(), "cpu.shape",
                        builder.getDenseI64ArrayAttr(sizes));
  }
  candidate->setAttr("cpu.innermost_owner", builder.getI64IntegerAttr(reuse.axis));
  candidate->setAttr("cpu.owner_batch", builder.getI64IntegerAttr(batch));
  if (reuse.extent % batch)
    candidate->setAttr("cpu.owner_pitch", builder.getI64IntegerAttr(
        llvm::divideCeil(reuse.extent, batch) * batch));
  compiler::IntegerRangeContext ranges(scratch->getOperation());
  for (auto *user : remap.lookup(arg).getUsers()) {
    if (!isa<compiler::TiledAccessOpInterface>(user))
      continue;
    auto proof = compiler::proveTailAccess(user, &ranges);
    if (!proof.proven || proof.kind != compiler::TailKind::ExactInBounds)
      return false;
  }
  return true;
}
} // namespace intentdsl::cpu
namespace intentdsl::cpu_pipeline {
void sharedOwnerTraversal(intentdsl::compiler::Pipeline &u) {
  using namespace intentdsl::compiler;
  Strategy s;
  s.name = "shared-intervals";
  s.family = u.qualify("ordered-owners");
  s.enumerate = [](Operation *op, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    std::vector<StructuralCandidate> cs;
    const auto &facts = *p.services.get<intentdsl::CallFacts>();
    auto reuse = intentdsl::cpu::sharedInterval(
        op, facts, *p.services.get<intentdsl::cpu::RowMachine>());
    auto &machine = *p.services.get<intentdsl::cpu::RowMachine>();
    if (!reuse || (!machine.packedOwners && !machine.repeatedScoreOwners))
      return cs;
    Builder b(op->getContext());
    DenseMap<std::pair<unsigned, unsigned>, bool> safety;
    auto safe = [&](const intentdsl::cpu::OwnerReuse &plan, unsigned batch) {
      auto [entry, inserted] = safety.try_emplace({plan.axis, batch}, false);
      if (inserted)
        entry->second = intentdsl::cpu::provePackedSlices(op, facts, plan, batch);
      return entry->second;
    };
    bool repeat = bool(intentdsl::cpu::repeatedScore(*op));
    auto maximum = repeat ? std::max(machine.packedOwners, machine.repeatedScoreOwners)
                          : machine.packedOwners;
    if (machine.packedRecordColumns &&
        op->walk([](intentdsl::cpu::RecordProduct) { return WalkResult::interrupt(); }).wasInterrupted())
      maximum = std::min(maximum, machine.packedRecordColumns);
    if (!maximum)
      return cs;
    for (auto alloc : op->getRegion(0).front().getOps<memref::AllocaOp>())
      if (alloc->hasAttr("cpu.packed_column")) {
        auto type = alloc.getType();
        auto bytes = type.getNumElements() * (type.getElementTypeBitWidth() / 8);
        int64_t budget = machine.l1CacheBytes
                             ? (machine.l1CacheBytes * 3) / 4
                             : (machine.ownerStackBytes ? machine.ownerStackBytes
                                                        : machine.l2CacheBytes);
        if (machine.ownerStackBytes)
          budget = std::min(budget, machine.ownerStackBytes);
        maximum = std::min<int64_t>(maximum, std::max<int64_t>(1, budget / bytes));
      }
    // A full invariant axis and a quotient axis can coexist. Expose the
    // latter as an independent traversal, without changing the panel
    // implementation, register budget or score of the former.
    for (unsigned axis = 0; axis < op->getNumOperands(); ++axis) {
      if (axis == reuse->axis)
        continue;
      auto &body = op->getRegion(0).front();
      if (llvm::none_of(body.getArgument(axis).getUsers(), [](Operation *user) {
            return isa<arith::FloorDivSIOp, arith::DivUIOp>(user);
          }))
        continue;
      auto projected = intentdsl::cpu::sharedInterval(op, facts, machine, axis);
      if (!projected || !projected->quotient)
        continue;
      for (int grain : {2, 4, 8, 16, 32, 128, 256})
        for (unsigned batch = 2; batch <= std::min(maximum, machine.packedOwners) &&
                                 batch <= unsigned(grain); batch *= 2) {
          if (!projected->supports(batch, grain) || !safe(*projected, batch))
            continue;
          auto choice = intentdsl::cpu::OwnerChoiceAttr::get(
              b.getContext(), intentdsl::cpu::OwnerMode::Shared,
              b.getI64IntegerAttr(grain), {}, {}, {}, b.getI64IntegerAttr(axis),
              b.getI64IntegerAttr(batch), {}, {}, {}, {});
          auto id = "shared-" + std::to_string(grain) + "x" +
                    std::to_string(batch) + "-axis" + std::to_string(axis);
          cs.push_back({id, "shared-interval-owners", choice, {"exclusive-output"}});
        }
    }
    auto score = repeat ? intentdsl::cpu::reusableScores(
                              op, p, intentdsl::cpu::scoreSlotLimit(machine))
                        : std::nullopt;
    auto panel =
        repeat ? intentdsl::cpu::selectOrderedDot(*op, p, reuse->axis, maximum)
               : std::nullopt;
    auto vectorDot = score && machine.ownerRegisters
                         ? intentdsl::cpu::orderedDotPanel(*op, facts, reuse->axis, maximum, false)
                         : std::nullopt;
    auto vectorValue = vectorDot ? intentdsl::cpu::orderedValuePanel(*op, facts, *vectorDot, false)
                                 : std::nullopt;
    auto peak = vectorDot ? vectorDot->dot->getParentOfType<scf::ForOp>()
                          : scf::ForOp{};
    auto range = peak ? intentdsl::shared::guardedOwnerRange(peak)
                      : intentdsl::shared::OwnerGuardRange{};
    bool ownerPrefix = range.upper.value ==
                           op->getRegion(0).front().getArgument(reuse->axis) &&
                       range.upper.inclusive && !range.lower.value;
    SmallVector<int64_t> grains{2, 4, 8, 16, 32, 128, 256};
    // A single complete transposed group may fill the team where two
    // groups per task would leave workers idle.
    int64_t packet = cpu::minimumStationaryPackets * (machine.vectorBits / 32);
    if (!repeat && reuse->axis == 0 && p.features.count("block_packed_columns") &&
        packet > 0 && !llvm::is_contained(grains, packet) && reuse->extent % packet == 0 &&
        op->walk([](scf::ForOp loop) {
          return loop->hasAttr("kir.permutable_reduction") &&
                         loop->hasAttr("kir.reassociate") && loop->getParentOfType<scf::ForOp>()
                     ? WalkResult::interrupt() : WalkResult::advance();
        }).wasInterrupted())
      grains.push_back(packet);
    if (!repeat && reuse->axis == 1)
      if (auto row = intentdsl::cpu::intervalRowGrain(
              *op, machine, intentdsl::shared::activeOwnerCount(op, facts), &facts))
        grains.push_back(row);
    for (int64_t grain : grains) {
      unsigned limit =
          panel ? std::max(maximum, machine.orderedMatrixOwners) : maximum;
      for (unsigned batch = 2; batch <= limit && batch <= grain;
           batch *= 2) {
        if (!reuse->supports(batch, grain) || !safe(*reuse, batch))
          continue;
        bool matrixOnly = batch > maximum;
        auto selectedPanel =
            matrixOnly
                ? intentdsl::cpu::selectOrderedDot(*op, p, reuse->axis, batch)
                : panel;
        if (matrixOnly && !selectedPanel)
          continue;
        std::string id =
            "shared-" + std::to_string(grain) + "x" + std::to_string(batch);
        auto makeChoice = [&](IntegerAttr window = {}, StringAttr engine = {},
                              IntegerAttr scoreTile = {}, IntegerAttr valueWidth = {}) {
          return intentdsl::cpu::OwnerChoiceAttr::get(
              b.getContext(), intentdsl::cpu::OwnerMode::Shared,
              b.getI64IntegerAttr(grain), {}, {}, {}, b.getI64IntegerAttr(reuse->axis),
              b.getI64IntegerAttr(batch), window, engine, scoreTile, valueWidth);
        };
        bool softwareFits = true;
        int64_t valueWidth = 0;
        if (vectorValue && !vectorValue->separate && machine.orderedDotTokens) {
          auto scores = machine.orderedDotTokens;
          auto widen = !vectorDot->element.isF32();
          valueWidth = intentdsl::cpu::orderedRegisterValueWidth(
              machine, batch, scores, vectorValue->columns, widen);
          softwareFits = intentdsl::cpu::orderedRegisterUse(
                             machine, batch, scores, valueWidth, widen) <=
                         machine.ownerRegisters;
        }
        if (batch <= machine.packedOwners && softwareFits)
          cs.push_back({id, "shared-interval-owners", makeChoice(), {"exclusive-output"}});
        if (repeat) {
          int64_t slots = intentdsl::cpu::batchScoreSlots / batch;
          // Keep only the proven key extent when the complete replay fits.
          // Otherwise retain a strip and leave the existing remainder path.
          if (score && score->keys <= intentdsl::cpu::scoreSlotLimit(machine) / batch)
            slots = score->keys;
          if (batch > machine.packedOwners && !matrixOnly) {
            if (!vectorValue)
              continue;
            if (intentdsl::cpu::vectorScoreBytes(
                    batch, machine.orderedDotTokens, vectorDot->depth,
                    std::min(slots, vectorDot->tokens), vectorValue->columns) >
                machine.ownerStackBytes)
              continue;
          }
          auto window = b.getI64IntegerAttr(slots);
          // With private output storage, neither phase needs to carry the
          // other phase's accumulator. Budget the score and value tiles
          // independently when a reusable prefix can amortize the storage.
          bool phasedFits = ownerPrefix && vectorValue && !vectorValue->separate &&
              valueWidth > 0 && valueWidth < vectorValue->columns &&
              vectorDot->element.isBF16() && reuse->extent == vectorDot->tokens &&
              slots >= vectorDot->tokens && batch <= machine.packedOwners &&
              intentdsl::cpu::preferFiniteValuePrefix(
                  machine, intentdsl::shared::activeOwnerCount(op, facts), batch,
                  vectorDot->tokens, vectorValue->columns, vectorValue->elements) &&
              std::max(intentdsl::cpu::orderedRegisterUse(
                           machine, batch, machine.orderedDotTokens, 0, /*widen=*/true),
                       intentdsl::cpu::orderedRegisterUse(
                           machine, batch, 0, valueWidth, /*widen=*/true)) <=
                  machine.ownerRegisters &&
              batch * vectorValue->columns * int64_t(sizeof(float)) <=
                  std::min(machine.ownerStackBytes, machine.l1CacheBytes);
          if (!matrixOnly && (softwareFits || phasedFits))
            cs.push_back({id + "-scores",
                          "shared-interval-owners",
                          makeChoice(window),
                          {"exclusive-output"}});
          if (selectedPanel && batch >= maximum) {
            auto engine = b.getStringAttr(selectedPanel->engine(p));
            auto implementation = selectedPanel->implementation(p);
            auto base = id + "-scores-brgemm";
            int64_t width =
                p.services.get<intentdsl::cpu::RowMachine>()->orderedDotTokens;
            auto value = orderedValuePanel(*op, facts, *selectedPanel);
            int64_t limit = width ? 4 : 1;
            for (int64_t mult = 1; mult <= limit; mult *= 2) {
              int64_t tile = width * mult;
              if (tile > selectedPanel->tokens)
                break;
              auto scoreTile = b.getI64IntegerAttr(tile ? tile : selectedPanel->tokens);
              auto candidate =
                  base + (mult == 1 ? "" : "-" + std::to_string(tile));
              if (!matrixOnly && mult <= 4)
                cs.push_back({candidate,
                              "shared-interval-owners",
                              makeChoice(window, engine, scoreTile),
                              {"exclusive-output"},
                              {implementation}});
              // A guarded prefix ends at the owner-group boundary. The
              // native value projection accepts only complete key tiles.
              if (value &&
                  (!ownerPrefix || !tile || batch % tile == 0 ||
                   (tile % batch == 0 && selectedPanel->tokens % tile == 0 &&
                    selectedPanel->element.isBF16())) &&
                  value->supported(p) &&
                  slots >= selectedPanel->tokens) {
                if (mult <= 4 && slots >= selectedPanel->tokens)
                  cs.push_back({candidate + "-pv",
                                "shared-interval-owners",
                                makeChoice(window, engine, scoreTile,
                                           b.getI64IntegerAttr(value->columns)),
                                {"exclusive-output"},
                                {implementation}});
              }
            }
          }
        }
      }
    }
    return cs;
  };
  u.strategies.push_back(std::move(s));
}
} // namespace intentdsl::cpu_pipeline
