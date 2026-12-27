#include "OwnerDomains.h"
#include "intentdsl/levels/algorithm/kir/ir/ExclusiveView.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/JSON.h"
#include "llvm/ADT/SmallSet.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
// Two independent rectangular nests may share their inner range even when
// their outer extents differ. Interchange that range out of each nest before
// fusion. Only literal inner bounds can move across both outer inductions.
void fuseCommonInnerAxis(Operation *left, Operation *right) {
  auto child = [](Operation *loop) -> Operation * {
    Operation *nested = nullptr;
    for (auto &op : loop->getRegion(0).front().without_terminator()) {
      if (op.getName().getStringRef() == "kir.forall" && !nested)
        nested = &op;
      else if (!isMemoryEffectFree(&op))
        return nullptr;
    }
    return nested;
  };
  auto *a = child(left), *b = child(right);
  if (!a || !b || a->getNumOperands() != 1 || b->getNumOperands() != 1)
    return;
  for (auto [outer, inner] : {std::pair{left, a}, std::pair{right, b}}) {
    DenseSet<Value> loads, stores;
    Value i = outer->getRegion(0).front().getArgument(0);
    Value j = inner->getRegion(0).front().getArgument(0);
    auto projects = [](Value coordinate, Value iv) {
      if (coordinate == iv)
        return true;
      auto *s = coordinate.getDefiningOp();
      if (!s || s->getName().getStringRef() != "kir.map" ||
          s->getAttrOfType<StringAttr>("opcode") != "select" || s->getOperand(2) != iv)
        return false;
      auto *cmp = s->getOperand(0).getDefiningOp();
      if (!cmp || cmp->getName().getStringRef() != "kir.map" ||
          cmp->getAttrOfType<StringAttr>("opcode") != "lt" || cmp->getOperand(0) != iv)
        return false;
      auto *zero = cmp->getOperand(1).getDefiningOp();
      return zero && zero->getName().getStringRef() == "kir.constant" &&
             cast<IntegerAttr>(zero->getAttr("value")).getValue().isZero();
    };
    auto unitRange = [](Operation *loop) {
      auto *r = loop->getOperand(0).getDefiningOp();
      if (!r || r->getName().getStringRef() != "kir.domain")
        return false;
      auto val = [](Value v, int64_t n) {
        auto *c = v.getDefiningOp();
        return c && c->getName().getStringRef() == "kir.constant" &&
               cast<IntegerAttr>(c->getAttr("value")).getInt() == n;
      };
      return val(r->getOperand(0), 0) && val(r->getOperand(2), 1);
    };
    if (!unitRange(outer) || !unitRange(inner) || outer->walk([&](Operation *op) {
          auto n = op->getName().getStringRef();
          if (n == "kir.view_load" || n == "kir.gather")
            loads.insert(op->getOperand(0));
          else if (n == "kir.view_store") {
            stores.insert(op->getOperand(0));
            bool p = false, q = false;
            unsigned slot = 2;
            for (char axis : op->getAttrOfType<StringAttr>("layout").getValue()) {
              if (axis == 'i') {
                p |= projects(op->getOperand(slot), i);
                q |= projects(op->getOperand(slot), j);
              }
              slot += axis == 'i' || axis == 'd';
            }
            if (!p || !q) return WalkResult::interrupt();
          } else if (n != "kir.forall" && !isMemoryEffectFree(op))
            return WalkResult::interrupt();
          return WalkResult::advance();
        }).wasInterrupted() ||
        llvm::any_of(stores, [&](Value v) { return loads.contains(v); }))
      return;
  }
  auto *ar = a->getOperand(0).getDefiningOp(), *br = b->getOperand(0).getDefiningOp();
  if (!ar || !br || ar->getName().getStringRef() != "kir.domain" ||
      br->getName() != ar->getName())
    return;
  for (auto [u, v] : llvm::zip(ar->getOperands(), br->getOperands())) {
    auto *x = u.getDefiningOp(), *y = v.getDefiningOp();
    if (!x || !y || x->getName().getStringRef() != "kir.constant" ||
        x->getName() != y->getName() || x->getAttr("value") != y->getAttr("value"))
      return;
  }
  OpBuilder at(right);
  IRMapping map;
  for (Value operand : ar->getOperands())
    if (!map.contains(operand))
      at.clone(*operand.getDefiningOp(), map);
  Value domain = at.clone(*ar, map)->getResult(0);
  auto common = at.create<Forall>(a->getLoc(), domain);
  Block &shared = common.getBody().emplaceBlock();
  Value iv = shared.addArgument(at.getIndexType(), a->getLoc());
  at.setInsertionPointToEnd(&shared);
  auto *end = at.create<Yield>(a->getLoc(), ValueRange{}).getOperation();
  for (auto [head, member] : {std::pair{left, a}, std::pair{right, b}}) {
    Block &body = member->getRegion(0).front();
    body.getArgument(0).replaceAllUsesWith(iv);
    member->getBlock()->getOperations().splice(member->getIterator(), body.getOperations(),
                                                body.begin(), body.back().getIterator());
    member->erase();
    head->moveBefore(end);
  }
}

} // namespace

// Fuse adjacent independent domains with identical bounds. Shared read-only
// inputs are fine; forwarding a store across owners would require a barrier.
void fuseIndependentDomains(func::FuncOp fn) {
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return;
  }
  // Distinct Out views are disjoint by the binding ABI. InOut views may alias.
  if (llvm::any_of(*abi->getAsArray(), [](const llvm::json::Value &desc) {
        return desc.getAsObject()->getString("direction") == "InOut";
      }))
    return;
  Operation *previous = nullptr;
  for (auto &op : llvm::make_early_inc_range(fn.front().without_terminator())) {
    if (op.getName().getStringRef() != "kir.forall") {
      if (!isMemoryEffectFree(&op))
        previous = nullptr;
      continue;
    }
    Operation *prior = previous;
    previous = &op;
    if (!prior)
      continue;
    auto *a = prior->getOperand(0).getDefiningOp();
    auto *b = op.getOperand(0).getDefiningOp();
    auto equal = [](Value a, Value b) {
      if (a == b)
        return true;
      auto *x = a.getDefiningOp(), *y = b.getDefiningOp();
      return x && y && x->getName() == y->getName() &&
             (x->getName().getStringRef() == "kir.constant" ||
              x->getName().getStringRef() == "kir.dim") &&
             x->getAttrDictionary() == y->getAttrDictionary() &&
             x->getOperands() == y->getOperands();
    };
    if (!a || !b || a->getName().getStringRef() != "kir.domain" ||
        b->getName() != a->getName() ||
        !llvm::equal(a->getOperands(), b->getOperands(), equal))
      continue;
    DenseSet<Value> reads, writes;
    auto compatible = [&](Operation *root, bool first) {
      return !root->walk([&](Operation *inst) {
                    auto name = inst->getName().getStringRef();
                    bool store = name == "kir.view_store";
                    if (store || name == "kir.view_load" ||
                        name == "kir.gather") {
                      Value base = inst->getOperand(0);
                      if (first)
                        (store ? writes : reads).insert(base);
                      else if (writes.contains(base) ||
                               (store && reads.contains(base)))
                        return WalkResult::interrupt();
                    } else if (name != "kir.forall" &&
                               !isa<scf::IfOp, scf::ForOp>(inst) &&
                               !isMemoryEffectFree(inst)) {
                      return WalkResult::interrupt();
                    }
                    return WalkResult::advance();
                  })
                  .wasInterrupted();
    };
    if (!compatible(prior, true) || !compatible(&op, false))
      continue;
    Block &src = prior->getRegion(0).front(), &dst = op.getRegion(0).front();
    auto onlyParallel = [](Block &bb) -> Operation * {
      Operation *child = nullptr;
      for (auto &v : bb.without_terminator()) {
        if (v.getName().getStringRef() == "kir.forall" && !child)
          child = &v;
        else if (!isMemoryEffectFree(&v))
          return nullptr;
      }
      return child;
    };
    Operation *left = onlyParallel(src), *right = onlyParallel(dst);
    src.getArgument(0).replaceAllUsesWith(dst.getArgument(0));
    dst.getOperations().splice(dst.begin(), src.getOperations(), src.begin(),
                               src.back().getIterator());
    prior->erase();
    if (left && right)
      fuseCommonInnerAxis(left, right);
  }
}

// For an indirect row publication, different logical owners may choose the
// same row. A full trailing dimension still gives a disjoint physical owner:
// each column traverses the original domain and evaluates its original guards.
Operation *partitionIndirectStore(Operation *loop) {
  if (loop->getNumOperands() != 1)
    return loop;
  Operation *store = nullptr;
  if (loop->walk([&](Operation *op) {
            auto name = op->getName().getStringRef();
            if (name == "kir.view_store" && !store) {
              store = op;
              return WalkResult::advance();
            }
            if (name == "kir.forall" || name == "kir.view_load" ||
                name == "kir.gather" || isa<scf::ForOp, scf::IfOp>(op) ||
                isMemoryEffectFree(op))
              return WalkResult::advance();
            return WalkResult::interrupt();
          })
          .wasInterrupted() ||
      !store)
    return loop;
  Value dest = store->getOperand(0), values = store->getOperand(1);
  auto layout = store->getAttrOfType<StringAttr>("layout").getValue();
  if (layout.size() < 2 || layout.back() != 'a' ||
      !llvm::all_of(layout.drop_back(), [](char k) { return k == 'i'; }) ||
      !isa<RankedTensorType>(values.getType()) ||
      cast<RankedTensorType>(values.getType()).getRank() != 1 || !isa<BlockArgument>(dest) ||
      !isa<func::FuncOp>(dest.getParentBlock()->getParentOp()) ||
      llvm::any_of(dest.getUsers(), [&](Operation *u) {
        return u != store && u->getName().getStringRef() != "kir.dim";
      }))
    return loop;

  auto iv = loop->getRegion(0).front().getArgument(0);
  llvm::SmallVector<Value> work;
  for (Value c : store->getOperands().drop_front(2)) {
    auto *wrap = c.getDefiningOp();
    if (c == iv || (wrap && wrap->getName().getStringRef() == "kir.map" &&
                    wrap->getAttrOfType<StringAttr>("opcode") == "select" &&
                    wrap->getOperand(2) == iv))
      return loop;
    work.push_back(c);
  }
  DenseSet<Value> seen;
  bool indirect = false;
  while (!work.empty() && !indirect) {
    Value v = work.pop_back_val();
    auto *def = v.getDefiningOp();
    if (!def || !seen.insert(v).second)
      continue;
    auto n = def->getName().getStringRef();
    indirect = n == "kir.view_load" || n == "kir.gather";
    if (n == "kir.map")
      llvm::append_range(work, def->getOperands());
  }
  if (!indirect)
    return loop;

  OpBuilder b(loop);
  auto loc = loop->getLoc();
  auto integer = [&](int64_t n) {
    return b.create<Constant>(loc, b.getIndexType(), b.getIndexAttr(n))
        .getResult();
  };
  Value extent = b.create<Extent>(loc, b.getIndexType(), dest,
                                  layout.size() - 1);
  Value lower = integer(0), step = integer(1);
  Value range = b.create<Range>(loc, loop->getOperand(0).getType(), lower,
                                extent, step).getResult();
  auto *columns = b.create<Forall>(loc, range).getOperation();
  auto &body = columns->getRegion(0).emplaceBlock();
  auto col = body.addArgument(b.getIndexType(), loc);
  loop->moveBefore(&body, body.end());
  b.setInsertionPointToEnd(&body);
  b.create<Yield>(loc, ValueRange{});
  b.setInsertionPoint(store);
  Type element = getElementTypeOrSelf(values);
  Value broadcast = b.create<kir::broadcast>(
      loc, RankedTensorType::get({ShapedType::kDynamic}, element),
      ValueRange{values, extent});
  auto slice = b.create<kir::slice>(loc, element, broadcast, ValueRange{col},
                                    b.getStringAttr("i"));
  store->setOperand(1, slice.getResult());
  store->insertOperands(store->getNumOperands(), col);
  store->setAttr("layout", b.getStringAttr(std::string(layout.size(), 'i')));
  return columns;
}
namespace {
// Each owner visits rows congruent to its id modulo the owner count.
// Include reads from writable bindings in the proof of independence.
bool disjointCyclicRows(Operation *loop, func::FuncOp fn,
                        const CallFacts *facts) {
  auto named = [](Operation *op, StringRef n) {
    return op && op->getName().getStringRef() == n;
  };
  auto literal = [&](Value v) -> std::optional<int64_t> {
    auto *c = v.getDefiningOp();
    if (named(c, "kir.constant"))
      return c->getAttrOfType<IntegerAttr>("value").getInt();
    return {};
  };
  if (!facts || loop->getNumOperands() != 1)
    return false;
  auto *outer = loop->getOperand(0).getDefiningOp();
  if (!named(outer, "kir.domain") || literal(outer->getOperand(0)) != 0 ||
      literal(outer->getOperand(2)) != 1)
    return false;
  auto count = literal(outer->getOperand(1));
  if (!count || *count <= 1 || !llvm::isPowerOf2_64(*count))
    return false;
  Value owner = loop->getRegion(0).front().getArgument(0);
  auto row = [&](Value v, int64_t extent) {
    auto *s = v.getDefiningOp();
    if (named(s, "kir.map") &&
        s->getAttrOfType<StringAttr>("opcode") == "select") {
      auto *cmp = s->getOperand(0).getDefiningOp();
      v = s->getOperand(2);
      if (!named(cmp, "kir.map") ||
          cmp->getAttrOfType<StringAttr>("opcode") != "lt" ||
          cmp->getOperand(0) != v || literal(cmp->getOperand(1)) != 0)
        return false;
    }
    if (v == owner)
      return *count <= extent;
    auto *coord = v.getDefiningOp();
    if (!named(coord, "kir.coordinate"))
      return false;
    auto *range = coord->getOperand(0).getDefiningOp();
    auto i = dyn_cast<BlockArgument>(coord->getOperand(1));
    auto steps =
        i ? dyn_cast<scf::ForOp>(i.getOwner()->getParentOp()) : scf::ForOp{};
    if (!steps || i != steps.getInductionVar() ||
        literal(steps.getLowerBound()) != 0 || literal(steps.getStep()) != 1 ||
        !named(range, "kir.domain") || range->getOperand(0) != owner ||
        literal(range->getOperand(2)) != count ||
        literal(range->getOperand(1)) != extent || extent < 0)
      return false;
    // domain_size bounds the final partial round. Every visited row is
    // owner + i * count, so different owners remain disjoint in that round.
    auto *size = steps.getUpperBound().getDefiningOp();
    return named(size, "kir.domain_size") &&
           size->getOperand(0) == coord->getOperand(0);
  };
  DenseSet<Value> writes;
  SmallVector<Operation *> accesses;
  if (loop->walk([&](Operation *op) {
            if (named(op, "kir.view_load") || named(op, "kir.view_store")) {
              accesses.push_back(op);
              if (named(op, "kir.view_store"))
                writes.insert(op->getOperand(0));
            } else if (op != loop && !isa<scf::ForOp, scf::IfOp>(op) &&
                       !isMemoryEffectFree(op))
              return WalkResult::interrupt();
            return WalkResult::advance();
          })
          .wasInterrupted())
    return false;
  for (auto *access : accesses) {
    Value view = access->getOperand(0);
    if (!writes.contains(view))
      continue;
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts->arguments.size())
      return false;
    auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
    auto group = desc ? desc->getInteger("alias_group") : std::nullopt;
    if (!group || *group < 0)
      return false;
    for (auto other : fn.getArguments()) {
      if (other == view || !isa<MemRefType>(other.getType()))
        continue;
      if (other.getArgNumber() >= facts->arguments.size())
        return false;
      auto *d = facts->arguments[other.getArgNumber()].getAsObject();
      auto g = d ? d->getInteger("alias_group") : std::nullopt;
      if (!g || *g < 0 || g == group)
        return false;
    }
    auto sh = desc->getArray("shape"), st = desc->getArray("strides");
    auto layout = access->getAttrOfType<StringAttr>("layout");
    if (!sh || !st || sh->size() != 2 || st->size() != 2 || !layout ||
        !llvm::is_contained(ArrayRef<StringRef>{"id", "ia", "ii"},
                            layout.getValue()) ||
        (*st)[1].getAsInteger() != 1 || !(*sh)[1].getAsInteger() ||
        (*st)[0].getAsInteger().value_or(-1) < *(*sh)[1].getAsInteger() ||
        !row(access->getOperand(named(access, "kir.view_store") ? 2 : 1),
             (*sh)[0].getAsInteger().value_or(-1)))
      return false;
  }
  return !writes.empty();
}

std::optional<int64_t> domainLiteral(Value value) {
  auto op = value.getDefiningOp<Constant>();
  auto attr = op ? dyn_cast<IntegerAttr>(op.getValue()) : IntegerAttr{};
  return attr ? std::optional(attr.getInt()) : std::nullopt;
}

bool usesOwnerCoordinate(Value coord, Value iv, bool checkWrap) {
  if (coord == iv)
    return true;
  auto select = coord.getDefiningOp<Map>();
  if (!select || select.getOpcode() != "select" ||
      select.getInputs()[2] != iv)
    return false;
  if (!checkWrap)
    return true;
  auto lt = select.getInputs()[0].getDefiningOp<Map>();
  return lt && lt.getOpcode() == "lt" && lt.getInputs()[0] == iv &&
         domainLiteral(lt.getInputs()[1]) == 0;
}

bool retainsOwnerCoordinate(Forall loop) {
  Value iv = loop.getBody().front().getArgument(0);
  return !loop.walk([&](view_store store) {
    return llvm::any_of(store.getCoordinates(), [&](Value coord) {
      return usesOwnerCoordinate(coord, iv, false);
    }) ? WalkResult::advance() : WalkResult::interrupt();
  }).wasInterrupted();
}

// A flat parallel ordinal may name a Cartesian publication through
// div/rem. Recover all its digits, checking the declared order, pitch
// and full range. The arithmetic remains valid even when some of the
// corresponding dimensions have equal sizes.
static std::optional<int64_t> positiveProduct(Value value, unsigned depth = 0) {
  if (auto n = domainLiteral(value); n && *n > 0 && *n <= INT32_MAX) return n;
  auto op = value.getDefiningOp<Map>();
  if (!op || depth >= 10 || op.getOpcode() != "mul" || !value.getType().isIndex()) return {};
  auto a = positiveProduct(op.getInputs()[0], depth + 1);
  auto b = positiveProduct(op.getInputs()[1], depth + 1);
  if (!a || !b || *a > INT32_MAX / *b) return {};
  return *a * *b;
}

// Distribute the free suffix of a pure publication. When a loop carries
// the same tensor shape, every path from its iter_arg to a yield or the
// store must preserve the exact coordinate. Reject horizontal consumers,
// permutations and partial writes. The ordered axes keep their nesting.
static void distributePointwiseTail(Forall root, OwnerDomain &owner, const CallFacts &facts) {
  if (owner.tiledStores.size() != 1) return;
  auto store = cast<view_store>(*owner.tiledStores.begin());
  auto type = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!type || !type.hasStaticShape() || !type.getRank() ||
      store.getLayout().count('a') != type.getRank()) return;
  unsigned start = store.getCoordinates().size();
  for (auto [i, n] : llvm::enumerate(type.getShape()))
    if (n < 1 || boundExtent(store.getBase(), start + i, &facts) != n) return;
  SmallVector<Operation *> loops;
  if (root.walk([&](Operation *op) {
        if (auto time = dyn_cast<scf::ForOp>(op)) {
          if (time.getNumResults() != 1 || time.getResult(0).getType() != type)
            return WalkResult::interrupt();
          loops.push_back(op);
        } else if (op != root.getOperation() && !isa<Map, view_load, view_store, slice, full,
                    Constant, Range, SliceDomain, Extent, Yield, scf::YieldOp>(op))
          return WalkResult::interrupt();
        return WalkResult::advance();
      }).wasInterrupted()) return;
  SmallVector<Value> work;
  for (auto *op : loops) {
    work.push_back(cast<scf::ForOp>(op).getRegionIterArgs().front());
    work.push_back(op->getResult(0));
  }
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second) continue;
    for (auto *use : v.getUsers()) {
      if (use == store || isa<scf::YieldOp, scf::ForOp>(use)) continue;
      if (!isa<Map>(use) || use->getNumResults() != 1) return;
      auto next = dyn_cast<RankedTensorType>(use->getResult(0).getType());
      if (!next || next.getShape() != type.getShape()) return;
      work.push_back(use->getResult(0));
    }
  }
  owner.pointwiseCarries = std::move(loops);
  for (unsigned i = start; i < store.getLayout().size(); ++i) {
    owner.axes.push_back({store.getBase(), i});
    owner.freeAxes.push_back(i);
  }
}

static std::optional<OwnerDomain> linearPublication(Forall root, func::FuncOp fn,
                                                    const CallFacts *facts) {
  if (!facts) return {};
  OwnerDomain result;
  result.parallel.push_back(root);
  auto &linear = result.linear.emplace();
  auto invalid = root.walk([&](Operation *op) {
    if (op == root.getOperation() || isa<scf::ForOp, scf::IfOp, view_load, Gather>(op))
      return WalkResult::advance();
    auto store = dyn_cast<view_store>(op);
    if (!store) return isMemoryEffectFree(op) ? WalkResult::advance() : WalkResult::interrupt();
    auto dst = store.getBase();
    unsigned rank = store.getCoordinates().size();
    auto layout = store.getLayout();
    if (op->getParentOp() != root || rank < 2 ||
        layout.take_front(rank).count('i') != rank ||
        layout.drop_front(rank).find_first_not_of("a") != StringRef::npos ||
        !independentOwnerStorage(fn, dst, layout.size(), facts) ||
        !llvm::all_of(dst.getUsers(), [&](Operation *use) {
          return use == op || isa<Extent>(use);
        }))
      return WalkResult::interrupt();
    SmallVector<int64_t> shape;
    for (unsigned i = 0; i < rank; ++i) {
      auto n = boundExtent(dst, i, facts);
      if (!n || *n < 1) return WalkResult::interrupt();
      shape.push_back(*n);
    }
    if (linear.radices.empty()) {
      linear.radices = shape;
      for (unsigned i = 0; i < rank; ++i) result.axes.push_back({dst, i});
    } else if (linear.radices != shape) return WalkResult::interrupt();
    if (!coversRectangularDomain(root, store.getCoordinates(), shape, &linear))
      return WalkResult::interrupt();
    result.tiledStores.insert(op);
    return WalkResult::advance();
  });
  if (invalid.wasInterrupted() || result.axes.empty()) return {};
  distributePointwiseTail(root, result, *facts);
  return result;
}

std::optional<OwnerDomain::Axis>
findOwnerAxis(func::FuncOp fn, Forall root, Forall loop, Range domain,
              const CallFacts *facts) {
  Value end = domain.getHi();
  if (!end.getDefiningOp() || domainLiteral(domain.getLo()) != 0 ||
      domainLiteral(domain.getStep()) != 1)
    return {};
  if (auto dim = end.getDefiningOp<Extent>())
    return OwnerDomain::Axis{dim.getInput(), int64_t(dim.getAxis())};
  if (auto source = domain->getAttrOfType<DenseI64ArrayAttr>("kir.bound_axis");
      source && source.size() == 2 && source[0] >= 0 &&
      source[0] < fn.getNumArguments() && source[1] >= 0 &&
      matchesExtent(end, fn.getArgument(source[0]), source[1], facts))
    return OwnerDomain::Axis{fn.getArgument(source[0]), source[1]};

  // A matching publication axis retains the ABI binding when several
  // inputs happen to have the same extent.
  Value iv = loop.getBody().front().getArgument(0);
  std::optional<OwnerDomain::Axis> publication;
  root.walk([&](view_store store) {
    auto dest = dyn_cast<BlockArgument>(store.getBase());
    if (!dest || dest.getOwner() != &fn.front())
      return WalkResult::advance();
    unsigned axis = 0, slot = 0;
    for (char kind : store.getLayout()) {
      if (kind == 'n')
        continue;
      if (kind == 'i' && usesOwnerCoordinate(store.getCoordinates()[slot], iv, true) &&
          matchesExtent(end, dest, axis, facts)) {
        publication = OwnerDomain::Axis{dest, axis};
        return WalkResult::interrupt();
      }
      slot += kind == 'i' || kind == 'd';
      ++axis;
    }
    return WalkResult::advance();
  });
  if (publication)
    return publication;
  for (Value arg : fn.getArguments())
    if (auto mem = dyn_cast<MemRefType>(arg.getType()))
      for (int64_t axis = 0; axis < mem.getRank(); ++axis)
        if (matchesExtent(end, arg, axis, facts))
          return OwnerDomain::Axis{arg, axis};
  return {};
}

// A fold or product and its side reductions can publish payloads of
// different ranks. Share the first free dimension when every output is
// disjoint and the enclosing coordinates agree. A partition coordinate
// can occur after that row (e.g. both [B,H,P] and [B,H,P,D]).
bool addSharedAxis(OwnerDomain &owner, func::FuncOp fn, const CallFacts &facts,
                   bool block) {
  auto inner = owner.parallel.back();
  auto &body = inner.getBody().front();
  bool segmented = llvm::any_of(body, [](Operation &op) {
        return isa<scf::ForOp>(op) && op.hasAttr("kir.segment_fold");
      });
  if (!segmented && (!block || body.getOps<tensor_contract>().empty() ||
                     !llvm::hasNItemsOrMore(body.getOps<view_store>(), 2)))
    return false;
  std::optional<unsigned> shared;
  SmallVector<view_store> outputs;
  llvm::SmallSet<int64_t, 8> writes, reads;
  auto binding = [&](Value base) -> const llvm::json::Object * {
    auto arg = dyn_cast<BlockArgument>(base);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size())
      return nullptr;
    return facts.arguments[arg.getArgNumber()].getAsObject();
  };
  std::optional<int64_t> rows;
  for (Operation &op : body.without_terminator()) {
    if (auto load = dyn_cast<view_load>(op)) {
      auto *info = binding(load.getBase());
      if (!info || !info->getInteger("alias_group"))
        return false;
      reads.insert(*info->getInteger("alias_group"));
      continue;
    }
    auto store = dyn_cast<view_store>(op);
    if (!store) {
      if (!isMemoryEffectFree(&op) && !isa<Require>(op))
        return false;
      continue;
    }
    auto layout = store.getLayout();
    auto *info = binding(store.getBase());
    auto axis = layout.find('a');
    if (axis == StringRef::npos || (shared && axis != *shared) ||
        layout.find_first_not_of("ia") != StringRef::npos ||
        layout.count('i') != owner.parallel.size() ||
        (!segmented && !independentOwnerStorage(fn, store.getBase(), layout.size(), &facts)) ||
        !info || !info->getInteger("alias_group") ||
        !writes.insert(*info->getInteger("alias_group")).second)
      return false;
    shared = axis;
    for (auto [i, iv] : llvm::enumerate(store.getCoordinates()))
      if (i >= owner.parallel.size() ||
          !usesOwnerCoordinate(iv, owner.parallel[i].getBody().front().getArgument(0), true))
        return false;
    auto n = boundExtent(store.getBase(), axis, &facts);
    if (!n || *n <= 1 || (rows && *n != *rows))
      return false;
    // Unsegmented stores already passed the same stride proof as part
    // of independentOwnerStorage. A segment has its own alias check.
    if (segmented && !independentOwnerStrides(cast<BlockArgument>(store.getBase()),
                                              layout.size(), &facts))
      return false;
    rows = n;
    outputs.push_back(store);
  }
  if (outputs.empty() || llvm::any_of(writes, [&](int64_t x) { return reads.contains(x); }))
    return false;
  for (auto store : outputs) {
    if (!llvm::all_of(store.getBase().getUsers(), [&](Operation *op) {
          return op == store || isa<Extent>(op);
        }))
      return false;
  }
  owner.axes.push_back({outputs.front().getBase(), *shared});
  owner.freeAxes.push_back(*shared);
  for (auto store : outputs)
    owner.tiledStores.insert(store);
  return true;
}

void addPublicationAxes(OwnerDomain &owner, func::FuncOp fn, bool block,
                        const CallFacts *facts) {
  if (facts && addSharedAxis(owner, fn, *facts, block))
    return;
  Forall outer = owner.parallel.front(), inner = owner.parallel.back();
  bool hasContraction = false, keyed = false;
  view_store publication;
  if (outer.walk([&](Operation *op) {
        if (auto store = dyn_cast<view_store>(op)) {
          if (publication || store->getParentOp() != inner)
            return WalkResult::interrupt();
          publication = store;
        } else if (isa<tensor_contract>(op)) {
          hasContraction = true;
        } else if (isa<reduce_by_key>(op)) {
          keyed = true;
        } else if (!isa<view_load, Gather>(op) && !isMemoryEffectFree(op)) {
          auto loop = dyn_cast<Forall>(op);
          if (!loop || !llvm::is_contained(owner.parallel, loop))
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }).wasInterrupted() || !publication)
    return;

  auto layout = publication.getLayout();
  Value out = publication.getBase();
  // Distribute only a pure rectangular publication. Keep the last axis
  // local so it can be formed as a member vector.
  if (hasContraction && layout.ends_with("aa") &&
      layout.find_first_not_of("ia") == StringRef::npos &&
      llvm::all_of(out.getUsers(), [&](Operation *use) {
        return use == publication || isa<Extent>(use);
      })) {
    for (unsigned axis = 0; axis + 1 < layout.size(); ++axis) {
      if (layout[axis] != 'a' || boundExtent(out, axis, facts).value_or(0) <= 1)
        continue;
      owner.freeAxes.push_back(axis);
      owner.axes.push_back({out, axis});
    }
  }

  if (block && keyed && owner.freeAxes.empty() &&
      llvm::all_of(fn.front().without_terminator(), [&](Operation &op) {
        return &op == outer || isa<view_load>(op) || isMemoryEffectFree(&op);
      }) && independentBuckets(fn, *publication, facts)) {
    unsigned axis = layout.find('a');
    owner.bucketFirst = true;
    owner.freeAxes.push_back(axis);
    owner.axes.insert(owner.axes.begin(), {out, axis});
  }
  owner.tiledStores.insert(publication);
}
} // namespace

// A chain ending in a scalar store is evaluated completely before that
// store. Its input slice can be read on demand if no other mutation crosses
// the chain. A tensor store can interleave individual reads and writes.
// A pointwise update of an injective slice reads each old element before
// overwriting that same element. Other views and remapped reads need a snapshot.
bool sameCoordinate(Value a, Value b) {
  if (a == b) return true;
  auto *x = a.getDefiningOp(), *y = b.getDefiningOp();
  if (!x || !y || x->getNumResults() != 1 || y->getNumResults() != 1 ||
      x->getNumRegions() || y->getNumRegions() ||
      !isPure(x) || !isPure(y)) return false;
  return OperationEquivalence::isEquivalentTo(x, y,
      [](Value l, Value r) { return success(sameCoordinate(l, r)); },
      nullptr, OperationEquivalence::IgnoreLocations);
}

// A write to a pivot hyperplane cannot touch a suffix beginning at
// iv + delta. Prove the induction range before disregarding the negative
// index normalization on the fixed axis. Other axes may overlap.
static bool precedesSlice(view_load read, view_store write, const CallFacts *facts) {
  if (!read || !write || read.getBase() != write.getBase() ||
      read.getLayout().size() != write.getLayout().size() ||
      read.getLayout().find_first_not_of("ad") != StringRef::npos ||
      write.getLayout().find_first_not_of("adi") != StringRef::npos ||
      !independentOwnerStorage(read->getParentOfType<func::FuncOp>(), read.getBase(),
                               read.getLayout().size(), facts)) return false;
  size_t r = 0, w = 0;
  for (auto [axis, a] : llvm::enumerate(read.getLayout())) {
    char b = write.getLayout()[axis];
    Value range = a == 'd' ? read.getCoordinates()[r++] : Value{};
    Value point = b != 'a' ? write.getCoordinates()[w++] : Value{};
    if (a != 'd' || b != 'i') continue;
    auto slice = range.getDefiningOp<SliceDomain>();
    if (!slice || (slice.getBounds() != "l" &&
                   !(slice.getBounds() == "lu" &&
                     sameCoordinate(slice.getLimits()[1], slice.getExtent())))) continue;
    auto sum = slice.getLimits()[0].getDefiningOp<Map>();
    if (!sum || sum.getOpcode() != "add") continue;
    Value iv = sum.getInputs()[0];
    auto delta = domainLiteral(sum.getInputs()[1]);
    auto arg = dyn_cast<BlockArgument>(iv);
    auto loop = arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()) : scf::ForOp{};
    if (!loop || loop.getInductionVar() != iv || !usesOwnerCoordinate(point, iv, true) ||
        domainLiteral(loop.getLowerBound()).value_or(-1) < 0 ||
        domainLiteral(loop.getStep()) != 1) continue;
    auto hi = domainLiteral(loop.getUpperBound());
    auto extent = boundExtent(read.getBase(), axis, facts);
    if (hi && extent && delta && *hi > 0 && *hi <= *extent && *delta > 0 &&
        *delta <= INT64_MAX - *hi && domainLiteral(slice.getExtent()) == extent)
      return true;
  }
  return false;
}

static bool samePointwiseSlice(Operation &load, Operation &store, const CallFacts *facts) {
  if (!facts || load.getName().getStringRef() != "kir.view_load" ||
      load.getOperand(0) != store.getOperand(0))
    return false;
  auto layout = load.getAttrOfType<StringAttr>("layout");
  if (!layout || store.getAttr("layout") != layout) return false;
  auto reads = load.getOperands().drop_front(), writes = store.getOperands().drop_front(2);
  if (layout.getValue().contains('d') &&
      layout.getValue().find_first_not_of("ad") == StringRef::npos)
    return independentOwnerStorage(load.getParentOfType<func::FuncOp>(), load.getOperand(0),
                                   layout.getValue().size(), facts) &&
           llvm::all_of(reads, [](Value v) { return bool(v.getDefiningOp<SliceDomain>()); }) &&
           llvm::equal(reads, writes, sameCoordinate);
  if (layout.getValue().count('a') != 1 ||
      layout.getValue().find_first_not_of("ia") != StringRef::npos)
    return false;
  auto arg = dyn_cast<BlockArgument>(load.getOperand(0));
  if (!arg || arg.getArgNumber() >= facts->arguments.size())
    return false;
  auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
  auto *strides = desc ? desc->getArray("strides") : nullptr;
  size_t axis = layout.getValue().find('a');
  if (!strides || axis >= strides->size() || !(*strides)[axis].getAsInteger().value_or(0))
    return false;
  return llvm::equal(reads, writes, sameCoordinate);
}

// A matrix-vector contraction followed by an elementwise publication
// along its free axis can stream old rows independently. Each work item
// consumes a complete row before writing one element of that same row.
// The other operand is an independent SSA value and must still satisfy
// its own snapshot proof. In particular the shared vector may be a copy
// of a different row of the same matrix.
static bool consumedInOwnRow(Operation &load, const CallFacts *facts) {
  if (!isa<view_load>(load) || !load.hasOneUse() || !facts ||
      load.getAttrOfType<StringAttr>("layout") != "aa")
    return false;
  auto fn = load.getParentOfType<func::FuncOp>();
  auto base = load.getOperand(0);
  auto *dot = *load.getUsers().begin();
  if (dot->getName().getStringRef() != "kir.tensor_contract" || dot->getNumOperands() != 2 ||
      !independentOwnerStorage(fn, base, 2, facts))
    return false;
  unsigned side = dot->getOperand(0) == load.getResult(0) ? 0 : 1;
  auto dims = dot->getAttrOfType<DenseI64ArrayAttr>(side ? "axes_rhs" : "axes_lhs");
  auto result = dyn_cast<RankedTensorType>(dot->getResult(0).getType());
  if (!dims || dims.size() != 1 || (dims[0] != 0 && dims[0] != 1) ||
      !result || result.getRank() != 1 ||
      !dot->getAttrOfType<DenseI64ArrayAttr>("batch_lhs").empty() ||
      !dot->getAttrOfType<DenseI64ArrayAttr>("batch_rhs").empty())
    return false;
  unsigned free = 1 - dims[0];
  auto forwarded = [](Operation *op) -> Operation * {
    while (op->hasOneUse()) {
      Operation *next = *op->getUsers().begin();
      if (!isa<Map>(next))
        return next;
      if (next->getBlock() != op->getBlock())
        return nullptr;
      op = next;
    }
    return nullptr;
  };
  auto *point = forwarded(dot);
  if (!point || point->getName().getStringRef() != "kir.slice" ||
      point->getAttrOfType<StringAttr>("layout") != "i" || point->getNumOperands() != 2 ||
      isa<ShapedType>(point->getResult(0).getType()))
    return false;
  auto loop = dyn_cast<Forall>(point->getParentOp());
  if (!loop || loop->getNumOperands() != 1 || loop->getBlock() != load.getBlock() ||
      dot->getBlock() != load.getBlock())
    return false;
  auto *range = loop->getOperand(0).getDefiningOp();
  if (!range || range->getName().getStringRef() != "kir.domain" ||
      domainLiteral(range->getOperand(0)) != 0 || domainLiteral(range->getOperand(2)) != 1 ||
      !matchesExtent(range->getOperand(1), base, free, facts))
    return false;
  auto *store = forwarded(point);
  auto iv = loop.getBody().front().getArgument(0);
  if (!store || !isa<view_store>(store) || store->getBlock() != point->getBlock() ||
      store->getOperand(0) != base || store->getAttrOfType<StringAttr>("layout") != "ii" ||
      !usesOwnerCoordinate(point->getOperand(1), iv, true) ||
      !usesOwnerCoordinate(store->getOperand(2 + free), iv, true))
    return false;
  auto safe = [](Operation &op) { return isa<view_load, Gather>(op) || isMemoryEffectFree(&op); };
  for (auto it = std::next(load.getIterator()); &*it != loop.getOperation(); ++it)
    if (!safe(*it))
      return false;
  return llvm::all_of(loop.getBody().front().without_terminator(),
                      [&](Operation &op) { return &op == store || safe(op); });
}

bool consumedBeforeStore(Operation &load, const CallFacts *facts) {
  if (consumedInOwnRow(load, facts))
    return true;
  bool pointwise = true;
  DenseSet<Operation *> seen;
  SmallVector<Operation *> queue{&load};
  Operation *store = nullptr;
  while (!queue.empty()) {
    auto *op = queue.pop_back_val();
    for (auto *use : op->getUsers()) {
      if (use->getBlock() != load.getBlock()) return false;
      if (!seen.insert(use).second) continue;
      if (use->getName().getStringRef() == "kir.view_store") {
        if (store && store != use)
          return false;
        store = use;
      } else if (isMemoryEffectFree(use) && !use->hasTrait<OpTrait::IsTerminator>()) {
        pointwise &= use->getName().getStringRef() == "kir.map";
        queue.push_back(use);
      } else
        return false;
    }
  }
  if (!store || (isa<ShapedType>(store->getOperand(1).getType()) &&
                 !(pointwise && samePointwiseSlice(load, *store, facts))))
    return false;
  for (auto it = std::next(load.getIterator()); &*it != store; ++it) {
    auto name = it->getName().getStringRef();
    if (name == "kir.view_store" &&
        precedesSlice(dyn_cast<view_load>(load), cast<view_store>(*it), facts))
      continue;
    if (name != "kir.view_load" && name != "kir.gather" && !isMemoryEffectFree(&*it))
      return false;
  }
  return true;
}

// Infer a capacity for the surviving axis of a sliced matrix reduction.
// A pointwise operation aligns trailing axes. A singleton can expand,
// so bound every contributing operand, never just the first view.
std::optional<int64_t> projectedVectorBound(Value result, const CallFacts *facts) {
  auto fold = result.getDefiningOp<reduce>();
  auto out = dyn_cast<RankedTensorType>(result.getType());
  if (!fold || !out || out.getRank() != 1) return {};
  auto src = fold->getOperand(0);
  auto matrix = dyn_cast<RankedTensorType>(src.getType());
  if (!matrix || matrix.getRank() != 2) return {};
  int64_t fromRight = fold->getAttrOfType<IntegerAttr>("axis").getInt();
  if (fromRight < 0 || fromRight > 1) return {};
  SmallVector<Value> work{src};
  DenseSet<Value> seen;
  int64_t capacity = 1;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second) continue;
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty || ty.getRank() <= fromRight) continue;
    int64_t axis = ty.getRank() - 1 - fromRight;
    if (!ty.isDynamicDim(axis)) {
      capacity = std::max(capacity, ty.getDimSize(axis));
      continue;
    }
    auto *op = v.getDefiningOp();
    if (!op) return {};
    if (isa<Map>(op)) {
      llvm::append_range(work, op->getOperands());
      continue;
    }
    if (!isa<view_load, buffer_load>(op)) return {};
    unsigned baseAxis = 0, coord = 1;
    bool proven = false;
    for (char c : op->getAttrOfType<StringAttr>("layout").getValue()) {
      if (c != 'i' && axis-- == 0) {
        if (c == 'n') { proven = true; break; }
        auto n = boundExtent(op->getOperand(0), baseAxis, facts);
        if (!n || *n < 0 || (c != 'a' && c != 'd')) return {};
        if (c == 'd') {
          auto slice = op->getOperand(coord).getDefiningOp<SliceDomain>();
          if (!slice || !matchesExtent(slice.getExtent(), op->getOperand(0), baseAxis, facts))
            return {};
        }
        capacity = std::max(capacity, *n);
        proven = true;
        break;
      }
      baseAxis += c != 'n';
      coord += c == 'i' || c == 'd';
    }
    if (!proven) return {};
  }
  return capacity;
}

// Snapshot small projections at their SSA definition. The remaining uses
// must consume precisely the old destination element, with no intervening
// write. Independent storage excludes both overlapping rows and aliases.
bool projectedReadsBeforeWrite(Operation &load, const CallFacts *facts,
                               SmallVectorImpl<Operation *> &reads) {
  bool local = isa<buffer_load>(load);
  if (!local && !isa<view_load>(load))
    return false;
  auto type = dyn_cast<RankedTensorType>(load.getResult(0).getType());
  auto axes = load.getAttrOfType<StringAttr>("layout").getValue();
  auto fn = load.getParentOfType<func::FuncOp>();
  // Only split the projection from its column in a recurrence. Standalone
  // row maps can retain the original vector for all uses up to the store.
  bool vector = type && !local && type.getRank() == 1 && type.hasStaticShape() &&
                axes == "ai" && type.getElementType().isF32() &&
                load.getParentOfType<scf::ForOp>();
  if (!type || (!vector && axes.find_first_not_of("ad") != StringRef::npos) ||
      (!local && !independentOwnerStorage(fn, load.getOperand(0), axes.size(), facts)))
    return false;
  // A cropped input (possibly with a runtime extent) may feed only
  // projections that we materialize before the first write. A direct
  // self-update still needs exact elementwise correspondence.
  // A reduction reused across a pointwise update is worth capturing
  // even when the original matrix could fit in a private allocation.
  // Keeping the full old matrix there would recompute the reduction
  // at every destination point. Keep other small projections unchanged.
  bool compact = type.hasStaticShape() && type.getNumElements() <= 4096;
  bool moving = !local && type.getRank() == 2 && axes.contains('d');
  bool pointwise = moving || (type.hasStaticShape() && !axes.contains('d') &&
                   (!compact || vector || (type.getRank() == 2 &&
                                 (type.getElementType().isF32() || type.getElementType().isF64()))));
  if (!pointwise && type.getRank() < 2)
    return false;
  Operation *store = nullptr;
  SmallVector<Operation *> work{&load};
  DenseSet<Operation *> seen;
  while (!work.empty()) {
    auto *op = work.pop_back_val();
    for (auto *use : op->getUsers()) {
      if (!seen.insert(use).second)
        continue;
      if (use->getBlock() != load.getBlock())
        return false;
      if (local ? isa<buffer_store>(use) : isa<view_store>(use)) {
        if (store || use->getOperand(0) != load.getOperand(0) ||
            use->getAttrOfType<StringAttr>("layout").getValue() != axes ||
            ((moving || vector) && !samePointwiseSlice(load, *use, facts)))
          return false;
        store = use;
        continue;
      }
      if (use->getNumResults() != 1 || !isMemoryEffectFree(use))
        return false;
      auto result = use->getResult(0);
      auto shape = dyn_cast<RankedTensorType>(result.getType());
      if (isa<Map>(use) && shape) {
        pointwise &= shape.getShape() == type.getShape();
        work.push_back(use);
        continue;
      }
      auto name = use->getName().getStringRef();
      if (name != "kir.slice" && name != "kir.tensor_contract" && name != "kir.reduce")
        return false;
      if (vector && (name != "kir.reduce" || shape)) return false;
      if ((!pointwise || compact || moving) && name != "kir.reduce")
        return false;
      if (shape) {
        int64_t size = shape.hasStaticShape() ? shape.getNumElements() :
                       projectedVectorBound(result, facts).value_or(-1);
        if (size < 0 || size > 4096 ||
            (compact && pointwise && size >= type.getNumElements()) ||
            !(shape.getElementType().isF32() || shape.getElementType().isF64() ||
              shape.getElementType().isInteger(32)))
          return false;
      } else if (!result.getType().isIntOrIndexOrFloat())
        return false;
      reads.push_back(use);
    }
  }
  // A large self-map with several publications in the surrounding
  // scope only needs its own previous element. Each of its uses must
  // reach the same exact store through shape-preserving scalar maps.
  // Captured rows, columns or other views are checked independently.
  if ((reads.empty() && (!store || (compact && !local))) || (store && !pointwise))
    return false;
  auto *last = store ? store : reads.front();
  for (auto *read : reads)
    if (last->isBeforeInBlock(read)) {
      if (store)
        return false;
      last = read;
    }
  for (auto *op = load.getNextNode(); op != last; op = op->getNextNode())
    if (!isa<view_load, buffer_load, Gather>(op) && !isMemoryEffectFree(op))
      return false;
  return true;
}

// Parallelize the bucket axis of a pointwise keyed epilogue. An InOut
// epilogue is legal when each lane reads only its own previous element and
// no input aliases its publication.
static bool independentPublicationStorage(func::FuncOp fn, Operation &store,
                                          const CallFacts *facts) {
  auto layout = store.getAttrOfType<StringAttr>("layout").getValue();
  if (!facts)
    return false;
  Value dst = store.getOperand(0);
  return independentOwnerStorage(fn, dst, layout.size(), facts);
}

// A whole-slice SSA snapshot is unnecessary when its only destructive
// publication is a final pointwise update. Earlier reductions and indexed
// scalar captures must be evaluated before opening that update loop.
Operation *finalPointwiseWrite(Operation &load, Operation *owner, const CallFacts *facts,
                               SmallVectorImpl<Value> &scalars) {
  if (!isa<view_load>(load) || !isa<RankedTensorType>(load.getResult(0).getType()))
    return nullptr;
  auto *end = load.getBlock()->getTerminator();
  if (end->getNumOperands()) return nullptr;
  auto *store = end->getPrevNode();
  if (!store || !isa<view_store>(store) || !samePointwiseSlice(load, *store, facts))
    return nullptr;
  auto fn = load.getParentOfType<func::FuncOp>();
  if (!independentPublicationStorage(fn, *store, facts)) return nullptr;
  for (auto *other : load.getOperand(0).getUsers())
    if (other != &load && other != store && other != owner &&
        other->getName().getStringRef() != "kir.dim")
      return nullptr;
  for (auto *op = load.getNextNode(); op && op != store; op = op->getNextNode()) {
    if (isa<view_store>(op)) {
      // Only separate scalar publications may precede the update.
      if (isa<ShapedType>(op->getOperand(1).getType())) return nullptr;
    } else if (!isa<view_load, Require, Assume>(op) && !isMemoryEffectFree(op)) {
      return nullptr;
    }
  }
  SmallVector<Value> pending{store->getOperand(1)};
  DenseSet<Value> seen;
  while (!pending.empty()) {
    auto x = pending.pop_back_val();
    if (!seen.insert(x).second || x == load.getResult(0)) continue;
    if (x.getType().isIntOrIndexOrFloat()) {
      scalars.push_back(x);
      continue;
    }
    auto *op = x.getDefiningOp();
    if (!op || op->getBlock() != load.getBlock()) return nullptr;
    if (op->getName().getStringRef() == "kir.indices") continue;
    if (!isa<Map>(op)) return nullptr;
    llvm::append_range(pending, op->getOperands());
  }
  return seen.contains(load.getResult(0)) ? store : nullptr;
}

bool independentBuckets(func::FuncOp fn, Operation &store, const CallFacts *facts) {
  auto layout = store.getAttrOfType<StringAttr>("layout").getValue();
  if (layout.count('a') != 1 || layout.find_first_not_of("ia") != StringRef::npos ||
      !independentPublicationStorage(fn, store, facts))
    return false;
  Value dst = store.getOperand(0);
  return llvm::all_of(dst.getUsers(), [&](Operation *use) {
    return use == &store || use->getName().getStringRef() == "kir.dim" ||
           (samePointwiseSlice(*use, store, facts) && consumedBeforeStore(*use, facts));
  });
}

std::optional<int64_t> ownerSliceWidth(Value slice, Value owner) {
  auto *domain = slice.getDefiningOp();
  if (!domain || domain->getName().getStringRef() != "kir.slice_domain" ||
      domain->getNumOperands() != 3 ||
      domain->getAttrOfType<StringAttr>("bounds") != "lu")
    return {};
  Value lo = domain->getOperand(1);
  auto end = domain->getOperand(2).getDefiningOp<Map>();
  if (!end || end.getOpcode() != "add" || end.getInputs()[0] != lo)
    return {};
  auto width = domainLiteral(end.getInputs()[1]);
  if (!width || *width <= 0)
    return {};
  if (*width == 1 && lo == owner)
    return width;
  auto start = lo.getDefiningOp<Map>();
  if (start && start.getOpcode() == "mul" && start.getInputs()[0] == owner &&
      domainLiteral(start.getInputs()[1]) == width)
    return width;
  return {};
}

namespace {
// A strip declared as [i*w, min((i+1)*w, n)) partitions [0,n). When all
// publications retain that partition, its member is a free coordinate. Use
// the destination axis as the physical launch domain and recover the strip
// and its local offset from the same coordinate. The short final strip has
// no padding and never introduces an out-of-bounds owner.
static bool partitionedRows(Forall loop, OwnerDomain &domain, const CallFacts *facts) {
  auto bound = loop.getDomain().getDefiningOp<Range>();
  if (!bound || domain.partition || domainLiteral(bound.getLo()) != 0 ||
      domainLiteral(bound.getStep()) != 1)
    return false;
  auto count = domainLiteral(bound.getHi());
  if (!count || *count < 1) return false;
  Value iv = loop.getBody().front().getArgument(0);
  OwnerDomain::Partition result;
  result.loop = loop.getOperation();
  auto fn = loop->getParentOfType<func::FuncOp>();
  auto visit = [&](Operation *op) {
    auto store = dyn_cast<view_store>(op);
    if (!store) {
      if (isa<Forall, view_load, Gather>(op) || (isMemoryEffectFree(op) && !op->getNumRegions()) ||
          isa<reduce, tensor_contract, scan>(op))
        return WalkResult::advance();
      return WalkResult::interrupt();
    }
    auto dst = store.getBase();
    if (!independentPublicationStorage(fn, *op, facts) ||
        !llvm::all_of(dst.getUsers(), [&](Operation *use) { return use == op || isa<Extent>(use); }))
      return WalkResult::interrupt();
    for (auto other : domain.parallel) {
      Value outer = other.getBody().front().getArgument(0);
      if (!llvm::any_of(store.getCoordinates(), [&](Value x) {
            return usesOwnerCoordinate(x, outer, true);
          }))
        return WalkResult::interrupt();
    }
    unsigned pos = 0;
    for (auto [axis, kind] : llvm::enumerate(store.getLayout())) {
      if (kind == 'i') { ++pos; continue; }
      if (kind == 'a') continue;
      if (kind != 'd') return WalkResult::interrupt();
      auto slice = store.getCoordinates()[pos++].getDefiningOp<Range>();
      if (!slice || domainLiteral(slice.getStep()) != 1) continue;
      auto base = slice.getLo().getDefiningOp<Map>();
      if (!base || base.getOpcode() != "mul" || base.getInputs()[0] != iv)
        continue;
      auto width = domainLiteral(base.getInputs()[1]);
      auto total = boundExtent(dst, axis, facts);
      if (!width || *width < 1 || !total || *total < 1 ||
          *count != 1 + (*total - 1) / *width || *count > INT64_MAX / *width)
        return WalkResult::interrupt();
      auto end = slice.getHi().getDefiningOp<Map>();
      if (end && end.getOpcode() == "minimum" &&
          matchesExtent(end.getInputs()[1], dst, axis, facts)) {
        end = end.getInputs()[0].getDefiningOp<Map>();
      } else if (*count * *width != *total) {
        return WalkResult::interrupt();
      }
      if (!end || end.getOpcode() != "add" || end.getInputs()[0] != slice.getLo() ||
          domainLiteral(end.getInputs()[1]) != width)
        return WalkResult::interrupt();
      if (result.width && (result.width != *width || result.extent != *total))
        return WalkResult::interrupt();
      result.axis = {dst, static_cast<int64_t>(axis)};
      result.width = *width;
      result.extent = *total;
      result.positions[op] = axis;
      return WalkResult::advance();
    }
    return WalkResult::interrupt();
  };
  if (loop.walk(visit).wasInterrupted() || result.positions.empty())
    return false;
  for (auto [store, _] : result.positions)
    domain.slicePublications.insert(store);
  domain.partition = std::move(result);
  return true;
}

bool retainsOwnerSlice(Forall loop, OwnerDomain &domain, const CallFacts *facts) {
  auto range = loop.getDomain().getDefiningOp<Range>();
  if (!range || domainLiteral(range.getLo()) != 0 || domainLiteral(range.getStep()) != 1)
    return false;
  auto count = domainLiteral(range.getHi());
  if (!count || *count <= 0)
    return false;
  Value owner = loop.getBody().front().getArgument(0);
  SmallVector<Operation *> publications;
  auto matched = !loop.walk([&](Operation *op) {
    auto store = dyn_cast<view_store>(op);
    if (!store)
      return isa<Forall, scf::ForOp, scf::IfOp, view_load, Gather>(op) ||
                     isMemoryEffectFree(op)
                 ? WalkResult::advance() : WalkResult::interrupt();
    auto dst = store.getBase();
    if (store.getLayout().find_first_not_of("iad") != StringRef::npos ||
        !llvm::all_of(dst.getUsers(), [&](Operation *use) {
          return use == store || isa<Extent>(use);
        }) || !independentPublicationStorage(
                   loop->getParentOfType<func::FuncOp>(), *store, facts))
      return WalkResult::interrupt();
    // Each enclosing owner also needs an independent coordinate in this
    // publication. The slice below proves separation on its own axis.
    for (auto outer : domain.parallel) {
      Value iv = outer.getBody().front().getArgument(0);
      if (!llvm::any_of(store.getCoordinates(),
                       [&](Value v) { return usesOwnerCoordinate(v, iv, true); }))
        return WalkResult::interrupt();
    }
    unsigned coordinate = 0;
    for (auto [axis, kind] : llvm::enumerate(store.getLayout())) {
      if (kind == 'i') {
        ++coordinate;
      } else if (kind == 'd') {
        Value range = store.getCoordinates()[coordinate++];
        auto width = ownerSliceWidth(range, owner);
        if (width && *count <= INT64_MAX / *width &&
            matchesExtent(range.getDefiningOp()->getOperand(0), dst, axis, facts) &&
            boundExtent(dst, axis, facts).value_or(0) >= *count * *width) {
          publications.push_back(store);
          return WalkResult::advance();
        }
      }
    }
    return WalkResult::interrupt();
  }).wasInterrupted();
  if (matched)
    domain.slicePublications.insert(publications.begin(), publications.end());
  return matched;
}
} // namespace

// A unique scatter promises disjoint publications across the launch, but
// does not say anything about aliased inputs. Prove the latter from the
// binding before exposing only a prefix of a nested domain as owners.
static bool independentScatters(Forall root, func::FuncOp fn, const CallFacts *facts) {
  bool stores = false;
  auto invalid = root.walk([&](Operation *op) {
    if (isa<Forall, view_load, Gather>(op) || (isMemoryEffectFree(op) && !op->getNumRegions()))
      return WalkResult::advance();
    if (!isa<ScatterUnique>(op))
      return WalkResult::interrupt();
    auto dst = op->getOperand(0);
    auto type = dyn_cast<MemRefType>(dst.getType());
    if (!type || !independentOwnerStorage(fn, dst, type.getRank(), facts) ||
        !llvm::all_of(dst.getUsers(), [](Operation *use) {
          return isa<ScatterUnique, Extent>(use);
        }))
      return WalkResult::interrupt();
    stores = true;
    return WalkResult::advance();
  });
  return stores && !invalid.wasInterrupted();
}

bool coversRectangularDomain(Forall root, ValueRange coords, ArrayRef<int64_t> shape,
                             OwnerDomain::LinearDomain *record) {
  auto domain = root.getDomain().getDefiningOp<Range>();
  if (!domain || domainLiteral(domain.getLo()) != 0 || domainLiteral(domain.getStep()) != 1 ||
      coords.empty() || coords.size() != shape.size()) return false;
  auto extent = positiveProduct(domain.getHi());
  if (!extent) return false;
  Value iv = root.getBody().front().getArgument(0);
  // Represent each intermediate as floor(iv / stride) % span. Both
  // (iv / pitch) % n and (iv % (pitch*n)) / pitch recover the same
  // digit. Only exact radix splits are closed under these updates.
  using Digit = std::pair<int64_t, int64_t>;
  auto decode = [&](auto &self, Value value, unsigned depth) -> std::optional<Digit> {
    if (value == iv) return Digit{1, *extent};
    auto m = value.getDefiningOp<Map>();
    if (!m || depth >= 16 || m.getInputs().size() != 2 ||
        !value.getType().isIndex()) return {};
    auto radix = positiveProduct(m.getInputs()[1]);
    if (!radix) return {};
    auto input = self(self, m.getInputs()[0], depth + 1);
    if (!input || input->second % *radix) return {};
    if (m.getOpcode() == "floordiv")
      return Digit{input->first * *radix, input->second / *radix};
    if (m.getOpcode() == "rem" || m.getOpcode() == "floormod")
      return Digit{input->first, *radix};
    return {};
  };
  int64_t pitch = 1;
  for (unsigned i = coords.size(); i-- > 0;) {
    Value coord = coords[i];
    Value raw = coord;
    if (auto wrap = coord.getDefiningOp<Map>(); wrap && wrap.getOpcode() == "select") {
      raw = wrap.getInputs()[2];
      if (!usesOwnerCoordinate(coord, raw, true)) return false;
    }
    auto digit = decode(decode, raw, 0);
    if (!digit || digit->first != pitch || digit->second != shape[i] ||
        shape[i] <= 0 || pitch > *extent / shape[i]) return false;
    pitch *= shape[i];
    if (record) {
      record->digits.emplace_back(coord, i);
      if (raw != coord) record->digits.emplace_back(raw, i);
    }
  }
  return pitch == *extent;
}

FailureOr<OwnerDomain> analyzeOwnerDomain(func::FuncOp fn, Forall root,
                                        bool block, const CallFacts *facts) {
  OwnerDomain owner;
  if (block && root && !retainsOwnerCoordinate(root))
    if (auto flat = linearPublication(root, fn, facts)) return *flat;
  if (root && (root.walk([](scatter_reduce) {
                       return WalkResult::interrupt();
                     }).wasInterrupted() ||
               (!retainsOwnerCoordinate(root) && !disjointCyclicRows(root, fn, facts))))
    root = {};
  if (root) {
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi) {
      fn.emitError(llvm::toString(abi.takeError()));
      return failure();
    }
    bool immutableInputs = llvm::none_of(*abi->getAsArray(), [](const auto &v) {
      return v.getAsObject()->getString("direction") == "InOut";
    });
    auto readOnlyInput = [&](Operation &op) {
      if (!immutableInputs || !isa<view_load, Gather>(op))
        return false;
      auto view = dyn_cast<BlockArgument>(op.getOperand(0));
      return view && view.getOwner() == &fn.front() &&
             (*abi->getAsArray())[view.getArgNumber()]
                 .getAsObject()->getString("direction") == "In";
    };
    owner.parallel.push_back(root);
    // A perfect nest with a pure or read-only prologue can share the
    // Cartesian owner domain.
    while (true) {
      Forall child;
      bool pure = true;
      for (Operation &op : owner.parallel.back().getBody().front().without_terminator()) {
        if (isa<Forall>(op) && !child)
          child = cast<Forall>(op);
        else if (!isMemoryEffectFree(&op) && !readOnlyInput(op))
          pure = false;
      }
      if (!pure || !child ||
          (!retainsOwnerCoordinate(child) &&
           !(immutableInputs && (partitionedRows(child, owner, facts) ||
                                (block && retainsOwnerSlice(child, owner, facts))))))
        break;
      auto range = child.getDomain().getDefiningOp<Range>();
      if (!range || domainLiteral(range.getLo()) != 0 ||
          !range.getHi().getDefiningOp<Constant>() ||
          domainLiteral(range.getStep()) != 1)
        break;
      owner.parallel.push_back(child);
    }
    for (Forall loop : owner.parallel) {
      auto range = loop.getDomain().getDefiningOp<Range>();
      if (!range) {
        root.emitError("requires an iteration domain");
        return failure();
      }
      if (owner.partition && owner.partition->loop == loop.getOperation()) {
        owner.axes.push_back(owner.partition->axis);
        continue;
      }
      auto axis = findOwnerAxis(fn, root, loop, range, facts);
      if (!axis)
        break;
      owner.axes.push_back(*axis);
    }
    // If an inner parallel range covers a proper subset of a view, it
    // need not have a matching ABI dimension. Retain the proven outer
    // coordinates and project the remainder as local loops. The original
    // scatter contract covers all publications in the nested domain.
    if (!owner.axes.empty() && owner.axes.size() < owner.parallel.size() &&
        !owner.partition && owner.slicePublications.empty() &&
        independentScatters(root, fn, facts)) {
      owner.parallel.resize(owner.axes.size());
      return owner;
    }
    if (owner.axes.size() == owner.parallel.size()) {
      if (!owner.partition)
        addPublicationAxes(owner, fn, block, facts);
      return owner;
    }
    owner.partition.reset();
    owner.axes.clear();
    owner.slicePublications.clear();
  }

  // Execute effects in source order on owner zero. The smallest known
  // nonempty view dimension supplies the launch domain.
  int64_t best = INT64_MAX;
  owner.serial = true;
  for (Value arg : fn.getArguments())
    if (auto mem = dyn_cast<MemRefType>(arg.getType()))
      for (int64_t axis = 0; axis < mem.getRank(); ++axis)
        if (auto n = boundExtent(arg, axis, facts); n && *n > 0 && *n < best) {
          best = *n;
          owner.axes.assign(1, {arg, axis});
        }
  if (owner.axes.empty()) {
    fn.emitError("missing nonempty execution axis for sequential owners");
    return failure();
  }
  return owner;
}

} // namespace intentdsl::kir
