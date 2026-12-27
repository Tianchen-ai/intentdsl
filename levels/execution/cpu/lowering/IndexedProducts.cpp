#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/PanelChain.h"
#include "intentdsl/levels/structured/shared/ir/PanelSolve.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using Shape = shared::PanelChain::Shape;
constexpr auto row = shared::PanelChain::Row,
               member = shared::PanelChain::Member;
StringRef name(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef{};
}
StringRef opcode(Operation *op) {
  if (name(op) != "kir.map")
    return {};
  return op->getAttrOfType<StringAttr>("opcode").getValue();
}
Operation *producer(Value v, StringRef kind) {
  auto *op = v ? v.getDefiningOp() : nullptr;
  return name(op) == kind ? op : nullptr;
}
Operation *map(Value v, StringRef code) {
  auto *op = v ? v.getDefiningOp() : nullptr;
  return opcode(op) == code ? op : nullptr;
}
Value arg(Operation *op, unsigned i = 0) {
  return op && i < op->getNumOperands() ? op->getOperand(i) : Value{};
}
Value vectorOf(Value x, StringRef layout) {
  auto *s = producer(x, "kir.slice");
  return s && s->getAttrOfType<StringAttr>("layout") == layout ? arg(s)
                                                               : Value{};
}
struct Plan {
  func::FuncOp fn;
  // The last parallel axis owns a group of rows. The middle parallel
  // axis may collide through indexed writes, and must be serialized.
  int64_t batches = 0, steps = 0, groups = 0, rows = 0, columns = 0;
  int64_t keys = 0, count = 0, tile = 0;
  Value ids, dense, scatter, product, update, predicate;
  // A cyclic projection is possible only for a pointwise indexed result
  // whose invalid arm is a literal +0 and a proven in-range fallback row.
  Value contribution;
  llvm::MapVector<Value, Shape> shapes;
  DenseSet<Value> stored;
  DenseMap<Value, int64_t> padded;
  DenseMap<Value, Value> duplicate;
  Shape block(Value v) const { return shapes.lookup(v).tile(rows, tile); }
};
struct Analyze {
  const CallFacts &facts;
  Plan p;
  Value batch, time, group, safe;
  DenseSet<int64_t> reads, writes;
  DenseMap<Value, Value> transpose;
  explicit Analyze(const CallFacts &facts) : facts(facts) {}
  std::optional<int64_t> number(Value v) {
    if (!v)
      return {};
    if (auto n = shared::panel::integer(v, facts))
      return n;
    auto *op = v.getDefiningOp();
    auto code = opcode(op);
    if (code != "floordiv" && code != "rem" && code != "eq" && code != "le" &&
        code != "bit_and")
      return {};
    auto a = number(arg(op)), b = number(arg(op, 1));
    if (!a || !b)
      return {};
    if (code == "eq")
      return *a == *b;
    if (code == "le")
      return *a <= *b;
    if (code == "bit_and")
      return *a & *b;
    if (*a < 0 || *b <= 0)
      return {};
    return code == "rem" ? *a % *b : *a / *b;
  }
  bool global(Value v) {
    auto a = dyn_cast<BlockArgument>(v);
    return a && a.getOwner() == &p.fn.front();
  }
  bool base(Value v, ArrayRef<int64_t> dims, bool write = false) {
    if (!global(v))
      return false;
    auto t = dyn_cast<MemRefType>(v.getType());
    if (!t || !t.hasStaticShape() || t.getShape() != dims)
      return false;
    auto *a =
        facts.arguments[cast<BlockArgument>(v).getArgNumber()].getAsObject();
    if (!a)
      return false;
    auto *shape = a->getArray("shape"), *strides = a->getArray("strides");
    auto id = a->getInteger("alias_group");
    if (!shape || !strides || shape->size() != dims.size() ||
        strides->size() != dims.size() || !id || *id < 0)
      return false;
    int64_t pitch = 1;
    for (size_t i = dims.size(); i-- > 0;) {
      if (dims[i] <= 0 || dims[i] > INT32_MAX ||
          (*shape)[i].getAsInteger() != dims[i] ||
          (*strides)[i].getAsInteger() != pitch ||
          __builtin_mul_overflow(pitch, dims[i], &pitch))
        return false;
    }
    if (write)
      return writes.insert(*id).second;
    reads.insert(*id);
    return true;
  }
  bool coord(Value v, Value iv) {
    return v && shared::panel::coord(v, iv, facts);
  }
  bool ramp(Value v, int64_t n) {
    auto *d = producer(arg(producer(v, "kir.indices")), "kir.domain");
    return d && number(arg(d)) == 0 && number(arg(d, 1)) == n &&
           number(arg(d, 2)) == 1;
  }
  bool start(Value v) {
    auto *x = map(v, "mul");
    return x && arg(x) == group && number(arg(x, 1)) == p.rows;
  }
  bool range(Value x) {
    auto *d = producer(x, "kir.slice_domain");
    if (!d || d->getAttrOfType<StringAttr>("bounds") != "lu" ||
        number(arg(d)) != p.groups * p.rows || !start(arg(d, 1)))
      return false;
    auto *end = map(arg(d, 2), "mul");
    auto *next = map(arg(end), "add");
    return end && number(arg(end, 1)) == p.rows && next && arg(next) == group &&
           number(arg(next, 1)) == 1;
  }
  bool grouped(Operation *op, bool store, bool scalar) {
    auto layout = op->getAttrOfType<StringAttr>("layout");
    unsigned first = store ? 2 : 1;
    if (layout != (scalar ? "iidn" : "iida") ||
        op->getNumOperands() != first + 3 || !coord(arg(op, first), batch) ||
        !coord(arg(op, first + 1), time) || !range(arg(op, first + 2)))
      return false;
    if (scalar)
      return base(arg(op), {p.batches, p.steps, p.groups * p.rows}) &&
             getElementTypeOrSelf(arg(op)).isF32();
    return base(arg(op), {p.batches, p.steps, p.groups * p.rows, p.columns},
                store) &&
           getElementTypeOrSelf(arg(op)).isBF16();
  }
  bool bounds(Value pred, Value id, unsigned &known) {
    if (auto *both = map(pred, "bit_and"))
      return bounds(arg(both), id, known) && bounds(arg(both, 1), id, known);
    auto *op = pred.getDefiningOp();
    if (arg(op) != id)
      return false;
    auto tag = opcode(op);
    if (tag == "ge" && number(arg(op, 1)) == 0)
      known |= 1;
    else if (tag == "lt" && number(arg(op, 1)) == p.keys)
      known |= 2;
    else if (tag != "le" || arg(op, 1) != time)
      return false;
    return true;
  }
  bool address(Operation *op) {
    auto *pack = producer(arg(op, 1), "kir.pack");
    if (!pack || pack->getNumOperands() != 4 || !coord(arg(pack), batch) ||
        !coord(arg(pack, 2), group) ||
        !ramp(vectorOf(arg(pack, 3), "na"), p.columns))
      return false;
    auto indices = vectorOf(arg(pack, 1), "an");
    if (safe)
      return safe == indices;
    safe = indices;
    auto *select = map(safe, "select");
    if (!select || number(arg(select, 2)) != 0)
      return false;
    p.predicate = arg(select);
    auto id = arg(select, 1);
    unsigned known = 0;
    if (!bounds(p.predicate, id, known) || known != 3 ||
        !getElementTypeOrSelf(id).isIndex())
      return false;
    auto *read = producer(arg(map(id, "cast")), "kir.view_load");
    if (!read || read->getAttrOfType<StringAttr>("layout") != "iiia" ||
        !coord(arg(read, 1), batch) || !coord(arg(read, 2), time) ||
        !coord(arg(read, 3), group))
      return false;
    p.ids = arg(read);
    auto t = cast<MemRefType>(p.ids.getType());
    if (t.getRank() != 4 || !t.getElementType().isSignlessInteger(32))
      return false;
    p.count = t.getDimSize(3);
    return base(p.ids, {p.batches, p.steps, p.groups, p.count});
  }
  bool gather(Operation *op, Shape &shape) {
    auto *pack = producer(arg(op, 1), "kir.pack");
    auto baseValue = arg(op);
    auto t = cast<MemRefType>(baseValue.getType());
    if (t.getRank() != 4 || !t.getElementType().isBF16() || !pack ||
        pack->getNumOperands() != 4)
      return false;
    auto mask = arg(op, 2);
    if (auto *constant = producer(mask, "kir.constant")) {
      auto valid = constant->getAttrOfType<IntegerAttr>("value");
      shape = {member, p.columns};
      return valid && valid.getValue().isOne() && address(op) &&
             base(baseValue, {p.batches, p.keys, p.groups, p.columns});
    }
    auto n = t.getDimSize(3);
    auto *cmp = map(mask, "lt");
    auto *sum = map(vectorOf(arg(pack, 2), "an"), "add");
    auto *zero = producer(arg(map(arg(op, 3), "cast")), "kir.constant");
    auto attr = zero ? zero->getAttrOfType<FloatAttr>("value") : FloatAttr{};
    if (!attr || !attr.getValue().isPosZero() || n > p.columns ||
        !base(baseValue, {p.batches, p.steps, p.groups * p.rows, n}) ||
        !coord(arg(pack), batch) || !coord(arg(pack, 1), time) ||
        !start(arg(sum)) || !ramp(arg(sum, 1), p.rows) ||
        !ramp(vectorOf(arg(pack, 3), "na"), p.columns) || !cmp ||
        !ramp(vectorOf(arg(cmp), "na"), p.columns) || number(arg(cmp, 1)) != n)
      return false;
    p.padded[op->getResult(0)] = n;
    shape = {row, p.columns};
    return true;
  }
  bool visit(Value v) {
    if (p.shapes.count(v))
      return true;
    if (global(v))
      return v.getType().isF32();
    auto *op = v.getDefiningOp();
    if (!op || op->getNumRegions() || op->getNumResults() != 1 ||
        op->hasAttr("saturate") || op->hasAttr("denormal-fp-math") ||
        kir::getFastMathFlags(op) != arith::FastMathFlags::none)
      return false;
    auto k = name(op), tag = opcode(op);
    auto ty = getElementTypeOrSelf(v);
    Shape s{};
    auto input = [&](unsigned i) { return p.shapes.lookup(arg(op, i)); };
    if (k == "kir.view_load") {
      bool scalar = op->getAttrOfType<StringAttr>("layout") == "iidn";
      if (!grouped(op, false, scalar))
        return false;
      s = {row, scalar ? 0 : p.columns};
    } else if (k == "kir.gather") {
      if (!gather(op, s))
        return false;
    } else if (k == "kir.constant") {
      if (!v.getType().isF32())
        return false;
    } else if (k == "kir.slice") {
      if (arg(op) != p.predicate)
        return false;
      auto layout = op->getAttrOfType<StringAttr>("layout");
      if (layout == "an")
        s = {member, 0};
      else if (layout == "na")
        s = {0, member};
      else
        return false;
    } else if (k == "kir.transpose") {
      auto perm = op->getAttrOfType<DenseI64ArrayAttr>("axes");
      if (!perm || perm.asArrayRef() != ArrayRef<int64_t>{1, 0} ||
          !visit(arg(op)))
        return false;
      s = {input(0).n, input(0).m};
      if (!s.m || !s.n)
        return false;
      auto [it, fresh] = transpose.try_emplace(arg(op), v);
      if (!fresh)
        p.duplicate[v] = it->second;
    } else if (k == "kir.tensor_contract") {
      auto a = op->getAttrOfType<DenseI64ArrayAttr>("axes_lhs");
      auto c = op->getAttrOfType<DenseI64ArrayAttr>("axes_rhs");
      if (op->getNumOperands() != 2 || !a || !c ||
          a.asArrayRef() != ArrayRef<int64_t>{1} ||
          c.asArrayRef() != ArrayRef<int64_t>{0} || !ty.isF32())
        return false;
      for (auto x : op->getOperands()) {
        if (!getElementTypeOrSelf(x).isBF16() || !visit(x))
          return false;
        p.stored.insert(p.duplicate.contains(x) ? p.duplicate.lookup(x) : x);
      }
      auto x = input(0), y = input(1);
      if (!x.m || !x.n || x.n != y.m || !y.n)
        return false;
      s = {x.m, y.n};
      // A reduction over the strip-mined axis is a continuation of the
      // original K-loop. Only a final dense product can observe its result.
      if (v == p.product) {
        if (x.n != member || !v.hasOneUse())
          return false;
      } else if (x.n == member || (s.m != member && s.n != member))
        return false;
      p.stored.insert(v);
    } else if (k == "kir.map") {
      if (tag == "cast") {
        if (!ty.isBF16() || !getElementTypeOrSelf(arg(op)).isF32())
          return false;
      } else if (!ty.isF32() || (tag != "select" && tag != "add" &&
                                 tag != "sub" && tag != "mul" && tag != "exp2"))
        return false;
      for (auto x : op->getOperands()) {
        if (!visit(x))
          return false;
        auto a = p.shapes.lookup(x);
        if ((s.m && a.m && s.m != a.m) || (s.n && a.n && s.n != a.n))
          return false;
        if (a.m)
          s.m = a.m;
        if (a.n)
          s.n = a.n;
      }
      if (!v.hasOneUse() && s.m && s.n)
        p.stored.insert(v);
    } else
      return false;
    p.shapes[v] = s;
    return true;
  }
  bool run(func::FuncOp fn, const RowMachine &machine) {
    p.fn = fn;
    if (!fn->hasAttr("kir.structured") ||
        facts.arguments.size() != fn.getNumArguments())
      return false;
    auto *scope = &fn.front();
    auto descend = [&](Value &iv, int64_t &count) {
      Operation *loop = nullptr;
      for (auto &op : scope->without_terminator()) {
        if (name(&op) == "kir.forall") {
          if (loop)
            return false;
          loop = &op;
        } else if (name(&op) == "kir.require") {
          if (number(arg(&op)) != 1)
            return false;
        } else if (!isMemoryEffectFree(&op) || op.getNumRegions())
          return false;
      }
      auto *domain = producer(arg(loop), "kir.domain");
      if (!domain || number(arg(domain)) != 0 || number(arg(domain, 2)) != 1)
        return false;
      count = number(arg(domain, 1)).value_or(0);
      if (count <= 0 || count > INT32_MAX)
        return false;
      scope = &loop->getRegion(0).front();
      iv = scope->getArgument(0);
      return true;
    };
    if (!descend(batch, p.batches) || !descend(time, p.steps) ||
        !descend(group, p.groups))
      return false;
    Operation *dense = nullptr, *scatter = nullptr;
    for (auto &op : scope->without_terminator()) {
      auto k = name(&op);
      if (k == "kir.view_store") {
        if (dense)
          return false;
        dense = &op;
      } else if (k == "kir.atomic.rmw") {
        if (scatter || !op.use_empty() ||
            op.getAttrOfType<StringAttr>("mode") != "add" ||
            op.getAttrOfType<StringAttr>("ordering") != "relaxed")
          return false;
        scatter = &op;
      } else if (k != "kir.view_load" && k != "kir.gather" &&
                 (!isMemoryEffectFree(&op) || op.getNumRegions()))
        return false;
    }
    if (!dense || !scatter)
      return false;
    p.dense = arg(dense);
    p.scatter = arg(scatter);
    auto t = cast<MemRefType>(p.dense.getType()),
         u = cast<MemRefType>(p.scatter.getType());
    if (t.getRank() != 4 || u.getRank() != 4 || !t.hasStaticShape() ||
        !u.hasStaticShape() || t.getDimSize(2) % p.groups ||
        !u.getElementType().isF32())
      return false;
    p.rows = t.getDimSize(2) / p.groups;
    p.columns = t.getDimSize(3);
    p.keys = u.getDimSize(1);
    if (p.rows > 4096 || p.columns > 4096 || !grouped(dense, true, false) ||
        !base(p.scatter, {p.batches, p.keys, p.groups, p.columns}, true) ||
        !address(scatter))
      return false;
    auto *castOut = map(arg(dense, 1), "cast");
    if (!castOut || castOut->hasAttr("saturate"))
      return false;
    p.product = arg(castOut);
    p.update = arg(scatter, 2);
    if (!producer(p.product, "kir.tensor_contract") || !visit(p.product) ||
        !visit(p.update) ||
        p.shapes.lookup(p.product) != Shape{row, p.columns} ||
        p.shapes.lookup(p.update) != Shape{member, p.columns} ||
        llvm::any_of(writes, [&](auto id) { return reads.contains(id); }))
      return false;
    if (llvm::any_of(p.scatter.getUsers(), [&](Operation *u) {
          return u != scatter &&
                 (name(u) == "kir.view_load" || name(u) == "kir.gather" ||
                  !isMemoryEffectFree(u));
        }))
      return false;
    int64_t limit = machine.ownerStackBytes ? machine.ownerStackBytes : 1 << 20;
    for (p.tile = std::min<int64_t>(32, p.count); p.tile > 0; --p.tile) {
      if (p.count % p.tile)
        continue;
      int64_t bytes = 0;
      for (auto v : p.stored) {
        auto s = p.block(v);
        bytes += 4 * s.m * s.n;
      }
      if (bytes > limit)
        continue;
      auto *select = map(p.update, "select");
      auto *z = producer(arg(select, 2), "kir.constant");
      auto attr = z ? z->getAttrOfType<FloatAttr>("value") : FloatAttr{};
      if (p.batches == 1 && p.groups == 1 && machine.workers > 1 &&
          p.rows >= machine.workers && llvm::isPowerOf2_64(p.rows) &&
          p.steps % p.rows == 0 && p.count >= (p.tile * p.rows) / 2 &&
          bytes + p.tile * 4 <= limit &&
          vectorOf(arg(select), "an") == p.predicate && attr &&
          attr.getValue().isPosZero())
        p.contribution = arg(select, 1);
      return true;
    }
    return false;
  }
};
// Exclusive ownership of (batch, group) includes every possible target
// of the index vector. Thus the relaxed add can be serialized, including
// repeated keys. Use the original time-major, then member-major order.
// Dense coordinates and the input positions retain their own axes.
struct Owner {
  Plan &p;
  OpBuilder b;
  Location loc;
  DenseMap<Value, Value> buffers;
  Value zero, batch, group, time, first, start, partition, indices, active;
  Value updateRow, updateBase;
  explicit Owner(Plan &p)
      : p(p), b(&p.fn.front().front()), loc(p.fn.getLoc()) {}
  Value idx(int64_t i) { return b.create<arith::ConstantIndexOp>(loc, i); }
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value mul(Value a, int64_t n) {
    return b.create<arith::MulIOp>(loc, a, idx(n));
  }
  Value local(Value v) {
    if (auto x = p.duplicate.lookup(v))
      v = x;
    return buffers.lookup(v);
  }
  Value offset(Value i, Value j, int64_t n) { return add(mul(i, n), j); }
  void put(Value v, Value at, Value data) {
    b.create<memref::StoreOp>(loc, data, local(v), ValueRange{at});
  }
  Value bf16(Value x) {
    return b.create<arith::TruncFOp>(loc, b.getBF16Type(), x);
  }
  Value widen(Value x) {
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), x);
  }
  void loop(int64_t n, llvm::function_ref<void(Value)> emit,
            bool lanes = false) {
    auto l = b.create<scf::ForOp>(loc, idx(0), idx(n), idx(1));
    if (lanes)
      l->setAttr("cpu.carry_columns", b.getUnitAttr());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(l.getBody());
    emit(l.getInductionVar());
  }
  Value guard(Value expr, Value id) {
    auto *op = expr.getDefiningOp();
    auto tag = opcode(op);
    if (tag == "bit_and") {
      auto a = guard(arg(op), id), c = guard(arg(op, 1), id);
      return b.create<arith::AndIOp>(loc, a, c);
    }
    if (tag == "ge")
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, id,
                                     idx(0));
    if (tag == "lt")
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, id,
                                     idx(p.keys));
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, id, time);
  }
  Value keyed(Value key) {
    // Express a selected row as owner + owners * q. The owner verifier
    // can recover the writer of each output through the same residue.
    auto q = b.create<arith::DivUIOp>(loc, key, idx(p.rows));
    return add(partition, mul(q, p.rows));
  }
  std::pair<Value, Value> address(Value i) {
    if (active) {
      auto inRange =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, i, active);
      auto at = b.create<arith::SelectOp>(loc, inRange, i, idx(0));
      Value packed = b.create<memref::LoadOp>(loc, indices, ValueRange{at});
      Value key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), packed);
      return {keyed(key), inRange};
    }
    Value x = b.create<memref::LoadOp>(
        loc, p.ids, ValueRange{batch, time, group, add(first, i)});
    Value id = b.create<arith::IndexCastOp>(loc, b.getIndexType(), x);
    Value valid = guard(p.predicate, id);
    return {b.create<arith::SelectOp>(loc, valid, id, idx(0)), valid};
  }
  Value point(Value v, Value i, Value j, Value dst = {}) {
    if (isa<BlockArgument>(v))
      return v;
    if (auto slot = local(v); slot && v != dst) {
      Value at = i == updateRow && p.block(v).n == p.columns
                     ? add(updateBase, j)
                     : offset(i, j, p.block(v).n);
      return b.create<memref::LoadOp>(loc, slot, ValueRange{at});
    }
    auto *op = v.getDefiningOp();
    auto k = name(op), tag = opcode(op);
    if (k == "kir.constant")
      return b.create<arith::ConstantOp>(loc,
                                         op->getAttrOfType<TypedAttr>("value"));
    auto s = p.shapes.lookup(v);
    if (k == "kir.view_load") {
      SmallVector<Value> at{batch, time, add(start, i)};
      if (s.n)
        at.push_back(j);
      Value a = b.create<memref::LoadOp>(loc, arg(op), at);
      return s.n ? widen(a) : a;
    }
    if (k == "kir.gather") {
      if (auto width = p.padded.lookup(v)) {
        Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, j,
                                              idx(width));
        auto col = b.create<arith::SelectOp>(loc, valid, j, idx(0));
        auto x = b.create<memref::LoadOp>(
            loc, arg(op), ValueRange{batch, time, add(start, i), col});
        return b.create<arith::SelectOp>(loc, valid, widen(x), zero);
      }
      auto [key, valid] = address(i);
      return widen(b.create<memref::LoadOp>(loc, arg(op),
                                            ValueRange{batch, key, group, j}));
    }
    if (k == "kir.slice")
      return address(s.m ? i : j).second;
    if (k == "kir.transpose")
      return point(arg(op), j, i, dst);
    auto get = [&](unsigned n) { return point(arg(op, n), i, j, dst); };
    auto a = get(0);
    if (tag == "cast")
      return widen(bf16(a));
    if (tag == "exp2")
      return b.create<math::Exp2Op>(loc, a);
    auto c = get(1);
    if (tag == "select")
      return b.create<arith::SelectOp>(loc, a, c, get(2));
    if (tag == "mul")
      return b.create<arith::MulFOp>(loc, a, c);
    if (tag == "sub")
      return b.create<arith::SubFOp>(loc, a, c);
    return b.create<arith::AddFOp>(loc, a, c);
  }
  void materialize(Value v) {
    auto [m, n] = p.block(v);
    auto *op = v.getDefiningOp();
    if (name(op) == "kir.tensor_contract") {
      auto x = arg(op), y = arg(op, 1);
      b.create<PanelMatmul>(loc, local(x), local(y), local(v), m, n,
                            p.block(x).n, false, false, v == p.product);
      return;
    }
    loop(m, [&](Value i) {
      auto base = mul(i, n);
      loop(n, [&](Value j) { put(v, add(base, j), point(v, i, j, v)); }, true);
    });
  }
  // The two outputs can request overlapping subgraphs. Emit just the
  // dependencies of each consumer in their common producer order.
  using Needed = DenseSet<Value>;
  void collect(Value v, Needed &set) {
    if (auto shared = p.duplicate.lookup(v))
      v = shared;
    if (!p.shapes.count(v) || !set.insert(v).second)
      return;
    for (auto x : v.getDefiningOp()->getOperands())
      collect(x, set);
  }
  void prepare(const Needed &set, bool perPanel) {
    for (auto [v, s] : p.shapes) {
      bool varies = v == p.product || s.m == member || s.n == member;
      if (p.stored.contains(v) && set.contains(v) && varies == perPanel)
        materialize(v);
    }
  }
  void when(Value cond, llvm::function_ref<void()> emit) {
    auto branch = b.create<scf::IfOp>(loc, cond, false);
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPointToStart(branch.thenBlock());
    emit();
  }
  void scatterRow(Value key, Value v, Value i) {
    updateRow = i;
    if (i)
      updateBase = mul(i, p.columns);
    loop(
        p.columns,
        [&](Value j) {
          SmallVector<Value> at{batch, key, group, j};
          auto old = b.create<memref::LoadOp>(loc, p.scatter, at);
          auto next =
              b.create<arith::AddFOp>(loc, old, v ? point(v, i, j) : zero);
          b.create<memref::StoreOp>(loc, next, p.scatter, at);
        },
        true);
    updateRow = {};
  }
  void dense(const Needed &set, bool both) {
    prepare(set, false);
    loop(p.rows * p.columns, [&](Value a) { put(p.product, a, zero); }, true);
    loop(p.count / p.tile, [&](Value panel) {
      first = mul(panel, p.tile);
      prepare(set, true);
      if (both)
        loop(p.tile,
             [&](Value i) { scatterRow(address(i).first, p.update, i); });
    });
    loop(p.rows, [&](Value i) {
      auto output = add(start, i), base = mul(i, p.columns);
      loop(p.columns, [&](Value j) {
        Value x = b.create<memref::LoadOp>(loc, local(p.product),
                                           ValueRange{add(base, j)});
        b.create<memref::StoreOp>(loc, bf16(x), p.dense,
                                  ValueRange{batch, time, output, j});
      });
    });
  }
  // Stable compaction by destination row is legal because none of the
  // indexed contractions reduce over the compacted axis. For each output
  // address, (time, member) stays in exactly the original order. Invalid
  // entries apply +0 to the fallback row after draining earlier updates,
  // including when a previously stored value is negative zero.
  void indexed(const Needed &set) {
    prepare(set, false);
    first = idx(0);
    auto scan = b.create<scf::ForOp>(loc, first, idx(p.count + 1), idx(1),
                                     ValueRange{first});
    b.setInsertionPointToStart(scan.getBody());
    auto n = scan.getRegionIterArgs()[0];
    auto i = scan.getInductionVar();
    auto done =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, i, idx(p.count));
    auto [key, ok] = address(b.create<arith::SelectOp>(loc, done, first, i));
    auto target = b.create<arith::RemUIOp>(loc, key, idx(p.rows));
    Value same = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, target,
                                         partition);
    Value actual = b.create<arith::AndIOp>(
        loc, same,
        b.create<arith::XOrIOp>(loc, done,
                                b.create<arith::ConstantIntOp>(loc, 1, 1)));
    Value take = b.create<arith::AndIOp>(loc, actual, ok);
    Value invalid = b.create<arith::XOrIOp>(loc, actual, take);
    when(take, [&] {
      auto stored = b.create<arith::IndexCastOp>(loc, b.getI32Type(), key);
      b.create<memref::StoreOp>(loc, stored, indices, ValueRange{n});
    });
    Value size = b.create<arith::SelectOp>(loc, take, add(n, idx(1)), n);
    Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size,
                                         idx(p.tile));
    Value drain = b.create<arith::OrIOp>(
        loc, full, b.create<arith::OrIOp>(loc, done, invalid));
    Value any =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, size, first);
    when(b.create<arith::AndIOp>(loc, drain, any), [&] {
      active = size;
      prepare(set, true);
      loop(p.tile, [&](Value j) {
        auto [id, live] = address(j);
        when(live, [&] { scatterRow(id, p.contribution, j); });
      });
      active = {};
    });
    when(invalid, [&] { scatterRow(keyed(key), {}, {}); });
    auto next = b.create<arith::SelectOp>(loc, drain, first, size);
    b.create<scf::YieldOp>(loc, next.getResult());
    b.setInsertionPointAfter(scan);
  }
  void run() {
    auto fn = p.fn;
    bool split = bool(p.contribution);
    Value domain = split ? p.dense : p.scatter;
    fn->setAttr(
        "kir.domain_arg",
        b.getI64IntegerAttr(cast<BlockArgument>(domain).getArgNumber()));
    SmallVector<int64_t> axes =
        split ? SmallVector<int64_t>{2} : SmallVector<int64_t>{0, 2};
    auto space = b.create<OrderedOwnerSpace>(
        loc, SmallVector<Value>(axes.size(), domain), axes);
    space->setAttr("cpu.resident_columns", b.getI64IntegerAttr(p.columns));
    auto &body = space.getBody().emplaceBlock();
    for (size_t i = 0; i < axes.size(); i++)
      body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    for (auto [v, s] : p.shapes)
      if (p.stored.contains(v)) {
        auto [m, n] = p.block(v);
        buffers[v] = b.create<memref::AllocaOp>(
            loc, MemRefType::get({m * n}, b.getF32Type()));
      }
    zero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    Needed values;
    collect(p.product, values);
    if (split) {
      indices = b.create<memref::AllocaOp>(
          loc, MemRefType::get({p.tile}, b.getI32Type()));
      batch = group = start = idx(0);
      partition = body.getArgument(0);
      loop(p.steps / p.rows, [&](Value i) {
        time = add(partition, mul(i, p.rows));
        dense(values, false);
      });
      values.clear();
      collect(p.contribution, values);
      loop(p.steps, [&](Value t) {
        time = t;
        indexed(values);
      });
    } else {
      batch = body.getArgument(0);
      group = body.getArgument(1);
      start = mul(group, p.rows);
      collect(p.update, values);
      loop(p.steps, [&](Value t) {
        time = t;
        dense(values, true);
      });
    }
    b.create<end>(loc);
    auto &entry = fn.front();
    while (entry.back().getPrevNode() != &entry.front())
      entry.back().getPrevNode()->erase();
    fn->removeAttr("kir.structured");
  }
};
} // namespace
bool formIndexedProducts(func::FuncOp fn, const CallFacts &facts,
                         const RowMachine &machine) {
  Analyze plan(facts);
  if (!plan.run(fn, machine))
    return false;
  Owner(plan.p).run();
  return true;
}
} // namespace intentdsl::cpu
