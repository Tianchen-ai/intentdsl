#include "OwnerAssembly.h"
#include "intentdsl/levels/algorithm/kir/ir/RecordDomain.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;
namespace intentdsl::kir {
FailureOr<RecordDomain> bindRecordDomain(func::FuncOp fn, Operation *expression,
                                         const CallFacts *facts) {
  auto reject = [&](StringRef message) -> FailureOr<RecordDomain> {
    expression->emitOpError(message);
    return failure();
  };
  if (!expression->hasOneUse() || expression->getBlock() != &fn.front())
    return reject("requires a whole-record publication");
  auto *store = *expression->getUsers().begin();
  if (!isa<view_store>(store) || store->getNumOperands() != 2 ||
      store->getOperand(1) != expression->getResult(0))
    return reject("expected a full output view");
  auto out = dyn_cast<BlockArgument>(store->getOperand(0));
  if (!out || out.getOwner() != &fn.front() || !facts)
    return reject("record operations need bound argument views");
  auto shape = [&](Value v) { return facts->shapeOf(v); };
  auto extent = [&](Value v, size_t dim) -> int64_t {
    auto *s = shape(v);
    return s && dim < s->size() ? (*s)[dim].getAsInteger().value_or(-1) : -1;
  };
  SmallVector<Value> sources;
  SmallVector<Operation *> erase;
  for (Value in : expression->getOperands()) {
    auto *load = in.getDefiningOp();
    if (!load || !isa<view_load>(load) || load->getNumOperands() != 1 ||
        !load->hasOneUse())
      return reject("expected complete records from one captured view");
    auto arg = dyn_cast<BlockArgument>(load->getOperand(0));
    if (!arg || arg.getOwner() != &fn.front() || arg == out)
      return reject("requires disjoint input and output views");
    sources.push_back(arg);
    erase.push_back(load);
  }
  erase.push_back(expression);
  erase.push_back(store);
  if (llvm::any_of(fn.front().without_terminator(), [&](Operation &op) {
        return !llvm::is_contained(erase, &op) && !isOpTriviallyDead(&op);
      }))
    return reject("independent publications require separate stages");

  bool dot = isa<kir::RecordDot>(expression);
  int64_t rank = cast<MemRefType>(out.getType()).getRank() - (dot ? 0 : 1);
  if (rank < 1 || rank > 2 || (dot && rank != 2))
    return reject("unsupported record projection rank");
  SmallVector<int64_t> axes;
  for (int64_t axis = 0; axis < rank; ++axis) {
    int64_t bound =
        dot ? extent(sources[1 - axis], 0) : extent(sources[0], axis);
    if (bound < 0 || extent(out, axis) != bound)
      return reject("bound input and output axes disagree");
    axes.push_back(axis);
  }
  if (dot && (extent(sources[0], 1) < 0 ||
              extent(sources[0], 1) != extent(sources[1], 1)))
    return reject("bound reduction axes disagree");
  auto recordWidth = [&](Value arg) {
    auto type = cast<MemRefType>(arg.getType());
    return extent(arg, type.getRank() - 1);
  };
  if (dot) {
    if (recordWidth(sources[0]) != Q4KRecord::bytes ||
        recordWidth(sources[1]) != Q8KRecord::bytes)
      return reject("expected complete Q4_K and Q8_K operands");
  } else {
    bool encode = isa<Q8KType>(cast<RecordTransform>(expression).getFormat());
    if (recordWidth(sources[0]) !=
            (encode ? Q4KRecord::elements : Q4KRecord::bytes) ||
        recordWidth(out) != (encode ? Q8KRecord::bytes : Q4KRecord::elements))
      return reject("bound view does not contain complete records");
  }
  int64_t groups = dot ? extent(sources[0], 1) : 0;
  return RecordDomain{out, std::move(sources), std::move(axes), groups};
}

void RecordDomain::finish(func::FuncOp fn, Operation *space) const {
  OpBuilder b(fn.getContext());
  while (fn.front().getTerminator()->getPrevNode() != space)
    fn.front().getTerminator()->getPrevNode()->erase();
  fn->removeAttr("kir.structured");
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(output.getArgNumber()));
  // Storage is byte-addressed. Preserve the public unsigned ABI while using
  // signless physical memory elements, just as other owner projections do.
  for (auto arg : fn.getArguments()) {
    auto type = dyn_cast<MemRefType>(arg.getType());
    if (type && type.getElementType().isUnsignedInteger(8))
      arg.setType(MemRefType::get(type.getShape(), b.getI8Type(),
                                  type.getLayout(), type.getMemorySpace()));
  }
  fn.setType(
      b.getFunctionType(fn.front().getArgumentTypes(), fn.getResultTypes()));
}

namespace {
// Expand only the local record algebra here. The ordinary owner schedule
// remains responsible for launch shape, tensor strides and disjoint writes.
struct RecordMath {
  OpBuilder &b;
  Location loc;
  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value i32(int64_t n) { return b.create<arith::ConstantIntOp>(loc, n, 32); }
  Value real(float x) {
    return b.create<arith::ConstantFloatOp>(loc, APFloat(x), b.getF32Type());
  }
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value mul(Value a, Value c) { return b.create<arith::MulIOp>(loc, a, c); }
  Value plus(Value a, int64_t n) { return add(a, index(n)); }
  Value shr(Value a, int64_t n) {
    return b.create<arith::ShRUIOp>(loc, a, i32(n));
  }
  Value shl(Value a, int64_t n) {
    return b.create<arith::ShLIOp>(loc, a, i32(n));
  }
  Value mask(Value a, int64_t m) {
    return b.create<arith::AndIOp>(loc, a, i32(m));
  }
  Value f32(Value n) {
    return b.create<arith::SIToFPOp>(loc, b.getF32Type(), n);
  }
  Value product(Value x, Value y) { return b.create<arith::MulFOp>(loc, x, y); }
  Value read(Value base, ValueRange outer, Value k) {
    SmallVector<Value> coords(outer);
    coords.push_back(k);
    return b.create<memref::LoadOp>(loc, base, coords);
  }
  Value byte(Value base, ValueRange outer, Value k) {
    return b.create<arith::ExtUIOp>(loc, b.getI32Type(), read(base, outer, k));
  }
  void writeByte(Value out, ValueRange outer, Value k, Value word) {
    SmallVector<Value> coords(outer);
    coords.push_back(k);
    b.create<memref::StoreOp>(
        loc, b.create<arith::TruncIOp>(loc, b.getI8Type(), word), out, coords);
  }
  Value word(Value data, ValueRange outer, Value offset) {
    return b.create<arith::OrIOp>(loc, byte(data, outer, offset),
                                  shl(byte(data, outer, plus(offset, 1)), 8));
  }
  Value half(Value data, ValueRange outer, int64_t off) {
    Value bits = b.create<arith::TruncIOp>(loc, b.getI16Type(),
                                           word(data, outer, index(off)));
    Value val = b.create<arith::BitcastOp>(loc, b.getF16Type(), bits);
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), val);
  }

  void encode(Value data, Value out, ValueRange ids, bool negative) {
    Value zero = real(0);
    Value peak =
        b.create<scf::ForOp>(
             loc, index(0), index(256), index(1), ValueRange{zero},
             [&](OpBuilder &body, Location l, Value k, ValueRange acc) {
               RecordMath at{body, l};
               Value x = at.read(data, ids, k);
               Value mag = body.create<math::AbsFOp>(l, x);
               Value best = body.create<math::AbsFOp>(l, acc.front());
               Value take = body.create<arith::CmpFOp>(
                   l, arith::CmpFPredicate::OGT, mag, best);
               if (negative) {
                 Value tie = body.create<arith::CmpFOp>(
                     l, arith::CmpFPredicate::OEQ, mag, best);
                 Value smaller = body.create<arith::CmpFOp>(
                     l, arith::CmpFPredicate::OLT, x, acc.front());
                 take = body.create<arith::OrIOp>(
                     l, take, body.create<arith::AndIOp>(l, tie, smaller));
               }
               Value chosen =
                   body.create<arith::SelectOp>(l, take, x, acc.front());
               body.create<scf::YieldOp>(l, chosen);
             })
            .getResult(0);
    Value empty =
        b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, peak, zero);
    Value safe = b.create<arith::SelectOp>(loc, empty, real(1), peak);
    Value inv = b.create<arith::DivFOp>(loc, real(-127), safe);
    Value qscale = b.create<arith::SelectOp>(
        loc, empty, zero, b.create<arith::DivFOp>(loc, real(1), inv));
    Value bits = b.create<arith::BitcastOp>(loc, b.getI32Type(), qscale);
    for (int i = 0; i < 4; ++i)
      writeByte(out, ids, index(i), shr(bits, 8 * i));
    b.create<scf::ForOp>(
        loc, index(0), index(16), index(1), ValueRange{},
        [&](OpBuilder &body, Location l, Value group, ValueRange) {
          RecordMath at{body, l};
          Value first = at.mul(group, at.index(16));
          Value sum =
              body.create<scf::ForOp>(
                      l, first, at.plus(first, 16), at.index(1),
                      ValueRange{at.i32(0)},
                      [&](OpBuilder &inner, Location il, Value k,
                          ValueRange running) {
                        RecordMath step{inner, il};
                        Value v = step.product(step.read(data, ids, k), inv);
                        Value code = inner.create<arith::FPToSIOp>(
                            il, inner.getI32Type(),
                            inner.create<math::RoundEvenOp>(il, v));
                        code = inner.create<arith::MinSIOp>(il, code,
                                                            step.i32(127));
                        code = inner.create<arith::MaxSIOp>(il, code,
                                                            step.i32(-128));
                        step.writeByte(out, ids, step.plus(k, 4), code);
                        inner.create<scf::YieldOp>(
                            il, step.add(running.front(), code));
                      })
                  .getResult(0);
          Value field = at.plus(at.mul(group, at.index(2)), 260);
          at.writeByte(out, ids, field, sum);
          at.writeByte(out, ids, at.plus(field, 1), at.shr(sum, 8));
          body.create<scf::YieldOp>(l);
        });
  }

  Value factor(Value w, ValueRange ids, Value block, bool minimum) {
    Value slot = b.create<arith::RemUIOp>(loc, block, index(4));
    Value head = byte(w, ids, plus(slot, minimum ? 8 : 4));
    Value tail = byte(w, ids, plus(slot, 12));
    Value nibble = minimum ? shr(tail, 4) : mask(tail, 15);
    Value high = b.create<arith::OrIOp>(loc, shl(shr(head, 6), 4), nibble);
    Value low = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, block,
                                        index(4));
    return b.create<arith::SelectOp>(loc, low, mask(head, 63), high);
  }

  Value nibble(Value w, ValueRange ids, Value block, Value col) {
    Value pair = b.create<arith::DivUIOp>(loc, block, index(2));
    Value first = plus(mul(pair, index(32)), 16);
    Value packed = byte(w, ids, add(first, col));
    Value parity = b.create<arith::RemUIOp>(loc, block, index(2));
    Value high = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, parity,
                                         index(0));
    return b.create<arith::SelectOp>(loc, high, shr(packed, 4),
                                     mask(packed, 15));
  }

  void decode(Value w, Value out, ValueRange ids) {
    Value d = half(w, ids, 0), dmin = half(w, ids, 2);
    b.create<scf::ForOp>(
        loc, index(0), index(8), index(1), ValueRange{},
        [&](OpBuilder &body, Location l, Value block, ValueRange) {
          RecordMath at{body, l};
          Value scale = at.product(d, at.f32(at.factor(w, ids, block, false)));
          Value bias = at.product(dmin, at.f32(at.factor(w, ids, block, true)));
          Value first = at.mul(block, at.index(32));
          body.create<scf::ForOp>(
              l, at.index(0), at.index(32), at.index(1), ValueRange{},
              [&](OpBuilder &inner, Location il, Value col, ValueRange) {
                RecordMath step{inner, il};
                Value code = step.nibble(w, ids, block, col);
                Value v = inner.create<arith::SubFOp>(
                    il, step.product(scale, step.f32(code)), bias);
                SmallVector<Value> pos(ids);
                pos.push_back(step.add(first, col));
                inner.create<memref::StoreOp>(il, v, out, pos);
                inner.create<scf::YieldOp>(il);
              });
          body.create<scf::YieldOp>(l);
        });
  }

  Value dot(Value w, Value x, Value m, Value n, Value g) {
    SmallVector<Value> lhs{n, g}, rhs{m, g};
    Value header = b.create<arith::OrIOp>(loc, word(x, rhs, index(0)),
                                          shl(word(x, rhs, index(2)), 16));
    Value scale = b.create<arith::BitcastOp>(loc, b.getF32Type(), header);
    Value zero = i32(0);
    auto sums = b.create<scf::ForOp>(
        loc, index(0), index(8), index(1), ValueRange{zero, zero},
        [&](OpBuilder &body, Location l, Value block, ValueRange carry) {
          RecordMath at{body, l};
          Value a = at.factor(w, lhs, block, false),
                bmin = at.factor(w, lhs, block, true);
          Value offset = at.plus(at.mul(block, at.index(4)), 260);
          auto signedSum = [&](Value pos) -> Value {
            Value v = body.create<arith::TruncIOp>(l, body.getI16Type(),
                                                   at.word(x, rhs, pos));
            return body.create<arith::ExtSIOp>(l, body.getI32Type(), v);
          };
          Value correction =
              at.add(signedSum(offset), signedSum(at.plus(offset, 2)));
          Value start = at.plus(at.mul(block, at.index(32)), 4);
          Value subtotal =
              body.create<scf::ForOp>(
                      l, at.index(0), at.index(32), at.index(1),
                      ValueRange{zero},
                      [&](OpBuilder &inner, Location il, Value col,
                          ValueRange acc) {
                        RecordMath step{inner, il};
                        Value wl = step.nibble(w, lhs, block, col);
                        Value xr = inner.create<arith::ExtSIOp>(
                            il, inner.getI32Type(),
                            step.read(x, rhs, step.add(start, col)));
                        inner.create<scf::YieldOp>(
                            il, step.add(acc.front(), step.mul(wl, xr)));
                      })
                  .getResult(0);
          body.create<scf::YieldOp>(
              l, ValueRange{at.add(carry[0], at.mul(subtotal, a)),
                            at.add(carry[1], at.mul(correction, bmin))});
        });
    Value pos = product(half(w, lhs, 0), f32(sums.getResult(0)));
    Value neg = product(half(w, lhs, 2), f32(sums.getResult(1)));
    return product(scale, b.create<arith::SubFOp>(loc, pos, neg));
  }
};
} // namespace

LogicalResult expandRecordArithmetic(func::FuncOp fn, const CallFacts *facts) {
  Operation *expression = nullptr;
  for (Operation &op : fn.front().without_terminator())
    if (isa<RecordTransform, RecordDot>(op))
      expression = &op;
  if (!expression)
    return success();
  auto domain = bindRecordDomain(fn, expression, facts);
  if (failed(domain))
    return failure();
  auto out = domain->output;
  SmallVector<Value> views(domain->axes.size(), out);
  OpBuilder b(&fn.front().front());
  Location loc = expression->getLoc();
  auto owners = b.create<OrderedOwnerSpace>(
      loc, TypeRange{}, views,
      ArrayRef<NamedAttribute>{
          b.getNamedAttr("axes", b.getDenseI64ArrayAttr(domain->axes))});
  auto &body = owners->getRegion(0).emplaceBlock();
  for (size_t i = 0; i < domain->axes.size(); ++i)
    body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToStart(&body);
  RecordMath math{b, loc};
  // Physical bytes use signless MLIR integers. The original unsigned ABI
  // remains attached to the function for view binding and serialization.
  auto args = domain->inputs;
  auto groups = domain->groups;
  bool product = isa<RecordDot>(expression);
  auto transform = dyn_cast<RecordTransform>(expression);
  bool negative = transform && transform.getPreferNegative();
  bool encode = transform && isa<Q8KType>(transform.getFormat());
  domain->finish(fn, owners);
  if (product) {
    Value sum =
        b.create<scf::ForOp>(loc, math.index(0), math.index(groups),
                             math.index(1), ValueRange{math.real(0)},
                             [&](OpBuilder &bodyBuilder, Location l, Value g,
                                 ValueRange carry) {
                               RecordMath at{bodyBuilder, l};
                               Value block =
                                   at.dot(args[0], args[1], body.getArgument(0),
                                          body.getArgument(1), g);
                               Value total = bodyBuilder.create<arith::AddFOp>(
                                   l, carry.front(), block);
                               bodyBuilder.create<scf::YieldOp>(l, total);
                             })
            .getResult(0);
    b.create<memref::StoreOp>(loc, sum, out, body.getArguments());
  } else if (encode) {
    math.encode(args[0], out, body.getArguments(), negative);
  } else {
    math.decode(args[0], out, body.getArguments());
  }
  b.create<OwnerEnd>(loc);
  return success();
}
} // namespace intentdsl::kir
