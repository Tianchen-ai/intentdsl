#include "intentdsl/levels/structured/shared/ir/SegmentReduction.h"
#include "llvm/ADT/DenseMap.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
// A uniform fact describes *every* lane under the hypothesis j > i.
// In particular, input data is unknown, even when multiplied by zero.
enum class Fact { Unknown, False, True, Zero, MinusInf, PlusInf, Row, Member };
using enum Fact;

Fact constant(Attribute value) {
  if (auto b = dyn_cast_or_null<BoolAttr>(value))
    return b.getValue() ? True : False;
  if (auto f = dyn_cast_or_null<FloatAttr>(value)) {
    auto fp = f.getValue();
    if (fp.isInfinity())
      return fp.isNegative() ? MinusInf : PlusInf;
    if (fp.isZero() && !fp.isNegative())
      return Zero;
  }
  return Unknown;
}

Fact map(StringRef opcode, ArrayRef<Fact> in) {
  Fact a = in.front();
  if (opcode == "negate" && a == PlusInf)
    return MinusInf;
  if (opcode == "cast" && a == Zero)
    return Zero;
  if (in.size() < 2)
    return Unknown;
  Fact b = in[1];
  if (opcode == "select") {
    if (a == True || b == in[2])
      return b;
    return a == False ? in[2] : Unknown;
  }
  if (opcode == "logical_and" && (a == False || b == False))
    return False;
  if (opcode == "logical_or" && (a == True || b == True))
    return True;
  if ((opcode == "mul" || opcode == "add") && a == Zero && b == Zero)
    return Zero;
  if (a == Row && b == Member) {
    if (opcode == "lt" || opcode == "le")
      return True;
    if (opcode == "gt" || opcode == "ge")
      return False;
  }
  if (a == Member && b == Row) {
    if (opcode == "gt" || opcode == "ge")
      return True;
    if (opcode == "lt" || opcode == "le")
      return False;
  }
  if (a == b && (a == MinusInf || a == PlusInf || a == Zero)) {
    if (opcode == "gt" || opcode == "lt" || opcode == "ne")
      return False;
    if (opcode == "ge" || opcode == "le" || opcode == "eq")
      return True;
  }
  return Unknown;
}

struct Exclusion {
  DenseMap<Value, Fact> facts;

  Fact evaluate(Value v) {
    if (auto it = facts.find(v); it != facts.end())
      return it->second;
    auto *op = v.getDefiningOp();
    if (!op)
      return Unknown;
    Fact result = transfer(op);
    facts.try_emplace(v, result);
    return result;
  }

  Fact transfer(Operation *op) {
    StringRef name = op->getName().getStringRef();
    if (name == "kir.constant")
      return constant(op->getAttr("value"));
    if (name == "kir.full" || name == "kir.slice")
      return evaluate(op->getOperand(0));
    if (name == "kir.map") {
      SmallVector<Fact, 3> in;
      for (Value v : op->getOperands())
        in.push_back(evaluate(v));
      return map(op->getAttrOfType<StringAttr>("opcode").getValue(), in);
    }
    if (name == "kir.reduce") {
      // SegmentReduction already checked axis, seed and binary operator.
      Fact a = evaluate(op->getOperand(0)), seed = evaluate(op->getOperand(1));
      if (a == seed && (seed == Zero || seed == MinusInf || seed == False))
        return seed;
    }
    // A dot with a zero weight may still see an infinite or NaN payload.
    // The outer row select, when present, proves the actual published zero.
    return Unknown;
  }
};
} // namespace

bool SegmentReduction::hasIdentitySuffix() const {
  if (!hasMatrixInput() || indexed)
    return false;
  auto &body = fold->getRegion(0).front();
  if (body.getNumArguments() != inputs.size())
    return false;
  Exclusion proof;
  for (auto [arg, source] : llvm::zip_equal(body.getArguments(), inputs)) {
    if (source.role == SegmentInput::MemberCoordinates)
      proof.facts[arg] = Member;
    if (source.role == SegmentInput::RowCoordinates)
      proof.facts[arg] = Row;
  }
  if (proof.facts.size() < 2)
    return false;
  // For a bounded interval require the stronger property that *either*
  // excluded side yields the complete identity. A causal test on its
  // own cannot justify dropping the lower end of a segment traversal.
  if (band) {
    proof.facts.clear();
    proof.facts[band->predicate] = False;
  }
  auto *summary = body.back().getOperand(0).getDefiningOp();
  auto names = summary->getAttrOfType<ArrayAttr>("names");
  if (!names || names.size() != keys.size())
    return false;
  bool proven = true;
  for (auto [key, init] : llvm::zip_equal(keys, initial)) {
    auto field = llvm::find(names, key);
    Fact identity = proof.evaluate(init);
    if (field == names.end() || identity == Unknown ||
        proof.evaluate(summary->getOperand(field - names.begin())) != identity) {
      proven = false;
      break;
    }
  }
  return proven;
}

Value SegmentReduction::inclusivePrefixTest() const {
  // Only a direct comparison in logical coordinates is guaranteed true
  // over every lane of a tile ending before the first owner row.
  auto &body = fold->getRegion(0).front();
  if (body.getNumArguments() != inputs.size())
    return {};
  auto coordinate = [&](Value v, SegmentInput::Role role, StringRef layout) {
    auto *slice = v.getDefiningOp();
    if (!slice || slice->getName().getStringRef() != "kir.slice" ||
        slice->getAttrOfType<StringAttr>("layout") != layout)
      return false;
    auto arg = dyn_cast<BlockArgument>(slice->getOperand(0));
    return arg && arg.getOwner() == &body && inputs[arg.getArgNumber()].role == role;
  };
  for (auto &op : body.without_terminator()) {
    if (op.getName().getStringRef() != "kir.map" || op.getNumOperands() != 2)
      continue;
    auto code = op.getAttrOfType<StringAttr>("opcode");
    if (code != "le" && code != "ge") continue;
    if (coordinate(op.getOperand(code == "le" ? 0 : 1),
                   SegmentInput::MemberCoordinates, "na") &&
        coordinate(op.getOperand(code == "le" ? 1 : 0),
                   SegmentInput::RowCoordinates, "an"))
      return op.getResult(0);
  }
  return {};
}

std::optional<SegmentReduction::Band> SegmentReduction::constantBand() const {
  if (indexed || !hasMatrixInput())
    return {};
  auto upper = inclusivePrefixTest();
  if (!upper)
    return {};
  auto &body = fold->getRegion(0).front();
  auto binary = [](Value v, StringRef code) -> Operation * {
    auto *op = v.getDefiningOp();
    return op && op->getName().getStringRef() == "kir.map" && op->getNumOperands() == 2 &&
                   op->getAttrOfType<StringAttr>("opcode") == code && !op->hasAttr("saturate")
               ? op : nullptr;
  };
  auto coordinate = [&](Value value, SegmentInput::Role role, StringRef layout) {
    auto *op = value.getDefiningOp();
    if (!op || op->getName().getStringRef() != "kir.slice" ||
        op->getAttrOfType<StringAttr>("layout") != layout)
      return false;
    auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
    return arg && arg.getOwner() == &body && inputs[arg.getArgNumber()].role == role;
  };
  for (auto *use : upper.getUsers()) {
    if (use->getNumResults() != 1)
      continue;
    auto predicate = use->getResult(0);
    if (!binary(predicate, "logical_and") && !binary(predicate, "bit_and"))
      continue;
    auto lower = use->getOperand(use->getOperand(0) == upper ? 1 : 0);
    bool flipped = binary(lower, "lt") || binary(lower, "le");
    if (!flipped && !binary(lower, "gt") && !binary(lower, "ge"))
      continue;
    auto *test = lower.getDefiningOp();
    auto *offset = binary(test->getOperand(flipped ? 0 : 1), "sub");
    if (!offset || !coordinate(test->getOperand(flipped ? 1 : 0),
                               SegmentInput::MemberCoordinates, "na") ||
        !coordinate(offset->getOperand(0), SegmentInput::RowCoordinates, "an"))
      continue;
    auto span = offset->getOperand(1);
    if (auto arg = dyn_cast<BlockArgument>(span)) {
      if (arg.getOwner() != &body || inputs[arg.getArgNumber()].role != SegmentInput::Scalar)
        continue;
      span = inputs[arg.getArgNumber()].value;
    }
    auto *op = span.getDefiningOp();
    if (!op || op->getName().getStringRef() != "kir.constant" || !span.getType().isIndex())
      continue;
    auto c = op->getAttrOfType<IntegerAttr>("value");
    if (!c || c.getInt() < 0 || c.getInt() >= INT32_MAX)
      continue;
    // j >= i - w includes one more integral position than j > i - w.
    auto width = c.getInt() + int64_t(binary(lower, "ge") || binary(lower, "le"));
    if (width > 0)
      return Band{predicate, width};
  }
  return {};
}
} // namespace intentdsl::shared
