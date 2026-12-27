#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "../decisions/Plan.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
using namespace mlir;
namespace intentdsl::dsa {
namespace {
Operation *inst(OpBuilder &b, Location l, StringRef name, ValueRange args = {},
                TypeRange types = {}, ArrayRef<NamedAttribute> attrs = {}) {
  OperationState s(l, name);
  s.addOperands(args);
  s.addTypes(types);
  s.addAttributes(attrs);
  return b.create(s);
}
} // namespace
llvm::Error stageTransfers(Operation *op, Attribute a,
                           const intentdsl::compiler::TargetProfile &profile,
                           RewriterBase &b) {
  auto fn = cast<func::FuncOp>(op);
  auto decision = cast<DictionaryAttr>(a);
  // Load the registered dialect also when resuming from a Block checkpoint.
  if (auto lib = decision.getAs<StringAttr>("library_impl")) {
    auto kind = decision.getAs<StringAttr>("library_kind");
    if (!kind)
      return llvm::createStringError("missing library_kind in supply decision");
    SmallVector<Operation *> mathOps;
    fn.walk([&](Operation *inner) {
      auto code = inner->getName().stripDialect();
      if (llvm::is_contained(
              ArrayRef<StringRef>{"add", "sub", "mul", "div", "exp", "rsqrt",
                                  "sqrt", "reduce", "combine", "summary_reduce",
                                  "summary_merge"},
              code))
        mathOps.push_back(inner);
    });
    SmallVector<Operation *> oldOps;
    for (auto &item : fn.front())
      if (item.getName().getStringRef() != "func.return")
        oldOps.push_back(&item);
    b.setInsertionPointToStart(&fn.front());
    SmallVector<Value> args;
    for (int64_t slot : decision.getAs<DenseI64ArrayAttr>("library_slots").asArrayRef())
      args.push_back(fn.getArgument(slot));
    auto *call = inst(b, fn.getLoc(), "dsa.library_call", args, {},
                      {b.getNamedAttr("kind", kind),
                       b.getNamedAttr("implementation", lib)});
    auto effDefault = profile.numerical.defaultFastMath;
    if (auto *fmp = profile.services.get<intentdsl::kir::FastMathPolicy>())
      effDefault = effDefault | fmp->defaultFlags;
    if (!mathOps.empty())
      intentdsl::compiler::propagateNumericalFlags(mathOps, call, effDefault);
    else if (effDefault != mlir::arith::FastMathFlags::none)
      intentdsl::compiler::setFastMath(call, effDefault);
    for (auto *oldOp : llvm::reverse(oldOps))
      b.eraseOp(oldOp);
    fn->setAttr("dsa.layout", decision);
    fn->removeAttr("dsa.pending");
    if (failed(bindLocalMemory(fn, profile, true)))
      return llvm::createStringError("invalid library storage");
    return llvm::Error::success();
  }
  return llvm::createStringError("expected an external library supply decision");
}
} // namespace intentdsl::dsa
namespace intentdsl::dsa {
void reuseFragments(mlir::OpPassManager &, const intentdsl::compiler::TargetProfile &);
void supplyCarries(mlir::OpPassManager &, const intentdsl::compiler::TargetProfile &);
}
namespace intentdsl::dsa {
void singleReductionPanel(intentdsl::compiler::Pipeline &);
}

namespace intentdsl::dsa_pipeline {
using namespace intentdsl::compiler;
void dialect(DialectRegistry &);
void supply(Pipeline &);
void supplyCost(Pipeline &);
void matrixSupply(Pipeline &);
void matrixSupplyCost(Pipeline &);
void ownerSupply(Pipeline &);
void ownerSupplyCost(Pipeline &);
void residentStrips(Pipeline &);
void haloStrips(Pipeline &);
void pairedStrips(Pipeline &);
void indexedUpdates(Pipeline &);
void orderedSelection(Pipeline &);
void segmentedProducts(Pipeline &);
void bind(Pipeline &u) {
  supplyCost(u);
  matrixSupply(u);
  matrixSupplyCost(u);
  ownerSupply(u);
  ownerSupplyCost(u);
  residentStrips(u);
  indexedUpdates(u);
  orderedSelection(u);
  segmentedProducts(u);
  haloStrips(u);
  pairedStrips(u);
  intentdsl::dsa::singleReductionPanel(u);
  u.dialects = dialect;
  supply(u);
  u.contributions.push_back({"reuse-fragments", "dsa@formed",
      [](OpPassManager &pm, const TargetProfile &p) {
        intentdsl::dsa::reuseFragments(pm, p);
        return llvm::Error::success();
      }, {}, {}, true});
  for (bool ready : {false, true})
    u.boundaries.push_back({ready ? "supplied" : "formed",
                             [ready](OpPassManager &pm, const TargetProfile &p) {
                               if (ready) intentdsl::dsa::supplyCarries(pm,p);
                               return llvm::Error::success();
                             },
                             [ready](ModuleOp m, const TargetProfile &p) {
                               return intentdsl::dsa::verifyProgram(m, p,
                                                                    ready);
                             }, {},
                             [](DialectRegistry &registry) {
                               dialect(registry);
                               registry.insert<arith::ArithDialect>();
                             }});
}
} // namespace intentdsl::dsa_pipeline
