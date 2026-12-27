#include "Ordered.h"
#include "../ir/TaskTypes.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/JSON.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::rvv_pipeline {
using namespace intentdsl::compiler;
using namespace mlir;

TerminalPrinter rvvTerminalPrinter();

bool hasRVVOwnerProgram(ModuleOp m) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return false;
  auto fn = *funcs.begin();
  return !fn.empty() && !fn.front().empty() &&
         fn.front().front().getName().getStringRef() ==
             "rvv_host.owner_program";
}

llvm::Error describeRVVOrderedPackage(func::FuncOp fn, Operation &prog,
                                       llvm::raw_ostream &os) {
  auto abiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
  auto parsedAbi = llvm::json::parse(abiAttr.getValue());
  if (!parsedAbi)
    return parsedAbi.takeError();
  llvm::json::Array shapeParams;
  for (Attribute a : prog.getAttrOfType<ArrayAttr>("shape_parameters"))
    shapeParams.push_back(cast<FlatSymbolRefAttr>(a).getValue().str());
  llvm::json::Array ranks;
  for (int64_t r :
       prog.getAttrOfType<DenseI64ArrayAttr>("task_ranks").asArrayRef())
    ranks.push_back(r);
  llvm::json::Array compact;
  for (int64_t c :
       prog.getAttrOfType<DenseI64ArrayAttr>("contiguous_slots").asArrayRef())
    compact.push_back(c);

  int64_t grain = prog.getAttrOfType<IntegerAttr>("grain").getInt();
  llvm::json::Object obj{
      {"version", 3},
      {"abi", std::move(*parsedAbi)},
      {"native_symbol", "owner_task_instance"},
      {"shape_parameters", std::move(shapeParams)},
      {"task_ranks", std::move(ranks)},
      {"domain", intentdsl::publishDomain(fn)},
      {"rows",
       llvm::json::Array{llvm::json::Object{{"grain", grain}, {"columns", 1}}}}};
  if (prog.walk([](intentdsl::rvvhost::HostOmpParallelOp op) {
        return op->hasAttr("check_worker")
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      }).wasInterrupted())
    obj["native_worker_check"] = true;
  auto physical=*obj.getArray("abi");bool needsSlots=false;
  for(auto [i,slot]:llvm::enumerate(physical)){
    auto dtype=slot.getAsObject()->getString("dtype");Type element=getElementTypeOrSelf(fn.getArgument(i));
    if(!prog.getAttrOfType<DenseI64ArrayAttr>("task_ranks")[i] && isa<MemRefType>(fn.getArgument(i).getType())){
      (*slot.getAsObject())["kind"]="pointer";needsSlots=true;
    }
    if(element.isSignlessInteger(8) && (dtype=="u8" || dtype=="f8e4m3fn" || dtype=="f8e5m2")) {
      (*slot.getAsObject())["dtype"]="i8"; needsSlots=true;
    }
    if(dtype=="index" || (dtype=="u64" && element.isSignlessInteger(64)) || (dtype=="u32" && element.isSignlessInteger(32))){
      (*slot.getAsObject())["dtype"]=element.isInteger(32)?"i32":"i64"; needsSlots=true;
    }
  }
  if(needsSlots)obj["task_slots"]=std::move(physical);
  if (!compact.empty())
    obj["contiguous_slots"] = std::move(compact);
  if (auto rates = fn->getAttrOfType<DenseF64ArrayAttr>("cpu.fold_rates"))
    obj["fold_rates"] = llvm::json::Array(rates.asArrayRef());
  os << llvm::json::Value(std::move(obj));
  return llvm::Error::success();
}

LogicalResult verifyRVVOrdered(ModuleOp m, const TargetProfile &p,
                                bool callable) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  if (failed(
          intentdsl::cpu::verifyColumnReduction(fn, "rvv_host.host_omp_for")))
    return failure();
  auto &prog = fn.front().front();
  if (prog.getNumRegions() != 2 || prog.getRegion(0).empty() ||
      prog.getRegion(1).empty())
    return prog.emitError("incomplete rvv_host.owner_program regions");

  if (failed(
          intentdsl::cpu::verifyMaterializedAddresses(fn, "rvv_host.address")))
    return failure();

  if (failed(rvvTerminalPrinter().verify(m, p)))
    return failure();

  if (callable) {
    if (fn->getAttr("rvv_host.entry") != StringAttr::get(fn.getContext(), "intent_entry"))
      return fn.emitError("missing synchronous RVV ordered host entry");
    llvm::SmallVector<char> expected;
    llvm::raw_svector_ostream os(expected);
    if (auto err = describeRVVOrderedPackage(fn, prog, os))
      return fn.emitError() << llvm::toString(std::move(err)), failure();
    auto pkg = m->getAttrOfType<StringAttr>("rvv_host.package");
    if (!pkg || pkg.getValue() != StringRef(expected.data(), expected.size()))
      return fn.emitError(
                 "rvv_host.package disagrees with verified ordered ABI"),
             failure();
  }
  return success();
}
} // namespace intentdsl::rvv_pipeline
