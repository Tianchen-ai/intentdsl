#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
using namespace mlir;
namespace intentdsl::dsa {
void LocalMemory::add(StringRef name, StringRef space, Type element,
                      int64_t elements, int64_t instances) {
  auto type = MemRefType::get({instances, elements}, element, AffineMap{},
                              getStringAttr(space));
  buffers.set(name, TypeAttr::get(type));
}
int64_t LocalMemory::inherit(func::FuncOp fn, const LocalSupply &caps) {
  int64_t remaining = std::min(caps.budget, caps.capacity);
  auto existing = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  buffers.assign(existing.getValue());
  if (auto info = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout"))
    layout.assign(info.getValue());
  for (auto entry : existing) {
    auto buffer = cast<MemRefType>(cast<TypeAttr>(entry.getValue()).getValue());
    if (cast<StringAttr>(buffer.getMemorySpace()).getValue() == "private")
      remaining -= llvm::alignTo(buffer.getDimSize(1) *
                                     llvm::divideCeil(buffer.getElementTypeBitWidth(), 8u),
                                 caps.alignment) * buffer.getDimSize(0);
  }
  return remaining;
}

LogicalResult LocalMemory::bind(func::FuncOp fn, bool install) {
  auto alloc = buffers.getDictionary(getContext()),
       params = layout.getDictionary(getContext());
  if (install) {
    fn->setAttr("dsa.buffers", alloc);
    fn->setAttr("dsa.storage_layout", params);
  }
  if (fn->getAttr("dsa.buffers") != alloc ||
      fn->getAttr("dsa.storage_layout") != params)
    return fn.emitError(
        "buffer shapes or storage layout disagree with the supplied program");
  return success();
}
LogicalResult matrixMemory(LocalMemory &, block::MatrixAccess &);
LogicalResult ownerMemory(LocalMemory &, func::FuncOp,
                          const intentdsl::compiler::TargetProfile &);
LogicalResult bindLocalMemory(func::FuncOp fn,
                              const intentdsl::compiler::TargetProfile &p,
                              bool install) {
  LocalMemory plan(fn);
  if (kir::matrixDomain(fn)) {
    block::MatrixAccess a(fn);
    if (failed(matrixMemory(plan, a)))
      return failure();
  } else if (kir::orderedOwners(fn)) {
    if (failed(ownerMemory(plan, fn, p)))
      return failure();
  } else if (fn.empty() || fn.front().empty() ||
             fn.front().front().getName().getStringRef() != "dsa.library_call") {
    return fn.emitError("expected matrix, owner, or library storage");
  }
  return plan.bind(fn, install);
}
} // namespace intentdsl::dsa
