#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/IR/Builders.h"
using namespace intentdsl::compiler;
using llvm::createStringError;
llvm::Error TargetProfile::bindSemantic(mlir::Operation *op, llvm::StringRef attribute,
                                        llvm::StringRef reference) const {
  auto entry = semanticDefaults.find(reference.str());
  if (entry == semanticDefaults.end())
    return createStringError("unregistered semantic default: " + reference);
  mlir::Builder b(op->getContext());
  mlir::NamedAttrList bindings(op->getAttrOfType<mlir::DictionaryAttr>("intent.semantics"));
  auto value = op->getAttrOfType<mlir::StringAttr>(attribute);
  if (!value && op->hasAttr(attribute))
    return createStringError("expected string semantic attribute: " + attribute);
  if (auto previous = llvm::dyn_cast_if_present<mlir::DictionaryAttr>(bindings.get(attribute));
      previous && previous.get("value") == value && previous.getAs<mlir::StringAttr>("reference") == reference)
    return llvm::Error::success();
  auto source = value ? "author" : entry->second.source;
  if (!value) {
    value = b.getStringAttr(entry->second.value);
    op->setAttr(attribute, value);
  }
  bindings.set(attribute, b.getDictionaryAttr({
      b.getNamedAttr("reference", b.getStringAttr(reference)),
      b.getNamedAttr("source", b.getStringAttr(source)), b.getNamedAttr("value", value)}));
  op->setAttr("intent.semantics", b.getDictionaryAttr(bindings));
  return llvm::Error::success();
}
