#pragma once
#include "intentdsl/Compiler/Pipeline.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::dsa {
struct LocalSupply;
// Each entry is memref<instances x elements x scalar, address space>.
// Instances have independent aligned bases (e.g. ping/pong and filter banks).
struct LocalMemory : mlir::Builder {
  explicit LocalMemory(mlir::func::FuncOp fn) : Builder(fn.getContext()) {}
  mlir::NamedAttrList buffers, layout;
  void add(llvm::StringRef name, llvm::StringRef space, mlir::Type element,
           int64_t elements, int64_t instances = 1);
  void privateBuffer(llvm::StringRef name, mlir::Type element, int64_t elements,
                     int64_t instances = 1) {
    add(name, "private", element, elements, instances);
  }
  void extent(llvm::StringRef name, int64_t value) {
    layout.set(name, getI64IntegerAttr(value));
  }
  mlir::LogicalResult bind(mlir::func::FuncOp fn, bool install);
  int64_t inherit(mlir::func::FuncOp fn, const LocalSupply &caps);
};
mlir::LogicalResult bindLocalMemory(mlir::func::FuncOp,
                                    const intentdsl::compiler::TargetProfile &,
                                    bool install);
mlir::LogicalResult verifyLocalCapacity(mlir::func::FuncOp,
                                        const intentdsl::compiler::TargetProfile &);
} // namespace intentdsl::dsa
