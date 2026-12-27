configure_file("${PROJECT_SOURCE_DIR}/python/intentdsl/unified/ScalarOps.def"
               "${CMAKE_CURRENT_BINARY_DIR}/ScalarOps.def" COPYONLY)
set(LLVM_TARGET_DEFINITIONS "${PROJECT_SOURCE_DIR}/include/intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.td")
mlir_tablegen(OwnerInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(OwnerInterfaces.cpp.inc -gen-op-interface-defs)
set(LLVM_TARGET_DEFINITIONS "${PROJECT_SOURCE_DIR}/include/intentdsl/levels/algorithm/kir/ir/MatrixInterfaces.td")
mlir_tablegen(MatrixInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(MatrixInterfaces.cpp.inc -gen-op-interface-defs)
set(LLVM_TARGET_DEFINITIONS "ir/Ops.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=kir)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=kir)
mlir_tablegen(Storage.h.inc -gen-typedef-decls -typedefs-dialect=kir)
mlir_tablegen(Storage.cpp.inc -gen-typedef-defs -typedefs-dialect=kir)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentKIRIncGen)

add_library(IntentKIR OBJECT
  ir/Canonical.cpp
  ir/ColumnFold.cpp
  ir/Dialect.cpp
  ir/FoldProducts.cpp
  ir/Matrix.cpp
  ir/Ordered.cpp
  lowering/ArithmeticLegalization.cpp
  lowering/Boundaries.cpp
  lowering/CarryStorage.cpp
  lowering/CollapseBatch.cpp
  lowering/Elementwise.cpp
  lowering/ElementwiseOwners.cpp
  lowering/IndexedRows.cpp
  lowering/LoopCarries.cpp
  lowering/MatrixSelection.cpp
  lowering/MemberLoops.cpp
  lowering/OwnerDomains.cpp
  lowering/PanelOwners.cpp
  lowering/PortableMath.cpp
  lowering/PrivateReduction.cpp
  lowering/RecordContraction.cpp
  lowering/RecordDomain.cpp
  lowering/RowReductions.cpp
  lowering/SharedPartials.cpp
  lowering/SpecializeShapes.cpp
  lowering/TensorPanels.cpp
)
target_include_directories(IntentKIR PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
