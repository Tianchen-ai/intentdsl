set(LLVM_TARGET_DEFINITIONS "ir/Ops.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=bangc_src)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=bangc_src)
mlir_tablegen(Opcodes.h.inc -gen-enum-decls)
mlir_tablegen(Opcodes.cpp.inc -gen-enum-defs)
mlir_tablegen(Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=bangc_src)
mlir_tablegen(Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=bangc_src)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentBangCIncGen)

add_library(IntentBangC OBJECT
  capabilities/CNNL.cpp
  capabilities/Rows.cpp
  cost/Matrix.cpp
  cost/Transfers.cpp
  emit/Callable.cpp
  emit/Control.cpp
  emit/Memory.cpp
  emit/Rows.cpp
  emit/Scalar.cpp
  ir/Dialect.cpp
  ir/Implementations.cpp
  legalize/Bind.cpp
  legalize/Elementwise.cpp
  legalize/MatrixLibrary.cpp
  legalize/Ordered.cpp
  legalize/OwnerSchedule.cpp
  legalize/PanelContract.cpp
  legalize/PanelReduce.cpp
  legalize/QuantizedPanels.cpp
  legalize/Rows.cpp
  legalize/ScalarOwner.cpp
  legalize/StripMasks.cpp
  legalize/VerifyRows.cpp
  transforms/NarrowAddress.cpp
  transforms/HalfConversion.cpp
)
target_include_directories(IntentBangC PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
