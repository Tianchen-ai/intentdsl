set(LLVM_TARGET_DEFINITIONS "ir/Host.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=rvv_host)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=rvv_host)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentRVVIncGen)

add_library(IntentRVV OBJECT
  cost/Matrix.cpp
  emit/Exit.cpp
  emit/HostControl.cpp
  emit/HostEntry.cpp
  emit/HostMemory.cpp
  emit/HostScalar.cpp
  emit/Printer.cpp
  emit/Task.cpp
  emit/Memory.cpp
  emit/Arithmetic.cpp
  emit/Contraction.cpp
  ir/Host.cpp
  ir/MatrixContracts.cpp
  legalize/Control.cpp
  legalize/HostTransfers.cpp
  legalize/Matrix.cpp
  legalize/Ordered.cpp
  legalize/OrderedPacking.cpp
  legalize/OwnerOperations.cpp
  legalize/RegisterProducts.cpp
  legalize/OwnerTask.cpp
  legalize/RowStreams.cpp
  legalize/Vector.cpp
)
target_include_directories(IntentRVV PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
