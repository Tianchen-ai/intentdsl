set(LLVM_TARGET_DEFINITIONS "ir/Loop.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=mojo_row)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=mojo_row)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentMojoIncGen)

add_library(IntentMojo OBJECT
  capabilities/OneDNN.cpp
  cost/Matrix.cpp
  emit/Exit.cpp
  emit/MatrixHost.cpp
  emit/MatrixPanel.cpp
  emit/Ordered.cpp
  emit/Printer.cpp
  emit/Scalar.cpp
  emit/Types.cpp
  emit/Vector.cpp
  ir/Dialect.cpp
  ir/MatrixContracts.cpp
  legalize/ABI.cpp
  legalize/Contraction.cpp
  legalize/Control.cpp
  legalize/HostTransfers.cpp
  legalize/Loops.cpp
  legalize/Matrix.cpp
  legalize/Memory.cpp
  legalize/Ordered.cpp
  legalize/OwnerMember.cpp
  legalize/OwnerTask.cpp
  legalize/StreamingStores.cpp
  legalize/Vector.cpp
)
target_include_directories(IntentMojo PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
find_package(dnnl 3.13 QUIET CONFIG HINTS "$ENV{ONEDNN_ROOT}" "$ENV{DNNL_ROOT}")
if(TARGET DNNL::dnnl)
  target_include_directories(IntentMojo PRIVATE
    $<TARGET_PROPERTY:DNNL::dnnl,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(IntentMojo PRIVATE
    INTENT_ONEDNN_HEADER_AVAILABLE=1 INTENT_ONEDNN_LIBRARY_PATH="libdnnl.so.3")
endif()
