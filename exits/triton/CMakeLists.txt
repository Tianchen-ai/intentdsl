set(LLVM_TARGET_DEFINITIONS "ir/Ops.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=triton_src)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=triton_src)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentTritonIncGen)

add_library(IntentTriton OBJECT
  capabilities/Rows.cpp
  cost/Matrix.cpp
  emit/Columns.cpp
  emit/Exit.cpp
  emit/Rows.cpp
  emit/Tiles.cpp
  ir/Dialect.cpp
  ir/Implementations.cpp
  legalize/Legalize.cpp
  legalize/Panels.cpp
  transforms/NarrowAddress.cpp
  transforms/PrefixPipeline.cpp
  transforms/PairedMma.cpp
  transforms/WarpProducts.cpp
  transforms/ShortReduction.cpp
)
target_include_directories(IntentTriton PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
