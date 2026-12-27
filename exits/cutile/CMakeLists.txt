set(LLVM_TARGET_DEFINITIONS "ir/Tile.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=ct_src)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=ct_src)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentCuTileIncGen)

add_library(IntentCuTile OBJECT
  capabilities/Rows.cpp
  cost/Matrix.cpp
  emit/Kernel.cpp
  emit/Rows.cpp
  emit/Tiles.cpp
  ir/Dialect.cpp
  ir/Implementations.cpp
  legalize/ArrayGeometry.cpp
  transforms/MaskedFill.cpp
  legalize/ArrayPanels.cpp
  legalize/Views.cpp
  transforms/CheckedProducts.cpp
  transforms/UnitCounts.cpp
  transforms/IndexedRange.cpp
)
target_include_directories(IntentCuTile PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
