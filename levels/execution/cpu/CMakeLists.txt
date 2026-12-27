set(LLVM_TARGET_DEFINITIONS "ir/Ops.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=cpu)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=cpu)
mlir_tablegen(Enums.h.inc -gen-enum-decls)
mlir_tablegen(Enums.cpp.inc -gen-enum-defs)
mlir_tablegen(Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=cpu)
mlir_tablegen(Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=cpu)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentCPUIncGen)

add_library(IntentCPU OBJECT
  cost/Contraction.cpp
  cost/Ordered.cpp
  cost/SegmentProducts.cpp
  decisions/FoldProducts.cpp
  decisions/Matrix.cpp
  decisions/MatrixBuffers.cpp
  decisions/Ordered.cpp
  decisions/OwnerTraversal.cpp
  decisions/RankedInsertion.cpp
  ir/Dialect.cpp
  ir/SegmentLayout.cpp
  lowering/Boundaries.cpp
  lowering/PackedRecords.cpp
  lowering/ColumnFold.cpp
  lowering/ColumnPackets.cpp
  lowering/SegmentProducts.cpp
  lowering/PanelCarry.cpp
  lowering/RankUpdate.cpp
  lowering/PanelChain.cpp
  lowering/IndexedProducts.cpp
  lowering/IndexedMoments.cpp
  lowering/PanelSolve.cpp
  lowering/PanelScan.cpp
  lowering/PanelMicrokernel.cpp
  lowering/PrefixPanel.cpp
  lowering/MaskedProduct.cpp
  lowering/IndexedChain.cpp
  lowering/ProjectedProducts.cpp
  lowering/ProjectionSchedule.cpp
  lowering/PrivateSweeps.cpp
  lowering/GroupProduct.cpp
  lowering/IntervalPanels.cpp
  lowering/OrderedMaps.cpp
  lowering/FoldInterchange.cpp
  lowering/HostBuilder.cpp
  lowering/HostSchedule.cpp
  lowering/InvariantRows.cpp
  lowering/LanePanel.cpp
  lowering/MatrixHost.cpp
  lowering/MemberVectors.cpp
  lowering/RecordReduction.cpp
  lowering/NarrowAddress.cpp
  lowering/NativeVectors.cpp
  lowering/OnlineContractions.cpp
  lowering/OrderedProjection.cpp
  lowering/OrderedTiles.cpp
  lowering/OrderedWindows.cpp
  lowering/OwnerCanonicalize.cpp
  lowering/OwnerFormation.cpp
  lowering/OwnerGroups.cpp
  lowering/StatePackets.cpp
  lowering/StationaryRows.cpp
  lowering/OwnerLoops.cpp
  lowering/OwnerPrefix.cpp
  lowering/PairedContractions.cpp
  lowering/DecodedPanels.cpp
  lowering/PanelPacking.cpp
  lowering/ProjectedOwners.cpp
  lowering/RegisterContraction.cpp
  lowering/SparseRows.cpp
  lowering/StaticIndex.cpp
  lowering/TaskInvariantValues.cpp
  lowering/TransposedReductions.cpp
  lowering/IndexedReductions.cpp
)
target_include_directories(IntentCPU PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
