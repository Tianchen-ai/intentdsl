set(LLVM_TARGET_DEFINITIONS "ir/Ops.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=dsa)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=dsa)
mlir_tablegen(Enums.h.inc -gen-enum-decls)
mlir_tablegen(Enums.cpp.inc -gen-enum-defs)
mlir_tablegen(Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=dsa)
mlir_tablegen(Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=dsa)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentDSAIncGen)

add_library(IntentDSA OBJECT
  analysis/OwnerStreams.cpp
  analysis/PrivateRows.cpp
  analysis/ProductTile.cpp
  analysis/Verify.cpp
  cost/Contraction.cpp
  cost/Ordered.cpp
  cost/PanelBounds.cpp
  cost/Supply.cpp
  decisions/Library.cpp
  decisions/Matrix.cpp
  decisions/Ordered.cpp
  decisions/PanelCapacity.cpp
  decisions/Supply.cpp
  ir/Dialect.cpp
  ir/OwnerOps.cpp
  lowering/ColumnSchedule.cpp
  lowering/LaneRecurrence.cpp
  lowering/CooperativeMatrix.cpp
  lowering/FragmentSchedule.cpp
  lowering/HaloStrips.cpp
  lowering/IndexedRowLoops.cpp
  lowering/IndexedUpdates.cpp
  lowering/KeyedIterations.cpp
  lowering/LocalMemory.cpp
  lowering/MatrixMemory.cpp
  lowering/MatrixPanels.cpp
  lowering/MatrixSchedule.cpp
  lowering/Mxfp4Matrix.cpp
  lowering/OrderedSelection.cpp
  lowering/OwnerBindings.cpp
  lowering/OwnerLaunch.cpp
  lowering/OwnerMemory.cpp
  lowering/OwnerTransferStaging.cpp
  lowering/OwnerVectors.cpp
  lowering/PairedStrips.cpp
  lowering/PanelAccess.cpp
  lowering/PanelCarry.cpp
  lowering/MatrixCarry.cpp
  lowering/PanelCompute.cpp
  lowering/PanelContract.cpp
  lowering/PanelDomain.cpp
  lowering/PanelNormalization.cpp
  lowering/PanelPromotion.cpp
  lowering/PanelSchedule.cpp
  lowering/SegmentProducts.cpp
  lowering/PointwiseSchedule.cpp
  lowering/ProjectedPanels.cpp
  lowering/ProductSchedule.cpp
  lowering/ResidentStrips.cpp
  lowering/ResidentMatrix.cpp
  lowering/ScalarReadStrips.cpp
  lowering/ScalarReadWindows.cpp
  lowering/LocalSweeps.cpp
  lowering/PrivateSweeps.cpp
  lowering/ScalarSchedule.cpp
  lowering/PrefixRows.cpp
  lowering/GroupedRecurrence.cpp
  lowering/SegmentedProducts.cpp
  lowering/Stages.cpp
  lowering/BatchStreams.cpp
  lowering/StreamMaterialization.cpp
  lowering/StreamSchedule.cpp
  lowering/StripSchedule.cpp
  lowering/WindowMatrix.cpp
  transforms/ReuseFragments.cpp
)
target_include_directories(IntentDSA PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
