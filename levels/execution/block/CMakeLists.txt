set(LLVM_TARGET_DEFINITIONS "ir/Ops.td")
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=block)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=block)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=block)
mlir_tablegen(Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=block)
mlir_tablegen(Enums.h.inc -gen-enum-decls)
mlir_tablegen(Enums.cpp.inc -gen-enum-defs)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
add_public_tablegen_target(IntentBlockIncGen)

add_library(IntentBlock OBJECT
  analysis/Contraction.cpp
  analysis/FoldAccess.cpp
  analysis/FoldAnalysis.cpp
  analysis/FoldIssue.cpp
  analysis/IndexedSegments.cpp
  analysis/SharedReads.cpp
  analysis/TileContracts.cpp
  analysis/Verify.cpp
  analysis/VerifyTiles.cpp
  cost/Contraction.cpp
  cost/Ordered.cpp
  cost/ValueBounds.cpp
  decisions/Cuda.cpp
  decisions/Segments.cpp
  cost/Segments.cpp
  decisions/strategies/Contraction.cpp
  decisions/strategies/MixedOwners.cpp
  decisions/strategies/Ordered.cpp
  ir/Dialect.cpp
  ir/RegisterTiles.cpp
  lowering/Boundaries.cpp
  lowering/OwnerFormation.cpp
  lowering/ProjectedOwners.cpp
  lowering/TileControl.cpp
  lowering/TileExpressions.cpp
  transforms/AtomicFolds.cpp
  transforms/CheckedPrefix.cpp
  transforms/ColumnFold.cpp
  transforms/DataGuardedRange.cpp
  transforms/ForwardOwners.cpp
  transforms/GroupReads.cpp
  transforms/GroupedExtrema.cpp
  transforms/IndexedCarries.cpp
  transforms/MappedOwnerProduct.cpp
  transforms/ProjectedProduct.cpp
  transforms/NestedRows.cpp
  transforms/DistributedRows.cpp
  transforms/ParallelMaps.cpp
  transforms/MatrixEpilogue.cpp
  transforms/MatrixProgram.cpp
  transforms/MatrixTileOps.cpp
  transforms/MatrixTransfers.cpp
  transforms/MemberTiles.cpp
  transforms/MonotoneTails.cpp
  transforms/NativeScaledProduct.cpp
  transforms/NativeFloat8.cpp
  transforms/ConstantDivision.cpp
  transforms/TileQuotient.cpp
  transforms/PanelReads.cpp
  transforms/Normalize.cpp
  transforms/NormalizeDomains.cpp
  transforms/SharedSuffix.cpp
  transforms/SlidingWindows.cpp
  transforms/ShiftedReads.cpp
  transforms/OnlineFragments.cpp
  transforms/OwnerCandidates.cpp
  transforms/OwnerConversion.cpp
  transforms/OwnerDependence.cpp
  transforms/OwnerPredication.cpp
  transforms/OwnerProgram.cpp
  transforms/CarryLayout.cpp
  transforms/OwnerSCF.cpp
  transforms/OwnerStrip.cpp
  transforms/OwnerStrips.cpp
  transforms/OwnerSweeps.cpp
  transforms/PrivatePanels.cpp
  transforms/ColumnUpdates.cpp
  transforms/ResidentProducts.cpp
  transforms/RepeatedMembers.cpp
  transforms/OwnerTiles.cpp
  transforms/PanelPoints.cpp
  transforms/PanelCarry.cpp
  transforms/PanelChain.cpp
  transforms/PanelSolve.cpp
  transforms/RecordProducts.cpp
  transforms/ReducedProduct.cpp
  transforms/OrderedPanels.cpp
  transforms/OrderedMaps.cpp
  transforms/PartitionProducts.cpp
  transforms/ScaledMatrix.cpp
  transforms/SegmentTiles.cpp
  transforms/ScaledPanels.cpp
  transforms/ScaledProduct.cpp
  transforms/ScatterAddresses.cpp
  transforms/SelectionTiles.cpp
  transforms/StripContraction.cpp
  transforms/StripFastPaths.cpp
  transforms/StripPrefix.cpp
  transforms/StripProjection.cpp
  transforms/TileForwarding.cpp
  transforms/ValueBounds.cpp
  transforms/WindowMatrix.cpp
)
target_include_directories(IntentBlock PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
