add_library(IntentShared OBJECT
  analysis/SegmentReduction.cpp
  analysis/IndexedSegments.cpp
  analysis/NormalizedMoment.cpp
  analysis/PanelCarry.cpp
  analysis/PanelChain.cpp
  analysis/PanelSolve.cpp
  analysis/SegmentExclusion.cpp
  analysis/OwnerUniformity.cpp
  analysis/PrivateSweep.cpp
  analysis/ReorderableReduction.cpp
  analysis/ReducedProduct.cpp
  analysis/WindowProduct.cpp
  analysis/SelectionOrder.cpp
  lowering/Boundaries.cpp
  transforms/ColumnInterleave.cpp
  transforms/GuardedRange.cpp
  transforms/Moments.cpp
  transforms/OnlinePair.cpp
  transforms/ProjectedSegments.cpp
  transforms/OwnerStrip.cpp
)
target_include_directories(IntentShared PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
