cmake_minimum_required(VERSION 3.22)
project(IntentDSL LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(GNUInstallDirs)
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories("${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include")
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(levels/algorithm/kir include/intentdsl/levels/algorithm/kir)
add_subdirectory(levels/structured/shared include/intentdsl/levels/structured/shared)
add_subdirectory(levels/execution/block include/intentdsl/levels/execution/block)
add_subdirectory(levels/execution/cpu include/intentdsl/levels/execution/cpu)
add_subdirectory(levels/storage/dsa include/intentdsl/levels/storage/dsa)
add_subdirectory(exits/triton include/intentdsl/exits/triton)
add_subdirectory(exits/cutile include/intentdsl/exits/cutile)
add_subdirectory(exits/bangc include/intentdsl/exits/bangc)
add_subdirectory(exits/mojo include/intentdsl/exits/mojo)
add_subdirectory(exits/rvv include/intentdsl/exits/rvv)

add_custom_target(IntentTableGen DEPENDS
  IntentKIRIncGen IntentBlockIncGen IntentCPUIncGen IntentDSAIncGen IntentTritonIncGen IntentCuTileIncGen IntentBangCIncGen IntentMojoIncGen IntentRVVIncGen
)
foreach(component IN ITEMS
    IntentKIR IntentShared IntentBlock IntentCPU IntentDSA IntentTriton IntentCuTile IntentBangC IntentMojo IntentRVV)
  add_dependencies(${component} IntentTableGen)
endforeach()

include(cmake/Resources.cmake)
add_library(intentdsl SHARED
  lib/Analysis/Access.cpp
  lib/Analysis/Contract.cpp
  lib/Analysis/Cost.cpp
  lib/Compiler/CAPI.cpp
  lib/Compiler/Conversion.cpp
  lib/Compiler/Driver.cpp
  lib/Compiler/Schedules.cpp
  lib/Compiler/Scheduling.cpp
  lib/Compiler/Targets.cpp
  lib/Target/Numerical.cpp
  lib/Target/Translation.cpp
  "${PROJECT_BINARY_DIR}/Resources.cpp"
)
add_dependencies(intentdsl IntentTableGen)
target_link_libraries(intentdsl PRIVATE
  IntentKIR IntentShared IntentBlock IntentCPU IntentDSA IntentTriton IntentCuTile IntentBangC IntentMojo IntentRVV
  MLIR LLVM ${CMAKE_DL_LIBS}
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(intentdsl PRIVATE -Wl,-z,defs)
  # Native wheels need the same external MLIR and LLVM directories at
  # install time as the build tree. Never export host search paths to a
  # cross target, and respect an explicit packager policy.
  if(NOT CMAKE_CROSSCOMPILING AND NOT DEFINED CMAKE_INSTALL_RPATH_USE_LINK_PATH)
    set_property(TARGET intentdsl PROPERTY INSTALL_RPATH_USE_LINK_PATH TRUE)
  endif()
endif()
if(SKBUILD)
  install(TARGETS intentdsl LIBRARY DESTINATION intentdsl)
  install(DIRECTORY examples DESTINATION intentdsl FILES_MATCHING PATTERN "*.py")
else()
  install(TARGETS intentdsl LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(FILES include/intentdsl/Compiler/CAPI.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/intentdsl/Compiler")
endif()
