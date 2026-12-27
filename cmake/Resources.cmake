# Bundle the small files consumed by the translators. No source checkout is
# needed at runtime. Reconfigure on both changes to content and additions.
file(GLOB kernels CONFIGURE_DEPENDS RELATIVE "${PROJECT_SOURCE_DIR}"
  "python/intentdsl/runtime/*/kernels/*.*")
file(GLOB profiles CONFIGURE_DEPENDS RELATIVE "${PROJECT_SOURCE_DIR}"
  "exits/*/capabilities/*.calibration.json")
set(KERNELS "")
set(PROFILES "")
foreach(file IN LISTS kernels profiles)
  set(path "${PROJECT_SOURCE_DIR}/${file}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(READ "${path}" content)
  if(file MATCHES "^exits/([^/]+)/capabilities/(.+)\\.calibration\\.json$")
    string(APPEND PROFILES
      "  if (backend == \"${CMAKE_MATCH_1}\" && profile == \"${CMAKE_MATCH_2}\")\n"
      "    return R\"intent(${content})intent\";\n")
  else()
    string(REGEX REPLACE "^python/intentdsl/" "" resource "${file}")
    string(APPEND KERNELS
      "  if (name == \"${resource}\")\n"
      "    return R\"intent(${content})intent\";\n")
  endif()
endforeach()
configure_file(lib/Compiler/Resources.cpp.in Resources.cpp @ONLY)
