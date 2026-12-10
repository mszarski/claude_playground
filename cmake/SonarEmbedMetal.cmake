# Embed a standalone .metal shader into a generated C++ header for the .mm translation unit that compiles it at run time
# (MTLDevice newLibraryWithSource:). The run-time Metal compiler has no include path, so every repository header the
# shader includes is inlined here:
#   - `#include "sonar/core/ds_float.hpp"` (always): the double-single arithmetic, its host-only part cut out;
#   - each header given after the shader (sonar-jc0k): `#include "<path relative to an include dir>"` replaced by the
#     header's text, with its own `#pragma once` and ds_float include removed (ds_float is already inlined above it),
#     and its host-only block (`// BEGIN_SONAR_DS_HOST_ONLY` ... `// END_SONAR_DS_HOST_ONLY`) cut out.
# Usage: sonar_embed_metal_shader(<const name> <out header> <shader.metal> [<include name>=<header path> ...])
# The function also runs in CMake script mode (`cmake -DSONAR_REPO_ROOT=... -P`), where
# tests/python/test_metal_backend.py calls it to check that every embedded shader is self-contained.
if(NOT DEFINED SONAR_REPO_ROOT)
  set(SONAR_REPO_ROOT "${CMAKE_SOURCE_DIR}")
endif()

function(_sonar_metal_header_text path out_var)
  file(READ "${path}" _t)
  string(REPLACE "#pragma once" "" _t "${_t}")
  string(REPLACE "#include \"sonar/core/ds_float.hpp\"" "" _t "${_t}")
  string(REGEX REPLACE "// BEGIN_SONAR_DS_HOST_ONLY.*// END_SONAR_DS_HOST_ONLY" "" _t "${_t}")
  set(${out_var} "${_t}" PARENT_SCOPE)
endfunction()

function(sonar_embed_metal_shader const_name out_header shader_file)
  set(_ds_path "${SONAR_REPO_ROOT}/libs/core/include/sonar/core/ds_float.hpp")
  if(NOT CMAKE_SCRIPT_MODE_FILE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader_file}" "${_ds_path}")
  endif()
  file(READ "${_ds_path}" _ds_text)
  string(REPLACE "#pragma once" "" _ds_text "${_ds_text}")
  string(REGEX REPLACE "// BEGIN_SONAR_DS_HOST_ONLY.*// END_SONAR_DS_HOST_ONLY" "" _ds_text "${_ds_text}")
  file(READ "${shader_file}" _msl_text)
  string(REPLACE "#include \"sonar/core/ds_float.hpp\"" "${_ds_text}" _combined "${_msl_text}")
  foreach(_pair IN LISTS ARGN)
    string(FIND "${_pair}" "=" _eq)
    if(_eq LESS 1)
      message(FATAL_ERROR "sonar_embed_metal_shader: '${_pair}' is not <include name>=<header path>")
    endif()
    string(SUBSTRING "${_pair}" 0 ${_eq} _inc)
    math(EXPR _p0 "${_eq} + 1")
    string(SUBSTRING "${_pair}" ${_p0} -1 _path)
    if(NOT CMAKE_SCRIPT_MODE_FILE)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
    endif()
    _sonar_metal_header_text("${_path}" _h)
    string(FIND "${_combined}" "#include \"${_inc}\"" _at)
    if(_at LESS 0)
      message(FATAL_ERROR "sonar_embed_metal_shader: ${shader_file} does not include \"${_inc}\"")
    endif()
    string(REPLACE "#include \"${_inc}\"" "${_h}" _combined "${_combined}")
  endforeach()
  file(WRITE "${out_header}"
    "// Auto-generated Metal 3 shader source\n#pragma once\nnamespace sonar::metal_shaders {\ninline constexpr const char ${const_name}[] = R\"SONAR_MSL(\n${_combined}\n)SONAR_MSL\";\n}  // namespace sonar::metal_shaders\n")
endfunction()
