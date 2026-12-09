cmake_minimum_required(VERSION 3.24)
project(gpusonar VERSION 0.1.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
set(SONAR_ENABLE_CUDA "AUTO" CACHE STRING "Build the CUDA backend: AUTO, ON or OFF")
set_property(CACHE SONAR_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)
set(SONAR_ENABLE_METAL "AUTO" CACHE STRING "Build the Apple Metal backend: AUTO, ON or OFF")
set_property(CACHE SONAR_ENABLE_METAL PROPERTY STRINGS AUTO ON OFF)
option(SONAR_BUILD_TESTS "Build the GoogleTest suites" ON)
option(SONAR_BUILD_PYTHON "Build the pybind11 module" ON)
option(SONAR_BUILD_HOLOSCAN "Build the Holoscan operators (needs the Holoscan SDK)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Fortran Bellhop / Bellhop3D (GPL-3) fetched at the pinned revision and built as separate programs (never linked):
# options SONAR_BUILD_BELLHOP (default ON) and SONAR_BELLHOP_SOURCE_DIR; cmake/BellhopProgram.cmake (sonar-vuey).
include(BellhopProgram)

# ---------------------------------------------------------------------------
# CUDA backend. The kernels are written once and compiled for host and device;
# see docs/DECISIONS.md A-03.
# ---------------------------------------------------------------------------
set(SONAR_HAVE_CUDA OFF)
if(NOT SONAR_ENABLE_CUDA STREQUAL "OFF")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # sonar-lnnh: build device code for the job's GPUs (T4 sm_75, A100 sm_80, A10G sm_86, L4 sm_89; PTX of sm_89 for
    # newer ones). Without it nvcc 12 builds sm_52 only and the driver JIT-compiles every kernel at the first launch of a
    # process: the 6 to 7 s first CUDA ping. -DCMAKE_CUDA_ARCHITECTURES=... or CUDAARCHS overrides.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    set(SONAR_HAVE_CUDA ON)
  elseif(SONAR_ENABLE_CUDA STREQUAL "ON")
    message(FATAL_ERROR "SONAR_ENABLE_CUDA=ON but no CUDA compiler was found")
  endif()
endif()
message(STATUS "gpusonar: CUDA backend ${SONAR_HAVE_CUDA}")

# ---------------------------------------------------------------------------
# Apple Metal 3 + Accelerate backend (macOS / Apple Silicon unified memory).
# ---------------------------------------------------------------------------
set(SONAR_HAVE_METAL OFF)
if(NOT SONAR_ENABLE_METAL STREQUAL "OFF")
  if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
    find_library(SONAR_METAL_FRAMEWORK Metal)
    find_library(SONAR_FOUNDATION_FRAMEWORK Foundation)
    find_library(SONAR_ACCELERATE_FRAMEWORK Accelerate)
    if(SONAR_METAL_FRAMEWORK AND SONAR_FOUNDATION_FRAMEWORK AND SONAR_ACCELERATE_FRAMEWORK)
      set(SONAR_HAVE_METAL ON)
    elseif(SONAR_ENABLE_METAL STREQUAL "ON")
      message(FATAL_ERROR "SONAR_ENABLE_METAL=ON requires macOS / Apple Metal framework")
    endif()
  elseif(SONAR_ENABLE_METAL STREQUAL "ON")
    message(FATAL_ERROR "SONAR_ENABLE_METAL=ON requires macOS / Apple Metal framework")
  endif()
endif()
message(STATUS "gpusonar: Metal backend ${SONAR_HAVE_METAL}")

# Embed ds_float.hpp + a standalone .metal shader into a generated C++ header for .mm translation units.
function(sonar_embed_metal_shader const_name out_header shader_file)
  set(_ds_path "${CMAKE_SOURCE_DIR}/libs/core/include/sonar/core/ds_float.hpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader_file}" "${_ds_path}")
  file(READ "${_ds_path}" _ds_text)
  string(REPLACE "#pragma once" "" _ds_text "${_ds_text}")
  string(REGEX REPLACE "// BEGIN_SONAR_DS_HOST_ONLY.*// END_SONAR_DS_HOST_ONLY" "" _ds_text "${_ds_text}")
  file(READ "${shader_file}" _msl_text)
  string(REPLACE "#include \"sonar/core/ds_float.hpp\"" "${_ds_text}" _combined "${_msl_text}")
  file(WRITE "${out_header}"
    "// Auto-generated Metal 3 shader source\n#pragma once\nnamespace sonar::metal_shaders {\ninline constexpr const char ${const_name}[] = R\"SONAR_MSL(\n${_combined}\n)SONAR_MSL\";\n}  // namespace sonar::metal_shaders\n")
endfunction()

find_package(Threads REQUIRED)
find_package(OpenMP COMPONENTS CXX)
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(sonar_warnings INTERFACE)
target_compile_options(sonar_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion>
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion>)

# ---------------------------------------------------------------------------
# Libraries
# ---------------------------------------------------------------------------
add_subdirectory(libs/core)
add_subdirectory(libs/io)
add_subdirectory(libs/sim)
add_subdirectory(libs/dsp)
add_subdirectory(libs/recon)
add_subdirectory(libs/detect)
add_subdirectory(libs/live)

# The long-range chain as a standalone program (no Python at run time).
add_executable(sonar_live_app apps/sonar_live.cpp)
set_target_properties(sonar_live_app PROPERTIES OUTPUT_NAME sonar_live RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
target_link_libraries(sonar_live_app PRIVATE sonar::live sonar::io Threads::Threads sonar_warnings)

# The same chain as C++ Holoscan operators and an application of them. Needs the Holoscan SDK's
# C++ package (headers and CMake files; the Python wheel alone does not carry them).
if(SONAR_BUILD_HOLOSCAN)
  find_package(holoscan REQUIRED CONFIG PATHS "/opt/nvidia/holoscan")
  add_library(sonar_holoscan_ops libs/holoscan_ops/src/operators.cpp)
  add_library(sonar::holoscan_ops ALIAS sonar_holoscan_ops)
  target_include_directories(sonar_holoscan_ops PUBLIC libs/holoscan_ops/include)
  target_link_libraries(sonar_holoscan_ops PUBLIC sonar::live sonar::io holoscan::core Threads::Threads)
  add_executable(sonar_live_holoscan apps/sonar_live_holoscan.cpp)
  set_target_properties(sonar_live_holoscan PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  target_link_libraries(sonar_live_holoscan PRIVATE sonar::holoscan_ops)
endif()

# Motion estimation needs Ceres Solver (BSD). Ceres can be built with SuiteSparse, which
# is GPL; the Ubuntu package is. This project does not link copyleft code into the core
# without the owner's sign-off, so such a Ceres is refused unless explicitly allowed.
# Build Ceres with -DSUITESPARSE=OFF and point SONAR_CERES_DIR (or CMAKE_PREFIX_PATH) at it.
set(SONAR_CERES_DIR "/opt/ceres-nosuitesparse" CACHE PATH "Install prefix of a Ceres built without SuiteSparse")
option(SONAR_ALLOW_SUITESPARSE "Allow a Ceres that links SuiteSparse (GPL)" OFF)
set(SONAR_HAVE_MOTION OFF)
find_package(Ceres QUIET CONFIG PATHS "${SONAR_CERES_DIR}" NO_DEFAULT_PATH)
if(NOT Ceres_FOUND)
  find_package(Ceres QUIET CONFIG)
endif()
if(Ceres_FOUND)
  if("SuiteSparse" IN_LIST CERES_COMPILED_COMPONENTS AND NOT SONAR_ALLOW_SUITESPARSE)
    message(WARNING "gpusonar: the Ceres found at ${Ceres_DIR} links SuiteSparse (GPL). "
                    "Motion estimation is NOT built. Build Ceres with -DSUITESPARSE=OFF, or set "
                    "-DSONAR_ALLOW_SUITESPARSE=ON if the project owner has agreed.")
  else()
    set(SONAR_HAVE_MOTION ON)
    add_subdirectory(libs/motion)
  endif()
endif()
message(STATUS "gpusonar: motion estimation ${SONAR_HAVE_MOTION} (Ceres: ${Ceres_DIR})")

if(SONAR_BUILD_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE _pybind11_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  find_package(pybind11 CONFIG REQUIRED HINTS "${_pybind11_dir}")
  add_subdirectory(python/bindings)
endif()

if(SONAR_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_subdirectory(tests/cpp)
  if(SONAR_BUILD_PYTHON)
    add_test(NAME pytest
      COMMAND "${Python3_EXECUTABLE}" -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/tests/python"
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(pytest PROPERTIES
      ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python")
  endif()
endif()
