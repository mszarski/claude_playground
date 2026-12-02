set(_core_sources
  src/allocator.cpp
  src/platform.cpp
  src/record.cpp)
if(SONAR_HAVE_METAL)
  list(APPEND _core_sources src/metal_runtime.mm)
endif()
add_library(sonar_core ${_core_sources})
add_library(sonar::core ALIAS sonar_core)
target_include_directories(sonar_core PUBLIC include)
target_compile_definitions(sonar_core PUBLIC SONAR_HAVE_CUDA=$<BOOL:${SONAR_HAVE_CUDA}>)
if(SONAR_HAVE_METAL)
  target_compile_definitions(sonar_core PUBLIC SONAR_HAVE_METAL=1)
  target_compile_options(sonar_core PUBLIC $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  target_link_libraries(sonar_core PUBLIC
    "${SONAR_METAL_FRAMEWORK}"
    "${SONAR_FOUNDATION_FRAMEWORK}"
    "${SONAR_ACCELERATE_FRAMEWORK}")
endif()
target_link_libraries(sonar_core PUBLIC Threads::Threads PRIVATE sonar_warnings)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sonar_core PUBLIC OpenMP::OpenMP_CXX)
endif()
if(SONAR_HAVE_CUDA)
  target_link_libraries(sonar_core PUBLIC CUDA::cudart)
endif()
