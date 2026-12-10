set(_sim_sources src/synth.cpp src/conv_seabed.cpp src/reverb.cpp src/paths.cpp src/penetration.cpp src/passive_stream.cpp src/refraction.cpp src/refraction_bed.cpp src/own_rays.cpp src/own_rays3d.cpp src/mesh_targets.cpp src/acoustic_laws.cpp src/reverb_components.cpp src/occluders.cpp src/mesh_float.cpp)
if(SONAR_HAVE_CUDA)
  list(APPEND _sim_sources src/synth_cuda.cu src/reverb_cuda.cu src/mesh_cuda.cu src/passive_cuda.cu src/conv_seabed_cuda.cu)
endif()
if(SONAR_HAVE_METAL)
  sonar_embed_metal_shader(kSynthMetalSource "${CMAKE_CURRENT_BINARY_DIR}/synth_metal_shader_src.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/synth_metal.metal")
  sonar_embed_metal_shader(kReverbMetalSource "${CMAKE_CURRENT_BINARY_DIR}/reverb_metal_shader_src.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/reverb_metal.metal")
  sonar_embed_metal_shader(kConvSeabedMetalSource "${CMAKE_CURRENT_BINARY_DIR}/conv_seabed_metal_shader_src.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/conv_seabed_metal.metal"
    "sonar/sim/conv_fft_float.hpp=${CMAKE_CURRENT_SOURCE_DIR}/include/sonar/sim/conv_fft_float.hpp")
  # sonar-jc0k: shaders whose arithmetic lives in a header shared with the host emulation (inlined, see
  # cmake/SonarEmbedMetal.cmake).
  sonar_embed_metal_shader(kPassiveMetalSource "${CMAKE_CURRENT_BINARY_DIR}/passive_metal_shader_src.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/passive_metal.metal"
    "sonar/sim/passive_float.hpp=${CMAKE_CURRENT_SOURCE_DIR}/include/sonar/sim/passive_float.hpp")
  sonar_embed_metal_shader(kMeshMetalSource "${CMAKE_CURRENT_BINARY_DIR}/mesh_metal_shader_src.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/mesh_metal.metal"
    "sonar/sim/mesh_float.hpp=${CMAKE_CURRENT_SOURCE_DIR}/include/sonar/sim/mesh_float.hpp")
  list(APPEND _sim_sources src/synth_metal.mm src/reverb_metal.mm src/conv_seabed_metal.mm src/passive_metal.mm src/mesh_metal.mm)
endif()
add_library(sonar_sim ${_sim_sources})
add_library(sonar::sim ALIAS sonar_sim)
target_include_directories(sonar_sim PUBLIC include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(sonar_sim SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party/pocketfft)
target_link_libraries(sonar_sim PUBLIC sonar::core PRIVATE sonar::dsp sonar_warnings)
if(SONAR_HAVE_CUDA)
  # cuFFT for the convolution seabed's FFTs (conv_seabed_cuda.cu, sonar-lnnh): part of the CUDA toolkit, already linked
  # by libs/dsp; not a new dependency.
  target_link_libraries(sonar_sim PRIVATE CUDA::cufft)
endif()
# penetration.cpp, refraction.cpp, own_rays.cpp, mesh_targets.cpp and acoustic_laws.cpp follow NumPy's operation order
# (G-13 engine parity; sonar-xp9i, sonar-1b94, sonar-c0gl, sonar-wn94): no fused multiply-adds.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/penetration.cpp src/refraction.cpp src/refraction_bed.cpp src/own_rays.cpp src/own_rays3d.cpp src/mesh_targets.cpp src/acoustic_laws.cpp src/reverb_components.cpp src/occluders.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
