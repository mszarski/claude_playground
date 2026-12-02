#include "sonar/core/platform.hpp"

#if SONAR_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
#include "sonar/core/metal_runtime.hpp"
#endif

namespace sonar {

bool cuda_compiled() {
#if SONAR_HAVE_CUDA
  return true;
#else
  return false;
#endif
}

bool cuda_available() {
#if SONAR_HAVE_CUDA
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
#else
  return false;
#endif
}

int cuda_device_count() {
#if SONAR_HAVE_CUDA
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
#else
  return 0;
#endif
}

const char* cuda_device_name(int device) {
#if SONAR_HAVE_CUDA
  static thread_local cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) return prop.name;
#else
  (void)device;
#endif
  return "";
}

bool metal_compiled() {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  return true;
#else
  return false;
#endif
}

bool metal_available() {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  return metal_runtime_available();
#else
  return false;
#endif
}

int metal_device_count() {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  return metal_runtime_device_count();
#else
  return 0;
#endif
}

const char* metal_device_name(int device) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  return metal_runtime_device_name(device);
#else
  (void)device;
  return "";
#endif
}

}  // namespace sonar
