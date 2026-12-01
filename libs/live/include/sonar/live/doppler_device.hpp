// Device-resident combined map arrays produced by sweep_bank_cuda and consumed directly by detector_cuda.cu
// (sonar-j1f9: avoids downloading and re-uploading the combined map between the bank and multiscale_detect).
// Include only from .cu translation units. Holds no device kernels.
#pragma once

#include <cstdint>

#include "sonar/core/parallel_cuda.hpp"

namespace sonar::live {

struct SweepBankDeviceMaps {
  int device = 0;
  std::int64_t n_b = 0, n_cells = 0, fine_stride = 0, fine_offset = 0;
  DeviceBuffer<float> fine;
  DeviceBuffer<float> cell_mean;
  DeviceBuffer<double> given_level;

  ~SweepBankDeviceMaps() {
    if (fine.data() != nullptr || cell_mean.data() != nullptr || given_level.data() != nullptr) {
      cudaSetDevice(device);
    }
  }
};

}  // namespace sonar::live
