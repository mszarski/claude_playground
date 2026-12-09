// The accumulation of python/gpusonar/sim/reverb_bistatic.py `ComponentSum.add` in C++ (sonar-7n1z): cells of a
// boundary added into (component, time bin) power and per-component weight, direction/Doppler moments and Doppler
// variance. Bit for bit what the NumPy code gives: every sum NumPy makes with `bincount` (each bin's weights added in
// input order to 0.0, then that sum added to the table) is made the same way here.
#pragma once

#include <cstdint>

namespace sonar::sim {

/// The tables of one ComponentSum (owned by the caller; row-major) and two scratch areas of the same sizes, all zero /
/// unmarked on entry and left so on return.
struct ComponentTables {
  std::int64_t capacity = 0;            ///< components the tables hold
  std::int64_t n_t = 0;                 ///< time bins
  double* power = nullptr;              ///< [capacity * n_t]
  double* weight = nullptr;             ///< [capacity]
  double* moment = nullptr;             ///< [capacity, 4]: direction x, y, z, Doppler shift
  double* variance = nullptr;           ///< [capacity]
  double* cell_sum = nullptr;           ///< scratch [capacity * n_t], zero
  std::uint8_t* cell_mark = nullptr;    ///< scratch [capacity * n_t], zero
  double* comp_sum = nullptr;           ///< scratch [capacity * 5], zero
  std::uint8_t* comp_mark = nullptr;    ///< scratch [capacity], zero
};

/// Add `n` contributions: component `comp` (in [0, capacity)), two-way time in bins from the first bin's centre
/// `time_position` (shared linearly between the two neighbouring bins), `power`, `direction` [n, 3], Doppler `shift`
/// and, when not null, the shift's variance `variance` (then also summed, weighted, into `tables.variance`).
void component_sum_add(const ComponentTables& tables, std::int64_t n, const std::int64_t* comp,
                       const double* time_position, const double* power, const double* direction, const double* shift,
                       const double* variance);

}  // namespace sonar::sim
