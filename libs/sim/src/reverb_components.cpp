// ComponentSum.add of python/gpusonar/sim/reverb_bistatic.py in C++ (sonar-7n1z). See reverb_components.hpp.
// Compiled without fused multiply-adds (libs/sim/CMakeLists.txt), as NumPy computes each product and sum on its own.
#include "sonar/sim/reverb_components.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace sonar::sim {

namespace {

/// The bin of the floor of `t` as NumPy's floor(...).astype(int64) gives it for finite values well inside int64;
/// `ok` false otherwise (NumPy's value is then out of every table range, so it is never used).
inline std::int64_t floor_bin(double t, bool& ok) {
  const double f = std::floor(t);
  ok = std::isfinite(f) && std::abs(f) < 9.0e18;
  return ok ? static_cast<std::int64_t>(f) : 0;
}

}  // namespace

void component_sum_add(const ComponentTables& tab, std::int64_t n, const std::int64_t* comp,
                       const double* time_position, const double* power, const double* direction, const double* shift,
                       const double* variance) {
  if (n <= 0) return;
  const std::int64_t n_t = tab.n_t, cap = tab.capacity;
  for (std::int64_t i = 0; i < n; ++i) {
    if (comp[i] < 0 || comp[i] >= cap) throw std::out_of_range("component_sum_add: a component outside the tables");
  }
  std::vector<double> w_lo(static_cast<std::size_t>(n)), w_hi(static_cast<std::size_t>(n)), w(static_cast<std::size_t>(n));
  std::vector<std::int64_t> i0(static_cast<std::size_t>(n));
  std::vector<std::uint8_t> lo(static_cast<std::size_t>(n)), hi(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    bool finite = false;
    const std::int64_t b = floor_bin(time_position[i], finite);
    const double frac = time_position[i] - static_cast<double>(b);
    const bool ok = power[i] > 0.0 && std::isfinite(power[i]) && finite;
    const bool l = ok && b >= 0 && b < n_t;
    const bool h = ok && b >= -1 && b < n_t - 1;
    i0[i] = b;
    lo[i] = l;
    hi[i] = h;
    w_lo[i] = l ? power[i] * (1.0 - frac) : 0.0;
    w_hi[i] = h ? power[i] * frac : 0.0;
    w[i] = w_lo[i] + w_hi[i];
  }
  // power[cells] += per-cell sums, first the lower bins (_scatter of the lo contributions), then the upper ones.
  std::vector<std::int64_t> touched;
  touched.reserve(static_cast<std::size_t>(n));
  for (int pass = 0; pass < 2; ++pass) {
    touched.clear();
    for (std::int64_t i = 0; i < n; ++i) {
      if (!(pass == 0 ? lo[i] : hi[i])) continue;
      const std::int64_t cell = comp[i] * n_t + i0[i] + pass;
      if (!tab.cell_mark[cell]) {
        tab.cell_mark[cell] = 1;
        touched.push_back(cell);
      }
      tab.cell_sum[cell] += pass == 0 ? w_lo[i] : w_hi[i];
    }
    for (const std::int64_t cell : touched) {
      tab.power[cell] += tab.cell_sum[cell];
      tab.cell_sum[cell] = 0.0;
      tab.cell_mark[cell] = 0;
    }
  }
  // weight, variance, moments: one bincount each over every contribution (zero weights included).
  touched.clear();
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t c = comp[i];
    if (!tab.comp_mark[c]) {
      tab.comp_mark[c] = 1;
      touched.push_back(c);
    }
    double* s = tab.comp_sum + 5 * c;
    s[0] += w[i];
    if (variance != nullptr) s[1] += w[i] * variance[i];
    s[2] += w[i] * direction[3 * i];
    s[3] += w[i] * direction[3 * i + 1];
    s[4] += w[i] * direction[3 * i + 2];
  }
  for (const std::int64_t c : touched) {
    tab.comp_mark[c] = 0;
    double* s = tab.comp_sum + 5 * c;
    tab.weight[c] += s[0];
    if (variance != nullptr) tab.variance[c] += s[1];
    tab.moment[4 * c] += s[2];
    tab.moment[4 * c + 1] += s[3];
    tab.moment[4 * c + 2] += s[4];
    for (int x = 0; x < 5; ++x) s[x] = 0.0;
  }
  // moment[:, 3] += bincount(comp, w * shift): the per-component sums in input order, then added.
  touched.clear();
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t c = comp[i];
    if (!tab.comp_mark[c]) {
      tab.comp_mark[c] = 1;
      touched.push_back(c);
    }
    tab.comp_sum[5 * c] += w[i] * shift[i];
  }
  for (const std::int64_t c : touched) {
    tab.moment[4 * c + 3] += tab.comp_sum[5 * c];
    tab.comp_sum[5 * c] = 0.0;
    tab.comp_mark[c] = 0;
  }
}

}  // namespace sonar::sim
