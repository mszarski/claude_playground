// The impulse trains of the convolution seabed (python/gpusonar/sim/fast_seabed.py `_trains_numpy`, sonar-43ov):
// for every (scatterer, element) pair one delay and two band-edge amplitudes, spread over four fine-grid bins by a
// cubic Lagrange fractional delay. One element per task (OpenMP through parallel_for_host), each writing only its
// own rows, so the result does not depend on the thread count. The NumPy code is the reference; this follows its
// formulas in double precision (float tolerance, not bit identity: the sums run in a different order).
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>

#include "sonar/core/parallel.hpp"

namespace py = pybind11;

namespace {

using ArrD = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrC = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>;

inline double sinc_np(double x) {  // numpy.sinc: sin(pi x) / (pi x)
  if (x == 0.0) return 1.0;
  const double a = 3.14159265358979323846 * x;
  return std::sin(a) / a;
}

}  // namespace

void bind_seabed(py::module_& m) {
  m.def(
      "sim_seabed_trains",
      [](const ArrD& points, const ArrC& a_tx0, const ArrC& a_tx1, const ArrD& ts, const ArrD& r_out, const ArrD& kappa_tx,
         const ArrD& elements, const ArrD& axes, const ArrD& beamwidths, const ArrD& rx_velocity, double sound_speed,
         double ratio0, double ratio1, double alpha0, double alpha1, bool spreading, double fc, double start,
         double fu, double duration, std::int64_t offset, std::int64_t n_fft, int passes, double t_lo, double t_hi,
         double f_mid) {
        const auto P = points.shape(0);
        const auto M = elements.shape(0);
        if (points.ndim() != 2 || points.shape(1) != 3 || elements.ndim() != 2 || elements.shape(1) != 3 ||
            axes.ndim() != 2 || axes.shape(0) != M || axes.shape(1) != 9 || beamwidths.shape(0) != M ||
            a_tx0.shape(0) != P || a_tx1.shape(0) != P || ts.shape(0) != P || r_out.shape(0) != P || kappa_tx.shape(0) != P ||
            rx_velocity.size() != 3 || n_fft <= 0) {
          throw std::invalid_argument("sim_seabed_trains: inconsistent shapes");
        }
        py::array_t<std::complex<double>> h_mid({static_cast<py::ssize_t>(M), static_cast<py::ssize_t>(n_fft)});
        py::array_t<std::complex<double>> h_diff({static_cast<py::ssize_t>(M), static_cast<py::ssize_t>(n_fft)});
        py::array_t<std::int64_t> counts(static_cast<py::ssize_t>(M));
        const double* pt = points.data();
        const auto* t0 = a_tx0.data();
        const auto* t1 = a_tx1.data();
        const double* tsp = ts.data();
        const double* ro = r_out.data();
        const double* ktx = kappa_tx.data();
        const double* ep = elements.data();
        const double* ax = axes.data();
        const double* bw = beamwidths.data();
        const double v[3] = {rx_velocity.data()[0], rx_velocity.data()[1], rx_velocity.data()[2]};
        auto* hm = h_mid.mutable_data();
        auto* hd = h_diff.mutable_data();
        auto* cnt = counts.mutable_data();
        const double ln10_20 = std::log(10.0) / 20.0;
        const double two_pi = 6.283185307179586476925;
        {
          py::gil_scoped_release release;
          sonar::parallel_for_host(M, [&](std::int64_t mi) {
            std::complex<double>* rm = hm + mi * n_fft;
            std::complex<double>* rd = hd + mi * n_fft;
            for (std::int64_t j = 0; j < n_fft; ++j) {
              rm[j] = 0.0;
              rd[j] = 0.0;
            }
            const double* e = ep + 3 * mi;
            const double* b = ax + 9 * mi;          // boresight, az, el
            const double bw_az = bw[2 * mi], bw_el = bw[2 * mi + 1];
            const bool f_az = std::isfinite(bw_az), f_el = std::isfinite(bw_el);
            const bool omni = !f_az && !f_el;
            std::int64_t n_ok = 0;
            for (std::int64_t i = 0; i < P; ++i) {
              const double* q = pt + 3 * i;
              double t = tsp[i], rb = 0.0, dx = 0.0, dy = 0.0, dz = 0.0;
              for (int k = 0; k < passes; ++k) {
                dx = q[0] - (e[0] + v[0] * t);
                dy = q[1] - (e[1] + v[1] * t);
                dz = q[2] - (e[2] + v[2] * t);
                rb = std::sqrt(dx * dx + dy * dy + dz * dz);
                t = tsp[i] + rb / sound_speed;
              }
              const double tau = t - 0.5 * duration;
              if (!(tau >= t_lo && tau <= t_hi)) continue;
              ++n_ok;
              // The direction from the element at the arrival time (as the NumPy code: the last pass's position).
              dx = q[0] - (e[0] + v[0] * t);
              dy = q[1] - (e[1] + v[1] * t);
              dz = q[2] - (e[2] + v[2] * t);
              const double ux = dx / rb, uy = dy / rb, uz = dz / rb;
              double d0 = 1.0, d1 = 1.0;
              if (!omni) {
                const double front = ux * b[0] + uy * b[1] + uz * b[2];
                if (front > 0.0) {
                  const double xa = ux * b[3] + uy * b[4] + uz * b[5];
                  const double xe = ux * b[6] + uy * b[7] + uz * b[8];
                  if (f_az) {
                    d0 *= sinc_np(0.886 * ratio0 * xa / bw_az);
                    d1 *= sinc_np(0.886 * ratio1 * xa / bw_az);
                  }
                  if (f_el) {
                    d0 *= sinc_np(0.886 * ratio0 * xe / bw_el);
                    d1 *= sinc_np(0.886 * ratio1 * xe / bw_el);
                  }
                } else {
                  d0 = d1 = 0.0;
                }
              }
              const double path = ro[i] + rb;
              const double spread = spreading ? 1.0 / (ro[i] * rb) : 1.0;
              const double ph = -two_pi * fc * tau;
              const std::complex<double> phase(std::cos(ph), std::sin(ph));
              const std::complex<double> e0 = t0[i] * (d0 * std::exp(-alpha0 * path * ln10_20) * spread) * phase;
              const std::complex<double> e1 = t1[i] * (d1 * std::exp(-alpha1 * path * ln10_20) * spread) * phase;
              const std::complex<double> w_mid = 0.5 * (e0 + e1);
              // Time compression within the pulse, to first order: kappa = -(v_tx . u_out + v_rx . u_back) / c, a
              // phase ramp -2 pi f_mid kappa (u - T/2) carried by the second train.
              const double kappa = ktx[i] - (v[0] * ux + v[1] * uy + v[2] * uz) / sound_speed;
              const std::complex<double> w_diff = e1 - e0 + w_mid * std::complex<double>(0.0, -two_pi * f_mid * kappa * duration);
              const double xf = (tau - start) * fu;
              const double jf = std::floor(xf);
              const double f = xf - jf;
              const double L[4] = {-f * (f - 1.0) * (f - 2.0) / 6.0, (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0,
                                   -(f + 1.0) * f * (f - 2.0) / 2.0, (f + 1.0) * f * (f - 1.0) / 6.0};
              const auto j0 = static_cast<std::int64_t>(jf) + offset;
              for (int k = 0; k < 4; ++k) {
                const std::int64_t j = j0 - 1 + k;
                if (j < 0 || j >= n_fft) continue;
                rm[j] += w_mid * L[k];
                rd[j] += w_diff * L[k];
              }
            }
            cnt[mi] = n_ok;
          });
        }
        return py::make_tuple(h_mid, h_diff, counts);
      },
      py::arg("points"), py::arg("a_tx0"), py::arg("a_tx1"), py::arg("ts"), py::arg("r_out"), py::arg("kappa_tx"), py::arg("elements"),
      py::arg("axes"), py::arg("beamwidths"), py::arg("rx_velocity"), py::arg("sound_speed"), py::arg("ratio0"),
      py::arg("ratio1"), py::arg("alpha0"), py::arg("alpha1"), py::arg("spreading"), py::arg("fc"), py::arg("start"),
      py::arg("fu"), py::arg("duration"), py::arg("offset"), py::arg("n_fft"), py::arg("passes"), py::arg("t_lo"),
      py::arg("t_hi"), py::arg("f_mid"),
      "Impulse trains [M, n_fft] (mid-band; band-difference plus the first-order time compression) of the convolution seabed (sim/fast_seabed.py), "
      "and the pairs inside the window per element.");
}
