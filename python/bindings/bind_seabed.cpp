// The impulse trains of the convolution seabed (python/gpusonar/sim/fast_seabed.py `_trains_numpy`, sonar-43ov):
// for every (scatterer, element) pair one delay and two band-edge amplitudes, spread over four fine-grid bins by a
// cubic Lagrange fractional delay. One element per task (OpenMP through parallel_for_host), each writing only its
// own rows, so the result does not depend on the thread count. The NumPy code is the reference; this follows its
// formulas in double precision (float tolerance, not bit identity: the sums run in a different order).
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "sonar/core/parallel.hpp"
#include "sonar/core/platform.hpp"
#include "sonar/sim/conv_seabed.hpp"

namespace py = pybind11;
using sonar::Backend;

namespace {

using ArrD = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrC = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>;

inline double sinc_np(double x) {  // numpy.sinc: sin(pi x) / (pi x)
  if (x == 0.0) return 1.0;
  const double a = 3.14159265358979323846 * x;
  return std::sin(a) / a;
}

// The static bed of a `synthesis: convolution` run (sonar-lnnh), with its copy on a CUDA device made at the first CUDA
// ping and kept until the object goes.
struct ConvSeabedPy {
  sonar::sim::ConvBed bed;
#if SONAR_HAVE_CUDA
  std::shared_ptr<sonar::sim::ConvBedCuda> cuda;
  int cuda_device = -1;
#endif
};

double num(const py::dict& d, const char* key) {
  if (!d.contains(key)) throw std::invalid_argument(std::string("sim_conv_seabed: scalar '") + key + "' missing");
  return py::cast<double>(d[key]);
}

void vec3(const py::dict& d, const char* key, double* out) {
  if (!d.contains(key)) throw std::invalid_argument(std::string("sim_conv_seabed: '") + key + "' missing");
  const ArrD a = py::cast<ArrD>(d[key]);
  if (a.size() != 3) throw std::invalid_argument(std::string("sim_conv_seabed: '") + key + "' is three numbers");
  for (int x = 0; x < 3; ++x) out[x] = a.data()[x];
}

// A pattern from (axes [9], beamwidth az, beamwidth el); non-finite beamwidths: that plane omnidirectional.
sonar::sim::ConvPattern pattern(const double* axes, double bw_az, double bw_el) {
  sonar::sim::ConvPattern p{};
  for (int x = 0; x < 9; ++x) p.axes[x] = axes[x];
  p.bw_az = bw_az;
  p.bw_el = bw_el;
  p.has_az = std::isfinite(bw_az) ? 1 : 0;
  p.has_el = std::isfinite(bw_el) ? 1 : 0;
  return p;
}

sonar::sim::ConvPattern pattern_of(const py::dict& d, const char* key) {
  if (!d.contains(key)) throw std::invalid_argument(std::string("sim_conv_seabed: pattern '") + key + "' missing");
  const ArrD a = py::cast<ArrD>(d[key]);
  if (a.size() != 11) throw std::invalid_argument(std::string("sim_conv_seabed: pattern '") + key + "' is 9 axes + 2 widths");
  return pattern(a.data(), a.data()[9], a.data()[10]);
}

sonar::sim::ConvPingInput make_input(const ConvSeabedPy& self, const py::dict& sc, const ArrD& elements, const ArrD& element_patterns,
                       const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& occluder_kinds,
                       const ArrD& occluder_values,
                       const std::optional<py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>>& hidden) {
  namespace ss = sonar::sim;
  ss::ConvPingInput in;
  ss::ConvScalars& s = in.s;
  vec3(sc, "tx_position", s.tx_position);
  vec3(sc, "rx_reference", s.rx_reference);
  vec3(sc, "tx_pos", s.tx_pos);
  vec3(sc, "tx_vel", s.tx_vel);
  vec3(sc, "rx_vel", s.rx_vel);
  vec3(sc, "rx_mean", s.rx_mean);
  s.use_floor = sc.contains("floor") && !sc["floor"].is_none() ? 1 : 0;
  s.floor = s.use_floor ? num(sc, "floor") : 0.0;
  s.floor_tx_on = s.use_floor && sc.contains("floor_tx") && !sc["floor_tx"].is_none() ? 1 : 0;
  s.floor_rx_on = s.use_floor && sc.contains("floor_rx") && !sc["floor_rx"].is_none() ? 1 : 0;
  if (s.floor_tx_on) s.floor_tx = pattern_of(sc, "floor_tx");
  if (s.floor_rx_on) s.floor_rx = pattern_of(sc, "floor_rx");
  s.t_end = num(sc, "t_end");
  s.tx_dir = pattern_of(sc, "tx_dir");
  {
    const ArrD ratios = py::cast<ArrD>(sc["ratios"]);
    const ArrD alphas = py::cast<ArrD>(sc["alphas"]);
    const ArrD minv = py::cast<ArrD>(sc["minv"]);
    const auto K = ratios.size();
    if (K < 2 || K > ss::kConvMaxKnots || alphas.size() != K || minv.size() != K * K) {
      throw std::invalid_argument("sim_conv_seabed: 2 to 4 band knots: ratios [K], alphas [K], minv [K, K]");
    }
    s.n_knots = static_cast<std::int32_t>(K);
    for (py::ssize_t i = 0; i < K; ++i) {
      s.ratio[i] = ratios.data()[i];
      s.alpha[i] = alphas.data()[i];
      for (py::ssize_t k = 0; k < K; ++k) s.minv[k * ss::kConvMaxKnots + i] = minv.data()[k * K + i];
    }
  }
  s.c = num(sc, "c");
  s.fc = num(sc, "fc");
  s.fs = num(sc, "fs");
  s.start = num(sc, "start");
  s.duration = num(sc, "duration");
  s.f_mid = num(sc, "f_mid");
  s.kappa_width = num(sc, "kappa_width");
  s.fu = num(sc, "fu");
  s.t_lo = num(sc, "t_lo");
  s.t_hi = num(sc, "t_hi");
  s.n = static_cast<std::int64_t>(num(sc, "n"));
  s.n_fft = static_cast<std::int64_t>(num(sc, "n_fft"));
  s.offset = static_cast<std::int64_t>(num(sc, "offset"));
  s.U = static_cast<std::int32_t>(num(sc, "U"));
  s.passes = static_cast<std::int32_t>(num(sc, "passes"));
  s.spreading = num(sc, "spreading") != 0.0 ? 1 : 0;
  s.baseband = num(sc, "baseband") != 0.0 ? 1 : 0;
  const int wave = static_cast<int>(num(sc, "wave"));
  if (wave < 0 || wave > 3) throw std::invalid_argument("sim_conv_seabed: wave is 0 CW, 1 LFM, 2 HFM, 3 Gaussian");
  s.wave = static_cast<ss::ConvWave>(wave);
  s.f0 = num(sc, "f0");
  s.f1 = num(sc, "f1");
  s.amplitude = num(sc, "amplitude");
  s.window_alpha = num(sc, "window_alpha");
  if (!(s.kappa_width > 0.0) || !(s.fu > 0.0) || !(s.c > 0.0) || !(s.duration > 0.0)) {
    throw std::invalid_argument("sim_conv_seabed: kappa_width, fu, c and duration must be positive");
  }
  const auto M = elements.ndim() == 2 ? elements.shape(0) : 0;
  if (elements.ndim() != 2 || elements.shape(1) != 3 || element_patterns.ndim() != 2 ||
      element_patterns.shape(0) != M || element_patterns.shape(1) != 11) {
    throw std::invalid_argument("sim_conv_seabed: elements [M, 3], element_patterns [M, 11]");
  }
  in.elements.assign(elements.data(), elements.data() + 3 * M);
  for (py::ssize_t e = 0; e < M; ++e) {
    const double* row = element_patterns.data() + 11 * e;
    in.element_patterns.push_back(pattern(row, row[9], row[10]));
  }
  const auto K = occluder_kinds.size();
  if (occluder_values.size() != 7 * K) throw std::invalid_argument("sim_conv_seabed: occluder_values [K, 7]");
  for (py::ssize_t k = 0; k < K; ++k) {
    const int kind = occluder_kinds.data()[k];
    if (kind < 0 || kind > 2) throw std::invalid_argument("sim_conv_seabed: occluder kind 0 sphere, 1 box, 2 capsule");
    ss::Occluder o;
    o.kind = static_cast<ss::OccluderKind>(kind);
    for (int x = 0; x < 7; ++x) o.v[x] = occluder_values.data()[7 * k + x];
    in.occluders.push_back(o);
  }
  if (hidden) {
    if (hidden->size() != self.bed.size()) throw std::invalid_argument("sim_conv_seabed: hidden [P]");
    in.hidden.assign(hidden->data(), hidden->data() + hidden->size());
  }
  return in;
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

  py::class_<ConvSeabedPy, std::shared_ptr<ConvSeabedPy>>(m, "SimConvSeabed",
      "The static scatterers of the convolution seabeds of a run (sim/fast_seabed.py, sonar-lnnh): positions [P, 3], "
      "complex amplitudes [P], unit normals [P, 3] (NaN rows: a horizontal bed). `ping` makes one ping's echoes on the "
      "host or on CUDA, where the bed is uploaded once and kept for the object's life.")
      .def(py::init([](const ArrD& positions, const ArrC& amplitudes, const ArrD& normals) {
             const auto P = amplitudes.size();
             if (positions.ndim() != 2 || positions.shape(1) != 3 || positions.shape(0) != P || normals.ndim() != 2 ||
                 normals.shape(1) != 3 || normals.shape(0) != P) {
               throw std::invalid_argument("SimConvSeabed: positions [P, 3], amplitudes [P], normals [P, 3]");
             }
             auto self = std::make_shared<ConvSeabedPy>();
             self->bed.positions.assign(positions.data(), positions.data() + 3 * P);
             self->bed.amplitudes.assign(amplitudes.data(), amplitudes.data() + P);
             self->bed.normals.assign(normals.data(), normals.data() + 3 * P);
             for (const double v : self->bed.normals) {
               if (std::isfinite(v)) {
                 self->bed.any_normal = true;
                 break;
               }
             }
             return self;
           }),
           py::arg("positions"), py::arg("amplitudes"), py::arg("normals"))
      .def("__len__", [](const ConvSeabedPy& self) { return self.bed.size(); })
      .def(
          "floor_candidates",
          [](const ConvSeabedPy& self, const py::dict& sc, const ArrD& elements, const ArrD& element_patterns) {
            const py::array_t<std::int32_t> no_kinds(0);
            const ArrD no_values(std::vector<py::ssize_t>{0, 7});
            const sonar::sim::ConvPingInput in = make_input(self, sc, elements, element_patterns, no_kinds, no_values, std::nullopt);
            std::vector<std::uint8_t> keep(static_cast<std::size_t>(self.bed.size()));
            {
              py::gil_scoped_release release;
              sonar::sim::conv_seabed_floor_mask(self.bed, in, keep.data());
            }
            std::vector<std::int64_t> idx;
            for (std::int64_t i = 0; i < self.bed.size(); ++i) {
              if (keep[static_cast<std::size_t>(i)]) idx.push_back(i);
            }
            py::array_t<std::int64_t> out(static_cast<py::ssize_t>(idx.size()));
            std::copy(idx.begin(), idx.end(), out.mutable_data());
            return out;
          },
          py::arg("scalars"), py::arg("elements"), py::arg("element_patterns"),
          "Indices of the bed points with an amplitude above the beam floor (before shadows): where `ping`'s caller "
          "tests mesh occluders (sim/fast_seabed.py).")
      .def(
          "ping",
          [](ConvSeabedPy& self, const py::dict& sc, const ArrD& elements, const ArrD& element_patterns,
             const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& occluder_kinds,
             const ArrD& occluder_values, const std::optional<py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>>& hidden,
             Backend backend, int device) {
            namespace ss = sonar::sim;
            namespace ss = sonar::sim;
            ss::ConvPingInput in = make_input(self, sc, elements, element_patterns, occluder_kinds, occluder_values, hidden);
            const ss::ConvScalars& s = in.s;
            const auto M = static_cast<py::ssize_t>(in.n_elements());
            // Test hook: the Metal path's single-precision pairs, run on the host (conv_seabed_float.hpp).
            const bool emulate_float = sc.contains("float_pairs") && num(sc, "float_pairs") != 0.0;
            const bool cplx = s.baseband != 0;
            py::array out = cplx ? py::array(py::array_t<std::complex<float>>({M, static_cast<py::ssize_t>(s.n)}))
                                 : py::array(py::array_t<float>({M, static_cast<py::ssize_t>(s.n)}));
            float* out_r = cplx ? nullptr : static_cast<float*>(out.mutable_data());
            auto* out_c = cplx ? static_cast<std::complex<float>*>(out.mutable_data()) : nullptr;
            ss::ConvStats st;
            {
              py::gil_scoped_release release;
              if (backend == Backend::Host && emulate_float) {
                ss::conv_seabed_ping_float_host(self.bed, in, out_r, out_c, &st);
              } else if (backend == Backend::Host) {
                ss::conv_seabed_ping_host(self.bed, in, out_r, out_c, &st);
              } else if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
                if (!self.cuda || self.cuda_device != device) {
                  self.cuda.reset();
                  self.cuda = ss::conv_seabed_upload_cuda(self.bed, device);
                  self.cuda_device = device;
                }
                ss::conv_seabed_ping_cuda(*self.cuda, in, out_r, out_c, &st);
#else
                throw std::runtime_error("sim_conv_seabed: built without the CUDA backend");
#endif
              } else {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
                ss::conv_seabed_ping_metal(self.bed, in, out_r, out_c, &st, device);
#else
                throw std::runtime_error("sim_conv_seabed: built without the Metal backend");
#endif
              }
            }
            py::dict stats;
            stats["points"] = st.points;
            stats["kept"] = st.kept;
            stats["pairs"] = st.pairs;
            stats["bins"] = st.bins;
            return py::make_tuple(out, stats);
          },
          py::arg("scalars"), py::arg("elements"), py::arg("element_patterns"), py::arg("occluder_kinds"),
          py::arg("occluder_values"), py::arg("hidden") = py::none(), py::arg("backend") = Backend::Host,
          py::arg("device") = 0,
          "One ping of the bed's echoes: (array [M, n] float32 (real records) or complex64 (baseband), stats dict "
          "points, kept, pairs, bins). `scalars` as sim/fast_seabed.py `_cpp_scalars` builds them.");
}
