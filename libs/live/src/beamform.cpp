#include "sonar/live/beamform.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

#include <Eigen/Dense>

#include "sonar/core/parallel.hpp"
#include "sonar/dsp/exec_host.hpp"
#include "sonar/dsp/fft.hpp"
#include "sonar/live/beamform_batched.hpp"
#include "sonar/live/live_metal.hpp"

namespace sonar::live {

#if SONAR_HAVE_CUDA
// beamform_cuda.cu: the batched formulation on the device.
void farfield_cuda(const float* samples, const float* w, const double* tau, std::int64_t n, std::int64_t n_el,
                   std::int64_t n_b, double df, double fc, float* out, BeamformProfile& profile, int device);
MvdrBatchedStatus mvdr_cuda(const MvdrBatchedInput& in, float* out, BeamformProfile& profile, int device);
#endif

namespace {
BeamformProfile g_beamform_profile;
}  // namespace

BeamformProfile beamform_profile() { return g_beamform_profile; }
void beamform_profile_reset() { g_beamform_profile = BeamformProfile{}; }

namespace {

constexpr double kPi = 3.14159265358979323846;
using Cf = std::complex<float>;
using Cd = std::complex<double>;
using MatCf = Eigen::Matrix<Cf, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatCd = Eigen::MatrixXcd;

void require_conditioned(const PingRecord& record, const char* who) {
  const Samples& s = record.samples;
  if (!s.is_complex()) throw std::invalid_argument(std::string(who) + ": the record must be complex baseband and pulse compressed (live::prepare)");
  if (s.n_channels < 2 || s.n_samples < 2) throw std::invalid_argument(std::string(who) + ": needs at least two channels and two samples");
  if (static_cast<std::int64_t>(record.geometry.rx.size()) != s.n_channels) {
    throw std::invalid_argument(std::string(who) + ": one receive element per channel is required");
  }
  if (s.data.size() != s.expected_size()) throw std::invalid_argument(std::string(who) + ": sample block does not match its shape");
}

// Direction of largest extent of the points about their mean (unit vector, sign arbitrary).
Vec3d principal_axis(const std::vector<Vec3d>& positions, const Vec3d& centre) {
  Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
  for (const Vec3d& p : positions) {
    const Eigen::Vector3d d(p.x - centre.x, p.y - centre.y, p.z - centre.z);
    scatter += d * d.transpose();
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(scatter);
  const Eigen::Vector3d v = eig.eigenvectors().col(2);   // eigenvalues come in increasing order
  return {v[0], v[1], v[2]};
}

// Frequency of FFT bin k as a signed multiple of the bin spacing (the order numpy.fft.fftfreq uses).
std::int64_t signed_bin(std::int64_t k, std::int64_t n) { return k < (n + 1) / 2 ? k : k - n; }

// Every channel's spectrum, [channels][samples] row major.
std::vector<Cf> spectra(const Samples& s) {
  const auto n = static_cast<std::size_t>(s.n_samples);
  std::vector<Cf> out(static_cast<std::size_t>(s.n_channels) * n);
  parallel_for_host(s.n_channels, [&](std::int64_t c) {
    Cf* row = out.data() + static_cast<std::size_t>(c) * n;
    std::copy(s.channel_complex(c), s.channel_complex(c) + n, row);
    dsp::fft(row, n, false);
  });
  return out;
}

BeamMap empty_map(const PingRecord& record, const std::vector<double>& bearings) {
  const Samples& s = record.samples;
  BeamMap m;
  m.n_bearings = static_cast<std::int64_t>(bearings.size());
  m.n_samples = s.n_samples;
  m.bearings = bearings;
  m.data.assign(bearings.size() * static_cast<std::size_t>(s.n_samples), Cf{});
  m.times.resize(static_cast<std::size_t>(s.n_samples));
  m.ranges.resize(m.times.size());
  for (std::size_t i = 0; i < m.times.size(); ++i) {
    m.times[i] = s.start_time + static_cast<double>(i) / s.sample_rate;
    m.ranges[i] = 0.5 * record.environment.sound_speed * m.times[i];
  }
  // The replica hangs over the end of the record for the last pulse length.
  const auto pulse = static_cast<std::int64_t>(std::ceil(record.transmit.waveform.duration * s.sample_rate));
  m.n_valid = std::max<std::int64_t>(s.n_samples - pulse, 1);
  return m;
}

Vec3d receive_centre(const PingRecord& record, std::vector<Vec3d>* positions) {
  const auto n = record.geometry.rx.size();
  if (!n) throw std::invalid_argument("array_origin: needs receive elements");
  Vec3d centre{};
  for (std::size_t i = 0; i < n; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    const Vec3d p = world_position(record.geometry.rx_pose, lever);
    if (positions) positions->push_back(p);
    centre += p / static_cast<double>(n);
  }
  return centre;
}

}  // namespace

Vec3d array_origin(const PingRecord& record) { return receive_centre(record, nullptr); }

ArrayAxes array_axes(const PingRecord& record) {
  const auto n = record.geometry.rx.size();
  if (n < 2) throw std::invalid_argument("array_axes: needs at least two receive elements");
  ArrayAxes f;
  f.positions.reserve(n);
  f.origin = receive_centre(record, &f.positions);
  f.forward = world_direction(record.geometry.rx_pose, record.geometry.rx[0].boresight);
  Vec3d a = principal_axis(f.positions, f.origin);
  a = a - f.forward * dot(a, f.forward);
  if (!(norm(a) > 0.0)) throw std::invalid_argument("array_axes: the elements run along the boresight");
  a = normalized(a);
  f.across = dot(f.positions[n - 1] - f.positions[0], a) < 0.0 ? -a : a;
  f.normal = cross(f.forward, f.across);
  return f;
}

std::vector<float> aperture_weights(const PingRecord& record, const std::string& window) {
  if (window != "rect" && window != "hann" && window != "hamming") {
    throw std::invalid_argument("unknown aperture window '" + window + "' (rect, hann or hamming)");
  }
  const ArrayAxes f = array_axes(record);
  const auto n = f.positions.size();
  std::vector<float> w(n, 1.0F);
  if (window == "rect") return w;
  const Vec3d axis = principal_axis(f.positions, f.origin);
  std::vector<double> u(n);
  double lo = 1e300, hi = -1e300;
  for (std::size_t i = 0; i < n; ++i) {
    u[i] = dot(f.positions[i] - f.origin, axis);
    lo = std::min(lo, u[i]);
    hi = std::max(hi, u[i]);
  }
  const double span = hi - lo, pitch = span / static_cast<double>(n - 1);
  for (std::size_t i = 0; i < n; ++i) {
    const double x = u[i] / (span + pitch);   // in (-0.5, 0.5)
    const double c = std::cos(kPi * x);
    w[i] = static_cast<float>(window == "hann" ? c * c : 0.54 + 0.46 * std::cos(2.0 * kPi * x));
  }
  return w;
}

std::vector<double> steering_delays(const PingRecord& record, const std::vector<double>& bearings) {
  const ArrayAxes f = array_axes(record);
  const auto n = f.positions.size();
  std::vector<double> tau(bearings.size() * n);
  for (std::size_t b = 0; b < bearings.size(); ++b) {
    const Vec3d u = f.forward * std::cos(bearings[b]) + f.across * std::sin(bearings[b]);
    for (std::size_t e = 0; e < n; ++e) tau[b * n + e] = dot(u, f.positions[e] - f.origin) / record.environment.sound_speed;
  }
  return tau;
}

std::vector<double> MvdrWeights::response(std::int64_t b0, double r_lo, double r_hi) const {
  std::vector<double> out(static_cast<std::size_t>(n_b), 0.0);
  if (n_sub < 1 || n_blocks < 1 || n_b < 1 || ranges.empty()) return out;
  const auto last = static_cast<std::int64_t>(ranges.size()) - 1;
  auto i0 = static_cast<std::int64_t>(std::lower_bound(ranges.begin(), ranges.end(), r_lo) - ranges.begin());
  auto i1 = static_cast<std::int64_t>(std::upper_bound(ranges.begin(), ranges.end(), r_hi) - ranges.begin()) - 1;
  i0 = std::clamp<std::int64_t>(i0, 0, last);
  i1 = std::clamp<std::int64_t>(i1, 0, last);
  const std::int64_t k0 = std::min(i0 / block, n_blocks - 1), k1 = std::min(std::max(i1, i0) / block, n_blocks - 1);
  for (std::int64_t src = b0 - 1; src <= b0 + 1; ++src) {
    if (src < 0 || src >= n_b) continue;
    for (std::int64_t s = 0; s < n_sub; ++s) {
      std::vector<std::complex<double>> a(static_cast<std::size_t>(n_el));
      for (std::int64_t e = 0; e < n_el; ++e) {
        a[static_cast<std::size_t>(e)] = std::polar(1.0, 2.0 * 3.14159265358979323846 * f_abs[static_cast<std::size_t>(s)] *
                                                             tau[static_cast<std::size_t>(src * n_el + e)]);
      }
      for (std::int64_t i = k0; i <= k1; ++i) {
        for (std::int64_t b = 0; b < n_b; ++b) {
          const std::complex<float>* c = coeff.data() + ((s * n_blocks + i) * n_b + b) * n_el;
          std::complex<double> g(0.0, 0.0);
          for (std::int64_t e = 0; e < n_el; ++e) g += std::complex<double>(c[e]) * a[static_cast<std::size_t>(e)];
          g /= static_cast<double>(n_el);
          out[static_cast<std::size_t>(b)] = std::max(out[static_cast<std::size_t>(b)], std::norm(g));
        }
      }
    }
  }
  for (double& v : out) v = std::min(v, 1.0);
  return out;
}

std::int64_t mvdr_wng_limit(const std::complex<double>* r, std::int64_t n_el, double load, double kappa,
                            const std::complex<double>* a, std::int64_t n_b, std::complex<float>* coeff) {
  if (!(kappa > 0.0) || !std::isfinite(kappa)) return 0;
  std::int64_t done = 0;
  Eigen::VectorXd lam;
  MatCd u;
  bool have = false;
  for (std::int64_t b = 0; b < n_b; ++b) {
    std::complex<float>* cf = coeff + b * n_el;
    double norm = 0.0;
    for (std::int64_t e = 0; e < n_el; ++e) norm += std::norm(std::complex<double>(cf[e]));
    norm /= static_cast<double>(n_el);                                  // |n_el conj(w)|^2 / n_el = n_el |w|^2
    if (!(norm > kappa)) continue;
    if (!have) {
      MatCd m(n_el, n_el);
      for (std::int64_t p = 0; p < n_el; ++p) {
        for (std::int64_t q = 0; q < n_el; ++q) m(p, q) = r[p * n_el + q];
      }
      const Eigen::SelfAdjointEigenSolver<MatCd> eig(m);
      lam = eig.eigenvalues();
      u = eig.eigenvectors();
      have = true;
    }
    Eigen::VectorXcd av(n_el);
    for (std::int64_t e = 0; e < n_el; ++e) av[e] = a[b * n_el + e];
    const Eigen::VectorXcd c = u.adjoint() * av;
    Eigen::VectorXd c2(n_el);
    for (std::int64_t e = 0; e < n_el; ++e) c2[e] = std::norm(c[e]);
    const auto gain = [&](double d) {                                   // n_el |w|^2 with loading d
      double num = 0.0, den = 0.0;
      for (std::int64_t e = 0; e < n_el; ++e) {
        const double v = 1.0 / (std::max(lam[e], 0.0) + d);
        num += c2[e] * v * v;
        den += c2[e] * v;
      }
      return static_cast<double>(n_el) * num / (den * den);
    };
    double lo = std::max(load, 1e-300), hi = lo;
    for (int t = 0; t < 40 && gain(hi) > kappa; ++t) hi *= 10.0;
    for (int t = 0; t < 60; ++t) {
      const double mid = std::sqrt(lo * hi);
      if (gain(mid) > kappa) lo = mid; else hi = mid;
    }
    Eigen::VectorXcd v(n_el);
    for (std::int64_t e = 0; e < n_el; ++e) v[e] = c[e] / (std::max(lam[e], 0.0) + hi);
    const Eigen::VectorXcd z = u * v;                                   // (R + hi I)^-1 a
    const std::complex<double> g = av.dot(z);                           // a^H z
    for (std::int64_t e = 0; e < n_el; ++e) cf[e] = std::complex<float>(static_cast<double>(n_el) * std::conj(z[e] / g));
    ++done;
  }
  return done;
}

BeamMap BeamMap::valid() const {
  const std::int64_t n = n_valid > 0 ? std::min(n_valid, n_samples) : n_samples;
  BeamMap m;
  m.n_bearings = n_bearings;
  m.n_samples = m.n_valid = n;
  m.bearings = bearings;
  m.times.assign(times.begin(), times.begin() + n);
  m.ranges.assign(ranges.begin(), ranges.begin() + n);
  m.weights = weights;
  m.data.resize(static_cast<std::size_t>(n_bearings * n));
  for (std::int64_t b = 0; b < n_bearings; ++b) std::copy(row(b), row(b) + n, m.data.begin() + b * n);
  return m;
}

BeamMap farfield_beamform(const PingRecord& record, const std::vector<double>& bearings, const std::string& window,
                          Backend backend, int device, bool batched) {
  require_conditioned(record, "farfield_beamform");
  const Samples& s = record.samples;
  const std::int64_t n = s.n_samples, n_el = s.n_channels;
  const std::vector<float> w = aperture_weights(record, window);
  const std::vector<double> tau = steering_delays(record, bearings);
  const double df = s.sample_rate / static_cast<double>(n), fc = s.center_frequency;
  BeamMap out = empty_map(record, bearings);
  (void)device;
#if !SONAR_HAVE_CUDA
  if (backend == Backend::Cuda) throw std::runtime_error("farfield_beamform: built without the CUDA backend");
#endif
#if !(defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL)
  if (backend == Backend::Metal) throw std::runtime_error("farfield_beamform: built without the Metal backend");
#endif
  if (backend == Backend::Cuda || backend == Backend::Metal || batched) {
    auto* data = reinterpret_cast<float*>(out.data.data());
    if (out.n_bearings == 0) return out;
    if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
      farfield_cuda(s.data.data(), w.data(), tau.data(), n, n_el, out.n_bearings, df, fc, data, g_beamform_profile, device);
#endif
    } else if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
      farfield_metal(s.data.data(), w.data(), tau.data(), n, n_el, out.n_bearings, df, fc, data, g_beamform_profile, device);
#endif
    } else {
      dsp::HostExec ex;
      farfield_batched(ex, s.data.data(), w.data(), tau.data(), n, n_el, out.n_bearings, df, fc, data, g_beamform_profile);
    }
    return out;
  }
  const std::vector<Cf> x = spectra(s);
  parallel_for_host(out.n_bearings, [&](std::int64_t b) {
    Cf* acc = out.data.data() + b * n;
    for (std::int64_t e = 0; e < n_el; ++e) {
      const double t = tau[static_cast<std::size_t>(b * n_el + e)];
      const float we = w[static_cast<std::size_t>(e)];
      const Cf* xe = x.data() + e * n;
      // The steering phase is linear in the bin index: step a phasor instead of taking a sine
      // and cosine per bin, and set it afresh every so often so rounding cannot build up.
      const Cd step = std::polar(1.0, -2.0 * kPi * df * t);
      Cd phasor;
      for (std::int64_t k = 0; k < n; ++k) {
        if ((k & 63) == 0 || k == (n + 1) / 2) {
          phasor = std::polar(1.0, -2.0 * kPi * (fc + static_cast<double>(signed_bin(k, n)) * df) * t);
        } else {
          phasor *= step;
        }
        acc[k] += we * xe[k] * Cf(static_cast<float>(phasor.real()), static_cast<float>(phasor.imag()));
      }
    }
    dsp::fft(acc, static_cast<std::size_t>(n), true);
  });
  return out;
}

void mvdr_subband_weights(std::int64_t n, double sample_rate, double lo, double hi, std::int64_t n_subbands,
                          std::vector<std::int32_t>& band, std::vector<float>& weight) {
  band.assign(static_cast<std::size_t>(n), -1);
  weight.assign(static_cast<std::size_t>(n), 0.0F);
  const double bin_hz = 1.0 / (static_cast<double>(n) * (1.0 / sample_rate));
  const double width = (hi - lo) / static_cast<double>(n_subbands);
  const double first = lo + 0.5 * width, last = lo + (static_cast<double>(n_subbands) - 0.5) * width;
  for (std::int64_t i = 0; i < n; ++i) {
    const double f = static_cast<double>(signed_bin(i, n)) * bin_hz;
    if (!(f >= lo && f < hi)) continue;
    const auto at = static_cast<std::size_t>(i);
    if (f < first) {
      band[at] = 0;
      weight[at] = 1.0F;
    } else if (f >= last) {
      band[at] = static_cast<std::int32_t>(n_subbands - 1);
      weight[at] = 1.0F;
    } else {
      auto k = static_cast<std::int64_t>(std::floor((f - first) / width));
      k = std::clamp<std::int64_t>(k, 0, std::max<std::int64_t>(n_subbands - 2, 0));
      const double u = (f - (lo + (static_cast<double>(k) + 0.5) * width)) / width;
      const double c = std::cos(0.5 * kPi * u);
      band[at] = static_cast<std::int32_t>(k);
      weight[at] = static_cast<float>(c * c);
    }
  }
}

double mvdr_noise_floor(const double* covariance, std::int64_t n_el) {
  MatCd m(n_el, n_el);
  for (std::int64_t p = 0; p < n_el; ++p) {
    for (std::int64_t q = 0; q <= p; ++q) {
      const Cd v(covariance[2 * (p * n_el + q)], p == q ? 0.0 : covariance[2 * (p * n_el + q) + 1]);
      m(p, q) = v;
      m(q, p) = std::conj(v);
    }
  }
  const Eigen::SelfAdjointEigenSolver<MatCd> eig(m, Eigen::EigenvaluesOnly);   // increasing
  const std::int64_t k = std::max<std::int64_t>(1, n_el / 2);
  double sum = 0.0;
  for (std::int64_t i = 0; i < k; ++i) sum += eig.eigenvalues()[i];
  return sum / static_cast<double>(k);
}

BeamMap mvdr_beamform(const PingRecord& record, const std::vector<double>& bearings, const MvdrOptions& o, Backend backend,
                      int device, bool batched) {
  require_conditioned(record, "mvdr_beamform");
  (void)device;
#if !SONAR_HAVE_CUDA
  if (backend == Backend::Cuda) throw std::runtime_error("mvdr_beamform: built without the CUDA backend");
#endif
#if !(defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL)
  if (backend == Backend::Metal) throw std::runtime_error("mvdr_beamform: built without the Metal backend");
#endif
  if (o.n_subbands < 1 || o.block < 1 || o.guard_blocks < 0 || !(o.loading >= 0.0) || !(o.noise_loading >= 0.0) ||
      !std::isfinite(o.noise_loading) || !(o.wng_db >= 0.0)) {
    throw std::invalid_argument(
        "mvdr_beamform: n_subbands and block must be positive, guard_blocks, loading, noise_loading and wng_db not negative");
  }
  const Samples& s = record.samples;
  const std::int64_t n = s.n_samples, n_el = s.n_channels;
  const auto n_b = static_cast<std::int64_t>(bearings.size());
  const std::int64_t n_blocks = (n + o.block - 1) / o.block;
  if (n_blocks < 2 * o.guard_blocks + 3) {
    throw std::invalid_argument("mvdr_beamform: record too short for this block size: no training data would be left");
  }
  const double fc = s.center_frequency;
  const Waveform& w = record.transmit.waveform;
  const double lo = std::min(w.f_start, w.f_stop) - fc, hi = std::max(w.f_start, w.f_stop) - fc;
  // Bin frequencies and sub-band edges are formed the way NumPy forms them (fftfreq, linspace); each bin is shared
  // between the two sub-bands whose centres it lies between (mvdr_subband_weights, flank.py the same).
  const double edge_step = (hi - lo) / static_cast<double>(o.n_subbands);
  auto edge = [&](std::int64_t k) { return k == o.n_subbands ? hi : lo + static_cast<double>(k) * edge_step; };
  std::vector<std::int32_t> band;
  std::vector<float> band_weight;
  mvdr_subband_weights(n, s.sample_rate, lo, hi, o.n_subbands, band, band_weight);
  // The bins of sub-band k and their shares.
  const auto bins_of = [&](std::int64_t k, std::vector<std::int64_t>& bins, std::vector<float>& share) {
    bins.clear();
    share.clear();
    for (std::int64_t i = 0; i < n; ++i) {
      const std::int32_t b = band[static_cast<std::size_t>(i)];
      if (b < 0) continue;
      const float w = band_weight[static_cast<std::size_t>(i)];
      const float v = b == k ? w : (b + 1 == k ? 1.0F - w : 0.0F);
      if (v > 0.0F) {
        bins.push_back(i);
        share.push_back(v);
      }
    }
  };

  const std::vector<double> tau = steering_delays(record, bearings);
  BeamMap out = empty_map(record, bearings);
  const double kappa = std::isfinite(o.wng_db) ? std::pow(10.0, o.wng_db / 10.0) : 0.0;   // 0: no constraint
  const auto new_weights = [&](std::int64_t n_sub) {
    auto wt = std::make_shared<MvdrWeights>();
    wt->n_sub = n_sub;
    wt->n_blocks = n_blocks;
    wt->n_b = n_b;
    wt->n_el = n_el;
    wt->block = o.block;
    wt->coeff.assign(static_cast<std::size_t>(n_sub * n_blocks * n_b * n_el), std::complex<float>{});
    wt->tau = tau;
    wt->ranges = out.ranges;
    return wt;
  };
  if ((backend == Backend::Cuda || backend == Backend::Metal || batched) && n_b > 0) {
    // The batched formulation: the sub-bands that have bins are found here, by the same
    // shares as below; the executor does the rest.
    std::vector<std::int32_t> sub;
    std::vector<double> f_abs;
    std::vector<std::int64_t> bins;
    std::vector<float> share;
    for (std::int64_t k = 0; k < o.n_subbands; ++k) {
      bins_of(k, bins, share);
      if (!bins.empty()) {
        sub.push_back(static_cast<std::int32_t>(k));
        f_abs.push_back(fc + 0.5 * (edge(k) + edge(k + 1)));
      }
    }
    if (sub.empty()) return out;
    std::shared_ptr<MvdrWeights> kept_b = o.keep_weights ? new_weights(static_cast<std::int64_t>(sub.size())) : nullptr;
    if (kept_b) kept_b->f_abs = f_abs;
    const MvdrBatchedInput in{s.data.data(), tau.data(),     band.data(), band_weight.data(), sub.data(), f_abs.data(),
                              n,             n_el,           n_b,         static_cast<std::int64_t>(sub.size()),
                              o.block,       o.guard_blocks, o.loading,   o.noise_loading, kappa,
                              kept_b ? reinterpret_cast<float*>(kept_b->coeff.data()) : nullptr};
    auto* data = reinterpret_cast<float*>(out.data.data());
    MvdrBatchedStatus status = MvdrBatchedStatus::Ok;
    if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
      status = mvdr_cuda(in, data, g_beamform_profile, device);
#endif
    } else if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
      status = mvdr_metal(in, data, g_beamform_profile, device);
#endif
    } else {
      dsp::HostExec ex;
      status = mvdr_batched(ex, in, data, g_beamform_profile);
    }
    if (status == MvdrBatchedStatus::Singular) {
      throw std::runtime_error("mvdr_beamform: singular covariance (no signal in the training data and no loading)");
    }
    if (status == MvdrBatchedStatus::Ok) {
      if (kept_b) out.weights = kept_b;
      return out;
    }
    // Not positive definite somewhere: the reference code below, which falls back to LU.
    std::fill(out.data.begin(), out.data.end(), Cf{});
  }
  const std::vector<Cf> x = spectra(s);
  Eigen::Map<MatCf> out_map(out.data.data(), n_b, n);
  MatCf xk(n_el, n);                              // one sub-band of every channel, in time
  MatCd a(n_el, n_b);                             // steering vectors, one column per bearing
  std::vector<MatCd> outer(static_cast<std::size_t>(n_blocks));
  std::vector<MatCf> coeff(static_cast<std::size_t>(n_blocks));   // [bearing][element]: n_el conj(w)
  auto block_len = [&](std::int64_t i) { return std::min(o.block, n - i * o.block); };
  // The weights of a block are applied a few bearings at a time, so that the loop has many
  // more iterations than threads and every one of them writes its own part of the map.
  const std::int64_t group = 8, n_groups = (n_b + group - 1) / group;
  std::atomic<bool> singular{false};

  std::vector<std::int64_t> bins;
  std::vector<float> share;
  std::shared_ptr<MvdrWeights> kept;
  std::int64_t kept_sub = 0;
  if (o.keep_weights) {
    std::int64_t with_bins = 0;
    for (std::int64_t k = 0; k < o.n_subbands; ++k) {
      bins_of(k, bins, share);
      if (!bins.empty()) ++with_bins;
    }
    kept = new_weights(with_bins);
  }
  for (std::int64_t k = 0; k < o.n_subbands; ++k) {
    bins_of(k, bins, share);
    if (bins.empty()) continue;
    parallel_for_host(n_el, [&](std::int64_t c) {
      Cf* row = xk.data() + c * n;
      std::fill(row, row + n, Cf{});
      for (std::size_t q = 0; q < bins.size(); ++q) row[bins[q]] = x[static_cast<std::size_t>(c * n + bins[q])] * share[q];
      dsp::fft(row, static_cast<std::size_t>(n), true);
    });
    const double f_abs = fc + 0.5 * (edge(k) + edge(k + 1));
    for (std::int64_t b = 0; b < n_b; ++b) {
      for (std::int64_t e = 0; e < n_el; ++e) a(e, b) = std::polar(1.0, 2.0 * kPi * f_abs * tau[static_cast<std::size_t>(b * n_el + e)]);
    }
    parallel_for_host(n_blocks, [&](std::int64_t i) {
      const auto blk = xk.middleCols(i * o.block, block_len(i));
      outer[static_cast<std::size_t>(i)] = (blk * blk.adjoint()).cast<Cd>();
    });
    MatCd total = MatCd::Zero(n_el, n_el);
    for (const MatCd& m : outer) total += m;
    double least = 0.0;   // the loading's lower bound: noise_loading times the sub-band's noise floor
    if (o.noise_loading > 0.0) {
      std::vector<double> mean(static_cast<std::size_t>(2 * n_el * n_el));
      for (std::int64_t p = 0; p < n_el; ++p) {
        for (std::int64_t q = 0; q < n_el; ++q) {
          const Cd v = total(p, q) / static_cast<double>(n);
          mean[static_cast<std::size_t>(2 * (p * n_el + q))] = v.real();
          mean[static_cast<std::size_t>(2 * (p * n_el + q) + 1)] = v.imag();
        }
      }
      least = o.noise_loading * mvdr_noise_floor(mean.data(), n_el);
    }
    parallel_for_host(n_blocks, [&](std::int64_t i) {
      // Training data: every block but this one and its guards. With a strong echo in its own
      // training data MVDR takes the echo's small mismatch to the steering vector for
      // interference and cancels the echo.
      const std::int64_t j0 = std::max<std::int64_t>(i - o.guard_blocks, 0), j1 = std::min(i + o.guard_blocks + 1, n_blocks);
      MatCd r = total;
      std::int64_t count = n;
      for (std::int64_t j = j0; j < j1; ++j) {
        r -= outer[static_cast<std::size_t>(j)];
        count -= block_len(j);
      }
      r /= static_cast<double>(count);
      const double power = r.trace().real() / static_cast<double>(n_el);
      const double load = std::max(o.loading * power, least);
      std::vector<Cd> unloaded;
      if (kappa > 0.0) {
        unloaded.resize(static_cast<std::size_t>(n_el * n_el));
        for (std::int64_t p = 0; p < n_el; ++p) {
          for (std::int64_t q = 0; q < n_el; ++q) unloaded[static_cast<std::size_t>(p * n_el + q)] = r(p, q);
        }
      }
      r.diagonal().array() += load;
      MatCd ra;                                  // columns: R^-1 a
      const Eigen::LLT<MatCd> llt(r);
      if (llt.info() == Eigen::Success) {
        ra = llt.solve(a);
      } else {
        // Without loading, differences of sample covariances need not be positive definite.
        ra = r.partialPivLu().solve(a);
      }
      MatCf& cf = coeff[static_cast<std::size_t>(i)];
      cf.resize(n_b, n_el);
      for (std::int64_t b = 0; b < n_b; ++b) {
        const Cd gain = a.col(b).dot(ra.col(b));  // a^H R^-1 a
        if (!(std::abs(gain) > 0.0) || !std::isfinite(std::abs(gain))) {
          singular = true;
          cf.row(b).setZero();
          continue;
        }
        cf.row(b) = (static_cast<double>(n_el) * (ra.col(b) / gain).conjugate().transpose()).cast<Cf>();
      }
      if (kappa > 0.0) mvdr_wng_limit(unloaded.data(), n_el, load, kappa, a.data(), n_b, cf.data());
      if (o.keep_weights) {
        std::copy(cf.data(), cf.data() + n_b * n_el, kept->coeff.begin() + ((kept_sub * n_blocks + i) * n_b) * n_el);
      }
    });
    if (o.keep_weights) {
      kept->f_abs.push_back(f_abs);
      ++kept_sub;
    }
    parallel_for_host(n_blocks * n_groups, [&](std::int64_t job) {
      const std::int64_t i = job / n_groups, b0 = (job % n_groups) * group, rows = std::min(group, n_b - b0);
      out_map.block(b0, i * o.block, rows, block_len(i)).noalias() +=
          coeff[static_cast<std::size_t>(i)].middleRows(b0, rows) * xk.middleCols(i * o.block, block_len(i));
    });
  }
  // Thrown here, not in the loops: an exception must not leave a parallel region.
  if (singular) throw std::runtime_error("mvdr_beamform: singular covariance (no signal in the training data and no loading)");
  if (kept) out.weights = kept;
  return out;
}

#if !SONAR_HAVE_CUDA
std::shared_ptr<PlainCudaGraphCache> plain_cuda_graph_cache_create() { return nullptr; }

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_cuda_resident(
    const std::vector<recon::BpInputs>&, const std::vector<MapGeometry>&, const std::vector<double>&,
    std::int64_t, std::int64_t, std::int64_t, bool, bool, int, std::vector<float>&,
    const std::vector<const recon::BpProfileTable*>*, const std::vector<std::uint64_t>*, PlainCudaGraphCache*) {
  throw std::runtime_error("backprojection_power_cuda_resident: built without the CUDA backend");
}

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_cuda_graph(
    PlainCudaGraphCache&, const std::vector<recon::BpInputs>&, const std::vector<MapGeometry>&,
    const std::vector<double>&, std::int64_t, std::int64_t, std::int64_t, bool, bool, int,
    std::vector<float>&, std::uint64_t&, const std::vector<const recon::BpProfileTable*>*,
    const std::vector<std::uint64_t>*) {
  throw std::runtime_error("backprojection_power_cuda_graph: built without the CUDA backend");
}

void download_flagged_fine_rows(const SweepBankDeviceMaps&, const unsigned char*, std::vector<float>&) {
  throw std::runtime_error("download_flagged_fine_rows: built without the CUDA backend");
}

void download_device_maps_fine(const SweepBankDeviceMaps&, std::vector<float>&) {
  throw std::runtime_error("download_device_maps_fine: built without the CUDA backend");
}
#endif

}  // namespace sonar::live
