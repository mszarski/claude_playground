// CUDA backend of the convolution seabed's ping (sonar-lnnh; see conv_seabed.hpp). The bed (positions, amplitudes,
// normals) is uploaded once a run (`conv_seabed_upload_cuda`) and kept on the device; every stage of a ping runs there:
//   1. PrepKernel, one thread a bed point: zero amplitudes, the caller's mask, the beam floor, the cone-limited shadow
//      tests of spheres, boxes and capsules from the projector and the array centre (occluders.cpp's expressions), then
//      conv_prepare (Lambert, the outbound leg, the time-compression bin, the transmit pattern);
//   2. HistKernel and ScatterKernel: the kept points grouped by bin (a counting sort; the order inside a bin is not
//      fixed, which does not matter below);
//   3. MaxKernel, one thread a (kept point, element) pair: the largest weight component of the ping, which sets each
//      bin's fixed-point scale;
//   4. per bin: PairKernel, one thread a pair, conv_pair's four Lagrange weights of the n_knots trains added as 64-bit
//      integers (each weight rounded at the bin's power-of-two scale: exact, order-free sums, so a record is the same
//      run to run; the scale keeps any sum below 2^61, the rounding is below 2^-62 x pairs of the largest weight);
//      ToDoubleKernel; the bin's pulse spectra (TemplateKernel + one cuFFT); a batched cuFFT of the n_knots x M trains;
//      MacKernel adds trains x spectra into each element's spectrum;
//   5. one batched inverse cuFFT, OutKernel (decimation, the carrier for real records), one download.
// Double precision throughout. Against the host C++ path: the same formulas (conv_seabed.hpp), the device's own
// sin/cos/exp and contracted multiply-adds; tests/python/test_conv_seabed_device.py holds the two to 1e-5 of the peak.
// cuFFT ships with the CUDA toolkit and is already linked by libs/dsp (CUDA::cufft); no new dependency.
#include <cufft.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sonar/core/parallel_cuda.hpp"
#include "sonar/sim/conv_seabed.hpp"

namespace sonar::sim {

namespace {

void cufft_check(cufftResult status, const char* what) {
  if (status != CUFFT_SUCCESS) {
    throw std::runtime_error(std::string("cuFFT: ") + what + ": status " + std::to_string(static_cast<int>(status)));
  }
}

// --- Occluder tests: occluders.cpp's expressions on the device. -------------------------------------------------------

__device__ inline double dev_clip(double x, double lo, double hi) {
  if (x != x) return x;
  return x < lo ? lo : (x > hi ? hi : x);
}

__device__ inline double dev_nmin(double a, double b) {
  if (a != a || b != b) return static_cast<double>(NAN);
  return a < b ? a : b;
}

__device__ inline double dev_nmax(double a, double b) {
  if (a != a || b != b) return static_cast<double>(NAN);
  return a > b ? a : b;
}

__device__ inline double dev_dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

__device__ inline bool dev_sphere_clear(const double* s, const double* d, const Occluder& o, double t_end) {
  const double c[3] = {o.v[0], o.v[1], o.v[2]};
  const double r = 0.999 * o.v[3];
  const double cs[3] = {c[0] - s[0], c[1] - s[1], c[2] - s[2]};
  const double dd = dev_dot3(d, d);
  const double t = dev_clip(dev_dot3(cs, d) / (dd > 1e-30 ? dd : 1e-30), 0.0, t_end);
  double q[3];
  for (int x = 0; x < 3; ++x) q[x] = (s[x] + t * d[x]) - c[x];
  return ::sqrt(dev_dot3(q, q)) >= r;
}

__device__ inline bool dev_box_clear(const double* s, const double* d, const Occluder& o, double t_end) {
  const double inf = static_cast<double>(INFINITY);
  double enter = -inf, leave = inf;
  for (int x = 0; x < 3; ++x) {
    const double lo = o.v[x] + 1e-4, hi = o.v[3 + x] - 1e-4;
    double near_t, far_t;
    if (::fabs(d[x]) > 0.0) {
      const double t0 = (lo - s[x]) / d[x], t1 = (hi - s[x]) / d[x];
      near_t = dev_nmin(t0, t1);
      far_t = dev_nmax(t0, t1);
    } else {
      const bool inside = (s[x] >= lo) && (s[x] <= hi);
      near_t = inside ? -inf : inf;
      far_t = inside ? inf : -inf;
    }
    enter = x == 0 ? near_t : dev_nmax(enter, near_t);
    leave = x == 0 ? far_t : dev_nmin(leave, far_t);
  }
  return !((enter < leave) && (leave > 0.0) && (enter < t_end));
}

__device__ inline bool dev_capsule_clear(const double* s, const double* d, const Occluder& o, double t_end) {
  const double p0[3] = {o.v[0], o.v[1], o.v[2]};
  const double e[3] = {o.v[3] - p0[0], o.v[4] - p0[1], o.v[5] - p0[2]};
  const double r = 0.999 * o.v[6];
  const double w[3] = {s[0] - p0[0], s[1] - p0[1], s[2] - p0[2]};
  const double dd = dev_dot3(d, d);
  const double aa = dd > 1e-30 ? dd : 1e-30;
  const double ee = dev_dot3(e, e);
  const double bb = dev_dot3(d, e), cc = dev_dot3(d, w), ff = dev_dot3(e, w);
  const double denom = aa * ee - bb * bb;
  double t = 0.0;
  if (denom > 1e-12 * aa * ee) t = dev_clip((bb * ff - cc * ee) / (denom > 1e-30 ? denom : 1e-30), 0.0, t_end);
  double u = (bb * t + ff) / ee;
  if (u < 0.0) {
    t = dev_clip(-cc / aa, 0.0, t_end);
  } else if (u > 1.0) {
    t = dev_clip((bb - cc) / aa, 0.0, t_end);
  }
  u = dev_clip(u, 0.0, 1.0);
  double q[3];
  for (int x = 0; x < 3; ++x) q[x] = (w[x] + t * d[x]) - u * e[x];
  return ::sqrt(dev_dot3(q, q)) >= r;
}

__device__ inline bool dev_clear(const double* s, const double* d, const Occluder& o, double t_end) {
  if (o.kind == OccluderKind::Sphere) return dev_sphere_clear(s, d, o, t_end);
  if (o.kind == OccluderKind::Box) return dev_box_clear(s, d, o, t_end);
  return dev_capsule_clear(s, d, o, t_end);
}

// --- Kernels. --------------------------------------------------------------------------------------------------------

struct PrepKernel {
  ConvScalars s;
  const double* pos;
  const double* amp;               // [P, 2]
  const double* nrm;               // [P, 3] or null (no normals: horizontal)
  const std::uint8_t* hidden;      // [P] or null
  const Occluder* occ;
  const ConvCone* cones;           // [2, n_occ]: from the projector, then from the array centre
  std::int64_t n_occ;
  ConvPointPrep* prep;
  long long* bin;
  unsigned long long* counters;    // [0] kept points
  long long* range;                // [0] smallest bin, [1] largest
  __device__ void operator()(std::int64_t i) const {
    bin[i] = static_cast<long long>(kConvNoBin);
    const double ar = amp[2 * i], ai = amp[2 * i + 1];
    if (ar == 0.0 && ai == 0.0) return;
    if (hidden != nullptr && hidden[i] != 0) return;
    const double* q = pos + 3 * i;
    if (s.use_floor && !s.raw) {
      double gain = 1.0;
      if (s.floor_tx_on) {
        const double d[3] = {q[0] - s.tx_position[0], q[1] - s.tx_position[1], q[2] - s.tx_position[2]};
        const double r0 = ::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        const double r = r0 > 1e-12 ? r0 : 1e-12;
        gain *= conv_power(s.floor_tx, d[0] / r, d[1] / r, d[2] / r);
      }
      if (s.floor_rx_on) {
        const double d[3] = {q[0] - s.rx_reference[0], q[1] - s.rx_reference[1], q[2] - s.rx_reference[2]};
        const double r0 = ::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        const double r = r0 > 1e-12 ? r0 : 1e-12;
        gain *= conv_power(s.floor_rx, d[0] / r, d[1] / r, d[2] / r);
      }
      if (!(gain >= s.floor)) return;
    }
    for (int k = 0; k < 2 && n_occ > 0 && !s.raw; ++k) {
      const double* sensor = k == 0 ? s.tx_position : s.rx_reference;
      const double d[3] = {q[0] - sensor[0], q[1] - sensor[1], q[2] - sensor[2]};
      const double r = ::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      for (std::int64_t o = 0; o < n_occ; ++o) {
        const ConvCone& c = cones[k * n_occ + o];
        if (!c.test_all) {
          const double dot = d[0] * c.to_c[0] + d[1] * c.to_c[1] + d[2] * c.to_c[2];
          if (!(dot >= c.cos_cone * c.dist * r && r >= c.dist - c.rad * 1.001)) continue;
        }
        if (!dev_clear(sensor, d, occ[o], s.t_end)) return;
      }
    }
    ConvPointPrep p;
    std::int64_t b = kConvNoBin;
    if (!conv_prepare(s, q, ar, ai, nrm != nullptr ? nrm + 3 * i : nullptr, &p, &b)) return;
    prep[i] = p;
    bin[i] = static_cast<long long>(b);
    atomicAdd(&counters[0], 1ULL);
    atomicMin(&range[0], static_cast<long long>(b));
    atomicMax(&range[1], static_cast<long long>(b));
  }
};

struct HistKernel {
  const long long* bin;
  long long bmin;
  unsigned long long* counts;
  __device__ void operator()(std::int64_t i) const {
    const long long b = bin[i];
    if (b != static_cast<long long>(kConvNoBin)) atomicAdd(&counts[b - bmin], 1ULL);
  }
};

struct ScatterKernel {
  const long long* bin;
  long long bmin;
  unsigned long long* cursor;
  long long* list;
  __device__ void operator()(std::int64_t i) const {
    const long long b = bin[i];
    if (b == static_cast<long long>(kConvNoBin)) return;
    const unsigned long long at = atomicAdd(&cursor[b - bmin], 1ULL);
    list[at] = static_cast<long long>(i);
  }
};

__device__ inline double dev_abs_max(const double* w, int n) {
  double a = 0.0;
  for (int i = 0; i < n; ++i) a = ::fabs(w[i]) > a ? ::fabs(w[i]) : a;
  return a;
}

struct MaxKernel {
  ConvScalars s;
  const double* pos;
  const ConvPointPrep* prep;
  const long long* bin;
  const long long* list;
  std::int64_t M;
  const double* elements;
  const ConvPattern* pats;
  unsigned long long* wmax_bits;
  __device__ void operator()(std::int64_t idx) const {
    const std::int64_t k = idx / M, m = idx % M;
    const long long i = list[k];
    double w[2 * kConvMaxTrains], L[4];
    std::int64_t first = 0;
    const double kb = static_cast<double>(bin[i]) * s.kappa_width;
    if (!conv_pair(s, pos + 3 * i, prep[i], kb, elements + 3 * m, pats[m], w, &first, L)) return;
    const double v = dev_abs_max(w, 2 * conv_trains(s));
    if (v > 0.0) atomicMax(wmax_bits, static_cast<unsigned long long>(__double_as_longlong(v)));
  }
};

struct PairKernel {
  ConvScalars s;
  const double* pos;
  const ConvPointPrep* prep;
  const long long* list;
  std::int64_t base, M;
  const double* elements;
  const ConvPattern* pats;
  double kappa_bin, scale;
  unsigned long long* acc;         // [n_knots trains, M, n_fft, re/im] 64-bit integers
  unsigned long long* n_ok;        // [M]
  __device__ void operator()(std::int64_t idx) const {
    const std::int64_t k = idx / M, m = idx % M;
    const long long i = list[base + k];
    double w[2 * kConvMaxTrains], L[4];
    std::int64_t first = 0;
    if (!conv_pair(s, pos + 3 * i, prep[i], kappa_bin, elements + 3 * m, pats[m], w, &first, L)) return;
    atomicAdd(&n_ok[m], 1ULL);
    const std::int64_t n_fft = s.n_fft;
    for (int t = 0; t < 4; ++t) {
      const std::int64_t j = first + t;
      if (j < 0 || j >= n_fft) continue;
      for (int k = 0; k < conv_trains(s); ++k) {
        unsigned long long* h = acc + 2 * ((k * M + m) * n_fft + j);
        atomicAdd(&h[0], static_cast<unsigned long long>(::llrint(w[2 * k] * L[t] * scale)));
        atomicAdd(&h[1], static_cast<unsigned long long>(::llrint(w[2 * k + 1] * L[t] * scale)));
      }
    }
  }
};

struct ToDoubleKernel {
  long long* acc;
  double inv_scale;
  __device__ void operator()(std::int64_t x) const {
    const double d = static_cast<double>(acc[x]) * inv_scale;
    acc[x] = __double_as_longlong(d);      // the same 8 bytes, now the double the FFT reads
  }
};

struct TemplateKernel {
  ConvScalars s;
  double kappa_bin;
  std::int64_t margin;
  double* tpl;                     // [n_knots pulses, n_fft, re/im]
  __device__ void operator()(std::int64_t x) const {
    const std::int64_t j = x - margin;
    double v[2 * kConvMaxTrains];
    conv_template_value(s, kappa_bin, j, v);
    const std::int64_t at = ((j % s.n_fft) + s.n_fft) % s.n_fft;
    for (int k = 0; k < conv_trains(s); ++k) {
      tpl[2 * (k * s.n_fft + at)] = v[2 * k];
      tpl[2 * (k * s.n_fft + at) + 1] = v[2 * k + 1];
    }
  }
};

struct MacKernel {
  const double* h;                 // the trains' spectra [n_knots, M, n_fft, re/im]
  const double* tpl;               // [n_knots, n_fft, re/im]
  double* spec;                    // [M, n_fft, re/im]
  std::int64_t M, n_fft;
  int n_knots;
  __device__ void operator()(std::int64_t x) const {
    const std::int64_t m = x / n_fft, j = x % n_fft;
    double re = 0.0, im = 0.0;
    for (int k = 0; k < n_knots; ++k) {
      const double* hk = h + 2 * ((k * M + m) * n_fft + j);
      const double* pk = tpl + 2 * (k * n_fft + j);
      re += hk[0] * pk[0] - hk[1] * pk[1];
      im += hk[0] * pk[1] + hk[1] * pk[0];
    }
    spec[2 * x] += re;
    spec[2 * x + 1] += im;
  }
};

struct OutKernel {
  ConvScalars s;
  const double* spec;
  float* out;                      // [M, n] real, or [M, n, re/im]
  __device__ void operator()(std::int64_t x) const {
    const std::int64_t m = x / s.n, i = x % s.n;
    const double inv = 1.0 / static_cast<double>(s.n_fft);
    const double* v = spec + 2 * (m * s.n_fft + s.offset + i * s.U);
    const double vr = v[0] * inv, vi = v[1] * inv;
    if (s.baseband) {
      out[2 * x] = static_cast<float>(vr);
      out[2 * x + 1] = static_cast<float>(vi);
    } else {
      const double ang = kConvTwoPi * s.fc * (s.start + static_cast<double>(i) / s.fs);
      out[x] = static_cast<float>(vr * ::cos(ang) - vi * ::sin(ang));
    }
  }
};

}  // namespace

struct ConvBedCuda {
  int device = 0;
  std::int64_t P = 0;
  bool any_normal = false;
  DeviceBuffer<double> pos, amp, nrm;
  DeviceBuffer<ConvPointPrep> prep;
  DeviceBuffer<long long> bin, list;
  DeviceBuffer<std::uint8_t> hidden;
  DeviceBuffer<long long> acc;     // 2 K M n_fft
  DeviceBuffer<double> spec, tpl;  // 2 M n_fft, 2 K n_fft
  std::int64_t plan_n = 0, plan_m = 0, plan_k = 0;
  cufftHandle plan_rows = 0, plan_inv = 0, plan_tpl = 0;
  bool have_plans = false;

  void release_plans() {
    if (have_plans) {
      cufftDestroy(plan_rows);
      cufftDestroy(plan_inv);
      cufftDestroy(plan_tpl);
      have_plans = false;
    }
  }
  ~ConvBedCuda() {
    cudaSetDevice(device);
    release_plans();
  }

  void ensure(std::int64_t M, std::int64_t n_fft, std::int64_t K) {
    if (have_plans && plan_n == n_fft && plan_m == M && plan_k == K) return;
    release_plans();
    acc = DeviceBuffer<long long>(static_cast<std::size_t>(2 * K * M * n_fft));
    spec = DeviceBuffer<double>(static_cast<std::size_t>(2 * M * n_fft));
    tpl = DeviceBuffer<double>(static_cast<std::size_t>(2 * K * n_fft));
    int dims[1] = {static_cast<int>(n_fft)};
    const int n = static_cast<int>(n_fft);
    cufft_check(cufftPlanMany(&plan_rows, 1, dims, nullptr, 1, n, nullptr, 1, n, CUFFT_Z2Z, static_cast<int>(K * M)),
                "plan trains");
    cufft_check(cufftPlanMany(&plan_inv, 1, dims, nullptr, 1, n, nullptr, 1, n, CUFFT_Z2Z, static_cast<int>(M)),
                "plan inverse");
    cufft_check(cufftPlanMany(&plan_tpl, 1, dims, nullptr, 1, n, nullptr, 1, n, CUFFT_Z2Z, static_cast<int>(K)),
                "plan pulses");
    have_plans = true;
    plan_n = n_fft;
    plan_m = M;
    plan_k = K;
  }
};

std::shared_ptr<ConvBedCuda> conv_seabed_upload_cuda(const ConvBed& bed, int device) {
  cuda_check(cudaSetDevice(device), "select device");
  auto dev = std::make_shared<ConvBedCuda>();
  dev->device = device;
  dev->P = bed.size();
  dev->any_normal = bed.any_normal;
  const auto P = static_cast<std::size_t>(dev->P);
  dev->pos = DeviceBuffer<double>(bed.positions.data(), 3 * P);
  dev->amp = DeviceBuffer<double>(reinterpret_cast<const double*>(bed.amplitudes.data()), 2 * P);
  if (bed.any_normal) dev->nrm = DeviceBuffer<double>(bed.normals.data(), 3 * P);
  dev->prep = DeviceBuffer<ConvPointPrep>(P);
  dev->bin = DeviceBuffer<long long>(P);
  dev->list = DeviceBuffer<long long>(P);
  return dev;
}

void conv_seabed_ping_cuda(ConvBedCuda& dev, const ConvPingInput& in, float* out_real, std::complex<float>* out_complex,
                           ConvStats* stats) {
  const ConvScalars& s = in.s;
  const std::int64_t M = in.n_elements();
  const std::int64_t n_fft = s.n_fft;
  if (static_cast<std::int64_t>(in.element_patterns.size()) != M) {
    throw std::invalid_argument("conv_seabed: one pattern an element");
  }
  if (n_fft <= 0 || n_fft > INT_MAX || s.U <= 0 || s.n < 0 || s.offset < 0 || s.offset + s.n * s.U > n_fft) {
    throw std::invalid_argument("conv_seabed: inconsistent fine grid");
  }
  const std::size_t n_out = static_cast<std::size_t>(M * s.n) * (s.baseband ? 2U : 1U);
  float* host_out = s.baseband ? reinterpret_cast<float*>(out_complex) : out_real;
  std::fill(host_out, host_out + n_out, 0.0f);
  if (stats != nullptr) stats->points += dev.P;
  if (dev.P == 0 || M == 0) return;
  cuda_check(cudaSetDevice(dev.device), "select device");
  // Per ping: the elements, the occluders and their cones, the caller's mask.
  DeviceBuffer<double> d_el(in.elements);
  DeviceBuffer<ConvPattern> d_pat(in.element_patterns.data(), in.element_patterns.size());
  std::vector<ConvCone> cones;
  for (const double* sensor : {s.tx_position, s.rx_reference}) {
    for (const Occluder& o : in.occluders) cones.push_back(conv_cone(o, sensor));
  }
  DeviceBuffer<Occluder> d_occ(in.occluders.data(), in.occluders.size());
  DeviceBuffer<ConvCone> d_cones(cones.data(), cones.size());
  const std::uint8_t* hidden = nullptr;
  if (!in.hidden.empty()) {
    if (static_cast<std::int64_t>(in.hidden.size()) != dev.P) throw std::invalid_argument("conv_seabed: hidden [P]");
    if (dev.hidden.size() != in.hidden.size()) dev.hidden = DeviceBuffer<std::uint8_t>(in.hidden.size());
    cuda_check(cudaMemcpy(dev.hidden.data(), in.hidden.data(), in.hidden.size(), cudaMemcpyHostToDevice), "upload");
    hidden = dev.hidden.data();
  }
  std::vector<unsigned long long> h_ctr(2, 0ULL);
  DeviceBuffer<unsigned long long> d_ctr(h_ctr);
  std::vector<long long> h_range{LLONG_MAX, LLONG_MIN};
  DeviceBuffer<long long> d_range(h_range);
  // 1. Cull and prepare.
  parallel_for_cuda(dev.P, PrepKernel{s, dev.pos.data(), dev.amp.data(), dev.any_normal ? dev.nrm.data() : nullptr, hidden,
                                      d_occ.data(), d_cones.data(), static_cast<std::int64_t>(in.occluders.size()),
                                      dev.prep.data(), dev.bin.data(), d_ctr.data(), d_range.data()});
  d_ctr.download(h_ctr.data());
  d_range.download(h_range.data());
  const auto K = static_cast<std::int64_t>(h_ctr[0]);
  if (K == 0) return;
  if (stats != nullptr) stats->kept += K;
  const long long bmin = h_range[0], bmax = h_range[1];
  const long long NB = bmax - bmin + 1;
  if (NB <= 0 || NB > (1LL << 22)) throw std::runtime_error("conv_seabed: time-compression bins out of range");
  // 2. Group by bin.
  DeviceBuffer<unsigned long long> d_counts(static_cast<std::size_t>(NB));
  d_counts.zero();
  parallel_for_cuda(dev.P, HistKernel{dev.bin.data(), bmin, d_counts.data()});
  std::vector<unsigned long long> counts(static_cast<std::size_t>(NB));
  d_counts.download(counts.data());
  std::vector<unsigned long long> offsets(static_cast<std::size_t>(NB), 0ULL);
  for (long long b = 1; b < NB; ++b) offsets[b] = offsets[b - 1] + counts[b - 1];
  DeviceBuffer<unsigned long long> d_cursor(offsets);
  parallel_for_cuda(dev.P, ScatterKernel{dev.bin.data(), bmin, d_cursor.data(), dev.list.data()});
  // 3. The largest weight component of the ping.
  std::vector<unsigned long long> h_wmax(1, 0ULL);
  DeviceBuffer<unsigned long long> d_wmax(h_wmax);
  parallel_for_cuda(K * M, MaxKernel{s, dev.pos.data(), dev.prep.data(), dev.bin.data(), dev.list.data(), M, d_el.data(),
                                     d_pat.data(), d_wmax.data()});
  d_wmax.download(h_wmax.data());
  double wmax = 0.0;
  static_assert(sizeof(double) == sizeof(unsigned long long), "64-bit doubles");
  std::memcpy(&wmax, &h_wmax[0], sizeof(double));
  // 4. Per bin: trains, their spectra, the products.
  const std::int64_t K_knots = conv_trains(s);         // trains, not knots (sonar-lnnh)
  dev.ensure(M, n_fft, K_knots);
  dev.spec.zero();
  DeviceBuffer<unsigned long long> d_ok(static_cast<std::size_t>(M));
  d_ok.zero();
  std::int64_t n_bins = 0;
  for (long long b = 0; b < NB; ++b) {
    const auto count = static_cast<std::int64_t>(counts[b]);
    if (count == 0) continue;
    ++n_bins;
    // The scale: a power of two with count x wmax x scale <= 2^61 (|Lagrange weight| <= 1; a point adds to a cell once).
    double scale = 1.0;
    if (wmax > 0.0) {
      const int e = static_cast<int>(std::floor(61.0 - std::log2(static_cast<double>(count) * wmax)));
      scale = std::ldexp(1.0, e);
    }
    const double kb = static_cast<double>(bmin + b) * s.kappa_width;
    dev.acc.zero();
    parallel_for_cuda(count * M, PairKernel{s, dev.pos.data(), dev.prep.data(), dev.list.data(),
                                            static_cast<std::int64_t>(offsets[b]), M, d_el.data(), d_pat.data(), kb, scale,
                                            reinterpret_cast<unsigned long long*>(dev.acc.data()), d_ok.data()});
    parallel_for_cuda(2 * K_knots * M * n_fft, ToDoubleKernel{dev.acc.data(), 1.0 / scale});
    dev.tpl.zero();
    const std::int64_t margin = conv_template_margin(s, kb);
    const auto j_hi = static_cast<std::int64_t>(std::floor(s.duration * s.fu)) + margin;
    parallel_for_cuda(j_hi + margin + 1, TemplateKernel{s, kb, margin, dev.tpl.data()});
    cufft_check(cufftExecZ2Z(dev.plan_tpl, reinterpret_cast<cufftDoubleComplex*>(dev.tpl.data()),
                             reinterpret_cast<cufftDoubleComplex*>(dev.tpl.data()), CUFFT_FORWARD),
                "pulses");
    cufft_check(cufftExecZ2Z(dev.plan_rows, reinterpret_cast<cufftDoubleComplex*>(dev.acc.data()),
                             reinterpret_cast<cufftDoubleComplex*>(dev.acc.data()), CUFFT_FORWARD),
                "trains");
    parallel_for_cuda(M * n_fft, MacKernel{reinterpret_cast<const double*>(dev.acc.data()), dev.tpl.data(), dev.spec.data(),
                                           M, n_fft, static_cast<int>(K_knots)});
  }
  // 5. Back to time, decimated, into the record's type.
  cufft_check(cufftExecZ2Z(dev.plan_inv, reinterpret_cast<cufftDoubleComplex*>(dev.spec.data()),
                           reinterpret_cast<cufftDoubleComplex*>(dev.spec.data()), CUFFT_INVERSE),
              "inverse");
  DeviceBuffer<float> d_out(n_out);
  parallel_for_cuda(M * s.n, OutKernel{s, dev.spec.data(), d_out.data()});
  d_out.download(host_out);
  std::vector<unsigned long long> ok(static_cast<std::size_t>(M));
  d_ok.download(ok.data());
  if (stats != nullptr) {
    for (const unsigned long long v : ok) stats->pairs += static_cast<std::int64_t>(v);
    stats->bins += n_bins;
  }
}

}  // namespace sonar::sim
