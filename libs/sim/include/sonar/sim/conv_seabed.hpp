// The convolution seabed's whole ping in C++ (sonar-lnnh): python/gpusonar/sim/fast_seabed.py `add_fast_beds` without
// NumPy. A `synthesis: convolution` bed keeps the point bed's scatterers (the same draws) and puts each (scatterer,
// element) pair into an impulse train on a grid U times finer than the record (four cubic Lagrange weights), sorted
// into bins of the pulse's time compression; each bin's trains are convolved once per element with that bin's
// compressed pulse by FFT and decimated to the record. Stages, in the NumPy code's order:
//   1. cull: zero amplitudes, the beam floor (two power patterns), the caller's `hidden` mask (mesh occluders), the
//      straight-line shadow test of every sphere, box and capsule occluder from the projector and the array centre,
//      each occluder tested only on the points inside the cone from the sensor that holds its bounding sphere;
//   2. per kept point: Lambert's law, the outbound leg, the time-compression bin and the transmit pattern at the two
//      band edges (ConvPointPrep);
//   3. per (point, element) pair: `conv_pair` (three passes for the element's motion, the element pattern,
//      absorption, spreading, the carrier phase, the first-order remainder of the compression) into two trains;
//   4. per bin: the compressed pulse's spectra (`conv_template_value`), FFTs, the products summed over bins, one
//      inverse FFT per element, decimation and the carrier (real records) into the output.
// The host path (conv_seabed.cpp) follows the NumPy formulas in double precision (float tolerance, not bit identity:
// the sums run in another order). The CUDA path (conv_seabed_cuda.cu) keeps the bed on the device across pings and
// runs every stage there; its trains are fixed-point integer sums (exact, order-free: the same record run to run).
// The SONAR_HD functions below are the one copy of the per-point and per-pair arithmetic of both.
#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

#include "sonar/core/platform.hpp"
#include "sonar/sim/conv_fft_float.hpp"
#include "sonar/sim/conv_seabed_float.hpp"
#include "sonar/sim/occluders.hpp"

namespace sonar::sim {

class MeshBvh;

/// The analytic waveforms of the convolution bed (core::WaveformType minus Arbitrary, which is refused).
enum class ConvWave : std::int32_t { Cw = 0, Lfm = 1, Hfm = 2, Gaussian = 3 };

/// A separable sinc pattern (core/directivity.hpp): world axes boresight, azimuth, elevation; beamwidths (rad);
/// has_az / has_el: that plane's beamwidth is finite. Neither: omnidirectional (gain 1, no front test).
struct ConvPattern {
  double axes[9];
  double bw_az, bw_el;
  std::int32_t has_az, has_el;
};

/// Every scalar of one ping (fast_seabed.py `add_fast_beds` and `_synthesize`).
struct ConvScalars {
  // Cull, Lambert's law and shadows: the projector (record.tx_position()) and the array centre.
  double tx_position[3], rx_reference[3];
  std::int32_t use_floor, floor_tx_on, floor_rx_on;
  // raw (sonar-lnnh, `synthesis.static_scatterers: convolution`): the points are the simulator's kept paths with their
  // final amplitudes (Lambert, shadows and the beam floor already applied): no cull, no Lambert factor here.
  std::int32_t raw;
  double floor;                                   // linear power floor of the two patterns' product
  ConvPattern floor_tx, floor_rx;                 // power patterns (squared sinc, front only)
  double t_end;                                   // the shadow segment's end, 1 - 1e-4 (Scene.visible)
  // Synthesis.
  double tx_pos[3], tx_vel[3], rx_vel[3], rx_mean[3];
  ConvPattern tx_dir;                             // the transmitter's amplitude pattern
  // The amplitude across the pulse: a polynomial in x = u / T - 1/2 through n_knots knots (fast_seabed.py
  // `band_knots`): each knot's frequency over the carrier, its absorption (dB/m), and the inverse Vandermonde matrix
  // minv [k * kConvMaxKnots + i] taking the knot values to the coefficients (one impulse train each).
  std::int32_t n_knots;
  // The time-compression remainder within a bin, exp(-i (theta1 x + theta2 x^2)) (theta1 = 2 pi f_mid kappa T,
  // theta2 = 2 pi band kappa T: the chirp's frequency changes across the pulse), times the whole amplitude polynomial,
  // to ramp_order (2) in theta: n_knots + ramp_order trains. ramp_order 0: the earlier first order on the constant
  // term only, n_knots trains (sonar-43ov; kept for the Metal path until it is ported).
  std::int32_t ramp_order;
  double ratio[4], alpha[4];
  double minv[16];
  double band;                                    // the chirp's frequency span across the pulse, Hz (0: CW)
  double c, fc, fs, start, duration, f_mid, kappa_width, fu;
  double t_lo, t_hi;                              // the pulse's start must fall in [t_lo, t_hi]
  std::int64_t n, n_fft, offset;
  std::int32_t U, passes, spreading, baseband;
  ConvWave wave;
  std::int32_t pad1;
  double f0, f1, amplitude, window_alpha;
};

/// One ping's input: the scalars, the elements and the occluders.
struct ConvPingInput {
  ConvScalars s{};
  std::vector<double> elements;                   // [M, 3] world positions at the transmit
  std::vector<ConvPattern> element_patterns;      // [M]
  std::vector<Occluder> occluders;                // spheres, boxes, capsules
  std::vector<std::uint8_t> hidden;               // [P] or empty: 1 = shadowed by an occluder the caller tested
  // Mesh occluders (sonar-lnnh): their LBVH (sim/mesh_targets.py's C++ BVH) and bounding spheres [4 each: centre,
  // radius]; `conv_seabed_mesh_hidden` turns them into `hidden` on the host.
  std::vector<const MeshBvh*> meshes;
  std::vector<double> mesh_spheres;
  std::int64_t n_elements() const { return static_cast<std::int64_t>(elements.size() / 3); }
};

/// The static bed of a run: positions [P, 3], complex amplitudes [P], unit normals [P, 3] (NaN: a horizontal bed).
struct ConvBed {
  std::vector<double> positions;
  std::vector<std::complex<double>> amplitudes;
  std::vector<double> normals;
  bool any_normal = false;
  std::int64_t size() const { return static_cast<std::int64_t>(amplitudes.size()); }
};

struct ConvStats {
  std::int64_t points = 0, kept = 0, pairs = 0, bins = 0;
};

/// Per kept point, per ping (stage 2).
struct ConvPointPrep {
  double are[4], aim[4];                          // Lambert amplitude x transmit pattern at each band knot
  double ts, r_o, kappa_tx;                       // the pulse's middle reaches the point; outbound range; tx share
};

/// A shadow occluder's bounding sphere seen from one sensor (fast_seabed.py `_visible`): test_all when the sensor is
/// inside it (or it has none), else only points with (d . to_c) >= cos_cone dist r and r >= dist - 1.001 rad.
struct ConvCone {
  double to_c[3];
  double dist, rad, cos_cone;
  std::int32_t test_all, pad0;
};

/// The cone of `occ` seen from `sensor` (fast_seabed.py `_bounding_sphere` and `_visible`).
ConvCone conv_cone(const Occluder& occ, const double* sensor);

/// The whole ping on the host (OpenMP over points, bins and elements): the echoes of the bed added to nothing,
/// written into out_real [M, n] (real passband records) or out_complex [M, n] (baseband).
void conv_seabed_ping_host(const ConvBed& bed, const ConvPingInput& in, float* out_real, std::complex<float>* out_complex,
                           ConvStats* stats);

/// The first part of stage 1 on the host: keep [P] = 1 for a point with an amplitude, not hidden, above the beam
/// floor (before the shadow tests). The caller tests mesh occluders on these only (fast_seabed.py `_add_cpp`).
void conv_seabed_floor_mask(const ConvBed& bed, const ConvPingInput& in, std::uint8_t* keep);

/// The mesh occluders' shadows on the host (OpenMP): `hidden` |= the segment from the projector or the array centre to
/// a point above the beam floor, inside the mesh's cone, meets the mesh (t in (1e-5, t_end); Scene.visible's test, each
/// mesh only on the points inside the cone of its bounding sphere as fast_seabed.py `_visible`). Clears `meshes`.
void conv_seabed_mesh_hidden(const ConvBed& bed, ConvPingInput& in);

/// Stage 1 and 2 on the host: the kept points sorted by bin (the bed's index order within a bin), their bins and
/// preparations (`prep` indexed like `kept`). Shared by the host and Metal paths.
void conv_seabed_cull_prep(const ConvBed& bed, const ConvPingInput& in, std::vector<std::int64_t>& kept,
                           std::vector<std::int64_t>& bins, std::vector<ConvPointPrep>& prep);

/// Stage 4's pulse spectra of one bin on the host: P [n_knots, n_fft].
void conv_seabed_templates_host(const ConvScalars& s, double kappa_bin, std::complex<double>* P);

/// Stage 5 of one element on the host: the inverse FFT of its spectrum `spec` [n_fft] (in place), decimation and the
/// carrier (real records) into row m of the output.
void conv_seabed_finish_row(const ConvScalars& s, std::int64_t m, std::complex<double>* spec, float* out_real,
                            std::complex<float>* out_complex);

/// Stage 4 of one bin on the host from trains made elsewhere (Metal): trains [n_knots, M, n_fft], their FFTs times
/// the bin's spectra P [n_knots, n_fft] added into spec [M, n_fft].
void conv_seabed_add_bin_host(const ConvScalars& s, std::int64_t M, const std::complex<float>* trains,
                              const std::complex<double>* P, std::complex<double>* spec);

/// The single-precision set-up of the Metal kernel (conv_seabed_float.hpp) from stages 1 and 2: the parameters, the
/// elements and one point a kept point (its bin's kappa taken off).
void conv_seabed_float_setup(const ConvBed& bed, const ConvPingInput& in, const std::vector<std::int64_t>& kept,
                             const std::vector<std::int64_t>& bins, const std::vector<ConvPointPrep>& prep,
                             ConvFloatParams& params, std::vector<ConvFloatElement>& elements,
                             std::vector<ConvFloatPoint>& points);

/// sonar-jc0k, the Metal path's FFT stage (conv_fft_float.hpp): the twiddle table exp(-2 pi i k / n), k < n / 2
/// (interleaved float, formed in double); the float Stockham FFT of `rows` rows of n in place (scratch: the same size;
/// no 1/n scaling) on the host; the bin's pulse samples before their FFT [n_knots, n_fft] (interleaved float); and the
/// decimation and carrier of one element's inverse transform (unscaled) into row m of the output.
std::vector<float> conv_fft_twiddles(std::int64_t n);
void conv_fft_float_host(float* data, float* scratch, std::int64_t n, std::int64_t rows, bool inverse,
                         const float* tw);
void conv_seabed_template_samples(const ConvScalars& s, double kappa_bin, float* P);
void conv_seabed_decimate_row(const ConvScalars& s, std::int64_t m, const float* time_row, float* out_real,
                              std::complex<float>* out_complex);

/// The Metal path's arithmetic on the host (the pairs in single precision, conv_float_pair; the FFTs, the products
/// and the sum over bins in single precision, conv_fft_float.hpp; the cull, the preparation, the pulse samples and the
/// decimation as the host path): how the Metal kernels' numbers are checked without Apple hardware.
void conv_seabed_ping_float_host(const ConvBed& bed, const ConvPingInput& in, float* out_real,
                                 std::complex<float>* out_complex, ConvStats* stats);

#if SONAR_HAVE_CUDA
/// The bed kept on a CUDA device across pings (conv_seabed_cuda.cu); released with the last reference.
struct ConvBedCuda;
std::shared_ptr<ConvBedCuda> conv_seabed_upload_cuda(const ConvBed& bed, int device);
void conv_seabed_ping_cuda(ConvBedCuda& dev, const ConvPingInput& in, float* out_real, std::complex<float>* out_complex,
                           ConvStats* stats);
#endif

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
/// Metal: stages 1 and 2 and the pulse samples on the host (OpenMP, unified memory); the pairs (stage 3, float with
/// relative delays and float atomics), the FFTs, the products and the sum over bins on the device (float, sonar-jc0k);
/// the decimation on the host (conv_seabed_metal.mm; never compiled or run here).
void conv_seabed_ping_metal(const ConvBed& bed, const ConvPingInput& in, float* out_real, std::complex<float>* out_complex,
                            ConvStats* stats, int device);
#endif

// ---------------------------------------------------------------------------------------------------------------------
// The shared arithmetic (host and CUDA).

constexpr double kConvPi = 3.14159265358979323846;
constexpr double kConvTwoPi = 6.283185307179586476925;
constexpr std::int64_t kConvNoBin = INT64_MIN;
constexpr int kConvMaxKnots = 4;
constexpr int kConvMaxTrains = 6;                  // kConvMaxKnots + a ramp of order 2

SONAR_HD inline double conv_sinc(double x) {   // numpy.sinc
  if (x == 0.0) return 1.0;
  const double a = kConvPi * x;
  return ::sin(a) / a;
}

/// The signed amplitude pattern (fast_seabed.py `_directivity`) towards the unit direction u at `ratio` f / fc.
SONAR_HD inline double conv_directivity(const ConvPattern& p, double ux, double uy, double uz, double ratio) {
  if (!p.has_az && !p.has_el) return 1.0;
  if (!(ux * p.axes[0] + uy * p.axes[1] + uz * p.axes[2] > 0.0)) return 0.0;
  double g = 1.0;
  if (p.has_az) g *= conv_sinc(0.886 * ratio * (ux * p.axes[3] + uy * p.axes[4] + uz * p.axes[5]) / p.bw_az);
  if (p.has_el) g *= conv_sinc(0.886 * ratio * (ux * p.axes[6] + uy * p.axes[7] + uz * p.axes[8]) / p.bw_el);
  return g;
}

/// The power pattern of the beam floor (sim/reverb.py `element_power_pattern`, ratio 1).
SONAR_HD inline double conv_power(const ConvPattern& p, double ux, double uy, double uz) {
  if (!p.has_az && !p.has_el) return 1.0;
  const double g = conv_directivity(p, ux, uy, uz, 1.0);
  return g * g;
}

/// Stage 2 for one point already culled: its preparation and its bin. Returns false when the point has no echo
/// (a zero range).
SONAR_HD inline bool conv_prepare(const ConvScalars& s, const double* q, double a_re, double a_im, const double* nrm,
                                  ConvPointPrep* out, std::int64_t* bin) {
  // Lambert's law (propagation.pair_eigenrays): sqrt(sin g_in sin g_out) from the normal, or the vertical.
  const double dox = q[0] - s.tx_position[0], doy = q[1] - s.tx_position[1], doz = q[2] - s.tx_position[2];
  const double rout = ::sqrt(dox * dox + doy * doy + doz * doz);
  const double dbx = q[0] - s.rx_reference[0], dby = q[1] - s.rx_reference[1], dbz = q[2] - s.rx_reference[2];
  const double rback = ::sqrt(dbx * dbx + dby * dby + dbz * dbz);
  double s_in, s_out;
  const bool has = nrm != nullptr && nrm[0] - nrm[0] == 0.0 && nrm[1] - nrm[1] == 0.0 && nrm[2] - nrm[2] == 0.0;
  if (has) {
    s_in = -(dox / rout * nrm[0] + doy / rout * nrm[1] + doz / rout * nrm[2]);
    s_out = -(dbx / rback * nrm[0] + dby / rback * nrm[1] + dbz / rback * nrm[2]);
    s_in = s_in > 0.0 ? s_in : 0.0;
    s_out = s_out > 0.0 ? s_out : 0.0;
  } else {
    s_in = ::fabs(doz / rout);
    s_out = ::fabs(dbz / rback);
  }
  const double lam = s.raw ? 1.0 : ::sqrt(s_in * s_out);
  const double ar = a_re * lam, ai = a_im * lam;
  // The outbound leg from the emission of the pulse's middle.
  const double half = 0.5 * s.duration;
  const double mx = s.tx_pos[0] + s.tx_vel[0] * half, my = s.tx_pos[1] + s.tx_vel[1] * half,
               mz = s.tx_pos[2] + s.tx_vel[2] * half;
  const double dx = q[0] - mx, dy = q[1] - my, dz = q[2] - mz;
  const double r_o = ::sqrt(dx * dx + dy * dy + dz * dz);
  if (!(r_o > 0.0)) return false;
  const double ux = dx / r_o, uy = dy / r_o, uz = dz / r_o;
  const double ktx = -(ux * s.tx_vel[0] / s.c + uy * s.tx_vel[1] / s.c + uz * s.tx_vel[2] / s.c);
  const double rx = q[0] - s.rx_mean[0], ry = q[1] - s.rx_mean[1], rz = q[2] - s.rx_mean[2];
  const double rr = ::sqrt(rx * rx + ry * ry + rz * rz);
  const double kpt = ktx - (rx / rr * s.rx_vel[0] / s.c + ry / rr * s.rx_vel[1] / s.c + rz / rr * s.rx_vel[2] / s.c);
  for (int i = 0; i < kConvMaxKnots; ++i) {
    const double d = i < s.n_knots ? conv_directivity(s.tx_dir, ux, uy, uz, s.ratio[i]) : 0.0;
    out->are[i] = ar * d;
    out->aim[i] = ai * d;
  }
  out->ts = half + r_o / s.c;
  out->r_o = r_o;
  out->kappa_tx = ktx;
  *bin = static_cast<std::int64_t>(::rint(kpt / s.kappa_width));
  return true;
}

/// The impulse trains of a ping: n_knots + ramp_order.
SONAR_HD inline int conv_trains(const ConvScalars& s) { return s.n_knots + s.ramp_order; }

/// Stage 3 for one (point, element) pair (fast_seabed.py `trains_numpy`): false outside the window, else the
/// weights w [2 conv_trains(s)] (re, im) of the trains (the amplitude polynomial's coefficients times the
/// time-compression remainder's phase), the first fine-grid index (j0 - 1 + offset) and the four Lagrange weights.
SONAR_HD inline bool conv_pair(const ConvScalars& s, const double* q, const ConvPointPrep& p, double kappa_bin,
                               const double* e, const ConvPattern& pat, double* w, std::int64_t* first, double* L) {
  const double* v = s.rx_vel;
  double t = p.ts, rb = 0.0, dx = 0.0, dy = 0.0, dz = 0.0;
  for (int k = 0; k < s.passes; ++k) {
    dx = q[0] - (e[0] + v[0] * t);
    dy = q[1] - (e[1] + v[1] * t);
    dz = q[2] - (e[2] + v[2] * t);
    rb = ::sqrt(dx * dx + dy * dy + dz * dz);
    t = p.ts + rb / s.c;
  }
  const double tau = t - 0.5 * s.duration;
  if (!(tau >= s.t_lo && tau <= s.t_hi)) return false;
  dx = q[0] - (e[0] + v[0] * t);
  dy = q[1] - (e[1] + v[1] * t);
  dz = q[2] - (e[2] + v[2] * t);
  const double ux = dx / rb, uy = dy / rb, uz = dz / rb;
  const double path = p.r_o + rb;
  const double spread = s.spreading ? 1.0 / (p.r_o * rb) : 1.0;
  const double ph = -kConvTwoPi * s.fc * tau;
  const double cr = ::cos(ph), ci = ::sin(ph);
  const double ln10_20 = 0.11512925464970228420;   // ln(10) / 20
  double kr[kConvMaxKnots], ki[kConvMaxKnots];       // the echo at each knot (pattern, absorption, spreading, carrier)
  for (int i = 0; i < s.n_knots; ++i) {
    const double g = conv_directivity(pat, ux, uy, uz, s.ratio[i]) * ::exp(-s.alpha[i] * path * ln10_20) * spread;
    const double er = p.are[i] * g, ei = p.aim[i] * g;
    kr[i] = er * cr - ei * ci;
    ki[i] = er * ci + ei * cr;
  }
  for (int k = 0; k < s.n_knots; ++k) {
    double wr = 0.0, wi = 0.0;
    for (int i = 0; i < s.n_knots; ++i) {
      wr += s.minv[k * kConvMaxKnots + i] * kr[i];
      wi += s.minv[k * kConvMaxKnots + i] * ki[i];
    }
    w[2 * k] = wr;
    w[2 * k + 1] = wi;
  }
  // Time compression within the pulse relative to the bin's: kappa = -(v_tx . u_out + v_rx . u_back) / c less the
  // bin's (fast_seabed.py `trains_numpy`).
  const double kappa = (p.kappa_tx - kappa_bin) - (v[0] * ux + v[1] * uy + v[2] * uz) / s.c;
  const double th1 = kConvTwoPi * s.f_mid * kappa * s.duration;
  if (s.ramp_order <= 0) {                         // sonar-43ov: first order, on the constant term only
    const double mr = w[0], mi = w[1];             // w_1 += w_0 (-i th1)
    w[2] += mi * th1;
    w[3] -= mr * th1;
  } else {
    // w_j = sum_k c_k r_(j-k), r_0 = 1, r_1 = -i th1, r_2 = -i th2 - th1^2 / 2.
    const double th2 = kConvTwoPi * s.band * kappa * s.duration;
    const double r_re[3] = {1.0, 0.0, -0.5 * th1 * th1};
    const double r_im[3] = {0.0, -th1, -th2};
    double c[2 * kConvMaxKnots];
    for (int k = 0; k < 2 * s.n_knots; ++k) c[k] = w[k];
    const int D = conv_trains(s);
    for (int j = 0; j < D; ++j) {
      double wr = 0.0, wi = 0.0;
      for (int k = 0; k < s.n_knots; ++k) {
        const int r = j - k;
        if (r < 0 || r > s.ramp_order || r > 2) continue;
        wr += c[2 * k] * r_re[r] - c[2 * k + 1] * r_im[r];
        wi += c[2 * k] * r_im[r] + c[2 * k + 1] * r_re[r];
      }
      w[2 * j] = wr;
      w[2 * j + 1] = wi;
    }
  }
  const double xf = (tau - s.start) * s.fu;
  const double jf = ::floor(xf);
  const double f = xf - jf;
  L[0] = -f * (f - 1.0) * (f - 2.0) / 6.0;
  L[1] = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
  L[2] = -(f + 1.0) * f * (f - 2.0) / 2.0;
  L[3] = (f + 1.0) * f * (f - 1.0) / 6.0;
  *first = static_cast<std::int64_t>(jf) + s.offset - 1;
  return true;
}

/// env(u) exp(2 pi i phase(u)) of the analytic waveform at emission time u, minus the carrier at time up, times the
/// amplitude: one sample of fast_seabed.py `_templates`' pulse (as cycles and an envelope).
SONAR_HD inline void conv_pulse_sample(const ConvScalars& s, double u, double up, double* re, double* im) {
  const double T = s.duration, f0 = s.f0, f1 = s.f1;
  const double x = u / T;
  double env = (x >= 0.0 && x <= 1.0) ? 1.0 : 0.0;
  const double alpha = s.window_alpha;
  if (alpha > 0.0 && s.wave != ConvWave::Gaussian) {
    const double edge = 0.5 * alpha;
    env *= x < edge ? 0.5 * (1.0 - ::cos(kConvPi * x / edge))
                    : (x > 1.0 - edge ? 0.5 * (1.0 - ::cos(kConvPi * (1.0 - x) / edge)) : 1.0);
  }
  double phase;
  if (s.wave == ConvWave::Cw) {
    phase = f0 * u;
  } else if (s.wave == ConvWave::Lfm) {
    phase = (f0 + 0.5 * (f1 - f0) / T * u) * u;
  } else if (s.wave == ConvWave::Hfm) {
    const double k = (1.0 / f1 - 1.0 / f0) / T;
    const double xk = k * f0 * u;
    phase = ::fabs(xk) < 1e-12 ? f0 * u * (1.0 - 0.5 * xk) : ::log1p(xk > -0.999999 ? xk : -0.999999) / k;
  } else {
    const double sigma = ::sqrt(2.0 * ::log(2.0)) / (kConvPi * (f1 - f0));
    const double z = (u - 0.5 * T) / sigma;
    env *= ::exp(-0.5 * z * z);
    phase = 0.5 * (f0 + f1) * (u - 0.5 * T);
  }
  const double a = s.amplitude * env;
  const double ang = kConvTwoPi * phase - kConvTwoPi * s.fc * up;
  *re = a * ::cos(ang);
  *im = a * ::sin(ang);
}

/// Fine-grid samples of a bin's compressed pulse: j from -margin to floor(T fu) + margin (fast_seabed.py `_templates`).
SONAR_HD inline std::int64_t conv_template_margin(const ConvScalars& s, double kappa_bin) {
  return static_cast<std::int64_t>(::ceil(::fabs(kappa_bin) * s.duration * s.fu)) + 4;
}

/// Sample j of the bin's pulse p_k(u') = A s(T/2 + (u' - T/2) / (1 + kappa)) exp(-2 pi i fc u') at u' = j / fu, times
/// x^k (x = u' / T - 1/2) for train k < n_knots: out [2 n_knots] (re, im).
SONAR_HD inline void conv_template_value(const ConvScalars& s, double kappa_bin, std::int64_t j, double* out) {
  const double up = static_cast<double>(j) / s.fu;
  const double T = s.duration;
  double re, im;
  conv_pulse_sample(s, 0.5 * T + (up - 0.5 * T) / (1.0 + kappa_bin), up, &re, &im);
  const double x = up / T - 0.5;
  double xk = 1.0;
  for (int k = 0; k < conv_trains(s); ++k) {
    out[2 * k] = re * xk;
    out[2 * k + 1] = im * xk;
    xk *= x;
  }
}

}  // namespace sonar::sim
