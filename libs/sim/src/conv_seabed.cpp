// The convolution seabed's ping on the host (sonar-lnnh; see conv_seabed.hpp). OpenMP over blocks of points for the
// cull and the preparation, over bins for the pulse spectra and over elements for the trains, FFTs and decimation;
// each task writes only its own rows, so the record does not depend on the thread count.
#include "sonar/sim/conv_seabed.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "pocketfft_hdronly.h"
#include "sonar/core/parallel.hpp"
#include "sonar/sim/mesh_targets.hpp"

namespace sonar::sim {

namespace {

using Cd = std::complex<double>;

void bounding_sphere(const Occluder& o, double* c, double* rad) {
  if (o.kind == OccluderKind::Sphere) {
    c[0] = o.v[0];
    c[1] = o.v[1];
    c[2] = o.v[2];
    *rad = o.v[3];
    return;
  }
  const double e[3] = {o.v[3] - o.v[0], o.v[4] - o.v[1], o.v[5] - o.v[2]};
  for (int x = 0; x < 3; ++x) c[x] = 0.5 * (o.v[x] + o.v[3 + x]);
  const double half = 0.5 * std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
  *rad = o.kind == OccluderKind::Box ? half : half + o.v[6];
}

}  // namespace

ConvCone conv_cone(const Occluder& occ, const double* sensor) {
  ConvCone k{};
  double c[3], rad;
  bounding_sphere(occ, c, &rad);
  for (int x = 0; x < 3; ++x) k.to_c[x] = c[x] - sensor[x];
  k.dist = std::sqrt(k.to_c[0] * k.to_c[0] + k.to_c[1] * k.to_c[1] + k.to_c[2] * k.to_c[2]);
  k.rad = rad;
  k.test_all = k.dist <= rad * 1.001 ? 1 : 0;
  const double ratio = rad * 1.001 / (k.dist > 0.0 ? k.dist : 1.0);
  k.cos_cone = std::sqrt(std::max(1.0 - ratio * ratio, 0.0));
  return k;
}

void conv_seabed_floor_mask(const ConvBed& bed, const ConvPingInput& in, std::uint8_t* keep) {
  const ConvScalars& s = in.s;
  const std::int64_t P = bed.size();
  const double* pos = bed.positions.data();
  constexpr std::int64_t kBlock = 8192;
  const std::int64_t n_blocks = (P + kBlock - 1) / kBlock;
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t i1 = std::min(P, (blk + 1) * kBlock);
    for (std::int64_t i = blk * kBlock; i < i1; ++i) {
      keep[i] = 0;
      if (bed.amplitudes[static_cast<std::size_t>(i)] == Cd(0.0, 0.0)) continue;
      if (!in.hidden.empty() && in.hidden[static_cast<std::size_t>(i)]) continue;
      if (s.use_floor && !s.raw) {
        const double* q = pos + 3 * i;
        double gain = 1.0;
        if (s.floor_tx_on) {
          const double d[3] = {q[0] - s.tx_position[0], q[1] - s.tx_position[1], q[2] - s.tx_position[2]};
          const double r = std::max(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-12);
          gain *= conv_power(s.floor_tx, d[0] / r, d[1] / r, d[2] / r);
        }
        if (s.floor_rx_on) {
          const double d[3] = {q[0] - s.rx_reference[0], q[1] - s.rx_reference[1], q[2] - s.rx_reference[2]};
          const double r = std::max(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-12);
          gain *= conv_power(s.floor_rx, d[0] / r, d[1] / r, d[2] / r);
        }
        if (!(gain >= s.floor)) continue;
      }
      keep[i] = 1;
    }
  });
}

void conv_seabed_mesh_hidden(const ConvBed& bed, ConvPingInput& in) {
  if (in.meshes.empty()) return;
  const std::int64_t P = bed.size();
  if (in.mesh_spheres.size() != 4 * in.meshes.size()) throw std::invalid_argument("conv_seabed: mesh_spheres [meshes, 4]");
  if (in.hidden.empty()) in.hidden.assign(static_cast<std::size_t>(P), 0);
  std::vector<const MeshBvh*> meshes;
  meshes.swap(in.meshes);
  std::vector<std::uint8_t> keep(static_cast<std::size_t>(P));
  conv_seabed_floor_mask(bed, in, keep.data());          // with the caller's mask: hidden points are not tested again
  std::vector<std::int64_t> idx;
  for (std::int64_t i = 0; i < P; ++i) {
    if (keep[static_cast<std::size_t>(i)]) idx.push_back(i);
  }
  const auto K = static_cast<std::int64_t>(idx.size());
  const double* pos = bed.positions.data();
  const ConvScalars& s = in.s;
  for (std::size_t mi = 0; mi < meshes.size(); ++mi) {
    const double* sp = in.mesh_spheres.data() + 4 * mi;
    for (const double* sensor : {s.tx_position, s.rx_reference}) {
      // The cone of the bounding sphere seen from the sensor (fast_seabed.py `_visible`).
      Occluder sphere;
      sphere.kind = OccluderKind::Sphere;
      for (int x = 0; x < 4; ++x) sphere.v[x] = sp[x];
      const ConvCone k = conv_cone(sphere, sensor);
      const Vec3d origin{sensor[0], sensor[1], sensor[2]};
      constexpr std::int64_t kBlock = 4096;
      parallel_for_host((K + kBlock - 1) / kBlock, [&](std::int64_t blk) {
        const std::int64_t k1 = std::min(K, (blk + 1) * kBlock);
        for (std::int64_t kk = blk * kBlock; kk < k1; ++kk) {
          const std::int64_t i = idx[static_cast<std::size_t>(kk)];
          if (in.hidden[static_cast<std::size_t>(i)]) continue;
          const double* q = pos + 3 * i;
          if (!k.test_all) {
            const double d[3] = {q[0] - sensor[0], q[1] - sensor[1], q[2] - sensor[2]};
            const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double dot = d[0] * k.to_c[0] + d[1] * k.to_c[1] + d[2] * k.to_c[2];
            if (!(dot >= k.cos_cone * k.dist * r && r >= k.dist - k.rad * 1.001)) continue;
          }
          if (meshes[mi]->occluded_one(origin, Vec3d{q[0], q[1], q[2]}, 1e-5, s.t_end)) {
            in.hidden[static_cast<std::size_t>(i)] = 1;
          }
        }
      });
    }
  }
}

void conv_seabed_cull_prep(const ConvBed& bed, const ConvPingInput& in, std::vector<std::int64_t>& kept,
                           std::vector<std::int64_t>& bins, std::vector<ConvPointPrep>& prep) {
  const ConvScalars& s = in.s;
  const std::int64_t P = bed.size();
  if (!in.hidden.empty() && static_cast<std::int64_t>(in.hidden.size()) != P) {
    throw std::invalid_argument("conv_seabed: hidden has one flag a bed point");
  }
  const double* pos = bed.positions.data();
  std::vector<std::uint8_t> keep(static_cast<std::size_t>(P), 0);
  constexpr std::int64_t kBlock = 8192;
  // 1. Zero amplitudes, the beam floor (simulator.simulate_ping's, on the same directions) and the caller's mask.
  conv_seabed_floor_mask(bed, in, keep.data());
  // 2. Shadows: each occluder, from the projector and the array centre, on the points inside its cone only
  // (occluders.cpp's arithmetic, Scene.visible's answers).
  if (!in.occluders.empty() && !s.raw) {
    std::vector<std::int64_t> idx;
    for (std::int64_t i = 0; i < P; ++i) {
      if (keep[static_cast<std::size_t>(i)]) idx.push_back(i);
    }
    for (const double* sensor : {s.tx_position, s.rx_reference}) {
      for (const Occluder& occ : in.occluders) {
        const ConvCone k = conv_cone(occ, sensor);
        std::vector<std::int64_t> cand;
        for (const std::int64_t i : idx) {
          if (!keep[static_cast<std::size_t>(i)]) continue;
          if (!k.test_all) {
            const double* q = pos + 3 * i;
            const double d[3] = {q[0] - sensor[0], q[1] - sensor[1], q[2] - sensor[2]};
            const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double dot = d[0] * k.to_c[0] + d[1] * k.to_c[1] + d[2] * k.to_c[2];
            if (!(dot >= k.cos_cone * k.dist * r && r >= k.dist - k.rad * 1.001)) continue;
          }
          cand.push_back(i);
        }
        if (cand.empty()) continue;
        std::vector<double> pts(3 * cand.size());
        for (std::size_t c = 0; c < cand.size(); ++c) {
          for (int x = 0; x < 3; ++x) pts[3 * c + x] = pos[3 * cand[c] + x];
        }
        std::vector<std::uint8_t> vis(cand.size(), 1);
        occluders_visible(sensor, pts.data(), static_cast<std::int64_t>(cand.size()), &occ, 1, s.t_end, vis.data());
        for (std::size_t c = 0; c < cand.size(); ++c) {
          if (!vis[c]) keep[static_cast<std::size_t>(cand[c])] = 0;
        }
      }
    }
  }
  // 3. Preparation of every kept point, then the kept points sorted by bin (index order within a bin).
  std::vector<std::int64_t> idx;
  for (std::int64_t i = 0; i < P; ++i) {
    if (keep[static_cast<std::size_t>(i)]) idx.push_back(i);
  }
  const auto K = static_cast<std::int64_t>(idx.size());
  std::vector<ConvPointPrep> pr(static_cast<std::size_t>(K));
  std::vector<std::int64_t> bn(static_cast<std::size_t>(K), kConvNoBin);
  const std::int64_t k_blocks = (K + kBlock - 1) / kBlock;
  parallel_for_host(k_blocks, [&](std::int64_t blk) {
    const std::int64_t k1 = std::min(K, (blk + 1) * kBlock);
    for (std::int64_t k = blk * kBlock; k < k1; ++k) {
      const std::int64_t i = idx[static_cast<std::size_t>(k)];
      const Cd a = bed.amplitudes[static_cast<std::size_t>(i)];
      const double* nrm = bed.any_normal ? bed.normals.data() + 3 * i : nullptr;
      std::int64_t b = kConvNoBin;
      if (conv_prepare(s, pos + 3 * i, a.real(), a.imag(), nrm, &pr[static_cast<std::size_t>(k)], &b)) {
        bn[static_cast<std::size_t>(k)] = b;
      }
    }
  });
  std::vector<std::int64_t> order;
  order.reserve(static_cast<std::size_t>(K));
  for (std::int64_t k = 0; k < K; ++k) {
    if (bn[static_cast<std::size_t>(k)] != kConvNoBin) order.push_back(k);
  }
  std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
    return bn[static_cast<std::size_t>(a)] < bn[static_cast<std::size_t>(b)];
  });
  kept.resize(order.size());
  bins.resize(order.size());
  prep.resize(order.size());
  for (std::size_t o = 0; o < order.size(); ++o) {
    const auto k = static_cast<std::size_t>(order[o]);
    kept[o] = idx[k];
    bins[o] = bn[k];
    prep[o] = pr[k];
  }
}

void conv_seabed_templates_host(const ConvScalars& s, double kappa_bin, std::complex<double>* P) {
  const std::int64_t n_fft = s.n_fft;
  const int K = conv_trains(s);
  std::fill(P, P + K * n_fft, Cd(0.0, 0.0));
  const std::int64_t margin = conv_template_margin(s, kappa_bin);
  const auto j_hi = static_cast<std::int64_t>(std::floor(s.duration * s.fu)) + margin;
  for (std::int64_t j = -margin; j <= j_hi; ++j) {
    double v[2 * kConvMaxTrains];
    conv_template_value(s, kappa_bin, j, v);
    const std::int64_t at = ((j % n_fft) + n_fft) % n_fft;
    for (int k = 0; k < K; ++k) P[k * n_fft + at] = Cd(v[2 * k], v[2 * k + 1]);
  }
  const pocketfft::shape_t shape{static_cast<std::size_t>(n_fft)};
  const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(Cd))};
  for (int k = 0; k < K; ++k) pocketfft::c2c(shape, stride, stride, {0}, true, P + k * n_fft, P + k * n_fft, 1.0);
}

void conv_seabed_finish_row(const ConvScalars& s, std::int64_t m, std::complex<double>* spec, float* out_real,
                            std::complex<float>* out_complex) {
  const pocketfft::shape_t shape{static_cast<std::size_t>(s.n_fft)};
  const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(Cd))};
  pocketfft::c2c(shape, stride, stride, {0}, false, spec, spec, 1.0 / static_cast<double>(s.n_fft));
  for (std::int64_t i = 0; i < s.n; ++i) {
    const Cd v = spec[s.offset + i * s.U];
    if (s.baseband) {
      out_complex[m * s.n + i] = std::complex<float>(static_cast<float>(v.real()), static_cast<float>(v.imag()));
    } else {
      const double ang = kConvTwoPi * s.fc * (s.start + static_cast<double>(i) / s.fs);
      out_real[m * s.n + i] = static_cast<float>(v.real() * std::cos(ang) - v.imag() * std::sin(ang));
    }
  }
}

void conv_seabed_add_bin_host(const ConvScalars& s, std::int64_t M, const std::complex<float>* trains,
                              const std::complex<double>* P, std::complex<double>* spec) {
  const std::int64_t n_fft = s.n_fft;
  const int K = conv_trains(s);
  const pocketfft::shape_t shape{static_cast<std::size_t>(n_fft)};
  const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(Cd))};
  parallel_for_host(M, [&](std::int64_t m) {
    std::vector<Cd> h(static_cast<std::size_t>(n_fft));
    Cd* row = spec + m * n_fft;
    for (int k = 0; k < K; ++k) {
      const std::complex<float>* t = trains + (k * M + m) * n_fft;
      for (std::int64_t j = 0; j < n_fft; ++j) h[static_cast<std::size_t>(j)] = Cd(t[j].real(), t[j].imag());
      pocketfft::c2c(shape, stride, stride, {0}, true, h.data(), h.data(), 1.0);
      const Cd* Pk = P + k * n_fft;
      for (std::int64_t j = 0; j < n_fft; ++j) row[j] += h[static_cast<std::size_t>(j)] * Pk[j];
    }
  });
}

void conv_seabed_ping_host(const ConvBed& bed, const ConvPingInput& in, float* out_real, std::complex<float>* out_complex,
                           ConvStats* stats) {
  const ConvScalars& s = in.s;
  const std::int64_t M = in.n_elements();
  if (static_cast<std::int64_t>(in.element_patterns.size()) != M) {
    throw std::invalid_argument("conv_seabed: one pattern an element");
  }
  if (s.n_fft <= 0 || s.U <= 0 || s.n < 0 || s.offset < 0 || s.offset + s.n * s.U > s.n_fft) {
    throw std::invalid_argument("conv_seabed: inconsistent fine grid");
  }
  std::vector<std::int64_t> kept, bins;
  std::vector<ConvPointPrep> prep;
  conv_seabed_cull_prep(bed, in, kept, bins, prep);
  // Bin boundaries in the sorted list.
  std::vector<std::int64_t> bin_value, bin_start;
  for (std::size_t o = 0; o < bins.size(); ++o) {
    if (o == 0 || bins[o] != bins[o - 1]) {
      bin_value.push_back(bins[o]);
      bin_start.push_back(static_cast<std::int64_t>(o));
    }
  }
  bin_start.push_back(static_cast<std::int64_t>(bins.size()));
  const auto NB = static_cast<std::int64_t>(bin_value.size());
  const std::int64_t n_fft = s.n_fft;
  // The bins' pulse spectra (OpenMP over bins).
  const int K = conv_trains(s);
  std::vector<Cd> tpl(static_cast<std::size_t>(K * NB * n_fft));
  parallel_for_host(NB, [&](std::int64_t b) {
    conv_seabed_templates_host(s, static_cast<double>(bin_value[static_cast<std::size_t>(b)]) * s.kappa_width,
                               tpl.data() + K * b * n_fft);
  });
  std::vector<std::int64_t> counts(static_cast<std::size_t>(M), 0);
  const pocketfft::shape_t shape{static_cast<std::size_t>(n_fft)};
  const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(Cd))};
  const double* pos = bed.positions.data();
  parallel_for_host(M, [&](std::int64_t m) {
    std::vector<Cd> spec(static_cast<std::size_t>(n_fft), Cd(0.0, 0.0));
    std::vector<Cd> h(static_cast<std::size_t>(K * n_fft));
    const double* e = in.elements.data() + 3 * m;
    const ConvPattern& pat = in.element_patterns[static_cast<std::size_t>(m)];
    std::int64_t n_ok = 0;
    for (std::int64_t b = 0; b < NB; ++b) {
      std::fill(h.begin(), h.end(), Cd(0.0, 0.0));
      const double k_b = static_cast<double>(bin_value[static_cast<std::size_t>(b)]) * s.kappa_width;
      for (std::int64_t o = bin_start[static_cast<std::size_t>(b)]; o < bin_start[static_cast<std::size_t>(b + 1)]; ++o) {
        double w[2 * kConvMaxTrains], L[4];
        std::int64_t first = 0;
        if (!conv_pair(s, pos + 3 * kept[static_cast<std::size_t>(o)], prep[static_cast<std::size_t>(o)], k_b, e, pat, w,
                       &first, L)) {
          continue;
        }
        ++n_ok;
        for (int t = 0; t < 4; ++t) {
          const std::int64_t j = first + t;
          if (j < 0 || j >= n_fft) continue;
          for (int k = 0; k < K; ++k) h[static_cast<std::size_t>(k * n_fft + j)] += Cd(w[2 * k] * L[t], w[2 * k + 1] * L[t]);
        }
      }
      const Cd* P = tpl.data() + K * b * n_fft;
      for (int k = 0; k < K; ++k) {
        Cd* hk = h.data() + k * n_fft;
        pocketfft::c2c(shape, stride, stride, {0}, true, hk, hk, 1.0);
        for (std::int64_t j = 0; j < n_fft; ++j) spec[static_cast<std::size_t>(j)] += hk[j] * P[k * n_fft + j];
      }
    }
    counts[static_cast<std::size_t>(m)] = n_ok;
    conv_seabed_finish_row(s, m, spec.data(), out_real, out_complex);
  });
  if (stats != nullptr) {
    stats->points += bed.size();
    stats->kept += static_cast<std::int64_t>(kept.size());
    stats->pairs += std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
    stats->bins += NB;
  }
}

void conv_seabed_float_setup(const ConvBed& bed, const ConvPingInput& in, const std::vector<std::int64_t>& kept,
                             const std::vector<std::int64_t>& bins, const std::vector<ConvPointPrep>& prep,
                             ConvFloatParams& params, std::vector<ConvFloatElement>& elements,
                             std::vector<ConvFloatPoint>& points) {
  const ConvScalars& s = in.s;
  const std::int64_t M = in.n_elements();
  params = ConvFloatParams{};
  params.n_fft = s.n_fft;
  params.M = M;
  params.count = 0;
  params.offset = s.offset;
  params.c = static_cast<float>(s.c);
  params.fc = static_cast<float>(s.fc);
  params.fu = static_cast<float>(s.fu);
  params.f_mid = static_cast<float>(s.f_mid);
  params.duration = static_cast<float>(s.duration);
  for (int i = 0; i < kConvMaxKnots; ++i) {
    params.ratio[i] = static_cast<float>(s.ratio[i]);
    params.alpha[i] = static_cast<float>(s.alpha[i]);
  }
  for (int i = 0; i < kConvMaxKnots * kConvMaxKnots; ++i) params.minv[i] = static_cast<float>(s.minv[i]);
  params.n_knots = s.n_knots;
  params.ramp_order = s.ramp_order;
  params.band = static_cast<float>(s.band);
  params.xf_lo = static_cast<float>((s.t_lo - s.start) * s.fu);
  params.xf_hi = static_cast<float>((s.t_hi - s.start) * s.fu);
  for (int x = 0; x < 3; ++x) params.v[x] = static_cast<float>(s.rx_vel[x]);
  params.spreading = s.spreading;
  params.passes = s.passes;
  elements.resize(static_cast<std::size_t>(M));
  for (std::int64_t m = 0; m < M; ++m) {
    ConvFloatElement& e = elements[static_cast<std::size_t>(m)];
    const ConvPattern& p = in.element_patterns[static_cast<std::size_t>(m)];
    for (int x = 0; x < 3; ++x) e.d[x] = static_cast<float>(in.elements[3 * m + x] - s.rx_mean[x]);
    for (int x = 0; x < 9; ++x) e.axes[x] = static_cast<float>(p.axes[x]);
    e.bw_az = static_cast<float>(p.bw_az);
    e.bw_el = static_cast<float>(p.bw_el);
    e.has_az = p.has_az;
    e.has_el = p.has_el;
  }
  const auto K = static_cast<std::int64_t>(kept.size());
  points.resize(static_cast<std::size_t>(K));
  const double* pos = bed.positions.data();
  parallel_for_host((K + 8191) / 8192, [&](std::int64_t blk) {
    const std::int64_t k1 = std::min(K, (blk + 1) * 8192);
    for (std::int64_t k = blk * 8192; k < k1; ++k) {
      const double* q = pos + 3 * kept[static_cast<std::size_t>(k)];
      const ConvPointPrep& pr = prep[static_cast<std::size_t>(k)];
      ConvFloatPoint& o = points[static_cast<std::size_t>(k)];
      const double p[3] = {q[0] - s.rx_mean[0], q[1] - s.rx_mean[1], q[2] - s.rx_mean[2]};
      const double R = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
      const double t0 = pr.ts + R / s.c;
      const double x0 = (t0 - 0.5 * s.duration - s.start) * s.fu;
      const double jb = std::floor(x0);
      const double cyc = s.fc * (t0 - 0.5 * s.duration);
      for (int x = 0; x < 3; ++x) o.p[x] = static_cast<float>(p[x]);
      o.r_ref = static_cast<float>(R);
      o.t0 = static_cast<float>(t0);
      o.frac0 = static_cast<float>(cyc - std::floor(cyc));
      o.xfrac0 = static_cast<float>(x0 - jb);
      o.r_o = static_cast<float>(pr.r_o);
      o.kappa_rel = static_cast<float>(pr.kappa_tx - static_cast<double>(bins[static_cast<std::size_t>(k)]) * s.kappa_width);
      for (int i = 0; i < kConvMaxKnots; ++i) {
        o.are[i] = static_cast<float>(pr.are[i]);
        o.aim[i] = static_cast<float>(pr.aim[i]);
      }
      o.pad0 = 0.0f;
      o.j_base = static_cast<std::int64_t>(jb);
    }
  });
}

std::vector<float> conv_fft_twiddles(std::int64_t n) {
  std::vector<float> tw(static_cast<std::size_t>(std::max<std::int64_t>(n, 2)), 0.0f);
  for (std::int64_t k = 0; k < n / 2; ++k) {
    const double a = -kConvTwoPi * static_cast<double>(k) / static_cast<double>(n);
    tw[static_cast<std::size_t>(2 * k)] = static_cast<float>(std::cos(a));
    tw[static_cast<std::size_t>(2 * k + 1)] = static_cast<float>(std::sin(a));
  }
  return tw;
}

void conv_fft_float_host(float* data, float* scratch, std::int64_t n, std::int64_t rows, bool inverse, const float* tw) {
  if (n < 2 || (n & (n - 1)) != 0) throw std::invalid_argument("conv_fft_float_host: n must be a power of two >= 2");
  float* src = data;
  float* dst = scratch;
  for (std::int64_t ns = 1; ns < n; ns *= 2) {
    const ConvFftParams p{n, rows, ns, inverse ? 1 : 0, 0};
    const std::int64_t total = rows * (n / 2);
    parallel_for_host((total + 4095) / 4096, [&](std::int64_t blk) {
      const std::int64_t t1 = std::min(total, (blk + 1) * 4096);
      for (std::int64_t t = blk * 4096; t < t1; ++t) conv_fft_butterfly(p, t, src, dst, tw);
    });
    std::swap(src, dst);
  }
  if (src != data) std::copy(src, src + 2 * rows * n, data);
}

void conv_seabed_template_samples(const ConvScalars& s, double kappa_bin, float* P) {
  const std::int64_t n_fft = s.n_fft;
  const int K = conv_trains(s);
  std::fill(P, P + 2 * K * n_fft, 0.0f);
  const std::int64_t margin = conv_template_margin(s, kappa_bin);
  const auto j_hi = static_cast<std::int64_t>(std::floor(s.duration * s.fu)) + margin;
  for (std::int64_t j = -margin; j <= j_hi; ++j) {
    double v[2 * kConvMaxTrains];
    conv_template_value(s, kappa_bin, j, v);
    const std::int64_t at = ((j % n_fft) + n_fft) % n_fft;
    for (int k = 0; k < K; ++k) {
      P[2 * (k * n_fft + at)] = static_cast<float>(v[2 * k]);
      P[2 * (k * n_fft + at) + 1] = static_cast<float>(v[2 * k + 1]);
    }
  }
}

void conv_seabed_decimate_row(const ConvScalars& s, std::int64_t m, const float* time_row, float* out_real,
                              std::complex<float>* out_complex) {
  const double inv_n = 1.0 / static_cast<double>(s.n_fft);
  for (std::int64_t i = 0; i < s.n; ++i) {
    const std::int64_t at = s.offset + i * s.U;
    const Cd v(static_cast<double>(time_row[2 * at]) * inv_n, static_cast<double>(time_row[2 * at + 1]) * inv_n);
    if (s.baseband) {
      out_complex[m * s.n + i] = std::complex<float>(static_cast<float>(v.real()), static_cast<float>(v.imag()));
    } else {
      const double ang = kConvTwoPi * s.fc * (s.start + static_cast<double>(i) / s.fs);
      out_real[m * s.n + i] = static_cast<float>(v.real() * std::cos(ang) - v.imag() * std::sin(ang));
    }
  }
}

void conv_seabed_ping_float_host(const ConvBed& bed, const ConvPingInput& in, float* out_real,
                                 std::complex<float>* out_complex, ConvStats* stats) {
  const ConvScalars& s = in.s;   // sonar-jc0k: the float arithmetic has the second-order ramp too (n_knots + ramp_order trains)
  const std::int64_t M = in.n_elements();
  const std::int64_t n_fft = s.n_fft;
  std::vector<std::int64_t> kept, bins;
  std::vector<ConvPointPrep> prep;
  conv_seabed_cull_prep(bed, in, kept, bins, prep);
  ConvFloatParams fp{};
  std::vector<ConvFloatElement> fe;
  std::vector<ConvFloatPoint> pts;
  conv_seabed_float_setup(bed, in, kept, bins, prep, fp, fe, pts);
  const int K = conv_trains(s);
  // sonar-jc0k: everything after the pairs in float too, as the Metal path (conv_fft_float.hpp).
  std::vector<float> spec(static_cast<std::size_t>(2 * M * n_fft), 0.0f);
  std::vector<std::complex<float>> trains(static_cast<std::size_t>(K * M * n_fft));
  std::vector<float> scratch(static_cast<std::size_t>(2 * K * M * n_fft));
  std::vector<float> P(static_cast<std::size_t>(2 * K * n_fft));
  const std::vector<float> tw = conv_fft_twiddles(n_fft);
  const ConvMacParams mac{n_fft, M, K, 0};
  std::vector<std::int64_t> counts(static_cast<std::size_t>(M), 0);
  std::int64_t n_bins = 0;
  for (std::size_t o0 = 0; o0 < bins.size();) {
    std::size_t o1 = o0;
    while (o1 < bins.size() && bins[o1] == bins[o0]) ++o1;
    ++n_bins;
    std::fill(trains.begin(), trains.end(), std::complex<float>(0.0f, 0.0f));
    parallel_for_host(M, [&](std::int64_t m) {
      for (std::size_t o = o0; o < o1; ++o) {
        float w[2 * kConvMaxTrains], L[4];
        std::int64_t first = 0;
        if (!conv_float_pair(fp, pts[o], fe[static_cast<std::size_t>(m)], w, &first, L)) continue;
        ++counts[static_cast<std::size_t>(m)];
        for (int t = 0; t < 4; ++t) {
          const std::int64_t j = first + t;
          if (j < 0 || j >= n_fft) continue;
          for (int k = 0; k < K; ++k) trains[static_cast<std::size_t>((k * M + m) * n_fft + j)] += std::complex<float>(w[2 * k] * L[t], w[2 * k + 1] * L[t]);
        }
      }
    });
    float* tr = reinterpret_cast<float*>(trains.data());
    conv_fft_float_host(tr, scratch.data(), n_fft, K * M, false, tw.data());
    conv_seabed_template_samples(s, static_cast<double>(bins[o0]) * s.kappa_width, P.data());
    conv_fft_float_host(P.data(), scratch.data(), n_fft, K, false, tw.data());
    parallel_for_host(M, [&](std::int64_t m) {
      for (std::int64_t j = 0; j < n_fft; ++j) conv_fft_mac(mac, m * n_fft + j, tr, P.data(), spec.data());
    });
    o0 = o1;
  }
  if (M > 0) {
    conv_fft_float_host(spec.data(), scratch.data(), n_fft, M, true, tw.data());
    parallel_for_host(M, [&](std::int64_t m) {
      conv_seabed_decimate_row(s, m, spec.data() + 2 * m * n_fft, out_real, out_complex);
    });
  }
  if (stats != nullptr) {
    stats->points += bed.size();
    stats->kept += static_cast<std::int64_t>(kept.size());
    stats->pairs += std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
    stats->bins += n_bins;
  }
}

}  // namespace sonar::sim
