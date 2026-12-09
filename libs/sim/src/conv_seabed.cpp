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
  const std::int64_t n_blocks = (P + kBlock - 1) / kBlock;
  // 1. Zero amplitudes, the beam floor (simulator.simulate_ping's, on the same directions) and the caller's mask.
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t i1 = std::min(P, (blk + 1) * kBlock);
    for (std::int64_t i = blk * kBlock; i < i1; ++i) {
      if (bed.amplitudes[static_cast<std::size_t>(i)] == Cd(0.0, 0.0)) continue;
      if (!in.hidden.empty() && in.hidden[static_cast<std::size_t>(i)]) continue;
      if (s.use_floor) {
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
      keep[static_cast<std::size_t>(i)] = 1;
    }
  });
  // 2. Shadows: each occluder, from the projector and the array centre, on the points inside its cone only
  // (occluders.cpp's arithmetic, Scene.visible's answers).
  if (!in.occluders.empty()) {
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

void conv_seabed_templates_host(const ConvScalars& s, double kappa_bin, std::complex<double>* P, std::complex<double>* P1) {
  const std::int64_t n_fft = s.n_fft;
  std::fill(P, P + n_fft, Cd(0.0, 0.0));
  std::fill(P1, P1 + n_fft, Cd(0.0, 0.0));
  const std::int64_t margin = conv_template_margin(s, kappa_bin);
  const auto j_hi = static_cast<std::int64_t>(std::floor(s.duration * s.fu)) + margin;
  for (std::int64_t j = -margin; j <= j_hi; ++j) {
    double p[2], p1[2];
    conv_template_value(s, kappa_bin, j, p, p1);
    const std::int64_t at = ((j % n_fft) + n_fft) % n_fft;
    P[at] = Cd(p[0], p[1]);
    P1[at] = Cd(p1[0], p1[1]);
  }
  const pocketfft::shape_t shape{static_cast<std::size_t>(n_fft)};
  const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(Cd))};
  pocketfft::c2c(shape, stride, stride, {0}, true, P, P, 1.0);
  pocketfft::c2c(shape, stride, stride, {0}, true, P1, P1, 1.0);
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
  std::vector<Cd> tpl(static_cast<std::size_t>(2 * NB * n_fft));
  parallel_for_host(NB, [&](std::int64_t b) {
    Cd* P = tpl.data() + 2 * b * n_fft;
    conv_seabed_templates_host(s, static_cast<double>(bin_value[static_cast<std::size_t>(b)]) * s.kappa_width, P, P + n_fft);
  });
  std::vector<std::int64_t> counts(static_cast<std::size_t>(M), 0);
  const pocketfft::shape_t shape{static_cast<std::size_t>(n_fft)};
  const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(Cd))};
  const double* pos = bed.positions.data();
  parallel_for_host(M, [&](std::int64_t m) {
    std::vector<Cd> spec(static_cast<std::size_t>(n_fft), Cd(0.0, 0.0));
    std::vector<Cd> hm(static_cast<std::size_t>(n_fft)), hd(static_cast<std::size_t>(n_fft));
    const double* e = in.elements.data() + 3 * m;
    const ConvPattern& pat = in.element_patterns[static_cast<std::size_t>(m)];
    std::int64_t n_ok = 0;
    for (std::int64_t b = 0; b < NB; ++b) {
      std::fill(hm.begin(), hm.end(), Cd(0.0, 0.0));
      std::fill(hd.begin(), hd.end(), Cd(0.0, 0.0));
      const double k_b = static_cast<double>(bin_value[static_cast<std::size_t>(b)]) * s.kappa_width;
      for (std::int64_t o = bin_start[static_cast<std::size_t>(b)]; o < bin_start[static_cast<std::size_t>(b + 1)]; ++o) {
        double wm[2], wd[2], L[4];
        std::int64_t first = 0;
        if (!conv_pair(s, pos + 3 * kept[static_cast<std::size_t>(o)], prep[static_cast<std::size_t>(o)], k_b, e, pat, wm,
                       wd, &first, L)) {
          continue;
        }
        ++n_ok;
        for (int k = 0; k < 4; ++k) {
          const std::int64_t j = first + k;
          if (j < 0 || j >= n_fft) continue;
          hm[static_cast<std::size_t>(j)] += Cd(wm[0] * L[k], wm[1] * L[k]);
          hd[static_cast<std::size_t>(j)] += Cd(wd[0] * L[k], wd[1] * L[k]);
        }
      }
      pocketfft::c2c(shape, stride, stride, {0}, true, hm.data(), hm.data(), 1.0);
      pocketfft::c2c(shape, stride, stride, {0}, true, hd.data(), hd.data(), 1.0);
      const Cd* P = tpl.data() + 2 * b * n_fft;
      const Cd* P1 = P + n_fft;
      for (std::int64_t j = 0; j < n_fft; ++j) {
        spec[static_cast<std::size_t>(j)] += hm[static_cast<std::size_t>(j)] * P[j] + hd[static_cast<std::size_t>(j)] * P1[j];
      }
    }
    counts[static_cast<std::size_t>(m)] = n_ok;
    pocketfft::c2c(shape, stride, stride, {0}, false, spec.data(), spec.data(), 1.0 / static_cast<double>(n_fft));
    for (std::int64_t i = 0; i < s.n; ++i) {
      const Cd v = spec[static_cast<std::size_t>(s.offset + i * s.U)];
      if (s.baseband) {
        out_complex[m * s.n + i] = std::complex<float>(static_cast<float>(v.real()), static_cast<float>(v.imag()));
      } else {
        const double ang = kConvTwoPi * s.fc * (s.start + static_cast<double>(i) / s.fs);
        out_real[m * s.n + i] = static_cast<float>(v.real() * std::cos(ang) - v.imag() * std::sin(ang));
      }
    }
  });
  if (stats != nullptr) {
    stats->points += bed.size();
    stats->kept += static_cast<std::int64_t>(kept.size());
    stats->pairs += std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
    stats->bins += NB;
  }
}

}  // namespace sonar::sim
