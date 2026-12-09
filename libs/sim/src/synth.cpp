#include "sonar/sim/synth.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "sonar/core/parallel.hpp"
#include "sonar/sim/metal_sim.hpp"
#include "sonar/sim/synth_kernel.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace sonar::sim {

#if SONAR_HAVE_CUDA
void synthesize_cuda(const SynthParams& params, const std::vector<SynthElement>& rx,
                     const std::vector<SynthPath>& paths, float* out);
#endif

namespace {

SynthElement make_element(const Pose& pose, const Element& e, const Vec3d& extra_offset) {
  SynthElement s;
  const Vec3d lever = e.lever_arm + extra_offset;
  s.position = world_position(pose, lever);
  s.velocity = world_velocity(pose, lever);
  const ElementAxes<double> body = element_axes(e.boresight);
  s.axes.boresight = world_direction(pose, body.boresight);
  s.axes.az = world_direction(pose, body.az);
  s.axes.el = world_direction(pose, body.el);
  s.beamwidth_az = e.beamwidth_az;
  s.beamwidth_el = e.beamwidth_el;
  s.lever_arm = lever;
  return s;
}

/// Highest frequency the pulse holds, Hz.
double top_frequency(const SynthParams& p) {
  double f = std::max(p.waveform.f_start, p.waveform.f_stop);
  if (p.waveform.type == 3) {
    for (int i = 0; i < p.envelope.n_bands; ++i) f = std::max(f, p.envelope.knot_frequency[i]);
    f = std::max(f, p.envelope.carrier);
  }
  return std::max(f, p.center_frequency);
}

double window_end(const SynthParams& p) {
  return std::max(p.start_time + static_cast<double>(p.n_samples) / p.sample_rate, 0.0);
}

}  // namespace

double arrival_residual_bound(double window_end, double speed, double sound_speed, double frequency, int passes) {
  if (!(speed > 0.0)) return 0.0;
  const double pi2 = 6.283185307179586476925;
  return window_end * std::pow(speed / sound_speed, passes) * pi2 * frequency;
}

int arrival_passes_for(double window_end, double speed, double sound_speed, double frequency, double tolerance) {
  if (!(tolerance > 0.0)) throw std::invalid_argument("arrival_passes_for: tolerance must be positive");
  if (!(speed < sound_speed)) throw std::invalid_argument("arrival_passes_for: the speed must be below the sound speed");
  for (int n = 1; n < 64; ++n) {
    if (arrival_residual_bound(window_end, speed, sound_speed, frequency, n) <= tolerance) return n;
  }
  return 64;
}

namespace {

/// Largest speeds that enter the two solves: {outbound points, receivers}.
ArrivalResidual solve_speeds(const SynthParams& params, const std::vector<SynthElement>& rx,
                             const std::vector<SynthPath>& paths) {
  double v_out = 0.0, v_back = 0.0;
  const double t_end = window_end(params);
  for (const SynthPath& p : paths) {
    v_out = std::max(v_out, norm(p.q_velocity) + norm(p.q_accel) * t_end);
  }
  const double v_acc = norm(params.platform_acceleration) * t_end;
  double max_lever = 0.0;
  for (const SynthElement& e : rx) {
    v_back = std::max(v_back, norm(e.velocity) + v_acc);
    max_lever = std::max(max_lever, norm(e.lever_arm));
  }
  if (params.trajectory != nullptr && params.n_trajectory >= 2) {
    for (int i = 0; i < params.n_trajectory; ++i) {
      const SynthTrajSample& k = params.trajectory[i];
      v_back = std::max(v_back, norm(k.velocity) + norm(k.euler_rate) * max_lever);
    }
  }
  return {v_out, v_back};
}

}  // namespace

ArrivalResidual arrival_residual(const SynthParams& params, const std::vector<SynthElement>& rx,
                                 const std::vector<SynthPath>& paths) {
  const ArrivalResidual v = solve_speeds(params, rx, paths);
  const double t_end = window_end(params), f = top_frequency(params);
  return {arrival_residual_bound(t_end, v.out, params.sound_speed, f, params.arrival_passes_out),
          arrival_residual_bound(t_end, v.back, params.sound_speed, f, params.arrival_passes_back)};
}

void set_arrival_passes(SynthParams& params, const std::vector<SynthElement>& rx,
                        const std::vector<SynthPath>& paths, double tolerance) {
  const ArrivalResidual v = solve_speeds(params, rx, paths);
  const double t_end = window_end(params), f = top_frequency(params);
  params.arrival_passes_out = arrival_passes_for(t_end, v.out, params.sound_speed, f, tolerance);
  params.arrival_passes_back = arrival_passes_for(t_end, v.back, params.sound_speed, f, tolerance);
}

double absorption_clamp_error_db(const SynthParams& p) {
  const double span = p.absorption_f_max - p.absorption_f_min;
  if (!(span > 0.0)) return 0.0;  // one value for every frequency: nothing is clamped
  const double step = span / (kAbsorptionTableSize - 1);
  const double slope_lo = (p.absorption_db_per_m[1] - p.absorption_db_per_m[0]) / step;
  const double slope_hi =
      (p.absorption_db_per_m[kAbsorptionTableSize - 1] - p.absorption_db_per_m[kAbsorptionTableSize - 2]) / step;
  double worst = 0.0;  // dB/m
  const auto read = [&](double f) {
    if (f < p.absorption_f_min) worst = std::max(worst, std::abs(slope_lo) * (p.absorption_f_min - f));
    if (f > p.absorption_f_max) worst = std::max(worst, std::abs(slope_hi) * (f - p.absorption_f_max));
  };
  const WaveformParams& w = p.waveform;
  if (w.type == 3) {
    for (int i = 0; i < p.envelope.n_bands; ++i) read(p.envelope.knot_frequency[i]);
  } else if (w.type == 0) {
    read(w.f_start);
  } else if (w.type == 1 || w.type == 4) {
    read(w.f_start);
    read(w.f_stop);
  } else {
    read(0.5 * (w.f_start + w.f_stop));
  }
  return worst * p.sound_speed * window_end(p);  // the longest two-way path the window holds
}

namespace {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2")
#endif

#if defined(__clang__)
__attribute__((target("avx2")))
#endif
void synth_4channels_avx2(const SynthParams& params, const SynthElement* rx4, const SynthPath* paths,
                          std::int64_t n_paths, float* out0, float* out1, float* out2, float* out3) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const WaveformParams& w = params.waveform;
  float* outs[4] = {out0, out1, out2, out3};
  const double pi2 = 6.283185307179586476925;
  const double c = params.sound_speed;
  const double T = w.duration;
  const double f_ref = params.center_frequency;
  const bool baseband = params.complex_baseband;
  const std::int64_t n_samples = params.n_samples;
  const std::int64_t block = w.type == 4 ? static_cast<std::int64_t>(params.hfm_reseed_interval) : 16;

  double fs_a[4], start_a[4], inv_fs_a[4];
  for (int m = 0; m < 4; ++m) {
    fs_a[m] = params.sample_rate * (1.0 + rx4[m].clock_drift);
    start_a[m] = params.start_time + rx4[m].clock_offset;
    inv_fs_a[m] = 1.0 / fs_a[m];
  }
  const __m256d v_start = _mm256_loadu_pd(start_a);
  const __m256d v_inv_fs = _mm256_loadu_pd(inv_fs_a);

  constexpr int kKnots = 16;
  const bool swept = (w.type == 1 || w.type == 4) && w.f_stop != w.f_start;
  const int n_knots = swept ? kKnots : 1;
  const double knots_per_second = n_knots / T;

  double knot_ratio[kKnots + 1];
  double knot_abs_db_per_m[kKnots + 1];
  for (int i = 0; i <= n_knots; ++i) {
    double freq = 0.0;
    if (w.type == 1 && swept) {
      freq = w.f_start + (w.f_stop - w.f_start) * i / n_knots;
    } else if (w.type == 4 && swept) {
      const double s = static_cast<double>(i) / n_knots;
      freq = 1.0 / ((1.0 - s) / w.f_start + s / w.f_stop);
    } else {
      freq = (w.type == 0 || w.type == 1 || w.type == 4) ? w.f_start : 0.5 * (w.f_start + w.f_stop);
    }
    knot_ratio[i] = f_ref > 0.0 ? freq / f_ref : 1.0;
    knot_abs_db_per_m[i] = absorption_db_per_m(params, freq);
  }

  double u_flat_lo = 1.0, u_flat_hi = -1.0;
  if (w.type != 2) {
    if (w.window_alpha <= 0.0) {
      u_flat_lo = 0.0;
      u_flat_hi = T;
    } else if (w.window_alpha < 1.0) {
      u_flat_lo = (0.5 * w.window_alpha * T) * (1.0 + 1e-11);
      u_flat_hi = ((1.0 - 0.5 * w.window_alpha) * T) * (1.0 - 1e-11);
    }
  }

  const Vec3d tx_pos_mid = params.tx.position + params.tx.velocity * (0.5 * T);
  const __m256d v_kps = _mm256_set1_pd(knots_per_second);
  const __m256d v_one = _mm256_set1_pd(1.0);
  const __m256d v_zero = _mm256_set1_pd(0.0);
  const __m256d v_u_lo = _mm256_set1_pd(u_flat_lo);
  const __m256d v_u_hi = _mm256_set1_pd(u_flat_hi);
  const __m128i v_kmax = _mm_set1_epi32(n_knots - 1);
  const __m128i v_lane_ofs = _mm_set_epi32(3, 2, 1, 0);
  const __m128 v_neg_zero_f = _mm_set1_ps(-0.0f);

  for (std::int64_t ip = 0; ip < n_paths; ++ip) {
    const SynthPath& path = paths[ip];
    if (path.amp_re == 0.0f && path.amp_im == 0.0f) continue;

    // Outbound leg is shared across all 4 receive channels.
    const auto solve_out = [&](double u_em, double& r_out) {
      const Vec3d tx_pos = params.tx.position + params.tx.velocity * u_em +
                           params.platform_acceleration * (0.5 * u_em * u_em);
      double ts = u_em;
      for (int i = 0; i < params.arrival_passes_out; ++i) {
        r_out = norm(path.q + path.q_velocity * ts - tx_pos);
        ts = u_em + r_out / c;
      }
      return ts;
    };
    double ro0 = 0.0, rom = 0.0, ro1 = 0.0;
    const double ts0 = solve_out(0.0, ro0);
    const double tsm = solve_out(0.5 * T, rom);
    const double ts1 = solve_out(T, ro1);
    const Vec3d p_pos0 = path.p + path.p_velocity * ts0;
    const Vec3d p_posm = path.p + path.p_velocity * tsm;
    const Vec3d p_pos1 = path.p + path.p_velocity * ts1;
    const double ts_mid = 0.5 * T + rom / c;
    const Vec3d out_dir = (path.q + path.q_velocity * ts_mid - tx_pos_mid) / rom;

    double t0_a[4], tm_a[4], t1_a[4], ua_a[4], ub_a[4];
    std::int64_t first_a[4], last_a[4], nb_a[4];
    std::int64_t max_nb = 0;
    alignas(32) double knot_inter[18][4] = {};
    bool any_chan = false;
    bool all_monotone = true;

    for (int m = 0; m < 4; ++m) {
      const SynthElement& e = rx4[m];
      const auto solve_back = [&](double ts, const Vec3d& p_pos, double& r_back) {
        double t = ts;
        for (int i = 0; i < params.arrival_passes_back; ++i) {
          r_back = norm(p_pos - (e.position + e.velocity * t + params.platform_acceleration * (0.5 * t * t)));
          t = ts + r_back / c;
        }
        return t;
      };
      double rb0 = 0.0, rbm = 0.0, rb1 = 0.0;
      const double t0 = solve_back(ts0, p_pos0, rb0);
      const double tm = solve_back(tsm, p_posm, rbm);
      const double t1 = solve_back(ts1, p_pos1, rb1);

      double nf = std::ceil((t0 - start_a[m]) * fs_a[m]);
      double nl = std::floor((t1 - start_a[m]) * fs_a[m]);
      if (nf < 0.0) nf = 0.0;
      if (nl > static_cast<double>(n_samples - 1)) nl = static_cast<double>(n_samples - 1);
      if (!(std::isfinite(t0) && std::isfinite(tm) && std::isfinite(t1)) || nl < nf) {   // as synth_kernel.hpp (sonar-6u7a)
        first_a[m] = 0;
        last_a[m] = -1;
        nb_a[m] = 0;
        t0_a[m] = tm_a[m] = t1_a[m] = 0.0;
        ua_a[m] = ub_a[m] = 0.0;
        all_monotone = false;
        continue;
      }

      const Vec3d back_dir = (path.p + path.p_velocity * ts_mid - (e.position + e.velocity * tm)) / rbm;
      const double path_len = rom + rbm;
      bool ch_nz = false;
      for (int i = 0; i <= n_knots; ++i) {
        double gain = w.amplitude;
        if (params.spreading) gain /= (rom * rbm);
        const double kv = gain * tx_directivity(params.tx, out_dir, knot_ratio[i]) *
                          directivity(e.axes, e.beamwidth_az, e.beamwidth_el, back_dir, knot_ratio[i]) *
                          std::pow(10.0, -knot_abs_db_per_m[i] * path_len / 20.0);
        knot_inter[i][m] = kv;
        if (kv != 0.0) ch_nz = true;
      }
      if (!ch_nz) {
        first_a[m] = 0;
        last_a[m] = -1;
        nb_a[m] = 0;
        t0_a[m] = tm_a[m] = t1_a[m] = 0.0;
        ua_a[m] = ub_a[m] = 0.0;
        all_monotone = false;
        continue;
      }

      any_chan = true;
      t0_a[m] = t0;
      tm_a[m] = tm;
      t1_a[m] = t1;
      const double seg_a = tm - t0, seg_b = t1 - tm;
      if (!(seg_a > 0.0 && seg_b > 0.0 && seg_a < 2.4 * seg_b && seg_b < 2.4 * seg_a)) all_monotone = false;
      const double d_m = (tm - t0) * (tm - t1);
      const double d_1 = (t1 - t0) * (t1 - tm);
      ua_a[m] = 0.5 * T / d_m;
      ub_a[m] = T / d_1;
      first_a[m] = static_cast<std::int64_t>(nf);
      last_a[m] = static_cast<std::int64_t>(nl);
      nb_a[m] = (last_a[m] - first_a[m]) / block + 1;
      if (nb_a[m] > max_nb) max_nb = nb_a[m];
    }
    if (!any_chan) continue;

    const double a_re = static_cast<double>(path.amp_re);
    const double a_im = static_cast<double>(path.amp_im);
    const __m256d v_are = _mm256_set1_pd(a_re);
    const __m256d v_aim = _mm256_set1_pd(a_im);
    const __m256d v_t0 = _mm256_loadu_pd(t0_a);
    const __m256d v_tm = _mm256_loadu_pd(tm_a);
    const __m256d v_t1 = _mm256_loadu_pd(t1_a);
    const __m256d v_ua = _mm256_loadu_pd(ua_a);
    const __m256d v_ub = _mm256_loadu_pd(ub_a);

    auto cycles_ch = [&](int m, std::int64_t n) {
      const double t = start_a[m] + static_cast<double>(n) * inv_fs_a[m];
      double cyc = waveform_phase(w, (t - t0_a[m]) * (ua_a[m] * (t - t1_a[m]) + ub_a[m] * (t - tm_a[m])));
      if (baseband) cyc -= params.center_frequency * (params.start_time + static_cast<double>(n) / params.sample_rate);
      return cyc - std::floor(cyc);
    };

    for (std::int64_t bi = 0; bi < max_nb; ++bi) {
      std::int64_t n0[4], rem[4];
      std::int64_t s_max = 0;
      bool all_full = all_monotone && (block == 16 || block == 8 || block == 4);
      alignas(32) double z_re_a[4], z_im_a[4], r_re_a[4], r_im_a[4], q_re_a[4], q_im_a[4];
      for (int m = 0; m < 4; ++m) {
        if (bi < nb_a[m]) {
          n0[m] = first_a[m] + bi * block;
          const std::int64_t cnt = std::min(block, last_a[m] - n0[m] + 1);
          rem[m] = cnt;
          if (cnt > s_max) s_max = cnt;
          if (cnt != block) all_full = false;
          const double c0 = cycles_ch(m, n0[m]);
          const double c1 = cycles_ch(m, n0[m] + 1);
          const double c2 = cycles_ch(m, n0[m] + 2);
          z_re_a[m] = std::cos(pi2 * c0);
          z_im_a[m] = std::sin(pi2 * c0);
          r_re_a[m] = std::cos(pi2 * (c1 - c0));
          r_im_a[m] = std::sin(pi2 * (c1 - c0));
          q_re_a[m] = std::cos(pi2 * (c2 - 2.0 * c1 + c0));
          q_im_a[m] = std::sin(pi2 * (c2 - 2.0 * c1 + c0));
        } else {
          n0[m] = 0;
          rem[m] = 0;
          all_full = false;
          z_re_a[m] = z_im_a[m] = r_re_a[m] = r_im_a[m] = q_re_a[m] = q_im_a[m] = 0.0;
        }
      }

      __m256d z_re = _mm256_load_pd(z_re_a);
      __m256d z_im = _mm256_load_pd(z_im_a);
      __m256d r_re = _mm256_load_pd(r_re_a);
      __m256d r_im = _mm256_load_pd(r_im_a);
      const __m256d q_re = _mm256_load_pd(q_re_a);
      const __m256d q_im = _mm256_load_pd(q_im_a);
      __m256d v_n = _mm256_set_pd(static_cast<double>(n0[3]), static_cast<double>(n0[2]),
                                  static_cast<double>(n0[1]), static_cast<double>(n0[0]));

      if (all_full) {
        const __m256d t_s0 = _mm256_add_pd(v_start, _mm256_mul_pd(v_n, v_inv_fs));
        const __m256d u_s0 = _mm256_mul_pd(_mm256_sub_pd(t_s0, v_t0),
                                           _mm256_add_pd(_mm256_mul_pd(v_ua, _mm256_sub_pd(t_s0, v_t1)),
                                                         _mm256_mul_pd(v_ub, _mm256_sub_pd(t_s0, v_tm))));
        const __m256d n_send = _mm256_add_pd(v_n, _mm256_set1_pd(static_cast<double>(block - 1)));
        const __m256d t_send = _mm256_add_pd(v_start, _mm256_mul_pd(n_send, v_inv_fs));
        const __m256d u_send = _mm256_mul_pd(_mm256_sub_pd(t_send, v_t0),
                                             _mm256_add_pd(_mm256_mul_pd(v_ua, _mm256_sub_pd(t_send, v_t1)),
                                                           _mm256_mul_pd(v_ub, _mm256_sub_pd(t_send, v_tm))));
        const __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(u_s0, v_u_lo, _CMP_GE_OQ),
                                          _mm256_cmp_pd(u_s0, v_u_hi, _CMP_LE_OQ));
        const __m256d ok1 = _mm256_and_pd(_mm256_cmp_pd(u_send, v_u_lo, _CMP_GE_OQ),
                                          _mm256_cmp_pd(u_send, v_u_hi, _CMP_LE_OQ));
        const __m128i ik0_v = _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_max_pd(_mm256_mul_pd(u_s0, v_kps), v_zero)), v_kmax);
        const __m128i ik1_v = _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_max_pd(_mm256_mul_pd(u_send, v_kps), v_zero)), v_kmax);
        const int ik_first = _mm_cvtsi128_si32(ik0_v);
        const bool same_knot =
            (_mm_movemask_epi8(_mm_cmpeq_epi32(ik0_v, _mm_set1_epi32(ik_first))) == 0xFFFF) &&
            (_mm_movemask_epi8(_mm_cmpeq_epi32(ik1_v, _mm_set1_epi32(ik_first))) == 0xFFFF);
        if (_mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) == 0xF && same_knot) {
          const __m256d k0_blk = _mm256_load_pd(&knot_inter[ik_first][0]);
          const __m256d k1_blk = _mm256_load_pd(&knot_inter[ik_first + 1][0]);
          const __m256d v_ik_d = _mm256_set1_pd(static_cast<double>(ik_first));
          if (!baseband) {
            float* d0 = out0 + n0[0];
            float* d1 = out1 + n0[1];
            float* d2 = out2 + n0[2];
            float* d3 = out3 + n0[3];
            for (std::int64_t q4 = 0; q4 < block; q4 += 4) {
              __m128 rows[4];
              for (int sub = 0; sub < 4; ++sub) {
                const __m256d v_t = _mm256_add_pd(v_start, _mm256_mul_pd(v_n, v_inv_fs));
                const __m256d v_u = _mm256_mul_pd(_mm256_sub_pd(v_t, v_t0),
                                                  _mm256_add_pd(_mm256_mul_pd(v_ua, _mm256_sub_pd(v_t, v_t1)),
                                                                _mm256_mul_pd(v_ub, _mm256_sub_pd(v_t, v_tm))));
                const __m256d v_x = _mm256_sub_pd(_mm256_mul_pd(v_u, v_kps), v_ik_d);
                const __m256d v_amp = _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(v_one, v_x), k0_blk),
                                                    _mm256_mul_pd(v_x, k1_blk));
                const __m256d re_part = _mm256_mul_pd(v_amp, _mm256_sub_pd(_mm256_mul_pd(v_are, z_re),
                                                                           _mm256_mul_pd(v_aim, z_im)));
                const __m128 f_re = _mm256_cvtpd_ps(re_part);
                const __m128 zero_amp = _mm256_cvtpd_ps(_mm256_cmp_pd(v_amp, v_zero, _CMP_EQ_OQ));
                rows[sub] = _mm_blendv_ps(f_re, v_neg_zero_f, zero_amp);
                const __m256d nz_re = _mm256_sub_pd(_mm256_mul_pd(z_re, r_re), _mm256_mul_pd(z_im, r_im));
                z_im = _mm256_add_pd(_mm256_mul_pd(z_re, r_im), _mm256_mul_pd(z_im, r_re));
                z_re = nz_re;
                const __m256d nr_re = _mm256_sub_pd(_mm256_mul_pd(r_re, q_re), _mm256_mul_pd(r_im, q_im));
                r_im = _mm256_add_pd(_mm256_mul_pd(r_re, q_im), _mm256_mul_pd(r_im, q_re));
                r_re = nr_re;
                v_n = _mm256_add_pd(v_n, v_one);
              }
              _MM_TRANSPOSE4_PS(rows[0], rows[1], rows[2], rows[3]);
              _mm_storeu_ps(d0 + q4, _mm_add_ps(_mm_loadu_ps(d0 + q4), rows[0]));
              _mm_storeu_ps(d1 + q4, _mm_add_ps(_mm_loadu_ps(d1 + q4), rows[1]));
              _mm_storeu_ps(d2 + q4, _mm_add_ps(_mm_loadu_ps(d2 + q4), rows[2]));
              _mm_storeu_ps(d3 + q4, _mm_add_ps(_mm_loadu_ps(d3 + q4), rows[3]));
            }
            continue;
          } else {
            float* d[4] = {out0 + 2 * n0[0], out1 + 2 * n0[1], out2 + 2 * n0[2], out3 + 2 * n0[3]};
            for (std::int64_t q4 = 0; q4 < block; q4 += 4) {
              __m128 r_re4[4], r_im4[4];
              for (int sub = 0; sub < 4; ++sub) {
                const __m256d v_t = _mm256_add_pd(v_start, _mm256_mul_pd(v_n, v_inv_fs));
                const __m256d v_u = _mm256_mul_pd(_mm256_sub_pd(v_t, v_t0),
                                                  _mm256_add_pd(_mm256_mul_pd(v_ua, _mm256_sub_pd(v_t, v_t1)),
                                                                _mm256_mul_pd(v_ub, _mm256_sub_pd(v_t, v_tm))));
                const __m256d v_x = _mm256_sub_pd(_mm256_mul_pd(v_u, v_kps), v_ik_d);
                const __m256d v_amp = _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(v_one, v_x), k0_blk),
                                                    _mm256_mul_pd(v_x, k1_blk));
                const __m256d re_part = _mm256_mul_pd(v_amp, _mm256_sub_pd(_mm256_mul_pd(v_are, z_re),
                                                                           _mm256_mul_pd(v_aim, z_im)));
                const __m256d im_part = _mm256_mul_pd(v_amp, _mm256_add_pd(_mm256_mul_pd(v_are, z_im),
                                                                           _mm256_mul_pd(v_aim, z_re)));
                const __m128 zero_amp = _mm256_cvtpd_ps(_mm256_cmp_pd(v_amp, v_zero, _CMP_EQ_OQ));
                r_re4[sub] = _mm_blendv_ps(_mm256_cvtpd_ps(re_part), v_neg_zero_f, zero_amp);
                r_im4[sub] = _mm_blendv_ps(_mm256_cvtpd_ps(im_part), v_neg_zero_f, zero_amp);
                const __m256d nz_re = _mm256_sub_pd(_mm256_mul_pd(z_re, r_re), _mm256_mul_pd(z_im, r_im));
                z_im = _mm256_add_pd(_mm256_mul_pd(z_re, r_im), _mm256_mul_pd(z_im, r_re));
                z_re = nz_re;
                const __m256d nr_re = _mm256_sub_pd(_mm256_mul_pd(r_re, q_re), _mm256_mul_pd(r_im, q_im));
                r_im = _mm256_add_pd(_mm256_mul_pd(r_re, q_im), _mm256_mul_pd(r_im, q_re));
                r_re = nr_re;
                v_n = _mm256_add_pd(v_n, v_one);
              }
              _MM_TRANSPOSE4_PS(r_re4[0], r_re4[1], r_re4[2], r_re4[3]);
              _MM_TRANSPOSE4_PS(r_im4[0], r_im4[1], r_im4[2], r_im4[3]);
              for (int m = 0; m < 4; ++m) {
                const __m128 lo = _mm_unpacklo_ps(r_re4[m], r_im4[m]);
                const __m128 hi = _mm_unpackhi_ps(r_re4[m], r_im4[m]);
                const __m256 c8 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
                float* dm = d[m] + 2 * q4;
                _mm256_storeu_ps(dm, _mm256_add_ps(_mm256_loadu_ps(dm), c8));
              }
            }
            continue;
          }
        }
      }

      for (std::int64_t s = 0; s < s_max; ++s) {
        const __m256d v_t = _mm256_add_pd(v_start, _mm256_mul_pd(v_n, v_inv_fs));
        const __m256d v_u = _mm256_mul_pd(_mm256_sub_pd(v_t, v_t0),
                                          _mm256_add_pd(_mm256_mul_pd(v_ua, _mm256_sub_pd(v_t, v_t1)),
                                                        _mm256_mul_pd(v_ub, _mm256_sub_pd(v_t, v_tm))));
        __m256d v_env = v_one;
        const __m256d in_flat = _mm256_and_pd(_mm256_cmp_pd(v_u, v_u_lo, _CMP_GE_OQ),
                                              _mm256_cmp_pd(v_u, v_u_hi, _CMP_LE_OQ));
        if (_mm256_movemask_pd(in_flat) != 0xF) {
          alignas(32) double u_arr[4], env_arr[4];
          _mm256_store_pd(u_arr, v_u);
          for (int m = 0; m < 4; ++m) {
            env_arr[m] = (s < rem[m]) ? waveform_envelope(w, u_arr[m]) : 0.0;
          }
          v_env = _mm256_load_pd(env_arr);
        }

        if (_mm256_movemask_pd(_mm256_cmp_pd(v_env, v_zero, _CMP_NEQ_UQ)) != 0) {
          const __m256d u_pos = _mm256_max_pd(v_u, v_zero);
          __m256d v_x = _mm256_mul_pd(u_pos, v_kps);
          const __m128i ik = _mm_min_epi32(_mm256_cvttpd_epi32(v_x), v_kmax);
          v_x = _mm256_sub_pd(_mm256_mul_pd(v_u, v_kps), _mm256_cvtepi32_pd(ik));
          const __m128i gidx = _mm_add_epi32(_mm_slli_epi32(ik, 2), v_lane_ofs);
          const __m256d k0 = _mm256_i32gather_pd(&knot_inter[0][0], gidx, 8);
          const __m256d k1 = _mm256_i32gather_pd(&knot_inter[1][0], gidx, 8);
          const __m256d interp = _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(v_one, v_x), k0),
                                               _mm256_mul_pd(v_x, k1));
          const __m256d v_amp = _mm256_mul_pd(v_env, interp);
          const __m256d re_part = _mm256_mul_pd(v_amp, _mm256_sub_pd(_mm256_mul_pd(v_are, z_re),
                                                                     _mm256_mul_pd(v_aim, z_im)));
          alignas(16) float re_s[4];
          _mm_store_ps(re_s, _mm256_cvtpd_ps(re_part));
          alignas(32) double amp_s[4], env_s[4];
          _mm256_store_pd(amp_s, v_amp);
          _mm256_store_pd(env_s, v_env);
          if (!baseband) {
            for (int m = 0; m < 4; ++m) {
              if (s < rem[m] && env_s[m] != 0.0 && amp_s[m] != 0.0) {
                outs[m][n0[m] + s] += re_s[m];
              }
            }
          } else {
            const __m256d im_part = _mm256_mul_pd(v_amp, _mm256_add_pd(_mm256_mul_pd(v_are, z_im),
                                                                       _mm256_mul_pd(v_aim, z_re)));
            alignas(16) float im_s[4];
            _mm_store_ps(im_s, _mm256_cvtpd_ps(im_part));
            for (int m = 0; m < 4; ++m) {
              if (s < rem[m] && env_s[m] != 0.0 && amp_s[m] != 0.0) {
                outs[m][2 * (n0[m] + s)] += re_s[m];
                outs[m][2 * (n0[m] + s) + 1] += im_s[m];
              }
            }
          }
        }

        const __m256d nz_re = _mm256_sub_pd(_mm256_mul_pd(z_re, r_re), _mm256_mul_pd(z_im, r_im));
        z_im = _mm256_add_pd(_mm256_mul_pd(z_re, r_im), _mm256_mul_pd(z_im, r_re));
        z_re = nz_re;
        const __m256d nr_re = _mm256_sub_pd(_mm256_mul_pd(r_re, q_re), _mm256_mul_pd(r_im, q_im));
        r_im = _mm256_add_pd(_mm256_mul_pd(r_re, q_im), _mm256_mul_pd(r_im, q_re));
        r_re = nr_re;
        v_n = _mm256_add_pd(v_n, v_one);
      }
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif

}  // namespace

void synthesize(Backend backend, const SynthParams& params, const std::vector<SynthElement>& rx,
                const std::vector<SynthPath>& paths, float* out) {
  if (params.n_samples <= 0 || rx.empty() || paths.empty()) return;
  if (!(params.sample_rate > 0.0)) throw std::invalid_argument("synthesize: sample_rate must be positive");
  if (!(params.sound_speed > 0.0) || !std::isfinite(params.sound_speed)) {
    throw std::invalid_argument("synthesize: sound_speed must be stated (positive and finite); there is no default");
  }
  if (!(params.waveform.duration > 0.0)) throw std::invalid_argument("synthesize: pulse duration must be positive");
  if (params.waveform.type < 0 || params.waveform.type > 4) {
    throw std::invalid_argument("synthesize: unknown waveform type");
  }
  if (params.arrival_passes_out < 1 || params.arrival_passes_back < 1) {
    throw std::invalid_argument("synthesize: arrival passes must be at least 1");
  }
  // A non-finite position, velocity, acceleration, clock or time gives a NaN arrival time, whose sample window the
  // kernels would cast to an integer (undefined behaviour; a NaN scatterer wrote NaN into sample 0 of every channel,
  // D-387 A1). Refused here, on the host, before any backend runs: O(paths + channels), nothing in the kernels' loops
  // (sonar-6u7a). The kernels also skip a pair whose arrival times are not finite (a degenerate geometry).
  {
    const auto finite3 = [](const Vec3d& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
    if (!std::isfinite(params.start_time) || !std::isfinite(params.ping_time) || !finite3(params.platform_acceleration) ||
        !finite3(params.tx.position) || !finite3(params.tx.velocity) || !finite3(params.tx.lever_arm)) {
      throw std::invalid_argument("synthesize: the transmitter's position, velocity or lever arm, the platform's "
                                  "acceleration, start_time or ping_time is not finite");
    }
    for (std::size_t i = 0; i < rx.size(); ++i) {
      const SynthElement& e = rx[i];
      if (!finite3(e.position) || !finite3(e.velocity) || !finite3(e.lever_arm) || !std::isfinite(e.clock_offset) ||
          !std::isfinite(e.clock_drift)) {
        throw std::invalid_argument("synthesize: receiver " + std::to_string(i) +
                                    " has a non-finite position, velocity, lever arm or clock");
      }
    }
    for (std::size_t i = 0; i < paths.size(); ++i) {
      const SynthPath& q = paths[i];
      if (!finite3(q.q) || !finite3(q.q_velocity) || !finite3(q.p) || !finite3(q.p_velocity) || !finite3(q.q_accel) ||
          !finite3(q.p_accel) || !std::isfinite(q.amp_re) || !std::isfinite(q.amp_im)) {
        throw std::invalid_argument("synthesize: path " + std::to_string(i) +
                                    " has a non-finite position, velocity, acceleration or amplitude");
      }
    }
  }
  if (!hfm_reseed_interval_valid(params.hfm_reseed_interval)) {
    throw std::invalid_argument("synthesize: hfm_reseed_interval " + std::to_string(params.hfm_reseed_interval) +
                                " is not one of 1, 2, 4, 8, 16 samples (0: the backend's default, 8 on host and "
                                "CUDA, 4 on Metal)");
  }
  if (params.waveform.type == 3) {
    const EnvelopeTable& t = params.envelope;
    if (t.data == nullptr || t.n_fine < 4 || t.n_bands < 1 || t.n_bands > kMaxEnvelopeBands || !(t.rate > 0.0) ||
        !(t.carrier > 0.0)) {
      throw std::invalid_argument(
          "synthesize: a sampled (arbitrary) waveform needs its envelope table (SynthParams::envelope)");
    }
  }
  // Both limits are checked here, on the host, for either backend: the kernel is unchanged.
  if (params.absorption_clamp_limit_db > 0.0) {
    const double err = absorption_clamp_error_db(params);
    if (err > params.absorption_clamp_limit_db) {
      throw std::invalid_argument(
          "synthesize: the pulse holds frequencies outside the absorption table [" +
          std::to_string(params.absorption_f_min) + ", " + std::to_string(params.absorption_f_max) +
          "] Hz; reading the table at its end would change a level by up to " + std::to_string(err) +
          " dB over the longest path in the window. Tabulate absorption over the whole band of the pulse "
          "(or raise absorption_clamp_limit_db)");
    }
  }
  if (params.arrival_residual_limit > 0.0) {
    const ArrivalResidual left = arrival_residual(params, rx, paths);
    if (!(left.out <= params.arrival_residual_limit) || !(left.back <= params.arrival_residual_limit)) {
      throw std::invalid_argument(
          "synthesize: the arrival-time solve may leave " + std::to_string(std::max(left.out, left.back)) +
          " rad of phase with (" + std::to_string(params.arrival_passes_out) + ", " +
          std::to_string(params.arrival_passes_back) + ") passes at these speeds, window and frequency (limit " +
          std::to_string(params.arrival_residual_limit) +
          " rad). Raise arrival_passes (arrival_passes_for gives the count; \"auto\" in the Python binding)");
    }
  }
  // The backend's default HFM re-seed interval (sonar-td8u), resolved here so that no kernel ever sees 0.
  SynthParams resolved = params;
  if (resolved.hfm_reseed_interval == 0) resolved.hfm_reseed_interval = hfm_reseed_default(backend);
  if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
    synthesize_cuda(resolved, rx, paths, out);
    return;
#else
    throw std::runtime_error("synthesize: built without the CUDA backend");
#endif
  }
  if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    synthesize_metal(resolved, rx, paths, out);
    return;
#else
    throw std::runtime_error("Metal backend is not compiled in this build (SONAR_HAVE_METAL=OFF)");
#endif
  }
  SynthKernel<HostAccumulate> k{resolved, rx.data(), paths.data(), out,
                               static_cast<std::int64_t>(rx.size()),
                               static_cast<std::int64_t>(paths.size()), HostAccumulate{}};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  bool any_path_accel = false;
  for (const SynthPath& p : paths) {
    if (vec3_nonzero(p.q_accel) || vec3_nonzero(p.p_accel)) {
      any_path_accel = true;
      break;
    }
  }
  const bool use_traj = (resolved.trajectory != nullptr && resolved.n_trajectory >= 2);
  if (!use_traj && !any_path_accel && resolved.waveform.type != 2 && resolved.waveform.type != 3 &&
      k.n_channels >= 4 && __builtin_cpu_supports("avx2")) {
    const std::int64_t stride = resolved.complex_baseband ? 2 : 1;
    const std::int64_t ch_step = resolved.n_samples * stride;
    const std::int64_t n_groups = (k.n_channels + 3) / 4;
    parallel_for_host(n_groups, [&](std::int64_t ig) {
      const std::int64_t ic0 = ig * 4;
      if (ic0 + 4 <= k.n_channels) {
        synth_4channels_avx2(resolved, rx.data() + ic0, paths.data(), k.n_paths,
                             out + ic0 * ch_step, out + (ic0 + 1) * ch_step,
                             out + (ic0 + 2) * ch_step, out + (ic0 + 3) * ch_step);
      } else {
        for (std::int64_t ic = ic0; ic < k.n_channels; ++ic) {
          for (std::int64_t ip = 0; ip < k.n_paths; ++ip) k.pair(ic, ip);
        }
      }
    });
    return;
  }
#endif
  // One thread per channel, so plain adds into a channel's samples never race.
  parallel_for_host(k.n_channels, [&k](std::int64_t ic) {
    for (std::int64_t ip = 0; ip < k.n_paths; ++ip) k.pair(ic, ip);
  });
}

SynthParams params_from_record(const PingRecord& record) {
  SynthParams p;
  p.waveform = waveform_params(record.transmit.waveform);
  p.sound_speed = record.environment.sound_speed;
  p.sample_rate = record.samples.sample_rate;
  p.start_time = record.samples.start_time;
  p.n_samples = record.samples.n_samples;
  p.complex_baseband = record.samples.kind == SampleKind::ComplexBaseband;
  if (record.samples.kind == SampleKind::ComplexAnalytic) {
    throw std::invalid_argument("synthesize: analytic output is not supported; use real or baseband");
  }
  p.center_frequency = record.samples.center_frequency;
  p.tx = make_element(record.geometry.tx_pose, record.geometry.tx, Vec3d{});
  p.ping_time = 0.0;  // InsSample::t in record.navigation.ins is seconds relative to transmit (record.hpp)
  return p;
}

std::vector<SynthElement> elements_from_record(const PingRecord& record) {
  const auto n = record.geometry.rx.size();
  if (static_cast<std::int64_t>(n) != record.samples.n_channels) {
    throw std::invalid_argument("synthesize: one receive element per channel is required");
  }
  std::vector<SynthElement> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    // The simulated truth includes each element's true position offset.
    const Vec3d offset =
        i < record.calibration.position_offset.size() ? record.calibration.position_offset[i] : Vec3d{};
    SynthElement s = make_element(record.geometry.rx_pose, record.geometry.rx[i], offset);
    if (i < record.metadata.channel_board.size()) {
      const auto b = static_cast<std::size_t>(record.metadata.channel_board[i]);
      if (b < record.metadata.boards.size()) {
        s.clock_offset = record.metadata.boards[b].clock_offset;
        s.clock_drift = record.metadata.boards[b].clock_drift_ppm * 1e-6;
      }
    }
    out.push_back(s);
  }
  return out;
}

void synthesize_into(Backend backend, PingRecord& record, const std::vector<SynthPath>& paths,
                     const SynthParams* params_override) {
  if (record.samples.data.size() != record.samples.expected_size()) {
    throw std::invalid_argument("synthesize: record samples are not allocated");
  }
  SynthParams params = params_override != nullptr ? *params_override : params_from_record(record);
  std::vector<SynthTrajSample> ins_traj;
  if (params.use_ins_trajectory && params.trajectory == nullptr && record.navigation.ins.size() >= 2) {
    ins_traj = build_synth_trajectory(record.navigation.ins);
    params.trajectory = ins_traj.data();
    params.n_trajectory = static_cast<int>(ins_traj.size());
    params.ping_time = 0.0;
  }
  synthesize(backend, params, elements_from_record(record), paths, record.samples.data.data());
}

}  // namespace sonar::sim
