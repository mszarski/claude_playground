// Continuous non-stop-and-hop maneuvering trajectory ring buffer and device-safe
// C^1 cubic Hermite sub-ping element pose evaluator (RTSIM-1, docs/tasks/REALTIME_TICK_SIMULATION_HOST.md).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/core/vec.hpp"

namespace sonar::sim {

/// Wrap an angle delta in radians into [-pi, pi].
SONAR_HD inline double wrap_angle_pi(double d) {
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kTwoPi = 6.283185307179586476925;
  double r = std::fmod(d + kPi, kTwoPi);
  if (r < 0.0) r += kTwoPi;
  return r - kPi;
}

/// Device-safe compact ownship trajectory knot for sub-ping Stage A1 arrival_time evaluation.
struct SynthTrajSample {
  double t = 0.0;       ///< absolute time (s, same clock as PingRecord::timestamp & InsSample::t)
  Vec3d position{};     ///< world NED reference position (m)
  Vec3d velocity{};     ///< world NED reference velocity (m/s)
  Vec3d rpy{};          ///< roll, pitch, yaw (rad)
  Vec3d euler_rate{};   ///< d(rpy)/dt (rad/s) in world/Euler coordinates
};

/// Build rotation matrix R_body_to_world from (roll, pitch, yaw) in NED (ZYX convention, matching core::rotation_ned).
SONAR_HD inline Mat3d synth_rotation_ned(double roll, double pitch, double yaw) {
  const double cr = std::cos(roll), sr = std::sin(roll);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  Mat3d R{};
  R.m[0][0] = cy * cp;
  R.m[0][1] = cy * sp * sr - sy * cr;
  R.m[0][2] = cy * sp * cr + sy * sr;
  R.m[1][0] = sy * cp;
  R.m[1][1] = sy * sp * sr + cy * cr;
  R.m[1][2] = sy * sp * cr - cy * sr;
  R.m[2][0] = -sp;
  R.m[2][1] = cp * sr;
  R.m[2][2] = cp * cr;
  return R;
}

/// Convert body-frame angular rates (p, q, r) at attitude (roll, pitch) to Euler rates (d_roll, d_pitch, d_yaw).
SONAR_HD inline Vec3d body_rates_to_euler_rates(const Vec3d& rpy, const Vec3d& rates_body) {
  const double sr = std::sin(rpy.x), cr = std::cos(rpy.x);
  const double cp = std::cos(rpy.y), sp = std::sin(rpy.y);
  const double safe_cp = std::fabs(cp) > 1.0e-4 ? cp : (cp >= 0.0 ? 1.0e-4 : -1.0e-4);
  const double tp = sp / safe_cp;
  return {
      rates_body.x + sr * tp * rates_body.y + cr * tp * rates_body.z,
      cr * rates_body.y - sr * rates_body.z,
      (sr / safe_cp) * rates_body.y + (cr / safe_cp) * rates_body.z,
  };
}

/// Evaluate world position of an element with body-frame `lever_arm` at absolute time `t_abs`
/// from a sorted `SynthTrajSample` table (`n >= 2`) via C^1 cubic Hermite position & attitude interpolation.
SONAR_HD inline Vec3d eval_synth_traj_element_pos(const SynthTrajSample* table, int n,
                                                  const Vec3d& lever_arm, double t_abs) {
  if (n <= 0) return lever_arm;
  if (n == 1) {
    const Mat3d R = synth_rotation_ned(table[0].rpy.x, table[0].rpy.y, table[0].rpy.z);
    return table[0].position + R * lever_arm;
  }
  if (t_abs <= table[0].t) {
    const double dt = t_abs - table[0].t;
    const Vec3d pos = table[0].position + table[0].velocity * dt;
    const Vec3d rpy = table[0].rpy + table[0].euler_rate * dt;
    return pos + synth_rotation_ned(rpy.x, rpy.y, rpy.z) * lever_arm;
  }
  if (t_abs >= table[n - 1].t) {
    const double dt = t_abs - table[n - 1].t;
    const Vec3d pos = table[n - 1].position + table[n - 1].velocity * dt;
    const Vec3d rpy = table[n - 1].rpy + table[n - 1].euler_rate * dt;
    return pos + synth_rotation_ned(rpy.x, rpy.y, rpy.z) * lever_arm;
  }
  int lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (table[mid].t <= t_abs) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const SynthTrajSample& a = table[lo];
  const SynthTrajSample& b = table[hi];
  const double h = b.t - a.t;
  if (!(h > 1.0e-12)) {
    return a.position + synth_rotation_ned(a.rpy.x, a.rpy.y, a.rpy.z) * lever_arm;
  }
  const double s = (t_abs - a.t) / h;
  const double s2 = s * s;
  const double s3 = s2 * s;
  const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
  const double h10 = s3 - 2.0 * s2 + s;
  const double h01 = -2.0 * s3 + 3.0 * s2;
  const double h11 = s3 - s2;

  const Vec3d pos = a.position * h00 + a.velocity * (h * h10) +
                    b.position * h01 + b.velocity * (h * h11);

  const Vec3d b_rpy_unwrapped{
      a.rpy.x + wrap_angle_pi(b.rpy.x - a.rpy.x),
      a.rpy.y + wrap_angle_pi(b.rpy.y - a.rpy.y),
      a.rpy.z + wrap_angle_pi(b.rpy.z - a.rpy.z),
  };
  const Vec3d rpy = a.rpy * h00 + a.euler_rate * (h * h10) +
                    b_rpy_unwrapped * h01 + b.euler_rate * (h * h11);
  return pos + synth_rotation_ned(rpy.x, rpy.y, rpy.z) * lever_arm;
}

///// Convert `PingRecord::navigation::ins` (`std::vector<InsSample>`, times in s relative to transmit)
/// into `SynthTrajSample` knots. In `record.hpp`, `Pose::rates` and `InsSample::rates` are `d(rpy)/dt` (rad/s).
inline std::vector<SynthTrajSample> build_synth_trajectory(const std::vector<InsSample>& ins) {
  std::vector<SynthTrajSample> out;
  if (ins.size() < 2) return out;
  out.reserve(ins.size());
  for (std::size_t i = 0; i < ins.size(); ++i) {
    const InsSample& s = ins[i];
    SynthTrajSample k;
    k.t = s.t;
    k.position = s.position;
    k.velocity = s.velocity;
    k.rpy = s.rpy;
    if (norm(s.rates) > 0.0) {
      k.euler_rate = s.rates;
    } else if (ins.size() >= 2) {
      const std::size_t i0 = i > 0 ? i - 1 : 0;
      const std::size_t i1 = (i + 1 < ins.size()) ? i + 1 : ins.size() - 1;
      const double dt = ins[i1].t - ins[i0].t;
      if (dt > 1.0e-12) {
        k.euler_rate = {
            wrap_angle_pi(ins[i1].rpy.x - ins[i0].rpy.x) / dt,
            wrap_angle_pi(ins[i1].rpy.y - ins[i0].rpy.y) / dt,
            wrap_angle_pi(ins[i1].rpy.z - ins[i0].rpy.z) / dt,
        };
      }
    }
    out.push_back(k);
  }
  return out;
}

/// One external tick sample for ownship or a dynamic reflector.
struct TickPoseSample {
  double t_s = 0.0;
  Vec3d position{};     ///< world NED (m)
  Vec3d rpy{};          ///< roll, pitch, yaw (rad)
  Vec3d velocity{};     ///< world NED (m/s)
  Vec3d rates{};        ///< d(roll, pitch, yaw)/dt in rad/s (record.hpp Pose::rates convention)
};

/// Smooth C^1 Hermite interpolated kinematic state at arbitrary query time `t_s`.
struct InterpolatedPose {
  double t_s = 0.0;
  Vec3d position{};
  Vec3d rpy{};
  Vec3d velocity{};
  Vec3d acceleration{};
  Vec3d rates{};
};

/// Rolling timestamped pose history buffer for ownship and dynamic reflectors.
class PoseRingBuffer {
 public:
  explicit PoseRingBuffer(double history_s = 60.0) : history_s_(history_s) {
    if (!(history_s_ > 0.0)) throw std::invalid_argument("PoseRingBuffer: history_s must be positive");
  }

  void clear() { samples_.clear(); }
  std::size_t size() const { return samples_.size(); }
  bool empty() const { return samples_.empty(); }
  double history_s() const { return history_s_; }
  double earliest_time() const { return samples_.empty() ? 0.0 : samples_.front().t_s; }
  double latest_time() const { return samples_.empty() ? 0.0 : samples_.back().t_s; }
  const std::vector<TickPoseSample>& samples() const { return samples_; }

  void push(const TickPoseSample& s) {
    if (!std::isfinite(s.t_s)) throw std::invalid_argument("PoseRingBuffer::push: t_s must be finite");
    if (!samples_.empty()) {
      if (s.t_s < samples_.back().t_s - 1.0e-12) {
        throw std::invalid_argument("PoseRingBuffer::push: timestamps must be non-decreasing");
      }
      if (std::fabs(s.t_s - samples_.back().t_s) <= 1.0e-12) {
        samples_.back() = s;
        return;
      }
    }
    samples_.push_back(s);
    const double cutoff = s.t_s - history_s_;
    if (samples_.size() > 2 && samples_.front().t_s < cutoff) {
      auto it = std::lower_bound(
          samples_.begin(), samples_.end(), cutoff,
          [](const TickPoseSample& a, double t) { return a.t_s < t; });
      if (it != samples_.begin()) {
        // Keep one sample prior to cutoff so queries at `cutoff` remain bracketed.
        --it;
        if (it != samples_.begin()) samples_.erase(samples_.begin(), it);
      }
    }
  }

  InterpolatedPose at(double t_s) const {
    if (samples_.empty()) throw std::runtime_error("PoseRingBuffer::at: buffer is empty");
    if (samples_.size() == 1) {
      const TickPoseSample& s = samples_.front();
      const double dt = t_s - s.t_s;
      return {t_s, s.position + s.velocity * dt, s.rpy + s.rates * dt, s.velocity, Vec3d{}, s.rates};
    }
    if (t_s <= samples_.front().t_s) {
      const TickPoseSample& s = samples_.front();
      const double dt = t_s - s.t_s;
      const Vec3d er = euler_rate_at(0);
      return {t_s, s.position + s.velocity * dt, s.rpy + er * dt, s.velocity, Vec3d{}, er};
    }
    if (t_s >= samples_.back().t_s) {
      const TickPoseSample& s = samples_.back();
      const double dt = t_s - s.t_s;
      const Vec3d er = euler_rate_at(samples_.size() - 1);
      return {t_s, s.position + s.velocity * dt, s.rpy + er * dt, s.velocity, Vec3d{}, er};
    }

    auto it = std::upper_bound(
        samples_.begin(), samples_.end(), t_s,
        [](double t, const TickPoseSample& a) { return t < a.t_s; });
    const std::size_t idx1 = static_cast<std::size_t>(it - samples_.begin());
    const std::size_t idx0 = idx1 - 1;
    const TickPoseSample& a = samples_[idx0];
    const TickPoseSample& b = samples_[idx1];
    const double h = b.t_s - a.t_s;
    const double u = (t_s - a.t_s) / h;
    const double u2 = u * u;
    const double u3 = u2 * u;

    // Position h(u)
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = u3 - u2;
    const Vec3d pos = a.position * h00 + a.velocity * (h * h10) +
                      b.position * h01 + b.velocity * (h * h11);

    // Velocity dh/dt = (1/h) dh/du
    const double dh00 = (6.0 * u2 - 6.0 * u) / h;
    const double dh10 = 3.0 * u2 - 4.0 * u + 1.0;
    const double dh01 = (-6.0 * u2 + 6.0 * u) / h;
    const double dh11 = 3.0 * u2 - 2.0 * u;
    const Vec3d vel = a.position * dh00 + a.velocity * dh10 +
                      b.position * dh01 + b.velocity * dh11;

    // Acceleration d^2h/dt^2 = (1/h^2) d^2h/du^2
    const double inv_h = 1.0 / h;
    const double inv_h2 = inv_h * inv_h;
    const double d2h00 = (12.0 * u - 6.0) * inv_h2;
    const double d2h10 = (6.0 * u - 4.0) * inv_h;
    const double d2h01 = (-12.0 * u + 6.0) * inv_h2;
    const double d2h11 = (6.0 * u - 2.0) * inv_h;
    const Vec3d acc = a.position * d2h00 + a.velocity * d2h10 +
                      b.position * d2h01 + b.velocity * d2h11;

    // Unwrapped C^1 Hermite attitude & Euler rate
    const Vec3d er0 = euler_rate_at(idx0);
    const Vec3d er1 = euler_rate_at(idx1);
    const Vec3d b_rpy_unwrapped{
        a.rpy.x + wrap_angle_pi(b.rpy.x - a.rpy.x),
        a.rpy.y + wrap_angle_pi(b.rpy.y - a.rpy.y),
        a.rpy.z + wrap_angle_pi(b.rpy.z - a.rpy.z),
    };
    const Vec3d rpy_raw = a.rpy * h00 + er0 * (h * h10) +
                          b_rpy_unwrapped * h01 + er1 * (h * h11);
    const Vec3d rpy{
        wrap_angle_pi(rpy_raw.x),
        wrap_angle_pi(rpy_raw.y),
        wrap_angle_pi(rpy_raw.z),
    };
    const Vec3d rates = a.rpy * dh00 + er0 * dh10 + b_rpy_unwrapped * dh01 + er1 * dh11;
    return {t_s, pos, rpy, vel, acc, rates};
  }

  /// Solve retarded outbound wave-intercept delay `t_s >= 0` relative to `t_tx` such that
  /// `|x_target(t_tx + t_s) - tx_pos_ref| / sound_speed + emission_offset == t_s`.
  double retarded_hit_delay(double t_tx, const Vec3d& tx_pos_ref, double sound_speed,
                            double emission_offset = 0.0, int passes = 4) const {
    if (!(sound_speed > 0.0)) throw std::invalid_argument("retarded_hit_delay: sound_speed must be positive");
    double ts = emission_offset + norm(at(t_tx + emission_offset).position - tx_pos_ref) / sound_speed;
    for (int i = 1; i < passes; ++i) {
      const Vec3d p_hit = at(t_tx + ts).position;
      ts = emission_offset + norm(p_hit - tx_pos_ref) / sound_speed;
    }
    return ts;
  }

  /// Export `InsSample` slice over `[t_start, t_end]` ready to populate `PingRecord::navigation.ins`.
  /// Per `record.hpp`, `InsSample::t` is seconds relative to transmit (`t - t_start` when `relative_to_start` is true).
  std::vector<InsSample> slice_ins(double t_start, double t_end, double dt_resample = 0.0,
                                   bool relative_to_start = true) const {
    std::vector<InsSample> out;
    if (samples_.empty() || t_end < t_start) return out;
    const double t_off = relative_to_start ? t_start : 0.0;
    if (dt_resample > 0.0) {
      const int n = std::max(2, static_cast<int>(std::ceil((t_end - t_start) / dt_resample)) + 1);
      out.reserve(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) {
        const double t = std::min(t_start + i * dt_resample, t_end);
        const InterpolatedPose p = at(t);
        out.push_back({t - t_off, p.position, p.rpy, p.velocity, p.rates});
        if (t >= t_end) break;
      }
      return out;
    }
    const InterpolatedPose p0 = at(t_start);
    out.push_back({t_start - t_off, p0.position, p0.rpy, p0.velocity, p0.rates});
    for (const TickPoseSample& s : samples_) {
      if (s.t_s > t_start + 1.0e-9 && s.t_s < t_end - 1.0e-9) {
        out.push_back({s.t_s - t_off, s.position, s.rpy, s.velocity, euler_rate_at(static_cast<std::size_t>(&s - samples_.data()))});
      }
    }
    if (t_end > t_start + 1.0e-9) {
      const InterpolatedPose p1 = at(t_end);
      out.push_back({t_end - t_off, p1.position, p1.rpy, p1.velocity, p1.rates});
    }
    return out;
  }

 private:
  Vec3d euler_rate_at(std::size_t i) const {
    const TickPoseSample& s = samples_[i];
    if (norm(s.rates) > 0.0) return s.rates;
    const std::size_t i0 = i > 0 ? i - 1 : 0;
    const std::size_t i1 = (i + 1 < samples_.size()) ? i + 1 : samples_.size() - 1;
    const double dt = samples_[i1].t_s - samples_[i0].t_s;
    if (!(dt > 1.0e-12)) return Vec3d{};
    return {
        wrap_angle_pi(samples_[i1].rpy.x - samples_[i0].rpy.x) / dt,
        wrap_angle_pi(samples_[i1].rpy.y - samples_[i0].rpy.y) / dt,
        wrap_angle_pi(samples_[i1].rpy.z - samples_[i0].rpy.z) / dt,
    };
  }

  double history_s_ = 60.0;
  std::vector<TickPoseSample> samples_;
};

}  // namespace sonar::sim
