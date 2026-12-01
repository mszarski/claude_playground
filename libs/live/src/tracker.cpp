#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

#include <Eigen/Dense>

#include "sonar/live/detections.hpp"

namespace sonar::live {
namespace {

using M4 = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
using M2 = Eigen::Matrix2d;
using V2 = Eigen::Vector2d;
using V4 = Eigen::Vector4d;
using H24 = Eigen::Matrix<double, 2, 4>;

V2 xy(const Detection& d) { return {d.range * std::sin(d.bearing), d.range * std::cos(d.bearing)}; }

// Polar measurement noise rotated into Cartesian.
M2 measurement_cov(const Detection& d, const TrackerOptions& o) {
  const double s = std::sin(d.bearing), c = std::cos(d.bearing);
  M2 j;
  j << s, d.range * c, c, -d.range * s;
  M2 p = M2::Zero();
  double rs = std::isfinite(d.range_sigma) ? d.range_sigma : o.range_sigma;   // a tone's coarse range (D3); NaN: as before
  if (o.hull_span_m > 0.0) rs = std::hypot(rs, 0.5 * o.hull_span_m);
  p(0, 0) = rs * rs;
  p(1, 1) = o.bearing_sigma * o.bearing_sigma;
  return j * p * j.transpose();
}

// D-269: when a stream alternates pulses of different durations (short-range mode), a moving target's matched-filter
// range shifts by (d.rd_coupling - t.last_rd_coupling) * rdot between the two pulses. Inflate the radial variance for
// that pulse transition alone; uniform streams (dk == 0 or NaN) call measurement_cov unchanged.
M2 pair_measurement_cov(const Track& t, const Detection& d, const V4& pr_x, const M4& pr_p, const TrackerOptions& o) {
  if (!(std::isfinite(d.rd_coupling) && std::isfinite(t.last_rd_coupling) && std::abs(d.rd_coupling - t.last_rd_coupling) > 1e-6)) {
    return measurement_cov(d, o);
  }
  const double dk = d.rd_coupling - t.last_rd_coupling;
  const double ox = std::isfinite(d.platform_x) ? d.platform_x : 0.0, oy = std::isfinite(d.platform_y) ? d.platform_y : 0.0;
  const double ovx = (!d.rd_ownship_removed && std::isfinite(d.platform_vx)) ? d.platform_vx : 0.0;
  const double ovy = (!d.rd_ownship_removed && std::isfinite(d.platform_vy)) ? d.platform_vy : 0.0;
  const double dx = pr_x[0] - ox, dy = pr_x[1] - oy;
  const double r = std::hypot(dx, dy);
  const double ux = r > 0.0 ? dx / r : std::sin(d.bearing), uy = r > 0.0 ? dy / r : std::cos(d.bearing);
  const double rdot = ux * (pr_x[2] - ovx) + uy * (pr_x[3] - ovy);
  const double var_rdot = std::max(0.0, ux * ux * pr_p(2, 2) + 2.0 * ux * uy * pr_p(2, 3) + uy * uy * pr_p(3, 3));
  double rs = std::isfinite(d.range_sigma) ? d.range_sigma : o.range_sigma;
  if (o.hull_span_m > 0.0) rs = std::hypot(rs, 0.5 * o.hull_span_m);
  const double s = std::sin(d.bearing), c = std::cos(d.bearing);
  M2 j;
  j << s, d.range * c, c, -d.range * s;
  M2 p = M2::Zero();
  p(0, 0) = rs * rs + dk * dk * (rdot * rdot + var_rdot);
  p(1, 1) = o.bearing_sigma * o.bearing_sigma;
  return j * p * j.transpose();
}

void note_rd_coupling(Track& t, const Detection& d) {
  if (!std::isfinite(d.rd_coupling)) return;
  t.last_rd_coupling = d.rd_coupling;
  t.rd_min = std::isfinite(t.rd_min) ? std::min(t.rd_min, d.rd_coupling) : d.rd_coupling;
  t.rd_max = std::isfinite(t.rd_max) ? std::max(t.rd_max, d.rd_coupling) : d.rd_coupling;
}

// A scalar Kalman update of the track's depth with a detection's, when it has one.
void take_depth(Track& t, const Detection& d) {
  if (!(std::isfinite(d.depth) && std::isfinite(d.depth_sigma) && d.depth_sigma > 0.0)) return;
  const double r = d.depth_sigma * d.depth_sigma;
  double z = d.depth;
  if (d.depth_ambiguous) {
    // Several candidates: the nearest to the depth the track has, if within three sigma.
    if (!std::isfinite(t.depth)) return;
    for (double c : d.depth_alternatives) {
      if (std::abs(c - t.depth) < std::abs(z - t.depth)) z = c;
    }
    if (std::abs(z - t.depth) > 3.0 * std::sqrt(t.depth_var + r)) return;
  }
  if (!std::isfinite(t.depth)) {
    t.depth = z;
    t.depth_var = r;
    return;
  }
  const double k = t.depth_var / (t.depth_var + r);
  t.depth += k * (z - t.depth);
  t.depth_var *= 1.0 - k;
}

}  // namespace

Tracker::Tracker(const TrackerOptions& options) : opt_(options) {
  if (!(std::isfinite(opt_.hull_span_m) && opt_.hull_span_m >= 0.0)) {
    throw std::invalid_argument("tracker hull_span_m must be finite and >= 0");
  }
}

RangeRate parse_range_rate(const std::string& name) {
  if (name == "off") return RangeRate::Off;
  if (name == "update") return RangeRate::Update;
  if (name == "update_and_gate") return RangeRate::UpdateAndGate;
  throw std::invalid_argument("tracker range_rate '" + name + "': one of off, update, update_and_gate");
}

const char* range_rate_name(RangeRate mode) {
  switch (mode) {
    case RangeRate::Update: return "update";
    case RangeRate::UpdateAndGate: return "update_and_gate";
    default: return "off";
  }
}

Association parse_association(const std::string& name) {
  if (name == "likelihood") return Association::Likelihood;
  if (name == "in_order") return Association::InOrder;
  throw std::invalid_argument("tracker association '" + name + "': one of likelihood, in_order");
}

namespace {

// A track's state, covariance and depth variance moved by the constant-velocity model from its time to `to`. `to` may
// be earlier than the track's time (Tracker::update no longer asks for that since sonar-uc5: an earlier detection is
// taken at the track's time). The process noise then still grows the uncertainty: Q = G G^T q^2 is an outer product,
// positive semi-definite for either sign of dt, and the depth's random walk grows by q_d^2 |dt| (ours: a variance never
// shrinks by predicting; the same for dt >= 0 as before). python/gpusonar/detect.py Tracker._predict is the same.
struct Prior {
  V4 x;
  M4 p;
  double depth_var;
};

Prior predict(const Track& t, double to, const TrackerOptions& o) {
  const double dt = to - t.time;
  M4 f = M4::Identity();
  f(0, 2) = f(1, 3) = dt;
  Eigen::Matrix<double, 4, 2> g;
  g << 0.5 * dt * dt, 0.0, 0.0, 0.5 * dt * dt, dt, 0.0, 0.0, dt;
  const M4 q = g * g.transpose() * (o.process_noise * o.process_noise);
  Eigen::Map<const V4> x(t.state);
  Eigen::Map<const M4> p(t.cov);
  Prior out;
  out.x = f * x;
  out.p = f * p * f.transpose() + q;
  out.depth_var = std::isfinite(t.depth_var) ? t.depth_var + o.depth_process_noise * o.depth_process_noise * std::abs(dt) : t.depth_var;
  return out;
}

// D5: the detection's range rate is a measurement for the tracker (detect.py rate_usable).
bool rate_usable(const Detection& d) {
  return std::isfinite(d.range_rate) && std::isfinite(d.range_rate_sigma) && std::isfinite(d.platform_x) && std::isfinite(d.platform_y) &&
         std::isfinite(d.platform_vx) && std::isfinite(d.platform_vy) && d.range_rate_sigma > 0.0;
}

// D5's measurement (detect.py rate_model, ours): h(x) = u . (v - v_o), u = (p - o) / |p - o|; H = [w_t / R, u], w = v - v_o,
// w_t = w - u (u . w). False with the target on the platform.
bool rate_model(const V4& x, const Detection& d, double& h, V4& hh) {
  const double dx = x[0] - d.platform_x, dy = x[1] - d.platform_y;
  const double r = std::hypot(dx, dy);
  if (!(r > 0.0)) return false;
  const double ux = dx / r, uy = dy / r;
  const double wx = x[2] - d.platform_vx, wy = x[3] - d.platform_vy;
  h = ux * wx + uy * wy;
  hh << (wx - ux * h) / r, (wy - uy * h) / r, ux, uy;
  return true;
}

// D5 gate: y^2 / S of the rate at the predicted state (detect.py Tracker._rate_d2); NaN: not used.
double rate_d2(const V4& x, const M4& p, const Detection& d) {
  if (!rate_usable(d)) return std::numeric_limits<double>::quiet_NaN();
  double h = 0.0;
  V4 hh;
  if (!rate_model(x, d, h, hh)) return std::numeric_limits<double>::quiet_NaN();
  const double s = hh.dot(p * hh) + d.range_rate_sigma * d.range_rate_sigma;
  return (d.range_rate - h) * (d.range_rate - h) / s;
}

TrackerTapTrack tap_track(const Track& t) {
  TrackerTapTrack o;
  o.id = t.id;
  std::copy(t.state, t.state + 4, o.state);
  std::copy(t.cov, t.cov + 16, o.cov);
  o.hits = t.hits;
  o.misses = t.misses;
  o.confirmed = t.confirmed;
  o.time = t.time;
  return o;
}

}  // namespace

std::vector<const Track*> Tracker::update(double time, const std::vector<Detection>& detections, const ObservableWindow& window) {
  H24 h = H24::Zero();
  h(0, 0) = h(1, 1) = 1.0;
  // Each detection's own time (D-156): the ping's when it carries none (any time that is not finite, as detect.py).
  std::vector<double> when(detections.size());
  for (std::size_t j = 0; j < detections.size(); ++j) when[j] = std::isfinite(detections[j].time) ? detections[j].time : time;
  // The time a track compares with and takes a detection at: the detection's, or the track's own when the detection's is
  // earlier (sonar-uc5, ours; detect.py Tracker._not_before has the reasons): no history steps back in time.
  auto not_before = [&](std::size_t ti, double when) { return when < tracks_[ti].time ? tracks_[ti].time : when; };
  // Each track predicted to each distinct detection time, once.
  std::vector<std::vector<std::pair<double, Prior>>> cache(tracks_.size());
  auto predicted = [&](std::size_t ti, double when) -> const Prior& {
    const double to = not_before(ti, when);
    for (const auto& [at, pr] : cache[ti]) {
      if (at == to) return pr;
    }
    cache[ti].emplace_back(to, predict(tracks_[ti], to, opt_));
    return cache[ti].back().second;
  };
  // The position of the detection each track took this ping (NaN: none), for its history row (D-157).
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<V2> took(tracks_.size(), V2(nan, nan));
  const bool tap_rate = tap_ && opt_.range_rate != RangeRate::Off;
  const bool rate_gate = opt_.range_rate == RangeRate::UpdateAndGate;
  // D5: the scalar extended Kalman update with the detection's range rate, after the position update (detect.py
  // Tracker._take_rate): y = z - h(x), S = H P H^T + sigma^2, K = P H^T / S, x += K y, P = (I - K H) P.
  auto take_rate = [&](Track& t, const Detection& d, std::size_t j) {
    if (opt_.range_rate == RangeRate::Off || !rate_usable(d)) return;
    Eigen::Map<V4> x(t.state);
    Eigen::Map<M4> p(t.cov);
    double hr = 0.0;
    V4 hh;
    if (!rate_model(x, d, hr, hh)) return;
    const V4 ph = p * hh;
    const double s = hh.dot(ph) + d.range_rate_sigma * d.range_rate_sigma;
    const V4 k = ph / s;
    const double y = d.range_rate - hr;
    x = x + k * y;
    p = (M4::Identity() - k * hh.transpose()) * p;
    ++t.rate_updates;
    if (tap_rate) last_tap_.rate.push_back({t.id, static_cast<std::int64_t>(j), d.range_rate, hr, y, s, d.range_rate_sigma});
  };
  auto vetoes = [&](double d2r) { return rate_gate && std::isfinite(d2r) && d2r >= opt_.gate * opt_.gate; };
  // The Kalman update of one track, predicted to the detection's time, with that detection.
  auto take = [&](Track& t, const Detection& d, std::size_t j, const Prior& prior, double at) {
    Eigen::Map<V4> x(t.state);
    Eigen::Map<M4> p(t.cov);
    const M2 r_cov = pair_measurement_cov(t, d, prior.x, prior.p, opt_);
    x = prior.x;
    p = prior.p;
    t.depth_var = prior.depth_var;
    t.time = at < t.time ? t.time : at;   // not_before
    const M2 s = h * p * h.transpose() + r_cov;
    const Eigen::Matrix<double, 4, 2> k = p * h.transpose() * s.inverse();
    const V2 z = xy(d);
    x = x + k * (z - h * x);
    p = (M4::Identity() - k * h) * p;
    took[static_cast<std::size_t>(&t - tracks_.data())] = z;
    take_rate(t, d, j);
    ++t.hits;
    t.snr.push_back(d.snr_db);
    t.cells.push_back(d.cells);
    take_depth(t, d);
    note_rd_coupling(t, d);
    t.misses = 0;
    t.confirmed = t.confirmed || t.hits >= opt_.confirm_hits;
  };
  auto on_no_detection = [&](std::size_t ti) {
    if (window.active) {
      const Prior& pr = predicted(ti, time);
      const double r_pred = std::hypot(pr.x[0] - window.origin_x, pr.x[1] - window.origin_y);
      if (r_pred < window.min_range - window.margin || r_pred > window.max_range + window.margin) {
        ++tracks_[ti].unobserved;
        return;
      }
    }
    ++tracks_[ti].misses;
  };
  // The opt-in tap (read only): every pair compared, kept below when gated or a track's nearest.
  const bool tap = tap_;
  std::vector<TrackerTapPair> compared;
  std::vector<std::ptrdiff_t> took_index(tracks_.size(), -1);
  if (tap) {
    last_tap_ = TrackerTap{};
    last_tap_.time = time;
    for (const Track& t : tracks_) {
      TrackerTapTrack b;
      b.id = t.id;
      b.hits = t.hits;
      b.misses = t.misses;
      b.confirmed = t.confirmed;
      last_tap_.before.push_back(b);
    }
  }
  auto record = [&](std::size_t ti, std::size_t j, double d2, double cost, const Prior& pr, const M2& s, double d2r) {
    TrackerTapPair q;
    q.track = tracks_[ti].id;
    q.detection = static_cast<std::int64_t>(j);
    q.d2 = d2;
    q.cost = cost;
    q.x = pr.x[0];
    q.y = pr.x[1];
    q.sxx = s(0, 0);
    q.sxy = s(0, 1);
    q.syy = s(1, 1);
    q.rate_d2 = d2r;
    compared.push_back(q);
  };
  std::vector<std::size_t> unused;
  if (opt_.association == Association::Likelihood) {
    // Most probable gated pairs first, confirmed tracks before tentative ones (D-141).
    struct Pair {
      bool tentative;
      double cost;
      std::size_t track;
      std::size_t detection;
    };
    std::vector<Pair> pairs;
    for (std::size_t ti = 0; ti < tracks_.size(); ++ti) {
      const Track& t = tracks_[ti];
      for (std::size_t j = 0; j < detections.size(); ++j) {
        const Detection& d = detections[j];
        const Prior& pr = predicted(ti, when[j]);
        const M2 s = h * pr.p * h.transpose() + pair_measurement_cov(t, d, pr.x, pr.p, opt_);
        const V2 y = xy(d) - h * pr.x;
        const double d2 = y.dot(s.inverse() * y);
        const double d2r = rate_gate ? rate_d2(pr.x, pr.p, d) : std::numeric_limits<double>::quiet_NaN();
        if (d2 < opt_.gate * opt_.gate && !vetoes(d2r)) pairs.push_back({!t.confirmed, d2 + std::log(s.determinant()), ti, j});
        if (tap) record(ti, j, d2, d2 + std::log(s.determinant()), pr, s, d2r);
      }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
      return std::tie(a.tentative, a.cost, a.track, a.detection) < std::tie(b.tentative, b.cost, b.track, b.detection);
    });
    std::vector<std::ptrdiff_t> taken(tracks_.size(), -1);
    std::vector<char> used(detections.size(), 0);
    for (const Pair& pr : pairs) {
      if (taken[pr.track] >= 0 || used[pr.detection]) continue;
      taken[pr.track] = static_cast<std::ptrdiff_t>(pr.detection);
      used[pr.detection] = 1;
    }
    for (std::size_t ti = 0; ti < tracks_.size(); ++ti) {
      if (taken[ti] >= 0) {
        const auto j = static_cast<std::size_t>(taken[ti]);
        const Prior pr = predicted(ti, when[j]);
        took_index[ti] = static_cast<std::ptrdiff_t>(j);
        take(tracks_[ti], detections[j], j, pr, when[j]);
      } else {
        on_no_detection(ti);
      }
    }
    for (std::size_t j = 0; j < detections.size(); ++j) {
      if (!used[j]) unused.push_back(j);
    }
  } else {
    unused.resize(detections.size());
    for (std::size_t j = 0; j < unused.size(); ++j) unused[j] = j;
    // Confirmed tracks choose first, each taking its nearest gated detection.
    std::vector<std::size_t> order(tracks_.size());
    for (std::size_t ti = 0; ti < order.size(); ++ti) order[ti] = ti;
    std::stable_sort(order.begin(), order.end(),
                     [this](std::size_t a, std::size_t b) { return tracks_[a].confirmed && !tracks_[b].confirmed; });
    for (std::size_t ti : order) {
      Track& t = tracks_[ti];
      double best_d2 = opt_.gate * opt_.gate;
      std::ptrdiff_t best = -1;
      for (std::size_t k = 0; k < unused.size(); ++k) {
        const Detection& d = detections[unused[k]];
        const Prior& pr = predicted(ti, when[unused[k]]);
        const M2 s = h * pr.p * h.transpose() + pair_measurement_cov(t, d, pr.x, pr.p, opt_);
        const V2 y = xy(d) - h * pr.x;
        const double d2 = y.dot(s.inverse() * y);
        const double d2r = rate_gate ? rate_d2(pr.x, pr.p, d) : std::numeric_limits<double>::quiet_NaN();
        if (tap) record(ti, unused[k], d2, std::numeric_limits<double>::quiet_NaN(), pr, s, d2r);
        if (d2 < best_d2 && !vetoes(d2r)) {
          best = static_cast<std::ptrdiff_t>(k);
          best_d2 = d2;
        }
      }
      if (best < 0) {
        on_no_detection(ti);
        continue;
      }
      const std::size_t j = unused[static_cast<std::size_t>(best)];
      unused.erase(unused.begin() + best);
      const Prior pr = predicted(ti, when[j]);
      took_index[ti] = static_cast<std::ptrdiff_t>(j);
      take(t, detections[j], j, pr, when[j]);
    }
  }
  for (std::size_t ti = 0; ti < tracks_.size(); ++ti) {
    Track& t = tracks_[ti];
    if (took_index[ti] < 0 && t.time < time) {
      // It took nothing this ping: where it is at the ping. A track that already holds at a later time (its last
      // detection at transmit + R/c after this ping's transmit: a ping interval shorter than R/c) stays where it is, so
      // a track never moves back in time.
      const Prior pr = predicted(ti, time);
      Eigen::Map<V4>(t.state) = pr.x;
      Eigen::Map<M4>(t.cov) = pr.p;
      t.depth_var = pr.depth_var;
      t.time = time;
    }
    t.history.push_back({t.time, t.state[0], t.state[1], took[ti][0], took[ti][1], time});
  }
  if (tap) {
    // Kept: inside the gate, or a track's nearest (the first smallest d2), in the order compared (detect.py _tap_pairs_kept).
    std::vector<std::ptrdiff_t> nearest(tracks_.size(), -1);
    for (std::size_t i = 0; i < compared.size(); ++i) {
      for (std::size_t ti = 0; ti < tracks_.size(); ++ti) {
        if (tracks_[ti].id != compared[i].track) continue;
        if (nearest[ti] < 0 || compared[i].d2 < compared[static_cast<std::size_t>(nearest[ti])].d2) nearest[ti] = static_cast<std::ptrdiff_t>(i);
      }
    }
    for (std::size_t i = 0; i < compared.size(); ++i) {
      TrackerTapPair q = compared[i];
      q.gated = q.d2 < opt_.gate * opt_.gate && !vetoes(q.rate_d2);
      q.nearest = std::find(nearest.begin(), nearest.end(), static_cast<std::ptrdiff_t>(i)) != nearest.end();
      if (q.gated || q.nearest) last_tap_.pairs.push_back(q);
    }
    for (std::size_t ti = 0; ti < tracks_.size(); ++ti) {
      const Track& t = tracks_[ti];
      if (took_index[ti] >= 0) last_tap_.took.emplace_back(t.id, static_cast<std::int64_t>(took_index[ti]));
    }
    for (const Track& t : tracks_) {
      if (t.misses > 0) last_tap_.missed.push_back(t.id);
    }
    for (const Track& t : tracks_) {
      if (t.misses > opt_.max_misses) last_tap_.dropped.push_back(tap_track(t));
    }
    for (const Track& t : tracks_) {
      bool was = false;
      for (const TrackerTapTrack& b : last_tap_.before) {
        if (b.id == t.id) was = b.confirmed;
      }
      if (t.confirmed && !was) last_tap_.confirmed_now.push_back(t.id);
    }
  }
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [this](const Track& t) { return t.misses > opt_.max_misses; }),
                tracks_.end());
  for (std::size_t j : unused) {
    const Detection& d = detections[j];
    Track tr;
    tr.id = next_id_++;
    tr.time = when[j];
    const V2 p0 = xy(d);
    tr.state[0] = p0[0];
    tr.state[1] = p0[1];
    Eigen::Map<M4> p(tr.cov);
    p.setZero();
    p.topLeftCorner<2, 2>() = measurement_cov(d, opt_);
    p(2, 2) = p(3, 3) = opt_.initial_speed_sigma * opt_.initial_speed_sigma;
    take_rate(tr, d, j);   // D5: a new track takes its first detection's rate too (none when off)
    tr.history.push_back({when[j], p0[0], p0[1], p0[0], p0[1], time});
    tr.snr.push_back(d.snr_db);
    tr.cells.push_back(d.cells);
    take_depth(tr, d);
    note_rd_coupling(tr, d);
    if (tap) last_tap_.born.emplace_back(tr.id, static_cast<std::int64_t>(j));
    tracks_.push_back(std::move(tr));
  }
  if (tap) {
    for (const Track& t : tracks_) last_tap_.after.push_back(tap_track(t));
  }
  std::vector<const Track*> confirmed;
  for (const Track& t : tracks_) {
    if (t.confirmed) confirmed.push_back(&t);
  }
  return confirmed;
}

}  // namespace sonar::live
