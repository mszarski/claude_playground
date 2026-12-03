// Depth from multipath timing (multipath_depth.hpp). Mirrors python/gpusonar/multipath_depth.py
// statement by statement: a test holds the two to each other.
#include "sonar/live/multipath_depth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>

#include "sonar/dsp/fft.hpp"
#include "sonar/dsp/pulse_compression.hpp"
#include "sonar/live/chain.hpp"
#include "sonar/live/derive.hpp"
#include "sonar/live/elevation.hpp"
#include "sonar/live/option_value.hpp"
#include "sonar/live/raytrace.hpp"

namespace sonar::live {
namespace {

using cd = std::complex<double>;
constexpr double kPi = 3.14159265358979323846;
constexpr double kAnchor = 0.45;       // an arrival this strong re the pattern's strongest may be the echo's strongest sample
constexpr double kAnchorCells = 1.5;   // ... and is tried within this many 1 / B of it

double sinc(double x) {
  const double a = kPi * x;
  return std::abs(a) < 1e-12 ? 1.0 : std::sin(a) / a;
}

cd rayleigh(double grazing, double c_water, const MultipathOptions& o) {
  return rayleigh_reflection(grazing, c_water, o.bottom_speed, o.bottom_density, o.bottom_attenuation, o.bottom_shear_speed,
                             o.bottom_shear_attenuation);   // raytrace.hpp: one implementation
}

struct Image {
  double z;
  int ns, nb;
};

// The images of a point at depth z in a layer 0..depth (depth <= 0: surface only), as lloyd._images.
std::vector<Image> images(double z, double depth, std::int64_t order) {
  std::vector<Image> out{{z, 0, 0}};
  for (int first = 0; first < 2; ++first) {
    if (first == 1 && !(depth > 0.0)) continue;
    double img = z;
    int ns = 0, nb = 0;
    bool surface_next = first == 0;
    for (std::int64_t k = 0; k < order; ++k) {
      if (surface_next) {
        img = -img;
        ++ns;
      } else {
        img = 2.0 * depth - img;
        ++nb;
      }
      surface_next = !surface_next;
      out.push_back({img, ns, nb});
      if (!(depth > 0.0)) break;
    }
  }
  return out;
}

// Path lengths and amplitudes re the direct path of the images joining depths z_own and z_target.
void one_way(double z_own, double z_target, double r_h, const MultipathGeometry& g, const MultipathOptions& o, std::vector<double>& length,
             std::vector<cd>& amp, std::vector<double>* dz_slowness = nullptr) {
  const double depth = (o.bottom && g.water_depth > 0.0) ? g.water_depth : 0.0;
  length.clear();
  amp.clear();
  if (dz_slowness != nullptr) dz_slowness->clear();
  const double r_d = std::sqrt(r_h * r_h + (z_own - z_target) * (z_own - z_target));
  const double k = 2.0 * kPi * g.f_centre / g.sound_speed;
  for (const Image& im : images(z_target, depth, depth > 0.0 ? o.bottom_order : 1)) {
    const double r_j = std::sqrt(r_h * r_h + (z_own - im.z) * (z_own - im.z));
    cd a = r_d / r_j;
    if (im.ns > 0 || im.nb > 0) {
      const double sin_g = std::clamp(std::abs(z_own - im.z) / r_j, 0.0, 1.0);
      if (im.ns > 0) {
        const double gamma = 2.0 * k * o.surface_rms_height * sin_g;
        const double loss_db = o.surface_loss_grazing.empty() ? o.surface_loss_db : multipath_surface_loss_db(o, std::asin(sin_g));
        const double mu = o.surface_coefficient * std::pow(10.0, -loss_db / 20.0) * std::exp(-0.5 * gamma * gamma);
        a *= std::pow(mu, im.ns);
      }
      if (im.nb > 0) a *= std::pow(rayleigh(std::asin(sin_g), g.sound_speed, o), im.nb);
    }
    length.push_back(r_j);
    amp.push_back(a);
    if (dz_slowness != nullptr) dz_slowness->push_back((z_own - im.z) / (std::max(r_j, 1e-6) * g.sound_speed));
  }
}

double pattern_energy(const std::vector<double>& delay, const std::vector<cd>& amp, const MultipathGeometry& g, std::vector<cd>& w) {
  const std::size_t n = delay.size();
  w.resize(n);
  double out = 0.0;
  const bool has_corr = g.pulse_corr.size() >= 2 && g.corr_dt > 0.0;
  for (std::size_t j = 0; j < n; ++j) {
    w[j] = amp[j] * std::polar(1.0, -2.0 * kPi * g.f_centre * delay[j]);
    out += std::norm(w[j]);
    if (has_corr) {
      for (std::size_t i = 0; i < j; ++i) {
        const double dt_lag = delay[j] - delay[i];
        const double u = std::abs(dt_lag) / g.corr_dt;
        const auto iu = static_cast<std::size_t>(std::floor(u));
        if (iu + 1 >= g.pulse_corr.size()) continue;
        const double f = u - static_cast<double>(iu);
        cd cv = g.pulse_corr[iu] * (1.0 - f) + g.pulse_corr[iu + 1] * f;
        if (dt_lag < 0.0) cv = std::conj(cv);
        out += 2.0 * (std::conj(w[j]) * w[i] * cv).real();
      }
    } else {
      for (std::size_t i = 0; i < j; ++i) out += 2.0 * (w[j] * std::conj(w[i])).real() * sinc(g.bandwidth * (delay[j] - delay[i]));
    }
  }
  return out;
}

double slack_s(const MultipathGeometry& g, const MultipathOptions& o) {
  return 2.0 * (g.slack > 0.0 ? g.slack : o.range_slack) / g.sound_speed + 2.0 / g.bandwidth;
}

// Depth change that moves the resolved boundary echo by one resolution cell, m.
double envelope_lobe(double z, const MultipathGeometry& g, bool use_bottom = false) {
  const double d = std::max(0.01 * z, 0.05);
  double slope = std::abs(multipath_surface_delay(z + d, g) - multipath_surface_delay(z - d, g)) / (2.0 * d);
  if (use_bottom && g.water_depth > 0.0) {
    const double sb = std::abs(multipath_bottom_delay(z + d, g) - multipath_bottom_delay(z - d, g)) / (2.0 * d);
    if (std::isfinite(sb)) slope = std::isfinite(slope) ? std::max(slope, sb) : sb;
  }
  if (!std::isfinite(slope)) return std::max(0.02 * z, 0.1);   // rays: the edge of where the paths exist
  return 1.0 / (g.bandwidth * std::max(slope, 1e-12));
}

double model_sigma(double z, const MultipathGeometry& g, const MultipathOptions& o) {
  const double own = 0.5 * (g.array_depth + g.projector_depth);
  return z * std::hypot(o.own_depth_sigma / std::max(own, 1e-6), o.model_sigma_fraction);
}

// (index of the best, sigma, rivals) of a log-likelihood on a grid.
std::size_t posterior(const std::vector<double>& grid, const std::vector<double>& gain, double drop, double lobe, double& sigma,
                      std::vector<double>& rivals) {
  std::size_t b = 0;
  for (std::size_t k = 1; k < gain.size(); ++k) {
    if (gain[k] > gain[b]) b = k;
  }
  double sp = 0.0, sz = 0.0;
  for (std::size_t k = 0; k < gain.size(); ++k) {
    const double p = std::exp(gain[k] - gain[b]);
    sp += p;
    sz += p * (grid[k] - grid[b]) * (grid[k] - grid[b]);
  }
  sigma = std::sqrt(sz / sp);
  rivals.clear();
  for (std::size_t k = 1; k + 1 < gain.size(); ++k) {
    if (std::abs(grid[k] - grid[b]) > lobe && gain[k] >= gain[b] - drop && gain[k] >= gain[k - 1] && gain[k] > gain[k + 1]) rivals.push_back(grid[k]);
  }
  return b;
}

void num(std::ostringstream& s, double v) {
  if (std::isfinite(v)) s << v; else s << "null";
}

}  // namespace

bool set_multipath_option(MultipathOptions& o, const std::string& key, const std::string& value) {
  const std::string prefix = "multipath_depth";
  if (key.compare(0, prefix.size(), prefix) != 0) return false;
  const auto v = [&] { return option_number(key, value); };
  const auto i = [&] { return option_integer(key, value); };
  const auto on = [&] { return option_flag(key, value); };
  if (key == prefix) {
    o.enabled = on();
    return true;
  }
  if (key.size() < prefix.size() + 2 || key[prefix.size()] != '_') return false;
  const std::string k = key.substr(prefix.size() + 1);
  if (k == "max_depth") o.max_depth = v();
  else if (k == "min_delay_bandwidth") o.min_delay_bandwidth = v();
  else if (k == "window_s") o.window_s = v();
  else if (k == "range_slack") o.range_slack = v();
  else if (k == "oversample") o.oversample = i();
  else if (k == "fringe_points") o.fringe_points = i();
  else if (k == "noise_cells") o.noise_cells = i();
  else if (k == "min_gain") o.min_gain = v();
  else if (k == "ambiguity_drop") o.ambiguity_drop = v();
  else if (k == "max_detections") o.max_detections = i();
  else if (k == "min_snr_db") o.min_snr_db = v();
  else if (k == "surface_coefficient") o.surface_coefficient = v();
  else if (k == "surface_rms_height") o.surface_rms_height = v();
  else if (k == "surface_loss_db") o.surface_loss_db = v();
  else if (k == "surface_min_amplitude") o.surface_min_amplitude = v();
  else if (k == "bottom") o.bottom = on();
  else if (k == "bottom_speed") o.bottom_speed = v();
  else if (k == "bottom_density") o.bottom_density = v();
  else if (k == "bottom_attenuation") o.bottom_attenuation = v();
  else if (k == "bottom_shear_speed") o.bottom_shear_speed = option_nonnegative(key, value);
  else if (k == "bottom_shear_attenuation") o.bottom_shear_attenuation = option_nonnegative(key, value);
  else if (k == "bottom_order") o.bottom_order = i();
  else if (k == "bottom_grazing_limit_deg") o.bottom_grazing_limit_deg = v();
  else if (k == "water_depth") o.water_depth = v();
  else if (k == "surface_z") o.surface_z = v();
  else if (k == "own_depth_sigma") o.own_depth_sigma = v();
  else if (k == "model_sigma_fraction") o.model_sigma_fraction = v();
  else if (k == "gradient") o.gradient = v();
  else if (k == "gradient_sigma") o.gradient_sigma = v();
  else if (k == "track_gate") o.track_gate = v();
  else if (k == "track_step") o.track_step = v();
  else if (k == "track_min_gain") o.track_min_gain = v();
  else if (k == "track_memory_pings") o.track_memory_pings = v();
  else if (k == "consistency_sigma") o.consistency_sigma = v();
  else if (k == "rays") o.rays = on();
  else if (k == "withhold_flagged") o.withhold_flagged = on();
  else if (k == "ray_fan") o.ray_fan = i();
  else if (k == "ray_surface_order") o.ray_surface_order = i();
  else if (k == "ray_min_amplitude") o.ray_min_amplitude = v();
  else if (k == "ray_sigma_fan_fraction") o.ray_sigma_fan_fraction = v();
  else if (k == "surface_loss_grazing") o.surface_loss_grazing = option_numbers(key, value);   // comma-separated (brackets and blanks allowed)
  else if (k == "surface_loss_table_db") o.surface_loss_table_db = option_numbers(key, value);
  else return false;
  return true;
}

void multipath_refraction(double flat_depth, const MultipathGeometry& g, const MultipathOptions& o, double& depth, double& sigma) {
  const double own = 0.5 * (g.array_depth + g.projector_depth);
  const double bend = g.range * g.range / (2.0 * g.sound_speed);          // r^2 / 2c: metres per unit gradient
  // z (1 + K / (z_own + z)) = z_flat, K = bend x gradient
  const double k = bend * o.gradient, b = own + k - flat_depth;
  depth = k == 0.0 ? flat_depth : 0.5 * (-b + std::sqrt(b * b + 4.0 * flat_depth * own));
  sigma = depth * bend * std::abs(o.gradient_sigma) / (own + depth);
}

void multipath_pattern(double z, double t0, const MultipathGeometry& g, const MultipathOptions& o, std::vector<double>& delay,
                       std::vector<cd>& amp, std::vector<double>* rx_dz_slowness) {
  if (g.rays) {
    // No direct or no boundary path at this depth: one arrival, which no data fits better than L_1.
    if (!multipath_ray_pattern(*g.rays, z, t0, delay, amp, rx_dz_slowness)) {
      delay.assign(1, 0.0);
      amp.assign(1, cd(1.0, 0.0));
      if (rx_dz_slowness != nullptr) rx_dz_slowness->assign(1, 0.0);
    }
    return;
  }
  const double z_mid = 0.5 * (g.array_depth + g.projector_depth);
  const double half = 0.5 * g.sound_speed * t0;
  const double r_h = std::sqrt(std::max(half * half - (z - z_mid) * (z - z_mid), 1.0));
  std::vector<double> l_tx, l_rx, s_rx;
  std::vector<cd> a_tx, a_rx;
  one_way(g.projector_depth, z, r_h, g, o, l_tx, a_tx);
  one_way(g.array_depth, z, r_h, g, o, l_rx, a_rx, rx_dz_slowness != nullptr ? &s_rx : nullptr);
  delay.clear();
  amp.clear();
  if (rx_dz_slowness != nullptr) rx_dz_slowness->clear();
  for (std::size_t j = 0; j < l_tx.size(); ++j) {
    for (std::size_t k = 0; k < l_rx.size(); ++k) {
      delay.push_back(((l_tx[j] - l_tx[0]) + (l_rx[k] - l_rx[0])) / g.sound_speed);
      amp.push_back(a_tx[j] * a_rx[k]);
      if (rx_dz_slowness != nullptr) rx_dz_slowness->push_back(s_rx[k]);
    }
  }
}

double multipath_surface_delay(double z, const MultipathGeometry& g) {
  if (g.rays) return multipath_ray_surface_delay(*g.rays, z);
  const double z_mid = 0.5 * (g.array_depth + g.projector_depth);
  const double r2 = std::max(g.range * g.range - (z - z_mid) * (z - z_mid), 1.0);
  double sum = 0.0;
  for (double zo : {g.projector_depth, g.array_depth}) sum += std::sqrt(r2 + (z + zo) * (z + zo)) - std::sqrt(r2 + (z - zo) * (z - zo));
  return sum / g.sound_speed;
}

double multipath_bottom_delay(double z, const MultipathGeometry& g) {
  if (!(g.water_depth > 0.0)) return std::numeric_limits<double>::quiet_NaN();
  if (g.rays) return multipath_ray_bottom_delay(*g.rays, z);
  const double z_mid = 0.5 * (g.array_depth + g.projector_depth);
  const double r2 = std::max(g.range * g.range - (z - z_mid) * (z - z_mid), 1.0);
  const double img = 2.0 * g.water_depth - z;
  double sum = 0.0;
  for (double zo : {g.projector_depth, g.array_depth}) sum += std::sqrt(r2 + (img - zo) * (img - zo)) - std::sqrt(r2 + (z - zo) * (z - zo));
  return sum / g.sound_speed;
}

std::vector<double> multipath_depth_grid(const MultipathGeometry& g, const MultipathOptions& o) {
  double z_hi = o.max_depth;
  if (g.water_depth > 0.0) z_hi = std::min(z_hi, g.water_depth);
  z_hi = std::min(z_hi, 0.5 * (g.array_depth + g.projector_depth) + 0.95 * g.range);
  const bool use_bot = o.bottom && g.water_depth > 0.0;
  auto ok_delay = [&](double t) { return std::isfinite(t) && t * g.bandwidth >= o.min_delay_bandwidth && t <= o.window_s; };
  if (g.rays) {
    // Through the rays: depths with a resolved surface delay are searched, extended by a resolved bottom-delay band when
    // `bottom` is enabled and that band spans at least one bottom delay lobe without bridging a disjoint gap.
    const int n = 1025;
    const double h = z_hi / n;
    std::vector<double> tau_s(static_cast<std::size_t>(n)), tau_b;
    if (use_bot) tau_b.assign(static_cast<std::size_t>(n), kNaN);
    int first_s = -1, first_b = -1, last_b = -1;
    for (int i = 0; i < n; ++i) {
      const auto u = static_cast<std::size_t>(i);
      const double z = h * (i + 0.5);
      tau_s[u] = multipath_surface_delay(z, g);
      if (ok_delay(tau_s[u]) && first_s < 0) first_s = i;
      if (use_bot) {
        tau_b[u] = multipath_bottom_delay(z, g);
        if (ok_delay(tau_b[u])) {
          if (first_b < 0) first_b = i;
          last_b = i;
        }
      }
    }
    const bool b_ok = use_bot && first_b >= 0 &&
                      h * static_cast<double>(last_b - first_b + 1) >= envelope_lobe(h * (static_cast<double>(first_b) + 0.5), g, true) &&
                      (first_s < 0 || last_b + 1 >= first_s);
    int first = -1, last = -1;
    double slope = 0.0;
    for (int i = 0; i < n; ++i) {
      const auto u = static_cast<std::size_t>(i);
      const bool ok_s = ok_delay(tau_s[u]), ok_b = b_ok && ok_delay(tau_b[u]);
      if (!(ok_s || ok_b)) continue;
      if (first < 0) first = i;
      last = i;
      if (ok_s) {
        if (i > 0 && std::isfinite(tau_s[u - 1])) slope = std::max(slope, std::abs(tau_s[u] - tau_s[u - 1]) / h);
        if (i + 1 < n && std::isfinite(tau_s[u + 1])) slope = std::max(slope, std::abs(tau_s[u + 1] - tau_s[u]) / h);
      }
      if (ok_b) {
        if (i > 0 && std::isfinite(tau_b[u - 1])) slope = std::max(slope, std::abs(tau_b[u] - tau_b[u - 1]) / h);
        if (i + 1 < n && std::isfinite(tau_b[u + 1])) slope = std::max(slope, std::abs(tau_b[u + 1] - tau_b[u]) / h);
      }
    }
    if (first < 0 || !(slope > 0.0)) return {};
    const double z_lo = h * first, z_top = h * (last + 1);
    const std::int64_t per = std::max<std::int64_t>(o.fringe_points, 1);
    const double step = 1.0 / (g.f_centre * slope) / static_cast<double>(per);
    const std::int64_t count = std::max<std::int64_t>(static_cast<std::int64_t>(std::ceil((z_top - z_lo) / step / static_cast<double>(per))) * per, per);
    std::vector<double> out(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i) out[static_cast<std::size_t>(i)] = z_lo + step * (static_cast<double>(i) + 0.5);
    return out;
  }
  const int n_probe = 4001;
  std::vector<double> probe(n_probe), tau_s(n_probe), tau_b(n_probe, kNaN);
  for (int i = 0; i < n_probe; ++i) {
    probe[static_cast<std::size_t>(i)] = z_hi * static_cast<double>(i) / (n_probe - 1);
    tau_s[static_cast<std::size_t>(i)] = multipath_surface_delay(probe[static_cast<std::size_t>(i)], g);
    if (use_bot) tau_b[static_cast<std::size_t>(i)] = multipath_bottom_delay(probe[static_cast<std::size_t>(i)], g);
  }
  const double h = z_hi / (n_probe - 1);
  int first = -1, last = -1;
  double slope = 0.0;
  for (int i = 0; i < n_probe; ++i) {
    const auto u = static_cast<std::size_t>(i);
    const bool ok_s = ok_delay(tau_s[u]), ok_b = use_bot && ok_delay(tau_b[u]);
    if (!(ok_s || ok_b)) continue;
    if (first < 0) first = i;
    last = i;
    if (ok_s) {
      const double d = i == 0 ? std::abs(tau_s[1] - tau_s[0]) / h
                     : i == n_probe - 1 ? std::abs(tau_s[u] - tau_s[u - 1]) / h
                                        : std::abs(tau_s[u + 1] - tau_s[u - 1]) / (2.0 * h);
      slope = std::max(slope, d);
    }
    if (ok_b) {
      const double d = i == 0 ? std::abs(tau_b[1] - tau_b[0]) / h
                     : i == n_probe - 1 ? std::abs(tau_b[u] - tau_b[u - 1]) / h
                                        : std::abs(tau_b[u + 1] - tau_b[u - 1]) / (2.0 * h);
      slope = std::max(slope, d);
    }
  }
  if (first < 0 || !(slope > 0.0)) return {};
  const double z_lo = probe[static_cast<std::size_t>(first)], z_top = probe[static_cast<std::size_t>(last)];
  const double fringe = 1.0 / (g.f_centre * slope);
  const std::int64_t n = std::max<std::int64_t>(o.fringe_points, 1);
  const double step = fringe / static_cast<double>(n);
  const std::int64_t count = std::max<std::int64_t>(static_cast<std::int64_t>(std::ceil((z_top - z_lo) / step / static_cast<double>(n))) * n, n);
  std::vector<double> out(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) out[static_cast<std::size_t>(i)] = z_lo + step * (static_cast<double>(i) + 0.5);
  return out;
}

void multipath_window_times(const MultipathGeometry& g, const MultipathOptions& o, double spread, double& t_first, double& dt, std::int64_t& n,
                            std::int64_t& n_noise) {
  dt = 1.0 / (static_cast<double>(o.oversample) * g.bandwidth);
  const double guard = 4.0 / g.bandwidth;
  n_noise = o.noise_cells * o.oversample;
  const auto n_side = static_cast<std::int64_t>(std::ceil((spread + slack_s(g, o) + guard) / dt));
  t_first = -dt * static_cast<double>(n_noise + n_side);
  n = n_noise + 2 * n_side + 1;
}

std::vector<cd> multipath_window(const PingRecord& record, double bearing, double range, double t_first, double dt, std::int64_t n,
                                 const std::vector<std::vector<std::int64_t>>& rows, Backend backend, int device) {
  const double c = record.environment.sound_speed;
  std::vector<double> ranges(static_cast<std::size_t>(n));
  for (std::int64_t k = 0; k < n; ++k) ranges[static_cast<std::size_t>(k)] = range + 0.5 * c * (t_first + dt * static_cast<double>(k));
  std::vector<std::complex<float>> z;
  if (rows.size() < 2) {
    z = beam_samples(record, ranges, bearing, false, backend, device);
  } else {
    z.assign(ranges.size(), {0.0F, 0.0F});
    for (const auto& r : rows) {
      const std::vector<std::complex<float>> one = beam_samples(row_record(record, r), ranges, bearing, false, backend, device);
      for (std::size_t k = 0; k < z.size(); ++k) z[k] += one[k];
    }
  }
  const Waveform& w = record.transmit.waveform;
  const Samples& s = record.samples;
  const double fc = s.is_complex() && s.center_frequency > 0.0 ? s.center_frequency : 0.5 * (w.f_start + w.f_stop);
  std::vector<cd> y(ranges.size());
  for (std::int64_t k = 0; k < n; ++k) {
    const auto u = static_cast<std::size_t>(k);
    y[u] = cd(z[u].real(), z[u].imag()) * std::polar(1.0, -2.0 * kPi * fc * (t_first + dt * static_cast<double>(k)));
  }
  return y;
}

namespace {

MultipathEstimate multipath_estimate_rows(const std::vector<const cd*>& ys, const std::vector<double>& dz_rows,
                                          const std::vector<double>& dt_bp_rows, std::int64_t n, double t_first, double dt,
                                          std::int64_t n_noise, const MultipathGeometry& g, const MultipathOptions& o) {
  MultipathEstimate est;
  if (std::abs(o.surface_coefficient) * std::pow(10.0, -o.surface_loss_db / 20.0) < o.surface_min_amplitude) {
    est.reason = "no_surface_path";
    return est;
  }
  const bool use_bot = o.bottom && g.water_depth > 0.0;
  const std::vector<double> depths = multipath_depth_grid(g, o);
  if (g.rays) est.profile_source = multipath_ray_profile(*g.rays).rung;
  if (depths.empty()) {
    est.reason = "merged";
    if (g.rays) {
      // Which path the water does not hold, anywhere a target could be at this range.
      int seen = 0;
      const double top = multipath_ray_z_hi(*g.rays);
      for (int i = 0; i < 257; ++i) seen |= multipath_ray_paths(*g.rays, top * (i + 0.5) / 257.0);
      if (!(seen & 1)) est.reason = "no_direct_path";
      else if (!(seen & 2)) est.reason = "no_surface_path";
    }
    return est;
  }
  if (g.rays) {
    // The band searched ends where the paths do (the grid is whole fringes and may run past the sea bed).
    const double ts0 = multipath_surface_delay(depths.front(), g);
    const bool bot_start = use_bot && !(std::isfinite(ts0) && ts0 * g.bandwidth >= o.min_delay_bandwidth && ts0 <= o.window_s);
    double last = depths.front();
    for (double z : depths) {
      if (std::isfinite(multipath_surface_delay(z, g)) || (bot_start && std::isfinite(multipath_bottom_delay(z, g)))) last = z;
    }
    est.searched_lo = depths.front();
    est.searched_hi = last;
    if (last - depths.front() < envelope_lobe(depths.front(), g, bot_start)) {
      est.reason = "unresolvable";
      return est;
    }
  }
  const std::size_t n_rows = ys.size();
  bool any = false;
  for (std::size_t r = 0; r < n_rows && !any; ++r) {
    if (ys[r] == nullptr) break;
    for (std::int64_t k = 0; k < std::min(n, n_noise) && !any; ++k) any = std::abs(ys[r][k]) > 0.0;
  }
  if (n_rows == 0 || ys[0] == nullptr || n < n_noise + 8 || !any) {
    est.reason = "window";
    return est;
  }
  // Noise power: sum across rows of each row's median |y_r|^2 / ln 2 over the leading samples.
  double sigma2 = 0.0;
  std::vector<double> sigma2_r(n_rows, 0.0);
  std::vector<double> p(static_cast<std::size_t>(n_noise));
  for (std::size_t r = 0; r < n_rows; ++r) {
    for (std::int64_t k = 0; k < n_noise; ++k) p[static_cast<std::size_t>(k)] = std::norm(ys[r][k]);
    std::sort(p.begin(), p.end());
    const double med = n_noise % 2 ? p[static_cast<std::size_t>(n_noise / 2)]
                                   : 0.5 * (p[static_cast<std::size_t>(n_noise / 2 - 1)] + p[static_cast<std::size_t>(n_noise / 2)]);
    sigma2_r[r] = med / std::log(2.0);
    sigma2 += sigma2_r[r];
  }
  if (!(sigma2 > 0.0)) {
    est.reason = "window";
    return est;
  }
  // The echo's strongest sample within the range slack of the detection, judged incoherently across rows so vertical
  // interference nulls cannot hide the anchor; L_1 is the steered single-plane-wave peak at t_pk.
  const double slack = slack_s(g, o);
  std::int64_t k_pk = -1;
  double pk_incoh = -1.0;
  for (std::int64_t k = 0; k < n; ++k) {
    if (std::abs(t_first + dt * static_cast<double>(k)) > slack + 0.5 * dt) continue;
    double s_incoh = 0.0;
    for (std::size_t r = 0; r < n_rows; ++r) s_incoh += std::norm(ys[r][k]);
    if (k_pk < 0 || s_incoh > pk_incoh) {
      k_pk = k;
      pk_incoh = s_incoh;
    }
  }
  if (k_pk < 0) {
    est.reason = "window";
    return est;
  }
  const double t_pk = t_first + dt * static_cast<double>(k_pk);
  double l1 = 0.0;
  if (n_rows == 1) {
    l1 = std::norm(ys[0][k_pk]) / sigma2;
  } else {
    const double s_max = 0.85 / g.sound_speed;
    for (int is = -40; is <= 40; ++is) {
      const double s_try = s_max * static_cast<double>(is) / 40.0;
      cd sum = 0.0;
      for (std::size_t r = 0; r < n_rows; ++r) {
        const double delta = s_try * dz_rows[r] - dt_bp_rows[r];
        const double u = (t_pk + delta - t_first) / dt;
        const auto iu = static_cast<std::int64_t>(std::floor(u));
        if (iu < 0 || iu >= n - 1) continue;
        const double f = u - static_cast<double>(iu);
        sum += std::polar(1.0, 2.0 * kPi * g.f_centre * delta) * (ys[r][iu] * (1.0 - f) + ys[r][iu + 1] * f);
      }
      l1 = std::max(l1, std::norm(sum) / sigma2);
    }
  }
  est.snr_db = 10.0 * std::log10(std::max(l1, 1e-30));

  const int step = 2;
  const double t_det = 2.0 * g.range / g.sound_speed;
  const auto half = static_cast<std::int64_t>(std::ceil(kAnchorCells / g.bandwidth / (dt * step)));
  std::vector<double> delay, s_rx, tau_row;
  std::vector<cd> amp, w;
  std::vector<std::int64_t> ms;
  auto eval_depth = [&](double z_cand) {
    multipath_pattern(z_cand, t_det + t_pk, g, o, delay, amp, n_rows > 1 ? &s_rx : nullptr);
    double top = 0.0;
    for (const cd& a : amp) top = std::max(top, std::abs(a));
    ms.clear();
    const std::size_t n_arr = amp.size();
    std::vector<char> strong(n_arr);
    std::vector<double> first(n_arr);
    for (std::size_t k = 0; k < n_arr; ++k) {
      strong[k] = std::abs(amp[k]) >= kAnchor * top;
      first[k] = delay[k];
    }
    for (std::size_t k = 0; k < n_arr; ++k) {
      if (!strong[k]) continue;
      double t0k = t_pk - first[k];
      for (int it = 0; it < 3; ++it) {
        multipath_pattern(z_cand, t_det + t0k, g, o, delay, amp);
        t0k = t_pk - delay[k];
      }
      const auto m0 = static_cast<std::int64_t>(std::nearbyint(t0k / (dt * step)));
      for (std::int64_t m = m0 - half; m <= m0 + half; ++m) ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    ms.erase(std::unique(ms.begin(), ms.end()), ms.end());
    double best = 0.0;
    for (std::int64_t m : ms) {
      const double t0 = dt * step * static_cast<double>(m);
      multipath_pattern(z_cand, t_det + t0, g, o, delay, amp, n_rows > 1 ? &s_rx : nullptr);
      cd rake = 0.0;
      double den = 0.0;
      if (n_rows == 1) {
        for (std::size_t k = 0; k < delay.size(); ++k) {
          const double u = (t0 + delay[k] - t_first) / dt;
          const auto iu = static_cast<std::int64_t>(std::floor(u));
          if (iu < 0 || iu >= n - 1) continue;
          const double f = u - static_cast<double>(iu);
          rake += std::conj(amp[k]) * std::polar(1.0, 2.0 * kPi * g.f_centre * delay[k]) * (ys[0][iu] * (1.0 - f) + ys[0][iu + 1] * f);
        }
        den = pattern_energy(delay, amp, g, w);
      } else {
        for (std::size_t k = 0; k < delay.size(); ++k) {
          cd row_sum = 0.0;
          for (std::size_t r = 0; r < n_rows; ++r) {
            const double tau_rk = delay[k] + s_rx[k] * dz_rows[r] - dt_bp_rows[r];
            const double u = (t0 + tau_rk - t_first) / dt;
            const auto iu = static_cast<std::int64_t>(std::floor(u));
            if (iu < 0 || iu >= n - 1) continue;
            const double f = u - static_cast<double>(iu);
            row_sum += std::polar(1.0, 2.0 * kPi * g.f_centre * tau_rk) * (ys[r][iu] * (1.0 - f) + ys[r][iu + 1] * f);
          }
          rake += std::conj(amp[k]) * row_sum;
        }
        tau_row.resize(delay.size());
        for (std::size_t r = 0; r < n_rows; ++r) {
          for (std::size_t k = 0; k < delay.size(); ++k) tau_row[k] = delay[k] + s_rx[k] * dz_rows[r] - dt_bp_rows[r];
          den += (sigma2_r[r] / sigma2) * pattern_energy(tau_row, amp, g, w);
        }
      }
      const double t = std::norm(rake) / std::max(den, 1e-12);
      best = std::max(best, t);
    }
    return best / sigma2 - l1;
  };

  std::vector<double> big(depths.size());
  for (std::size_t i = 0; i < depths.size(); ++i) big[i] = eval_depth(depths[i]);
  // The fringe envelope: the largest value in each run of fringe_points depths.
  const auto per = static_cast<std::size_t>(std::max<std::int64_t>(o.fringe_points, 1));
  const std::size_t cells = depths.size() / per;
  std::vector<double> at(cells);
  est.grid.resize(cells);
  est.envelope.resize(cells);
  for (std::size_t q = 0; q < cells; ++q) {
    std::size_t k = q * per;
    double mean = 0.0;
    for (std::size_t j = q * per; j < (q + 1) * per; ++j) {
      mean += depths[j];
      if (big[j] > big[k]) k = j;
    }
    est.grid[q] = mean / static_cast<double>(per);
    est.envelope[q] = big[k];
    at[q] = depths[k];
  }
  std::size_t b0 = 0;
  for (std::size_t q = 1; q < cells; ++q) {
    if (est.envelope[q] > est.envelope[b0]) b0 = q;
  }
  const double lobe = envelope_lobe(est.grid[b0], g, use_bot);
  double sigma = 0.0;
  std::vector<double> rivals;
  const std::size_t b = posterior(est.grid, est.envelope, o.ambiguity_drop, lobe, sigma, rivals);
  est.gain = est.envelope[b];
  multipath_pattern(at[b], t_det, g, o, delay, amp);
  double strongest = 0.0;
  for (std::size_t k = 0; k < amp.size(); ++k) {
    if (std::abs(amp[k]) >= 0.1) ++est.arrivals;
    if (k > 0) strongest = std::max(strongest, std::abs(amp[k]));
  }
  if (est.gain < o.min_gain) {
    est.reason = "single_arrival";
    return est;
  }
  const double ref_amp = use_bot ? strongest : (amp.size() >= 2 ? std::abs(amp[1]) : 0.0);
  if (amp.size() < 2 || ref_amp < o.surface_min_amplitude) {
    est.reason = "no_surface_path";
    return est;
  }
  const double cell = cells > 1 ? est.grid[1] - est.grid[0] : 0.0;
  est.valid = true;
  const double resolved_tau = std::max(
      std::isfinite(multipath_surface_delay(at[b], g)) ? multipath_surface_delay(at[b], g) : 0.0,
      use_bot && std::isfinite(multipath_bottom_delay(at[b], g)) ? multipath_bottom_delay(at[b], g) : 0.0);
  est.method = resolved_tau * g.bandwidth >= 4.0 ? "delay" : "ripple";
  const double flat_depth = at[b];
  if (g.rays) {
    est.depth = flat_depth;
    est.refraction_sigma = multipath_ray_sigma(*g.rays, flat_depth);
    est.ensemble = multipath_ray_ensemble(*g.rays, flat_depth);
  } else {
    multipath_refraction(flat_depth, g, o, est.depth, est.refraction_sigma);
  }
  const double msig = model_sigma(est.depth, g, o);
  est.sigma = std::sqrt(sigma * sigma + cell * cell / 12.0 + msig * msig + est.refraction_sigma * est.refraction_sigma);
  est.ambiguous = !rivals.empty();
  if (rivals.size() > 4) rivals.resize(4);
  est.alternatives = rivals;

  // F2 guard: when `min_delay_bandwidth` cut off depths [0, z_lo) and the fitted depth sits near that floor, check
  // whether a shallower depth in (0, z_lo) fits better or rivals it on a shallower fringe.
  const double d_step = depths.size() > 1 ? depths[1] - depths[0] : cell;
  if (d_step > 0.0 && depths.front() > d_step && est.grid[b] - depths.front() < 2.0 * lobe) {
    double best_sub = -std::numeric_limits<double>::infinity(), z_sub = depths.front();
    for (double z_try = 0.5 * d_step; z_try < depths.front() - 0.25 * d_step; z_try += d_step) {
      const double g_sub = eval_depth(z_try);
      if (g_sub > best_sub) {
        best_sub = g_sub;
        z_sub = z_try;
      }
    }
    const double sub_tol = std::max(o.ambiguity_drop, 0.02 * est.gain);
    const double min_sep = cell > 0.0 ? std::min(0.5 * lobe, 0.75 * cell) : 0.5 * lobe;
    if (std::isfinite(best_sub) && best_sub >= est.gain - sub_tol && flat_depth - z_sub > min_sep) {
      est.ambiguous = true;
      est.reason = "below_search_floor";
      est.sigma = std::hypot(est.sigma, est.depth);
    }
  }

  if (g.rays) {
    const double top = multipath_ray_z_hi(*g.rays);
    for (int i = 0; i < 257; ++i) {
      const double z = top * (i + 0.5) / 257.0;
      if (multipath_ray_paths(*g.rays, z) & 1) continue;
      if (!std::isfinite(est.shadow_lo)) est.shadow_lo = z;
      est.shadow_hi = z;
    }
    if (std::isfinite(est.shadow_lo)) {
      est.ambiguous = true;
      est.reason = "shadow";
    }
  }
  // Paths the pattern leaves out but the water may hold: the depth is then one explanation among others.
  if (g.water_depth > 0.0 && !o.bottom) {
    const double z_mid = 0.5 * (g.array_depth + g.projector_depth);
    const double grazing = std::atan2(2.0 * g.water_depth - z_mid - flat_depth, g.range) * 180.0 / kPi;
    if (grazing < o.bottom_grazing_limit_deg) {
      est.ambiguous = true;
      est.reason = "bottom_unmodelled";
    }
  } else if (g.water_depth > 0.0 && o.bottom && !g.rays) {
    MultipathOptions more = o;
    more.bottom_order = o.bottom_order + 1;
    std::vector<double> d2;
    std::vector<cd> a2;
    multipath_pattern(flat_depth, t_det, g, more, d2, a2);
    const auto legs = static_cast<std::size_t>(1 + 2 * more.bottom_order), had = static_cast<std::size_t>(1 + 2 * o.bottom_order);
    double left_out = 0.0;      // the strongest two-way arrival with a leg of order + 1 (legs come as d, s.., b..)
    for (std::size_t j = 0; j < legs; ++j) {
      for (std::size_t k = 0; k < legs; ++k) {
        const bool fresh = j == had / 2 + 1 || j == legs - 1 || k == had / 2 + 1 || k == legs - 1;
        if (fresh && d2[j * legs + k] <= o.window_s) left_out = std::max(left_out, std::abs(a2[j * legs + k]));
      }
    }
    if (left_out >= o.surface_min_amplitude) {
      est.ambiguous = true;
      est.reason = "bottom_order";
    }
  }
  if (o.withhold_flagged && !est.reason.empty()) {
    est.candidate = est.depth;
    est.valid = false;
    est.depth = est.sigma = kNaN;
    est.method = "none";
    est.grid.clear();
    est.envelope.clear();
  }
  return est;
}

}  // namespace

std::vector<cd> multipath_pulse_correlation(const Waveform& w, double f_centre, double bandwidth, double max_lag, double& corr_dt_out) {
  corr_dt_out = 0.0;
  if (!(w.duration > 0.0 && bandwidth > 0.0 && max_lag > 0.0)) return {};
  if (w.type == WaveformType::Arbitrary && (w.replica.size() < 2 || !(w.replica_sample_rate > 2.0 * std::max(w.f_start, w.f_stop)))) return {};
  struct Cache {
    WaveformType type = WaveformType::Cw;
    double f_start = 0.0, f_stop = 0.0, duration = 0.0, window_alpha = 0.0, replica_sr = 0.0;
    std::vector<float> replica;
    double f_centre = 0.0, bandwidth = 0.0, max_lag = 0.0, corr_dt = 0.0;
    std::vector<cd> corr;
  };
  thread_local Cache cache;
  if (!cache.corr.empty() && cache.type == w.type && cache.f_start == w.f_start && cache.f_stop == w.f_stop &&
      cache.duration == w.duration && cache.window_alpha == w.window_alpha && cache.replica_sr == w.replica_sample_rate &&
      cache.f_centre == f_centre && cache.bandwidth == bandwidth && cache.max_lag == max_lag && cache.replica == w.replica) {
    corr_dt_out = cache.corr_dt;
    return cache.corr;
  }
  const double fs_rep = std::max(16.0 * bandwidth, 256.0 / w.duration);
  corr_dt_out = 1.0 / fs_rep;
  const std::vector<std::complex<float>> h = dsp::make_replica(w, fs_rep, f_centre);
  if (h.size() < 2) return {};
  const std::size_t n_fft = dsp::good_fft_size(2 * h.size() + 1);
  std::vector<std::complex<float>> x(n_fft, {0.0F, 0.0F});
  std::copy(h.begin(), h.end(), x.begin());
  dsp::fft(x, false);
  for (auto& v : x) v = std::complex<float>(std::norm(v), 0.0F);
  dsp::fft(x, true);
  const double zero = static_cast<double>(x[0].real());
  if (!(zero > 0.0)) return {};
  const auto n_out = std::min<std::size_t>(h.size() + 1, static_cast<std::size_t>(std::ceil(max_lag * fs_rep)) + 2);
  std::vector<cd> out(n_out, cd(0.0, 0.0));
  out[0] = cd(1.0, 0.0);
  for (std::size_t m = 1; m < n_out && m < h.size(); ++m) {
    out[m] = cd(static_cast<double>(x[m].real()), static_cast<double>(x[m].imag())) / zero;
  }
  cache = {w.type, w.f_start, w.f_stop, w.duration, w.window_alpha, w.replica_sample_rate, w.replica, f_centre, bandwidth, max_lag, corr_dt_out, out};
  return out;
}

bool is_secondary_multipath_arrival(double r_i, double b_i, double snr_i, double r_j, double b_j, double snr_j, bool outside_water_j,
                                    double own_depth, double water_depth, double max_depth, int bounces, double bearing_gate,
                                    double range_slack) {
  if (outside_water_j || !(r_i > r_j + 1e-6) || !(r_j > 0.0)) return false;
  if (!(own_depth > 0.0) && !(water_depth > 0.0)) return false;
  if (std::isfinite(snr_i) && std::isfinite(snr_j) && snr_j < snr_i - 9.0) return false;
  const double z_cap = water_depth > 0.0 ? water_depth : std::max(max_depth, own_depth);
  const double lag_surf = own_depth > 0.0 && z_cap > 0.0 ? (std::sqrt(r_j * r_j + 4.0 * own_depth * z_cap) - r_j) : 0.0;
  const double bot_vert = water_depth > 0.0 ? 2.0 * static_cast<double>(std::max(bounces, 1)) * water_depth : 0.0;
  const double lag_bot = bot_vert > 0.0 ? (std::sqrt(r_j * r_j + bot_vert * bot_vert) - r_j) : 0.0;
  const double hard_cap = 2.0 * std::max(own_depth, water_depth);
  const double max_lag = std::min(hard_cap, std::max(lag_surf, lag_bot) + std::max(range_slack, 0.0));
  if (!(max_lag > 0.0) || r_i - r_j > max_lag) return false;
  const double gate = (std::isfinite(bearing_gate) && bearing_gate > 0.0 ? bearing_gate : kStanding.multipath_bearing) +
                      std::min(std::abs(std::tan(b_j)), 4.0) * (1.0 - r_j / std::max(r_i, 1.0));
  return std::abs(b_i - b_j) <= gate;
}

MultipathEstimate multipath_estimate(const cd* y, std::int64_t n, double t_first, double dt, std::int64_t n_noise, const MultipathGeometry& g,
                                     const MultipathOptions& o) {
  return multipath_estimate_rows({y}, {0.0}, {0.0}, n, t_first, dt, n_noise, g, o);
}

MultipathGeometry multipath_geometry(const PingRecord& record, const Vec3d& origin, double range, const MultipathOptions& o, double first_range,
                                     double extent) {
  const Waveform& w = record.transmit.waveform;
  const double f_lo = std::min(w.f_start, w.f_stop), f_hi = std::max(w.f_start, w.f_stop);
  MultipathGeometry g;
  g.range = range;
  if (std::isfinite(first_range) && std::isfinite(extent) && extent >= 0.0) {
    g.range = first_range + 0.5 * extent;
    g.slack = o.range_slack + 0.5 * extent;
  }
  g.array_depth = origin.z - o.surface_z;
  g.projector_depth = world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm).z - o.surface_z;
  g.sound_speed = record.environment.sound_speed;
  g.f_centre = 0.5 * (f_lo + f_hi);
  g.bandwidth = f_hi > f_lo ? f_hi - f_lo : 1.0 / w.duration;
  const double water = o.water_depth > 0.0 ? o.water_depth : record.environment.water_depth;
  g.water_depth = std::isfinite(water) && water > 0.0 ? water : 0.0;
  g.pulse_corr = multipath_pulse_correlation(w, g.f_centre, g.bandwidth, std::min(w.duration, 4.0 * o.window_s + 0.1), g.corr_dt);
  return g;
}

MultipathEstimate multipath_detection(const PingRecord& record, const Vec3d& origin, double bearing, double range, const MultipathOptions& o,
                                      double first_range, double extent, const std::vector<std::vector<std::int64_t>>& rows, Backend backend,
                                      int device, const MultipathProfile* profile, MultipathGeometry* used) {
  MultipathEstimate est;
  MultipathGeometry g = multipath_geometry(record, origin, range, o, first_range, extent);
  est.reason = "merged";
  if (!(g.array_depth > 0.0) || !(g.projector_depth > 0.0)) return est;
  if (o.rays && profile != nullptr && !profile->withhold.empty()) {   // the water is not known well enough to time a depth in
    est.reason = profile->withhold;
    if (used != nullptr) *used = g;
    return est;
  }
  if (o.rays) {
    MultipathProfile water;
    if (profile != nullptr && !profile->depth.empty()) {
      water = *profile;
      if (!water.sigma_far.empty()) {                  // a measured cast, this far along the path (environment.hpp sigma_at_range)
        water.sigma = sigma_at_range(water.sigma, water.sigma_far, water.cast_distance, water.decorrelation, g.range);
      }
    } else {                                           // nothing known: isovelocity at the vehicle's sound speed, the prior as its error
      water.depth = {0.0, 1.0};
      water.speed = {g.sound_speed, g.sound_speed};
      water.gradient_sigma = profile != nullptr && profile->gradient_sigma > 0.0 ? profile->gradient_sigma : o.gradient_sigma;
      water.rung = profile != nullptr && !profile->rung.empty() ? profile->rung : "prior";
    }
    g.rays = multipath_rays(water, g, o);
  }
  if (used != nullptr) *used = g;
  const std::vector<double> depths = multipath_depth_grid(g, o);
  if (depths.empty()) return g.rays ? multipath_estimate(nullptr, 0, 0.0, 0.0, 0, g, o) : est;   // rays: says which path is missing
  if (g.rays) {
    const MultipathEstimate early = multipath_estimate(nullptr, 0, 0.0, 0.0, 0, g, o);            // the band is too thin to hold a depth: no window is needed to say so
    if (early.reason == "unresolvable") return early;
  }
  double t_first = 0.0, dt = 0.0;
  std::int64_t n = 0, n_noise = 0;
  const bool use_bot = o.bottom && g.water_depth > 0.0;
  double spread = 0.0;
  for (double z : depths) {
    const double tau_s = multipath_surface_delay(z, g);
    if (std::isfinite(tau_s) && tau_s <= o.window_s) spread = std::max(spread, tau_s);
    if (use_bot) {
      const double tau_b = multipath_bottom_delay(z, g);
      if (std::isfinite(tau_b) && tau_b <= o.window_s) spread = std::max(spread, tau_b);
    }
  }
  multipath_window_times(g, o, spread, t_first, dt, n, n_noise);
  const Samples& s = record.samples;
  const double t_det = 2.0 * g.range / g.sound_speed;
  est.reason = "window";
  if (t_det + t_first < s.start_time ||
      t_det + t_first + dt * static_cast<double>(n - 1) > s.start_time + static_cast<double>(s.n_samples - 1) / s.sample_rate - record.transmit.waveform.duration) {
    return est;
  }
  if (rows.size() < 2) {
    const std::vector<cd> y = multipath_window(record, bearing, g.range, t_first, dt, n, {}, backend, device);
    return multipath_estimate(y.data(), n, t_first, dt, n_noise, g, o);
  }
  const MapGeometry mg_all = map_geometry(record, {bearing}, false);
  const Vec3d tx_w = world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm);
  const double d0 = norm(mg_all.origin + mg_all.dirs[0] * g.range - tx_w);
  std::vector<std::vector<cd>> row_windows(rows.size());
  std::vector<const cd*> ys(rows.size());
  std::vector<double> dz_rows(rows.size()), dt_bp_rows(rows.size());
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const PingRecord sub = row_record(record, rows[r]);
    const MapGeometry mg_r = map_geometry(sub, {bearing}, false);
    dz_rows[r] = mg_r.origin.z - origin.z;
    dt_bp_rows[r] = (norm(mg_r.origin + mg_r.dirs[0] * g.range - tx_w) - d0) / g.sound_speed;
    row_windows[r] = multipath_window(sub, bearing, g.range, t_first, dt, n, {}, backend, device);
    ys[r] = row_windows[r].data();
  }
  return multipath_estimate_rows(ys, dz_rows, dt_bp_rows, n, t_first, dt, n_noise, g, o);
}

MultipathFused multipath_fuse(double depth_mp, double sigma_mp, double depth_el, double sigma_el, const std::vector<double>& alternatives,
                              double consistency_sigma, double refraction_mp, double refraction_el) {
  MultipathFused out;
  double d = depth_el;
  for (std::size_t k = 0; k < alternatives.size(); ++k) {
    if (std::abs(alternatives[k] - depth_mp) < std::abs(d - depth_mp)) {
      d = alternatives[k];
      out.selected = static_cast<std::int64_t>(k) + 1;
    }
  }
  out.consistent = std::abs(d - depth_mp) <= consistency_sigma * std::hypot(sigma_mp, sigma_el);
  if (!out.consistent) {
    out.depth = depth_mp;
    out.sigma = sigma_mp;
    return out;
  }
  // Only what differs between the two is averaged down; the gradient's part is one error in both.
  const double floor = 1e-6;
  const double s1 = std::sqrt(std::max(sigma_mp * sigma_mp - refraction_mp * refraction_mp, floor * floor));
  const double s2 = std::sqrt(std::max(sigma_el * sigma_el - refraction_el * refraction_el, floor * floor));
  const double w1 = 1.0 / (s1 * s1), w2 = 1.0 / (s2 * s2);
  out.depth = (w1 * depth_mp + w2 * d) / (w1 + w2);
  const double common = (w1 * refraction_mp + w2 * refraction_el) / (w1 + w2);
  out.sigma = std::sqrt(1.0 / (w1 + w2) + common * common);
  return out;
}

void MultipathDepth::add(std::int64_t track, const MultipathEstimate& est, const MultipathGeometry& g) {
  if (est.grid.size() < 2) return;
  const double step = opt_.track_step;
  const auto n = static_cast<std::size_t>(std::ceil(opt_.max_depth / step));
  Sum& sum = sums_[track];
  if (sum.total.size() != n) sum.total.assign(n, 0.0);
  const double fade = opt_.track_memory_pings > 0.0 ? std::exp(-1.0 / opt_.track_memory_pings) : 1.0;
  const double cell = est.grid[1] - est.grid[0];
  std::vector<double> value(n, 0.0);
  if (cell > step) {
    // linear interpolation between the ping's cells; outside them: no better than one arrival
    std::size_t j = 0;
    for (std::size_t k = 0; k < n; ++k) {
      const double z = step * (static_cast<double>(k) + 0.5);
      if (z < est.grid.front() || z > est.grid.back()) continue;
      while (j + 2 < est.grid.size() && est.grid[j + 1] < z) ++j;
      const double f = (z - est.grid[j]) / (est.grid[j + 1] - est.grid[j]);
      value[k] = est.envelope[j] * (1.0 - f) + est.envelope[j + 1] * f;
    }
  } else {
    std::vector<double> low(n, -std::numeric_limits<double>::infinity());
    for (std::size_t q = 0; q < est.grid.size(); ++q) {
      const double k = std::floor(est.grid[q] / step);
      if (k < 0.0 || k >= static_cast<double>(n)) continue;
      low[static_cast<std::size_t>(k)] = std::max(low[static_cast<std::size_t>(k)], est.envelope[q]);
    }
    for (std::size_t k = 0; k < n; ++k) value[k] = std::isfinite(low[k]) ? low[k] : 0.0;
  }
  std::size_t b = 0;
  for (std::size_t k = 0; k < n; ++k) {
    sum.total[k] = fade * sum.total[k] + value[k];
    if (sum.total[k] > sum.total[b]) b = k;
  }
  ++sum.pings;
  sum.cell = std::max(sum.cell, cell);
  sum.last_ping = pings_;
  const double z = step * (static_cast<double>(b) + 0.5);
  sum.lobe = envelope_lobe(z, g);
  sum.geometry = g;
  sum.geometry.pulse_corr.clear();
}

MultipathEstimate MultipathDepth::track(std::int64_t id) const {
  MultipathEstimate est;
  est.reason = "single_arrival";
  const auto it = sums_.find(id);
  if (it == sums_.end() || it->second.pings == 0) return est;
  const Sum& sum = it->second;
  est.arrivals = sum.pings;
  std::vector<double> grid(sum.total.size());
  for (std::size_t k = 0; k < grid.size(); ++k) grid[k] = opt_.track_step * (static_cast<double>(k) + 0.5);
  double sigma = 0.0;
  std::vector<double> rivals;
  const std::size_t b = posterior(grid, sum.total, opt_.ambiguity_drop, sum.lobe, sigma, rivals);
  est.gain = sum.total[b];
  if (est.gain < opt_.track_min_gain) return est;
  est.reason.clear();
  est.valid = true;
  if (sum.geometry.rays) {
    est.depth = grid[b];
    est.refraction_sigma = multipath_ray_sigma(*sum.geometry.rays, grid[b]);
    est.ensemble = multipath_ray_ensemble(*sum.geometry.rays, grid[b]);
    est.profile_source = multipath_ray_profile(*sum.geometry.rays).rung;
  } else {
    multipath_refraction(grid[b], sum.geometry, opt_, est.depth, est.refraction_sigma);
  }
  const double msig = model_sigma(est.depth, sum.geometry, opt_);
  // half a cell of the track's grid, and the ping's own fringe cell (the envelope has no finer structure); the gradient's
  // part does not average down over pings
  est.sigma = std::sqrt(sigma * sigma + opt_.track_step * opt_.track_step / 4.0 + sum.cell * sum.cell / 12.0 + msig * msig +
                        est.refraction_sigma * est.refraction_sigma);
  est.ambiguous = !rivals.empty();
  if (rivals.size() > 4) rivals.resize(4);
  est.alternatives = rivals;
  est.method = "track";
  return est;
}

MultipathReport MultipathDepth::process(const PingRecord& record, const Vec3d& origin, const std::vector<MultipathHit>& hits,
                                        const std::vector<MultipathTrack>& tracks, const std::vector<std::vector<std::int64_t>>& rows,
                                        Backend backend, int device, double bearing_gate) {
  const auto t_start = std::chrono::steady_clock::now();
  MultipathReport out;
  out.detections.assign(hits.size(), "");
  out.tracks.assign(tracks.size(), "");
  ++pings_;
  // The strongest detections, at most max_detections of them.
  std::vector<std::size_t> order;
  for (std::size_t i = 0; i < hits.size(); ++i) {
    if (hits[i].snr_db >= opt_.min_snr_db) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return hits[a].snr_db > hits[b].snr_db; });
  if (static_cast<std::int64_t>(order.size()) > opt_.max_detections) order.resize(static_cast<std::size_t>(std::max<std::int64_t>(opt_.max_detections, 0)));
  double gate = bearing_gate;
  if (!(std::isfinite(gate) && gate > 0.0) && !hits.empty()) {
    const SonarFacts facts = sonar_facts(record, row_tolerance(record, kDerive), 3);
    gate = std::max(kStanding.multipath_bearing, kMultipathSigmas * (facts.beamwidth / kBeamwidthsPerSigma));
  }
  const double own_depth = std::max({0.0, origin.z - opt_.surface_z, world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm).z - opt_.surface_z});
  const double water = opt_.water_depth > 0.0 ? opt_.water_depth : record.environment.water_depth;
  const double water_mp = std::isfinite(water) && water > 0.0 ? water : 0.0;
  const double max_mp_depth = water_mp > 0.0 ? water_mp : opt_.max_depth;
  const int mp_bounces = water_mp > 0.0 && opt_.bottom ? std::max(1, static_cast<int>(opt_.bottom_order)) : 1;
  const double slack = 2.0 * std::max(opt_.range_slack, 4.0);
  std::vector<MultipathEstimate> ests(hits.size());
  std::vector<char> done(hits.size(), 0);
  std::vector<MultipathGeometry> used(hits.size());
  auto fused = [&](std::ostringstream& s, const MultipathEstimate& e, bool has, double depth, double depth_sigma, double depth_refraction,
                   const std::vector<double>& alts, bool select) {
    if (!e.valid || !has || !(depth_sigma > 0.0)) return;
    const MultipathFused f = multipath_fuse(e.depth, e.sigma, depth, depth_sigma, alts, opt_.consistency_sigma, e.refraction_sigma, depth_refraction);
    s << ", \"depth_fused_m\": " << f.depth << ", \"depth_fused_sigma_m\": " << f.sigma << ", \"depth_consistent\": " << (f.consistent ? "true" : "false");
    if (select && !alts.empty()) s << ", \"elevation_selected\": " << f.selected;
  };
  auto members = [&](std::ostringstream& s, const MultipathEstimate& e, bool is_track) {
    s << "\"depth_multipath_m\": ";
    num(s, e.valid ? e.depth : kNaN);
    if (e.valid) {
      s << ", \"depth_multipath_sigma_m\": " << e.sigma << ", \"depth_multipath_refraction_sigma_m\": " << e.refraction_sigma << (is_track ? ", \"multipath_pings\": " : ", \"multipath_arrivals\": ") << e.arrivals
        << ", \"multipath_method\": \"" << e.method << "\"";
      if (e.ambiguous) {
        s << ", \"multipath_ambiguous\": true, \"multipath_alternatives_m\": [";
        for (std::size_t k = 0; k < e.alternatives.size(); ++k) s << (k ? ", " : "") << e.alternatives[k];
        s << "]";
      }
      if (!e.reason.empty()) s << ", \"multipath_note\": \"" << e.reason << "\"";
      if (!e.ensemble.empty()) {
        // The same delay through every member of the profile ensemble: where the depth may lie.
        double lo = e.depth, hi = e.depth;
        bool all = true;
        for (double z : e.ensemble) {
          all = all && std::isfinite(z);
          if (std::isfinite(z)) {
            lo = std::min(lo, z);
            hi = std::max(hi, z);
          }
        }
        s << ", \"depth_multipath_ensemble_m\": [" << lo << ", " << hi << "]";
        if (!all) s << ", \"depth_multipath_ensemble_complete\": false";   // a member has no such path
      }
    } else {
      s << ", \"multipath_reason\": \"" << e.reason << "\"";
      if (std::isfinite(e.candidate)) s << ", \"multipath_candidate_m\": " << e.candidate;
      if (is_track) s << ", \"multipath_pings\": " << e.arrivals;
    }
    if (!e.profile_source.empty()) s << ", \"multipath_profile_source\": \"" << e.profile_source << "\"";
    if (std::isfinite(e.searched_lo)) s << ", \"multipath_searched_m\": [" << e.searched_lo << ", " << e.searched_hi << "]";
    if (std::isfinite(e.shadow_lo)) s << ", \"multipath_shadow_m\": [" << e.shadow_lo << ", " << e.shadow_hi << "]";
    s << ", \"multipath_gain\": ";
    num(s, e.gain);
  };
  for (std::size_t i : order) {
    const MultipathHit& h = hits[i];
    const double r_i = std::isfinite(h.first_range) ? h.first_range : h.range;
    bool secondary = false;
    for (std::size_t j = 0; j < hits.size(); ++j) {
      if (j == i) continue;
      const double r_j = std::isfinite(hits[j].first_range) ? hits[j].first_range : hits[j].range;
      if (is_secondary_multipath_arrival(r_i, h.bearing, h.snr_db, r_j, hits[j].bearing, hits[j].snr_db, hits[j].outside_water,
                                         own_depth, water_mp, max_mp_depth, mp_bounces, gate, slack)) {
        secondary = true;
        break;
      }
    }
    if (secondary) {
      ests[i].reason = "secondary_arrival";
    } else {
      ests[i] = multipath_detection(record, origin, h.bearing, h.range, opt_, h.first_range, h.extent, rows, backend, device, &profile_, &used[i]);
    }
    done[i] = 1;
    std::ostringstream s;
    s << std::setprecision(10);
    members(s, ests[i], false);
    fused(s, ests[i], h.has_depth, h.depth, h.depth_sigma, h.depth_refraction_sigma, h.depth_alternatives, true);
    out.detections[i] = s.str();
  }
  // Each track takes the nearest examined detection inside its gate; its envelope goes into the track's sum.
  for (std::size_t q = 0; q < tracks.size(); ++q) {
    const MultipathTrack& t = tracks[q];
    double best = opt_.track_gate;
    std::int64_t pick = -1;
    for (std::size_t i = 0; i < hits.size(); ++i) {
      if (!done[i]) continue;
      const double d = std::hypot(hits[i].x - t.x, hits[i].y - t.y);
      if (d <= best) {
        best = d;
        pick = static_cast<std::int64_t>(i);
      }
    }
    if (pick >= 0) {
      const auto u = static_cast<std::size_t>(pick);
      add(t.id, ests[u], used[u]);
    }
    const auto it = sums_.find(t.id);
    if (it != sums_.end()) it->second.last_ping = pings_;
    const MultipathEstimate e = track(t.id);
    std::ostringstream s;
    s << std::setprecision(10);
    members(s, e, true);
    fused(s, e, t.has_depth, t.depth, t.depth_sigma, 0.0, {}, false);
    out.tracks[q] = s.str();
  }
  // Sums of tracks that have not been reported for a while are dropped.
  for (auto it = sums_.begin(); it != sums_.end();) {
    if (pings_ - it->second.last_ping > 20) it = sums_.erase(it); else ++it;
  }
  out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  return out;
}

}  // namespace sonar::live
