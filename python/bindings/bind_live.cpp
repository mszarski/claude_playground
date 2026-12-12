#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "sonar/live/board_merge.hpp"
#include "sonar/live/chain.hpp"
#include "sonar/live/decimate.hpp"
#include "sonar/live/doppler_batched.hpp"
#include "sonar/live/environment.hpp"
#include "sonar/live/environment_section.hpp"
#include "sonar/live/imaging_profile.hpp"
#include "sonar/live/live_metal.hpp"
#include "sonar/live/elevation.hpp"
#include "sonar/live/option_value.hpp"
#include "sonar/live/options.hpp"
#include "sonar/live/range_map.hpp"
#include "sonar/live/sbl_kernel.hpp"
#include "sonar/live/sync.hpp"
#include "sonar/live/udp_source.hpp"

#if SONAR_HAVE_CUDA
namespace sonar::live {
DeviceTensorView device_maps_fine_dlpack(const std::shared_ptr<SweepBankDeviceMaps>& dm);
}  // namespace sonar::live
#endif

namespace py = pybind11;
using namespace sonar;  // NOLINT(google-build-using-namespace)

namespace {

// --- the opt-in chain taps (docs/tasks/VISUALIZATION.md section 15): the same members as python/gpusonar/detect.py
// TRACKER_TAP and classify.py CLASS_EVIDENCE --------------------------------------------------------------------------
py::object finite_or_none(double v) { return std::isfinite(v) ? py::object(py::float_(v)) : py::object(py::none()); }

py::dict tap_track_dict(const live::TrackerTapTrack& t) {
  py::dict d;
  d["id"] = t.id;
  d["state"] = std::vector<double>(t.state, t.state + 4);
  d["cov"] = std::vector<double>(t.cov, t.cov + 16);
  d["hits"] = t.hits;
  d["misses"] = t.misses;
  d["confirmed"] = t.confirmed;
  d["time"] = t.time;
  return d;
}

py::dict tracker_tap_dict(const live::TrackerTap& tap, const live::TrackerOptions& o) {
  py::dict d;
  d["time_s"] = tap.time;
  d["gate"] = o.gate;
  d["association"] = live::association_name(o.association);
  py::list before, pairs, took, missed, dropped, born, now, after;
  for (const auto& b : tap.before) {
    py::dict x;
    x["id"] = b.id;
    x["hits"] = b.hits;
    x["misses"] = b.misses;
    x["confirmed"] = b.confirmed;
    before.append(x);
  }
  for (const auto& q : tap.pairs) {
    py::dict x;
    x["track"] = q.track;
    x["detection"] = q.detection;
    x["d2"] = q.d2;
    x["cost"] = finite_or_none(q.cost);
    x["gated"] = q.gated;
    x["nearest"] = q.nearest;
    x["x"] = std::vector<double>{q.x, q.y};
    x["s"] = std::vector<double>{q.sxx, q.sxy, q.syy};
    if (o.range_rate == live::RangeRate::UpdateAndGate) x["rate_d2"] = finite_or_none(q.rate_d2);   // D5
    pairs.append(x);
  }
  for (const auto& [t, j] : tap.took) {
    py::dict x;
    x["track"] = t;
    x["detection"] = j;
    took.append(x);
  }
  for (auto id : tap.missed) missed.append(id);
  for (const auto& t : tap.dropped) {
    py::dict x = tap_track_dict(t);
    x["reason"] = "missed " + std::to_string(t.misses) + " pings in a row > max_misses " + std::to_string(o.max_misses);
    dropped.append(x);
  }
  for (const auto& [t, j] : tap.born) {
    py::dict x;
    x["track"] = t;
    x["detection"] = j;
    born.append(x);
  }
  for (auto id : tap.confirmed_now) now.append(id);
  for (const auto& t : tap.after) after.append(tap_track_dict(t));
  d["before"] = before;
  d["pairs"] = pairs;
  d["took"] = took;
  d["missed"] = missed;
  d["dropped"] = dropped;
  d["born"] = born;
  d["confirmed_now"] = now;
  d["after"] = after;
  if (o.range_rate != live::RangeRate::Off) {   // D5: only with the rate on, so the tap is as before with it off
    d["range_rate"] = live::range_rate_name(o.range_rate);
    py::list rate;
    for (const auto& r : tap.rate) {
      py::dict x;
      x["track"] = r.track;
      x["detection"] = r.detection;
      x["z"] = r.z;
      x["predicted"] = r.predicted;
      x["innovation"] = r.innovation;
      x["s"] = r.s;
      x["sigma"] = r.sigma;
      rate.append(x);
    }
    d["rate"] = rate;
  }
  return d;
}

py::list evidence_list(const std::vector<live::ClassEvidence>& ev) {
  py::list out;
  for (const auto& e : ev) {
    py::dict x;
    x["id"] = e.id;
    x["rows"] = e.rows;
    x["fitted"] = e.fitted;
    x["speed"] = e.speed;
    x["speed_sigma"] = e.speed_sigma;
    x["need"] = e.need;
    x["seen"] = e.seen;
    x["fit_rms"] = e.fit_rms;
    x["limit"] = finite_or_none(e.limit);
    x["steady"] = e.steady;
    x["extent_cells"] = finite_or_none(e.extent_cells);
    x["rule"] = e.rule;
    x["kind"] = e.kind;
    x["later"] = e.later;
    if (e.has_rate) {   // D5: only with the rate on (classify.py the same)
      x["rate_updates"] = e.rate_updates;
      x["filter_speed"] = finite_or_none(e.filter_speed);
      x["filter_chi2"] = finite_or_none(e.filter_chi2);
    }
    out.append(x);
  }
  return out;
}

py::dict track_dict(const live::Track& t) {
  py::dict d;
  d["id"] = t.id;
  d["state"] = std::vector<double>(t.state, t.state + 4);
  d["hits"] = t.hits;
  d["misses"] = t.misses;
  d["confirmed"] = t.confirmed;
  py::list h;
  for (const auto& p : t.history) h.append(py::make_tuple(p.time, p.x, p.y));
  d["history"] = h;
  py::list m;   // the measured position of each history row, NaN on a miss (detect.py Track.measured; D-157)
  for (const auto& p : t.history) m.append(py::make_tuple(p.mx, p.my));
  d["measured"] = m;
  py::list pings;   // the ping (transmit) time of each history row (detect.py Track.pings; sonar-054)
  for (const auto& p : t.history) pings.append(p.ping);
  d["pings"] = pings;
  d["snr"] = t.snr;
  d["cells"] = t.cells;
  d["time"] = t.time;
  d["cov"] = std::vector<double>(t.cov, t.cov + 16);
  d["rate_updates"] = t.rate_updates;   // D5
  return d;
}

py::dict doa_dict(const live::DoaResult& r) {
  py::dict d;
  d["spectrum"] = py::array_t<float>(static_cast<py::ssize_t>(r.spectrum.size()), r.spectrum.data());
  py::list peaks;
  for (const auto& p : r.peaks) peaks.append(py::make_tuple(p.bearing, p.power, p.snr_db));
  d["peaks"] = peaks;
  d["noise"] = r.noise;
  d["iterations"] = r.iterations;
  d["fallback"] = r.fallback;      // more channels than the SBL kernels take: solved by the host reference
  return d;
}

live::DoaOptions doa_options(int max_iterations, double tolerance, int max_sources, double dynamic_range_db, double min_snr_db,
                             Backend backend = Backend::Host, bool kernels = true) {
  live::DoaOptions o;
  o.backend = backend;
  o.kernels = kernels;
  o.max_iterations = max_iterations;
  o.tolerance = tolerance;
  o.max_sources = max_sources;
  o.dynamic_range_db = dynamic_range_db;
  o.min_snr_db = min_snr_db;
  return o;
}


// --- stage 2: options from dicts (decimation, reference, water depth, sound-speed ladder) --------

// An options dict that remembers every key looked up in it, so that a key nothing looked up (a misspelt one, which
// would otherwise leave its setting at the default without a word) can be refused by name: the keys taken are
// exactly the keys read (sonar-6hf). Made from a py::dict where one is passed, so the helpers below take either.
class Keys {
 public:
  Keys(const py::dict& d) : d_(d) {}  // NOLINT(google-explicit-constructor): every helper is called with a plain dict too
  bool contains(const char* k) const {
    read_.emplace_back(k);
    return d_.contains(k);
  }
  py::object operator[](const char* k) const {
    read_.emplace_back(k);
    return d_[k];
  }
  // Throws ValueError naming the first key of the dict nothing has looked up, and the nearest key that was.
  void refuse_unread(const std::string& where) const {
    for (const auto& item : d_) {
      const std::string key = py::str(item.first).cast<std::string>();
      if (std::find(read_.begin(), read_.end(), key) != read_.end()) continue;
      const std::string nearest = live::nearest_key(key, read_);   // within max(3, len / 3) edits (option_value.hpp)
      throw py::value_error(where + key + ": unknown key" + (nearest.empty() ? std::string(" (no key read here is near it)") : "; did you mean '" + nearest + "'?"));
    }
  }

 private:
  py::dict d_;
  mutable std::vector<std::string> read_;
};

void number(const Keys& d, const char* k, double& v) {
  if (d.contains(k) && !d[k].is_none()) v = d[k].cast<double>();
}

// The flat doppler_* keys of gpusonar.live.cpp_chain_options (doppler.hpp; D4); a key left out keeps the default.
live::DopplerOptions doppler_options(const Keys& d) {
  live::DopplerOptions o;
  if (d.contains("doppler_mode")) o.mode = live::parse_doppler_mode(d["doppler_mode"].cast<std::string>());
  number(d, "doppler_max_range_rate_m_s", o.max_range_rate);
  number(d, "doppler_step_m_s", o.step);
  if (d.contains("doppler_hypotheses") && !d["doppler_hypotheses"].is_none()) o.hypotheses = d["doppler_hypotheses"].cast<std::int64_t>();
  number(d, "doppler_unknown_ownship_m_s", o.unknown_ownship);
  number(d, "doppler_threshold_db", o.threshold_db);
  if (d.contains("doppler_combine")) o.combine = live::parse_doppler_combine(d["doppler_combine"].cast<std::string>());
  if (d.contains("doppler_batched")) o.batched = live::parse_doppler_batched(d["doppler_batched"].cast<std::string>());
  if (d.contains("doppler_batch") && !d["doppler_batch"].is_none()) o.batch = d["doppler_batch"].cast<std::int64_t>();
  if (d.contains("doppler_tone")) {
    const std::string t = d["doppler_tone"].cast<std::string>();
    if (t != "off" && t != "bank") throw std::invalid_argument("doppler_tone '" + t + "': one of off, bank");
    o.tone.enabled = t == "bank";
  }
  number(d, "doppler_tone_frequency_hz", o.tone.frequency);
  number(d, "doppler_tone_start_s", o.tone.start);
  number(d, "doppler_tone_duration_s", o.tone.duration);
  number(d, "doppler_tone_window_alpha", o.tone.window_alpha);
  number(d, "doppler_tone_max_range_rate_m_s", o.tone.max_range_rate);
  number(d, "doppler_tone_step_m_s", o.tone.step);
  number(d, "doppler_tone_hop", o.tone.hop);
  number(d, "doppler_tone_notch_m_s", o.tone.notch);
  number(d, "doppler_tone_notch_cells", o.tone.notch_cells);
  if (d.contains("doppler_tone_guard") && !d["doppler_tone_guard"].is_none()) o.tone.guard = d["doppler_tone_guard"].cast<std::int64_t>();
  if (d.contains("doppler_tone_train") && !d["doppler_tone_train"].is_none()) o.tone.train = d["doppler_tone_train"].cast<std::int64_t>();
  number(d, "doppler_tone_false_alarms_per_ping", o.tone.false_alarms_per_ping);
  number(d, "doppler_tone_gate_range_m", o.tone.gate_range);
  if (d.contains("doppler_tone_gate_bearing_deg") && !d["doppler_tone_gate_bearing_deg"].is_none()) {
    o.tone.gate_bearing = d["doppler_tone_gate_bearing_deg"].cast<double>() * 3.14159265358979323846 / 180.0;
  }
  number(d, "doppler_tone_range_sigma_m", o.tone.range_sigma);
  number(d, "doppler_tone_sidelobe_db", o.tone.sidelobe_db);
  number(d, "doppler_tone_leak_margin_db", o.tone.leak_margin_db);
  number(d, "doppler_tone_lobe_floor_db", o.tone.lobe_floor_db);
  if (d.contains("doppler_tone_lobe_notch")) o.tone.lobe_notch = live::parse_tone_lobe_notch(d["doppler_tone_lobe_notch"].cast<std::string>());
  if (d.contains("doppler_tone_ridge_veto_db") && !d["doppler_tone_ridge_veto_db"].is_none()) {
    if (py::isinstance<py::bool_>(d["doppler_tone_ridge_veto_db"])) {
      if (d["doppler_tone_ridge_veto_db"].cast<bool>()) throw std::invalid_argument("doppler_tone_ridge_veto_db: a finite number of dB, 0 (or False) or more");
      o.tone.ridge_veto_db = 0.0;
    } else {
      o.tone.ridge_veto_db = d["doppler_tone_ridge_veto_db"].cast<double>();
    }
    if (!(o.tone.ridge_veto_db >= 0.0) || !std::isfinite(o.tone.ridge_veto_db)) {
      throw std::invalid_argument("doppler_tone_ridge_veto_db: a finite number of dB, 0 or more");
    }
  }
  if (d.contains("doppler_sidelobe_veto_db") && !d["doppler_sidelobe_veto_db"].is_none()) {
    if (py::isinstance<py::bool_>(d["doppler_sidelobe_veto_db"])) {
      if (d["doppler_sidelobe_veto_db"].cast<bool>()) throw std::invalid_argument("doppler_sidelobe_veto_db: a finite number of dB, 0 (or False) or more");
      o.sidelobe_veto_db = 0.0;
    } else {
      o.sidelobe_veto_db = d["doppler_sidelobe_veto_db"].cast<double>();
    }
    if (!(o.sidelobe_veto_db >= 0.0) || !std::isfinite(o.sidelobe_veto_db)) {
      throw std::invalid_argument("doppler_sidelobe_veto_db: a finite number of dB, 0 or more");
    }
  }
  if (d.contains("doppler_report")) o.report = d["doppler_report"].cast<bool>();
  return o;
}

// The tone plan's grating-lobe notch (doppler.hpp step 4b) into a binding dict.
void lobe_fields(py::dict& out, const live::TonePlan& p) {
  out["lobe_notch"] = std::string(live::tone_lobe_notch_name(p.lobe_notch));
  out["pitch"] = p.pitch;
  py::list lobes;
  for (const live::ToneLobe& g : p.lobes) {
    py::dict e;
    e["beam"] = g.beam;
    e["direction"] = g.direction;
    e["ownship"] = g.ownship;
    e["notch"] = g.notch;
    e["endfire"] = g.endfire;
    e["response_db"] = g.response_db;
    lobes.append(e);
  }
  out["lobes"] = lobes;
  out["lobe_hidden"] = p.lobe_hidden;
  out["lobe_beams"] = p.lobe_beams;
}

live::DecimateOptions decimate_options(const Keys& d) {
  live::DecimateOptions o;
  o.enabled = true;
  number(d, "f_low", o.f_low);
  number(d, "f_high", o.f_high);
  number(d, "band_margin", o.band_margin);
  number(d, "output_rate", o.output_rate);
  number(d, "oversample", o.oversample);
  number(d, "ripple_db", o.ripple_db);
  number(d, "stopband_db", o.stopband_db);
  if (d.contains("taps") && !d["taps"].is_none()) o.taps = d["taps"].cast<std::int64_t>();
  number(d, "blank_until_s", o.blank_until_s);
  number(d, "blank_taper_s", o.blank_taper_s);
  return o;
}

live::Reference reference_options(const Keys& r) {
  live::Reference o;
  o.f_start = r["f_start"].cast<double>();
  o.f_stop = r["f_stop"].cast<double>();
  o.duration = r["duration"].cast<double>();
  o.lead = r["lead"].cast<double>();
  o.tail = r["tail"].cast<double>();
  if (r.contains("dedicated")) o.dedicated = r["dedicated"].cast<bool>();
  if (r.contains("min_quality") && !r["min_quality"].is_none()) o.min_quality = r["min_quality"].cast<double>();
  number(r, "search_time", o.search_time);
  number(r, "tolerance_us", o.tolerance_us);
  number(r, "clip_level", o.clip_level);
  return o;
}

live::WaterDepthOptions water_options(const Keys& d) {
  live::WaterDepthOptions o;
  if (d.contains("from_altitude")) o.from_altitude = d["from_altitude"].cast<bool>();
  // `source` as a deployment file's nav.water_depth says it (live.py WATER_DEPTH_DEFAULTS): "altitude" is from_altitude.
  if (d.contains("source") && !d["source"].is_none()) {
    const std::string s = d["source"].cast<std::string>();
    if (s != "altitude" && s != "datagram") throw py::value_error("water_depth.source: altitude or datagram, got '" + s + "'");
    if (d.contains("from_altitude") && o.from_altitude != (s == "altitude"))
      throw py::value_error("water_depth: source '" + s + "' and from_altitude disagree");
    o.from_altitude = s == "altitude";
  }
  number(d, "dvl_offset_m", o.dvl_offset_m);
  number(d, "altitude_sigma_m", o.altitude_sigma_m);
  number(d, "depth_sigma_m", o.depth_sigma_m);
  number(d, "hold_s", o.hold_s);
  number(d, "hold_sigma_m_per_s", o.hold_sigma_m_per_s);
  number(d, "hold_sigma_m_per_m", o.hold_sigma_m_per_m);
  number(d, "max_altitude_m", o.max_altitude_m);
  return o;
}

// A binding's options dict read whole, then refused if it holds a key nothing read, as LiveChainCpp does (sonar-1rf).
template <class Read>
auto read_dict(const py::object& d, const std::string& where, Read read) {
  const Keys k(d.cast<py::dict>());
  auto o = read(k);
  k.refuse_unread(where);
  return o;
}

live::DecimateOptions decimate_dict(const py::object& d, const std::string& where) { return read_dict(d, where + "decimate.", decimate_options); }

// The reference as a sonar file describes it: `mode`, `level` and `channels` (the burst as the simulator sends it and
// sync.py finds its channels) are taken without being read here.
live::Reference reference_dict(const py::object& d, const std::string& where) {
  return read_dict(d, where + "reference.", [](const Keys& r) {
    for (const char* k : {"mode", "level", "channels"}) r.contains(k);
    return reference_options(r);
  });
}

live::NavOptions nav_options(const Keys& d, const std::string& where) {
  live::NavOptions o;
  if (d.contains("water_depth") && !d["water_depth"].is_none()) o.water_depth = read_dict(d["water_depth"], where + "water_depth.", water_options);
  number(d, "keep_s", o.keep_s);
  number(d, "surface_z", o.surface_z);
  number(d, "profile_step_m", o.profile_step_m);
  number(d, "history_margin_s", o.history_margin_s);
  if (d.contains("estimate_rates") && !d["estimate_rates"].is_none()) {
    if (!py::isinstance<py::bool_>(d["estimate_rates"])) throw std::invalid_argument("nav.estimate_rates: true or false");
    o.estimate_rates = d["estimate_rates"].cast<bool>();
  }
  // The array from the navigation unit (sonar-3rv): lever_arm_m (m, the unit's body axes), mount_rpy_deg (degrees).
  for (const char* key : {"lever_arm_m", "mount_rpy_deg"}) {
    if (!d.contains(key) || d[key].is_none()) continue;
    const auto q = d[key].cast<std::vector<double>>();
    if (q.size() != 3 || !std::isfinite(q[0]) || !std::isfinite(q[1]) || !std::isfinite(q[2]))
      throw std::invalid_argument(std::string("nav.") + key + ": three finite numbers");
    const double f = std::string(key) == "lever_arm_m" ? 1.0 : 3.14159265358979323846 / 180.0;
    (std::string(key) == "lever_arm_m" ? o.lever_arm : o.mount_rpy) = Vec3d{q[0] * f, q[1] * f, q[2] * f};
  }
  return o;
}

live::ProfileOptions profile_options(const Keys& d) {
  live::ProfileOptions o;
  o.enabled = true;
  if (d.contains("ladder")) o.ladder = d["ladder"].cast<std::vector<std::string>>();
  number(d, "bin_m", o.bin_m);
  number(d, "sample_sigma", o.sample_sigma);
  number(d, "age_sigma_per_hour", o.age_sigma_per_hour);
  number(d, "distance_sigma_per_km", o.distance_sigma_per_km);
  number(d, "max_age_s", o.max_age_s);
  number(d, "max_distance_m", o.max_distance_m);
  number(d, "min_span_m", o.min_span_m);
  number(d, "extrapolation_sigma_per_s", o.extrapolation_sigma_per_s);
  if (d.contains("cast_anchor_local")) o.cast_anchor_local = d["cast_anchor_local"].cast<bool>();
  number(d, "cast_anchor_decay_m", o.cast_anchor_decay_m);
  number(d, "supplied_sigma", o.supplied_sigma);
  if (d.contains("supplied_sigma_profile") && !d["supplied_sigma_profile"].is_none()) {
    o.supplied_sigma_profile = d["supplied_sigma_profile"].cast<std::vector<double>>();
  }
  if (d.contains("supplied_anchor_local")) o.supplied_anchor_local = d["supplied_anchor_local"].cast<bool>();
  number(d, "supplied_anchor_decay_m", o.supplied_anchor_decay_m);
  number(d, "supplied_sample_sigma", o.supplied_sample_sigma);
  if (d.contains("supplied_source") && !d["supplied_source"].is_none()) o.supplied_source = d["supplied_source"].cast<std::string>();
  if (d.contains("supplied_climatology_sigma") && !d["supplied_climatology_sigma"].is_none()) {
    o.supplied_climatology_sigma = d["supplied_climatology_sigma"].cast<std::vector<double>>();
  }
  number(d, "supplied_min_climatology_sigma", o.supplied_min_climatology_sigma);
  if (d.contains("supplied_cast_position") && !d["supplied_cast_position"].is_none()) {
    o.supplied_cast_position = d["supplied_cast_position"].cast<std::vector<double>>();
  }
  number(d, "supplied_cast_time", o.supplied_cast_time);
  number(d, "supplied_decorrelation_m", o.supplied_decorrelation_m);
  if (d.contains("supplied_svs_check")) o.supplied_svs_check = d["supplied_svs_check"].cast<bool>();
  number(d, "supplied_svs_flag_sigmas", o.supplied_svs_flag_sigmas);
  number(d, "supplied_svs_fallback_sigmas", o.supplied_svs_fallback_sigmas);
  number(d, "family_gradient", o.family_gradient);
  number(d, "layer_depth", o.layer_depth);
  number(d, "thermocline_gradient", o.thermocline_gradient);
  number(d, "thermocline_thickness", o.thermocline_thickness);
  number(d, "family_sigma", o.family_sigma);
  if (d.contains("ensemble")) o.ensemble = d["ensemble"].cast<bool>();
  if (d.contains("ensemble_gradients")) o.ensemble_gradients = d["ensemble_gradients"].cast<std::vector<double>>();
  if (d.contains("ensemble_extents")) o.ensemble_extents = d["ensemble_extents"].cast<std::vector<double>>();
  if (d.contains("ensemble_sigma_members")) o.ensemble_sigma_members = d["ensemble_sigma_members"].cast<bool>();
  if (d.contains("file") && !d["file"].is_none()) o.file = d["file"].cast<std::string>();
  if (d.contains("cast") && !d["cast"].is_none()) o.cast = d["cast"].cast<std::string>();
  if (d.contains("family") && !d["family"].is_none()) o.family = d["family"].cast<std::string>();
  return o;
}

py::dict sync_dict(const live::SyncResult& r) {
  py::dict d;
  d["ok"] = r.ok;
  d["offset"] = r.offset;
  d["drift_ppm"] = r.drift_ppm;
  d["residual"] = r.residual;
  d["quality"] = r.quality;
  d["tolerance"] = r.tolerance;
  d["flagged"] = r.flagged;
  return d;
}

py::dict plan_dict(const live::DecimatePlan& p) {
  py::dict d;
  d["factor"] = p.factor;
  d["input_rate"] = p.input_rate;
  d["output_rate"] = p.output_rate;
  d["carrier"] = p.carrier;
  d["passband"] = p.passband;
  d["stopband"] = p.stopband;
  d["taps"] = p.taps;
  d["delay_s"] = p.delay_s();
  return d;
}

py::dict ladder_dict(const live::LadderProfile& p) {
  py::dict d;
  d["rung"] = p.rung;
  d["depth"] = p.depth;
  d["speed"] = p.speed;
  d["sigma"] = p.sigma;
  d["bins"] = p.bins;
  d["span_lo"] = p.span_lo;
  d["span_hi"] = p.span_hi;
  d["gradient_sigma"] = p.gradient_sigma;
  d["nonlinear"] = p.nonlinear;
  d["sigma_far"] = p.sigma_far;
  d["cast_distance"] = p.cast_distance;
  d["decorrelation"] = p.decorrelation;
  d["check"] = p.check;
  d["misfit"] = p.misfit;
  d["misfit_sigma"] = p.misfit_sigma;
  d["source"] = p.source;
  d["anchored"] = p.anchored;
  return d;
}

}  // namespace

void bind_live(py::module_& m) {
  m.def("live_decimate_plan",
        [](const PingRecord& record, const py::dict& options) { return plan_dict(live::plan_decimation(record, decimate_dict(options, "live_decimate_plan: "))); },
        py::arg("record"), py::arg("options") = py::dict(),
        "The filter and factor the decimate-first stage uses for a record (decimate.hpp).");
  m.def(
      "live_decimate_record",
      [](PingRecord& record, const py::dict& options, const py::object& reference) {
        const live::DecimateOptions o = decimate_dict(options, "live_decimate_record: ");
        live::SyncResult r;
        if (reference.is_none()) {
          py::gil_scoped_release release;
          r = live::decimate_record(record, o);
        } else {
          const live::Reference ref = reference_dict(reference, "live_decimate_record: ");
          py::gil_scoped_release release;
          r = live::decimate_record(record, o, &ref);
        }
        return sync_dict(r);
      },
      py::arg("record"), py::arg("options") = py::dict(), py::arg("reference") = py::none(),
      "A raw record band-selected and decimated to complex baseband in place; with `reference` its boards are "
      "synchronised from the reference bursts (decimate.hpp). Returns the clock facts.");
  py::class_<live::PingDecimator>(m, "PingDecimator")
      .def(py::init([](const PingRecord& t, const py::dict& options, const py::object& reference) {
             if (reference.is_none()) return live::PingDecimator(t, decimate_dict(options, "PingDecimator: "));
             const live::Reference ref = reference_dict(reference, "PingDecimator: ");
             return live::PingDecimator(t, decimate_dict(options, "PingDecimator: "), &ref);
           }),
           py::arg("template_record"), py::arg("options") = py::dict(), py::arg("reference") = py::none())
      .def("open", &live::PingDecimator::open)
      .def("feed",
           [](live::PingDecimator& d, const py::array_t<float, py::array::c_style | py::array::forcecast>& rows) {
             if (rows.ndim() != 2 || rows.shape(1) != d.n_channels()) {
               throw std::invalid_argument("rows must be [n_samples, n_channels] matching PingDecimator.n_channels()");
             }
             d.feed(rows.data(), rows.shape(0));
           })
      .def("finish", [](live::PingDecimator& d, PingRecord& like) { return sync_dict(d.finish(like)); })
      .def("plan", [](const live::PingDecimator& d) { return plan_dict(d.plan()); });
  py::class_<live::StreamAssembler>(m, "StreamAssemblerCpp")
      .def(py::init([](const PingRecord& t, std::int64_t chunk, const py::object& decimate) {
             if (decimate.is_none()) return live::StreamAssembler(t, chunk);
             const live::DecimateOptions o = decimate_dict(decimate, "StreamAssemblerCpp: ");
             return live::StreamAssembler(t, chunk, &o);
           }),
           py::arg("template_record"), py::arg("chunk_samples"), py::arg("decimate") = py::none())
      .def("feed",
           [](live::StreamAssembler& a, const py::bytes& block) {
             const std::string data = block;
             std::vector<PingRecord> out;
             a.feed(reinterpret_cast<const unsigned char*>(data.data()), data.size(), out);
             return out;
           })
      .def("set_blanking", &live::StreamAssembler::set_blanking)
      .def_readonly("blanked_samples", &live::StreamAssembler::blanked_samples)
      .def_readonly("dropped_chunks", &live::StreamAssembler::dropped_chunks);
  py::class_<live::Navigation>(m, "NavigationCpp")
      .def(py::init([](const py::dict& options) {
             return live::Navigation(read_dict(options, "NavigationCpp: ", [](const Keys& k) { return nav_options(k, "NavigationCpp: "); }));
           }),
           py::arg("options") = py::dict())
      .def("push", &live::Navigation::push)
      .def("apply", &live::Navigation::apply)
      .def("velocity_given", &live::Navigation::velocity_given,
           "Whether the last apply() had a velocity over ground from navigation (udp_source.hpp; sonar-8is).")
      .def("__len__", &live::Navigation::size);
  py::class_<live::WaterDepthTracker>(m, "WaterDepthTracker")
      .def(py::init([](const py::dict& options) { return live::WaterDepthTracker(read_dict(options, "WaterDepthTracker: ", water_options)); }),
           py::arg("options") = py::dict())
      .def("update",
           [](live::WaterDepthTracker& w, std::int64_t time_ns, double x, double y, double depth, double altitude, bool lock,
              double altitude_sigma, double depth_sigma) {
             const live::WaterDepth r = w.update(time_ns, x, y, depth, altitude, lock, altitude_sigma, depth_sigma);
             return py::make_tuple(r.depth, r.sigma, r.held, r.held_s);
           },
           py::arg("time_ns"), py::arg("x"), py::arg("y"), py::arg("depth"), py::arg("altitude"), py::arg("lock") = true,
           py::arg("altitude_sigma") = kNaN, py::arg("depth_sigma") = kNaN,
           "One fix -> (water depth, sigma, held, seconds held); NaN when unknown (environment.hpp).");
  py::class_<live::SoundSpeedLadder>(m, "SoundSpeedLadder")
      .def(py::init([](const py::dict& options) { return live::SoundSpeedLadder(read_dict(options, "SoundSpeedLadder: ", profile_options)); }),
           py::arg("options") = py::dict())
      .def("add", &live::SoundSpeedLadder::add)
      .def("absorb", &live::SoundSpeedLadder::absorb, py::arg("record"), py::arg("surface_z") = 0.0)
      .def("evaluate",
           [](const live::SoundSpeedLadder& l, std::int64_t time_ns, double x, double y, double own_depth, double sound_speed, bool measured,
              double water_depth, const std::vector<double>& supplied_depth, const std::vector<double>& supplied_speed, double gradient,
              double gradient_sigma) {
             return ladder_dict(l.evaluate(time_ns, x, y, own_depth, sound_speed, measured, water_depth, supplied_depth, supplied_speed,
                                           gradient, gradient_sigma));
           },
           py::arg("time_ns"), py::arg("x"), py::arg("y"), py::arg("own_depth"), py::arg("sound_speed"), py::arg("measured"),
           py::arg("water_depth") = kNaN, py::arg("supplied_depth") = std::vector<double>{},
           py::arg("supplied_speed") = std::vector<double>{}, py::arg("gradient") = 0.0, py::arg("gradient_sigma") = 0.05)
      .def("bins", &live::SoundSpeedLadder::bins)
      .def("save", &live::SoundSpeedLadder::save);
  m.def(
      "live_family_profile",
      [](const py::dict& options, double own_depth, double sound_speed, double bottom) {
        std::vector<double> depth, speed;
        live::family_profile(read_dict(options, "live_family_profile: ", profile_options), own_depth, sound_speed, bottom, depth, speed);
        return py::make_tuple(depth, speed);
      },
      "Knots (depths, speeds) of an assumed profile family through the sound speed at the vehicle (environment.hpp).");
  m.def(
      "live_tilted_profiles",
      [](double own_depth, const std::vector<double>& depth, const std::vector<double>& speed, const std::vector<double>& sigma,
         double gradient_sigma) {
        std::vector<double> knots, fast, slow;
        live::tilted_profiles(own_depth, depth, speed, sigma, gradient_sigma, knots, fast, slow);
        return py::make_tuple(knots, fast, slow);
      },
      "The two profiles a depth sigma is the half difference of: (knots, c + e, c - e) (environment.hpp).");
  m.def("live_profile_depth_sigma", &live::profile_depth_sigma, py::arg("receiver_depth"), py::arg("elevation"), py::arg("slant_range"),
        py::arg("depth"), py::arg("speed"), py::arg("sigma"), py::arg("gradient_sigma"), py::arg("water_depth") = 0.0, py::arg("arcs") = false,
        py::arg("nonlinear") = false, py::arg("sound_speed") = 0.0,
        "One sigma of a depth traced through a profile with the given error at its knots (environment.hpp).");
  m.def("live_cast_correlation", &live::cast_correlation, py::arg("cast_distance"), py::arg("decorrelation"), py::arg("range"),
        "The path-weighted correlation of a measured cast's error along a path of `range` m (environment.hpp).");
  m.def("live_sigma_at_range", &live::sigma_at_range, py::arg("sigma"), py::arg("far"), py::arg("cast_distance"), py::arg("decorrelation"),
        py::arg("range"), "A measured cast's sigma at the knots for a depth at `range` m (environment.hpp).");
  m.def(
      "live_water_profile",
      [](const py::object& profile, const py::object& ladder, const std::vector<double>& ssp_depth, const std::vector<double>& ssp_speed,
         bool use_gradient, double gradient, double gradient_sigma, double own_depth, double sound_speed, double water_depth) {
        live::ProfileOptions po;
        if (!profile.is_none()) po = read_dict(profile, "live_water_profile: profile.", profile_options);
        live::LadderProfile lp;
        if (!ladder.is_none()) {
          const py::dict l = ladder.cast<py::dict>();
          lp.rung = l["rung"].cast<std::string>();
          lp.depth = l["depth"].cast<std::vector<double>>();
          lp.speed = l["speed"].cast<std::vector<double>>();
          lp.sigma = l["sigma"].cast<std::vector<double>>();
          lp.bins = l["bins"].cast<std::int64_t>();
          lp.span_lo = l["span_lo"].cast<double>();
          lp.span_hi = l["span_hi"].cast<double>();
          if (l.contains("gradient_sigma")) lp.gradient_sigma = l["gradient_sigma"].cast<double>();
          if (l.contains("sigma_far")) lp.sigma_far = l["sigma_far"].cast<std::vector<double>>();
          if (l.contains("cast_distance")) lp.cast_distance = l["cast_distance"].cast<double>();
          if (l.contains("decorrelation")) lp.decorrelation = l["decorrelation"].cast<double>();
          if (l.contains("source")) lp.source = l["source"].cast<std::string>();
          if (l.contains("anchored")) lp.anchored = l["anchored"].cast<bool>();
        }
        const live::MultipathProfile w = live::water_profile(po, ladder.is_none() ? nullptr : &lp, ssp_depth, ssp_speed, use_gradient, gradient,
                                                             gradient_sigma, own_depth, sound_speed, water_depth);
        py::dict d;
        d["depth"] = w.depth;
        d["speed"] = w.speed;
        d["sigma"] = w.sigma;
        d["gradient_sigma"] = w.gradient_sigma;
        d["rung"] = w.rung;
        d["ensemble"] = w.ensemble;
        d["sigma_far"] = w.sigma_far;
        d["cast_distance"] = w.cast_distance;
        d["decorrelation"] = w.decorrelation;
        d["withhold"] = w.withhold;
        return d;
      },
      py::arg("profile"), py::arg("ladder"), py::arg("ssp_depth"), py::arg("ssp_speed"), py::arg("use_gradient"), py::arg("gradient"),
      py::arg("gradient_sigma"), py::arg("own_depth"), py::arg("sound_speed"), py::arg("water_depth") = kNaN,
      "The water a ping's rays go through from what the chain holds (coverage.hpp water_profile): {depth, speed, sigma, gradient_sigma, rung, ensemble}.");
  m.def("live_refraction_sigma", &live::refraction_sigma);
  m.def("live_blank_interval", &live::blank_interval, py::arg("record"), py::arg("t0"), py::arg("t1"), py::arg("taper") = 0.0,
        "Zero every channel between record times t0 and t1 (s after the transmit), raised-cosine edges of `taper` s (sync.hpp).");
  m.def(
      "live_synchronise",
      [](PingRecord& record, const py::dict& reference) { return sync_dict(live::synchronise(record, reference_dict(reference, "live_synchronise: "))); },
      "The C++ board synchronisation on a raw record, in place (sync.hpp): the clock facts, with `flagged` per board.");
  m.def(
      "live_resample_weights",
      [](const std::vector<double>& frac) {
        py::array_t<double> out({static_cast<py::ssize_t>(16), static_cast<py::ssize_t>(frac.size())});
        auto o = out.mutable_unchecked<2>();
        double w[16];
        for (std::size_t i = 0; i < frac.size(); ++i) {
          live::resample_weights(frac[i], w);
          for (int k = 0; k < 16; ++k) o(k, static_cast<py::ssize_t>(i)) = w[k];
        }
        return out;
      },
      py::arg("frac"), "The board resampler's weights [16, len(frac)] at fractional positions in [0, 1) (sync.hpp resample_weights).");
  m.def(
      "live_cluster",
      [](const py::array_t<bool, py::array::c_style | py::array::forcecast>& det,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& power,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& ratio, const std::vector<double>& ranges,
         const std::vector<double>& bearings) {
        if (det.ndim() != 2 || power.ndim() != 2 || ratio.ndim() != 2) throw std::invalid_argument("maps must be [n_bearing, n_range]");
        const auto nb = det.shape(0), nr = det.shape(1);
        if (power.shape(0) != nb || power.shape(1) != nr || ratio.shape(0) != nb || ratio.shape(1) != nr ||
            static_cast<py::ssize_t>(bearings.size()) != nb || static_cast<py::ssize_t>(ranges.size()) != nr) {
          throw std::invalid_argument("live_cluster: power, ratio, bearings and ranges must match det [n_bearing, n_range]");
        }
        py::list out;
        for (const auto& d : live::cluster(reinterpret_cast<const unsigned char*>(det.data()), power.data(), ratio.data(),
                                           nb, nr, ranges, bearings)) {
          out.append(py::make_tuple(d.range, d.bearing, d.snr_db, d.cells));
        }
        return out;
      },
      "C++ clustering of a CFAR map: [(range, bearing, snr_db, cells), ...].");

  const auto parse_py_walls = [](py::handle obj) -> std::vector<live::WallPlane> {
    if (!obj || obj.is_none()) return {};
    if (py::isinstance<py::str>(obj)) return live::parse_walls_text(obj.cast<std::string>());
    std::vector<live::WallPlane> out;
    for (py::handle item : obj.cast<py::sequence>()) {
      live::WallPlane w;
      if (py::isinstance<py::dict>(item)) {
        const auto d = item.cast<py::dict>();
        for (const auto& kv : d) {
          const std::string k = kv.first.cast<std::string>();
          if (k != "point" && k != "normal" && k != "gate_m" && k != "bounds" && k != "coefficient") {
            throw py::value_error("classify walls: unknown key '" + k + "'");
          }
        }
        if (!d.contains("point") || !d.contains("normal")) throw py::value_error("classify walls: each wall dict needs 'point' and 'normal'");
        const auto pt = d["point"].cast<std::vector<double>>();
        const auto nm = d["normal"].cast<std::vector<double>>();
        if ((pt.size() != 2 && pt.size() != 3) || (nm.size() != 2 && nm.size() != 3)) {
          throw py::value_error("classify walls: 'point' and 'normal' must have 2 or 3 numbers");
        }
        for (double v : pt) {
          if (!std::isfinite(v)) throw py::value_error("classify walls: non-finite point coordinate");
        }
        for (double v : nm) {
          if (!std::isfinite(v)) throw py::value_error("classify walls: non-finite normal component");
        }
        const double nh2 = nm[0] * nm[0] + nm[1] * nm[1];
        const double nh = std::hypot(nm[0], nm[1]);
        if (!(nh > 0.0 && std::isfinite(nh))) throw py::value_error("classify walls: zero horizontal normal");
        w.px = pt[0];
        w.py = pt[1];
        if (pt.size() == 3 && nm.size() == 3 && nm[2] != 0.0) {
          w.px += (pt[2] * nm[2] / nh2) * nm[0];
          w.py += (pt[2] * nm[2] / nh2) * nm[1];
        }
        w.nx = nm[0] / nh;
        w.ny = nm[1] / nh;
        if (d.contains("gate_m") && !d["gate_m"].is_none()) {
          w.gate_m = d["gate_m"].cast<double>();
          if (!(std::isfinite(w.gate_m) && w.gate_m >= 0.0)) throw py::value_error("classify walls: gate_m must be finite and >= 0");
        }
        if (d.contains("bounds") && !d["bounds"].is_none()) {
          const auto b = d["bounds"].cast<py::dict>();
          double lo = -std::numeric_limits<double>::infinity(), hi = std::numeric_limits<double>::infinity();
          bool has_2d = false;
          const double tx = -w.ny, ty = w.nx;
          for (const auto& kv : b) {
            const std::string axis = kv.first.cast<std::string>();
            if (axis != "x" && axis != "y" && axis != "z") throw py::value_error("classify walls: bounds axis must be x, y or z");
            const auto ab = kv.second.cast<std::vector<double>>();
            if (ab.size() != 2 || !std::isfinite(ab[0]) || !std::isfinite(ab[1]) || ab[0] > ab[1]) {
              throw py::value_error("classify walls: bounds[" + axis + "] must be [lo, hi] with lo <= hi");
            }
            if (axis == "x" && std::abs(tx) > 1e-9) {
              const double s0 = (ab[0] - w.px) / tx, s1 = (ab[1] - w.px) / tx;
              lo = std::max(lo, std::min(s0, s1));
              hi = std::min(hi, std::max(s0, s1));
              has_2d = true;
            } else if (axis == "y" && std::abs(ty) > 1e-9) {
              const double s0 = (ab[0] - w.py) / ty, s1 = (ab[1] - w.py) / ty;
              lo = std::max(lo, std::min(s0, s1));
              hi = std::min(hi, std::max(s0, s1));
              has_2d = true;
            }
          }
          if (has_2d) {
            w.bounded = true;
            w.t_lo = lo;
            w.t_hi = std::max(lo, hi);
          }
        }
      } else {
        const auto seg = item.cast<std::vector<double>>();
        if (seg.size() != 4) throw py::value_error("classify walls: a wall segment must be [x0, y0, x1, y1]");
        for (double v : seg) {
          if (!std::isfinite(v)) throw py::value_error("classify walls: non-finite segment coordinate");
        }
        const double dx = seg[2] - seg[0], dy = seg[3] - seg[1], len = std::hypot(dx, dy);
        if (!(len > 0.0 && std::isfinite(len))) throw py::value_error("classify walls: zero-length wall segment");
        w.px = seg[0];
        w.py = seg[1];
        w.nx = dy / len;
        w.ny = -dx / len;
        w.bounded = true;
        w.t_lo = 0.0;
        w.t_hi = len;
        w.flip_to_origin = true;
      }
      out.push_back(w);
    }
    return out;
  };

  py::class_<live::Tracker>(m, "LiveTracker")
      .def(py::init([](double process_noise, double range_sigma, double bearing_sigma, double gate, std::int64_t confirm_hits,
                       std::int64_t max_misses, double initial_speed_sigma, const std::string& association, const std::string& range_rate,
                       double hull_span_m, double jpda_pd, double jpda_clutter_density, bool bearing_sigma_snr) {
             live::TrackerOptions o{process_noise, range_sigma, bearing_sigma, gate, confirm_hits, max_misses, initial_speed_sigma};
             o.association = live::parse_association(association);
             o.range_rate = live::parse_range_rate(range_rate);
             o.hull_span_m = hull_span_m;
             o.jpda_pd = jpda_pd;
             o.jpda_clutter_density = jpda_clutter_density;
             o.bearing_sigma_snr = bearing_sigma_snr;
             return live::Tracker(o);
           }),
           py::arg("process_noise") = 0.05, py::arg("range_sigma") = 2.0, py::arg("bearing_sigma") = 0.017453292519943295,
           py::arg("gate") = 4.0, py::arg("confirm_hits") = 3, py::arg("max_misses") = 3, py::arg("initial_speed_sigma") = 10.0,
           py::arg("association") = "likelihood", py::arg("range_rate") = "off", py::arg("hull_span_m") = 0.0,
           py::arg("jpda_pd") = 0.90, py::arg("jpda_clutter_density") = 1.0e-5, py::arg("bearing_sigma_snr") = false)
      .def("update",
           [](live::Tracker& t, double time, const std::vector<std::tuple<double, double, double, std::int64_t>>& dets,
              const std::optional<std::vector<std::optional<double>>>& times,
              const std::optional<std::vector<std::optional<std::vector<double>>>>& rates) {
             if (times && times->size() != dets.size()) throw py::value_error("LiveTracker.update: one time per detection");
             if (rates && rates->size() != dets.size()) throw py::value_error("LiveTracker.update: one rate entry per detection");
             std::vector<live::Detection> d;
             for (std::size_t i = 0; i < dets.size(); ++i) {
               const auto& [r, b, s, c] = dets[i];
               d.push_back({r, b, s, c});
               // Each detection's own time (D-156); None: the ping's.
               if (times && (*times)[i]) d.back().time = *(*times)[i];
               // D5: (range_rate, range_rate_sigma, platform_x, platform_y, platform_vx, platform_vy); None: no rate.
               if (rates && (*rates)[i]) {
                 const auto& q = *(*rates)[i];
                 if (q.size() != 6) throw py::value_error("LiveTracker.update: a rate entry is (rate, sigma, px, py, pvx, pvy)");
                 d.back().range_rate = q[0];
                 d.back().range_rate_sigma = q[1];
                 d.back().platform_x = q[2];
                 d.back().platform_y = q[3];
                 d.back().platform_vx = q[4];
                 d.back().platform_vy = q[5];
               }
             }
             py::list out;
             for (const live::Track* tr : t.update(time, d)) out.append(track_dict(*tr));
             return out;
           },
           py::arg("time"), py::arg("detections"), py::arg("times") = py::none(), py::arg("rates") = py::none(),
           "Advance to the ping at `time` with detections [(range, bearing, snr_db, cells)]; `times`: each one's own time "
           "(s; None: the ping's); `rates` (D5): each one's (range_rate, range_rate_sigma, platform_x, platform_y, "
           "platform_vx, platform_vy) or None.")
      .def("set_tap", &live::Tracker::set_tap, py::arg("on"),
           "The opt-in tap (off by default): each update then leaves what it did in last_tap(); read only.")
      .def("last_tap", [](const live::Tracker& t) -> py::object {
             if (!t.tap_on()) return py::none();
             return tracker_tap_dict(t.last_tap(), t.options());
           },
           "What the last update did (detect.py TRACKER_TAP), or None with the tap off.")
      .def("classify",
           [parse_py_walls](const live::Tracker& t, double min_speed, double static_speed, double significance, double min_seen,
              std::int64_t min_points, double max_fit_rms, bool linear, double linear_length, double linear_width, bool multipath,
              double max_excess_range, double multipath_bearing, double multipath_velocity, double origin_x, double origin_y,
              std::optional<double> min_mover_cells, std::optional<double> row_snr_db, std::optional<double> time, bool fit_measured,
              double outlier_alpha, double max_fit_rms_bearing, bool range_rate, std::optional<double> max_step_fraction,
              bool multipath_static, py::object walls) {
             // None: the rule is off. Given: zero or more (as classify.py refuses a negative or NaN value).
             for (const auto& [name, val] : {std::pair{"min_mover_cells", min_mover_cells}, std::pair{"row_snr_db", row_snr_db}}) {
               if (val && !(*val >= 0.0)) throw py::value_error(std::string(name) + ": zero or more (None switches it off)");
             }
             if (!(outlier_alpha >= 0.0 && outlier_alpha < 1.0)) throw py::value_error("outlier_alpha: from 0 (off) to below 1");
             if (!(std::isfinite(max_fit_rms_bearing) && max_fit_rms_bearing >= 0.0)) {
               throw py::value_error("max_fit_rms_bearing: a finite angle, 0 (off) or more");
             }
             const double step_frac = max_step_fraction.value_or(0.0);
             if (!(std::isfinite(step_frac) && step_frac >= 0.0 && step_frac <= 1.0)) {
               throw py::value_error("max_step_fraction: from 0 (off) to 1");
             }
             std::vector<const live::Track*> confirmed;
             // fit_measured false: copies of the tracks without their measured positions, which classify_tracks fits
             // through their filtered history (the rule before D-157; for the tests holding it to its golden).
             std::vector<live::Track> stripped;
             for (const auto& tr : t.tracks()) {
               if (!tr.confirmed) continue;
               if (fit_measured) {
                 confirmed.push_back(&tr);
                 continue;
               }
               stripped.push_back(tr);
               for (auto& p : stripped.back().history) p.mx = p.my = std::numeric_limits<double>::quiet_NaN();
             }
             for (const auto& tr : stripped) confirmed.push_back(&tr);
             const live::ClassifyOptions o{min_speed, static_speed, significance, min_seen, min_points, max_fit_rms, linear,
                                           linear_length, linear_width, multipath, max_excess_range, multipath_bearing,
                                           multipath_velocity, origin_x, origin_y,
                                           min_mover_cells.value_or(-1.0), row_snr_db.value_or(-1.0),
                                           time.value_or(std::numeric_limits<double>::quiet_NaN()), outlier_alpha,
                                           max_fit_rms_bearing, range_rate, step_frac, multipath_static,
                                           parse_py_walls(walls)};
             py::list out;
             for (const auto& c : live::classify_tracks(confirmed, o)) {
               py::dict d;
               d["id"] = c.id;
               d["kind"] = live::kind_name(c.kind);
               d["position"] = py::make_tuple(c.x, c.y);
               d["velocity"] = py::make_tuple(c.vx, c.vy);
               d["speed"] = c.speed;
               d["speed_sigma"] = c.speed_sigma;
               d["fit_rms"] = c.fit_rms;
               d["seen"] = c.seen;
               d["mean_snr_db"] = c.mean_snr_db;
               d["parent"] = c.parent < 0 ? py::object(py::none()) : py::object(py::int_(c.parent));
               d["extent_cells"] = c.extent_cells;
               out.append(d);
             }
             return out;
           },
           py::arg("min_speed") = 0.5, py::arg("static_speed") = 0.5, py::arg("significance") = 5.0, py::arg("min_seen") = 0.7,
           py::arg("min_points") = 4, py::arg("max_fit_rms") = -1.0, py::arg("linear") = false, py::arg("linear_length") = 40.0,
           py::arg("linear_width") = 2.0, py::arg("multipath") = false, py::arg("max_excess_range") = 800.0,
           py::arg("multipath_bearing") = 0.05235987755982988, py::arg("multipath_velocity") = 2.5, py::arg("origin_x") = 0.0,
           py::arg("origin_y") = 0.0, py::arg("min_mover_cells") = py::none(), py::arg("row_snr_db") = py::none(),
           py::arg("time") = py::none(), py::arg("fit_measured") = true, py::arg("outlier_alpha") = 0.0, py::arg("max_fit_rms_bearing") = 0.0,
           py::arg("range_rate") = false, py::arg("max_step_fraction") = 0.65, py::arg("multipath_static") = false,
           py::arg("walls") = py::none(),
           "classify_tracks on the confirmed tracks. fit_measured false: through their filtered history instead of the "
           "measured positions (the rule before D-157), for the tests that hold the classifier to its golden. "
           "outlier_alpha, max_fit_rms_bearing (rad): classify.py's (sonar-ljh, sonar-4jm; 0: off).");

  m.def("element_offsets", &live::element_offsets, "Receive element positions along the array axis, m about the centre.");
  m.def(
      "doa_gate",
      [](const PingRecord& record, double two_way_time, std::int64_t n_fft, const std::vector<double>& bearings,
         const std::string& method, int max_iterations, double tolerance, int max_sources, double dynamic_range_db,
         double min_snr_db, Backend backend, bool kernels, double doppler_scale) {
        const auto o = doa_options(max_iterations, tolerance, max_sources, dynamic_range_db, min_snr_db, backend, kernels);
        const auto u = live::element_offsets(record);
        live::DoaResult r;
        {
          py::gil_scoped_release release;
          const live::DoaFrame frame = live::gate_frame(record, two_way_time, n_fft, doppler_scale);
          r = method == "sbl" ? live::sbl(frame, u, record.environment.sound_speed, bearings, o)
                              : live::conventional(frame, u, record.environment.sound_speed, bearings, o);
        }
        py::dict d = doa_dict(r);
        // Where the spectrum was computed. Only SBL has a device path: the conventional
        // beamformer is a few small matrix products per gate and runs on the host whatever
        // backend is asked for.
        d["backend"] = (method == "sbl" && !r.fallback && backend == Backend::Cuda)
                           ? "cuda"
                           : ((method == "sbl" && !r.fallback && backend == Backend::Metal) ? "metal" : "host");
        return d;
      },
      py::arg("record"), py::arg("two_way_time"), py::arg("n_fft"), py::arg("bearings"), py::arg("method") = "sbl",
      py::arg("max_iterations") = 60, py::arg("tolerance") = 1e-3, py::arg("max_sources") = 4,
      py::arg("dynamic_range_db") = 20.0, py::arg("min_snr_db") = 0.0, py::arg("backend") = Backend::Host,
      py::arg("kernels") = true, py::arg("doppler_scale") = 1.0,
      "Bearings at one range gate of a conditioned record: SBL or the conventional beamformer on the same snapshots.\n"
      "`backend` chooses where SBL iterates. method=\"conventional\" has no device path and runs on the host\n"
      "whatever the backend; the result's \"backend\" entry (\"host\" or \"cuda\") says where the spectrum was computed.");
  m.attr("DOA_GATE_CUDA_METHODS") = py::make_tuple("sbl");
  m.def(
      "doa_passive",
      [](const PingRecord& record, double f_low, double f_high, std::int64_t n_fft, std::int64_t hop, std::int64_t n_average,
         double first_deg, double last_deg, double step_deg, const std::string& method, int max_iterations, double tolerance,
         int max_sources, double dynamic_range_db, double min_snr_db, Backend backend, bool kernels, bool elevation,
         double elevation_first_deg, double elevation_last_deg, double elevation_step_deg, const std::string& look) {
        live::PassiveOptions p;
        p.elevation.enabled = elevation;
        p.elevation.first_deg = elevation_first_deg;
        p.elevation.last_deg = elevation_last_deg;
        p.elevation.step_deg = elevation_step_deg;
        p.starboard = look != "port";
        p.f_low = f_low;
        p.f_high = f_high;
        p.n_fft = n_fft;
        p.hop = hop;
        p.n_average = n_average;
        p.bearing_first_deg = first_deg;
        p.bearing_last_deg = last_deg;
        p.bearing_step_deg = step_deg;
        p.use_sbl = method == "sbl";
        p.sbl = doa_options(max_iterations, tolerance, max_sources, dynamic_range_db, min_snr_db, backend, kernels);
        std::vector<live::PassiveFrame> frames;
        std::vector<double> bearings;
        {
          py::gil_scoped_release release;
          frames = live::passive_bearings(record, p, &bearings);
        }
        py::list out;
        for (const auto& f : frames) {
          py::dict d;
          d["time"] = f.time;
          d["noise"] = f.noise;
          d["spectrum"] = py::array_t<float>(static_cast<py::ssize_t>(f.spectrum.size()), f.spectrum.data());
          py::list peaks;
          for (const auto& pk : f.peaks) peaks.append(py::make_tuple(pk.bearing, pk.power, pk.snr_db));
          d["peaks"] = peaks;
          if (elevation) {
            d["elevations"] = f.elevations;
            d["elevation_quality"] = f.elevation_quality;
          }
          if (f.rows_as_snapshots > 0) d["rows_as_snapshots"] = f.rows_as_snapshots;
          if (f.sbl_fallback) d["sbl_fallback"] = true;
          out.append(d);
        }
        return py::make_tuple(out, bearings);
      },
      py::arg("record"), py::arg("f_low") = 0.0, py::arg("f_high") = 0.0, py::arg("n_fft") = 0, py::arg("hop") = 0,
      py::arg("n_average") = 8, py::arg("first_deg") = -80.0, py::arg("last_deg") = 80.0, py::arg("step_deg") = 0.5,
      py::arg("method") = "sbl", py::arg("max_iterations") = 60, py::arg("tolerance") = 1e-3, py::arg("max_sources") = 4,
      py::arg("dynamic_range_db") = 20.0, py::arg("min_snr_db") = 0.0, py::arg("backend") = Backend::Host,
      py::arg("kernels") = true, py::arg("elevation") = false, py::arg("elevation_first_deg") = -30.0,
      py::arg("elevation_last_deg") = 30.0, py::arg("elevation_step_deg") = 0.5, py::arg("look") = "starboard",
      "Passive bearing-time record of one stretch of data: (frames, bearing grid in rad). With `elevation` and an array "
      "of stacked rows every frame also has `elevations` (rad, level-referenced, up positive) and `elevation_quality`. "
      "n_fft 0: derived from the array and the sample rate (live_passive_sizes); hop 0: half of n_fft. Stacked rows "
      "without `elevation`: bearings from the rows as snapshots, the frame says `rows_as_snapshots`.");
  m.def(
      "live_passive_sizes",
      [](const PingRecord& record, std::int64_t n_fft, std::int64_t hop, std::int64_t n_average) {
        live::PassiveOptions p;
        p.n_fft = n_fft;
        p.hop = hop;
        p.n_average = n_average;
        live::resolve(p, record);
        return py::make_tuple(p.n_fft, p.hop, p.n_fft + (p.n_average - 1) * p.hop);
      },
      py::arg("record"), py::arg("n_fft") = 0, py::arg("hop") = 0, py::arg("n_average") = 8,
      "(n_fft, hop, samples per frame) of the passive chain for this record, with sizes given as 0 derived (derive.hpp).");
  m.attr("SBL_KERNEL_MAX_CHANNELS") = live::kSblMaxChannels;
  m.def("live_check_record", &live::check_record, py::arg("record"),
        "Refuse (ValueError, by name) a record whose sample rate, start time, centre frequency or pulse is not finite "
        "(derive.hpp check_record): the input check of both live-chain engines.");
  m.def(
      "live_derive",
      [](const PingRecord& record, const py::dict& given_dict) {
        // The chain's derived settings for this record: `given` holds the ones the configuration set (the C++ option names).
        const Keys given(given_dict);
        live::ChainOptions o;
        number(given, "range_cell_m", o.range_cell_m);
        number(given, "cfar_guard_m", o.cfar_guard_m);
        number(given, "cfar_train_m", o.cfar_train_m);
        number(given, "cfar_hull_span_m", o.detector.hull_span_m);
        number(given, "tracker_range_sigma", o.tracker.range_sigma);
        number(given, "tracker_bearing_sigma", o.tracker.bearing_sigma);
        number(given, "multipath_bearing", o.classify.multipath_bearing);
        number(given, "classify_max_fit_rms", o.classify.max_fit_rms);
        number(given, "classify_max_fit_rms_bearing", o.classify.max_fit_rms_bearing);
        number(given, "row_tolerance_m", o.elevation.row_tolerance_m);
        number(given, "bearing_step_deg", o.bearing_step_deg);
        if (given.contains("min_row_elements") && !given["min_row_elements"].is_none()) {
          o.elevation.min_row_elements = given["min_row_elements"].cast<std::int64_t>();
        }
        given.refuse_unread("live_derive: ");
        const live::ChainDefaults d = live::resolve(o, record);
        py::dict out;
        out["range_cell_m"] = d.range_cell_m;
        out["cfar_guard_m"] = d.cfar_guard_m;
        out["cfar_train_m"] = d.cfar_train_m;
        out["tracker_range_sigma"] = d.tracker_range_sigma;
        out["tracker_bearing_sigma"] = d.tracker_bearing_sigma;
        out["multipath_bearing"] = d.multipath_bearing;
        out["classify_max_fit_rms"] = d.classify_max_fit_rms;
        out["classify_max_fit_rms_bearing"] = d.classify_max_fit_rms_bearing;
        out["row_tolerance_m"] = d.row_tolerance_m;
        out["json"] = d.json();
        return out;
      },
      py::arg("record"), py::arg("given") = py::dict(),
      "The chain settings left to be derived, resolved from this record's band, pulse and array (libs/live derive.hpp): "
      "values in the units of the C++ options (angles in rad), and `json`, the line the programs print.");
  m.def(
      "live_doppler_plan",
      [](const PingRecord& record, const std::vector<double>& bearings, const py::dict& options) {
        const Keys kw(options);
        const live::DopplerOptions o = doppler_options(kw);
        kw.refuse_unread("live_doppler_plan: ");
        const live::DopplerPlan p = live::plan_doppler(record, bearings, o);
        py::dict out;
        out["on"] = p.on;
        out["step"] = p.step;
        out["rates"] = p.rates;
        out["scales"] = p.scales;
        out["shifts"] = p.shifts;
        out["pedestal_m"] = p.pedestal_m;
        out["zero"] = p.zero;
        out["per_beam"] = p.per_beam;
        out["first"] = p.first;
        out["ownship"] = p.ownship;
        out["velocity_known"] = p.velocity_known;
        out["baseband_max_range_rate"] = p.baseband_max_range_rate;
        out["threshold_db"] = p.threshold_db;
        out["combine"] = std::string(live::doppler_combine_name(p.combine));
        out["budget_divisor"] = p.budget_divisor;
        out["json"] = p.json();
        return out;
      },
      py::arg("record"), py::arg("bearings"), py::arg("options"),
      "The sweep's Doppler bank for this record and the map's bearings (rad) (libs/live doppler.hpp plan_doppler): the "
      "options as the flat doppler_* keys of gpusonar.live.cpp_chain_options. Both engines take their hypotheses from it.");
  m.def(
      "live_sweep_only_replica",
      [](PingRecord& record, const py::dict& options, double default_budget) {
        const Keys kw(options);
        const live::DopplerOptions o = doppler_options(kw);
        kw.refuse_unread("live_sweep_only_replica: ");
        const live::TonePlan p = live::plan_tone(record, {}, o, default_budget);
        Waveform w = record.transmit.waveform;
        const std::int64_t n = live::sweep_only_replica(w, p);
        record.transmit.waveform = w;
        return n;
      },
      py::arg("record"), py::arg("options"), py::arg("default_budget") = 1e-3,
      "The record's train replica with its tone segment zeroed, in place, as the live chain's sweep path uses it with the "
      "tone path on (libs/live doppler.hpp sweep_only_replica, D3). Returns the samples zeroed.");
  m.def(
      "live_tone_plan",
      [](const PingRecord& record, const std::vector<double>& bearings, const py::dict& options, double default_budget, bool hann) {
        const Keys kw(options);
        const live::DopplerOptions o = doppler_options(kw);
        kw.refuse_unread("live_tone_plan: ");
        const live::TonePlan p = live::plan_tone(record, bearings, o, default_budget, hann);
        py::dict out;
        out["on"] = p.on;
        out["tone_only"] = p.tone_only;
        out["baseband_max_range_rate"] = p.baseband_max_range_rate;
        out["json"] = p.json();
        lobe_fields(out, p);
        // Each beam's own ridge and notch (step 4), for a tool that attributes detections (tools/doppler_tone_eval.py).
        out["ownship"] = p.ownship;
        out["notch"] = p.notch;
        out["resolution"] = p.resolution;
        out["step"] = p.step;
        return out;
      },
      py::arg("record"), py::arg("bearings"), py::arg("options"), py::arg("default_budget") = 1e-3, py::arg("hann") = true,
      "The tone path's plan for this record (libs/live doppler.hpp plan_tone, D3): whether it runs and the baseband allowance it needs.");
  m.def(
      "live_tone_stage",
      [](const PingRecord& record, const std::vector<double>& bearings, const py::dict& options, bool hann, double default_budget, bool keep_map,
         Backend backend, int device) {
        const Keys kw(options);
        const live::DopplerOptions o = doppler_options(kw);
        kw.refuse_unread("live_tone_stage: ");
        live::ToneStage st;
        {
          py::gil_scoped_release release;
          st = live::tone_stage(record, bearings, o, hann, default_budget, backend, device, keep_map);
        }
        const live::TonePlan& p = st.plan;
        py::dict plan;
        plan["on"] = p.on;
        plan["tone_only"] = p.tone_only;
        plan["frequency"] = p.frequency;
        plan["start"] = p.start;
        plan["duration"] = p.duration;
        plan["window_alpha"] = p.window_alpha;
        plan["step"] = p.step;
        plan["resolution"] = p.resolution;
        plan["rates"] = p.rates;
        plan["per_beam"] = p.per_beam;
        plan["first"] = p.first;
        plan["ownship"] = p.ownship;
        plan["notch"] = p.notch;
        plan["hop"] = p.hop;
        plan["guard"] = p.guard;
        plan["train"] = p.train;
        plan["budget"] = p.budget;
        plan["baseband_max_range_rate"] = p.baseband_max_range_rate;
        plan["gate_range"] = p.gate_range;
        plan["gate_bearing"] = p.gate_bearing;
        plan["range_sigma"] = p.range_sigma;
        plan["json"] = p.json();
        lobe_fields(plan, p);
        py::list dets;
        for (const live::ToneDetection& d : st.detections) {
          py::dict e;
          e["range"] = d.range;
          e["bearing"] = d.bearing;
          e["range_rate"] = d.range_rate;
          e["snr_db"] = d.snr_db;
          e["cells"] = d.cells;
          e["beam"] = d.beam;
          e["hypothesis"] = d.hypothesis;
          e["lag"] = d.lag;
          dets.append(e);
        }
        py::dict out;
        out["plan"] = plan;
        out["detections"] = dets;
        out["n_lags"] = st.n_lags;
        out["tests"] = st.tests;
        out["factor"] = st.factor;
        out["fs"] = st.fs;
        out["lag_ranges"] = st.lag_ranges;
        if (keep_map && p.on) {
          const auto nb = static_cast<py::ssize_t>(bearings.size()), nj = static_cast<py::ssize_t>(p.per_beam), nl = static_cast<py::ssize_t>(st.n_lags);
          py::array_t<float> pw({nb, nj, nl}), ra({nb, nj, nl});
          std::copy(st.power.begin(), st.power.end(), pw.mutable_data());
          std::copy(st.ratio.begin(), st.ratio.end(), ra.mutable_data());
          out["power"] = pw;
          out["ratio"] = ra;
        }
        return out;
      },
      py::arg("record"), py::arg("bearings"), py::arg("options"), py::arg("hann") = true, py::arg("default_budget") = 1e-3, py::arg("keep_map") = false,
      py::arg("backend") = Backend::Host, py::arg("device") = 0,
      "The tone's Doppler filter bank on a complex baseband record before pulse compression (libs/live doppler.hpp tone_stage, "
      "D3): the plan, the detections, and with keep_map the bank's power and power over background [beam, hypothesis, lag]. "
      "Options as the flat doppler_* keys. Both engines' tone path is this function.");
  m.def(
      "live_sweep_bank",
      [](const PingRecord& base, const std::vector<double>& bearings, const py::dict& options, bool hann, double range_cell_m, double blank_range,
         double guard_m, double train_m, double pfa, Backend backend, int device, const std::vector<std::vector<std::int64_t>>& rows) {
        const Keys kw(options);
        const live::DopplerOptions o = doppler_options(kw);
        kw.refuse_unread("live_sweep_bank: ");
        live::SweepBankStage st;
        {
          py::gil_scoped_release release;
          const live::DopplerPlan plan = live::plan_doppler(base, bearings, o);
          st = live::sweep_bank_stage(base, plan, bearings, hann, range_cell_m, blank_range, guard_m, train_m, pfa, backend, device, o.batch, rows);
        }
        const auto nb = static_cast<py::ssize_t>(bearings.size()), nf = static_cast<py::ssize_t>(st.fine_ranges.size());
        const auto nc = static_cast<py::ssize_t>(st.n_cells);
        py::array_t<float> fine({nb, nf}), cells({nb, nc});
        py::array_t<std::int32_t> which({nb, nf});
        std::copy(st.maps.fine.begin(), st.maps.fine.end(), fine.mutable_data());
        std::copy(st.maps.which.begin(), st.maps.which.end(), which.mutable_data());
        std::copy(st.maps.cells.begin(), st.maps.cells.end(), cells.mutable_data());
        py::dict out;
        out["fine"] = fine;
        out["which"] = which;
        out["cells"] = cells;
        if (!st.maps.level.empty()) {
          py::array_t<double> level({nb, nc});
          std::copy(st.maps.level.begin(), st.maps.level.end(), level.mutable_data());
          out["level"] = level;
        } else {
          out["level"] = py::none();
        }
        out["fine_ranges"] = py::array_t<double>(nf, st.fine_ranges.data());
        out["ranges"] = py::array_t<double>(nc, st.ranges.data());
        out["k"] = st.cell_samples;
        out["skip"] = st.skip;
        out["batch"] = st.maps.batch;
        return out;
      },
      py::arg("base"), py::arg("bearings"), py::arg("options"), py::arg("hann"), py::arg("range_cell_m"), py::arg("blank_range"),
      py::arg("guard_m"), py::arg("train_m"), py::arg("pfa"), py::arg("backend") = Backend::Host, py::arg("device") = 0,
      py::arg("rows") = std::vector<std::vector<std::int64_t>>{},
      "D8: the sweep bank's combined map by its batched formulation (libs/live chain.hpp sweep_bank_stage; on the device with "
      "backend Cuda, on CPU threads otherwise) for the baseband record `base` before compression: fine and which [bearing, fine "
      "range] (the maximum, or with combine cfar the normalised map), cells [bearing, cell], level (cfar: the background the "
      "detector is given; None with max), fine_ranges, ranges, k, skip, batch. blank_range: m, NaN for none. `rows`: optional "
      "stacked elevation rows' channel indices. Options as the flat doppler_* keys. Both engines' batched bank is this function.");
  m.def(
      "live_sweep_bank_layout",
      [](std::int64_t n_channels, std::int64_t n_samples, std::int64_t max_fft, std::int64_t n_hypotheses, std::int64_t n_bearings,
         std::int64_t n_cells, std::int64_t cell_samples, std::int64_t skip, std::int64_t train, bool cfar, bool sloped, std::int64_t budget_bytes,
         std::int64_t asked, const std::vector<std::int64_t>& n_fft) {
        const live::SweepBankBytes b = live::sweep_bank_bytes(n_channels, n_samples, max_fft, n_hypotheses, n_bearings, n_cells, cell_samples, skip,
                                                              train, cfar, sloped);
        const std::int64_t batch = live::sweep_bank_batch(b, n_hypotheses, budget_bytes, asked);
        py::dict d;
        d["fixed"] = b.fixed;
        d["per_hypothesis"] = b.per_hypothesis;
        d["batch"] = batch;
        d["runs"] = live::sweep_bank_runs(n_fft, batch);
        return d;
      },
      py::arg("n_channels"), py::arg("n_samples"), py::arg("max_fft"), py::arg("n_hypotheses"), py::arg("n_bearings"), py::arg("n_cells"),
      py::arg("cell_samples"), py::arg("skip"), py::arg("train"), py::arg("cfar"), py::arg("sloped"), py::arg("budget_bytes"),
      py::arg("asked") = 0, py::arg("n_fft") = std::vector<std::int64_t>{},
      "D8: the batched sweep bank's memory (bytes fixed and per hypothesis a batch holds), the batch for a budget (or `asked` "
      "when above 0) and the batches over `n_fft` (each hypothesis' transform length): [first, count] pairs "
      "(libs/live doppler_batched.hpp sweep_bank_bytes, sweep_bank_batch, sweep_bank_runs).");
  m.def(
      "doppler_profile",
      [](bool reset) {
        const live::DopplerProfile p = live::doppler_profile();
        if (reset) live::doppler_profile_reset();
        py::dict d;
        d["prepare"] = p.prepare;
        d["transfer"] = p.transfer;
        d["compress"] = p.compress;
        d["map"] = p.map;
        d["fold"] = p.fold;
        d["tone_beams"] = p.tone_beams;
        d["tone_bank"] = p.tone_bank;
        d["tone_cfar"] = p.tone_cfar;
        d["pings"] = p.pings;
        d["hypotheses"] = p.hypotheses;
        d["batches"] = p.batches;
        d["tone_calls"] = p.tone_calls;
        d["batched_calls"] = p.batched_calls;
        d["filter_hits"] = p.filter_hits;
        d["filter_misses"] = p.filter_misses;
        d["device_filter_hits"] = p.device_filter_hits;
        d["device_filter_misses"] = p.device_filter_misses;
        d["detector_resident_calls"] = p.detector_resident_calls;
        return d;
      },
      py::arg("reset") = false,
      "Seconds in each part of the Doppler stages (the sweep bank, the tone path) since the last reset, both formulations "
      "and both engines' compiled parts (libs/live doppler_batched.hpp DopplerProfile); `reset` clears it after reading.");
  m.def("clear_doppler_filter_cache", &live::clear_doppler_filter_cache,
        "Drop all cached host and device Doppler compression filter banks (libs/live doppler.hpp clear_doppler_filter_cache).");
  m.def("live_sweep_mismatch", &live::sweep_mismatch, py::arg("phi"),
        "|integral_0^1 exp(i phi u^2) du|: a linear sweep's compressed peak with a quadratic phase error phi at its ends (doppler.hpp).");
  m.def("live_bank_threshold_db", &live::bank_threshold_db, py::arg("per_beam"),
        "The detector's threshold shift (dB) for the maximum over this many hypotheses per beam (doppler.hpp).");
  m.def(
      "live_map_cell_looks",
      [](const py::array_t<float, py::array::c_style | py::array::forcecast>& cell_mean, std::int64_t guard, std::int64_t train, std::int64_t rows,
         double clip) {
        if (cell_mean.ndim() != 2) throw py::value_error("live_map_cell_looks: a map [n_bearing, n_cells]");
        return live::map_cell_looks(cell_mean.data(), cell_mean.shape(0), cell_mean.shape(1), guard, train, rows, clip);
      },
      py::arg("cell_mean"), py::arg("guard"), py::arg("train"), py::arg("rows") = 1, py::arg("clip") = 4.0,
      "The equivalent looks of one row's cell mean measured on a map of cell means (libs/live detector.hpp map_cell_looks; "
      "cfar.noise_model map, sonar-cl0q). NaN when the map has no cell with a whole training window.");
  m.def(
      "live_detector_plan",
      [](const PingRecord& record, std::int64_t n_cells, std::int64_t samples_per_cell, double step, const std::vector<double>& bearings,
         std::int64_t rows, std::int64_t guard_cells, std::int64_t train_cells, bool hann, const py::dict& options) {
        const Keys kw(options);
        live::DetectorOptions o;
        number(kw, "false_alarms_per_ping", o.false_alarms_per_ping);
        if (kw.contains("cell_false_alarms_per_ping") && !kw["cell_false_alarms_per_ping"].is_none()) {
          const double v = kw["cell_false_alarms_per_ping"].cast<double>();
          if (!(std::isfinite(v) && v > 0.0)) throw py::value_error("live_detector_plan: cell_false_alarms_per_ping must be finite and positive");
          o.cell_false_alarms_per_ping = v;
        }
        if (kw.contains("hull_false_alarms_per_ping") && !kw["hull_false_alarms_per_ping"].is_none()) {
          const double v = kw["hull_false_alarms_per_ping"].cast<double>();
          if (!(std::isfinite(v) && v > 0.0)) throw py::value_error("live_detector_plan: hull_false_alarms_per_ping must be finite and positive");
          o.hull_false_alarms_per_ping = v;
        }
        number(kw, "sidelobe_margin_db", o.sidelobe_margin_db);
        number(kw, "sidelobe_floor_db", o.sidelobe_floor_db);
        number(kw, "search_factor", o.search_factor);
        number(kw, "threshold_offset_db", o.threshold_offset_db);
        number(kw, "pedestal_m", o.pedestal_m);
        number(kw, "hull_span_m", o.hull_span_m);
        if (kw.contains("hull_highlights") && !kw["hull_highlights"].is_none()) {
          o.hull_highlights = kw["hull_highlights"].cast<std::int64_t>();
        }
        // Opt-in (sonar-cl0q): cfar.noise_model map counts every hull sample as a draw; noise_looks is the measured looks
        // the chain plans a ping with (map_cell_looks, rounded), left out for a plan made before any map.
        if (kw.contains("noise_model") && !kw["noise_model"].is_none()) {
          const auto v = kw["noise_model"].cast<std::string>();
          if (v != "replica" && v != "map") throw py::value_error("live_detector_plan: noise_model is replica or map");
          o.hull_sample_draws = v == "map";
        }
        number(kw, "noise_looks", o.noise_looks);
        if (live::is_given(o.noise_looks) && !o.hull_sample_draws) throw py::value_error("live_detector_plan: noise_looks is a setting of noise_model map");
        if (kw.contains("range_estimate") && !kw["range_estimate"].is_none()) o.range_estimate = live::parse_range_estimate(kw["range_estimate"].cast<std::string>());
        if (kw.contains("range_edge_correction") && !kw["range_edge_correction"].is_none()) o.range_edge = live::parse_range_edge(kw["range_edge_correction"].cast<std::string>());
        if (kw.contains("background") && !kw["background"].is_none()) o.background = live::parse_cfar_background(kw["background"].cast<std::string>());
        number(kw, "tail_span_m", o.tail_span_m);
        number(kw, "tail_decay_db", o.tail_decay_db);
        if (kw.contains("integrate_cells") && !kw["integrate_cells"].is_none()) o.integrate_cells = kw["integrate_cells"].cast<std::vector<std::int64_t>>();
        double tolerance = live::kDerive;
        number(kw, "row_tolerance_m", tolerance);
        std::int64_t min_elements = 3;
        if (kw.contains("min_row_elements") && !kw["min_row_elements"].is_none()) min_elements = kw["min_row_elements"].cast<std::int64_t>();
        const live::SonarFacts facts = live::sonar_facts(record, live::row_tolerance(record, tolerance), min_elements);
        double merge_m = 0.0;
        if (kw.contains("merge_m") && !kw["merge_m"].is_none()) {
          merge_m = kw["merge_m"].cast<double>();
          o.merge_m = merge_m;
        }
        kw.refuse_unread("live_detector_plan: ");
        // The lines whose maps are added: the array's rows when the chain stacks them (rows > 1), else every channel as one.
        std::vector<std::vector<std::int64_t>> lines;
        if (rows > 1) lines = live::find_rows(record, live::row_tolerance(record, tolerance), min_elements);
        const live::DetectorPlan p = live::plan_detector(record, facts, o, n_cells, samples_per_cell, step, bearings, rows, guard_cells, train_cells, hann, merge_m, lines);
        py::dict out;
        py::list scales;
        for (const live::DetectorScale& s : p.scales) {
          py::dict d;
          d["cells"] = s.cells;
          d["length_m"] = s.length_m;
          d["looks"] = s.looks;
          d["tests"] = s.tests;
          d["search"] = s.search;
          d["pfa"] = s.pfa;
          d["factor"] = s.factor;
          d["weights"] = s.weights;
          scales.append(d);
        }
        out["scales"] = scales;
        if (p.hull.blocks > 0) {
          py::dict hd;
          hd["span_m"] = p.hull.span_m;
          hd["blocks"] = p.hull.blocks;
          hd["block_cells"] = p.hull.block_cells;
          hd["highlights"] = p.hull.highlights;
          hd["guard_cells"] = p.hull.guard_cells;
          hd["looks"] = p.hull.looks;
          hd["tests"] = p.hull.tests;
          hd["search"] = p.hull.search;
          hd["pfa"] = p.hull.pfa;
          hd["cfar_pfa"] = p.hull.cfar_pfa;
          hd["factor"] = p.hull.factor;
          hd["draws"] = p.hull.draws;
          out["hull"] = hd;
        } else {
          out["hull"] = py::none();
        }
        out["rows"] = p.rows;
        out["samples_per_cell"] = p.samples_per_cell;
        out["cell_m"] = p.cell_m;
        out["step_m"] = p.step_m;
        out["resolution_m"] = p.resolution_m;
        out["beams"] = p.beams;
        out["train_looks_per_cell"] = p.train_looks_per_cell;
        out["noise_looks"] = p.noise_looks;
        out["dilation"] = p.dilation;
        if (live::is_given(p.cell_false_alarms_per_ping)) out["cell_false_alarms_per_ping"] = p.cell_false_alarms_per_ping;
        if (live::is_given(p.hull_false_alarms_per_ping)) out["hull_false_alarms_per_ping"] = p.hull_false_alarms_per_ping;
        out["margin"] = p.margin;
        out["aperture_m"] = p.aperture_m;
        out["merge_cells"] = p.merge_cells;
        out["merge_u"] = p.merge_u;
        out["range_envelope"] = py::array_t<double>(static_cast<py::ssize_t>(p.range_envelope.size()), p.range_envelope.data());
        out["bearing_envelope"] = py::array_t<double>(static_cast<py::ssize_t>(p.bearing_envelope.size()), p.bearing_envelope.data());
        out["u_step"] = p.u_step;
        out["source_ratio"] = p.source_ratio;
        out["range_estimate"] = live::range_estimate_name(p.range_estimate);
        out["range_edge_correction"] = live::range_edge_name(p.range_edge);
        out["background"] = live::cfar_background_name(p.background);
        out["tail_span_m"] = p.tail_span_m;
        out["tail_decay_db"] = p.tail_decay_db;
        out["edge_envelope"] = py::array_t<double>(static_cast<py::ssize_t>(p.edge_envelope.size()), p.edge_envelope.data());
        out["edge_step_m"] = p.edge_step_m;
        out["edge_scallop"] = p.edge_scallop;
        out["json"] = p.json();
        return out;
      },
      py::arg("record"), py::arg("n_cells"), py::arg("samples_per_cell"), py::arg("step"), py::arg("bearings"), py::arg("rows") = 1,
      py::arg("guard_cells") = 50, py::arg("train_cells") = 150, py::arg("hann") = true, py::arg("options") = py::dict(),
      "The multiscale detector's plan (libs/live detector.hpp) for a map of n_cells range cells of samples_per_cell samples `step` m apart: "
      "integration lengths, their looks, tests, false-alarm probabilities and thresholds, and the sidelobe envelopes. The C++ chain uses the same function.");
  m.def(
      "live_detector_background",
      [](const py::array_t<float, py::array::c_style | py::array::forcecast>& cell_mean, std::int64_t guard, std::int64_t train,
         const std::string& mode, double train_looks_per_cell) {
        if (cell_mean.ndim() != 2) throw std::invalid_argument("cell_mean must be [n_bearing, n_cells]");
        std::vector<double> level, worth;
        live::detector_background(cell_mean.data(), cell_mean.shape(0), cell_mean.shape(1), guard, train, level, worth,
                                  live::parse_cfar_background(mode), train_looks_per_cell);
        py::array_t<double> out({cell_mean.shape(0), cell_mean.shape(1)});
        std::memcpy(out.mutable_data(), level.data(), level.size() * sizeof(double));
        return py::make_tuple(out, py::array_t<double>(static_cast<py::ssize_t>(worth.size()), worth.data()));
      },
      py::arg("cell_mean"), py::arg("guard"), py::arg("train"), py::arg("mode") = "mean", py::arg("train_looks_per_cell") = 1.0,
      "The multiscale detector's background of each cell (libs/live detector.hpp) and, per range cell, the number of independent "
      "training cells it is worth: the C++ reference the NumPy one (detect.background) is tested against.");
  const auto dict_to_detector_plan = [](const py::dict& plan) {
    live::DetectorPlan p;
    for (const py::handle h : plan["scales"].cast<py::list>()) {
      const py::dict d = h.cast<py::dict>();
      live::DetectorScale c;
      c.cells = d["cells"].cast<std::int64_t>();
      c.length_m = d["length_m"].cast<double>();
      c.looks = d["looks"].cast<double>();
      c.tests = d["tests"].cast<double>();
      c.search = d["search"].cast<double>();
      c.pfa = d["pfa"].cast<double>();
      c.factor = d["factor"].cast<double>();
      c.weights = d["weights"].cast<std::vector<double>>();
      p.scales.push_back(c);
    }
    if (plan.contains("hull") && !plan["hull"].is_none()) {
      const py::dict hd = plan["hull"].cast<py::dict>();
      p.hull.span_m = hd["span_m"].cast<double>();
      p.hull.blocks = hd["blocks"].cast<std::int64_t>();
      p.hull.block_cells = hd["block_cells"].cast<std::int64_t>();
      p.hull.highlights = hd["highlights"].cast<std::int64_t>();
      p.hull.guard_cells = hd["guard_cells"].cast<std::int64_t>();
      p.hull.looks = hd["looks"].cast<double>();
      p.hull.tests = hd["tests"].cast<double>();
      p.hull.search = hd["search"].cast<double>();
      p.hull.pfa = hd["pfa"].cast<double>();
      p.hull.cfar_pfa = hd["cfar_pfa"].cast<double>();
      p.hull.factor = hd["factor"].cast<double>();
    }
    p.rows = plan["rows"].cast<std::int64_t>();
    p.samples_per_cell = plan["samples_per_cell"].cast<std::int64_t>();
    p.cell_m = plan["cell_m"].cast<double>();
    p.step_m = plan["step_m"].cast<double>();
    p.resolution_m = plan["resolution_m"].cast<double>();
    p.beams = plan["beams"].cast<double>();
    p.train_looks_per_cell = plan["train_looks_per_cell"].cast<double>();
    p.margin = plan["margin"].cast<double>();
    p.aperture_m = plan["aperture_m"].cast<double>();
    p.merge_cells = plan["merge_cells"].cast<std::int64_t>();
    p.merge_u = plan["merge_u"].cast<double>();
    p.range_envelope = plan["range_envelope"].cast<std::vector<double>>();
    p.bearing_envelope = plan["bearing_envelope"].cast<std::vector<double>>();
    p.u_step = plan["u_step"].cast<double>();
    p.source_ratio = plan["source_ratio"].cast<double>();
    if (plan.contains("range_estimate")) p.range_estimate = live::parse_range_estimate(plan["range_estimate"].cast<std::string>());
    if (plan.contains("range_edge_correction")) p.range_edge = live::parse_range_edge(plan["range_edge_correction"].cast<std::string>());
    if (plan.contains("background")) p.background = live::parse_cfar_background(plan["background"].cast<std::string>());
    if (plan.contains("tail_span_m")) p.tail_span_m = plan["tail_span_m"].cast<double>();
    if (plan.contains("tail_decay_db")) p.tail_decay_db = plan["tail_decay_db"].cast<double>();
    if (plan.contains("cell_false_alarms_per_ping")) p.cell_false_alarms_per_ping = plan["cell_false_alarms_per_ping"].cast<double>();
    if (plan.contains("hull_false_alarms_per_ping")) p.hull_false_alarms_per_ping = plan["hull_false_alarms_per_ping"].cast<double>();
    if (plan.contains("edge_envelope")) p.edge_envelope = plan["edge_envelope"].cast<std::vector<double>>();
    if (plan.contains("edge_step_m")) p.edge_step_m = plan["edge_step_m"].cast<double>();
    if (plan.contains("edge_scallop")) p.edge_scallop = plan["edge_scallop"].cast<double>();
    return p;
  };
  const auto detections_to_pylist = [](const std::vector<live::Detection>& found) {
    py::list dets;
    for (const live::Detection& d : found) {
      py::dict e;
      e["range_m"] = d.range;
      e["bearing"] = d.bearing;
      e["snr_db"] = d.snr_db;
      e["cells"] = d.cells;
      e["first_range_m"] = d.first_range;
      e["extent_m"] = d.extent;
      e["centroid_range_m"] = d.centroid_range;   // the energy-weighted mean range, whichever range_m reports (D-158)
      py::list arr;
      for (const live::Arrival& a : d.arrivals) arr.append(py::make_tuple(a.range, a.snr_db));
      e["arrivals"] = arr;
      dets.append(e);
    }
    return dets;
  };
  m.def(
      "live_multiscale_detect",
      [dict_to_detector_plan, detections_to_pylist](
          const py::array_t<float, py::array::c_style | py::array::forcecast>& fine,
          const py::array_t<float, py::array::c_style | py::array::forcecast>& cell_mean,
          const std::vector<double>& fine_ranges, const std::vector<double>& cell_ranges, const std::vector<double>& bearings,
          std::int64_t guard, std::int64_t train, const py::dict& plan, Backend backend, std::int64_t fine_offset, int device) {
        if (fine.ndim() != 2 || cell_mean.ndim() != 2 || fine.shape(0) != cell_mean.shape(0)) {
          throw std::invalid_argument("fine [n_bearing, samples] and cell_mean [n_bearing, n_cells]");
        }
        if (guard < 0) throw std::invalid_argument("live_multiscale_detect: guard must be >= 0 cells");
        if (train < 1) throw std::invalid_argument("live_multiscale_detect: train must be >= 1 cell");
        const live::DetectorPlan p = dict_to_detector_plan(plan);
        const std::int64_t n_b = cell_mean.shape(0), n_cells = cell_mean.shape(1), stride = fine.shape(1);
        if (fine_offset < 0 || fine_offset + n_cells * p.samples_per_cell > stride) throw std::invalid_argument("fine holds fewer samples than the cells need");
        live::DetectorCells cells;
        live::multiscale_cells(backend, fine.data(), stride, fine_offset, cell_mean.data(), n_b, n_cells, guard, train, p, cells, device);
        py::dict out;
        const auto grid = [&](const auto& v) {
          using T = typename std::decay_t<decltype(v)>::value_type;
          py::array_t<T> a({n_b, n_cells});
          std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
          return a;
        };
        out["level"] = grid(cells.level);
        out["background"] = grid(cells.background);
        out["peak"] = grid(cells.peak);
        out["flag"] = grid(cells.flag);
        if (!cells.hull_stat.empty()) {
          out["hull_stat"] = grid(cells.hull_stat);
          out["hull_equiv"] = grid(cells.hull_equiv);
        }
        std::vector<float> background;
        const std::vector<live::Detection> found =
            live::multiscale_group(fine.data(), stride, fine_offset, n_b, n_cells, fine_ranges, cell_ranges, bearings, p, cells, background);
        out["detections"] = detections_to_pylist(found);
        return out;
      },
      py::arg("fine"), py::arg("cell_mean"), py::arg("fine_ranges"), py::arg("cell_ranges"), py::arg("bearings"), py::arg("guard"), py::arg("train"),
      py::arg("plan"), py::arg("backend") = Backend::Host, py::arg("fine_offset") = 0, py::arg("device") = 0,
      "The C++ chain's multiscale detector (libs/live detector.hpp) on a map: its statistic on `backend` (multiscale_cells: `level`, "
      "`background`, `peak`, `flag` [n_bearing, n_cells], flags before sidelobes are dropped) and its `detections`. `plan`: live_detector_plan's. "
      "For holding the device's statistic to the host's (tests/python/test_detector_device.py).");
  // D-353: the imaging profile's tables (libs/live imaging_profile.hpp), as the dict core.backproject takes for
  // `refraction=` (recon/profile.py profile_table's form).
  const auto table_dict = [](const live::ImagingTable& t) {
    const recon::BpProfileTable& v = t.view;
    std::vector<py::ssize_t> shape{v.n_zs, v.nz, v.nr};
    if (v.n_az > 1) shape.insert(shape.begin(), v.n_az);
    py::array_t<float> excess(shape), dsin(shape);
    std::memcpy(excess.mutable_data(), t.excess.data(), t.excess.size() * sizeof(float));
    std::memcpy(dsin.mutable_data(), t.dsin.data(), t.dsin.size() * sizeof(float));
    py::dict d;
    if (v.n_az > 1) {
      d["az0"] = v.az0;
      d["daz"] = v.daz;
      d["az_periodic"] = v.az_periodic;
    }
    d["excess"] = excess;
    d["dsin"] = dsin;
    d["zs0"] = v.zs0;
    d["dzs"] = v.dzs;
    d["z0"] = v.z0;
    d["dz"] = v.dz;
    d["r0"] = v.r0;
    d["dr"] = v.dr;
    d["c_ref"] = v.c_ref;
    d["knot_z"] = std::vector<double>(v.knot_z, v.knot_z + v.n_knots);
    d["knot_c"] = std::vector<double>(v.knot_c, v.knot_c + v.n_knots);
    d["angle_margin"] = static_cast<double>(v.angle_margin);
    if (v.zs_exact != 0) d["zs_nodes"] = std::vector<double>(v.zs_nodes, v.zs_nodes + v.n_zs);
    return d;
  };
  m.def("live_refracted_angle_grid", &live::refracted_angle_grid,
        "sim/refraction.py `_angle_grid` in C++ (libs/live imaging_profile.hpp): the launch fan the imaging profile's tables are solved on.");
  m.def(
      "live_profile_table",
      [table_dict](const std::vector<double>& depth, const std::vector<double>& speed, double water_depth,
                   const std::vector<double>& sensor_depths, double c_ref, double max_range, double z_lo, double z_hi, double dr,
                   double dz, double dzs, int max_turns, double tol, double jump_tol, bool allow_exact) {
        std::shared_ptr<const live::ImagingTable> t;
        {
          py::gil_scoped_release release;
          t = live::profile_table(depth, speed, water_depth, sensor_depths, c_ref, max_range, z_lo, z_hi, dr, dz, dzs, max_turns, tol,
                                  jump_tol, allow_exact);
        }
        return table_dict(*t);
      },
      py::arg("depth"), py::arg("speed"), py::arg("water_depth"), py::arg("sensor_depths"), py::arg("c_ref"), py::arg("max_range"),
      py::arg("z_lo"), py::arg("z_hi"), py::arg("dr") = live::kProfileDr, py::arg("dz") = live::kProfileDz,
      py::arg("dzs") = live::kProfileDzs, py::arg("max_turns") = 2, py::arg("tol") = 1e-11, py::arg("jump_tol") = live::kProfileJumpTol,
      py::arg("allow_exact") = true,
      "recon/profile.py `profile_table` in C++ (libs/live imaging_profile.hpp; water_depth NaN: no bed): the live chain's tables.");
  // sonar-iiql: echo time to horizontal range through the record's profile (libs/live range_map.hpp); the Python engine's
  // LiveChain and the C++ chain map with this one class.
  py::class_<live::RangeMapper>(
      m, "LiveRangeMapper",
      "The live chain's echo-time to horizontal-range mapping through the record's sound-speed profile (sonar-iiql; libs/live\n"
      "range_map.hpp). `prepare(record, receive_depth, water_depth)` once a ping (True: mapped; the table cached), then\n"
      "`map(r_flat)` -> (range, correction, sigma, status) with status 'off', 'profile', 'flat_shadow' or 'flat_outside_table'.")
      .def(py::init([](const std::string& mode, double water_depth, double target_depth, double depth_lo, double depth_hi, double step,
                       double max_angle_deg, std::int64_t rays, int max_bounces, double profile_sigma,
                       const std::string& arrival, double bottom_speed, double bottom_density, double bottom_attenuation,
                       double arrival_margin_db) {
             live::RangeMappingOptions o;
             o.mode = mode;
             o.water_depth = water_depth;
             o.target_depth = target_depth;
             o.depth_lo = depth_lo;
             o.depth_hi = depth_hi;
             o.step = step;
             o.max_angle_deg = max_angle_deg;
             o.rays = rays;
             o.max_bounces = max_bounces;
             o.profile_sigma = profile_sigma;
             o.arrival = arrival;
             o.arrival_margin_db = arrival_margin_db;
             o.bottom_speed = bottom_speed;
             o.bottom_density = bottom_density;
             o.bottom_attenuation = bottom_attenuation;
             return live::RangeMapper(o);
           }),
           py::arg("mode") = "auto", py::arg("water_depth") = kNaN, py::arg("target_depth") = kNaN, py::arg("depth_lo") = kNaN,
           py::arg("depth_hi") = kNaN, py::arg("step") = 10.0, py::arg("max_angle_deg") = 30.0, py::arg("rays") = 2001,
           py::arg("max_bounces") = 400, py::arg("profile_sigma") = 0.0,
           py::arg("arrival") = "leading_edge", py::arg("bottom_speed") = 0.0, py::arg("bottom_density") = 0.0, py::arg("bottom_attenuation") = 0.0, py::arg("arrival_margin_db") = 3.0)
      .def(
          "prepare",
          [](live::RangeMapper& r, const PingRecord& record, double receive_depth, double water_depth) {
            py::gil_scoped_release release;
            return r.prepare(record, receive_depth, water_depth);
          },
          py::arg("record"), py::arg("receive_depth"), py::arg("water_depth") = kNaN)
      .def(
          "prepare_section",
          [](live::RangeMapper& r, const PingRecord& record, double receive_depth, double water_depth,
             const EnvironmentSection& section, double min_sigma_floor) {
            py::gil_scoped_release release;
            return r.prepare_section(record, receive_depth, water_depth, section, min_sigma_floor);
          },
          py::arg("record"), py::arg("receive_depth"), py::arg("water_depth") = kNaN,
          py::arg("section") = EnvironmentSection{}, py::arg("min_sigma_floor") = 0.0)
      .def(
          "map",
          [](const live::RangeMapper& r, double r_flat, double margin_db) {
            live::RangeMapResult x;
            {
              py::gil_scoped_release release;
              x = r.map(r_flat, margin_db);
            }
            return py::make_tuple(x.range, x.correction, x.sigma, std::string(live::range_map_status_name(x.status)));
          },
          py::arg("r_flat"), py::arg("margin_db") = std::numeric_limits<double>::infinity())
      .def(
          "map_at_bearing",
          [](const live::RangeMapper& r, double r_flat, double margin_db, double world_bearing_rad) {
            live::RangeMapResult x;
            {
              py::gil_scoped_release release;
              x = r.map_at_bearing(r_flat, margin_db, world_bearing_rad);
            }
            return py::make_tuple(x.range, x.correction, x.sigma, std::string(live::range_map_status_name(x.status)));
          },
          py::arg("r_flat"), py::arg("margin_db") = std::numeric_limits<double>::infinity(),
          py::arg("world_bearing_rad") = 0.0)
      .def_property_readonly("active", &live::RangeMapper::active)
      .def_property_readonly("bed_source", &live::RangeMapper::bed_source)
      .def_property_readonly(
          "depths", &live::RangeMapper::depths,
          "The last table's depths below the surface: [nominal, interval low, interval high] (empty: no table)")
      .def_property_readonly("ready_bearings", &live::RangeMapper::ready_bearings)
      .def_property_readonly("builds", &live::RangeMapper::builds)
      .def(
          "table",
          [](const live::RangeMapper& r) -> py::object {
            const live::RangeMapTable* t = r.table();
            if (t == nullptr) return py::none();
            py::dict d;
            d["c_rec"] = t->c_rec;
            d["receive_depth"] = t->z_r;
            d["depths"] = t->depths;
            d["ranges"] = t->ranges;
            d["t1"] = t->t1;
            d["arrivals"] = t->arrivals;
            return d;
          },
          "The last prepared table (None when off): depths (nominal first), ranges, one-way first-arrival times [depth][range].");
  // D-420: the live chain's range-dependent environment; the Python engine's LiveChain and the C++ chain resolve with it.
  py::class_<live::EnvironmentSectionState>(
      m, "LiveEnvironmentSection",
      "The live chain's range-dependent section this ping (D-420; libs/live environment_section.hpp). Built from the flat\n"
      "`environment*` options (a dict of key -> text, as live.environment_options makes them); `update(record, x, y,\n"
      "own_depth, max_range)` once a ping (True: a section is in use), then `ray_depth` / `depth_sigma` along world bearings.")
      .def(py::init([](const py::dict& options) {
             live::EnvironmentOptions o;
             for (const auto& kv : options) {
               const std::string k = py::str(kv.first), v = py::str(kv.second);
               if (!live::set_environment_option(o, k, v)) throw std::invalid_argument("LiveEnvironmentSection: unknown option '" + k + "'");
             }
             return live::EnvironmentSectionState(o);
           }),
           py::arg("options") = py::dict())
      .def("update", &live::EnvironmentSectionState::update, py::arg("record"), py::arg("x"), py::arg("y"), py::arg("own_depth"),
           py::arg("max_range"))
      .def("ladder_profile", [](const live::EnvironmentSectionState& e, const live::SoundSpeedLadder& l,
                                double bearing, double own, double sound, double water, double gradient_sigma) {
        return ladder_dict(e.ladder_profile(l, bearing, own, sound, water, gradient_sigma));
      })
      .def_property_readonly("digest", &live::EnvironmentSectionState::hash)
      .def_property_readonly("active", &live::EnvironmentSectionState::active)
      .def_property_readonly("source", &live::EnvironmentSectionState::source)
      .def_property_readonly("check", &live::EnvironmentSectionState::check)
      .def_property_readonly("misfit", &live::EnvironmentSectionState::misfit)
      .def_property_readonly("misfit_sigma", &live::EnvironmentSectionState::misfit_sigma)
      .def_property_readonly("sigma_floor", &live::EnvironmentSectionState::sigma_floor)
      .def_property_readonly("section", &live::EnvironmentSectionState::section)
      .def("ray_depth", &live::EnvironmentSectionState::ray_depth, py::arg("own_depth"), py::arg("level"), py::arg("slant"),
           py::arg("world_bearing"), py::arg("sound_speed"))
      .def("depth_sigma", &live::EnvironmentSectionState::depth_sigma, py::arg("own_depth"), py::arg("level"), py::arg("slant"),
           py::arg("world_bearing"), py::arg("gradient_sigma"), py::arg("nonlinear"), py::arg("sound_speed"))
      .def("report_json", &live::EnvironmentSectionState::report_json);
  m.def(
      "live_environment_option_pairs",
      [](const py::dict& options) {
        live::EnvironmentOptions o;
        for (const auto& kv : options) {
          const std::string k = py::str(kv.first), v = py::str(kv.second);
          if (!live::set_environment_option(o, k, v)) throw std::invalid_argument("environment: unknown option '" + k + "'");
        }
        live::check_environment_options(o);
        return live::environment_option_pairs(o);
      },
      py::arg("options"), "Check flat environment* options (environment_section.hpp) and give them back as (key, value) pairs.");
  m.def("live_slice_environment_grid",
        [](const std::vector<double>& north, const std::vector<double>& east, const std::vector<double>& depth,
           const std::vector<double>& speed, const std::vector<double>& sigma, const std::vector<double>& bathymetry, double x,
           double y, double max_range, double azimuth_step_deg, double range_step) {
          live::EnvironmentGrid g;
          g.north = north;
          g.east = east;
          g.depth = depth;
          g.speed = speed;
          g.sigma = sigma;
          g.bathymetry = bathymetry;
          return live::slice_environment_grid(g, x, y, max_range, azimuth_step_deg, range_step);
        },
        py::arg("north"), py::arg("east"), py::arg("depth"), py::arg("speed"), py::arg("sigma") = std::vector<double>{},
        py::arg("bathymetry") = std::vector<double>{}, py::arg("x") = 0.0, py::arg("y") = 0.0, py::arg("max_range") = 1000.0,
        py::arg("azimuth_step_deg") = 15.0, py::arg("range_step") = 0.0);
  py::class_<live::ImagingProfile, std::shared_ptr<live::ImagingProfile>>(
      m, "LiveImagingProfile",
      "The live chain's sound-speed profile for its map (D-353; libs/live imaging_profile.hpp): `table(record, points)` gives the\n"
      "kernel's tables for a record and its map's points [n, 3] (cached by what they need), as the dict core.backproject takes\n"
      "for `refraction=`. The Python engine's LiveChain and the C++ chain build their tables with this one class.")
      .def(py::init<const EnvironmentSection&, double, double>(), py::arg("section"), py::arg("water_depth"), py::arg("surface_z"))
      .def(py::init<std::vector<double>, std::vector<double>, double, double, bool, double>(), py::arg("depth"), py::arg("speed"),
           py::arg("water_depth") = kNaN, py::arg("surface_z") = 0.0, py::arg("anchor_local") = true, py::arg("anchor_decay_m") = 0.0)
      .def(
          "table",
          [table_dict](live::ImagingProfile& p, const PingRecord& record,
                       const py::array_t<double, py::array::c_style | py::array::forcecast>& points) {
            if (points.ndim() != 2 || points.shape(1) != 3) throw py::value_error("LiveImagingProfile.table: points [n, 3]");
            std::vector<Vec3d> pts(static_cast<std::size_t>(points.shape(0)));
            const double* q = points.data();
            for (std::size_t i = 0; i < pts.size(); ++i) pts[i] = Vec3d(q[3 * i], q[3 * i + 1], q[3 * i + 2]);
            std::shared_ptr<const live::ImagingTable> t;
            {
              py::gil_scoped_release release;
              t = p.table(record, pts);
            }
            return table_dict(*t);
          },
          py::arg("record"), py::arg("points"))
      .def(
          "table_for_grid",
          [table_dict](live::ImagingProfile& p, const PingRecord& record,
                       const py::array_t<double, py::array::c_style | py::array::forcecast>& origin,
                       const py::array_t<double, py::array::c_style | py::array::forcecast>& dirs,
                       const std::vector<double>& fine_ranges) {
            if (origin.ndim() != 1 || origin.shape(0) != 3) throw py::value_error("LiveImagingProfile.table_for_grid: origin [3]");
            if (dirs.ndim() != 2 || dirs.shape(1) != 3) throw py::value_error("LiveImagingProfile.table_for_grid: dirs [n_b, 3]");
            const double* o = origin.data();
            const Vec3d org(o[0], o[1], o[2]);
            std::vector<Vec3d> ds(static_cast<std::size_t>(dirs.shape(0)));
            const double* q = dirs.data();
            for (std::size_t i = 0; i < ds.size(); ++i) ds[i] = Vec3d(q[3 * i], q[3 * i + 1], q[3 * i + 2]);
            std::shared_ptr<const live::ImagingTable> t;
            {
              py::gil_scoped_release release;
              t = p.table_for_grid(record, org, ds, fine_ranges);
            }
            return table_dict(*t);
          },
          py::arg("record"), py::arg("origin"), py::arg("dirs"), py::arg("fine_ranges"))
      .def(
          "fallbacks",
          [](live::ImagingProfile& p, const PingRecord& record, const py::array_t<double, py::array::c_style | py::array::forcecast>& points) {
            if (points.ndim() != 2 || points.shape(1) != 3) throw py::value_error("LiveImagingProfile.fallbacks: points [n, 3]");
            std::vector<Vec3d> pts(static_cast<std::size_t>(points.shape(0)));
            const double* q = points.data();
            for (std::size_t i = 0; i < pts.size(); ++i) pts[i] = Vec3d(q[3 * i], q[3 * i + 1], q[3 * i + 2]);
            py::gil_scoped_release release;
            return live::ImagingProfile::fallback_count(*p.table(record, pts), record, pts);
          },
          py::arg("record"), py::arg("points"),
          "Map points of `points` held at the straight line on either leg (no boundary-free path through the profile).")
      .def(
          "fallbacks_for_grid",
          [](live::ImagingProfile& p, const PingRecord& record,
             const py::array_t<double, py::array::c_style | py::array::forcecast>& origin,
             const py::array_t<double, py::array::c_style | py::array::forcecast>& dirs,
             const std::vector<double>& fine_ranges) {
            if (origin.ndim() != 1 || origin.shape(0) != 3) throw py::value_error("LiveImagingProfile.fallbacks_for_grid: origin [3]");
            if (dirs.ndim() != 2 || dirs.shape(1) != 3) throw py::value_error("LiveImagingProfile.fallbacks_for_grid: dirs [n_b, 3]");
            const double* o = origin.data();
            const Vec3d org(o[0], o[1], o[2]);
            std::vector<Vec3d> ds(static_cast<std::size_t>(dirs.shape(0)));
            const double* q = dirs.data();
            for (std::size_t i = 0; i < ds.size(); ++i) ds[i] = Vec3d(q[3 * i], q[3 * i + 1], q[3 * i + 2]);
            py::gil_scoped_release release;
            return live::ImagingProfile::fallback_count_for_grid(*p.table_for_grid(record, org, ds, fine_ranges), record, org, ds,
                                                                 fine_ranges);
          },
          py::arg("record"), py::arg("origin"), py::arg("dirs"), py::arg("fine_ranges"),
          "O(n_b) / block-culled counterpart of `fallbacks` over `origin + dirs[b] * fine_ranges[s]`.")
      .def("sample_range", &live::ImagingProfile::sample_range, py::arg("record"), py::arg("range_m"), py::arg("bearing"),
           "Apparent travel-time range 0.5 * c * tau corresponding to map range `range_m` along `bearing` (D-353/D-362).")
      .def_property_readonly("builds", &live::ImagingProfile::builds, "Tables built so far.");

  struct PyLiveGpuMapRunner {
    Backend backend = Backend::Cuda;
    int device = 0;
    std::shared_ptr<live::PlainCudaGraphCache> cuda_cache;
    std::shared_ptr<live::SweepBankDeviceMaps> last_dm;
    std::int64_t last_n_b = 0;
    std::int64_t last_kept_cells = 0;
    std::int64_t last_fine_stride = 0;
    std::int64_t last_fine_offset = 0;
    std::uint64_t graph_launches = 0;

    PyLiveGpuMapRunner(Backend b, int dev) : backend(b), device(dev) {}
  };

  py::class_<PyLiveGpuMapRunner>(
      m, "LiveGpuMapRunner",
      "Device-resident backprojection power map + multiscale detector runner for Python LiveChain on CUDA / Metal (sonar-cqy6).")
      .def(py::init<Backend, int>(), py::arg("backend") = Backend::Cuda, py::arg("device") = 0)
      .def(
          "run",
          [](PyLiveGpuMapRunner& self, const std::vector<const PingRecord*>& row_records, const std::vector<double>& bearings,
             const std::vector<double>& fine_ranges, std::int64_t n_cells, std::int64_t cell_samples, std::int64_t skip_cells,
             bool hann, bool cell_peak, bool cuda_graph, std::shared_ptr<live::ImagingProfile> imaging) {
            if (row_records.empty()) throw py::value_error("LiveGpuMapRunner.run: row_records must not be empty");
            const auto n_b = static_cast<std::int64_t>(bearings.size());
            const std::int64_t kept_cells = std::max<std::int64_t>(n_cells - skip_cells, 0);
            std::vector<float> full_cells;
            std::int64_t fallbacks = 0;
            {
              py::gil_scoped_release release;
              std::vector<live::MapGeometry> geometries;
              std::vector<recon::BpInputs> row_inputs;
              geometries.reserve(row_records.size());
              row_inputs.reserve(row_records.size());
              for (const PingRecord* rec : row_records) {
                geometries.push_back(live::map_geometry(*rec, bearings, hann));
                const std::vector<std::vector<float>> weights(1, geometries.back().weights);
                const std::vector<const PingRecord*> pings{rec};
                row_inputs.push_back(recon::make_inputs(pings, &weights));
              }
              std::vector<std::shared_ptr<const live::ImagingTable>> row_tables;
              std::vector<const recon::BpProfileTable*> row_profiles;
              std::vector<std::uint64_t> row_table_ids;
              if (imaging != nullptr) {
                row_tables.reserve(geometries.size());
                row_profiles.reserve(geometries.size());
                row_table_ids.reserve(geometries.size());
                for (std::size_t k = 0; k < geometries.size(); ++k) {
                  std::shared_ptr<const live::ImagingTable> tbl =
                      imaging->table_for_grid(*row_records[k], geometries[k], fine_ranges);
                  fallbacks += live::ImagingProfile::fallback_count_for_grid(*tbl, *row_records[k], geometries[k], fine_ranges);
                  row_profiles.push_back(&tbl->view);
                  row_table_ids.push_back(tbl->id);
                  row_tables.push_back(std::move(tbl));
                }
              }
              if (self.backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
                self.last_dm = live::backprojection_power_metal_resident(
                    row_inputs, geometries, fine_ranges, n_cells, cell_samples, skip_cells, cell_peak, true, self.device,
                    full_cells, imaging ? &row_profiles : nullptr, imaging ? &row_table_ids : nullptr);
#else
                throw std::runtime_error("LiveGpuMapRunner: built without the Metal backend");
#endif
              } else {
#if SONAR_HAVE_CUDA
                if (!self.cuda_cache) self.cuda_cache = live::plain_cuda_graph_cache_create();
                if (cuda_graph) {
                  self.last_dm = live::backprojection_power_cuda_graph(
                      *self.cuda_cache, row_inputs, geometries, fine_ranges, n_cells, cell_samples, skip_cells, cell_peak,
                      true, self.device, full_cells, self.graph_launches, imaging ? &row_profiles : nullptr,
                      imaging ? &row_table_ids : nullptr);
                } else {
                  self.last_dm = live::backprojection_power_cuda_resident(
                      row_inputs, geometries, fine_ranges, n_cells, cell_samples, skip_cells, cell_peak, true, self.device,
                      full_cells, imaging ? &row_profiles : nullptr, imaging ? &row_table_ids : nullptr,
                      self.cuda_cache.get());
                }
#else
                throw std::runtime_error("LiveGpuMapRunner: built without the CUDA backend");
#endif
              }
              self.last_n_b = n_b;
              self.last_kept_cells = kept_cells;
              self.last_fine_stride = n_cells * cell_samples;
              self.last_fine_offset = skip_cells * cell_samples;
            }
            py::array_t<float> power_out({static_cast<py::ssize_t>(n_b), static_cast<py::ssize_t>(kept_cells)});
            float* dst = power_out.mutable_data();
            for (std::int64_t b = 0; b < n_b; ++b) {
              std::copy_n(full_cells.data() + b * n_cells + skip_cells, kept_cells, dst + b * kept_cells);
            }
            return py::make_tuple(power_out, fallbacks);
          },
          py::arg("row_records"), py::arg("bearings"), py::arg("fine_ranges"), py::arg("n_cells"), py::arg("cell_samples"),
          py::arg("skip_cells"), py::arg("hann"), py::arg("cell_peak"), py::arg("cuda_graph"), py::arg("imaging") = nullptr)
      .def(
          "multiscale_detect",
          [dict_to_detector_plan, detections_to_pylist](
              PyLiveGpuMapRunner& self, const py::array_t<float, py::array::c_style | py::array::forcecast>& cell_mean,
              const std::vector<double>& fine_ranges_full, const std::vector<double>& cell_ranges_kept,
              const std::vector<double>& bearings, std::int64_t guard, std::int64_t train, const py::dict& plan_dict) {
            if (self.last_dm == nullptr) throw std::runtime_error("LiveGpuMapRunner.multiscale_detect: no resident map available");
            const live::DetectorPlan p = dict_to_detector_plan(plan_dict);
            const std::int64_t n_b = cell_mean.shape(0), n_cells = cell_mean.shape(1);
            const float* cm_ptr = cell_mean.data();
            std::vector<live::Detection> found;
            std::vector<float> bg_vec;
            {
              py::gil_scoped_release release;
              live::DetectorCells statistic;
              statistic.with_level = false;
              live::multiscale_cells(self.backend, nullptr, self.last_fine_stride, self.last_fine_offset, cm_ptr, n_b, n_cells,
                                     guard, train, p, statistic, self.device, nullptr, self.last_dm.get());
              std::vector<float> flagged_fine;
              const float* group_fine_ptr = nullptr;
              if (self.backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
                group_fine_ptr = live::fine_ptr_metal(*self.last_dm);
#endif
              } else {
                live::download_flagged_fine_rows(*self.last_dm, statistic.flag.data(), flagged_fine);
                group_fine_ptr = flagged_fine.empty() ? nullptr : flagged_fine.data();
              }
              found = live::multiscale_group(group_fine_ptr, self.last_fine_stride, self.last_fine_offset, n_b, n_cells,
                                             fine_ranges_full, cell_ranges_kept, bearings, p, statistic, bg_vec);
            }
            py::array_t<float> bg_out({static_cast<py::ssize_t>(n_b), static_cast<py::ssize_t>(n_cells)});
            if (!bg_vec.empty()) std::memcpy(bg_out.mutable_data(), bg_vec.data(), bg_vec.size() * sizeof(float));
            return py::make_tuple(detections_to_pylist(found), bg_out);
          },
          py::arg("cell_mean"), py::arg("fine_ranges_full"), py::arg("cell_ranges_kept"), py::arg("bearings"),
          py::arg("guard"), py::arg("train"), py::arg("plan"))
      .def("download_fine",
           [](PyLiveGpuMapRunner& self) {
             if (self.last_dm == nullptr) throw std::runtime_error("LiveGpuMapRunner.download_fine: no resident map available");
             const std::int64_t n_cols = self.last_fine_stride - self.last_fine_offset;
             py::array_t<float> out({static_cast<py::ssize_t>(self.last_n_b), static_cast<py::ssize_t>(n_cols)});
             float* dst = out.mutable_data();
             if (self.backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
               const float* src = live::fine_ptr_metal(*self.last_dm);
               for (std::int64_t b = 0; b < self.last_n_b; ++b) {
                 std::memcpy(dst + b * n_cols, src + b * self.last_fine_stride + self.last_fine_offset,
                             static_cast<std::size_t>(n_cols) * sizeof(float));
               }
#else
               throw std::runtime_error("LiveGpuMapRunner.download_fine: built without Metal");
#endif
             } else {
               std::vector<float> tmp;
               {
                 py::gil_scoped_release release;
                 live::download_device_maps_fine(*self.last_dm, tmp);
               }
               std::memcpy(dst, tmp.data(), tmp.size() * sizeof(float));
             }
             return out;
           })
      .def("fine_power_dlpack",
           [](const PyLiveGpuMapRunner& self) {
#if SONAR_HAVE_CUDA
             if (self.backend == Backend::Cuda && self.last_dm != nullptr) {
               return live::device_maps_fine_dlpack(self.last_dm);
             }
#elif defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
             if (self.backend == Backend::Metal && self.last_dm != nullptr) {
               return live::device_maps_fine_dlpack_metal(self.last_dm);
             }
#endif
             throw std::runtime_error("LiveChain.fine_power_dlpack: no device fine power map available");
           })
      .def("reset_current", [](PyLiveGpuMapRunner& self) { self.last_dm.reset(); })
      .def_property_readonly("cuda_graph_launches", [](const PyLiveGpuMapRunner& self) { return self.graph_launches; });
  m.def(
      "live_beam_samples",
      [](const PingRecord& record, const std::vector<double>& ranges, double bearing, bool hann, Backend backend) {
        const std::vector<std::complex<float>> z = live::beam_samples(record, ranges, bearing, hann, backend);
        py::array_t<std::complex<float>> out(static_cast<py::ssize_t>(z.size()));
        std::memcpy(out.mutable_data(), z.data(), z.size() * sizeof(std::complex<float>));
        return out;
      },
      py::arg("record"), py::arg("ranges"), py::arg("bearing"), py::arg("hann") = true, py::arg("backend") = Backend::Host,
      "The compressed, beamformed complex samples of a prepared record at `ranges` (m) along one bearing (rad): what the chain's map is the "
      "squared magnitude of (libs/live chain.hpp, beam_samples). For the arrival structure inside a detection: its first_range_m, extent_m, bearing.");
  m.def("live_sample_correlation", [](const PingRecord& record, double step, std::int64_t n) {
          return live::sample_correlation(record.transmit.waveform, record.environment.sound_speed, step, n);
        }, py::arg("record"), py::arg("step"), py::arg("n"),
        "Amplitude correlation of the compressed pulse between map samples `step` m apart, lags 0..n-1.");
  m.def("live_pulse_power", [](const PingRecord& record, double step, std::int64_t n, bool near) {
          return live::pulse_power(record.transmit.waveform, record.environment.sound_speed, step, n, near);
        }, py::arg("record"), py::arg("step"), py::arg("n"), py::arg("near") = true,
        "The compressed pulse's power (peak 1) at j step m from its peak, j = 0..n-1, on the near (or far) side: the envelope "
        "cfar.range_edge_correction pulse is built from (libs/live detector.hpp pulse_power).");
  m.def("live_row_tolerance", &live::row_tolerance, py::arg("record"), py::arg("given") = live::kDerive,
        "Elements within this of one line are one row: `given`, or 2 cm, or a quarter of the shortest wavelength when less.");
  m.def("live_sync_tolerance", &live::sync_tolerance, py::arg("given_us"), py::arg("top_frequency"),
        "What two boards must agree within, s: given_us microseconds if positive, else a twentieth of a period.");
  m.def("live_stream_buffer_bytes", &live::stream_buffer_bytes, py::arg("template_record"), py::arg("sample_bytes") = 3, py::arg("given") = 0,
        "The receive buffer to ask for: `given` if positive, else the larger of 8 MB and half a second of the board stream.");
  m.def("live_stream_bytes_per_second", &live::stream_bytes_per_second, py::arg("template_record"), py::arg("sample_bytes") = 3);

  m.def("live_find_rows", &live::find_rows, py::arg("record"), py::arg("tolerance") = 0.02, py::arg("min_elements") = 3,
        "Channel rows of each line of the receive array (elevation.hpp).");
  m.def(
      "live_passive_elevation",
      [](const PingRecord& record, const std::vector<std::vector<std::int64_t>>& rows, double bearing, double f_low, double f_high,
         std::int64_t n_fft, std::int64_t hop, std::int64_t first, std::int64_t n_blocks, double first_deg, double last_deg,
         double step_deg, const std::string& look) {
        if (look != "starboard" && look != "port" && look != "boresight") {
          throw std::invalid_argument("look must be 'starboard', 'port' or 'boresight', got '" + look + "'");
        }
        const bool sb = live::look_starboard(record, live::array_axes(record).across, look != "port", look == "boresight");
        const live::PassiveElevation e = live::passive_elevation(record, rows, bearing, f_low, f_high, n_fft, hop, first, n_blocks,
                                                                 first_deg, last_deg, step_deg, sb);
        return py::make_tuple(e.elevation, e.quality);
      },
      py::arg("record"), py::arg("rows"), py::arg("bearing"), py::arg("f_low"), py::arg("f_high"), py::arg("n_fft") = 1024,
      py::arg("hop") = 512, py::arg("first") = 0, py::arg("n_blocks") = -1, py::arg("first_deg") = -30.0, py::arg("last_deg") = 30.0,
      py::arg("step_deg") = 0.5, py::arg("look") = "starboard",
      "Elevation (rad, array frame, up positive) and quality of a noise source at a cone bearing, from stacked rows.");
  m.def("live_ray_depth", &live::ray_depth, py::arg("receiver_depth"), py::arg("elevation"), py::arg("slant_range"),
        py::arg("ssp_depth"), py::arg("ssp_speed"), py::arg("water_depth") = 0.0, py::arg("sound_speed") = 0.0,
        "Depth an arrival started at, back along the ray through a sound-speed profile (elevation.hpp).");
  m.def(
      "live_fold_depth",
      [](double z, double water_depth, double surface_z) {
        const auto f = live::fold_depth(z, water_depth, surface_z);
        return py::make_tuple(f.first, f.second);
      },
      py::arg("z"), py::arg("water_depth"), py::arg("surface_z") = 0.0);

  m.def(
      "live_options_from_text",
      [](const std::string& text) {
        live::ChainOptions c;
        live::PassiveOptions p;
        live::program_defaults(c, p);
        std::istringstream in(text);
        live::read_options(c, p, in);
        return live::options_json(c);
      },
      py::arg("text"),
      "key=value lines (one per line, # comments) read as build/bin/sonar_live reads --options (options.hpp), and the active "
      "chain they give as LiveChainCpp.options() writes it.");

  py::class_<live::LiveChain>(m, "LiveChainCpp",
                              "The C++ live chain (libs/live chain.hpp), built from one dict of options: the flat keys\n"
                              "gpusonar.live.cpp_chain_options makes from a deployment file's chain section. Units are SI as\n"
                              "the C++ fields hold them, not as the deployment file or sonar_live's key=value names give them.\n"
                              "In radians although the name has no unit suffix (the deployment file and sonar_live take degrees\n"
                              "under a _deg name):\n"
                              "  tracker_bearing_sigma (rad; file tracker.bearing_sigma_deg),\n"
                              "  multipath_bearing (rad; file classify.multipath.bearing_deg),\n"
                              "  classify_max_fit_rms_bearing (rad; file classify.max_fit_rms_bearing_deg),\n"
                              "  elevation.sector_margin (rad; file elevation.sector_from_depth.margin_deg),\n"
                              "  elevation.sector_rays_margin (rad; file elevation.sector_from_rays.margin_deg),\n"
                              "  elevation.roll_sigma (rad; file elevation.roll_sigma_deg),\n"
                              "  elevation.attitude_rate_sigma (rad/s; file elevation.attitude_rate_sigma_deg_s).\n"
                              "Also radians: the grazing angles of the surface_loss_grazing lists in `coverage` and\n"
                              "`multipath_depth`. Keys ending in _deg (bearing_*_deg, sbl_grid_step_deg, elevation first_deg,\n"
                              "last_deg, step_deg) are degrees.\n"
                              "A key it does not read, at the top or in a section (elevation, elevation.profile, decimate,\n"
                              "blanking, sync, multipath_depth, coverage), is refused: ValueError naming it and the nearest\n"
                              "key it does read (sonar-6hf).")
      .def(py::init([parse_py_walls](const py::dict& given) {
        const Keys kw(given);   // every key looked up is recorded; any other is refused below (sonar-6hf)
        live::ChainOptions o;
        auto get = [&](const char* k, double& v) {
          if (kw.contains(k)) v = kw[k].cast<double>();
        };
        get("bearing_first_deg", o.bearing_first_deg);
        get("bearing_last_deg", o.bearing_last_deg);
        get("bearing_step_deg", o.bearing_step_deg);
        get("range_cell_m", o.range_cell_m);
        get("cfar_pfa", o.cfar_pfa);
        get("cfar_guard_m", o.cfar_guard_m);
        get("cfar_train_m", o.cfar_train_m);
        get("min_snr_db", o.min_snr_db);
        get("sbl_grid_step_deg", o.sbl_grid_step_deg);
        get("sbl_min_snr_db", o.sbl.min_snr_db);
        get("sbl_min_contrast_db", o.sbl_min_contrast_db);
        get("sbl_tolerance", o.sbl.tolerance);
        if (kw.contains("sbl_max_iterations")) o.sbl.max_iterations = kw["sbl_max_iterations"].cast<std::int32_t>();
        if (kw.contains("sbl_max_gates")) o.sbl_max_gates = kw["sbl_max_gates"].cast<std::int64_t>();
        get("sbl_dynamic_range_db", o.sbl.dynamic_range_db);
        get("tracker_range_sigma", o.tracker.range_sigma);
        get("tracker_bearing_sigma", o.tracker.bearing_sigma);
        get("tracker_process_noise", o.tracker.process_noise);
        get("tracker_initial_speed_sigma", o.tracker.initial_speed_sigma);
        get("classify_min_speed", o.classify.min_speed);
        get("classify_static_speed", o.classify.static_speed);
        get("classify_max_fit_rms", o.classify.max_fit_rms);
        get("classify_outlier_alpha", o.classify.outlier_alpha);
        if (kw.contains("classify_max_step_fraction")) {
          const double f = kw["classify_max_step_fraction"].is_none() ? 0.0 : kw["classify_max_step_fraction"].cast<double>();
          if (!(std::isfinite(f) && f >= 0.0 && f <= 1.0)) throw py::value_error("classify_max_step_fraction: from 0 (off) to 1");
          o.classify.max_step_fraction = f;
        }
        if (kw.contains("classify_max_fit_rms_bearing")) {     // left out: derived; given, a finite angle, 0 (off) or more
          const double b = kw["classify_max_fit_rms_bearing"].cast<double>();
          if (!(std::isfinite(b) && b >= 0.0)) throw py::value_error("classify_max_fit_rms_bearing: a finite angle, 0 (off) or more (leave the key out to derive it)");
          o.classify.max_fit_rms_bearing = b;
        }
        if (kw.contains("classify_min_mover_cells")) {        // off unless given; given, zero or more cells
          const double m = kw["classify_min_mover_cells"].cast<double>();
          if (!(m >= 0.0)) throw py::value_error("classify_min_mover_cells: zero or more cells (leave the key out for off)");
          o.classify.min_mover_cells = m;
        }
        if (kw.contains("classify_row_snr_db")) throw py::value_error("classify_row_snr_db: the live chain never runs the row (corridor) test, so this rule would do nothing there; it applies only to classify_tracks with linear (the gallery)");
        if (kw.contains("classify_walls")) o.classify.walls = parse_py_walls(kw["classify_walls"]);
        get("multipath_max_excess_range", o.classify.multipath_max_excess_range);
        get("multipath_bearing", o.classify.multipath_bearing);
        get("multipath_velocity", o.classify.multipath_velocity);
        if (kw.contains("tracker_confirm_hits")) o.tracker.confirm_hits = kw["tracker_confirm_hits"].cast<std::int64_t>();
        if (kw.contains("tracker_association")) o.tracker.association = live::parse_association(kw["tracker_association"].cast<std::string>());
        if (kw.contains("tracker_max_misses")) o.tracker.max_misses = kw["tracker_max_misses"].cast<std::int64_t>();
        if (kw.contains("tracker_ping_interval_s")) {        // off unless given; given, seconds above 0 (sonar-4bs)
          const double s = kw["tracker_ping_interval_s"].cast<double>();
          if (!(std::isfinite(s) && s > 0.0)) throw py::value_error("tracker_ping_interval_s: seconds above 0 (leave the key out for off)");
          o.tracker_ping_interval_s = s;
        }
        if (kw.contains("tracker_range_rate")) {             // D5 (opt-in); the classifier's rule follows the tracker's option
          o.tracker.range_rate = live::parse_range_rate(kw["tracker_range_rate"].cast<std::string>());
          o.classify.range_rate = o.tracker.range_rate != live::RangeRate::Off;
        }
        if (kw.contains("tracker_range_rate_from")) {
          const auto from = kw["tracker_range_rate_from"].cast<std::string>();
          if (from != "tone" && from != "any") throw py::value_error("tracker_range_rate_from: tone or any");
          o.tracker_range_rate_tone_only = from == "tone";
        }
        if (kw.contains("tracker_range_rate_nav_sigma_m_s")) {
          const double s = kw["tracker_range_rate_nav_sigma_m_s"].cast<double>();
          if (!(std::isfinite(s) && s >= 0.0)) throw py::value_error("tracker_range_rate_nav_sigma_m_s: m/s, finite, zero or more");
          o.tracker_range_rate_nav_sigma = s;
        }
        if (kw.contains("tracker_jpda_pd")) {
          if (py::isinstance<py::bool_>(kw["tracker_jpda_pd"])) throw py::value_error("tracker_jpda_pd: in (0, 1)");
          const double pd = kw["tracker_jpda_pd"].cast<double>();
          if (!(std::isfinite(pd) && pd > 0.0 && pd < 1.0)) throw py::value_error("tracker_jpda_pd: in (0, 1)");
          o.tracker.jpda_pd = pd;
        }
        if (kw.contains("tracker_jpda_clutter_density")) {
          if (py::isinstance<py::bool_>(kw["tracker_jpda_clutter_density"])) throw py::value_error("tracker_jpda_clutter_density: positive finite number");
          const double lc = kw["tracker_jpda_clutter_density"].cast<double>();
          if (!(std::isfinite(lc) && lc > 0.0)) throw py::value_error("tracker_jpda_clutter_density: positive finite number");
          o.tracker.jpda_clutter_density = lc;
        }
        if (kw.contains("tracker_bearing_sigma_snr")) {
          if (!py::isinstance<py::bool_>(kw["tracker_bearing_sigma_snr"])) throw py::value_error("tracker_bearing_sigma_snr: true or false");
          o.tracker.bearing_sigma_snr = kw["tracker_bearing_sigma_snr"].cast<bool>();
        }
        if (kw.contains("sbl_max_sources")) o.sbl.max_sources = kw["sbl_max_sources"].cast<std::int32_t>();
        if (kw.contains("gate_fft")) o.gate_fft = kw["gate_fft"].cast<std::int64_t>();
        if (kw.contains("multipath")) o.classify.multipath = kw["multipath"].cast<bool>();
        if (kw.contains("multipath_static")) o.classify.multipath_static = kw["multipath_static"].cast<bool>();
        if (kw.contains("sbl_kernels")) o.sbl.kernels = kw["sbl_kernels"].cast<bool>();
        if (kw.contains("hann")) o.hann = kw["hann"].cast<bool>();
        if (kw.contains("starboard")) o.starboard = kw["starboard"].cast<bool>();
        if (kw.contains("look_boresight")) o.look_boresight = kw["look_boresight"].cast<bool>();   // look: boresight (sonar-tpex)
        if (kw.contains("doa")) o.doa = kw["doa"].cast<std::string>();
        if (kw.contains("cell_peak")) o.cell_peak = kw["cell_peak"].cast<bool>();
        if (kw.contains("cell_multiscale")) o.cell_multiscale = kw["cell_multiscale"].cast<bool>();
        get("cfar_false_alarms_per_ping", o.detector.false_alarms_per_ping);
        if (kw.contains("cfar_cell_false_alarms_per_ping") && !kw["cfar_cell_false_alarms_per_ping"].is_none()) {
          const double v = kw["cfar_cell_false_alarms_per_ping"].cast<double>();
          if (!(std::isfinite(v) && v > 0.0)) throw py::value_error("cfar_cell_false_alarms_per_ping: finite, above 0");
          o.detector.cell_false_alarms_per_ping = v;
        }
        if (kw.contains("cfar_hull_false_alarms_per_ping") && !kw["cfar_hull_false_alarms_per_ping"].is_none()) {
          const double v = kw["cfar_hull_false_alarms_per_ping"].cast<double>();
          if (!(std::isfinite(v) && v > 0.0)) throw py::value_error("cfar_hull_false_alarms_per_ping: finite, above 0");
          o.detector.hull_false_alarms_per_ping = v;
        }
        get("cfar_sidelobe_margin_db", o.detector.sidelobe_margin_db);
        get("cfar_sidelobe_floor_db", o.detector.sidelobe_floor_db);
        get("cfar_search_factor", o.detector.search_factor);
        get("cfar_merge_m", o.detector.merge_m);
        get("cfar_hull_span_m", o.detector.hull_span_m);
        if (kw.contains("cfar_hull_highlights") && !kw["cfar_hull_highlights"].is_none()) {
          o.detector.hull_highlights = kw["cfar_hull_highlights"].cast<std::int64_t>();
        }
        if (kw.contains("cfar_noise_model") && !kw["cfar_noise_model"].is_none()) {          // opt-in (sonar-cl0q)
          const auto v = kw["cfar_noise_model"].cast<std::string>();
          if (v != "replica" && v != "map") throw py::value_error("cfar_noise_model: replica or map");
          o.cfar_noise_map = v == "map";
        }
        if (kw.contains("cfar_background") && !kw["cfar_background"].is_none()) o.detector.background = live::parse_cfar_background(kw["cfar_background"].cast<std::string>());
        get("cfar_tail_span_m", o.detector.tail_span_m);
        get("cfar_tail_decay_db", o.detector.tail_decay_db);
        if (kw.contains("cfar_range_estimate") && !kw["cfar_range_estimate"].is_none()) o.range_estimate = live::parse_range_estimate(kw["cfar_range_estimate"].cast<std::string>());
        if (kw.contains("cfar_range_edge_correction") && !kw["cfar_range_edge_correction"].is_none()) o.range_edge = live::parse_range_edge(kw["cfar_range_edge_correction"].cast<std::string>());
        if (kw.contains("range_doppler") && !kw["range_doppler"].is_none()) o.range_doppler = live::parse_range_doppler(kw["range_doppler"].cast<std::string>());   // sonar-fyj, sonar-o6tv
        o.doppler = doppler_options(kw);                       // the sweep's Doppler bank (D4): flat doppler_* keys
        if (kw.contains("cfar_integrate_cells")) o.detector.integrate_cells = kw["cfar_integrate_cells"].cast<std::vector<std::int64_t>>();
        if (kw.contains("beamformer")) o.beamformer = kw["beamformer"].cast<std::string>();
        if (kw.contains("backend")) {
          // core.Backend, or the word of the key=value option: auto | host | cuda (options.hpp parse_backend).
          o.backend = py::isinstance<py::str>(kw["backend"]) ? live::parse_backend(kw["backend"].cast<std::string>()) : kw["backend"].cast<Backend>();
        }
        if (kw.contains("cuda_graph")) {
          if (!py::isinstance<py::bool_>(kw["cuda_graph"])) throw py::value_error("cuda_graph: true or false");
          o.cuda_graph = kw["cuda_graph"].cast<bool>();
        }
        get("sound_speed", o.sound_speed);
        // D-353 / D-362: the map through a depth-only sound-speed profile (live.py cpp_chain_options says these only when not
        // the default).
        if (kw.contains("imaging_profile")) {
          const auto mode = kw["imaging_profile"].cast<std::string>();
          if (mode != "auto" && mode != "on" && mode != "off" && mode != "scene") {
            throw py::value_error("imaging_profile: one of auto, on, off, scene");
          }
          o.imaging_profile.mode = mode;
        }
        if (kw.contains("imaging_profile_ssp_depth")) o.imaging_profile.ssp_depth = kw["imaging_profile_ssp_depth"].cast<std::vector<double>>();
        if (kw.contains("imaging_profile_ssp_speed")) o.imaging_profile.ssp_speed = kw["imaging_profile_ssp_speed"].cast<std::vector<double>>();
        get("imaging_profile_water_depth_m", o.imaging_profile.water_depth);
        if (kw.contains("imaging_profile_anchor_local")) o.imaging_profile.anchor_local = kw["imaging_profile_anchor_local"].cast<bool>();
        get("imaging_profile_anchor_decay_m", o.imaging_profile.anchor_decay_m);
        if (kw.contains("imaging_profile_record_profile")) o.imaging_profile.record_profile = kw["imaging_profile_record_profile"].cast<bool>();
        // sonar-iiql: echo time to range through the record's profile (range_map.hpp); said only when not the default.
        if (kw.contains("range_mapping")) {
          const auto mode = kw["range_mapping"].cast<std::string>();
          if (mode != "auto" && mode != "flat") throw py::value_error("range_mapping: auto or flat");
          o.range_mapping.mode = mode;
        }
        get("range_mapping_water_depth_m", o.range_mapping.water_depth);
        get("range_mapping_target_depth_m", o.range_mapping.target_depth);
        get("range_mapping_profile_sigma_m_s", o.range_mapping.profile_sigma);
        if (kw.contains("range_mapping_arrival")) {
          o.range_mapping.arrival = kw["range_mapping_arrival"].cast<std::string>();
          if (o.range_mapping.arrival != "leading_edge" && o.range_mapping.arrival != "first") throw py::value_error("range_mapping_arrival: leading_edge or first");
        }
        get("range_mapping_arrival_margin_db", o.range_mapping.arrival_margin_db);
        get("range_mapping_bottom_speed", o.range_mapping.bottom_speed);
        get("range_mapping_bottom_density", o.range_mapping.bottom_density);
        get("range_mapping_bottom_attenuation", o.range_mapping.bottom_attenuation);
        if (kw.contains("range_mapping_depth_interval_m")) {
          const auto q = kw["range_mapping_depth_interval_m"].cast<std::vector<double>>();
          if (q.size() != 2 || !(q[0] >= 0.0) || !(q[1] >= q[0])) throw py::value_error("range_mapping_depth_interval_m: [lo, hi] with 0 <= lo <= hi");
          o.range_mapping.depth_lo = q[0];
          o.range_mapping.depth_hi = q[1];
        }
        // D-420: the flat environment_* keys of gpusonar.live.environment_options, read by environment_section.hpp's parser.
        for (const auto& item : given) {
          const std::string key = py::str(item.first).cast<std::string>();
          if (key.rfind("environment", 0) != 0) continue;
          (void)kw.contains(key.c_str());
          if (!live::set_environment_option(o.environment, key, py::str(item.second).cast<std::string>())) {
            throw py::value_error(key + ": unknown key");
          }
        }
        if (kw.contains("dead_channels")) o.dead_channels = kw["dead_channels"].cast<std::vector<std::int64_t>>();
        if (kw.contains("elevation")) {
          const Keys e(kw["elevation"].cast<py::dict>());
          live::ElevationOptions& eo = o.elevation;
          eo.enabled = true;
          auto num = [&](const char* k, double& v) {
            if (e.contains(k)) v = e[k].cast<double>();
          };
          auto flag = [&](const char* k, bool& v) {
            if (e.contains(k)) v = e[k].cast<bool>();
          };
          num("first_deg", eo.first_deg);
          num("last_deg", eo.last_deg);
          num("step_deg", eo.step_deg);
          num("range_window_m", eo.range_window_m);
          if (e.contains("max_detections")) eo.max_detections = e["max_detections"].cast<std::int64_t>();
          flag("first_arrival", eo.first_arrival);
          num("first_arrival_db", eo.first_arrival_db);
          num("first_arrival_snr_db", eo.first_arrival_snr_db);
          num("min_quality", eo.min_quality);
          num("ambiguity_sigma", eo.ambiguity_sigma);
          num("alternatives_db", eo.alternatives_db);
          flag("sector_from_depth", eo.sector_from_depth);
          num("sector_bounces", eo.sector_bounces);
          num("sector_margin", eo.sector_margin);
          num("water_depth_sigma", eo.water_depth_sigma);
          flag("attitude_arrival", eo.attitude_arrival);
          num("attitude_rate_sigma", eo.attitude_rate_sigma);
          flag("use_gradient", eo.use_gradient);
          flag("ray_arcs", eo.ray_arcs);
          flag("sector_from_rays", eo.sector_from_rays);
          num("sector_rays_bounces", eo.sector_rays_bounces);
          num("sector_rays_margin", eo.sector_rays_margin);
          num("sector_rays_max_depth", eo.sector_rays_max_depth);
          flag("multipath_sigma", eo.multipath_sigma);
          num("multipath_sigma_bounces", eo.multipath_sigma_bounces);
          num("multipath_sigma_max_depth", eo.multipath_sigma_max_depth);
          num("gradient", eo.gradient);
          num("gradient_sigma", eo.gradient_sigma);
          num("ambiguity_db", eo.ambiguity_db);
          flag("correct_bearing", eo.correct_bearing);
          flag("depth", eo.depth);
          flag("fold", eo.fold);
          flag("classify", eo.classify);
          num("classify_sigma", eo.classify_sigma);
          num("water_depth", eo.water_depth);
          num("surface_z", eo.surface_z);
          num("roll_sigma", eo.roll_sigma);
          num("depth_process_noise", o.tracker.depth_process_noise);
          num("row_tolerance_m", eo.row_tolerance_m);
          if (e.contains("min_row_elements") && !e["min_row_elements"].is_none()) eo.min_row_elements = e["min_row_elements"].cast<std::int64_t>();
          if (e.contains("ssp_depth")) eo.ssp_depth = e["ssp_depth"].cast<std::vector<double>>();
          if (e.contains("ssp_speed")) eo.ssp_speed = e["ssp_speed"].cast<std::vector<double>>();
          if (eo.ssp_depth.size() != eo.ssp_speed.size()) throw std::invalid_argument("elevation.ssp: depth and speed must be as long as each other");
          if (e.contains("profile") && !e["profile"].is_none()) {
            const Keys p(e["profile"].cast<py::dict>());
            eo.profile = profile_options(p);
            p.refuse_unread("LiveChainCpp: elevation.profile.");
          }
          e.refuse_unread("LiveChainCpp: elevation.");
        }
        if (kw.contains("decimate") && !kw["decimate"].is_none()) {
          const Keys d(kw["decimate"].cast<py::dict>());
          o.decimate = decimate_options(d);
          d.refuse_unread("LiveChainCpp: decimate.");
        }
        if (kw.contains("blanking") && !kw["blanking"].is_none()) {
          const Keys b(kw["blanking"].cast<py::dict>());
          o.blanking.enabled = true;
          number(b, "recovery_s", o.blanking.recovery_s);
          number(b, "taper_s", o.blanking.taper_s);
          if (b.contains("mode")) o.blanking.zero = b["mode"].cast<std::string>() != "ignore";
          b.refuse_unread("LiveChainCpp: blanking.");
        }
        if (kw.contains("grating_veto") && !kw["grating_veto"].is_none()) {
          if (py::isinstance<py::bool_>(kw["grating_veto"])) {
            o.grating_veto.enabled = kw["grating_veto"].cast<bool>();
          } else if (py::isinstance<py::dict>(kw["grating_veto"])) {
            const Keys g(kw["grating_veto"].cast<py::dict>());
            o.grating_veto.enabled = true;
            if (g.contains("enabled") && !g["enabled"].is_none()) {
              if (!py::isinstance<py::bool_>(g["enabled"])) throw py::value_error("grating_veto.enabled: true or false");
              o.grating_veto.enabled = g["enabled"].cast<bool>();
            }
            if (g.contains("min_ratio_db") && !g["min_ratio_db"].is_none()) {
              if (py::isinstance<py::bool_>(g["min_ratio_db"])) throw py::value_error("grating_veto.min_ratio_db: a finite number");
              o.grating_veto.min_ratio_db = g["min_ratio_db"].cast<double>();
            }
            if (g.contains("min_bandwidth_hz") && !g["min_bandwidth_hz"].is_none()) {
              if (py::isinstance<py::bool_>(g["min_bandwidth_hz"])) throw py::value_error("grating_veto.min_bandwidth_hz: a finite number >= 0");
              o.grating_veto.min_bandwidth_hz = g["min_bandwidth_hz"].cast<double>();
            }
            if (g.contains("gate_samples") && !g["gate_samples"].is_none()) {
              if (py::isinstance<py::bool_>(g["gate_samples"])) throw py::value_error("grating_veto.gate_samples: 8 or more");
              o.grating_veto.gate_samples = g["gate_samples"].cast<std::int64_t>();
            }
            g.refuse_unread("LiveChainCpp: grating_veto.");
          } else {
            throw py::value_error("grating_veto: true, false or {enabled, min_ratio_db, min_bandwidth_hz, gate_samples}");
          }
        }
        get("grating_veto_min_ratio_db", o.grating_veto.min_ratio_db);
        get("grating_veto_min_bandwidth_hz", o.grating_veto.min_bandwidth_hz);
        if (kw.contains("grating_veto_gate_samples") && !kw["grating_veto_gate_samples"].is_none()) {
          o.grating_veto.gate_samples = kw["grating_veto_gate_samples"].cast<std::int64_t>();
        }
        if (kw.contains("multipath_depth") && !kw["multipath_depth"].is_none()) {   // hook: flat {member: number}, as key=value
          o.multipath_depth.enabled = true;
          for (const auto& item : kw["multipath_depth"].cast<py::dict>()) {
            const std::string key = "multipath_depth_" + item.first.cast<std::string>();
            if (!live::set_multipath_option(o.multipath_depth, key, py::str(item.second).cast<std::string>())) throw std::invalid_argument("unknown option " + key);
          }
        }
        if (kw.contains("coverage") && !kw["coverage"].is_none()) {   // hook: flat {member: value}, as key=value
          o.coverage.enabled = true;
          for (const auto& item : kw["coverage"].cast<py::dict>()) {
            const std::string key = "coverage_" + item.first.cast<std::string>();
            if (!live::set_coverage_option(o.coverage, key, py::str(item.second).cast<std::string>())) throw std::invalid_argument("unknown option " + key);
          }
        }
        if (kw.contains("sync")) {
          const Keys r(kw["sync"].cast<py::dict>());
          o.sync = true;
          o.reference = reference_options(r);
          r.refuse_unread("LiveChainCpp: sync.");
        }
        kw.refuse_unread("LiveChainCpp: ");
        return live::LiveChain(o);
      }))
      .def("process",
           [](live::LiveChain& c, PingRecord& record) {
             std::string json;
             {
               py::gil_scoped_release release;
               json = c.process(record).json();
             }
             return json;
           },
           "Process one ping (conditioned in place); returns the report as a JSON line.")
      .def("set_coverage_pd", [](live::LiveChain& c, const std::vector<double>& snr_db, const std::vector<double>& pd) { c.coverage().set_pd_table(snr_db, pd); },
           "The detection probability against one row's link-budget SNR (gpusonar.live.detection_probability) for the coverage picture.")
      .def("coverage_seen", [](live::LiveChain& c, std::size_t i, double range) { return c.coverage().seen(i, range); },
           "Detection probability of target class i at a horizontal range at the present depth (coverage.hpp).")
      .def("coverage_seconds", [](live::LiveChain& c) { return c.coverage().seconds(); })
      .def("detector", &live::LiveChain::detector_json,
           "The multiscale detector's plan for the last map (detector.hpp), as a JSON line; '{}' when it is not in use.")
      .def("options", [](const live::LiveChain& c) { return live::options_json(c.options()); },
           "The chain's settings as a JSON line keyed by the key=value option names (options.hpp options_json); "
           "before the first ping the sizes left to be derived are null.")
      .def("resolved", &live::LiveChain::resolved_json,
           "The settings the first ping resolved (derive.hpp), as a JSON line; '{}' before it.")
      .def("tone", [](const live::LiveChain& c) {
             const live::ToneStage& t = c.tone_stage_result();
             std::string j = t.plan.json();
             j.pop_back();
             return j + ", \"detections\": " + std::to_string(t.detections.size()) + ", \"lags\": " + std::to_string(t.n_lags) +
                    ", \"tests\": " + std::to_string(t.tests) + "}";
           },
           "The tone path of the last ping (doppler.hpp tone_stage, D3) as a JSON line: its plan, detections, lags and tests.")
      .def("doppler", [](const live::LiveChain& c) { return c.doppler_plan().json(); },
           "The Doppler bank of the last ping (doppler.hpp) as a JSON line: mode, step, hypotheses, per beam, threshold shift.")
      .def("last_hypotheses", [](const live::LiveChain& c) {
        const std::vector<std::int32_t>& w = c.last_hypotheses();
        const auto n_b = static_cast<py::ssize_t>(c.bearings.size());
        py::array_t<std::int32_t> out({n_b, n_b > 0 ? static_cast<py::ssize_t>(w.size()) / n_b : py::ssize_t{0}});
        std::copy(w.begin(), w.end(), out.mutable_data());
        return py::make_tuple(out, c.doppler_plan().rates);
      }, "The hypothesis holding each sample of the last fine map [n_bearing, n] and the hypotheses' range rates (m/s).")
      .def("set_taps", [](live::LiveChain& c, const std::vector<std::string>& names) {
             bool tracker = false, classifier = false, detector = false;
             for (const std::string& n : names) {
               if (n == "tracker") tracker = true;
               else if (n == "classifier") classifier = true;
               else if (n == "detector") detector = true;
               else throw py::value_error("LiveChainCpp.set_taps: '" + n + "': tracker, classifier or detector");
             }
             c.set_taps(tracker, classifier, detector);
           }, py::arg("names"),
           "The opt-in chain taps (python/gpusonar/live.py CHAIN_TAPS): 'tracker', 'classifier', 'detector'; [] turns them off. "
           "Read only.")
      .def("tap", [](const live::LiveChain& c, const std::string& name) -> py::object {
             if (name == "tracker") {
               const live::TrackerTap* t = c.tracker_tap();
               return t ? py::object(tracker_tap_dict(*t, c.options().tracker)) : py::object(py::none());
             }
             if (name == "classifier") return c.classifier_tap_on() ? py::object(evidence_list(c.class_evidence())) : py::object(py::none());
             if (name == "detector") {
               const std::vector<float>* b = c.detector_tap();
               if (b == nullptr) return py::none();
               const auto n_b = static_cast<py::ssize_t>(c.bearings.size());
               py::array_t<float> bg({n_b, n_b > 0 ? static_cast<py::ssize_t>(b->size()) / n_b : py::ssize_t{0}});
               std::copy(b->begin(), b->end(), bg.mutable_data());
               py::dict d;
               d["background"] = bg;
               d["ranges"] = c.last_ranges;
               return d;
             }
             throw py::value_error("LiveChainCpp.tap: '" + name + "': tracker, classifier or detector");
           }, py::arg("name"),
           "The last ping's tap `name` (detect.py TRACKER_TAP, classify.py CLASS_EVIDENCE), or None when off or not run.")
      .def("last_map", [](const live::LiveChain& c) {
        py::array_t<float> power({static_cast<py::ssize_t>(c.bearings.size()), static_cast<py::ssize_t>(c.last_ranges.size())});
        std::copy(c.last_power.begin(), c.last_power.end(), power.mutable_data());
        return py::make_tuple(power, c.last_ranges, c.bearings);
      })
      .def_property_readonly("imaging_profile", &live::LiveChain::imaging_profile,
                             "D-353 / D-362: True when the map is imaged through a sound-speed profile (static, or the last ping's record cast under mode 'scene').")
      .def_property_readonly("range_map_builds", &live::LiveChain::range_map_builds, "sonar-iiql: time-to-range tables built so far")
      .def_property_readonly("imaging_table_builds", &live::LiveChain::imaging_table_builds,
                             "D-353 / D-362: profile tables the chain has built (0 when off).")
      .def_property_readonly(
          "cuda_graph_launches", &live::LiveChain::cuda_graph_launches,
          "Cumulative CUDA Graph launches executed by this chain instance (CUDA Runtime Stream Capture API, "
          "confirmed; steady-state replay: ours).")
      .def(
          "fine_power_dlpack", &live::LiveChain::fine_power_dlpack,
          "Zero-copy borrowed DLPack v1.0 DeviceTensorView (DLPack: confirmed; the view: ours) "
          "of the latest ping's fine power map.");

  py::class_<live::PingAssembler>(m, "PingAssemblerCpp")
      .def(py::init([](const PingRecord& t, const py::object& decimate, const py::object& reference, int sample_bytes, int reorder_blocks,
                            std::int64_t max_held_bytes, double clock_ppm, bool clock_scale_range, double min_lead_s,
                            const py::object& secondary_template) {
             if (reorder_blocks < 0) throw py::value_error("reorder_blocks must be 0 or more");
             if (!std::isfinite(min_lead_s) || min_lead_s < 0.0) throw py::value_error("min_lead_s must be 0 or more");
             auto make = [&]() {
               if (decimate.is_none()) return live::PingAssembler(t, nullptr, nullptr, sample_bytes);
               const live::DecimateOptions o = decimate_dict(decimate, "PingAssemblerCpp: ");
               if (reference.is_none()) return live::PingAssembler(t, &o, nullptr, sample_bytes);
               const live::Reference ref = reference_dict(reference, "PingAssemblerCpp: ");
               return live::PingAssembler(t, &o, &ref, sample_bytes);
             };
             live::PingAssembler a = make();
             a.reorder_blocks = reorder_blocks;
             a.max_held_bytes = max_held_bytes;
             a.clock_ppm = live::clock_rate(clock_ppm, "clock_ppm");
             a.clock_scale_range = clock_scale_range;
             a.min_lead_s = min_lead_s;
             if (!secondary_template.is_none()) a.set_secondary_template(secondary_template.cast<const PingRecord&>());
             return a;
           }),
           py::arg("template_record"), py::arg("decimate") = py::none(), py::arg("reference") = py::none(), py::arg("sample_bytes") = 3,
           py::arg("reorder_blocks") = live::kReorderBlocks, py::arg("max_held_bytes") = live::kMaxHeldBytes, py::arg("clock_ppm") = 0.0,
           py::arg("clock_scale_range") = false, py::arg("min_lead_s") = 0.0, py::arg("secondary_template") = py::none())
      .def_readwrite("clock_ppm", &live::PingAssembler::clock_ppm)
      .def_readwrite("clock_scale_range", &live::PingAssembler::clock_scale_range)
      .def_readwrite("min_lead_s", &live::PingAssembler::min_lead_s)
      .def("set_secondary_template", &live::PingAssembler::set_secondary_template)
      .def("feed",
           [](live::PingAssembler& a, const py::bytes& block) {
             const std::string data = block;
             std::vector<PingRecord> out;
             const auto before_lead = a.pings_inside_lead;
             a.feed(reinterpret_cast<const unsigned char*>(data.data()), data.size(), out);
             if (before_lead == 0 && a.pings_inside_lead > 0) {
               if (PyErr_WarnEx(PyExc_RuntimeWarning,
                                "flank_stream: transmit occurred below min_lead_s; counted in pings_inside_lead", 2) < 0) {
                 throw py::error_already_set();
               }
             }
             return out;
           })
      .def("finish",
           [](live::PingAssembler& a) {
             std::vector<PingRecord> out;
             a.finish(out);
             return out;
           })
      .def("holds", &live::PingAssembler::holds)
      .def_readonly("used_blocks", &live::PingAssembler::used_blocks)
      .def_readonly("held_peak_bytes", &live::PingAssembler::held_peak_bytes)
      .def_readonly("open_peak", &live::PingAssembler::open_peak)
      .def_readonly("max_held_bytes", &live::PingAssembler::max_held_bytes)
      .def_readonly("dropped_pings", &live::PingAssembler::dropped_pings)
      .def_readonly("pings_inside_lead", &live::PingAssembler::pings_inside_lead)
      .def_readonly("lost_samples", &live::PingAssembler::lost_samples)
      .def_readonly("overflow_blocks", &live::PingAssembler::overflow_blocks)
      .def_readonly("late_blocks", &live::PingAssembler::late_blocks)
      .def_readonly("too_late_blocks", &live::PingAssembler::too_late_blocks)
      .def_readonly("repeated_blocks", &live::PingAssembler::repeated_blocks)
      .def_readonly("restarts", &live::PingAssembler::restarts)
      .def_readonly("reorder_blocks", &live::PingAssembler::reorder_blocks)
      .def_property_readonly("last_block",
                             [](const live::PingAssembler& a) -> py::object {
                               using B = live::PingAssembler::Block;
                               switch (a.last_block) {
                                 case B::kInOrder: return py::str("in_order");
                                 case B::kGap: return py::str("gap");
                                 case B::kLate: return py::str("late");
                                 case B::kTooLate: return py::str("too_late");
                                 case B::kRepeated: return py::str("repeated");
                                 case B::kHeld: return py::str("held");
                                 case B::kRestart: return py::str("restart");
                                 default: return py::none();
                               }
                             })
      .def_readonly("bad_blocks", &live::PingAssembler::bad_blocks);

  // Per-board streams merged into the whole-array stream (sonar-6f9; python/gpusonar/sources/board_merge.py
  // BoardMerger is the twin). `options`: the keys of a deployment file's source.boards (channels as a list of
  // {id, first, count}; without it one board of every channel), refused by name when unread.
  py::class_<live::BoardMerger>(m, "BoardMergerCpp")
      .def(py::init([](const py::dict& options, std::int64_t n_channels, double sample_rate, int sample_bytes) {
             const Keys d(options);
             live::BoardMergeOptions o;
             o.sample_bytes = sample_bytes;
             if (d.contains("channels") && !d["channels"].is_none()) {
               int k = 0;
               for (const py::handle& item : d["channels"]) {
                 const std::string where = "boards.channels[" + std::to_string(k++) + "].";
                 if (!py::isinstance<py::dict>(item)) throw py::value_error(where.substr(0, where.size() - 1) + ": {id, first, count}");
                 const Keys c(py::reinterpret_borrow<py::dict>(item));
                 live::BoardSpec b;
                 for (const char* key : {"id", "first", "count"}) {
                   if (!c.contains(key)) throw py::value_error(where + key + ": needed");
                 }
                 b.id = c["id"].cast<int>();
                 b.first = c["first"].cast<std::int64_t>();
                 b.count = c["count"].cast<std::int64_t>();
                 c.refuse_unread(where);
                 o.boards.push_back(b);
               }
             } else {
               o.boards.push_back({0, 0, n_channels});
             }
             if (d.contains("reference") && !d["reference"].is_none()) o.reference = d["reference"].cast<int>();
             if (d.contains("missing")) {
               const std::string w = py::str(d["missing"]).cast<std::string>();
               if (w != "drop" && w != "zero") throw py::value_error("boards.missing: '" + w + "': drop or zero");
               o.zero = w == "zero";
             }
             number(d, "wait_s", o.wait_s);
             if (d.contains("clock_ppm") && !d["clock_ppm"].is_none()) {
               for (const auto& kv : d["clock_ppm"].cast<py::dict>()) {
                 if (!py::isinstance<py::int_>(kv.first) || py::isinstance<py::bool_>(kv.first)) {
                   throw py::value_error("boards.clock_ppm: board " + py::str(kv.first).cast<std::string>() + " is not in the board map");
                 }
                 if (py::isinstance<py::bool_>(kv.second) || py::isinstance<py::str>(kv.second)) throw py::value_error("boards.clock_ppm: a number of ppm");
                 o.clock_ppm.emplace_back(kv.first.cast<int>(), kv.second.cast<double>());
               }
             }
             bool have_bool = false, by_bool = false, have_mode = false, by_mode = false;
             if (d.contains("align_by_tx_mark") && !d["align_by_tx_mark"].is_none()) {
               if (!py::isinstance<py::bool_>(d["align_by_tx_mark"])) throw py::value_error("boards.align_by_tx_mark: true or false");
               have_bool = true;
               by_bool = d["align_by_tx_mark"].cast<bool>();
             }
             if (d.contains("align") && !d["align"].is_none()) {
               if (!py::isinstance<py::str>(d["align"])) throw py::value_error("boards.align: 'capture_start' or 'tx_mark'");
               const std::string mode = d["align"].cast<std::string>();
               if (mode != "capture_start" && mode != "tx_mark") {
                 throw py::value_error("boards.align: '" + mode + "': 'capture_start' or 'tx_mark'");
               }
               have_mode = true;
               by_mode = mode == "tx_mark";
             }
             if (have_bool && have_mode && by_bool != by_mode) throw py::value_error("boards.align_by_tx_mark and boards.align disagree");
             o.align_by_tx_mark = have_bool ? by_bool : by_mode;
             d.refuse_unread("boards.");
             return live::BoardMerger(o, n_channels, sample_rate);
           }),
           py::arg("options"), py::arg("n_channels"), py::arg("sample_rate"), py::arg("sample_bytes") = 3)
      .def("feed",
           [](live::BoardMerger& b, const py::bytes& block) {
             const std::string data = block;
             std::vector<std::vector<unsigned char>> out;
             b.feed(reinterpret_cast<const unsigned char*>(data.data()), data.size(), out);
             py::list blocks;
             for (const auto& x : out) blocks.append(py::bytes(reinterpret_cast<const char*>(x.data()), x.size()));
             return blocks;
           })
      .def("finish",
           [](live::BoardMerger& b) {
             std::vector<std::vector<unsigned char>> out;
             b.finish(out);
             py::list blocks;
             for (const auto& x : out) blocks.append(py::bytes(reinterpret_cast<const char*>(x.data()), x.size()));
             return blocks;
           })
      .def("stats_json", &live::BoardMerger::stats_json)
      .def_readonly("last_error", &live::BoardMerger::last_error)
      .def_property_readonly("wait", &live::BoardMerger::wait)
      .def_property_readonly("reference", &live::BoardMerger::reference)
      .def_property_readonly("align_by_tx_mark", &live::BoardMerger::align_by_tx_mark)
      .def("clock_ppm", &live::BoardMerger::clock_ppm);

  // A board clock's rate from its blocks' arrival times (sonar-ubg; board_merge.py ClockEstimator is the twin).
  py::class_<live::ClockEstimator>(m, "ClockEstimatorCpp")
      .def(py::init([](double sample_rate, const py::dict& options) {
             const Keys d(options);
             live::ClockOptions o;
             o.enabled = true;
             number(d, "bin_s", o.bin_s);
             number(d, "window_s", o.window_s);
             number(d, "min_span_s", o.min_span_s);
             number(d, "max_sigma_ppm", o.max_sigma_ppm);
             if (d.contains("discipline")) o.discipline = d["discipline"].cast<bool>();
             d.refuse_unread("clock.");
             return live::ClockEstimator(sample_rate, o);
           }),
           py::arg("sample_rate"), py::arg("options") = py::dict())
      .def("feed", &live::ClockEstimator::feed)
      .def("estimate_json", [](const live::ClockEstimator& c) { return c.estimate().json(); })
      .def("stamp_ppm", &live::ClockEstimator::stamp_ppm)
      .def_readonly("restarts", &live::ClockEstimator::restarts);
}
