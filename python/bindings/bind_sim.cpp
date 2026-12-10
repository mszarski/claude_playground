#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <string>

#include "sonar/core/reflection.hpp"
#include "sonar/sim/passive_stream.hpp"
#include "sonar/sim/penetration.hpp"
#include "sonar/sim/synth.hpp"
#include "vec_caster.hpp"

namespace py = pybind11;
using namespace sonar;  // NOLINT(google-build-using-namespace)

namespace {

using ArrD = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrC = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>;
using cd = std::complex<double>;

std::vector<FluidLayer> parse_fluid_layers(const py::object& layers_obj, double water_density) {
  std::vector<FluidLayer> out;
  if (layers_obj.is_none()) return out;
  const auto seq = layers_obj.cast<py::sequence>();
  out.reserve(seq.size());
  for (const py::handle item : seq) {
    if (py::isinstance<py::dict>(item)) {
      const auto d = item.cast<py::dict>();
      if (d.contains("shear_speed") && d["shear_speed"].cast<double>() != 0.0) {
        throw std::invalid_argument(
            "layered_reflection: layers must be fluid (shear_speed = 0); only the half-space may be elastic");
      }
      const double w_rho = d.contains("water_density") ? d["water_density"].cast<double>() : water_density;
      if (!(w_rho > 0.0) || !std::isfinite(w_rho)) {
        throw std::invalid_argument("layered_reflection: water_density must be > 0");
      }
      const double rho_ratio = d.contains("density_ratio")
                                   ? d["density_ratio"].cast<double>()
                                   : d["density"].cast<double>() / w_rho;
      const double att = d.contains("attenuation") ? d["attenuation"].cast<double>() : 0.0;
      out.push_back({d["thickness_m"].cast<double>(), d["speed"].cast<double>(), rho_ratio, att});
    } else {
      const auto t = item.cast<std::tuple<double, double, double, double>>();
      out.push_back({std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)});
    }
  }
  return out;
}

Vec3d row3(const ArrD& a, py::ssize_t i) {
  auto v = a.unchecked<2>();
  return {v(i, 0), v(i, 1), v(i, 2)};
}

void require_n3(const ArrD& a, py::ssize_t n, const char* name) {
  if (a.ndim() != 2 || a.shape(1) != 3 || a.shape(0) != n) {
    throw std::invalid_argument(std::string(name) + " must have shape [n_paths, 3]");
  }
}

/// Build the path list from arrays. `q`/`p` are [P, 3]; velocities and accelerations may be None (static).
std::vector<sim::SynthPath> make_paths(const ArrD& q, const ArrD& p, const ArrC& amplitude,
                                       const py::object& q_velocity, const py::object& p_velocity,
                                       const py::object& q_accel = py::none(),
                                       const py::object& p_accel = py::none()) {
  if (q.ndim() != 2 || q.shape(1) != 3) throw std::invalid_argument("q must have shape [n_paths, 3]");
  const py::ssize_t n = q.shape(0);
  require_n3(p, n, "p");
  if (amplitude.ndim() != 1 || amplitude.shape(0) != n) {
    throw std::invalid_argument("amplitude must have shape [n_paths]");
  }
  const bool has_vq = !q_velocity.is_none();
  const bool has_vp = !p_velocity.is_none();
  const bool has_aq = !q_accel.is_none();
  const bool has_ap = !p_accel.is_none();
  ArrD vq, vp, aq, ap;
  if (has_vq) {
    vq = ArrD::ensure(q_velocity);
    if (!vq) throw std::invalid_argument("q_velocity must be convertible to a float64 array [n_paths, 3]");
    require_n3(vq, n, "q_velocity");
  }
  if (has_vp) {
    vp = ArrD::ensure(p_velocity);
    if (!vp) throw std::invalid_argument("p_velocity must be convertible to a float64 array [n_paths, 3]");
    require_n3(vp, n, "p_velocity");
  }
  if (has_aq) {
    aq = ArrD::ensure(q_accel);
    if (!aq) throw std::invalid_argument("q_accel must be convertible to a float64 array [n_paths, 3]");
    require_n3(aq, n, "q_accel");
  }
  if (has_ap) {
    ap = ArrD::ensure(p_accel);
    if (!ap) throw std::invalid_argument("p_accel must be convertible to a float64 array [n_paths, 3]");
    require_n3(ap, n, "p_accel");
  }
  auto amp = amplitude.unchecked<1>();
  std::vector<sim::SynthPath> paths(static_cast<std::size_t>(n));
  for (py::ssize_t i = 0; i < n; ++i) {
    auto& path = paths[static_cast<std::size_t>(i)];
    path.q = row3(q, i);
    path.p = row3(p, i);
    if (has_vq) path.q_velocity = row3(vq, i);
    if (has_vp) path.p_velocity = row3(vp, i);
    if (has_aq) path.q_accel = row3(aq, i);
    if (has_ap) path.p_accel = row3(ap, i);
    path.amp_re = static_cast<float>(amp(i).real());
    path.amp_im = static_cast<float>(amp(i).imag());
  }
  return paths;
}

std::vector<sim::PassivePath> make_passive_paths(const ArrD& p, const ArrC& amplitude, const py::object& velocity) {
  if (p.ndim() != 2 || p.shape(1) != 3) throw std::invalid_argument("p must have shape [n_paths, 3]");
  const py::ssize_t n = p.shape(0);
  if (amplitude.ndim() != 1 || amplitude.shape(0) != n) {
    throw std::invalid_argument("amplitude must have shape [n_paths]");
  }
  const bool has_v = !velocity.is_none();
  ArrD v;
  if (has_v) {
    v = ArrD::ensure(velocity);
    if (!v) throw std::invalid_argument("velocity must be convertible to a float64 array [n_paths, 3]");
    require_n3(v, n, "velocity");
  }
  auto amp = amplitude.unchecked<1>();
  std::vector<sim::PassivePath> out(static_cast<std::size_t>(n));
  for (py::ssize_t i = 0; i < n; ++i) {
    auto& path = out[static_cast<std::size_t>(i)];
    path.p = row3(p, i);
    if (has_v) path.velocity = row3(v, i);
    path.amplitude = amp(i);
  }
  return out;
}

sim::PassiveStreamOptions parse_passive_options(const py::object& knot_interval, double f_top, bool spreading,
                                                double time_zero, bool analytic_tones, int interp_taps,
                                                const py::object& interp_beta) {
  sim::PassiveStreamOptions opt;
  if (knot_interval.is_none()) {
    opt.knot_interval = 4.0e-3;
    opt.auto_knot_interval = false;
  } else if (py::isinstance<py::str>(knot_interval)) {
    if (knot_interval.cast<std::string>() != "auto") {
      throw std::invalid_argument("stream.knot_interval must be seconds or 'auto'");
    }
    opt.knot_interval = 4.0e-3;
    opt.auto_knot_interval = true;
  } else {
    opt.knot_interval = knot_interval.cast<double>();
    if (!(opt.knot_interval > 0.0)) throw std::invalid_argument("stream.knot_interval must be positive");
    opt.auto_knot_interval = false;
  }
  opt.f_top = f_top;
  opt.spreading = spreading;
  opt.time_zero = time_zero;
  opt.analytic_tones = analytic_tones;
  opt.interp_taps = interp_taps;
  if (interp_beta.is_none()) {
    opt.use_kaiser = false;
    opt.interp_beta = 0.0;
  } else {
    opt.use_kaiser = true;
    opt.interp_beta = interp_beta.cast<double>();
  }
  return opt;
}

void warn_passive_knot_phase(const sim::PassiveStreamResult& res, double limit_rad) {
  if (res.worst_phase_error_rad > limit_rad) {
    std::ostringstream msg;
    msg << "one-way source: reading the delay linearly between knots " << std::setprecision(3)
        << (res.knot_interval_used * 1.0e3) << " ms apart leaves up to " << std::setprecision(2)
        << res.worst_phase_error_rad << " rad at " << std::fixed << std::setprecision(0) << res.f_top_hz
        << " Hz for this geometry (a fast pass close to the array); set the source's `stream: {knot_interval: auto}` "
           "or a shorter interval";
    if (PyErr_WarnEx(PyExc_RuntimeWarning, msg.str().c_str(), 2) != 0) throw py::error_already_set();
  }
}

}  // namespace

void bind_sim(py::module_& m) {
  m.def(
      "synthesize_into",
      [](PingRecord& record, const ArrD& q, const ArrD& p, const ArrC& amplitude,
         const py::object& q_velocity, const py::object& p_velocity,
         const py::object& absorption, bool spreading, Backend backend,
         const Vec3d& platform_acceleration, const py::object& envelope, const py::object& arrival_passes,
         const py::object& arrival_residual_limit, const py::object& hfm_reseed_interval,
         const py::object& tx_line, const py::object& q_accel, const py::object& p_accel,
         bool use_ins_trajectory) {
        const auto paths = make_paths(q, p, amplitude, q_velocity, p_velocity, q_accel, p_accel);
        sim::SynthParams params = sim::params_from_record(record);
        params.use_ins_trajectory = use_ins_trajectory;
        if (!tx_line.is_none()) {
          // A steered transmit line (python/gpusonar/transmit_beams.py): its body-frame axis; the pattern is the
          // line's cone (core/directivity.hpp line_directivity), not the tilted element's plane.
          const Vec3d axis = normalized(world_direction(record.geometry.tx_pose, tx_line.cast<Vec3d>()));
          params.tx.line_axis = axis;
          params.tx.line_offset = dot(params.tx.axes.boresight, axis);
        }
        params.spreading = spreading;
        params.platform_acceleration = platform_acceleration;
        if (!absorption.is_none()) {
          // (f_min, f_max, table of kAbsorptionTableSize values in dB/m)
          const auto t = absorption.cast<py::tuple>();
          params.absorption_f_min = t[0].cast<double>();
          params.absorption_f_max = t[1].cast<double>();
          const auto table = t[2].cast<std::vector<double>>();
          if (table.size() != sim::kAbsorptionTableSize) {
            throw std::invalid_argument("absorption table must have " +
                                        std::to_string(sim::kAbsorptionTableSize) + " entries");
          }
          for (int i = 0; i < sim::kAbsorptionTableSize; ++i) params.absorption_db_per_m[i] = table[i];
        }
        // A sampled pulse: (table [n_fine, n_bands + 1] complex, rate, offset, carrier,
        // knot frequencies [n_bands]); see sim::EnvelopeTable. The array is held to the end.
        ArrC table;
        const bool sampled = record.transmit.waveform.type == WaveformType::Arbitrary;
        if (sampled) {
          if (envelope.is_none()) {
            throw std::invalid_argument("synthesize_into: a sampled (arbitrary) waveform needs `envelope`");
          }
          const auto t = envelope.cast<py::tuple>();
          if (t.size() != 5) throw std::invalid_argument("envelope must be (table, rate, offset, carrier, knot_frequencies)");
          table = ArrC::ensure(t[0]);
          const auto knots = t[4].cast<std::vector<double>>();
          if (!table || table.ndim() != 2 || knots.empty() || knots.size() > sim::kMaxEnvelopeBands ||
              table.shape(1) != static_cast<py::ssize_t>(knots.size()) + 1) {
            throw std::invalid_argument("envelope table must have shape [n_fine, len(knot_frequencies) + 1], with at most " +
                                        std::to_string(sim::kMaxEnvelopeBands) + " knot frequencies");
          }
          params.envelope.data = reinterpret_cast<const double*>(table.data());
          params.envelope.n_fine = table.shape(0);
          params.envelope.n_bands = static_cast<int>(knots.size());
          params.envelope.rate = t[1].cast<double>();
          params.envelope.offset = t[2].cast<double>();
          params.envelope.carrier = t[3].cast<double>();
          for (std::size_t i = 0; i < knots.size(); ++i) params.envelope.knot_frequency[i] = knots[i];
          params.arrival_passes_out = params.arrival_passes_back = sim::kSampledArrivalPasses;
        }
        if (!arrival_passes.is_none() && py::isinstance<py::str>(arrival_passes)) {
          // "auto": the fewest passes that leave under 1e-4 rad for this call's speeds, window and band.
          if (arrival_passes.cast<std::string>() != "auto") {
            throw std::invalid_argument("arrival_passes must be (outbound, return) or \"auto\"");
          }
          sim::set_arrival_passes(params, sim::elements_from_record(record), paths, 1e-4);
        } else if (!arrival_passes.is_none()) {
          const auto n = arrival_passes.cast<std::pair<int, int>>();
          params.arrival_passes_out = n.first;
          params.arrival_passes_back = n.second;
        }
        if (!arrival_residual_limit.is_none()) params.arrival_residual_limit = arrival_residual_limit.cast<double>();
        if (!hfm_reseed_interval.is_none()) {
          // sonar-td8u: an int that is a power of two from 1 to 16; checked here so that a float or a bool is
          // refused rather than truncated, and again by sim::synthesize. None: the backend's default.
          if (!py::isinstance<py::int_>(hfm_reseed_interval) || py::isinstance<py::bool_>(hfm_reseed_interval) ||
              hfm_reseed_interval.cast<int>() == 0 || !sim::hfm_reseed_interval_valid(hfm_reseed_interval.cast<int>())) {
            throw std::invalid_argument("synthesize_into: hfm_reseed_interval must be one of 1, 2, 4, 8, 16 samples "
                                        "(None: the backend's default, synth_hfm_reseed_default), not " +
                                        py::repr(hfm_reseed_interval).cast<std::string>());
          }
          params.hfm_reseed_interval = hfm_reseed_interval.cast<int>();
        }
        if (arrival_passes.is_none() && params.arrival_residual_limit > 0.0 && !paths.empty() &&
            params.sound_speed > 0.0 && params.sample_rate > 0.0) {
          // The caller left the passes to us. When the default count would leave more than the
          // limit for this call's speeds, window and band, run as many as it takes (never
          // fewer than the default) and say so, instead of returning a wrong phase or failing
          // a scenario that has no key for this. A caller that states the passes gets the
          // C++ check, which raises.
          const auto rx = sim::elements_from_record(record);
          const sim::ArrivalResidual left = sim::arrival_residual(params, rx, paths);
          if (!(left.out <= params.arrival_residual_limit) || !(left.back <= params.arrival_residual_limit)) {
            sim::SynthParams needed = params;
            sim::set_arrival_passes(needed, rx, paths, 1e-4);
            const int out = std::max(needed.arrival_passes_out, params.arrival_passes_out);
            const int back = std::max(needed.arrival_passes_back, params.arrival_passes_back);
            const std::string text =
                "synthesize_into: (" + std::to_string(params.arrival_passes_out) + ", " +
                std::to_string(params.arrival_passes_back) + ") passes of the arrival-time solve could leave " +
                std::to_string(std::max(left.out, left.back)) + " rad at these speeds, window and frequency; running (" +
                std::to_string(out) + ", " + std::to_string(back) + ") instead";
            params.arrival_passes_out = out;
            params.arrival_passes_back = back;
            if (PyErr_WarnEx(PyExc_RuntimeWarning, text.c_str(), 1) != 0) throw py::error_already_set();
          }
        }
        py::gil_scoped_release release;
        sim::synthesize_into(backend, record, paths, &params);
      },
      py::arg("record"), py::arg("q"), py::arg("p"), py::arg("amplitude"),
      py::arg("q_velocity") = py::none(), py::arg("p_velocity") = py::none(),
      py::arg("absorption") = py::none(), py::arg("spreading") = true,
      py::arg("backend") = Backend::Host,
      py::arg("platform_acceleration") = Vec3d{}, py::arg("envelope") = py::none(),
      py::arg("arrival_passes") = py::none(), py::arg("arrival_residual_limit") = py::none(),
      py::arg("hfm_reseed_interval") = py::none(),
      py::arg("tx_line") = py::none(),
      py::arg("q_accel") = py::none(), py::arg("p_accel") = py::none(),
      py::arg("use_ins_trajectory") = true,
      "Add the echoes of two-way paths into record.samples. The record supplies geometry,\n"
      "waveform, sampling and board clocks; its samples must already be allocated.\n"
      "A sampled (Arbitrary) waveform also needs `envelope` = (table [n_fine, n_bands + 1] complex,\n"
      "fine samples per second, fine index of emission time 0, carrier Hz, knot frequencies [n_bands]):\n"
      "gpusonar.sim.waveform.SampledWaveform.kernel_table() builds it.\n"
      "`tx_line`: the body-frame axis of a steered transmit line (gpusonar.transmit_beams.transmit_line_of): the\n"
      "transmit pattern is then the line's cone about it, not the tilted element's.\n"
      "`q_accel`, `p_accel`: optional intra-ping reflector accelerations [n_paths, 3] (m/s^2).\n"
      "`use_ins_trajectory` (default True): when `record.navigation.ins` has >= 2 samples, evaluate sub-ping\n"
      "C^1 Hermite ownship position & attitude inside Stage A1 arrival_time across Host, CUDA, and Metal.\n"
      "`arrival_passes` = (outbound, return) passes of the arrival-time solve; default (4, 4) for\n"
      "analytic pulses and (8, 8) for sampled ones; \"auto\" takes the fewest that leave under 1e-4 rad.\n"
      "The call raises when the bound on the phase the passes leave, T_end (v / c)^n 2 pi f_top, exceeds\n"
      "`arrival_residual_limit` (rad; default 0.05, 0 = no check) for passes the caller stated; with\n"
      "`arrival_passes` left out the count is raised to what the bound needs and a RuntimeWarning says so.\n"
      "It also raises when the pulse holds frequencies outside the absorption table by enough to change a\n"
      "level by more than 0.1 dB.\n"
      "`hfm_reseed_interval` (HFM pulses only): samples between exact phase evaluations, one of 1, 2, 4, 8, 16;\n"
      "None: the backend's default, synth_hfm_reseed_default(backend) (8 on host and CUDA, 4 on Metal; 4 is the\n"
      "kernel before sonar-td8u; docs/PHYSICS_NOTES.md Sec. 48).");
  m.def("synth_hfm_reseed_default", [](Backend backend) { return sim::hfm_reseed_default(backend); }, py::arg("backend"),
        "The HFM re-seed interval (samples) the echo kernel uses on `backend` when none is given (sonar-td8u):\n"
        "8 on host and CUDA, 4 on Metal. The one place it is set is sim::hfm_reseed_default (C++).");
  m.def("synth_arrival_residual_bound", &sim::arrival_residual_bound, py::arg("window_end"), py::arg("speed"),
        py::arg("sound_speed"), py::arg("frequency"), py::arg("passes"),
        "Upper bound (rad) on the phase one arrival-time solve leaves: window_end (speed / c)^passes 2 pi f.");
  m.def("synth_arrival_passes_for", &sim::arrival_passes_for, py::arg("window_end"), py::arg("speed"),
        py::arg("sound_speed"), py::arg("frequency"), py::arg("tolerance") = 1e-4,
        "Fewest passes of the arrival-time solve that leave under `tolerance` radians.");
  m.def(
      "layered_reflection",
      [](const ArrD& grazing, double freq_hz, double c_water, const py::object& layers, double speed, double density,
         double attenuation, double water_density, double shear_speed, double shear_attenuation, bool legacy_phase) {
        if (!(water_density > 0.0) || !std::isfinite(water_density)) {
          throw std::invalid_argument("layered_reflection: water_density must be > 0");
        }
        const auto parsed = parse_fluid_layers(layers, water_density);
        const double density_ratio = density / water_density;
        py::array_t<cd> out(std::vector<py::ssize_t>(grazing.shape(), grazing.shape() + grazing.ndim()));
        for (py::ssize_t i = 0; i < grazing.size(); ++i) {
          out.mutable_data()[i] =
              layered_reflection(grazing.data()[i], freq_hz, c_water, parsed.data(), parsed.size(), speed,
                                 density_ratio, attenuation, shear_speed, shear_attenuation, legacy_phase);
        }
        return out;
      },
      py::arg("grazing"), py::arg("freq_hz"), py::arg("c_water"), py::arg("layers"), py::arg("speed"),
      py::arg("density"), py::arg("attenuation") = 0.0, py::arg("water_density") = 1.0, py::arg("shear_speed") = 0.0,
      py::arg("shear_attenuation") = 0.0, py::arg("legacy_phase") = false,
      "Plane-wave pressure reflection coefficient across N fluid sediment layers terminated by a fluid or elastic\n"
      "half-space (Brekhovskikh & Lysanov 2003 Sec. 2.4; Jackson & Richardson 2007 Eq. 13.26, App. M M.36-M.47).");
  m.def(
      "elastic_p_transmission",
      [](const ArrD& grazing, double c_water, double speed, double density, double attenuation, double water_density,
         double shear_speed, double shear_attenuation, bool legacy_phase) {
        if (!(water_density > 0.0) || !std::isfinite(water_density)) {
          throw std::invalid_argument("elastic_p_transmission: water_density must be > 0");
        }
        const double density_ratio = density / water_density;
        py::array_t<cd> out(std::vector<py::ssize_t>(grazing.shape(), grazing.shape() + grazing.ndim()));
        for (py::ssize_t i = 0; i < grazing.size(); ++i) {
          out.mutable_data()[i] = sim::elastic_p_transmission(grazing.data()[i], c_water, speed, density_ratio,
                                                              attenuation, shear_speed, shear_attenuation, legacy_phase);
        }
        return out;
      },
      py::arg("grazing"), py::arg("c_water"), py::arg("speed"), py::arg("density"), py::arg("attenuation") = 0.0,
      py::arg("water_density") = 1.0, py::arg("shear_speed") = 0.0, py::arg("shear_attenuation") = 0.0,
      py::arg("legacy_phase") = false,
      "Compressional P-wave transmission coefficient W_pp(theta) across a flat water-elastic interface.");
  m.def(
      "elastic_sv_transmission",
      [](const ArrD& grazing, double c_water, double speed, double density, double attenuation, double water_density,
         double shear_speed, double shear_attenuation, bool legacy_phase) {
        if (!(water_density > 0.0) || !std::isfinite(water_density)) {
          throw std::invalid_argument("elastic_sv_transmission: water_density must be > 0");
        }
        const double density_ratio = density / water_density;
        py::array_t<cd> out(std::vector<py::ssize_t>(grazing.shape(), grazing.shape() + grazing.ndim()));
        for (py::ssize_t i = 0; i < grazing.size(); ++i) {
          out.mutable_data()[i] = sim::elastic_sv_transmission(
              grazing.data()[i], c_water, speed, density_ratio, attenuation, shear_speed, shear_attenuation, legacy_phase);
        }
        return out;
      },
      py::arg("grazing"), py::arg("c_water"), py::arg("speed"), py::arg("density"), py::arg("attenuation") = 0.0,
      py::arg("water_density") = 1.0, py::arg("shear_speed") = 0.0, py::arg("shear_attenuation") = 0.0,
      py::arg("legacy_phase") = false,
      "Vertically polarised SV shear-wave scaled potential transmission coefficient W_ps(theta) across a flat\n"
      "water-elastic interface.");
  m.def(
      "elastic_p_transmission_ratio",
      [](const ArrD& grazing, double c_water, double speed, double density, double attenuation, double water_density,
         double shear_speed, double shear_attenuation, bool legacy_phase) {
        if (!(water_density > 0.0) || !std::isfinite(water_density)) {
          throw std::invalid_argument("elastic_p_transmission_ratio: water_density must be > 0");
        }
        const double density_ratio = density / water_density;
        py::array_t<cd> out(std::vector<py::ssize_t>(grazing.shape(), grazing.shape() + grazing.ndim()));
        for (py::ssize_t i = 0; i < grazing.size(); ++i) {
          out.mutable_data()[i] = sim::elastic_p_transmission_ratio(
              grazing.data()[i], c_water, speed, density_ratio, attenuation, shear_speed, shear_attenuation, legacy_phase);
        }
        return out;
      },
      py::arg("grazing"), py::arg("c_water"), py::arg("speed"), py::arg("density"), py::arg("attenuation") = 0.0,
      py::arg("water_density") = 1.0, py::arg("shear_speed") = 0.0, py::arg("shear_attenuation") = 0.0,
      py::arg("legacy_phase") = false,
      "Non-singular ratio W_pp(theta) / V_wp^fluid(theta) for elastic P-wave sediment penetration.");
  m.def(
      "synthesize_passive_tones",
      [](const PingRecord& record, const ArrD& p, const ArrC& amplitude, const py::object& velocity,
         const py::sequence& tones_obj, double time_zero, bool spreading, const py::object& knot_interval,
         double f_top, bool analytic_tones, Backend backend, int device, bool metal_arithmetic) -> py::array {
        const auto paths = make_passive_paths(p, amplitude, velocity);
        sim::PassiveStreamOptions opt = parse_passive_options(
            knot_interval, f_top, spreading, time_zero, analytic_tones, 16, py::float_(12.0));
        opt.backend = backend;
        opt.device = device;
        opt.metal_arithmetic = metal_arithmetic;
        std::vector<sim::PassiveTone> tones;
        tones.reserve(tones_obj.size());
        for (const py::handle item : tones_obj) {
          const auto seq = item.cast<py::sequence>();
          if (seq.size() != 3 && seq.size() != 4) {
            throw std::invalid_argument("tones entries must have 3 or 4 values (frequency, peak, phase[, absorption_db_per_m])");
          }
          sim::PassiveTone t;
          t.frequency = seq[0].cast<double>();
          t.peak_amplitude = seq[1].cast<double>();
          t.phase = seq[2].cast<double>();
          t.absorption_db_per_m = seq.size() == 4 ? seq[3].cast<double>() : 0.0;
          tones.push_back(t);
        }
        const auto n_ch = static_cast<py::ssize_t>(record.samples.n_channels);
        const auto n_smp = static_cast<py::ssize_t>(record.samples.n_samples);
        const bool baseband = record.samples.kind == SampleKind::ComplexBaseband;
        sim::PassiveStreamResult res;
        if (baseband) {
          py::array_t<cd> out({n_ch, n_smp});
          std::fill_n(out.mutable_data(), static_cast<std::size_t>(n_ch * n_smp), cd{0.0, 0.0});
          {
            py::gil_scoped_release release;
            res = sim::synthesize_passive_tones(record, paths, tones, opt, nullptr, out.mutable_data());
          }
          warn_passive_knot_phase(res, opt.knot_phase_limit);
          return out;
        }
        py::array_t<double> out({n_ch, n_smp});
        std::fill_n(out.mutable_data(), static_cast<std::size_t>(n_ch * n_smp), 0.0);
        {
          py::gil_scoped_release release;
          res = sim::synthesize_passive_tones(record, paths, tones, opt, out.mutable_data(), nullptr);
        }
        warn_passive_knot_phase(res, opt.knot_phase_limit);
        return out;
      },
      py::arg("record"), py::arg("p"), py::arg("amplitude"), py::arg("velocity") = py::none(),
      py::arg("tones"), py::arg("time_zero") = 0.0, py::arg("spreading") = true,
      py::arg("knot_interval") = py::none(), py::arg("f_top") = 0.0, py::arg("analytic_tones") = false,
      py::arg("backend") = Backend::Host, py::arg("device") = 0, py::arg("metal_arithmetic") = false,
      "C++20/OpenMP one-way synthesis of narrowband passive tones across all (ray, channel) pairs; backend Cuda: the "
      "per-sample sums on the device (sonar-7n1z); backend Metal: on the Apple GPU (sonar-jc0k); metal_arithmetic: "
      "the Metal kernel's double-single/float arithmetic run on the host (test hook).");
  m.def(
      "synthesize_passive_stream",
      [](const PingRecord& record, const ArrD& p, const ArrC& amplitude, const py::object& velocity,
         const py::array& series_obj, double series_rate, double series_first, double series_carrier,
         const py::object& absorption_db_per_m, int interp_taps, const py::object& interp_beta,
         bool spreading, const py::object& knot_interval, double f_top, Backend backend, int device,
         bool metal_arithmetic) -> py::array {
        if (series_obj.ndim() != 1) throw std::invalid_argument("series must be a 1-D array");
        const bool series_is_complex = series_obj.dtype().kind() == 'c';
        const ArrC series = ArrC::ensure(series_obj);
        if (!series) throw std::invalid_argument("series must be convertible to a 1-D numeric array");
        const auto m_len = static_cast<std::int64_t>(series.size());
        ArrD abs_arr;
        const double* abs_ptr = nullptr;
        if (!absorption_db_per_m.is_none()) {
          abs_arr = ArrD::ensure(absorption_db_per_m);
          if (!abs_arr || abs_arr.ndim() != 1 || static_cast<std::int64_t>(abs_arr.size()) != m_len) {
            throw std::invalid_argument("absorption_db_per_m must be a 1-D float64 array of len(series)");
          }
          abs_ptr = abs_arr.data();
        }
        const auto paths = make_passive_paths(p, amplitude, velocity);
        sim::PassiveStreamOptions opt = parse_passive_options(
            knot_interval, f_top, spreading, 0.0, false, interp_taps, interp_beta);
        opt.backend = backend;
        opt.device = device;
        opt.metal_arithmetic = metal_arithmetic;
        const auto n_ch = static_cast<py::ssize_t>(record.samples.n_channels);
        const auto n_smp = static_cast<py::ssize_t>(record.samples.n_samples);
        const bool baseband = record.samples.kind == SampleKind::ComplexBaseband;
        sim::PassiveStreamResult res;
        if (baseband) {
          py::array_t<cd> out({n_ch, n_smp});
          std::fill_n(out.mutable_data(), static_cast<std::size_t>(n_ch * n_smp), cd{0.0, 0.0});
          {
            py::gil_scoped_release release;
            res = sim::synthesize_passive_stream(record, paths, series.data(), m_len, series_is_complex,
                                                 series_rate, series_first, series_carrier, abs_ptr, opt,
                                                 nullptr, out.mutable_data());
          }
          warn_passive_knot_phase(res, opt.knot_phase_limit);
          return out;
        }
        py::array_t<double> out({n_ch, n_smp});
        std::fill_n(out.mutable_data(), static_cast<std::size_t>(n_ch * n_smp), 0.0);
        {
          py::gil_scoped_release release;
          res = sim::synthesize_passive_stream(record, paths, series.data(), m_len, series_is_complex,
                                               series_rate, series_first, series_carrier, abs_ptr, opt,
                                               out.mutable_data(), nullptr);
        }
        warn_passive_knot_phase(res, opt.knot_phase_limit);
        return out;
      },
      py::arg("record"), py::arg("p"), py::arg("amplitude"), py::arg("velocity") = py::none(),
      py::arg("series"), py::arg("series_rate"), py::arg("series_first") = 0.0,
      py::arg("series_carrier") = 0.0, py::arg("absorption_db_per_m") = py::none(),
      py::arg("interp_taps") = 16, py::arg("interp_beta") = 12.0, py::arg("spreading") = true,
      py::arg("knot_interval") = py::none(), py::arg("f_top") = 0.0, py::arg("backend") = Backend::Host,
      py::arg("device") = 0, py::arg("metal_arithmetic") = false,
      "C++20/OpenMP one-way synthesis of a continuous passive emission-time series across all (ray, channel) pairs; "
      "backend Cuda: the per-sample interpolation on the device (sonar-7n1z); backend Metal: on the Apple GPU "
      "(sonar-jc0k); metal_arithmetic: the Metal kernel's arithmetic run on the host (test hook).");
  m.attr("SYNTH_ARRIVAL_PASSES") = std::make_pair(sim::SynthParams{}.arrival_passes_out,
                                                  sim::SynthParams{}.arrival_passes_back);
  m.attr("SYNTH_SAMPLED_ARRIVAL_PASSES") = sim::kSampledArrivalPasses;
  m.attr("MAX_ENVELOPE_BANDS") = sim::kMaxEnvelopeBands;
  m.attr("ABSORPTION_TABLE_SIZE") = sim::kAbsorptionTableSize;

  py::class_<sim::TickPoseSample>(m, "TickPoseSample")
      .def(py::init([](double t_s, const Vec3d& position, const Vec3d& rpy, const Vec3d& velocity, const Vec3d& rates) {
             return sim::TickPoseSample{t_s, position, rpy, velocity, rates};
           }),
           py::arg("t_s") = 0.0, py::arg("position") = Vec3d{}, py::arg("rpy") = Vec3d{},
           py::arg("velocity") = Vec3d{}, py::arg("rates") = Vec3d{})
      .def_readwrite("t_s", &sim::TickPoseSample::t_s)
      .def_readwrite("position", &sim::TickPoseSample::position)
      .def_readwrite("rpy", &sim::TickPoseSample::rpy)
      .def_readwrite("velocity", &sim::TickPoseSample::velocity)
      .def_readwrite("rates", &sim::TickPoseSample::rates);

  py::class_<sim::InterpolatedPose>(m, "InterpolatedPose")
      .def_readonly("t_s", &sim::InterpolatedPose::t_s)
      .def_readonly("position", &sim::InterpolatedPose::position)
      .def_readonly("rpy", &sim::InterpolatedPose::rpy)
      .def_readonly("velocity", &sim::InterpolatedPose::velocity)
      .def_readonly("acceleration", &sim::InterpolatedPose::acceleration)
      .def_readonly("rates", &sim::InterpolatedPose::rates);

  py::class_<sim::PoseRingBuffer>(m, "PoseRingBuffer")
      .def(py::init<double>(), py::arg("history_s") = 60.0)
      .def("clear", &sim::PoseRingBuffer::clear)
      .def("size", &sim::PoseRingBuffer::size)
      .def("empty", &sim::PoseRingBuffer::empty)
      .def("history_s", &sim::PoseRingBuffer::history_s)
      .def("earliest_time", &sim::PoseRingBuffer::earliest_time)
      .def("latest_time", &sim::PoseRingBuffer::latest_time)
      .def("push", &sim::PoseRingBuffer::push, py::arg("sample"))
      .def("push_state",
           [](sim::PoseRingBuffer& self, double t_s, const Vec3d& position, const Vec3d& rpy,
              const Vec3d& velocity, const Vec3d& rates) {
             self.push(sim::TickPoseSample{t_s, position, rpy, velocity, rates});
           },
           py::arg("t_s"), py::arg("position") = Vec3d{}, py::arg("rpy") = Vec3d{},
           py::arg("velocity") = Vec3d{}, py::arg("rates") = Vec3d{})
      .def("at", &sim::PoseRingBuffer::at, py::arg("t_s"))
      .def("retarded_hit_delay", &sim::PoseRingBuffer::retarded_hit_delay,
           py::arg("t_tx"), py::arg("tx_pos_ref"), py::arg("sound_speed"),
           py::arg("emission_offset") = 0.0, py::arg("passes") = 4)
      .def("slice_ins", &sim::PoseRingBuffer::slice_ins,
           py::arg("t_start"), py::arg("t_end"), py::arg("dt_resample") = 0.0,
           py::arg("relative_to_start") = true);
}
