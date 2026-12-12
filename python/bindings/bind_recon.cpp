#include <algorithm>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sonar/dsp/baseband.hpp"
#include "sonar/dsp/conditioning.hpp"
#include "sonar/dsp/pulse_compression.hpp"
#include "sonar/recon/backproject.hpp"
#include "sonar/recon/backproject_kernel.hpp"
#include "vec_caster.hpp"

namespace py = pybind11;
using namespace sonar;  // NOLINT(google-build-using-namespace)

namespace sonar {
std::shared_ptr<void> py_keepalive(py::object owner);
}  // namespace sonar

namespace {

using ArrD = py::array_t<double, py::array::c_style | py::array::forcecast>;

Backend parse_recon_backend(const py::object& obj) {
  if (py::isinstance<py::str>(obj)) {
    const auto s = obj.cast<std::string>();
    if (s == "host") return Backend::Host;
    if (s == "cuda") return Backend::Cuda;
    if (s == "metal") return Backend::Metal;
    if (s == "auto") return cuda_available() ? Backend::Cuda : (metal_available() ? Backend::Metal : Backend::Host);
    throw std::invalid_argument("backend must be Backend or 'host', 'cuda', 'metal', 'auto'");
  }
  return obj.cast<Backend>();
}

std::vector<const PingRecord*> ping_list(const py::list& pings) {
  std::vector<const PingRecord*> out;
  out.reserve(pings.size());
  for (const auto& item : pings) out.push_back(&item.cast<const PingRecord&>());
  return out;
}

std::vector<Vec3d> point_list(const ArrD& points) {
  if (points.ndim() != 2 || points.shape(1) != 3) {
    throw std::invalid_argument("points must have shape [n, 3]");
  }
  auto v = points.unchecked<2>();
  std::vector<Vec3d> out(static_cast<std::size_t>(points.shape(0)));
  for (py::ssize_t i = 0; i < points.shape(0); ++i) {
    out[static_cast<std::size_t>(i)] = {v(i, 0), v(i, 1), v(i, 2)};
  }
  return out;
}

recon::BpOptions make_options(const std::string& interp, bool stop_and_hop, float fov_factor,
                              bool directivity_weight, int spreading, int cull_block = 0,
                              const py::object& grid_shape = py::none()) {
  recon::BpOptions o;
  if (interp == "nearest") {
    o.interp = recon::Interp::Nearest;
  } else if (interp == "linear") {
    o.interp = recon::Interp::Linear;
  } else if (interp == "sinc") {
    o.interp = recon::Interp::Sinc;
  } else {
    throw std::invalid_argument("interp must be 'nearest', 'linear' or 'sinc'");
  }
  if (spreading < 0 || spreading > 2) throw std::invalid_argument("spreading must be 0, 1 or 2");
  o.stop_and_hop = stop_and_hop;
  o.fov_factor = fov_factor;
  o.directivity_weight = directivity_weight;
  o.spreading = spreading;
  o.cull_block = cull_block;
  if (!grid_shape.is_none()) {
    const auto shape = grid_shape.cast<std::pair<std::int64_t, std::int64_t>>();
    o.grid_rows = shape.first;
    o.grid_cols = shape.second;
  }
  return o;
}

/// `trajectory_allowance`: None or "table" = from each ping's residual table (never less
/// than the 2 cm; the default since D-92); "fixed" = the 2 cm for every ping, as before; a
/// number of metres.
recon::BpInputs session_inputs(const py::list& pings, const py::object& weights, int trajectory_upsample,
                               const py::object& trajectory_allowance = py::none()) {
  const auto ptrs = ping_list(pings);
  std::vector<std::vector<float>> w;
  const bool has_w = !weights.is_none();
  if (has_w) w = weights.cast<std::vector<std::vector<float>>>();
  float allowance = recon::kTrajectoryAllowanceFromTable;
  if (py::isinstance<py::str>(trajectory_allowance)) {
    const auto name = trajectory_allowance.cast<std::string>();
    if (name == "fixed") {
      allowance = recon::kTrajectoryAllowance;
    } else if (name != "table") {
      throw std::invalid_argument("trajectory_allowance must be None, \"table\", \"fixed\" or a number of metres");
    }
  } else if (!trajectory_allowance.is_none()) {
    allowance = trajectory_allowance.cast<float>();
    if (!(allowance >= 0.0F)) throw std::invalid_argument("trajectory_allowance must be >= 0 m");
  }
  py::gil_scoped_release release;
  return recon::make_inputs(ptrs, has_w ? &w : nullptr, trajectory_upsample, allowance);
}

using ArrF = py::array_t<float, py::array::c_style | py::array::forcecast>;

/// `refraction`: None, (interface_z, sediment_speed), or a dict from gpusonar.recon.profile_table (the sound-speed
/// profile correction, sonar-xp9i phase 2). The profile's arrays are held in prof_excess / prof_dsin for the call.
void set_refraction(recon::BpOptions& opt, const py::object& refraction, ArrF& prof_excess, ArrF& prof_dsin) {
  if (py::isinstance<py::dict>(refraction)) {
    // A depth-only sound-speed profile (sonar-xp9i phase 2): recon::BpProfileTable.
    const auto d = refraction.cast<py::dict>();
    for (const char* key : {"excess", "dsin", "zs0", "dzs", "z0", "dz", "r0", "dr", "c_ref", "knot_z", "knot_c",
                            "angle_margin"}) {
      if (!d.contains(key)) throw std::invalid_argument(std::string("refraction (profile table): missing key ") + key);
    }
    prof_excess = d["excess"].cast<ArrF>();
    prof_dsin = d["dsin"].cast<ArrF>();
    const auto axis = prof_excess.ndim() - 3;
    if ((axis != 0 && axis != 1) || prof_dsin.ndim() != prof_excess.ndim() ||
        !std::equal(prof_excess.shape(), prof_excess.shape() + prof_excess.ndim(), prof_dsin.shape()))
      throw std::invalid_argument("refraction (profile table): excess and dsin must be [n_zs, nz, nr] alike with optional azimuth axis");
    auto& t = opt.profile_table;
    if (axis) {
      t.n_az = static_cast<std::int32_t>(prof_excess.shape(0));
      t.az0 = d["az0"].cast<double>();
      t.daz = d["daz"].cast<double>();
      t.az_periodic = d["az_periodic"].cast<int>();
    }
    t.excess = prof_excess.data();
    t.dsin = prof_dsin.data();
    t.n_zs = static_cast<std::int32_t>(prof_excess.shape(axis));
    t.nz = static_cast<std::int32_t>(prof_excess.shape(axis + 1));
    t.nr = static_cast<std::int32_t>(prof_excess.shape(axis + 2));
    t.zs0 = d["zs0"].cast<double>();
    t.dzs = d["dzs"].cast<double>();
    t.z0 = d["z0"].cast<double>();
    t.dz = d["dz"].cast<double>();
    t.r0 = d["r0"].cast<double>();
    t.dr = d["dr"].cast<double>();
    t.c_ref = d["c_ref"].cast<double>();
    t.angle_margin = d["angle_margin"].cast<float>();
    const auto kz = d["knot_z"].cast<std::vector<double>>();
    const auto kc = d["knot_c"].cast<std::vector<double>>();
    if (kz.size() != kc.size() || kz.empty() || kz.size() > static_cast<std::size_t>(recon::kMaxProfileKnots)) {
      throw std::invalid_argument("refraction (profile table): 1 to 64 knots, as many depths as speeds");
    }
    if (d.contains("zs_nodes")) {
      const auto zn = d["zs_nodes"].cast<std::vector<double>>();
      if (zn.size() != static_cast<std::size_t>(t.n_zs) || zn.size() > static_cast<std::size_t>(recon::kMaxProfileKnots)) {
        throw std::invalid_argument("refraction (profile table): zs_nodes must list one depth per table, at most 64");
      }
      t.zs_exact = 1;
      std::copy(zn.begin(), zn.end(), t.zs_nodes);
    }
    t.n_knots = static_cast<std::int32_t>(kz.size());
    std::copy(kz.begin(), kz.end(), t.knot_z);
    std::copy(kc.begin(), kc.end(), t.knot_c);
    opt.profile = true;
  } else if (!refraction.is_none()) {
    // (interface_z, sediment_speed)
    const auto r = refraction.cast<std::pair<double, double>>();
    opt.refraction = true;
    opt.interface_z = r.first;
    opt.sediment_speed = r.second;
  }
}

py::object session_backproject(recon::BpSession& session, const ArrD& points, const std::string& interp,
                               bool stop_and_hop, float fov_factor, bool directivity_weight,
                               int spreading, Backend backend, bool return_weight_sum, int cull_block,
                               const py::object& grid_shape, const py::object& stats_out,
                               const std::string& position_lookup, const py::object& refraction,
                               int device, bool cuda_graph = false,
                               const py::object& ambiguity = py::none()) {
  const auto pts = point_list(points);
  auto opt = make_options(interp, stop_and_hop, fov_factor, directivity_weight, spreading, cull_block,
                          grid_shape);
  if (!ambiguity.is_none()) {
    // (du, rho): the along-track ambiguity weight (sonar-v6rn; recon::ambiguity_weight).
    const auto a = ambiguity.cast<std::pair<float, float>>();
    if (!(a.first > 0.0F) || !(a.second > 0.0F)) {
      throw std::invalid_argument("ambiguity: (grating spacing in direction cosine, level) must both be > 0");
    }
    opt.ambiguity_du = a.first;
    opt.ambiguity_level = a.second;
  }
  if (position_lookup == "analytic") {
    opt.position_lookup = recon::PositionLookup::Analytic;
  } else if (position_lookup == "software_table") {
    opt.position_lookup = recon::PositionLookup::SoftwareTable;
  } else if (position_lookup == "texture") {
    opt.position_lookup = recon::PositionLookup::Texture;
  } else {
    throw std::invalid_argument("position_lookup must be 'analytic', 'software_table' or 'texture'");
  }
  if (opt.position_lookup != recon::PositionLookup::Analytic && session.inputs().trajectory.empty()) {
    throw std::invalid_argument("this session was built without trajectory tables (trajectory_upsample = 0)");
  }
  opt.device = device;
  opt.cuda_graph = cuda_graph;
  ArrF prof_excess, prof_dsin;  // the profile correction's tables, held for the call
  set_refraction(opt, refraction, prof_excess, prof_dsin);
  recon::BpStats stats;
  py::array_t<std::complex<float>> image(static_cast<py::ssize_t>(pts.size()));
  py::array_t<float> wsum(static_cast<py::ssize_t>(return_weight_sum ? pts.size() : 0));
  std::fill_n(image.mutable_data(), pts.size(), std::complex<float>{});
  if (return_weight_sum) std::fill_n(wsum.mutable_data(), pts.size(), 0.0F);
  {
    auto* img = image.mutable_data();
    auto* ws = return_weight_sum ? wsum.mutable_data() : nullptr;
    py::gil_scoped_release release;
    session.backproject(backend, pts, opt, img, ws, &stats);
  }
  if (!stats_out.is_none()) {
    auto d = stats_out.cast<py::dict>();
    d["ping_blocks_total"] = stats.ping_blocks_total;
    d["ping_blocks_kept"] = stats.ping_blocks_kept;
  }
  if (return_weight_sum) return py::make_tuple(image, wsum);
  return std::move(image);
}

}  // namespace

void bind_recon(py::module_& m) {
  m.def(
      "to_baseband",
      [](PingRecord& record, double center_frequency, double bandwidth, double band_margin,
         double oversample, double edge_taper, Backend backend, int device, double cw_band_factor,
         double max_range_rate, double doppler_allowance_hz) {
        dsp::BasebandOptions o;
        o.center_frequency = center_frequency;
        o.bandwidth = bandwidth;
        o.band_margin = band_margin;
        o.oversample = oversample;
        o.edge_taper = edge_taper;
        o.cw_band_factor = cw_band_factor;
        o.max_range_rate = max_range_rate;
        o.doppler_allowance_hz = doppler_allowance_hz;
        py::gil_scoped_release release;
        dsp::to_baseband(record, o, backend, device);
      },
      py::arg("record"), py::arg("center_frequency") = 0.0, py::arg("bandwidth") = 0.0,
      py::arg("band_margin") = dsp::BasebandOptions{}.band_margin,
      py::arg("oversample") = dsp::BasebandOptions{}.oversample,
      py::arg("edge_taper") = dsp::BasebandOptions{}.edge_taper,
      py::arg("backend") = Backend::Host, py::arg("device") = 0,
      py::arg("cw_band_factor") = dsp::BasebandOptions{}.cw_band_factor,
      py::arg("max_range_rate") = 0.0, py::arg("doppler_allowance_hz") = 0.0,
      "Convert record.samples in place to complex baseband at a reduced rate.\n"
      "The band kept is `bandwidth`, or the transmit bandwidth times `band_margin`, or for a CW pulse\n"
      "`cw_band_factor` / duration. None of these allows for Doppler: an echo closing at v m/s is shifted by\n"
      "2 v f / c, which a long tone's band does not hold (1 m/s at 5 kHz is 6.7 Hz; a 1 s tone keeps 4 Hz).\n"
      "`max_range_rate` (m/s, the largest closing or opening range rate: the one-way range's rate of change,\n"
      "so the two-way path changes at twice it) widens the band by\n"
      "2 * (2 v f_top / c) for it, and `doppler_allowance_hz` by twice that many Hz (use it for a one-way\n"
      "arrival: v f / c). Both default to 0: no allowance, as before.");
  m.attr("BASEBAND_BAND_MARGIN") = dsp::BasebandOptions{}.band_margin;
  m.attr("BASEBAND_CW_BAND_FACTOR") = dsp::BasebandOptions{}.cw_band_factor;
  // The interpolator of a sampled pulse's envelope (pulse compression's replica), so that
  // python/gpusonar/sim/waveform.py and this library cannot drift apart unnoticed (audit K-7).
  m.attr("RESAMPLER_TAPS") = dsp::kResamplerTaps;
  m.attr("RESAMPLER_KAISER_BETA") = dsp::kResamplerKaiserBeta;

  m.def("remove_dc", [](PingRecord& r) { dsp::remove_dc(r); }, "Remove each channel's mean.");
  m.def("apply_calibration", [](PingRecord& r) { dsp::apply_calibration(r); },
        "Apply per-channel gain, phase and delay calibration to complex baseband samples,\n"
        "then reset those tables.");
  m.def(
      "apply_tvg",
      [](PingRecord& r, double spreading_db_per_decade, double absorption_db_per_m,
         double reference_range, double max_gain_db, bool undo_hardware_ramp) {
        dsp::TvgOptions o;
        o.spreading_db_per_decade = spreading_db_per_decade;
        o.absorption_db_per_m = absorption_db_per_m;
        o.reference_range = reference_range;
        o.max_gain_db = max_gain_db;
        o.undo_hardware_ramp = undo_hardware_ramp;
        const dsp::TvgReport rep = dsp::apply_tvg(r, o);
        py::dict d;
        d["gain_first_db"] = rep.gain_first_db;
        d["gain_last_db"] = rep.gain_last_db;
        d["clamped_samples"] = rep.clamped_samples;
        d["clamp_range"] = rep.clamp_range;
        d["shortfall_db"] = rep.shortfall_db;
        return d;
      },
      py::arg("record"), py::arg("spreading_db_per_decade") = dsp::TvgOptions{}.spreading_db_per_decade,
      py::arg("absorption_db_per_m") = dsp::TvgOptions{}.absorption_db_per_m,
      py::arg("reference_range") = dsp::TvgOptions{}.reference_range,
      py::arg("max_gain_db") = dsp::TvgOptions{}.max_gain_db,
      py::arg("undo_hardware_ramp") = dsp::TvgOptions{}.undo_hardware_ramp,
      "Deterministic digital time-varying gain; makes up what the hardware ramp did not.\n"
      "Law: spreading_db_per_decade * log10(R / reference_range) + 2 * absorption_db_per_m * R dB at the\n"
      "two-way range R = c t / 2, clamped at max_gain_db. The defaults are an echo's two-way spherical\n"
      "spreading (40; a one-way arrival needs 20) and NO absorption (right at a few kHz, 50 dB short at\n"
      "300 m and 330 kHz): gpusonar.recon.tvg_parameters derives both from a record. `absorption_db_per_m`\n"
      "is one way. Returns a report: the law at the first and last sample, how many samples were cut at\n"
      "max_gain_db, the range where the cut starts (NaN if none) and the shortfall at the last sample.");
  m.def(
      "whiten",
      [](const py::list& pings, double gamma, double smooth_hz, bool power_gain) {
        std::vector<PingRecord*> ptrs;
        for (const auto& item : pings) ptrs.push_back(&item.cast<PingRecord&>());
        dsp::WhitenOptions o;
        o.gamma = gamma;
        o.smooth_hz = smooth_hz;
        o.power_gain = power_gain;
        const auto g = dsp::whiten(ptrs, o);
        return py::array_t<float>(static_cast<py::ssize_t>(g.size()), g.data());
      },
      py::arg("pings"), py::arg("gamma") = 0.1, py::arg("smooth_hz") = 0.0,
      py::arg("power_gain") = true,
      "Spectral whitening (ASASIN Eq. 9), in place. Returns G(f) in FFT bin order.");
  m.def(
      "median_tvg",
      [](const py::list& pings, double alpha, bool power_gain, std::int64_t smooth_samples) {
        std::vector<PingRecord*> ptrs;
        for (const auto& item : pings) ptrs.push_back(&item.cast<PingRecord&>());
        dsp::MedianTvgOptions o;
        o.alpha = alpha;
        o.power_gain = power_gain;
        o.smooth_samples = smooth_samples;
        const auto g = dsp::median_tvg(ptrs, o);
        return py::array_t<float>(static_cast<py::ssize_t>(g.size()), g.data());
      },
      py::arg("pings"), py::arg("alpha") = 0.01, py::arg("power_gain") = true,
      py::arg("smooth_samples") = 0,
      "Median time-varying gain (ASASIN Eq. 10), in place. Returns G(t).");
  m.def(
      "drc",
      [](const py::array_t<float, py::array::c_style | py::array::forcecast>& magnitude,
         double target_median, double percentile) {
        std::vector<float> v(magnitude.data(), magnitude.data() + magnitude.size());
        dsp::DrcOptions o;
        o.target_median = target_median;
        o.percentile = percentile;
        const double q = dsp::drc(v, o);
        py::array_t<float> out(std::vector<py::ssize_t>(magnitude.shape(), magnitude.shape() + magnitude.ndim()));
        std::copy(v.begin(), v.end(), out.mutable_data());
        return py::make_tuple(out, q);
      },
      py::arg("magnitude"), py::arg("target_median") = 0.2, py::arg("percentile") = 99.99,
      "Dynamic range compression (ASASIN Eq. 11-12). Returns (image in [0, 1], q).");

  m.def(
      "pulse_compress",
      [](PingRecord& record, const std::string& window, double doppler_scale, Backend backend, int device) {
        dsp::PulseCompressionOptions o;
        if (window == "none") {
          o.window = dsp::ReplicaWindow::None;
        } else if (window == "hann") {
          o.window = dsp::ReplicaWindow::Hann;
        } else if (window == "hamming") {
          o.window = dsp::ReplicaWindow::Hamming;
        } else {
          throw std::invalid_argument("window must be 'none', 'hann' or 'hamming'");
        }
        o.doppler_scale = doppler_scale;
        py::gil_scoped_release release;
        dsp::pulse_compress(record, o, backend, device);
      },
      py::arg("record"), py::arg("window") = "none", py::arg("doppler_scale") = 1.0,
      py::arg("backend") = Backend::Host, py::arg("device") = 0,
      "Matched-filter record.samples (complex baseband) in place. An echo of delay tau\n"
      "peaks at time tau with its amplitude preserved.");

  const char* bp_doc =
      "Time-domain backprojection of conditioned pings onto points [n, 3].\n"
      "Returns the complex coherent sum per point. With cull_block > 0 and grid_shape\n"
      "(rows, cols), blocks of points outside a ping's beams are skipped for that ping;\n"
      "pass a dict as `stats` to receive the block counts.\n"
      "`refraction` = (interface_z, sediment_speed): both are required, neither has a default. Or a dict from\n"
      "gpusonar.recon.profile_table: travel times through a depth-only sound-speed profile (sonar-xp9i).\n"
      "`trajectory_allowance` (session-level: an argument of backproject() and of BackprojectSession)\n"
      "is what the field-of-view pre-test allows for the platform straying from its first-order pose\n"
      "within a ping: None or \"table\" (the default) = the largest residual of each ping's own trajectory\n"
      "table, at least 0.02 m (BP_TRAJECTORY_ALLOWANCE); \"fixed\" = 0.02 m for every ping, the behaviour\n"
      "before DECISIONS.md D-92; or a number of metres. It matters only with fov_factor > 0 and a\n"
      "trajectory table (position_lookup other than \"analytic\"); without a table both are 0.02 m.\n"
      "`ambiguity` = (du, rho) (sonar-v6rn): weight each ping's look at a point by the along-track ambiguity\n"
      "weight s^2 rho^2 / (s^2 rho^2 + a^2): s the two-way azimuth pattern there, a that at the receive\n"
      "array's grating lobes du = wavelength / element pitch away (gpusonar.recon.sas). None: off, unchanged.";
  m.def(
      "backproject",
      [](const py::list& pings, const ArrD& points, const std::string& interp, bool stop_and_hop,
         float fov_factor, bool directivity_weight, int spreading, const py::object& weights,
         Backend backend, bool return_weight_sum, int cull_block, const py::object& grid_shape,
         const py::object& stats_out, const std::string& position_lookup,
         int trajectory_upsample, const py::object& refraction, int device,
         const py::object& trajectory_allowance, bool cuda_graph, const py::object& ambiguity) -> py::object {
        const int upsample = position_lookup == "analytic" ? 0 : trajectory_upsample;
        recon::BpSession session(session_inputs(pings, weights, upsample, trajectory_allowance), cuda_graph);
        return session_backproject(session, points, interp, stop_and_hop, fov_factor, directivity_weight,
                                   spreading, backend, return_weight_sum, cull_block, grid_shape,
                                   stats_out, position_lookup, refraction, device, cuda_graph, ambiguity);
      },
      py::arg("pings"), py::arg("points"), py::arg("interp") = "sinc",
      py::arg("stop_and_hop") = false, py::arg("fov_factor") = 0.0F,
      py::arg("directivity_weight") = false, py::arg("spreading") = 0,
      py::arg("weights") = py::none(), py::arg("backend") = Backend::Host,
      py::arg("return_weight_sum") = false, py::arg("cull_block") = 0,
      py::arg("grid_shape") = py::none(), py::arg("stats") = py::none(),
      py::arg("position_lookup") = "analytic", py::arg("trajectory_upsample") = 8,
      py::arg("refraction") = py::none(), py::arg("device") = 0,
      py::arg("trajectory_allowance") = py::none(), py::arg("cuda_graph") = false,
      py::arg("ambiguity") = py::none(), bp_doc);
  m.attr("BP_TRAJECTORY_ALLOWANCE") = recon::kTrajectoryAllowance;

  py::class_<recon::BpSession>(m, "BackprojectSession",
      "A collection prepared once and imaged many times (tiles, depth layers, several\n"
      "devices). On the CUDA backend the samples stay on the device between calls.")
      .def(py::init([](const py::list& pings, const py::object& weights, int trajectory_upsample,
                       const py::object& trajectory_allowance, bool cuda_graph,
                       const py::object& backend, int device) {
             bool want_cuda_resident = false;
             if (!backend.is_none()) {
               const Backend b = parse_recon_backend(backend);
               if (cuda_graph && b != Backend::Cuda) {
                 throw std::invalid_argument("BackprojectSession: cuda_graph requires Backend::Cuda");
               }
               if (cuda_graph && !cuda_available()) {
                 throw std::invalid_argument("BackprojectSession: cuda_graph requires Backend::Cuda with an available CUDA device");
               }
               want_cuda_resident = (b == Backend::Cuda);
             }
             auto session = std::make_unique<recon::BpSession>(
                 session_inputs(pings, weights, trajectory_upsample, trajectory_allowance), cuda_graph);
             if (want_cuda_resident) {
               session->ensure_cuda_resident(device);
             }
             return session;
           }),
           py::arg("pings"), py::arg("weights") = py::none(), py::arg("trajectory_upsample") = 0,
           py::arg("trajectory_allowance") = py::none(), py::arg("cuda_graph") = false,
           py::arg("backend") = py::none(), py::arg("device") = 0)
      .def_property_readonly(
          "trajectory_residual_max",
          [](const recon::BpSession& s) {
            float worst = 0.0F;
            for (const recon::BpGroup& g : s.inputs().groups) worst = g.traj_residual_max > worst ? g.traj_residual_max : worst;
            return worst;
          },
          "Largest distance (m) of any ping's tabulated trajectory from its first-order pose; 0 without tables.")
      .def_property_readonly("resident_bytes", &recon::BpSession::resident_bytes,
                             "Bytes this session holds on CUDA devices.")
      .def("set_cuda_graph", &recon::BpSession::set_cuda_graph, py::arg("enable"),
           "Enable or disable steady-state CUDA Graph capture/replay on Backend::Cuda.")
      .def_property("cuda_graph", &recon::BpSession::cuda_graph, &recon::BpSession::set_cuda_graph)
      .def("cuda_graph_launches", &recon::BpSession::cuda_graph_launches,
           "Cumulative CUDA Graph launches executed across all devices of this session.")
      .def("cuda_graph_captures", &recon::BpSession::cuda_graph_captures,
           "Number of CUDA Graph captures instantiated across all devices of this session.")
      .def(
          "update_pings",
          [](recon::BpSession& session, const py::list& pings, const py::object& weights, int trajectory_upsample,
             const py::object& trajectory_allowance) {
            auto in = session_inputs(pings, weights, trajectory_upsample, trajectory_allowance);
            py::gil_scoped_release release;
            session.update_pings(std::move(in));
          },
          py::arg("pings"), py::arg("weights") = py::none(), py::arg("trajectory_upsample") = 0,
          py::arg("trajectory_allowance") = py::none(),
          "Update the session's pings in place, reusing resident CUDA slabs when sizes fit "
          "(steady-state CUDA Graph replay: ours).")
      .def(
          "samples_dlpack",
          [](py::object self, const py::object& device, const py::object& backend) {
            auto& session = self.cast<recon::BpSession&>();
            int dev = -1;
            if (!backend.is_none()) {
              const Backend b = parse_recon_backend(backend);
              if (b == Backend::Cuda) dev = device.is_none() ? 0 : device.cast<int>();
            } else if (!device.is_none()) {
              dev = device.cast<int>();
            }
            return session.samples_dlpack(dev, py_keepalive(std::move(self)));
          },
          py::arg("device") = py::none(), py::arg("backend") = py::none(),
          "Zero-copy borrowed DLPack v1.0 DeviceTensorView (DLPack: confirmed; the view: ours) "
          "of the session's ping samples (kDLCUDA when resident on CUDA, else kDLCPU).")
      .def(
          "cull_mask",
          [](const recon::BpSession& session, const ArrD& points, const std::pair<std::int64_t, std::int64_t>& grid_shape,
             int cull_block, float fov_factor) {
            if (cull_block < 1) throw std::invalid_argument("cull_mask: cull_block must be at least 1");
            const auto pts = point_list(points);
            const auto opt = make_options("linear", false, fov_factor, false, 0, cull_block, py::cast(grid_shape));
            std::vector<unsigned char> mask;
            {
              py::gil_scoped_release release;
              mask = recon::cull_mask(session.inputs(), pts, opt);
            }
            const auto blocks = [cull_block](std::int64_t n) { return (n + cull_block - 1) / cull_block; };
            const auto n_groups = static_cast<py::ssize_t>(session.inputs().groups.size());
            py::array_t<std::uint8_t> out({n_groups, static_cast<py::ssize_t>(blocks(grid_shape.first)),
                                           static_cast<py::ssize_t>(blocks(grid_shape.second))});
            if (static_cast<py::ssize_t>(mask.size()) != out.size()) {
              throw std::logic_error("cull_mask: unexpected mask size");
            }
            std::copy(mask.begin(), mask.end(), out.mutable_data());
            return out;
          },
          py::arg("points"), py::arg("grid_shape"), py::arg("cull_block"), py::arg("fov_factor"),
          "The ray-culling mask backproject uses (host): uint8 [pings, block rows, block cols], 1 = the\n"
          "ping visits that block of cull_block x cull_block points of the row-major grid `grid_shape`.")
      .def(
          "backproject",
          [](recon::BpSession& session, const ArrD& points, const std::string& interp, bool stop_and_hop,
             float fov_factor, bool directivity_weight, int spreading, Backend backend,
             bool return_weight_sum, int cull_block, const py::object& grid_shape,
             const py::object& stats_out, const std::string& position_lookup,
             const py::object& refraction, int device, bool cuda_graph,
             const py::object& ambiguity) -> py::object {
            return session_backproject(session, points, interp, stop_and_hop, fov_factor,
                                       directivity_weight, spreading, backend, return_weight_sum,
                                       cull_block, grid_shape, stats_out, position_lookup, refraction,
                                       device, cuda_graph, ambiguity);
          },
          py::arg("points"), py::arg("interp") = "sinc", py::arg("stop_and_hop") = false,
          py::arg("fov_factor") = 0.0F, py::arg("directivity_weight") = false,
          py::arg("spreading") = 0, py::arg("backend") = Backend::Host,
          py::arg("return_weight_sum") = false, py::arg("cull_block") = 0,
          py::arg("grid_shape") = py::none(), py::arg("stats") = py::none(),
          py::arg("position_lookup") = "analytic", py::arg("refraction") = py::none(),
          py::arg("device") = 0, py::arg("cuda_graph") = false, py::arg("ambiguity") = py::none(), bp_doc);

  m.def("refracted_time", &recon::refracted_time, py::arg("sensor"), py::arg("point"),
        py::arg("c_water"), py::arg("c_sediment"), py::arg("interface_z"),
        "One-way travel time with Snell refraction at a flat interface (the kernel's routine).");

  m.def(
      "debug_delays",
      [](const py::list& pings, const ArrD& points, bool stop_and_hop, const py::object& refraction,
         const std::string& arithmetic) {
        if (arithmetic != "double" && arithmetic != "metal") {
          throw std::invalid_argument("debug_delays: arithmetic must be 'double' (the host and CUDA kernel) or "
                                      "'metal' (the Metal kernel's double-single arithmetic, run on the host)");
        }
        const auto ptrs = ping_list(pings);
        const auto pts = point_list(points);
        recon::BpOptions opt;
        opt.stop_and_hop = stop_and_hop;
        ArrF prof_excess, prof_dsin;
        if (!refraction.is_none() && !py::isinstance<py::dict>(refraction)) {
          throw std::invalid_argument("debug_delays: `refraction` takes a profile table (a dict) only");
        }
        set_refraction(opt, refraction, prof_excess, prof_dsin);
        const recon::BpInputs in = recon::make_inputs(ptrs);
        std::vector<double> pos, phase;
        recon::debug_delays(in, pts, opt, pos, phase, arithmetic == "metal");
        const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(pts.size()),
                                             static_cast<py::ssize_t>(in.records.size())};
        py::array_t<double> a(shape), b(shape);
        std::copy(pos.begin(), pos.end(), a.mutable_data());
        std::copy(phase.begin(), phase.end(), b.mutable_data());
        return py::make_tuple(a, b);
      },
      py::arg("pings"), py::arg("points"), py::arg("stop_and_hop") = false, py::arg("refraction") = py::none(),
      py::arg("arithmetic") = "double",
      "Test hook: (sample position, carrier phase in cycles) per (point, record), exactly\n"
      "as the kernel computes them. `refraction`: a profile table (gpusonar.recon.profile_table) or None.\n"
      "`arithmetic`: 'double' (the host and CUDA kernel) or 'metal' (the Metal kernel's double-single\n"
      "arithmetic from ds_float.hpp compiled for the host: an emulation, NaN where it skips a ping).");
}
