// The C++ far-field beamformers and array calibration (libs/live beamform, calibrate) for
// Python: the counterparts of gpusonar.flank.farfield_beamform / mvdr_beamform and of
// gpusonar.calibrate. Like the Python stages they condition the record in place first.
#include <algorithm>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sonar/live/beamform.hpp"
#include "sonar/live/beamform_batched.hpp"
#include "sonar/live/calibrate.hpp"
#include "sonar/live/chain.hpp"
#include "vec_caster.hpp"

namespace py = pybind11;
using namespace sonar;  // NOLINT(google-build-using-namespace)

namespace {

// The fields of gpusonar.flank.BeamMap, so that flank.BeamMap(**result) is the Python object.
py::dict beam_map_dict(const live::BeamMap& m) {
  py::array_t<std::complex<float>> data({static_cast<py::ssize_t>(m.n_bearings), static_cast<py::ssize_t>(m.n_samples)});
  std::copy(m.data.begin(), m.data.end(), data.mutable_data());
  py::dict d;
  d["data"] = data;
  d["bearings"] = py::array_t<double>(static_cast<py::ssize_t>(m.bearings.size()), m.bearings.data());
  d["times"] = py::array_t<double>(static_cast<py::ssize_t>(m.times.size()), m.times.data());
  d["ranges"] = py::array_t<double>(static_cast<py::ssize_t>(m.ranges.size()), m.ranges.data());
  d["n_valid"] = m.n_valid;
  if (m.weights) {
    const live::MvdrWeights& w = *m.weights;
    py::array_t<std::complex<float>> coeff({static_cast<py::ssize_t>(w.n_sub), static_cast<py::ssize_t>(w.n_blocks),
                                            static_cast<py::ssize_t>(w.n_b), static_cast<py::ssize_t>(w.n_el)});
    std::copy(w.coeff.begin(), w.coeff.end(), coeff.mutable_data());
    py::array_t<double> tau({static_cast<py::ssize_t>(w.n_b), static_cast<py::ssize_t>(w.n_el)});
    std::copy(w.tau.begin(), w.tau.end(), tau.mutable_data());
    py::dict wd;
    wd["coeff"] = coeff;
    wd["f_abs"] = py::array_t<double>(static_cast<py::ssize_t>(w.f_abs.size()), w.f_abs.data());
    wd["tau"] = tau;
    wd["block"] = w.block;
    d["weights"] = wd;
  }
  return d;
}

live::ChannelErrors channel_errors(const std::vector<double>& gain, const std::vector<double>& phase, const std::vector<Vec3d>& position) {
  live::ChannelErrors e;
  e.gain = gain;
  e.phase = phase;
  e.position = position;
  return e;
}

}  // namespace

void bind_beamform(py::module_& m) {
  m.def(
      "steering_delays_cpp",
      [](const PingRecord& record, const std::vector<double>& bearings) {
        const std::vector<double> tau = live::steering_delays(record, bearings);
        py::array_t<double> a({static_cast<py::ssize_t>(bearings.size()), static_cast<py::ssize_t>(record.geometry.rx.size())});
        std::copy(tau.begin(), tau.end(), a.mutable_data());
        return a;
      },
      py::arg("record"), py::arg("bearings"), "Plane-wave delays p_n . u / c, [n_bearing, n_elements], s.");
  m.def(
      "farfield_beamform_cpp",
      [](PingRecord& record, const std::vector<double>& bearings, const std::string& window, Backend backend, int device,
         bool batched) {
        live::BeamMap map;
        {
          py::gil_scoped_release release;
          live::prepare(record, backend, device);
          map = live::farfield_beamform(record, bearings, window, backend, device, batched);
        }
        return beam_map_dict(map);
      },
      py::arg("record"), py::arg("bearings"), py::arg("window") = "rect", py::arg("backend") = Backend::Host,
      py::arg("device") = 0, py::arg("batched") = false,
      "Conventional far-field beamformer (C++). Conditions the record in place; returns the fields of\n"
      "gpusonar.flank.BeamMap as a dict: data [n_bearing, n_samples], bearings, times, ranges, n_valid.\n"
      "On the CUDA backend the transforms and the steered sums run on the device; batched=True runs the\n"
      "device's formulation on the host.");
  m.def(
      "mvdr_beamform_cpp",
      [](PingRecord& record, const std::vector<double>& bearings, std::int64_t n_subbands, double loading, std::int64_t block,
         std::int64_t guard_blocks, Backend backend, int device, bool batched, double noise_loading, double wng_db,
         bool keep_weights) {
        live::MvdrOptions o;
        o.noise_loading = noise_loading;
        o.wng_db = wng_db;
        o.keep_weights = keep_weights;
        o.n_subbands = n_subbands;
        o.loading = loading;
        o.block = block;
        o.guard_blocks = guard_blocks;
        live::BeamMap map;
        {
          py::gil_scoped_release release;
          live::prepare(record, backend, device);
          map = live::mvdr_beamform(record, bearings, o, backend, device, batched);
        }
        return beam_map_dict(map);
      },
      py::arg("record"), py::arg("bearings"), py::arg("n_subbands") = 32, py::arg("loading") = 3e-2, py::arg("block") = 256,
      py::arg("guard_blocks") = 1, py::arg("backend") = Backend::Host, py::arg("device") = 0, py::arg("batched") = false,
      py::arg("noise_loading") = 10.0, py::arg("wng_db") = 3.0, py::arg("keep_weights") = false,
      "Adaptive (MVDR) beamformer (C++). Conditions the record in place; returns the fields of\n"
      "gpusonar.flank.BeamMap as a dict. On the CUDA backend the covariances, their Cholesky factors, the\n"
      "solves and the application of the weights run on the device; batched=True runs the device's\n"
      "formulation on the host.");
  m.def(
      "mvdr_subband_weights_cpp",
      [](std::int64_t n, double sample_rate, double lo, double hi, std::int64_t n_subbands) {
        std::vector<std::int32_t> band;
        std::vector<float> weight;
        live::mvdr_subband_weights(n, sample_rate, lo, hi, n_subbands, band, weight);
        return py::make_tuple(band, weight);
      },
      py::arg("n"), py::arg("sample_rate"), py::arg("lo"), py::arg("hi"), py::arg("n_subbands"),
      "How the MVDR beamformer shares each frequency bin between its sub-bands (libs/live beamform.hpp; "
      "gpusonar.flank.mvdr_subband_weights the same): (lower sub-band or -1, its share).");
  // The C++ beamformers take a backend (python/gpusonar/flank.py, live.py).
  m.attr("BEAMFORM_BACKENDS") = true;
  m.def(
      "beamform_profile",
      [](bool reset) {
        const live::BeamformProfile p = live::beamform_profile();
        if (reset) live::beamform_profile_reset();
        py::dict d;
        d["transfer"] = p.transfer;
        d["transform"] = p.transform;
        d["sum"] = p.sum;
        d["band"] = p.band;
        d["outer"] = p.outer;
        d["factor"] = p.factor;
        d["solve"] = p.solve;
        d["apply"] = p.apply;
        d["farfield_calls"] = p.farfield_calls;
        d["mvdr_calls"] = p.mvdr_calls;
        return d;
      },
      py::arg("reset") = false,
      "Seconds in each step of the batched far-field and MVDR beamformers (CUDA backend, or batched=True) since the\n"
      "last reset: transfer, transform, sum (far field), band, outer, factor, solve, apply (MVDR), and the calls.");

  m.def(
      "calibrate_channel_responses_cpp",
      [](PingRecord& record, const Vec3d& source_position) {
        live::prepare(record);
        const auto v = live::channel_responses(record, source_position);
        return py::array_t<std::complex<double>>(static_cast<py::ssize_t>(v.size()), v.data());
      },
      py::arg("record"), py::arg("source_position"),
      "Complex response of each channel to a source at a known position (C++). Conditions the record in place.");
  m.def(
      "calibrate_estimate_cpp",
      [](const py::list& records, const std::vector<Vec3d>& source_positions, bool planar) {
        std::vector<const PingRecord*> ptrs;
        for (const auto& item : records) {
          auto& r = item.cast<PingRecord&>();
          live::prepare(r);
          ptrs.push_back(&r);
        }
        live::ChannelErrors e;
        {
          py::gil_scoped_release release;
          e = live::estimate_channel_errors(ptrs, source_positions, planar);
        }
        py::array_t<double> position({static_cast<py::ssize_t>(e.position.size()), py::ssize_t{3}});
        auto p = position.mutable_unchecked<2>();
        for (std::size_t i = 0; i < e.position.size(); ++i) {
          for (int k = 0; k < 3; ++k) p(static_cast<py::ssize_t>(i), k) = e.position[i][k];
        }
        // The fields of gpusonar.calibrate.ChannelErrors.
        py::dict d;
        d["gain"] = py::array_t<double>(static_cast<py::ssize_t>(e.gain.size()), e.gain.data());
        d["phase"] = py::array_t<double>(static_cast<py::ssize_t>(e.phase.size()), e.phase.data());
        d["position"] = position;
        d["residual_rms_deg"] = e.residual_rms_deg;
        return d;
      },
      py::arg("records"), py::arg("source_positions"), py::arg("planar") = true,
      "Gain, phase and element position errors from calibration pings (C++), one known source position\n"
      "per ping. Conditions the records in place; returns the fields of gpusonar.calibrate.ChannelErrors.");
  m.def(
      "calibrate_store_cpp",
      [](PingRecord& record, const std::vector<double>& gain, const std::vector<double>& phase, const std::vector<Vec3d>& position) {
        live::store_calibration(record, channel_errors(gain, phase, position));
      },
      py::arg("record"), py::arg("gain"), py::arg("phase"), py::arg("position"),
      "Write estimated channel errors into a record's calibration tables.");
  m.def(
      "calibrate_apply_cpp",
      [](PingRecord& record, const std::vector<double>& gain, const std::vector<double>& phase, const std::vector<Vec3d>& position) {
        live::prepare(record);
        live::apply_channel_errors(record, channel_errors(gain, phase, position));
      },
      py::arg("record"), py::arg("gain"), py::arg("phase"), py::arg("position"),
      "Condition the record, store the channel errors and remove gain and phase from its samples;\n"
      "the position offsets stay in the calibration table, where the beamformers read them.");
}
