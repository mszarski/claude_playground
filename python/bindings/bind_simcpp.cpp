// Bindings of the simulator parts ported from NumPy: the eigenray providers without a
// ray tracer (sonar/sim/paths.hpp) and scattering-function reverberation
// (sonar/sim/reverb.hpp). python/gpusonar/sim/engine.py chooses between these and the
// NumPy implementations.
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <memory>
#include <optional>

#include "sonar/sim/acoustic_laws.hpp"
#include "sonar/sim/mesh_targets.hpp"
#include "sonar/sim/own_rays.hpp"
#include "sonar/sim/own_rays3d.hpp"
#include "sonar/sim/paths.hpp"
#include "sonar/sim/refraction.hpp"
#include "sonar/sim/reverb.hpp"
#include "sonar/sim/reverb_batched.hpp"
#include "sonar/sim/reverb_components.hpp"
#include "sonar/sim/occluders.hpp"
#include "vec_caster.hpp"

namespace py = pybind11;
using namespace sonar;  // NOLINT(google-build-using-namespace)

namespace {

using ArrD = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrC = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>;
using ArrB = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using cd = std::complex<double>;

/// A vector as a NumPy array of element type `As` (the same size as T) without a copy:
/// the array keeps the vector alive.
template <typename T, typename As = T>
py::array to_array(std::vector<T>&& v, const std::vector<py::ssize_t>& shape) {
  static_assert(sizeof(T) == sizeof(As), "element types must have the same size");
  auto* held = new std::vector<T>(std::move(v));
  const py::capsule owner(held, [](void* ptr) { delete static_cast<std::vector<T>*>(ptr); });
  return py::array(py::dtype::of<As>(), shape, held->data(), owner);
}

void require_points(const ArrD& a, const char* name) {
  if (a.ndim() != 2 || a.shape(1) != 3) throw std::invalid_argument(std::string(name) + " must have shape [n, 3]");
}

/// The Python EigenraySet's fields, as a dict of arrays.
py::dict set_dict(sim::EigenraySet&& e) {
  const py::ssize_t s = e.n_points, k = e.n_rays;
  py::dict d;
  d["delay"] = to_array(std::move(e.delay), {s, k});
  d["amplitude"] = to_array(std::move(e.amplitude), {s, k});
  d["launch"] = to_array(std::move(e.launch), {s, k, 3});
  d["arrival"] = to_array(std::move(e.arrival), {s, k, 3});
  d["n_surface"] = to_array(std::move(e.n_surface), {s, k});
  d["n_bottom"] = to_array(std::move(e.n_bottom), {s, k});
  d["valid"] = to_array<std::uint8_t, bool>(std::move(e.valid), {s, k});  // 0 or 1 in every byte
  d["sound_speed"] = e.sound_speed;
  return d;
}

/// The fields two_way_paths reads, as a view of arrays [S, K] (directions [S, K, 3]).
sim::EigenrayView set_view(const ArrD& delay, const ArrC& amplitude, const ArrD& launch, const ArrD& arrival,
                           const ArrB& valid, double sound_speed) {
  if (delay.ndim() != 2) throw std::invalid_argument("delay must have shape [points, rays]");
  const py::ssize_t s = delay.shape(0), k = delay.shape(1);
  const auto same = [&](const py::array& a) { return a.ndim() == 2 && a.shape(0) == s && a.shape(1) == k; };
  const auto dirs = [&](const py::array& a) {
    return a.ndim() == 3 && a.shape(0) == s && a.shape(1) == k && a.shape(2) == 3;
  };
  if (!same(amplitude) || !same(valid) || !dirs(launch) || !dirs(arrival)) {
    throw std::invalid_argument("eigenray arrays must share the shape [points, rays]");
  }
  static_assert(sizeof(bool) == 1, "numpy bool arrays are read as bytes");
  return {s,           k,              sound_speed,    delay.data(), amplitude.data(),
          launch.data(), arrival.data(), reinterpret_cast<const std::uint8_t*>(valid.data())};
}

/// The three reverberation entry points below that take no sound speed (which rows are
/// active, the sector standard deviations, the final transform) never read it, but the
/// shared parameter check in libs/sim/src/reverb.cpp demands a positive value. This is that
/// placeholder, named so that it cannot be mistaken for a physical default (audit S-4): an
/// entry point that starts to use the sound speed must take it from its caller instead.
constexpr double kSoundSpeedNotUsed = 1500.0;

/// A bottom half-space from propagation._fluid_bottom's tuple: (speed, density, attenuation, water_density) for a
/// fluid, or those and (shear_speed, shear_attenuation) for an elastic solid (A8).
/// `roughness` of penetration: rough as RoughPatches.cpp_args gives it: (w2, gamma2, K0, seed, patch, refine, floor_db,
/// bin, max_pairs), every field stated, and optionally a tenth, refine_entry (SIM-6, opt-in; absent: false).
sim::SedimentRoughness rough_config(const py::object& roughness) {
  const auto t = roughness.cast<py::tuple>();
  if (t.size() != 9 && t.size() != 10) {
    throw std::invalid_argument("roughness: (w2, gamma2, K0, seed, patch, refine, floor_db, bin, max_pairs[, refine_entry])");
  }
  sim::SedimentRoughness r;
  r.w2 = t[0].cast<double>();
  r.gamma2 = t[1].cast<double>();
  r.K0 = t[2].cast<double>();
  r.seed = t[3].cast<std::uint64_t>();
  r.patch = t[4].cast<double>();
  r.refine = t[5].cast<double>();
  r.floor_db = t[6].cast<double>();
  r.bin = t[7].cast<double>();
  r.max_pairs = t[8].cast<std::int64_t>();
  r.refine_entry = t.size() == 10 && t[9].cast<bool>();
  return r;
}

sim::FluidBottom fluid_bottom(const py::object& bottom, bool legacy_phase = false) {
  const auto t = bottom.cast<py::tuple>();
  if (t.size() != 4 && t.size() != 6) {
    throw std::invalid_argument("a bottom is (speed, density, attenuation, water_density[, shear_speed, shear_attenuation])");
  }
  sim::FluidBottom b{t[0].cast<double>(), t[1].cast<double>(), t[2].cast<double>(), t[3].cast<double>()};
  if (t.size() == 6) {
    b.shear_speed = t[4].cast<double>();
    b.shear_attenuation = t[5].cast<double>();
  }
  b.legacy_phase = legacy_phase;
  return b;
}

/// An image-source configuration from the binding's arguments. Nothing is defaulted here
/// that the C++ struct does not default (audit S-1, S-3): a bottom without a coefficient
/// or a sediment, and a missing max_order, are errors raised by sim::check_config.
sim::ImageSourceConfig image_config(double sound_speed, const py::object& surface_z, const py::object& bottom_z,
                                    cd surface_coefficient, const py::object& bottom_coefficient,
                                    const py::object& max_order,
                                    const std::vector<std::tuple<int, double, cd>>& walls, const py::object& bottom,
                                    bool legacy_phase = false) {
  sim::ImageSourceConfig cfg;
  cfg.sound_speed = sound_speed;
  cfg.has_surface = !surface_z.is_none();
  if (cfg.has_surface) cfg.surface_z = surface_z.cast<double>();
  cfg.has_bottom = !bottom_z.is_none();
  if (cfg.has_bottom) cfg.bottom_z = bottom_z.cast<double>();
  cfg.surface_coefficient = surface_coefficient;
  if (!bottom_coefficient.is_none()) cfg.bottom_coefficient = bottom_coefficient.cast<cd>();
  if (!max_order.is_none()) cfg.max_order = max_order.cast<int>();
  for (const auto& [axis, position, coefficient] : walls) cfg.walls.push_back({axis, position, coefficient});
  cfg.has_fluid_bottom = !bottom.is_none();
  if (cfg.has_fluid_bottom) cfg.fluid_bottom = fluid_bottom(bottom, legacy_phase);
  return cfg;
}

/// The first `n` rows of an array that was sized for more.
template <typename T>
py::array_t<T> first_rows(const py::array_t<T>& a, py::ssize_t n, py::ssize_t width) {
  if (a.shape(0) == n) return a;
  const std::vector<py::ssize_t> shape = width > 0 ? std::vector<py::ssize_t>{n, width} : std::vector<py::ssize_t>{n};
  py::array_t<T> out(shape);
  if (n > 0) std::memcpy(out.mutable_data(), a.data(), static_cast<std::size_t>(n * (width > 0 ? width : 1)) * sizeof(T));
  return out;
}

}  // namespace

void bind_simcpp(py::module_& m) {
  m.def(
      "sim_free_field_eigenrays",
      [](double sound_speed, const Vec3d& source, const ArrD& points) {
        require_points(points, "points");
        sim::EigenraySet e;
        {
          py::gil_scoped_release release;
          e = sim::free_field_eigenrays(sound_speed, source, points.data(), points.shape(0));
        }
        return set_dict(std::move(e));
      },
      py::arg("sound_speed"), py::arg("source"), py::arg("points"),
      "Direct-path eigenrays from `source` to `points` [S, 3]: a dict of the EigenraySet fields.");

  m.def(
      "sim_image_source_eigenrays",
      [](double sound_speed, const Vec3d& source, const ArrD& points, const py::object& surface_z,
         const py::object& bottom_z, cd surface_coefficient, const py::object& bottom_coefficient,
         const py::object& max_order, const std::vector<std::tuple<int, double, cd>>& walls,
         const py::object& bottom, bool legacy_phase) {
        require_points(points, "points");
        const sim::ImageSourceConfig cfg = image_config(sound_speed, surface_z, bottom_z, surface_coefficient,
                                                        bottom_coefficient, max_order, walls, bottom, legacy_phase);
        sim::EigenraySet e;
        {
          py::gil_scoped_release release;
          e = sim::image_source_eigenrays(cfg, source, points.data(), points.shape(0));
        }
        return set_dict(std::move(e));
      },
      py::arg("sound_speed"), py::arg("source"), py::arg("points"), py::arg("surface_z") = 0.0,
      py::arg("bottom_z") = py::none(), py::arg("surface_coefficient") = cd{-1.0, 0.0},
      py::arg("bottom_coefficient") = py::none(), py::arg("max_order") = py::none(),
      py::arg("walls") = std::vector<std::tuple<int, double, cd>>{}, py::arg("bottom") = py::none(),
      py::arg("legacy_phase") = false,
      "Image-source eigenrays (flat surface and bottom, optional walls [(axis, position, coefficient)] and a "
      "fluid bottom (speed, density, attenuation, water_density)): a dict of the EigenraySet fields.\n"
      "`max_order` (bounces along one path) is required, and a bottom needs `bottom_coefficient` or `bottom`:\n"
      "neither has a default. Paths with more than `max_order` bounces are not computed\n"
      "(sim_image_series_truncation gives what that leaves out).");

  m.def(
      "sim_plane_image_eigenrays",
      [](double sound_speed, const Vec3d& source, const ArrD& points, const py::list& planes, int max_order,
         int wall_order, cd bottom_coefficient, const py::object& bottom, bool legacy_phase) {
        require_points(points, "points");
        sim::PlaneImageConfig cfg;
        cfg.sound_speed = sound_speed;
        cfg.max_order = max_order;
        cfg.wall_order = wall_order;
        cfg.bottom_coefficient = bottom_coefficient;
        cfg.has_fluid_bottom = !bottom.is_none();
        if (cfg.has_fluid_bottom) cfg.fluid_bottom = fluid_bottom(bottom, legacy_phase);
        for (const py::handle item : planes) {
          // (kind, point, normal, coefficient or None, [(axis, lower, upper), ...])
          const auto t = item.cast<py::tuple>();
          if (t.size() != 5) throw std::invalid_argument("a plane is (kind, point, normal, coefficient, bounds)");
          sim::Plane p;
          const auto kind = t[0].cast<std::string>();
          if (kind == "surface") {
            p.kind = sim::PlaneKind::Surface;
          } else if (kind == "bottom") {
            p.kind = sim::PlaneKind::Bottom;
          } else if (kind == "wall") {
            p.kind = sim::PlaneKind::Wall;
          } else {
            throw std::invalid_argument("plane kind must be surface, bottom or wall, not " + kind);
          }
          p.point = t[1].cast<Vec3d>();
          p.normal = t[2].cast<Vec3d>();  // already unit (`_Plane` normalises it): taken as given
          if (!t[3].is_none()) p.coefficient = t[3].cast<cd>();
          for (const auto& [axis, lower, upper] : t[4].cast<std::vector<std::tuple<int, double, double>>>()) {
            if (axis < 0 || axis > 2) throw std::invalid_argument("a bound's axis must be 0, 1 or 2");
            p.has_bound[axis] = true;
            p.lower[axis] = lower;
            p.upper[axis] = upper;
          }
          cfg.planes.push_back(p);
        }
        sim::EigenraySet e;
        {
          py::gil_scoped_release release;
          e = sim::plane_image_eigenrays(cfg, source, points.data(), points.shape(0));
        }
        return set_dict(std::move(e));
      },
      py::arg("sound_speed"), py::arg("source"), py::arg("points"), py::arg("planes"), py::arg("max_order"),
      py::arg("wall_order"), py::arg("bottom_coefficient"), py::arg("bottom") = py::none(),
      py::arg("legacy_phase") = false,
      "Image-source eigenrays of the general construction (propagation._PlaneImages): `planes` a list of\n"
      "(kind 'surface' | 'bottom' | 'wall', point [3], unit normal [3] into the water, coefficient or None for a\n"
      "bottom, bounds [(axis, lower, upper), ...]); `max_order` surface and bottom bounces and `wall_order` wall\n"
      "bounces a path; a bottom bounce takes the Rayleigh coefficient of `bottom` (speed, density, attenuation,\n"
      "water_density) at its own grazing angle, or `bottom_coefficient`. A dict of the EigenraySet fields.");

  m.def(
      "sim_image_series_truncation",
      [](double sound_speed, double source_z, double receiver_z, double range, const py::object& surface_z,
         const py::object& bottom_z, cd surface_coefficient, const py::object& bottom_coefficient,
         const py::object& max_order, const py::object& bottom, bool legacy_phase) {
        return sim::image_series_truncation(
            image_config(sound_speed, surface_z, bottom_z, surface_coefficient, bottom_coefficient, max_order, {},
                         bottom, legacy_phase),
            source_z, receiver_z, range);
      },
      py::arg("sound_speed"), py::arg("source_z"), py::arg("receiver_z"), py::arg("range"),
      py::arg("surface_z") = 0.0, py::arg("bottom_z") = py::none(),
      py::arg("surface_coefficient") = cd{-1.0, 0.0}, py::arg("bottom_coefficient") = py::none(),
      py::arg("max_order") = py::none(), py::arg("bottom") = py::none(), py::arg("legacy_phase") = false,
      "What cutting the image series at `max_order` leaves out: the largest amplitude among the rays with\n"
      "max_order + 1 bounces between depths `source_z` and `receiver_z` a horizontal `range` apart, relative\n"
      "to the direct path's (0 when the series has ended).");

  m.def(
      "sim_rayleigh_reflection",
      [](const ArrD& grazing, double c_water, double speed, double density, double attenuation, double water_density,
         double shear_speed, double shear_attenuation, bool legacy_phase) {
        py::array_t<cd> out(std::vector<py::ssize_t>(grazing.shape(), grazing.shape() + grazing.ndim()));
        const sim::FluidBottom b{speed, density, attenuation, water_density, shear_speed, shear_attenuation, legacy_phase};
        for (py::ssize_t i = 0; i < grazing.size(); ++i) {
          out.mutable_data()[i] = sim::rayleigh_reflection(grazing.data()[i], c_water, b);
        }
        return out;
      },
      py::arg("grazing"), py::arg("c_water"), py::arg("speed"), py::arg("density"), py::arg("attenuation") = 0.0,
      py::arg("water_density") = 1.0, py::arg("shear_speed") = 0.0, py::arg("shear_attenuation") = 0.0,
      py::arg("legacy_phase") = false,
      "Rayleigh reflection coefficient of a fluid half-space at grazing angles (rad); with shear_speed > 0 (m/s) and\n"
      "shear_attenuation (dB/wavelength) that of an elastic one, J&R (9.34)-(9.40).");

  m.def(
      "sim_snell_crossing",
      [](const Vec3d& source, const ArrD& points, double c_water, double c_sediment, double interface_z) {
        require_points(points, "points");
        const py::ssize_t s = points.shape(0);
        py::array_t<double> time(s);
        py::array_t<double> cross({s, py::ssize_t{3}});
        {
          py::gil_scoped_release release;
          sim::snell_crossing(source, points.data(), s, c_water, c_sediment, interface_z, time.mutable_data(),
                              cross.mutable_data());
        }
        return py::make_tuple(time, cross);
      },
      py::arg("source"), py::arg("points"), py::arg("c_water"), py::arg("c_sediment"), py::arg("interface_z"),
      "Least-time paths through a flat water-sediment interface: (travel time [S], crossing points [S, 3]).");

  m.def(
      "sim_sediment_eigenrays",
      [](double sound_speed, double sediment_speed, double interface_z, cd transmission, const Vec3d& source,
         const ArrD& points, const py::object& bottom, const py::object& frequency, bool evanescent,
         const py::object& roughness, bool legacy_phase) {
        require_points(points, "points");
        sim::SedimentConfig cfg;
        cfg.sound_speed = sound_speed;
        cfg.sediment_speed = sediment_speed;
        cfg.interface_z = interface_z;
        cfg.transmission = transmission;
        cfg.fluid = !bottom.is_none();
        if (cfg.fluid) {
          // (speed, density, attenuation, water_density), as for an image-source fluid bottom
          const auto t = bottom.cast<std::tuple<double, double, double, double>>();
          cfg.bottom = {std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)};
          cfg.bottom.legacy_phase = legacy_phase;
          if (!frequency.is_none()) cfg.frequency = frequency.cast<double>();
          cfg.evanescent = evanescent;
        }
        if (!roughness.is_none()) {
          cfg.rough = true;
          cfg.roughness = rough_config(roughness);
        }
        sim::EigenraySet e;
        {
          py::gil_scoped_release release;
          e = sim::sediment_eigenrays(cfg, source, points.data(), points.shape(0));
        }
        return set_dict(std::move(e));
      },
      py::arg("sound_speed"), py::arg("sediment_speed"), py::arg("interface_z"), py::arg("transmission"),
      py::arg("source"), py::arg("points"), py::arg("bottom") = py::none(), py::arg("frequency") = py::none(), py::arg("evanescent") = false,
      py::arg("roughness") = py::none(), py::arg("legacy_phase") = false,
      "One refracted eigenray per point below a flat sediment interface: a dict of the EigenraySet fields. With "
      "`bottom` (speed, density, attenuation dB/wavelength, water_density) and `frequency` (Hz): the opt-in fluid "
      "penetration (transmission coefficient, reciprocity factor, attenuation in the sediment; `evanescent`: the evanescent field below the critical angle). "
      "With `roughness` (w2, gamma2, K0, seed, patch, refine, floor_db, bin, max_pairs) as well: penetration: rough (G-13), the "
      "roughness-scattered bins of the sub-critical points as further rays (sonar/sim/penetration.hpp); a point whose leg's rays "
      "squared exceed max_pairs raises ValueError (the cost cap). A tenth field `refine_entry` (bool, SIM-6, opt-in) refines "
      "the quadtree about each ping's Snell entry point too.");

  m.def(
      "sim_rough_point_rays",
      [](double sound_speed, double interface_z, const py::object& bottom, double frequency, const Vec3d& source,
         const Vec3d& point, const py::object& roughness, bool legacy_phase) {
        sim::SedimentConfig cfg;
        cfg.sound_speed = sound_speed;
        cfg.interface_z = interface_z;
        const auto t = bottom.cast<std::tuple<double, double, double, double>>();
        cfg.bottom = {std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)};
        cfg.bottom.legacy_phase = legacy_phase;
        cfg.sediment_speed = std::get<0>(t);
        cfg.fluid = true;
        cfg.evanescent = true;
        cfg.frequency = frequency;
        cfg.rough = true;
        cfg.roughness = rough_config(roughness);
        sim::RoughBins b;
        {
          py::gil_scoped_release release;
          b = sim::rough_point_rays(cfg, source, point);
        }
        const auto n = static_cast<py::ssize_t>(b.delay.size());
        return py::make_tuple(to_array(std::move(b.delay), {n}), to_array(std::move(b.amplitude), {n}),
                              to_array(std::move(b.launch), {n, py::ssize_t{3}}),
                              to_array(std::move(b.arrival), {n, py::ssize_t{3}}));
      },
      py::arg("sound_speed"), py::arg("interface_z"), py::arg("bottom"), py::arg("frequency"), py::arg("source"),
      py::arg("point"), py::arg("roughness"), py::arg("legacy_phase") = false,
      "The delay bins of one buried point (penetration.RoughPatches.point_rays): (delay [B], amplitude [B], launch [B, 3], "
      "arrival [B, 3]); `bottom` (speed, density, attenuation dB/wavelength, water_density), `roughness` as "
      "sim_sediment_eigenrays takes it.");

  m.def(
      "sim_rough_patch_coefficients",
      [](std::uint64_t seed, const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& level,
         const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& i,
         const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& j) {
        if (level.size() != i.size() || level.size() != j.size()) throw std::invalid_argument("level, i, j: one size");
        py::array_t<cd> out(level.size());
        for (py::ssize_t k = 0; k < level.size(); ++k) {
          out.mutable_data()[k] = sim::rough_patch_coefficient(seed, level.data()[k], i.data()[k], j.data()[k]);
        }
        return out;
      },
      py::arg("seed"), py::arg("level"), py::arg("i"), py::arg("j"),
      "The complex Gaussian deviates of interface cells (level, i, j) for `seed` (penetration.patch_coefficients).");

  m.def(
      "sim_rough_quadtree_cells",
      [](double px, double py, double radius, double finest, double refine, const py::object& entry) {
        const bool has_entry = !entry.is_none();
        double ex = 0.0, ey = 0.0;
        if (has_entry) {
          const auto e = entry.cast<std::tuple<double, double>>();
          ex = std::get<0>(e);
          ey = std::get<1>(e);
        }
        sim::QuadtreeCells c = sim::rough_quadtree_cells(px, py, radius, finest, refine, has_entry, ex, ey);
        const auto n = static_cast<py::ssize_t>(c.cx.size());
        return py::make_tuple(to_array(std::move(c.level), {n}), to_array(std::move(c.i), {n}),
                              to_array(std::move(c.j), {n}), to_array(std::move(c.cx), {n}),
                              to_array(std::move(c.cy), {n}), to_array(std::move(c.side), {n}));
      },
      py::arg("px"), py::arg("py"), py::arg("radius"), py::arg("finest"), py::arg("refine"), py::arg("entry") = py::none(),
      "Interface cells of the global quadtree about a point: (level, i, j, cx, cy, side) (penetration.quadtree_cells); "
      "`entry` (x, y): refine about that point too (SIM-6).");

  m.def("sim_rough_sediment_radius", &sim::rough_sediment_radius, py::arg("depth"), py::arg("k_loss"),
        py::arg("floor_db"), "Horizontal reach of the cells about a buried point (penetration._sediment_radius).");

  m.def(
      "sim_rough_sigma_wp",
      [](const ArrD& K_s, const ArrD& K_i, double k_w, double a_rho, double nu, double delta, double w2, double gamma2,
         double K0) {
        if (K_s.ndim() != 2 || K_s.shape(1) != 2 || K_i.ndim() != 2 || K_i.shape(1) != 2 || K_s.shape(0) != K_i.shape(0)) {
          throw std::invalid_argument("K_s and K_i must have shape [n, 2]");
        }
        py::array_t<double> out(K_s.shape(0));
        for (py::ssize_t k = 0; k < K_s.shape(0); ++k) {
          out.mutable_data()[k] = sim::rough_sigma_wp(K_s.data()[2 * k], K_s.data()[2 * k + 1], K_i.data()[2 * k],
                                                      K_i.data()[2 * k + 1], k_w, a_rho, nu, delta, w2, gamma2, K0);
        }
        return out;
      },
      py::arg("K_s"), py::arg("K_i"), py::arg("k_w"), py::arg("a_rho"), py::arg("nu"), py::arg("delta"), py::arg("w2"),
      py::arg("gamma2"), py::arg("K0"),
      "The water-to-sediment cross section of penetration.sigma_wp (obliquity=True) for wave vectors [n, 2].");

  using ArrI = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
  m.def(
      "sim_two_way_paths",
      [](const ArrD& out_delay, const ArrC& out_amplitude, const ArrD& out_launch, const ArrD& out_arrival,
         const ArrB& out_valid, double out_sound_speed, const ArrD& back_delay, const ArrC& back_amplitude,
         const ArrD& back_launch, const ArrD& back_arrival, const ArrB& back_valid, double back_sound_speed,
         const Vec3d& tx_position, const Vec3d& rx_reference, const ArrC& amplitudes, const py::object& velocities,
         const py::object& lambert, const py::object& normals, const py::object& out_range_rate,
         const py::object& back_range_rate, bool exact_ray_doppler,
         const py::object& out_n_surface, const py::object& out_n_bottom,
         const py::object& back_n_surface, const py::object& back_n_bottom,
         const py::object& target_sound_speed) -> py::tuple {
        sim::EigenrayView out = set_view(out_delay, out_amplitude, out_launch, out_arrival, out_valid, out_sound_speed);
        sim::EigenrayView back =
            set_view(back_delay, back_amplitude, back_launch, back_arrival, back_valid, back_sound_speed);
        const py::ssize_t s = out.n_points;
        if (back.n_points != s) throw std::invalid_argument("the two eigenray sets must cover the same points");
        if (amplitudes.ndim() != 1 || amplitudes.shape(0) != s) throw std::invalid_argument("amplitudes must have shape [points]");
        ArrI ons, onb, bns, bnb;
        if (!out_n_surface.is_none()) {
          ons = ArrI::ensure(out_n_surface);
          if (!ons || ons.ndim() != 2 || ons.shape(0) != s || ons.shape(1) != out.n_rays) {
            throw std::invalid_argument("out_n_surface must have the shape of out_delay");
          }
          out.n_surface = ons.data();
        }
        if (!out_n_bottom.is_none()) {
          onb = ArrI::ensure(out_n_bottom);
          if (!onb || onb.ndim() != 2 || onb.shape(0) != s || onb.shape(1) != out.n_rays) {
            throw std::invalid_argument("out_n_bottom must have the shape of out_delay");
          }
          out.n_bottom = onb.data();
        }
        if (!back_n_surface.is_none()) {
          bns = ArrI::ensure(back_n_surface);
          if (!bns || bns.ndim() != 2 || bns.shape(0) != s || bns.shape(1) != back.n_rays) {
            throw std::invalid_argument("back_n_surface must have the shape of back_delay");
          }
          back.n_surface = bns.data();
        }
        if (!back_n_bottom.is_none()) {
          bnb = ArrI::ensure(back_n_bottom);
          if (!bnb || bnb.ndim() != 2 || bnb.shape(0) != s || bnb.shape(1) != back.n_rays) {
            throw std::invalid_argument("back_n_bottom must have the shape of back_delay");
          }
          back.n_bottom = bnb.data();
        }
        ArrD vel, nrm, c_tgt;
        ArrB lam;
        if (!velocities.is_none()) {
          vel = ArrD::ensure(velocities);
          if (!vel || vel.ndim() != 2 || vel.shape(0) != s || vel.shape(1) != 3) throw std::invalid_argument("velocities must have shape [points, 3]");
        }
        if (!lambert.is_none()) {
          lam = ArrB::ensure(lambert);
          if (!lam || lam.ndim() != 1 || lam.shape(0) != s) throw std::invalid_argument("lambert must have shape [points]");
        }
        if (!normals.is_none()) {
          nrm = ArrD::ensure(normals);
          if (!nrm || nrm.ndim() != 2 || nrm.shape(0) != s || nrm.shape(1) != 3) throw std::invalid_argument("normals must have shape [points, 3]");
        }
        const double* c_tgt_ptr = nullptr;
        if (!target_sound_speed.is_none()) {
          c_tgt = ArrD::ensure(target_sound_speed);
          if (!c_tgt || c_tgt.ndim() != 1 || c_tgt.shape(0) != s) {
            throw std::invalid_argument("target_sound_speed must have shape [points]");
          }
          c_tgt_ptr = c_tgt.data();
        }
        const double* v_in = velocities.is_none() ? nullptr : vel.data();
        const bool moving = sim::any_moving(v_in, s);
        // Room for every pair; nearly all are kept.
        const py::ssize_t room = s * out.n_rays * back.n_rays;
        py::array_t<double> q({room, py::ssize_t{3}}), p({room, py::ssize_t{3}});
        py::array_t<cd> amp(room);
        // Per-ray range rates (either leg) or exact 3-D Fermat ray Doppler: each pair gets a velocity for each of its ends.
        if (!out_range_rate.is_none() || !back_range_rate.is_none() || (exact_ray_doppler && moving)) {
          ArrD rate_out, rate_back;
          sim::RangeRates rates;
          if (!out_range_rate.is_none()) {
            rate_out = ArrD::ensure(out_range_rate);
            if (!rate_out || rate_out.ndim() != 2 || rate_out.shape(0) != s || rate_out.shape(1) != out.n_rays) {
              throw std::invalid_argument("out_range_rate must have the shape of out_delay");
            }
            rates.out = rate_out.data();
          }
          if (!back_range_rate.is_none()) {
            rate_back = ArrD::ensure(back_range_rate);
            if (!rate_back || rate_back.ndim() != 2 || rate_back.shape(0) != s || rate_back.shape(1) != back.n_rays) {
              throw std::invalid_argument("back_range_rate must have the shape of back_delay");
            }
            rates.back = rate_back.data();
          }
          py::array_t<double> vq({room, py::ssize_t{3}}), vp({room, py::ssize_t{3}});
          py::ssize_t n = 0;
          {
            py::gil_scoped_release release;
            n = sim::two_way_paths_doppler(
                out, back, tx_position, rx_reference, amplitudes.data(), moving ? v_in : nullptr,
                lambert.is_none() ? nullptr : reinterpret_cast<const std::uint8_t*>(lam.data()),
                normals.is_none() ? nullptr : nrm.data(), rates, q.mutable_data(), p.mutable_data(), amp.mutable_data(),
                vq.mutable_data(), vp.mutable_data(), exact_ray_doppler, c_tgt_ptr);
          }
          return py::make_tuple(first_rows(q, n, 3), first_rows(p, n, 3), first_rows(amp, n, 0), first_rows(vq, n, 3),
                                first_rows(vp, n, 3));
        }
        py::array_t<double> v_out({moving ? room : py::ssize_t{0}, py::ssize_t{3}});
        py::ssize_t n = 0;
        {
          py::gil_scoped_release release;
          n = sim::two_way_paths(out, back, tx_position, rx_reference, amplitudes.data(), v_in,
                                 lambert.is_none() ? nullptr : reinterpret_cast<const std::uint8_t*>(lam.data()),
                                 normals.is_none() ? nullptr : nrm.data(), q.mutable_data(), p.mutable_data(),
                                 amp.mutable_data(), moving ? v_out.mutable_data() : nullptr);
        }
        py::object v = py::none();
        if (moving) v = first_rows(v_out, n, 3);
        return py::make_tuple(first_rows(q, n, 3), first_rows(p, n, 3), first_rows(amp, n, 0), v);
      },
      py::arg("out_delay"), py::arg("out_amplitude"), py::arg("out_launch"), py::arg("out_arrival"), py::arg("out_valid"),
      py::arg("out_sound_speed"), py::arg("back_delay"), py::arg("back_amplitude"), py::arg("back_launch"),
      py::arg("back_arrival"), py::arg("back_valid"), py::arg("back_sound_speed"), py::arg("tx_position"),
      py::arg("rx_reference"), py::arg("amplitudes"), py::arg("velocities") = py::none(), py::arg("lambert") = py::none(),
      py::arg("normals") = py::none(), py::arg("out_range_rate") = py::none(), py::arg("back_range_rate") = py::none(),
      py::arg("exact_ray_doppler") = false,
      py::arg("out_n_surface") = py::none(), py::arg("out_n_bottom") = py::none(),
      py::arg("back_n_surface") = py::none(), py::arg("back_n_bottom") = py::none(),
      py::arg("target_sound_speed") = py::none(),
      "Kernel paths for every (outbound, return) eigenray pair: (q [P, 3], p [P, 3], amplitude [P], velocity [P, 3] or None).\n"
      "With `out_range_rate` / `back_range_rate` or `exact_ray_doppler=True`, returns (q, p, amplitude, q_velocity, p_velocity).");
  m.attr("SIM_PATHS_RANGE_RATE") = true;

  m.def(
      "sim_scene_visible",
      [](const Vec3d& sensor, const ArrD& points, const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& kinds,
         const ArrD& values, double t_end, py::array_t<std::uint8_t, py::array::c_style> visible) {
        if (points.ndim() != 2 || points.shape(1) != 3) throw std::invalid_argument("sim_scene_visible: points [n, 3]");
        const py::ssize_t n = points.shape(0), k = kinds.size();
        if (values.size() != 7 * k) throw std::invalid_argument("sim_scene_visible: values [occluders, 7]");
        if (visible.size() != n) throw std::invalid_argument("sim_scene_visible: visible [n]");
        std::vector<sim::Occluder> occ(static_cast<std::size_t>(k));
        for (py::ssize_t j = 0; j < k; ++j) {
          const int kind = kinds.data()[j];
          if (kind < 0 || kind > 2) throw std::invalid_argument("sim_scene_visible: kind is 0 sphere, 1 box, 2 capsule");
          occ[static_cast<std::size_t>(j)].kind = static_cast<sim::OccluderKind>(kind);
          for (int x = 0; x < 7; ++x) occ[static_cast<std::size_t>(j)].v[x] = values.data()[7 * j + x];
        }
        const double s[3] = {sensor.x, sensor.y, sensor.z};
        auto* vis = visible.mutable_data();
        py::gil_scoped_release release;
        sim::occluders_visible(s, points.data(), n, occ.data(), k, t_end, vis);
      },
      py::arg("sensor"), py::arg("points"), py::arg("kinds"), py::arg("values"), py::arg("t_end"), py::arg("visible"),
      "Scene.visible's sphere / box / capsule tests in C++ + OpenMP (sonar-7n1z), in place on `visible` [n] (uint8): "
      "NumPy's arithmetic in its order.");

  m.def(
      "sim_component_sum_add",
      [](py::array_t<double, py::array::c_style> power, py::array_t<double, py::array::c_style> weight,
         py::array_t<double, py::array::c_style> moment, py::array_t<double, py::array::c_style> variance_table,
         py::array_t<double, py::array::c_style> cell_sum, py::array_t<std::uint8_t, py::array::c_style> cell_mark,
         py::array_t<double, py::array::c_style> comp_sum, py::array_t<std::uint8_t, py::array::c_style> comp_mark,
         std::int64_t n_t, const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& comp,
         const ArrD& time_position, const ArrD& power_in, const ArrD& direction, const ArrD& shift,
         const py::object& variance) {
        const py::ssize_t cap = weight.size();
        if (n_t < 1 || power.size() != cap * n_t || moment.size() != 4 * cap || variance_table.size() != cap ||
            cell_sum.size() != cap * n_t || cell_mark.size() != cap * n_t || comp_sum.size() != 5 * cap ||
            comp_mark.size() != cap) {
          throw std::invalid_argument("sim_component_sum_add: tables of inconsistent sizes");
        }
        const py::ssize_t n = comp.size();
        if (time_position.size() != n || power_in.size() != n || shift.size() != n || direction.size() != 3 * n) {
          throw std::invalid_argument("sim_component_sum_add: contributions of inconsistent sizes");
        }
        ArrD var;
        if (!variance.is_none()) {
          var = ArrD::ensure(variance);
          if (!var || var.size() != n) throw std::invalid_argument("sim_component_sum_add: variance must have one value a contribution");
        }
        sim::ComponentTables t;
        t.capacity = cap;
        t.n_t = n_t;
        t.power = power.mutable_data();
        t.weight = weight.mutable_data();
        t.moment = moment.mutable_data();
        t.variance = variance_table.mutable_data();
        t.cell_sum = cell_sum.mutable_data();
        t.cell_mark = cell_mark.mutable_data();
        t.comp_sum = comp_sum.mutable_data();
        t.comp_mark = comp_mark.mutable_data();
        py::gil_scoped_release release;
        sim::component_sum_add(t, n, comp.data(), time_position.data(), power_in.data(), direction.data(), shift.data(),
                               variance.is_none() ? nullptr : var.data());
      },
      py::arg("power"), py::arg("weight"), py::arg("moment"), py::arg("variance_table"), py::arg("cell_sum"),
      py::arg("cell_mark"), py::arg("comp_sum"), py::arg("comp_mark"), py::arg("n_t"), py::arg("comp"),
      py::arg("time_position"), py::arg("power_in"), py::arg("direction"), py::arg("shift"),
      py::arg("variance") = py::none(),
      "reverb_bistatic.ComponentSum.add's accumulation in C++ (sonar-7n1z), in place on the tables, bit for bit NumPy's "
      "bincount sums. The scratch arrays are zero on entry and left zero.");

  m.def(
      "sim_two_way_paths_by_pair",
      [](const ArrD& out_delay, const ArrC& out_amplitude, const ArrD& out_launch, const ArrD& out_arrival,
         const ArrB& out_valid, double out_sound_speed, const ArrD& back_delay, const ArrC& back_amplitude,
         const ArrD& back_launch, const ArrD& back_arrival, const ArrB& back_valid, double back_sound_speed,
         const Vec3d& tx_position, const Vec3d& rx_reference, const ArrC& pair_amplitudes, const ArrB& run,
         const py::object& velocities, const py::object& lambert, const py::object& normals,
         const py::object& out_range_rate, const py::object& back_range_rate, const py::object& out_rate_cols,
         const py::object& back_rate_cols, bool exact_ray_doppler, const py::object& out_n_surface,
         const py::object& out_n_bottom, const py::object& back_n_surface, const py::object& back_n_bottom,
         const py::object& target_sound_speed) -> py::tuple {
        sim::EigenrayView out = set_view(out_delay, out_amplitude, out_launch, out_arrival, out_valid, out_sound_speed);
        sim::EigenrayView back =
            set_view(back_delay, back_amplitude, back_launch, back_arrival, back_valid, back_sound_speed);
        const py::ssize_t s = out.n_points, ko = out.n_rays, kb = back.n_rays;
        if (back.n_points != s) throw std::invalid_argument("the two eigenray sets must cover the same points");
        if (pair_amplitudes.ndim() != 3 || pair_amplitudes.shape(0) != s || pair_amplitudes.shape(1) != ko ||
            pair_amplitudes.shape(2) != kb) {
          throw std::invalid_argument("pair_amplitudes must have shape [points, rays out, rays back]");
        }
        if (run.ndim() != 2 || run.shape(0) != ko || run.shape(1) != kb) {
          throw std::invalid_argument("run must have shape [rays out, rays back]");
        }
        const auto ints = [](const py::object& a, py::ssize_t rows, py::ssize_t cols, const char* what, ArrI& keep) -> const std::int64_t* {
          if (a.is_none()) return nullptr;
          keep = ArrI::ensure(a);
          if (!keep || keep.ndim() != 2 || keep.shape(0) != rows || keep.shape(1) != cols) {
            throw std::invalid_argument(std::string(what) + " must have the shape of its set's delay");
          }
          return keep.data();
        };
        ArrI ons, onb, bns, bnb;
        out.n_surface = ints(out_n_surface, s, ko, "out_n_surface", ons);
        out.n_bottom = ints(out_n_bottom, s, ko, "out_n_bottom", onb);
        back.n_surface = ints(back_n_surface, s, kb, "back_n_surface", bns);
        back.n_bottom = ints(back_n_bottom, s, kb, "back_n_bottom", bnb);
        ArrD vel, nrm, c_tgt, rate_out, rate_back;
        ArrB lam, cols_out, cols_back;
        if (!velocities.is_none()) {
          vel = ArrD::ensure(velocities);
          if (!vel || vel.ndim() != 2 || vel.shape(0) != s || vel.shape(1) != 3) throw std::invalid_argument("velocities must have shape [points, 3]");
        }
        if (!lambert.is_none()) {
          lam = ArrB::ensure(lambert);
          if (!lam || lam.ndim() != 1 || lam.shape(0) != s) throw std::invalid_argument("lambert must have shape [points]");
        }
        if (!normals.is_none()) {
          nrm = ArrD::ensure(normals);
          if (!nrm || nrm.ndim() != 2 || nrm.shape(0) != s || nrm.shape(1) != 3) throw std::invalid_argument("normals must have shape [points, 3]");
        }
        const double* c_tgt_ptr = nullptr;
        if (!target_sound_speed.is_none()) {
          c_tgt = ArrD::ensure(target_sound_speed);
          if (!c_tgt || c_tgt.ndim() != 1 || c_tgt.shape(0) != s) throw std::invalid_argument("target_sound_speed must have shape [points]");
          c_tgt_ptr = c_tgt.data();
        }
        sim::RangeRates rates;
        const std::uint8_t* oc = nullptr;
        const std::uint8_t* bc = nullptr;
        if (!out_range_rate.is_none()) {
          rate_out = ArrD::ensure(out_range_rate);
          cols_out = ArrB::ensure(out_rate_cols);
          if (!rate_out || rate_out.ndim() != 2 || rate_out.shape(0) != s || rate_out.shape(1) != ko || !cols_out ||
              cols_out.ndim() != 1 || cols_out.shape(0) != ko) {
            throw std::invalid_argument("out_range_rate [points, rays out] needs out_rate_cols [rays out]");
          }
          rates.out = rate_out.data();
          oc = reinterpret_cast<const std::uint8_t*>(cols_out.data());
        }
        if (!back_range_rate.is_none()) {
          rate_back = ArrD::ensure(back_range_rate);
          cols_back = ArrB::ensure(back_rate_cols);
          if (!rate_back || rate_back.ndim() != 2 || rate_back.shape(0) != s || rate_back.shape(1) != kb || !cols_back ||
              cols_back.ndim() != 1 || cols_back.shape(0) != kb) {
            throw std::invalid_argument("back_range_rate [points, rays back] needs back_rate_cols [rays back]");
          }
          rates.back = rate_back.data();
          bc = reinterpret_cast<const std::uint8_t*>(cols_back.data());
        }
        const double* v_in = velocities.is_none() ? nullptr : vel.data();
        const bool moving = sim::any_moving(v_in, s);
        // Does any pair that runs carry a velocity (the Python loop's result had one then; else None)?
        const auto* run_ptr = reinterpret_cast<const std::uint8_t*>(run.data());
        bool with_velocity = false;
        for (py::ssize_t jo = 0; jo < ko && !with_velocity; ++jo) {
          for (py::ssize_t jb = 0; jb < kb && !with_velocity; ++jb) {
            if (run_ptr[jo * kb + jb] == 0) continue;
            with_velocity = moving || (exact_ray_doppler && moving) || (oc != nullptr && oc[jo] != 0) ||
                            (bc != nullptr && bc[jb] != 0);
          }
        }
        py::ssize_t room = 0;
        for (py::ssize_t k = 0; k < ko * kb; ++k) room += run_ptr[k] != 0 ? s : 0;
        py::array_t<double> q({room, py::ssize_t{3}}), p({room, py::ssize_t{3}});
        py::array_t<cd> amp(room);
        py::array_t<double> vq({with_velocity ? room : py::ssize_t{0}, py::ssize_t{3}});
        py::array_t<double> vp({with_velocity ? room : py::ssize_t{0}, py::ssize_t{3}});
        py::array_t<std::int64_t> pt(room), jo_out(room), jb_out(room);
        py::ssize_t n = 0;
        {
          py::gil_scoped_release release;
          n = sim::two_way_paths_by_pair(
              out, back, tx_position, rx_reference, pair_amplitudes.data(), run_ptr, moving ? v_in : nullptr,
              lambert.is_none() ? nullptr : reinterpret_cast<const std::uint8_t*>(lam.data()),
              normals.is_none() ? nullptr : nrm.data(), rates, oc, bc, exact_ray_doppler, c_tgt_ptr, q.mutable_data(),
              p.mutable_data(), amp.mutable_data(), with_velocity ? vq.mutable_data() : nullptr,
              with_velocity ? vp.mutable_data() : nullptr, pt.mutable_data(), jo_out.mutable_data(),
              jb_out.mutable_data());
        }
        py::object v_q = py::none(), v_p = py::none();
        if (with_velocity) {
          v_q = first_rows(vq, n, 3);
          v_p = first_rows(vp, n, 3);
        }
        return py::make_tuple(first_rows(q, n, 3), first_rows(p, n, 3), first_rows(amp, n, 0), v_q, v_p,
                              first_rows(pt, n, 0), first_rows(jo_out, n, 0), first_rows(jb_out, n, 0));
      },
      py::arg("out_delay"), py::arg("out_amplitude"), py::arg("out_launch"), py::arg("out_arrival"), py::arg("out_valid"),
      py::arg("out_sound_speed"), py::arg("back_delay"), py::arg("back_amplitude"), py::arg("back_launch"),
      py::arg("back_arrival"), py::arg("back_valid"), py::arg("back_sound_speed"), py::arg("tx_position"),
      py::arg("rx_reference"), py::arg("pair_amplitudes"), py::arg("run"), py::arg("velocities") = py::none(),
      py::arg("lambert") = py::none(), py::arg("normals") = py::none(), py::arg("out_range_rate") = py::none(),
      py::arg("back_range_rate") = py::none(), py::arg("out_rate_cols") = py::none(),
      py::arg("back_rate_cols") = py::none(), py::arg("exact_ray_doppler") = false,
      py::arg("out_n_surface") = py::none(), py::arg("out_n_bottom") = py::none(),
      py::arg("back_n_surface") = py::none(), py::arg("back_n_bottom") = py::none(),
      py::arg("target_sound_speed") = py::none(),
      "perpath.per_path_two_way's pairing loop in one call (sonar-7n1z): every (outbound ray, return ray) pair with "
      "run[jo, jb] set, each with its own scatterer amplitudes pair_amplitudes[:, jo, jb], rows in the loop's order "
      "(jo, jb, point). Returns (q, p, amplitude, q_velocity or None, p_velocity or None, point, out_ray, back_ray).");

  const auto reverb_params = [](double sample_rate, std::int64_t n_samples, double start_time, double time0,
                                double center_frequency, double sound_speed, std::int64_t n_azimuth,
                                std::int64_t decimation, std::int64_t n_low, const Vec3d& velocity, bool carrier,
                                bool real_output) {
    sim::ReverbParams p;
    p.sample_rate = sample_rate;
    p.n_samples = n_samples;
    p.start_time = start_time;
    p.time0 = time0;
    p.center_frequency = center_frequency;
    p.sound_speed = sound_speed;
    p.n_azimuth = n_azimuth;
    p.decimation = decimation;
    p.n_low = n_low;
    p.velocity = velocity;
    p.carrier = carrier;
    p.real_output = real_output;
    return p;
  };

  // `direction` [rows, 3] and `doppler` [rows] (both or neither) make each row of the density a
  // component with its own arrival direction and Doppler shift (sonar/sim/reverb.hpp).
  const auto reverb_power = [](const ArrD& coarse, const ArrD& density, const std::optional<ArrD>& direction,
                               const std::optional<ArrD>& doppler) {
    if (coarse.ndim() != 1 || density.ndim() != 2 || density.shape(1) != coarse.shape(0)) {
      throw std::invalid_argument("density must have shape [rows, len(coarse)]");
    }
    sim::ReverbPower power{coarse.data(), coarse.shape(0), density.data(), density.shape(0)};
    if (direction.has_value() != doppler.has_value()) {
      throw std::invalid_argument("direction and doppler are given together");
    }
    if (direction) {
      if (direction->ndim() != 2 || direction->shape(0) != density.shape(0) || direction->shape(1) != 3 ||
          doppler->ndim() != 1 || doppler->shape(0) != density.shape(0)) {
        throw std::invalid_argument("direction must have shape [rows, 3] and doppler [rows]");
      }
      power.direction = direction->data();
      power.doppler = doppler->data();
    }
    return power;
  };

  m.def(
      "sim_reverb_active",
      [reverb_params, reverb_power](const ArrD& coarse, const ArrD& density, double sample_rate, double time0,
                                    std::int64_t n_azimuth, std::int64_t decimation, std::int64_t n_low,
                                    bool components) {
        sim::ReverbPower power = reverb_power(coarse, density, std::nullopt, std::nullopt);
        // Which rows have power does not depend on the directions: any non-null pointers
        // select component mode (the rows need not match n_azimuth).
        if (components) power.direction = power.doppler = density.data();
        const sim::ReverbParams p =
            reverb_params(sample_rate, 0, 0.0, time0, 0.0, kSoundSpeedNotUsed, n_azimuth, decimation, n_low, Vec3d{},
                          false, false);
        std::vector<std::uint8_t> active;
        {
          py::gil_scoped_release release;
          active = sim::reverb_active_rows(p, power);
        }
        py::array_t<bool> out(static_cast<py::ssize_t>(active.size()));
        for (std::size_t i = 0; i < active.size(); ++i) out.mutable_data()[i] = active[i] != 0;
        return out;
      },
      py::arg("coarse"), py::arg("density"), py::arg("sample_rate"), py::arg("time0"), py::arg("n_azimuth"),
      py::arg("decimation"), py::arg("n_low"), py::arg("components") = false,
      "Which rows of a reverberation power density [rows, len(coarse)] give a sector any power at the reduced "
      "rate: the sectors that take random numbers.");

  m.def(
      "sim_reverb_sigma",
      [reverb_params, reverb_power](const ArrD& coarse, const ArrD& density, double sample_rate, double time0,
                                    std::int64_t n_azimuth, std::int64_t decimation, std::int64_t n_low) {
        const sim::ReverbPower power = reverb_power(coarse, density, std::nullopt, std::nullopt);
        const sim::ReverbParams p =
            reverb_params(sample_rate, 0, 0.0, time0, 0.0, kSoundSpeedNotUsed, n_azimuth, decimation, n_low, Vec3d{},
                          false, false);
        std::vector<double> sigma;
        {
          py::gil_scoped_release release;
          sigma = sim::reverb_sigma(p, power);
        }
        return to_array(std::move(sigma), {density.shape(0), static_cast<py::ssize_t>(n_low)});
      },
      py::arg("coarse"), py::arg("density"), py::arg("sample_rate"), py::arg("time0"), py::arg("n_azimuth"),
      py::arg("decimation"), py::arg("n_low"),
      "Standard deviation of each azimuth sector's reverberation sequence at the reduced rate, [rows, n_low].");

  using ArrTotal = py::array_t<std::complex<float>, py::array::c_style>;
  m.def(
      "sim_reverb_accumulate",
      [reverb_params, reverb_power](ArrTotal& total, const ArrD& coarse, const ArrD& density, std::int64_t first,
                                    const ArrD& normals, const ArrC& pulse, const ArrD& offsets, double sample_rate,
                                    double time0, double center_frequency, double sound_speed,
                                    std::int64_t n_azimuth, std::int64_t decimation, const Vec3d& velocity,
                                    Backend backend, int device, const std::optional<ArrD>& direction,
                                    const std::optional<ArrD>& doppler,
                                    const std::optional<py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>>& rows,
                                    bool batched, bool total_from_host, bool total_to_host, bool per_frequency) {
        const sim::ReverbPower power = reverb_power(coarse, density, direction, doppler);
        require_points(offsets, "offsets");
        const py::ssize_t n_channels = offsets.shape(0);
        if (total.ndim() != 2 || total.shape(0) != n_channels || !total.writeable()) {
          throw std::invalid_argument("total must be a writeable complex64 array [channels, n_low]");
        }
        const py::ssize_t n_low = total.shape(1);
        if (normals.ndim() != 3 || normals.shape(1) != 2 || normals.shape(2) != n_low) {
          throw std::invalid_argument("normals must have shape [sectors, 2, n_low]");
        }
        if (pulse.ndim() != 1) throw std::invalid_argument("pulse must be one-dimensional");
        if (rows && (rows->ndim() != 1 || rows->shape(0) != normals.shape(0))) {
          throw std::invalid_argument("rows must have one entry per sector of normals");
        }
        sim::ReverbParams p = reverb_params(sample_rate, 0, 0.0, time0, center_frequency, sound_speed, n_azimuth,
                                            decimation, n_low, velocity, false, false);
        p.batched = batched;
        p.total_from_host = total_from_host;
        p.total_to_host = total_to_host;
        p.per_frequency_doppler = per_frequency;
        auto* data = reinterpret_cast<float*>(total.mutable_data());
        const std::int64_t* row_data = rows ? rows->data() : nullptr;
        py::gil_scoped_release release;
        sim::reverb_accumulate(backend, p, power, first, normals.data(), normals.shape(0), pulse.data(), pulse.shape(0),
                               offsets.data(), n_channels, data, device, row_data);
      },
      py::arg("total").noconvert(), py::arg("coarse"), py::arg("density"), py::arg("first"), py::arg("normals"),
      py::arg("pulse"), py::arg("offsets"), py::arg("sample_rate"), py::arg("time0"), py::arg("center_frequency"),
      py::arg("sound_speed"), py::arg("n_azimuth"), py::arg("decimation"), py::arg("velocity") = Vec3d{},
      py::arg("backend") = Backend::Host, py::arg("device") = 0, py::arg("direction") = py::none(),
      py::arg("doppler") = py::none(), py::arg("rows") = py::none(), py::arg("batched") = false,
      py::arg("total_from_host") = true, py::arg("total_to_host") = true, py::arg("per_frequency") = true,
      "Add a run of azimuth sectors of scattering-function reverberation into `total` (complex64 [channels, n_low], "
      "in place), from the power density [rows, len(coarse)]: `normals` [sectors, 2, n_low] are standard normal "
      "deviates for the sectors with power starting at the `first`-th. With `direction` [rows, 3] and `doppler` "
      "[rows], each row is a component with that arrival direction and frequency shift instead of an azimuth sector.\n"
      "`rows` [sectors] names the sector (the row, for components) of each entry of `normals`, so that the sectors "
      "with power are not searched for in every call (`first` is then not used). The CUDA backend runs the batched "
      "formulation (transforms, Doppler shifts and steering on the device); `batched=True` runs that formulation on "
      "the host. In the batched formulation `total_from_host=False` continues from the spectrum the previous call left "
      "on the backend with `total_to_host=False` (the array is then stale until a call brings it back): a "
      "generator call that adds its sectors in runs moves the spectrum to the device once and back once.\n"
      "`per_frequency=True` (the default): each row's Doppler is a time scaling of its pulse by 1 + doppler / "
      "center_frequency (every frequency f shifted by doppler f / center_frequency); False: one shift of the whole row "
      "at center_frequency (the law before 2026-11-27).");
  // What this build's reverberation generator can do (python/gpusonar/sim/reverb.py).
  m.attr("SIM_REVERB_COMPONENTS") = true;   // rows with their own direction and Doppler shift
  m.attr("SIM_REVERB_ROWS") = true;         // sim_reverb_accumulate(rows=...)
  m.attr("SIM_REVERB_BATCHED") = true;      // the batched formulation; sim_reverb_finish on a backend
  m.attr("SIM_REVERB_PER_FREQUENCY") = true;  // sim_reverb_accumulate(per_frequency=...)

  m.def(
      "sim_reverb_profile",
      [](bool reset) {
        const sim::ReverbProfile p = sim::reverb_profile();
        if (reset) sim::reverb_profile_reset();
        py::dict d;
        d["shape"] = p.shape;
        d["upload"] = p.upload;
        d["shift"] = p.shift;
        d["transform"] = p.transform;
        d["pulse"] = p.pulse;
        d["product"] = p.product;
        d["steer"] = p.steer;
        d["download"] = p.download;
        d["finish"] = p.finish;
        d["active"] = p.active;
        d["calls"] = p.calls;
        d["components"] = p.components;
        return d;
      },
      py::arg("reset") = false,
      "Seconds spent in each step of the reverberation generator since the last reset, with the number of calls of "
      "sim_reverb_accumulate and of components. Batched formulation: shape (host), upload, shift, transform, pulse, "
      "product, steer, download; reference host code: transform (the per-sector transforms on the CPU threads), "
      "steer; both: active (finding the sectors with power, when `rows` is not passed) and finish.");

  m.def(
      "sim_reverb_finish",
      [reverb_params](const ArrTotal& total, double sample_rate, std::int64_t n_samples, double start_time,
                      double time0, double center_frequency, std::int64_t decimation, bool carrier,
                      bool real_output, Backend backend, int device, bool batched) -> py::array {
        if (total.ndim() != 2) throw std::invalid_argument("total must have shape [channels, n_low]");
        const py::ssize_t n_channels = total.shape(0);
        sim::ReverbParams p = reverb_params(sample_rate, n_samples, start_time, time0, center_frequency,
                                            kSoundSpeedNotUsed, 1, decimation, total.shape(1), Vec3d{}, carrier,
                                            real_output);
        p.batched = batched;
        const std::vector<py::ssize_t> shape{n_channels, static_cast<py::ssize_t>(n_samples)};
        py::array out = real_output ? py::array(py::array_t<float>(shape)) : py::array(py::array_t<std::complex<float>>(shape));
        auto* data = static_cast<float*>(out.mutable_data());
        {
          py::gil_scoped_release release;
          sim::reverb_finish(p, reinterpret_cast<const float*>(total.data()), n_channels, data, backend, device);
        }
        return out;
      },
      py::arg("total"), py::arg("sample_rate"), py::arg("n_samples"), py::arg("start_time"), py::arg("time0"),
      py::arg("center_frequency"), py::arg("decimation"), py::arg("carrier") = false, py::arg("real_output") = false,
      py::arg("backend") = Backend::Host, py::arg("device") = 0, py::arg("batched") = false,
      "The reverberation of every channel in the record's window from the accumulated spectrum: [channels, "
      "n_samples] complex64, or float32 with real_output. On the CUDA backend the interpolation to the record's rate "
      "runs on the device; `batched=True` runs the device's formulation on the host.");

  // --- the refracted tier (sonar-xp9i phase 2): sonar/sim/refraction.hpp, python/gpusonar/sim/refraction.py
  const auto make_profile = [](const ArrD& depth, const ArrD& speed, bool has_bottom) {
    return sim::refraction::Profile(std::vector<double>(depth.data(), depth.data() + depth.size()),
                                    std::vector<double>(speed.data(), speed.data() + speed.size()), has_bottom);
  };
  const auto make_own_medium = [](const py::dict& med) {
    const auto vec = [&](const char* key) {
      const auto a = med[key].cast<ArrD>();
      return std::vector<double>(a.data(), a.data() + a.size());
    };
    const auto ivec = [&](const char* key) {
      const auto a = med[key].cast<py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>>();
      return std::vector<std::int64_t>(a.data(), a.data() + a.size());
    };
    sim::own_rays::Medium m;
    m.zg = vec("zg");
    m.cm = vec("cm");
    m.gm = vec("gm");
    m.n_sec = med["n_sec"].cast<int>();
    m.n_z = static_cast<int>(m.zg.size());
    m.rb = vec("rb");
    m.sec_m = ivec("sec_m");
    m.sec_m1 = ivec("sec_m1");
    m.sec_r0 = vec("sec_r0");
    m.sec_dr = vec("sec_dr");
    {
      const auto ins = ivec("sec_inside");
      m.sec_inside.assign(ins.begin(), ins.end());
    }
    m.top_za = vec("top_za");
    m.top_sl = vec("top_sl");
    m.top_ra = vec("top_ra");
    m.bed_za = vec("bed_za");
    m.bed_sl = vec("bed_sl");
    m.bed_ra = vec("bed_ra");
    m.depth = med["depth"].cast<double>();
    m.r_box = med["r_box"].cast<double>();
    if (med.contains("am")) {  // sonar-nye6: a curved ('S' / 'P') profile, a cubic in each knot interval
      m.curved = true;
      m.am = vec("am");
      m.bm = vec("bm");
    }
    m.bt_g = vec("bt_g");
    m.bt_mag = vec("bt_mag");
    m.bt_phase = vec("bt_phase");
    if (med.contains("n_bt")) {  // sonar-pygu: range-dependent geoacoustics and a surface table (absent: as before)
      m.n_bt = med["n_bt"].cast<int>();
      m.bt_rule = med["bt_rule"].cast<int>();
      m.bt_pt_r = vec("bt_pt_r");
      m.tt_kind = med["tt_kind"].cast<int>();
      if (m.tt_kind != 0) {
        m.tt_mag = vec("tt_mag");
        m.tt_phase = vec("tt_phase");
      }
    }
    const std::size_t n_int = m.rb.size() - 1;
    if (m.cm.size() != static_cast<std::size_t>(m.n_sec * m.n_z) || m.gm.size() != static_cast<std::size_t>(m.n_sec * (m.n_z - 1)) ||
        m.sec_m.size() != n_int || m.sec_m1.size() != n_int || m.sec_r0.size() != n_int || m.sec_dr.size() != n_int ||
        m.sec_inside.size() != n_int || m.top_za.size() != n_int || m.bed_za.size() != n_int || m.bt_g.size() < 2 ||
        m.n_bt < 1 || m.bt_mag.size() != m.bt_g.size() * static_cast<std::size_t>(m.n_bt) ||
        m.bt_phase.size() != m.bt_mag.size() || (m.n_bt > 1 && m.bt_pt_r.size() != static_cast<std::size_t>(m.n_bt)) ||
        (m.tt_kind != 0 && (m.tt_mag.size() != m.bt_g.size() || m.tt_phase.size() != m.bt_g.size())))
      throw std::invalid_argument("sim_own_rays_trace: medium tables of inconsistent sizes");
    return m;
  };
  m.def(
      "sim_own_rays_launch_angles",
      [make_own_medium](const py::dict& med, double zs, double angle_lo_rad, double angle_hi_rad, int n_base,
                        double bottom_speed) {
        const auto m = make_own_medium(med);
        auto out = sim::own_rays::launch_angles(m, zs, angle_lo_rad, angle_hi_rad, n_base, bottom_speed);
        const py::ssize_t n = static_cast<py::ssize_t>(out.size());
        return to_array(std::move(out), {n});
      },
      py::arg("medium"), py::arg("zs"), py::arg("angle_lo_rad"), py::arg("angle_hi_rad"), py::arg("n_base"),
      py::arg("bottom_speed"),
      "own_rays.py `launch_angles` in C++ (sonar-1b94): 2:1-graded critical/grazing-refined launch-angle fan.");
  m.def(
      "sim_own_rays_trace",
      [make_own_medium](const py::dict& med, const ArrD& alpha, double zs, const ArrD& ranges, double h_max,
                        double min_coefficient, double tol, bool plane_wave) -> py::dict {
        const auto m = make_own_medium(med);
        const std::vector<double> al(alpha.data(), alpha.data() + alpha.size()), rr(ranges.data(), ranges.data() + ranges.size());
        sim::own_rays::Crossings c;
        {
          py::gil_scoped_release release;
          c = sim::own_rays::trace(m, al, zs, rr, h_max, min_coefficient, tol, plane_wave);
        }
        const py::ssize_t n = c.n_rays, r = c.n_ranges;
        py::dict d;
        d["have"] = to_array<std::uint8_t, bool>(std::move(c.have), {n, r});
        d["z"] = to_array(std::move(c.z), {n, r});
        d["tau"] = to_array(std::move(c.tau), {n, r});
        d["xi"] = to_array(std::move(c.xi), {n, r});
        d["zeta"] = to_array(std::move(c.zeta), {n, r});
        d["c"] = to_array(std::move(c.c), {n, r});
        d["q"] = to_array(std::move(c.q), {n, r});
        d["p"] = to_array(std::move(c.p), {n, r});
        d["n_surface"] = to_array(std::move(c.n_surface), {n, r});
        d["n_bottom"] = to_array(std::move(c.n_bottom), {n, r});
        d["n_caustic"] = to_array(std::move(c.n_caustic), {n, r});
        d["refl"] = to_array(std::move(c.refl), {n, r});
        d["last_kind"] = to_array(std::move(c.last_kind), {n, r});
        d["last_coef"] = to_array(std::move(c.last_coef), {n, r});
        if (plane_wave) {
          d["q1"] = to_array(std::move(c.q1), {n, r});
          d["p1"] = to_array(std::move(c.p1), {n, r});
          d["n_branch"] = to_array(std::move(c.n_branch), {n, r});
        }
        d["extra"] = c.extra;
        return d;
      },
      py::arg("medium"), py::arg("alpha"), py::arg("zs"), py::arg("ranges"), py::arg("h_max"), py::arg("min_coefficient"),
      py::arg("tol"), py::arg("plane_wave") = false,
      "own_rays.py `trace` in C++ (sonar-1b94): each ray's first forward crossing of every receiver range.");
  m.def(
      "sim_own_rays_gauss_beams",
      [](const py::dict& b, const ArrD& alpha, const ArrD& d_cell, const ArrD& gain, const ArrD& rd, const ArrD& rr, double c_s,
         double frequency, double reach, double line_source, const py::object& half_lo, const py::object& half_hi,
         double caustic_clip, double source_depth) -> py::dict {
        const auto vec = [&](const char* key) {
          const auto a = b[key].cast<ArrD>();
          return std::vector<double>(a.data(), a.data() + a.size());
        };
        const auto ivec = [&](const char* key) {
          const auto a = b[key].cast<py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>>();
          return std::vector<std::int64_t>(a.data(), a.data() + a.size());
        };
        const auto rf = b["refl"].cast<py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>>();
        const std::vector<std::complex<double>> refl(rf.data(), rf.data() + rf.size());
        const auto z = vec("z"), tau = vec("tau"), xi = vec("xi"), zeta = vec("zeta"), c = vec("c"), q = vec("q"), p = vec("p"),
                   sigma = vec("sigma");
        const auto ns = ivec("n_surface"), nb = ivec("n_bottom"), nc = ivec("n_caustic"), ray = ivec("i"), jr = ivec("jr");
        const std::vector<double> al(alpha.data(), alpha.data() + alpha.size()), dc(d_cell.data(), d_cell.data() + d_cell.size()),
            gn(gain.data(), gain.data() + gain.size()), rdv(rd.data(), rd.data() + rd.size()), rrv(rr.data(), rr.data() + rr.size());
        std::vector<double> hlo, hhi;
        if (!half_lo.is_none()) {
          const auto a = half_lo.cast<ArrD>(), b2 = half_hi.cast<ArrD>();
          hlo.assign(a.data(), a.data() + a.size());
          hhi.assign(b2.data(), b2.data() + b2.size());
        }
        sim::own_rays::BeamArrivals o;
        {
          py::gil_scoped_release release;
          o = sim::own_rays::gauss_beams(z, tau, xi, zeta, c, q, p, refl, ns, nb, nc, ray, jr, sigma, al, dc, gn, rdv, rrv, c_s,
                                         frequency, reach, line_source, hlo, hhi, caustic_clip, source_depth);
        }
        const auto n = static_cast<py::ssize_t>(o.a.size());
        py::dict d;
        d["iz"] = to_array(std::move(o.iz), {n});
        d["jr"] = to_array(std::move(o.jr), {n});
        d["n_surface"] = to_array(std::move(o.ns), {n});
        d["n_bottom"] = to_array(std::move(o.nb), {n});
        d["amplitude"] = to_array(std::move(o.a), {n});
        d["delay"] = to_array(std::move(o.t), {n});
        d["launch"] = to_array(std::move(o.launch), {n});
        d["arrival"] = to_array(std::move(o.arrive), {n});
        return d;
      },
      py::arg("beams"), py::arg("alpha"), py::arg("d_cell"), py::arg("gain"), py::arg("rd"), py::arg("rr"), py::arg("c_s"),
      py::arg("frequency"), py::arg("reach"), py::arg("line_source"), py::arg("half_lo") = py::none(),
      py::arg("half_hi") = py::none(), py::arg("caustic_clip") = 10.0, py::arg("source_depth") = 0.0,
      "own_rays.py `_gauss_block` in C++ with OpenMP over ranges (sonar-pygu): geometric Gaussian beams joined into arrivals.");
  // sonar-pygu (wave 10): the arrival assembly in C++ (own_rays.cpp `assemble`), one trace-and-assembly per sector and
  // many sectors in one call with OpenMP over the sectors (`sector_arrivals_batch`)
  const auto make_own_options = [](const py::dict& o) {
    sim::own_rays::AssemblyOptions a;
    a.construction = o["construction"].cast<int>();
    a.tube = o.contains("tube") ? o["tube"].cast<int>() : 0;
    a.frequency = o["frequency"].cast<double>();
    a.caustic_clip = o.contains("caustic_clip") ? o["caustic_clip"].cast<double>() : 10.0;
    a.source_depth = o["source_depth"].cast<double>();
    a.line_source = o.contains("line_source") ? o["line_source"].cast<double>() : 0.0;
    if (o.contains("pattern_deg") && !o["pattern_deg"].is_none()) {
      const auto d = o["pattern_deg"].cast<ArrD>(), l = o["pattern_db"].cast<ArrD>();
      a.pattern_deg.assign(d.data(), d.data() + d.size());
      a.pattern_db.assign(l.data(), l.data() + l.size());
    }
    a.images = o.contains("images") ? o["images"].cast<bool>() : true;
    a.full_delay = o.contains("full_delay") ? o["full_delay"].cast<bool>() : false;
    a.conjugate = o.contains("conjugate") ? o["conjugate"].cast<bool>() : false;
    return a;
  };
  const auto packed_to_dict = [](sim::own_rays::PackedArrivals&& o) {
    const auto n = static_cast<py::ssize_t>(o.a.size());
    py::dict d;
    d["counts"] = to_array(std::move(o.counts), {static_cast<py::ssize_t>(o.counts.size())});
    d["amplitude"] = to_array(std::move(o.a), {n});
    d["delay"] = to_array(std::move(o.t), {n});
    d["launch"] = to_array(std::move(o.launch), {n});
    d["arrival"] = to_array(std::move(o.arrive), {n});
    d["n_surface"] = to_array(std::move(o.ns), {n});
    d["n_bottom"] = to_array(std::move(o.nb), {n});
    const auto nc = static_cast<py::ssize_t>(o.n_caustic.size());
    d["n_caustic"] = to_array(std::move(o.n_caustic), {nc});
    d["c_source"] = o.c_source;
    d["extra"] = o.extra;
    return d;
  };
  m.def(
      "sim_own_rays_assemble",
      [make_own_medium, make_own_options, packed_to_dict](const py::dict& med, const py::dict& cross, const ArrD& alpha, double c_s,
                                                          const ArrD& rd, const ArrD& rr, const py::dict& options) -> py::dict {
        const auto m = make_own_medium(med);
        const auto opt = make_own_options(options);
        const auto vec = [&](const char* key) {
          const auto a = cross[key].cast<ArrD>();
          return std::vector<double>(a.data(), a.data() + a.size());
        };
        const auto ivec = [&](const char* key) {
          const auto a = cross[key].cast<py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>>();
          return std::vector<std::int64_t>(a.data(), a.data() + a.size());
        };
        const auto cvec = [&](const char* key) {
          const auto a = cross[key].cast<py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>>();
          return std::vector<std::complex<double>>(a.data(), a.data() + a.size());
        };
        sim::own_rays::Crossings c;
        const auto have = cross["have"].cast<py::array_t<bool, py::array::c_style | py::array::forcecast>>();
        if (have.ndim() != 2) throw std::invalid_argument("sim_own_rays_assemble: crossings must be [n_rays, n_ranges]");
        c.n_rays = static_cast<int>(have.shape(0));
        c.n_ranges = static_cast<int>(have.shape(1));
        c.have.assign(have.data(), have.data() + have.size());
        c.z = vec("z");
        c.tau = vec("tau");
        c.xi = vec("xi");
        c.zeta = vec("zeta");
        c.c = vec("c");
        c.q = vec("q");
        c.p = vec("p");
        c.n_surface = ivec("n_surface");
        c.n_bottom = ivec("n_bottom");
        c.n_caustic = ivec("n_caustic");
        c.refl = cvec("refl");
        c.last_kind = ivec("last_kind");
        c.last_coef = cvec("last_coef");
        if (cross.contains("q1")) {
          c.q1 = vec("q1");
          c.p1 = vec("p1");
          c.n_branch = ivec("n_branch");
        }
        const std::size_t total = c.have.size();
        for (const auto* v : {&c.z, &c.tau, &c.xi, &c.zeta, &c.c, &c.q, &c.p})
          if (v->size() != total) throw std::invalid_argument("sim_own_rays_assemble: crossings of inconsistent sizes");
        const std::vector<double> al(alpha.data(), alpha.data() + alpha.size()), rdv(rd.data(), rd.data() + rd.size()),
            rrv(rr.data(), rr.data() + rr.size());
        sim::own_rays::PackedArrivals o;
        {
          py::gil_scoped_release release;
          o = sim::own_rays::assemble(m, c, al, c_s, rdv, rrv, opt);
        }
        return packed_to_dict(std::move(o));
      },
      py::arg("medium"), py::arg("cross"), py::arg("alpha"), py::arg("c_s"), py::arg("rd"), py::arg("rr"), py::arg("options"),
      "own_rays.py's arrival assembly in C++ (sonar-pygu): the image beams, the hat / gaussian / cerveny sums or the pair "
      "construction, packed node by node (`counts` per node iz * n_ranges + jr).");
  m.def(
      "sim_own_rays_sectors",
      [make_own_medium, make_own_options, packed_to_dict](const py::list& jobs) -> py::list {
        std::vector<sim::own_rays::SectorJob> js;
        js.reserve(py::len(jobs));
        for (const auto& item : jobs) {
          const auto d = item.cast<py::dict>();
          sim::own_rays::SectorJob j;
          j.med = make_own_medium(d["medium"].cast<py::dict>());
          const auto al = d["alpha"].cast<ArrD>(), rr = d["ranges"].cast<ArrD>(), rd = d["rd"].cast<ArrD>();
          j.alpha.assign(al.data(), al.data() + al.size());
          j.ranges.assign(rr.data(), rr.data() + rr.size());
          j.rd.assign(rd.data(), rd.data() + rd.size());
          j.zs = d["zs"].cast<double>();
          j.h_max = d["h_max"].cast<double>();
          j.min_coefficient = d["min_coefficient"].cast<double>();
          j.tol = d["tol"].cast<double>();
          j.opt = make_own_options(d["options"].cast<py::dict>());
          js.push_back(std::move(j));
        }
        std::vector<sim::own_rays::PackedArrivals> out;
        {
          py::gil_scoped_release release;
          out = sim::own_rays::sector_arrivals_batch(js);
        }
        py::list res;
        for (auto& o : out) res.append(packed_to_dict(std::move(o)));
        return res;
      },
      py::arg("jobs"),
      "own_rays.py `trace` and the arrival assembly of many bearing sectors in one call, OpenMP over the sectors "
      "(sonar-pygu): each job {medium, alpha, zs, ranges, rd, h_max, min_coefficient, tol, options}; a list of packed arrivals.");
  m.def(
      "sim_own_rays3d_trace",
      [](const py::dict& med, const py::dict& bed, const ArrD& bt_g, const ArrD& bt_mag, const ArrD& bt_phase,
         const ArrD& alpha, const ArrD& beta, double zs, const ArrD& ranges, const py::dict& prm,
         const py::object& extras) -> py::dict {
        const auto vec = [](const py::dict& d, const char* key) {
          const auto a = d[key].cast<ArrD>();
          return std::vector<double>(a.data(), a.data() + a.size());
        };
        const auto arr = [](const ArrD& a) { return std::vector<double>(a.data(), a.data() + a.size()); };
        sim::own_rays3d::Medium m;
        m.kind = med["kind"].cast<int>();
        m.zg = vec(med, "zg");
        m.planar = med["planar"].cast<bool>();
        m.c_min = med["c_min"].cast<double>();
        if (m.kind == 0) {
          m.cg = vec(med, "cg");
          m.gz = vec(med, "gz");
          m.gx = med["gx"].cast<double>();
          m.gy = med["gy"].cast<double>();
          m.ox = med["ox"].cast<double>();
          m.oy = med["oy"].cast<double>();
          m.homogeneous = med["homogeneous"].cast<bool>();
          if (m.zg.size() < 2 || m.cg.size() != m.zg.size() || m.gz.size() + 1 != m.zg.size())
            throw std::invalid_argument("sim_own_rays3d_trace: profile tables of inconsistent sizes");
        } else {
          m.xg = vec(med, "xg");
          m.yg = vec(med, "yg");
          m.C = vec(med, "C");
          if (m.xg.size() < 2 || m.yg.size() < 2 || m.zg.size() < 2 || m.C.size() != m.xg.size() * m.yg.size() * m.zg.size())
            throw std::invalid_argument("sim_own_rays3d_trace: grid tables of inconsistent sizes");
        }
        const auto make_bed = [&vec](const py::dict& bd) {
          sim::own_rays3d::Bed b;
          b.kind = bd["kind"].cast<int>();
          b.sx = bd["sx"].cast<double>();
          b.sy = bd["sy"].cast<double>();
          b.par = vec(bd, "par");
          b.h_hess = bd["h_hess"].cast<double>();
          if (b.kind == 4) {
            b.gxs = vec(bd, "gxs");
            b.gys = vec(bd, "gys");
            b.table = vec(bd, "table");
            b.step = bd["step"].cast<double>();
            if (b.table.size() != b.gxs.size() * b.gys.size()) throw std::invalid_argument("sim_own_rays3d_trace: bed grid sizes");
          }
          return b;
        };
        const sim::own_rays3d::Bed b = make_bed(bed);
        sim::own_rays3d::Extras ex;
        if (!extras.is_none()) {
          const auto xd = extras.cast<py::dict>();
          if (xd.contains("top") && !xd["top"].is_none()) {
            ex.has_top = true;
            ex.top = make_bed(xd["top"].cast<py::dict>());
          }
          if (xd.contains("top_table") && !xd["top_table"].is_none()) {
            const auto tt = xd["top_table"].cast<py::dict>();
            ex.tt_g = vec(tt, "g");
            ex.tt_mag = vec(tt, "mag");
            ex.tt_phase = vec(tt, "phase");
            if (ex.tt_g.size() < 2 || ex.tt_mag.size() != ex.tt_g.size() || ex.tt_phase.size() != ex.tt_g.size())
              throw std::invalid_argument("sim_own_rays3d_trace: surface table");
          }
          if (xd.contains("patches") && !xd["patches"].is_none()) {
            const auto pd = xd["patches"].cast<py::dict>();
            ex.px = vec(pd, "x");
            ex.py = vec(pd, "y");
            const auto ix = pd["index"].cast<py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>>();
            ex.pindex.assign(ix.data(), ix.data() + ix.size());
            ex.pmag = vec(pd, "mag");
            ex.pphase = vec(pd, "phase");
            if (ex.pindex.size() != ex.px.size() * ex.py.size()) throw std::invalid_argument("sim_own_rays3d_trace: patch index");
          }
        }
        sim::own_rays3d::Params p;
        p.h_max = prm["h_max"].cast<double>();
        p.h_bed = prm["h_bed"].cast<double>();
        p.tol = prm["tol"].cast<double>();
        p.min_coefficient = prm["min_coefficient"].cast<double>();
        p.r_box = prm["r_box"].cast<double>();
        p.tau_max = prm["tau_max"].cast<double>();
        p.max_bounces = prm["max_bounces"].cast<int>();
        p.max_crossings = prm["max_crossings"].cast<int>();
        const auto g = arr(bt_g), mg = arr(bt_mag), ph = arr(bt_phase), al = arr(alpha), be = arr(beta), rr = arr(ranges);
        if (g.size() < 2 || mg.size() != g.size() || ph.size() != g.size()) throw std::invalid_argument("sim_own_rays3d_trace: bottom table");
        sim::own_rays3d::Crossings c;
        {
          py::gil_scoped_release release;
          c = sim::own_rays3d::trace(m, b, g, mg, ph, al, be, zs, rr, p, ex);
        }
        const py::ssize_t k = static_cast<py::ssize_t>(c.size());
        py::dict d;
        d["ray"] = to_array(std::move(c.ray), {k});
        d["ir"] = to_array(std::move(c.ir), {k});
        d["m"] = to_array(std::move(c.m), {k});
        d["x"] = to_array(std::move(c.x), {k});
        d["y"] = to_array(std::move(c.y), {k});
        d["z"] = to_array(std::move(c.z), {k});
        d["tau"] = to_array(std::move(c.tau), {k});
        d["t"] = to_array(std::move(c.t), {k, 3});
        d["c"] = to_array(std::move(c.c), {k});
        d["J"] = to_array(std::move(c.J), {k});
        d["dxa"] = to_array(std::move(c.dxa), {k, 3});
        d["dxb"] = to_array(std::move(c.dxb), {k, 3});
        d["dpa"] = to_array(std::move(c.dpa), {k, 3});
        d["dpb"] = to_array(std::move(c.dpb), {k, 3});
        d["gu"] = to_array(std::move(c.gu), {k, 3});
        d["ns"] = to_array(std::move(c.ns), {k});
        d["nb"] = to_array(std::move(c.nb), {k});
        d["nc"] = to_array(std::move(c.nc), {k});
        d["refl"] = to_array(std::move(c.refl), {k});
        d["last_kind"] = to_array(std::move(c.last_kind), {k});
        d["last_coef"] = to_array(std::move(c.last_coef), {k});
        return d;
      },
      py::arg("medium"), py::arg("bed"), py::arg("bt_g"), py::arg("bt_mag"), py::arg("bt_phase"), py::arg("alpha"),
      py::arg("beta"), py::arg("zs"), py::arg("ranges"), py::arg("params"), py::arg("extras") = py::none(),
      "own_rays3d.py `trace3d` in C++ (sonar-0r95): each ray's crossings of every receiver range's cylinder, OpenMP over the fan.");
  m.def(
      "sim_refracted_solve",
      [make_profile](const ArrD& depth, const ArrD& speed, bool has_bottom, double zs, const ArrD& zt, const ArrD& rng,
                     int max_order, int max_turns, double caustic_clip, const py::object& absorption, double tol,
                     const ArrD& angle_grid, double frequency) -> py::object {
        const sim::refraction::Profile prof = make_profile(depth, speed, has_bottom);
        std::vector<double> att;
        if (!absorption.is_none()) {
          const auto a = absorption.cast<ArrD>();
          att.assign(a.data(), a.data() + a.size());
          if (static_cast<int>(att.size()) != prof.n_layers) throw std::invalid_argument("absorption: one value per layer");
        }
        const std::vector<double> z(zt.data(), zt.data() + zt.size()), r(rng.data(), rng.data() + rng.size());
        const std::vector<double> grid(angle_grid.data(), angle_grid.data() + angle_grid.size());
        sim::refraction::Solution s;
        {
          py::gil_scoped_release release;
          s = sim::refraction::solve(prof, zs, z, r, max_order, max_turns, caustic_clip,
                                     absorption.is_none() ? nullptr : att.data(), tol, grid, frequency);
        }
        if (!s.any_bracket) return py::none();
        const auto n = static_cast<py::ssize_t>(s.size());
        py::dict d;
        d["point"] = to_array(std::move(s.point), {n});
        d["a"] = to_array(std::move(s.a), {n});
        d["t"] = to_array(std::move(s.t), {n});
        d["l"] = to_array(std::move(s.l), {n});
        d["x"] = to_array(std::move(s.x), {n});
        d["amplitude"] = to_array(std::move(s.amplitude), {n});
        d["sin_arrival"] = to_array(std::move(s.sin_arrival), {n});
        d["n_surface"] = to_array(std::move(s.n_surface), {n});
        d["n_bottom"] = to_array(std::move(s.n_bottom), {n});
        d["turns"] = to_array(std::move(s.turns), {n});
        d["n_caustic"] = to_array(std::move(s.n_caustic), {n});
        d["caustic"] = to_array<std::uint8_t, bool>(std::move(s.caustic), {n});
        d["kmah"] = to_array(std::move(s.kmah), {n});
        d["p"] = to_array(std::move(s.p), {n});
        d["family_d0"] = to_array(std::move(s.family_d0), {n});
        d["family_m"] = to_array(std::move(s.family_m), {n});
        if (s.has_att) d["att"] = to_array(std::move(s.att), {n});
        return std::move(d);
      },
      py::arg("depth"), py::arg("speed"), py::arg("has_bottom"), py::arg("zs"), py::arg("zt"), py::arg("horizontal_range"),
      py::arg("max_order"), py::arg("max_turns"), py::arg("caustic_clip"), py::arg("absorption"), py::arg("tol"),
      py::arg("angle_grid"), py::arg("frequency") = 0.0,
      "refraction.py `solve` in C++: eigenrays through the profile with knots (depth, speed) (the provider's "
      "LayeredProfile, built in Python) from depth zs to (zt, horizontal_range); a dict of flat arrays, or None "
      "when no root is bracketed. `angle_grid` is refraction.ANGLE_GRID; `frequency` (> 0 Hz) regularises caustics.");
  m.def(
      "sim_refracted_bed_trace",
      [make_profile](const ArrD& depth, const ArrD& speed, double zs, const ArrD& a,
                     const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& d0,
                     const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& fam_m, const ArrD& zt,
                     const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& sec,
                     const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& off, const ArrD& r,
                     const ArrD& h, const ArrD& hmin, const py::object& absorption, int n_bed) {
        const sim::refraction::Profile prof = make_profile(depth, speed, true);
        const auto n = static_cast<std::size_t>(a.size());
        if (static_cast<std::size_t>(d0.size()) != n || static_cast<std::size_t>(fam_m.size()) != n ||
            static_cast<std::size_t>(zt.size()) != n || static_cast<std::size_t>(sec.size()) != n || n_bed < 0) {
          throw std::invalid_argument("sim_refracted_bed_trace: a, d0, m, zt and sec need one entry per ray");
        }
        std::vector<double> att;
        if (!absorption.is_none()) {
          const auto av = absorption.cast<ArrD>();
          att.assign(av.data(), av.data() + av.size());
          if (static_cast<int>(att.size()) != prof.n_layers) throw std::invalid_argument("absorption: one value per layer");
        }
        const std::int64_t n_sec = static_cast<std::int64_t>(off.size()) - 1;
        for (std::size_t i = 0; i < n; ++i) {
          if (sec.data()[i] < 0 || sec.data()[i] >= n_sec) throw std::invalid_argument("sim_refracted_bed_trace: sec out of range");
        }
        const sim::refraction::BedSections secs{off.data(), r.data(), h.data(), hmin.data()};
        std::vector<sim::refraction::BedTrace> res(n);
        std::vector<double> bg(n * static_cast<std::size_t>(n_bed));
        {
          py::gil_scoped_release release;
          sim::refraction::bed_trace_batch(prof, zs, n, a.data(), d0.data(), fam_m.data(), zt.data(), sec.data(), secs,
                                           absorption.is_none() ? nullptr : att.data(), n_bed, res.data(), bg.data());
        }
        std::vector<double> x(n), t(n), l(n), at(n), sa(n), p(n), ps(n);
        std::vector<std::int64_t> ns(n), nb(n), nt(n);
        std::vector<std::uint8_t> valid(n);
        for (std::size_t i = 0; i < n; ++i) {
          const auto& o = res[i];
          x[i] = o.x;
          t[i] = o.t;
          l[i] = o.l;
          at[i] = o.att;
          sa[i] = o.sin_arrival;
          p[i] = o.p;
          ps[i] = o.p_surface;
          ns[i] = o.n_surface;
          nb[i] = o.n_bottom;
          nt[i] = o.turns;
          valid[i] = o.valid ? 1 : 0;
        }
        const auto nn = static_cast<py::ssize_t>(n);
        py::dict dct;
        dct["x"] = to_array(std::move(x), {nn});
        dct["t"] = to_array(std::move(t), {nn});
        dct["l"] = to_array(std::move(l), {nn});
        if (!absorption.is_none()) dct["att"] = to_array(std::move(at), {nn});
        dct["valid"] = to_array<std::uint8_t, bool>(std::move(valid), {nn});
        dct["n_surface"] = to_array(std::move(ns), {nn});
        dct["n_bottom"] = to_array(std::move(nb), {nn});
        dct["turns"] = to_array(std::move(nt), {nn});
        dct["sin_arrival"] = to_array(std::move(sa), {nn});
        dct["p"] = to_array(std::move(p), {nn});
        dct["p_surface"] = to_array(std::move(ps), {nn});
        dct["bed_grazing"] = to_array(std::move(bg), {nn, static_cast<py::ssize_t>(n_bed)});
        return dct;
      },
      py::arg("depth"), py::arg("speed"), py::arg("zs"), py::arg("a"), py::arg("d0"), py::arg("m"), py::arg("zt"),
      py::arg("sec"), py::arg("off"), py::arg("r"), py::arg("h"), py::arg("hmin"), py::arg("absorption"),
      py::arg("n_bed"),
      "refraction_bed.py `trace` in C++ (sonar-mrjd): each ray's family over its section of a bed that is not level.");
  m.def(
      "sim_refracted_ray_points",
      [make_profile](const ArrD& depth, const ArrD& speed, bool has_bottom, double zs, const ArrD& a, const ArrD& d0,
                     const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& fam_m, const ArrD& zt,
                     const ArrD& rng, int n) {
        const sim::refraction::Profile prof = make_profile(depth, speed, has_bottom);
        const auto vec = [](const ArrD& v) { return std::vector<double>(v.data(), v.data() + v.size()); };
        const std::vector<std::int64_t> mm(fam_m.data(), fam_m.data() + fam_m.size());
        std::vector<double> out;
        {
          py::gil_scoped_release release;
          out = sim::refraction::ray_points(prof, zs, vec(a), vec(d0), mm, vec(zt), vec(rng), n);
        }
        return to_array(std::move(out), {static_cast<py::ssize_t>(a.size()), static_cast<py::ssize_t>(n) + 1, 2});
      },
      py::arg("depth"), py::arg("speed"), py::arg("has_bottom"), py::arg("zs"), py::arg("a"), py::arg("d0"), py::arg("m"),
      py::arg("zt"), py::arg("horizontal_range"), py::arg("n"),
      "refraction.py `ray_points` in C++: [R, n + 1, 2] (horizontal distance, depth) along each eigenray.");
  m.def(
      "sim_refracted_first_arrival_table",
      [make_profile](const ArrD& depth, const ArrD& speed, bool has_bottom, double zs, double c_ref, double r0, double dr,
                     std::int64_t nr, double z0, double dz, std::int64_t nz, int max_turns, const ArrD& angle_grid,
                     double tol) {
        const sim::refraction::Profile prof = make_profile(depth, speed, has_bottom);
        const std::vector<double> grid(angle_grid.data(), angle_grid.data() + angle_grid.size());
        sim::refraction::ArrivalTable t;
        {
          py::gil_scoped_release release;
          t = sim::refraction::first_arrival_table(prof, zs, c_ref, r0, dr, nr, z0, dz, nz, max_turns, grid, tol);
        }
        return py::make_tuple(to_array(std::move(t.excess), {static_cast<py::ssize_t>(nz), static_cast<py::ssize_t>(nr)}),
                              to_array(std::move(t.dsin), {static_cast<py::ssize_t>(nz), static_cast<py::ssize_t>(nr)}));
      },
      py::arg("depth"), py::arg("speed"), py::arg("has_bottom"), py::arg("zs"), py::arg("c_ref"), py::arg("r0"),
      py::arg("dr"), py::arg("nr"), py::arg("z0"), py::arg("dz"), py::arg("nz"), py::arg("max_turns"),
      py::arg("angle_grid"), py::arg("tol"),
      "The earliest path without a boundary contact from depth zs to every node of a (depth z0 + i dz, range "
      "r0 + k dr) grid: (excess [nz, nr], dsin [nz, nr]) = travel time minus hypot(R, dz) / c_ref, and the launch "
      "sine minus the straight line's; NaN where no such path exists (the imaging correction's table).");

  // --- triangle-mesh Kirchhoff PO, multi-bounce SBR, and 30-bit Morton LBVH (sonar-c0gl)
  using ArrI = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

  py::class_<sim::MeshBvh, std::shared_ptr<sim::MeshBvh>>(m, "MeshBvhCpp")
      .def_property_readonly("n_faces", &sim::MeshBvh::n_faces)
      .def_property_readonly("depth", &sim::MeshBvh::depth)
      .def_property_readonly("leaf_base", &sim::MeshBvh::leaf_base);

  m.def(
      "sim_triangle_phase_integral",
      [](const ArrD& v0, const ArrD& v1, const ArrD& v2, const ArrD& areas, const ArrD& q) {
        require_points(v0, "v0");
        require_points(v1, "v1");
        require_points(v2, "v2");
        const py::ssize_t f = v0.shape(0);
        if (v1.shape(0) != f || v2.shape(0) != f || areas.ndim() != 1 || areas.shape(0) != f) {
          throw std::invalid_argument("v0, v1, v2 [F, 3] and areas [F] must share length F");
        }
        const bool q_shared = (q.ndim() == 1 && q.shape(0) == 3);
        if (!q_shared && (q.ndim() != 2 || q.shape(0) != f || q.shape(1) != 3)) {
          throw std::invalid_argument("q must have shape [3] or [F, 3]");
        }
        std::vector<cd> out(static_cast<std::size_t>(f));
        if (f > 0) {
          py::gil_scoped_release release;
          sim::triangle_phase_integral(v0.data(), v1.data(), v2.data(), areas.data(), q.data(),
                                       q_shared, f, out.data());
        }
        return to_array(std::move(out), {f});
      },
      py::arg("v0"), py::arg("v1"), py::arg("v2"), py::arg("areas"), py::arg("q"),
      "Closed-form planar-triangle Kirchhoff phase integral in C++ + OpenMP: [F] complex128.");

  m.def(
      "sim_mesh_bvh_build",
      [](const ArrD& v0, const ArrD& v1, const ArrD& v2, const ArrD& areas,
         const ArrD& normals, const ArrD& centroids, const ArrD& bbox_min,
         const ArrD& bbox_max, const ArrC& reflection, const Vec3d& bounds_lo,
         const Vec3d& bounds_hi, double max_edge_max, bool two_sided) {
        require_points(v0, "v0");
        require_points(v1, "v1");
        require_points(v2, "v2");
        require_points(normals, "normals");
        require_points(centroids, "centroids");
        require_points(bbox_min, "bbox_min");
        require_points(bbox_max, "bbox_max");
        const py::ssize_t f = v0.shape(0);
        if (v1.shape(0) != f || v2.shape(0) != f || normals.shape(0) != f ||
            centroids.shape(0) != f || bbox_min.shape(0) != f || bbox_max.shape(0) != f ||
            areas.ndim() != 1 || areas.shape(0) != f || reflection.ndim() != 1 ||
            reflection.shape(0) != f) {
          throw std::invalid_argument("sim_mesh_bvh_build: inconsistent facet array shapes");
        }
        std::shared_ptr<sim::MeshBvh> bvh;
        {
          py::gil_scoped_release release;
          bvh = std::make_shared<sim::MeshBvh>(
              f, v0.data(), v1.data(), v2.data(), areas.data(), normals.data(),
              centroids.data(), bbox_min.data(), bbox_max.data(), reflection.data(),
              bounds_lo, bounds_hi, max_edge_max, two_sided);
        }
        return bvh;
      },
      py::arg("v0"), py::arg("v1"), py::arg("v2"), py::arg("areas"), py::arg("normals"),
      py::arg("centroids"), py::arg("bbox_min"), py::arg("bbox_max"), py::arg("reflection"),
      py::arg("bounds_lo"), py::arg("bounds_hi"), py::arg("max_edge_max"), py::arg("two_sided"),
      "Build a 30-bit Morton LBVH + mesh facet table in C++.");

  m.def(
      "sim_mesh_bvh_occluded",
      [](const sim::MeshBvh& bvh, const ArrD& origins, const ArrD& targets, double t_min,
         double t_max, const std::optional<ArrI>& ignore_face) {
        require_points(origins, "origins");
        require_points(targets, "targets");
        const py::ssize_t no = origins.shape(0), nt = targets.shape(0);
        const py::ssize_t n_rays = (no > 0 && nt > 0) ? std::max(no, nt) : 0;
        if (n_rays > 0 && ((no != 1 && no != n_rays) || (nt != 1 && nt != n_rays))) {
          throw std::invalid_argument("origins and targets must broadcast to [N, 3]");
        }
        const std::int64_t* ign_ptr = nullptr;
        py::ssize_t n_ign = 0;
        if (ignore_face) {
          if (ignore_face->ndim() != 1 ||
              (n_rays > 0 && ignore_face->shape(0) != 1 && ignore_face->shape(0) != n_rays)) {
            throw std::invalid_argument("ignore_face must have shape [1] or [N]");
          }
          ign_ptr = ignore_face->data();
          n_ign = ignore_face->shape(0);
        }
        std::vector<std::uint8_t> out(static_cast<std::size_t>(n_rays), 0);
        if (n_rays > 0) {
          py::gil_scoped_release release;
          bvh.occluded_batch(origins.data(), no, targets.data(), nt, t_min, t_max, ign_ptr,
                             n_ign, out.data());
        }
        return to_array<std::uint8_t, bool>(std::move(out), {n_rays});
      },
      py::arg("bvh"), py::arg("origins"), py::arg("targets"), py::arg("t_min") = 1e-5,
      py::arg("t_max") = 1.0 - 1e-4, py::arg("ignore_face") = py::none(),
      "Batched stack-based LBVH segment occlusion in C++ + OpenMP: [N] bool.");

  m.def(
      "sim_mesh_bvh_first_hit",
      [](const sim::MeshBvh& bvh, const ArrD& origins, const ArrD& directions, double t_min,
         double t_max, const std::optional<ArrI>& ignore_face) {
        require_points(origins, "origins");
        require_points(directions, "directions");
        const py::ssize_t no = origins.shape(0), nd = directions.shape(0);
        const py::ssize_t n_rays = (no > 0 && nd > 0) ? std::max(no, nd) : 0;
        if (n_rays > 0 && ((no != 1 && no != n_rays) || (nd != 1 && nd != n_rays))) {
          throw std::invalid_argument("origins and directions must broadcast to [N, 3]");
        }
        const std::int64_t* ign_ptr = nullptr;
        py::ssize_t n_ign = 0;
        if (ignore_face) {
          if (ignore_face->ndim() != 1 ||
              (n_rays > 0 && ignore_face->shape(0) != 1 && ignore_face->shape(0) != n_rays)) {
            throw std::invalid_argument("ignore_face must have shape [1] or [N]");
          }
          ign_ptr = ignore_face->data();
          n_ign = ignore_face->shape(0);
        }
        std::vector<std::uint8_t> hit(static_cast<std::size_t>(n_rays), 0);
        std::vector<double> t_out(static_cast<std::size_t>(n_rays),
                                  std::numeric_limits<double>::infinity());
        std::vector<std::int64_t> face(static_cast<std::size_t>(n_rays), -1);
        std::vector<double> pts(static_cast<std::size_t>(3 * n_rays), 0.0);
        if (n_rays > 0) {
          py::gil_scoped_release release;
          bvh.first_hit_batch(origins.data(), no, directions.data(), nd, t_min, t_max,
                              ign_ptr, n_ign, hit.data(), t_out.data(), face.data(),
                              pts.data());
        }
        return py::make_tuple(to_array<std::uint8_t, bool>(std::move(hit), {n_rays}),
                              to_array(std::move(t_out), {n_rays}),
                              to_array(std::move(face), {n_rays}),
                              to_array(std::move(pts), {n_rays, 3}));
      },
      py::arg("bvh"), py::arg("origins"), py::arg("directions"), py::arg("t_min") = 1e-5,
      py::arg("t_max") = std::numeric_limits<double>::infinity(),
      py::arg("ignore_face") = py::none(),
      "Batched closest LBVH ray intersection in C++ + OpenMP: (hit [N], t [N], face [N], points [N, 3]).");

  // sonar-7n1z: the mesh kernels on CUDA (libs/sim/src/mesh_cuda.cu); sonar-jc0k: on Metal (libs/sim/src/mesh_metal.mm).
  // 0 host, 1 CUDA, 2 Metal, 3 the Metal kernels' arithmetic on the host (metal_arithmetic, a test hook); a backend
  // this build lacks is refused with a message (no silent fallback, as the synthesis).
  const auto mesh_device = [](Backend backend, bool metal_arithmetic, const char* what) {
    if (metal_arithmetic) return 3;
    if (backend == Backend::Host) return 0;
    if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
      return 1;
#else
      throw std::runtime_error(std::string(what) + ": built without the CUDA backend");
#endif
    }
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    return 2;
#else
    throw std::runtime_error(std::string(what) + ": built without the Metal backend");
#endif
  };
  m.def(
      "sim_mesh_po_evaluate",
      [mesh_device](const sim::MeshBvh& bvh, const Vec3d& tx, const Vec3d& rx, double k,
         bool self_shadow, Backend backend, int device, bool metal_arithmetic) {
        const py::ssize_t f = bvh.n_faces();
        std::vector<double> pts(static_cast<std::size_t>(3 * f), 0.0);
        std::vector<cd> amp(static_cast<std::size_t>(f), cd{0.0, 0.0});
        const int where = mesh_device(backend, metal_arithmetic, "sim_mesh_po_evaluate");
        (void)device;
        if (f > 0) {
          py::gil_scoped_release release;
          if (where == 1) {
#if SONAR_HAVE_CUDA
            sim::mesh_po_evaluate_cuda(bvh, tx, rx, k, self_shadow, pts.data(), amp.data(), device);
#endif
          } else if (where == 2) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
            sim::mesh_po_evaluate_metal(bvh, tx, rx, k, self_shadow, pts.data(), amp.data(), device);
#endif
          } else if (where == 3) {
            sim::mesh_po_evaluate_float_host(bvh, tx, rx, k, self_shadow, pts.data(), amp.data());
          } else {
            bvh.po_evaluate(tx, rx, k, self_shadow, pts.data(), amp.data());
          }
        }
        return py::make_tuple(to_array(std::move(pts), {f, 3}),
                              to_array(std::move(amp), {f}));
      },
      py::arg("bvh"), py::arg("tx"), py::arg("rx"), py::arg("k"),
      py::arg("self_shadow") = true, py::arg("backend") = Backend::Host, py::arg("device") = 0,
      py::arg("metal_arithmetic") = false,
      "1-bounce Kirchhoff physical-optics mesh evaluation in C++ + OpenMP (backend Host), CUDA (backend Cuda, "
      "sonar-7n1z) or Metal (backend Metal, sonar-jc0k, float in a local frame); metal_arithmetic: the Metal kernel's "
      "arithmetic on the host (test hook): (points [F, 3], amp [F]).");

  m.def(
      "sim_mesh_sbr_evaluate",
      [mesh_device](const sim::MeshBvh& bvh, const ArrD& sbr_v0, const ArrD& sbr_v1, const ArrD& sbr_v2,
         const ArrD& sbr_normals, const ArrD& sbr_centroids, const ArrC& sbr_reflection,
         bool sbr_two_sided, const Vec3d& tx, const Vec3d& rx, double k, int sbr_bounces,
         bool self_shadow, Backend backend, int device, double roughness_rms_m, bool metal_arithmetic) {
        require_points(sbr_v0, "sbr_v0");
        require_points(sbr_v1, "sbr_v1");
        require_points(sbr_v2, "sbr_v2");
        require_points(sbr_normals, "sbr_normals");
        require_points(sbr_centroids, "sbr_centroids");
        const py::ssize_t m_faces = sbr_v0.shape(0);
        if (sbr_v1.shape(0) != m_faces || sbr_v2.shape(0) != m_faces ||
            sbr_normals.shape(0) != m_faces || sbr_centroids.shape(0) != m_faces ||
            sbr_reflection.ndim() != 1 || sbr_reflection.shape(0) != m_faces) {
          throw std::invalid_argument("sim_mesh_sbr_evaluate: inconsistent SBR facet shapes");
        }
        sim::MeshFacetView sm;
        sm.n_faces = m_faces;
        sm.v0 = sbr_v0.data();
        sm.v1 = sbr_v1.data();
        sm.v2 = sbr_v2.data();
        sm.normals = sbr_normals.data();
        sm.centroids = sbr_centroids.data();
        sm.reflection = sbr_reflection.data();
        sm.two_sided = sbr_two_sided;

        std::vector<double> pts(static_cast<std::size_t>(3 * m_faces), 0.0);
        std::vector<cd> amp(static_cast<std::size_t>(m_faces), cd{0.0, 0.0});
        const int where = mesh_device(backend, metal_arithmetic, "sim_mesh_sbr_evaluate");
        (void)device;
        if (m_faces > 0) {
          py::gil_scoped_release release;
          if (where == 1) {
#if SONAR_HAVE_CUDA
            sim::mesh_sbr_evaluate_cuda(bvh, sm, tx, rx, k, sbr_bounces, self_shadow, pts.data(), amp.data(), device,
                                        roughness_rms_m);
#endif
          } else if (where == 2) {
            if (roughness_rms_m > 0.0) {
              throw std::runtime_error(
                  "sim_mesh_sbr_evaluate: roughness_rms_m > 0 is not implemented on Backend::Metal yet; use Host or Cuda");
            }
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
            sim::mesh_sbr_evaluate_metal(bvh, sm, tx, rx, k, sbr_bounces, self_shadow, pts.data(), amp.data(), device);
#endif
          } else if (where == 3) {
            if (roughness_rms_m > 0.0) {
              throw std::runtime_error(
                  "sim_mesh_sbr_evaluate: roughness_rms_m > 0 is not implemented in metal_arithmetic host emulation yet");
            }
            sim::mesh_sbr_evaluate_float_host(bvh, sm, tx, rx, k, sbr_bounces, self_shadow, pts.data(), amp.data());
          } else {
            bvh.sbr_evaluate(sm, tx, rx, k, sbr_bounces, self_shadow, pts.data(), amp.data(), roughness_rms_m);
          }
        }
        return py::make_tuple(to_array(std::move(pts), {m_faces, 3}),
                              to_array(std::move(amp), {m_faces}));
      },
      py::arg("bvh"), py::arg("sbr_v0"), py::arg("sbr_v1"), py::arg("sbr_v2"),
      py::arg("sbr_normals"), py::arg("sbr_centroids"), py::arg("sbr_reflection"),
      py::arg("sbr_two_sided"), py::arg("tx"), py::arg("rx"), py::arg("k"),
      py::arg("sbr_bounces"), py::arg("self_shadow") = true, py::arg("backend") = Backend::Host, py::arg("device") = 0,
      py::arg("roughness_rms_m") = 0.0, py::arg("metal_arithmetic") = false,
      "Multi-bounce SBR ray-tube evaluation in C++ + OpenMP (backend Host), CUDA (backend Cuda, sonar-7n1z) or Metal "
      "(backend Metal, sonar-jc0k); metal_arithmetic: the Metal kernel's arithmetic on the host (test hook); "
      "roughness_rms_m > 0 (opt-in, sonar-h5es, Host/Cuda): each tube takes the facet roughness factor at every bounce: "
      "(points [M, 3], amp [M]).");
  m.attr("SIM_MESH_TARGETS") = true;

  // --- C++20 coarse seafloor, sea-surface, time-spread acoustic laws & ReverbPower builder (RTSIM-5 / sonar-wn94) ---
  constexpr double kPiBind = 3.141592653589793238462643383279502884;
  const double db_per_wl_bind = 40.0 * kPiBind * std::log10(std::exp(1.0));

  const auto parse_fluid_layers = [db_per_wl_bind](const py::object& layers_obj, double c_water,
                                                   std::vector<FluidLayer>& layers_out,
                                                   std::vector<double>& sigma2_out) {
    layers_out.clear();
    sigma2_out.clear();
    if (layers_obj.is_none()) return;
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    for (const py::handle item : layers_obj.cast<py::sequence>()) {
      FluidLayer lyr;
      double s2 = nan_v;
      if (py::isinstance<py::dict>(item)) {
        const auto d = item.cast<py::dict>();
        lyr.thickness_m = d["thickness_m"].cast<double>();
        if (d.contains("speed")) {
          lyr.speed = d["speed"].cast<double>();
        } else if (d.contains("nu")) {
          lyr.speed = d["nu"].cast<double>() * c_water;
        } else {
          throw std::invalid_argument("layer dict requires 'speed' or 'nu'");
        }
        if (d.contains("rho")) {
          lyr.density_ratio = d["rho"].cast<double>();
        } else if (d.contains("density_ratio")) {
          lyr.density_ratio = d["density_ratio"].cast<double>();
        } else if (d.contains("density")) {
          const double w_rho = d.contains("water_density") ? d["water_density"].cast<double>() : 1.0;
          lyr.density_ratio = d["density"].cast<double>() / w_rho;
        } else {
          throw std::invalid_argument("layer dict requires 'rho', 'density_ratio', or 'density'");
        }
        if (d.contains("attenuation")) {
          lyr.attenuation = d["attenuation"].cast<double>();
        } else if (d.contains("delta")) {
          lyr.attenuation = d["delta"].cast<double>() * db_per_wl_bind;
        }
        if (d.contains("sigma2") && !d["sigma2"].is_none()) s2 = d["sigma2"].cast<double>();
      } else {
        const auto t = item.cast<py::tuple>();
        if (t.size() != 4 && t.size() != 5) {
          throw std::invalid_argument("layer tuple must be (thickness_m, speed, density_ratio, attenuation[, sigma2])");
        }
        lyr.thickness_m = t[0].cast<double>();
        lyr.speed = t[1].cast<double>();
        lyr.density_ratio = t[2].cast<double>();
        lyr.attenuation = t[3].cast<double>();
        if (t.size() == 5 && !t[4].is_none()) s2 = t[4].cast<double>();
      }
      layers_out.push_back(lyr);
      sigma2_out.push_back(s2);
    }
  };

  struct Broadcast3 {
    ArrD a, b, c;
    std::vector<py::ssize_t> shape;
    std::int64_t na = 0, nb = 0, nc = 0, n_out = 0;
  };

  const auto broadcast3 = [](const py::object& oa, const py::object& ob, const py::object& oc) -> Broadcast3 {
    Broadcast3 res;
    res.a = ArrD::ensure(oa);
    res.b = ArrD::ensure(ob);
    res.c = ArrD::ensure(oc);
    if (!res.a || !res.b || !res.c) throw std::invalid_argument("expected numeric array or scalar arguments");
    if (res.a.ndim() <= 1 && res.b.ndim() <= 1 && res.c.ndim() <= 1) {
      const py::ssize_t sa = res.a.size(), sb = res.b.size(), sc = res.c.size();
      const int max_ndim = std::max({static_cast<int>(res.a.ndim()), static_cast<int>(res.b.ndim()),
                                     static_cast<int>(res.c.ndim())});
      py::ssize_t n = 1;
      if (sa == 0 || sb == 0 || sc == 0) {
        n = 0;
      } else {
        n = std::max({sa, sb, sc});
      }
      if ((sa == 1 || sa == n) && (sb == 1 || sb == n) && (sc == 1 || sc == n)) {
        res.na = sa;
        res.nb = sb;
        res.nc = sc;
        res.n_out = n;
        if (max_ndim == 1) res.shape = {n};
        return res;
      }
    }
    py::tuple bc = py::module_::import("numpy").attr("broadcast_arrays")(res.a, res.b, res.c).cast<py::tuple>();
    res.a = ArrD::ensure(bc[0]);
    res.b = ArrD::ensure(bc[1]);
    res.c = ArrD::ensure(bc[2]);
    res.shape.assign(res.a.shape(), res.a.shape() + res.a.ndim());
    res.na = res.nb = res.nc = res.n_out = res.a.size();
    return res;
  };

  const auto opt_str = [](const py::object& obj, const std::string& def_val = "") -> std::string {
    if (obj.is_none()) return def_val;
    return obj.cast<std::string>();
  };

  const auto parse_bottom_type_num = [](const py::object& bt) -> double {
    if (py::isinstance<py::str>(bt)) {
      const auto s = bt.cast<std::string>();
      if (s == "mud") return 1.0;
      if (s == "sand") return 2.0;
      if (s == "gravel") return 3.0;
      if (s == "rock") return 4.0;
      throw std::invalid_argument("unknown bottom_type '" + s + "'");
    }
    return bt.cast<double>();
  };

  m.def(
      "sim_kirchhoff_integral",
      [](const ArrD& b, double a) {
        const std::vector<py::ssize_t> shape(b.shape(), b.shape() + b.ndim());
        std::vector<double> out(static_cast<std::size_t>(b.size()));
        {
          py::gil_scoped_release release;
          for (py::ssize_t i = 0; i < b.size(); ++i) out[static_cast<std::size_t>(i)] = sim::bottom::kirchhoff_integral(b.data()[i], a);
        }
        return to_array(std::move(out), shape);
      },
      py::arg("b"), py::arg("a"),
      "Kirchhoff integral F(b) = int_0^inf J0(x) x exp(-b x^(2a)) dx in C++20 (rotated Q1 Hankel spline + asymptotics).");

  m.def(
      "sim_wagner_backscatter_shadowing",
      [](const ArrD& ti, double sigma_s, const py::object& cutoff) {
        const double cut = cutoff.is_none() ? -1.0 : cutoff.cast<double>();
        const std::vector<py::ssize_t> shape(ti.shape(), ti.shape() + ti.ndim());
        std::vector<double> out(static_cast<std::size_t>(ti.size()));
        {
          py::gil_scoped_release release;
          for (py::ssize_t i = 0; i < ti.size(); ++i) {
            out[static_cast<std::size_t>(i)] = sim::bottom::wagner_backscatter_shadowing(ti.data()[i], sigma_s, cut);
          }
        }
        return to_array(std::move(out), shape);
      },
      py::arg("ti"), py::arg("sigma_s"), py::arg("cutoff") = py::none(),
      "Wagner (1967) backscatter shadow factor R(ti, sigma_s) with pi^(-1/2) normalization in C++20.");

  m.def(
      "sim_wagner_bistatic_shadowing",
      [broadcast3](const py::object& ti, const py::object& ts, const py::object& phi, double sigma_s) {
        const Broadcast3 bc = broadcast3(ti, ts, phi);
        std::vector<double> out(static_cast<std::size_t>(bc.n_out));
        {
          py::gil_scoped_release release;
          for (std::int64_t i = 0; i < bc.n_out; ++i) {
            out[static_cast<std::size_t>(i)] = sim::bottom::wagner_bistatic_shadowing(
                bc.a.data()[bc.na == 1 ? 0 : i], bc.b.data()[bc.nb == 1 ? 0 : i], bc.c.data()[bc.nc == 1 ? 0 : i],
                sigma_s);
          }
        }
        return to_array(std::move(out), bc.shape);
      },
      py::arg("ti"), py::arg("ts"), py::arg("phi"), py::arg("sigma_s"),
      "Reciprocal bistatic Wagner shadow factor in C++20.");

  m.def(
      "sim_bottom_strength",
      [broadcast3, parse_fluid_layers, opt_str, kPiBind](
          const py::object& ti, const py::object& ts, double frequency, double sound_speed, const py::object& phi,
          double rho, double nu, double delta, double w2, double gamma2, double sigma2, double mu_db, double w3,
          double gamma3, double mu, double rho_rk, double anisotropy_z, double cutoff_k0,
          const py::object& roughness_model, const py::object& volume_model, const py::object& shadowing,
          const py::object& slope_average, double small_scale_kh, const py::object& layers) {
        const Broadcast3 bc = broadcast3(ti, ts, phi);
        sim::bottom::SedimentLawParams p;
        p.rho = rho;
        p.nu = nu;
        p.delta = delta;
        p.w2 = w2;
        p.gamma2 = gamma2;
        p.sigma2 = sigma2;
        p.mu_db = mu_db;
        p.w3 = w3;
        p.gamma3 = gamma3;
        p.mu = mu;
        p.rho_rk = rho_rk;
        p.anisotropy_z = anisotropy_z;
        p.cutoff_k0 = cutoff_k0;
        parse_fluid_layers(layers, sound_speed, p.layers, p.layer_sigma2);
        const std::string rm = opt_str(roughness_model, "small_slope");
        const std::string vm = opt_str(volume_model, "");
        const std::string sh = opt_str(shadowing, "");
        const std::string sa = opt_str(slope_average, "");
        std::vector<double> out(static_cast<std::size_t>(bc.n_out));
        {
          py::gil_scoped_release release;
          sim::bottom::bottom_strength_batch(bc.a.data(), bc.na, bc.b.data(), bc.nb, bc.c.data(), bc.nc, bc.n_out,
                                             frequency, sound_speed, p, rm, vm, sh, sa, small_scale_kh, out.data());
        }
        return to_array(std::move(out), bc.shape);
      },
      py::arg("ti"), py::arg("ts"), py::arg("frequency"), py::arg("sound_speed") = 1500.0,
      py::arg("phi") = kPiBind, py::arg("rho") = 1.9, py::arg("nu") = 1.1, py::arg("delta") = 0.0147,
      py::arg("w2") = 2.0e-5, py::arg("gamma2") = 3.25, py::arg("sigma2") = 0.002, py::arg("mu_db") = -29.0,
      py::arg("w3") = 0.0, py::arg("gamma3") = 3.0, py::arg("mu") = 0.0, py::arg("rho_rk") = -1.0,
      py::arg("anisotropy_z") = 1.0, py::arg("cutoff_k0") = 0.0, py::arg("roughness_model") = "small_slope",
      py::arg("volume_model") = py::none(), py::arg("shadowing") = py::none(), py::arg("slope_average") = py::none(),
      py::arg("small_scale_kh") = 0.5, py::arg("layers") = py::none(),
      "Unified C++20 seafloor scattering strength (roughness + volume) across all roughness and volume models.");

  m.def(
      "sim_bottom_spectral_3d_volume",
      [broadcast3, opt_str, kPiBind](const py::object& ti, const py::object& ts, double frequency, double sound_speed,
                                     const py::object& phi, double rho, double nu, double delta, double w3,
                                     double gamma3, double mu, double rho_rk, double anisotropy_z, double cutoff_k0,
                                     const py::object& slope_average, const py::object& sigma_sL, double w2,
                                     double gamma2, double small_scale_kh, int slope_nodes,
                                     const py::object& shadowing) {
        const Broadcast3 bc = broadcast3(ti, ts, phi);
        sim::bottom::SedimentLawParams p;
        p.rho = rho;
        p.nu = nu;
        p.delta = delta;
        p.w2 = w2;
        p.gamma2 = gamma2;
        p.w3 = w3;
        p.gamma3 = gamma3;
        p.mu = mu;
        p.rho_rk = rho_rk;
        p.anisotropy_z = anisotropy_z;
        p.cutoff_k0 = cutoff_k0;
        const std::string sa = opt_str(slope_average, "none");
        const double sig_sl = sigma_sL.is_none() ? -1.0 : sigma_sL.cast<double>();
        const std::string sh = opt_str(shadowing, "wagner");
        std::vector<double> out(static_cast<std::size_t>(bc.n_out));
        {
          py::gil_scoped_release release;
          sim::bottom::spectral_3d_volume_batch(bc.a.data(), bc.na, bc.b.data(), bc.nb, bc.c.data(), bc.nc, bc.n_out,
                                                frequency, sound_speed, p, sa, sig_sl, sh, small_scale_kh, slope_nodes,
                                                out.data());
        }
        return to_array(std::move(out), bc.shape);
      },
      py::arg("ti"), py::arg("ts"), py::arg("frequency"), py::arg("sound_speed") = 1500.0,
      py::arg("phi") = kPiBind, py::arg("rho") = 1.9, py::arg("nu") = 1.1, py::arg("delta") = 0.0147,
      py::arg("w3") = 0.0, py::arg("gamma3") = 3.0, py::arg("mu") = 0.0, py::arg("rho_rk") = -1.0,
      py::arg("anisotropy_z") = 1.0, py::arg("cutoff_k0") = 0.0, py::arg("slope_average") = py::none(),
      py::arg("sigma_sL") = py::none(), py::arg("w2") = 2.0e-5, py::arg("gamma2") = 3.25,
      py::arg("small_scale_kh") = 0.5, py::arg("slope_nodes") = 12, py::arg("shadowing") = "wagner",
      "J&R (2007) 3-D anisotropic/correlated spectral sediment volume scattering strength in C++20.");

  m.def(
      "sim_chapman_harris_db",
      [](const ArrD& grazing, double wind_speed, double frequency) {
        const std::vector<py::ssize_t> shape(grazing.shape(), grazing.shape() + grazing.ndim());
        std::vector<double> out(static_cast<std::size_t>(grazing.size()));
        {
          py::gil_scoped_release release;
          for (py::ssize_t i = 0; i < grazing.size(); ++i) {
            out[static_cast<std::size_t>(i)] =
                sim::surface::chapman_harris_db(grazing.data()[i], wind_speed, frequency);
          }
        }
        return to_array(std::move(out), shape);
      },
      py::arg("grazing"), py::arg("wind_speed"), py::arg("frequency"),
      "Chapman & Harris (1962) sea-surface backscattering strength in dB in C++20.");

  m.def(
      "sim_kraus_surface_db",
      [](const ArrD& grazing, double wind_speed, double frequency) {
        const std::vector<py::ssize_t> shape(grazing.shape(), grazing.shape() + grazing.ndim());
        std::vector<double> out(static_cast<std::size_t>(grazing.size()));
        {
          py::gil_scoped_release release;
          for (py::ssize_t i = 0; i < grazing.size(); ++i) {
            out[static_cast<std::size_t>(i)] =
                sim::surface::kraus_surface_db(grazing.data()[i], wind_speed, frequency);
          }
        }
        return to_array(std::move(out), shape);
      },
      py::arg("grazing"), py::arg("wind_speed"), py::arg("frequency"),
      "Kraus empirical sea-surface backscattering strength in dB in C++20.");

  m.def(
      "sim_searay_bottom_db",
      [parse_bottom_type_num](const ArrD& grazing, double frequency, const py::object& bottom_type) {
        const double bt = parse_bottom_type_num(bottom_type);
        const std::vector<py::ssize_t> shape(grazing.shape(), grazing.shape() + grazing.ndim());
        std::vector<double> out(static_cast<std::size_t>(grazing.size()));
        {
          py::gil_scoped_release release;
          for (py::ssize_t i = 0; i < grazing.size(); ++i) {
            out[static_cast<std::size_t>(i)] = sim::surface::searay_bottom_db(grazing.data()[i], frequency, bt);
          }
        }
        return to_array(std::move(out), shape);
      },
      py::arg("grazing"), py::arg("frequency"), py::arg("bottom_type"),
      "Empirical bottom backscattering strength in dB by bottom type (1..4 or mud/sand/gravel/rock) in C++20.");

  m.def("sim_bubble_layer_optical_depth", &sim::surface::bubble_layer_optical_depth, py::arg("wind_speed"),
        py::arg("frequency"), py::arg("sound_speed") = 1500.0, py::arg("extinction") = "dahl_1997",
        "One-way vertical bubble-layer optical depth beta_I in C++20.");

  m.def(
      "sim_bubble_loss_db",
      [](const ArrD& grazing, double wind_speed, double frequency, double sound_speed, const std::string& model) {
        const std::vector<py::ssize_t> shape(grazing.shape(), grazing.shape() + grazing.ndim());
        std::vector<double> out(static_cast<std::size_t>(grazing.size()));
        {
          py::gil_scoped_release release;
          sim::surface::bubble_loss_db_batch(grazing.data(), grazing.size(), wind_speed, frequency, sound_speed, model,
                                             out.data());
        }
        return to_array(std::move(out), shape);
      },
      py::arg("grazing"), py::arg("wind_speed"), py::arg("frequency"), py::arg("sound_speed") = 1500.0,
      py::arg("model") = "hall_novarini",
      "Two-way surface-bounce bubble loss in dB in C++20 (hall_novarini, apl_1994, dahl_1997, hall_novarini_layer, hall_novarini_screened).");

  m.def(
      "sim_surface_strength",
      [broadcast3, opt_str, parse_bottom_type_num, kPiBind](
          const py::object& ti, const py::object& ts, double wind_speed, double frequency, double sound_speed,
          const py::object& phi, const std::string& model, const py::object& extinction,
          const std::string& bistatic_rule, const py::object& cap, bool facet_attenuation, bool subtract_coherent,
          double whitecap_onset_m_s, const py::object& bottom_type) {
        const Broadcast3 bc = broadcast3(ti, ts, phi);
        const std::string ext =
            extinction.is_none() ? ((model == "dahl_1999_bistatic" || model == "bragg_capillary") ? "none" : "")
                                 : extinction.cast<std::string>();
        const std::string cap_s = opt_str(cap, "");
        const double bt = bottom_type.is_none() ? 2.0 : parse_bottom_type_num(bottom_type);
        std::vector<double> out(static_cast<std::size_t>(bc.n_out));
        {
          py::gil_scoped_release release;
          sim::surface::surface_strength_batch(bc.a.data(), bc.na, bc.b.data(), bc.nb, bc.c.data(), bc.nc, bc.n_out,
                                               wind_speed, frequency, sound_speed, model, ext, bistatic_rule, cap_s,
                                               facet_attenuation, subtract_coherent, whitecap_onset_m_s, bt, out.data());
        }
        return to_array(std::move(out), bc.shape);
      },
      py::arg("ti"), py::arg("ts"), py::arg("wind_speed"), py::arg("frequency"), py::arg("sound_speed") = 1500.0,
      py::arg("phi") = kPiBind, py::arg("model") = "chapman_harris", py::arg("extinction") = "",
      py::arg("bistatic_rule") = "geometric_mean", py::arg("cap") = py::none(), py::arg("facet_attenuation") = true,
      py::arg("subtract_coherent") = false, py::arg("whitecap_onset_m_s") = 3.5, py::arg("bottom_type") = 2.0,
      "Unified C++20 sea-surface (and searay_bottom) bistatic scattering strength.");

  m.def(
      "sim_timespread_params",
      [broadcast3](const py::object& grazing, double wind_speed, double frequency, double sound_speed,
                   const py::object& t1, const py::object& t2, double source_depth, double point_depth,
                   const py::object& sigma_h, const std::string& slope_law, const std::string& decay_model,
                   bool use_two_scale) {
        const Broadcast3 bc = broadcast3(grazing, t1, t2);
        const double h_eff = sigma_h.is_none() ? sim::timespread::rms_wave_height(wind_speed) : sigma_h.cast<double>();
        const double mss_dahl = sim::timespread::dahl_1996_slope_variance(wind_speed);
        const double mss_cm = sim::timespread::cox_munk_slope_variance(wind_speed);
        double mss_base = 0.0;
        if (slope_law == "large_scale") {
          mss_base = mss_dahl;
        } else if (slope_law == "cox_munk_total") {
          mss_base = mss_cm;
        } else {
          throw std::invalid_argument("unknown slope_law '" + slope_law + "'");
        }
        const double v_vert = sim::timespread::rms_surface_vertical_speed(wind_speed);

        const auto n = static_cast<std::size_t>(bc.n_out);
        std::vector<double> w_two(n), mss_two(n), coh_refl(n), decay_t(n), coh_h(n), coh_v(n);
        {
          py::gil_scoped_release release;
          for (std::int64_t i = 0; i < bc.n_out; ++i) {
            const double g = bc.a.data()[bc.na == 1 ? 0 : i];
            const double tau1 = bc.b.data()[bc.nb == 1 ? 0 : i];
            const double tau2 = bc.c.data()[bc.nc == 1 ? 0 : i];
            const auto iu = static_cast<std::size_t>(i);
            w_two[iu] = sim::timespread::surface_two_scale_weight(g);
            mss_two[iu] = sim::timespread::two_scale_slope_variance(wind_speed, g, slope_law);
            coh_refl[iu] = sim::timespread::coherent_reflection_factor(frequency, sound_speed, h_eff, g);
            const double mss_decay = use_two_scale ? mss_two[iu] : mss_base;
            decay_t[iu] = sim::timespread::spread_decay_time(tau1, tau2, mss_decay, g, decay_model);
            const auto [lh, lv] =
                sim::timespread::dahl_coherence_length(frequency, sound_speed, g, mss_base, source_depth, point_depth);
            coh_h[iu] = lh;
            coh_v[iu] = lv;
          }
        }
        py::dict d;
        d["dahl_1996_mss"] = mss_dahl;
        d["cox_munk_mss"] = mss_cm;
        d["rms_height"] = h_eff;
        d["rms_vertical_speed"] = v_vert;
        d["two_scale_weight"] = to_array(std::move(w_two), bc.shape);
        d["two_scale_mss"] = to_array(std::move(mss_two), bc.shape);
        d["coherent_reflection"] = to_array(std::move(coh_refl), bc.shape);
        d["decay_time"] = to_array(std::move(decay_t), bc.shape);
        d["coherence_horiz"] = to_array(std::move(coh_h), bc.shape);
        d["coherence_vert"] = to_array(std::move(coh_v), bc.shape);
        return d;
      },
      py::arg("grazing"), py::arg("wind_speed"), py::arg("frequency"), py::arg("sound_speed") = 1500.0,
      py::arg("t1") = 1.0, py::arg("t2") = 1.0, py::arg("source_depth") = 20.0, py::arg("point_depth") = 50.0,
      py::arg("sigma_h") = py::none(), py::arg("slope_law") = "large_scale", py::arg("decay_model") = "facet",
      py::arg("use_two_scale") = false,
      "Rough-surface forward time-spread parameters (Dahl 1996/2004, two-scale wing, coherent factor, decay time) in C++20.");

  m.def(
      "sim_build_reverb_power",
      [parse_fluid_layers, parse_bottom_type_num, kPiBind](
          const ArrD& r, const ArrD& dA, const ArrD& out_delay, const ArrC& out_amplitude, const ArrD& out_grazing,
          const ArrB& out_valid, const ArrD& in_delay, const ArrC& in_amplitude, const ArrD& in_grazing,
          const ArrB& in_valid, const py::object& phi_obj, const std::string& law_kind, const py::dict& law_params,
          double alpha_np_per_m, double t_start, double dt, std::int64_t n_bins, const py::object& out_gain_obj,
          const py::object& in_gain_obj, bool linear_binning, std::int64_t n_sectors_hint,
          bool return_dict) -> py::object {
        if (r.ndim() != 1) throw std::invalid_argument("r must be 1-D [nr]");
        const std::int64_t nr = r.shape(0);

        std::int64_t n_sectors = n_sectors_hint > 0 ? n_sectors_hint : 0;
        bool dA_per_sector = false;
        if (dA.ndim() == 1) {
          if (dA.shape(0) != nr) throw std::invalid_argument("1-D dA must have length nr");
        } else if (dA.ndim() == 2) {
          if (dA.shape(1) != nr) throw std::invalid_argument("2-D dA must have shape [n_sectors, nr]");
          dA_per_sector = true;
          n_sectors = n_sectors > 0 ? n_sectors : dA.shape(0);
          if (dA.shape(0) != n_sectors) throw std::invalid_argument("dA n_sectors mismatch");
        } else {
          throw std::invalid_argument("dA must have shape [nr] or [n_sectors, nr]");
        }

        const auto make_leg = [&](const ArrD& delay, const ArrC& amp, const ArrD& graze, const ArrB& valid,
                                  const py::object& gain_obj, ArrD& gain_hold,
                                  const char* name) -> sim::ReverbEigenrayLegView {
          sim::ReverbEigenrayLegView leg;
          if (delay.ndim() == 2) {
            if (delay.shape(0) != nr) throw std::invalid_argument(std::string(name) + " 2-D arrays must be [nr, k]");
            leg.per_sector = false;
            leg.n_rays = delay.shape(1);
          } else if (delay.ndim() == 3) {
            if (delay.shape(1) != nr) {
              throw std::invalid_argument(std::string(name) + " 3-D arrays must be [n_sectors, nr, k]");
            }
            leg.per_sector = true;
            leg.n_rays = delay.shape(2);
            n_sectors = n_sectors > 0 ? n_sectors : delay.shape(0);
            if (delay.shape(0) != n_sectors) throw std::invalid_argument(std::string(name) + " n_sectors mismatch");
          } else {
            throw std::invalid_argument(std::string(name) + " arrays must be 2-D or 3-D");
          }
          const auto same_shape = [&](const py::array& a) {
            if (a.ndim() != delay.ndim()) return false;
            for (py::ssize_t ax = 0; ax < delay.ndim(); ++ax) {
              if (a.shape(ax) != delay.shape(ax)) return false;
            }
            return true;
          };
          if (!same_shape(amp) || !same_shape(graze) || !same_shape(valid)) {
            throw std::invalid_argument(std::string(name) + " delay, amplitude, grazing, valid must share shape");
          }
          leg.delay = delay.data();
          leg.amplitude = amp.data();
          leg.grazing = graze.data();
          leg.valid = reinterpret_cast<const std::uint8_t*>(valid.data());
          if (!gain_obj.is_none()) {
            gain_hold = ArrD::ensure(gain_obj);
            if (!gain_hold) throw std::invalid_argument(std::string(name) + " gain must be float array");
            if (gain_hold.ndim() == 2) {
              if (gain_hold.shape(0) != nr || gain_hold.shape(1) != leg.n_rays) {
                throw std::invalid_argument(std::string(name) + " 2-D gain must have shape [nr, k]");
              }
              leg.gain_per_sector = false;
            } else if (gain_hold.ndim() == 3) {
              n_sectors = n_sectors > 0 ? n_sectors : gain_hold.shape(0);
              if (gain_hold.shape(0) != n_sectors || gain_hold.shape(1) != nr || gain_hold.shape(2) != leg.n_rays) {
                throw std::invalid_argument(std::string(name) + " 3-D gain must have shape [n_sectors, nr, k]");
              }
              leg.gain_per_sector = true;
            } else {
              throw std::invalid_argument(std::string(name) + " gain must be 2-D or 3-D");
            }
            leg.gain = gain_hold.data();
          }
          return leg;
        };

        ArrD out_gain_hold, in_gain_hold;
        const sim::ReverbEigenrayLegView out_leg =
            make_leg(out_delay, out_amplitude, out_grazing, out_valid, out_gain_obj, out_gain_hold, "outbound");
        const sim::ReverbEigenrayLegView in_leg =
            make_leg(in_delay, in_amplitude, in_grazing, in_valid, in_gain_obj, in_gain_hold, "inbound");

        double phi_scalar = kPiBind;
        ArrD phi_arr;
        const double* phi_ptr = &phi_scalar;
        std::int64_t n_phi = 1;
        if (!phi_obj.is_none()) {
          phi_arr = ArrD::ensure(phi_obj);
          if (!phi_arr) throw std::invalid_argument("phi must be numeric scalar or array");
          if (phi_arr.ndim() == 0 || (phi_arr.ndim() == 1 && phi_arr.shape(0) == 1)) {
            phi_scalar = phi_arr.data()[0];
            phi_ptr = &phi_scalar;
            n_phi = 1;
          } else if (phi_arr.ndim() == 1) {
            if (phi_arr.shape(0) != nr) throw std::invalid_argument("1-D phi must have length nr");
            phi_ptr = phi_arr.data();
            n_phi = nr;
          } else if (phi_arr.ndim() == 2) {
            if (phi_arr.shape(1) != nr) throw std::invalid_argument("2-D phi must have shape [n_sectors, nr]");
            n_sectors = n_sectors > 0 ? n_sectors : phi_arr.shape(0);
            if (phi_arr.shape(0) != n_sectors) throw std::invalid_argument("phi n_sectors mismatch");
            phi_ptr = phi_arr.data();
            n_phi = n_sectors * nr;
          } else {
            throw std::invalid_argument("phi must be scalar, [nr], or [n_sectors, nr]");
          }
        }
        if (n_sectors <= 0) n_sectors = 1;

        const auto dget_d = [&](const char* key, double def_v) {
          return (law_params.contains(key) && !law_params[key].is_none()) ? law_params[key].cast<double>() : def_v;
        };
        const auto dget_s = [&](const char* key, const std::string& def_v) {
          return (law_params.contains(key) && !law_params[key].is_none()) ? law_params[key].cast<std::string>() : def_v;
        };
        const auto dget_b = [&](const char* key, bool def_v) {
          return (law_params.contains(key) && !law_params[key].is_none()) ? law_params[key].cast<bool>() : def_v;
        };

        sim::ScatteringLawConfig law;
        if (law_kind == "bottom") {
          sim::BottomLawConfig bcfg;
          bcfg.frequency_hz = dget_d("frequency", dget_d("frequency_hz", 30.0e3));
          bcfg.sound_speed = dget_d("sound_speed", 1500.0);
          bcfg.roughness_model = dget_s("roughness_model", "small_slope");
          bcfg.volume_model = dget_s("volume_model", "");
          bcfg.shadowing = dget_s("shadowing", "");
          bcfg.slope_average = dget_s("slope_average", "");
          bcfg.small_scale_kh = dget_d("small_scale_kh", 0.5);
          bcfg.sediment.rho = dget_d("rho", 1.9);
          bcfg.sediment.nu = dget_d("nu", 1.1);
          bcfg.sediment.delta = dget_d("delta", 0.0147);
          bcfg.sediment.w2 = dget_d("w2", 2.0e-5);
          bcfg.sediment.gamma2 = dget_d("gamma2", 3.25);
          bcfg.sediment.sigma2 = dget_d("sigma2", 0.002);
          bcfg.sediment.mu_db = dget_d("mu_db", -29.0);
          bcfg.sediment.w3 = dget_d("w3", 0.0);
          bcfg.sediment.gamma3 = dget_d("gamma3", 3.0);
          bcfg.sediment.mu = dget_d("mu", 0.0);
          bcfg.sediment.rho_rk = dget_d("rho_rk", -1.0);
          bcfg.sediment.anisotropy_z = dget_d("anisotropy_z", 1.0);
          bcfg.sediment.cutoff_k0 = dget_d("cutoff_k0", 0.0);
          if (law_params.contains("layers")) {
            parse_fluid_layers(law_params["layers"].cast<py::object>(), bcfg.sound_speed, bcfg.sediment.layers,
                               bcfg.sediment.layer_sigma2);
          }
          law = std::move(bcfg);
        } else if (law_kind == "surface") {
          sim::SurfaceLawConfig scfg;
          scfg.model = dget_s("model", "chapman_harris");
          scfg.wind_speed_m_s = dget_d("wind_speed", dget_d("wind_speed_m_s", 5.0));
          scfg.frequency_hz = dget_d("frequency", dget_d("frequency_hz", 30.0e3));
          scfg.sound_speed = dget_d("sound_speed", 1500.0);
          if (law_params.contains("extinction") && law_params["extinction"].is_none()) {
            scfg.extinction = "none";
          } else {
            scfg.extinction = dget_s("extinction", "");
          }
          scfg.bistatic_rule = dget_s("bistatic_rule", "geometric_mean");
          scfg.cap = dget_s("cap", "");
          scfg.facet_attenuation = dget_b("facet_attenuation", true);
          scfg.subtract_coherent = dget_b("subtract_coherent", false);
          scfg.whitecap_onset_m_s = dget_d("whitecap_onset_m_s", 3.5);
          if (law_params.contains("bottom_type") && !law_params["bottom_type"].is_none()) {
            scfg.bottom_type = parse_bottom_type_num(law_params["bottom_type"].cast<py::object>());
          }
          law = std::move(scfg);
        } else {
          throw std::invalid_argument("law_kind must be 'bottom' or 'surface'");
        }

        sim::ReverbPowerTable tbl;
        {
          py::gil_scoped_release release;
          tbl = sim::build_reverb_power(n_sectors, nr, r.data(), dA.data(), dA_per_sector, out_leg, in_leg, phi_ptr,
                                        n_phi, law, alpha_np_per_m, t_start, dt, n_bins, linear_binning);
        }
        const std::vector<py::ssize_t> pshape{static_cast<py::ssize_t>(tbl.n_sectors),
                                              static_cast<py::ssize_t>(tbl.n_bins)};
        if (!return_dict) return to_array(std::move(tbl.power), pshape);
        py::dict res;
        res["coarse"] = to_array(std::move(tbl.coarse), {static_cast<py::ssize_t>(tbl.n_bins)});
        res["power"] = to_array(std::move(tbl.power), pshape);
        res["density"] = to_array(std::move(tbl.density), pshape);
        res["power_f32"] = to_array(std::move(tbl.power_f32), pshape);
        return std::move(res);
      },
      py::arg("r"), py::arg("dA"), py::arg("out_delay"), py::arg("out_amplitude"), py::arg("out_grazing"),
      py::arg("out_valid"), py::arg("in_delay"), py::arg("in_amplitude"), py::arg("in_grazing"), py::arg("in_valid"),
      py::arg("phi") = kPiBind, py::arg("law_kind") = "bottom", py::arg("law_params") = py::dict(),
      py::arg("alpha_np_per_m") = 0.0, py::arg("t_start") = 0.0, py::arg("dt") = 1.0e-3, py::arg("n_bins") = 1,
      py::arg("out_gain") = py::none(), py::arg("in_gain") = py::none(), py::arg("linear_binning") = false,
      py::arg("n_sectors") = 0, py::arg("return_dict") = false,
      "Standalone multi-threaded C++20 ReverbPower table builder: returns [n_sectors, n_bins] power (or dict).");
  m.attr("SIM_ACOUSTIC_LAWS") = true;

  // --- sonar-zbnm (SIM-7): the opt-in lateral head wave of the image-source tier; a separate block. ---
  m.def(
      "sim_head_wave_eigenrays",
      [](const Vec3d& source, const ArrD& points, double sound_speed, double bottom_z, const py::object& bottom,
         double frequency, double validity, bool legacy_phase) {
        require_points(points, "points");
        const sim::FluidBottom b = fluid_bottom(bottom, legacy_phase);
        sim::EigenraySet e;
        {
          py::gil_scoped_release release;
          e = sim::head_wave_eigenrays(sound_speed, bottom_z, b, frequency, validity, source,
                                       points.data(), points.shape(0));
        }
        return set_dict(std::move(e));
      },
      py::arg("source"), py::arg("points"), py::arg("sound_speed"), py::arg("bottom_z"), py::arg("bottom"),
      py::arg("frequency"), py::arg("validity"), py::arg("legacy_phase") = false,
      "The lateral head wave of a fast fluid bottom (propagation.head_wave_eigenrays): one ray per point.");
}
