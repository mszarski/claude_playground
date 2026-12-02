#pragma once
// The flat-interface pressure reflection coefficient of an elastic half-space (rock), shared by the simulator
// (libs/sim paths.cpp `rayleigh_reflection`) and the live chain (libs/live raytrace.cpp `rayleigh_reflection`, which
// coverage, multipath_depth and multipath_rays call): one implementation, so the two give the same bits.
//
// Jackson and Richardson (2007) (9.34)-(9.40) with (9.23) (docs/references/jackson_richardson_2007/03 Sec. 2.3;
// docs/PHYSICS_NOTES.md Sec. 6.5), multiplied through by the two vertical wavenumbers so that no critical angle
// divides by zero: with m = rho_b / rho_w, n = c_w / c_p (complex with the loss), n_t = c_w / c_t, the decaying roots
// p = sqrt(n^2 - cos^2 g), s = sqrt(n_t^2 - cos^2 g), and C = cos 2theta_t = 2 cos^2 g / n_t^2 - 1,
//     R = (m sin g (C^2 s + (1 - C^2) p) - p s) / (m sin g (C^2 s + (1 - C^2) p) + p s).
// Attenuations are in dB per wavelength, entering as imaginary parts of the speeds (the conversion is ours).
// A fluid (shear speed 0) is not this function's: each caller keeps its own fluid expression, unchanged.
// No CUDA twin: no kernel evaluates a bottom reflection (the coefficient is per ray or per image, on the host).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace sonar {

/// Complex quotient by Smith's method with a reciprocal, the operation order NumPy uses, so that amplitudes agree
/// with the Python models (python/gpusonar/sim/propagation.py) to the last bits.
inline std::complex<double> smith_divide(std::complex<double> a, std::complex<double> b) {
  if (std::abs(b.real()) >= std::abs(b.imag())) {
    const double rat = b.imag() / b.real();
    const double scl = 1.0 / (b.real() + b.imag() * rat);
    return {(a.real() + a.imag() * rat) * scl, (a.imag() - a.real() * rat) * scl};
  }
  const double rat = b.real() / b.imag();
  const double scl = 1.0 / (b.imag() + b.real() * rat);
  return {(a.real() * rat + a.imag()) * scl, (a.imag() * rat - a.real()) * scl};
}

/// R of an elastic half-space at a grazing angle (rad). `speed` m/s, `density_ratio` rho_b / rho_w, `attenuation`
/// dB per wavelength of the compressional wave; `shear_speed` m/s (> 0), `shear_attenuation` dB per wavelength.
/// Default (`legacy_exp_minus_iwt == false`, D-272): conjugated from Jackson & Richardson's exp(-i omega t) into the
/// suite's exp(+i omega t) time convention (where travel delay tau carries exp(-i omega tau)); `true` returns J&R's
/// exp(-i omega t) sign (legacy D-36).
inline std::complex<double> elastic_reflection(double grazing, double c_water, double speed, double density_ratio, double attenuation, double shear_speed,
                                               double shear_attenuation, bool legacy_exp_minus_iwt = false) {
  using cd = std::complex<double>;
  constexpr double kPi = 3.14159265358979323846;
  const double delta = attenuation / (40.0 * kPi * std::log10(std::exp(1.0)));  // loss tangent
  const cd c_b = speed / cd{1.0, delta};
  const cd n = c_water / c_b;
  const double cg = std::cos(grazing);
  cd root = std::sqrt(n * n - cg * cg + cd{0.0, 0.0});
  if (root.imag() < 0.0) root = -root;  // decaying branch in J&R's exp(-i omega t)
  const double ms = density_ratio * std::sin(grazing);
  const double delta_t = shear_attenuation / (40.0 * kPi * std::log10(std::exp(1.0)));
  const cd n_t = c_water * cd{1.0, delta_t} / shear_speed;
  cd s = std::sqrt(n_t * n_t - cg * cg + cd{0.0, 0.0});
  if (s.imag() < 0.0) s = -s;
  const cd cos2t = 2.0 * cg * cg / (n_t * n_t) - 1.0;
  const cd num = ms * (cos2t * cos2t * s + (1.0 - cos2t * cos2t) * root);
  const cd r = smith_divide(num - root * s, num + root * s);
  return legacy_exp_minus_iwt ? r : std::conj(r);
}

/// One homogeneous fluid sediment layer in an N-layer stack between water and the underlying half-space.
struct FluidLayer {
  double thickness_m = 0.0;     ///< layer thickness d_j >= 0 (m)
  double speed = 0.0;           ///< compressional phase speed c_j > 0 (m/s)
  double density_ratio = 1.0;   ///< rho_j / rho_water > 0
  double attenuation = 0.0;     ///< compressional attenuation >= 0 (dB per wavelength)
};

/// Plane-wave pressure reflection coefficient across N fluid sediment layers (`layers[0]` topmost at the seabed,
/// `layers[n_layers - 1]` resting on the basement half-space) at frequency `freq_hz` (Hz) and `grazing` angle (rad),
/// terminated by either a fluid half-space (`shear_speed == 0`, J&R 8.49-8.53 `confirmed`) or an elastic half-space
/// (`shear_speed > 0`, J&R 9.34-9.40 `confirmed`).
///
/// Exact recursive input-impedance / Airy formulation (Olson & Jackson 2020, arXiv:2009.12420 `confirmed`;
/// Brekhovskikh & Lysanov 2003, Sec. 2.4 `via secondary`) written in non-singular homogeneous pair form Z_in = U / W
/// (`ours`) with bounded decaying exponentials E_j = exp(2 i k_w p_j d_j) (|E_j| <= 1 since Im(p_j) >= 0 in
/// exp(-i omega t)). Conjugated into the suite's exp(+i omega t) convention unless `legacy_exp_minus_iwt` is true
/// (TR 0702 Sec. 4.1 `confirmed`, D-272).
inline std::complex<double> layered_reflection(double grazing, double freq_hz, double c_water, const FluidLayer* layers,
                                               std::size_t n_layers, double speed, double density_ratio,
                                               double attenuation, double shear_speed = 0.0,
                                               double shear_attenuation = 0.0, bool legacy_exp_minus_iwt = false) {
  using cd = std::complex<double>;
  constexpr double kPi = 3.14159265358979323846;
  if (!(c_water > 0.0) || !std::isfinite(c_water)) throw std::invalid_argument("layered_reflection: c_water must be > 0");
  if (!(freq_hz > 0.0) || !std::isfinite(freq_hz)) throw std::invalid_argument("layered_reflection: freq_hz must be > 0");
  if (!(speed > 0.0) || !std::isfinite(speed) || !(density_ratio > 0.0) || !std::isfinite(density_ratio) ||
      !(attenuation >= 0.0) || !std::isfinite(attenuation) || !(shear_speed >= 0.0) || !std::isfinite(shear_speed) ||
      !(shear_attenuation >= 0.0) || !std::isfinite(shear_attenuation)) {
    throw std::invalid_argument("layered_reflection: invalid half-space parameters");
  }
  const double db_fac = 40.0 * kPi * std::log10(std::exp(1.0));
  const double cg = std::cos(grazing);
  const double sg = std::sin(grazing);
  const double delta = attenuation / db_fac;
  const cd n = (c_water / speed) * cd{1.0, delta};
  cd p = std::sqrt(n * n - cg * cg + cd{0.0, 0.0});
  if (p.imag() < 0.0) p = -p;

  cd U, W;
  if (shear_speed == 0.0) {
    U = cd{density_ratio, 0.0};
    W = p;
  } else {
    const double delta_t = shear_attenuation / db_fac;
    const cd n_t = (c_water / shear_speed) * cd{1.0, delta_t};
    cd s = std::sqrt(n_t * n_t - cg * cg + cd{0.0, 0.0});
    if (s.imag() < 0.0) s = -s;
    const cd cos2t = smith_divide(cd{2.0 * cg * cg, 0.0}, n_t * n_t) - cd{1.0, 0.0};
    const cd c2t_sq = cos2t * cos2t;
    U = density_ratio * (c2t_sq * s + (cd{1.0, 0.0} - c2t_sq) * p);
    W = p * s;
  }

  const double k_w = 2.0 * kPi * freq_hz / c_water;
  for (std::size_t idx = n_layers; idx > 0; --idx) {
    const FluidLayer& lyr = layers[idx - 1];
    if (!(lyr.thickness_m >= 0.0) || !std::isfinite(lyr.thickness_m) || !(lyr.speed > 0.0) ||
        !std::isfinite(lyr.speed) || !(lyr.density_ratio > 0.0) || !std::isfinite(lyr.density_ratio) ||
        !(lyr.attenuation >= 0.0) || !std::isfinite(lyr.attenuation)) {
      throw std::invalid_argument("layered_reflection: invalid fluid layer parameters");
    }
    if (lyr.thickness_m == 0.0) continue;
    const double del_j = lyr.attenuation / db_fac;
    const cd n_j = (c_water / lyr.speed) * cd{1.0, del_j};
    cd p_j = std::sqrt(n_j * n_j - cg * cg + cd{0.0, 0.0});
    if (p_j.imag() < 0.0) p_j = -p_j;
    const cd phi = (k_w * lyr.thickness_m) * p_j;
    const cd E = std::exp(cd{-2.0 * phi.imag(), 2.0 * phi.real()});
    const cd one_plus_E = cd{1.0, 0.0} + E;
    const cd one_minus_E = cd{1.0, 0.0} - E;
    cd q_over_p;
    if (std::abs(phi) < 1e-6) {
      const cd i_phi{-phi.imag(), phi.real()};
      q_over_p = (k_w * lyr.thickness_m) * (cd{0.0, -2.0} * (cd{1.0, 0.0} + i_phi - (2.0 / 3.0) * (phi * phi)));
    } else {
      q_over_p = smith_divide(one_minus_E, p_j);
    }
    const cd U_next = U * one_plus_E + (lyr.density_ratio * W) * q_over_p;
    const cd W_next = W * one_plus_E + (p_j / lyr.density_ratio) * (U * one_minus_E);
    const double scale = std::max(std::abs(U_next), std::abs(W_next));
    if (scale > 0.0) {
      U = U_next / scale;
      W = W_next / scale;
    } else {
      U = U_next;
      W = W_next;
    }
  }

  const cd us = U * sg;
  const cd r = smith_divide(us - W, us + W);
  return legacy_exp_minus_iwt ? r : std::conj(r);
}

inline std::complex<double> layered_reflection(double grazing, double freq_hz, double c_water,
                                               const std::vector<FluidLayer>& layers, double speed,
                                               double density_ratio, double attenuation, double shear_speed = 0.0,
                                               double shear_attenuation = 0.0, bool legacy_exp_minus_iwt = false) {
  return layered_reflection(grazing, freq_hz, c_water, layers.data(), layers.size(), speed, density_ratio, attenuation,
                            shear_speed, shear_attenuation, legacy_exp_minus_iwt);
}

}  // namespace sonar
