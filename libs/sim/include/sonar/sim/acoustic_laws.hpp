// C++20 coarse seafloor, sea-surface, and rough-surface forward time-spread acoustic laws plus
// standalone multi-threaded `ReverbPower` table builder (`RTSIM-5` / `sonar-wn94`, `SIM-CPP-LAWS`).
//
// Exact C++20 counterparts of:
//   - python/gpusonar/sim/bottom.py     (Jackson & Richardson 2007 Ch. 8, 9, 13, 14, App. D, M `confirmed`;
//                                        Williams & Jackson 1998 `confirmed`; Mourad & Jackson 1989 `confirmed`;
//                                        Wagner 1967 `confirmed`; combined/bistatic Wagner halves `ours`)
//   - python/gpusonar/sim/surface.py    (Chapman & Harris 1962 `via secondary` McDaniel 1993; Kraus `via secondary`
//                                        Morency & Stilwell 2022; Hall-Novarini `via secondary` Nennouche et al. 2026
//                                        & Beelen et al. 2024; APL 1994 bubble loss `via secondary` arlpy /
//                                        UnderwaterAcoustics.jl; Dahl et al. 1997 `confirmed`; Dahl 1999 `confirmed`;
//                                        McDaniel 1993 Bragg-capillary + whitecap-onset ultrasonic composite `ours`)
//   - python/gpusonar/sim/timespread.py (Dahl 1996 eq. A7 `confirmed`; Dahl 2004 eqs. 7-9 `confirmed`; Eckart
//                                        coherent reflection `confirmed`; facet & two-scale decay `ours`)
//   - python/gpusonar/sim/reverb.py     (scattering-function `ReverbPower` table binning feeding `ReverbBatched<Exec>`)
//
// Host C++20 only (feeds existing `reverb_accumulate` / `reverb_series` across Host, CUDA, and Metal).
#pragma once

#include <complex>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "sonar/core/platform.hpp"
#include "sonar/core/reflection.hpp"
#include "sonar/sim/reverb.hpp"

namespace sonar::sim {

namespace bottom {

/// Dimensionless geoacoustic, interface-roughness, 3-D volume-heterogeneity, and optional stratified-layer
/// parameters of a seafloor scattering law (matching `python/gpusonar/sim/bottom.py`).
struct SedimentLawParams {
  double rho = 1.9;            ///< sediment density / water density (> 0)
  double nu = 1.1;             ///< sediment compressional speed / water speed (> 0)
  double delta = 0.0147;       ///< loss tangent Im(k2) / Re(k2) (>= 0)
  double w2 = 2.0e-5;          ///< 2-D roughness spectral strength, m^(4 - gamma2)
  double gamma2 = 3.25;        ///< 2-D roughness spectral exponent (2 < gamma2 < 4 for structure function)
  double sigma2 = 0.002;       ///< Stockhausen volume cross section / attenuation (dB/m)^-1 m^-1
  double w3 = 0.0;             ///< 3-D volume spectral strength, m^(3 - gamma3)
  double gamma3 = 3.0;         ///< 3-D volume spectral exponent (> 0)
  double mu = 0.0;             ///< compressibility-to-density fluctuation ratio (signed in WJ98; |mu| in spectral_3d)
  double rho_rk = -1.0;        ///< density-compressibility cross-correlation in [-1, 1] (J&R 14.13-14.19)
  double anisotropy_z = 1.0;   ///< vertical correlation anisotropy ratio (> 0, J&R 14.26-14.28)
  double cutoff_k0 = 0.0;      ///< outer-scale spectral cutoff wavenumber (rad/m, >= 0)
  double mu_db = -29.0;        ///< empirical Lambert parameter in dB (`DEFAULT_LAMBERT_MU_DB`, D-89)
  std::vector<FluidLayer> layers{};     ///< optional surficial fluid layers (`reflection.hpp`, topmost at index 0)
  std::vector<double> layer_sigma2{};   ///< optional per-layer Stockhausen `sigma2` (NaN or empty -> `sigma2`)
};

/// Empirical Lambert scattering strength `10^(mu_db / 10) * sin(ti) * sin(ts)`.
double lambert_strength(double ti, double ts, double mu_db = -29.0);

/// First-order perturbation roughness scattering cross section (`bottom.perturbation_strength`, J&R 13.9, 13.21-13.26).
double perturbation_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params);

/// `(Ch2, a)` of the power-law relief structure function `D(R) = Ch2 R^(2 a)`, `a = gamma2 / 2 - 1` (J&R D.11-D.13).
std::pair<double, double> structure_constant(double w2, double gamma2);

/// `(per_axis_rms_slope, cutoff_kc)` for the composite-roughness split `k * h_s = small_scale_kh` (J&R 13.72-13.77).
std::pair<double, double> large_scale_slope(double freq, double c, double w2, double gamma2,
                                            double small_scale_kh = 0.5);

/// Dimensionless Kirchhoff integral `F(b) = int_0^inf J0(x) x exp(-b x^(2a)) dx` for `0 < a < 1, b > 0`,
/// evaluated via rotated first-quadrant complex Hankel `H0^(1)` 8-point Gauss-Legendre contour quadrature +
/// mutex-cached cubic spline in `(log b, log F)` with analytic small-`b` and 3-term large-`b` asymptotics.
double kirchhoff_integral(double b, double a);

/// Tangent-plane Kirchhoff roughness scattering cross section (`bottom.kirchhoff_strength`, J&R 13.10, 13.12-13.17).
double kirchhoff_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params);

/// Lowest-order small-slope (`SSA`) roughness scattering cross section (`bottom.small_slope_strength`, J&R 13.11).
double small_slope_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params);

/// Wagner (1967) backscatter shadow factor `R(ti, sigma_s)` (`pi^(-1/2)` normalization, W67 eqs. 22, 49 `confirmed`).
/// `sigma_s` is the total (both-axes) rms slope (`sqrt(2) * per_axis_slope`). `cutoff < 0` disables cutoff.
double wagner_backscatter_shadowing(double ti, double sigma_s, double cutoff = -1.0);

/// Reciprocal bistatic Wagner shadow factor (`bottom.wagner_bistatic_shadowing`, `ours` from W67 eqs. 33, 35-36).
double wagner_bistatic_shadowing(double ti, double ts, double phi, double sigma_s);

/// Composite-roughness cross section (`bottom.composite_strength`, `"isotropic_2d"` or `"book_1d"` Gauss-Hermite).
double composite_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                          double small_scale_kh = 0.5, int slope_nodes = 12,
                          const std::string& shadowing = "wagner",
                          const std::string& slope_average = "isotropic_2d");

/// Large-scale-slope-averaged small-slope cross section (`bottom.combined_strength`, `ours`).
double combined_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                         double small_scale_kh = 0.5, int slope_nodes = 12,
                         const std::string& shadowing = "wagner",
                         const std::string& slope_average = "isotropic_2d");

/// Williams & Jackson (1998) eq. (10) smooth-minimum roughness join `(sigma_k^-2 + sigma_p^-2)^(-1/2)` (`confirmed`).
double williams_jackson_1998_roughness(double ti, double ts, double phi, double freq, double c,
                                       const SedimentLawParams& params);

/// Stockhausen / J&R (14.7)-(14.9) (and App. M M.36-M.47 when `params.layers` is non-empty) sediment volume strength.
double stockhausen_volume_strength(double ti, double ts, double freq, double c, const SedimentLawParams& params);

/// Williams & Jackson (1998) eqs. (20)-(22) 3-D Born power-law sediment volume scattering strength (`confirmed`).
double williams_jackson_1998_volume(double ti, double ts, double phi, double freq, double c,
                                    const SedimentLawParams& params);

/// J&R (2007) eqs. (14.8), (14.10), (14.13)-(14.19), (14.26)-(14.28) 3-D anisotropic/correlated spectral volume
/// scattering strength (`confirmed`), with optional `"book_1d"` or bisector `"isotropic_2d"` Gauss-Hermite slope
/// averaging (`sigma_sL < 0` derives per-axis rms slope from `large_scale_slope`, >= 0 uses explicit `sigma_sL`)
/// and Wagner bistatic shadowing.
double spectral_3d_volume(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                          const std::string& slope_avg_mode = "none", double sigma_sL = -1.0,
                          const std::string& shadowing = "wagner", double small_scale_kh = 0.5,
                          int slope_nodes = 12);

/// Unified seafloor scattering strength (roughness + volume).
/// Supports `roughness_model` in `{"lambert", "perturbation", "kirchhoff", "small_slope", "composite", "combined",
/// "williams_jackson_1998", "none"}` and `volume_model` in `{"", "none", "stockhausen", "williams_jackson_1998",
/// "spectral_3d"}` (`""` defaults to `"none"` for `"lambert"`, else `"stockhausen"`).
double bottom_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                       const std::string& roughness_model = "small_slope",
                       const std::string& volume_model = "", const std::string& shadowing = "",
                       const std::string& slope_average = "", double small_scale_kh = 0.5);

/// Vectorized batch evaluation of `bottom_strength` over broadcast `(ti, ts, phi)` arrays (`n_x` == 1 or `n_out`).
void bottom_strength_batch(const double* ti, std::int64_t n_ti, const double* ts, std::int64_t n_ts,
                           const double* phi, std::int64_t n_phi, std::int64_t n_out, double freq, double c,
                           const SedimentLawParams& params, const std::string& roughness_model,
                           const std::string& volume_model, const std::string& shadowing,
                           const std::string& slope_average, double small_scale_kh, double* out);

/// Vectorized batch evaluation of `spectral_3d_volume` over broadcast `(ti, ts, phi)` arrays.
void spectral_3d_volume_batch(const double* ti, std::int64_t n_ti, const double* ts, std::int64_t n_ts,
                              const double* phi, std::int64_t n_phi, std::int64_t n_out, double freq, double c,
                              const SedimentLawParams& params, const std::string& slope_avg_mode, double sigma_sL,
                              const std::string& shadowing, double small_scale_kh, int slope_nodes, double* out);

}  // namespace bottom

namespace surface {

/// Chapman & Harris (1962) sea-surface backscattering strength in dB (`via secondary` McDaniel 1993 eq. 27).
double chapman_harris_db(double grazing, double wind, double freq);

/// Kraus empirical high-frequency sea-surface backscattering strength in dB (`via secondary` arXiv:2210.06535).
double kraus_surface_db(double grazing, double wind, double freq);

/// Empirical bottom backscattering strength in dB by bottom type `1..4` (`1`=mud, `2`=sand, `3`=gravel, `4`=rock).
double searay_bottom_db(double grazing, double freq, double bottom_type);
double searay_bottom_db(double grazing, double freq, const std::string& bottom_type);

/// Opaque bubble-layer saturation level in dB (`surface.bubble_saturation_db`, Crowther 1980 / Dahl et al. 1997 eq. 18).
double bubble_saturation_db(double grazing, double freq);

/// Bistatic linear scattering strength of `"chapman_harris"` or `"kraus_surface"` (`"geometric_mean"` / `"mean_angle"`,
/// optional `cap = "bubble_saturation"`).
double empirical_surface_strength(double ti, double ts, const std::string& model, double wind, double freq,
                                  const std::string& bistatic_rule = "geometric_mean", const std::string& cap = "");

/// Bistatic linear scattering strength of `searay_bottom_db` (`"geometric_mean"` / `"mean_angle"`).
double searay_bottom_strength(double ti, double ts, double freq, double bottom_type,
                              const std::string& bistatic_rule = "geometric_mean");

/// Vertical one-way bubble-layer optical depth `beta_I` (nepers of intensity) for `"dahl_1997"`, `"apl_1994"`,
/// or `"hall_novarini"` (`surface.bubble_layer_optical_depth`).
double bubble_layer_optical_depth(double wind, double freq, double c = 1500.0,
                                  const std::string& extinction_model = "dahl_1997");

/// Two-way surface-bounce bubble loss in dB for `"hall_novarini"`, `"apl_1994"`, `"dahl_1997"`,
/// `"hall_novarini_layer"`, or `"hall_novarini_screened"`.
double bubble_loss_db(double grazing, double wind, double freq, double c = 1500.0,
                      const std::string& model = "hall_novarini");

/// Vectorized batch evaluation of `bubble_loss_db` (precomputes depth profile / integral once per call).
void bubble_loss_db_batch(const double* grazing, std::int64_t n, double wind, double freq, double c,
                          const std::string& model, double* out);

/// Bubble-layer + Cox-Munk wave-facet sea-surface scattering strength (`surface.bubble_layer_surface_strength`).
double bubble_layer_surface_strength(double ti, double ts, double wind, double freq, double c = 1500.0,
                                     const std::string& extinction = "dahl_1997", bool facet_attenuation = true,
                                     const std::string& bistatic_rule = "geometric_mean");

/// Dahl (1999) eqs. (11)-(13) asymmetric 3-D bistatic sea-surface scattering strength (`confirmed` bubble term +
/// Cox-Munk bistatic facets `ours`, optional reciprocal Wagner shadowing & coherent energy budget `subtract_coherent`).
double dahl_1999_bistatic_strength(double ti, double ts, double phi, double wind, double freq, double c = 1500.0,
                                   const std::string& extinction = "dahl_1997", bool subtract_coherent = false);

/// Two-scale tilted Bragg-capillary + Cox-Munk facet + whitecap-gated microbubble ultrasonic surface scattering law
/// (`surface.bragg_capillary_surface_strength`, `ours` composite from McDaniel 1993 & Dahl 1999).
double bragg_capillary_surface_strength(double ti, double ts, double phi, double wind, double freq, double c = 1500.0,
                                        const std::string& extinction = "hall_novarini",
                                        double whitecap_onset_m_s = 3.5);

/// Unified sea-surface (plus `searay_bottom`) scattering-strength dispatcher across `"chapman_harris"`,
/// `"kraus_surface"`, `"bubble_layer_surface"`, `"dahl_1999_bistatic"`, `"bragg_capillary"`, `"searay_bottom"`.
double surface_strength(double ti, double ts, double phi, double wind, double freq, double c = 1500.0,
                        const std::string& model = "chapman_harris", const std::string& extinction = "",
                        const std::string& bistatic_rule = "geometric_mean", const std::string& cap = "",
                        bool facet_attenuation = true, bool subtract_coherent = false,
                        double whitecap_onset_m_s = 3.5, double bottom_type = 2.0);

/// Vectorized batch evaluation of `surface_strength` (precomputes wind/frequency optical depth once per call).
void surface_strength_batch(const double* ti, std::int64_t n_ti, const double* ts, std::int64_t n_ts,
                            const double* phi, std::int64_t n_phi, std::int64_t n_out, double wind, double freq,
                            double c, const std::string& model, const std::string& extinction,
                            const std::string& bistatic_rule, const std::string& cap, bool facet_attenuation,
                            bool subtract_coherent, double whitecap_onset_m_s, double bottom_type, double* out);

}  // namespace surface

namespace timespread {

/// Pierson-Moskowitz fully developed sea rms wave displacement (m) (`acoustics.rms_wave_height`).
double rms_wave_height(double wind);

/// Pierson-Moskowitz rms vertical surface speed (m/s) (`acoustics.rms_surface_vertical_speed`).
double rms_surface_vertical_speed(double wind);

/// Total Cox & Munk (1954) clean-surface mean-square slope `0.003 + 0.00512 * max(wind, 0)` (`unconfirmed` total fit).
double cox_munk_slope_variance(double wind);

/// Dahl (1996) eq. (A7) long-wave mean-square slope `0.0046 * ln(2.1 * max(wind, 1.5)^2)` (`confirmed`, clamp `ours`).
double dahl_1996_slope_variance(double wind);

/// Smooth steep-angle (`> 12 deg`) mixing weight on the broad `3.2 * mss` roughness wing (`timespread.py`).
double surface_two_scale_weight(double grazing);

/// Effective two-scale mean-square slope `mss * ((1 - w_wing) + 3.2 * w_wing)` (`timespread.py`).
double two_scale_slope_variance(double wind, double grazing, const std::string& slope_law = "large_scale");

/// Eckart coherent amplitude reflection factor `exp(-0.5 * (2 * k * sigma_h * sin(grazing))^2)` (J&R 13.14 `confirmed`).
double coherent_reflection_factor(double freq, double c, double sigma_h, double grazing);

/// Mean excess delay `T` (s) of a rough bounce with travel times `t1, t2` before and after the bounce:
/// `"facet"` (`mss * (1 + max(sin(g), 1e-3)^2) * t1 * t2 / max(t1 + t2, 1e-12)`) or `"rule_of_thumb"` (`2 * mss * ...`).
double spread_decay_time(double t1, double t2, double mss, double grazing,
                         const std::string& decay_model = "facet");

/// Dahl (2004) eqs. (7)-(9) forward-scatter horizontal and vertical spatial coherence lengths `(2 d*_H, 2 d*_V)` in m.
std::pair<double, double> dahl_coherence_length(double freq, double c, double grazing, double mss,
                                                double source_depth, double point_depth);

/// Facet excess-delay probability density `exp(-tau / 2a) * i0e(tau (a - b) / (4 a b)) / (2 sqrt(a b))`.
double facet_delay_density(double tau, double a, double b);

}  // namespace timespread

/// Configuration of a seafloor scattering law for `build_reverb_power`.
struct BottomLawConfig {
  bottom::SedimentLawParams sediment{};
  double frequency_hz = 30.0e+3;
  double sound_speed = 1500.0;
  std::string roughness_model = "small_slope";
  std::string volume_model = "";      ///< "" -> "none" for "lambert", else "stockhausen"
  std::string shadowing = "";         ///< "" -> model default ("wagner" for composite/combined)
  std::string slope_average = "";     ///< "" -> model default
  double small_scale_kh = 0.5;
};

/// Configuration of a sea-surface (or empirical bottom-type) scattering law for `build_reverb_power`.
struct SurfaceLawConfig {
  std::string model = "chapman_harris";
  double wind_speed_m_s = 5.0;
  double frequency_hz = 30.0e+3;
  double sound_speed = 1500.0;
  std::string extinction = "";           ///< "" -> "hall_novarini" for "bragg_capillary", else "dahl_1997"
  std::string bistatic_rule = "geometric_mean";
  std::string cap = "";                  ///< "" or "bubble_saturation"
  bool facet_attenuation = true;
  bool subtract_coherent = false;
  double whitecap_onset_m_s = 3.5;
  double bottom_type = 2.0;              ///< used only when `model == "searay_bottom"`
};

using ScatteringLawConfig = std::variant<BottomLawConfig, SurfaceLawConfig>;

/// View of one leg (outbound or inbound) of eigenrays reaching `nr` range rings across `n_sectors` sectors.
/// When `per_sector == false`, arrays have shape `[nr, n_rays]` shared across all sectors;
/// when `per_sector == true`, arrays have shape `[n_sectors, nr, n_rays]`.
/// Optional `gain` (`nullptr` = omnidirectional `1.0`) has shape `[n_sectors, nr, n_rays]` when `gain_per_sector`
/// is true, or `[nr, n_rays]` when `gain_per_sector` is false.
struct ReverbEigenrayLegView {
  std::int64_t n_rays = 0;
  bool per_sector = false;
  const double* delay = nullptr;
  const std::complex<double>* amplitude = nullptr;
  const double* grazing = nullptr;
  const std::uint8_t* valid = nullptr;
  const double* gain = nullptr;
  bool gain_per_sector = true;
};

/// Owned `(n_sectors, n_bins)` reverberation power & power-density table built in C++20, ready for `ReverbPower`
/// and `reverb_synthesize` / `reverb_series` / `reverb_accumulate`.
struct ReverbPowerTable {
  std::int64_t n_sectors = 0;
  std::int64_t n_bins = 0;
  double t_start = 0.0;
  double dt = 0.0;
  std::vector<double> coarse;     ///< `[n_bins]` bin-centre two-way times `t_start + b * dt` (s)
  std::vector<double> power;      ///< `[n_sectors, n_bins]` binned reverberation power (double64)
  std::vector<double> density;    ///< `[n_sectors, n_bins]` power per unit time `power / dt` (double64, for ReverbPower)
  std::vector<float> power_f32;   ///< `[n_sectors, n_bins]` single-precision copy of `power`

  /// Borrowed `ReverbPower` view feeding directly into `reverb_synthesize` / `reverb_series` / `reverb_accumulate`.
  ReverbPower view() const { return ReverbPower{coarse.data(), n_bins, density.data(), n_sectors}; }
};

/// Build `(n_sectors, n_bins)` reverberation power table across `nr` range rings (`r [nr]` optional/validated,
/// `dA [nr]` when `!dA_per_sector` or `[n_sectors, nr]` facet areas when `dA_per_sector`) from outbound & inbound
/// eigenray legs, bistatic azimuths `phi` (`n_phi == 1` scalar, `n_phi == nr` per-ring, or `n_phi == n_sectors * nr`
/// per-facet), scattering law `law`, amplitude absorption `alpha_np_per_m` (Np/m, power factor
/// `exp(-2 * alpha_np_per_m * c * t)`), and uniform time grid `(t_start, dt, n_bins)` using `parallel_for_host`.
/// `linear_binning == false` uses nearest-bin rounding (`std::nearbyint`, matching `reverb.reverberation_power`);
/// `linear_binning == true` uses linear two-bin tent weights (matching `reverb_bistatic.ComponentSum.add`).
ReverbPowerTable build_reverb_power(std::int64_t n_sectors, std::int64_t nr, const double* r, const double* dA,
                                    bool dA_per_sector, const ReverbEigenrayLegView& outbound,
                                    const ReverbEigenrayLegView& inbound, const double* phi, std::int64_t n_phi,
                                    const ScatteringLawConfig& law, double alpha_np_per_m, double t_start, double dt,
                                    std::int64_t n_bins, bool linear_binning = false);

/// Synthesize multi-channel raw reverberation time series directly from a `ReverbPower` view (alias of `reverb_series`
/// so standalone C++ simulation hosts can run `build_reverb_power(...) -> reverb_synthesize(...)` end to end).
inline void reverb_synthesize(Backend backend, const ReverbParams& params, const ReverbPower& power,
                              const double* normals, std::int64_t n_active, const std::complex<double>* pulse,
                              std::int64_t n_pulse, const double* offsets, std::int64_t n_channels, float* out,
                              int device = 0) {
  reverb_series(backend, params, power, normals, n_active, pulse, n_pulse, offsets, n_channels, out, device);
}

}  // namespace sonar::sim
