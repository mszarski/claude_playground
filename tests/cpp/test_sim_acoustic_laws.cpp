// Pure-C++20 verification of coarse seafloor, sea-surface, rough-surface time-spread acoustic laws,
// tick-by-tick environmental updates, and standalone `build_reverb_power -> reverb_synthesize` (RTSIM-5).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "sonar/sim/acoustic_laws.hpp"
#include "sonar/sim/paths.hpp"
#include "sonar/sim/reverb.hpp"

namespace sim = sonar::sim;
using sonar::Backend;
using sonar::FluidLayer;
using sonar::Vec3d;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kDeg = kPi / 180.0;
constexpr double kC = 1500.0;

sim::bottom::SedimentLawParams make_panama_sand() {
  sim::bottom::SedimentLawParams p;
  p.rho = 1.97;
  p.nu = 1.126;
  p.delta = 0.0162;
  p.w2 = 3.6e-5;
  p.gamma2 = 3.25;
  p.sigma2 = 0.002;
  p.w3 = 0.013;
  p.gamma3 = 4.0;
  p.mu = -0.69;
  p.rho_rk = -0.85;
  p.anisotropy_z = 1.5;
  p.cutoff_k0 = 2.0;
  return p;
}

double rms_power_complex_interleaved(const std::vector<float>& buf) {
  double sum = 0.0;
  const std::size_t n_cplx = buf.size() / 2;
  if (n_cplx == 0) return 0.0;
  for (std::size_t i = 0; i < n_cplx; ++i) {
    const double re = buf[2 * i];
    const double im = buf[2 * i + 1];
    sum += re * re + im * im;
  }
  return sum / static_cast<double>(n_cplx);
}

}  // namespace

TEST(SimAcousticLaws, SeafloorReciprocityAndAsymptoticLimits) {
  const auto sand = make_panama_sand();
  const double freq = 40.0e+3;
  const std::vector<double> angles = {2.0 * kDeg, 12.0 * kDeg, 28.0 * kDeg, 55.0 * kDeg, 82.0 * kDeg};
  const std::vector<double> azimuths = {0.0, 0.35 * kPi, 0.7 * kPi, kPi};

  // Helmholtz reciprocity under ti <-> ts for exact reciprocal models.
  for (const std::string& rmod :
       {"lambert", "perturbation", "kirchhoff", "small_slope", "williams_jackson_1998"}) {
    for (double ti : angles) {
      for (double ts : angles) {
        for (double phi : azimuths) {
          const double s1 = sim::bottom::bottom_strength(ti, ts, phi, freq, kC, sand, rmod, "stockhausen");
          const double s2 = sim::bottom::bottom_strength(ts, ti, phi, freq, kC, sand, rmod, "stockhausen");
          ASSERT_GE(s1, 0.0);
          EXPECT_NEAR(s1, s2, 1.0e-13 * std::max(1.0, std::abs(s1))) << "model=" << rmod;
        }
      }
    }
  }

  // Stratified 2-layer sediment reciprocity + positivity.
  auto layered = sand;
  layered.layers = {
      FluidLayer{0.18, 1545.0, 1.45, 0.35},
      FluidLayer{0.42, 1620.0, 1.75, 0.60},
  };
  for (const std::string& rmod : {"perturbation", "kirchhoff", "small_slope"}) {
    const double s_ab = sim::bottom::bottom_strength(18.0 * kDeg, 41.0 * kDeg, 0.6 * kPi, freq, kC, layered, rmod);
    const double s_ba = sim::bottom::bottom_strength(41.0 * kDeg, 18.0 * kDeg, 0.6 * kPi, freq, kC, layered, rmod);
    EXPECT_GT(s_ab, 0.0);
    EXPECT_NEAR(s_ab, s_ba, 1.0e-13 * s_ab);
  }

  // 3-D spectral volume bisector `isotropic_2d` quadrature preserves discrete reciprocity to < 1e-13.
  for (double ti : {8.0 * kDeg, 25.0 * kDeg, 60.0 * kDeg}) {
    for (double ts : {14.0 * kDeg, 45.0 * kDeg}) {
      const double v1 = sim::bottom::spectral_3d_volume(ti, ts, 0.4 * kPi, freq, kC, sand, "isotropic_2d");
      const double v2 = sim::bottom::spectral_3d_volume(ts, ti, 0.4 * kPi, freq, kC, sand, "isotropic_2d");
      EXPECT_GT(v1, 0.0);
      EXPECT_NEAR(v1, v2, 1.0e-13 * v1);
    }
  }

  // Small-slope equals Kirchhoff at normal-incidence backscatter, and equals perturbation for ultra-smooth relief.
  const double g_norm = 0.5 * kPi;
  const double ss_norm = sim::bottom::small_slope_strength(g_norm, g_norm, kPi, freq, kC, sand);
  const double ki_norm = sim::bottom::kirchhoff_strength(g_norm, g_norm, kPi, freq, kC, sand);
  EXPECT_GT(ss_norm, 0.0);
  EXPECT_NEAR(ss_norm, ki_norm, 1.0e-9 * ki_norm);

  auto smooth = sand;
  smooth.w2 = 1.0e-12;
  const double ss_smooth = sim::bottom::small_slope_strength(25.0 * kDeg, 35.0 * kDeg, 0.8 * kPi, freq, kC, smooth);
  const double pt_smooth = sim::bottom::perturbation_strength(25.0 * kDeg, 35.0 * kDeg, 0.8 * kPi, freq, kC, smooth);
  EXPECT_NEAR(ss_smooth, pt_smooth, 1.0e-5 * pt_smooth);

  // Wagner (1967) pi^(-1/2) backscatter shadowing verification at v = 1 (tan(45 deg) / 1.0 = 1.0).
  const double b_v1 = (std::exp(-1.0) / std::sqrt(kPi) - std::erfc(1.0)) / 4.0;
  const double r_v1_exact = -std::expm1(-2.0 * b_v1) / (2.0 * b_v1);
  EXPECT_NEAR(sim::bottom::wagner_backscatter_shadowing(45.0 * kDeg, 1.0), r_v1_exact, 5.0e-15);
  EXPECT_DOUBLE_EQ(sim::bottom::wagner_backscatter_shadowing(0.0, 0.1), 0.0);
  EXPECT_NEAR(sim::bottom::wagner_backscatter_shadowing(0.5 * kPi, 0.1), 1.0, 1.0e-15);
}

TEST(SimAcousticLaws, SeaSurfaceReciprocityEnergyBalanceAndTimeSpread) {
  // Reciprocity across all surface scattering models.
  for (const std::string& model :
       {"chapman_harris", "kraus_surface", "bubble_layer_surface", "dahl_1999_bistatic", "bragg_capillary"}) {
    const double freq = (model == "bragg_capillary") ? 300.0e+3 : 30.0e+3;
    const double s1 = sim::surface::surface_strength(11.0 * kDeg, 37.0 * kDeg, 0.65 * kPi, 8.0, freq, kC, model);
    const double s2 = sim::surface::surface_strength(37.0 * kDeg, 11.0 * kDeg, 0.65 * kPi, 8.0, freq, kC, model);
    EXPECT_GT(s1, 0.0) << model;
    EXPECT_DOUBLE_EQ(s1, s2) << model;
  }

  // Passive surface hemisphere energy balance with `subtract_coherent = true` on `dahl_1999_bistatic`:
  // int_{0}^{pi/2} int_{0}^{2 pi} sigma(ti, ts, phi) cos(ts) dphi dts + |R_coh(ti)|^2 <= 1.0.
  const double wind = 9.0;
  const double freq = 15.0e+3;
  const double ti = 22.0 * kDeg;
  const double sigma_h = sim::timespread::rms_wave_height(wind);
  const double r_coh = sim::timespread::coherent_reflection_factor(freq, kC, sigma_h, ti);
  constexpr int kNts = 90;
  constexpr int kNphi = 90;
  const double dts = (0.5 * kPi) / kNts;
  const double dphi = (2.0 * kPi) / kNphi;
  double scattered_hemisphere = 0.0;
  for (int i = 0; i < kNts; ++i) {
    const double ts = (i + 0.5) * dts;
    double az_sum = 0.0;
    for (int j = 0; j < kNphi; ++j) {
      // phi in [0, 2*pi] folded symmetrically to [0, pi].
      const double raw_phi = (j + 0.5) * dphi;
      const double phi = raw_phi <= kPi ? raw_phi : (2.0 * kPi - raw_phi);
      az_sum += sim::surface::dahl_1999_bistatic_strength(ti, ts, phi, wind, freq, kC, "dahl_1997",
                                                          /*subtract_coherent=*/true);
    }
    scattered_hemisphere += az_sum * dphi * std::cos(ts) * dts;
  }
  const double total_albedo = scattered_hemisphere + r_coh * r_coh;
  EXPECT_GT(scattered_hemisphere, 0.0);
  EXPECT_LE(total_albedo, 1.000001);

  // Time-spread laws: Dahl (1996) low-wind clamp, steep-angle two-scale broadening, and Dahl (2004) coherence lengths.
  EXPECT_DOUBLE_EQ(sim::timespread::dahl_1996_slope_variance(0.5), sim::timespread::dahl_1996_slope_variance(1.5));
  EXPECT_GT(sim::timespread::dahl_1996_slope_variance(10.0), sim::timespread::dahl_1996_slope_variance(3.0));
  const double base_mss = sim::timespread::dahl_1996_slope_variance(7.0);
  const double shallow_mss = sim::timespread::two_scale_slope_variance(7.0, 5.0 * kDeg);
  const double steep_mss = sim::timespread::two_scale_slope_variance(7.0, 35.0 * kDeg);
  EXPECT_LT(shallow_mss / base_mss, 1.05);
  EXPECT_GT(steep_mss / base_mss, 1.80);
  const auto [lh, lv] = sim::timespread::dahl_coherence_length(8.0e+3, kC, 15.0 * kDeg, base_mss, 30.0, 60.0);
  EXPECT_GT(lh, lv);  // sin(15 deg) < cos(15 deg) -> horizontal coherence length > vertical
}

TEST(SimAcousticLaws, TickByTickWindAndSedimentUpdatesIntoReverbSynthesize) {
  // Pure C++20 waveguide eigenrays -> build_reverb_power -> reverb_synthesize (no Python!).
  sim::ImageSourceConfig img_cfg;
  img_cfg.sound_speed = kC;
  img_cfg.has_surface = true;
  img_cfg.surface_z = 0.0;
  img_cfg.has_bottom = true;
  img_cfg.bottom_z = 120.0;
  img_cfg.max_order = 2;
  img_cfg.has_fluid_bottom = true;
  img_cfg.fluid_bottom = {1680.0, 1.95, 0.8, 1.0, 0.0, 0.0, false};

  const Vec3d sonar_pos{0.0, 0.0, 35.0};
  constexpr std::int64_t kNr = 240;
  constexpr std::int64_t kSectors = 36;
  const double dr = 5.0;
  std::vector<double> r(kNr), dA_flat(kNr);
  std::vector<double> surf_pts(3 * kNr), bot_pts(3 * kNr);
  for (std::int64_t i = 0; i < kNr; ++i) {
    r[static_cast<std::size_t>(i)] = 250.0 + (static_cast<double>(i) + 0.5) * dr;
    dA_flat[static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(i)] * dr;
    surf_pts[3 * i] = r[static_cast<std::size_t>(i)];
    surf_pts[3 * i + 1] = 0.0;
    surf_pts[3 * i + 2] = 0.0;
    bot_pts[3 * i] = r[static_cast<std::size_t>(i)];
    bot_pts[3 * i + 1] = 0.0;
    bot_pts[3 * i + 2] = 120.0;
  }

  const auto make_incident_leg = [](const sim::EigenraySet& es, double side, std::vector<double>& graze,
                                    std::vector<std::uint8_t>& inc) -> sim::ReverbEigenrayLegView {
    const auto total = static_cast<std::size_t>(es.n_points * es.n_rays);
    graze.resize(total);
    inc.resize(total);
    for (std::size_t idx = 0; idx < total; ++idx) {
      const double az_z = es.arrival[3 * idx + 2];
      inc[idx] = (es.valid[idx] != 0 && az_z * side > 0.0) ? 1 : 0;
      graze[idx] = std::asin(std::clamp(std::abs(az_z), 0.0, 1.0));
    }
    return sim::ReverbEigenrayLegView{es.n_rays, false, es.delay.data(), es.amplitude.data(), graze.data(), inc.data()};
  };

  const sim::EigenraySet es_surf = sim::image_source_eigenrays(img_cfg, sonar_pos, surf_pts.data(), kNr);
  const sim::EigenraySet es_bot = sim::image_source_eigenrays(img_cfg, sonar_pos, bot_pts.data(), kNr);
  std::vector<double> surf_graze, bot_graze;
  std::vector<std::uint8_t> surf_inc, bot_inc;
  const auto leg_surf = make_incident_leg(es_surf, -1.0, surf_graze, surf_inc);
  const auto leg_bot = make_incident_leg(es_bot, +1.0, bot_graze, bot_inc);

  // Common ReverbParams & 8-channel line array + baseband CW pulse + deterministic normal deviates.
  sim::ReverbParams rparams;
  rparams.sample_rate = 2000.0;
  rparams.n_samples = 1600;
  rparams.start_time = 0.38;
  rparams.time0 = 0.30;
  rparams.center_frequency = 25.0e+3;
  rparams.sound_speed = kC;
  rparams.n_azimuth = kSectors;
  rparams.decimation = 2;
  rparams.n_low = 1200;
  rparams.velocity = Vec3d{2.5, 0.0, 0.0};
  rparams.carrier = false;
  rparams.real_output = false;

  constexpr std::int64_t kCh = 8;
  std::vector<double> offsets(3 * kCh, 0.0);
  for (std::int64_t ch = 0; ch < kCh; ++ch) {
    offsets[3 * ch + 1] = (static_cast<double>(ch) - 3.5) * 0.03;
  }
  constexpr std::int64_t kPulse = 40;
  std::vector<std::complex<double>> pulse(kPulse, {1.0, 0.0});

  std::mt19937_64 rng(20261207ULL);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> normals(static_cast<std::size_t>(kSectors * 2 * rparams.n_low));
  for (double& x : normals) x = norm_dist(rng);

  const double phi_back = kPi;
  const double alpha_np = 0.004 * std::log(10.0) / 20.0;
  const double t_start = 0.30;
  const double dt = 0.005;
  constexpr std::int64_t kBins = 360;

  // 1) Tick-by-tick wind update: 3 m/s -> 12 m/s on sea-surface reverberation.
  sim::SurfaceLawConfig surf_low;
  surf_low.model = "bubble_layer_surface";
  surf_low.wind_speed_m_s = 3.0;
  surf_low.frequency_hz = 25.0e+3;
  surf_low.sound_speed = kC;
  surf_low.extinction = "dahl_1997";

  sim::SurfaceLawConfig surf_high = surf_low;
  surf_high.wind_speed_m_s = 12.0;

  const auto tbl_w3 = sim::build_reverb_power(kSectors, kNr, r.data(), dA_flat.data(), false, leg_surf, leg_surf,
                                              &phi_back, 1, surf_low, alpha_np, t_start, dt, kBins);
  const auto tbl_w12 = sim::build_reverb_power(kSectors, kNr, r.data(), dA_flat.data(), false, leg_surf, leg_surf,
                                               &phi_back, 1, surf_high, alpha_np, t_start, dt, kBins);

  const std::int64_t n_act_w3 = sim::reverb_active_sectors(rparams, tbl_w3.view());
  const std::int64_t n_act_w12 = sim::reverb_active_sectors(rparams, tbl_w12.view());
  ASSERT_EQ(n_act_w3, kSectors);
  ASSERT_EQ(n_act_w12, kSectors);

  std::vector<float> out_w3(static_cast<std::size_t>(2 * kCh * rparams.n_samples), 0.0F);
  std::vector<float> out_w12(static_cast<std::size_t>(2 * kCh * rparams.n_samples), 0.0F);
  sim::reverb_synthesize(Backend::Host, rparams, tbl_w3.view(), normals.data(), n_act_w3, pulse.data(), kPulse,
                         offsets.data(), kCh, out_w3.data());
  sim::reverb_synthesize(Backend::Host, rparams, tbl_w12.view(), normals.data(), n_act_w12, pulse.data(), kPulse,
                         offsets.data(), kCh, out_w12.data());

  const double p_w3 = rms_power_complex_interleaved(out_w3);
  const double p_w12 = rms_power_complex_interleaved(out_w12);
  EXPECT_GT(p_w3, 0.0);
  EXPECT_GT(p_w12, 50.0 * p_w3);  // 12 m/s bubble plume produces >> 17 dB stronger surface reverberation than 3 m/s

  // Also verify batched formulation (`ReverbBatched<HostExec>`) agrees with reference host synthesis.
  sim::ReverbParams rparams_batched = rparams;
  rparams_batched.batched = true;
  std::vector<float> out_w12_batched(out_w12.size(), 0.0F);
  sim::reverb_synthesize(Backend::Host, rparams_batched, tbl_w12.view(), normals.data(), n_act_w12, pulse.data(),
                         kPulse, offsets.data(), kCh, out_w12_batched.data());
  EXPECT_NEAR(rms_power_complex_interleaved(out_w12_batched), p_w12, 1.0e-4 * p_w12);

  // 2) Tick-by-tick sediment + 3-D per-sector relief facet area update: soft clay -> coarse sand/gravel.
  std::vector<double> dA_relief(static_cast<std::size_t>(kSectors * kNr));
  for (std::int64_t s = 0; s < kSectors; ++s) {
    const double az_factor = 1.0 + 0.35 * std::cos(2.0 * kPi * static_cast<double>(s) / static_cast<double>(kSectors));
    for (std::int64_t i = 0; i < kNr; ++i) {
      dA_relief[static_cast<std::size_t>(s * kNr + i)] = dA_flat[static_cast<std::size_t>(i)] * az_factor;
    }
  }

  sim::BottomLawConfig clay_cfg;
  clay_cfg.frequency_hz = 25.0e+3;
  clay_cfg.sound_speed = kC;
  clay_cfg.roughness_model = "small_slope";
  clay_cfg.volume_model = "stockhausen";
  clay_cfg.sediment.rho = 1.145;
  clay_cfg.sediment.nu = 0.98;
  clay_cfg.sediment.delta = 0.00148;
  clay_cfg.sediment.w2 = 1.58e-6;
  clay_cfg.sediment.gamma2 = 3.25;
  clay_cfg.sediment.sigma2 = 0.001;

  sim::BottomLawConfig gravel_cfg = clay_cfg;
  gravel_cfg.sediment.rho = 2.492;
  gravel_cfg.sediment.nu = 1.337;
  gravel_cfg.sediment.delta = 0.01705;
  gravel_cfg.sediment.w2 = 4.0793e-4;
  gravel_cfg.sediment.gamma2 = 3.25;
  gravel_cfg.sediment.sigma2 = 0.002;

  const auto tbl_clay = sim::build_reverb_power(kSectors, kNr, r.data(), dA_relief.data(), /*dA_per_sector=*/true,
                                                leg_bot, leg_bot, &phi_back, 1, clay_cfg, alpha_np, t_start, dt, kBins,
                                                /*linear_binning=*/true);
  const auto tbl_gravel = sim::build_reverb_power(kSectors, kNr, r.data(), dA_relief.data(), /*dA_per_sector=*/true,
                                                  leg_bot, leg_bot, &phi_back, 1, gravel_cfg, alpha_np, t_start, dt,
                                                  kBins, /*linear_binning=*/true);

  std::vector<float> out_clay(out_w3.size(), 0.0F);
  std::vector<float> out_gravel(out_w3.size(), 0.0F);
  sim::reverb_synthesize(Backend::Host, rparams, tbl_clay.view(), normals.data(), kSectors, pulse.data(), kPulse,
                         offsets.data(), kCh, out_clay.data());
  sim::reverb_synthesize(Backend::Host, rparams, tbl_gravel.view(), normals.data(), kSectors, pulse.data(), kPulse,
                         offsets.data(), kCh, out_gravel.data());

  const double p_clay = rms_power_complex_interleaved(out_clay);
  const double p_gravel = rms_power_complex_interleaved(out_gravel);
  EXPECT_GT(p_clay, 0.0);
  EXPECT_GT(p_gravel, 5.0 * p_clay);  // sandy_gravel is +8.93 dB (7.82x) stronger than clay over 5..25 deg

  sim::BottomLawConfig rock_cfg = clay_cfg;
  rock_cfg.roughness_model = "lambert";
  rock_cfg.volume_model = "none";
  rock_cfg.sediment.mu_db = -16.0;  // configs/sediments.yaml `rock`
  const auto tbl_rock = sim::build_reverb_power(kSectors, kNr, r.data(), dA_relief.data(), /*dA_per_sector=*/true,
                                                leg_bot, leg_bot, &phi_back, 1, rock_cfg, alpha_np, t_start, dt, kBins,
                                                /*linear_binning=*/true);
  std::vector<float> out_rock(out_w3.size(), 0.0F);
  sim::reverb_synthesize(Backend::Host, rparams, tbl_rock.view(), normals.data(), kSectors, pulse.data(), kPulse,
                         offsets.data(), kCh, out_rock.data());
  const double p_rock = rms_power_complex_interleaved(out_rock);
  EXPECT_GT(p_rock, 4.5 * p_clay);
  EXPECT_GT(p_gravel, p_rock);
  EXPECT_GT(p_gravel, 7.0 * p_clay);
}
