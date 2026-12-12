#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sonar/core/allocator.hpp"
#include "sonar/core/ds_float.hpp"
#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/detect/cfar.hpp"
#include "sonar/dsp/baseband.hpp"
#include "sonar/dsp/pulse_compression.hpp"
#include "sonar/live/detector.hpp"
#include "sonar/live/doa.hpp"
#include "sonar/live/doppler.hpp"
#include "sonar/live/doppler_batched.hpp"
#include "sonar/live/live_metal.hpp"
#include "sonar/recon/backproject.hpp"
#include "sonar/recon/backproject_kernel.hpp"
#include "sonar/recon/metal_profile.hpp"
#include "sonar/sim/reverb.hpp"
#include "sonar/sim/synth.hpp"
#include "sonar/sim/synth_kernel.hpp"

namespace sonar {
namespace {

namespace fs = std::filesystem;

double wrap_cycle_diff(double a, double b) {
  double d = std::fmod(a - b, 1.0);
  if (d > 0.5) d -= 1.0;
  if (d < -0.5) d += 1.0;
  return std::abs(d);
}

std::string read_text_file(const fs::path& p) {
  std::ifstream in(p);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open file: " + p.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Strip // line comments and /* block comments */ before token checks.
std::string strip_comments(const std::string& src) {
  std::string out;
  out.reserve(src.size());
  const std::size_t n = src.size();
  for (std::size_t i = 0; i < n;) {
    if (i + 1 < n && src[i] == '/' && src[i + 1] == '/') {
      while (i < n && src[i] != '\n') ++i;
    } else if (i + 1 < n && src[i] == '/' && src[i + 1] == '*') {
      i += 2;
      while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) ++i;
      i += 2;
    } else {
      out.push_back(src[i++]);
    }
  }
  return out;
}

TEST(MetalDsFloat, ErrorFreeTransformsAndCoreArithmetic) {
  // Exact cancellation test: (1e7 + 1e-4) - 1e7 where FP32 alone loses all bits of 1e-4.
  const ds_float big = ds_from_double(1.0e7);
  const ds_float tiny = ds_from_double(1.23456789e-4);
  const ds_float sum = ds_add(big, tiny);
  const ds_float diff = ds_sub(sum, big);
  EXPECT_NEAR(ds_to_double(diff), 1.23456789e-4, 1.0e-7);

  // Multiplication, division, square root, log1p, exp, sincos against IEEE-754 double.
  const std::vector<double> vals = {0.0001234567890123, 0.34567890123456, 1.5707963267948966,
                                    16.12345678901234, 1498.76543210987, 12345.6789012345};
  for (double a : vals) {
    const ds_float da = ds_from_double(a);
    EXPECT_NEAR(ds_to_double(ds_sqrt(da)), std::sqrt(a), std::sqrt(a) * 2.0e-14);
    for (double b : vals) {
      const ds_float db = ds_from_double(b);
      EXPECT_NEAR(ds_to_double(ds_add(da, db)), a + b, std::abs(a + b) * 2.0e-14);
      EXPECT_NEAR(ds_to_double(ds_sub(da, db)), a - b, (std::abs(a) + std::abs(b)) * 2.0e-14);
      EXPECT_NEAR(ds_to_double(ds_mul(da, db)), a * b, std::abs(a * b) * 3.0e-14);
      EXPECT_NEAR(ds_to_double(ds_div(da, db)), a / b, std::abs(a / b) * 3.0e-14);
    }
  }

  for (double x : {-0.45, -0.05, -1.0e-6, 0.0, 1.5e-6, 0.123456789, 0.85}) {
    EXPECT_NEAR(ds_to_double(ds_log1p(ds_from_double(x))), std::log1p(x), 5.0e-14);
    EXPECT_NEAR(ds_to_double(ds_exp(ds_from_double(x))), std::exp(x), std::exp(x) * 5.0e-14);
  }

  for (double ang : {-4.2, -1.57079632679, -0.3, 0.0, 0.42, 1.23456789, 3.14159265359, 5.9}) {
    ds_float s{}, c{};
    ds_sincos(ds_from_double(ang), s, c);
    EXPECT_NEAR(ds_to_double(s), std::sin(ang), 5.0e-14);
    EXPECT_NEAR(ds_to_double(c), std::cos(ang), 5.0e-14);
  }
}

TEST(MetalDsFloat, FloorInt64AndFracCyclesAtLongRangeAnd5MHz) {
  // Boundary & large sample index tests for ds_floor_int64.
  for (double base : {-100.0, -1.0, 0.0, 1.0, 5.0, 1.6e8}) {
    for (double delta : {-1.0e-9, -1.0e-5, 0.0, 1.0e-9, 0.25, 0.75, 0.999999}) {
      const double val = base + delta;
      const ds_float dv = ds_from_double(val);
      const double dv_exact = ds_to_double(dv);
      float frac = 0.0f;
      const std::int64_t n0 = ds_floor_int64(dv, frac);
      const auto expected_n0 = static_cast<std::int64_t>(std::floor(dv_exact));
      const auto expected_frac = static_cast<float>(dv_exact - std::floor(dv_exact));
      EXPECT_EQ(n0, expected_n0);
      EXPECT_NEAR(frac, expected_frac, 1.0e-7f);
    }
  }

  // Carrier phase accuracy at t = 16 s across Flank (30 kHz), SAS (330 kHz), and FLS (5 MHz = 8e7 cycles).
  for (double fc : {30.0e3, 330.0e3, 5.0e6}) {
    for (double tau : {0.01234567890123, 0.3987654321098, 8.7654321098765, 16.0123456789012}) {
      const ds_float dfc = ds_from_double(fc);
      const ds_float dtau = ds_from_double(tau);
      // Compare against exact modulo-1 product of the quantized ds_float inputs
      // (each float*float product has <= 48 bits, so double product and trunc() are bit-exact):
      auto mod1_exact = [](float a, float b) -> long double {
        const double prod = static_cast<double>(a) * static_cast<double>(b);
        return static_cast<long double>(prod - std::trunc(prod));
      };
      long double exact_frac = mod1_exact(dfc.hi, dtau.hi) + mod1_exact(dfc.hi, dtau.lo) +
                               mod1_exact(dfc.lo, dtau.hi) + mod1_exact(dfc.lo, dtau.lo);
      exact_frac -= std::floor(exact_frac);
      const double ref_ds_inputs = static_cast<double>(exact_frac);
      const double got = ds_to_double(ds_frac_cycles(dfc, dtau));
      EXPECT_LT(wrap_cycle_diff(got, ref_ds_inputs), 1.0e-13);

      // Against raw FP64 tau (includes the 53->48 bit input rounding of tau: ~0.06 ps at 16 s):
      const long double f64_prod = static_cast<long double>(fc) * static_cast<long double>(tau);
      const double ref_f64 = static_cast<double>(f64_prod - std::floor(f64_prod));
      EXPECT_LT(wrap_cycle_diff(got, ref_f64), 1.0e-5)
          << "fc=" << fc << " tau=" << tau;
    }
  }
}

TEST(MetalDsFloat, ArrivalTimeAndReferenceDelayParityAcrossFlankSasAndFls) {
  struct Regime {
    const char* name;
    double range_m;
    double fc_hz;
    double fs_hz;
    Vec3d rx_vel;
    Vec3d rx_rates;
    Vec3d lever;
  };
  const std::vector<Regime> regimes = {
      {"Flank_12km_16s", 12000.0, 28.0e3, 100.0e3, {3.2, -0.4, 0.05}, {0.01, -0.008, 0.015}, {1.4, -0.35, 0.2}},
      {"SAS_minsas120_330kHz", 180.0, 330.0e3, 200.0e3, {2.1, 0.15, -0.03}, {0.02, -0.015, 0.03}, {0.65, 0.22, 0.1}},
      {"FLS_l12_5d_5MHz", 35.0, 5.0e6, 20.0e6, {1.5, -0.2, 0.04}, {0.03, 0.02, -0.025}, {0.12, -0.04, 0.03}},
  };

  double max_arrival_err_s = 0.0;
  double max_ref_delay_err_s = 0.0;
  double max_phase_err_cyc = 0.0;

  for (const Regime& rg : regimes) {
    double rg_arr_err = 0.0;
    double rg_ref_err = 0.0;
    double rg_arr_phase_err = 0.0;
    double rg_ref_phase_err = 0.0;
    const double c = 1496.5;
    sim::SynthElement tx{};
    tx.position = {100.0, -250.0, 25.0};
    tx.velocity = rg.rx_vel;
    sim::SynthElement rx{};
    rx.position = tx.position + rg.lever;
    rx.velocity = rg.rx_vel;
    sim::SynthPath path{};
    path.q = {tx.position.x + 0.8 * rg.range_m, tx.position.y + 0.6 * rg.range_m, 42.0};
    path.q_velocity = {-4.5, 1.8, 0.0};
    path.p = path.q;
    path.p_velocity = path.q_velocity;
    const Vec3d accel{0.08, -0.03, 0.01};

    for (double u : {0.0, 0.025, 0.1}) {
      double ro_ref = 0.0, rb_ref = 0.0, ro_ds = 0.0, rb_ds = 0.0;
      const double t_ref = sim::arrival_time(tx, rx, path, c, u, ro_ref, rb_ref, accel, 5, 5);
      const ds_float t_ds = ds_arrival_time(tx.position, tx.velocity, rx.position, rx.velocity,
                                            path.q, path.q_velocity, path.p, path.p_velocity,
                                            c, u, ro_ds, rb_ds, accel, 5, 5);
      const double err_s = std::abs(ds_to_double(t_ds) - t_ref);
      rg_arr_err = std::max(rg_arr_err, err_s);
      max_arrival_err_s = std::max(max_arrival_err_s, err_s);
      EXPECT_LT(err_s, 0.5e-9) << rg.name << " arrival_time error (s)";
      const double cyc_ref = std::fmod(rg.fc_hz * t_ref, 1.0);
      const double cyc_ds = ds_to_double(ds_frac_cycles(ds_from_double(rg.fc_hz), t_ds));
      const double perr = wrap_cycle_diff(cyc_ds, cyc_ref < 0.0 ? cyc_ref + 1.0 : cyc_ref);
      rg_arr_phase_err = std::max(rg_arr_phase_err, perr);
      max_phase_err_cyc = std::max(max_phase_err_cyc, perr);
      EXPECT_LT(perr, 1.0e-4) << rg.name << " arrival_time phase error (cycles)";
    }

    // Backprojection reference_delay with dynamic attitude AND SoftwareTable trajectory residual.
    recon::BpGroup g{};
    g.tx_pos = tx.position;
    g.rx_pos = tx.position;
    g.rx_vel = rg.rx_vel;
    g.rx_rpy = {0.04, -0.03, 0.65};
    g.rx_rates = rg.rx_rates;
    g.ref_lever = rg.lever;
    g.rot0 = rotation_ned(g.rx_rpy.x, g.rx_rpy.y, g.rx_rpy.z);
    g.static_attitude = 0;
    g.sound_speed = c;
    g.start_time = 0.5 * rg.range_m / c;
    g.sample_rate = rg.fs_hz;
    g.carrier = rg.fc_hz;
    g.traj_offset = 0;
    g.traj_count = 5;
    g.traj_t0 = 0.0;
    g.traj_dt = 5.0;

    const std::vector<Vec3f> host_traj = {
        {0.0f, 0.0f, 0.0f}, {0.012f, -0.008f, 0.003f}, {0.025f, -0.015f, 0.006f},
        {0.018f, -0.004f, 0.002f}, {0.005f, 0.003f, -0.001f}};
    std::vector<DsTrajEntry> ds_traj(host_traj.size());
    for (std::size_t i = 0; i < host_traj.size(); ++i) {
      ds_traj[i] = {host_traj[i].x, host_traj[i].y, host_traj[i].z, 0.0f};
    }

    for (int lookup_mode : {0, 1, 2}) {
      recon::TrajectoryAccess ta{};
      ta.table = host_traj.data();
      ta.mode = static_cast<recon::PositionLookup>(lookup_mode);
      const recon::RefDelay ref = recon::reference_delay(g, path.q, false, 0, ta);
      const DsRefDelay got = ds_reference_delay(
          g.tx_pos, g.tx_dir, g.tx_plane_wave, g.rx_pos, g.rx_vel, g.rx_rpy, g.rx_rates,
          g.ref_lever, g.rot0, g.static_attitude, g.sound_speed, g.start_time, g.sample_rate,
          g.carrier, path.q, false, ds_traj.data(), g.traj_offset, g.traj_count,
          g.traj_t0, g.traj_dt, lookup_mode);

      const double dt = std::abs(ds_to_double(got.tau) - ref.tau);
      rg_ref_err = std::max(rg_ref_err, dt);
      max_ref_delay_err_s = std::max(max_ref_delay_err_s, dt);
      EXPECT_LT(dt, 0.5e-9) << rg.name << " mode=" << lookup_mode << " reference_delay tau error";

      const double pos_ref = static_cast<double>(ref.n0) + static_cast<double>(ref.frac0);
      const double pos_got = static_cast<double>(got.n0) + static_cast<double>(got.frac0);
      EXPECT_NEAR(pos_got, pos_ref, 5.0e-5) << rg.name << " sample position";

      const double perr = wrap_cycle_diff(static_cast<double>(got.phase0), static_cast<double>(ref.phase0));
      rg_ref_phase_err = std::max(rg_ref_phase_err, perr);
      max_phase_err_cyc = std::max(max_phase_err_cyc, perr);
      EXPECT_LT(perr, 1.0e-4) << rg.name << " reference_delay phase0 error";
      EXPECT_NEAR(got.wx, ref.w.x, 1.0e-3f);
      EXPECT_NEAR(got.wy, ref.w.y, 1.0e-3f);
      EXPECT_NEAR(got.wz, ref.w.z, 1.0e-3f);
      EXPECT_NEAR(got.vx, ref.v.x, 1.0e-3f);
      EXPECT_NEAR(got.vy, ref.v.y, 1.0e-3f);
      EXPECT_NEAR(got.vz, ref.v.z, 1.0e-3f);
    }
    std::cout << "[ds_float parity] " << rg.name
              << ": arrival_err_s=" << rg_arr_err
              << " ref_delay_err_s=" << rg_ref_err
              << " arr_phase_cyc=" << rg_arr_phase_err
              << " ref_phase0_cyc=" << rg_ref_phase_err << "\n";
  }

  // Snell two-medium refraction parity.
  const Vec3d sensor{0.0, 0.0, 18.0}, buried{12.5, -8.3, 21.4};
  const double tau_snell_ref = recon::refracted_time(sensor, buried, 1500.0, 1720.0, 20.0);
  const ds_float tau_snell_ds = ds_refracted_time_core(
      ds_vec3_from_double(sensor), ds_vec3_from_double(buried),
      ds_from_double(1500.0), ds_from_double(1720.0), ds_from_double(20.0));
  const double snell_err_s = std::abs(ds_to_double(tau_snell_ds) - tau_snell_ref);
  EXPECT_LT(snell_err_s, 0.5e-9);
  std::cout << "[ds_float summary] max_arrival_err_s=" << max_arrival_err_s
            << " max_ref_delay_err_s=" << max_ref_delay_err_s
            << " max_phase_err_cyc=" << max_phase_err_cyc
            << " snell_err_s=" << snell_err_s << "\n";
}

// sonar-cto5: the sound-speed profile correction in the Metal kernel's double-single arithmetic
// (ds_reference_delay_profile_core, ds_element_delay_f, ds_element_split in ds_float.hpp: the functions
// backproject_metal.metal calls, compiled here for the host) against the double kernel (recon::reference_delay with a
// BpProfileTable, recon::element_delay), on a synthetic table: a smooth excess of the size a thermocline gives
// (up to 2 ms; FLS_REFRACTION.md) with NaN cells, a moving and turning platform, trajectory tables in all three
// lookup modes, a transmitter and an array at two listed depths and a table interpolated in sensor depth.
// The bound (docs/METAL.md, "The sound-speed profile correction"): reference delay within 1e-12 s, sample position
// within 2e-5 samples and carrier phase within 2e-5 cycles of the double kernel's, the same pixels dropped.
namespace {

struct SyntheticProfile {
  std::vector<float> excess, dsin;
  recon::BpProfileTable table;
};

SyntheticProfile make_profile(bool exact_depths) {
  SyntheticProfile sp;
  recon::BpProfileTable& t = sp.table;
  t.nr = 241;
  t.nz = 121;
  t.r0 = 0.0;
  t.dr = 0.25;
  t.z0 = 0.0;
  t.dz = 0.5;
  t.c_ref = 1499.443;
  if (exact_depths) {
    t.zs_exact = 1;
    t.n_zs = 2;
    t.zs_nodes[0] = 24.0;
    t.zs_nodes[1] = 24.05;
  } else {
    t.zs_exact = 0;
    t.n_zs = 6;
    t.zs0 = 23.9;
    t.dzs = 0.05;
  }
  t.n_knots = 4;
  const double kz[4] = {0.0, 18.0, 25.0, 60.0}, kc[4] = {1512.0, 1512.3, 1497.3, 1497.0};
  for (int i = 0; i < 4; ++i) {
    t.knot_z[i] = kz[i];
    t.knot_c[i] = kc[i];
  }
  t.angle_margin = 0.05F;
  const std::size_t n = static_cast<std::size_t>(t.n_zs) * t.nz * t.nr;
  sp.excess.resize(n);
  sp.dsin.resize(n);
  for (int is = 0; is < t.n_zs; ++is) {
    for (int iz = 0; iz < t.nz; ++iz) {
      for (int ir = 0; ir < t.nr; ++ir) {
        const double r = t.r0 + ir * t.dr, z = t.z0 + iz * t.dz;
        const std::size_t k = (static_cast<std::size_t>(is) * t.nz + iz) * t.nr + ir;
        // smooth, of a thermocline's size: up to about 2e-3 s at the far corner, a sine-like launch change
        sp.excess[k] = static_cast<float>(3.0e-8 * r * r * (1.0 + 0.01 * z) + 2.0e-6 * std::sin(0.1 * z) + 1.0e-7 * is);
        sp.dsin[k] = static_cast<float>(0.002 * std::sin(0.02 * r) * std::cos(0.05 * z) - 0.001 * is);
        if (iz == 70 && ir > 150 && ir < 160) {  // a few cells without a path (a shadow edge)
          sp.excess[k] = std::nanf("");
          sp.dsin[k] = std::nanf("");
        }
      }
    }
  }
  t.excess = sp.excess.data();
  t.dsin = sp.dsin.data();
  return sp;
}

}  // namespace

TEST(MetalDsFloat, ProfileCorrectionParityWithDoubleKernel) {
  double worst_tau = 0.0, worst_pos = 0.0, worst_cyc = 0.0;
  int dropped_both = 0, compared = 0;
  for (bool exact : {true, false}) {
    const SyntheticProfile sp = make_profile(exact);
    const DsProfileHeader hdr = recon::pack_profile_header(sp.table);
    recon::BpGroup g{};
    g.tx_pos = {0.0, 0.0, 24.05};
    g.rx_pos = {0.0, 0.0, 24.0};
    g.rx_vel = exact ? Vec3d{2.0, 0.0, 0.0} : Vec3d{2.0, 0.1, 0.02};  // a diving platform needs interpolated depths
    g.rx_rpy = exact ? Vec3d{} : Vec3d{0.01, -0.02, 0.0};
    g.rx_rates = exact ? Vec3d{} : Vec3d{0.005, -0.003, 0.01};
    g.ref_lever = {0.0, 0.0, 0.0};
    g.rot0 = rotation_ned(g.rx_rpy.x, g.rx_rpy.y, g.rx_rpy.z);
    g.static_attitude = exact ? 1 : 0;
    g.sound_speed = 1499.443;
    g.start_time = 0.02;
    g.sample_rate = 40.0e3;
    g.carrier = 120.0e3;
    g.traj_offset = 0;
    g.traj_count = 5;
    g.traj_t0 = 0.0;
    g.traj_dt = 0.1;
    const std::vector<Vec3f> host_traj = {{0.0f, 0.0f, 0.0f}, {0.002f, -0.001f, 0.0f}, {0.004f, -0.002f, 0.0f},
                                          {0.003f, 0.0f, 0.0f}, {0.001f, 0.001f, 0.0f}};
    std::vector<DsTrajEntry> ds_traj(host_traj.size());
    for (std::size_t i = 0; i < host_traj.size(); ++i) ds_traj[i] = {host_traj[i].x, host_traj[i].y, host_traj[i].z, 0.0f};
    const DsBpGroup dg = recon::pack_ds_group(g);
    // elements of a 16 x 8 sub-grid of a planar array, 2.2 mm pitch (fls_330k_3d's)
    std::vector<recon::BpRecord> elems;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 8; ++c) {
        recon::BpRecord e{};
        e.d = Vec3f(0.0f, 0.0022f * static_cast<float>(c - 4), 0.0022f * static_cast<float>(r - 2));
        elems.push_back(e);
      }
    }
    std::uint32_t seed = 12345U;
    auto uni = [&seed](double a, double b) {
      seed = seed * 1664525U + 1013904223U;
      return a + (b - a) * static_cast<double>(seed >> 8) / 16777216.0;
    };
    for (int ip = 0; ip < 400; ++ip) {
      const Vec3d x{uni(5.0, 58.0), uni(-20.0, 20.0), uni(1.0, 59.0)};
      for (bool stop_and_hop : {true, false}) {
        for (int mode : {0, 1, 2}) {
          if (stop_and_hop && mode != 0) continue;
          recon::TrajectoryAccess ta{};
          ta.table = host_traj.data();
          ta.mode = static_cast<recon::PositionLookup>(mode);
          const recon::RefDelay ref = recon::reference_delay(g, x, stop_and_hop, 0, ta, &sp.table);
          const DsRefDelay got = ds_reference_delay_profile_core(dg, hdr, sp.excess.data(), sp.dsin.data(),
                                                                 ds_vec3_from_double(x), stop_and_hop,
                                                                 ds_traj.data(), mode);
          const bool fin_ref = std::isfinite(ref.tau), fin_got = ds_isfinite(got.tau);
          ASSERT_EQ(fin_ref, fin_got) << "a pixel dropped by one arithmetic only, point " << ip;
          if (!fin_ref) {
            ++dropped_both;
            continue;
          }
          const double dt = std::abs(ds_to_double(got.tau) - ref.tau);
          worst_tau = std::max(worst_tau, dt);
          EXPECT_LT(dt, 1.0e-12) << "tau, point " << ip;
          EXPECT_NEAR(got.c_rx, ref.c_rx, 1.0e-3F);
          EXPECT_NEAR(got.tdx, ref.tx_dir.x, 1.0e-6F);
          EXPECT_NEAR(got.tdy, ref.tx_dir.y, 1.0e-6F);
          EXPECT_NEAR(got.tdz, ref.tx_dir.z, 1.0e-6F);
          EXPECT_NEAR(ds_to_double(got.r_tx), ref.r_tx, 1.0e-8);
          for (const recon::BpRecord& e : elems) {
            Vec3f tp;
            float r_elem;
            const float dtau_d = recon::element_delay(g, e, ref, tp, r_elem);
            const float pos_d = ref.frac0 + dtau_d * static_cast<float>(g.sample_rate);
            const double want_pos = static_cast<double>(ref.n0) + static_cast<double>(pos_d);
            float cyc_d = ref.phase0 + static_cast<float>(g.carrier) * dtau_d;
            cyc_d -= std::floor(cyc_d);
            float tpx, tpy, tpz, r_e;
            const float dtau_m = ds_element_delay_f(got, e.d.x, e.d.y, e.d.z, got.c_rx, tpx, tpy, tpz, r_e);
            std::int64_t n = 0;
            float frac = 0.0f, cyc = 0.0f;
            ASSERT_TRUE(ds_element_split(got, dtau_m, ds_to_float(dg.sample_rate), ds_to_float(dg.carrier), n, frac, cyc));
            cyc -= std::floor(cyc);
            const double dpos = std::abs(static_cast<double>(n) + static_cast<double>(frac) - want_pos);
            const double dcyc = wrap_cycle_diff(static_cast<double>(cyc), static_cast<double>(cyc_d));
            worst_pos = std::max(worst_pos, dpos);
            worst_cyc = std::max(worst_cyc, dcyc);
            EXPECT_LT(dpos, 2.0e-5) << "sample position, point " << ip;
            EXPECT_LT(dcyc, 2.0e-5) << "carrier phase, point " << ip;
            ++compared;
          }
        }
      }
    }
  }
  EXPECT_GT(compared, 20000);
  EXPECT_GT(dropped_both, 0);  // the NaN cells and the out-of-table points are dropped by both
  std::cout << "[ds_float profile parity] worst tau " << worst_tau << " s, sample position " << worst_pos
            << ", phase " << worst_cyc << " cycles over " << compared << " element delays; " << dropped_both
            << " (point, mode) pairs dropped by both\n";
}

// A TEXT check of the .metal and .mm sources, not a compile: balanced delimiters, no `double` token, atomics where
// needed, and every pipeline name requested in a .mm defined as a kernel in its .metal. No Metal shader compiler runs
// on Linux (SONAR_ENABLE_METAL resolves OFF there; ON is a configure error), so the shaders have never been compiled
// or run anywhere (docs/METAL.md). Named SyntaxBalancedDelimiters... before 2026-12-03 (sonar-6wai).
TEST(MetalShaders, TextCheckBalancedDelimitersNoDoubleAndEntryPointParity) {
  const fs::path root(SONAR_TEST_SOURCE_DIR);
  struct ShaderPair {
    const char* metal_rel;
    const char* mm_rel;
    bool require_atomic_float;
  };
  const std::vector<ShaderPair> pairs = {
      {"libs/sim/src/synth_metal.metal", "libs/sim/src/synth_metal.mm", false},
      {"libs/sim/src/reverb_metal.metal", "libs/sim/src/reverb_metal.mm", true},
      {"libs/dsp/src/pulse_compression_metal.metal", "libs/dsp/src/pulse_compression_metal.mm", false},
      {"libs/recon/src/backproject_metal.metal", "libs/recon/src/backproject_metal.mm", false},
      {"libs/detect/src/cfar_metal.metal", "libs/detect/src/cfar_metal.mm", false},
      {"libs/live/src/live_metal.metal", "libs/live/src/live_metal.mm", false},
      {"libs/sim/src/passive_metal.metal", "libs/sim/src/passive_metal.mm", false},   // sonar-jc0k
      {"libs/sim/src/mesh_metal.metal", "libs/sim/src/mesh_metal.mm", false},         // sonar-jc0k
  };

  // Check shared MSL core of ds_float.hpp has zero `double` tokens.
  const std::string ds_raw = read_text_file(root / "libs/core/include/sonar/core/ds_float.hpp");
  const auto host_marker = ds_raw.find("// BEGIN_SONAR_DS_HOST_ONLY");
  ASSERT_NE(host_marker, std::string::npos);
  const std::string ds_msl_core = strip_comments(ds_raw.substr(0, host_marker));
  const std::regex double_re(R"(\bdouble\b)");
  EXPECT_FALSE(std::regex_search(ds_msl_core, double_re))
      << "ds_float.hpp MSL core must not contain any FP64 `double` token";

  const std::regex kernel_def_re(R"RE((?:\[\[kernel\]\]|\bkernel)\s+void\s+([A-Za-z0-9_]+)\s*\()RE");
  const std::regex mm_pso_re(R"RE((?:metal_get_pipeline\s*\([^,]+,[^,]+,[^,]+,\s*"([A-Za-z0-9_]+)")|(?:live_pso\s*\([^,]+,\s*"([A-Za-z0-9_]+)"))RE");

  for (const ShaderPair& sp : pairs) {
    const fs::path metal_path = root / sp.metal_rel;
    const fs::path mm_path = root / sp.mm_rel;
    ASSERT_TRUE(fs::exists(metal_path)) << metal_path;
    ASSERT_TRUE(fs::exists(mm_path)) << mm_path;

    const std::string raw = read_text_file(metal_path);
    ASSERT_GT(raw.size(), 200U) << sp.metal_rel;
    EXPECT_NE(raw.find("#include \"sonar/core/ds_float.hpp\""), std::string::npos) << sp.metal_rel;

    const std::string code = strip_comments(raw);
    EXPECT_FALSE(std::regex_search(code, double_re))
        << sp.metal_rel << " contains raw `double` token in shader code";

    int braces = 0, parens = 0, brackets = 0;
    for (char ch : code) {
      if (ch == '{') ++braces;
      else if (ch == '}') --braces;
      else if (ch == '(') ++parens;
      else if (ch == ')') --parens;
      else if (ch == '[') ++brackets;
      else if (ch == ']') --brackets;
      ASSERT_GE(braces, 0) << "Unbalanced '}' in " << sp.metal_rel;
      ASSERT_GE(parens, 0) << "Unbalanced ')' in " << sp.metal_rel;
      ASSERT_GE(brackets, 0) << "Unbalanced ']' in " << sp.metal_rel;
    }
    EXPECT_EQ(braces, 0) << "Unclosed '{' in " << sp.metal_rel;
    EXPECT_EQ(parens, 0) << "Unclosed '(' in " << sp.metal_rel;
    EXPECT_EQ(brackets, 0) << "Unclosed '[' in " << sp.metal_rel;

    if (sp.require_atomic_float) {
      EXPECT_NE(code.find("atomic_float"), std::string::npos) << sp.metal_rel;
      EXPECT_NE(code.find("atomic_fetch_add_explicit"), std::string::npos) << sp.metal_rel;
    }

    if (std::string(sp.metal_rel) == "libs/sim/src/synth_metal.metal") {
      // D-367: zero-atomic 2-stage sample-tiled synthesis pipeline.
      EXPECT_EQ(code.find("atomic_float"), std::string::npos);
      EXPECT_EQ(code.find("atomic_fetch_add_explicit"), std::string::npos);
      EXPECT_NE(code.find("synth_prepare_pairs_kernel"), std::string::npos);
      EXPECT_NE(code.find("synth_compact_pairs_kernel"), std::string::npos);
      EXPECT_NE(code.find("synth_accumulate_tiles_kernel"), std::string::npos);
    }

    std::set<std::string> defined_kernels;
    for (std::sregex_iterator it(code.begin(), code.end(), kernel_def_re), end; it != end; ++it) {
      defined_kernels.insert((*it)[1].str());
    }
    EXPECT_FALSE(defined_kernels.empty()) << "No kernel void entry points found in " << sp.metal_rel;

    const std::string mm_code = strip_comments(read_text_file(mm_path));
    std::set<std::string> requested_kernels;
    for (std::sregex_iterator it(mm_code.begin(), mm_code.end(), mm_pso_re), end; it != end; ++it) {
      const std::string k1 = (*it)[1].str();
      const std::string k2 = (*it)[2].str();
      requested_kernels.insert(!k1.empty() ? k1 : k2);
    }
    EXPECT_FALSE(requested_kernels.empty()) << "No pipeline lookups found in " << sp.mm_rel;
    for (const std::string& kname : requested_kernels) {
      EXPECT_TRUE(defined_kernels.count(kname) > 0)
          << sp.mm_rel << " requests Metal kernel '" << kname << "' not defined in " << sp.metal_rel;
    }
  }
}

TEST(MetalShaders, AddressSpacesAndConstantBufferOffsets) {
  const fs::path root(SONAR_TEST_SOURCE_DIR);
  const std::vector<std::pair<const char*, const char*>> pairs = {
      {"libs/sim/src/synth_metal.metal", "libs/sim/src/synth_metal.mm"},
      {"libs/sim/src/reverb_metal.metal", "libs/sim/src/reverb_metal.mm"},
      {"libs/dsp/src/pulse_compression_metal.metal", "libs/dsp/src/pulse_compression_metal.mm"},
      {"libs/recon/src/backproject_metal.metal", "libs/recon/src/backproject_metal.mm"},
      {"libs/detect/src/cfar_metal.metal", "libs/detect/src/cfar_metal.mm"},
      {"libs/live/src/live_metal.metal", "libs/live/src/live_metal.mm"},
      {"libs/sim/src/passive_metal.metal", "libs/sim/src/passive_metal.mm"},   // sonar-jc0k
      {"libs/sim/src/mesh_metal.metal", "libs/sim/src/mesh_metal.mm"},         // sonar-jc0k
  };

  const std::string ds_raw = read_text_file(root / "libs/core/include/sonar/core/ds_float.hpp");
  const auto host_marker = ds_raw.find("// BEGIN_SONAR_DS_HOST_ONLY");
  ASSERT_NE(host_marker, std::string::npos);
  const std::string ds_msl = strip_comments(ds_raw.substr(0, host_marker));

  // SONAR_DS_ADDRESS_CONST must only qualify DsProfileHeader& (bound as constant buffer 10 at offset 0).
  const std::regex const_macro_re(R"RE(SONAR_DS_ADDRESS_CONST\s+([A-Za-z0-9_]+)\s*&)RE");
  for (std::sregex_iterator it(ds_msl.begin(), ds_msl.end(), const_macro_re), end; it != end; ++it) {
    EXPECT_EQ((*it)[1].str(), "DsProfileHeader")
        << "SONAR_DS_ADDRESS_CONST used on non-constant-buffer type " << (*it)[1].str();
  }

  const std::regex attr_re(R"RE(\[\[[A-Za-z0-9_]+(?:\([^)]*\))?\]\])RE");
  const std::regex fn_re(
      R"RE((?:SONAR_DS_INLINE|inline|static\s+inline|kernel)\s+[A-Za-z0-9_:<>]+\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)\s*\{)RE");
  const std::regex addr_re(
      R"RE(\b(?:device|constant|thread|threadgroup|SONAR_DS_ADDRESS_CONST|SONAR_DS_ADDRESS_DEVICE|SONAR_DS_ADDRESS_DEVICE_IN|SONAR_DS_ADDRESS_THREAD|SONAR_DS_ADDRESS_THREAD_CONST)\b)RE");

  std::vector<std::pair<std::string, std::string>> sources;
  sources.emplace_back("libs/core/include/sonar/core/ds_float.hpp", ds_msl);
  // sonar-jc0k: the headers whose arithmetic the Metal shaders and the host emulation share.
  for (const char* h : {"libs/sim/include/sonar/sim/passive_float.hpp", "libs/sim/include/sonar/sim/mesh_float.hpp",
                        "libs/sim/include/sonar/sim/conv_fft_float.hpp"}) {
    sources.emplace_back(h, strip_comments(read_text_file(root / h)));
  }
  for (const auto& pr : pairs) {
    sources.emplace_back(pr.first, strip_comments(read_text_file(root / pr.first)));
  }

  int checked_params = 0;
  for (const auto& [rel, code] : sources) {
    const std::string clean = std::regex_replace(code, attr_re, "");
    for (std::sregex_iterator it(clean.begin(), clean.end(), fn_re), end; it != end; ++it) {
      const std::string fn_name = (*it)[1].str();
      const std::string plist = (*it)[2].str();
      std::stringstream ss(plist);
      std::string param;
      while (std::getline(ss, param, ',')) {
        if (param.find('*') != std::string::npos || param.find('&') != std::string::npos) {
          ++checked_params;
          EXPECT_TRUE(std::regex_search(param, addr_re))
              << "Unqualified pointer/reference parameter in " << rel << "::" << fn_name << ": " << param;
        }
      }
    }
  }
  EXPECT_GE(checked_params, 290);

  // Every constant [[buffer(i)]] in a .metal kernel must only be bound with offset:0 in its .mm dispatcher.
  const std::regex kernel_re(R"RE(\bkernel\s+void\s+([A-Za-z0-9_]+)\s*\(([^)]*)\))RE");
  const std::regex buf_param_re(R"RE(\b(constant|device)\b[^,]*\[\[buffer\((\d+)\)\]\])RE");
  const std::regex set_buf_re(R"RE(setBuffer\s*:[^\]\n]+?\boffset\s*:\s*([^\s\]]+)\s+atIndex\s*:\s*(\d+))RE");

  int checked_bindings = 0;
  for (const auto& [metal_rel, mm_rel] : pairs) {
    const std::string mcode = strip_comments(read_text_file(root / metal_rel));
    const std::string mmcode = strip_comments(read_text_file(root / mm_rel));
    std::set<int> const_indices;
    for (std::sregex_iterator kit(mcode.begin(), mcode.end(), kernel_re), kend; kit != kend; ++kit) {
      const std::string kparams = (*kit)[2].str();
      for (std::sregex_iterator bit(kparams.begin(), kparams.end(), buf_param_re), bend; bit != bend; ++bit) {
        if ((*bit)[1].str() == "constant") {
          const_indices.insert(std::stoi((*bit)[2].str()));
        }
      }
    }
    for (std::sregex_iterator sit(mmcode.begin(), mmcode.end(), set_buf_re), send; sit != send; ++sit) {
      const std::string off_expr = (*sit)[1].str();
      const int idx = std::stoi((*sit)[2].str());
      ++checked_bindings;
      if (off_expr != "0") {
        EXPECT_EQ(const_indices.count(idx), 0U)
            << mm_rel << " binds non-zero dynamic offset '" << off_expr << "' to constant buffer(" << idx << ") in "
            << metal_rel;
      }
    }
  }
  EXPECT_GE(checked_bindings, 270);
}

TEST(MetalRuntime, QueriesAndDispatchContracts) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  EXPECT_TRUE(metal_compiled());
  if (!metal_available()) {
    EXPECT_EQ(metal_device_count(), 0);
    EXPECT_STREQ(metal_device_name(0), "");
    return;
  }
  EXPECT_GT(metal_device_count(), 0);
  EXPECT_STRNE(metal_device_name(0), "");

  // End-to-end execution against Backend::Host on Apple Silicon GPU!
  PingRecord rec_host;
  rec_host.environment.sound_speed = 1500.0;
  rec_host.transmit.waveform.type = WaveformType::Lfm;
  rec_host.transmit.waveform.f_start = 20000.0;
  rec_host.transmit.waveform.f_stop = 30000.0;
  rec_host.transmit.waveform.duration = 0.004;
  rec_host.transmit.waveform.amplitude = 1.0;
  rec_host.geometry.rx.resize(4);
  for (int i = 0; i < 4; ++i) {
    rec_host.geometry.rx[static_cast<std::size_t>(i)].lever_arm = {0.0, i * 0.03, 0.0};
  }
  rec_host.samples.resize(4, 512, SampleKind::ComplexBaseband);
  rec_host.samples.sample_rate = 40000.0;
  rec_host.samples.center_frequency = 25000.0;
  rec_host.samples.start_time = 0.01;
  PingRecord rec_metal = rec_host;

  sim::SynthPath sp{};
  sp.q = {18.0, 2.0, 0.0};
  sp.p = sp.q;
  sp.amp_re = 1.0f;
  sim::synthesize_into(Backend::Host, rec_host, {sp});
  sim::synthesize_into(Backend::Metal, rec_metal, {sp});
  for (std::size_t i = 0; i < rec_host.samples.data.size(); ++i) {
    EXPECT_NEAR(rec_metal.samples.data[i], rec_host.samples.data[i], 1.0e-4f);
  }
  // The HFM re-seed interval (sonar-td8u) reaches the shader: an HFM echo at intervals 4 and 16, Metal against host at
  // the SAME interval (the defaults differ: 8 on host, 4 on Metal), and Metal's default (0) against host at 4.
  for (int interval : {4, 16, 0}) {
    PingRecord h = rec_host;
    h.transmit.waveform.type = WaveformType::Hfm;
    std::fill(h.samples.data.begin(), h.samples.data.end(), 0.0f);
    PingRecord m = h;
    sim::SynthParams hp = sim::params_from_record(h);
    hp.hfm_reseed_interval = interval == 0 ? sim::kHfmReseedLegacy : interval;   // the host at Metal's default for 0
    sim::SynthParams mp = hp;
    mp.hfm_reseed_interval = interval;
    sim::synthesize_into(Backend::Host, h, {sp}, &hp);
    sim::synthesize_into(Backend::Metal, m, {sp}, &mp);
    for (std::size_t i = 0; i < h.samples.data.size(); ++i) {
      EXPECT_NEAR(m.samples.data[i], h.samples.data[i], 1.0e-4f) << "interval " << interval;
    }
  }

  dsp::PulseCompressionOptions pc_opt;
  dsp::pulse_compress(rec_host, pc_opt, Backend::Host);
  dsp::pulse_compress(rec_metal, pc_opt, Backend::Metal);
  for (std::size_t i = 0; i < rec_host.samples.data.size(); ++i) {
    EXPECT_NEAR(rec_metal.samples.data[i], rec_host.samples.data[i], 1.0e-3f);
  }

  const std::vector<const PingRecord*> p_host{&rec_host}, p_metal{&rec_metal};
  const recon::BpInputs in_host = recon::make_inputs(p_host);
  const recon::BpInputs in_metal = recon::make_inputs(p_metal);
  const std::vector<Vec3d> pts = {{18.0, 2.0, 0.0}, {19.0, 0.0, 0.0}};
  recon::BpOptions bp_opt;
  std::vector<std::complex<float>> img_host(2), img_metal(2);
  recon::backproject(Backend::Host, in_host, pts, bp_opt, img_host.data());
  recon::backproject(Backend::Metal, in_metal, pts, bp_opt, img_metal.data());
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_NEAR(img_metal[i].real(), img_host[i].real(), 1.0e-3f);
    EXPECT_NEAR(img_metal[i].imag(), img_host[i].imag(), 1.0e-3f);
  }

  std::vector<float> pwr(64, 1.0f);
  pwr[32] = 50.0f;
  std::vector<unsigned char> det_h(64), det_m(64);
  detect::CfarOptions co{1e-4, 2, 8};
  detect::cfar(Backend::Host, pwr.data(), 1, 64, co, det_h.data());
  detect::cfar(Backend::Metal, pwr.data(), 1, 64, co, det_m.data());
  EXPECT_EQ(det_m, det_h);

  // Reverberation series with spatially modulated K-texture deviates: Metal matches Host!
  sim::ReverbParams rp{};
  rp.sample_rate = 8000.0;
  rp.n_samples = 64;
  rp.start_time = 0.01;
  rp.time0 = 0.0;
  rp.center_frequency = 15000.0;
  rp.sound_speed = 1500.0;
  rp.n_azimuth = 8;
  rp.decimation = 1;
  rp.n_low = 128;
  rp.velocity = {2.0, -0.5, 0.0};
  const std::vector<double> r_coarse = {0.0, 0.1};
  const std::vector<double> r_dens = {120.0, 40.0};
  sim::ReverbPower rpow{r_coarse.data(), 2, r_dens.data(), 1, nullptr, nullptr};
  std::vector<double> r_norm(static_cast<std::size_t>(8 * 2 * 128));
  for (std::size_t i = 0; i < r_norm.size(); ++i) {
    const double tex = 0.5 + 1.8 * static_cast<double>((i / 32) % 5) * 0.25;
    r_norm[i] = tex * std::sin(0.37 * static_cast<double>(i + 1));
  }
  const std::vector<std::complex<double>> r_pulse = {{1.0, 0.0}, {0.5, 0.2}, {-0.2, 0.4}};
  const std::vector<double> r_off = {0.0, -0.05, 0.0, 0.0, 0.05, 0.0};
  std::vector<float> rev_h(2 * 2 * 64, 0.0f), rev_m(2 * 2 * 64, 0.0f);
  sim::reverb_series(Backend::Host, rp, rpow, r_norm.data(), 8, r_pulse.data(), 3, r_off.data(), 2, rev_h.data());
  sim::reverb_series(Backend::Metal, rp, rpow, r_norm.data(), 8, r_pulse.data(), 3, r_off.data(), 2, rev_m.data());
  for (std::size_t i = 0; i < rev_h.size(); ++i) {
    EXPECT_NEAR(rev_m[i], rev_h[i], 1.0e-3f);
  }

  // Cached Doppler hypothesis compression on Metal matches Host.
  {
    PingRecord lfm_base;
    lfm_base.environment.sound_speed = 1500.0;
    lfm_base.transmit.waveform.type = WaveformType::Lfm;
    lfm_base.transmit.waveform.f_start = 6000.0;
    lfm_base.transmit.waveform.f_stop = 10000.0;
    lfm_base.transmit.waveform.duration = 0.01;
    lfm_base.geometry.rx.resize(2);
    lfm_base.geometry.rx[0].lever_arm = {-0.05, 0.0, 0.0};
    lfm_base.geometry.rx[1].lever_arm = {0.05, 0.0, 0.0};
    lfm_base.geometry.rx[0].boresight = {0.0, 1.0, 0.0};
    lfm_base.geometry.rx[1].boresight = {0.0, 1.0, 0.0};
    lfm_base.samples.resize(2, 128, SampleKind::ComplexBaseband);
    lfm_base.samples.sample_rate = 8000.0;
    lfm_base.samples.center_frequency = 8000.0;
    for (std::size_t i = 0; i < lfm_base.samples.data.size(); ++i) {
      lfm_base.samples.data[i] = static_cast<float>(std::sin(0.17 * static_cast<double>(i)));
    }
    live::DopplerOptions dopt;
    dopt.mode = live::DopplerMode::SweepBank;
    dopt.hypotheses = 3;
    dopt.step = 4.0;
    const live::DopplerPlan dplan = live::plan_doppler(lfm_base, {-0.1, 0.1}, dopt);
    live::DopplerProfile dprof{};
    const auto dbank = live::cached_doppler_filter_bank(lfm_base, dplan, dprof);
    PingRecord trial_h = lfm_base, trial_m = lfm_base;
    live::compress_with_cached_filter(trial_h, *dbank, 0, Backend::Host, 0, &dprof);
    live::compress_with_cached_filter(trial_m, *dbank, 0, Backend::Metal, 0, &dprof);
    for (std::size_t i = 0; i < trial_h.samples.data.size(); ++i) {
      EXPECT_NEAR(trial_m.samples.data[i], trial_h.samples.data[i], 1.0e-3f);
    }
  }
#else
  EXPECT_FALSE(metal_compiled());
  EXPECT_FALSE(metal_available());
  EXPECT_EQ(metal_device_count(), 0);
  EXPECT_STREQ(metal_device_name(0), "");
  EXPECT_STREQ(metal_device_name(-1), "");

  EXPECT_THROW({ SlabAllocator slab(Backend::Metal); }, std::runtime_error);

  // Synthesis & reverberation throw clean SONAR_HAVE_METAL=OFF error.
  sim::SynthParams sp{};
  sp.sound_speed = 1500.0;
  sp.sample_rate = 10000.0;
  sp.n_samples = 64;
  sp.waveform.type = 0;
  sp.waveform.f_start = 1000.0;
  sp.waveform.duration = 0.002;
  std::vector<sim::SynthElement> rx(1);
  std::vector<sim::SynthPath> paths(1);
  paths[0].q = {10.0, 0.0, 0.0};
  paths[0].p = {10.0, 0.0, 0.0};
  std::vector<float> synth_out(64, 0.0f);
  try {
    sim::synthesize(Backend::Metal, sp, rx, paths, synth_out.data());
    FAIL() << "Expected std::runtime_error for Backend::Metal when SONAR_HAVE_METAL=OFF";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("SONAR_HAVE_METAL=OFF"), std::string::npos);
  }

  sim::ReverbParams rp{};
  rp.sample_rate = 8000.0;
  rp.n_samples = 32;
  rp.center_frequency = 15000.0;
  rp.sound_speed = 1500.0;
  rp.n_azimuth = 4;
  rp.decimation = 1;
  rp.n_low = 64;
  const std::vector<double> r_coarse = {0.0, 0.1};
  const std::vector<double> r_dens = {10.0, 10.0};
  sim::ReverbPower rpow{r_coarse.data(), 2, r_dens.data(), 1, nullptr, nullptr};
  const std::vector<double> r_norm(4 * 2 * 64, 0.5);
  const std::vector<std::complex<double>> r_pulse = {{1.0, 0.0}};
  const std::vector<double> r_off = {0.0, 0.0, 0.0};
  std::vector<float> rev_out(2 * 32, 0.0f);
  try {
    sim::reverb_series(Backend::Metal, rp, rpow, r_norm.data(), 4, r_pulse.data(), 1, r_off.data(), 1, rev_out.data());
    FAIL() << "Expected std::runtime_error for reverb_series Backend::Metal when SONAR_HAVE_METAL=OFF";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("SONAR_HAVE_METAL=OFF"), std::string::npos);
  }

  // DSP baseband & pulse compression throw clean SONAR_HAVE_METAL=OFF error.
  PingRecord rec;
  rec.environment.sound_speed = 1500.0;
  rec.transmit.waveform.type = WaveformType::Cw;
  rec.transmit.waveform.f_start = 5000.0;
  rec.transmit.waveform.f_stop = 5000.0;
  rec.transmit.waveform.duration = 0.002;
  rec.geometry.rx.resize(1);
  rec.samples.resize(1, 64, SampleKind::RealPassband);
  rec.samples.sample_rate = 25000.0;
  EXPECT_THROW(dsp::to_baseband(rec, {}, Backend::Metal), std::runtime_error);

  rec.samples.resize(1, 64, SampleKind::ComplexBaseband);
  rec.samples.center_frequency = 5000.0;
  EXPECT_THROW(dsp::pulse_compress(rec, {}, Backend::Metal), std::runtime_error);

  // Backprojection & BpSession throw clean SONAR_HAVE_METAL=OFF error.
  const std::vector<const PingRecord*> pings{&rec};
  const recon::BpInputs bp_in = recon::make_inputs(pings);
  const std::vector<Vec3d> pts{{5.0, 0.0, 0.0}};
  std::complex<float> px{};
  EXPECT_THROW(recon::backproject(Backend::Metal, bp_in, pts, {}, &px), std::runtime_error);
  recon::BpSession session(bp_in);
  EXPECT_THROW(session.backproject(Backend::Metal, pts, {}, &px), std::runtime_error);

  // CFAR throws clean SONAR_HAVE_METAL=OFF error.
  std::vector<float> pwr(32, 1.0f);
  std::vector<unsigned char> det(32, 0);
  EXPECT_THROW(detect::cfar(Backend::Metal, pwr.data(), 1, 32, {}, det.data()), std::runtime_error);

  // Multiscale detector and SBL DOA throw clean SONAR_HAVE_METAL=OFF error.
  live::DetectorPlan plan;
  plan.scales.push_back(live::DetectorScale{0, 1.0, 1.0, 1.0, 1.0, 1e-4, 10.0, {1.0}});
  live::DetectorCells cells_out;
  EXPECT_THROW(live::multiscale_cells(Backend::Metal, pwr.data(), 32, 0, pwr.data(), 1, 32, 2, 8, plan, cells_out),
               std::runtime_error);

  live::DoaFrame doa_f;
  doa_f.n_channels = 4;
  doa_f.n_snapshots = 1;
  doa_f.frequencies = {5000.0};
  doa_f.snapshots = {{1.0, 0.0}, {0.5, 0.5}, {-0.5, 0.5}, {0.0, -1.0}};
  live::DoaOptions doa_opt;
  doa_opt.backend = Backend::Metal;
  EXPECT_THROW(live::sbl(doa_f, {-0.15, -0.05, 0.05, 0.15}, 1500.0, {-0.2, 0.0, 0.2}, doa_opt), std::runtime_error);

  // Cached Doppler hypothesis compression throws clean SONAR_HAVE_METAL=OFF error.
  {
    PingRecord lfm_base;
    lfm_base.environment.sound_speed = 1500.0;
    lfm_base.transmit.waveform.type = WaveformType::Lfm;
    lfm_base.transmit.waveform.f_start = 6000.0;
    lfm_base.transmit.waveform.f_stop = 10000.0;
    lfm_base.transmit.waveform.duration = 0.01;
    lfm_base.geometry.rx.resize(2);
    lfm_base.geometry.rx[0].lever_arm = {-0.05, 0.0, 0.0};
    lfm_base.geometry.rx[1].lever_arm = {0.05, 0.0, 0.0};
    lfm_base.geometry.rx[0].boresight = {0.0, 1.0, 0.0};
    lfm_base.geometry.rx[1].boresight = {0.0, 1.0, 0.0};
    lfm_base.samples.resize(2, 128, SampleKind::ComplexBaseband);
    lfm_base.samples.sample_rate = 8000.0;
    lfm_base.samples.center_frequency = 8000.0;
    live::DopplerOptions dopt;
    dopt.mode = live::DopplerMode::SweepBank;
    dopt.hypotheses = 3;
    dopt.step = 4.0;
    const live::DopplerPlan dplan = live::plan_doppler(lfm_base, {-0.1, 0.1}, dopt);
    live::DopplerProfile dprof{};
    const auto dbank = live::cached_doppler_filter_bank(lfm_base, dplan, dprof);
    try {
      live::compress_with_cached_filter(lfm_base, *dbank, 0, Backend::Metal, 0, &dprof);
      FAIL() << "Expected std::runtime_error for Backend::Metal when SONAR_HAVE_METAL=OFF";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("SONAR_HAVE_METAL=OFF"), std::string::npos);
    }
  }
#endif
}

}  // namespace
}  // namespace sonar

namespace sonar {
TEST(MetalProfile, WrappedBearingAndSingleSectorMatchHost) {
  recon::BpProfileTable p{};
  p.n_zs = p.nz = 1;
  p.nr = 2;
  p.dzs = p.dz = 1;
  p.dr = 10;
  p.c_ref = 1500;
  p.az_periodic = 1;
  p.daz = std::acos(-1.) / 2.;
  float excess[] = {0, 0, .001f, .001f, .002f, .002f, .003f, .003f};
  float dsin[] = {0, 0, .01f, .01f, .02f, .02f, .03f, .03f};
  p.excess = excess;
  p.dsin = dsin;
  const Vec3d sensor{};
  for (int count : {1, 4}) {
    p.n_az = count;
    const auto hdr = recon::pack_profile_header(p);
    for (const Vec3d x : {Vec3d{4, -4, 0}, Vec3d{0, 5, 0}, Vec3d{-4, -4, 0}}) {
      double launch = 0;
      const double t = recon::profile_time(p, sensor, x, launch);
      ds_float angle{};
      const auto delay = ds_profile_time_core(hdr, excess, dsin, ds_vec3_from_double(sensor), ds_vec3_from_double(x), angle);
      EXPECT_NEAR(ds_to_double(delay), t, 1e-9);
      EXPECT_NEAR(ds_to_double(angle), launch, 1e-8);
      if (x.x > 0) { EXPECT_NEAR(t - norm(x) / p.c_ref, count == 1 ? 0. : .0015, 1e-9); }
    }
  }
}
}  // namespace sonar
