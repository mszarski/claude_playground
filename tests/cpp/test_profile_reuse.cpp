// Profile lookup reuse must preserve shadow rejection, signed azimuths and the arrival-time split.
#include <cmath>

#include <gtest/gtest.h>

#include "sonar/recon/backproject_kernel.hpp"

namespace sonar::recon {
namespace {

TEST(ProfileReuse, DistinctZeroWeightShadowStillRejects) {
  const float excess[] = {0.0F, static_cast<float>(kNaN)};
  const float dsin[] = {0.0F, 0.0F};
  BpProfileTable p{};
  p.c_ref = 1500.0;
  p.n_zs = 2;
  p.nz = p.nr = 1;
  p.excess = excess;
  p.dsin = dsin;
  double correction;
  EXPECT_TRUE(std::isnan(profile_time(p, {}, {}, correction)));
  p.zs_exact = 1;
  p.zs_nodes[1] = 1.0;
  EXPECT_EQ(profile_time(p, {}, {}, correction), 0.0);
  EXPECT_EQ(correction, 0.0);
  EXPECT_TRUE(std::isnan(profile_time(p, Vec3d(0., 0., 1.), {}, correction)));
}

TEST(ProfileReuse, SignedZeroSeparatesAzimuthBlocks) {
  const float excess[] = {0.0F, 0.001F};
  const float dsin[] = {0.0F, 0.0F};
  BpProfileTable p{};
  p.c_ref = 1500.0;
  p.n_zs = p.nz = p.nr = 1;
  p.z0 = 15.0;
  p.excess = excess;
  p.dsin = dsin;
  p.n_az = 2;
  p.daz = std::acos(-1.0);
  BpGroup g{};
  g.tx_pos.x = -0.0;
  g.sound_speed = p.c_ref;
  // x - tx gives +0 north, x - rx gives -0. atan2(+0, north) gives zero and pi.
  const auto r = reference_delay(g, Vec3d(-0.0, 0.0, 15.0), true, 0, {}, &p);
  EXPECT_EQ(r.r_tx, 15.0);
  EXPECT_EQ(r.tau, 0.01 + (0.01 + excess[1]));
}

TEST(ProfileReuse, MovingReceiverUsesThreeUpdatesThenEvaluatesAtArrival) {
  const float table[] = {0.0F, 0.0F};
  BpProfileTable p{};
  p.c_ref = 1500.0;
  p.n_zs = p.nz = 1;
  p.nr = 2;
  p.dr = 12000.;
  p.excess = p.dsin = table;
  BpGroup g{};
  g.sound_speed = p.c_ref;
  g.sample_rate = 16000.0;
  const Vec3d x(9000., 0., 0.);
  for (double offset : {0., 15.}) {
    g.rx_pos.x = offset;
    for (double speed : {0., 6.}) {
      g.rx_vel.x = speed;
      const auto r = reference_delay(g, x, false, 0, {}, &p);
      const auto rx_time = [&](double t) { return (x.x - (offset + speed * t)) / p.c_ref; };
      const double tx = x.x / p.c_ref;
      double tau = tx + rx_time(0.);
      for (int i = 0; i < 3; ++i) tau = tx + rx_time(tau);
      EXPECT_EQ(r.tau, tau);
      EXPECT_EQ(r.r_rx, p.c_ref * rx_time(tau));
      EXPECT_EQ(r.n0, static_cast<std::int64_t>(tau * g.sample_rate));
    }
  }
}

}  // namespace
}  // namespace sonar::recon
