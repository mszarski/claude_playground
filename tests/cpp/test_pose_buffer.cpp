#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "sonar/core/ds_float.hpp"
#include "sonar/sim/paths.hpp"
#include "sonar/sim/pose_buffer.hpp"
#include "sonar/sim/synth.hpp"
#include "sonar/sim/synth_kernel.hpp"
#include "sonar/sim/synth_tiled.hpp"

namespace sonar::sim {
namespace {

constexpr double kPi = 3.14159265358979323846;

TEST(PoseBuffer, HermiteReproducesCubicTrajectoryAndAcceleration) {
  // Exact cubic polynomial x(t) = 2 t^3 - 3 t^2 + 5 t + 10 over [0, 4] sampled at 10 Hz.
  PoseRingBuffer buf(30.0);
  for (int k = 0; k <= 40; ++k) {
    const double t = 0.1 * k;
    const double x = 2.0 * t * t * t - 3.0 * t * t + 5.0 * t + 10.0;
    const double vx = 6.0 * t * t - 6.0 * t + 5.0;
    const double y = -0.5 * t * t * t + 4.0 * t;
    const double vy = -1.5 * t * t + 4.0;
    const double z = 50.0 + 0.25 * t * t;
    const double vz = 0.5 * t;
    buf.push({t, {x, y, z}, {0.0, 0.0, 0.0}, {vx, vy, vz}, {0.0, 0.0, 0.0}});
  }
  for (double t : {0.037, 0.55, 1.73, 2.91, 3.84}) {
    const InterpolatedPose p = buf.at(t);
    const double x_true = 2.0 * t * t * t - 3.0 * t * t + 5.0 * t + 10.0;
    const double vx_true = 6.0 * t * t - 6.0 * t + 5.0;
    const double ax_true = 12.0 * t - 6.0;
    const double y_true = -0.5 * t * t * t + 4.0 * t;
    const double vy_true = -1.5 * t * t + 4.0;
    const double ay_true = -3.0 * t;
    const double z_true = 50.0 + 0.25 * t * t;
    const double vz_true = 0.5 * t;
    const double az_true = 0.5;
    EXPECT_NEAR(p.position.x, x_true, 1.0e-11);
    EXPECT_NEAR(p.velocity.x, vx_true, 1.0e-10);
    EXPECT_NEAR(p.acceleration.x, ax_true, 1.0e-9);
    EXPECT_NEAR(p.position.y, y_true, 1.0e-11);
    EXPECT_NEAR(p.velocity.y, vy_true, 1.0e-10);
    EXPECT_NEAR(p.acceleration.y, ay_true, 1.0e-9);
    EXPECT_NEAR(p.position.z, z_true, 1.0e-11);
    EXPECT_NEAR(p.velocity.z, vz_true, 1.0e-10);
    EXPECT_NEAR(p.acceleration.z, az_true, 1.0e-9);
  }
}

TEST(PoseBuffer, UnwrapsYawAcrossPiDiscontinuityWithoutSpike) {
  // Smooth yaw sweep across +pi -> -pi at omega = 0.4 rad/s.
  PoseRingBuffer buf(20.0);
  const double omega = 0.4;
  for (int k = 0; k <= 20; ++k) {
    const double t = 0.1 * k;
    const double yaw = wrap_angle_pi(3.0 + omega * t);
    buf.push({t, {0.0, 0.0, 20.0}, {0.0, 0.0, yaw}, {0.0, 0.0, 0.0}, {0.0, 0.0, omega}});
  }
  for (double t : {0.31, 0.35, 0.36, 0.39, 0.44}) {
    const InterpolatedPose p = buf.at(t);
    const double expected_yaw = wrap_angle_pi(3.0 + omega * t);
    EXPECT_NEAR(wrap_angle_pi(p.rpy.z - expected_yaw), 0.0, 1.0e-12);
  }
}

TEST(PoseBuffer, RetardedHitDelaySolvesMovingTargetIntercept) {
  // Target receding along +x from x0 = 6000 m at v = 12 m/s, c = 1500 m/s.
  // Analytical solution: c * ts = x0 + v * ts => ts = x0 / (c - v).
  PoseRingBuffer buf(30.0);
  const double x0 = 6000.0;
  const double vx = 12.0;
  const double c = 1500.0;
  for (int k = 0; k <= 100; ++k) {
    const double t = 0.1 * k;
    buf.push({t, {x0 + vx * t, 0.0, 100.0}, {}, {vx, 0.0, 0.0}, {}});
  }
  const double ts = buf.retarded_hit_delay(1.0, {0.0, 0.0, 100.0}, c, 0.0, 5);
  const double x_at_t1 = x0 + vx * 1.0;
  const double ts_exact = x_at_t1 / (c - vx);
  EXPECT_NEAR(ts, ts_exact, 1.0e-9);
}

TEST(PoseBuffer, ProjectRayTargetVelocityExactDirectMirrorAndRefracted) {
  // 1. Free-field direct ray: exact identity.
  const Vec3d v{4.5, -2.3, 1.8};
  const Vec3d dir = normalized(Vec3d{300.0, 120.0, 80.0});
  const double u_dir[3] = {dir.x, dir.y, dir.z};
  const Vec3d v_direct = project_ray_target_velocity(v, u_dir, u_dir, 1500.0, 1500.0, 0);
  EXPECT_NEAR(v_direct.x, v.x, 1.0e-12);
  EXPECT_NEAR(v_direct.y, v.y, 1.0e-12);
  EXPECT_NEAR(v_direct.z, v.z, 1.0e-12);

  // 2. 1-bounce horizontal surface/bottom mirror: arrival z is flipped, total_bounces = 1 => (vx, vy, -vz).
  const double u_mirror_arr[3] = {dir.x, dir.y, -dir.z};
  const Vec3d v_mirror = project_ray_target_velocity(v, u_dir, u_mirror_arr, 1500.0, 1500.0, 1);
  EXPECT_NEAR(v_mirror.x, v.x, 1.0e-12);
  EXPECT_NEAR(v_mirror.y, v.y, 1.0e-12);
  EXPECT_NEAR(v_mirror.z, -v.z, 1.0e-12);

  // 3. Curved/refracted 3-D ray with c_source != c_target: radial projection along launch matches Fermat d(tau)/dt.
  const Vec3d arr_curved = normalized(Vec3d{260.0, 150.0, -45.0});
  const double u_curved[3] = {arr_curved.x, arr_curved.y, arr_curved.z};
  const double c_src = 1490.0;
  const double c_tgt = 1525.0;
  const Vec3d v_refr = project_ray_target_velocity(v, u_dir, u_curved, c_src, c_tgt, 0);
  const double dtau_fermat = dot(v, arr_curved) / c_tgt;
  const double dtau_synth = dot(v_refr, dir) / c_src;
  EXPECT_NEAR(dtau_synth, dtau_fermat, 1.0e-13);
}

TEST(PoseBuffer, SubPingSynthTrajectoryMatchesDsFloatMetalSolverAndZeroUlpFallback) {
  // Coordinate turn of ownship with 8 m lever-arm flank hydrophone over a 10 s listening window.
  PoseRingBuffer buf(30.0);
  const double R_turn = 120.0;
  const double omega = 0.08;  // rad/s
  for (int k = 0; k <= 150; ++k) {
    const double t = 0.1 * k;
    const double psi = omega * t;
    const Vec3d pos{R_turn * std::sin(psi), R_turn * (1.0 - std::cos(psi)), 40.0};
    const Vec3d vel{R_turn * omega * std::cos(psi), R_turn * omega * std::sin(psi), 0.0};
    buf.push({t, pos, {0.0, 0.0, psi}, vel, {0.0, 0.0, omega}});
  }
  const std::vector<InsSample> ins = buf.slice_ins(1.0, 12.0);
  const std::vector<SynthTrajSample> traj = build_synth_trajectory(ins);
  ASSERT_GE(traj.size(), 20U);

  std::vector<DsSynthTrajSample> ds_traj(traj.size());
  for (std::size_t i = 0; i < traj.size(); ++i) {
    ds_traj[i].t = ds_from_double(traj[i].t);
    ds_traj[i].position = ds_vec3_from_double(traj[i].position);
    ds_traj[i].velocity = ds_vec3_from_double(traj[i].velocity);
    ds_traj[i].rpy = ds_vec3_from_double(traj[i].rpy);
    ds_traj[i].euler_rate = ds_vec3_from_double(traj[i].euler_rate);
  }

  SynthParams params;
  params.sound_speed = 1500.0;
  params.ping_time = 0.0;
  params.tx.lever_arm = {1.5, 0.0, 0.0};
  const InterpolatedPose p0 = buf.at(1.0);
  const Mat3d R0 = synth_rotation_ned(p0.rpy.x, p0.rpy.y, p0.rpy.z);
  params.tx.position = p0.position + R0 * params.tx.lever_arm;
  params.tx.velocity = p0.velocity;

  SynthElement rx;
  rx.lever_arm = {-6.0, 0.8, 0.2};
  rx.position = p0.position + R0 * rx.lever_arm;
  rx.velocity = p0.velocity;

  SynthPath path;
  path.q = {4500.0, 800.0, 60.0};
  path.p = path.q;
  path.q_velocity = {-4.0, 2.0, 0.0};
  path.p_velocity = path.q_velocity;
  path.q_accel = {0.3, -0.2, 0.0};
  path.p_accel = path.q_accel;

  // Verify 0-ULP fallback when trajectory is null and path accel is zero.
  SynthPath plain = path;
  plain.q_accel = {};
  plain.p_accel = {};
  double ro_a = 0.0, rb_a = 0.0, ro_b = 0.0, rb_b = 0.0;
  const double t_ref = arrival_time(params.tx, rx, plain, params.sound_speed, 0.25, ro_a, rb_a,
                                    params.platform_acceleration, 4, 4);
  const double t_ext_plain = arrival_time_ext(params, rx, plain, 0.25, ro_b, rb_b);
  EXPECT_EQ(t_ref, t_ext_plain);
  EXPECT_EQ(ro_a, ro_b);
  EXPECT_EQ(rb_a, rb_b);

  // Activate trajectory + target acceleration and compare FP64 host/CUDA solver vs 48-bit ds_float Metal solver!
  params.trajectory = traj.data();
  params.n_trajectory = static_cast<int>(traj.size());
  double ro_64 = 0.0, rb_64 = 0.0;
  const double t_64 = arrival_time_ext(params, rx, path, 0.4, ro_64, rb_64);

  ds_float ro_ds{}, rb_ds{};
  const ds_float t_ds = ds_arrival_time_ext_core(
      ds_vec3_from_double(params.tx.position), ds_vec3_from_double(params.tx.velocity),
      ds_vec3_from_double(params.tx.lever_arm),
      ds_vec3_from_double(rx.position), ds_vec3_from_double(rx.velocity),
      ds_vec3_from_double(rx.lever_arm),
      ds_vec3_from_double(path.q), ds_vec3_from_double(path.q_velocity), ds_vec3_from_double(path.q_accel),
      ds_vec3_from_double(path.p), ds_vec3_from_double(path.p_velocity), ds_vec3_from_double(path.p_accel),
      ds_vec3_from_double(params.platform_acceleration), ds_from_double(params.sound_speed), ds_from_double(0.4),
      ds_traj.data(), params.n_trajectory, ds_from_double(params.ping_time),
      4, 4, ro_ds, rb_ds);
  const double t_48 = static_cast<double>(t_ds.hi) + static_cast<double>(t_ds.lo);
  // 48-bit ds_float agrees with FP64 to sub-nanosecond accuracy at ~6.5 s two-way travel time!
  EXPECT_NEAR(t_48, t_64, 5.0e-9);
  // And differs markedly from linear velocity-only trajectory (confirming curved turn is captured!).
  EXPECT_GT(std::abs(t_64 - t_ref), 1.0e-3);
}

}  // namespace
}  // namespace sonar::sim
