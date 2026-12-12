// Host-side packing of the backprojection's group and sound-speed profile table into the double-single structs the
// Metal kernel reads (sonar/core/ds_float.hpp). Shared by the Metal dispatcher (backproject_metal.mm) and the host
// emulation of the Metal kernel's arithmetic (recon::debug_delays with metal_arithmetic; sonar-cto5), so that the
// emulation is fed exactly what the GPU would be.
#pragma once

#include "sonar/core/ds_float.hpp"
#include "sonar/recon/backproject.hpp"

namespace sonar::recon {

static_assert(kMaxProfileKnots == SONAR_DS_MAX_PROFILE_KNOTS, "DsProfileHeader and BpProfileTable differ in size");

/// The ds_float part of a group (MetalBpGroup::ds).
inline DsBpGroup pack_ds_group(const BpGroup& g) {
  DsBpGroup m{};
  m.tx_pos = ds_vec3_from_double(g.tx_pos);
  m.tx_dir = ds_vec3_from_double(g.tx_dir);
  m.tx_plane_wave = g.tx_plane_wave;
  m.static_attitude = g.static_attitude;
  m.rx_pos = ds_vec3_from_double(g.rx_pos);
  m.rx_vel = ds_vec3_from_double(g.rx_vel);
  m.rx_rpy = ds_vec3_from_double(g.rx_rpy);
  m.rx_rates = ds_vec3_from_double(g.rx_rates);
  m.ref_lever = ds_vec3_from_double(g.ref_lever);
  m.rot0 = ds_mat3_from_double(g.rot0);
  m.sound_speed = ds_from_double(g.sound_speed);
  m.start_time = ds_from_double(g.start_time);
  m.sample_rate = ds_from_double(g.sample_rate);
  m.carrier = ds_from_double(g.carrier);
  m.traj_offset = g.traj_offset;
  m.traj_count = g.traj_count;
  m.traj_t0 = ds_from_double(g.traj_t0);
  m.traj_dt = ds_from_double(g.traj_dt);
  return m;
}

/// The profile table's scalars and knots as one constant buffer (the two float tables are uploaded as they are).
inline DsProfileHeader pack_profile_header(const BpProfileTable& p) {
  DsProfileHeader h{};
  h.n_zs = p.n_zs;
  h.n_az = p.n_az;
  h.az_periodic = p.az_periodic;
  h.az0 = static_cast<float>(p.az0);
  h.daz = static_cast<float>(p.daz);
  h.nz = p.nz;
  h.nr = p.nr;
  h.n_knots = p.n_knots;
  h.zs_exact = p.zs_exact;
  h.angle_margin = p.angle_margin;
  h.zs0 = ds_from_double(p.zs0);
  h.dzs = ds_from_double(p.dzs);
  h.z0 = ds_from_double(p.z0);
  h.dz = ds_from_double(p.dz);
  h.r0 = ds_from_double(p.r0);
  h.dr = ds_from_double(p.dr);
  h.c_ref = ds_from_double(p.c_ref);
  for (int i = 0; i < kMaxProfileKnots; ++i) {
    h.knot_z[i] = ds_from_double(p.knot_z[i]);
    h.knot_c[i] = ds_from_double(p.knot_c[i]);
    h.zs_nodes[i] = ds_from_double(p.zs_nodes[i]);
  }
  return h;
}

}  // namespace sonar::recon
