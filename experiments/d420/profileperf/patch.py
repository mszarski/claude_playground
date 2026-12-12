from pathlib import Path
import os
h=Path("sonar/recon/backproject_kernel.hpp")
t=(Path(os.environ['ROOT'])/'libs/recon/include'/h).read_text()
def emit(name,s):
 p=Path(name)/h
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(s)
emit('base',t)
t=t.replace('    for (int cs = 0; cs < 2; ++cs) {','''    // With zero stride both planes read identical corners and the second has zero weight.
    // Keep distinct neighbours even at fs == 0 to preserve shadow-edge rejection.
    for (int cs = 0; cs < (ss == 0 ? 1 : 2); ++cs) {''')
emit('depth',t)
i=t.index('      for (int i = 0; i < 3; ++i) {',t.index('SONAR_INLINE RefDelay reference_delay'))
j=t.index('      Mat3d rot_h;',i)
t=t[:i]+'''      // Three updates plus a final evaluation at the arrival time. At an exact
      // fixed point the remaining evaluations would have identical inputs.
      for (int i = 0; i <= 3; ++i) {
        sensor = reference_position(g, tau, rot, trajectory_residual(g, ig, traj, tau));
        t_rx = profile_time(*profile, sensor, x, dsin_rx);
        if (i == 3) break;
        const double next = t_tx + t_rx;
        if (next == tau) break;
        tau = next;
        if (!std::isfinite(tau)) return no_path(r, tau);
      }
'''+t[j:]
emit('combined',t)
t=t.replace('    double dsin_rx;\n    double t_rx = profile_time(*profile, sensor, x, dsin_rx);','''    // Reuse the transmit leg when the two endpoints coincide. With azimuth
    // blocks, signed zero can change atan2, so preserve its sign as well.
    const bool colocated = sensor.x == g.tx_pos.x && sensor.y == g.tx_pos.y && sensor.z == g.tx_pos.z &&
                           (profile->n_az <= 1 || (std::signbit(sensor.x) == std::signbit(g.tx_pos.x) &&
                                                  std::signbit(sensor.y) == std::signbit(g.tx_pos.y)));
    double dsin_rx = dsin_tx;
    double t_rx = colocated ? t_tx : profile_time(*profile, sensor, x, dsin_rx);''')
emit('reuse',t)
