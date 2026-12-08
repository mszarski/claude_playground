# Realistic-environment twins (`sonar-umqd`, 2026-12-08)

The owner's decision of 2026-12-08: "Add new twins, change nothing". 109 of the 132 shipped scenes had one sound
speed and every bed but the 3-D grids and range profiles was flat (`docs/tasks/VISUAL_REVIEW.md` section 5). Nothing
shipped was edited. Nine new files, `configs/scenarios/<base>_realenv.yaml`, sit beside a representative set of bases;
each differs from its base only in the water, the bed, and the tier that can carry them.

## What is not done, or weak, first

- **Every profile and every relief is illustrative (ours).** No site was measured and no climatology was read: the
  profiles are sound speeds by Mackenzie (1981, `acoustics.sound_speed`) from T(z) casts we wrote down to have the
  shape of a temperate shelf in late summer (a 6 to 10 m mixed layer at 16 to 16.5 deg C over a thermocline to 10.4 to
  11.4 deg C) or in winter (mixed to the bed at 8 to 9.5 deg C). The one exception in kind is `asiaex_dahl_2004_realenv`:
  its 1521 to 1528 m/s span is Dahl (2004) Fig. 3a's, read from the figure (via the reading note
  `docs/references/surface_forward_scatter_dahl_1996_2004.md`); its shape between those ends is ours, and that the fast
  end is at the surface is inferred, not read.
- **On the `refracted` tier the relief does not reach the paths to targets**: that tier has a flat bed (D-332), so the
  four FLS and SAS twins carry the relief only under the bottom reverberation (`geometry: bistatic`, the form that takes
  `bathymetry`) or the scatterer seabed. Their echoes from targets still bounce from a flat bed.
- **On the `eigenray` tier the relief is N x 2-D** (one depth profile per bearing, `propagation.bathymetry`): no ray
  leaves its bearing's plane (`docs/tasks/PROPAGATION_3D.md`).
- `sas_auv_mesh_multipath_realenv` and `asiaex_dahl_2004_realenv` have no relief: the first has nothing in its scene for
  a relief to act on, the second's site depth is printed flat (105 m) and none was invented.
- The five new `eigenray` scenes are not part of the own tracer's 35-scene Bellhop parity gate (D-355, D-361).
- Absorption keeps each base's single temperature (12 deg C in most), not the profile's.
- The 3-D figures, scene pages and WebGL pages of the nine are not drawn (GPU gallery run owed); the geometry diagrams
  are (`docs/scenarios/<name>.png`).

## The twins

| Twin | Base | Tier (base -> twin) | Water (ours unless said) | Bed |
| --- | --- | --- | --- | --- |
| `fls_120k_transit_realenv` | `fls_120k_transit` | image_source -> refracted | late summer, 1509.8 m/s at the surface to 1492.9 m/s at 60 m; 1503.8 m/s at the sonar (20 m) | 4 m sand-wave crest (Gaussian ridge, sigma 12 m) across the look 150 m ahead, under bistatic bottom reverberation |
| `fls_170k_traffic_realenv` | `fls_170k_traffic` | image_source -> refracted | winter, 1488.0 to 1489.0 m/s | plane shoaling 1 % ahead (60 to 55.5 m at 450 m), under bistatic bottom reverberation |
| `sas_auv_multipath_realenv` | `sas_auv_multipath` | image_source -> refracted | late summer, 1509.8 to 1495.2 m/s over 25 m; 1506.2 m/s at the sonar (10 m) | 1 degree across-track slope under the scatterer seabed (the base's level `slope` dropped, its flat-bed `truth` table dropped) |
| `sas_auv_mesh_multipath_realenv` | `sas_auv_mesh_multipath` | image_source -> refracted | winter, 1488.0 to 1488.4 m/s | flat (no relief, see above) |
| `flank_target_1km_realenv` | `flank_target_1km` | eigenray -> eigenray | late summer shelf, 1509.8 to 1493.2 m/s over 100 m, downward refracting; 1495.6 m/s at the array (30 m) | 12 m sand bank (sigma 80 m) across the line of sight at 600 m; N x 2-D paths, bistatic reverberation over it |
| `flank_target_5km_realenv` | `flank_target_5km` | eigenray -> eigenray | as the 1 km twin | 15 m sand bank (sigma 300 m) at 2.5 km |
| `flank_trial_1000m_realenv` | `flank_trial_1000m` | eigenray -> eigenray | winter, 1481.8 to 1482.3 m/s over 30 m | plane shoaling 30 to 26 m at 1000 m; N x 2-D paths, bistatic reverberation |
| `flank_passive_moving_ships_realenv` | `flank_passive_moving_ships` | image_source -> eigenray | late summer shelf, 1511.3 to 1493.7 m/s over 150 m; 1494.0 m/s at the array (80 m); the base has no bottom return | sand shoaling 1 % towards the ships (150 m at the array, about 118 m under the freighter) |
| `asiaex_dahl_2004_realenv` | `asiaex_dahl_2004` | image_source -> eigenray | 1528 m/s (0-10 m) to 1521 m/s at 105 m, shape ours inside Fig. 3a's span | flat, printed 105 m |

Two FLS, two SAS, three long-range active and two passive (one-way source) scenes. The FLS, SAS and long-range active
twins take `base:` (so they cannot drift from their bases); the two passive twins are full copies, because the base's
image-source keys `surface_z` and `max_order` do not belong to the eigenray tier and `base:` cannot remove a key. `tests/python/test_realenv_twins.py` holds each file to its base:
only environment, tier, propagation, the reverberation's geometry, the seabed's level `slope` and the flat-bed truth
may differ. No new key: every key the twins use is in `docs/CONFIGURATION.md`.

## Base against twin (measured once, ours)

RESULTS_PLACEHOLDER

## Run times on one core

TIMES_PLACEHOLDER
