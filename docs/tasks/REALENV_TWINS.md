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
- **On the `refracted` tier the relief is N x 2-D** (since sonar-mrjd; before, that tier had a flat bed, D-332, and the
  relief reached only the bottom reverberation and the scatterer seabed): the curved paths to targets reflect from each
  bearing's section of the bed (`sim/refraction_bed.py`, `docs/tasks/FLS_REFRACTION.md` "A sloping bed and real
  bathymetry"); the out-of-plane turn of a cross-slope reflection is not carried, and the bistatic bottom reverberation
  takes the tier's paths that touch no bed (its default). `sas_auv_mesh_multipath_realenv` has no relief.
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

One ping of each (the first), host engine (C++), one core, `tools/realenv_compare.py --pings 1 --backend host`
(2026-12-08, ours). "Arrivals" are the eigenrays from the projector (for the two passive scenes: from the array) to the
first scene point or source, counted within 30 dB of the strongest; "SNR" is the beamformed output SNR of
`tests/python/test_long_range.py` (the measure its bounds pin for the bases). Worst first (largest change):

| Twin | Record energy (dB) | Arrivals within 30 dB, spread, strongest, summed | Output SNR (dB) |
| --- | --- | --- | --- |
| `flank_target_5km_realenv` | -18.59 -> -15.83 (+2.76) | 39 -> 48; 237.7 -> 173.8 ms; -73.98 -> -67.43 dB (+6.55); -61.51 -> -59.57 dB (+1.94) | **23.86 -> 34.37 (+10.51)** |
| `flank_passive_moving_ships_realenv` | 6.95 -> 12.87 (**+5.92**) | 2 -> 16 (a bed now returns); 0.18 -> 94.7 ms; -70.88 -> -66.07 dB; -67.87 -> -62.35 dB (+5.52) | n/a (passive) |
| `asiaex_dahl_2004_realenv` | -15.38 -> -15.04 (+0.34) | 5 -> 2; 36.7 -> 11.9 ms; -53.40 -> -52.24 dB; -47.20 -> -50.07 dB (**-2.87**) | n/a (one-way) |
| `flank_trial_1000m_realenv` | -5.17 -> -4.23 (+0.94) | 28 -> 32; 54.0 -> 61.2 ms; -60.01 -> -59.16 dB; -48.53 -> -47.95 dB | 25.79 -> 27.33 (+1.54) |
| `flank_target_1km_realenv` | 20.09 -> 20.16 (+0.07) | 14 -> 16; 139.9 -> 115.5 ms; -60.01 -> -57.95 dB; -52.10 -> -52.80 dB | 28.20 -> 27.10 (-1.10) |
| `fls_120k_transit_realenv` | 7.99 -> 7.23 (**-0.76**) | 3 -> 3; 12.8 -> 14.0 ms; -47.56 -> -48.98 dB; -43.40 -> -44.33 dB (-0.93) | n/a |
| `fls_170k_traffic_realenv` | -12.70 -> -12.61 (+0.09) | 3 -> 3; 7.78 -> 7.75 ms; -52.07 -> -52.02 dB | n/a |
| `sas_auv_multipath_realenv` | -48.21 -> -48.18 (+0.03) | 7 -> 7; 29.3 -> 29.0 ms; -35.26 -> -35.01 dB | n/a |
| `sas_auv_mesh_multipath_realenv` | -27.52 -> -27.52 (0.00) | 7 -> 7; 33.2 -> 33.4 ms; -32.96 -> -32.96 dB | n/a |

Reading them (ours):
- The first arrival moves with the water: +8.2 ms at 5 km (3340.4 -> 3348.6 ms), +6.7 ms at 1 km in the slower winter
  water (668.1 -> 674.8 ms), -1.3 ms on the FLS transit in the faster summer layer.
- The 5 km summer twin is louder at the target (+6.6 dB strongest path, +10.5 dB output SNR). Why is not separated
  here: the downward-refracting profile, the sand bank and the bistatic reverberation over it all change at once
  (inferred candidates, not measured one by one); the
  base's SNR sits inside its pinned band (spherical +- 6 dB) and the twin's would not. The twins are not pinned: their
  numbers are measured once, here.
- The passive twin is the largest change in kind: the base has no bottom return (`deep_no_bottom_return`, two paths),
  the twin's shelf gives 16 paths over 95 ms and +5.9 dB of record energy.
- The ASIAEX twin keeps two of the base's five arrivals within 30 dB of the strongest (the refracting profile and the
  eigenray tier's surface treatment, which spreads the surface bounce, ours to separate; not separated here).
- The SAS and FLS records hardly move on the first ping (within 0.8 dB): the first SAS ping sees little of the targets
  (they lie abreast mid-track), the FLS relief acts only on the bottom reverberation, and the winter twins differ from
  their bases mostly by the speed itself. A per-ping or image-level comparison over the full runs is owed (GPU, below).
- Only one ping each: no detection or tracking statistics; the bases' own pinned detections are untouched (no base file
  changed).

## Run times on one core

One core, host engine, the first ping measured (`seconds` above); a full run extrapolated by the ping count (ours):

| Twin | Base, 1 ping | Twin, 1 ping | Twin, full run (pings) |
| --- | --- | --- | --- |
| `flank_target_5km_realenv` | 31.5 s | 1352 s | **22.5 min (1): over 10 min, GPU** |
| `fls_170k_traffic_realenv` | 84.4 s | 334 s | **about 45 min (8): GPU** |
| `fls_120k_transit_realenv` | 41.7 s | 235 s | **about 39 min (10): GPU** |
| `flank_passive_moving_ships_realenv` | 13.0 s | 178 s | **about 12 min (4): GPU** |
| `sas_auv_multipath_realenv` | 0.6 s | 3.3 s | about 5 min (90) |
| `flank_target_1km_realenv` | 8.9 s | 205 s | 3.4 min (1) |
| `flank_trial_1000m_realenv` | 5.1 s | 75.5 s | 1.3 min (1) |
| `sas_auv_mesh_multipath_realenv` | 2.4 s | 2.6 s | about 31 s (12) |
| `asiaex_dahl_2004_realenv` | 0.0 s | 1.0 s | about 20 s (20) |

The eigenray twins with relief cost 10 to 40 times their bases: the N x 2-D provider traces a profile per bearing
sector (`sim/bellhop.py` `along_profile`, own_rays), and the bistatic reverberation over relief traces per sector too.
The GPU job that measures every pair (`tests/python/test_realenv_twins.py`, opt-in):

```bash
GPUSONAR_ONLY="tests/python/test_realenv_twins.py" GPUSONAR_ONLY_ARGS="-s -k measure" GPUSONAR_REALENV_MEASURE=1 \
  GPUSONAR_REALENV_PINGS=2 bash tools/gpu_job.sh        # prints one "REALENV {json}" line per base and twin
```
