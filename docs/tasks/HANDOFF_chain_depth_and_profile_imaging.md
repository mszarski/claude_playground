# Hand-off B: the chain's ray depth under true echo timing, and imaging through a record-borne profile

Two faults the wave-10 integration found (2026-12-09). Both came from sonar-iiql. The owner's decision for that day:
"Ship A now, leave a detailed handoff for B". A turned both into opt-in switches, both off by default, so the chain
behaves as before wave 10. B is the fix in this document. Numbers below are ours, measured on the 4-core CPU host at
c52a76c (Bellhop of the build, `paths: bellhop` where named).

## 1. Ray depth takes record speed x time as arc length (`propagation.kernel_speed: record`)

**The switch.** `propagation.kernel_speed`: `source` (default) or `record`. It is read in `python/gpusonar/sim/propagation.py`
(`_kernel_speed_option`, `make_provider`, eigenray and eigenray3d tiers). With `record`, `provider.kernel_sound_speed` is
set, and `sim/bellhop.py` `_kernel_speed` (also used by `sim/bellhop3d.py`) builds each apparent position with the
record's speed.

**Why `record` is right.** The synthesis kernel (libs/sim synth.cpp) turns an apparent position's distance back into
time with the record's speed. With `source`, an echo lands at (c_src / c_record - 1) x range from its true time: 35 m
early at 8 km in Boston summer water (`docs/tasks/PROFILE_RANGE.md`).

**Fault.** With `record`, the depth estimates in refracting water get much worse, worst first (truth 150 m, own depth 225 m):

| test (case) | source (old timing) | record |
| --- | --- | --- |
| test_refraction_rays.py::test_bellhop_ping_through_the_true_profile_and_through_none (rays through the true profile, 6 km) | 148.5 m, sigma 3.8 | 296.9 m, sigma 7.0 |
| test_depth_range_sweep.py::test_a_cast_s_sigma_grows_with_range_and_with_distance_from_the_cast (stacked rows, 5 km) | 120.8 m; refraction sigma no_growth 332.7 < cast_here 580.4 < 10 km 919.3 | 331.6 m; 183.9 / 123.0 / 1865.9 (order broken) |
| test_multipath_depth.py::test_depth_in_refracting_water_from_bellhop_arrivals (flat pattern) | within 3 sigma | 270.4 m (3 sigma + 1 = 111.1) |

**What causes it.**
- The timing change is only 0.19 %: the record is at 1500 m/s, the source at 1497.16 m/s. That is about 11 m at 6 km,
  122 samples in the record.
- The chain's depth stages read the detection's range as record speed x one-way time and take it as the ray's arc
  length. Through the profile, the true arc is c_avg x time.
- Functions: Python `multipath_depth.geometry` / `estimate_detection` (`t_abs = 2 range / c_record`), `elevation.ray_depth`,
  `raytrace.ray_depth*`, `live.py`'s depth fusion; C++ `libs/live/src/chain.cpp` (`ray_depth`, `ray_depth_arcs`,
  `profile_depth_sigma`) and the multipath stage `core.live_multipath_detection`.
- Near the turning depth the ray depth is very sensitive to the arc length, so 11 m of arc moves the depth by about 150 m.
- The old timing hid this, because it placed echoes at c_src x t, which is close to the arc.
- The three tests also give the chain the geometric slant (`np.hypot(rng, target - own) + 1`), which matched the old timing.

**Proof.** A pytest plugin that undoes the fix makes all three pass, and nothing else differs between the two runs:
```python
import gpusonar.sim.bellhop as bh, gpusonar.sim.bellhop3d as b3
bh._kernel_speed = b3._kernel_speed = lambda provider, c_src: c_src
```

**Reproduce.** Set `"kernel_speed": "record"` in the test's `cfg["propagation"]` for (1) and (3). For (2), set it in
`tools/depth_range_sweep.py` `scenario()`'s propagation. Run with `GPUSONAR_BELLHOP=<bellhop.exe>`.

**Proposed fix.**
- Trace each ray by travel time, not arc length, in both engines: the depth stages should take the detection's two-way
  time and integrate ds = c(z) dt along the ray.
- For the multipath window, compute the expected time of each depth hypothesis through the profile instead of 2 r / c_record.
- Then give the three tests the record-consistent slant: c_record x the direct eigenray's time (`raytrace.eigenrays`).

## 2. Imaging through a record-borne profile (`imaging_profile.record_profile: true`)

**The switch.** `imaging_profile.record_profile`: default `false`. It is in both engines:
- Python: `live.py` `DEFAULTS`, `imaging_profile_choice`, `LiveChain._resolve_dynamic_imaging`, `cpp_chain_options`.
- C++: `libs/live` `ImagingProfileOptions::record_profile` in `chain.hpp`, `options.cpp` (`imaging_profile_record_profile`),
  `chain.cpp` (the per-ping cast in `process`), and `python/bindings/bind_live.cpp`.

Since sonar-iiql, records carry the scene's profile (`sonar.make_record`; `environment.profile_known: false` turns it off).
The shipped deployment files' `imaging_profile: {mode: scene}` then imaged every ping through it.

**Fault.** On `ssp_thermocline_static_trial_3row` with `paths: bellhop`, `n_beams: 0`, the strongest detection of all 4 pings
moved to the receive window's opening:
range 2425 to 2456 m (the target is at 2613 m), elevations +2.8, -8.1, -23.4, +0.8 deg; the same under `range_mapping`
auto or flat, `kernel_speed` either way, and Python or C++ laws.

With imaging off: 15.9 deg at 2611.6 m in every ping, the case the test was written for.

Failing test with the switch on: `test_refraction_rays.py::test_three_rows_far_lobe_in_a_deepening_thermocline_is_kept_out_by_the_rays_sector`,
line 390.

**Reproduce.** Add `record_profile: true` to `deploy["imaging_profile"]` in the test.

**Proposed fix.** Find why the profile tables (`core.LiveImagingProfile`, libs/live `imaging_profile.hpp`) put energy at the
window's opening (the fallback pixels where no boundary-free path exists, or the table's first range bin); clamp or taper
there, in both engines.

## Acceptance, then the default flip

1. These four tests pass UNCHANGED with both switches on (`kernel_speed: record`, `record_profile: true`), on both engines:
   the three of section 1 and the one of section 2. This needs only the tests' range input made record-consistent, as said in section 1.
2. No depth error is worse than with the switches off, on `tools/depth_range_sweep.py` and `tools/multipath_depth_study.py`.
3. The Boston summer range stays within the 12 km study's 20 m gate with `kernel_speed: record` (`tools/flank_12km_study.py`;
   `docs/tasks/PROFILE_RANGE.md`, the 9bacc68 runs).
4. Then flip both defaults. Bring the owner before -> after on the shipped scenes, worst first: the 12 km study, the depth sweep,
   test_live_cpp's lines and the gallery. Add a DECISIONS entry and re-pin only with the cause named.
