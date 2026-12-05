#!/usr/bin/env python3
"""Example 3a of docs/handoff/EXAMPLES.md: a Mills-cross FLS in wide mode (the default) and in narrow mode.

    PYTHONPATH=python python3 docs/handoff/examples/fls_mills_cross.py

The scene is configs/scenarios/fls_120k_cross_narrow_avoidance.yaml: three obstacles dead ahead whose slant ranges
differ by 0.2 m, at 7.5 deg up, level and 7.5 deg down. Wide mode (fls_120k_cross's default, `transmit.schedule:
[[wide]]`) sends the 20 deg beam on every ping: one ping gives range and bearing, no elevation. Narrow mode
(`[[n1], [n2], [n3], [n4]]`, the scene's choice) steers the whole line's 5 deg beam across four pings, and
recon/mills_cross.py `narrow_elevation` reads each pixel's elevation from its levels across the cycle.
"""
import time
import warnings

import numpy as np

from gpusonar import recon
from gpusonar.config import load_scenario_config
from gpusonar.recon import mills_cross
from gpusonar.sim import run_scenario

warnings.simplefilter("ignore")
cfg = load_scenario_config("fls_120k_cross_narrow_avoidance")
ranges = np.arange(58.5, 61.5, 0.01)                         # m
bearings = np.radians(np.arange(-2.0, 2.0, 0.1))
truth = {it["label"]: it["positions"][0] for it in cfg["scene"]}

# Wide mode: the same scene with the default schedule, one ping.
wide = dict(cfg, sonar_overrides={**cfg["sonar_overrides"], "transmit": {"schedule": [["wide"]]}},
            pings={"count": 1, "interval": 0.15})
t0 = time.perf_counter()
img = recon.fan_image(run_scenario(wide).records, ranges, bearings, window="hann").image
k, j = np.unravel_index(np.argmax(np.abs(img)), img.shape)
print(f"wide: one ping, {time.perf_counter() - t0:.1f} s; strongest echo at {ranges[k]:.2f} m, "
      f"{np.degrees(bearings[j]):+.1f} deg: range and bearing only, no elevation")

# Narrow mode: one steer cycle (four pings), one image a ping, elevation from the levels across the cycle.
t0 = time.perf_counter()
records = run_scenario(cfg).records
# One fan, fixed in the world (ownship motion out). The Hann replica window lowers the range sidelobes: with the
# three echoes 0.2 m apart, the rectangular replica lets the level echo's sidelobes into the others' pixels and the
# float read 8.94 deg for 7.50 (measured here); with Hann 7.62. Hann is cycle_images' default since sonar-z7v9.
images = mills_cross.cycle_images(records, ranges, bearings, replica_window="hann")
est = mills_cross.narrow_elevation(images, records)
both = mills_cross.combine_steers(images)
print(f"narrow: {len(records)} pings (steers {est.steers_deg} deg), {time.perf_counter() - t0:.1f} s")
sonar = np.asarray(records[0].rx_positions()).mean(axis=0)
for label, pos in truth.items():
    r_true = float(np.linalg.norm(np.asarray(pos) - sonar))
    i = int(np.argmin(np.abs(ranges - r_true)))
    sl = slice(max(i - 5, 0), i + 6)
    k, j = np.unravel_index(np.argmax(both[sl]), both[sl].shape)
    k += sl.start
    print(f"  {label:16s} range {ranges[k]:.2f} m: elevation {-np.degrees(est.elevation_rad[k, j]):+.2f} deg up "
          f"(truth {np.degrees(np.arcsin((sonar[2] - pos[2]) / r_true)):+.2f}), depth {est.depth_m[k, j]:.2f} m "
          f"(truth {pos[2]:.2f})")
