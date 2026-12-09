"""examples/flank_spline_profile.py (sonar-nye6, the owner 2026-12-09: a flank-array example of the curved profile traced
as the cubic itself): it runs (quick: coarse grids, no chain) and writes its figure; the spline and the c-linear profile
differ where the spline leaves the line (the overshoot, the ship's level) and agree where the profile is straight (a
spline through collinear knots is the line: the same TL to rounding). No Bellhop."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))


def test_the_example_answers_help():
    p = subprocess.run([sys.executable, str(ROOT / "examples" / "flank_spline_profile.py"), "--help"], capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0 and "--quick" in p.stdout


def test_the_example_runs_and_spline_and_linear_differ_where_they_should(tmp_path):
    """Quick run. Measured (ours, sonar-nye6): the spline's interior extremes 1526.44 m/s at 6.34 m and 1470.49 m/s at
    47.29 m (largest spline minus line -20.36 m/s at 46.95 m); the ship's one-way incoherent level -100.48 dB with the
    spline against -88.85 dB c-linear (-11.63 dB); TL spline minus linear median +8.2 dB on the quick grid. Bounds (set
    after measuring): the extremes within 0.05 m and 0.05 m/s; the ship at least 3 dB quieter with the spline; the figure
    written."""
    import flank_spline_profile as ex
    res = ex.run(tmp_path, quick=True)
    assert (tmp_path / "flank_spline_profile.png").stat().st_size > 10000
    ext = res["profile"]["extremes"]
    assert len(ext) == 2
    assert abs(ext[0]["depth_m"] - 6.34) < 0.05 and abs(ext[0]["speed_m_s"] - 1526.44) < 0.05
    assert abs(ext[1]["depth_m"] - 47.29) < 0.05 and abs(ext[1]["speed_m_s"] - 1470.49) < 0.05
    assert res["arrivals"]["spline_minus_linear_db"] <= -3.0
    assert "chain" not in res


def test_spline_and_linear_agree_where_the_profile_is_straight():
    """Collinear knots: the spline is the line, so the example's TL field is the c-linear one (incoherent, to 1e-6 dB)."""
    import flank_spline_profile as ex
    from gpusonar.sim import bellhop as bh
    kw = dict(depth=60.0, ssp_depth=[0.0, 15.0, 30.0, 60.0], ssp_speed=[1522.0, 1517.0, 1512.0, 1502.0],
              bottom_speed=1600.0, bottom_density=1.6, bottom_attenuation=0.4)
    rd, rr = np.arange(3.0, 58.0, 6.0), np.arange(200.0, 3001.0, 200.0)
    a = ex.tl_field(bh.OceanEnvironment(**kw), 5000.0, 10.0, rd, rr)
    b = ex.tl_field(bh.OceanEnvironment(ssp_interpolation="S", **kw), 5000.0, 10.0, rd, rr)
    ok = np.isfinite(a) & np.isfinite(b)
    assert ok.sum() > 0.9 * a.size and np.array_equal(np.isfinite(a), np.isfinite(b))
    assert np.max(np.abs(a[ok] - b[ok])) < 1e-6
