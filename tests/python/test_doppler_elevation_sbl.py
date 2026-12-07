"""Winning-hypothesis 3-D stacked-row elevation & SBL DOA demodulation (`sonar-itzy`) and
cross-Doppler / CW tone sidelobe prominence vetoes (`sonar-ef64`, `sonar-wntj`), verified equally
across Python (`gpusonar.live`) and C++ (`libs/live`).
"""

from __future__ import annotations

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import elevation, recon
from gpusonar.live import LiveChain
from gpusonar.sim import Scene, make_pose, simulate_ping
from gpusonar.sonar import SonarModel

core = gs.core
C = 1500.0


def _stacked_flank_3row(window=(430.0, 610.0), duration=0.5, f_start=6.0e+3, f_stop=10.0e+3) -> SonarModel:
    """3-row x 32-element stacked flank array with non-harmonic vertical row heights (-0.35, 0.0, +0.25 m)."""
    return SonarModel.load(
        "flank_32",
        {
            "array": {
                "layout": "stacked_lines",
                "count": 32,
                "pitch": 0.094,
                "rows": [{"up": -0.35}, {"up": 0.0}, {"up": 0.25}],
            },
            "transmit": {
                "waveform": {
                    "type": "lfm",
                    "f_start": float(f_start),
                    "f_stop": float(f_stop),
                    "duration": float(duration),
                    "window_alpha": 0.05,
                }
            },
            "receive": {"kind": "baseband", "sample_rate": 6.0e+3, "window": {"range": list(window)}},
        },
    )


def _tone_flank_1row(window=(300.0, 1800.0)) -> SonarModel:
    """32-element uniform long-range flank line (0.15 m pitch) transmitting a 1.0 s 6.5 kHz Hann CW tone."""
    return SonarModel.load(
        "flank_32",
        {
            "array": {"layout": "uniform_line", "count": 32, "pitch": 0.15},
            "transmit": {
                "waveform": {
                    "type": "cw",
                    "f_start": 6.5e+3,
                    "f_stop": 6.5e+3,
                    "duration": 1.0,
                    "window_alpha": 1.0,
                    "source_level_db_rms": 197.0,
                }
            },
            "receive": {"kind": "baseband", "sample_rate": 8.0e+3, "gain_db": 43.0, "window": {"range": list(window)}},
        },
    )


def _chain_3d_cfg(engine: str, *, batched: str = "on", sidelobe_veto_db: float | bool = 20.0, doa: str = "map",
                  step_m_s: float | None = 1.0) -> dict:
    return {
        "engine": engine,
        "backend": "host",
        "beamformer": "backprojection",
        "doa": doa,
        "bearings_deg": [-22.0, 22.0, 0.5],
        "range_cell_m": 2.0,
        "min_snr_db": 13.0,
        "range_doppler": "ownship",
        "cfar": {"false_alarms_per_ping": 1.0e-3, "guard_m": 16.0, "train_m": 60.0},
        "doppler": {
            "mode": "sweep_bank",
            "max_range_rate_m_s": 9.0,
            "step_m_s": step_m_s,
            "combine": "cfar",
            "batched": batched,
            "report": True,
            "sidelobe_veto_db": sidelobe_veto_db,
        },
        "elevation": {
            "sector_deg": [-25.0, 25.0, 0.25],
            "depth": True,
            "water_depth": 220.0,
            "gradient_sigma_per_s": 0.0,
        },
    }


@pytest.mark.parametrize("batched", ["on", "off"])
def test_sweep_bank_winning_hypothesis_recovers_3d_depth_on_fast_lfm_mover(batched: str):
    """At v_r = -8 m/s on a 0.5 s, 4 kHz LFM sweep (B T |v_r| / c = 10.7), unstretched 0 m/s row compression loses
    >15 dB and corrupts 3-D depth; winning-hypothesis demodulation recovers accurate depth in both Python and C++."""
    sonar = _stacked_flank_3row(window=(440.0, 600.0))
    own_pose = make_pose(position=(0.0, 0.0, 60.0), velocity=(0.0, 0.0, 0.0))
    # Target at horizontal forward = 515 m, depth = 125 m (slant ~ 519.1 m, closing at 8.0 m/s along -y).
    scene = Scene().add_points([(0.0, 515.0, 125.0)], target_strength_db=-8.0, velocity=(0.0, -8.0, 0.0))
    raw = simulate_ping(
        sonar, own_pose, scene,
        environment={"sound_speed": C, "water_depth": 220.0},
        noise_rms=3.2e-4, rng=np.random.default_rng(17),
    )

    # BEFORE baseline: 0 m/s unstretched row compression fails elevation quality / depth on the fast LFM target.
    rec_zero = raw.copy()
    recon.prepare([rec_zero], backend=core.Backend.Host)
    rows = elevation.find_rows(rec_zero)
    subs_zero = elevation.row_records(rec_zero, rows)
    frame = elevation.array_frame(rec_zero, rows, "starboard")
    el_cfg = dict(elevation.DEFAULTS, sector_deg=[-25.0, 25.0, 0.25], depth=True, water_depth=220.0, gradient_sigma_per_s=0.0)
    # Coupled 0-hypothesis range is ~519.1 - 1.0 * 8.0 = 511.1 m.
    est_zero = elevation.estimate(
        rec_zero, rows, subs_zero, [(511.1, 0.0, 510.0)], [1.0e-5], frame, el_cfg,
        noise_weight=sum(elevation.weight_power(len(r), "hann") for r in rows), range_cell=2.0, backend=core.Backend.Host,
    )[0]

    reports = {}
    for engine in ("python", "cpp"):
        cfg = _chain_3d_cfg(engine, batched=batched)
        with LiveChain(cfg) as chain:
            reports[engine] = chain.process(raw.copy())

    py_dets = reports["python"]["detections"]
    cpp_dets = reports["cpp"]["detections"]
    assert len(py_dets) == 1 and len(cpp_dets) == 1
    dp, dc = py_dets[0], cpp_dets[0]

    # Unstretched 0 m/s demodulation loses >15 dB across rows (degraded coherence quality or large depth bias).
    zero_depth_m = 60.0 - 511.1 * est_zero.sin_elevation if np.isfinite(est_zero.sin_elevation) else float("nan")
    assert (not np.isfinite(zero_depth_m)) or abs(zero_depth_m - 125.0) > 10.0 or est_zero.quality < dp["elevation_quality"] - 0.15

    # Winning-hypothesis demodulation recovers accurate 3-D depth, radial rate, and high row coherence in both engines.
    for d in (dp, dc):
        assert d["range_rate_m_s"] == pytest.approx(-8.0, abs=0.55)
        assert d.get("depth_m") is not None and abs(d["depth_m"] - 125.0) < 3.0
        assert d["elevation_quality"] > 0.85
    assert dp["depth_m"] == pytest.approx(dc["depth_m"], abs=0.25)
    assert dp["snr_db"] == pytest.approx(dc["snr_db"], abs=0.05)
    assert dp["range_rate_m_s"] == pytest.approx(dc["range_rate_m_s"], abs=1e-9)


def test_sweep_bank_multi_velocity_ping_recovers_distinct_depths_in_both_engines():
    """A stationary contact (0 m/s, z = 40 m) and a fast-closing contact (-8 m/s, z = 132 m) on the same ping are each
    demodulated with their own winning hypothesis replica, recovering both 3-D depths in Python and C++."""
    sonar = _stacked_flank_3row(window=(430.0, 610.0))
    own_pose = make_pose(position=(0.0, 0.0, 60.0), velocity=(0.0, 0.0, 0.0))
    b_stat, b_fast = np.radians(-12.0), np.radians(11.0)
    r_stat, r_fast = 490.0, 550.0
    p_stat = (r_stat * np.sin(b_stat), r_stat * np.cos(b_stat), 40.0)
    p_fast = (r_fast * np.sin(b_fast), r_fast * np.cos(b_fast), 132.0)
    v_fast = (-8.0 * np.sin(b_fast), -8.0 * np.cos(b_fast), 0.0)
    scene = (
        Scene()
        .add_points([p_stat], target_strength_db=-6.0, velocity=(0.0, 0.0, 0.0))
        .add_points([p_fast], target_strength_db=-5.0, velocity=v_fast)
    )
    raw = simulate_ping(
        sonar, own_pose, scene,
        environment={"sound_speed": C, "water_depth": 220.0},
        noise_rms=2.2e-4, rng=np.random.default_rng(23),
    )

    by_engine = {}
    for engine in ("python", "cpp"):
        with LiveChain(_chain_3d_cfg(engine, batched="on")) as chain:
            by_engine[engine] = sorted(chain.process(raw.copy())["detections"], key=lambda d: d["bearing_deg"])

    assert len(by_engine["python"]) == 2 and len(by_engine["cpp"]) == 2
    for engine in ("python", "cpp"):
        d_stat, d_fast = by_engine[engine]
        assert abs(d_stat["range_rate_m_s"]) < 0.5
        assert d_stat["depth_m"] == pytest.approx(40.0, abs=3.0)
        assert d_fast["range_rate_m_s"] == pytest.approx(-8.0, abs=0.5)
        assert d_fast["depth_m"] == pytest.approx(132.0, abs=3.5)
    for dp, dc in zip(by_engine["python"], by_engine["cpp"]):
        assert dp["depth_m"] == pytest.approx(dc["depth_m"], abs=0.25)
        assert dp["bearing_deg"] == pytest.approx(dc["bearing_deg"], abs=0.05)


def test_sweep_bank_winning_hypothesis_recovers_sbl_doa_and_3d_depth():
    """With doa='sbl' on a 3-row array, two closely spaced fast-closing LFM contacts (-8 m/s, 2.8 deg apart) fail to
    resolve on the unstretched 0 m/s gate, and resolve cleanly with 3-D depth when demodulated at h*."""
    sonar = _stacked_flank_3row(window=(450.0, 590.0))
    own_pose = make_pose(position=(0.0, 0.0, 60.0), velocity=(0.0, 0.0, 0.0))
    b1, b2 = np.radians(-1.4), np.radians(1.4)
    r0 = 520.0
    p1 = (r0 * np.sin(b1), r0 * np.cos(b1), 120.0)
    p2 = (r0 * np.sin(b2), r0 * np.cos(b2), 120.0)
    v1 = (-8.0 * np.sin(b1), -8.0 * np.cos(b1), 0.0)
    v2 = (-8.0 * np.sin(b2), -8.0 * np.cos(b2), 0.0)
    scene = (
        Scene()
        .add_points([p1], target_strength_db=-6.0, velocity=v1)
        .add_points([p2], target_strength_db=-6.0, velocity=v2)
    )
    raw = simulate_ping(
        sonar, own_pose, scene,
        environment={"sound_speed": C, "water_depth": 220.0},
        noise_rms=3.5e-4, rng=np.random.default_rng(31),
    )

    # BEFORE baseline: SBL on the 0 m/s compressed first row misses the coupled & Doppler-stretched echoes.
    rec_zero = raw.copy()
    recon.prepare([rec_zero], backend=core.Backend.Host)
    row0 = elevation.row_records(rec_zero, elevation.find_rows(rec_zero))[0]
    grid_rad = list(np.radians(np.arange(-15.0, 15.0 + 0.1, 0.25)))
    # Coupled 0-hypothesis range of -8 m/s on 6-10 kHz 0.5 s LFM is ~523.4 - 1.0 * 8 = 515.4 m.
    sbl_zero = core.doa_gate(row0, 2.0 * 515.4 / C, 128, grid_rad, method="sbl", min_snr_db=6.0, dynamic_range_db=20.0)
    assert len(sbl_zero["peaks"]) < 2

    cfg = _chain_3d_cfg("cpp", batched="on", doa="sbl")
    cfg["sbl"] = {"grid_step_deg": 0.2, "max_sources": 4, "min_snr_db": 5.0, "dynamic_range_db": 18.0, "min_contrast_db": 4.0}
    with LiveChain(cfg) as chain:
        rep = chain.process(raw.copy())

    dets = sorted(rep["detections"], key=lambda d: d["bearing_deg"])
    assert len(dets) == 2
    assert dets[0]["bearing_deg"] == pytest.approx(-1.4, abs=0.7)
    assert dets[1]["bearing_deg"] == pytest.approx(1.4, abs=0.7)
    for d in dets:
        assert d["range_rate_m_s"] == pytest.approx(-8.0, abs=0.5)
        assert d.get("depth_m") is not None and abs(d["depth_m"] - 120.0) < 3.5


def test_sweep_bank_sidelobe_prominence_veto_eliminates_ghosts_preserving_weaker_second_target():
    """A strong ~63 dB fast LFM echo produces cross-Doppler sidelobe ghosts beyond pedestal_m when sidelobe_veto_db=0,
    while default sidelobe_veto_db=20 dB eliminates all ghosts and keeps a 26 dB weaker genuine second target in both engines."""
    sonar = SonarModel.load(
        "flank_32",
        {
            "array": {"layout": "uniform_line", "count": 32, "pitch": 0.094},
            "transmit": {
                "waveform": {
                    "type": "lfm",
                    "f_start": 6.0e+3,
                    "f_stop": 10.0e+3,
                    "duration": 1.0,
                    "window_alpha": 0.05,
                }
            },
            "receive": {"kind": "baseband", "sample_rate": 8.0e+3, "gain_db": 43.0, "window": {"range": [780.0, 1180.0]}},
        },
    )
    own_pose = make_pose(position=(0.0, 0.0, 60.0), velocity=(0.0, 0.0, 0.0))
    b2 = np.radians(16.0)
    scene = (
        Scene()
        .add_points([(0.0, 860.0, 60.0)], target_strength_db=22.0, velocity=(0.0, -8.0, 0.0))
        .add_points([(1030.0 * np.sin(b2), 1030.0 * np.cos(b2), 60.0)], target_strength_db=-2.0, velocity=(2.0 * np.sin(b2), 2.0 * np.cos(b2), 0.0))
    )
    raw = simulate_ping(
        sonar, own_pose, scene,
        environment={"sound_speed": C},
        noise_rms=2.0e-4, rng=np.random.default_rng(44),
    )

    def _veto_cfg(engine: str, veto: float | bool) -> dict:
        return {
            "engine": engine,
            "backend": "host",
            "beamformer": "backprojection",
            "bearings_deg": [-30.0, 30.0, 1.0],
            "range_cell_m": 2.0,
            "min_snr_db": 13.0,
            "range_doppler": "ownship",
            "cfar": {"guard_m": 10.0, "train_m": 30.0},
            "doppler": {
                "mode": "sweep_bank",
                "max_range_rate_m_s": 9.0,
                "step_m_s": 1.0,
                "combine": "cfar",
                "batched": "on",
                "report": True,
                "sidelobe_veto_db": veto,
            },
        }

    for engine in ("python", "cpp"):
        with LiveChain(_veto_cfg(engine, False)) as ch_off:
            dets_off = ch_off.process(raw.copy())["detections"]
        assert len(dets_off) >= 4, f"{engine}: expected cross-Doppler sidelobe ghosts when sidelobe_veto_db=False, got {dets_off}"

    got = {}
    for engine in ("python", "cpp"):
        with LiveChain(_veto_cfg(engine, 20.0)) as ch_on:
            got[engine] = sorted(ch_on.process(raw.copy())["detections"], key=lambda d: d["bearing_deg"])

    assert len(got["python"]) == 2 and len(got["cpp"]) == 2
    for dp, dc in zip(got["python"], got["cpp"]):
        assert dp["range_m"] == pytest.approx(dc["range_m"], abs=0.05)
        assert dp["bearing_deg"] == pytest.approx(dc["bearing_deg"], abs=0.05)
        assert dp["range_rate_m_s"] == pytest.approx(dc["range_rate_m_s"], abs=1e-9)
    for engine in ("python", "cpp"):
        d_strong, d_weak = got[engine]
        assert d_strong["bearing_deg"] == pytest.approx(0.0, abs=0.6)
        assert d_strong["range_rate_m_s"] == pytest.approx(-8.0, abs=d_strong["range_rate_step_m_s"] + 1e-9)
        assert d_weak["bearing_deg"] == pytest.approx(16.0, abs=0.8)
        assert d_weak["range_rate_m_s"] == pytest.approx(2.0, abs=d_weak["range_rate_step_m_s"] + 1e-9)


def test_tone_ridge_prominence_veto_eliminates_reverberation_far_sidelobes_preserving_movers():
    """Under platform motion (1.8 m/s) in strong 360-deg stationary reverberation, far spatial sidelobes leak into
    [-|v|, +|v|] when tone_ridge_veto_db=0; default 12 dB suppresses clutter ghosts while keeping genuine movers."""
    sonar = _tone_flank_1row()
    pose = make_pose(position=(0.0, 0.0, 0.0), velocity=(1.8, 0.0, 0.0))
    rng_sc = np.random.default_rng(0)
    rr = np.sqrt(rng_sc.uniform(450.0 ** 2, 1300.0 ** 2, 450))
    az = rng_sc.uniform(-np.pi, np.pi, 450)
    clutter_pts = np.column_stack([rr * np.sin(az), rr * np.cos(az), np.zeros(450)])

    clutter_scene = Scene().add_points(clutter_pts, target_strength_db=-22.0, velocity=(0.0, 0.0, 0.0))
    mover_scene = (
        Scene()
        .add_points(clutter_pts, target_strength_db=-22.0, velocity=(0.0, 0.0, 0.0))
        .add_points([(0.0, 900.0, 0.0)], target_strength_db=-16.0, velocity=(0.0, 1.2, 0.0))
    )
    ping_clutter = simulate_ping(
        sonar, pose, clutter_scene, environment={"sound_speed": C},
        noise_rms=1.0e-5, adc=False, absorption_model="none", rng=np.random.default_rng(100),
        sequence=0, time_ns=1_000_000_000,
    )
    ping_mover = simulate_ping(
        sonar, pose, mover_scene, environment={"sound_speed": C},
        noise_rms=1.0e-5, adc=False, absorption_model="none", rng=np.random.default_rng(100),
        sequence=1, time_ns=3_000_000_000,
    )

    def _tone_cfg(engine: str, ridge_veto_db: float | bool) -> dict:
        return {
            "engine": engine,
            "backend": "host",
            "bearings_deg": [-40.0, 40.0, 1.0],
            "range_doppler": "off",
            "doppler": {
                "tone": "bank",
                "report": True,
                "tone_ridge_veto_db": ridge_veto_db,
            },
        }

    # BEFORE (tone_ridge_veto_db=False): stationary reverberation leaks through far sidelobes and triggers false movers.
    with LiveChain(_tone_cfg("cpp", False)) as ch_off:
        false_off = ch_off.process(ping_clutter.copy())["detections"]
    assert len(false_off) >= 1

    # AFTER (default 12 dB): 0 false movers on clutter-only ping, and 1 true mover on clutter + mover ping in both engines.
    for engine in ("python", "cpp"):
        with LiveChain(_tone_cfg(engine, 12.0)) as ch_on:
            false_on = ch_on.process(ping_clutter.copy())["detections"]
            mover_on = ch_on.process(ping_mover.copy())["detections"]
        assert false_on == [], f"{engine}: expected 0 false movers on clutter-only ping, got {false_on}"
        assert len(mover_on) == 1, f"{engine}: expected 1 true mover detection, got {mover_on}"
        assert mover_on[0]["bearing_deg"] == pytest.approx(0.0, abs=2.0)
        assert mover_on[0]["range_rate_m_s"] == pytest.approx(1.2, abs=0.1)
