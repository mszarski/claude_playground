"""Gallery remedies for D-272's shallow-waveguide track shifts (issues sonar-l6oz, sonar-ittr):

1. `LEADING_BEARING = "edge"` (`--leading-bearing edge`, opt-in): pairs `first_range` with the leading 4 m range slice's
   half-power-pedestal (or parabolic) bearing instead of the whole extended-hull + multipath cluster's mean bearing,
   eliminating the 9-15 m inward projection and ~0.4 m/s speed foreshortening on angled hulls (`popoto_env_gravel_30m`).
2. `sweep_range_doppler_factor` (`RANGE_DOPPLER = "full"` by default since sonar-ittr; `--range-doppler off|ownship|full`
   with `sonar_cfg`): applies `doppler.hfm_range_factor` (`f_stop T / B = 6.0 s` for the 2 s 4-6 kHz HFM baseline) when
   the scenario's resolved sonar config states `type: sampled, source: hfm`, shifts scored track states under `"full"`
   without mutating tracker state, and still refuses unmodelled `Arbitrary` pulses (bare record, phase codes, pulse
   trains; D-256).
3. `FLANK_MULTIPATH = True` (default since sonar-ittr; `--flank-multipath` / `--no-flank-multipath`): merges split
   multipath clusters within the tracker's 20 m range gate and half-HPBW `sin(bearing)` (D-95), applies soft-pedestal
   bearings, passes `multipath` echo grouping to `classify_and_score`, scores `run_flank` targets through
   `score_tracks` / `object_track` (D-155), and keeps the reverberation-limited `small_vehicle` untracked.

Defaults: `RANGE_ESTIMATE = "first"`, `LEADING_BEARING = "cluster"`, `RANGE_DOPPLER = "full"`,
`FLANK_MULTIPATH = True`, `POPOTO_BEARING = "centroid"`.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import detect, flank
from gpusonar.config import load_scenario_config, load_sonar_config
from gpusonar.sim import Scene, find_bellhop, make_pose, run_scenario, simulate_ping
from gpusonar.sonar import SonarModel

ROOT = pathlib.Path(__file__).resolve().parents[2]
HOST = gs.core.Backend.Host


@pytest.fixture()
def gallery():
    spec = importlib.util.spec_from_file_location("gallery_d272_under_test", ROOT / "tools" / "gallery.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hann_beam_power(bearings: np.ndarray, b0: float, hpbw_deg: float = 5.2) -> np.ndarray:
    """Smooth main-lobe power profile peaking at `b0` (rad) with half-power full width `hpbw_deg`."""
    sigma = np.radians(hpbw_deg) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * ((bearings - b0) / sigma) ** 2)


def test_defaults_and_cli_flags_toggle_default_and_legacy_modes(gallery, monkeypatch, tmp_path):
    assert gallery.RANGE_ESTIMATE == "first"
    assert gallery.LEADING_BEARING == "cluster"
    assert gallery.RANGE_DOPPLER == "full"
    assert gallery.FLANK_MULTIPATH is True
    assert gallery.POPOTO_BEARING == "centroid"

    out = subprocess.run([sys.executable, str(ROOT / "tools" / "gallery.py"), "--help"],
                         cwd=ROOT, capture_output=True, text=True, check=True, timeout=60)
    for flag in ("--leading-bearing", "--range-doppler", "--flank-multipath", "--no-flank-multipath"):
        assert flag in out.stdout

    def make_stub(tag):
        def _stub(name, cfg, backend, quick):
            fig, _ = gallery.plt.subplots(figsize=(2.0, 2.0))
            return fig, {"runner": tag, "seen": [gallery.FLANK_MULTIPATH, gallery.RANGE_DOPPLER,
                                                 gallery.LEADING_BEARING, gallery.RANGE_ESTIMATE]}, None
        return _stub

    s_flank, s_popoto, s_fls_tr, s_fls = (make_stub(k) for k in ("flank", "popoto_far", "fls_transit", "fls"))
    monkeypatch.setattr(gallery, "run_flank", s_flank)
    monkeypatch.setattr(gallery, "run_popoto_far", s_popoto)
    monkeypatch.setattr(gallery, "run_fls_transit", s_fls_tr)
    monkeypatch.setattr(gallery, "run_fls", s_fls)
    monkeypatch.setattr(gallery, "RUNNERS", {"flank_patrol": s_flank, "popoto_far_mover": s_popoto,
                                             "fls_120k_transit": s_fls_tr, "pool_fls_l12_5d": s_fls})
    monkeypatch.setattr(gallery, "NEEDS_BELLHOP", set())

    # Default CLI invocation: FLANK_MULTIPATH=True, RANGE_DOPPLER="full", LEADING_BEARING="cluster"
    d_def = tmp_path / "def"
    gallery.main(["--backend", "host", "--no-animation", "--out", str(d_def)])
    g_def = json.loads((d_def / "gallery.json").read_text())
    assert g_def["flank_patrol"]["seen"] == [True, "full", "cluster", "first"]
    assert g_def["flank_patrol"]["flank_multipath"] is True
    assert g_def["flank_patrol"]["range_doppler"] == "full"
    assert "leading_bearing" not in g_def["flank_patrol"]
    assert g_def["popoto_far_mover"]["range_doppler"] == "full" and "flank_multipath" not in g_def["popoto_far_mover"]
    assert g_def["fls_120k_transit"]["range_doppler"] == "full" and "flank_multipath" not in g_def["fls_120k_transit"]
    assert "range_doppler" not in g_def["pool_fls_l12_5d"] and "flank_multipath" not in g_def["pool_fls_l12_5d"]

    # Legacy CLI invocation: --no-flank-multipath --range-doppler off restores pre-sonar-ittr settings and metadata
    d_leg = tmp_path / "leg"
    gallery.main(["--backend", "host", "--no-animation", "--out", str(d_leg),
                  "--no-flank-multipath", "--range-doppler", "off"])
    g_leg = json.loads((d_leg / "gallery.json").read_text())
    assert g_leg["flank_patrol"]["seen"] == [False, "off", "cluster", "first"]
    assert g_leg["flank_patrol"]["flank_multipath"] is False
    for sc in ("flank_patrol", "popoto_far_mover", "fls_120k_transit", "pool_fls_l12_5d"):
        assert "range_doppler" not in g_leg[sc]

    # Explicit --flank-multipath after --no-flank-multipath, --range-doppler ownship, and --leading-bearing edge
    d_opt = tmp_path / "opt"
    gallery.main(["--backend", "host", "--no-animation", "--out", str(d_opt),
                  "--no-flank-multipath", "--flank-multipath", "--range-doppler", "ownship", "--leading-bearing", "edge"])
    g_opt = json.loads((d_opt / "gallery.json").read_text())
    assert g_opt["flank_patrol"]["seen"] == [True, "ownship", "edge", "first"]
    assert g_opt["flank_patrol"]["flank_multipath"] is True
    assert g_opt["flank_patrol"]["range_doppler"] == "ownship"
    assert g_opt["flank_patrol"]["leading_bearing"] == "edge"


def test_leading_edge_bearing_places_an_angled_extended_hull_on_its_near_end(gallery, monkeypatch):
    """Geometry of popoto_env_gravel_30m: 5 highlights along x = [740..860] - 6 t at y = 3000 m, plus a waveguide
    multipath tail whose reverberant/ducted spread narrows as the ship nears broadside. Pairing first_range
    (highlight 0's range) with the whole cluster's centroid bearing projects 12-16 m in front of y = 3000 m and
    foreshortens the fitted speed across 6 pings; LEADING_BEARING = 'edge' pairs first_range with the leading 4 m
    slice's bearing, placing detections within < 1.5 m of the hull and recovering 6.0 m/s."""
    ranges = np.arange(2600.0, 3500.0, 2.0)
    bearings = np.radians(np.arange(0.0, 25.01, 0.5))
    pts0 = np.array([[740.0, 3000.0], [770.0, 3000.0], [800.0, 3000.0], [830.0, 3000.0], [860.0, 3000.0]])
    vel = np.array([-6.0, 0.0])
    times = np.arange(6, dtype=float) * 7.9
    truth = {"ship": gallery.TrueObject(np.array([800.0, 3000.0, 3.0]), np.array([-6.0, 0.0, 0.0]),
                                        gallery.convex_hull(pts0))}

    def build_ping_map(t: float):
        own = np.array([1.5 * t, 0.0])
        power = np.ones((len(bearings), len(ranges)), dtype=float)
        pts = pts0 + vel * t
        # As the ship nears broadside, shorter range raises echo over reverberation so more of the stern/duct tail flags
        span = 50.0 + 1.8 * t
        for q in pts:
            d = q - own
            r0, b0 = float(np.hypot(*d)), float(np.arctan2(d[0], d[1]))
            beam = _hann_beam_power(bearings, b0)
            env_r = np.exp(-0.5 * ((ranges - r0) / 1.2) ** 2)
            tail = 2.5 * np.where((ranges >= r0) & (ranges <= r0 + span),
                                  np.exp(-(ranges - r0) / (0.8 * span)), 0.0)
            power += 800.0 * beam[:, None] * (env_r + tail)[None, :]
        return own, power

    ping_maps = [build_ping_map(t) for t in times]

    def run_mode(leading_mode: str, popoto_mode: str = "centroid"):
        per_ping, ping0_err = [], None
        for i, (t, (own, power)) in enumerate(zip(times, ping_maps)):
            flags = detect.cfar(power, pfa=1e-5, guard=50, train=150)
            hits = detect.cluster(flags, power, ranges, bearings, guard=50, train=150)
            assert len(hits) == 1 and hits[0].cells > 150
            if leading_mode == "edge":
                b_mode = "parabola" if popoto_mode == "parabola" else "soft"
                for h, b in zip(hits, gallery.leading_edge_bearings(flags, power, ranges, bearings, hits, mode=b_mode)):
                    h.bearing = b
            elif popoto_mode == "parabola":
                for h, b in zip(hits, gallery.subgrid_bearings(flags, power, ranges, bearings, hits)):
                    h.bearing = b
            hits = gallery.set_range_estimate(hits, "first")
            h = hits[0]
            xy = own + h.range * np.array([np.sin(h.bearing), np.cos(h.bearing)])
            if i == 0:
                ping0_err = gallery.outline_distance(xy, gallery.object_outline(truth["ship"], t))[0]
            per_ping.append([(float(xy[0]), float(xy[1]), h.snr_db, 0.0)])
        tracks = gallery.world_tracks(per_ping, times, range_sigma=15.0, bearing_sigma=np.radians(1.0),
                                      confirm_hits=3, max_misses=2, initial_speed_sigma=8.0, process_noise=0.05)
        classes, cls_out = gallery.classify_and_score(tracks, truth, float(times[-1]), 200.0,
                                                      min_speed=1.0, static_speed=1.0, max_fit_rms=60.0)
        scored = gallery.score_tracks(tracks, truth, float(times[-1]), 200.0,
                                      kinds={c.id: c.kind for c in classes})["ship"]
        return ping0_err, scored["position_error_m"], cls_out["targets"]["ship"]["speed_m_s"]

    p0_cluster, trk_cluster, spd_cluster = run_mode("cluster")
    p0_edge, trk_edge, spd_edge = run_mode("edge", "centroid")
    p0_parab, trk_parab, spd_parab = run_mode("edge", "parabola")

    # Cluster bearing + first_range projects ~9.4-16.1 m short of the y = 3000 m hull and foreshortens speed
    assert p0_cluster > 14.0 and trk_cluster > 8.5 and spd_cluster < spd_edge - 0.03
    # Edge bearing (both soft pedestal and parabola) lands within 1 range cell (2 m) of the near end at true 6.0 m/s
    assert p0_edge < 2.5 and trk_edge < 2.5 and spd_edge == pytest.approx(6.0, abs=0.12)
    assert p0_parab < 2.5 and trk_parab < 2.5 and spd_parab == pytest.approx(6.0, abs=0.12)

    with pytest.raises(ValueError, match="groups"):
        own, power = ping_maps[0]
        flags = detect.cfar(power, pfa=1e-5, guard=50, train=150)
        hits = detect.cluster(flags, power, ranges, bearings, guard=50, train=150)
        gallery.leading_edge_bearings(flags, power, ranges, bearings, hits + hits)

    monkeypatch.setattr(gallery, "LEADING_BEARING", "invalid")
    with pytest.raises(ValueError, match="LEADING_BEARING"):
        gallery.run_popoto_far("popoto_far_mover", {}, HOST, True)


def test_hfm_range_doppler_removes_closing_bias_and_refuses_unmodelled_arbitrary_pulses(gallery, monkeypatch):
    """D-256's 2 s 4-6 kHz HFM pulse has range-Doppler factor f_stop T / B = +6.0 s (-4.0 s for the down-sweep).
    Bare Arbitrary records and non-HFM sampled configs still raise detect.refuse_unmodelled_coupling; with the
    scenario's HFM sonar_cfg, up-sweep and down-sweep ranges agree after correction and 5-ping closing track error drops
    monotonically across off -> ownship -> full without mutating Track.state."""
    up_cfg = load_sonar_config("popoto_long_range", {
        "receive": {"kind": "baseband", "sample_rate": 8.0e3, "window": {"range": [2800.0, 3200.0]}},
        "transmit": {"lever_arm": [0.0, 0.0, 0.0]},
    })
    down_cfg = load_sonar_config("popoto_long_range", {
        "receive": {"kind": "baseband", "sample_rate": 8.0e3, "window": {"range": [2800.0, 3200.0]}},
        "transmit": {"lever_arm": [0.0, 0.0, 0.0], "waveform": {"f_start": 6000.0, "f_stop": 4000.0}},
    })
    sonar_up, sonar_down = SonarModel.from_config(up_cfg), SonarModel.from_config(down_cfg)
    c = 1500.0
    v_own, v_tgt = (2.0, 0.0, 0.0), (-5.0, 0.0, 0.0)
    b_true = np.radians(30.0)
    q0 = np.array([3000.0 * np.sin(b_true), 3000.0 * np.cos(b_true), 8.0])
    scene = Scene().add_points([q0], target_strength_db=20.0, velocity=v_tgt)
    rec_up = simulate_ping(sonar_up, make_pose(position=(0.0, 0.0, 8.0), velocity=v_own), scene,
                           environment={"sound_speed": c}, sequence=0, scenario_time=0.0, noise_rms=1e-9,
                           rng=np.random.default_rng(7))
    rec_down = simulate_ping(sonar_down, make_pose(position=(0.0, 0.0, 8.0), velocity=v_own), scene,
                             environment={"sound_speed": c}, sequence=0, scenario_time=0.0, noise_rms=1e-9,
                             rng=np.random.default_rng(7))
    assert rec_up.transmit.waveform.type == gs.core.WaveformType.Hfm

    look = (np.sin(b_true), np.cos(b_true))
    assert gallery.RANGE_DOPPLER == "full"
    # Analytic WaveformType.Hfm (schema 1.1.0) is self-describing: works with or without sonar_cfg
    assert gallery.doppler_range(rec_up, 3000.0, look) == pytest.approx(3000.0 + 6.0 * v_own[0] * np.sin(b_true))
    assert gallery.target_doppler(rec_up, (0.0, 0.0)) == {"factor": pytest.approx(6.0), "origin": [0.0, 0.0]}

    monkeypatch.setattr(gallery, "RANGE_DOPPLER", "off")
    assert gallery.doppler_range(rec_up, 3000.0, look) == 3000.0
    assert gallery.target_doppler(rec_up, (0.0, 0.0)) is None

    monkeypatch.setattr(gallery, "RANGE_DOPPLER", "full")
    # Sampled Arbitrary records still require a matching HFM sonar_cfg; unmodelled Arbitrary pulses are refused (D-256)
    sampled_hfm_cfg = {**up_cfg, "transmit": {"lever_arm": [0.0, 0.0, 0.0],
                                              "waveform": {**up_cfg["transmit"]["waveform"], "type": "sampled", "source": "hfm"}}}
    rec_arb = SonarModel.from_config(sampled_hfm_cfg).make_record(make_pose(position=(0.0, 0.0, 8.0), velocity=v_own),
                                                                  environment={"sound_speed": c})
    assert rec_arb.transmit.waveform.type == gs.core.WaveformType.Arbitrary
    assert gallery.sweep_range_doppler_factor(rec_arb, "full", sampled_hfm_cfg) == pytest.approx(6.0)
    with pytest.raises(ValueError, match="sampled waveform"):
        gallery.doppler_range(rec_arb, 3000.0, look)
    with pytest.raises(ValueError, match="sampled waveform"):
        gallery.target_doppler(rec_arb, (0.0, 0.0))
    barker_cfg = {**up_cfg, "transmit": {"waveform": {"type": "sampled", "source": "barker", "code": 13,
                                                       "f_start": 4000.0, "f_stop": 6000.0, "duration": 2.0,
                                                       "source_level_db_rms": 197.0}}}
    with pytest.raises(ValueError, match="sampled waveform"):
        gallery.doppler_range(rec_arb, 3000.0, look, sonar_cfg=barker_cfg)

    assert gallery.sweep_range_doppler_factor(rec_up, "full") == pytest.approx(6.0)
    assert gallery.sweep_range_doppler_factor(rec_down, "full") == pytest.approx(-4.0)

    # Up-sweep (+6.0 s) and down-sweep (-4.0 s) differ by 10.0 * v_close = 35.0 m before correction, < 0.5 m after!
    bm_u = flank.farfield_beamform(rec_up, np.array([b_true]), window="hann").valid()
    bm_d = flank.farfield_beamform(rec_down, np.array([b_true]), window="hann").valid()
    r_u = float(bm_u.ranges[int(np.argmax(np.abs(bm_u.data[0]) ** 2))])
    r_d = float(bm_d.ranges[int(np.argmax(np.abs(bm_d.data[0]) ** 2))])
    v_close = (v_own[0] - v_tgt[0]) * np.sin(b_true)      # 3.5 m/s
    assert r_d - r_u == pytest.approx(10.0 * v_close, rel=0.03)
    assert abs((r_u + 6.0 * v_close) - (r_d - 4.0 * v_close)) < 0.5

    # 5-ping simulated HFM closing track: off -> ownship -> full removes ownship (~4.8 m) + target (~7.8 m) coupling;
    # the residual ~7.0 m is the pulse-independent travel over half the 2 s pulse (|v_tgt - v_own| * T / 2 = 7.0 m).
    b_grid = np.radians(np.arange(20.0, 36.01, 0.25))
    times = np.arange(5, dtype=float) * 8.0
    recs = [simulate_ping(sonar_up, make_pose(position=(2.0 * t, 0.0, 8.0), velocity=v_own), scene,
                          environment={"sound_speed": c}, sequence=i, scenario_time=float(t), noise_rms=1e-9,
                          rng=np.random.default_rng(7 + i))
            for i, t in enumerate(times)]
    truth = {"ship": gallery.TrueObject(q0, np.array(v_tgt))}
    errors = {}
    for mode in ("off", "ownship", "full"):
        monkeypatch.setattr(gallery, "RANGE_DOPPLER", mode)
        per_ping = []
        for t, r_ in zip(times, recs):
            origin = r_.rx_positions().mean(axis=0)
            bm = flank.farfield_beamform(r_, b_grid, window="hann").valid()
            pw = np.abs(bm.data) ** 2
            ib, ir = np.unravel_index(np.argmax(pw), pw.shape)
            y = 10.0 * np.log10(pw[ib - 1:ib + 2, ir])
            b = float(b_grid[ib] + gallery.parabola_vertex(*y) * (b_grid[1] - b_grid[0]))
            rng = gallery.doppler_range(r_, float(bm.ranges[ir]), (np.sin(b), np.cos(b)), sonar_cfg=up_cfg)
            per_ping.append([(*gallery.echo_position(origin, v_own, rng, b, c), 30.0, gallery.echo_delay(r_, rng))])
        tracks = gallery.world_tracks(per_ping, times, range_sigma=5.0, bearing_sigma=np.radians(0.5), confirm_hits=3)
        raw_state = tracks[0].state.copy()
        own_last = recs[-1].rx_positions().mean(axis=0)
        rd = gallery.target_doppler(recs[-1], (own_last[1], own_last[0]), sonar_cfg=up_cfg)
        classes, _ = gallery.classify_and_score(tracks, truth, float(times[-1]), 100.0, range_doppler=rd)
        sc = gallery.score_tracks(tracks, truth, float(times[-1]), 100.0, kinds={c_.id: c_.kind for c_ in classes},
                                  range_doppler=rd, classes=classes)
        assert np.array_equal(tracks[0].state, raw_state)                # tracker state never mutated in place
        errors[mode] = sc["ship"]["position_error_m"]
    assert errors["off"] > 18.0
    assert errors["full"] + 6.0 < errors["ownship"] < errors["off"] - 3.5
    assert errors["full"] == pytest.approx(7.0, abs=0.5)


def test_flank_multipath_merges_split_bounces_removes_grid_bias_and_groups_echoes(gallery, monkeypatch):
    """D-272 flank_patrol wreck pathology on 4 m x 0.5 deg maps over 6 pings:
    - stationary wreck at (1500, 3270) (R = 3597.62 m, true bearing 24.642 deg, off the 0.5 deg grid) self-masked by a
      strong arrival in its right CA-CFAR training window (iz0 + 25 = 3698 m) so iz0 (3598 m) barely crosses threshold
      with a noise bump on +25.0..+25.5 deg (~15 m cross-range shift), plus a sub-critical bounce at +16 m (3614 m)
      separated by unflagged 3602..3610 m;
    - a weak 8 dB small_vehicle at (900, 2000) below the 12 dB SNR cut.
    FLANK_MULTIPATH = True (the default since sonar-ittr) merges 3598 m and 3614 m into 1 static wreck track at
    first_range = 3598 m, recovers true bearing (< 1.5 m error), classifies the 3698 m track as multipath, scores the
    static object_track, and keeps small_vehicle untracked; FLANK_MULTIPATH = False (--no-flank-multipath) reproduces
    the unmerged 4-track pathology."""
    cfg = load_scenario_config("flank_patrol")
    sonar = SonarModel.load("flank_32", {"receive": {"window": {"range": [1800.0, 4200.0]}}})
    rec_template = sonar.make_record(gs.core.Pose(), environment={"sound_speed": 1496.8})
    ranges = np.arange(1802.0, 4198.0, 4.0)
    bearings = np.radians(np.arange(-40.0, 40.01, 0.5))
    interval = 12.0
    times = np.arange(6, dtype=float) * interval

    wreck_xy = np.array([1500.0, 3270.0])
    r_w, b_w = float(np.hypot(*wreck_xy)), float(np.arctan2(wreck_xy[0], wreck_xy[1]))

    def make_fake_result():
        recs = [rec_template.copy() for _ in times]
        return SimpleNamespace(records=recs, scene=Scene(), config=cfg,
                               true_positions=np.zeros((len(times), 3)), times=times)

    def fake_beamform(rec, b_grid, window="hann"):
        pw = np.ones((len(b_grid), len(ranges)), dtype=float)
        beam_w = _hann_beam_power(b_grid, b_w, hpbw_deg=5.1)
        iz0 = int(np.argmin(np.abs(ranges - r_w)))            # 3598 m
        iz_b1 = iz0 + 4                                       # 3614 m (iz0 + 1..3 = 3602..3610 m left at 1.0 -> dip!)
        iz_mp = iz0 + 25                                      # 3698 m (inside train=60 -> self-masks iz0, separate track)
        pw += 31.0 * beam_w[:, None] * (np.arange(len(ranges)) == iz0)[None, :]
        pw += 110.0 * beam_w[:, None] * (np.arange(len(ranges)) == iz_b1)[None, :]
        pw += 140.0 * beam_w[:, None] * (np.arange(len(ranges)) == iz_mp)[None, :]
        # Noise flare on +28.0 deg at self-masked iz0 (outside 5.1 deg HPBW: > CFAR threshold, < 0.5 * merged peak!)
        ib_f = int(np.argmin(np.abs(np.degrees(b_grid) - 28.0)))
        pw[ib_f, iz0] = 26.0
        t_idx = fake_beamform.call % len(times)
        fake_beamform.call += 1
        sub_xy = np.array([-600.0 + 3.0 * times[t_idx], 2900.0])
        r_s, b_s = float(np.hypot(*sub_xy)), float(np.arctan2(sub_xy[0], sub_xy[1]))
        pw += 200.0 * _hann_beam_power(b_grid, b_s, hpbw_deg=5.1)[:, None] * (np.abs(ranges - r_s) <= 2.1)[None, :]
        sv_xy = np.array([900.0 + 0.82 * times[t_idx], 2000.0 + 1.82 * times[t_idx]])
        r_sv, b_sv = float(np.hypot(*sv_xy)), float(np.arctan2(sv_xy[0], sv_xy[1]))
        pw += 6.5 * _hann_beam_power(b_grid, b_sv, hpbw_deg=5.1)[:, None] * (np.abs(ranges - r_sv) <= 2.1)[None, :]
        data = np.sqrt(pw).astype(np.complex64)
        return SimpleNamespace(valid=lambda: SimpleNamespace(data=data, ranges=ranges, bearings=b_grid))

    monkeypatch.setattr(gallery, "run_scenario", lambda *a, **k: make_fake_result())
    monkeypatch.setattr(gallery.flank, "farfield_beamform", fake_beamform)

    assert gallery.FLANK_MULTIPATH is True
    fake_beamform.call = 0
    fig1, m_on, _ = gallery.run_flank("flank_patrol", cfg, HOST, True)
    gallery.plt.close(fig1)

    fake_beamform.call = 0
    monkeypatch.setattr(gallery, "FLANK_MULTIPATH", False)
    fig0, m_off, _ = gallery.run_flank("flank_patrol", cfg, HOST, True)
    gallery.plt.close(fig0)

    # FLANK_MULTIPATH False (--no-flank-multipath): unmerged 3598 m, 3614 m and 3698 m make 3 static wreck tracks (4 total), 0 multipath, > 8 m wreck error
    assert m_off["confirmed_tracks"] == 4
    assert m_off["classification"]["counts"]["static"] == 3 and m_off["classification"]["counts"]["multipath"] == 0
    assert m_off["targets"]["wreck"]["position_error_m"] > 8.0
    assert not m_off["targets"]["small_vehicle"]["tracked"]

    # Default FLANK_MULTIPATH True: 3598 m + 3614 m merge into 1 static track, 3698 m is classed multipath, wreck error < 2 m
    assert m_on["confirmed_tracks"] == 3
    assert m_on["classification"]["counts"] == {"mover": 1, "static": 1, "line": 0, "multipath": 1, "uncertain": 0}
    assert m_on["classification"]["targets"]["wreck"]["kind"] == "static"
    assert m_on["classification"]["targets"]["submarine"]["kind"] == "mover"
    assert m_on["targets"]["wreck"]["tracked"] and m_on["targets"]["wreck"]["position_error_m"] < 2.0
    assert not m_on["targets"]["small_vehicle"]["tracked"]


@pytest.mark.skipif(find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")
def test_quick_flank_patrol_is_bit_identical_by_default_and_clean_with_remedies(gallery, monkeypatch):
    cfg = load_scenario_config("flank_patrol")
    gallery.QUICK["flank_patrol"](cfg)
    sim = run_scenario(cfg, backend=HOST)
    monkeypatch.setattr(gallery, "run_scenario",
                        lambda *a, **k: SimpleNamespace(records=[r.copy() for r in sim.records], scene=sim.scene,
                                                        config=sim.config, true_positions=sim.true_positions,
                                                        times=sim.times))
    fig1, m_def, _ = gallery.run_flank("flank_patrol", cfg, HOST, True)
    gallery.plt.close(fig1)
    assert "leading_bearing" not in m_def and "flank_multipath" not in m_def and "range_doppler" not in m_def
    assert m_def["targets"]["submarine"]["tracked"] and m_def["classification"]["targets"]["submarine"]["kind"] == "mover"
    assert m_def["targets"]["wreck"]["tracked"] and m_def["classification"]["targets"]["wreck"]["kind"] == "static"
    assert not m_def["targets"]["small_vehicle"]["tracked"]

    # Explicit default globals give bit-identical metrics
    monkeypatch.setattr(gallery, "LEADING_BEARING", "cluster")
    monkeypatch.setattr(gallery, "RANGE_DOPPLER", "full")
    monkeypatch.setattr(gallery, "FLANK_MULTIPATH", True)
    fig2, m_def2, _ = gallery.run_flank("flank_patrol", cfg, HOST, True)
    gallery.plt.close(fig2)
    assert m_def2 == m_def

    # Legacy globals (--no-flank-multipath --range-doppler off) and opt-in LEADING_BEARING = "edge" run cleanly
    monkeypatch.setattr(gallery, "FLANK_MULTIPATH", False)
    monkeypatch.setattr(gallery, "RANGE_DOPPLER", "off")
    fig_leg, m_leg, _ = gallery.run_flank("flank_patrol", cfg, HOST, True)
    gallery.plt.close(fig_leg)
    assert m_leg != m_def
    assert m_leg["targets"]["submarine"]["tracked"] and m_leg["classification"]["targets"]["submarine"]["kind"] == "mover"
    assert m_leg["targets"]["wreck"]["tracked"] and m_leg["classification"]["targets"]["wreck"]["kind"] == "static"
    assert not m_leg["targets"]["small_vehicle"]["tracked"]

    monkeypatch.setattr(gallery, "FLANK_MULTIPATH", True)
    monkeypatch.setattr(gallery, "LEADING_BEARING", "edge")
    monkeypatch.setattr(gallery, "RANGE_DOPPLER", "full")
    fig3, m_opt, _ = gallery.run_flank("flank_patrol", cfg, HOST, True)
    gallery.plt.close(fig3)
    assert m_opt["targets"]["submarine"]["tracked"] and m_opt["classification"]["targets"]["submarine"]["kind"] == "mover"
    assert m_opt["targets"]["wreck"]["tracked"] and m_opt["classification"]["targets"]["wreck"]["kind"] == "static"
    assert not m_opt["targets"]["small_vehicle"]["tracked"]
