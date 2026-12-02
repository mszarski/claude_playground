"""External wave-oracle cross-checks (`bounce.exe`, `krakenc.exe` + `field.exe`, `scooter.exe`, `bellhop.exe`,
`bellhop3d.exe`, and `pyram`) for stratified fluid-over-elastic seabeds (`sonar-3k1`), acousto-elastic shear
conversion (`sonar-hpzg`), and `1/B` pulse-gated broadband transmission loss.

All GPL-3.0 Acoustics-Toolbox programs (`bounce.exe`, `kraken.exe`, `krakenc.exe`, `field.exe`, `scooter.exe`,
`bellhop.exe`, `bellhop3d.exe`) are invoked strictly as separate child processes (`subprocess.run`) in temporary
directories (`docs/OPEN_SOURCE.md` Sec. 1 & 3.6); nothing is linked or copied into the library. `pyram` (BSD-3)
is imported by tests only.

Sources and repository status words (`docs/ASSUMPTIONS_AND_REFERENCES.md`, `docs/REFERENCES.md`):
- Acoustics Toolbox (`github.com/oalib-acoustics/Acoustics-Toolbox`, M. Porter; GPL-3.0, separate-process
  programs): `.env`, `.brc`, `.flp`, and `SHDFIL` `.grn` / `.shd` formats (`confirmed` in AT `doc/bounce.htm`,
  `doc/ReflectionCoefficientFile.htm`, `doc/scooter.htm`, `doc/fields.htm`); Porter (1992) KRAKEN manual not
  opened (`via secondary` / AT `doc/`).
- Outgoing cylindrical Hankel / FFP wavenumber transform of `scooter.exe`'s `.grn` Green's function:
  Jensen, Kuperman, Porter & Schmidt (2011), *Computational Ocean Acoustics*, 2nd ed., Ch. 4 Eqs. (4.66)-(4.79)
  (`via secondary`); exact `exp(+i omega t)` second-kind Hankel quadrature
  `p(r, z) = 0.5 * int G(z; k_c) k_c H_0^(2)(k_c r) dk_r` with `k_c = k_r + i * atten` (`ours`).
- N-layer fluid-over-elastic reflection recursion: Olson & Jackson (2020), arXiv:2009.12420 (`confirmed`),
  Brekhovskikh & Lysanov (2003), *Fundamentals of Ocean Acoustics*, 3rd ed., Sec. 2.4 (`via secondary`), and
  Jackson & Richardson (2007), Eqs. (9.34)-(9.40) (`confirmed`).
- Broadband `1/B` pulse-gated transmission loss vs continuous-wave coherent TL: Abraham (2019), *Underwater
  Acoustic Signal Processing*, Sec. 3.2.4.2 (`via secondary`); multi-frequency Fourier synthesis and `1/B`
  direct-arrival window integration (`ours`).
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import warnings

import numpy as np
import pytest
from scipy.special import hankel2

from gpusonar import depthplan
from gpusonar.sim import ImageSourceProvider, bottom, propagation
from gpusonar.sim.bellhop import OceanEnvironment, find_bellhop, run_bellhop
from gpusonar.sim.bellhop3d import Bellhop3DProvider, find_bellhop3d
from kraken_oracle import read_shade


# --- External GPL-3 oracle discovery (`oracle_gate.py`-compatible skip strings) -------------------------------------

def _find_at_tool(subdir: str, exe_name: str) -> str | None:
    root = os.environ.get("GPUSONAR_KRAKEN_DIR")
    if not root:
        return None
    for cand in (os.path.join(root, subdir, exe_name), os.path.join(root, exe_name)):
        if os.path.exists(cand):
            return cand
    return None


def _require_bounce() -> str:
    exe = _find_at_tool("Kraken", "bounce.exe")
    if exe is None:
        pytest.skip("BOUNCE not installed (set GPUSONAR_KRAKEN_DIR)")
    return exe


def _require_krakenc() -> tuple[str, str, str]:
    kc = _find_at_tool("Kraken", "krakenc.exe")
    kr = _find_at_tool("Kraken", "kraken.exe")
    fl = _find_at_tool("KrakenField", "field.exe")
    if kc is None or kr is None or fl is None:
        pytest.skip("KRAKEN/KRAKENC/FIELD not installed (set GPUSONAR_KRAKEN_DIR)")
    return kc, kr, fl


def _require_scooter() -> str:
    exe = _find_at_tool("Scooter", "scooter.exe")
    if exe is None:
        pytest.skip("SCOOTER not installed (set GPUSONAR_KRAKEN_DIR)")
    return exe


def _require_bellhop() -> str:
    exe = find_bellhop()
    if exe is None:
        pytest.skip("Bellhop not installed (set GPUSONAR_BELLHOP)")
    return exe


def _require_bellhop3d() -> str:
    exe = find_bellhop3d()
    if exe is None:
        pytest.skip("Bellhop3D not installed (set GPUSONAR_BELLHOP3D)")
    return exe


# --- Separate-process oracle runners & 25-line Python `.grn` Hankel integrator --------------------------------------

def _run_bounce(freq_hz: float, c_water: float, layers: list[dict], basement: dict,
                rmax_km: float = 4.0, npts: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """Run `Kraken/bounce.exe` as a separate process (`AT doc/bounce.htm`, `confirmed`) for an upper homogeneous
    water half-space (`'CAW'`) over `len(layers)` fluid sediment layers and an acousto-elastic `'A'` half-space.
    `npts=1500` refines BOUNCE's 2nd-order finite-difference layer mesh (`doc/bounce.htm`: default `0` uses ~20 pts
    per wavelength with ~1e-2 phase error; `1500` converges to `< 1e-5`).
    Returns `(grazing_deg, R_complex_exp_plus_iwt)`."""
    exe = _require_bounce()
    lines = [
        "'gpusonar bounce oracle'",
        f"{freq_hz:.6f}",
        f"{len(layers)}",
        "'CAW'",
        f"  0.0  {c_water:.6f}  0.0  1.0  0.0  0.0 /",
    ]
    z_top = 0.0
    for lyr in layers:
        z_bot = z_top + float(lyr["thickness_m"])
        cp = float(lyr["speed"])
        rho = float(lyr["density"])
        ap = float(lyr.get("attenuation", 0.0))
        lines += [
            f"{int(npts)}  0.0  {z_bot:.6f}",
            f"  {z_top:.6f}  {cp:.6f}  0.0  {rho:.6f}  {ap:.6f}  0.0 /",
            f"  {z_bot:.6f}  {cp:.6f}  0.0  {rho:.6f}  {ap:.6f}  0.0 /",
        ]
        z_top = z_bot
    cs = float(basement.get("shear_speed", 0.0))
    att_s = float(basement.get("shear_attenuation", 0.0))
    lines += [
        "'A' 0.0",
        f"  {z_top:.6f}  {float(basement['speed']):.6f}  {cs:.6f}  {float(basement['density']):.6f}  "
        f"{float(basement.get('attenuation', 0.0)):.6f}  {att_s:.6f} /",
        f"{0.8 * min([c_water, float(basement['speed'])] + [float(x['speed']) for x in layers]):.3f}  1.0e9",
        f"{rmax_km:.3f}",
    ]
    with tempfile.TemporaryDirectory(prefix="gpusonar_bounce_") as tmp:
        with open(os.path.join(tmp, "run.env"), "w", encoding="ascii") as f:
            f.write("\n".join(lines) + "\n")
        proc = subprocess.run([exe, "run"], cwd=tmp, capture_output=True, text=True, timeout=120.0)
        if proc.returncode != 0:
            raise RuntimeError(f"bounce.exe failed: {proc.stderr[-300:]}\n{proc.stdout[-300:]}")
        rows = np.loadtxt(os.path.join(tmp, "run.brc"), skiprows=1)
    return rows[:, 0], rows[:, 1] * np.exp(1j * np.radians(rows[:, 2]))


def _evaluate_scooter_grn(grn_path: str, ranges_m: np.ndarray) -> np.ndarray:
    """Evaluate complex acoustic pressure `p[n_rz, n_rr]` from `scooter.exe`'s `SHDFIL` `.grn` Green's function
    via exact outgoing cylindrical Hankel integration (`Jensen et al. 2011` Ch. 4 `via secondary`; `SHDFIL`
    `exp(+i omega t)` contour `k_c = k_r + i * atten` with `0.5 * k_c * H_0^(2)(k_c r)` quadrature `ours`)."""
    with open(grn_path, "rb") as f:
        raw = f.read()
    recl = 4 * int(np.frombuffer(raw, dtype="<i4", count=1)[0])
    rec = lambda i: raw[i * recl:(i + 1) * recl]  # noqa: E731
    counts = np.frombuffer(rec(2)[:28], dtype="<i4", count=7)
    n_rz, n_k = int(counts[5]), int(counts[6])
    freq0, atten = np.frombuffer(rec(2)[28:44], dtype="<f8", count=2)
    c_grid = np.frombuffer(rec(9), dtype="<f8", count=n_k)
    kr = 2.0 * np.pi * float(freq0) / c_grid
    kc = kr + 1j * float(atten)
    g_mat = np.stack([np.frombuffer(rec(10 + iz), dtype="<c8", count=n_k).astype(np.complex128) for iz in range(n_rz)])
    r_vec = np.atleast_1d(np.asarray(ranges_m, dtype=float))
    # Trapezoidal weights on k_r grid; kernel 0.5 * k_c * H_0^(2)(k_c * r)
    dk = np.empty_like(kr)
    dk[1:-1] = 0.5 * (kr[2:] - kr[:-2])
    dk[0], dk[-1] = 0.5 * (kr[1] - kr[0]), 0.5 * (kr[-1] - kr[-2])
    h0 = hankel2(0, kc[:, None] * r_vec[None, :])
    return 0.5 * (g_mat * (kc * dk)[None, :]) @ h0


def _run_scooter(freq_hz: float, depth: float, c_water: float, basement: dict, source_depth: float,
                 receiver_depths, ranges_m, c_low: float = 800.0, c_high: float = 1.0e8,
                 rmax_km: float | None = None) -> np.ndarray:
    """Run `Scooter/scooter.exe` as a separate process (`AT doc/scooter.htm`, `confirmed`) and integrate `<root>.grn`
    to return complex pressure `p[n_rz, n_rr]` (unit source at 1 m in `exp(+i omega t)`)."""
    exe = _require_scooter()
    rd = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    rr = np.atleast_1d(np.asarray(ranges_m, dtype=float))
    rmax = rmax_km if rmax_km is not None else max(10.0 * float(rr.max()) / 1000.0, 10.0)
    cs = float(basement.get("shear_speed", 0.0))
    att_s = float(basement.get("shear_attenuation", 0.0))
    env = [
        "'gpusonar scooter oracle'",
        f"{freq_hz:.6f}",
        "1",
        "'CVW'",
        f"0  0.0  {depth:.4f}",
        f"  0.0  {c_water:.4f} /",
        f"  {depth:.4f}  {c_water:.4f} /",
        "'A' 0.0",
        f"  {depth:.4f}  {float(basement['speed']):.4f}  {cs:.4f}  {float(basement['density']):.4f}  "
        f"{float(basement.get('attenuation', 0.0)):.4f}  {att_s:.4f} /",
        f"{c_low:.3f}  {c_high:.3e}",
        f"{rmax:.3f}",
        "1",
        f"{source_depth:.6f} /",
        f"{len(rd)}",
        " ".join(f"{v:.6f}" for v in rd) + " /",
    ]
    with tempfile.TemporaryDirectory(prefix="gpusonar_scooter_") as tmp:
        with open(os.path.join(tmp, "run.env"), "w", encoding="ascii") as f:
            f.write("\n".join(env) + "\n")
        proc = subprocess.run([exe, "run"], cwd=tmp, capture_output=True, text=True, timeout=180.0)
        if proc.returncode != 0:
            raise RuntimeError(f"scooter.exe failed: {proc.stderr[-300:]}\n{proc.stdout[-300:]}")
        return _evaluate_scooter_grn(os.path.join(tmp, "run.grn"), rr)


def _run_modal_oracle(mode_exe: str, field_exe: str, freq_hz: float, depth: float, c_water: float, basement: dict,
                      source_depth: float, receiver_depths, ranges_m, c_high: float) -> np.ndarray:
    """Run `krakenc.exe` (complex leaky modes) or `kraken.exe` (real trapped modes) + `field.exe` as separate
    processes and return complex pressure `p[n_rz, n_rr]`."""
    rd = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    rr = np.atleast_1d(np.asarray(ranges_m, dtype=float))
    cs = float(basement.get("shear_speed", 0.0))
    att_s = float(basement.get("shear_attenuation", 0.0))
    env = [
        "'gpusonar modal oracle'",
        f"{freq_hz:.6f}",
        "1",
        "'CVW'",
        f"0  0.0  {depth:.4f}",
        f"  0.0  {c_water:.4f} /",
        f"  {depth:.4f}  {c_water:.4f} /",
        "'A' 0.0",
        f"  {depth:.4f}  {float(basement['speed']):.4f}  {cs:.4f}  {float(basement['density']):.4f}  "
        f"{float(basement.get('attenuation', 0.0)):.4f}  {att_s:.4f} /",
        f"{0.9 * c_water:.3f}  {c_high:.3f}",
        "0.0",
        "1",
        f"{source_depth:.6f} /",
        f"{len(rd)}",
        " ".join(f"{v:.6f}" for v in rd) + " /",
    ]
    flp = [
        "/,", "'RA'", "99999", "1", "0.0 /",
        f"{len(rr)}", " ".join(f"{v / 1000.0:.9f}" for v in rr) + " /",
        "1", f"{source_depth:.6f} /",
        f"{len(rd)}", " ".join(f"{v:.6f}" for v in rd) + " /",
        f"{len(rd)}", " ".join("0.0" for _ in rd) + " /",
    ]
    with tempfile.TemporaryDirectory(prefix="gpusonar_krakenc_") as tmp:
        with open(os.path.join(tmp, "run.env"), "w", encoding="ascii") as f:
            f.write("\n".join(env) + "\n")
        with open(os.path.join(tmp, "run.flp"), "w", encoding="ascii") as f:
            f.write("\n".join(flp) + "\n")
        for exe in (mode_exe, field_exe):
            proc = subprocess.run([exe, "run"], cwd=tmp, capture_output=True, text=True, timeout=180.0)
            if proc.returncode != 0:
                raise RuntimeError(f"{os.path.basename(exe)} failed: {proc.stderr[-300:]}\n{proc.stdout[-300:]}")
        p, _, _ = read_shade(os.path.join(tmp, "run.shd"))
    return p


def _window_tl_db(p_1d: np.ndarray, width: int = 9) -> np.ndarray:
    """Range-smoothed energy transmission loss `-10 log10(mean |p|^2)` over `width` adjacent ranges (`D-197`)."""
    power = np.convolve(np.abs(p_1d) ** 2, np.ones(width) / width, mode="valid")
    return -10.0 * np.log10(np.maximum(power, 1e-30))


# --- 1. BOUNCE + Bellhop `.brc` cross-checks on 1-layer and 2-layer fluid-over-elastic stacks ------------------------

def test_bounce_oracle_matches_1layer_and_2layer_fluid_over_elastic_stacks():
    """`Kraken/bounce.exe` agrees with `propagation.layered_reflection` (`exp_plus_iwt`) across `[1..89 deg]` on
    1-layer silt-over-rock and 2-layer silt-over-sand-over-basalt: `< 1e-5` complex error in the lossless case, and
    `< 1e-3` in `|R|` and `< 0.15 deg` in phase with lossy `dB/wavelength` media (AT `'W'` `c_0(1 - i delta)` vs J&R
    `c_0/(1 + i delta)` `O(delta^2)` convention)."""
    _require_bounce()
    c_water = 1500.0
    silt = {"thickness_m": 0.9, "speed": 1560.0, "density": 1.55, "attenuation": 0.10}
    sand = {"thickness_m": 2.1, "speed": 1720.0, "density": 1.95, "attenuation": 0.20}
    rock = {"speed": 3820.0, "density": 2.5, "attenuation": 0.15, "shear_speed": 1950.0, "shear_attenuation": 0.25}
    basalt = {"speed": 4800.0, "density": 2.7, "attenuation": 0.12, "shear_speed": 2400.0, "shear_attenuation": 0.25}

    # Lossless 2-layer stack over elastic basalt: exact complex R agrees to < 1e-5 across [1..89 deg]
    silt0 = dict(silt, attenuation=0.0)
    sand0 = dict(sand, attenuation=0.0)
    basalt0 = dict(basalt, attenuation=0.0, shear_attenuation=0.0)
    deg0, r_b0 = _run_bounce(500.0, c_water, [silt0, sand0], basalt0, rmax_km=4.0, npts=2000)
    keep0 = (deg0 >= 1.0) & (deg0 <= 89.0)
    r_o0 = propagation.layered_reflection(
        np.radians(deg0[keep0]), 500.0, c_water, [silt0, sand0], **basalt0, convention="exp_plus_iwt"
    )
    assert float(np.max(np.abs(r_o0 - r_b0[keep0]))) < 1e-5

    # Lossy 1-layer and 2-layer stacks over elastic rock/basalt: |R| < 1e-3 and phase < 0.15 deg
    for freq_hz, layers, basement in (
        (800.0, [silt], rock),
        (800.0, [silt, sand], basalt),
    ):
        deg, r_bounce = _run_bounce(freq_hz, c_water, layers, basement, rmax_km=4.0, npts=2500)
        keep = (deg >= 1.0) & (deg <= 89.0)
        r_ours = propagation.layered_reflection(
            np.radians(deg[keep]), freq_hz, c_water, layers, **basement, convention="exp_plus_iwt"
        )
        mag_err = float(np.max(np.abs(np.abs(r_ours) - np.abs(r_bounce[keep]))))
        phase_err_deg = float(np.max(np.abs(np.degrees(np.angle(r_ours / r_bounce[keep])))))
        assert mag_err < 1e-3, (freq_hz, mag_err)
        assert phase_err_deg < 0.15, (freq_hz, phase_err_deg)


def test_bellhop_brc_mode_matches_bounce_and_halfspace_arrivals():
    """`bellhop.py` `.brc` emission (`Bottom Opt 'F'`) reproduces `'A'` on an elastic rock half-space and matches
    `bounce.exe` + `ImageSourceProvider` on a 2-layer silt-over-sand-over-rock stack."""
    _require_bounce()
    _require_bellhop()
    c_water = 1500.0
    freq_hz = 2000.0
    rock = {"speed": 3820.0, "density": 2.5, "attenuation": 0.25, "shear_speed": 1950.0, "shear_attenuation": 0.45}
    angles_deg = (60.0, 45.0, 25.0, 15.0)
    ranges = np.array([200.0 / math.tan(math.radians(a)) for a in angles_deg])

    # 1) Bare elastic half-space: Bottom Opt 'A' vs Bottom Opt 'F' (`brc=True`)
    env_a = OceanEnvironment(depth=200.0, sound_speed=c_water, bottom=dict(rock))
    env_f = OceanEnvironment(depth=200.0, sound_speed=c_water, bottom=dict(rock, brc=True, brc_angles=3601))
    arr_a = run_bellhop(env_a, freq_hz, 100.0, [100.0], ranges, n_beams=4001, angles=(-89.0, 89.0))
    arr_f = run_bellhop(env_f, freq_hz, 100.0, [100.0], ranges, n_beams=4001, angles=(-89.0, 89.0))
    for j in range(len(ranges)):
        ia = int(np.flatnonzero((arr_a.n_surface[0][j] == 0) & (arr_a.n_bottom[0][j] == 1))[0])
        ib = int(np.flatnonzero((arr_f.n_surface[0][j] == 0) & (arr_f.n_bottom[0][j] == 1))[0])
        ratio = arr_f.amplitude[0][j][ib] / arr_a.amplitude[0][j][ia]
        assert abs(20.0 * math.log10(abs(ratio))) < 0.05
        assert abs(math.degrees(math.atan2(ratio.imag, ratio.real))) < 0.5

    # 2) 2-layer fluid-over-elastic stack: Bellhop `.brc` arrival vs BOUNCE & ImageSourceProvider
    layers = [
        {"thickness_m": 0.6, "speed": 1550.0, "density": 1.5, "attenuation": 0.15},
        {"thickness_m": 1.4, "speed": 1700.0, "density": 1.9, "attenuation": 0.30},
    ]
    deg_b, r_bounce = _run_bounce(freq_hz, c_water, layers, rock, rmax_km=4.0, npts=1500)
    env_lay = OceanEnvironment(depth=200.0, sound_speed=c_water, bottom=dict(rock, layers=layers, brc_angles=3601))
    arr_lay = run_bellhop(env_lay, freq_hz, 100.0, [100.0], ranges, n_beams=4001, angles=(-89.0, 89.0))
    img_prov = ImageSourceProvider(c_water, surface_z=None, bottom_z=200.0, max_order=1,
                                   bottom=dict(rock, layers=layers), frequency=freq_hz)
    pts = np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, 100.0)])
    es_img = img_prov.eigenrays(np.array([0.0, 0.0, 100.0]), pts)
    jb = int(np.flatnonzero(es_img.n_bottom[0] == 1)[0])

    for j, (deg, rng) in enumerate(zip(angles_deg, ranges)):
        idx = int(np.flatnonzero((arr_lay.n_surface[0][j] == 0) & (arr_lay.n_bottom[0][j] == 1))[0])
        slant = math.hypot(rng, 200.0)
        r_bh = arr_lay.amplitude[0][j][idx] * slant
        r_b_at = np.interp(deg, deg_b, r_bounce.real) + 1j * np.interp(deg, deg_b, r_bounce.imag)
        r_im = es_img.amplitude[j, jb] * slant
        assert abs(20.0 * math.log10(abs(r_bh) / abs(r_b_at))) < 0.25
        assert abs(math.degrees(np.angle(r_bh / r_b_at))) < 2.0
        assert abs(abs(r_im) - abs(r_b_at)) < 1e-3


# --- 2. KRAKENC + SCOOTER + Bellhop inline-dict elastic waveguide cross-check ----------------------------------------

def test_scooter_and_krakenc_leaky_shear_waveguide_matches_ray_models():
    """On Pekeris-over-elastic waveguides in both classic shear regimes (Jensen et al. 2011 Sec. 2.4.4 `via secondary`):
    - chalk (`c_s = 1050 < c_w = 1500 < c_p = 2400 m/s`), where ALL water-trapped modes leak SV shear waves so
      real-axis `kraken.exe` finds zero real trapped modes while `krakenc.exe` matches `scooter.exe` within `< 0.5 dB`,
      and `ImageSourceProvider` + `bellhop.py` inline elastic `.env` agree with `scooter.exe` within `< 0.5 dB` median;
    - hard rock (`c_w = 1500 < c_s = 2100 < c_p = 4200 m/s`), where `scooter.exe` == `krakenc.exe` within `< 0.5 dB`
      and real-axis `kraken.exe` under-predicts leaky loss (`> 0.5 dB` too loud)."""
    kc_exe, kr_exe, fl_exe = _require_krakenc()
    _require_scooter()
    _require_bellhop()

    freq_hz = 150.0
    depth = 100.0
    c_water = 1500.0
    z_s, z_r = 30.0, 65.0  # z_s != z_r per D-197
    ranges = np.linspace(300.0, 1950.0, 166)

    # Regime A: chalk (`c_s < c_w < c_p`) — every water-trapped mode radiates leaky SV shear into the basement
    chalk = {"speed": 2400.0, "density": 2.2, "attenuation": 0.1, "shear_speed": 1050.0, "shear_attenuation": 0.5}
    p_sc = _run_scooter(freq_hz, depth, c_water, chalk, z_s, [z_r], ranges, rmax_km=25.0)[0]
    p_kc = _run_modal_oracle(kc_exe, fl_exe, freq_hz, depth, c_water, chalk, z_s, [z_r], ranges, c_high=2390.0)[0]
    p_kr = _run_modal_oracle(kr_exe, fl_exe, freq_hz, depth, c_water, chalk, z_s, [z_r], ranges, c_high=2390.0)[0]

    tl_sc = _window_tl_db(p_sc, width=15)
    tl_kc = _window_tl_db(p_kc, width=15)
    tl_kr = _window_tl_db(p_kr, width=15)

    assert float(np.max(np.abs(tl_sc - tl_kc))) < 0.5
    assert float(np.median(np.abs(tl_sc - tl_kc))) < 0.15
    # Real-axis KRAKEN misses complex leaky modes completely when c_s < c_w!
    assert float(np.median(tl_kr - tl_sc)) > 20.0

    # Our ray/eigenray providers with inline elastic `bottom` dict match SCOOTER range-windowed TL within < 0.5 dB median
    env_bh = OceanEnvironment(depth=depth, sound_speed=c_water, bottom=dict(chalk))
    arr_bh = run_bellhop(env_bh, freq_hz, z_s, [z_r], ranges, n_beams=2001, angles=(-85.0, 85.0))
    p_bh = np.array([arr_bh.pressure(0, j) for j in range(len(ranges))])
    tl_bh = _window_tl_db(p_bh, width=15)
    assert float(np.median(np.abs(tl_bh - tl_sc))) < 0.5

    img = ImageSourceProvider(c_water, surface_z=0.0, bottom_z=depth, max_order=12, bottom=dict(chalk))
    pts = np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, z_r)])
    es = img.eigenrays(np.array([0.0, 0.0, z_s]), pts)
    p_img = np.sum(es.amplitude * np.exp(-2j * np.pi * freq_hz * es.delay), axis=1)
    tl_img = _window_tl_db(p_img, width=15)
    assert float(np.median(np.abs(tl_img - tl_sc))) < 0.5

    # Regime B: hard rock (`c_w < c_s < c_p`) — SCOOTER == KRAKENC < 0.5 dB, real-axis KRAKEN under-predicts TL
    rock = {"speed": 4200.0, "density": 2.6, "attenuation": 0.1, "shear_speed": 2100.0, "shear_attenuation": 0.5}
    tl_sc_r = _window_tl_db(_run_scooter(freq_hz, depth, c_water, rock, z_s, [z_r], ranges, rmax_km=25.0)[0], width=15)
    tl_kc_r = _window_tl_db(_run_modal_oracle(kc_exe, fl_exe, freq_hz, depth, c_water, rock, z_s, [z_r], ranges, c_high=4190.0)[0], width=15)
    tl_kr_r = _window_tl_db(_run_modal_oracle(kr_exe, fl_exe, freq_hz, depth, c_water, rock, z_s, [z_r], ranges, c_high=4190.0)[0], width=15)
    assert float(np.max(np.abs(tl_sc_r - tl_kc_r))) < 0.5
    assert float(np.median(tl_sc_r - tl_kr_r)) > 0.5


# --- 3. Pulse-gated (`1/B`) broadband wave-oracle cross-check (Abraham 2019 Sec. 3.2.4.2) ----------------------------

def test_pulse_gated_1_over_b_broadband_tl_vs_cw_with_scooter_and_pyram():
    """Multi-frequency `scooter.exe` & `pyram` Fourier synthesis gated to the `1/B` direct-arrival window
    (clean-room from Abraham 2019 Sec. 3.2.4.2 `via secondary`, synthesis `ours`) isolates the direct arrival
    (`20 log10 r`) from later surface/bottom multipaths, whereas CW coherent TL exhibits multi-dB multipath swings."""
    _require_scooter()
    try:
        from pyram.PyRAM import PyRAM
    except ImportError:
        pytest.skip("PyRAM not installed (module pyram: pip install pyram==1.3.0)")

    depth = 150.0
    c_water = 1500.0
    z_s, z_r = 60.0, 70.0
    r_eval = 250.0
    sand = {"speed": 1700.0, "density": 1.9, "attenuation": 0.5}

    # Direct delay tau_0 = hypot(250, 10)/1500 = 0.16680 s; surface image tau_s = hypot(250, 130)/1500 = 0.18785 s.
    # Separation = 21.05 ms >> Hann mainlobe 2/B = 8.0 ms for B = 250 Hz (200..450 Hz, df = 5 Hz -> T_alias = 200 ms).
    freqs = np.linspace(200.0, 450.0, 51)
    bandwidth = float(freqs[-1] - freqs[0])
    win = np.hanning(len(freqs))
    weights = win / np.sum(win)

    p_sc_band = np.array([
        _run_scooter(float(f), depth, c_water, sand, z_s, [z_r], [r_eval], c_low=600.0, c_high=1.0e7, rmax_km=5.0)[0, 0]
        for f in freqs
    ])

    # Run PyRAM (BSD-3 parabolic equation) across the same frequency grid.
    # PyRAM returns cylindrical envelope psi(r, z) in exp(-i omega t) with carrier exp(i k0 r) factored out;
    # conjugate and apply cylindrical-to-spherical spreading + outgoing carrier exp(-i k0 r + i 3 pi / 4) / sqrt(r).
    one = lambda v: np.full((2, 1), float(v))  # noqa: E731
    p_ram_band = np.empty(len(freqs), dtype=np.complex128)
    for idx, f in enumerate(freqs):
        res = PyRAM(
            float(f), z_s, z_r,
            np.array([0.0, depth]), np.array([0.0]), one(c_water),
            np.array([0.0, 50.0]), np.array([0.0]),
            one(sand["speed"]), one(sand["density"]), one(sand["attenuation"]),
            np.array([[0.0, depth]], dtype=float),
            np=8, ns=1, lyrw=20, c0=c_water, dr=0.5, dz=0.2, ndz=1, zmplt=depth, rmax=r_eval,
        ).run()
        rng = float(res["Ranges"][-1])
        k0 = 2.0 * math.pi * float(f) / c_water
        p_ram_band[idx] = np.conj(complex(res["CP Line"][-1])) / math.sqrt(rng) * np.exp(-1j * k0 * rng + 0.75j * math.pi)

    r_direct = math.hypot(r_eval, z_r - z_s)
    tau_0 = r_direct / c_water
    t_grid = np.linspace(tau_0 - 0.015, tau_0 + 0.085, 4001)
    phasor = np.exp(2j * np.pi * freqs[:, None] * t_grid[None, :])
    h_sc = (weights[:, None] * p_sc_band[:, None] * phasor).sum(axis=0)
    h_ram = (weights[:, None] * p_ram_band[:, None] * phasor).sum(axis=0)

    # Gate strictly to [tau_0 - 1/B, tau_0 + 1/B]
    gate = np.abs(t_grid - tau_0) <= (1.0 / bandwidth)
    tl_gated_sc = -20.0 * math.log10(float(np.max(np.abs(h_sc[gate]))))
    tl_gated_ram = -20.0 * math.log10(float(np.max(np.abs(h_ram[gate]))))
    tl_free_field = 20.0 * math.log10(r_direct)

    # 1) 1/B-gated pulse peak recovers direct spherical spreading 20 log10(r_direct) within < 0.1 dB on BOTH oracles!
    assert abs(tl_gated_sc - tl_free_field) < 0.1
    assert abs(tl_gated_ram - tl_free_field) < 0.1
    assert abs(tl_gated_sc - tl_gated_ram) < 0.1

    # 2) Full-record integrated pulse energy exceeds the 1/B-gated direct-arrival energy (multipath arrivals contribute)
    dt = float(t_grid[1] - t_grid[0])
    e_gated = float(np.sum(np.abs(h_sc[gate]) ** 2) * dt)
    e_total = float(np.sum(np.abs(h_sc) ** 2) * dt)
    assert 10.0 * math.log10(e_total / e_gated) > 2.0

    # 3) Across frequencies in the band, narrowband CW TL swings by > 10 dB from multipath interference while 1/B-gated TL is steady
    cw_tls = -20.0 * np.log10(np.abs(p_sc_band))
    assert float(cw_tls.max() - cw_tls.min()) > 10.0


# --- 4. `depthplan` and `Bellhop3DProvider` over elastic rock vs fluid rock ------------------------------------------

def test_depthplan_over_elastic_rock_lowers_bottom_return_in_both_branches():
    """`depthplan.factor` over elastic rock (`shear_speed > 0`) predicts lower waveguide energy (`energy_db`) than
    fluid rock (`shear_speed = 0`) of the same `(c_p, rho, alpha_p)` in both the isovelocity and Bellhop branches."""
    _require_bellhop()
    rock_el = {"speed": 3820.0, "density": 2.5, "attenuation": 0.75, "shear_speed": 1900.0, "shear_attenuation": 4.64}
    rock_fl = {"speed": 3820.0, "density": 2.5, "attenuation": 0.75, "shear_speed": 0.0}

    # 1) Isovelocity image-series branch
    env_iso_el = {"name": "iso_el", "water_depth_m": 100.0, "sound_speed_m_s": 1500.0, "wind_speed_m_s": 3.0, "bottom": rock_el}
    env_iso_fl = {"name": "iso_fl", "water_depth_m": 100.0, "sound_speed_m_s": 1500.0, "wind_speed_m_s": 3.0, "bottom": rock_fl}
    f_iso_el = depthplan.factor(env_iso_el, 6000.0, 8000.0, [30.0], [55.0], [800.0, 1500.0])
    f_iso_fl = depthplan.factor(env_iso_fl, 6000.0, 8000.0, [30.0], [55.0], [800.0, 1500.0])
    assert "elastic bottom" in f_iso_el["method"] and "fluid bottom" in f_iso_fl["method"]
    assert np.all(f_iso_el["energy_db"] < f_iso_fl["energy_db"] - 0.5)

    # 2) Sound-speed profile (Bellhop) branch (both inline dict and {sediment: 'rock'})
    prof = {"depth_m": [0.0, 100.0], "speed_m_s": [1508.0, 1496.0]}
    env_bh_el = {"name": "bh_el", "water_depth_m": 100.0, "profile": prof, "wind_speed_m_s": 3.0, "bottom": {"sediment": "rock"}}
    env_bh_fl = {"name": "bh_fl", "water_depth_m": 100.0, "profile": prof, "wind_speed_m_s": 3.0,
                 "bottom": {"sediment": "rock", "shear_speed": 0.0}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_bh_el = depthplan.factor(env_bh_el, 6000.0, 8000.0, [30.0], [55.0], [800.0, 1500.0])
        f_bh_fl = depthplan.factor(env_bh_fl, 6000.0, 8000.0, [30.0], [55.0], [800.0, 1500.0])
    assert np.all(f_bh_el["energy_db"] < f_bh_fl["energy_db"] - 0.5)


def test_bellhop3d_provider_over_elastic_rock_lowers_bottom_bounce():
    """`Bellhop3DProvider` (`eigenray3d`) over an elastic rock bottom lowers the bottom-bounce eigenray amplitude
    relative to a fluid rock bottom of identical `(c_p, rho, alpha_p)` (`> 2 dB` at ~20 deg grazing)."""
    _require_bellhop3d()
    c_water = 1528.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env_el = OceanEnvironment(depth=150.0, sound_speed=c_water, sediment="rock", elastic=True)
        env_fl = OceanEnvironment(depth=150.0, sound_speed=c_water, sediment="rock", elastic=False)

    # Single bearing & compact fan (n_alpha=241, n_beta=21 over 10 deg) so the 2x2 Bellhop3D runs finish in ~3 s!
    kw = dict(frequency=2000.0, max_range=600.0, range_step=50.0, depth_step=25.0, bearing_step=1.0,
              n_alpha=241, angles=(-35.0, 35.0), n_beta=21, azimuth_span=10.0)
    p_el = Bellhop3DProvider(env_el, **kw)
    p_fl = Bellhop3DProvider(env_fl, **kw)

    # Source at 75 m, point at range 400 m, depth 75 m -> 1-bottom-bounce grazing = atan2(150, 400) = 20.56 deg
    src = np.array([0.0, 0.0, 75.0])
    pt = np.array([[400.0, 0.0, 75.0]])
    es_el = p_el.eigenrays(src, pt)
    es_fl = p_fl.eigenrays(src, pt)

    j_el = int(np.flatnonzero((es_el.n_surface[0] == 0) & (es_el.n_bottom[0] == 1) & es_el.valid[0])[0])
    j_fl = int(np.flatnonzero((es_fl.n_surface[0] == 0) & (es_fl.n_bottom[0] == 1) & es_fl.valid[0])[0])
    loss_diff_db = 20.0 * math.log10(abs(es_fl.amplitude[0, j_fl]) / abs(es_el.amplitude[0, j_el]))
    assert loss_diff_db > 2.0
