"""SPARC (Acoustics Toolbox, GPL-3) as an external, test-only pulse oracle.

What SPARC is, from the toolbox's own documentation (`doc/sparc.htm`) and the header of `Scooter/sparc.f90` at the
pinned revision 8b4682b (status `confirmed`, read there): "SACLANTCEN Pulse Acoustic Research Code", an
"experimental time-marched FFP" (a finite-element, time-domain, wavenumber-integration program; Porter, JASA 87,
2013-2023 (1990), the method's paper, `unconfirmed`: not read). For a range-independent (horizontally stratified)
ocean of FLUID layers it marches each horizontal wavenumber's depth problem forward in time with linear finite
elements in depth, and sums the wavenumbers with the far-field form of the Bessel function into pressure time series.
Read in the source, and so the limits of this oracle:
- top and bottom must be vacuum ('V') or rigid ('R'): no half-space (GETPAR refuses one); a "half-space" here is a
  thick layer whose floor's echo arrives after the window that is compared;
- fluid only: the stiffness and mass matrices hold the compressional speed and density, no shear (an elastic bottom
  cannot be represented);
- attenuation enters as a damping term fixed at the ENV file's nominal frequency;
- single precision (REAL / COMPLEX) arithmetic; the receiver time series (`.rts`) is written as text in G15.6;
- mode 'R' (range stack, one receiver depth Rz(1), many ranges) and mode 'D' (depth stack, one range Rr(1), many
  depths) scale differently: 'D' carries an extra 1/sqrt(pi) (`KERNEL`, `EXTRACT`); `PRESSURE_SCALE` below holds the
  factor between each mode's output and the pressure of the 3-D wave equation (ours, derived from the source, and
  measured in tests/python/test_sparc_oracle.py: free space);
- the wavenumber grid has Nk = 1000 RMax(km) (kMax - kMin) / (2 pi) points, kMax = 2 pi fMax / cLow: its spacing is
  2 pi / RMax, so the field is aliased in range with period RMax (choose RMax well past the receivers).

The source pulse is ours, written to the `STSFIL` file that SPARC's `ReadSTS` opens (pulse option 'F'); no canned
wavelet of the toolbox is used. The environment file follows `doc/sparc.htm` (KRAKEN's file plus the pulse, receiver
range, output time and time-integration lines). The `.rts` reader is ours, from the format the program writes
(a title line, the count and the positions, then rows `time, values`).

Nothing here is imported by `python/gpusonar` or `libs/`: it lives under tests/ and runs `sparc.exe` as a separate
process in a temporary directory. The program is found as `scooter.exe` is (tests/python/test_wave_oracles.py):
`GPUSONAR_KRAKEN_DIR` pointing at a toolbox build (`Scooter/sparc.exe`) or a directory holding `sparc.exe`.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np

VARIABLE = "GPUSONAR_KRAKEN_DIR"

# Output of mode m = PRESSURE_SCALE[m] * p, p the pressure of (1/c^2) p_tt - laplacian p = 2 pi s(t) delta(x - x_s)
# for the source time series s written to STSFIL (ours: SPARC's depth equation (1/rho c^2) u_tt - d/dz (1/rho du/dz)
# + k^2/rho u = s(t) delta(z - z_s) with p = int u J0(k r) k dk, so free-space p = s(t - R/c) / (2 R); mode 'R' sums
# sqrt(2) dk sqrt(k / r) Re{u e^(-i (k r - pi/4))}, sqrt(pi) times the far-field J0 integral; mode 'D' divides that
# by sqrt(pi)). Measured: test_sparc_oracle.py::test_free_space_delay_spreading_and_shape.
PRESSURE_SCALE = {"R": math.sqrt(math.pi), "D": 1.0}


def find_sparc() -> str | None:
    root = os.environ.get(VARIABLE)
    if not root:
        return None
    for path in (os.path.join(root, "Scooter", "sparc.exe"), os.path.join(root, "sparc.exe")):
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


@dataclass
class Medium:
    """One fluid layer from `z_top` to `z_bottom` (m), `n_mesh` finite elements, and its profile: rows
    (z, c (m/s), rho (g/cm^3), attenuation (dB per wavelength, at the run's nominal frequency)), first row at z_top,
    last at z_bottom (c-linear between rows)."""
    z_top: float
    z_bottom: float
    n_mesh: int
    rows: list

    @staticmethod
    def uniform(z_top: float, z_bottom: float, c: float, rho: float = 1.0, atten: float = 0.0,
                h: float | None = None, n_mesh: int | None = None) -> "Medium":
        if n_mesh is None:
            n_mesh = int(math.ceil((z_bottom - z_top) / h))
        return Medium(z_top, z_bottom, n_mesh, [(z_top, c, rho, atten), (z_bottom, c, rho, atten)])

    @staticmethod
    def profile(depth, speed, rho: float = 1.0, atten: float = 0.0, h: float = 0.1) -> "Medium":
        depth = [float(z) for z in depth]
        rows = [(z, float(c), rho, atten) for z, c in zip(depth, speed)]
        return Medium(depth[0], depth[-1], int(math.ceil((depth[-1] - depth[0]) / h)), rows)


@dataclass
class Run:
    """What SPARC returned: `t` [n_t] s, `p` [n_pos, n_t] in the program's units (divide by PRESSURE_SCALE[mode]
    for the pressure of the 3-D wave equation with source 2 pi s(t)), `positions` (m: ranges for mode 'R', depths for
    'D'), `seconds` (wall time of the program), and the time step and wavenumber count from its print file."""
    t: np.ndarray
    p: np.ndarray
    positions: np.ndarray
    mode: str
    seconds: float
    deltat: float | None = None
    nk: int | None = None
    prt_tail: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def pressure(self) -> np.ndarray:
        return self.p / PRESSURE_SCALE[self.mode]


def _num(x: float) -> str:
    return repr(float(x))


def env_text(media: list, *, top: str = "V", bottom: str = "V", freq: float, c_low: float, c_high: float,
             rmax_km: float, source_depth: float, receiver_depths, receiver_ranges_m, times, mode: str = "R",
             fmin: float = 0.0, fmax: float, tstart: float = 0.0, tmult: float = 0.9, alpha: float = 0.0,
             beta: float = 0.0, v: float = 0.0, title: str = "gpusonar sparc oracle") -> str:
    """The environment file (`doc/sparc.htm`: KRAKEN's file, then the pulse, receiver ranges, output times and the
    time-integration line). `times` is either (t0, t1, n) for n equally spaced output times or an explicit list."""
    if top not in ("V", "R") or bottom not in ("V", "R"):
        raise ValueError("SPARC takes only vacuum ('V') or rigid ('R') boundaries")
    if mode not in ("R", "D"):
        raise ValueError("mode is 'R' (range stack) or 'D' (depth stack)")
    lines = [f"'{title}'", _num(freq), str(len(media)), f"'C{top}W {mode}'"]
    for m in media:
        lines.append(f"{int(m.n_mesh)} 0.0 {_num(m.z_bottom)}")
        for z, c, rho, att in m.rows:
            lines.append(f"{_num(z)} {_num(c)} 0.0 {_num(rho)} {_num(att)} 0.0 /")
    lines.append(f"'{bottom}' 0.0")
    lines.append(f"{_num(c_low)} {_num(c_high)}")
    lines.append(_num(rmax_km))
    lines.append("1")
    lines.append(f"{_num(source_depth)} /")
    rz = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    lines.append(str(len(rz)))
    lines.append(" ".join(_num(z) for z in rz) + " /")
    lines.append("'FN+N'")                       # from STSFIL, no Hilbert transform, no sign flip, no filter
    lines.append(f"{_num(fmin)} {_num(fmax)}")
    rr = np.atleast_1d(np.asarray(receiver_ranges_m, dtype=float)) / 1000.0
    lines.append(str(len(rr)))
    lines.append(" ".join(_num(r) for r in rr) + " /")
    if isinstance(times, tuple) and len(times) == 3:
        t0, t1, n = times
        lines.append(str(int(n)))
        lines.append(f"{_num(t0)} {_num(t1)} /")
    else:
        tt = np.asarray(times, dtype=float)
        lines.append(str(len(tt)))
        lines.append(" ".join(_num(t) for t in tt) + " /")
    lines.append(f"{_num(tstart)} {_num(tmult)} {_num(alpha)} {_num(beta)} {_num(v)}")
    return "\n".join(lines) + "\n"


def sts_text(t, s, source_depth: float) -> str:
    """The source time series file STSFIL (`Scooter`'s `ReadSTS`: a title, the number of source depths and the depths,
    then rows `time value`)."""
    out = ["'gpusonar pulse'", f"1 {_num(source_depth)}"]
    out += [f"{float(a)!r} {float(b)!r}" for a, b in zip(t, s)]
    return "\n".join(out) + "\n"


def read_rts(path: str):
    """(positions (m), t [n_t], values [n_pos, n_t]) of a receiver time series file written by SPARC."""
    with open(path) as f:
        text = f.read()
    _title, rest = text.split("\n", 1)
    tok = rest.split()
    n = int(tok[0])
    pos = np.array([float(x) for x in tok[1:1 + n]])
    vals = np.array([float(x) for x in tok[1 + n:]])
    if vals.size % (n + 1):
        raise ValueError(f"{path}: {vals.size} values do not form rows of {n + 1}")
    rows = vals.reshape(-1, n + 1)
    return pos, rows[:, 0], rows[:, 1:].T


def run_sparc(media: list, *, pulse_t, pulse_s, keep: str | None = None, timeout: float = 3600.0, **kw) -> Run:
    """Run `sparc.exe` (a separate process) in a temporary directory on `env_text(media, **kw)` with the source pulse
    (pulse_t, pulse_s) and read its `.rts`. `keep`: a directory to copy the input files to (for a reader)."""
    exe = find_sparc()
    if exe is None:
        raise FileNotFoundError(f"sparc.exe not found (set {VARIABLE})")
    env = env_text(media, **kw)
    sts = sts_text(pulse_t, pulse_s, kw["source_depth"])
    with tempfile.TemporaryDirectory(prefix="gpusonar_sparc_") as tmp:
        with open(os.path.join(tmp, "run.env"), "w") as f:
            f.write(env)
        with open(os.path.join(tmp, "STSFIL"), "w") as f:
            f.write(sts)
        if keep:
            os.makedirs(keep, exist_ok=True)
            for name, text in (("run.env", env), ("STSFIL", sts)):
                with open(os.path.join(keep, name), "w") as f:
                    f.write(text)
        t0 = time.perf_counter()
        proc = subprocess.run([exe, "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        seconds = time.perf_counter() - t0
        prt = ""
        if os.path.exists(os.path.join(tmp, "run.prt")):
            with open(os.path.join(tmp, "run.prt"), errors="replace") as f:
                prt = f.read()
        rts = os.path.join(tmp, "run.rts")
        if proc.returncode != 0 or not os.path.exists(rts) or "FATAL ERROR" in prt.upper():
            have = "present" if os.path.exists(rts) else "missing"
            raise RuntimeError(f"sparc.exe failed (exit {proc.returncode}, .rts {have}, files {sorted(os.listdir(tmp))}): "
                               f"{proc.stderr[-400:]} {proc.stdout[-400:]} {prt[-300:]}")
        pos, t, p = read_rts(rts)
    m = re.search(r"Time step =\s*([0-9.Ee+-]+)", prt)
    nk = re.search(r"Nk =\s*([0-9]+)", prt)
    return Run(t=t, p=p, positions=pos, mode=kw.get("mode", "R"), seconds=seconds,
               deltat=float(m.group(1)) if m else None, nk=int(nk.group(1)) if nk else None, prt_tail=prt[-600:])


# --- the pulse and comparisons (ours) ------------------------------------------------------------------------------

@dataclass
class GaussianPulse:
    """s(t) = exp(-t'^2 / (2 sigma^2)) cos(2 pi fc t'), t' = t - t0, sigma = cycles_sigma / fc, t0 = n_sigma sigma (it
    starts at t = 0). Spectrum: Gaussians of standard deviation 1 / (2 pi sigma) about +-fc. Its analytic signal is
    exp(-t'^2 / (2 sigma^2)) exp(i 2 pi fc t') up to the negative-frequency tail, exp(-(2 pi cycles_sigma)^2 / 2)
    relative (3e-9 at cycles_sigma = 1)."""
    fc: float
    cycles_sigma: float = 1.0
    n_sigma: float = 6.0
    samples_per_cycle: int = 200

    @property
    def sigma(self) -> float:
        return self.cycles_sigma / self.fc

    @property
    def t0(self) -> float:
        return self.n_sigma * self.sigma

    def fmax(self, n_std: float = 5.5) -> float:
        """fc + n_std spectral standard deviations (5.5: the spectrum is 3e-7 of its peak there)."""
        return self.fc + n_std / (2.0 * np.pi * self.sigma)

    def samples(self):
        dt = 1.0 / (self.samples_per_cycle * self.fc)
        t = np.arange(0.0, 2.0 * self.t0 + dt / 2, dt)
        return t, self.real(t)

    def analytic(self, t) -> np.ndarray:
        u = np.asarray(t, dtype=float) - self.t0
        return np.exp(-0.5 * (u / self.sigma) ** 2 + 2j * np.pi * self.fc * u)

    def real(self, t) -> np.ndarray:
        return self.analytic(t).real


def ray_series(t, pulse: GaussianPulse, delays, amplitudes) -> np.ndarray:
    """p(t) = sum Re{A_k a(t - tau_k)}, a the pulse's analytic signal: eigenrays in the suite's exp(+i omega t)
    convention (a phase on A multiplies the positive frequencies; EigenraySet's amplitude is the pressure for unit
    pressure at 1 m)."""
    t = np.asarray(t, dtype=float)
    out = np.zeros(len(t))
    for tau, amp in zip(np.atleast_1d(delays), np.atleast_1d(amplitudes)):
        out += np.real(complex(amp) * pulse.analytic(t - float(tau)))
    return out


def analytic_signal(x: np.ndarray) -> np.ndarray:
    """x + i H[x] of a real series (positive frequencies doubled)."""
    n = x.shape[-1]
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(np.fft.fft(x, axis=-1) * h, axis=-1)


def compare(t, ref, test, window=None, fc: float | None = None) -> dict:
    """Inside `window` (t0, t1): `corr`, the correlation coefficient of the two real series; `delay`, the lag of
    `test` behind `ref` (s) at the peak of the envelope of their cross-correlation (parabola-refined); `amp_db`, peak
    envelope of test over that of ref (dB); and, with `fc`, `phase_deg`, the phase of test against ref at the
    cross-correlation peak once the lag is removed (exp(+i omega t): positive = test advanced in phase)."""
    t = np.asarray(t, dtype=float)
    sel = np.ones(len(t), dtype=bool) if window is None else (t >= window[0]) & (t <= window[1])
    a, b = np.asarray(ref, dtype=float)[sel], np.asarray(test, dtype=float)[sel]
    dt = t[1] - t[0]
    corr = float(np.dot(a, b) / math.sqrt(np.dot(a, a) * np.dot(b, b)))
    n = 1 << int(math.ceil(math.log2(2 * len(a))))
    xa, xb = np.fft.fft(a, n), np.fft.fft(b, n)
    h = np.zeros(n)
    h[0] = 1.0
    h[1:n // 2] = 2.0
    xc = np.fft.ifft(np.conj(xa) * xb * h)                     # analytic cross-correlation, lag of b behind a
    env = np.abs(xc)
    k = int(np.argmax(env))
    km, k0, kp = env[k - 1], env[k], env[(k + 1) % n]
    den = km - 2 * k0 + kp
    frac = 0.5 * (km - kp) / den if den != 0 else 0.0
    k_signed = k if k < n // 2 else k - n
    lag = (k_signed + frac) * dt
    out = {"corr": corr, "delay": lag,
           "amp_db": 20.0 * math.log10(np.abs(analytic_signal(b)).max() / np.abs(analytic_signal(a)).max())}
    if fc is not None:
        # the cross-correlation's phase at its sample k, less the carrier's turn between that sample and the lag
        ph = np.angle(xc[k]) - 2.0 * np.pi * fc * (k_signed * dt - lag)
        out["phase_deg"] = float(np.degrees(np.angle(np.exp(1j * ph))))
    return out


def fit_arrivals(t, p, pulse: GaussianPulse, delays, window, merge: float = 0.05):
    """Least-squares complex amplitudes of arrivals at known `delays` in a real series p(t) inside `window`:
    p ~ sum_g Re{c_g a(t - tau_g)} (exp(+i omega t)), the delays within `merge` sigma of each other merged into one
    group (a symmetric pair of paths cannot be told apart). Returns (groups: list of index arrays into `delays`,
    their delays, the complex c_g, the condition number of the fit, the residual's energy over p's in the window)."""
    t = np.asarray(t, dtype=float)
    d = np.asarray(delays, dtype=float)
    order = np.argsort(d)
    groups, cur = [], [int(order[0])]
    for k in order[1:]:
        if d[k] - d[cur[-1]] < merge * pulse.sigma:
            cur.append(int(k))
        else:
            groups.append(np.array(cur))
            cur = [int(k)]
    groups.append(np.array(cur))
    tau = np.array([d[g].mean() for g in groups])
    sel = (t >= window[0]) & (t <= window[1])
    cols = []
    for tg in tau:
        a = pulse.analytic(t[sel] - tg)
        cols += [a.real, -a.imag]
    m = np.column_stack(cols)
    y = np.asarray(p, dtype=float)[sel]
    x, *_ = np.linalg.lstsq(m, y, rcond=None)
    c = x[0::2] + 1j * x[1::2]
    resid = y - m @ x
    return groups, tau, c, float(np.linalg.cond(m)), float(np.dot(resid, resid) / np.dot(y, y))
