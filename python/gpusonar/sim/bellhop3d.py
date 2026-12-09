"""Bellhop3D as an external program: its input writers, its arrivals reader and the merging of its beam
contributions into eigenrays (docs/tasks/PROPAGATION_3D.md, option A, packages P2 and P3).

Bellhop3D (Acoustics Toolbox, M. Porter; GPL-3) is run as a separate process, exactly as Bellhop is
(sim/bellhop.py): files are written, `bellhop3d.exe` runs in a temporary directory, its output is read back.
Nothing of it is linked or copied into this package (docs/OPEN_SOURCE.md rules 2 and 3; the owner approved it as
an opt-in provider, 2026-11-26). The executable is GPUSONAR_BELLHOP3D, else `bellhop3d.exe` beside
GPUSONAR_BELLHOP (an Acoustics Toolbox build puts both in Bellhop/; tools/build_oracles.sh builds it), else on
PATH.

File formats, from the Acoustics Toolbox at HEAD 8b4682b (opened; format only): the run-type letters and the
beam fan from doc/bellhop3d.htm (RunType(6:6) '2' = N x 2-D, '3' = 3-D; bearings in degrees, "math convention
with 0 degrees pointing along the x-axis": here x is north and y east, so a bearing turns from north towards
east as the suite's azimuths do); the bathymetry file from Bellhop/bdry3DMod.f90, ReadBTY3D (a type letter, Nx,
the x values in km, Ny, the y values in km, then Ny rows of Nx depths in m); the arrivals file from
Bellhop/ReadEnvironmentBell.f90 (its header: '3D', the frequency, the source x, y, z, the receiver depths,
ranges and bearings: positions in metres, the program having converted its km inputs, misc/SourceReceiverPositions.f90) and Bellhop/ArrMod.f90, WriteArrivalsASCII3D and
WriteArrivalsBinary3D (per bearing, depth, range: the count, then per arrival amplitude, phase (degrees), delay
(real, imaginary: s), source declination and azimuth, receiver declination and azimuth (degrees), surface and
bottom bounces). In 3-D mode the amplitudes are those of the coherent field (the arrival influence is that of
the coherent TL run, Bellhop/influence3D.f90 ApplyContribution, which ScalePressure3D leaves unscaled for these
beam types); in N x 2-D mode the writer applies 1 / sqrt(r) itself.

What Bellhop3D's arrivals are, and why they are merged here (measured, docs/tasks/PROPAGATION_3D.md section 1
item 3 and P2): one receiver gets one arrival per beam contribution that the program did not join to the one
before it. It joins only consecutive contributions (ArrMod.f90 AddArr3D: phase and omega * delay within 0.05),
and consecutive means adjacent in declination: neighbours in azimuth are traced a whole declination fan apart,
so a single ray family reaches a receiver as tens to hundreds of entries. `merge_arrivals` sums them back.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field

import numpy as np

from . import engine as _engine
from .propagation import EigenrayProvider
from .bellhop import DEFAULT_MAX_ARRIVALS_CAP
from .bellhop import _kernel_speed  # sonar-iiql


class Bellhop3DError(RuntimeError):
    pass


def find_bellhop3d() -> str | None:
    """Path of the Bellhop3D executable, or None.

    GPUSONAR_BELLHOP3D when it exists; else GPUSONAR_BELLHOP itself when it names a generic or 3-D `bellhopcxx` /
    `bellhopcuda` (one program for 2-D and 3-D, named by the user); else, when GPUSONAR_BELLHOP names a 2-D (or Nx2D)
    only one of those, the 3-D program of the same build beside it (`bellhopcxx3d` beside `bellhopcxx2d`; sonar-249n:
    the 2-D program refuses -3); else `bellhop3d.exe` beside GPUSONAR_BELLHOP; else the built-in Fortran
    `bellhop3d.exe` of the CMake build (sim/bellhop.py BUILTIN_DIR, python/gpusonar/_bin; sonar-vuey); else
    `bellhop3d.exe` or `bellhop3d` on PATH; else `bellhopcxx`, then `bellhopcuda`, on PATH. As for Bellhop
    (sim/bellhop.py, sonar-6wai): a program in place of a missing GPUSONAR_BELLHOP3D, or a `bellhopcxx` /
    `bellhopcuda` the user did not name, is a fallback, warned once and refused under GPUSONAR_BELLHOP_NO_FALLBACK=1.
    """
    from .bellhop import bhc_on_path, bhc_program, builtin_program, find_configured, no_fallback, warn_fallback
    found, configured = find_configured("GPUSONAR_BELLHOP3D")
    if found:
        return found
    if configured and no_fallback():
        return None
    why = f"GPUSONAR_BELLHOP3D={os.environ.get('GPUSONAR_BELLHOP3D')} was not found" if configured else None
    bh = os.environ.get("GPUSONAR_BELLHOP", "")
    if bh:
        kind = bhc_program(bh)
        if os.path.exists(bh) and kind is not None and kind[1] in ("", "3d"):
            if why:
                warn_fallback("Bellhop3D", bh, why + "; using GPUSONAR_BELLHOP")
            return bh
        if kind is not None:
            sibling = os.path.join(os.path.dirname(bh), f"bellhop{kind[0]}3d")
            if os.path.exists(sibling):
                if why:
                    warn_fallback("Bellhop3D", sibling, why + "; using the 3-D program beside GPUSONAR_BELLHOP")
                return sibling
        beside = os.path.join(os.path.dirname(bh or "."), "bellhop3d.exe")
        if os.path.exists(beside):
            if why:
                warn_fallback("Bellhop3D", beside, why + "; using the one beside GPUSONAR_BELLHOP")
            return beside
    builtin = builtin_program("bellhop3d.exe")
    if builtin:
        if why:
            warn_fallback("Bellhop3D", builtin, why + "; the built-in Fortran Bellhop3D of the CMake build")
        return builtin
    native = shutil.which("bellhop3d.exe") or shutil.which("bellhop3d")
    if native:
        if why:
            warn_fallback("Bellhop3D", native, why)
        return native
    if no_fallback():
        return None
    return bhc_on_path("Bellhop3D", why or "no bellhop3d.exe or bellhop3d found")


def _vector(values, scale=1.0, fmt="{:.6f}") -> str:
    """A Bellhop vector: 'first last /' when equally spaced (Bellhop fills it in), else every value."""
    v = np.atleast_1d(np.asarray(values, dtype=float)) * scale
    if len(v) > 2 and np.allclose(np.diff(v), v[1] - v[0], rtol=0.0, atol=1e-9 * max(1.0, np.abs(v).max())):
        return f"{fmt.format(v[0])} {fmt.format(v[-1])} /"
    return " ".join(fmt.format(x) for x in v) + " /"


def write_bty3d(path: str, depth_fn, x, y) -> None:
    """The bed as Bellhop3D's rectilinear grid ('R'): `depth_fn(x, y)` (m, positive down) sampled on x and y (m)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    table = np.asarray(depth_fn(x[None, :], y[:, None]), dtype=float)          # [ny, nx]: one row per y
    with open(path, "w", encoding="ascii") as f:
        f.write("'R'\n" + f"{len(x)}\n" + " ".join(f"{v / 1000.0:.6f}" for v in x) + "\n"
                + f"{len(y)}\n" + " ".join(f"{v / 1000.0:.6f}" for v in y) + "\n"
                + "".join(" ".join(f"{d:.4f}" for d in row) + "\n" for row in table))


def _unpack_bottom3d(bottom, c_bottom: float) -> tuple[float, float, float, float, float]:
    """Unpack a 3-/5-tuple, inline dict, or sediment name into `(speed, density, attenuation, shear_speed, shear_attenuation)`."""
    if isinstance(bottom, str):
        from . import bottom as bottom_mod
        half = bottom_mod.halfspace(bottom, c_bottom)
        return (float(half["speed"]), float(half["density"]), float(half["attenuation"]),
                float(half.get("shear_speed", 0.0)), float(half.get("shear_attenuation", 0.0)))
    if isinstance(bottom, dict):
        b = dict(bottom)
        use_elastic = bool(b.pop("elastic", True))
        explicit_cs = b.get("shear_speed")
        if "sediment" in b and b["sediment"] is not None:
            from . import bottom as bottom_mod
            sed = b.pop("sediment")
            sed_file = b.pop("sediment_file", None)
            half = (bottom_mod.halfspace(sed, c_bottom, sed_file) if use_elastic
                    else bottom_mod.fluid_halfspace(sed, c_bottom, sed_file))
            b = dict(half, **{k: v for k, v in b.items() if v is not None})
        w_rho = float(b.get("water_density", 1.0))
        if not (w_rho > 0.0 and np.isfinite(w_rho)):
            raise ValueError("write_env3d: bottom.water_density must be > 0")
        cs = float(b.get("shear_speed") or 0.0)
        att_s = float(b.get("shear_attenuation") or 0.0)
        if not use_elastic and explicit_cs is not None and float(explicit_cs) > 0.0:
            import warnings
            warnings.warn("write_env3d: elastic=False ignores bottom.shear_speed > 0; treating bottom as fluid",
                          UserWarning, stacklevel=3)
            cs, att_s = 0.0, 0.0
        return (float(b["speed"]), float(b["density"]) / w_rho, float(b["attenuation"]),
                cs if use_elastic else 0.0, att_s if use_elastic else 0.0)
    speed, density, attenuation, *shear = bottom
    cs = float(shear[0]) if shear and shear[0] else 0.0
    att_s = float(shear[1]) if len(shear) > 1 and shear[1] else 0.0
    return float(speed), float(density), float(attenuation), cs, att_s


def write_env3d(path: str, *, frequency: float, profile, depth: float, bottom, source_depth: float, receiver_depths,
                ranges, bearings_deg, run_type: str, mode: str, n_alpha: int, alpha_deg, n_beta: int, beta_deg,
                box_km, beam: str = "B", title: str = "gpusonar 3-D", brc: bool = False) -> None:
    """The `.env` of a Bellhop3D run with a source at (0, 0, `source_depth`): `profile` = (z [m], c [m/s]) of the
    water down to `depth`, `bottom` = (speed, density, attenuation dB/wavelength[, shear speed, shear attenuation]),
    inline dict, or sediment name of a fluid or acousto-elastic half-space under the bed of the `.bty` beside it ('A~',
    or 'F~' when `brc=True` for `<root>.brc`), receivers on the bearings x depths x ranges given (m, degrees),
    `run_type` 'I', 'C', 'A' or 'a', `mode` '2' or '3', `beam` Bellhop's beam letter."""
    z, c = (np.asarray(v, dtype=float) for v in profile)
    rz = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    rr = np.atleast_1d(np.asarray(ranges, dtype=float))
    th = np.atleast_1d(np.asarray(bearings_deg, dtype=float))
    lines = [f"'{title}'", f"{frequency:.6f}", "1", "'CVW'", f"{len(z)}  0.0  {depth:.4f}"]
    lines += [f"  {zi:.4f}  {ci:.4f}  /" for zi, ci in zip(z, c)]
    if brc:
        lines += ["'F~' 0.0"]
    else:
        speed, density, attenuation, cs, att_s = _unpack_bottom3d(bottom, float(np.interp(depth, z, c)))
        half = (f" {depth:.4f}  {speed:.4f} 0.0 {density:.4f} {attenuation:.4f} /" if not cs else
                f" {depth:.4f}  {speed:.4f} {cs:.4f} {density:.4f} {attenuation:.4f} {att_s:.4f} /")
        lines += ["'A~' 0.0", half]
    lines += ["1", "0.0 /", "1", "0.0 /", "1", f"{source_depth:.4f} /",
              f"{len(rz)}", " ".join(f"{v:.4f}" for v in rz) + " /",
              f"{len(rr)}", _vector(rr, 1e-3),
              f"{len(th)}", _vector(th),
              f"'{run_type}{beam}   {mode}'", f"{n_alpha}", f"{alpha_deg[0]:.3f} {alpha_deg[1]:.3f} /",
              f"{n_beta}", f"{beta_deg[0]:.3f} {beta_deg[1]:.3f} /",
              f"0.0  {box_km[0]:.4f} {box_km[1]:.4f} {1.05 * depth:.4f}"]
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")


# --- the arrivals file ---------------------------------------------------------------------------------------------

@dataclass
class Arrivals3D:
    """Bellhop3D arrivals for one source: per receiver (bearing i_theta, depth i_z, range i_r) arrays of the same
    length. Amplitudes complex in the suite's exp(+i omega t) convention (an echo of delay tau carries
    exp(-j 2 pi f tau)): Bellhop writes phases for exp(-i omega t), so they are conjugated here, as sim/bellhop.py
    does. Angles in radians: declination positive towards greater depth, azimuth from x (north) towards y (east)."""

    frequency: float
    source: np.ndarray                      # (x, y, z): m, in the run's frame (the provider puts the source at 0, 0)
    depths: np.ndarray
    ranges: np.ndarray                      # m
    bearings: np.ndarray                    # degrees, as given
    amplitude: dict = field(default_factory=dict)       # (i_theta, i_z, i_r) -> complex [n]
    delay: dict = field(default_factory=dict)           # s (the real part; the imaginary part is attenuation)
    source_decl: dict = field(default_factory=dict)
    source_azim: dict = field(default_factory=dict)
    receiver_decl: dict = field(default_factory=dict)
    receiver_azim: dict = field(default_factory=dict)
    n_surface: dict = field(default_factory=dict)
    n_bottom: dict = field(default_factory=dict)

    def keys(self):
        return [(t, z, r) for t in range(len(self.bearings)) for z in range(len(self.depths)) for r in range(len(self.ranges))]

    def counts(self) -> np.ndarray:
        return np.array([len(self.amplitude[k]) for k in self.keys()])

    def energy(self, key) -> float:
        return float(np.sum(np.abs(self.amplitude[key]) ** 2))


def _store(arr: Arrivals3D, key, rows: np.ndarray, sign: complex = 1j) -> None:
    """rows [n, 10]: A, phase (deg), delay re, delay im, src decl, src azim, rcv decl, rcv azim (deg), ns, nb."""
    arr.amplitude[key] = rows[:, 0] * np.exp(sign * np.radians(rows[:, 1]))
    arr.delay[key] = rows[:, 2]
    arr.source_decl[key] = np.radians(rows[:, 4])
    arr.source_azim[key] = np.radians(rows[:, 5])
    arr.receiver_decl[key] = np.radians(rows[:, 6])
    arr.receiver_azim[key] = np.radians(rows[:, 7])
    arr.n_surface[key] = rows[:, 8].astype(int)
    arr.n_bottom[key] = rows[:, 9].astype(int)


def read_arrivals3d(path: str, reflection_phase: str = "exp_plus_iwt") -> Arrivals3D:
    """A Bellhop3D arrivals file, ASCII ('A') or binary ('a'), one frequency and one source."""
    from .propagation import _check_reflection_phase
    _check_reflection_phase(reflection_phase, "bellhop3d: reflection_phase")
    sign = -1j if reflection_phase == "legacy_d36" else 1j
    with open(path, "rb") as f:
        head = f.read(16)
    if b"3D" in head[:12] and not head.lstrip().startswith(b"'3D'"):
        return _read_binary(path, sign=sign)
    with open(path, "r", encoding="ascii") as f:
        it = iter(f.read().replace("'", " ").split())
    if next(it) != "3D":
        raise Bellhop3DError("not a 3-D arrivals file")
    freq = float(next(it))
    sx = [float(next(it)) for _ in range(int(next(it)))]
    sy = [float(next(it)) for _ in range(int(next(it)))]
    sz = [float(next(it)) for _ in range(int(next(it)))]
    if len(sx) != 1 or len(sy) != 1 or len(sz) != 1:
        raise Bellhop3DError("expected one source position")
    rz = np.array([float(next(it)) for _ in range(int(next(it)))])
    rr = np.array([float(next(it)) for _ in range(int(next(it)))])
    th = np.array([float(next(it)) for _ in range(int(next(it)))])
    arr = Arrivals3D(freq, np.array([sx[0], sy[0], sz[0]]), rz, rr, th)
    next(it)                                                                   # the largest count
    for key in arr.keys():
        n = int(next(it))
        rows = np.array([float(next(it)) for _ in range(10 * n)]).reshape(n, 10) if n else np.zeros((0, 10))
        _store(arr, key, rows, sign=sign)
    return arr


def _read_binary(path: str, sign: complex = 1j) -> Arrivals3D:
    """Fortran sequential unformatted records (gfortran: a 4-byte length before and after each record)."""
    raw = open(path, "rb").read()
    pos, records = 0, []
    while pos < len(raw):
        n = int(np.frombuffer(raw, "<i4", 1, pos)[0])
        records.append(raw[pos + 4:pos + 4 + n])
        pos += n + 8
    it = iter(records)
    if b"3D" not in next(it):
        raise Bellhop3DError("not a 3-D arrivals file")
    freq = float(np.frombuffer(next(it), "<f4")[0])
    src = []
    for _ in range(3):
        r = next(it)
        n = int(np.frombuffer(r, "<i4", 1)[0])
        if n != 1:
            raise Bellhop3DError("expected one source position")
        src.append(float(np.frombuffer(r, "<f8", 1, 4)[0]) if len(r) >= 12 else float(np.frombuffer(r, "<f4", 1, 4)[0]))

    def vec(r):
        n = int(np.frombuffer(r, "<i4", 1)[0])
        width = (len(r) - 4) // max(n, 1)
        return np.frombuffer(r, "<f8" if width == 8 else "<f4", n, 4).astype(float)
    rz, rr, th = vec(next(it)), vec(next(it)), vec(next(it))
    arr = Arrivals3D(freq, np.array(src), rz, rr, th)
    next(it)                                                                   # the largest count
    for key in arr.keys():
        n = int(np.frombuffer(next(it), "<i4", 1)[0])
        rows = np.zeros((n, 10))
        for k in range(n):
            r = next(it)
            # A (real*8: an 8-byte factor times a real), phase (real*4), delay (complex*8), four angles (real*4),
            # two bounce counts written as real*4: 8 + 4 + 8 + 16 + 8 = 44 bytes. bellhopcxx / bellhopcuda write A as a
            # real*4 (their src/mode/arr.cpp at d28b217, opened; sonar-249n): 40 bytes, the rest the same.
            if len(r) not in (44, 40):
                raise Bellhop3DError(f"unexpected binary arrival record of {len(r)} bytes")
            o = len(r) - 40
            rows[k, 0] = np.frombuffer(r, "<f8" if o else "<f4", 1, 0)[0]
            rows[k, 1] = np.frombuffer(r, "<f4", 1, 4 + o)[0]
            rows[k, 2:4] = np.frombuffer(r, "<f4", 2, 8 + o)
            rows[k, 4:8] = np.frombuffer(r, "<f4", 4, 16 + o)
            rows[k, 8:10] = np.frombuffer(r, "<f4", 2, 32 + o)
        _store(arr, key, rows, sign=sign)
    return arr


# --- merging -------------------------------------------------------------------------------------------------------

@dataclass
class Merged:
    """Eigenrays of one receiver after merging: the same fields as Arrivals3D's per-receiver arrays."""

    amplitude: np.ndarray
    delay: np.ndarray
    source_decl: np.ndarray
    source_azim: np.ndarray
    receiver_decl: np.ndarray
    receiver_azim: np.ndarray
    n_surface: np.ndarray
    n_bottom: np.ndarray
    contributions: np.ndarray               # how many beam contributions each eigenray holds


def _circular_mean(angles, weights):
    return np.arctan2(np.sum(weights * np.sin(angles)), np.sum(weights * np.cos(angles)))


def merge_arrivals(arr: Arrivals3D, key, d_alpha: float, d_beta: float, reach: float = 1.5) -> Merged:
    """The beam contributions at one receiver merged into eigenrays (ours: docs/tasks/PROPAGATION_3D.md, P2).

    A hat beam ('G') reaches a receiver only from within one beam spacing of it, so one ray family arrives as the
    contributions of the two to four neighbouring beams (in declination and azimuth) around it, whose hat weights
    sum to one. Contributions are therefore joined when they have the same surface and bottom bounce counts and
    their SOURCE angles are neighbours: declinations within `reach` x `d_alpha` and azimuths within `reach` x
    `d_beta` (radians: the run's beam spacings), transitively. Distinct families leave the source at distinct
    angles and stay apart even where they arrive at one delay and angle (over relief they do). A group's amplitude
    has the sum of its contributions' magnitudes (the weights sum to one; Bellhop's own merge of consecutive
    contributions adds magnitudes too, ArrMod.f90 AddArr3D) and the phase of their coherent sum; its delay and angles
    are energy-weighted means (azimuths circular). Measured against Bellhop3D's own incoherent TL run on a level bed
    and over the seamount: docs/tasks/PROPAGATION_3D.md, P2. Gaussian beams overlap many more beams with weights
    that do not sum to one, and their arrivals do not hold the field (measured, same place): use hat beams."""
    amp, delay = arr.amplitude[key], arr.delay[key]
    if len(amp) == 0:
        z = np.zeros(0)
        return Merged(z.astype(complex), z, z, z, z, z, z.astype(int), z.astype(int), z.astype(int))
    ns, nb = arr.n_surface[key], arr.n_bottom[key]
    rd, ra = arr.receiver_decl[key], arr.receiver_azim[key]
    sd, sa = arr.source_decl[key], arr.source_azim[key]
    n = len(amp)
    parent = np.arange(n)

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    near_d = np.abs(sd[:, None] - sd[None, :]) <= reach * d_alpha
    near_a = np.abs(np.angle(np.exp(1j * (sa[:, None] - sa[None, :])))) <= reach * d_beta
    same = (ns[:, None] == ns[None, :]) & (nb[:, None] == nb[None, :]) & near_d & near_a
    for i, j in zip(*np.nonzero(np.triu(same, 1))):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
    roots = np.array([find(k) for k in range(n)])
    groups = [np.flatnonzero(roots == r) for r in np.unique(roots)]
    out = {name: [] for name in ("a", "t", "sd", "sa", "rd", "ra", "ns", "nb", "n")}
    for g in groups:
        w = np.abs(amp[g]) ** 2 + 1e-300
        total = np.sum(amp[g])
        out["a"].append(np.sum(np.abs(amp[g])) * (total / abs(total) if abs(total) > 0.0 else 1.0))
        out["t"].append(np.average(delay[g], weights=w))
        out["sd"].append(np.average(arr.source_decl[key][g], weights=w))
        out["sa"].append(_circular_mean(arr.source_azim[key][g], w))
        out["rd"].append(np.average(rd[g], weights=w))
        out["ra"].append(_circular_mean(ra[g], w))
        out["ns"].append(int(ns[g[0]]))
        out["nb"].append(int(nb[g[0]]))
        out["n"].append(len(g))
    order = np.argsort(-np.abs(np.asarray(out["a"])))
    pick = lambda name, dtype=float: np.asarray(out[name], dtype=dtype)[order]          # noqa: E731
    return Merged(pick("a", complex), pick("t"), pick("sd"), pick("sa"), pick("rd"), pick("ra"), pick("ns", int),
                  pick("nb", int), pick("n", int))


# --- the provider ---------------------------------------------------------------------------------------------------

# Measured bytes per receiver of a binary ('a') arrivals file at the default fan (hat beams 241 x 361): 3.7 kB on a
# level 200 m bed at 1 to 5 km, 4.8 kB over the seamount of test_seamount_3d.py at 2 to 6 km (P2; 52 bytes an
# arrival, up to 186 arrivals a receiver). The size check takes 10 kB a receiver, about twice the measured.
BYTES_PER_RECEIVER = 10_000


def _run(exe: str, tmp: str, timeout: float) -> None:
    """Invoke `bellhop3d.exe`, `bellhopcxx` or `bellhopcuda` (`-3` 3-D flag, ours CLI wrapper) as a separate GPL-3
    process."""
    import subprocess
    from .bellhop import BellhopError, failure_note, is_bhc, program_args
    if is_bhc(exe):
        try:
            extra = program_args(exe)      # bellhopcxx: -1 -mem=1GB unless GPUSONAR_BHC_ARGS (sonar-vuey)
        except BellhopError as err:
            raise Bellhop3DError(str(err)) from None
        proc = subprocess.run([exe, *extra, "-3", "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 and not (os.path.exists(os.path.join(tmp, "run.arr")) or os.path.exists(os.path.join(tmp, "run.shd"))):
            alt = subprocess.run([exe, *extra, "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
            if alt.returncode == 0:
                proc = alt
    else:
        proc = subprocess.run([exe, "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        prt = os.path.join(tmp, "run.prt")
        log = open(prt, errors="replace").read()[-800:] if os.path.exists(prt) else ""
        raise Bellhop3DError(f"Bellhop3D failed (exit {proc.returncode}; {failure_note(exe)}): {proc.stderr[-300:]}"
                             f"{(chr(10) + proc.stdout[-300:]) if is_bhc(exe) and proc.stdout else ''}\n{log}")


def _read_tl(path: str) -> np.ndarray:
    """Incoherent pressure magnitude [n_theta, n_rz, n_rr] of a shade file (one frequency, one source)."""
    raw = open(path, "rb").read()
    recl = 4 * int(np.frombuffer(raw, dtype="<i4", count=1)[0])
    rec = lambda i: raw[i * recl:(i + 1) * recl]                                 # noqa: E731
    n_theta, n_rz, n_rr = (int(v) for v in np.frombuffer(rec(2), dtype="<i4", count=7)[[1, 5, 6]])
    return np.abs(np.stack([np.stack([np.frombuffer(rec(10 + it * n_rz + iz), dtype="<c8", count=n_rr)
                                      for iz in range(n_rz)]) for it in range(n_theta)]))


class Bellhop3DProvider(EigenrayProvider):
    """Eigenrays over a 3-D bed from Bellhop3D (the opt-in `eigenray3d` tier; docs/tasks/PROPAGATION_3D.md P3).

    For each source position (x, y rounded to `track_tolerance`, z to 0.01 m) Bellhop3D runs in 3-D mode with hat
    beams (`n_alpha` declinations over `angles`, `n_beta` azimuths over +-`azimuth_span` / 2 about the mean bearing of
    the points asked for) for ONLY the receivers the points need: their bearings snapped to `bearing_step` degrees,
    their ranges and depths to the `range_step` / `depth_step` grid (the nodes, as the 2-D provider looks up), as the
    product bearings x depths x ranges of the nodes not yet cached. Two runs a time: binary arrivals ('a') and the
    incoherent TL ('I') at the same receivers. The arrivals are merged into eigenrays (`merge_arrivals`) and each
    receiver's eigenrays are scaled so that their summed energy is the TL run's (over relief merged hat-beam arrivals
    miss it by up to 4 dB at single receivers; on a level bed by 0.05 dB: P2); the largest scaling so far is
    `energy_correction_db`. Then the arrival rule of D-105 (`max_arrivals`, else within `arrival_floor_db` of the
    strongest, up to `max_arrivals_cap`, with the same warning and `truncation`).

    A point takes its node's eigenrays with a first-order delay correction along the 3-D arrival direction (the
    2-D provider's, D-36). `launch` and `arrival` are true 3-D unit vectors: a ray turned out of its vertical plane
    by the bed arrives with its own azimuth.

    Disk: a run's arrivals file is about 4 to 5 kB a receiver (measured, `BYTES_PER_RECEIVER`); a request whose
    estimate exceeds `max_file_mb` is refused with the estimate, before anything is written. Files live in a
    temporary directory removed after each run. Run time: about 90 s a run over the seamount at the default fan on
    a shared 4-core machine (two runs a source position).

    The bed: `bathymetry` (a sim/bathymetry.py description or a Bathymetry; None: level at `env.depth`), written as
    Bellhop3D's grid every `grid_step` m over the box the fan can reach (12.5 m: the seamount's summit shadow needs it,
    sonar-6c8). The water: `env`'s profile (range-independent: `ssp_range` is refused), its bottom half-space
    (fluid or acousto-elastic J&R (9.34)-(9.40) `confirmed`, or opt-in stratified fluid `.brc` via `env.layers` /
    `env.brc`, sonar-3k1).
    Surface roughness: `wind_speed` as the 2-D provider applies it, per surface bounce."""

    tier = "eigenray3d"
    relief_aware = True

    def __init__(self, env, frequency: float, max_range: float, bathymetry=None, range_step: float | None = None,
                 depth_step: float | None = None, bearing_step: float = 0.5, min_range: float = 1.0,
                 n_alpha: int = 241, angles=(-30.0, 30.0), n_beta: int = 361, azimuth_span: float = 120.0,
                 grid_step: float = 12.5, max_arrivals: int | None = None, arrival_floor_db: float = 20.0,
                 max_arrivals_cap: int = DEFAULT_MAX_ARRIVALS_CAP, wind_speed: float = 0.0, max_file_mb: float = 300.0,
                 track_tolerance: float = 1.0, timeout: float = 3600.0,
                 reflection_phase: str = "exp_plus_iwt", tl_run_type: str = "I"):
        from .bathymetry import make_bathymetry, Bathymetry
        from .propagation import _check_reflection_phase
        self.reflection_phase = _check_reflection_phase(reflection_phase, "eigenray3d: reflection_phase")
        if tl_run_type not in ("I", "C", "none"):
            raise ValueError(f"eigenray3d: tl_run_type {tl_run_type!r} must be 'I', 'C', or 'none'")
        self.tl_run_type = tl_run_type
        if getattr(env, "ssp_range", None) is not None:
            raise ValueError("eigenray3d: water that changes with range (ssp_range) is not supported; the 3-D tier takes one profile")
        if getattr(env, "altimetry", None) is not None:
            # sonar-kvjc, finding 9: the 3-D writer has no wave-shape field, so a 2-D altimetry was dropped without a word.
            raise ValueError("eigenray3d: a sea-surface shape (propagation.environment.altimetry) is not supported by the 3-D tier "
                             "(the 2-D eigenray tier takes it); leave it out, or use fidelity: eigenray")
        if (str(getattr(env, "surface", "vacuum")).lower() != "vacuum" or getattr(env, "bottom_boundary", "halfspace") != "halfspace"
                or getattr(env, "ssp_interpolation", "C") != "C"):
            # sonar-pygu: the 2-D tier's opt-in top / bottom options and profile interpolations; the 3-D writer writes
            # 'CVW' and a half-space, so they would be dropped without a word
            raise ValueError("eigenray3d: surface, bottom_boundary and ssp_interpolation other than vacuum / halfspace / C are "
                             "options of the 2-D eigenray tier (sonar-pygu); the 3-D writer does not carry them")
        if getattr(env, "bathymetry", None) is not None:
            raise ValueError("eigenray3d: the bed is `bathymetry` (a 3-D description), not environment.bathymetry (a range profile of the 2-D tier)")
        if n_alpha < 241:
            raise ValueError(f"eigenray3d: n_alpha {n_alpha} is below 241, the hat-beam count found converged over +-30 degrees (sonar-6c8)")
        self.env, self.frequency, self.max_range = env, float(frequency), float(max_range)
        self.bed = (make_bathymetry({"plane": {"depth": env.depth}}) if bathymetry is None
                    else bathymetry if isinstance(bathymetry, Bathymetry) else make_bathymetry(bathymetry))
        step = range_step or self.max_range / 200.0
        self.ranges = np.arange(min_range, self.max_range + step, step)
        dz = depth_step or env.depth / 50.0
        self.depths = np.arange(0.5 * dz, env.depth, dz)
        self.bearing_step = float(bearing_step)
        self.n_alpha, self.angles, self.n_beta, self.azimuth_span = int(n_alpha), tuple(angles), int(n_beta), float(azimuth_span)
        self.grid_step, self.max_file_mb, self.track_tolerance, self.timeout = float(grid_step), float(max_file_mb), float(track_tolerance), float(timeout)
        self.max_arrivals = None if max_arrivals is None else int(max_arrivals)
        self.arrival_floor_db, self.max_arrivals_cap = float(arrival_floor_db), int(max_arrivals_cap)
        self.selection_surface_intensity = None      # a wrapper's per-surface-bounce absorption the selection ranks by (sonar-emsw)
        self.rank_after_loss = False                 # opt-in, as BellhopProvider.rank_after_loss (sonar-emsw, paused)
        self.wind_speed = float(wind_speed)
        self.sound_speed = env.speed_at(0.0)
        self.arrivals_used, self.truncation, self.dropped_energy = None, None, 0.0
        self.energy_correction_db = 0.0
        self.runs = []                                   # per Bellhop3D run: receivers, seconds, bytes, program
        self.program = None                              # path of the Bellhop3D program last run (sonar-6wai)
        self.program_args = None                         # the arguments it was given (sonar-vuey; [] for Fortran)
        self._cache: dict = {}
        self._shared_arr: dict | None = None

    # -- nodes ---------------------------------------------------------------------------------------------------
    def _key(self, source):
        t = self.track_tolerance
        return (round(float(source[0]) / t) * t, round(float(source[1]) / t) * t, round(float(source[2]), 2))

    def _nodes(self, source, points):
        d = points[:, :2] - source[:2]
        rng = np.hypot(d[:, 0], d[:, 1])
        bearing = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        it = np.rint(bearing / self.bearing_step).astype(int)
        ir = np.clip(np.rint((rng - self.ranges[0]) / (self.ranges[1] - self.ranges[0])).astype(int), 0, len(self.ranges) - 1)
        iz = np.clip(np.rint((points[:, 2] - self.depths[0]) / (self.depths[1] - self.depths[0])).astype(int), 0, len(self.depths) - 1)
        return it, iz, ir

    def estimate_bytes(self, n_receivers: int) -> int:
        return int(n_receivers) * BYTES_PER_RECEIVER

    # -- runs ----------------------------------------------------------------------------------------------------
    def _trace(self, key, it, iz, ir) -> None:
        """Run Bellhop3D for the product of the bearings, depths and ranges given (indices) and cache every node."""
        import tempfile
        import time
        th, zs, rs = np.unique(it), np.unique(iz), np.unique(ir)
        n = len(th) * len(zs) * len(rs)
        size = self.estimate_bytes(n)
        if size > self.max_file_mb * 1e6:
            raise Bellhop3DError(f"eigenray3d: {n} receivers ({len(th)} bearings x {len(zs)} depths x {len(rs)} ranges) would write about "
                                 f"{size / 1e6:.0f} MB of arrivals ({BYTES_PER_RECEIVER / 1e3:g} kB a receiver), over max_file_mb = "
                                 f"{self.max_file_mb:g}: ask for fewer points, coarser steps, or raise max_file_mb")
        exe = find_bellhop3d()
        if exe is None:
            raise Bellhop3DError("Bellhop3D is not installed: set GPUSONAR_BELLHOP3D to bellhop3d.exe")
        self.program = exe
        from .bellhop import BellhopError, program_args
        try:
            self.program_args = program_args(exe)
        except BellhopError as err:
            raise Bellhop3DError(str(err)) from None
        bearings = th * self.bearing_step
        centre = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(bearings))))))
        spread = float(np.max(np.abs(np.angle(np.exp(1j * np.radians(bearings - centre)))))) * 180.0 / np.pi if len(th) > 1 else 0.0
        half = 0.5 * self.azimuth_span + spread
        beta = (centre - half, centre + half)
        sx, sy, sz = key
        reach = 1.05 * self.ranges[rs].max() + 100.0
        # The bed on the box the fan can reach (source at the origin of the run's frame).
        a = np.radians(np.linspace(beta[0], beta[1], 64))
        xs, ys = np.r_[0.0, reach * np.cos(a)], np.r_[0.0, reach * np.sin(a)]
        lo_x, hi_x, lo_y, hi_y = xs.min() - 200.0, xs.max() + 200.0, ys.min() - 200.0, ys.max() + 200.0
        step = self.grid_step if self.bed.flat_depth is None else max(self.grid_step, 500.0)
        # Nodes on multiples of the step from the source, so that a bed symmetric about the source gives a symmetric grid.
        gx = np.arange(np.floor(lo_x / step), np.ceil(hi_x / step) + 1) * step
        gy = np.arange(np.floor(lo_y / step), np.ceil(hi_y / step) + 1) * step
        bed = lambda x, y: self.bed.depth(x + sx, y + sy)                         # noqa: E731
        deepest = float(max(self.env.depth, np.max(bed(gx[None, :], gy[:, None]))))
        z, c = self.env.profile()
        if deepest > z[-1]:
            z, c = np.r_[z, deepest], np.r_[c, c[-1]]
        box = (max(abs(lo_x), abs(hi_x)) / 1000.0, max(abs(lo_y), abs(hi_y)) / 1000.0)
        bottom = (self.env.bottom_speed, self.env.bottom_density, self.env.bottom_attenuation)
        if self.env.bottom_shear_speed:                                           # elastic (A8)
            bottom += (self.env.bottom_shear_speed, self.env.bottom_shear_attenuation or 0.0)
        use_brc = bool(getattr(self.env, "brc", False) or getattr(self.env, "layers", None) is not None)
        run_types = ("a",) if self.tl_run_type == "none" else ("a", self.tl_run_type)
        arr_key = (key, tuple(int(v) for v in th), tuple(int(v) for v in zs), tuple(int(v) for v in rs))
        out = {}
        for run_type in run_types:
            if run_type == "a" and self._shared_arr is not None and arr_key in self._shared_arr:
                out["a"], prev_meta = self._shared_arr[arr_key]
                self.runs.append(dict(prev_meta))
                continue
            with tempfile.TemporaryDirectory(prefix="gpusonar_bellhop3d_") as tmp:
                write_bty3d(os.path.join(tmp, "run.bty"), bed, gx, gy)
                if use_brc:
                    from .bellhop import write_brc
                    write_brc(os.path.join(tmp, "run.brc"), self.env, self.frequency)
                write_env3d(os.path.join(tmp, "run.env"), frequency=self.frequency, profile=(z, c), depth=deepest, bottom=bottom,
                            source_depth=sz, receiver_depths=self.depths[zs], ranges=self.ranges[rs], bearings_deg=bearings,
                            run_type=run_type, mode="3", n_alpha=self.n_alpha, alpha_deg=self.angles, n_beta=self.n_beta,
                            beta_deg=beta, box_km=box, beam="G", title="gpusonar eigenray3d", brc=use_brc)
                t0 = time.time()
                _run(exe, tmp, self.timeout)
                if run_type == "a":
                    path = os.path.join(tmp, "run.arr")
                    out["a"] = read_arrivals3d(path, reflection_phase=self.reflection_phase)
                    meta = dict(receivers=n, seconds=time.time() - t0, bytes=os.path.getsize(path), program=exe,
                                program_args=list(self.program_args))
                    self.runs.append(meta)
                    if self._shared_arr is not None:
                        self._shared_arr[arr_key] = (out["a"], dict(meta))
                else:
                    out[run_type] = _read_tl(os.path.join(tmp, "run.shd"))
                    self.runs[-1]["seconds_tl"] = time.time() - t0
        arr = out["a"]
        tl = None if self.tl_run_type == "none" else out[self.tl_run_type]
        d_alpha = np.radians((self.angles[1] - self.angles[0]) / (self.n_alpha - 1))
        d_beta = np.radians((beta[1] - beta[0]) / (self.n_beta - 1))
        cache = self._cache.setdefault(key, {})
        for k in arr.keys():
            m = merge_arrivals(arr, k, d_alpha, d_beta)
            if tl is not None:
                e_m, e_tl = float(np.sum(np.abs(m.amplitude) ** 2)), float(tl[k]) ** 2
                if e_m > 0.0:
                    scale = np.sqrt(e_tl / e_m) if e_tl > 0.0 else 0.0
                    m.amplitude = m.amplitude * scale
                    if scale > 0.0:
                        self.energy_correction_db = max(self.energy_correction_db, abs(20.0 * np.log10(scale)))
            cache[(int(th[k[0]]), int(zs[k[1]]), int(rs[k[2]]))] = m

    def batched_eigenrays(self, source, points, *, max_receivers_per_run: int = 2048):
        """As `eigenrays`, partitioning uncached `(bearing, depth, range)` nodes into compact bearing/range/depth
        sub-blocks whose Cartesian product never exceeds `max_receivers_per_run` or `max_file_mb`."""
        if int(max_receivers_per_run) < 1:
            raise ValueError("eigenray3d: max_receivers_per_run must be at least 1")
        file_cap = max(1, int(self.max_file_mb * 1e6 // BYTES_PER_RECEIVER))
        cap = min(int(max_receivers_per_run), file_cap)
        src = np.asarray(source, dtype=float)
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        if len(pts) == 0:
            return self.eigenrays(src, pts)
        key = self._key(src)
        it, iz, ir = self._nodes(np.array(key), pts)
        cache = self._cache.setdefault(key, {})
        missing_set = sorted({(int(it[i]), int(iz[i]), int(ir[i])) for i in range(len(pts))
                              if (int(it[i]), int(iz[i]), int(ir[i])) not in cache})
        if missing_set:
            nodes_arr = np.asarray(missing_set, dtype=int)
            max_th_span = max(1, int(np.floor(90.0 / max(self.bearing_step, 1e-6))))
            th_min = int(nodes_arr[:, 0].min())
            sector_id = (nodes_arr[:, 0] - th_min) // (max_th_span + 1)
            queue = [nodes_arr[sector_id == sid] for sid in np.unique(sector_id)]
            while queue:
                sub = queue.pop(0)
                keep = [idx for idx in range(len(sub))
                        if (int(sub[idx, 0]), int(sub[idx, 1]), int(sub[idx, 2])) not in cache]
                if not keep:
                    continue
                sub = sub[keep]
                th_u, zs_u, rs_u = np.unique(sub[:, 0]), np.unique(sub[:, 1]), np.unique(sub[:, 2])
                if len(th_u) * len(zs_u) * len(rs_u) <= cap:
                    self._trace(key, sub[:, 0], sub[:, 1], sub[:, 2])
                    continue
                candidates = [(len(th_u), 2, 0, th_u), (len(rs_u), 1, 2, rs_u), (len(zs_u), 0, 1, zs_u)]
                _, _, ax, u = max(candidates, key=lambda item: (item[0], item[1]))
                mid = u[len(u) // 2 - 1]
                queue.insert(0, sub[sub[:, ax] > mid])
                queue.insert(0, sub[sub[:, ax] <= mid])
        return self.eigenrays(src, pts)

    def _carried(self, m, c_src, c_surface):
        """A node's arrivals as the run carries them: (amplitudes with the wind's coherent surface loss on each surface
        bounce, the magnitudes the floor and the cap rank by, times `selection_surface_intensity` per surface bounce when a
        wrapper absorbs at the bounces). The 2-D lookup's `BellhopProvider._carried` (sonar-emsw)."""
        from .. import acoustics
        amp = m.amplitude
        extra = self.selection_surface_intensity if self.rank_after_loss else None
        if len(amp) == 0 or (self.wind_speed <= 0.0 and extra is None):
            return amp, np.abs(amp)
        grazing = np.arccos(np.clip(np.cos(m.source_decl) * c_surface / c_src, -1.0, 1.0))
        if self.wind_speed > 0.0:
            amp = amp * acoustics.surface_coherent_reflection(grazing, self.wind_speed, self.frequency, c_surface) ** m.n_surface
        mag = np.abs(amp)
        if extra is not None:
            mag = mag * np.sqrt(np.asarray(extra(grazing), dtype=float)) ** m.n_surface
        return amp, mag

    # -- eigenrays -----------------------------------------------------------------------------------------------
    def _eigenray_label(self) -> str:
        """What the record names as this tier's eigenray maker (`own3d_numpy` in sim/own_rays3d.py's subclass)."""
        return "bellhop3d"

    def eigenrays(self, source, points):
        from .propagation import EigenraySet
        from .. import acoustics
        _engine.ran("eigenrays", self._eigenray_label())   # the record says which (sim/engine.py)
        source = np.asarray(source, dtype=float)
        points = np.atleast_2d(np.asarray(points, dtype=float))
        key = self._key(source)
        it, iz, ir = self._nodes(np.array(key), points)
        cache = self._cache.get(key, {})
        missing = [i for i in range(len(points)) if (int(it[i]), int(iz[i]), int(ir[i])) not in cache]
        if missing:
            self._trace(key, it[missing], iz[missing], ir[missing])
            cache = self._cache[key]
        nodes = [cache[(int(a), int(b), int(c))] for a, b, c in zip(it, iz, ir)]
        c_src = self.env.speed_at(source[2])
        c_surface = self.env.speed_at(0.0)
        # The floor and the cap rank by the amplitudes the run carries (the wind's surface loss on each surface bounce,
        # and a wrapper's bubble absorption), as the 2-D lookup does (sonar-emsw).
        carried = {id(m): self._carried(m, c_src, c_surface) for m in nodes}
        k = self.max_arrivals
        if k is None:
            floor, need, over = 10.0 ** (-self.arrival_floor_db / 20.0), 1, 0.0
            for m in {id(m): m for m in nodes}.values():
                mag = np.sort(carried[id(m)][1] if self.rank_after_loss else np.abs(m.amplitude))[::-1]
                if len(mag) == 0:
                    continue
                n = int(np.sum(mag >= floor * mag[0]))
                if n > self.max_arrivals_cap:
                    over = max(over, float(np.sum(mag[self.max_arrivals_cap:] ** 2) / np.sum(mag ** 2)))
                need = max(need, min(n, self.max_arrivals_cap))
            k = need if self.arrivals_used is None else max(self.arrivals_used, need)
            if over > 0.0:
                if self.truncation is None:
                    import warnings
                    warnings.warn(f"eigenray3d: arrivals were cut at the cap of {self.max_arrivals_cap} per point while more lie within "
                                  f"{self.arrival_floor_db:g} dB of the strongest: {100.0 * over:.1f} % of a point's arrival energy is left out. "
                                  "Raise `max_arrivals_cap`, or state `max_arrivals`", RuntimeWarning, stacklevel=2)
                self.truncation = {"arrivals": self.max_arrivals_cap, "dropped_energy": max(over, (self.truncation or {}).get("dropped_energy", 0.0))}
        self.arrivals_used = k
        s = len(points)
        out = EigenraySet(delay=np.zeros((s, k)), amplitude=np.zeros((s, k), dtype=complex), launch=np.zeros((s, k, 3)),
                          arrival=np.zeros((s, k, 3)), n_surface=np.zeros((s, k), dtype=int), n_bottom=np.zeros((s, k), dtype=int),
                          valid=np.zeros((s, k), dtype=bool), sound_speed=_kernel_speed(self, c_src), source_sound_speed=c_src)
        unit = lambda decl, azim: np.stack([np.cos(decl) * np.cos(azim), np.cos(decl) * np.sin(azim), np.sin(decl)], axis=-1)  # noqa: E731
        for i, m in enumerate(nodes):
            amp, mag = carried[id(m)]
            if len(amp) == 0:
                continue
            ranked = np.argsort(-mag)
            order = ranked[:k]
            if len(ranked) > k:
                self.dropped_energy = max(self.dropped_energy, float(np.sum(mag[ranked[k:]] ** 2) / max(np.sum(mag ** 2), 1e-300)))
            n = len(order)
            arrival = unit(m.receiver_decl[order], m.receiver_azim[order])
            # First-order delay correction from the node to the point, along the 3-D arrival direction.
            node = np.array([key[0] + self.ranges[ir[i]] * np.cos(np.radians(it[i] * self.bearing_step)),
                             key[1] + self.ranges[ir[i]] * np.sin(np.radians(it[i] * self.bearing_step)), self.depths[iz[i]]])
            c_pt = self.env.speed_at(points[i, 2])
            out.delay[i, :n] = m.delay[order] + arrival @ (points[i] - node) / c_pt
            out.amplitude[i, :n] = amp[order]
            out.launch[i, :n] = unit(m.source_decl[order], m.source_azim[order])
            out.arrival[i, :n] = arrival
            out.n_surface[i, :n] = m.n_surface[order]
            out.n_bottom[i, :n] = m.n_bottom[order]
            out.valid[i, :n] = True
        return out


def audit_canyon_tl_scaling(env, frequency: float, max_range: float, bathymetry, source, points, **kw) -> dict:
    """Compare raw merged hat-beam arrival power `sum |a_m|^2`, incoherent ('I') shade power, and coherent ('C')
    shade power from `Bellhop3DProvider` on `(source, points)` so azimuthal caustic folding in a canyon/trough vs
    coherent multi-mode interference nulls are separated quantitatively."""
    opts = dict(kw)
    opts.pop("tl_run_type", None)
    batch_cap = opts.pop("max_receivers_per_run", None)
    src = np.asarray(source, dtype=float)
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    shared: dict = {}
    powers = {}
    for mode in ("none", "I", "C"):
        prov = Bellhop3DProvider(env, frequency, max_range, bathymetry=bathymetry, tl_run_type=mode, **opts)
        prov._shared_arr = shared
        es = (prov.batched_eigenrays(src, pts, max_receivers_per_run=int(batch_cap))
              if batch_cap is not None else prov.eigenrays(src, pts))
        powers[mode] = np.sum(np.where(es.valid, np.abs(es.amplitude) ** 2, 0.0), axis=1)
    pw_raw, pw_inc, pw_coh = powers["none"], powers["I"], powers["C"]
    floor = 1e-300
    lit_raw = (pw_inc > floor) & (pw_raw > floor)
    raw_vs_inc = np.where(lit_raw, 10.0 * np.log10(np.maximum(pw_raw, floor) / np.maximum(pw_inc, floor)), 0.0)
    lit_coh = (pw_inc > floor) & (pw_coh > floor)
    coh_vs_inc = np.where(lit_coh, 10.0 * np.log10(np.maximum(pw_coh, floor) / np.maximum(pw_inc, floor)), 0.0)
    return dict(
        raw_vs_incoherent_max_db=float(np.max(np.abs(raw_vs_inc))) if len(raw_vs_inc) else 0.0,
        coherent_vs_incoherent_max_db=float(np.max(np.abs(coh_vs_inc))) if len(coh_vs_inc) else 0.0,
        per_point_raw_vs_incoherent_db=raw_vs_inc,
        per_point_coherent_vs_incoherent_db=coh_vs_inc,
        raw_power=pw_raw,
        incoherent_power=pw_inc,
        coherent_power=pw_coh,
    )
