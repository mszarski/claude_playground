"""Bellhop as an external eigenray provider (the `eigenray` fidelity tier).

Bellhop (Acoustics Toolbox, M. Porter; GPL-3) is run as a separate process: an
environment file is written, `bellhop.exe` is executed, and its arrivals file is read
back. Nothing of Bellhop is linked or copied into this package's sources. The executable is found
through the GPUSONAR_BELLHOP environment variable, else as the built-in `bellhop.exe` the CMake build puts in
python/gpusonar/_bin (option SONAR_BUILD_BELLHOP, a separate program fetched at a pinned revision; sonar-vuey), else as
`bellhop.exe` on PATH; `bellhopcxx` or `bellhopcuda` (the CPU and
CUDA builds of github.com/A-New-BellHope/bellhopcuda, GPL-3, also separate processes) named there run silently; found
on PATH in place of a missing program (bellhopcxx before bellhopcuda), or a substitute for a missing GPUSONAR_BELLHOP,
they are a fallback that warns once, is recorded on the provider (`program`, and its arguments `program_args`), and is
refused under GPUSONAR_BELLHOP_NO_FALLBACK=1 (`find_bellhop`). bellhopcxx runs on one thread with `-mem=1GB` unless
GPUSONAR_BHC_ARGS says otherwise (`bhc_args_for`; sonar-vuey).

A call per scatterer would be far too slow, so arrivals are computed once per source
depth on a range-depth grid and looked up; within a grid cell the delay is corrected to
first order with the arrival angle (a plane wave at the field point).

The water may change with range (`OceanEnvironment.ssp_range`, `ssp_speed_by_range`): profiles on one depth
grid at several ranges from the source, handed to Bellhop as its own 2-D sound-speed field (SSP option 'Q',
a `.ssp` file beside the `.env`; format from the Acoustics Toolbox's doc/RangeDepSSPFile.htm and the reader in
Bellhop/sspMod.f90, subroutine Quad: the number of profiles, their ranges in km, then one row per depth of the
`.env` profile with one speed per range). Bellhop interpolates linearly in depth and in range between them.
Without those two fields nothing here changes: the same `.env`, no `.ssp`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import dataclasses
from dataclasses import dataclass, field

import contextvars

import numpy as np

from ..acoustics import NOMINAL_SOUND_SPEED

from .. import acoustics
from . import engine as _engine
from . import stage_timer as _timer
from .propagation import EigenrayProvider, EigenraySet

# The most arrivals kept per field point when `max_arrivals` is not stated (D-105's energy rule: those within
# `arrival_floor_db` of the strongest, up to this cap). 64 since D-105; 128 was tried and measured in sonar-emsw (the
# gravel ship +0.74 dB one-way, 12 km +0.05 dB, for 1.4 to 3.5 times the GPU run time) and the owner kept 64
# (2026-12-09: "lets just set 64 everywhere"). One constant for every eigenray provider: BellhopProvider (`paths: bellhop`), OwnRaysProvider
# (`paths: own`, both engines: the cap is applied here, in Python, after either engine's tracer) and Bellhop3DProvider.
DEFAULT_MAX_ARRIVALS_CAP = 64


class BellhopError(RuntimeError):
    pass


_INLINE_BOTTOM_KEYS = ("speed", "density", "attenuation", "water_density", "shear_speed", "shear_attenuation",
                       "sediment", "sediment_file", "layers", "brc", "brc_angles", "elastic")


# Which program runs (sonar-6wai; bellhopcuda added by sonar-249n). `bellhopcxx` and `bellhopcuda` (GPL-3, run as
# separate processes exactly as Bellhop; never linked; optional, docs/OPEN_SOURCE.md) found on PATH, and any program
# found on PATH in place of a configured one that is missing, are fallbacks: they still run (owner-approved), but one warning names the program used, the provider records it
# (`BellhopProvider.program`, `Bellhop3DProvider.program` and `runs[i]["program"]`), and
# GPUSONAR_BELLHOP_NO_FALLBACK=1 forbids them. A configured program that exists is used as before, silently.
_FALLBACK_WARNED: set = set()


def no_fallback() -> bool:
    """True when GPUSONAR_BELLHOP_NO_FALLBACK forbids a substitute program (any value but empty, 0, false, no, off)."""
    return os.environ.get("GPUSONAR_BELLHOP_NO_FALLBACK", "").strip().lower() not in ("", "0", "false", "no", "off")


# bellhopcxx / bellhopcuda (sonar-249n): one repository, two builds (CPU `bellhopcxx*`, CUDA `bellhopcuda*`), each a
# generic program (the dimension from a flag: -2, -3, -4 for Nx2D; none means 2-D) and three built for one dimension
# (`2d`, `3d`, `nx2d`; a flag for another dimension is refused). The names are those of the repository's
# config/SetupCommon.cmake (bhc_add_libs_exes) and the flags those of its src/cmdline.cpp, at d28b217 (opened, ours).
_BHC_NAME = re.compile(r"bellhop(cxx|cuda)(2d|3d|nx2d)?")


def bhc_program(path: str) -> tuple[str, str] | None:
    """(family, dimension) of a bellhopcxx / bellhopcuda program name: family 'cxx' or 'cuda', dimension '' (the
    generic program), '2d', '3d' or 'nx2d'; None for any other program (Fortran bellhop.exe, bellhop3d.exe)."""
    name = os.path.basename(path).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    m = _BHC_NAME.fullmatch(name)
    return (m.group(1), m.group(2) or "") if m else None


def is_bellhopcxx(path: str) -> bool:
    return os.path.basename(path).lower().startswith("bellhopcxx")


def is_bellhopcuda(path: str) -> bool:
    """The CUDA build (needs a usable NVIDIA GPU when it runs; it is never replaced by another program if it fails)."""
    return os.path.basename(path).lower().startswith("bellhopcuda")


def is_bhc(path: str) -> bool:
    """bellhopcxx or bellhopcuda: takes a dimension flag (-2, -3)."""
    return is_bellhopcxx(path) or is_bellhopcuda(path)


def bhc_on_path(kind: str, why: str) -> str | None:
    """The bellhopcxx / bellhopcuda fallback on PATH, in that order (nothing new preferred silently: bellhopcuda,
    added later, comes last), warned once; the caller has already refused it under GPUSONAR_BELLHOP_NO_FALLBACK."""
    for name in ("bellhopcxx", "bellhopcuda"):
        found = shutil.which(name)
        if found:
            if name == "bellhopcxx":
                note = (f"; bellhopcxx is a separate GPL-3 program, run as `{' '.join(program_args(found)) or 'with no arguments'}`"
                        f"{' (one thread: it then joins arrival pairs as Fortran does)' if not _bhc_args_set() else ''}")
            else:
                note = ("; bellhopcuda is a separate GPL-3 program and needs a usable NVIDIA GPU; its results differ from "
                        "Fortran Bellhop's (it does not join arrival pairs: chain SNRs moved by up to 5 dB) and are not "
                        "repeatable run to run (docs/tasks/BELLHOP_PROGRAMS.md)")
            warn_fallback(kind, found, why + note)
            return found
    return None


# bellhopcxx runs on one thread with 1 GB of arrival memory unless GPUSONAR_BHC_ARGS says otherwise (sonar-vuey; the
# owner, 2026-12-04: "yes single-threaded bellhopcxx fallback"). Why (D-331, docs/tasks/BELLHOP_PROGRAMS.md): the
# program joins the two steps of an arrival pair only on one thread (AllowMerging = numThreads == 1, its
# src/mode/arr.hpp at d28b217, opened); multi-threaded it wrote about twice Fortran's arrivals, which moved chain SNRs by
# up to 5 dB and was not repeatable run to run, while `-1 -mem=1GB` gave Fortran's chain results within 0.03 dB on four
# scenes and byte-identical arrivals run to run (ours, jobs 6b120ff29a452457e1866d43, 6b120ff2eac0109646acf3af).
# -mem=1GB: the program allocates its arrival memory (default 4 GiB) on every run, which dominated a small run's time.
# bellhopcuda gets no default: with -1 it merges without a guard on the GPU and is refused (below).
BHC_DEFAULT_ARGS = ("-1", "-mem=1GB")


def _bhc_args_set() -> bool:
    return "GPUSONAR_BHC_ARGS" in os.environ


def bhc_args() -> list | None:
    """GPUSONAR_BHC_ARGS split on white space, or None when it is not set. When set (even to the empty string) it
    replaces the default arguments of bellhopcxx (BHC_DEFAULT_ARGS) entirely and is what bellhopcuda gets; it never
    reaches the Fortran programs. `GPUSONAR_BHC_ARGS=` (empty) runs bellhopcxx as before sonar-vuey: no arguments, on
    all logical cores but one, with its own 4 GiB of arrival memory (its pairs then not joined; not repeatable);
    `GPUSONAR_BHC_ARGS=-mem=1GB` is multi-threaded with less memory."""
    value = os.environ.get("GPUSONAR_BHC_ARGS")
    return None if value is None else value.split()


def bhc_args_for(exe: str) -> list:
    """The arguments given to bellhopcxx / bellhopcuda `exe` before the dimension flag: GPUSONAR_BHC_ARGS when set; else
    BHC_DEFAULT_ARGS (`-1 -mem=1GB`) for bellhopcxx and none for bellhopcuda. Refused for bellhopcuda with -1 /
    -singlethread: that build then switches its arrival merging on while the GPU threads write the same arrivals
    unguarded (src/mode/arr.hpp, src/arrivals.hpp at d28b217), and its arrivals changed from run to run by up to 38 dB
    a receiver (measured, sonar-249n, job 6b120ff2eac0109646acf3af)."""
    args = bhc_args()
    if args is None:
        args = list(BHC_DEFAULT_ARGS) if is_bellhopcxx(exe) else []
    if is_bellhopcuda(exe) and any(a.lstrip("-") in ("1", "singlethread") for a in args):
        raise BellhopError(f"GPUSONAR_BHC_ARGS={' '.join(args)!r}: -1 (one thread) is refused for {exe}: bellhopcuda then merges "
                           "arrivals without a guard on the GPU and its output is not repeatable; use it with bellhopcxx only")
    return args


def program_args(exe: str) -> list:
    """The arguments the simulator gives program `exe` before its dimension flag and the file root: bhc_args_for(exe)
    for bellhopcxx / bellhopcuda, none for the Fortran programs (recorded by the providers as `program_args`)."""
    return bhc_args_for(exe) if is_bhc(exe) else []


def failure_note(exe: str) -> str:
    """What a failure message adds for the program that failed: its name, and for bellhopcuda that it needs a GPU."""
    note = f"program {exe}"
    if is_bellhopcuda(exe):
        note += ("; bellhopcuda runs on an NVIDIA GPU through CUDA: check that one is usable (nvidia-smi, "
                 "CUDA_VISIBLE_DEVICES); no other program is run in its place")
    return note


def warn_fallback(kind: str, used: str, why: str) -> None:
    """One warning per process for each (kind, program): `used` runs in place of the program the user configured."""
    key = (kind, used)
    if key in _FALLBACK_WARNED:
        return
    _FALLBACK_WARNED.add(key)
    import warnings
    warnings.warn(f"{kind}: running {used} ({why}); set the program explicitly, or GPUSONAR_BELLHOP_NO_FALLBACK=1 to "
                  f"refuse a substitute", UserWarning, stacklevel=3)


def find_configured(var: str) -> tuple[str | None, bool]:
    """(path, configured): the program named by environment variable `var` when it exists (as a path or on PATH)."""
    path = os.environ.get(var)
    if not path:
        return None, False
    if os.path.exists(path):
        return path, True
    return shutil.which(path), True


# The built-in programs (sonar-vuey): the CMake build (option SONAR_BUILD_BELLHOP, cmake/BellhopProgram.cmake) fetches the
# Acoustics Toolbox at the revision tools/build_oracles.sh pins, builds Fortran bellhop.exe and bellhop3d.exe as separate
# programs and copies them here, beside this package (python/gpusonar/_bin, git-ignored: GPL-3 binaries are never
# committed). Looked for after the environment variables and before PATH.
BUILTIN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_bin")


def builtin_program(name: str) -> str | None:
    """`name` (bellhop.exe, bellhop3d.exe) in BUILTIN_DIR when it is there and executable, else None."""
    path = os.path.join(BUILTIN_DIR, name)
    return path if os.path.isfile(path) and os.access(path, os.X_OK) else None


def find_bellhop() -> str | None:
    """Path of the Bellhop executable, or None when not installed.

    GPUSONAR_BELLHOP when it exists (silently, whatever program it names); else the built-in Fortran `bellhop.exe` of
    the CMake build (BUILTIN_DIR, python/gpusonar/_bin; sonar-vuey); else `bellhop.exe` or `bellhop` on PATH; else
    `bellhopcxx` on PATH; else `bellhopcuda` on PATH. A program found in place of a missing GPUSONAR_BELLHOP, or a
    `bellhopcxx` / `bellhopcuda` not named by the user, is a fallback: warned once, and refused under
    GPUSONAR_BELLHOP_NO_FALLBACK=1.
    """
    found, configured = find_configured("GPUSONAR_BELLHOP")
    if found:
        return found
    if configured and no_fallback():
        return None
    builtin = builtin_program("bellhop.exe")
    if builtin:
        if configured:
            warn_fallback("Bellhop", builtin, f"GPUSONAR_BELLHOP={os.environ['GPUSONAR_BELLHOP']} was not found; "
                                              "the built-in Fortran Bellhop of the CMake build")
        return builtin
    native = shutil.which("bellhop.exe") or shutil.which("bellhop")
    if native:
        if configured:
            warn_fallback("Bellhop", native, f"GPUSONAR_BELLHOP={os.environ['GPUSONAR_BELLHOP']} was not found")
        return native
    if no_fallback():
        return None
    why = (f"GPUSONAR_BELLHOP={os.environ['GPUSONAR_BELLHOP']} was not found" if configured
           else "no bellhop.exe or bellhop on PATH")
    return bhc_on_path("Bellhop", why)


# sonar-iiql: the record's speed for the ping being simulated (sim/simulator.py simulate_ping sets it, as the HFM re-seed
# interval): with a profile it is the speed at the array, which can change from ping to ping with the platform's depth.
KERNEL_SPEED = contextvars.ContextVar("gpusonar_kernel_sound_speed", default=None)


def _kernel_speed(provider, c_src: float) -> float:
    """The speed an eigenray set's apparent positions are built with (EigenraySet.sound_speed). The synthesis kernel turns
    an apparent position's distance back into time with the RECORD's sound speed (libs/sim synth.cpp), so the two must be
    the same or every echo lands early or late by (c_src / c_record - 1) x range: Boston summer, array at 10 m where the
    water is 6.5 m/s slower than the record's 1510.26 m/s, put the ship 35 m early at 8 km and 52 m at 12 km (sonar-iiql;
    found 2026-12-09 by matched-filtering a simulated ping against the provider's own first eigenray). `make_provider`
    sets `kernel_sound_speed` to the record's speed; a provider built without it (tools, tests) keeps the source's speed,
    as before."""
    stored = getattr(provider, "__dict__", {}).get("kernel_sound_speed")
    if stored is False:
        # D-406 (propagation.kernel_speed: source): keep c_src even inside simulate_ping until sonar-gb8x lands.
        return c_src
    k = KERNEL_SPEED.get()                                # this ping's record speed (sim/simulator.py simulate_ping)
    if k is None:
        k = stored
    # Where the two agree (the source at the record's reference depth, or isovelocity water) the source's own value is
    # kept, so those scenes' records are unchanged bit for bit.
    return float(k) if k is not None and abs(float(k) - c_src) > 1e-9 * c_src else c_src


SURFACES = ("vacuum", "rigid", "halfspace", "table")
BOTTOM_BOUNDARIES = ("halfspace", "rigid", "vacuum")
ATTENUATION_UNITS = ("W", "N", "F", "M", "Q", "L")


def attenuation_db_per_wavelength(value: float, units: str, speed: float, frequency: float | None = None) -> float:
    """An attenuation in one of Bellhop's units (`doc/EnvironmentalFile.htm` TOPOPT(3:3): confirmed, documentation
    read) as dB per wavelength at a medium speed `speed` (m/s): W itself; N Np/m times 20 log10(e) dB/Np times the
    wavelength; M dB/m times the wavelength; F dB/(m kHz) (the documentation's 'dB/(kmHz)': dB per m per kHz, the
    usual reading; unconfirmed beyond the label) times f / 1000 times the wavelength = value * speed / 1000, independent
    of frequency; Q a quality factor: delta = 1 / (2 Q) and dB/wavelength = 40 pi log10(e) delta (the repo's confirmed
    relation, J&R (2.6), docs/REFERENCES.md 12.4); L Bellhop's loss parameter, taken as delta (black box, below). The conversion is checked against
    Bellhop given the raw letter as a black box (tests/python/test_own_rays_boundaries.py)."""
    value = float(value)
    if units == "W":
        return value
    db_per_np = 20.0 * np.log10(np.e)
    if units == "F":
        return value * float(speed) / 1000.0
    if units in ("N", "M"):
        if frequency is None:
            raise ValueError(f"attenuation units {units!r} per metre need the frequency to become dB per wavelength: give "
                             "attenuation_frequency (Hz)")
        lam = float(speed) / float(frequency)
        return value * (db_per_np if units == "N" else 1.0) * lam
    k = 40.0 * np.pi * np.log10(np.e)
    if units == "Q":
        return k / (2.0 * value) if value > 0.0 else 0.0
    if units == "L":
        # Bellhop's 'L' "loss parameter (a.k.a. loss tangent)": against Bellhop as a black box the parameter acts as
        # delta itself (dB/wavelength = 40 pi log10(e) value: 0.00002 dB off), not as a loss tangent eta = 2 delta
        # (0.72 dB off) (sonar-pygu)
        return k * value
    raise ValueError(f"attenuation units {units!r}")


@dataclass
class OceanEnvironment:
    """An ocean for Bellhop: a sound-speed profile over a flat bottom, or over a bottom
    whose depth changes with range from the source (`bathymetry`).

    With bathymetry the model is 2-D: the same depth profile is used on every bearing
    from every source, so it describes a ridge or slope seen along one line, not a
    3-D seamount.

    The water may change with range the same way: `ssp_range` (m from the source, the first 0, increasing) and
    `ssp_speed_by_range` ([n_range][n_depth] m/s on the one depth grid `ssp_depth`, which starts at 0 and reaches
    the water depth). The first profile is the LOCAL one, the water at the source (the sonar): `ssp_speed`, when
    given too, must equal it, and `profile()` and `speed_at(depth)` return it. Between two ranges the speed is
    linear in range (Bellhop's quadrilateral interpolation); beyond the last range the last profile holds, as a
    bathymetry's last depth does. Like the bathymetry this is one section used on every bearing from every
    source: water that changes with distance from the sonar, not a front lying across a map.

    The bottom has NO default (D-104, as for `image_source`): `sediment` (a name in configs/sediments.yaml), `bottom`
    (an inline dict {speed, density, attenuation[, shear_speed, shear_attenuation, layers, brc]} or sediment name), or
    all three of `bottom_speed`, `bottom_density`, `bottom_attenuation`, else ValueError. Before, a missing bottom was
    silently 1600 m/s, 1.8 g/cm^3, 0.5 dB per wavelength.

    An elastic bottom (A8 / sonar-hpzg): `bottom_shear_speed` (m/s) and `bottom_shear_attenuation` (dB per wavelength),
    an inline `bottom` dict with `shear_speed > 0`, or a `sediment` row with shear (`rock`), go into Bellhop's shear
    column, and Bellhop reflects off an acousto-elastic half-space (J&R (9.34)-(9.40); tests/python/test_elastic_bottom.py).
    `elastic=False` takes a named row as the fluid it was before (and emits a UserWarning if an explicit positive
    `shear_speed` was supplied and dropped).

    Opt-in stratified fluid sediments (`layers`, sonar-3k1): a list of `[{thickness_m, speed, density, attenuation}, ...]`
    fluid layers above the half-space (or `brc=True`) writes `<root>.brc` (`layered_reflection` at the run's frequency)
    and switches Bellhop's bottom option to `'F'` (`'F~'` with bathymetry).
    """

    depth: float                                   # water depth, m (the deepest point with bathymetry)
    ssp_depth: np.ndarray = None                   # m, from 0 to `depth`
    ssp_speed: np.ndarray = None                   # m/s
    bottom_speed: float = None                     # m/s, fluid half-space (no default: D-104)
    bottom_density: float = None                   # g/cm^3
    bottom_attenuation: float = None               # dB per wavelength
    bottom_shear_speed: float = None               # m/s; None or 0: a fluid half-space (A8: an elastic one when > 0)
    bottom_shear_attenuation: float = None         # dB per wavelength of the shear wave
    surface: str = "vacuum"                        # pressure release
    sound_speed: float = NOMINAL_SOUND_SPEED                    # used when no profile is given
    bathymetry: list = None                        # [[range_m, depth_m], ...] from the source, or None
    sediment: str = None                           # a name in configs/sediments.yaml in place of the three bottom_* numbers
    sediment_file: str = None                      # another table for `sediment`
    sediment_name: str = field(default=None, init=False)   # the name `sediment` was resolved from
    elastic: bool = True                           # False: a `sediment` row with shear (rock) as the fluid it was before A8
    ssp_range: list = None                         # [range_m, ...] from the source, the first 0: the water changes with range
    ssp_speed_by_range: list = None                # [n_range][n_depth] m/s on `ssp_depth`; row 0 is the local profile
    bottom: dict | str = None                      # inline bottom dict or sediment name (sonar-hpzg / sonar-3k1)
    layers: list = None                            # opt-in fluid sediment layers [{thickness_m, ...}, ...] (sonar-3k1)
    brc: bool = False                              # opt-in: emit <root>.brc and Bottom Opt 'F'
    brc_angles: int = 1801                         # number of grazing angles (0..90 deg) in <root>.brc
    # Opt-in (sonar-z5oc; gpusonar.envbuild). Defaults write the `.env` byte for byte as before.
    ssp_interpolation: str = "C"                   # Bellhop TOPOPT(1:1): C c-linear, N n2-linear, P PCHIP, S cubic spline
    altimetry: list = None                         # [[range_m, height_m (positive DOWN)], ...]: <root>.ati, TOPOPT(5:5) '~'
    geoacoustics_by_range: list = None             # one half-space per bathymetry point: <root>.bty long format 'LL'
    # Opt-in (sonar-pygu): Bellhop's other top and bottom options and attenuation units (doc/EnvironmentalFile.htm)
    surface_halfspace: dict = None                 # surface 'halfspace': {speed, density, attenuation[, shear_speed, shear_attenuation]}
    surface_table: list = None                     # surface 'table': [[grazing_deg, |R|, phase_deg], ...] (the .trc form)
    bottom_boundary: str = "halfspace"             # halfspace (the bottom description) | rigid | vacuum
    attenuation_units: str = "W"                   # the typed attenuations' unit: W N F M Q L (converted to W)
    attenuation_frequency: float = None            # Hz: needed by the per-metre units N and M to become dB per wavelength
    geoacoustics_rule: str = "left"                # geoacoustics_by_range between two points (own tracer): left (Bellhop's, black box) | linear
    # The Bellhop program's STEP (m; 0: its automatic step, the default, written as before). Opt-in, for the oracle's own
    # step convergence (sonar-nye6: on the summer-mud spline the automatic step is not converged; tools/own_rays_vs_bellhop.py)
    bellhop_step: float = 0.0

    def __post_init__(self):
        if str(self.surface).lower() not in SURFACES:
            # Before sonar-1b94 another value was silently written as vacuum; refused since. Since sonar-pygu (opt-in) the
            # top options of Bellhop's documentation (`doc/EnvironmentalFile.htm` TOPOPT(2:2)) are carried: 'R' rigid,
            # 'A' an acousto-elastic half-space above (`surface_halfspace`), 'F' a top reflection table (`surface_table`).
            raise ValueError(f"OceanEnvironment: surface {self.surface!r}: one of {list(SURFACES)} (vacuum: a pressure-release "
                             "sea surface; rigid; halfspace with surface_halfspace; table with surface_table)")
        surf = str(self.surface).lower()
        if (surf == "halfspace") != (self.surface_halfspace is not None) or (surf == "table") != (self.surface_table is not None):
            raise ValueError("OceanEnvironment: surface halfspace needs surface_halfspace {speed, density, attenuation}, surface "
                             "table needs surface_table [[grazing_deg, |R|, phase_deg], ...]; neither is taken otherwise")
        if self.bottom_boundary not in BOTTOM_BOUNDARIES:
            raise ValueError(f"OceanEnvironment: bottom_boundary {self.bottom_boundary!r}: one of {list(BOTTOM_BOUNDARIES)}")
        if self.attenuation_units not in ATTENUATION_UNITS:
            raise ValueError(f"OceanEnvironment: attenuation_units {self.attenuation_units!r}: one of {list(ATTENUATION_UNITS)} "
                             "(Bellhop's letters: W dB/wavelength, N Np/m, F dB/(m kHz), M dB/m, Q quality factor, L loss tangent)")
        if self.ssp_range is not None or self.ssp_speed_by_range is not None:
            self._check_sections()
        typed = [f.name for f in dataclasses.fields(self) if f.name.startswith("bottom_") and f.name != "bottom_boundary"
                 and getattr(self, f.name) is not None]
        if self.bottom is not None:
            if self.sediment is not None or typed:
                raise ValueError("OceanEnvironment: give `bottom`, `sediment`, or the `bottom_*` numbers, not more than one")
            if isinstance(self.bottom, str):
                self.sediment, self.bottom = self.bottom, None
            elif isinstance(self.bottom, dict):
                from .propagation import _refuse_unknown
                from . import bottom as bottom_mod
                b = dict(self.bottom)
                _refuse_unknown(b, _INLINE_BOTTOM_KEYS, "OceanEnvironment: bottom.")
                if "layers" in b and b["layers"] is not None:
                    if self.layers is not None:
                        raise ValueError("OceanEnvironment: give `layers` once (either on OceanEnvironment or in `bottom`)")
                    self.layers = b.pop("layers")
                else:
                    b.pop("layers", None)
                if "brc" in b:
                    self.brc = bool(b.pop("brc"))
                if "brc_angles" in b and b["brc_angles"] is not None:
                    self.brc_angles = int(b.pop("brc_angles"))
                else:
                    b.pop("brc_angles", None)
                use_elastic = bool(b.pop("elastic", self.elastic))
                self.elastic = use_elastic
                explicit_cs = b.get("shear_speed")
                if "sediment" in b and b["sediment"] is not None:
                    sed_name = b.pop("sediment")
                    sed_file = b.pop("sediment_file", self.sediment_file)
                    half = (bottom_mod.halfspace(sed_name, self.speed_at(self.depth), sed_file) if use_elastic
                            else bottom_mod.fluid_halfspace(sed_name, self.speed_at(self.depth), sed_file))
                    b = dict(half, **{k: v for k, v in b.items() if v is not None})
                    self.sediment_name = sed_name
                else:
                    b.pop("sediment", None)
                    b.pop("sediment_file", None)
                missing_b = [k for k in ("speed", "density", "attenuation") if b.get(k) is None]
                if missing_b:
                    raise ValueError(f"OceanEnvironment: bottom missing {missing_b}; give `sediment` or (speed, density, attenuation)")
                w_rho = float(b.get("water_density", 1.0))
                if not (w_rho > 0.0 and np.isfinite(w_rho)):
                    raise ValueError("OceanEnvironment: bottom.water_density must be > 0")
                self.bottom_speed = float(b["speed"])
                self.bottom_density = float(b["density"]) / w_rho
                self.bottom_attenuation = float(b["attenuation"])
                cs = float(b.get("shear_speed") or 0.0)
                att_s = float(b.get("shear_attenuation") or 0.0)
                if not (np.isfinite(cs) and cs >= 0.0 and np.isfinite(att_s) and att_s >= 0.0):
                    raise ValueError("OceanEnvironment: bottom shear_speed (m/s) and shear_attenuation (dB per wavelength) must be >= 0")
                if not use_elastic and explicit_cs is not None and float(explicit_cs) > 0.0:
                    import warnings
                    warnings.warn("OceanEnvironment: elastic=False ignores bottom.shear_speed > 0; treating bottom as fluid",
                                  UserWarning, stacklevel=2)
                    cs = 0.0
                    att_s = 0.0
                if cs > 0.0 and use_elastic:
                    self.bottom_shear_speed = cs
                    self.bottom_shear_attenuation = att_s
                self.bottom = None
            else:
                raise ValueError(f"OceanEnvironment: `bottom` must be a dict or sediment name, not {type(self.bottom).__name__}")
            typed = [f.name for f in dataclasses.fields(self) if f.name.startswith("bottom_") and f.name != "bottom_boundary"
                 and getattr(self, f.name) is not None]
        if self.bottom_boundary != "halfspace":
            if self.sediment is not None or typed or self.layers is not None or self.brc or self.geoacoustics_by_range is not None:
                raise ValueError(f"OceanEnvironment: bottom_boundary {self.bottom_boundary!r} takes no bottom description")
        elif self.sediment is None:
            # A bottom needs a description; none is assumed (D-104, as for image_source). Before: 1600 m/s,
            # 1.8 g/cm^3, 0.5 dB per wavelength, silently.
            missing = sorted({"bottom_speed", "bottom_density", "bottom_attenuation"} - set(typed))
            if missing:
                raise ValueError(f"OceanEnvironment: a bottom with no description (missing {missing}). Give `sediment` (a name in "
                                 "configs/sediments.yaml; a scenario's environment `bottom` supplies it) or all three of bottom_speed, "
                                 "bottom_density, bottom_attenuation; no seabed is assumed")
            if not self.elastic and (self.bottom_shear_speed or 0.0) > 0.0:
                import warnings
                warnings.warn("OceanEnvironment: elastic=False ignores bottom_shear_speed > 0; treating bottom as fluid",
                              UserWarning, stacklevel=2)
                self.bottom_shear_speed = None
                self.bottom_shear_attenuation = None
        else:
            # The table holds ratios: speed = ratio x the water sound speed at the bottom; Bellhop's
            # water density is 1 g/cm^3, so the density ratio is the number it takes.
            if typed:
                raise ValueError("OceanEnvironment: give `sediment` or the bottom_* numbers, not both")
            from . import bottom
            if self.elastic:
                half = bottom.halfspace(self.sediment, self.speed_at(self.depth), self.sediment_file)
            else:
                half = bottom.fluid_halfspace(self.sediment, self.speed_at(self.depth), self.sediment_file)
            self.bottom_speed, self.bottom_density, self.bottom_attenuation = half["speed"], half["density"], half["attenuation"]
            if "shear_speed" in half:            # an elastic row (rock, A8): Bellhop's shear column
                self.bottom_shear_speed, self.bottom_shear_attenuation = half["shear_speed"], half["shear_attenuation"]
            # The numbers now stand for the name, so that dataclasses.replace (along_profile) keeps them.
            self.sediment_name, self.sediment = self.sediment, None
        if self.attenuation_units != "W":
            # typed attenuations in another of Bellhop's units, held as dB per wavelength from here on (sonar-pygu)
            self.attenuation_typed = {"units": self.attenuation_units}
            if self.bottom_attenuation is not None:
                self.attenuation_typed["bottom_attenuation"] = self.bottom_attenuation
                self.bottom_attenuation = attenuation_db_per_wavelength(self.bottom_attenuation, self.attenuation_units, self.bottom_speed,
                                                                         self.attenuation_frequency)
            if self.bottom_shear_attenuation:
                self.attenuation_typed["bottom_shear_attenuation"] = self.bottom_shear_attenuation
                self.bottom_shear_attenuation = attenuation_db_per_wavelength(self.bottom_shear_attenuation, self.attenuation_units,
                                                                             self.bottom_shear_speed, self.attenuation_frequency)
            if self.surface_halfspace is not None:
                h = dict(self.surface_halfspace)
                h["attenuation"] = attenuation_db_per_wavelength(h.get("attenuation", 0.0), self.attenuation_units, h["speed"],
                                                                 self.attenuation_frequency)
                self.surface_halfspace = h
            if self.layers is not None or self.geoacoustics_by_range is not None:
                raise ValueError("OceanEnvironment: attenuation_units other than W apply to the half-space bottom and surface only")
            self.attenuation_units = "W"
        if self.layers is not None:
            from . import bottom as bottom_mod
            bottom_mod._resolve_layers(self.layers, self.speed_at(self.depth))
            self.layers = [dict(lyr) if isinstance(lyr, dict) else lyr for lyr in self.layers]
        if int(self.brc_angles) < 2:
            raise ValueError("OceanEnvironment: brc_angles must be >= 2")
        if self.ssp_interpolation not in ("C", "N", "P", "S"):
            raise ValueError(f"OceanEnvironment: ssp_interpolation {self.ssp_interpolation!r}: C (c-linear), N (n2-linear), P (PCHIP) or S (spline)")
        if self.ssp_interpolation != "C" and self.ssp_range is not None:
            raise ValueError("OceanEnvironment: water that changes with range is Bellhop's 'Q' field (linear); ssp_interpolation applies to one profile")
        if self.altimetry is not None:
            a = np.asarray(self.altimetry, dtype=float)
            if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] < 2 or np.any(np.diff(a[:, 0]) <= 0):
                raise ValueError("OceanEnvironment: altimetry must be [[range_m, height_m], ...] (two or more), ranges increasing")
            if np.any(a[:, 1] < 0.0) or np.any(a[:, 1] >= self.depth):
                raise ValueError("OceanEnvironment: altimetry depths must lie in the water, 0 <= z < depth: the profile starts at 0 m, so "
                                 "shift a mean-zero surface down by its highest crest (envbuild.rough_surface gives one)")
        if self.geoacoustics_by_range is not None:
            if self.bathymetry is None or len(self.geoacoustics_by_range) != len(self.bathymetry):
                raise ValueError("OceanEnvironment: geoacoustics_by_range gives one bottom per bathymetry point and needs `bathymetry`")
            if self.layers is not None or self.brc:
                raise ValueError("OceanEnvironment: geoacoustics_by_range is a half-space per range; it does not combine with layers or brc")
            self.geoacoustics_by_range = [self._range_bottom(b) for b in self.geoacoustics_by_range]

    def _range_bottom(self, b) -> dict:
        """{speed, shear_speed, density, attenuation, shear_attenuation} of one range point: a sediment name of
        configs/sediments.yaml or a dict {speed, density, attenuation[, shear_speed, shear_attenuation]}."""
        from . import bottom as bottom_mod
        if isinstance(b, str):
            b = bottom_mod.halfspace(b, self.speed_at(self.depth)) if self.elastic else bottom_mod.fluid_halfspace(b, self.speed_at(self.depth))
        missing = [k for k in ("speed", "density", "attenuation") if not isinstance(b, dict) or b.get(k) is None]
        if missing:
            raise ValueError(f"OceanEnvironment: a geoacoustics_by_range entry lacks {missing}")
        return {"speed": float(b["speed"]), "shear_speed": float(b.get("shear_speed") or 0.0), "density": float(b["density"]),
                "attenuation": float(b["attenuation"]), "shear_attenuation": float(b.get("shear_attenuation") or 0.0)}

    def _check_sections(self) -> None:
        """The range-dependent water holds together (ValueError otherwise); `ssp_speed` becomes the local profile."""
        what = "OceanEnvironment: a sound speed that changes with range"
        if self.ssp_range is None or self.ssp_speed_by_range is None or self.ssp_depth is None:
            raise ValueError(f"{what} needs `ssp_range`, `ssp_speed_by_range` and the depth grid `ssp_depth`, all three")
        r, z = np.asarray(self.ssp_range, dtype=float), np.asarray(self.ssp_depth, dtype=float)
        try:
            c = np.asarray(self.ssp_speed_by_range, dtype=float)
        except ValueError:
            c = np.zeros(0)                                   # rows of different lengths
        if r.ndim != 1 or len(r) < 2:
            raise ValueError(f"{what} needs profiles at two ranges or more (one profile is `ssp_depth`, `ssp_speed`)")
        if r[0] != 0.0 or np.any(np.diff(r) <= 0.0) or not np.all(np.isfinite(r)):
            raise ValueError(f"{what}: `ssp_range` must start at 0 (the profile at the source) and increase; it is {r.tolist()}")
        if c.ndim != 2 or c.shape != (len(r), len(z)):
            raise ValueError(f"{what}: `ssp_speed_by_range` must hold one profile per range, each with one speed per depth of `ssp_depth` "
                             f"({len(r)} x {len(z)}); every profile is on the same depth grid")
        if z.ndim != 1 or len(z) < 2 or z[0] != 0.0 or np.any(np.diff(z) <= 0.0):
            raise ValueError(f"{what}: `ssp_depth` must start at 0 (the surface) and increase")
        if z[-1] < self.depth - 1e-6:
            raise ValueError(f"{what}: the profiles end at {z[-1]:g} m and the water is {self.depth:g} m deep (the deepest point with a "
                             "bathymetry); they must reach the bottom, nothing is extended")
        if not np.all(np.isfinite(c)) or np.any(c <= 0.0):
            raise ValueError(f"{what}: every speed must be a positive number")
        if self.ssp_speed is not None and not np.array_equal(np.asarray(self.ssp_speed, dtype=float), c[0]):
            raise ValueError(f"{what}: `ssp_speed` is the local profile and must equal the first of `ssp_speed_by_range` (or be left out)")
        self.ssp_speed = c[0].copy()

    def section(self):
        """(ranges [R] m, depths [Z] m, speeds [R, Z] m/s) of the range-dependent water, the depth grid cut at the
        water depth (the speed there by the same linear interpolation Bellhop uses), or None."""
        if self.ssp_range is None:
            return None
        r, z, c = np.asarray(self.ssp_range, dtype=float), np.asarray(self.ssp_depth, dtype=float), np.asarray(self.ssp_speed_by_range, dtype=float)
        if z[-1] > self.depth + 1e-6:
            keep = z < self.depth - 1e-9
            at_bottom = np.array([np.interp(self.depth, z, row) for row in c])
            z, c = np.r_[z[keep], self.depth], np.column_stack([c[:, keep], at_bottom])
        return r, z, c

    def depth_at(self, range_m):
        """Water depth at a horizontal range from the source."""
        if self.bathymetry is None:
            return np.full_like(np.asarray(range_m, dtype=float), self.depth)
        b = np.asarray(self.bathymetry, dtype=float)
        return np.interp(range_m, b[:, 0], b[:, 1])

    def profile(self):
        if self.ssp_depth is None:
            return np.array([0.0, self.depth]), np.array([self.sound_speed, self.sound_speed])
        z, c = np.asarray(self.ssp_depth, dtype=float), np.asarray(self.ssp_speed, dtype=float)
        if z[0] > 0.0:
            z, c = np.r_[0.0, z], np.r_[c[0], c]
        if z[-1] < self.depth:
            z, c = np.r_[z, self.depth], np.r_[c, c[-1]]
        return z, c

    def speed_at(self, depth: float, range_m: float | None = None) -> float:
        """Sound speed at a depth: of the local profile, or, with `range_m` in water that changes with range, at that
        range from the source (linear in depth within each profile, then linear in range; the end profiles hold
        outside the ranges given: what Bellhop traces through)."""
        if range_m is not None and self.ssp_range is not None:
            r, z, c = self.section()
            j = int(np.clip(np.searchsorted(r, range_m, side="right") - 1, 0, len(r) - 2))
            w = float(np.clip((range_m - r[j]) / (r[j + 1] - r[j]), 0.0, 1.0))
            return float((1.0 - w) * np.interp(depth, z, c[j]) + w * np.interp(depth, z, c[j + 1]))
        z, c = self.profile()
        return float(np.interp(depth, z, c))


def munk_profile(depth: float = 5000.0, n: int = 51, axis_depth: float = 1300.0,
                 axis_speed: float = NOMINAL_SOUND_SPEED, epsilon: float = 0.00737):
    """The canonical Munk deep-water sound-speed profile (constants as in the Acoustics Toolbox's
    munk.f90; Munk 1974 not opened: docs/REFERENCES.md Sec. 12.4)."""
    z = np.linspace(0.0, depth, n)
    zt = 2.0 * (z - axis_depth) / 1300.0
    return z, axis_speed * (1.0 + epsilon * (zt - 1.0 + np.exp(-zt)))


def write_brc(path: str, env: OceanEnvironment, frequency: float, n_angles: int | None = None) -> None:
    """Write a Bellhop `.brc` bottom-reflection-coefficient file (`doc/ReflectionCoefficientFile.htm`: NTHETA, then
    `theta_deg |R| phase_deg` over `0..90 deg`) for `env`'s bottom (and optional `layers`) at `frequency` (Hz).

    Bellhop and BOUNCE store `phase_deg` in `exp(+i omega t)` (+180 deg at 0 deg grazing, positive sub-critical phase
    advance +Phi) unwrapped across angle, matching `propagation.layered_reflection(..., convention="exp_plus_iwt")`."""
    from .propagation import layered_reflection
    n = int(env.brc_angles if n_angles is None else n_angles)
    if n < 2:
        raise BellhopError(f"write_brc: n_angles {n} must be >= 2")
    deg = np.linspace(0.0, 90.0, n)
    c_bot = env.speed_at(env.depth)
    r = layered_reflection(
        np.radians(deg), float(frequency), c_bot, env.layers or [],
        float(env.bottom_speed), float(env.bottom_density), float(env.bottom_attenuation),
        water_density=1.0, shear_speed=float(env.bottom_shear_speed or 0.0),
        shear_attenuation=float(env.bottom_shear_attenuation or 0.0), convention="exp_plus_iwt")
    phase_deg = np.degrees(np.unwrap(np.angle(r[::-1]))[::-1])
    with open(path, "w", encoding="ascii") as f:
        f.write(f"{n}\n" + "".join(f"{th:.6f} {abs(rv):.8e} {ph:.6f}\n" for th, rv, ph in zip(deg, r, phase_deg)))


def write_env(path: str, env: OceanEnvironment, frequency: float, source_depth: float,
              receiver_depths, receiver_ranges, run_type: str = "A", n_beams: int = 0,
              angles=(-80.0, 80.0), title: str = "gpusonar") -> None:
    z, c = env.profile()
    top_letter = {"vacuum": "V", "rigid": "R", "halfspace": "A", "table": "F"}[str(env.surface).lower()]
    ssp_option = f"{env.ssp_interpolation}{top_letter}W"
    if env.ssp_range is not None:
        # Water that changes with range: Bellhop's 2-D field ('Q'). The `.env` keeps the local profile on the shared
        # depth grid (Bellhop takes the depths from it); the `.ssp` file holds one row per depth with one speed per
        # profile range (km). Bellhop stops with an error where a ray leaves the ranges given, and traces to its box
        # (the last line of the `.env`) on either side of the source, so the first profile is repeated before the
        # source and the last one beyond the box: the end profiles hold outside what was given.
        env._check_sections()
        sr, z, cm = env.section()
        c = cm[0]
        ssp_option = f"Q{top_letter}W"
        edge = max(1.05 * float(np.max(receiver_ranges)) + 100.0, sr[-1]) + 1000.0      # beyond the box
        cols = np.column_stack([cm[0], cm.T, cm[-1]])                                    # [n_depth, n_range + 2]
        with open(os.path.splitext(path)[0] + ".ssp", "w", encoding="ascii") as f:
            f.write(f"{len(sr) + 2}\n" + " ".join(f"{v / 1000.0:.6f}" for v in np.r_[-edge, sr, edge]) + "\n"
                    + "".join(" ".join(f"{v:.4f}" for v in row) + "\n" for row in cols))
    if env.altimetry is not None:
        # The sea surface's shape (Acoustics Toolbox ATI_BTY_File.htm: 'L', N, then range (km) and depth (m, positive
        # down) per point); held flat beyond its ends as the bathymetry is. TOPOPT(5:5) '~' tells Bellhop to read it.
        a = np.asarray(env.altimetry, dtype=float)
        r_end = 1.2 * max(float(np.max(receiver_ranges)), a[-1, 0]) + 1000.0
        rows = [(-1000.0, a[0, 1])] + [tuple(v) for v in a if v[0] > -1000.0] + [(r_end, a[-1, 1])]
        with open(os.path.splitext(path)[0] + ".ati", "w", encoding="ascii") as f:
            f.write("'L'\n" + f"{len(rows)}\n" + "".join(f"{r / 1000.0:.6f} {d:.4f}\n" for r, d in rows))
        ssp_option = f"{ssp_option} ~"
    lines = [f"'{title}'", f"{frequency:.6f}", "1", f"'{ssp_option}'"]
    if str(env.surface).lower() == "halfspace":
        # block (4a): ZT CPT CST RHOT APT AST (doc/EnvironmentalFile.htm)
        h = env.surface_halfspace
        lines.append(f" 0.0  {float(h['speed']):.4f} {float(h.get('shear_speed') or 0.0):.4f} {float(h['density']):.4f} "
                     f"{float(h.get('attenuation') or 0.0):.4f} {float(h.get('shear_attenuation') or 0.0):.4f} /")
    elif str(env.surface).lower() == "table":
        t = np.asarray(env.surface_table, dtype=float)
        with open(os.path.splitext(path)[0] + ".trc", "w", encoding="ascii") as f:
            f.write(f"{len(t)}\n" + "".join(f"{a:.6f} {m:.8e} {ph:.6f}\n" for a, m, ph in t))
    lines.append(f"{len(z)}  0.0  {env.depth:.4f}")
    if str(env.surface).lower() == "halfspace":
        # a '/' takes the rest of the line from the line before, which would be the top half-space's density and
        # attenuation (seen in Bellhop's printout, sonar-pygu): the water's are written out (shear 0, density 1, no loss)
        lines += [f"  {zi:.4f}  {ci:.4f}  0.0 1.0 0.0 0.0 /" for zi, ci in zip(z, c)]
    else:
        lines += [f"  {zi:.4f}  {ci:.4f}  /" for zi, ci in zip(z, c)]
    if env.bathymetry is not None:
        b = np.asarray(env.bathymetry, dtype=float)
        if b.ndim != 2 or b.shape[1] != 2 or np.any(np.diff(b[:, 0]) <= 0) or b[:, 1].max() > env.depth + 1e-6:
            raise BellhopError("bathymetry must be [[range_m, depth_m], ...] with increasing range "
                               "and no depth below `depth`")
        r_end = 1.2 * max(float(np.max(receiver_ranges)), b[-1, 0]) + 1000.0
        rows = [(-1000.0, b[0, 1])] + [tuple(v) for v in b if v[0] > -1000.0] + [(r_end, b[-1, 1])]
        if env.geoacoustics_by_range is not None:
            # Long format 'LL' (ATI_BTY_File.htm): after range and depth, the half-space as in the `.env`'s bottom line
            # (cp, cs, rho, ap, as; its example's order), one per point; the ends held beyond the box.
            g = [env.geoacoustics_by_range[0]] + [gb for v, gb in zip(b, env.geoacoustics_by_range) if v[0] > -1000.0] + [env.geoacoustics_by_range[-1]]
            with open(os.path.splitext(path)[0] + ".bty", "w", encoding="ascii") as f:
                f.write("'LL'\n" + f"{len(rows)}\n" + "".join(
                    f"{r / 1000.0:.6f} {d:.4f} {q['speed']:.4f} {q['shear_speed']:.4f} {q['density']:.4f} {q['attenuation']:.4f} {q['shear_attenuation']:.4f}\n"
                    for (r, d), q in zip(rows, g)))
        else:
            with open(os.path.splitext(path)[0] + ".bty", "w", encoding="ascii") as f:
                f.write("'L'\n" + f"{len(rows)}\n" + "".join(f"{r / 1000.0:.6f} {d:.4f}\n" for r, d in rows))
    if env.bottom_boundary != "halfspace":
        letter = "R" if env.bottom_boundary == "rigid" else "V"
        lines += [f"'{letter}~' 0.0" if env.bathymetry is not None else f"'{letter}' 0.0", "1", f"{source_depth:.6f} /"]
    elif env.brc or env.layers is not None:
        write_brc(os.path.splitext(path)[0] + ".brc", env, frequency)
        lines += ["'F~' 0.0" if env.bathymetry is not None else "'F' 0.0", "1", f"{source_depth:.6f} /"]
    else:
        lines += ["'A~' 0.0" if env.bathymetry is not None else "'A' 0.0", _halfspace_line(env), "1", f"{source_depth:.6f} /"]
    rd = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    rr = np.atleast_1d(np.asarray(receiver_ranges, dtype=float))
    lines += [f"{len(rd)}", " ".join(f"{v:.6f}" for v in rd) + " /",
              f"{len(rr)}", " ".join(f"{v / 1000.0:.9f}" for v in rr) + " /",
              f"'{run_type}'", f"{n_beams}", f"{angles[0]:.3f} {angles[1]:.3f} /",
              (f"{float(env.bellhop_step):g}" if env.bellhop_step else "0.0") +
              f"  {1.05 * env.depth:.3f}  {1.05 * rr.max() / 1000.0 + 0.1:.6f}"]
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")


def _halfspace_line(env: OceanEnvironment) -> str:
    """The bottom half-space line of the `.env`: depth, compressional speed, shear speed, density, compressional and
    shear attenuation (dB per wavelength, the 'W' of 'CVW'). A fluid writes 0.0 for the shear speed and leaves the
    shear attenuation out, as before A8; an elastic bottom (rock) writes both, and Bellhop then reflects off an
    acousto-elastic half-space."""
    cs = env.bottom_shear_speed or 0.0
    if cs == 0.0:
        return f" {env.depth:.4f}  {env.bottom_speed:.4f} 0.0 {env.bottom_density:.4f} {env.bottom_attenuation:.4f} /"
    if not (cs > 0.0 and np.isfinite(cs)) or not (env.bottom_shear_attenuation or 0.0) >= 0.0:
        raise BellhopError(f"bottom_shear_speed {cs!r} and bottom_shear_attenuation {env.bottom_shear_attenuation!r}: "
                           "a shear speed > 0 m/s and an attenuation >= 0 dB per wavelength")
    return (f" {env.depth:.4f}  {env.bottom_speed:.4f} {cs:.4f} {env.bottom_density:.4f} {env.bottom_attenuation:.4f}"
            f" {env.bottom_shear_attenuation or 0.0:.4f} /")


@dataclass
class Arrivals:
    """Arrivals on a receiver grid: lists indexed [i_depth][i_range] of arrays."""

    frequency: float
    depths: np.ndarray
    ranges: np.ndarray
    amplitude: list = field(default_factory=list)   # complex (phase folded in)
    delay: list = field(default_factory=list)       # s
    launch_angle: list = field(default_factory=list)   # rad, positive towards greater depth
    arrival_angle: list = field(default_factory=list)
    n_surface: list = field(default_factory=list)
    n_bottom: list = field(default_factory=list)
    source_depth: float = None                      # m, of the run's (first) source; None when not known

    def pressure(self, i_depth: int, i_range: int, frequency: float | None = None) -> complex:
        """Coherent sum of the arrivals: complex pressure for a unit source (1 m reference)."""
        f = self.frequency if frequency is None else frequency
        a, t = self.amplitude[i_depth][i_range], self.delay[i_depth][i_range]
        return complex(np.sum(a * np.exp(-2j * np.pi * f * t)))

    def transmission_loss(self, coherent: bool = True) -> np.ndarray:
        """[n_depth, n_range] dB re 1 m."""
        out = np.zeros((len(self.depths), len(self.ranges)))
        for i in range(len(self.depths)):
            for j in range(len(self.ranges)):
                if coherent:
                    p = abs(self.pressure(i, j))
                else:
                    p = np.sqrt(np.sum(np.abs(self.amplitude[i][j]) ** 2))
                out[i, j] = -20.0 * np.log10(max(p, 1e-30))
        return out


def read_arrivals(path: str, reflection_phase: str = "exp_plus_iwt") -> Arrivals:
    """Parse a Bellhop ASCII arrivals file (2-D, one source depth).

    Every number is converted by Python's own `float` (as the reader before sonar-0kor did one token at a time; it is
    kept in tests/python/bellhop_reference.py), all at once; the per-arrival columns are then worked out over the whole file with the
    same element-wise operations on columns of the same stride and split into the per-node arrays, so the values are
    the same bit for bit (tests/python/test_bellhop_reader_speed.py)."""
    from .propagation import _check_reflection_phase
    _check_reflection_phase(reflection_phase, "bellhop: reflection_phase")
    sign = -1j if reflection_phase == "legacy_d36" else 1j
    with open(path, "r", encoding="ascii") as f:
        tokens = f.read().replace("'", " ").split()
    if not tokens or tokens[0] != "2D":
        raise BellhopError("only 2-D arrivals files are supported")
    freq = float(tokens[1])
    pos = 2
    n_sz = int(tokens[pos])
    source_depths = [float(t) for t in tokens[pos + 1:pos + 1 + n_sz]]
    pos += 1 + n_sz
    n_rz = int(tokens[pos])
    depths = np.array([float(t) for t in tokens[pos + 1:pos + 1 + n_rz]])
    pos += 1 + n_rz
    n_rr = int(tokens[pos])
    ranges = np.array([float(t) for t in tokens[pos + 1:pos + 1 + n_rr]])
    pos += 1 + n_rr
    arr = Arrivals(freq, depths, ranges, source_depth=source_depths[0] if source_depths else None)
    pos += 1                                   # largest arrival count
    # Each node: its arrival count, then 8 numbers an arrival. Find the counts (one Python step a node), then
    # convert every number of the body in one pass.
    n_nodes = n_rz * n_rr
    counts = np.empty(n_nodes, dtype=np.int64)
    starts = np.empty(n_nodes, dtype=np.int64)
    at = pos
    for k in range(n_nodes):
        if at >= len(tokens):
            raise StopIteration                # a truncated file fails as the token-at-a-time reader did
        n = int(tokens[at])
        counts[k], starts[k] = n, at + 1
        at += 1 + 8 * n
    if at > len(tokens):
        raise StopIteration
    total = int(counts.sum())
    if total:
        # The tokens of the arrivals only, in file order: node k's block is tokens[starts[k] : starts[k] + 8 n_k].
        body = np.fromiter(map(float, tokens[pos:at]), dtype=float, count=at - pos)
        keep = np.ones(at - pos, dtype=bool)
        keep[starts - 1 - pos] = False         # drop the count tokens
        vals = body[keep].reshape(total, 8)
    else:
        vals = np.zeros((0, 8))
    # Bellhop's `.arr` phase column is already +Phi (> 0) for a sub-critical bottom bounce (phase advance
    # cos(omega (t - tau) + Phi)); in exp(+i omega t) (where delay tau carries exp(-j 2 pi f tau)) that is
    # exp(+1j * radians(vals[:, 1])) (D-272; `legacy_d36` keeps D-36's -1j).
    amp = vals[:, 0] * np.exp(sign * np.radians(vals[:, 1]))
    delay = vals[:, 2].copy()
    launch = np.radians(vals[:, 4])
    arrive = np.radians(vals[:, 5])
    ns = vals[:, 6].astype(int)
    nb = vals[:, 7].astype(int)
    cuts = np.cumsum(counts)[:-1]
    per_node = [np.split(a, cuts) for a in (amp, delay, launch, arrive, ns, nb)]
    for iz in range(n_rz):
        lo, hi = iz * n_rr, (iz + 1) * n_rr
        arr.amplitude.append(per_node[0][lo:hi])
        arr.delay.append(per_node[1][lo:hi])
        arr.launch_angle.append(per_node[2][lo:hi])
        arr.arrival_angle.append(per_node[3][lo:hi])
        arr.n_surface.append(per_node[4][lo:hi])
        arr.n_bottom.append(per_node[5][lo:hi])
    return arr


def _invoke_bellhop_2d(exe: str, tmp: str, timeout: float) -> subprocess.CompletedProcess:
    """Invoke `bellhop.exe`, `bellhopcxx` or `bellhopcuda` on `<tmp>/run.env` in 2-D mode (the bellhopcxx / bellhopcuda
    generic programs assume 2-D without a flag; `-2` is tried when that fails)."""
    extra = program_args(exe)
    proc = subprocess.run([exe, *extra, "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
    arr_path = os.path.join(tmp, "run.arr")
    if (proc.returncode != 0 or not os.path.exists(arr_path) or os.path.getsize(arr_path) == 0) and is_bhc(exe):
        alt = subprocess.run([exe, *extra, "-2", "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        if alt.returncode == 0 and os.path.exists(arr_path) and os.path.getsize(arr_path) > 0:
            return alt
    return proc


def run_bellhop(env: OceanEnvironment, frequency: float, source_depth: float, receiver_depths,
                receiver_ranges, n_beams: int = 0, angles=(-80.0, 80.0),
                executable: str | None = None, timeout: float = 600.0,
                reflection_phase: str = "exp_plus_iwt") -> Arrivals:
    """Run Bellhop for arrivals on a receiver grid and return them."""
    exe = executable or find_bellhop()
    if exe is None:
        raise BellhopError("Bellhop is not installed: set GPUSONAR_BELLHOP to bellhop.exe")
    with tempfile.TemporaryDirectory(prefix="gpusonar_bellhop_") as tmp:
        write_env(os.path.join(tmp, "run.env"), env, frequency, source_depth, receiver_depths,
                  receiver_ranges, "A", n_beams, angles)
        _t = _timer.start()                  # opt-in stage timers (sim/stage_timer.py); nothing when off
        proc = _invoke_bellhop_2d(exe, tmp, timeout)
        _timer.stop("bellhop.program", _t)
        arr_path = os.path.join(tmp, "run.arr")
        if proc.returncode != 0 or not os.path.exists(arr_path) or os.path.getsize(arr_path) == 0:
            log = ""
            prt = os.path.join(tmp, "run.prt")
            if os.path.exists(prt):
                with open(prt, "r", errors="replace") as f:
                    log = f.read()[-800:]
            raise BellhopError(f"Bellhop failed (exit {proc.returncode}; {failure_note(exe)}): {proc.stderr[-300:]}"
                               f"{(chr(10) + proc.stdout[-300:]) if is_bhc(exe) and proc.stdout else ''}\n{log}")
        _t = _timer.start()
        arrivals = read_arrivals(arr_path, reflection_phase=reflection_phase)
        _timer.stop("bellhop.read_arrivals", _t)
        arrivals.n_beams_used = _beams_from_print(os.path.join(tmp, "run.prt"))
        return arrivals


def read_shade_2d(path: str) -> np.ndarray:
    """Complex pressure [n_rz, n_rr] of a 2-D Bellhop shade file (one source, one frequency, one bearing): the
    Acoustics Toolbox's SHDFIL record layout as tools/eigenray_tl_check.py reads it (the record length in 4-byte
    words first; the counts in record 2; the field from record 10, one record a receiver depth)."""
    raw = open(path, "rb").read()
    recl = 4 * int(np.frombuffer(raw, dtype="<i4", count=1)[0])
    counts = np.frombuffer(raw[2 * recl:3 * recl], dtype="<i4", count=7)
    n_rz, n_rr = int(counts[5]), int(counts[6])
    return np.stack([np.frombuffer(raw[(10 + i) * recl:(11 + i) * recl], dtype="<c8", count=n_rr) for i in range(n_rz)])


def run_bellhop_tl(env: OceanEnvironment, frequency: float, source_depth: float, receiver_depths, receiver_ranges,
                   run_type: str = "C", n_beams: int = 0, angles=(-80.0, 80.0), executable: str | None = None,
                   source_pattern=None, timeout: float = 600.0, volume_attenuation: str = "", env_edit=None) -> np.ndarray:
    """Transmission loss (dB re 1 m) [n_rz, n_rr] of a Bellhop TL run (opt-in oracle, sonar-pygu): `run_type` is
    Bellhop's RunType ('C' coherent, 'I' incoherent, 'S' semicoherent; a second letter the beam: 'G' geometric hat,
    'B' geometric Gaussian; `doc/bellhop.htm`, read). `source_pattern` [[deg, dB], ...] is written as the `.sbp` file
    and RunType(3:3) '*' set. Bellhop runs as a separate program; only its files are used."""
    exe = executable or find_bellhop()
    if exe is None:
        raise BellhopError("Bellhop is not installed: set GPUSONAR_BELLHOP to bellhop.exe")
    rt = str(run_type)
    if source_pattern is not None:
        rt = (rt + "G")[:2] + "*"
    with tempfile.TemporaryDirectory(prefix="gpusonar_bellhop_tl_") as tmp:
        write_env(os.path.join(tmp, "run.env"), env, frequency, source_depth, receiver_depths, receiver_ranges, rt,
                  n_beams, angles)
        if volume_attenuation:
            # TOPOPT(4:4): 'T' Thorp, 'F' Francois-Garrison, 'B' biological (doc/EnvironmentalFile.htm); the top option is
            # the env's fourth line, written as '<interp>VW' (or '<interp>VW ~' with altimetry)
            path = os.path.join(tmp, "run.env")
            lines = open(path).read().split("\n")
            top = lines[3].strip("'")
            lines[3] = "'" + top[:3] + str(volume_attenuation) + top[3:] + "'"
            open(path, "w").write("\n".join(lines))
        if env_edit is not None:
            # a test's black-box variation of the written file (e.g. Bellhop's own attenuation letter): lines -> lines
            path = os.path.join(tmp, "run.env")
            lines = env_edit(open(path).read().split("\n"))
            open(path, "w").write("\n".join(lines))
        if source_pattern is not None:
            p = np.asarray(source_pattern, dtype=float)
            with open(os.path.join(tmp, "run.sbp"), "w", encoding="ascii") as f:
                f.write(f"{len(p)}\n" + "".join(f"{a:.6f} {v:.6f}\n" for a, v in p))
        proc = subprocess.run([exe, *program_args(exe), "run"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        shd = os.path.join(tmp, "run.shd")
        if proc.returncode != 0 or not os.path.exists(shd) or os.path.getsize(shd) == 0:
            log = ""
            prt = os.path.join(tmp, "run.prt")
            if os.path.exists(prt):
                with open(prt, "r", errors="replace") as f:
                    log = f.read()[-800:]
            raise BellhopError(f"Bellhop TL run failed (exit {proc.returncode}; {failure_note(exe)}): {proc.stderr[-300:]}\n{log}")
        p = read_shade_2d(shd)
    with np.errstate(divide="ignore"):
        return -20.0 * np.log10(np.abs(p).astype(float))


def _beams_from_print(prt: str) -> int | None:
    """The number of beams the program traced, from its own print file ("Number of beams in elevation = N", as
    Fortran Bellhop prints it; None when absent). For the beam-count convergence of tools/own_rays_vs_bellhop.py."""
    try:
        with open(prt, "r", errors="replace") as f:
            m = re.search(r"Number of beams in elevation\s*=\s*(\d+)", f.read())
        return int(m.group(1)) if m else None
    except OSError:
        return None


class BellhopProvider(EigenrayProvider):
    """Eigenrays from cached Bellhop arrivals.

    Geometry is reduced to (horizontal range, depth): the environment is the same in every direction
    from the source of each call (the sonar: its projector, or the array's reference point for the return leg
    and for sources heard one way). It is range independent unless the ocean has a `bathymetry` or a sound
    speed by range (`ssp_range`): both are then functions of the horizontal distance from that source, on every
    bearing. Depth is the NED z coordinate measured from the sea surface (z = 0 is the surface).

    In water that changes with range, what this class works out for itself uses: the LOCAL profile (range 0) for
    the speed at the source (`EigenraySet.sound_speed`, which turns a delay into an apparent position) and for the
    surface grazing angle of the rough-surface loss (Snell's law from the launch angle, exact only where the
    speed does not change along the ray: an approximation when `wind_speed` > 0); the speed at the field point's
    own range and depth for the first-order delay correction from the grid node to the point.
    """

    tier = "eigenray"

    def __init__(self, env: OceanEnvironment, frequency: float, max_range: float,
                 range_step: float | None = None, depth_step: float | None = None,
                 max_arrivals: int | None = None, n_beams: int = 0, angles=(-80.0, 80.0),
                 min_range: float = 1.0, wind_speed: float = 0.0, arrival_floor_db: float = 20.0, max_arrivals_cap: int = DEFAULT_MAX_ARRIVALS_CAP,
                 reflection_phase: str = "exp_plus_iwt", *, front=None, internal_waves=None,
                 azimuth_step_deg: float = 10.0, ocean_3d=None, bathymetry=None, bathymetry_step: float = 50.0):
        # Arrivals kept per field point: `max_arrivals` (the strongest) when given. Left out (D-105): every arrival
        # within `arrival_floor_db` of the point's strongest, up to `max_arrivals_cap`; when the cap cuts off arrivals
        # above the floor a warning says how much energy was dropped, once, and `truncation` holds it (before D-105 the
        # default was the strongest eight, silently). `dropped_energy` is the largest fraction of a point's
        # arrival energy left out so far, whichever rule cut it.
        from .propagation import _check_reflection_phase
        self.reflection_phase = _check_reflection_phase(reflection_phase, "eigenray: reflection_phase")
        self.arrival_floor_db = float(arrival_floor_db)
        self.max_arrivals_cap = int(max_arrivals_cap)
        # A per-surface-bounce intensity factor of the grazing angle (rad) that a wrapper applies after this lookup
        # (the time-spread surface's bubble absorption, sim/timespread.py): the floor and the cap rank by it too
        # (sonar-emsw); it does not change the amplitudes returned. None: no such loss.
        self.selection_surface_intensity = None
        # Opt-in until measured on every wind scene (sonar-emsw, paused): True ranks the floor and the cap by the amplitude
        # each arrival carries after the wind's surface loss (and `selection_surface_intensity`); False (the default) is
        # the rule before: the count by the flat-surface amplitudes, the order by the amplitudes after the wind's loss.
        self.rank_after_loss = False
        self.arrivals_used = None
        self.dropped_energy = 0.0
        self.truncation = None
        self.program = None                          # path of the Bellhop program last run (sonar-6wai)
        self.program_args = None                     # the arguments it was given (sonar-vuey; [] for Fortran)
        self.env = env
        # Wind speed (m/s) for the rough-surface reflection loss, applied per surface bounce
        # to Bellhop's flat-surface arrivals (acoustics.surface_coherent_reflection). 0: flat.
        self.wind_speed = float(wind_speed)
        self.frequency = float(frequency)
        self.max_arrivals = None if max_arrivals is None else int(max_arrivals)
        self.n_beams = n_beams
        self.angles = angles
        self.ranges = np.arange(min_range, max_range + (range_step or max_range / 200.0),
                                range_step or max_range / 200.0)
        dz = depth_step or env.depth / 50.0
        self.depths = np.arange(0.5 * dz, env.depth, dz)
        self._cache: dict[float, Arrivals] = {}
        self._sector_cache: dict = {}
        self.sound_speed = env.speed_at(0.0)
        self.azimuth_step_deg = float(azimuth_step_deg)
        if not (self.azimuth_step_deg > 0.0 and np.isfinite(self.azimuth_step_deg)):
            raise ValueError("eigenray: azimuth_step_deg must be > 0")
        self.bathymetry_step = float(bathymetry_step)
        if not (self.bathymetry_step > 0.0 and np.isfinite(self.bathymetry_step)):
            raise ValueError("eigenray: bathymetry_step must be > 0")
        if bathymetry is not None:
            if env.bathymetry is not None:
                raise ValueError("eigenray: give either propagation.bathymetry (3-D N x 2-D) or "
                                 "propagation.environment.bathymetry (one 2-D profile), not both")
            from .bathymetry import make_bathymetry
            self.bathymetry_3d = make_bathymetry(bathymetry)
        else:
            self.bathymetry_3d = None
        if ocean_3d is not None or front is not None or internal_waves is not None:
            from .ocean_fronts import RangeAzimuthOcean
            self.ocean_3d = RangeAzimuthOcean.from_config(
                env, ocean_3d=ocean_3d, front=front, internal_waves=internal_waves, azimuth_step_deg=azimuth_step_deg
            )
        else:
            self.ocean_3d = None

    def along_profile(self, profile=None, *, ssp_depth=None, ssp_range=None, ssp_speed_by_range=None) -> "BellhopProvider":
        """This provider for one bearing: the same ocean with optional bathymetry `profile` = [[range_m, depth_m], ...]
        from the source and/or range-dependent sound-speed section (`ssp_range`, `ssp_speed_by_range`). Used once per
        azimuth sector by reverberation over relief (`sim/reverb_relief.py`) and per-bearing `ocean_3d` (`sim/ocean_fronts.py`)."""
        import copy
        if profile is None and ssp_range is None and ssp_speed_by_range is None:
            raise ValueError("along_profile needs `profile` and/or (`ssp_range`, `ssp_speed_by_range`)")
        if (ssp_range is None) != (ssp_speed_by_range is None):
            raise ValueError("along_profile needs both `ssp_range` and `ssp_speed_by_range`, or neither")
        if profile is not None:
            bty = [[float(r), float(d)] for r, d in profile]
            deepest = max(self.env.depth, max(d for _, d in bty))
        else:
            bty = self.env.bathymetry
            deepest = self.env.depth
        replace_kw = {"depth": deepest, "bathymetry": bty}
        if ssp_range is not None:
            c_arr = np.asarray(ssp_speed_by_range, dtype=float)
            if ssp_depth is not None:
                z_use = np.asarray(ssp_depth, dtype=float)
            elif self.env.ssp_depth is not None:
                z_use = np.asarray(self.env.ssp_depth, dtype=float)
            elif c_arr.ndim == 2 and c_arr.shape[1] >= 2:
                z_use = np.linspace(0.0, deepest, c_arr.shape[1])
            else:
                z_use = None
            if z_use is not None and c_arr.ndim == 2 and deepest > z_use[-1] + 1.0e-9:
                z_use = np.r_[z_use, deepest]
                c_arr = np.column_stack([c_arr, c_arr[:, -1]])
            replace_kw["ssp_depth"] = z_use
            replace_kw["ssp_range"] = [float(v) for v in ssp_range]
            replace_kw["ssp_speed_by_range"] = c_arr.tolist() if c_arr.ndim == 2 else ssp_speed_by_range
            replace_kw["ssp_speed"] = c_arr[0].copy() if (c_arr.ndim == 2 and len(c_arr) > 0) else None
        other = copy.copy(self)
        other.env = dataclasses.replace(self.env, **replace_kw)
        dz = self.depths[1] - self.depths[0] if len(self.depths) > 1 else deepest / 50.0
        other.depths = np.arange(0.5 * dz, deepest, dz)
        other._cache = {}
        other._sector_cache = {}
        other.ocean_3d = None
        other.bathymetry_3d = None
        other.sound_speed = other.env.speed_at(0.0)
        if profile is not None:
            other.relief_aware = True
        return other

    def sector_provider_for(
        self,
        origin_xy,
        bearing_rad: float,
        *,
        profile=None,
        max_range: float | None = None,
        quantize: bool = True,
    ) -> "BellhopProvider":
        """Cached 2-D `BellhopProvider` along `bearing_rad` from `origin_xy` when `ocean_3d` or 3-D `bathymetry` is active."""
        has_o3d = self.ocean_3d is not None and self.ocean_3d.is_active
        has_b3d = self.bathymetry_3d is not None
        if not has_o3d and not has_b3d:
            return self.along_profile(profile) if profile is not None else self
        if has_o3d:
            if quantize:
                bin_idx, az_use = self.ocean_3d.quantize_bearing(bearing_rad)
                az_key = ("q", bin_idx)
            else:
                az_use = float(bearing_rad) % (2.0 * np.pi)
                az_key = ("exact", round(az_use, 6))
        else:
            if quantize:
                n_sec = max(1, int(round(360.0 / self.azimuth_step_deg)))
                step = 2.0 * np.pi / n_sec
                bin_idx = int(np.floor((float(bearing_rad) % (2.0 * np.pi)) / step + 0.5)) % n_sec
                az_use = float(bin_idx) * step
                az_key = ("q", bin_idx)
            else:
                az_use = float(bearing_rad) % (2.0 * np.pi)
                az_key = ("exact", round(az_use, 6))
        r_max = float(max_range if max_range is not None else self.ranges[-1])
        if profile is None and has_b3d:
            if self.bathymetry_3d.flat_depth is not None and abs(self.bathymetry_3d.flat_depth - self.env.depth) <= 1.0e-6:
                if not has_o3d:
                    if "flat_self" not in self._sector_cache:
                        import copy
                        flat_clone = copy.copy(self)
                        flat_clone.bathymetry_3d = None
                        flat_clone.ocean_3d = None
                        self._sector_cache["flat_self"] = flat_clone
                    return self._sector_cache["flat_self"]
            else:
                r_end = 1.05 * r_max + 100.0
                pr_r = np.arange(0.0, r_end + 0.5 * self.bathymetry_step, self.bathymetry_step)
                pr_z = self.bathymetry_3d.depth(float(origin_xy[0]) + pr_r * np.cos(az_use),
                                                float(origin_xy[1]) + pr_r * np.sin(az_use))
                profile = np.column_stack([pr_r, pr_z])
        if profile is None:
            bty_key = None
            max_d = self.env.depth
        else:
            p_arr = np.asarray(profile, dtype=float)
            max_d = max(self.env.depth, float(np.max(p_arr[:, 1])))
            if np.allclose(p_arr[:, 1], p_arr[0, 1], atol=1.0e-6):
                bty_key = ("flat", round(float(p_arr[0, 1]), 4), round(float(p_arr[-1, 0]), 2))
            else:
                pr = np.round(p_arr, 3)
                bty_key = (pr.shape, pr.tobytes())
        if not has_o3d:
            cache_key = ("bty3d", round(float(origin_xy[0]), 2), round(float(origin_xy[1]), 2), az_key, bty_key)
            if cache_key not in self._sector_cache:
                self._sector_cache[cache_key] = self.along_profile(profile)
            return self._sector_cache[cache_key]
        cache_key = (
            round(float(origin_xy[0]), 2),
            round(float(origin_xy[1]), 2),
            round(float(self.ocean_3d.scenario_time), 3),
            az_key,
            bty_key,
            round(r_max, 1),
        )
        if cache_key not in self._sector_cache:
            z_sec, r_sec, c_sec = self.ocean_3d.section_for_bearing(
                origin_xy, az_use, max_range=r_max, max_depth=max_d
            )
            if self.env.ssp_range is None and np.allclose(c_sec, c_sec[0], atol=1.0e-5, rtol=0.0):
                uni_key = (
                    "uniform",
                    round(float(origin_xy[0]), 2),
                    round(float(origin_xy[1]), 2),
                    round(float(self.ocean_3d.scenario_time), 3),
                    bty_key,
                )
                if uni_key not in self._sector_cache:
                    other = self.along_profile(profile) if profile is not None else self._clone_local(z_sec, c_sec[0])
                    if profile is not None:
                        other.env = dataclasses.replace(other.env, ssp_depth=z_sec, ssp_speed=c_sec[0].copy())
                        other.sound_speed = other.env.speed_at(0.0)
                    self._sector_cache[uni_key] = other
                self._sector_cache[cache_key] = self._sector_cache[uni_key]
            else:
                self._sector_cache[cache_key] = self.along_profile(
                    profile, ssp_depth=z_sec, ssp_range=r_sec, ssp_speed_by_range=c_sec
                )
        return self._sector_cache[cache_key]

    def prefetch_sectors(self, providers, source_depths) -> int:
        """Make the arrivals of many sector providers at once where that is cheaper (`own_rays.OwnRaysProvider`); the
        Bellhop program runs sector by sector as `arrivals_for` asks, so nothing here."""
        return 0

    def _clone_local(self, ssp_depth: np.ndarray, ssp_speed: np.ndarray) -> "BellhopProvider":
        import copy
        other = copy.copy(self)
        other.env = dataclasses.replace(
            self.env, ssp_depth=np.asarray(ssp_depth, dtype=float), ssp_speed=np.asarray(ssp_speed, dtype=float).copy()
        )
        other._cache = {}
        other._sector_cache = {}
        other.ocean_3d = None
        other.bathymetry_3d = None
        other.sound_speed = other.env.speed_at(0.0)
        return other

    def _carried(self, arr, jz, jr, c_src, c_surface):
        """A grid node's arrivals as the run carries them: (amplitudes with the wind's coherent surface loss on each
        surface bounce, the magnitudes the floor and the cap rank by: those, times a wrapper's per-bounce absorption,
        `selection_surface_intensity`). With neither, the arrivals as Bellhop or the tracer gave them (sonar-emsw)."""
        amp = arr.amplitude[jz][jr]
        extra = self.selection_surface_intensity if self.rank_after_loss else None
        if len(amp) == 0 or (self.wind_speed <= 0.0 and extra is None):
            return amp, np.abs(amp)
        # Grazing angle at the surface from the launch angle by Snell's law.
        grazing = np.arccos(np.clip(np.cos(arr.launch_angle[jz][jr]) * c_surface / c_src, -1.0, 1.0))
        if self.wind_speed > 0.0:
            loss = acoustics.surface_coherent_reflection(grazing, self.wind_speed, self.frequency, c_surface)
            amp = amp * loss ** arr.n_surface[jz][jr]
        mag = np.abs(amp)
        if extra is not None:
            mag = mag * np.sqrt(np.asarray(extra(grazing), dtype=float)) ** arr.n_surface[jz][jr]
        return amp, mag

    def _eigenray_label(self) -> str:
        """What the record's `engine.eigenrays` says ran: "bellhop" (sim/own_rays.py's provider says "own_numpy" or
        "own_cpp")."""
        return "bellhop"

    def arrivals_for(self, source_depth: float) -> Arrivals:
        key = round(float(source_depth), 2)
        if key not in self._cache:
            exe = find_bellhop()
            self.program = exe                       # the program that ran (sonar-6wai): bellhop.exe, or a fallback
            self.program_args = program_args(exe) if exe else None
            self._cache[key] = run_bellhop(self.env, self.frequency, key, self.depths, self.ranges,
                                           self.n_beams, self.angles, executable=exe, reflection_phase=self.reflection_phase)
        return self._cache[key]

    def eigenrays(self, source, points) -> EigenraySet:
        has_o3d = self.ocean_3d is not None and self.ocean_3d.is_active
        has_b3d = self.bathymetry_3d is not None and not (
            self.bathymetry_3d.flat_depth is not None
            and abs(self.bathymetry_3d.flat_depth - self.env.depth) <= 1.0e-6
        )
        if has_o3d or has_b3d:
            _engine.ran("eigenrays", self._eigenray_label())
            source = np.asarray(source, dtype=float)
            points = np.atleast_2d(np.asarray(points, dtype=float))
            s = len(points)
            if s == 0:
                c_src = (float(self.ocean_3d.speed_at_xy(source[0], source[1], [max(float(source[2]), 0.0)])[0])
                         if has_o3d else self.env.speed_at(source[2]))
                k0 = self.max_arrivals or 1
                return EigenraySet(
                    delay=np.zeros((0, k0)), amplitude=np.zeros((0, k0), dtype=complex),
                    launch=np.zeros((0, k0, 3)), arrival=np.zeros((0, k0, 3)),
                    n_surface=np.zeros((0, k0), dtype=int), n_bottom=np.zeros((0, k0), dtype=int),
                    valid=np.zeros((0, k0), dtype=bool), sound_speed=_kernel_speed(self, c_src), source_sound_speed=c_src,
                )
            horiz = points[:, :2] - source[:2]
            psi = np.arctan2(horiz[:, 1], horiz[:, 0])
            az_step = self.ocean_3d.azimuth_step_deg if has_o3d else self.azimuth_step_deg
            n_sec = max(1, int(round(360.0 / az_step)))
            step = 2.0 * np.pi / n_sec
            bins = np.floor((psi % (2.0 * np.pi)) / step + 0.5).astype(int) % n_sec
            # every sector this call needs, made at once where the provider can (own tracer on the C++ engine: one
            # C++ call, OpenMP over the sectors; sonar-pygu): the same arrivals as sector by sector
            self.prefetch_sectors([self.sector_provider_for(source[:2], float(b) * step, quantize=True)
                                   for b in np.unique(bins)], [source[2]])
            sector_sets = []
            for b in np.unique(bins):
                idx = np.flatnonzero(bins == int(b))
                sec_prov = self.sector_provider_for(source[:2], float(b) * step, quantize=True)
                es_b = sec_prov.eigenrays(source, points[idx])
                self.dropped_energy = max(self.dropped_energy, sec_prov.dropped_energy)
                if sec_prov.truncation is not None:
                    prev_drop = (self.truncation or {}).get("dropped_energy", 0.0)
                    self.truncation = {
                        "arrivals": sec_prov.truncation["arrivals"],
                        "dropped_energy": max(sec_prov.truncation["dropped_energy"], prev_drop),
                    }
                sector_sets.append((idx, es_b))
            k_max = max(es_b.delay.shape[1] for _, es_b in sector_sets)
            self.arrivals_used = k_max if self.arrivals_used is None else max(self.arrivals_used, k_max)
            c_src = sector_sets[0][1].sound_speed
            out = EigenraySet(
                delay=np.zeros((s, k_max)), amplitude=np.zeros((s, k_max), dtype=complex),
                launch=np.zeros((s, k_max, 3)), arrival=np.zeros((s, k_max, 3)),
                n_surface=np.zeros((s, k_max), dtype=int), n_bottom=np.zeros((s, k_max), dtype=int),
                valid=np.zeros((s, k_max), dtype=bool), sound_speed=_kernel_speed(self, c_src), source_sound_speed=c_src,
            )
            for idx, es_b in sector_sets:
                kb = es_b.delay.shape[1]
                out.delay[idx, :kb] = es_b.delay
                out.amplitude[idx, :kb] = es_b.amplitude
                out.launch[idx, :kb] = es_b.launch
                out.arrival[idx, :kb] = es_b.arrival
                out.n_surface[idx, :kb] = es_b.n_surface
                out.n_bottom[idx, :kb] = es_b.n_bottom
                out.valid[idx, :kb] = es_b.valid
            return out
        _engine.ran("eigenrays", self._eigenray_label())          # one implementation; the record says which (sim/engine.py)
        source = np.asarray(source, dtype=float)
        points = np.atleast_2d(np.asarray(points, dtype=float))
        arr = self.arrivals_for(source[2])
        _t_lookup = _timer.start()
        c_src = self.env.speed_at(source[2])
        c_surface = self.env.speed_at(0.0)
        horiz = points[:, :2] - source[:2]
        rng = np.linalg.norm(horiz, axis=1)
        ir = np.clip(np.rint((rng - self.ranges[0]) / (self.ranges[1] - self.ranges[0])).astype(int),
                     0, len(self.ranges) - 1)
        iz = np.clip(np.rint((points[:, 2] - self.depths[0]) / (self.depths[1] - self.depths[0])).astype(int),
                     0, len(self.depths) - 1)
        s, k = len(points), self.max_arrivals
        carried = {}
        if k is None:
            # The energy criterion, on the grid nodes these points use, by the amplitudes the run will carry: with the
            # wind's surface loss (and a wrapper's bubble absorption) on each surface bounce (sonar-emsw; before, by the
            # flat-surface amplitudes, which kept arrivals the wind then emptied and could drop ones it left strongest).
            floor, need, over = 10.0 ** (-self.arrival_floor_db / 20.0), 1, 0.0
            for a_iz, a_ir in {(int(a), int(b)) for a, b in zip(iz, ir)}:
                carried[(a_iz, a_ir)] = self._carried(arr, a_iz, a_ir, c_src, c_surface)
                mag = np.sort(carried[(a_iz, a_ir)][1] if self.rank_after_loss else np.abs(arr.amplitude[a_iz][a_ir]))[::-1]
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
                    warnings.warn(f"eigenray: arrivals were cut at the cap of {self.max_arrivals_cap} per point while more lie within "
                                  f"{self.arrival_floor_db:g} dB of the strongest: {100.0 * over:.1f} % of a point's arrival energy is left out. "
                                  "Raise `max_arrivals_cap`, or state `max_arrivals`", RuntimeWarning, stacklevel=3)
                self.truncation = {"arrivals": self.max_arrivals_cap, "dropped_energy": max(over, (self.truncation or {}).get("dropped_energy", 0.0))}
        self.arrivals_used = k
        out = EigenraySet(
            delay=np.zeros((s, k)), amplitude=np.zeros((s, k), dtype=complex),
            launch=np.zeros((s, k, 3)), arrival=np.zeros((s, k, 3)),
            n_surface=np.zeros((s, k), dtype=int), n_bottom=np.zeros((s, k), dtype=int),
            valid=np.zeros((s, k), dtype=bool), sound_speed=_kernel_speed(self, c_src), source_sound_speed=c_src)
        unit = np.divide(horiz, rng[:, None], out=np.tile([1.0, 0.0], (s, 1)), where=rng[:, None] > 0)
        if s > 0:
            if self.env.ssp_range is None:
                zp, cp = self.env.profile()
                c_pts = np.interp(points[:, 2], zp, cp)
            else:
                sr, sz, scm = self.env.section()
                jr = np.clip(np.searchsorted(sr, rng, side="right") - 1, 0, len(sr) - 2)
                wr = np.clip((rng - sr[jr]) / (sr[jr + 1] - sr[jr]), 0.0, 1.0)
                jz = np.clip(np.searchsorted(sz, points[:, 2], side="right") - 1, 0, len(sz) - 2)
                wz = np.clip((points[:, 2] - sz[jz]) / (sz[jz + 1] - sz[jz]), 0.0, 1.0)
                c0 = (1.0 - wz) * scm[jr, jz] + wz * scm[jr, jz + 1]
                c1 = (1.0 - wz) * scm[jr + 1, jz] + wz * scm[jr + 1, jz + 1]
                c_pts = (1.0 - wr) * c0 + wr * c1
        else:
            c_pts = np.empty(0, dtype=float)
        # One step a grid node, not a point (sonar-0kor): the points that share a node share its ranked arrivals; the
        # per-point delay correction and directions are the same element-wise operations as point by point, so the
        # result is the same bit for bit (tests/python/test_bellhop_reader_speed.py holds it against the loop before).
        node = iz.astype(np.int64) * len(self.ranges) + ir
        by_node = np.argsort(node, kind="stable")
        bounds = np.flatnonzero(np.diff(node[by_node])) + 1
        for g in np.split(by_node, bounds) if s > 0 else ():
            jz, jr = iz[g[0]], ir[g[0]]
            amp, mag = carried.get((int(jz), int(jr))) or self._carried(arr, jz, jr, c_src, c_surface)
            if len(amp) == 0:
                continue
            ranked = np.argsort(-mag)
            order = ranked[:k]
            if len(ranked) > k:
                self.dropped_energy = max(self.dropped_energy, float(np.sum(mag[ranked[k:]] ** 2) / max(np.sum(mag ** 2), 1e-300)))
            n = len(order)
            la, aa = arr.launch_angle[jz][jr][order], arr.arrival_angle[jz][jr][order]
            cos_la, sin_la, cos_aa, sin_aa = np.cos(la), np.sin(la), np.cos(aa), np.sin(aa)
            # First-order delay correction from the grid node to the actual point.
            dr = (rng[g] - self.ranges[jr])[:, None]
            dz = (points[g, 2] - self.depths[jz])[:, None]
            out.delay[g, :n] = arr.delay[jz][jr][order][None, :] + (dr * cos_aa[None, :] + dz * sin_aa[None, :]) / c_pts[g][:, None]
            out.amplitude[g, :n] = amp[order][None, :]
            out.launch[g, :n, :2] = cos_la[None, :, None] * unit[g][:, None, :]
            out.launch[g, :n, 2] = sin_la[None, :]
            out.arrival[g, :n, :2] = cos_aa[None, :, None] * unit[g][:, None, :]
            out.arrival[g, :n, 2] = sin_aa[None, :]
            out.n_surface[g, :n] = arr.n_surface[jz][jr][order][None, :]
            out.n_bottom[g, :n] = arr.n_bottom[jz][jr][order][None, :]
            out.valid[g, :n] = True
        _timer.stop("bellhop.eigenray_lookup", _t_lookup)
        return out
