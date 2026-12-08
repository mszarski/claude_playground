"""Reverberation by the scattering-function method (after SST; docs/PHYSICS_NOTES.md).

For long ranges, placing individual scatterers over kilometres of boundary is too
expensive. Instead the reverberation *intensity* is computed against time and arrival
direction, and a Gaussian time series with that structure is generated for the array:

1. The boundary is divided into range rings. For each ring the eigenray provider gives
   the one-way paths (delay, amplitude, grazing angle) from the sonar.
2. Every pair of outbound and return paths contributes power at time tau_out + tau_back:
   |a_out|^2 |a_back|^2 x scattering strength x ring area. Pairs add incoherently, as in
   SST. This is the reverberation power against time, per unit azimuth.
3. For each azimuth sector an independent complex Gaussian sequence with that
   time-varying variance is drawn: one random "cell" per time sample and direction.
4. Each hydrophone receives every sector's sequence with its plane-wave lead for that
   direction (an exact delay, applied in frequency), and the result is convolved with the
   transmitted pulse.

The output is raw (uncompressed) reverberation, complex baseband or real passband to
match the record, added to the record, so it goes through pulse compression and
beamforming like any echo and keeps the right coherence across the array.

Only paths travelling towards the boundary count as incident (a receiver placed on a
Bellhop boundary also sees the reflected arrival; Lambert's law is defined on the incident
intensity).

What the default (`geometry="monostatic"`) models: one provider call from the array centre
serves both legs (the transmitter is taken to be at the array centre and to move with it);
the transmit pattern and the pattern of the first receive element weight each azimuth
sector and each path, at the path's own elevation at the sonar (its launch direction, not
its grazing angle at the boundary); each sector is shifted by the Doppler of the receive
platform's horizontal velocity towards the sector's azimuth, two-way, as if every path
were horizontal (no elevation factor, no vertical velocity), each frequency f of the
sector shifted by its own 2 (v . u) f / c, a time scaling of the sector's pulse
(`doppler="per_frequency"`, the default since 2026-11-27, `scaled_pulse`; TR 0702 eqs.
(63)-(64)). Before, the whole sector was shifted by one 2 (v . u) fc / c at the record's
centre frequency, right at fc only (on a wide pulse the band's edges were off by
(f - fc) / fc of the shift); `doppler="centre"` keeps that law to reproduce earlier
records exactly. The arrival elevation is
ignored when steering to the hydrophones (fine at the low grazing angles of long ranges);
the boundary is flat and uniform.

`geometry="bistatic"` (reverb_bistatic.py) lifts those: separate transmitter and receiver
positions and velocities, the scattering strength at the true grazing angles and bistatic
azimuth, the Doppler of each platform along its own ray, the arrival elevation in the
steering, and a boundary strength that may vary over the boundary. The generator then
works on components (azimuth sector x elevation bin x bin of total Doppler shift), each
with its own direction and Doppler shift, instead of horizontal azimuth sectors.

`statistics={"model": "k", "shape": nu}` makes the reverberation K-distributed: the power of
each resolution cell (a cell of time and azimuth) is multiplied by a gamma variate of unit
mean and shape nu before the Gaussian speckle is drawn, so the mean power is unchanged.
`{"model": "k", "scatterers_per_m2": N}` (or `patches_per_m2`) gives each cell its own shape
instead, N x cell area / 2 (or N x cell area), after Abraham and Lyons (2002) eqs. (15) and
(19); the cell area grows with range (`k_cell_area`). The texture is drawn here, in Python,
and multiplies the deviates handed to the C++ generator, so both engines and both backends
(host and CUDA) apply the same texture.

Limits that remain: the boundary is flat and the medium horizontally stratified; eigenray
pairs add incoherently; there is no range walk within a ping; each ping draws new noise,
so this method cannot support synthetic aperture processing; the point-scatterer method
(scene.seafloor_patch) is the one for imaging modes.

Steps 3 and 4 (the generation of the time series, most of the cost) also exist in C++
(libs/sim/src/reverb.cpp, with a CUDA backend for the sum over sectors), which is used by
default; `engine="numpy"` or GPUSONAR_SIM_ENGINE=numpy selects the NumPy code in this file
(sim/engine.py). Random numbers come from the caller's NumPy generator on both engines,
in the same order, so a seed gives the same reverberation whichever engine runs: the C++
result differs from the NumPy one only by single-precision rounding.
"""

from __future__ import annotations

import numpy as np

import warnings

from .. import _gpusonar as core
from . import engine as _engine
from . import parallel_normal, reverb_bistatic, reverb_relief
from . import stage_timer as _timer
from .bathymetry import make_bathymetry
from .propagation import EigenrayProvider


def baseband_pulse(waveform, sample_rate: float, center_frequency: float) -> np.ndarray:
    """The transmitted pulse as complex baseband samples (unit amplitude)."""
    if waveform.type == core.WaveformType.Arbitrary:
        # A sampled pulse: the envelope of the record's replica, resampled (sim/waveform.py).
        from .waveform import SampledWaveform
        return SampledWaveform.from_record(waveform).baseband(sample_rate, center_frequency)
    n = int(np.floor(waveform.duration * sample_rate)) + 1
    u = np.arange(n) / sample_rate
    t, f0, f1 = waveform.duration, waveform.f_start, waveform.f_stop
    alpha = waveform.window_alpha
    x = u / t
    env = np.ones(n)
    if alpha > 0:
        edge = 0.5 * alpha
        env = np.where(x < edge, 0.5 * (1 - np.cos(np.pi * x / edge)),
                       np.where(x > 1 - edge, 0.5 * (1 - np.cos(np.pi * (1 - x) / edge)), 1.0))
    if waveform.type == core.WaveformType.Cw:
        phase = f0 * u
    elif waveform.type == core.WaveformType.Lfm:
        phase = (f0 + 0.5 * (f1 - f0) / t * u) * u
    elif waveform.type == core.WaveformType.Hfm:
        k = (1.0 / f1 - 1.0 / f0) / t
        xk = k * f0 * u
        phase = np.where(np.abs(xk) < 1e-12, f0 * u * (1.0 - 0.5 * xk), np.log1p(xk) / k)
    elif waveform.type == core.WaveformType.Gaussian:
        sigma = np.sqrt(2 * np.log(2)) / (np.pi * (f1 - f0))
        env = np.exp(-0.5 * ((u - 0.5 * t) / sigma) ** 2)
        phase = 0.5 * (f0 + f1) * (u - 0.5 * t)
    else:
        raise ValueError("unsupported waveform for reverberation synthesis")
    return env * np.exp(2j * np.pi * (phase - center_frequency * u))


def _incident_pairs(a2: np.ndarray):
    """(i, j, rings) for each pair of arrival slots in the order of the double loop over them, with the rings where
    both slots carry incident power (a2 > 0). A ring where either is zero adds nothing (its power is 0, or not a
    number, and `p > 0` drops it); leaving it out changes no sum: the rings kept are added in the same order, each
    value from the same element-wise operations (sonar-0kor; tests/python/test_reverb_setup_speed.py holds it bit
    for bit against the loop over every ring)."""
    lit = a2 > 0.0                                          # [rings, k]
    used = [i for i in range(a2.shape[1]) if lit[:, i].any()]
    for i in used:
        for j in used:
            r = np.flatnonzero(lit[:, i] & lit[:, j])
            if len(r):
                yield i, j, r


def reverberation_power(provider: EigenrayProvider, source, boundary_z: float, times: np.ndarray,
                        mu_db: float, absorption_db_per_m: float = 0.0, max_range: float | None = None,
                        ring_width: float | None = None, min_range: float = 0.0,
                        strength=None, pattern=None) -> np.ndarray:
    """Reverberation power per radian of azimuth in each time bin, for unit source
    amplitude at 1 m, from a flat boundary at depth `boundary_z`.

    With `pattern` = (azimuths [M], transmit_gain, receive_gain), each a function of unit
    direction vectors [..., 3] in the world frame returning a power gain, the result is
    [M, n_time]: the power per radian arriving from each azimuth, weighted by the two beam
    patterns along each path's own elevation.

    The scattering strength is Lambert's law with parameter `mu_db`, or `strength`: a
    function of the incident and scattered grazing angles (radians) returning the linear
    scattering strength per unit area.

    `times` are the centres of uniform time bins (two-way time after transmit).
    """
    source = np.asarray(source, dtype=float)
    dt = times[1] - times[0]
    c = provider.sound_speed
    r_max = max_range or 0.5 * c * (times[-1] + dt)
    dr = ring_width or 0.25 * c * dt                       # two rings per time bin at grazing incidence
    rings = np.arange(min_range + 0.5 * dr, r_max, dr)
    power = np.zeros(len(times))
    if len(rings) == 0:
        return power
    pts = np.column_stack([source[0] + rings, np.full_like(rings, source[1]), np.full_like(rings, boundary_z)])
    _t = _timer.start()
    es = provider.eigenrays(source, pts)
    _timer.stop("power.eigenrays", _t)
    if strength is None:
        mu = 10.0 ** (mu_db / 10.0)
        strength = lambda g_in, g_out: mu * np.sin(g_in) * np.sin(g_out)     # noqa: E731
    side = 1.0 if boundary_z >= source[2] else -1.0        # incident paths travel towards the boundary
    incident = es.valid & (es.arrival[:, :, 2] * side > 0.0)
    graze = np.arcsin(np.clip(np.abs(es.arrival[:, :, 2]), 0.0, 1.0))   # grazing angle at the boundary
    a2 = np.where(incident, np.abs(es.amplitude) ** 2, 0.0)
    k = es.delay.shape[1]
    area = rings * dr                                      # ring area per radian of azimuth
    if pattern is not None:
        _t = _timer.start()
        azimuths, tx_gain, rx_gain = pattern
        ca, sa = np.cos(azimuths)[:, None, None], np.sin(azimuths)[:, None, None]
        lx, ly, lz = es.launch[None, :, :, 0], es.launch[None, :, :, 1], es.launch[None, :, :, 2]
        # Each path leaves (and, by reciprocity, returns) along its launch direction,
        # turned to the sector's azimuth.
        d = np.stack([lx * ca - ly * sa, lx * sa + ly * ca, np.broadcast_to(lz, (len(azimuths),) + lz.shape[1:])], axis=-1)
        w_tx, w_rx = tx_gain(d), rx_gain(d)                # [M, rings, k]
        _timer.stop("power.beam_patterns", _t)
        _t = _timer.start()
        out = np.zeros((len(azimuths), len(times)))
        cols = np.arange(len(azimuths))[:, None]
        for i, j, r in _incident_pairs(a2):
            t = es.delay[r, i] + es.delay[r, j]
            p = a2[r, i] * a2[r, j] * strength(graze[r, i], graze[r, j]) * area[r]
            if absorption_db_per_m:
                p = p * 10.0 ** (-absorption_db_per_m * c * t / 10.0)
            idx = np.rint((t - times[0]) / dt).astype(int)
            ok = (idx >= 0) & (idx < len(times)) & (p > 0)
            if not ok.any():
                continue
            np.add.at(out, (cols, idx[ok][None, :]), p[ok][None, :] * w_tx[:, r[ok], i] * w_rx[:, r[ok], j])
        _timer.stop("power.pairs", _t)
        return out
    _t = _timer.start()
    for i, j, r in _incident_pairs(a2):
        t = es.delay[r, i] + es.delay[r, j]
        p = a2[r, i] * a2[r, j] * strength(graze[r, i], graze[r, j]) * area[r]
        if absorption_db_per_m:
            p = p * 10.0 ** (-absorption_db_per_m * c * t / 10.0)
        idx = np.rint((t - times[0]) / dt).astype(int)
        ok = (idx >= 0) & (idx < len(times)) & (p > 0)
        np.add.at(power, idx[ok], p[ok])
    _timer.stop("power.pairs", _t)
    return power


def volume_layer_strength(sv_db: float, thickness: float):
    """A volume-scattering layer as SST treats it (TR 0702 Sec. 6.5): collapsed onto a sheet at
    its centre depth. The sheet's scattering strength per unit area is the volume scattering
    strength (per m, `sv_db` in dB re 1/m) times the layer's thickness, whatever the angles."""
    areal = 10.0 ** (float(sv_db) / 10.0) * float(thickness)
    return lambda g_in, g_out: np.full(np.broadcast(np.asarray(g_in), np.asarray(g_out)).shape, areal)


def chapman_harris_strength(wind_speed: float, frequency: float, bistatic_rule: str = "geometric_mean"):
    """Sea-surface scattering strength function for `reverberation_power`. Chapman-Harris is
    a backscattering fit; for a path pair with different grazing angles it is the geometric mean
    of the two strengths (TR 0702 Sec. 6.4.2; since A3), or with `bistatic_rule="mean_angle"` the
    law at their mean angle (before A3): `surface.bistatic_strength`."""
    from .. import acoustics
    from .surface import bistatic_strength
    return bistatic_strength(lambda g: acoustics.chapman_harris_db(g, wind_speed, frequency), bistatic_rule)


def element_power_pattern(element, rotation: np.ndarray, frequency_ratio: float = 1.0):
    """Power gain of a record's element (or transmitter) towards world directions [..., 3]:
    the same separable sinc model as the simulator and the kernel (core/directivity.hpp).
    Returns None for an omnidirectional element."""
    bw_az, bw_el = float(element.beamwidth_az), float(element.beamwidth_el)
    if not (np.isfinite(bw_az) or np.isfinite(bw_el)):
        return None
    b = rotation @ np.asarray(element.boresight, dtype=float)
    b /= np.linalg.norm(b)
    ref = rotation @ np.array([0.0, 0.0, 1.0])
    if abs(ref @ b) > 0.999:
        ref = rotation @ np.array([1.0, 0.0, 0.0])
        az = ref - b * (ref @ b)
        az /= np.linalg.norm(az)
        el = np.cross(b, az)
    else:
        el = ref - b * (ref @ b)
        el /= np.linalg.norm(el)
        az = np.cross(el, b)

    def gain(d):
        front = d @ b
        g = np.ones(d.shape[:-1])
        if np.isfinite(bw_az):
            g = g * np.sinc(0.886 * frequency_ratio * (d @ az) / bw_az)
        if np.isfinite(bw_el):
            g = g * np.sinc(0.886 * frequency_ratio * (d @ el) / bw_el)
        return np.where(front > 0.0, g * g, 0.0)

    return gain


def tx_power_pattern(record, rotation: np.ndarray, frequency_ratio: float = 1.0):
    """`element_power_pattern` of a record's transmitter, or, for a ping of a STEERED transmit line
    (gpusonar/transmit_beams.py), the line's cone about its axis (core/directivity.hpp `line_directivity`)."""
    from ..transmit_beams import line_pattern, transmit_line_of
    axis = transmit_line_of(record)
    if axis is None:
        return element_power_pattern(record.geometry.tx, rotation, frequency_ratio)
    tx = record.geometry.tx
    b = rotation @ np.asarray(tx.boresight, dtype=float)
    a = rotation @ np.asarray(axis, dtype=float)
    bw_az, bw_el = float(tx.beamwidth_az), float(tx.beamwidth_el)
    return lambda d: line_pattern(d, b, a, bw_az, bw_el, frequency_ratio) ** 2


def _pattern_key(element):
    """What distinguishes one element's beam pattern from another's."""
    widths = tuple(None if not np.isfinite(w) else round(float(w), 9) for w in (element.beamwidth_az, element.beamwidth_el))
    return (tuple(round(float(v), 9) for v in element.boresight) if any(w is not None for w in widths) else None, widths)


def default_azimuth_count(positions: np.ndarray, wavelength: float) -> int:
    """Two sectors per beamwidth (lambda / extent) of the array, and at least 72."""
    extent = np.linalg.norm(positions.max(axis=0) - positions.min(axis=0))
    return int(max(72, np.ceil(4.0 * np.pi * extent / wavelength)))


# Random numbers handed to the C++ generator in one call, bytes (a run of sectors).
SECTOR_RUN_BYTES = 64 << 20

# The C++ generator has two formulations of the same sums: one transform per sector on the
# CPU threads (the host backend), and whole runs of sectors at once (what the CUDA backend
# runs: libs/sim/include/sonar/sim/reverb_batched.hpp). True runs the second on the host as
# well, which is how it is tested without a device; it is not faster there.
BATCHED_ON_HOST = False

# Draw the C++ generator's normal deviates on several threads (sim/parallel_normal.py). The
# numbers and the generator's state are NumPy's own either way; False is the plain call.
PARALLEL_DRAWS = True


# The Doppler of a sector (or component): "per_frequency" (the default since 2026-11-27), the row's
# pulse time-scaled by Gamma = 1 + doppler / fc as well as shifted, so that every frequency f moves
# by doppler f / fc; "centre", one frequency shift of the whole row at the record's centre
# frequency (the law before, wrong away from fc; kept to reproduce earlier records exactly).
DOPPLER_LAWS = ("centre", "per_frequency")
DEFAULT_DOPPLER = "per_frequency"
# Half the taps of the interpolation that time-scales the pulse (libs/sim reverb_kernel.hpp
# kReverbScaleHalf): a Blackman-windowed sinc of 2 x 8 taps.
SCALE_HALF_TAPS = 8


def scaled_pulse(pulse: np.ndarray, n_low: int, doppler: float, fc: float, fs_low: float) -> np.ndarray:
    """The pulse of a row whose Doppler is `doppler` (Hz at `fc`), per frequency: n_low samples of
    q(s) = p(Gamma s) exp(2 pi i doppler s / fs_low),  Gamma = 1 + doppler / fc,
    s the signed sample (k, or k - n_low past the middle: the pulse is periodic in n_low as its
    transform is). Its spectrum is P((f - doppler) / Gamma) / Gamma, so the baseband frequency f_b of
    the pulse (passband fc + f_b) comes out at Gamma f_b + doppler (passband Gamma (fc + f_b)):
    each frequency shifted by its own doppler (fc + f_b) / fc. The echo of a still scatterer seen
    from a moving platform is the pulse time-scaled by Gamma (TR 0702 eqs. (63)-(64)); the
    scatterers' delays are not moved (no range walk, as before). p(Gamma s) is the pulse's own
    samples interpolated by a Blackman-windowed sinc of 2 SCALE_HALF_TAPS taps (ours). The scaled
    pulse carries 1 / Gamma of the energy (0.01 dB at 4 m/s, two-way). Mirrors
    libs/sim reverb_kernel.hpp reverb_scaled_pulse."""
    p = np.asarray(pulse, dtype=complex)[:n_low]
    n_taps = len(p)
    eta = 1.0 + doppler / fc
    h = SCALE_HALF_TAPS
    k = np.arange(n_low)
    s = np.where(2 * k <= n_low, k, k - n_low)
    x = eta * s
    j0 = np.floor(x)
    first = j0.astype(np.int64) - h + 1                      # the taps are first .. first + 2h - 1
    m = np.mod(first, n_low)
    lit = (m < n_taps) | (m + 2 * h - 1 >= n_low)            # some tap on the pulse
    fr, first, m = (x - j0)[lit], first[lit], m[lit]
    sp = np.sin(np.pi * fr)
    acc = np.zeros(len(fr), dtype=complex)
    for t in range(2 * h):
        i = t - h + 1
        d = fr - i
        sinc = np.where(d == 0.0, 1.0, (sp if i % 2 == 0 else -sp) / (np.pi * np.where(d == 0.0, 1.0, d)))
        a = np.pi * d / h
        window = 0.42 + 0.5 * np.cos(a) + 0.08 * np.cos(2.0 * a)
        idx = np.mod(m + t, n_low)
        acc += np.where(idx < n_taps, sinc * window * p[np.minimum(idx, n_taps - 1)], 0.0)
    out = np.zeros(n_low, dtype=complex)
    out[lit] = acc * np.exp(2j * np.pi * doppler * s[lit] / fs_low)
    return out


def check_doppler(doppler) -> str:
    """A reverberation item's `doppler`: None or one of DOPPLER_LAWS."""
    law = DEFAULT_DOPPLER if doppler is None else str(doppler)
    if law not in DOPPLER_LAWS:
        raise ValueError(f"reverberation doppler: unknown law {doppler!r}; use one of {', '.join(DOPPLER_LAWS)}")
    return law


def cpp_has_per_frequency() -> bool:
    """True when the built extension's generator takes the per-frequency Doppler."""
    return bool(getattr(core, "SIM_REVERB_PER_FREQUENCY", False))


def taper_pulse(pulse: np.ndarray, n: int) -> np.ndarray:
    """The pulse with its spectrum rolled off to zero at the Nyquist frequency: unchanged
    below half of it, a raised cosine from there up. Returned as `n` samples of one period
    (what precedes the pulse's first sample is at the end), so that its transform over `n`
    points is the tapered spectrum exactly."""
    if len(pulse) > n:
        return pulse
    f = np.abs(np.fft.fftfreq(n))                                  # cycles per sample, 0 .. 0.5
    window = np.where(f <= 0.25, 1.0, 0.5 * (1.0 + np.cos(np.pi * (f - 0.25) / 0.25)))
    return np.fft.ifft(np.fft.fft(pulse, n) * window)


class CellTexture:
    """The texture of K-distributed reverberation: a gamma variate of unit mean and shape
    `shape` for each resolution cell, as the factor on the amplitude (its square root) of
    one row's sequence at the reduced rate.

    A cell is `cell_samples` samples long and covers the rows of one group (`group_of_row`:
    the sectors, or the components, that lie in one azimuth cell). The variates come from a
    generator of their own, seeded by one draw from the caller's, so both engines consume
    the caller's generator alike. Rows must be asked for in increasing order of group.

    Intensity = texture x exponential speckle has mean 1 x the cell's power, and
    E{I^2} / E{I}^2 = 2 (1 + 1 / shape): the K distribution's value, 2 (Rayleigh) as
    shape -> infinity. This `shape` is alpha of Abraham and Lyons (2002), eqs. (7), (12)
    and (28) (tests/python/test_reverb_statistics.py::test_our_shape_is_the_papers_alpha).

    `shape` is one number for every cell, or an array with one per cell in time (the same
    for every group): then an infinite entry is a texture of exactly 1 (no boundary in that
    cell). `start_time` and `rate` (the two-way time of the first sample and the rate of the
    samples) are kept for reference only.
    """

    def __init__(self, rng, shape, n_low: int, cell_samples: int, group_of_row, start_time=None, rate=None):
        self.n_low, self.cell = int(n_low), max(int(cell_samples), 1)
        if np.ndim(shape) == 0:
            if not shape > 0.0:
                raise ValueError("K-distributed reverberation needs a positive shape")
            shape = float(shape)
        else:
            shape = np.asarray(shape, dtype=float)
            if shape.shape != (-(-self.n_low // self.cell),):
                raise ValueError(f"a shape per cell needs {-(-self.n_low // self.cell)} cells, not {shape.shape}")
            if not np.all(shape > 0.0):
                raise ValueError("K-distributed reverberation needs a positive shape in every cell")
        self.rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        self.shape = shape
        self.group_of_row = np.asarray(group_of_row)
        self.group, self.row = None, None
        self.start_time, self.rate = start_time, rate

    def __call__(self, row: int) -> np.ndarray:
        group = int(self.group_of_row[row])
        if group != self.group:
            n_cells = -(-self.n_low // self.cell)
            if isinstance(self.shape, float):
                tau = self.rng.gamma(self.shape, 1.0 / self.shape, n_cells)
            else:
                # One draw per cell, in order, at that cell's shape (NumPy's gamma is stable for
                # shapes from far below 1 to 1e12 and more); a cell of infinite shape draws at
                # shape 1, so the count of draws does not depend on the shapes, and is set to 1.
                finite = np.isfinite(self.shape)
                a = np.where(finite, self.shape, 1.0)
                tau = np.where(finite, self.rng.gamma(a, 1.0 / a), 1.0)
            self.row = np.sqrt(np.repeat(tau, self.cell)[:self.n_low])
            self.group = group
        return self.row


# SplitMix64 constants for deterministic world-frame lattice hashing (shared idiom with timespread.py; ours).
_SM64_M1 = np.uint64(0x9E3779B97F4A7C15)
_SM64_M2 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_M3 = np.uint64(0x94D049BB133111EB)
_SM64_TAG = np.uint64(0x4B5F544558545552)
# Lattice spacing ratio L_corr / h where normalized cubic B-spline autocorrelation drops to exp(-1) (~0.368).
_BSPLINE_CORR_SCALE = 1.22
_GAMMA_LUT_MIN = -8.5
_GAMMA_LUT_MAX = 8.5
_GAMMA_LUT_SIZE = 4097
_GAMMA_SQRT_LUT_CACHE: dict[float, np.ndarray] = {}


def _sm64_mix(x: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 finaliser."""
    with np.errstate(over="ignore"):
        x = (x + _SM64_M1).astype(np.uint64)
        x = (x ^ (x >> np.uint64(30))) * _SM64_M2
        x = (x ^ (x >> np.uint64(27))) * _SM64_M3
        return x ^ (x >> np.uint64(31))


def _lattice_normals(seed: int, i_idx: np.ndarray, j_idx: np.ndarray, k_time: int | None = None) -> np.ndarray:
    """Deterministic i.i.d. N(0, 1) variates for integer lattice coordinates (i_idx, j_idx[, k_time])."""
    with np.errstate(over="ignore"):
        base = _sm64_mix(np.uint64(int(seed) & ((1 << 64) - 1)) ^ _SM64_TAG)
        if k_time is not None:
            base = _sm64_mix(base ^ (np.int64(k_time).astype(np.uint64) * _SM64_M3))
        ki = _sm64_mix(base ^ (i_idx.astype(np.int64).astype(np.uint64) * _SM64_M1))
        key = _sm64_mix(ki ^ (j_idx.astype(np.int64).astype(np.uint64) * _SM64_M2))
        h1 = _sm64_mix(key ^ _SM64_M1)
        h2 = _sm64_mix(key ^ _SM64_M2)
    u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def _bspline_unit_weights(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalized 4-tap cubic B-spline weights (w_{-1}, w_0, w_1, w_2) with sum_m w_m(f)^2 == 1 everywhere."""
    f2 = f * f
    f3 = f2 * f
    omf = 1.0 - f
    w0 = omf * omf * omf
    w1 = 3.0 * f3 - 6.0 * f2 + 4.0
    w2 = -3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0
    w3 = f3
    inv = 1.0 / np.sqrt(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3)
    return w0 * inv, w1 * inv, w2 * inv, w3 * inv


def _gamma_sqrt_lut(shape: float) -> np.ndarray:
    """Cached uniform-grid table of sqrt(F_{Gamma(nu, 1/nu)}^{-1}(Phi(g))) over [_GAMMA_LUT_MIN, _GAMMA_LUT_MAX]."""
    key = round(float(shape), 12)
    lut = _GAMMA_SQRT_LUT_CACHE.get(key)
    if lut is None:
        from scipy.special import gammainccinv, gammaincinv, ndtr
        g = np.linspace(_GAMMA_LUT_MIN, _GAMMA_LUT_MAX, _GAMMA_LUT_SIZE)
        # Use complementary gammainccinv(nu, ndtr(-g)) for g > 0 so extreme upper tails keep full float64 precision:
        x = np.where(g <= 0.0, gammaincinv(key, ndtr(g)), gammainccinv(key, ndtr(-g)))
        lut = np.sqrt(np.maximum(x / key, 0.0))
        if len(_GAMMA_SQRT_LUT_CACHE) > 64:
            _GAMMA_SQRT_LUT_CACHE.clear()
        _GAMMA_SQRT_LUT_CACHE[key] = lut
    return lut


def _map_normal_to_sqrt_gamma(g: np.ndarray, shape) -> np.ndarray:
    """Map exact N(0, 1) variates `g` to sqrt(tau) with tau ~ Gamma(shape, 1 / shape) (unit mean)."""
    if np.ndim(shape) == 0:
        nu = float(shape)
        if not np.isfinite(nu) or nu >= 1.0e7:
            return np.ones_like(g, dtype=np.float64)
        lut = _gamma_sqrt_lut(nu)
        inv_dg = (_GAMMA_LUT_SIZE - 1) / (_GAMMA_LUT_MAX - _GAMMA_LUT_MIN)
        pos = (g - _GAMMA_LUT_MIN) * inv_dg
        clamped = np.clip(pos, 0.0, float(_GAMMA_LUT_SIZE - 1) - 1.0e-9)
        i0 = clamped.astype(np.int64)
        frac = clamped - i0
        out = (1.0 - frac) * lut[i0] + frac * lut[i0 + 1]
        if np.any(g > _GAMMA_LUT_MAX):
            # Exact asymptotic tail: Phi(-g) ~ exp(-g^2/2)/(sqrt(2 pi) g), Gamma(nu, 1/nu) -> sqrt(tau) ~ g / sqrt(2 nu)
            out = np.where(g > _GAMMA_LUT_MAX, g / np.sqrt(2.0 * nu), out)
        return out
    from scipy.special import gammainccinv, gammaincinv, ndtr
    nu_arr = np.broadcast_to(np.asarray(shape, dtype=np.float64), g.shape)
    finite = np.isfinite(nu_arr) & (nu_arr < 1.0e7)
    safe_nu = np.where(finite, nu_arr, 1.0)
    x = np.where(g <= 0.0, gammaincinv(safe_nu, ndtr(g)), gammainccinv(safe_nu, ndtr(-g)))
    return np.where(finite, np.sqrt(np.maximum(x / safe_nu, 0.0)), 1.0)


def parse_correlation_length_m(value) -> tuple[float, float] | None:
    """Validate `correlation_length_m` (None, positive scalar L, or [Lx, Ly]) -> (Lx, Ly) in metres or None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"correlation_length_m must be a positive number or [Lx, Ly], got {value!r}")
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != 2:
            raise ValueError(f"correlation_length_m sequence must have length 2 ([Lx, Ly]), got {value!r}")
        lx, ly = float(value[0]), float(value[1])
    else:
        lx = ly = float(value)
    if not (np.isfinite(lx) and np.isfinite(ly) and lx > 0.0 and ly > 0.0):
        raise ValueError(f"correlation_length_m must be positive and finite, got {value!r}")
    return lx, ly


def parse_decorrelation_time_s(value) -> float | None:
    """Validate `decorrelation_time_s` (None or +inf for static seabed, or finite > 0 s) -> float seconds or None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"decorrelation_time_s must be a positive number, inf, or None; got {value!r}")
    t = float(value)
    if np.isnan(t) or t <= 0.0:
        raise ValueError(f"decorrelation_time_s must be positive (or None / inf for static); got {value!r}")
    return None if np.isinf(t) else t


def default_correlation_length_m(*, sound_speed: float, center_frequency: float, bandwidth: float,
                                 positions: np.ndarray, mid_range_m: float, dphi: float,
                                 boundary: str | None = None) -> tuple[float, float]:
    """Default world-frame patch correlation scale (Lx, Ly) when `k_shape` is set without `correlation_length_m`:
    at least the physical boundary scale (5 m seabed / volume, 15 m sea-surface swell; ours) and at least twice the
    mid-window beam-range resolution cell max(Delta R, R_mid * Delta_theta) so sub-cell scatterer summation does not
    wash out the K-distribution shape nu by the central limit theorem (Abraham and Lyons 2002)."""
    base = 15.0 if boundary == "surface" else 5.0
    delta_r = 0.5 * float(sound_speed) / max(float(bandwidth), 1.0e-3)
    extent = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
    beam_az = (float(sound_speed) / max(float(center_frequency), 1.0)) / extent if extent > 0.0 else float(dphi)
    cross_r = max(float(mid_range_m), 1.0) * min(beam_az, 2.0 * np.pi)
    scale = max(base, 2.0 * max(delta_r, cross_r))
    return scale, scale


class WorldTexture:
    """World-frame (horizontal x, y in metres) spatially correlated and optionally temporally decorrelating
    K-distribution Gamma texture sqrt(tau(x, y, t)), with exact marginal tau ~ Gamma(shape, 1 / shape) of unit mean:

    - Compound product representation (Ward, Tough and Watts 2006 Ch. 5, via secondary; Abraham and Lyons 2002
      eqs. 7, 15, 19, confirmed): complex reverberation z = sqrt(tau) * g preserves E[|z|^2] = E[|g|^2] (0.00 dB bias)
      and yields post-beamforming intensity moment E[I^2] / E[I]^2 = 2 (1 + 1 / nu) when patch correlation length
      L_corr covers the resolution cell.
    - World-frame normalized cubic B-spline lattice on SplitMix64 Box-Muller standard normals (ours): Var(G(x, y, t)) == 1
      identically at every continuous (x, y, t), mapped via exact probability integral transform Phi(G) -> Gamma quantile.
      Static boundaries (`decorrelation_time_s=None` / `inf`) depend only on world (x, y) and `world_seed`, keeping seabed
      clutter patches pinned to the ocean floor from ping to ping as ownship moves; finite `decorrelation_time_s` evolves
      smoothly with `scenario_time`.
    """

    MAX_DENSE_LATTICE_NODES = 1_000_000

    def __init__(self, world_seed: int, shape, correlation_length_m, decorrelation_time_s: float | None = None,
                 scenario_time: float = 0.0, *, drift_velocity=(0.0, 0.0), centre=None, azimuths=None,
                 sector_of_row=None, start_time: float = 0.0, rate: float = 1.0, n_low: int = 0,
                 sound_speed: float = 1500.0, height: float = 0.0, cell_samples: int = 1):
        self.world_seed = int(world_seed)
        lx, ly = parse_correlation_length_m(correlation_length_m)
        self.correlation_length_m = (lx, ly)
        self.hx = lx / _BSPLINE_CORR_SCALE
        self.hy = ly / _BSPLINE_CORR_SCALE
        self.decorrelation_time_s = parse_decorrelation_time_s(decorrelation_time_s)
        self.ht = None if self.decorrelation_time_s is None else self.decorrelation_time_s / _BSPLINE_CORR_SCALE
        self.scenario_time = float(scenario_time)
        dv = np.asarray(drift_velocity if drift_velocity is not None else (0.0, 0.0), dtype=np.float64)
        self.drift_xy = (float(dv[0]), float(dv[1]))

        if np.ndim(shape) == 0:
            if not float(shape) > 0.0 or np.isnan(float(shape)):
                raise ValueError("K-distributed reverberation needs a positive shape")
            self.shape = float(shape)
        else:
            arr = np.asarray(shape, dtype=np.float64)
            if not np.all(arr > 0.0) or np.any(np.isnan(arr)):
                raise ValueError("K-distributed reverberation needs a positive shape in every cell")
            self.shape = arr

        self.n_low = int(n_low)
        self.start_time = float(start_time)
        self.rate = float(rate)
        self.cell = max(int(cell_samples), 1)
        self._sector_of_row = None if sector_of_row is None else np.asarray(sector_of_row, dtype=np.int64)
        self._sector_cache: dict[int, np.ndarray] = {}
        self._g_knots: np.ndarray | None = None
        self._knot_stride: int = 1

        if self.n_low > 0 and azimuths is not None and centre is not None:
            self._prepare_ping_grid(np.asarray(centre, dtype=np.float64), np.asarray(azimuths, dtype=np.float64),
                                    float(sound_speed), float(height))

    def _time_weighted_lattice_2d(self, i_vals: np.ndarray, j_vals: np.ndarray) -> np.ndarray:
        """Evaluate i.i.d. N(0, 1) lattice values at `self.scenario_time` over (i_vals, j_vals)."""
        if self.ht is None:
            return _lattice_normals(self.world_seed, i_vals, j_vals, None)
        wt = self.scenario_time / self.ht
        k0 = int(np.floor(wt))
        ft = np.asarray(wt - k0, dtype=np.float64)
        tw = _bspline_unit_weights(ft)
        acc = np.zeros(np.broadcast_shapes(i_vals.shape, j_vals.shape), dtype=np.float64)
        for c_off, wc in enumerate(tw, start=-1):
            if wc != 0.0:
                acc += float(wc) * _lattice_normals(self.world_seed, i_vals, j_vals, k0 + c_off)
        return acc

    def gaussian_xy(self, x, y) -> np.ndarray:
        """Evaluate the exact-marginal N(0, 1) correlated Gaussian field G(x, y, t) at world (x, y) [m]."""
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        orig_shape = xa.shape
        if xa.size == 0:
            return np.empty(orig_shape, dtype=np.float64)
        xf = xa.ravel() - self.drift_xy[0] * self.scenario_time
        yf = ya.ravel() - self.drift_xy[1] * self.scenario_time
        u = xf / self.hx
        v = yf / self.hy
        i0 = np.floor(u).astype(np.int64)
        j0 = np.floor(v).astype(np.int64)
        wx = _bspline_unit_weights(u - i0)
        wy = _bspline_unit_weights(v - j0)

        i_min, i_max = int(i0.min()) - 1, int(i0.max()) + 2
        j_min, j_max = int(j0.min()) - 1, int(j0.max()) + 2
        ni = i_max - i_min + 1
        nj = j_max - j_min + 1

        out = np.zeros(xf.size, dtype=np.float64)
        if ni > 0 and nj > 0 and ni * nj <= self.MAX_DENSE_LATTICE_NODES:
            ii = np.arange(i_min, i_max + 1, dtype=np.int64)[:, None]
            jj = np.arange(j_min, j_max + 1, dtype=np.int64)[None, :]
            slab = self._time_weighted_lattice_2d(ii, jj)
            li = i0 - 1 - i_min
            lj = j0 - 1 - j_min
            for a_idx, wa in enumerate(wx):
                ia = li + a_idx  # offsets -1, 0, 1, 2 map to 0, 1, 2, 3 above i0 - 1 - i_min
                row_sum = (wy[0] * slab[ia, lj]
                           + wy[1] * slab[ia, lj + 1]
                           + wy[2] * slab[ia, lj + 2]
                           + wy[3] * slab[ia, lj + 3])
                out += wa * row_sum
        else:
            for a_off, wa in enumerate(wx, start=-1):
                ia = i0 + a_off
                row_sum = np.zeros(xf.size, dtype=np.float64)
                for b_off, wb in enumerate(wy, start=-1):
                    row_sum += wb * self._time_weighted_lattice_2d(ia, j0 + b_off)
                out += wa * row_sum
        return out.reshape(orig_shape)

    def evaluate_xy(self, x, y, shape=None) -> np.ndarray:
        """Evaluate sqrt(tau(x, y, t)) at world coordinates (x, y) [m]."""
        g = self.gaussian_xy(x, y)
        return _map_normal_to_sqrt_gamma(g, self.shape if shape is None else shape)

    def _prepare_ping_grid(self, centre: np.ndarray, azimuths: np.ndarray, sound_speed: float, height: float) -> None:
        dr_sample = 0.5 * sound_speed / max(self.rate, 1.0e-9)
        l_min = min(self.correlation_length_m)
        stride = max(1, int(np.floor(0.06 * l_min / max(dr_sample, 1.0e-9))))
        knot_idx = np.arange(0, self.n_low, stride, dtype=np.int64)
        if knot_idx[-1] != self.n_low - 1:
            knot_idx = np.append(knot_idx, self.n_low - 1)
        self._knot_idx = knot_idx
        self._knot_stride = stride

        t_knots = self.start_time + knot_idx / self.rate
        r_slant = np.maximum(0.5 * sound_speed * t_knots, 0.0)
        r_horiz = np.sqrt(np.maximum(r_slant * r_slant - height * height, 0.0))  # [n_knots]
        ca = np.cos(azimuths)[:, None]
        sa = np.sin(azimuths)[:, None]
        xk = centre[0] + ca * r_horiz[None, :]
        yk = centre[1] + sa * r_horiz[None, :]
        self._g_knots = self.gaussian_xy(xk, yk)  # [n_azimuth, n_knots]

    def __call__(self, row: int) -> np.ndarray:
        sector = int(row if self._sector_of_row is None else self._sector_of_row[row])
        cached = self._sector_cache.get(sector)
        if cached is not None:
            return cached
        g_row = self._g_knots[sector]
        if len(self._knot_idx) == self.n_low:
            g_full = g_row
        else:
            g_full = np.interp(np.arange(self.n_low, dtype=np.float64), self._knot_idx, g_row)
        if np.ndim(self.shape) == 0:
            out = _map_normal_to_sqrt_gamma(g_full, self.shape)
        else:
            per_sample_shape = np.repeat(self.shape, self.cell)[:self.n_low]
            out = _map_normal_to_sqrt_gamma(g_full, per_sample_shape)
        self._sector_cache[sector] = out
        return out


class TiledWorldTexture(WorldTexture):
    """Opt-in (RTSIM-3, sonar-eau0): `WorldTexture` with its lattice values held in square tiles of `tile_nodes` x
    `tile_nodes` nodes, kept in a least-recently-used map of at most `max_tiles` tiles, and dropped by `evict_far` when
    they lie farther than a radius from the ownship. Nothing in this module builds one; a real-time host does.

    The lattice is `WorldTexture`'s own (SplitMix64 normals per integer node, `_lattice_normals`), so a tile holds
    exactly the values `WorldTexture` would compute and the texture is the same field to the last bit (ours; held in
    tests/python/test_realtime_sim_host.py): tile edges need no blending and the K marginal and patch correlation are
    `WorldTexture`'s. What the tiles add is speed on repeated evaluation over an unbounded mission with bounded memory.
    This differs from the task text (docs/tasks/REALTIME_TICK_SIMULATION_HOST.md, RTSIM-3 item 2), which asks for
    per-tile seeds splitmix64(base_seed, tile_ix, tile_iy) blended with raised-cosine skirts: a per-tile field would
    change the texture from `WorldTexture`'s and blending two independent Gaussian fields lowers the variance in the
    skirts unless renormalised, while one global hashed lattice is seamless by construction.
    """

    def __init__(self, *args, tile_nodes: int = 64, max_tiles: int = 256, **kw):
        from collections import OrderedDict
        if int(tile_nodes) < 4:
            raise ValueError("TiledWorldTexture: tile_nodes must be >= 4")
        if int(max_tiles) < 1:
            raise ValueError("TiledWorldTexture: max_tiles must be >= 1")
        self.tile_nodes = int(tile_nodes)
        self.max_tiles = int(max_tiles)
        self._tiles = OrderedDict()                    # (ti, tj, k or None) -> [tile_nodes, tile_nodes] normals
        self.tile_stats = {"built": 0, "hits": 0, "evicted": 0}
        super().__init__(*args, **kw)

    @property
    def tile_size_m(self) -> tuple[float, float]:
        """(x, y) extent of one tile in metres."""
        return self.tile_nodes * self.hx, self.tile_nodes * self.hy

    def _tile(self, ti: int, tj: int, k: int | None) -> np.ndarray:
        key = (int(ti), int(tj), None if k is None else int(k))
        slab = self._tiles.get(key)
        if slab is not None:
            self._tiles.move_to_end(key)
            self.tile_stats["hits"] += 1
            return slab
        t = self.tile_nodes
        ii = np.arange(ti * t, (ti + 1) * t, dtype=np.int64)[:, None]
        jj = np.arange(tj * t, (tj + 1) * t, dtype=np.int64)[None, :]
        slab = _lattice_normals(self.world_seed, ii, jj, k)
        self._tiles[key] = slab
        self.tile_stats["built"] += 1
        while len(self._tiles) > self.max_tiles:
            self._tiles.popitem(last=False)
            self.tile_stats["evicted"] += 1
        return slab

    def _nodes(self, i_vals: np.ndarray, j_vals: np.ndarray, k: int | None) -> np.ndarray:
        i_a, j_a = np.asarray(i_vals, dtype=np.int64), np.asarray(j_vals, dtype=np.int64)
        t = self.tile_nodes
        if (i_a.ndim == 2 and j_a.ndim == 2 and i_a.shape[1] == 1 and j_a.shape[0] == 1 and i_a.shape[0] > 0
                and j_a.shape[1] > 0 and np.all(np.diff(i_a[:, 0]) == 1) and np.all(np.diff(j_a[0]) == 1)):
            # A dense lattice block (WorldTexture.gaussian_xy's slab): copy tile sub-blocks.
            i0, i1 = int(i_a[0, 0]), int(i_a[-1, 0]) + 1
            j0, j1 = int(j_a[0, 0]), int(j_a[0, -1]) + 1
            out = np.empty((i1 - i0, j1 - j0), dtype=np.float64)
            for ti in range(i0 // t, (i1 - 1) // t + 1):
                a0, a1 = max(i0, ti * t), min(i1, (ti + 1) * t)
                for tj in range(j0 // t, (j1 - 1) // t + 1):
                    b0, b1 = max(j0, tj * t), min(j1, (tj + 1) * t)
                    slab = self._tile(ti, tj, k)
                    out[a0 - i0:a1 - i0, b0 - j0:b1 - j0] = slab[a0 - ti * t:a1 - ti * t, b0 - tj * t:b1 - tj * t]
            return out
        ib, jb = np.broadcast_arrays(np.asarray(i_vals, dtype=np.int64), np.asarray(j_vals, dtype=np.int64))
        shape = ib.shape
        i_f, j_f = ib.ravel(), jb.ravel()
        t = self.tile_nodes
        ti, tj = np.floor_divide(i_f, t), np.floor_divide(j_f, t)
        out = np.empty(i_f.size, dtype=np.float64)
        pairs, inverse = np.unique(np.stack([ti, tj], axis=1), axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        for n, (a, b) in enumerate(pairs):
            sel = inverse == n
            slab = self._tile(int(a), int(b), k)
            out[sel] = slab[i_f[sel] - a * t, j_f[sel] - b * t]
        return out.reshape(shape)

    def _time_weighted_lattice_2d(self, i_vals: np.ndarray, j_vals: np.ndarray) -> np.ndarray:
        if self.ht is None:
            return self._nodes(i_vals, j_vals, None)
        wt = self.scenario_time / self.ht
        k0 = int(np.floor(wt))
        ft = np.asarray(wt - k0, dtype=np.float64)
        tw = _bspline_unit_weights(ft)
        acc = np.zeros(np.broadcast_shapes(np.shape(i_vals), np.shape(j_vals)), dtype=np.float64)
        for c_off, wc in enumerate(tw, start=-1):
            if wc != 0.0:
                acc += float(wc) * self._nodes(i_vals, j_vals, k0 + c_off)
        return acc

    def evict_far(self, centre_xy, radius_m: float) -> int:
        """Drop every tile whose rectangle lies farther than `radius_m` from `centre_xy` (world x, y in metres, before
        drift); returns how many were dropped."""
        cx = (float(centre_xy[0]) - self.drift_xy[0] * self.scenario_time) / self.hx
        cy = (float(centre_xy[1]) - self.drift_xy[1] * self.scenario_time) / self.hy
        t = self.tile_nodes
        gone = []
        for key in self._tiles:
            x0, x1 = key[0] * t - 1, (key[0] + 1) * t + 1
            y0, y1 = key[1] * t - 1, (key[1] + 1) * t + 1
            dx = max(x0 - cx, 0.0, cx - x1) * self.hx
            dy = max(y0 - cy, 0.0, cy - y1) * self.hy
            if np.hypot(dx, dy) > float(radius_m):
                gone.append(key)
        for key in gone:
            del self._tiles[key]
        self.tile_stats["evicted"] += len(gone)
        return len(gone)


# The keys of a reverberation item's `statistics` (sonar-6fc refuses any other, D-177's rule).
STATISTICS_KEYS = ("model", "shape", "k_shape", "scatterers_per_m2", "patches_per_m2", "cell_time",
                   "cell_azimuth_deg", "correlation_length_m", "decorrelation_time_s", "world_seed")
# Ways of giving the K shape: exactly one with `model: k` (`k_shape` is an alias of `shape`).
K_SHAPE_KEYS = ("shape", "k_shape", "scatterers_per_m2", "patches_per_m2")


def k_shape_of_count(n, key: str):
    """The K shape of a cell holding `n` scatterers (key "scatterers_per_m2": exponentially
    distributed amplitudes, shape n / 2, Abraham and Lyons 2002 eq. 15) or `n` patches ("patches_per_m2":
    exponentially distributed areas of diffuse scattering, shape n, eq. 19)."""
    n = np.asarray(n, dtype=float)
    return 0.5 * n if key == "scatterers_per_m2" else n


def k_cell_area(t1, t2, sound_speed: float, width: float, height: float = 0.0):
    """The area of flat boundary in a resolution cell: between the two-way times `t1` and `t2`
    (slant ranges r = c t / 2 from the sonar) and inside the azimuth width `width` (radians), for
    straight paths from a point `height` above (or below) the boundary:

        width / 2 x (R2^2 - R1^2),   R^2 = max(r, height)^2 - height^2   (horizontal range)
        = width x r_mid x (r2 - r1)  once r1 >= height,

    the slant range times the slant-range extent: the ring on the boundary is 1 / cos(grazing)
    wider than the slant extent and cos(grazing) nearer, and the two cancel. Zero before the
    boundary is reached. Ours (geometry); refraction and paths with a bounce are not in it."""
    r1 = np.maximum(0.5 * sound_speed * np.asarray(t1, dtype=float), abs(height))
    r2 = np.maximum(0.5 * sound_speed * np.asarray(t2, dtype=float), abs(height))
    return 0.5 * width * (r2**2 - r1**2)


def check_statistics(statistics) -> dict:
    """A reverberation item's `statistics`, checked: an unknown key is refused by name with the
    nearest known one, `model: k` takes exactly one of shape (`k_shape`), scatterers_per_m2 and
    patches_per_m2, and a density must be positive and finite. Returns the mapping (model "rayleigh" when absent)."""
    import difflib
    statistics = dict(statistics or {})
    for key in statistics:
        if key not in STATISTICS_KEYS:
            near = difflib.get_close_matches(str(key), STATISTICS_KEYS, n=1)
            raise ValueError(f"statistics.{key}: unknown key" + (f"; did you mean {near[0]!r}?" if near
                                                                 else f" (known: {', '.join(sorted(STATISTICS_KEYS))})"))
    if statistics.get("correlation_length_m") is not None:
        parse_correlation_length_m(statistics["correlation_length_m"])
    if statistics.get("decorrelation_time_s") is not None:
        parse_decorrelation_time_s(statistics["decorrelation_time_s"])
    model = statistics.get("model", "rayleigh")
    if model not in ("rayleigh", "gaussian", "k"):
        raise ValueError(f"unknown reverberation statistics {model!r}: use 'rayleigh' or 'k'")
    given = [k for k in K_SHAPE_KEYS if statistics.get(k) is not None]
    if model != "k":
        if set(given) - {"shape", "k_shape"}:
            raise ValueError(f"statistics.{given[-1]} needs model: k")
        return statistics
    if not given:
        raise ValueError("K-distributed reverberation needs statistics.shape, statistics.scatterers_per_m2 or "
                         "statistics.patches_per_m2 (no default: the value must come from data)")
    if len(given) > 1:
        raise ValueError(f"K-distributed reverberation takes only one of statistics.{', statistics.'.join(given)}")
    if given[0] not in ("shape", "k_shape") and not (np.isfinite(float(statistics[given[0]])) and float(statistics[given[0]]) > 0.0):
        raise ValueError(f"statistics.{given[0]} must be positive and finite")
    if given[0] == "k_shape":
        statistics = {**statistics, "shape": statistics["k_shape"]}
    return statistics


def cpp_has_components() -> bool:
    """True when the built extension's reverberation generator takes components (a
    direction and a Doppler shift per row); an older build has azimuth sectors only.
    The extension says so itself (`core.SIM_REVERB_COMPONENTS`); an extension built before
    that attribute existed is recognised by its docstring, as before."""
    flag = getattr(core, "SIM_REVERB_COMPONENTS", None)
    if flag is not None:
        return bool(flag)
    return "direction" in (getattr(core.sim_reverb_accumulate, "__doc__", "") or "")


def _series_cpp(rng, coarse, density, same_in_azimuth, pulse_low, offsets, fs, n, start_time, time0, fc, c,
                n_azimuth, decim, n_low, velocity, carrier, real, backend, components=None, texture=None,
                doppler=None):
    """The reverberation of every channel in the record's window, [channels, n], by the C++
    generator. The random numbers are drawn here, in the order `_series_numpy` draws them
    (for each sector with power: n_low for the real part, then n_low for the imaginary
    part), in runs of sectors so that no more than SECTOR_RUN_BYTES of them are held at once.

    With `components` = (direction [rows, 3], doppler [rows]) each row of the density is a
    component with that arrival direction and frequency shift. `texture` (CellTexture)
    scales each row's deviates. `doppler` is one of DOPPLER_LAWS."""
    density = np.ascontiguousarray(density[:1] if same_in_azimuth else density, dtype=float)
    coarse = np.ascontiguousarray(coarse, dtype=float)
    extra = {}
    if components is not None:
        extra = dict(direction=np.ascontiguousarray(components[0], dtype=float),
                     doppler=np.ascontiguousarray(components[1], dtype=float))
        active = _engine.call("sim_reverb_active", coarse, density, fs, time0, n_azimuth, decim, n_low, components=True)
        rows = np.flatnonzero(active)
    else:
        # A sector without power draws nothing (as in `_series_numpy`).
        active = _engine.call("sim_reverb_active", coarse, density, fs, time0, n_azimuth, decim, n_low)
        rows = (np.arange(n_azimuth) if active[0] else np.arange(0)) if len(active) == 1 else np.flatnonzero(active)
    if check_doppler(doppler) == "per_frequency":
        if not cpp_has_per_frequency():
            raise RuntimeError("reverberation doppler: per_frequency: this build of the C++ generator does not have it; "
                               "rebuild, or use engine='numpy'")
        extra["per_frequency"] = True
    elif cpp_has_per_frequency():
        extra["per_frequency"] = False                     # the old law, said explicitly (the extension's default is the new one)
    n_active = len(rows)
    offsets = np.ascontiguousarray(offsets, dtype=float)
    pulse_low = np.ascontiguousarray(pulse_low, dtype=complex)
    velocity = tuple(float(v) for v in velocity)
    total = np.zeros((offsets.shape[0], n_low), dtype=np.complex64)
    run = max(1, SECTOR_RUN_BYTES // (16 * n_low))
    # The extension is told which sector each run of deviates belongs to, so it does not look
    # for the sectors with power again in every call; and it interpolates to the record's rate
    # on the backend (older builds: neither).
    named = bool(getattr(core, "SIM_REVERB_ROWS", False))
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    resident = bool(getattr(core, "SIM_REVERB_BATCHED", False)) and (
        BATCHED_ON_HOST or backend in (core.Backend.Cuda, core.Backend.Metal))
    normals = None
    for first in range(0, n_active, run):
        count = min(run, n_active - first)
        if normals is None or normals.shape[0] != count:
            normals = np.empty((count, 2, n_low))
        # The same deviates as rng.standard_normal(shape), into the same array every run, and
        # drawn on the CPU threads (parallel_normal: bit for bit NumPy's numbers and state).
        _t = _timer.start()
        if PARALLEL_DRAWS:
            parallel_normal.standard_normal(rng, normals)
        else:
            rng.standard_normal(out=normals)
        _timer.stop("series_cpp.draws", _t)
        if texture is not None:
            for k in range(count):
                normals[k] *= texture(rows[first + k])[None, :]
        if named:
            extra["rows"] = rows[first:first + count]
        if BATCHED_ON_HOST:
            extra["batched"] = True
        if resident:
            # The accumulated spectrum stays on the backend between the runs: to it with the
            # first, back with the last.
            extra["total_from_host"], extra["total_to_host"] = first == 0, first + count >= n_active
        _t = _timer.start()
        _engine.call("sim_reverb_accumulate", total, coarse, density, first, normals, pulse_low, offsets, fs, time0,
                     fc, c, n_azimuth, decim, velocity=velocity, backend=backend, **extra)
        _timer.stop("series_cpp.accumulate", _t)
    finish = dict(backend=backend, batched=BATCHED_ON_HOST) if getattr(core, "SIM_REVERB_BATCHED", False) else {}
    _t = _timer.start()
    out = _engine.call("sim_reverb_finish", total, fs, n, start_time, time0, fc, decim, carrier=carrier,
                       real_output=real, **finish)
    _timer.stop("series_cpp.finish", _t)
    return out


def _series_numpy(rng, coarse, density, pulse_low, positions, centre, fs, n, start_time, times, fc, c,
                  n_azimuth, decim, n_low, velocity, carrier, real, components=None, texture=None, doppler=None):
    """The reverberation of every channel in the record's window, [channels, n], in NumPy.
    `components`, `texture` and `doppler` as in `_series_cpp`."""
    per_frequency = check_doppler(doppler) == "per_frequency"
    fs_low = fs / decim
    t_low = times[0] + np.arange(n_low) / fs_low
    dphi = 2.0 * np.pi / n_azimuth
    azimuths = (np.arange(n_azimuth) + 0.5) * dphi
    f = np.fft.fftfreq(n_low, 1.0 / fs_low)
    total = np.zeros((positions.shape[0], n_low), dtype=np.complex64)
    offsets = positions - centre
    w = (2.0 * np.pi * (f + fc)).astype(np.float32)
    # The boundary is fixed in the world: a moving sonar sees each azimuth's reverberation
    # shifted by the Doppler of its own speed towards that azimuth (two-way).
    velocity = np.asarray(velocity, dtype=float)
    # A uniform line array needs one complex exponential per sector, not one per channel.
    along = offsets - offsets[0]
    uniform = len(offsets) > 2 and np.allclose(along[1:], np.arange(1, len(offsets))[:, None] * along[1], atol=1e-9)
    pulse_spectrum = np.fft.fft(pulse_low, n_low)
    for m in range(n_azimuth if components is None else len(density)):
        sigma = np.sqrt(np.interp(t_low, coarse, density[m], left=0.0, right=0.0) / fs_low * dphi / 2.0)
        if not sigma.any():
            continue
        b = sigma * (rng.standard_normal(n_low) + 1j * rng.standard_normal(n_low))
        if texture is not None:
            b = b * texture(m)
        if components is None:
            u = np.array([np.cos(azimuths[m]), np.sin(azimuths[m]), 0.0])
            doppler = 2.0 * (velocity @ u) * fc / c
        else:
            # A component has its own arrival direction (with elevation) and Doppler shift.
            u = np.asarray(components[0][m], dtype=float)
            doppler = float(components[1][m])
        if doppler != 0.0:
            # Every echo from this azimuth is the pulse shifted in frequency: shift the
            # scatterer sequence and the pulse together (per frequency: the pulse also
            # time-scaled, `scaled_pulse`).
            b = b * np.exp(2j * np.pi * doppler * (t_low - t_low[0]))
            if per_frequency:
                if not fc > 0.0:
                    raise ValueError("reverberation doppler: per_frequency needs a positive centre frequency")
                shifted = scaled_pulse(pulse_low, n_low, doppler, fc, fs_low)
            else:
                shifted = pulse_low * np.exp(2j * np.pi * doppler * np.arange(len(pulse_low)) / fs_low)
            spectrum = (np.fft.fft(b) * np.fft.fft(shifted, n_low)).astype(np.complex64)
        else:
            spectrum = (np.fft.fft(b) * pulse_spectrum).astype(np.complex64)
        lead = ((offsets @ u) / c).astype(np.float32)        # [channels]
        if uniform:
            row = spectrum * np.exp(1j * (w * lead[0])).astype(np.complex64)
            stride = np.exp(1j * (w * (lead[1] - lead[0]))).astype(np.complex64)
            for ch in range(len(offsets)):
                total[ch] += row
                row = row * stride
        else:
            arg = lead[:, None] * w[None, :]
            total += spectrum[None, :] * (np.cos(arg) + 1j * np.sin(arg))
    # Band-limited interpolation to the record's rate: zero-pad the spectrum.
    n_full = n_low * decim
    if decim > 1:
        padded = np.zeros((positions.shape[0], n_full), dtype=np.complex64)
        half = n_low // 2
        padded[:, :half] = total[:, :half]
        padded[:, n_full - (n_low - half):] = total[:, half:]
        series = np.fft.ifft(padded, axis=1) * decim
    else:
        series = np.fft.ifft(total, axis=1)
    # Sample k of the convolution is at times[0] + k / fs; the record starts one pulse later.
    start = int(round((start_time - times[0]) * fs))
    out = series[:, start:start + n]
    if carrier:
        t_abs = start_time + np.arange(n) / fs
        out = out * np.exp(2j * np.pi * fc * t_abs)[None, :]
    if real:
        out = np.real(out)
    return out


def add_reverberation(record, provider: EigenrayProvider, boundary_z: float, mu_db: float,
                      rng: np.random.Generator, n_azimuth: int | None = None,
                      absorption_db_per_m: float = 0.0, max_range: float | None = None,
                      power_step: float | None = None, strength=None, engine: str | None = None,
                      backend=core.Backend.Host, geometry: str = "monostatic", n_elevation: int | None = None,
                      strength_map=None, azimuth_subsamples: int = 1, statistics: dict | None = None,
                      guard: float = 0.0, band_taper: bool = False, bathymetry=None,
                      scatterer_motion: dict | None = None, shadowing: bool = True,
                      bottom_bounces: str | None = None, max_doppler_bins: int = 128,
                      doppler: str | None = None, prepared: list | None = None, *,
                      include_multi_bounce: bool = False,
                      k_shape: float | None = None, correlation_length_m=None,
                      decorrelation_time_s: float | None = None, world_seed: int | None = None,
                      scenario_time: float = 0.0, boundary: str | None = None,
                      wind_speed: float | None = None) -> np.ndarray:
    """Add boundary reverberation to a raw record (complex baseband or real passband), in place.

    Returns the reverberation power per radian in each sample of the impulse response
    (for the processing log and for tests).

    `engine` ("cpp" or "numpy"; default: sim/engine.py) chooses the implementation that
    generates the time series; `backend` is where the C++ one sums the sectors (host, CUDA
    or Metal). `rng` is advanced identically by both.

    `geometry="bistatic"` takes the transmitter's and the receiver's own positions and
    velocities from the record (reverb_bistatic.py; see the header). With it, `n_elevation`
    is the number of bins of arrival elevation (default 9: 20 degrees each), `max_doppler_bins`
    (128) the most bins of total Doppler shift the components are keyed by (they are half the
    pulse's resolution 1 / T wide, or wider when that would take more bins), `strength_map`
    a function of world (x, y) giving a linear factor on the boundary's strength, and
    `azimuth_subsamples` the azimuths evaluated within a sector. `strength` may then take
    the bistatic azimuth as a third argument.

    `statistics` = {"model": "k", "shape": nu, "cell_time": s, "cell_azimuth_deg": degrees}
    draws K-distributed reverberation with shape nu; a cell is by default 1 / bandwidth
    long and one nominal beamwidth (wavelength / array extent) wide. {"model": "rayleigh"}
    or None is the Gaussian default. In place of `shape`, `scatterers_per_m2` (discrete
    scatterers, shape = count / 2) or `patches_per_m2` (patches, shape = count) gives each cell
    the shape of the count expected in its area of boundary, `k_cell_area` with the cell as
    realised (its samples at the reduced rate, its whole sectors) and the height of the array
    centre above a flat boundary (none with `bathymetry`); for `geometry="bistatic"` the range
    is c t / 2 from the receiver, as if monostatic. No density has a default: it must come
    from data. An unknown key is refused with the nearest known one.

    `bathymetry` (sim/bathymetry.py: a Bathymetry, a function depth(x, y) or a mapping) is a
    seabed with relief in place of the flat boundary at `boundary_z` (reverb_relief.py:
    cells at their own depth, true facet area, angles to the facet, shadowing unless
    `shadowing=False`). Paths with a bottom bounce before the cell are left out, or with
    `bottom_bounces="flat"` taken as the provider's flat-bottom paths (an approximation). An
    exactly level bathymetry runs the flat code at that depth. Needs `geometry="bistatic"`.

    `scatterer_motion` = {"velocity": [vx, vy, vz], "rms_speed": m/s, "rms_vertical_speed":
    m/s, "wind_speed": m/s} moves the scatterers (needs `geometry="bistatic"`): `velocity`
    is their mean velocity in the world (a drifting surface, a current carrying a volume
    layer) and shifts each cell by TR 0702 eq. (72); `rms_speed` is random motion on every
    axis and `rms_vertical_speed` on the vertical only (`wind_speed` sets the latter to the
    rms vertical speed of the wind sea, acoustics.rms_surface_vertical_speed), which spread
    each component's Doppler into a Gaussian of standard deviation
    (f / c) sqrt(rms_speed^2 |k|^2 + rms_vertical_speed^2 k_z^2), k = a_in + a_back the sum
    of the two legs' directions of travel on arrival at the cell (|k| = 2 for backscatter).
    The spread is realised as Doppler lines closer than the pulse can resolve
    (reverb_bistatic.doppler_lines), each an independent sequence.

    `band_taper` and `guard` deal with leakage along the record. The generator works in
    frequency at a reduced rate: the delays to the hydrophones and the interpolation to the
    record's rate are ideal (sinc) operations, whose response to one sample falls only as
    1 / distance wherever the spectrum is not zero at the reduced rate's Nyquist frequency
    (a CW pulse's sidelobes are about 28 dB down there). The strong start of a record
    therefore leaks into its weak far end, forwards and, the series being periodic,
    backwards round the period: visible when the power falls by more than about 50 dB
    across the record, as it does over a long-range window. `band_taper=True` rolls the
    pulse's spectrum off smoothly to zero between half the Nyquist frequency and Nyquist
    (outside the band the rate was chosen for), which removes the 1 / distance tail, and
    appends two pulse lengths of silence to the generated series to keep what is left of
    the wrap-round out of the record; `guard` (seconds) sets that silence directly. The
    defaults (off, 0) keep earlier results.

    `doppler` is how a moving platform's (and moving scatterers') Doppler enters each sector or
    component: "per_frequency" (the default, None alike, since 2026-11-27) time-scales the row's
    pulse by Gamma = 1 + doppler / fc as well as shifting it (`scaled_pulse`), so that each
    frequency f moves by its own 2 (v . u) f / c, as the echoes of targets do; "centre" shifts the
    whole row by its Doppler at the record's centre frequency fc, right at fc only: the law before,
    which reproduces earlier records bit for bit. It matters on a wide band: on a 4.0-6.6 kHz train
    a 6.5 kHz tone saw the still boundary at 5.3 / 6.5 = 0.815 of its physical shift under "centre".

    `prepared` (a list): everything up to the series is done here; a function that makes the series (and its random
    draws) is appended to the list instead, for the caller to run later, item after item in the same order, and add
    by the same expression (sim/overlap.py, while the echoes are synthesised on a device).
    """
    doppler = check_doppler(doppler)
    if geometry not in ("monostatic", "bistatic"):
        raise ValueError(f"unknown reverberation geometry {geometry!r}: use 'monostatic' or 'bistatic'")
    bistatic = geometry == "bistatic"
    if not bistatic and (strength_map is not None or n_elevation is not None or azimuth_subsamples != 1
                         or bathymetry is not None or scatterer_motion):
        raise ValueError("strength_map, n_elevation, azimuth_subsamples, bathymetry and scatterer_motion need "
                         "geometry='bistatic'")
    motion = dict(scatterer_motion or {})
    unknown = set(motion) - {"velocity", "rms_speed", "rms_vertical_speed", "wind_speed"}
    if unknown:
        raise ValueError(f"unknown scatterer_motion keys {sorted(unknown)}")
    rms_vertical = float(motion.get("rms_vertical_speed", 0.0))
    if "wind_speed" in motion and "rms_vertical_speed" not in motion:
        from .. import acoustics
        rms_vertical = acoustics.rms_surface_vertical_speed(float(motion["wind_speed"]))
    motion_kw = dict(scatterer_velocity=motion.get("velocity"), scatterer_rms_speed=float(motion.get("rms_speed", 0.0)),
                     scatterer_rms_vertical_speed=rms_vertical)
    if motion_kw["scatterer_rms_speed"] < 0.0 or rms_vertical < 0.0:
        raise ValueError("scatterer_motion: rms speeds must not be negative")
    s = record.samples
    wf = record.transmit.waveform
    real = s.kind == core.SampleKind.RealPassband
    carrier = s.kind != core.SampleKind.ComplexBaseband
    fs, n = s.sample_rate, s.n_samples
    fc = 0.5 * (wf.f_start + wf.f_stop) if carrier else s.center_frequency
    c = record.environment.sound_speed
    pulse = baseband_pulse(wf, fs, fc) * wf.amplitude
    # Impulse-response time axis: echoes of scatterers at two-way time t occupy [t, t + T].
    times = s.start_time - wf.duration + np.arange(n + len(pulse)) / fs
    positions = record.rx_positions()
    centre = positions.mean(axis=0)
    n_azimuth = n_azimuth or default_azimuth_count(positions, c / fc)
    # Power on a coarse time grid (it varies slowly), as a density, then per sample.
    step = power_step or max(1.0 / fs, min(0.25 * wf.duration, 2e-3))
    coarse = np.arange(max(times[0], 0.0), times[-1] + step, step)
    if len(coarse) < 2:
        coarse = np.array([times[0], times[0] + step])
    min_range = 0.6 * 0.5 * c * coarse[0] if coarse[0] > 0.2 else 0.0
    dphi = 2.0 * np.pi / n_azimuth
    azimuths = (np.arange(n_azimuth) + 0.5) * dphi
    # Beam patterns, when the sonar has them: the transmit beam and the element pattern
    # shape the reverberation in azimuth and select paths by elevation.
    rotation = np.asarray(core.rotation_ned(*record.geometry.rx_pose.rpy))
    tx_rotation = np.asarray(core.rotation_ned(*record.geometry.tx_pose.rpy))
    tx_gain = tx_power_pattern(record, tx_rotation)
    rx_gain = element_power_pattern(record.geometry.rx[0], rotation)
    if len({_pattern_key(e) for e in record.geometry.rx}) > 1:
        # One sequence per direction is shared by all channels, with a delay each: a gain per
        # channel and direction would have to enter the steering kernel (host and CUDA).
        warnings.warn("reverberation: the receive elements have different beam patterns; the first element's "
                      "pattern is used for all of them", RuntimeWarning, stacklevel=2)
    rx_velocity = np.asarray(record.geometry.rx_pose.velocity, dtype=float)
    tx_velocity = np.asarray(record.geometry.tx_pose.velocity, dtype=float)
    components = sector_of_row = None
    _t_power = _timer.start()                  # opt-in stage timers (sim/stage_timer.py): None and nothing measured when off
    if bistatic:
        tx_position = np.asarray(record.tx_position(), dtype=float)
        separation = float(np.hypot(*(tx_position[:2] - centre[:2])))
        if coarse[0] > 0.2:
            min_range = max(0.6 * 0.5 * c * coarse[0] - 0.5 * separation, 0.0)
        common = dict(frequency=fc, mu_db=mu_db, strength=strength, tx_velocity=tx_velocity, rx_velocity=rx_velocity,
                      tx_gain=tx_gain, rx_gain=rx_gain, absorption_db_per_m=absorption_db_per_m, max_range=max_range,
                      n_elevation=9 if n_elevation is None else int(n_elevation), strength_map=strength_map,
                      subsamples=int(azimuth_subsamples), doppler_resolution=0.5 / wf.duration,
                      max_doppler_bins=int(max_doppler_bins))
        if any(v is not None and np.any(v) for v in motion_kw.values()):
            common.update(motion_kw)
        bed = None if bathymetry is None else make_bathymetry(bathymetry)
        if bed is not None and bed.flat_depth is not None:
            boundary_z, bed = bed.flat_depth, None                         # exactly level: the flat code
        if bed is not None:
            found = reverb_relief.directional_power(provider, tx_position, centre, bed, coarse, azimuths,
                                                    min_range=0.0, shadowing=shadowing,
                                                    bottom_bounces=bottom_bounces,
                                                    include_multi_bounce=include_multi_bounce, **common)
        else:
            found = reverb_bistatic.directional_power(provider, tx_position, centre, boundary_z, coarse, azimuths,
                                                      min_range=min_range, **common)
        by_direction = found["power"] / step                              # [sectors, elevations, coarse]
        mean_density = by_direction.sum(axis=1).mean(axis=0)
        # The components with power, in order of sector then elevation.
        flat = by_direction.reshape(-1, len(coarse))
        rows = np.flatnonzero(flat.any(axis=1))
        if len(rows) == 0:
            rows = np.array([0])
        density = flat[rows]
        components = (found["direction"].reshape(-1, 3)[rows], found["doppler"].reshape(-1)[rows])
        sector_of_row = rows // by_direction.shape[1]
        spread = found["spread"].reshape(-1)[rows]
        doppler_extent = 0.0
        if spread.any():
            # Random scatterer motion: each component becomes Doppler lines about its mean
            # shift, with the component's power shared among them.
            lines = [reverb_bistatic.doppler_lines(float(sp), wf.duration) for sp in spread]
            count = np.array([len(w) for _, w in lines])
            index = np.repeat(np.arange(len(rows)), count)
            offsets, weights = np.concatenate([o for o, _ in lines]), np.concatenate([w for _, w in lines])
            density = density[index] * weights[:, None]
            components = (components[0][index], components[1][index] + offsets)
            sector_of_row = sector_of_row[index]
            doppler_extent = float(np.abs(offsets).max())
        if motion_kw["scatterer_velocity"] is not None:
            doppler_extent += 2.0 * float(np.linalg.norm(motion_kw["scatterer_velocity"])) * fc / c
    elif tx_gain is None and rx_gain is None:
        density = reverberation_power(provider, centre, boundary_z, coarse, mu_db, absorption_db_per_m,
                                      max_range, min_range=min_range, strength=strength) / step
        density = np.broadcast_to(density, (n_azimuth, len(coarse)))
    else:
        one = lambda d: np.ones(d.shape[:-1])                # noqa: E731
        density = reverberation_power(provider, centre, boundary_z, coarse, mu_db, absorption_db_per_m,
                                      max_range, min_range=min_range, strength=strength,
                                      pattern=(azimuths, tx_gain or one, rx_gain or one)) / step
    if not bistatic:
        mean_density = density.mean(axis=0)
    _timer.stop("power_setup", _t_power)
    power = np.interp(times, coarse, mean_density, left=0.0, right=0.0) / fs
    # Reverberation occupies the pulse's band only, so it is generated at a reduced rate
    # (at least four times the bandwidth) and interpolated to the record's rate.
    # A moving sonar shifts each azimuth's reverberation by up to 2 v f / c either way.
    speed = float(np.linalg.norm(record.geometry.rx_pose.velocity))
    if bistatic:
        speed = 0.5 * (speed + float(np.linalg.norm(tx_velocity)))       # each platform shifts by v f / c
    band = max(abs(wf.f_stop - wf.f_start), 4.0 / wf.duration) + 4.0 * speed * fc / c
    if bistatic and doppler_extent > 0.0:
        band += 2.0 * doppler_extent                                       # the scatterers' own shifts, either way
    decim = max(int(fs // (4.0 * band)), 1)
    fs_low = fs / decim
    n_low = int(np.ceil(len(times) / decim))
    if guard < 0.0:
        raise ValueError("reverberation guard must not be negative")
    if band_taper:
        guard = max(guard, 2.0 * wf.duration)
    if guard > 0.0:
        n_low += int(np.ceil(guard * fs_low))                              # no power there: beyond the coarse grid
    pulse_low = baseband_pulse(wf, fs_low, fc) * wf.amplitude
    if band_taper:
        pulse_low = taper_pulse(pulse_low, n_low)
    start = int(round((s.start_time - times[0]) * fs))

    if k_shape is not None:
        if isinstance(k_shape, bool) or np.isnan(float(k_shape)) or float(k_shape) <= 0.0:
            raise ValueError(f"k_shape must be positive (or None / inf for Rayleigh); got {k_shape!r}")
    if correlation_length_m is not None:
        parse_correlation_length_m(correlation_length_m)
    if decorrelation_time_s is not None:
        parse_decorrelation_time_s(decorrelation_time_s)

    def _series():
        # The series of every channel, with its random draws (and a K texture's, drawn when it is made).
        texture = None
        raw_stats = dict(statistics or {})
        use_world = (
            k_shape is not None
            or any(raw_stats.get(k) is not None for k in ("k_shape", "correlation_length_m", "decorrelation_time_s", "world_seed"))
        )
        stats = check_statistics(raw_stats)
        if k_shape is not None and stats.get("model", "rayleigh") != "k":
            stats = {**stats, "model": "k", "shape": float(k_shape)}
        elif k_shape is not None and stats.get("shape") is not None and abs(float(stats["shape"]) - float(k_shape)) > 1.0e-9:
            raise ValueError(f"reverberation k_shape ({k_shape!r}) contradicts statistics.shape ({stats['shape']!r})")

        if stats.get("model", "rayleigh") == "k":
            density_key = next((k for k in ("scatterers_per_m2", "patches_per_m2") if stats.get(k) is not None), None)
            shape = float(stats["shape"]) if density_key is None else 1.0
            if np.isfinite(shape):                                             # infinite shape is Rayleigh
                pulse_bw = max(abs(wf.f_stop - wf.f_start), 1.0 / wf.duration)
                cell_time = float(stats.get("cell_time") or 1.0 / pulse_bw)
                extent = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
                if stats.get("cell_azimuth_deg") is not None:
                    cell_azimuth = np.radians(float(stats["cell_azimuth_deg"]))
                else:
                    cell_azimuth = (c / fc) / extent if extent > 0.0 else dphi
                per_cell = max(int(round(cell_azimuth / dphi)), 1)             # sectors in one azimuth cell
                sectors = np.arange(n_azimuth) if sector_of_row is None else sector_of_row
                cell_samples = max(int(round(cell_time * fs_low)), 1)
                height = abs(boundary_z - centre[2]) if not bistatic or bed is None else 0.0
                if density_key is not None:
                    # sonar-6fc: the shape of each cell from a density of scatterers or patches and the
                    # cell's area (Abraham and Lyons 2002 eqs. 15, 19): cells of `cell_samples` at the
                    # reduced rate from times[0], as the texture is laid, and of the width the texture
                    # is shared over (per_cell sectors). The boundary's height above or below the array
                    # centre clips the first cells (flat boundary; none for a seabed with relief).
                    n_cells = -(-n_low // cell_samples)
                    t1 = times[0] + np.arange(n_cells) * cell_samples / fs_low
                    count = float(stats[density_key]) * k_cell_area(t1, t1 + cell_samples / fs_low, c,
                                                                    per_cell * dphi, height)
                    shape = np.where(count > 0.0, k_shape_of_count(count, density_key), np.inf)
                    # Cells with power, beyond the one the boundary is first reached in (whose share of
                    # the ring is cut by the grid, not by the seabed).
                    lit = np.interp(t1 + 0.5 * cell_samples / fs_low, coarse, mean_density, left=0.0, right=0.0) > 0.0
                    lit &= 0.5 * c * t1 >= height
                    if np.any(lit & (count < 1.0)):
                        one = "scatterer" if density_key == "scatterers_per_m2" else "patch"
                        warnings.warn(f"reverberation: fewer than one {one} expected in some resolution cells (least "
                                      f"{count[lit].min():.3g}): the fixed-count model behind the K shape (Abraham and "
                                      "Lyons 2002) does not describe such cells", RuntimeWarning, stacklevel=2)
                if use_world:
                    eff_boundary = boundary
                    if eff_boundary is None:
                        eff_boundary = "surface" if (boundary_z == 0.0 and centre[2] > 0.0) else "bottom"
                    corr_cfg = correlation_length_m if correlation_length_m is not None else stats.get("correlation_length_m")
                    if corr_cfg is None:
                        t_mid = max(float(s.start_time) + 0.5 * float(n) / fs, 0.0)
                        r_mid_slant = 0.5 * c * t_mid
                        r_mid = float(np.sqrt(max(r_mid_slant * r_mid_slant - height * height, 1.0)))
                        corr_cfg = default_correlation_length_m(
                            sound_speed=c, center_frequency=fc, bandwidth=pulse_bw,
                            positions=positions, mid_range_m=r_mid, dphi=dphi, boundary=eff_boundary,
                        )
                    if decorrelation_time_s is not None:
                        dec_t = decorrelation_time_s
                    elif "decorrelation_time_s" in raw_stats:
                        dec_t = stats.get("decorrelation_time_s")
                    elif eff_boundary == "surface":
                        dec_t = max(1.0, 0.73 * float(wind_speed)) if (wind_speed is not None and float(wind_speed) > 0.0) else 5.0
                    else:
                        dec_t = None
                    w_seed_cfg = world_seed if world_seed is not None else stats.get("world_seed")
                    w_seed = int(rng.integers(0, 2**63 - 1)) if w_seed_cfg is None else int(w_seed_cfg)
                    drift_v = motion_kw["scatterer_velocity"]
                    drift_xy = (0.0, 0.0) if drift_v is None else (float(drift_v[0]), float(drift_v[1]))
                    texture = WorldTexture(
                        w_seed, shape, corr_cfg, decorrelation_time_s=dec_t, scenario_time=scenario_time,
                        drift_velocity=drift_xy, centre=centre, azimuths=azimuths, sector_of_row=sector_of_row,
                        start_time=float(times[0]), rate=fs_low, n_low=n_low, sound_speed=c,
                        height=height, cell_samples=cell_samples,
                    )
                else:
                    texture = CellTexture(rng, shape, n_low, cell_samples, sectors // per_cell,
                                          start_time=float(times[0]), rate=fs_low)
        chosen = _engine.resolve(engine)
        if chosen == "cpp" and doppler == "per_frequency" and not cpp_has_per_frequency():
            raise RuntimeError("reverberation doppler: per_frequency: this build of the C++ generator does not have it; "
                               "rebuild, or use engine='numpy'")
        if chosen == "cpp" and components is not None and not cpp_has_components():
            warnings.warn("bistatic reverberation: this build of the C++ generator has azimuth sectors only; "
                          "falling back to the NumPy engine", RuntimeWarning, stacklevel=2)
            chosen = "numpy"
        _engine.ran("reverberation", _engine.on_backend(backend) if chosen == "cpp" else "numpy")   # a fallback above included
        _t_series = _timer.start()
        if chosen == "cpp":
            out = _series_cpp(rng, coarse, density, not bistatic and tx_gain is None and rx_gain is None, pulse_low,
                              positions - centre, fs, n, s.start_time, times[0], fc, c, n_azimuth, decim, n_low,
                              record.geometry.rx_pose.velocity, carrier, real, backend, components, texture,
                              doppler=doppler)
        else:
            out = _series_numpy(rng, coarse, density, pulse_low, positions, centre, fs, n, s.start_time, times, fc, c,
                                n_azimuth, decim, n_low, record.geometry.rx_pose.velocity, carrier, real,
                                components, texture, doppler=doppler)
        _timer.stop("series_" + chosen, _t_series)
        return out

    if prepared is not None:
        # Two phases (sim/overlap.py): the caller runs the series later, item after item, in this order, and adds
        # it by the same expression; nothing before this point draws a random number.
        prepared.append(_series)
        return power[start:start + n]
    out = _series()
    x = s.array + out.astype(s.array.dtype)
    kind = s.kind
    s.array = x
    s.kind = kind
    record.samples = s
    return power[start:start + n]
