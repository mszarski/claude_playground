"""Noise models: ambient spectra and Gaussian noise with a given spectrum
and the right coherence across an array.

Ambient spectrum: the widely used four-term empirical fit to the Wenz curves (turbulence,
shipping, wind, thermal), as given by Coates (1990) and repeated in the underwater
communications literature. The coefficients were checked against two independent
copies of the formulas (the ns-3 UAN noise model and arXiv:1801.03641); the original
book was not consulted. Levels are spectrum levels in dB re 1 uPa^2/Hz. A third open
print, read 2026-11-18: Hurt, "Effect of wind noise on undersea acoustic network performance
and design", MS thesis, Naval Postgraduate School (2005), https://hdl.handle.net/10945/1936,
eqs. (2.7)-(2.9) (wind, attributed there to Wenz 1962; thermal and shipping, attributed to
Urick 1983) and its appendix listing (turbulence 17 - 30 log10 f): the same constants, f in
kHz, wind speed in m/s, shipping density 0 to 1 (tests/python/test_literature_models.py).
Its eq. (2.7) prints "7.5 w" where its own listing has 7.5 w^0.5; the square root is right.
The thermal term, -15 + 20 log10 f_kHz, is confirmed against its origin: Mellen (1952), J. Acoust. Soc. Am. 24,
478, Eq. (3), -115 + 20 log f_kc dB re 1 dyne/cm^2 (+100 dB to re 1 uPa; docs/references/thermal_noise_mellen_1952.md).
"""

from __future__ import annotations

import numpy as np

from ..acoustics import NOMINAL_SOUND_SPEED


def wenz_spectrum_db(frequency, wind_speed: float = 5.0, shipping: float = 0.5,
                     components: bool = False):
    """Ambient noise spectrum level at `frequency` (Hz).

    wind_speed in m/s; shipping activity from 0 (light) to 1 (heavy).
    """
    f = np.maximum(np.asarray(frequency, dtype=float), 1.0) / 1e3      # kHz
    turbulence = 17.0 - 30.0 * np.log10(f)
    ship = 40.0 + 20.0 * (shipping - 0.5) + 26.0 * np.log10(f) - 60.0 * np.log10(f + 0.03)
    wind = 50.0 + 7.5 * np.sqrt(wind_speed) + 20.0 * np.log10(f) - 40.0 * np.log10(f + 0.4)
    thermal = -15.0 + 20.0 * np.log10(f)
    parts = np.stack([turbulence, ship, wind, thermal])
    total = 10.0 * np.log10((10.0 ** (parts / 10.0)).sum(axis=0))
    if components:
        return total, {"turbulence": turbulence, "shipping": ship, "wind": wind, "thermal": thermal}
    return total


MELLEN_TEMPERATURE_K = 283.0      # Mellen (1952) p. 478, the T of his Eq. (3) (confirmed)
SELF_NOISE_KEYS = ("noise_figure_db", "efficiency", "temperature_k", "level_db", "reference_source_level_db")


def thermal_noise_db(frequency, temperature_k: float = MELLEN_TEMPERATURE_K):
    """Thermal noise of the medium, dB re 1 uPa^2/Hz: Mellen (1952) Eq. (3), -115 + 20 log f_kc dB re 1 dyne/cm^2
    at 283 K (confirmed; +100 dB to re 1 uPa, ours), scaled by T / 283 K as his Eq. (2) is (proportional to T)."""
    f = np.maximum(np.asarray(frequency, dtype=float), 1.0) / 1e3
    return -15.0 + 20.0 * np.log10(f) + 10.0 * np.log10(float(temperature_k) / MELLEN_TEMPERATURE_K)


def self_noise_level_db(cfg: dict, frequency) -> np.ndarray:
    """Receiver self-noise, referred to the water at the hydrophone, dB re 1 uPa^2/Hz (`receiver.self_noise`).

    `{level_db}`: an equivalent input noise spectral density (a hydrophone/preamplifier data-sheet figure).
    `{noise_figure_db, efficiency[, temperature_k]}`: Mellen (1952) p. 480 (confirmed): the noise at the amplifier output
    is K T_a df [1 + (T/T_a)(F/eta - 1)] in pressure terms, F the amplifier noise figure, eta the hydrophone's
    electroacoustic efficiency, T the receiver's temperature; the part over the ambient term is K T (F/eta - 1), i.e.
    the thermal spectrum at T times (F/eta - 1), whatever the ambient T_a is. It is added to the ambient noise in power.
    The sonar files' F 3 dB, eta 0.1 are `ours, unconfirmed`. Butler (2018, NUWC-NPT TD 12,289, p. 25) and Chen et al.
    (2019, MATEC Web Conf. 283, 05004, Eq. (2)) give a hydrophone-plus-preamplifier's equivalent noise pressure as the
    amplifier noise over the sensitivity, flat in frequency below resonance: the `{level_db}` form, not the thermal-shaped
    one (sonar-v6ax, `docs/tasks/SAS_IMAGE_QUALITY.md` section 14; neither reaches above about 200 kHz).
    """
    unknown = sorted(set(cfg) - set(SELF_NOISE_KEYS))
    if unknown:
        raise ValueError(f"receiver.self_noise: unknown key(s) {unknown}; the keys are {list(SELF_NOISE_KEYS)}")
    if cfg.get("level_db") is not None:
        if cfg.get("noise_figure_db") is not None or cfg.get("efficiency") is not None:
            raise ValueError("receiver.self_noise: give level_db or {noise_figure_db, efficiency}, not both")
        return np.full_like(np.asarray(frequency, dtype=float), float(cfg["level_db"]))
    if cfg.get("noise_figure_db") is None or cfg.get("efficiency") is None:
        raise ValueError("receiver.self_noise: needs level_db, or noise_figure_db and efficiency")
    ratio = 10.0 ** (float(cfg["noise_figure_db"]) / 10.0) / float(cfg["efficiency"])
    if not (0.0 < float(cfg["efficiency"]) <= 1.0) or ratio <= 1.0:
        raise ValueError("receiver.self_noise: efficiency in (0, 1] and F / eta > 1")
    return thermal_noise_db(frequency, float(cfg.get("temperature_k", MELLEN_TEMPERATURE_K))) + 10.0 * np.log10(ratio - 1.0)


def isotropic_coherence(positions, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED) -> np.ndarray:
    """Coherence matrix of 3-D isotropic noise between omnidirectional sensors:
    sin(k d) / (k d), with d the separation."""
    p = np.asarray(positions, dtype=float)
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    return np.sinc(2.0 * frequency * d / sound_speed)


def surface_noise_coherence(positions, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED, nodes: int = 96) -> np.ndarray:
    """Coherence matrix (complex, Hermitian) of noise made at the sea surface, between
    omnidirectional sensors in deep, uniform water: the Cron-Sherman model. The noise generators
    use it with `coherence: surface` (`receiver.ambient_noise.coherence`); the default is the isotropic matrix.

    The model: sound arrives from above only, with power per unit solid angle proportional to
    cos(t), t the angle of the arrival from the vertical (a sheet of surface dipoles, no
    attenuation, no bottom, azimuthal symmetry). For two sensors a distance d apart, the line
    between them at angle g from the vertical (positions with z positive down, the second
    sensor deeper when g = 0),

        Gamma = 2 integral_0^1 u exp(i k d u cos g) J0(k d sin g sqrt(1 - u^2)) du,   u = cos t

    (our evaluation, by Gauss-Legendre quadrature). For a vertical pair it is the closed form
    printed as eq. (4) of Shajahan, Barclay and Lin, "Mapping of surface-generated noise
    coherence", Front. Mar. Sci. 9:1016702 (2022; CC BY; after Cron and Sherman 1962 and
    Buckingham 2013),

        Gamma = 2 [sin x / x + (cos x - 1) / x^2] + 2 i [sin x / x^2 - cos x / x],   x = k d,

    whose real part first crosses zero at d = 0.371 wavelengths (tan(x / 2) = x), before the
    half wavelength of the isotropic sin(x) / x (their eq. (3)), and whose imaginary part is the
    up-down asymmetry; for a horizontal pair it is 2 J1(x) / x (first zero at 0.61 wavelengths).
    The same paper shows the model failing in shallow or range-dependent water (the first zero
    crossing moves by up to 30 %), where the bottom returns sound from below."""
    from scipy.special import j0
    p = np.asarray(positions, dtype=float)
    sep = p[None, :, :] - p[:, None, :]                     # from sensor i to sensor j
    d = np.linalg.norm(sep, axis=2)
    k = 2.0 * np.pi * float(frequency) / float(sound_speed)
    along = k * sep[:, :, 2]                                 # k d cos g
    across = k * np.sqrt(np.maximum(d**2 - sep[:, :, 2] ** 2, 0.0))
    x, w = np.polynomial.legendre.leggauss(int(nodes))
    u, w = 0.5 * (x + 1.0), 0.5 * w                         # nodes on 0..1
    kernel = np.exp(1j * along[:, :, None] * u) * j0(across[:, :, None] * np.sqrt(1.0 - u * u))
    return 2.0 * np.sum(w * u * kernel, axis=2)


COHERENCE_MODELS = ("isotropic", "surface", "independent")
DEFAULT_COHERENCE = "isotropic"


def coherence_matrix(model: str, positions, frequency: float, sound_speed: float) -> np.ndarray | None:
    """Coherence between hydrophones at one frequency by a named model: `isotropic` (sin(kd)/(kd)), `surface`
    (noise made at the sea surface: `surface_noise_coherence`, complex) or `independent` (None: no mixing)."""
    if model == "independent":
        return None
    if model == "isotropic":
        return isotropic_coherence(positions, frequency, sound_speed)
    if model == "surface":
        return surface_noise_coherence(positions, frequency, sound_speed)
    raise ValueError(f"unknown noise coherence {model!r}: one of {', '.join(COHERENCE_MODELS)}")


def _mixing(gamma: np.ndarray) -> np.ndarray:
    """A factor L with L L^H = gamma (a coherence matrix): Cholesky, or the eigen-decomposition when closely
    spaced hydrophones make the matrix singular to rounding."""
    n = gamma.shape[0]
    try:
        return np.linalg.cholesky(gamma + 1e-9 * np.eye(n))
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(gamma)
        return v * np.sqrt(np.maximum(w, 0.0))


def flat_spectrum(spectrum_db, frequency: float):
    """A spectrum held at its level at `frequency` (`spectrum: flat`)."""
    level = float(np.asarray(spectrum_db(np.array([float(frequency)])))[0])
    return lambda f: np.full_like(np.asarray(f, dtype=float), level)


def baseband_gaussian_noise(n_samples: int, sample_rate: float, center_frequency: float, spectrum_db, rng: np.random.Generator,
                            positions=None, sound_speed: float = NOMINAL_SOUND_SPEED, sensitivity_db: float = 0.0,
                            n_channels: int | None = None, n_bands: int = 96, coherence: str = DEFAULT_COHERENCE) -> np.ndarray:
    """Complex-envelope Gaussian noise [channels, samples] for a baseband record: the band `sample_rate` wide about
    `center_frequency`, with the one-sided spectrum `spectrum_db(f)` across it (dB re 1 uPa^2/Hz at the passband
    frequency f = center_frequency + baseband frequency; `sensitivity_db` converts to sample units) and, with
    `positions`, the coherence between hydrophones of `coherence` at each passband frequency (`coherence_matrix`),
    imposed per band as in `gaussian_noise`.

    The complex envelope carries twice the power of the real signal in the band: E|x|^2 = 2 x integral of the
    spectrum over the band, so a flat spectrum S gives E|x|^2 = 2 S sample_rate (what the earlier white generator
    made). The cross-spectrum of two channels at passband frequency f is 2 S(f) Gamma_ij(f), Gamma the model's
    coherence with the suite's exp(+i w t) convention; an isotropic field gives a real Gamma, noise from the surface
    a complex one (the deeper hydrophone hears it later)."""
    if positions is not None:
        positions = np.asarray(positions, dtype=float)
        n_channels = positions.shape[0]
    if n_channels is None:
        raise ValueError("give positions or n_channels")
    order = np.argsort(np.fft.fftfreq(n_samples, 1.0 / sample_rate), kind="stable")      # bins by passband frequency
    f = center_frequency + np.fft.fftfreq(n_samples, 1.0 / sample_rate)
    psd = 10.0 ** ((np.asarray(spectrum_db(np.maximum(f, 1.0)), dtype=float) + sensitivity_db) / 10.0)
    psd = np.where(f > 0.0, psd, 0.0)                         # nothing below 0 Hz (a band wider than twice the carrier)
    # x = ifft(X): E|x|^2 = sum E|X_k|^2 / N^2, and E|x|^2 = 2 sum_k S_k fs / N, so E|X_k|^2 = 2 S_k fs N.
    scale = np.sqrt(2.0 * psd * sample_rate * n_samples)
    white = (rng.standard_normal((n_channels, n_samples)) + 1j * rng.standard_normal((n_channels, n_samples))) / np.sqrt(2.0)
    if positions is not None and coherence != "independent":
        edges = np.linspace(0, n_samples, min(int(n_bands), n_samples) + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            bins = order[a:b]
            gamma = coherence_matrix(coherence, positions, max(float(f[bins[len(bins) // 2]]), 1.0), sound_speed)
            white[:, bins] = _mixing(gamma) @ white[:, bins]
    return np.fft.ifft(white * scale[None, :], axis=1).astype(np.complex64)


def gaussian_noise(n_samples: int, sample_rate: float, spectrum_db, rng: np.random.Generator,
                   positions=None, sound_speed: float = NOMINAL_SOUND_SPEED, sensitivity_db: float = 0.0,
                   n_channels: int | None = None, n_bands: int = 96, coherence: str = DEFAULT_COHERENCE) -> np.ndarray:
    """Real Gaussian noise [channels, samples] with one-sided power spectral density
    `spectrum_db(f)` (dB re 1 uPa^2/Hz, converted to sample units by `sensitivity_db`).

    With `positions` [channels, 3] the channels have the coherence of `coherence` (`coherence_matrix`): by
    default isotropic noise, sin(kd)/(kd) at each frequency; `surface`: noise made at the sea surface;
    `independent`, or without positions: none. Coherence is imposed with a Cholesky factor per frequency
    band (`n_bands` bands across 0 to Nyquist).
    """
    if positions is not None:
        positions = np.asarray(positions, dtype=float)
        n_channels = positions.shape[0]
    if n_channels is None:
        raise ValueError("give positions or n_channels")
    f = np.fft.rfftfreq(n_samples, 1.0 / sample_rate)
    psd = 10.0 ** ((np.asarray(spectrum_db(np.maximum(f, 1.0)), dtype=float) + sensitivity_db) / 10.0)
    psd[0] = 0.0
    # One-sided PSD S(f): variance per rfft bin of the unnormalised FFT is S * fs * N / 2
    # (shared between real and imaginary parts).
    scale = np.sqrt(psd * sample_rate * n_samples / 4.0)
    white = rng.standard_normal((n_channels, len(f))) + 1j * rng.standard_normal((n_channels, len(f)))
    if positions is not None and coherence != "independent":
        edges = np.linspace(0, len(f), n_bands + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            if coherence == "isotropic":                      # as it always was, bit for bit
                gamma = isotropic_coherence(positions, f[(a + b) // 2], sound_speed)
                chol = np.linalg.cholesky(gamma + 1e-9 * np.eye(n_channels))
            else:
                chol = _mixing(coherence_matrix(coherence, positions, f[(a + b) // 2], sound_speed))
            white[:, a:b] = chol @ white[:, a:b]
    return np.fft.irfft(white * scale[None, :], n=n_samples, axis=1).astype(np.float32)


def noise_statistics(cfg) -> dict | None:
    """Check a `statistics` mapping of the noise configuration and return it normalised:
    None for Gaussian noise (no mapping, `model: gaussian`, or an infinite shape), else
    {"shape", "correlation_time", "common"}."""
    if not cfg:
        return None
    model = str(cfg.get("model", "gaussian")).lower()
    if model == "gaussian":
        return None
    if model in ("alpha_stable", "sas"):
        if "alpha" not in cfg:
            raise ValueError("alpha-stable noise needs statistics.alpha (0.1 to 2; 2 is Gaussian)")
        alpha = float(cfg["alpha"])
        if not 0.1 <= alpha <= 2.0:
            raise ValueError("statistics.alpha must be in the range 0.1 to 2")
        return {"model": "alpha_stable", "alpha": alpha}
    if model != "k":
        raise ValueError(f"unknown noise statistics {model!r}: use 'gaussian', 'k' or 'alpha_stable'")
    if "shape" not in cfg:
        raise ValueError("K-distributed noise needs statistics.shape")
    shape = float(cfg["shape"])
    if not shape > 0.0:
        raise ValueError("K-distributed noise needs a positive shape")
    tau = float(cfg.get("correlation_time", 0.0) or 0.0)
    if tau < 0.0:
        raise ValueError("statistics.correlation_time must not be negative")
    if np.isinf(shape):
        return None
    return {"model": "k", "shape": shape, "correlation_time": tau, "common": bool(cfg.get("common", True))}


def alpha_stable(alpha: float, scale, size, rng: np.random.Generator) -> np.ndarray:
    """Independent symmetric alpha-stable numbers, characteristic function exp(-|scale t|^alpha),
    by the method of Chambers, Mallows and Stuck (JASA 71, 1976; not opened):

        x = scale (cos((1 - alpha) p) / w)^(1 / alpha - 1) sin(alpha p) / cos(p)^(1 / alpha)

    p uniform on (-pi/2, pi/2), w exponential with unit mean. The formula was read in arlpy
    1.9.3 (`arlpy.stable.rnd`, its symmetric branch; BSD 3-clause, Copyright (c) 2016 Mandar
    Chitre), which cites that paper; this is our own code for it. At alpha = 2 it is
    2 scale sqrt(w) sin(p) identically: a Gaussian of variance 2 scale^2 (the Box-Muller
    form). At alpha = 1 it is scale tan(p), a Cauchy variate. For alpha < 2 the variance is
    infinite (and for alpha <= 1 the mean absolute value too): `scale` is the only measure
    of level."""
    if not 0.1 <= alpha <= 2.0:
        raise ValueError("alpha must be in the range 0.1 to 2")
    p = (rng.uniform(size=size) - 0.5) * np.pi
    w = -np.log(1.0 - rng.uniform(size=size))
    return scale * (np.cos((1.0 - alpha) * p) / w) ** (1.0 / alpha - 1.0) * np.sin(alpha * p) / np.cos(p) ** (1.0 / alpha)


def alpha_stable_noise(n_samples: int, sample_rate: float, spectrum_db, rng: np.random.Generator, alpha: float,
                       sensitivity_db: float = 0.0, n_channels: int = 1) -> np.ndarray:
    """Impulsive ambient noise [channels, samples]: independent symmetric alpha-stable samples
    (snapping shrimp are the usual example), white over the record's band and independent
    between hydrophones.

    Level. A stable law with alpha < 2 has no variance, so a spectrum level cannot be its
    power density. The configured spectrum fixes the SCALE instead: scale = sigma / sqrt(2),
    sigma^2 the power the Gaussian noise of that spectrum would have in the band 0 to
    sample_rate / 2 (the integral of the spectrum). At alpha = 2 the result is then exactly
    Gaussian noise of that power; for alpha < 2 it is the stable noise with the same scale
    (the same core of the distribution, heavier tails), and any measured "level" grows with
    the length of the record. The shape of the spectrum is not reproduced (white in band):
    a colouring filter would change the distribution, and no model with memory was taken
    from a source."""
    f = np.fft.rfftfreq(n_samples, 1.0 / sample_rate)
    psd = 10.0 ** ((np.asarray(spectrum_db(np.maximum(f, 1.0)), dtype=float) + sensitivity_db) / 10.0)
    psd[0] = 0.0
    sigma = np.sqrt(np.sum(psd) * sample_rate / n_samples)
    return alpha_stable(alpha, sigma / np.sqrt(2.0), (int(n_channels), n_samples), rng).astype(np.float32)


def gamma_texture(n_samples: int, sample_rate: float, shape: float, correlation_time: float,
                  rng: np.random.Generator, n_channels: int = 1, common: bool = True) -> np.ndarray:
    """Amplitude factor [channels, samples] that makes Gaussian noise K distributed: the
    square root of a gamma variate of unit mean and shape `shape`.

    The variate is constant over cells `correlation_time` long and independent from cell to
    cell (its autocovariance is a triangle that reaches zero at that lag); the first cell
    starts at a random point so the cell edges are not tied to the record. With
    `correlation_time` 0 every sample has its own variate. `common`: one texture for all
    channels (rows are the same array), else one per channel.
    """
    cell = max(int(round(float(correlation_time) * float(sample_rate))), 1)
    rows = 1 if common else int(n_channels)
    offset = int(rng.integers(0, cell)) if cell > 1 else 0
    n_cells = -(-(n_samples + offset) // cell)
    tau = rng.gamma(shape, 1.0 / shape, (rows, n_cells))
    out = np.sqrt(np.repeat(tau, cell, axis=1)[:, offset:offset + n_samples]) if cell > 1 else np.sqrt(tau[:, :n_samples])
    return np.broadcast_to(out, (int(n_channels), n_samples)) if common else out


def k_noise(n_samples: int, sample_rate: float, spectrum_db, rng: np.random.Generator, statistics: dict | None,
            positions=None, sound_speed: float = NOMINAL_SOUND_SPEED, sensitivity_db: float = 0.0,
            n_channels: int | None = None, n_bands: int = 96, coherence: str = DEFAULT_COHERENCE) -> np.ndarray:
    """`gaussian_noise` with other statistics (`coherence`: as there; the white K samples of correlation_time 0
    are mixed with the isotropic matrix or not at all). `statistics` = {"model": "alpha_stable", "alpha"}:
    `alpha_stable_noise` (white in band, independent channels; read its note on level). Or
    {"model": "k", "shape": nu, "correlation_time": seconds, "common": bool} (see
    `noise_statistics`): K-distributed noise, in two cases.

    correlation_time > 0 (the compound model, as for reverberation): the Gaussian noise of
    `gaussian_noise`, spectrum and array coherence included, times `gamma_texture`. The mean
    power is unchanged; the spectrum is convolved with the texture's, 1 / correlation_time
    wide, so it is unchanged at any resolution coarser than that. With `common` (default) all
    hydrophones share the texture: a burst of noise reaches the whole array at once (travel
    time across the array is neglected against the correlation time), and the coherence
    between channels is exactly that of the Gaussian field. With `common: false` each channel
    has its own, and the coherence between two channels falls by E{sqrt(tau)}^2 =
    (Gamma(nu + 1/2) / Gamma(nu))^2 / nu.

    correlation_time = 0: TR 0702's KNoise (Sec. 4.6.2): white noise with a fresh
    K-distributed number for each sample and channel, then the filter that gives it the
    spectrum (and, with `positions`, the mixing that gives the array coherence). The filter
    brings the samples back towards Gaussian (TR 0702 says so): the kurtosis 3 / nu holds for a
    white spectrum only.

    No statistics, `model: gaussian` or an infinite shape: `gaussian_noise` itself, bit for
    bit, with nothing more drawn from `rng`.
    """
    stats = noise_statistics(statistics)
    kwargs = dict(positions=positions, sound_speed=sound_speed, sensitivity_db=sensitivity_db, n_channels=n_channels, n_bands=n_bands)
    if stats is None:
        return gaussian_noise(n_samples, sample_rate, spectrum_db, rng, **kwargs, coherence=coherence)
    if stats["model"] == "alpha_stable":
        channels = n_channels if positions is None else np.asarray(positions).shape[0]
        return alpha_stable_noise(n_samples, sample_rate, spectrum_db, rng, stats["alpha"], sensitivity_db, channels)
    if stats["correlation_time"] > 0.0:
        x = gaussian_noise(n_samples, sample_rate, spectrum_db, rng, **kwargs, coherence=coherence)
        return x * gamma_texture(n_samples, sample_rate, stats["shape"], stats["correlation_time"], rng,
                                 x.shape[0], stats["common"]).astype(np.float32)
    if positions is not None:
        positions = np.asarray(positions, dtype=float)
        n_channels = positions.shape[0]
    if n_channels is None:
        raise ValueError("give positions or n_channels")
    f = np.fft.rfftfreq(n_samples, 1.0 / sample_rate)
    psd = 10.0 ** ((np.asarray(spectrum_db(np.maximum(f, 1.0)), dtype=float) + sensitivity_db) / 10.0)
    psd[0] = 0.0
    white = rng.standard_normal((n_channels, n_samples)) * gamma_texture(n_samples, sample_rate, stats["shape"], 0.0, rng, n_channels, False)
    spectrum = np.fft.rfft(white, axis=1)                    # unit-variance white: E|X|^2 = N per bin
    if positions is not None and coherence != "independent":
        edges = np.linspace(0, len(f), n_bands + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a:
                gamma = isotropic_coherence(positions, f[(a + b) // 2], sound_speed)
                spectrum[:, a:b] = np.linalg.cholesky(gamma + 1e-9 * np.eye(n_channels)) @ spectrum[:, a:b]
    return np.fft.irfft(spectrum * np.sqrt(psd * sample_rate / 2.0)[None, :], n=n_samples, axis=1).astype(np.float32)


def k_texture(positions, shape: float, cell: float, rng: np.random.Generator) -> np.ndarray:
    """Amplitude texture that turns Rayleigh speckle into K-distributed clutter.

    The seafloor is divided into square patches of side `cell` (larger than a resolution
    cell); each patch gets a gamma-distributed power with unit mean and shape parameter
    `shape`. Scatterer amplitudes multiplied by the square root of their patch's value give
    speckle whose intensity is K distributed: scintillation index 1 + 2 / shape (1 for
    pure Rayleigh, which is the limit of large shape).
    """
    p = np.asarray(positions, dtype=float)
    ix = np.floor(p[:, 0] / cell).astype(np.int64)
    iy = np.floor(p[:, 1] / cell).astype(np.int64)
    keys, inverse = np.unique(np.stack([ix, iy], axis=1), axis=0, return_inverse=True)
    power = rng.gamma(shape, 1.0 / shape, len(keys))
    return np.sqrt(power[np.ravel(inverse)])


# --- Rain noise: Ma, Nystuen and Lien (2005) (opt-in, sonar-z25q) ---------------------------------------------------
# B. B. Ma, J. A. Nystuen and R.-C. Lien, "Prediction of underwater sound levels from rain and wind", J. Acoust. Soc.
# Am. 117 (6), 3555-3565 (2005), read in the owner's copy (2026-12-08; confirmed; not in the repository; reading note
# docs/references/rain_noise_ma_nystuen_lien_2005.md). A semi-empirical model from Acoustic Rain Gauges in the tropical
# Pacific (ITCZ data, tested on the Western Pacific Warm Pool), 1-50 kHz, rain 2-200 mm/h, wind 2-14 m/s (abstract,
# p. 3555; Sec. VII, p. 3564). Levels in dB re 1 uPa^2/Hz, f in kHz, R in mm/h, logs base 10.
#   1-10 kHz (Sec. V.B, p. 3561): SPL(f) = [log f - log 5] slope_rain + SPL_5kHz(R)            eq. (6)
#                                 SPL_5kHz = 15.4 log R + 42.4                                   eq. (7)
#                                 slope_rain = 8.33 log R - 14.3  (dB/decade)                    eq. (8)
#                                 "valid for rainfall rates from 2 to 200 mm/h in the frequency band 1-10 kHz".
#   10-50 kHz (Sec. V.D, p. 3563): SPL(f) = A / ([1 + lc (f/f0)^lslope] [1 + hc (f/f0)^hslope]), f0 = 15.5 kHz   eq. (10)
#                                 with Table IV (p. 3562): (a) log A, (b) log lc, (c) hc, (d) lslope, (e) hslope for eight
#                                 rain bins and six wind rows (0-2, ..., 10-12 m/s). The log is base 10 (ours: with base 10
#                                 the formula gives the levels of Figs. 10-11, 45-75 dB; with base e it gives single digits).
#   Rain with wind (Sec. V.E, p. 3563): SPL_w,r = 10 log10(10^(SPL_wind/10) + 10^(SPL_rain/10))   eq. (11): power sum.
#   Equivalent rates (Sec. V.E, Table V, p. 3564): "In order to match the predicted sound levels at 10 kHz, discrete
#   equivalent rainfall rates are used"; Table V gives one per bin. We read this as: in 1-10 kHz eqs. (6)-(8) are
#   evaluated at the bin's equivalent rate (`equivalent_rate=True`, the default here; ours, the reading); with False, at
#   the rate itself (the paper's "continuous function for frequencies 1-10 kHz", Sec. VII).
# Not used: eq. (9) and Table III (light rain to 25 kHz; superseded by eq. (10), whose Table IV has the same two bins),
# the paper's own wind-only law eqs. (2)-(4) (the tree's wind term is the Wenz fit above; `ma_wind_db` gives eq. (4) for
# comparison only) and the 28 dB "background noise" the paper adds below 2 m/s wind (an instrument floor, p. 3563).
MA2005_RAIN_BINS = (2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0, 200.0)       # mm/h, Table IV / Table V columns
MA2005_WIND_BINS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)                         # m/s, Table IV rows
MA2005_EQUIVALENT_RATE = (3.096, 7.210, 13.480, 24.259, 38.801, 59.560, 79.344, 126.086)   # Table V, mm/h
MA2005_F0_KHZ = 15.5
_N = None   # Table IV prints "..." for 2-5 mm/h at 10-12 m/s
MA2005_TABLE_IV = {   # [wind row][rain bin], as printed (p. 3562)
    "log_a": ((14.1957, 13.8391, 15.0699, 12.3104, 2.0785, 1.9197, 2.5930, 1.9049),
              (2.1813, 11.0307, 15.0699, 12.3104, 2.0785, 1.9197, 2.5930, 1.9049),
              (2.2325, 2.4076, 2.1078, 2.2131, 2.7322, 1.8805, 1.8933, 1.9209),
              (12.5647, 2.5482, 2.3779, 2.1635, 1.9345, 2.4050, 1.9077, 2.4000),
              (14.6970, 2.2080, 2.2181, 2.2769, 2.3827, 1.9199, 1.9263, 2.0665),
              (_N, 2.2563, 2.2181, 2.2769, 2.3827, 1.9199, 1.9263, 2.0665)),
    "log_lc": ((12.4299, 12.0739, 13.1704, 10.4903, -0.1058, -0.6776, 0.4561, -0.9591),
               (0.2169, 9.2616, 13.1704, 10.4903, -0.1058, -0.6776, 0.4561, -0.9591),
               (0.3045, 0.5075, 0.0294, 0.1044, 0.6885, -0.9660, -0.9480, -0.8317),
               (10.7961, 0.6296, 0.3132, -0.1925, -0.6335, -0.2254, -0.8116, -0.7305),
               (12.8245, -0.2055, 0.0579, 0.0215, 0.0526, -0.7155, -0.6645, -0.5385),
               (_N, -0.5628, 0.0579, 0.0215, 0.0526, -0.7155, -0.6645, -0.5385)),
    "hc": ((0.0454, 0.0445, 0.3923, 0.0859, 0.0413, 0.0154, 0.4321, 0.0001),
           (0.0605, 0.0736, 0.3923, 0.0859, 0.0413, 0.0154, 0.4321, 0.0001),
           (0.0852, 0.1319, 0.0824, 0.1617, 0.4083, 0.0024, 0.0010, 0.0010),
           (0.1385, 0.2774, 0.3745, 0.4374, 0.0701, 1.3341, 0.0041, 1.9518),
           (0.4586, 0.9185, 0.3838, 0.5333, 0.7530, 0.0190, 0.0075, 0.2759),
           (_N, 1.7343, 0.3838, 0.5333, 0.7530, 0.0190, 0.0075, 0.2759)),
    "lslope": ((0.2711, 0.2379, 0.3681, 0.2192, 0.3897, 0.8067, 0.5762, 1.5061),
               (0.3741, 0.2437, 0.3681, 0.2192, 0.3897, 0.8067, 0.5762, 1.5061),
               (0.3535, 0.3324, 0.3881, 0.4669, 0.4840, 1.3101, 1.4103, 1.4390),
               (0.2900, 0.3923, 0.5055, 0.8256, 1.1144, 1.1233, 1.3980, 1.5609),
               (0.4673, 0.7730, 0.6331, 0.8359, 0.9257, 1.3169, 1.1899, 1.3694),
               (_N, 0.9563, 0.6331, 0.8359, 0.9257, 1.3169, 1.1899, 1.3694)),
    "hslope": ((-5.2642, -3.8849, -1.0219, -1.6682, -2.1001, -2.6527, -1.0359, -9.3603),
               (-4.0761, -2.8379, -1.0219, -1.6682, -2.1001, -2.6527, -1.0359, -9.3603),
               (-3.1740, -1.7214, -1.5357, -1.2627, -1.0480, -5.2171, -6.6678, -6.4785),
               (-2.4861, -1.1529, -0.9296, -0.7487, -1.4518, -1.4518, -4.5984, -0.1006),
               (-1.5047, -0.4345, -0.8350, -0.8713, -0.8194, -2.8035, -3.8332, -0.4957),
               (_N, -0.1646, -0.8350, -0.8713, -0.8194, -2.8035, -3.8332, -0.4957)),
}
MA2005_BAND_KHZ = (1.0, 50.0)


# One cell of Table IV is suspect (ours): 50-70 mm/h at 6-8 m/s. With it eq. (10) gives 52.9 dB at 10 kHz where every other
# wind row of that bin gives 69.0-70.5 dB, eq. (6) at the bin's equivalent rate gives 69.9 dB and Fig. 11 (6-8 m/s panel)
# shows about 69 dB; its hslope (-1.4518) repeats the 30-50 mm/h cell beside it. Used as printed, with a warning.
MA2005_SUSPECT_CELLS = {(3, 5)}     # (wind row, rain bin)


class RainNoiseSuspectWarning(UserWarning):
    """A Table IV cell of Ma, Nystuen and Lien (2005) that disagrees with the paper's own figure is in use."""


class RainNoiseBandWarning(UserWarning):
    """The rain term was asked for outside 1-50 kHz, where Ma, Nystuen and Lien (2005) model nothing: no rain added there."""


def _bin(value: float, edges, what: str) -> int:
    if not (edges[0] <= value <= edges[-1]):
        raise ValueError(f"{what} {value:g} is outside {edges[0]:g}-{edges[-1]:g}, the range of Ma, Nystuen and Lien (2005) "
                         "Table IV (rain 2-200 mm/h; wind rows 0-2 ... 10-12 m/s); nothing is extrapolated")
    return min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)


def ma_rain_1_10khz_db(frequency_khz, rain_rate_mm_hr: float):
    """Eqs. (6)-(8) of Ma, Nystuen and Lien (2005): the rain spectrum level (dB re 1 uPa^2/Hz) at f in kHz, R in mm/h."""
    lr = np.log10(float(rain_rate_mm_hr))
    return (np.log10(np.asarray(frequency_khz, dtype=float)) - np.log10(5.0)) * (8.33 * lr - 14.3) + (15.4 * lr + 42.4)


def ma_rain_10_50khz_db(frequency_khz, rain_rate_mm_hr: float, wind_speed_m_s: float):
    """Eq. (10) with Table IV of Ma, Nystuen and Lien (2005) for the rain bin of R and the wind row of U."""
    ib = _bin(float(rain_rate_mm_hr), MA2005_RAIN_BINS, "rain rate (mm/h)")
    iw = _bin(float(wind_speed_m_s), MA2005_WIND_BINS, "wind speed (m/s)")
    co = {k: v[iw][ib] for k, v in MA2005_TABLE_IV.items()}
    if (iw, ib) in MA2005_SUSPECT_CELLS:
        import warnings
        warnings.warn("Ma, Nystuen and Lien (2005) Table IV, 50-70 mm/h at 6-8 m/s: used as printed, but it gives about 17 dB "
                      "less at 10 kHz than the paper's Fig. 11 and the neighbouring cells (suspected misprint; sim/noise.py)",
                      RainNoiseSuspectWarning, stacklevel=3)
    if co["log_a"] is None:
        raise ValueError("Ma, Nystuen and Lien (2005) Table IV prints no coefficients for 2-5 mm/h at 10-12 m/s")
    x = np.asarray(frequency_khz, dtype=float) / MA2005_F0_KHZ
    return 10.0 ** co["log_a"] / ((1.0 + 10.0 ** co["log_lc"] * x ** co["lslope"]) * (1.0 + co["hc"] * x ** co["hslope"]))


def ma_rain_spectrum_db(frequency, rain_rate_mm_hr: float, wind_speed_m_s: float, equivalent_rate: bool = True):
    """Rain noise spectrum level (dB re 1 uPa^2/Hz) at `frequency` (Hz) for rain rate R (mm/h, 2-200) and wind U (m/s,
    0-12, Table IV's rows): eqs. (6)-(8) below 10 kHz (at the bin's Table V equivalent rate when `equivalent_rate`),
    eq. (10) with Table IV from 10 to 50 kHz. Outside 1-50 kHz -inf (no rain power) and a RainNoiseBandWarning.
    Raises ValueError outside the printed rain and wind ranges."""
    import warnings
    r = float(rain_rate_mm_hr)
    ib = _bin(r, MA2005_RAIN_BINS, "rain rate (mm/h)")
    _bin(float(wind_speed_m_s), MA2005_WIND_BINS, "wind speed (m/s)")
    f = np.asarray(frequency, dtype=float) / 1e3
    out = np.full(f.shape, -np.inf)
    low = (f >= MA2005_BAND_KHZ[0]) & (f < 10.0)
    high = (f >= 10.0) & (f <= MA2005_BAND_KHZ[1])
    if np.any(~(low | high)):
        warnings.warn("rain noise (Ma, Nystuen and Lien 2005) is modelled from 1 to 50 kHz only: no rain is added at "
                      f"{np.count_nonzero(~(low | high))} frequencies outside that band", RainNoiseBandWarning, stacklevel=2)
    out[low] = ma_rain_1_10khz_db(f[low], MA2005_EQUIVALENT_RATE[ib] if equivalent_rate else r)
    out[high] = ma_rain_10_50khz_db(f[high], r, wind_speed_m_s)
    return out


def ma_wind_db(frequency_khz, wind_speed_m_s: float):
    """Eqs. (3)-(4) of Ma, Nystuen and Lien (2005), their wind-only law (for comparison; not used by the simulator):
    -15.7 dB/decade through SPL_8kHz = 20 log10(53.91 U - 104.5), 1-50 kHz, U 2-14 m/s."""
    return -15.7 * (np.log10(np.asarray(frequency_khz, dtype=float)) - np.log10(8.0)) + 20.0 * np.log10(53.91 * float(wind_speed_m_s) - 104.5)


def with_rain(spectrum, rain_rate_mm_hr: float, wind_speed_m_s: float, equivalent_rate: bool = True):
    """A spectrum callable (f Hz -> dB) with the rain term summed in power (eq. (11)). Rain 0 or None returns `spectrum`
    itself (the same object: nothing changes)."""
    if not rain_rate_mm_hr:
        return spectrum
    r, u = float(rain_rate_mm_hr), float(wind_speed_m_s)
    ma_rain_spectrum_db(np.array([10e3]), r, u)          # refuse an out-of-range rate or wind now, not at synthesis

    def total(f):
        import warnings
        base = np.asarray(spectrum(f), dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RainNoiseBandWarning)
            rain = ma_rain_spectrum_db(f, r, u, equivalent_rate)
        out = np.array(base, dtype=float, copy=True)
        m = np.isfinite(rain)                            # outside 1-50 kHz the spectrum is returned bit for bit
        out[m] = 10.0 * np.log10(10.0 ** (base[m] / 10.0) + 10.0 ** (rain[m] / 10.0))
        return out
    return total
