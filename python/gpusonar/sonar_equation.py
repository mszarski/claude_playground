"""Sonar-equation tool: predicted signal-to-noise ratio against range for a sonar config.

    SNR_out = SL - 2 TL + TS - (NL0 - AG) + 10 log10(T)

with SL the source level (dB re 1 uPa at 1 m), TL the one-way transmission loss, TS the
target strength, NL0 the noise spectrum level (dB re 1 uPa^2/Hz) at the hydrophone, AG the
array gain, and 10 log10(T) the matched-filter gain against white noise for a pulse of
duration T (equivalently: in-band noise NL0 + 10 log10(B), compression gain 10 log10(BT)).
SNR_out is the ratio of peak signal power to mean noise power at the beamformer output.

Reverberation (sonar-w2w3, D-198): with `reverberation_db` (a function of slant range giving the reverberation level
re the source level at the target's delay, after the same pulse compression and the beam: gpusonar/reverb_budget.py,
Jackson and Richardson 2007 (G.11)-(G.13) with the compressed pulse) the SNR is over the power sum of noise and
reverberation:

    SNR_out = -10 log10(10^(-SNR_noise / 10) + 10^(-SRR / 10)),   SRR = TS - 2 TL - RL_re_SL

`signal_to_noise` and `signal_to_reverberation` give the two apart and `limited_by` which is the smaller. Without it
(the default) every figure is the noise-only one, computed exactly as before. A budget without reverberation is
optimistic wherever the boundaries' reverberation exceeds the noise: say so where its ranges are quoted.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import acoustics
from .sonar import SonarModel


def _log_k_exceedance(t: float, nu: float, n: int = 128) -> float:
    """Natural logarithm of P(I > t) for a unit-mean K-distributed intensity of shape `nu`
    (Abraham & Lyons 2002 eq. 7, Jackson & Richardson 2007 eq. 16.35):
    P(I > t) = (2 / Gamma(nu)) (nu t)^(nu / 2) K_nu(2 sqrt(nu t)), evaluated via Sommerfeld's
    integral about its saddle point so that all shapes from 1e-4 to 1e12 hold without overflow."""
    x = 2.0 * math.sqrt(nu * t)
    u0 = math.asinh(nu / x)
    curv = math.hypot(x, nu)
    span = 16.0 / math.sqrt(curv) + 3.0 / math.sqrt(max(x, 0.25))
    du = 2.0 * span / n
    f0 = nu * u0 - curv
    s = 0.0
    for k in range(n + 1):
        u = (u0 - span) + k * du
        w = 0.5 if (k == 0 or k == n) else 1.0
        s += w * math.exp((nu * u - x * math.cosh(u)) - f0)
    if nu >= 50.0:
        x2 = x * x
        lead = (nu * math.log1p(x2 / (2.0 * nu * (nu + curv))) - x2 / (nu + curv)
                + 0.5 * math.log(nu / (2.0 * math.pi)) - 1.0 / (12.0 * nu) + 1.0 / (360.0 * nu ** 3))
    else:
        lead = nu * math.log(0.5 * (nu + curv)) - curv - math.lgamma(nu)
    return lead + math.log(s * du)


def k_threshold_inflation_db(k_shape: float | None, pfa: float = 1.0e-6) -> float:
    """Detection-threshold inflation (dB >= 0) of heavy-tailed K-distributed reverberation of shape
    `k_shape` (Abraham & Lyons 2002 `alpha`, D-196 `shape`, J&R `nu`) above Rayleigh reverberation of
    the same mean power at false-alarm probability `pfa`. `None` or `+inf` returns `0.0` (Rayleigh)."""
    pf = float(pfa)
    if math.isnan(pf) or not (0.0 < pf < 1.0):
        raise ValueError(f"k_pfa must lie strictly between 0 and 1; got {pfa!r}")
    if k_shape is None:
        return 0.0
    if isinstance(k_shape, bool):
        raise ValueError(f"k_shape must be a positive number or None; got {k_shape!r}")
    nu = float(k_shape)
    if math.isnan(nu) or nu <= 0.0:
        raise ValueError(f"k_shape must be positive (or None / inf for Rayleigh); got {k_shape!r}")
    if math.isinf(nu) or nu >= 1.0e10:
        return 0.0
    t_ray = -math.log(pf)
    if nu >= 1.0e5:
        return max(0.0, 10.0 / math.log(10.0) * (t_ray - 2.0) / (2.0 * nu))
    target = math.log(pf)
    lo = math.log(t_ray)
    hi = lo + max(0.5, 8.0 / math.sqrt(max(nu, 0.05)))
    while _log_k_exceedance(math.exp(hi), nu) > target:
        hi += 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _log_k_exceedance(math.exp(mid), nu) > target:
            lo = mid
        else:
            hi = mid
    return max(0.0, 10.0 * math.log10(math.exp(0.5 * (lo + hi)) / t_ray))


@dataclass
class SonarEquation:
    source_level_db: float              # dB re 1 uPa at 1 m, RMS (the suite's one convention: sonar.source_level_db_rms)
    center_frequency: float
    bandwidth: float
    pulse_duration: float
    n_elements: int
    noise_spectrum_db: float           # dB re 1 uPa^2 / Hz
    target_strength_db: float = 0.0
    spreading: float = 20.0            # TL = spreading * log10(R) + alpha R  (20 = spherical)
    temperature: float = 10.0
    salinity: float = 35.0
    depth: float = 0.0
    absorption_model: str = "francois_garrison"
    array_gain_db: float | None = None  # default: 10 log10(N), uncorrelated noise (from_sonar: against isotropic sea noise)
    reverberation_db: object = None     # range -> reverberation level re SL at that delay, dB (reverb_budget.at_ranges); None: noise only
    volume_scattering_db_m3: float | None = None  # opt-in water-column Sv (dB re 1/m); None: none
    k_shape: float | None = None        # opt-in K-distribution shape nu (Abraham & Lyons 2002; None / inf: Rayleigh)
    k_pfa: float = 1.0e-6               # false-alarm probability for K-tail threshold inflation

    def __post_init__(self) -> None:
        if self.k_shape is not None or self.k_pfa != 1.0e-6:
            k_threshold_inflation_db(self.k_shape, self.k_pfa)
        if self.volume_scattering_db_m3 is not None:
            if isinstance(self.volume_scattering_db_m3, bool) or math.isnan(float(self.volume_scattering_db_m3)):
                raise ValueError(f"volume_scattering_db_m3 must be a number or None; got {self.volume_scattering_db_m3!r}")

    @classmethod
    def from_sonar(cls, sonar: SonarModel, noise_spectrum_db: float, **kw) -> "SonarEquation":
        """The equation of a sonar file. The array gain, unless given, is the array's gain against ISOTROPIC noise at the
        centre frequency (`isotropic_noise_gain_db`: the noise the simulator draws, D-103), which is 10 log10(N) at half a
        wavelength of pitch and less for hydrophones closer than that."""
        w = sonar.waveform_config
        if sonar.source_level_db_rms is None:
            raise ValueError(f"sonar {sonar.name!r} has no source level; the chain is uncalibrated")
        if "volume_scattering_strength_db" in kw and "volume_scattering_db_m3" not in kw:
            kw["volume_scattering_db_m3"] = kw.pop("volume_scattering_strength_db")
        if kw.get("array_gain_db") is None:
            kw["array_gain_db"] = isotropic_noise_gain_db(sonar.positions, sonar.center_frequency, sonar.nominal_sound_speed, sonar.boresight)
        return cls(float(sonar.source_level_db_rms), sonar.center_frequency, sonar.bandwidth,
                   float(w["duration"]), sonar.n_elements, noise_spectrum_db, **kw)

    def absorption_db_per_m(self) -> float:
        return float(acoustics.absorption(self.center_frequency, self.temperature, self.salinity,
                                          self.depth, model=self.absorption_model))

    def transmission_loss(self, range_m):
        r = np.asarray(range_m, dtype=float)
        return self.spreading * np.log10(r) + self.absorption_db_per_m() * r

    def array_gain(self) -> float:
        return 10.0 * np.log10(self.n_elements) if self.array_gain_db is None else self.array_gain_db

    def echo_level(self, range_m):
        """dB re 1 uPa at a hydrophone."""
        return self.source_level_db - 2.0 * self.transmission_loss(range_m) + self.target_strength_db

    def noise_level_in_band(self) -> float:
        bw = self.bandwidth if self.bandwidth > 0.0 else (1.0 / self.pulse_duration if self.pulse_duration > 0.0 else 0.0)
        return self.noise_spectrum_db + 10.0 * np.log10(bw)

    def processing_gain(self) -> float:
        if self.bandwidth <= 0.0:
            return 0.0
        return 10.0 * np.log10(self.bandwidth * self.pulse_duration)

    def signal_to_noise(self, range_m):
        """Output SNR (dB) against noise alone, after pulse compression and beamforming."""
        return self.echo_level(range_m) - self.noise_equivalent_db()

    def noise_equivalent_db(self) -> float:
        """The noise after processing in the echo's units (dB re 1 uPa^2): what the echo level is compared with."""
        if self.bandwidth <= 0.0 and self.pulse_duration > 0.0:
            return self.noise_spectrum_db - 10.0 * np.log10(self.pulse_duration) - self.array_gain()
        return self.noise_level_in_band() - self.processing_gain() - self.array_gain()

    def _has_volume(self) -> bool:
        return self.volume_scattering_db_m3 is not None and math.isfinite(float(self.volume_scattering_db_m3))

    def _has_reverberation(self) -> bool:
        return self.reverberation_db is not None or self._has_volume()

    def volume_reverberation_level(self, range_m):
        """Spherical water-column volume reverberation after processing, in the echo's units (dB re 1 uPa^2); -inf when unset."""
        if not self._has_volume():
            return np.full(np.shape(range_m), -np.inf) if np.ndim(range_m) else -np.inf
        r = np.asarray(range_m, dtype=float)
        bw = self.bandwidth if self.bandwidth > 0.0 else (1.0 / self.pulse_duration if self.pulse_duration > 0.0 else 1.0)
        c = float(acoustics.sound_speed(self.temperature, self.salinity, self.depth))
        solid_angle = 4.0 * np.pi * 10.0 ** (-self.array_gain() / 10.0)
        vol_db = 10.0 * np.log10(solid_angle * r * r * c / (2.0 * bw))
        out = self.source_level_db - 2.0 * self.transmission_loss(r) + float(self.volume_scattering_db_m3) + vol_db
        return out if np.ndim(range_m) else float(out)

    def reverberation_level(self, range_m):
        """Reverberation at the delay of a target at `range_m`, after processing, in the echo's units (dB re 1 uPa^2);
        -inf without the term."""
        has_v = self._has_volume()
        if self.reverberation_db is None and not has_v:
            return np.full(np.shape(range_m), -np.inf) if np.ndim(range_m) else -np.inf
        if self.reverberation_db is not None and not has_v:
            return self.source_level_db + np.asarray(self.reverberation_db(range_m), dtype=float)
        if self.reverberation_db is None:
            return self.volume_reverberation_level(range_m)
        rl_b = self.source_level_db + np.asarray(self.reverberation_db(range_m), dtype=float)
        rl_v = np.asarray(self.volume_reverberation_level(range_m), dtype=float)
        tot = 10.0 * np.log10(10.0 ** (rl_b / 10.0) + 10.0 ** (rl_v / 10.0))
        return tot if np.ndim(range_m) else float(tot)

    def signal_to_reverberation(self, range_m):
        """Echo over reverberation (dB; +inf without the term). Independent of the source level."""
        return self.echo_level(range_m) - self.reverberation_level(range_m)

    def k_threshold_inflation(self) -> float:
        """K-distribution threshold inflation (dB >= 0; 0 for Rayleigh when `k_shape` is None or inf)."""
        return k_threshold_inflation_db(self.k_shape, self.k_pfa)

    def snr(self, range_m):
        """Output SNR (dB) after pulse compression and beamforming: over noise alone, or over the power sum of noise
        and reverberation (with heavy-tailed K reverberation inflating the reverberation term when `k_shape` is set)."""
        if not self._has_reverberation():
            return self.signal_to_noise(range_m)
        n = self.signal_to_noise(range_m)
        r = self.signal_to_reverberation(range_m) - self.k_threshold_inflation()
        return -10.0 * np.log10(10.0 ** (-np.asarray(n) / 10.0) + 10.0 ** (-np.asarray(r) / 10.0))

    def limited_by(self, range_m):
        """"noise" or "reverberation": the larger of the two after processing at that range."""
        r = (self.signal_to_reverberation(range_m) - self.k_threshold_inflation()) < self.signal_to_noise(range_m)
        return np.where(r, "reverberation", "noise") if np.ndim(r) else ("reverberation" if r else "noise")

    def detection_range(self, threshold_db: float, r_min: float = 1.0, r_max: float = 1e6) -> float:
        """Largest range at which SNR >= threshold (SNR falls monotonically with range)."""
        if self.snr(r_min) < threshold_db:
            return 0.0
        if self.snr(r_max) >= threshold_db:
            return r_max
        lo, hi = r_min, r_max
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if self.snr(mid) >= threshold_db else (lo, mid)
        return float(lo)

    def table(self, ranges) -> list[dict]:
        rows = [{"range_m": float(r), "tl_db": float(self.transmission_loss(r)),
                 "echo_level_db": float(self.echo_level(r)), "snr_db": float(self.snr(r))} for r in ranges]
        if self._has_reverberation():            # the two parts and which limits (the noise-only table is unchanged)
            k_inf = self.k_threshold_inflation()
            for row in rows:
                r = row["range_m"]
                row.update(snr_noise_db=float(self.signal_to_noise(r)), srr_db=float(self.signal_to_reverberation(r)),
                           reverberation_level_db=float(self.reverberation_level(r)), limited_by=str(self.limited_by(r)))
                if self.k_shape is not None and math.isfinite(float(self.k_shape)):
                    row["k_threshold_inflation_db"] = float(k_inf)
        return rows


def isotropic_noise_gain_db(positions, frequency: float, sound_speed: float = acoustics.NOMINAL_SOUND_SPEED, direction=None, weights=None) -> float:
    """Gain of an array of omnidirectional hydrophones at `positions` ([N, 3] or [N] along a line, m) against isotropic
    noise, summed in phase for a plane wave from `direction` (default: no steering, which is broadside of a line or a
    plane): |sum w|^2 / sum_ij w_i w_j* sinc(2 d_ij / lambda), the closed form the simulator's noise is held to (D-103).
    `weights`: an aperture window (default: none). Above 4096 hydrophones: 10 log10(N) (the sum is N^2 terms)."""
    x = np.asarray(positions, dtype=float)
    if x.ndim == 1:
        x = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)
    n = len(x)
    w = np.ones(n, dtype=complex) if weights is None else np.asarray(weights, dtype=complex)
    if n > 4096:
        return float(10.0 * np.log10(np.abs(w.sum()) ** 2 / np.sum(np.abs(w) ** 2)))
    k = 2.0 * np.pi * frequency / sound_speed
    if direction is not None:
        u = np.asarray(direction, dtype=float)
        w = w * np.exp(-1j * k * (x @ (u / np.linalg.norm(u))))            # the weights that bring a wave from u into phase
        signal = np.abs(np.sum(w * np.exp(1j * k * (x @ (u / np.linalg.norm(u)))))) ** 2
    else:
        signal = np.abs(w.sum()) ** 2
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    noise = float(np.real(np.conj(w) @ (np.sinc(2.0 * d * frequency / sound_speed) @ w)))
    return float(10.0 * np.log10(signal / noise))


def noise_rms_volts(noise_spectrum_db: float, sensitivity_db: float, sample_rate: float,
                    gain_db: float = 0.0, real_samples: bool = True) -> float:
    """RMS of white noise at the ADC for a pressure spectrum level, per real sample.

    White over the Nyquist band fs / 2 for real sampling (fs for complex baseband).
    """
    band = 0.5 * sample_rate if real_samples else sample_rate
    return 10.0 ** ((noise_spectrum_db + 10.0 * np.log10(band) + sensitivity_db + gain_db) / 20.0)
