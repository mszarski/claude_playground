"""The K-distribution shape and the correlation scales of a log's reverberation texture (CAL-3, sonar-4g8b).

D-371 gave the simulator compound K-distributed reverberation (a reverberation item's `k_shape` nu,
`correlation_length_m`, `decorrelation_time_s`); this estimates those from imaged frames of a real log, so the
values come from data, not from a guess (sim/reverb.py refuses a K model without a shape for that reason).

Model (Abraham and Lyons 2002, IEEE JOE 27(4), eqs. 7, 12-13: confirmed, read on the page images, sonar-s9mc;
notes in docs/references/k_reverberation_lyons_abraham_1999_2002.md): intensity I = tau * E with E exponential of
unit mean (speckle) and tau Gamma(nu, 1/nu) of unit mean (texture); our nu is that paper's shape alpha and Lyons and
Abraham (1999)'s nu (their alpha is the scale). So

    <I^2> / <I>^2 = 2 (1 + 1 / nu)        (Abraham and Lyons 2002 eq. 48, SI = 1 + 2 / alpha: confirmed)
    Var(ln I) = psi'(1) + psi'(nu)         (log-intensity variance, psi' the trigamma function: ours, in neither paper)
    P(I > x <I>) = 2 / Gamma(nu) (nu x)^(nu / 2) K_nu(2 sqrt(nu x))   (the K CDF of Lyons and Abraham 1999,
                                           J. Acoust. Soc. Am. 106, Table I, with scale 1 / nu: confirmed)

Neither paper uses our log statistic: both fit the K shape by the method of moments (Abraham and Lyons 2002 App. B;
Lyons and Abraham 1999 p. 1309), and neither prints a finite-sample bias correction.

Steps (ours):
1. De-trend: the mean reverberation power falls with range (spreading, absorption, grazing), and a range trend
   would read as heavy tails. Each range row is divided by the mean over bearings and pings of the rows within
   `detrend_rows` of it (an annulus), after `exclude_targets_mask` cells are taken out.
2. Shape: nu from both statistics; the log statistic (robust to a few bright cells) is the estimate, the moment
   one a cross-check. Bootstrap over pings and blocks of bearings gives a 95 % interval. nu above `rayleigh_nu`
   (30) is reported as Rayleigh (`k_shape: null`, the scenario default).
3. Correlation length: the texture covariance C_tau(l) = Cov(I(0), I(l)) at lags beyond the speckle cell, normalised
   by the texture variance <I>^2 / nu; `texture_corr_m` is the e^-1 lag in metres, along range (dr) and across
   (r dtheta) averaged. This is the separable (range, cross-range) form of the world-projected 2-D autocorrelation:
   a simplification (ours), adequate when the texture is isotropic.
4. Decorrelation time: the lag-1 cross-ping correlation of the texture at the same cells, for frames that are on
   one world grid (a static sonar, or frames registered beforehand): tau_s = -dt / ln(rho). Not computed for a
   moving sonar's unregistered frames (`texture_tau_s: None`, with the reason).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, kve, polygamma

TRIGAMMA_1 = float(np.pi ** 2 / 6.0)
RAYLEIGH_NU = 30.0


def nu_from_moment(m2: float) -> float | None:
    """nu from <I^2>/<I>^2; None (Rayleigh or lighter) when m2 <= 2."""
    if not np.isfinite(m2) or m2 <= 2.0:
        return None
    return float(1.0 / (0.5 * m2 - 1.0))


def nu_from_log_variance(v: float) -> float | None:
    """nu from Var(ln I) = psi'(1) + psi'(nu); None when Var(ln I) <= psi'(1) (Rayleigh)."""
    target = float(v) - TRIGAMMA_1
    if not np.isfinite(target) or target <= 1.0e-6:
        return None
    f = lambda nu: float(polygamma(1, nu)) - target                    # noqa: E731
    lo, hi = 1.0e-3, 1.0e6
    if f(hi) > 0.0:
        return float(hi)
    if f(lo) < 0.0:
        return float(lo)
    return float(brentq(f, lo, hi, xtol=1e-10, rtol=1e-10))


def k_exceedance(x, nu: float) -> np.ndarray:
    """P(I > x) for unit-mean K-distributed intensity of shape nu."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-300)
    z = 2.0 * np.sqrt(nu * x)
    # 2 / Gamma(nu) (nu x)^(nu/2) K_nu(z), with K_nu(z) = kve(nu, z) e^-z, in logs for large nu or x
    log_p = np.log(2.0) - gammaln(nu) + 0.5 * nu * np.log(nu * x) + np.log(np.maximum(kve(nu, z), 1e-300)) - z
    return np.clip(np.exp(log_p), 0.0, 1.0)


def k_median_ratio(nu: float | None) -> float:
    """The median of unit-mean K intensity of shape nu over the median of unit-mean exponential (Rayleigh) intensity,
    ln 2: the factor by which a median-based level reads a K seabed low against a Rayleigh basis of the same mean
    power (sonar-s9mc). The CDF it inverts is Lyons and Abraham (1999) Table I (confirmed); the median, solved from
    P(I > m) = 1/2, is ours (neither paper prints it). 1.0 for nu None (Rayleigh) or
    nu >= 1e4 (the K law tends to the exponential as nu grows; at nu 9999 the ratio is 1 - 6.5e-5). Values: nu 1
    0.5700 (-2.44 dB), nu 2.5 0.7834 (-1.06 dB; 2 M Monte-Carlo draws -1.065 dB), nu 6 -0.46 dB, nu 30 -0.09 dB."""
    if nu is None or not np.isfinite(nu) or nu >= 1.0e4:
        return 1.0
    nu = float(nu)
    if nu <= 0.0:
        raise ValueError("k_shape must be positive")
    if nu <= 100.0:
        f = lambda m: float(k_exceedance(m, nu)) - 0.5                 # noqa: E731
    else:                                                               # Bessel form underflows: P = E_tau[exp(-m / tau)]
        from scipy.integrate import quad
        from scipy.stats import gamma as gamma_dist
        lo, hi = gamma_dist.ppf([1e-12, 1.0 - 1e-12], nu, scale=1.0 / nu)
        f = lambda m: quad(lambda t: gamma_dist.pdf(t, nu, scale=1.0 / nu) * np.exp(-m / t), lo, hi,   # noqa: E731
                           epsabs=1e-13, epsrel=1e-11, limit=200)[0] - 0.5
    return float(brentq(f, 1.0e-12, 50.0, xtol=1e-14, rtol=1e-12)) / float(np.log(2.0))


def _mixed_log_moments(nu: float, s: np.ndarray):
    """E and Var of ln(s tau + 1 - s), tau ~ Gamma(nu, 1/nu), for each share in `s` (sonar-s9mc, ours): exact at s = 1
    (psi(nu) - ln nu, psi'(nu)), otherwise Gauss-Legendre over the gamma's probability (tau = its quantile; the
    integrand is bounded below by ln(1 - s))."""
    from scipy.special import digamma, gammaincinv
    s = np.asarray(s, dtype=float)
    mean, var = np.empty(s.shape), np.empty(s.shape)
    pure = s >= 1.0 - 1e-9
    mean[pure], var[pure] = float(digamma(nu) - np.log(nu)), float(polygamma(1, nu))
    if np.any(~pure):
        q, w = np.polynomial.legendre.leggauss(256)
        q, w = 0.5 * (q + 1.0), 0.5 * w
        x = gammaincinv(nu, q)
        g = np.log(s[~pure, None] * x[None, :] / nu + 1.0 - s[~pure, None])
        m = g @ w
        mean[~pure], var[~pure] = m, (g ** 2) @ w - m ** 2
    return mean, var


def nu_from_log_variance_mixed(v: float, share) -> float | None:
    """nu from the pooled Var(ln I) of rows whose intensity is (s tau + 1 - s) E: a K component carrying the share s
    of each row's power plus a Rayleigh component (noise or another boundary) carrying 1 - s, added in amplitude
    (sonar-s9mc; ours). Given tau, both are complex Gaussian, so I = (s tau + 1 - s) E with E unit exponential, and
    over rows of shares s_r (each detrended to unit mean) Var(ln I) = psi'(1) + mean_r V(s_r) + var_r M(s_r), M and V
    the mean and variance of ln(s tau + 1 - s). Solved for nu; equals `nu_from_log_variance` when every s is 1.
    None when even nu -> infinity (Rayleigh) explains `v`."""
    sh = np.clip(np.asarray(share, dtype=float).ravel(), 1e-6, 1.0)
    vals, counts = np.unique(np.round(sh, 3), return_counts=True)
    wts = counts / counts.sum()

    def model(nu):
        m, var = _mixed_log_moments(nu, vals)
        return TRIGAMMA_1 + float(wts @ var) + float(wts @ (m - wts @ m) ** 2)

    if not np.isfinite(v) or v <= model(1.0e4):
        return None
    lo, hi = 0.05, 1.0e4
    if model(lo) < v:
        return float(lo)
    return float(brentq(lambda nu: model(nu) - v, lo, hi, xtol=1e-8, rtol=1e-8))


def ks_distance(samples, nu: float | None) -> float:
    """Kolmogorov-Smirnov distance of unit-mean samples from the K CDF (exponential for nu None)."""
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    cdf = 1.0 - (np.exp(-s) if nu is None else k_exceedance(s, nu))
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - cdf), np.max(cdf - (i - 1) / n)))


@dataclass
class KClutterFit:
    k_shape: float | None                  # nu; None: Rayleigh (nu > rayleigh_nu or no excess)
    k_shape_log: float | None
    k_shape_moment: float | None
    k_shape_ci95: tuple | None
    normalised_moment: float
    log_variance: float
    ks_k: float
    ks_rayleigh: float
    texture_corr_m: float | None
    texture_tau_s: float | None
    cells: int
    notes: list = field(default_factory=list)
    k_shape_uncorrected: float | None = None   # the log-variance shape before the row-share correction (sonar-s9mc)
    mean_share_squared: float | None = None    # mean over the rows of the first boundary's share squared, if given

    def overrides(self, item: int = 0) -> dict:
        """Scenario overrides for reverberation item `item` (the keys D-371 reads)."""
        out: dict = {"k_shape": None if self.k_shape is None else round(float(self.k_shape), 3)}
        if self.k_shape is not None and self.texture_corr_m is not None:
            out["correlation_length_m"] = round(float(self.texture_corr_m), 2)
        if self.k_shape is not None and self.texture_tau_s is not None:
            out["decorrelation_time_s"] = round(float(self.texture_tau_s), 3)
        return {"reverberation_item": int(item), **out}

    def summary(self) -> dict:
        return {"k_shape": self.k_shape, "k_shape_log": self.k_shape_log, "k_shape_moment": self.k_shape_moment,
                "k_shape_ci95": None if self.k_shape_ci95 is None else [float(v) for v in self.k_shape_ci95],
                "normalised_moment": self.normalised_moment, "ks_k": self.ks_k, "ks_rayleigh": self.ks_rayleigh,
                "texture_corr_m": self.texture_corr_m, "texture_tau_s": self.texture_tau_s, "cells": self.cells,
                "k_shape_uncorrected": self.k_shape_uncorrected, "mean_share_squared": self.mean_share_squared}


def detrend(frames, *, detrend_rows: int = 25, mask=None) -> np.ndarray:
    """frames [P, R, B] of intensity divided by the annulus mean around each range row (NaN where masked)."""
    x = np.asarray(frames, dtype=np.float64).copy()
    if mask is not None:
        x[np.broadcast_to(np.asarray(mask, dtype=bool), x.shape)] = np.nan
    row_sum = np.nansum(x, axis=(0, 2))
    row_n = np.sum(np.isfinite(x), axis=(0, 2)).astype(float)
    h = int(detrend_rows)
    k = np.ones(2 * h + 1)
    # "full" then the centred slice: mode="same" returns max(rows, 2h + 1) values, which broke frames with fewer
    # than 2h + 1 rows (project audit 2026-12)
    mean = (np.convolve(row_sum, k, mode="full")[h:h + len(row_sum)]
            / np.maximum(np.convolve(row_n, k, mode="full")[h:h + len(row_n)], 1.0))
    return x / np.where(mean > 0.0, mean, np.nan)[None, :, None]


def _shape(u):
    u = u[np.isfinite(u) & (u > 0.0)]
    m2 = float(np.mean(u ** 2) / np.mean(u) ** 2)
    lv = float(np.var(np.log(u)))
    return m2, lv, nu_from_moment(m2), nu_from_log_variance(lv)


def _corr_length(u, nu, step_m, min_lag: int, axis: int, max_lag: int) -> float | None:
    """e^-1 lag (m) of the texture autocovariance along `axis` of u [P, R, B]."""
    var_tau = 1.0 / nu
    for lag in range(max(1, min_lag), max_lag + 1):
        a = np.take(u, np.arange(0, u.shape[axis] - lag), axis=axis)
        b = np.take(u, np.arange(lag, u.shape[axis]), axis=axis)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 100:
            return None
        cov = float(np.mean(a[ok] * b[ok]) - np.mean(a[ok]) * np.mean(b[ok]))
        if cov / var_tau < np.exp(-1.0):
            # linear between this lag and the one before
            if lag > max(1, min_lag):
                prev = lag - 1
                a0 = np.take(u, np.arange(0, u.shape[axis] - prev), axis=axis)
                b0 = np.take(u, np.arange(prev, u.shape[axis]), axis=axis)
                ok0 = np.isfinite(a0) & np.isfinite(b0)
                c0 = float(np.mean(a0[ok0] * b0[ok0]) - np.mean(a0[ok0]) * np.mean(b0[ok0])) / var_tau
                c1 = cov / var_tau
                frac = (c0 - np.exp(-1.0)) / max(c0 - c1, 1e-12)
                return float((prev + frac) * step_m)
            return float(lag * step_m)
    return None


def fit_k_clutter_texture(frames, ranges_m, bearings_rad, *, exclude_targets_mask=None, ping_times_s=None,
                          registered: bool = False, detrend_rows: int = 25, speckle_range_m: float | None = None,
                          speckle_bearing_rad: float | None = None, rayleigh_nu: float = RAYLEIGH_NU, bootstrap: int = 200,
                          seed: int = 0, row_share=None, tile_corr_lengths: float = 4.0) -> KClutterFit:
    """K shape, texture correlation length and decorrelation time of reverberation intensity frames [P, R, B]
    (power, not dB; ranges in m, bearings in rad). `speckle_range_m` / `speckle_bearing_rad`: the resolution cell,
    lags inside which the speckle itself is correlated (default: the lag where the intensity autocorrelation first
    falls below twice the texture's). `registered`: frames share one world grid (static sonar) so the cross-ping
    correlation measures the texture's decorrelation time.

    `row_share` (one value per range row, 0 to 1; sonar-s9mc): the share of each row's mean power that the K boundary
    carries, the rest Rayleigh (noise, another boundary). The two add in amplitude, so a row reads as K texture
    s tau + 1 - s, whose shape is about nu / s^2: a band that reaches rows at s 0.8 reads a K bed of 2.5 near 3.
    Given the shares, `k_shape` is solved from the pooled log variance with that model (`nu_from_log_variance_mixed`)
    and the uncorrected value is kept in `k_shape_uncorrected`; `k_shape_moment` is multiplied by the mean of s^2
    (exact for the pooled normalised moment: <u^2> = 2 (1 + mean(s^2) / nu)). None: every row is the boundary's
    alone, as before. The 95 % interval is a block bootstrap over tiles `tile_corr_lengths` texture correlation
    lengths wide in range and bearing, all pings kept together (the texture is shared by the pings), when that length
    is found; otherwise over pings and blocks of bearings as before. Tile size (ours, measured on the hidden-K scene,
    seeds 1, 4, 99): the interval widens with the tile up to 3-4 lengths and then stops (seed 4: 2.20-2.43 at 1,
    2.13-2.51 at 2, 2.08-2.59 at 3, 2.11-2.59 at 4), as tiles become independent; 4 is the default. With few tiles
    (a short band) the interval is coarse."""
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    r = np.asarray(ranges_m, dtype=float)
    b = np.asarray(bearings_rad, dtype=float)
    u = detrend(x, detrend_rows=detrend_rows, mask=exclude_targets_mask)
    notes = []
    m2, lv, nu_m, nu_l = _shape(u.ravel())
    nu = nu_l
    s2 = None
    to_nu = nu_from_log_variance
    if row_share is not None:
        share = np.clip(np.asarray(row_share, dtype=float).ravel(), 1e-6, 1.0)
        if share.shape != (u.shape[1],):
            raise ValueError(f"row_share needs one value per range row ({u.shape[1]}), not {share.shape}")
        s2 = float(np.mean(share ** 2))
        nu = nu_from_log_variance_mixed(lv, share)
        nu_m = None if nu_m is None else nu_m * s2
        # the bootstrap's inverse: the mixed model on a grid of nu (monotone in nu), interpolated
        grid = np.geomspace(0.05, 1.0e4, 300)
        vals, counts = np.unique(np.round(share, 3), return_counts=True)
        wts = counts / counts.sum()
        model = np.array([TRIGAMMA_1 + float(wts @ v) + float(wts @ (m - wts @ m) ** 2)
                          for m, v in (_mixed_log_moments(g, vals) for g in grid)])
        to_nu = lambda v: None if v <= model[-1] else float(np.exp(np.interp(-v, -model, np.log(grid))))  # noqa: E731
    rng = np.random.default_rng(seed)
    ci = None
    nu_seen = nu_l                                  # the shape the rows show: for the KS distance and the lags
    if nu is not None and nu > rayleigh_nu:
        notes.append(f"nu {nu:.1f} above {rayleigh_nu:g}: Rayleigh")
        nu = None
    if nu is None:
        nu_seen = None
    flat = u[np.isfinite(u)].ravel()
    sub = flat[rng.choice(len(flat), size=min(len(flat), 20000), replace=False)]
    sub = sub / np.mean(sub)
    ks_k = ks_distance(sub, nu_seen) if nu_seen is not None else ks_distance(sub, None)
    ks_r = ks_distance(sub, None)
    corr, tau_s = None, None
    nu_true, nu = nu, nu_seen
    if nu is not None:
        dr = float(np.median(np.diff(r))) if len(r) > 1 else 1.0
        db = float(np.median(np.diff(b))) if len(b) > 1 else 1.0
        r_mid = float(np.median(r))

        def speckle_lag(axis, given, step):
            if given is not None:
                return int(np.ceil(float(given) / step))
            for lag in range(1, 200):
                a = np.take(u, np.arange(0, u.shape[axis] - lag), axis=axis)
                c = np.take(u, np.arange(lag, u.shape[axis]), axis=axis)
                ok = np.isfinite(a) & np.isfinite(c)
                if ok.sum() < 100:
                    return lag
                cov = float(np.mean(a[ok] * c[ok]) - np.mean(a[ok]) * np.mean(c[ok]))
                if cov < 2.0 / nu:
                    return lag
            return 200

        lr = speckle_lag(1, speckle_range_m, dr)
        lb = speckle_lag(2, speckle_bearing_rad, db)
        c_r = _corr_length(u, nu, dr, lr, 1, min(u.shape[1] - 1, 4000))
        c_b = _corr_length(u, nu, db * r_mid, lb, 2, u.shape[2] - 1)
        got = [c for c in (c_r, c_b) if c is not None]
        corr = float(np.mean(got)) if got else None
        if not got:
            notes.append("texture correlation did not fall to e^-1 inside the frames")
        if registered and x.shape[0] >= 2 and ping_times_s is not None:
            dt = float(np.median(np.diff(np.asarray(ping_times_s, dtype=float))))
            a, c = u[:-1], u[1:]
            ok = np.isfinite(a) & np.isfinite(c)
            rho = float((np.mean(a[ok] * c[ok]) - np.mean(a[ok]) * np.mean(c[ok])) * nu)
            if 0.0 < rho < 1.0:
                tau_s = float(-dt / np.log(rho))
            elif rho >= 1.0:
                notes.append("texture unchanged ping to ping: static (decorrelation_time_s null)")
            else:
                notes.append("no ping-to-ping texture correlation")
        elif not registered:
            notes.append("frames not registered to one world grid: texture_tau_s not estimated")
    if bootstrap and nu_true is not None:
        draws = []
        if corr is not None:
            # tiles of one correlation length in range and bearing, nearly independent texture patches; every ping
            # of a tile goes with it, since the pings share the texture
            tr = max(1, int(round(tile_corr_lengths * corr / dr)))
            tb = max(1, int(round(tile_corr_lengths * corr / max(db * r_mid, 1e-9))))
            r_t = np.array_split(np.arange(u.shape[1]), max(2, u.shape[1] // tr))
            b_t = np.array_split(np.arange(u.shape[2]), max(2, u.shape[2] // tb))
            tiles = [(a, c) for a in r_t for c in b_t]
            for _ in range(int(bootstrap)):
                pick = rng.integers(0, len(tiles), len(tiles))
                vals = np.concatenate([u[:, tiles[i][0]][:, :, tiles[i][1]].ravel() for i in pick])
                nb = to_nu(_shape(vals)[1])
                draws.append(np.inf if nb is None else nb)
        else:
            n_blk = max(2, u.shape[2] // 8)
            blocks = np.array_split(np.arange(u.shape[2]), n_blk)
            for _ in range(int(bootstrap)):
                pick_p = rng.integers(0, u.shape[0], u.shape[0])
                pick_b = np.concatenate([blocks[i] for i in rng.integers(0, n_blk, n_blk)])
                nb = to_nu(_shape(u[pick_p][:, :, pick_b].ravel())[1])
                draws.append(np.inf if nb is None else nb)
        ci = (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))
    return KClutterFit(k_shape=nu_true, k_shape_log=nu_l, k_shape_moment=nu_m, k_shape_ci95=ci, normalised_moment=m2,
                       log_variance=lv, ks_k=ks_k, ks_rayleigh=ks_r, texture_corr_m=corr, texture_tau_s=tau_s,
                       cells=int(np.isfinite(u).sum()), notes=notes,
                       k_shape_uncorrected=nu_l if row_share is not None else None, mean_share_squared=s2)
