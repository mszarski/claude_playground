"""sim/reverb.py reverberation_power as it was before sonar-0kor (python/gpusonar/sim/reverb.py at be72c2b): every
pair of arrival slots over every ring. Kept as the reference the faster loop is held to bit for bit
(tests/python/test_reverb_setup_speed.py)."""
import numpy as np


def reverberation_power(provider, source, boundary_z: float, times: np.ndarray,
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
    es = provider.eigenrays(source, pts)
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
        azimuths, tx_gain, rx_gain = pattern
        ca, sa = np.cos(azimuths)[:, None, None], np.sin(azimuths)[:, None, None]
        lx, ly, lz = es.launch[None, :, :, 0], es.launch[None, :, :, 1], es.launch[None, :, :, 2]
        # Each path leaves (and, by reciprocity, returns) along its launch direction,
        # turned to the sector's azimuth.
        d = np.stack([lx * ca - ly * sa, lx * sa + ly * ca, np.broadcast_to(lz, (len(azimuths),) + lz.shape[1:])], axis=-1)
        w_tx, w_rx = tx_gain(d), rx_gain(d)                # [M, rings, k]
        out = np.zeros((len(azimuths), len(times)))
        cols = np.arange(len(azimuths))[:, None]
        for i in range(k):
            for j in range(k):
                t = es.delay[:, i] + es.delay[:, j]
                p = a2[:, i] * a2[:, j] * strength(graze[:, i], graze[:, j]) * area
                if absorption_db_per_m:
                    p = p * 10.0 ** (-absorption_db_per_m * c * t / 10.0)
                idx = np.rint((t - times[0]) / dt).astype(int)
                ok = (idx >= 0) & (idx < len(times)) & (p > 0)
                if not ok.any():
                    continue
                np.add.at(out, (cols, idx[ok][None, :]), p[ok][None, :] * w_tx[:, ok, i] * w_rx[:, ok, j])
        return out
    for i in range(k):
        for j in range(k):
            t = es.delay[:, i] + es.delay[:, j]
            p = a2[:, i] * a2[:, j] * strength(graze[:, i], graze[:, j]) * area
            if absorption_db_per_m:
                p = p * 10.0 ** (-absorption_db_per_m * c * t / 10.0)
            idx = np.rint((t - times[0]) / dt).astype(int)
            ok = (idx >= 0) & (idx < len(times)) & (p > 0)
            np.add.at(power, idx[ok], p[ok])
    return power
