"""Reverberation power from a seabed with relief (sim/bathymetry.py): the calculation of
reverb_bistatic.py with every cell at its own depth.

Per cell (azimuth sector x range ring about the receiver's ground point, at the horizontal
position (x, y)) and per pair of eigenrays (q from the transmitter, p from the receiver):

    position   R = (x, y, D(x, y))
    time       T_q(R) + T_p(R)                    eigenrays to the cell itself
    area       r dr dphi sqrt(1 + |grad D|^2)     the facet's true area
    grazing    sin g_q = -a_q . n,  sin g_p = -a_p . n     angles to the facet (n its unit
               normal into the water, a the rays' unit vectors of travel on arrival);
               a facet turned away from either ray (sin g <= 0) returns nothing
    azimuth    angle between the projections of a_q and of -a_p on the facet's plane
    shadow     a cell hidden from a platform by nearer relief returns nothing on that leg
    direction, Doppler   from the rays at the platforms towards the true cell, as before

What the eigenrays over relief are:

* Paths that do not touch the bottom before the cell (direct, and surface-reflected) are
  exact for the image-source and free-field providers: the cell is a point in the water.
* Paths with a bottom bounce before the cell are not image paths over a bed that is not
  flat. By default they are left out (`bottom_bounces="exclude"`: what remains is exact,
  and what is lost is small while the range is within a water depth or two and grows to
  several dB in a shallow waveguide with a reflective bed). `bottom_bounces="flat"` keeps
  them as the provider gives them, that is with the earlier bounces off the provider's own
  flat bottom and only the last incidence on the true facet: right in the limit of a
  level bed, an approximation over gentle relief, not shadowed.
* A provider that can trace rays over a depth profile of its own (`along_profile`: the
  Bellhop provider) is used N x 2-D instead: one profile, and one run, per azimuth sector
  along the radial from the platforms, with all its paths (bottom bounces and blocking by
  the relief are then Bellhop's). Both platforms must be over the same ground point, since
  a profile is laid out from the source. Out-of-plane reflection is not modelled.
* Shadowing is tested along the straight line from each path's apparent origin (the
  platform, or its image in the surface) to the cell: exact for straight rays; for a
  refracting provider it is skipped for the paths whose apparent origin is not one point.
"""

from __future__ import annotations

import numpy as np

from . import reverb_bistatic as rb
from .bathymetry import Bathymetry, cross_bearing_slope, out_of_plane_turn
from .propagation import EigenrayProvider

# Slope (rise over run) by which nearer relief must stand above the line of sight to shadow a
# cell: 0.2 mrad, 0.2 m at 1 km. Absorbs the interpolation of the horizon between azimuths.
SHADOW_TOLERANCE = 2e-4

# The cross-slope warning of an N x 2-D run (docs/tasks/PROPAGATION_3D.md, option B; ours). A ray grazing the bed at
# CROSS_SLOPE_GRAZING_DEG leaves its bearing's vertical plane by phi = atan(tan g sin 2 alpha) where the bed slopes
# by alpha across the bearing (bathymetry.out_of_plane_turn); a bearing is flagged where phi exceeds
# CROSS_SLOPE_TURN_DEG somewhere along it. 10 degrees: the energy that carries beyond a few water depths in the
# shipped eigenray waters travels below the bottom's critical angle (20 to 28 degrees for 1600 to 1700 m/s under
# 1500 m/s), and 10 degrees is the middle of that span. 1.8 degrees: half the 3.6 degree receive beam of the two
# long-range arrays (flank_32 at 8 kHz, flank_long_range at 5 kHz: the arrays that use this tier). Over the
# seamount of test_seamount_3d.py this flags the bearings from -16 to +2 and +10 to +30 degrees (the flanks, where
# Bellhop3D's 3-D field is up to 3.6 dB below N x 2-D, D-149/D-197) and not -20, +6 (the summit's line) or +32.
CROSS_SLOPE_GRAZING_DEG = 10.0
CROSS_SLOPE_TURN_DEG = 1.8
CROSS_SLOPE_BEAMWIDTH_DEG = 3.6


def cross_slope_report(bathymetry: Bathymetry, origin, azimuths, max_range: float, step: float = 10.0,
                       grazing_deg: float = CROSS_SLOPE_GRAZING_DEG, turn_deg: float = CROSS_SLOPE_TURN_DEG,
                       beamwidth_deg: float = CROSS_SLOPE_BEAMWIDTH_DEG) -> dict:
    """Where an N x 2-D run about the horizontal `origin` misses horizontal refraction by the bed: per bearing
    (`azimuths`, radians) the largest cross-bearing slope (degrees) within `max_range`, the largest cross-slope across
    the horizontal `-3 dB` beam swath `[-0.5 * beamwidth_deg, +0.5 * beamwidth_deg]` (`max_swath_cross_slope_deg`),
    the inward lateral wall slope across the swath (`channeling_focus_deg`, positive in a canyon/trough where both
    walls turn paths towards the bearing), the bounce-cycle-averaged net cross-slope (`net_cross_slope_deg`, over one
    skip distance `2 D / tan g` so antisymmetric localized sills narrower than a bounce cancel), and the resulting
    out-of-plane turns (`turn_deg` single-bounce on the bearing; `effective_turn_deg` over the swath and bounce cycle).
    `flagged` marks bearings whose `effective_turn_deg` exceeds `turn_deg`."""
    az = np.atleast_1d(np.asarray(azimuths, dtype=float))
    r = np.arange(0.0, float(max_range) + step, step)
    g = np.radians(float(grazing_deg))
    bw = np.radians(float(beamwidth_deg))
    offsets = np.linspace(-0.5, 0.5, 5) * bw if bw > 0.0 else np.array([0.0])
    slope, swath_max, focus_peak, net_slope, eff_turn = [], [], [], [], []
    for a in az:
        swath = np.stack([cross_bearing_slope(bathymetry, origin, float(a + da), r) for da in offsets], axis=0)
        s0 = swath[len(offsets) // 2]
        slope.append(float(np.abs(s0).max()))
        swath_max.append(float(np.abs(swath).max()))
        focus_r = np.maximum(0.5 * (swath[0] - swath[-1]), 0.0) if len(offsets) > 1 else np.zeros_like(r)
        focus_peak.append(float(focus_r.max()))
        d0 = bathymetry.depth(float(origin[0]) + r * np.cos(a), float(origin[1]) + r * np.sin(a))
        skip = 2.0 * max(abs(float(np.median(d0))), float(step)) / max(float(np.tan(g)), 1e-6)
        win = max(1, min(len(r), int(round(skip / float(step)))))
        ker = np.ones(win) / win
        s_cyc = float(np.abs(np.convolve(swath.mean(axis=0), ker, mode="valid")).max())
        f_cyc = float(np.maximum(np.convolve(focus_r, ker, mode="valid"), 0.0).max())
        net_slope.append(s_cyc)
        t_net = float(np.degrees(np.abs(out_of_plane_turn(s_cyc, g))))
        t_foc = float(np.degrees(np.abs(out_of_plane_turn(f_cyc, g))))
        eff_turn.append(max(t_net, t_foc))
    slope_arr = np.asarray(slope)
    turn = np.degrees(np.abs(out_of_plane_turn(slope_arr, g)))
    eff_turn_arr = np.asarray(eff_turn)
    return dict(azimuth_deg=np.degrees(az), slope_deg=np.degrees(np.arctan(slope_arr)),
                max_swath_cross_slope_deg=np.degrees(np.arctan(np.asarray(swath_max))),
                channeling_focus_deg=np.degrees(np.arctan(np.asarray(focus_peak))),
                net_cross_slope_deg=np.degrees(np.arctan(np.asarray(net_slope))),
                turn_deg=turn, effective_turn_deg=eff_turn_arr, flagged=eff_turn_arr > turn_deg,
                grazing_deg=float(grazing_deg), threshold_deg=float(turn_deg), beamwidth_deg=float(beamwidth_deg))


class Horizon:
    """What a point at `origin` can see of the bed: for directions about it, the lowest
    line-of-sight slope (depth below the origin over horizontal distance) that clears all
    the relief nearer than each distance."""

    def __init__(self, origin, bathymetry: Bathymetry, max_distance: float, step: float, n_azimuth: int):
        self.origin = np.asarray(origin, dtype=float)
        self.step, self.n_az = float(step), int(n_azimuth)
        n_d = int(np.ceil(max_distance / step)) + 3
        self.distance = (np.arange(n_d) + 0.5) * step
        az = np.arange(self.n_az) * 2.0 * np.pi / self.n_az
        x = self.origin[0] + self.distance[None, :] * np.cos(az)[:, None]
        y = self.origin[1] + self.distance[None, :] * np.sin(az)[:, None]
        slope = (bathymetry.depth(x, y) - self.origin[2]) / self.distance[None, :]
        # clear[a, i]: the least slope among the samples at least two steps nearer than i.
        running = np.minimum.accumulate(slope, axis=1)
        self.clear = np.full_like(slope, np.inf)
        self.clear[:, 2:] = running[:, :-2]

    def visible(self, x, y, z) -> np.ndarray:
        dx, dy = x - self.origin[0], y - self.origin[1]
        d = np.hypot(dx, dy)
        slope = (z - self.origin[2]) / np.maximum(d, 1e-9)
        i = np.clip(np.floor(d / self.step).astype(int), 0, len(self.distance) - 1)
        a = (np.arctan2(dy, dx) % (2.0 * np.pi)) / (2.0 * np.pi) * self.n_az
        a0 = np.floor(a).astype(int) % self.n_az
        fa = a - np.floor(a)
        # The horizon between the two neighbouring directions, linearly.
        c0, c1 = self.clear[a0, i], self.clear[(a0 + 1) % self.n_az, i]
        both = np.isfinite(c0) & np.isfinite(c1)
        clear = np.where(both, np.where(both, c0, 0.0) * (1.0 - fa) + np.where(both, c1, 0.0) * fa, np.inf)
        return slope <= clear + SHADOW_TOLERANCE


# Bearings whose sector providers are made in one call (reverberation over relief with a provider that can batch
# sectors, `prefetch_sectors`; sonar-pygu): enough for OpenMP over the sectors, few enough to hold their arrivals.
PREFETCH_SECTORS = 8


def _gridded_eigenrays(provider, platform, pts):
    """Eigenrays to bed cells from a provider that looks arrivals up on a depth grid (Bellhop):
    asked for half a grid step above the bed so that the node used is in the water, with the
    delay carried down to the bed along each arrival."""
    dz = float(provider.depths[1] - provider.depths[0]) if len(provider.depths) > 1 else 0.0
    query = pts - np.array([0.0, 0.0, 0.5 * dz])
    if hasattr(provider, "batched_eigenrays"):
        es = provider.batched_eigenrays(platform, query)
    else:
        es = provider.eigenrays(platform, query)
    es.delay = es.delay + 0.5 * dz * es.arrival[:, :, 2] / es.sound_speed
    return es


def _refracted_with_bed(provider):
    """The `refracted` provider under any wrappers when it carries a bed that is not level (sonar-mrjd), else None."""
    seen = 0
    while provider is not None and seen < 8:
        if getattr(provider, "tier", "") == "refracted":
            return provider if getattr(provider, "bed", None) is not None else None
        provider = getattr(provider, "inner", None) or getattr(provider, "reverberation_provider", None)
        seen += 1
    return None


def _leg(provider, platform, pts, normals, bathymetry, shadowing, horizon_args, cache, bottom_bounces):
    """One leg to the cells `pts` [N, 3]: for the usable paths, |amplitude|^2 (zero where the
    path does not light the facet), delay, sin(grazing) on the facet, the launch and arrival
    unit vectors."""
    if getattr(provider, "relief_aware", False):
        es = _gridded_eigenrays(provider, platform, pts)
        shadowing = False                                          # the provider traced the relief
        if bottom_bounces is None:
            bottom_bounces = "include"
    else:
        if bottom_bounces is None:
            bottom_bounces = "exclude"
        bed_tier = _refracted_with_bed(provider)
        if bed_tier is not None and bottom_bounces == "exclude":
            # the refracted tier over this bed (sonar-mrjd): its paths that touch no bed are traced over the relief
            # (a cell behind a crest loses the path the crest blocks); the bed-bounce paths, left out here, are not
            # looked for
            with bed_tier.bed_bounces(False):
                es = provider.eigenrays(platform, pts)
        else:
            es = provider.eigenrays(platform, pts)
    use = es.valid
    if bottom_bounces == "exclude":
        use = use & (es.n_bottom == 0)
    sin_g = -np.einsum("nkc,nc->nk", es.arrival, normals)
    lit = use & (sin_g > 0.0)
    keep = lit.any(axis=0)
    lit, sin_g = lit[:, keep], sin_g[:, keep]
    arrival, launch, delay = es.arrival[:, keep], es.launch[:, keep], es.delay[:, keep]
    n_bot = es.n_bottom[:, keep]
    if shadowing:
        for k in range(lit.shape[1]):
            rows = lit[:, k] & (n_bot[:, k] == 0)
            if not rows.any():
                continue
            # Straight rays: every cell sees the path come from one point.
            apparent = pts[rows] - arrival[rows, k] * (es.sound_speed * delay[rows, k])[:, None]
            origin = np.median(apparent, axis=0)
            if np.abs(apparent - origin).max() > 0.5:
                continue                                   # a refracted path: no straight line to test
            key = tuple(np.round(origin, 3))
            if key not in cache:
                cache[key] = Horizon(origin, bathymetry, *horizon_args)
            lit[rows, k] &= cache[key].visible(pts[rows, 0], pts[rows, 1], pts[rows, 2])
    a2 = np.where(lit, np.abs(es.amplitude[:, keep]) ** 2, 0.0)
    return dict(a2=a2, delay=delay, sin_g=np.clip(sin_g, 0.0, 1.0), arrival=arrival, launch=launch)


def directional_power(provider: EigenrayProvider, tx, rx, bathymetry: Bathymetry, times: np.ndarray,
                      azimuths: np.ndarray, *, frequency: float, mu_db: float = -29.0, strength=None,   # bottom.DEFAULT_LAMBERT_MU_DB (D-89)
                      tx_velocity=(0.0, 0.0, 0.0), rx_velocity=(0.0, 0.0, 0.0), tx_gain=None, rx_gain=None,
                      absorption_db_per_m: float = 0.0, max_range: float | None = None, min_range: float = 0.0,
                      ring_width: float | None = None, n_elevation: int = 1, strength_map=None,
                      subsamples: int = 1, scatterer_velocity=None, scatterer_rms_speed: float = 0.0,
                      scatterer_rms_vertical_speed: float = 0.0, shadowing: bool = True,
                      bottom_bounces: str | None = None, include_multi_bounce: bool = False,
                      doppler_resolution: float | None = None, max_doppler_bins: int = 128) -> dict:
    """As `reverb_bistatic.directional_power` (same arguments and result), for a bed given by
    `bathymetry` instead of a flat boundary at one depth. `bottom_bounces`: "exclude",
    "flat", or "include" (`include_multi_bounce=True` maps `"exclude"` to `"include"`)."""
    if bottom_bounces is None:
        effective_bounces = "include" if include_multi_bounce else None
    else:
        if bottom_bounces not in ("exclude", "flat", "include"):
            raise ValueError("bottom_bounces: use 'exclude', 'flat', or 'include'")
        effective_bounces = "include" if (include_multi_bounce and bottom_bounces == "exclude") else bottom_bounces
    moving = scatterer_velocity is not None and bool(np.any(np.asarray(scatterer_velocity, dtype=float)))
    random_motion = scatterer_rms_speed > 0.0 or scatterer_rms_vertical_speed > 0.0
    tx, rx = np.asarray(tx, dtype=float), np.asarray(rx, dtype=float)
    vt, vr = np.asarray(tx_velocity, dtype=float), np.asarray(rx_velocity, dtype=float)
    azimuths = np.asarray(azimuths, dtype=float)
    n_az, n_el, n_t = len(azimuths), int(n_elevation), len(times)
    if n_el < 1 or subsamples < 1:
        raise ValueError("n_elevation and subsamples must be at least 1")
    dphi = 2.0 * np.pi / n_az
    dt = times[1] - times[0]
    c = provider.sound_speed
    separation = float(np.hypot(tx[0] - rx[0], tx[1] - rx[1]))
    r_max = max_range or 0.5 * c * (times[-1] + dt) + 0.5 * separation
    dr = ring_width or 0.25 * c * dt
    rings = np.arange(min_range + 0.5 * dr, r_max, dr)
    out = dict(power=np.zeros((n_az, n_el, n_t)), direction=np.zeros((n_az, n_el, 3)), doppler=np.zeros((n_az, n_el)),
               spread=np.zeros((n_az, n_el)), elevation_bin=np.full((n_az, n_el), -1, dtype=np.int64))
    if len(rings) == 0:
        return out
    for name, platform in (("transmitter", tx), ("receiver", rx)):
        if float(bathymetry.depth(platform[0], platform[1])) <= platform[2]:
            raise ValueError(f"reverberation over relief: the {name} is below the seabed")
    if strength is None:
        mu = 10.0 ** (mu_db / 10.0)
        scatter = lambda s_in, s_out, az: mu * s_in * s_out                          # noqa: E731
    elif rb.takes_azimuth(strength):
        scatter = lambda s_in, s_out, az: strength(np.arcsin(s_in), np.arcsin(s_out), az())   # noqa: E731
    else:
        scatter = lambda s_in, s_out, az: strength(np.arcsin(s_in), np.arcsin(s_out))         # noqa: E731
    horizon_args = (rings[-1] + separation + 2.0 * dr, dr, max(720, 4 * n_az * subsamples))
    horizons: dict = {}
    v_s = np.asarray(scatterer_velocity, dtype=float) if moving else np.zeros(3)
    total = rb.ComponentSum(n_az, n_el, n_t, rb.doppler_bins(
        frequency, c, (np.linalg.norm(vt), np.linalg.norm(vr), np.linalg.norm(v_s)), doppler_resolution, max_doppler_bins))
    per_chunk = max(1, rb.CHUNK_CELLS // (4 * len(rings)))
    fan = hasattr(provider, "along_profile")
    has_ocean_3d = False
    quantize_ocean_3d = True
    if fan:
        from collections import OrderedDict
        per_chunk = 1                                              # one bearing, one depth profile, at a time
        _warn_cross_slope(provider, bathymetry, rx, azimuths, rings[-1])
        base_provider = provider
        ocean_3d = getattr(base_provider, "ocean_3d", None)
        has_ocean_3d = ocean_3d is not None and ocean_3d.is_active and hasattr(base_provider, "sector_provider_for")
        if has_ocean_3d:
            quantize_ocean_3d = dphi < np.radians(ocean_3d.azimuth_step_deg) - 1.0e-6
        profile_step = float(min(getattr(provider, "ranges", [0.0, dr])[1] - getattr(provider, "ranges", [0.0, dr])[0], 10.0))
        profile_ranges = np.arange(0.0, rings[-1] + 2.0 * profile_step, profile_step)
        tx_profile_ranges = np.arange(0.0, rings[-1] + separation + 2.0 * profile_step, profile_step)
        n_tx_bins = n_az * subsamples
        tx_step = 2.0 * np.pi / n_tx_bins
        tx_fan_cache: OrderedDict[int, tuple[EigenrayProvider, np.ndarray]] = OrderedDict()
        tx_cache_limit = 16

        sector_memo: dict = {}                                      # this block's sector providers (sonar-pygu)

        def _sector_provider(origin_xy, bearing_rad: float, prof_ranges: np.ndarray):
            memo_key = (float(origin_xy[0]), float(origin_xy[1]), float(bearing_rad), len(prof_ranges))
            if memo_key in sector_memo:
                return sector_memo[memo_key]
            sector_memo[memo_key] = _new_sector_provider(origin_xy, bearing_rad, prof_ranges)
            return sector_memo[memo_key]

        def _prefetch_block(first_block: int):
            """The sectors of the next PREFETCH_SECTORS bearings, made in one call where the provider can (own tracer on
            the C++ engine: OpenMP over the sectors; sonar-pygu, wave 10): the same arrivals as one by one. The block's
            providers are held until the next block (memory stays bounded)."""
            sector_memo.clear()
            rx_provs, tx_provs = [], []
            for f in range(first_block, min(first_block + PREFETCH_SECTORS, n_az)):
                for sub in range(subsamples):
                    phi0 = float(azimuths[f] + ((sub + 0.5) / subsamples - 0.5) * dphi)
                    rx_provs.append(_sector_provider(rx[:2], phi0, profile_ranges)[0])
                    if separation > 1.0:
                        xs, ys = rx[0] + rings * np.cos(phi0), rx[1] + rings * np.sin(phi0)
                        az_tx = np.arctan2(ys - tx[1], xs - tx[0]) % (2.0 * np.pi)
                        for q_bin in np.unique(np.floor(az_tx / tx_step).astype(int) % n_tx_bins):
                            tx_provs.append(_tx_bin_provider(int(q_bin))[0])
            if separation > 1.0:
                base_provider.prefetch_sectors(rx_provs, [rx[2]])
                base_provider.prefetch_sectors(tx_provs, [tx[2]])
            else:
                base_provider.prefetch_sectors(rx_provs, [tx[2], rx[2]])

        def _new_sector_provider(origin_xy, bearing_rad: float, prof_ranges: np.ndarray):
            along = bathymetry.depth(origin_xy[0] + prof_ranges * np.cos(bearing_rad),
                                     origin_xy[1] + prof_ranges * np.sin(bearing_rad))
            if np.allclose(along, np.linspace(along[0], along[-1], len(along)), atol=1.0e-5):
                bty_profile = np.array([[0.0, float(along[0])], [float(prof_ranges[-1]), float(along[-1])]])
            else:
                bty_profile = np.column_stack([prof_ranges, along])
            if has_ocean_3d:
                prov_s = base_provider.sector_provider_for(
                    origin_xy, float(bearing_rad), profile=bty_profile, max_range=float(prof_ranges[-1]),
                    quantize=quantize_ocean_3d,
                )
            else:
                prov_s = base_provider.along_profile(bty_profile)
            return prov_s, along

        def _tx_bin_provider(q_bin: int):
            if q_bin in tx_fan_cache:
                tx_fan_cache.move_to_end(q_bin)
                return tx_fan_cache[q_bin]
            entry = _sector_provider(tx[:2], (q_bin + 0.5) * tx_step, tx_profile_ranges)
            tx_fan_cache[q_bin] = entry
            if len(tx_fan_cache) > tx_cache_limit:
                tx_fan_cache.popitem(last=False)
            return entry

        def _tx_leg_on_slice(q_bin: int, sub_pts: np.ndarray, sub_normals: np.ndarray):
            prov_b, along_b = _tx_bin_provider(q_bin)
            r_tx = np.hypot(sub_pts[:, 0] - tx[0], sub_pts[:, 1] - tx[1])
            z_slice = np.interp(r_tx, tx_profile_ranges, along_b)
            pts_slice = np.column_stack([sub_pts[:, 0], sub_pts[:, 1], z_slice])
            leg_b = _leg(prov_b, tx, pts_slice, sub_normals, bathymetry, shadowing, horizon_args, horizons, effective_bounces)
            if leg_b["delay"].shape[1] > 0:
                leg_b["delay"] = leg_b["delay"] + ((sub_pts[:, 2] - z_slice)[:, None] * leg_b["arrival"][:, :, 2]) / c
            return leg_b

    for first in range(0, n_az, per_chunk):
        if fan and first % PREFETCH_SECTORS == 0 and hasattr(base_provider, "prefetch_sectors"):
            _prefetch_block(first)
        sectors = np.arange(first, min(first + per_chunk, n_az))
        for sub in range(subsamples):
            phi = azimuths[sectors] + ((sub + 0.5) / subsamples - 0.5) * dphi
            x = (rx[0] + rings[None, :] * np.cos(phi)[:, None]).ravel()
            y = (rx[1] + rings[None, :] * np.sin(phi)[:, None]).ravel()
            pts = np.column_stack([x, y, bathymetry.depth(x, y)])
            normals = bathymetry.normal(x, y)
            cell = np.tile(rings * dr / subsamples, len(sectors)) * bathymetry.area_factor(x, y)
            if strength_map is not None:
                cell = cell * np.asarray(strength_map(x, y), dtype=float)
            if fan and separation > 1.0:
                rx_prov, _ = _sector_provider(rx[:2], float(phi[0]), profile_ranges)
                back = _leg(rx_prov, rx, pts, normals, bathymetry, shadowing, horizon_args, horizons, effective_bounces)
                az_tx = np.arctan2(pts[:, 1] - tx[1], pts[:, 0] - tx[0]) % (2.0 * np.pi)
                q_bins = np.floor(az_tx / tx_step).astype(int) % n_tx_bins
                unique_bins = np.unique(q_bins)
                if len(unique_bins) == 1:
                    forth = _tx_leg_on_slice(int(unique_bins[0]), pts, normals)
                else:
                    bin_legs = []
                    max_k = 0
                    for q_bin in unique_bins:
                        idx = np.flatnonzero(q_bins == q_bin)
                        leg_b = _tx_leg_on_slice(int(q_bin), pts[idx], normals[idx])
                        bin_legs.append((idx, leg_b))
                        max_k = max(max_k, leg_b["a2"].shape[1])
                    n_pts = len(pts)
                    forth = dict(
                        a2=np.zeros((n_pts, max_k)),
                        delay=np.zeros((n_pts, max_k)),
                        sin_g=np.zeros((n_pts, max_k)),
                        arrival=np.zeros((n_pts, max_k, 3)),
                        launch=np.zeros((n_pts, max_k, 3)),
                    )
                    if max_k > 0:
                        forth["arrival"][..., 2] = 1.0
                        forth["launch"][..., 0] = 1.0
                    for idx, leg_b in bin_legs:
                        kb = leg_b["a2"].shape[1]
                        if kb > 0:
                            forth["a2"][idx, :kb] = leg_b["a2"]
                            forth["delay"][idx, :kb] = leg_b["delay"]
                            forth["sin_g"][idx, :kb] = leg_b["sin_g"]
                            forth["arrival"][idx, :kb] = leg_b["arrival"]
                            forth["launch"][idx, :kb] = leg_b["launch"]
            else:
                if fan:
                    provider, _ = _sector_provider(rx[:2], float(phi[0]), profile_ranges)
                forth = _leg(provider, tx, pts, normals, bathymetry, shadowing, horizon_args, horizons, effective_bounces)
                back = _leg(provider, rx, pts, normals, bathymetry, shadowing, horizon_args, horizons, effective_bounces)
            comp_base = np.repeat(sectors * n_el, len(rings))
            for q in range(forth["a2"].shape[1]):
                a2_q = forth["a2"][:, q]
                if not a2_q.any():
                    continue
                a_q, u_q = forth["arrival"][:, q], forth["launch"][:, q]
                w_q = a2_q * cell if tx_gain is None else a2_q * cell * tx_gain(u_q)
                for p in range(back["a2"].shape[1]):
                    a2_p = back["a2"][:, p]
                    if not a2_p.any():
                        continue
                    a_p, u_p = back["arrival"][:, p], back["launch"][:, p]

                    def azimuth(a_q=a_q, a_p=a_p):
                        # Incident and scattered directions of travel, projected on the facet.
                        t_in = a_q - np.einsum("nc,nc->n", a_q, normals)[:, None] * normals
                        t_out = -a_p + np.einsum("nc,nc->n", a_p, normals)[:, None] * normals
                        norm = np.linalg.norm(t_in, axis=1) * np.linalg.norm(t_out, axis=1)
                        cos = np.einsum("nc,nc->n", t_in, t_out) / np.where(norm > 1e-12, norm, 1.0)
                        return np.where(norm > 1e-12, np.arccos(np.clip(cos, -1.0, 1.0)), np.pi)

                    t = forth["delay"][:, q] + back["delay"][:, p]
                    pw = w_q * a2_p * scatter(forth["sin_g"][:, q], back["sin_g"][:, p], azimuth)
                    if rx_gain is not None:
                        pw = pw * rx_gain(u_p)
                    if absorption_db_per_m:
                        pw = pw * 10.0 ** (-absorption_db_per_m * c * t / 10.0)
                    elevation = np.arcsin(np.clip(u_p[:, 2], -1.0, 1.0))
                    base = comp_base + np.clip(np.floor((elevation + 0.5 * np.pi) / np.pi * n_el).astype(int), 0, n_el - 1)
                    f_d = (rb.doppler_factor(c, u_q @ vt, u_p @ vr, a_q @ v_s if moving else None,
                                             a_p @ v_s if moving else None) - 1.0) * frequency
                    var = (rb.scatterer_doppler_variance(frequency, c, a_q, a_p, scatterer_rms_speed,
                                                         scatterer_rms_vertical_speed) if random_motion else None)
                    total.add(base, f_d, (t - times[0]) / dt, pw, u_p, var)
    return total.result()


def _warn_cross_slope(provider, bathymetry, origin, azimuths, max_range) -> None:
    """Warn, once per call, where the N x 2-D fan crosses steep cross-bearing relief or a channelling swath; the
    provider keeps the largest turn found so far as `cross_slope` (like `truncation`). Nothing else changes."""
    rep = cross_slope_report(bathymetry, origin, azimuths, max_range)
    if not rep["flagged"].any():
        return
    worst = int(np.argmax(rep["effective_turn_deg"]))
    slope_deg = float(max(rep["slope_deg"][worst], rep["channeling_focus_deg"][worst]))
    turn_deg = float(max(rep["turn_deg"][worst], rep["effective_turn_deg"][worst]))
    found = dict(turn_deg=turn_deg, effective_turn_deg=float(rep["effective_turn_deg"][worst]),
                 slope_deg=slope_deg, max_swath_cross_slope_deg=float(rep["max_swath_cross_slope_deg"][worst]),
                 channeling_focus_deg=float(rep["channeling_focus_deg"][worst]),
                 azimuth_deg=float(rep["azimuth_deg"][worst]), bearings_flagged=int(rep["flagged"].sum()),
                 bearings=len(rep["flagged"]))
    previous = getattr(provider, "cross_slope", None)
    if previous is None or found["effective_turn_deg"] > previous.get("effective_turn_deg", previous["turn_deg"]):
        provider.cross_slope = found
    import warnings
    warnings.warn(f"reverberation over relief: N x 2-D on {found['bearings_flagged']} of {found['bearings']} bearings where the bed "
                  f"slopes across the bearing or swath (up to {found['slope_deg']:.1f} deg at {found['azimuth_deg']:.0f} deg): a ray grazing it at "
                  f"{CROSS_SLOPE_GRAZING_DEG:g} deg leaves its vertical plane by {found['effective_turn_deg']:.1f} deg (over {CROSS_SLOPE_TURN_DEG:g}). "
                  "Horizontal refraction by the bed is not modelled; over a 12 deg seamount flank or canyon it moved levels by 3 to 6 dB "
                  "(docs/tasks/PROPAGATION_3D.md)", RuntimeWarning, stacklevel=3)
