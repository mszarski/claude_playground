"""One-call figures of a site and of the sound in it (opt-in; matplotlib only; sonar-z5oc).

Nothing here is imported by the simulator or the chains. Each function draws on axes it is given (or makes one
figure) and returns the axes; the data drawn are the arrays passed in or computed by the tree's own models, so a test
reads them back from the artist (`ax.images[0].get_array()`, `line.get_ydata()`), never from pixels
(tests/python/test_viz_environment.py).

  environment_section     surface (flat or a height line), the sound-speed profile, bathymetry, bottom, sources, receivers
  profile                 sound speed against depth (the interpolation named)
  transmission_loss_grid  TL [depth, range] from the image-source tier or from Bellhop (`tier`)
  tl_field                a TL map over range and depth with the environment's boundaries drawn on it
  arrivals_stick          delays against level (dB) of a receiver's arrivals; `arrivals_angles` delay against angle
  transfer_function       H(f) = sum a exp(-i 2 pi f tau) and h(t) on a sample grid; `plot_transfer`, `plot_impulse`
  noise_spectrum          the ambient spectrum and its components (gpusonar.ambient)
  compare_cuts            TL against range at one depth, one line per model
  compare_maps            TL maps side by side on one colour scale
  overview                map (only when coordinates are given) | TL | environment

Conventions (as the tree's figure tools): axes labelled with units, TL on the single-hue sequential map the scenario
diagrams use (`Blues_r`: strong sound dark), lines in a fixed categorical order, one axis per panel, plain white
surface and dark ink (the figures are files; the page that shows them supplies the dark theme around them).
"""

from __future__ import annotations

import numpy as np

TL_CMAP = "Blues_r"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2 = "#191919", "#666666"
BOTTOM_FILL, WATER_FILL = "#c9b38f", "#e8f1fb"


def _axes(ax, figsize=(7.0, 4.0)):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt
    return plt.subplots(figsize=figsize, constrained_layout=True)[1]


def _env_arrays(env):
    """(resolved environment, depth grid, speed) of a name, a mapping or a resolved environment."""
    from .. import envbuild
    e = env if isinstance(env, dict) and env.get("_resolved") else envbuild.resolved(env)
    prof = e.get("profile")
    depth = e.get("site_water_depth", e.get("water_depth"))
    if prof is not None:
        return e, np.asarray(prof["depth"], float), np.asarray(prof["speed"], float)
    z = np.array([0.0, float(depth) if depth is not None else 100.0])
    return e, z, np.full(2, float(e["sound_speed"]))


def profile(env, ax=None, interpolation: str = "linear", n: int = 200):
    """Sound speed (m/s) against depth (m, down). The tabulated points are marked; the line is the chosen
    interpolation (`envbuild.sample_profile`)."""
    from ..envbuild import sample_profile
    ax = _axes(ax, (3.2, 4.0))
    _, z, c = _env_arrays(env)
    zz = np.linspace(z[0], z[-1], n)
    ax.plot(sample_profile(z, c, zz, interpolation), zz, color=SERIES[0], lw=2.0, label=f"{interpolation}")
    ax.plot(c, z, "o", color=SERIES[0], ms=4, label="given")
    ax.set_ylim(z[-1], 0.0)
    ax.set_xlabel("sound speed (m/s)")
    ax.set_ylabel("depth (m)")
    ax.set_title("profile", color=INK, fontsize=10)
    return ax


def environment_section(env, ax=None, max_range_m: float = 1000.0, sources=(), receivers=(), bathymetry=None, altimetry=None, title=None):
    """The site along one line: water coloured by sound speed (the profile), the surface (flat, or `altimetry`
    [[range, height down]]), the bottom (flat at the water depth, or `bathymetry` [[range, depth]]) filled and labelled
    with what it is, sources (triangles) and receivers (circles) as [(range, depth), ...]."""
    ax = _axes(ax)
    e, z, c = _env_arrays(env)
    depth = e.get("site_water_depth", e.get("water_depth"))
    r = np.linspace(0.0, float(max_range_m), 2)
    zmax = float(depth) if depth is not None else float(z[-1])
    if bathymetry is not None:
        b = np.asarray(bathymetry, float)
        zmax = max(zmax, float(b[:, 1].max()))
    grid = np.linspace(0.0, zmax, 100)
    img = np.interp(grid, z, c)[:, None] * np.ones((1, 2))
    im = ax.imshow(img, extent=(0.0, float(max_range_m), zmax, 0.0), aspect="auto", cmap="Greys", alpha=0.35, interpolation="bilinear")
    im.set_label("sound speed")
    if altimetry is not None:
        a = np.asarray(altimetry, float)
        ax.plot(a[:, 0], a[:, 1], color=SERIES[0], lw=1.2, label="surface")
    else:
        ax.plot(r, [0.0, 0.0], color=SERIES[0], lw=1.2, label="surface")
    bottom = e.get("bottom")
    blabel = f"bottom: {bottom}" if isinstance(bottom, str) else ("bottom: " + ", ".join(f"{k} {v:g}" for k, v in bottom.items()) if isinstance(bottom, dict) else "no bottom return")
    if bathymetry is not None:
        b = np.asarray(bathymetry, float)
        ax.fill_between(b[:, 0], b[:, 1], zmax * 1.08, color=BOTTOM_FILL, label=blabel, lw=0)
        ax.plot(b[:, 0], b[:, 1], color=INK, lw=1.0)
    elif depth is not None:
        ax.fill_between(r, [zmax, zmax], [zmax * 1.08] * 2, color=BOTTOM_FILL, label=blabel, lw=0)
        ax.plot(r, [zmax, zmax], color=INK, lw=1.0)
    for i, (rs, zs) in enumerate(sources):
        ax.plot([rs], [zs], "^", color=SERIES[1], ms=9, label="source" if i == 0 else None)
    for i, (rr, zr) in enumerate(receivers):
        ax.plot([rr], [zr], "o", color=SERIES[2], ms=8, label="receiver" if i == 0 else None)
    ax.set_xlim(-0.02 * float(max_range_m), float(max_range_m))
    ax.set_ylim(zmax * 1.08, min(0.0, float(np.min(np.asarray(altimetry, float)[:, 1])) if altimetry is not None else 0.0) - 0.02 * zmax)
    ax.set_xlabel("range (m)")
    ax.set_ylabel("depth (m)")
    ax.set_title(title or f"{e.get('name', '')}: c {c.min():.0f}-{c.max():.0f} m/s (shade)", color=INK, fontsize=10)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    return ax


# --- fields ----------------------------------------------------------------------------------------------------

def transmission_loss_grid(env, frequency: float, source_depth_m: float, ranges_m, depths_m, tier: str = "image_source",
                           absorption: bool = True, max_order: int | None = None, executable: str | None = None):
    """TL (dB re 1 m) [n_depth, n_range] of a unit point source, by the tree's own models: `image_source` (the
    image-source tier as the scenario layer configures it from this environment; the eigenrays summed coherently at
    `frequency`, each attenuated by the environment's absorption over its path when `absorption`), or `bellhop`
    (`run_bellhop` on `envbuild.ocean(env)`; its coherent TL, with the volume attenuation Bellhop applies)."""
    from .. import envbuild
    from .. import environment as site
    ranges, depths = np.asarray(ranges_m, float), np.asarray(depths_m, float)
    if tier == "bellhop":
        from ..sim.bellhop import run_bellhop
        arr = run_bellhop(envbuild.ocean(env), float(frequency), float(source_depth_m), depths, ranges, executable=executable)
        return arr.transmission_loss(coherent=True)
    if tier != "image_source":
        raise ValueError("tier: image_source or bellhop")
    from ..sim.propagation import make_provider
    e = envbuild.resolved(env)
    opts = envbuild.propagation_options(e, "image_source")
    if max_order is not None:
        opts["max_order"] = int(max_order)
    prov = make_provider("image_source", float(e["sound_speed"]), opts)
    rr, zz = np.meshgrid(ranges, depths)
    points = np.stack([rr.ravel(), np.zeros(rr.size), zz.ravel()], axis=1)
    rays = prov.eigenrays(np.array([0.0, 0.0, float(source_depth_m)]), points)
    amp = np.where(rays.valid, rays.amplitude, 0.0)
    if absorption:
        alpha = float(site.absorption_db_per_m(e, float(frequency)))
        amp = amp * 10.0 ** (-alpha * rays.delay * rays.sound_speed / 20.0)
    p = np.sum(amp * np.exp(-2j * np.pi * float(frequency) * rays.delay), axis=1)
    return (-20.0 * np.log10(np.maximum(np.abs(p), 1e-30))).reshape(zz.shape)


def tl_field(ranges_m, depths_m, tl_db, env=None, ax=None, vmin=None, vmax=None, title="transmission loss", bathymetry=None):
    """TL map over range and depth on `TL_CMAP` (dB re 1 m), the environment's surface and bottom drawn on it."""
    ax = _axes(ax)
    r, z, tl = np.asarray(ranges_m, float), np.asarray(depths_m, float), np.asarray(tl_db, float)
    lo = np.nanpercentile(tl, 2) if vmin is None else vmin
    hi = lo + 60.0 if vmax is None else vmax
    im = ax.imshow(tl, extent=(r[0], r[-1], z[-1], z[0]), aspect="auto", cmap=TL_CMAP, vmin=lo, vmax=hi, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax, label="TL (dB re 1 m)")
    if env is not None:
        e, _, _ = _env_arrays(env)
        depth = e.get("site_water_depth", e.get("water_depth"))
        if bathymetry is not None:
            b = np.asarray(bathymetry, float)
            ax.plot(b[:, 0], b[:, 1], color=INK, lw=1.2, label="bottom")
        elif depth is not None:
            ax.axhline(float(depth), color=INK, lw=1.2, label="bottom")
        ax.axhline(0.0, color=SERIES[0], lw=1.0, label="surface")
    ax.set_xlabel("range (m)")
    ax.set_ylabel("depth (m)")
    ax.set_title(title, color=INK, fontsize=10)
    return ax


def compare_cuts(ranges_m, cuts: dict, ax=None, depth_m: float | None = None):
    """TL against range at one depth, one line per model ({label: tl [n_range]}), lines in the fixed order."""
    ax = _axes(ax)
    for i, (label, tl) in enumerate(cuts.items()):
        ax.plot(ranges_m, tl, color=SERIES[i % len(SERIES)], lw=1.6, label=label)
    ax.invert_yaxis()
    ax.set_xlabel("range (m)")
    ax.set_ylabel("TL (dB re 1 m)")
    ax.set_title("TL cut" + (f" at {depth_m:g} m" if depth_m is not None else ""), color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return ax


def compare_maps(ranges_m, depths_m, maps: dict, axes=None, vmin=None, vmax=None, env=None):
    """TL maps ({label: tl [n_depth, n_range]}) side by side on ONE colour scale."""
    import matplotlib.pyplot as plt
    if axes is None:
        _, axes = plt.subplots(1, len(maps), figsize=(4.2 * len(maps), 3.6), constrained_layout=True, squeeze=False)
        axes = axes[0]
    allv = np.concatenate([np.asarray(m, float).ravel() for m in maps.values()])
    lo = np.nanpercentile(allv, 2) if vmin is None else vmin
    hi = lo + 60.0 if vmax is None else vmax
    for ax, (label, tl) in zip(axes, maps.items()):
        tl_field(ranges_m, depths_m, tl, env=env, ax=ax, vmin=lo, vmax=hi, title=label)
    return axes


# --- arrivals and transfer functions -------------------------------------------------------------------------

def arrivals_stick(delays_s, amplitudes, ax=None, title="arrivals"):
    """Stems: delay (ms) against level (dB re 1 m, 20 log10 |a|) of one receiver's arrivals."""
    ax = _axes(ax)
    t, a = np.asarray(delays_s, float) * 1e3, 20.0 * np.log10(np.maximum(np.abs(np.asarray(amplitudes)), 1e-30))
    floor = float(np.min(a)) - 10.0
    ax.vlines(t, floor, a, color=SERIES[0], lw=1.5)
    ax.plot(t, a, "o", color=SERIES[0], ms=4)
    ax.set_ylim(floor, float(np.max(a)) + 3.0)
    ax.set_xlabel("delay (ms)")
    ax.set_ylabel("level (dB re 1 m)")
    ax.set_title(title, color=INK, fontsize=10)
    return ax


def arrivals_angles(delays_s, angles_rad, ax=None, title="arrival angles"):
    """Delay (ms) against arrival angle (deg, positive down)."""
    ax = _axes(ax)
    ax.plot(np.asarray(delays_s, float) * 1e3, np.degrees(np.asarray(angles_rad, float)), "o", color=SERIES[1], ms=5)
    ax.set_xlabel("delay (ms)")
    ax.set_ylabel("arrival angle (deg, down positive)")
    ax.set_title(title, color=INK, fontsize=10)
    return ax


def transfer_function(delays_s, amplitudes, frequencies_hz):
    """H(f) = sum_j a_j exp(-i 2 pi f tau_j) (the suite's exp(+i w t) convention, as Arrivals.pressure)."""
    t, a, f = np.asarray(delays_s, float), np.asarray(amplitudes, complex), np.asarray(frequencies_hz, float)
    return np.sum(a[None, :] * np.exp(-2j * np.pi * f[:, None] * t[None, :]), axis=1)


def impulse_response(delays_s, amplitudes, sample_rate: float, n: int | None = None, t0: float | None = None):
    """(t, h): the arrivals as a band-unlimited sequence on a sample grid starting at `t0` (default the first
    arrival), each arrival split linearly between its two nearest samples (real part; a complex arrival's phase is a
    property of the band it is read in: `transfer_function` keeps it)."""
    t, a = np.asarray(delays_s, float), np.asarray(amplitudes, complex)
    t0 = float(t.min()) if t0 is None else float(t0)
    pos = (t - t0) * float(sample_rate)
    n = int(np.ceil(pos.max())) + 2 if n is None else int(n)
    h = np.zeros(n)
    i, w = np.floor(pos).astype(int), pos - np.floor(pos)
    np.add.at(h, i, (1.0 - w) * a.real)
    np.add.at(h, np.minimum(i + 1, n - 1), w * a.real)
    return t0 + np.arange(n) / float(sample_rate), h


def plot_transfer(frequencies_hz, h, ax=None, title="transfer function"):
    ax = _axes(ax)
    ax.plot(np.asarray(frequencies_hz, float) / 1e3, 20.0 * np.log10(np.maximum(np.abs(h), 1e-30)), color=SERIES[0], lw=1.4)
    ax.set_xlabel("frequency (kHz)")
    ax.set_ylabel("|H| (dB re 1 m)")
    ax.set_title(title, color=INK, fontsize=10)
    return ax


def plot_impulse(t_s, h, ax=None, title="impulse response"):
    ax = _axes(ax)
    ax.plot(np.asarray(t_s, float) * 1e3, h, color=SERIES[0], lw=1.0)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("h (pressure re 1 m)")
    ax.set_title(title, color=INK, fontsize=10)
    return ax


# --- ambient noise ---------------------------------------------------------------------------------------------

def noise_spectrum(frequencies_hz=None, wind_speed: float = 5.0, shipping: float = 0.5, include=None, extra: dict | None = None, ax=None):
    """The ambient spectrum (total, dark ink) and each component (fixed colours, thinner) on a log frequency axis:
    the Wenz terms of `ambient.components_db` selected by `include`, and `extra` ({label: f -> dB})."""
    from .. import ambient
    ax = _axes(ax)
    f = np.geomspace(10.0, 1.0e6, 300) if frequencies_hz is None else np.asarray(frequencies_hz, float)
    names = ambient.COMPONENTS if include is None else tuple(include)
    parts = ambient.components_db(f, wind_speed, shipping)
    for i, n in enumerate(names):
        ax.plot(f, parts[n], color=SERIES[i], lw=1.2, label=n)
    for j, (label, fn) in enumerate((extra or {}).items()):
        ax.plot(f, fn(f), color=SERIES[(len(names) + j) % len(SERIES)], lw=1.2, label=label)
    total = ambient.ambient_spectrum_db(f, wind_speed, shipping, None if include is None else names, list((extra or {}).values()))
    ax.plot(f, total, color=INK, lw=2.2, label="total")
    ax.set_xscale("log")
    ax.set_ylim(float(np.min(total)) - 30.0, float(np.max(total)) + 10.0)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("spectrum level (dB re 1 uPa^2/Hz)")
    ax.set_title(f"ambient noise: wind {wind_speed:g} m/s, shipping {shipping:g}", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return ax


# --- overview --------------------------------------------------------------------------------------------------

def overview(env, ranges_m, depths_m, tl_db, *, sources=(), receivers=(), track_lat_lon=None, bathymetry=None, title=None):
    """One figure: a map of the line (only when `track_lat_lon` [[lat, lon], ...] is given; else the panel is left
    out), the TL map with the environment's boundaries, and the environment section. Returns the figure."""
    import matplotlib.pyplot as plt
    panels = 3 if track_lat_lon is not None else 2
    fig, axes = plt.subplots(1, panels, figsize=(4.6 * panels, 4.0), constrained_layout=True)
    k = 0
    if track_lat_lon is not None:
        ll = np.asarray(track_lat_lon, float)
        axes[0].plot(ll[:, 1], ll[:, 0], "-", color=SERIES[1], lw=2.0)
        axes[0].plot(ll[:1, 1], ll[:1, 0], "^", color=SERIES[1], ms=9)
        axes[0].set_xlabel("longitude (deg E)")
        axes[0].set_ylabel("latitude (deg N)")
        axes[0].set_title("where (no coastline data in the tree)", color=INK, fontsize=10)
        k = 1
    tl_field(ranges_m, depths_m, tl_db, env=env, ax=axes[k], bathymetry=bathymetry)
    environment_section(env, axes[k + 1], max_range_m=float(np.max(ranges_m)), sources=sources, receivers=receivers, bathymetry=bathymetry)
    if title:
        fig.suptitle(title, color=INK)
    return fig
