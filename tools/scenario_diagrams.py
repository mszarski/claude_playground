#!/usr/bin/env python3
"""A geometry diagram for every scenario, drawn from its YAML file.

For each scenario this builds the scene exactly as the simulator does and draws

  plan view   the scatterers by object (and any one-way radiating sources, mirror walls,
              short-range receive window, or 3-D seabed depth contours), the ownship track
              over all pings, the receive window and horizontal beam at the first ping, and
              where moving objects go;
  side view   the same along the boresight: depth against distance, the vertical beam,
              the sea surface and the seabed (or sediment interface) where the scenario has them;
  for Bellhop (`eigenray`) and Bellhop3D (`eigenray3d`) scenarios, the sound-speed profile
  (including range-dependent endpoints where `ssp_range` is set) and the one-way transmission
  loss from the sonar's depth (incoherent sum of 2-D Bellhop arrivals, with any range-dependent
  seabed profile overlaid; on `eigenray3d`, a 2-D section along the first target's bearing);
  for `refracted` scenarios (curved paths through a depth-only profile, D-332), the depth profile the tier
  traces through (no transmission loss: the tier runs no outside program).

    tools/scenario_diagrams.py                 # all scenarios -> docs/scenarios/<name>.png
    tools/scenario_diagrams.py --only flank_12km,fls_170k_traffic

Nothing here is typed in: change the YAML and the diagram follows.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402

from gpusonar import acoustics  # noqa: E402
from gpusonar import environment as site  # noqa: E402
from gpusonar.config import list_configs, load_scenario_config  # noqa: E402
from gpusonar.sim import build_scene, find_bellhop, make_provider  # noqa: E402
from gpusonar.sonar import SonarModel, ping_schedule, short_range_block  # noqa: E402

# Categorical colours in a fixed order (colour-blind checked); objects beyond the list are grey.
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8b5fd6", "#d6457a", "#4aa3b8", "#8a6a3b"]
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d2"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})


def resolve_scenario(name: str):
    """(resolved scenario config, SonarModel) exactly as `run_scenario` resolves sea state and site environment."""
    raw = load_scenario_config(name, None, expand=False)
    cfg = acoustics.resolve_sea_state(raw)
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = dict(site.apply_to_scenario(cfg, env, sonar), environment=env)
    return cfg, sonar


def ownship_track(cfg, sonar: SonarModel | None = None):
    """Ownship position [n, 3] and heading (rad) [n] at every ping, and the ping times."""
    plat, pings = cfg.get("platform", {}), cfg.get("pings", {})
    interval = float(pings.get("interval", 1.0))
    if "legs" in plat:
        pos, head = [], []
        step = float(plat["speed"]) * interval
        for leg in plat["legs"]:
            h = np.radians(float(leg["heading_deg"]))
            n = int(leg["pings"]) if "pings" in leg else int(float(leg["length"]) / step) + 1
            for i in range(n):
                pos.append(np.asarray(leg["start"], dtype=float) + i * step * np.array([np.cos(h), np.sin(h), 0.0]))
                head.append(h)
        pos, head = np.array(pos), np.array(head)
        return pos, head, np.arange(len(pos)) * interval
    p0 = np.asarray(plat.get("position", [0.0, 0.0, 0.0]), dtype=float)
    yaw = float(plat.get("rpy", [0.0, 0.0, 0.0])[2])
    if "raster" in plat:
        xs, ys = np.arange(*plat["raster"]["x"]), np.arange(*plat["raster"]["y"])
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        pos = p0 + np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
        return pos, np.full(len(pos), yaw), np.arange(len(pos)) * interval
    sr = short_range_block(sonar.config) if sonar is not None else None
    if "schedule" in pings and pings["schedule"] is not None:
        sched = pings["schedule"]
        t = np.array([float(s["time_s"] if isinstance(s, dict) else s) for s in sched], dtype=float)
        if len(t) == 0:
            t = np.zeros(1, dtype=float)
    elif sr is not None:
        n = int(pings.get("count", 1))
        t = np.array([ts for _, ts in ping_schedule(n, interval, sr)], dtype=float)
    else:
        n = int(pings.get("count", 1))
        t = np.arange(n, dtype=float) * interval
    v = np.asarray(plat.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    return p0 + t[:, None] * v, np.full(len(t), yaw), t


def boundaries(cfg):
    """Depths (z, down) of the sea surface and seabed/interface the scenario states, or None."""
    env, prop = cfg.get("environment", {}), cfg.get("propagation", {})
    tier = cfg.get("fidelity", "free_field")
    bed = (env.get("water_depth") if env.get("water_depth") is not None else
           env.get("site_water_depth") if env.get("site_water_depth") is not None else
           (prop.get("environment") or {}).get("depth") if (prop.get("environment") or {}).get("depth") is not None else
           prop.get("bottom_z") if prop.get("bottom_z") is not None else
           prop.get("interface_z"))
    if "surface_z" in prop:
        surface = None if prop["surface_z"] is None else float(prop["surface_z"])
    else:
        surface = 0.0 if (bed is not None or tier in ("eigenray", "eigenray3d")) else None
    for b in cfg.get("reverberation", []):
        if b.get("boundary_z") is None:
            continue
        z = float(b["boundary_z"])
        if z <= 0.0 and surface is None:
            surface = z
        elif z > 0.0 and bed is None:
            bed = z
    return surface, (None if bed is None else float(bed))


def waveform_band_hz(sonar: SonarModel) -> tuple[float, float]:
    """(f_low_hz, f_high_hz) of the sonar's transmit waveform, including sampled pulse trains."""
    wf = sonar.waveform_config
    if wf.get("f_start") is not None:
        f0 = float(wf["f_start"])
        f1 = float(wf.get("f_stop") if wf.get("f_stop") is not None else f0)
        return min(f0, f1), max(f0, f1)
    parts = wf.get("pulses") or wf.get("segments") or []
    freqs = [float(v) for p in parts for k in ("f_start", "f_stop", "frequency", "f0", "f1")
             if isinstance(p, dict) and (v := p.get(k)) is not None]
    if freqs:
        return min(freqs), max(freqs)
    fc = float(sonar.center_frequency)
    return fc, fc


def _tl_from_provider(provider, source_depth: float) -> np.ndarray:
    arr = provider.arrivals_for(source_depth)
    tl = np.full((len(provider.depths), len(provider.ranges)), np.nan)
    for iz in range(len(provider.depths)):
        for ir in range(len(provider.ranges)):
            a = arr.amplitude[iz][ir]
            if len(a):
                tl[iz, ir] = -10.0 * np.log10(max(float(np.sum(np.abs(a) ** 2)), 1e-30))
    return tl


def transmission_loss(cfg, source_depth: float, r_far: float):
    """One-way incoherent transmission loss [depth, range] from Bellhop's arrivals, in dB."""
    prop_opts = dict(cfg["propagation"])
    # Trial scenes that set a narrow `min_range` around one target get a full-range curtain from 1 m to r_far for drawing.
    if prop_opts.get("min_range") is not None and float(prop_opts["min_range"]) > 1.0:
        max_r = max(float(prop_opts.get("max_range") or 0.0), 1.05 * max(r_far, 10.0))
        prop_opts["min_range"] = 1.0
        prop_opts["max_range"] = max_r
        prop_opts["range_step"] = max(float(prop_opts.get("range_step") or 5.0), round(max_r / 240.0, 2))
    provider = make_provider("eigenray", float(cfg["environment"]["sound_speed"]), prop_opts)
    return provider, _tl_from_provider(provider, source_depth)


def _draw_walls_plan(ax, walls, k: float):
    """Clip and draw mirror walls (`propagation.walls`) across the current plan-view limits without moving datalim."""
    if not walls:
        return
    xlim, ylim = ax.get_xlim(), ax.get_ylim()   # xlim is y*k (east), ylim is x*k (north)
    x_min, x_max = ylim[0] / k, ylim[1] / k
    y_min, y_max = xlim[0] / k, xlim[1] / k
    ax.autoscale(False)
    labelled = False
    for w in walls:
        lbl = "mirror wall" if not labelled else None
        if "axis" in w and "position" in w:
            axis, p = str(w["axis"]), float(w["position"]) * k
            if axis == "y":
                ax.plot([p, p], list(ylim), color="#8a6a3b", lw=1.3, ls="--", zorder=4, label=lbl)
                labelled = True
            elif axis == "x":
                ax.plot(list(xlim), [p, p], color="#8a6a3b", lw=1.3, ls="--", zorder=4, label=lbl)
                labelled = True
        elif "point" in w and "normal" in w:
            pt = np.asarray(w["point"], dtype=float)
            nrm = np.asarray(w["normal"], dtype=float)
            if np.hypot(nrm[0], nrm[1]) < 1e-6:
                continue
            # Intersect nrm_x (x - pt_x) + nrm_y (y - pt_y) = 0 with the bounding box edges.
            hits = []
            if abs(nrm[1]) > 1e-9:
                for xv in (x_min, x_max):
                    yv = pt[1] - nrm[0] * (xv - pt[0]) / nrm[1]
                    if y_min - 1e-6 <= yv <= y_max + 1e-6:
                        hits.append((xv, yv))
            if abs(nrm[0]) > 1e-9:
                for yv in (y_min, y_max):
                    xv = pt[0] - nrm[1] * (yv - pt[1]) / nrm[0]
                    if x_min - 1e-6 <= xv <= x_max + 1e-6:
                        hits.append((xv, yv))
            if len(hits) >= 2:
                pts_h = np.array(hits)
                d2 = np.sum((pts_h[:, None, :] - pts_h[None, :, :]) ** 2, axis=-1)
                i0, i1 = np.unravel_index(int(np.argmax(d2)), d2.shape)
                ax.plot([pts_h[i0, 1] * k, pts_h[i1, 1] * k], [pts_h[i0, 0] * k, pts_h[i1, 0] * k],
                        color="#8a6a3b", lw=1.3, ls="--", zorder=4, label=lbl)
                labelled = True


def _draw_seabed_section(side, ranges_m: np.ndarray, depths_m: np.ndarray, max_depth: float, k: float):
    """Shade a range-dependent seabed profile along the bottom of a Bellhop side panel."""
    side.fill_between(ranges_m * k, depths_m, max_depth, color="#ebe6dc", zorder=3)
    side.plot(ranges_m * k, depths_m, color="#8a6a3b", lw=1.5, zorder=4)


def draw(name, path):
    cfg, sonar = resolve_scenario(name)
    scene = build_scene(cfg.get("scene", []), np.random.default_rng(int(cfg.get("seed", 0))))
    pos, head, times = ownship_track(cfg, sonar)
    win = sonar.config["receive"].get("window", {}).get("range")
    sr = short_range_block(sonar.config)
    sr_win = (sr.get("window") or {}).get("range") if sr is not None else None
    bore = np.asarray(sonar.boresight, dtype=float)
    az0 = head[0] + np.arctan2(bore[1], bore[0])                    # boresight azimuth in the world, first ping
    el0 = np.arcsin(np.clip(bore[2] / np.linalg.norm(bore), -1, 1))  # positive looks down
    half_az = min(0.5 * (sonar.beamwidth_az or np.pi), np.radians(75.0)) if np.isfinite(sonar.beamwidth_az or np.inf) else np.radians(75.0)
    bw_el = sonar.beamwidth_el if (sonar.beamwidth_el and np.isfinite(sonar.beamwidth_el)) else None
    pts = scene.positions

    oneway_sources = []
    if cfg.get("sources"):
        from gpusonar.sim import sources as source_models
        for src_obj in source_models.build_sources(cfg["sources"]):
            s_pos, _ = src_obj.at(0.0)
            oneway_sources.append((src_obj.label, np.asarray(s_pos, dtype=float)))
    src_pts = np.array([p for _, p in oneway_sources], dtype=float) if oneway_sources else np.zeros((0, 3), dtype=float)

    max_pt_r = float(np.linalg.norm(pts - pos[0], axis=1).max()) if len(pts) else 0.0
    max_src_r = float(np.linalg.norm(src_pts - pos[0], axis=1).max()) if len(src_pts) else 0.0
    if win:
        r_far = max(float(win[1]), max_src_r)
        r_near = float(win[0])
    else:
        r_far = max_pt_r or max_src_r or 1000.0
        r_near = 0.0

    surface, bed = boundaries(cfg)
    tier = cfg.get("fidelity", "free_field")
    eigen = tier == "eigenray"
    eigen3d = tier == "eigenray3d"
    refracted = tier == "refracted"
    has_ssp_panel = eigen or eigen3d or refracted
    p3 = make_provider("eigenray3d", float(cfg["environment"]["sound_speed"]), cfg["propagation"]) if eigen3d else None
    info = {}
    use_km = r_far > 2000.0
    k = 1e-3 if use_km else 1.0
    unit = "km" if use_km else "m"

    ncols = 3 if has_ssp_panel else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols if not has_ssp_panel else 17.5, 5.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.25, 0.42]} if has_ssp_panel else None)
    plan, side = axes[0], axes[1]

    # --- plan view ---------------------------------------------------------------------------
    masks = scene.label_masks()
    rng = np.random.default_rng(0)
    handles = []
    vel = scene.velocities if hasattr(scene, "velocities") else np.zeros_like(pts)
    for i, (label, mask) in enumerate(masks.items()):
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        col = COLOURS[i] if i < len(COLOURS) else MUTED
        show = idx if len(idx) <= 2500 else rng.choice(idx, 2500, replace=False)
        size = 16 if len(idx) < 20 else (5 if len(idx) < 400 else 1.5)
        h = plan.scatter(pts[show, 1] * k, pts[show, 0] * k, s=size, color=col, linewidths=0, label=label, zorder=3)
        if i < 10:
            handles.append(h)
        v = vel[idx].mean(axis=0)
        if np.hypot(v[0], v[1]) > 1e-6 and times[-1] > 0:
            c = pts[idx].mean(axis=0)
            plan.annotate("", xy=((c[1] + v[1] * times[-1]) * k, (c[0] + v[0] * times[-1]) * k), xytext=(c[1] * k, c[0] * k),
                          arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8), zorder=5)
            plan.annotate(f"{np.hypot(v[0], v[1]):.1f} m/s", (c[1] * k, c[0] * k), textcoords="offset points", xytext=(6, 6),
                          fontsize=8, color=INK)
    for si, (s_label, s_pos) in enumerate(oneway_sources):
        hs = plan.scatter([s_pos[1] * k], [s_pos[0] * k], s=75, marker="*", color="#d6457a",
                          label=f"source: {s_label}", zorder=6)
        if len(handles) < 10:
            handles.append(hs)
    theta = 90.0 - np.degrees(az0)
    raster = "raster" in cfg.get("platform", {})
    if r_far > 0 and "legs" not in cfg.get("platform", {}) and abs(bore[2]) < 0.9 * np.linalg.norm(bore):
        w_outer = float(win[1]) if win else r_far
        plan.add_patch(Wedge((pos[0, 1] * k, pos[0, 0] * k), w_outer * k, theta - np.degrees(half_az), theta + np.degrees(half_az),
                             width=max(w_outer - r_near, 0.0) * k, fc="#2a78d6", alpha=0.07, ec="#2a78d6", lw=0.8, zorder=1))
        if sr_win:
            sr0, sr1 = float(sr_win[0]), float(sr_win[1])
            hw = plan.add_patch(Wedge((pos[0, 1] * k, pos[0, 0] * k), sr1 * k, theta - np.degrees(half_az), theta + np.degrees(half_az),
                                      width=max(sr1 - sr0, 0.0) * k, fc="#1baf7a", alpha=0.10, ec="#1baf7a", lw=0.9, ls="--",
                                      label=f"short window ({sr0 * k:.3g}-{sr1 * k:.3g} {unit})", zorder=2))
            if len(handles) < 10:
                handles.append(hw)
    steps = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
    breaks = np.flatnonzero(steps > 3.0 * max(np.median(steps), 1e-9)) + 1 if len(steps) and "raster" not in cfg.get("platform", {}) else []
    for leg in np.split(np.arange(len(pos)), breaks):               # separate survey legs are separate lines
        plan.plot(pos[leg, 1] * k, pos[leg, 0] * k, color=INK, lw=0 if raster else 1.6, marker="." if raster else None, ms=2, zorder=6)
        if len(leg) > 1 and len(breaks):
            plan.annotate("", xy=(pos[leg[-1], 1] * k, pos[leg[-1], 0] * k), xytext=(pos[leg[-2], 1] * k, pos[leg[-2], 0] * k),
                          arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6), zorder=6)
            hd = head[leg[0]] + np.arctan2(bore[1], bore[0])
            g0, g1 = np.sqrt(max(r_near ** 2 - pos[leg[0], 2] ** 2, 0.0)), np.sqrt(max(r_far ** 2 - pos[leg[0], 2] ** 2, 0.0))
            look = np.array([np.cos(hd), np.sin(hd)])
            quad = [pos[leg[0], :2] + look * g0, pos[leg[-1], :2] + look * g0, pos[leg[-1], :2] + look * g1, pos[leg[0], :2] + look * g1]
            plan.add_patch(plt.Polygon([(q[1] * k, q[0] * k) for q in quad], fc="#2a78d6", alpha=0.06, ec="#2a78d6", lw=0.8, zorder=1))
    plan.plot(pos[0, 1] * k, pos[0, 0] * k, marker="^", color=INK, ms=7, ls="none", zorder=7)
    moved = float(np.linalg.norm(pos[-1] - pos[0]))
    sr_tag = " (long+short)" if sr is not None else ""
    plan.annotate((f"sonar at {len(pos)} raster positions, looking down" if raster else
                   f"ownship, {len(pos)} pings{sr_tag}" + (f" over {moved:.3g} m" if moved > 0 else ", not moving")),
                  (pos[0, 1] * k, pos[0, 0] * k), textcoords="offset points", xytext=(8, -12), fontsize=8)
    plan.set_aspect("equal", adjustable="datalim")
    plan.autoscale_view()
    # A scenario-wide `bathymetry` (sim/bathymetry.py): the eigenray3d provider's bed, or, on the other tiers, the bed under
    # the reverberation, the scatterer seabed and the N x 2-D eigenray paths (the realistic-environment twins, sonar-umqd).
    top_bed = None
    if cfg.get("bathymetry") is not None:
        from gpusonar.sim.bathymetry import make_bathymetry
        top_bed = make_bathymetry(cfg["bathymetry"])
    plan_bed = p3.bed if p3 is not None else top_bed
    if plan_bed is not None and plan_bed.flat_depth is None:
        xlim, ylim = plan.get_xlim(), plan.get_ylim()
        plan.autoscale(False)
        yg = np.linspace(xlim[0] / k, xlim[1] / k, 81)
        xg = np.linspace(ylim[0] / k, ylim[1] / k, 81)
        Xg, Yg = np.meshgrid(xg, yg, indexing="ij")
        Zg = np.asarray(plan_bed.depth(Xg, Yg), dtype=float)
        if np.ptp(Zg) > 1e-3:
            cs = plan.contour(Yg * k, Xg * k, Zg, levels=6, colors="#8a6a3b", linewidths=0.75, alpha=0.65, zorder=1)
            plan.clabel(cs, inline=True, fmt="%g m", fontsize=7)
    walls = (cfg.get("propagation") or {}).get("walls")
    if walls:
        _draw_walls_plan(plan, walls, k)
    plan.set_xlabel(f"y, to starboard ({unit})")
    plan.set_ylabel(f"x, ahead ({unit})")
    if win and sr_win:
        span = f"long {float(win[0]) * k:.4g}-{float(win[1]) * k:.4g} {unit}, short {float(sr_win[0]) * k:.4g}-{float(sr_win[1]) * k:.4g} {unit}"
    elif win:
        span = f"{r_near * k:.4g} to {float(win[1]) * k:.4g} {unit}"
    else:
        span = "no range window"
    plan.set_title(f"Plan: receive window {span}, shaded where the beam reaches", loc="left", fontsize=9)
    if handles:
        plan.legend(handles=handles, loc="best", fontsize=7, markerscale=2.5 if len(pts) > 400 else 1.0, framealpha=0.9)

    # --- side view along the boresight -------------------------------------------------------
    d = np.array([np.cos(az0), np.sin(az0)])
    along = (pts[:, :2] - pos[0, :2]) @ d if len(pts) else np.zeros(0, dtype=float)
    cross = (pts[:, :2] - pos[0, :2]) @ np.array([-d[1], d[0]]) if len(pts) else np.zeros(0, dtype=float)
    near_plane = np.abs(cross) <= np.maximum(np.tan(half_az) * np.abs(along), 0.02 * max(r_far, 1.0)) if len(pts) else np.zeros(0, dtype=bool)
    if len(pts) and (half_az < 0.2 or "raster" in cfg.get("platform", {})):
        near_plane = np.ones(len(pts), dtype=bool)                  # a narrow beam swept along a track sees everything
    if eigen and find_bellhop() is not None:
        provider, tl = transmission_loss(cfg, float(pos[0, 2]), r_far)
        lo = np.nanpercentile(tl, 2) if np.any(np.isfinite(tl)) else 40.0
        m = side.imshow(tl, extent=[provider.ranges[0] * k, provider.ranges[-1] * k, provider.depths[-1], provider.depths[0]],
                        aspect="auto", cmap="Blues_r", vmin=lo, vmax=lo + 60.0, interpolation="nearest", zorder=0)
        fig.colorbar(m, ax=side, label="one-way transmission loss (dB), incoherent sum of arrivals", shrink=0.85)
        side.grid(False)
        if provider.env.bathymetry is not None:
            rr_b = np.linspace(provider.ranges[0], provider.ranges[-1], 241)
            _draw_seabed_section(side, rr_b, np.asarray(provider.env.depth_at(rr_b), dtype=float), float(provider.env.depth), k)
        elif top_bed is not None and top_bed.flat_depth is None:
            # N x 2-D relief (a scenario-wide `bathymetry`): drawn along the boresight over the level-bed section
            rr_b = np.linspace(provider.ranges[0], provider.ranges[-1], 241)
            zb = np.asarray(top_bed.depth(pos[0, 0] + rr_b * d[0], pos[0, 1] + rr_b * d[1]), dtype=float)
            side.plot(rr_b * k, zb, color="#8a6a3b", lw=1.6, zorder=4)
            side.annotate("relief along the boresight (N x 2-D in the run)", (rr_b[-1] * k, float(zb[-1])), textcoords="offset points",
                          xytext=(-4, -12), ha="right", fontsize=8)
        if len(pts):
            target = pts.mean(axis=0)
            rt = float(np.hypot(*(target[:2] - pos[0, :2])))
            # Preserve exact lookup on the scenario's own provider grid for transmission_loss.json.
            orig_prov = (provider if (cfg["propagation"].get("min_range") is None or float(cfg["propagation"]["min_range"]) <= 1.0)
                         else make_provider("eigenray", float(cfg["environment"]["sound_speed"]), cfg["propagation"]))
            orig_tl = tl if orig_prov is provider else _tl_from_provider(orig_prov, float(pos[0, 2]))
            it, iz = np.abs(orig_prov.ranges - rt).argmin(), np.abs(orig_prov.depths - target[2]).argmin()
            tl_val = float(orig_tl[iz, it])
            info = {"frequency_hz": orig_prov.frequency, "source_depth_m": float(pos[0, 2]), "target_range_m": rt,
                    "target_depth_m": float(target[2]), "one_way_loss_db": tl_val,
                    "spherical_spreading_db": float(20 * np.log10(max(rt, 1e-6))), "water_depth_m": float(orig_prov.env.depth)}
            side.plot(rt * k, target[2], marker="o", mfc="none", mec="#eb6834", mew=2, ms=11, ls="none", zorder=5)
            side.annotate(f"target: {tl_val:.1f} dB one way\n(spherical spreading alone: {20 * np.log10(max(rt, 1e-6)):.1f} dB)",
                          (rt * k, target[2]), textcoords="offset points", xytext=(-190, 34 if target[2] > 0.5 * provider.env.depth else -46), fontsize=8,
                          bbox=dict(fc=SURFACE, ec=GRID, alpha=0.9))
        side.plot(provider.ranges[0] * k, pos[0, 2], marker="^", color="#eb6834", ms=8, ls="none", zorder=5)
        side.set_ylim(provider.env.depth, 0.0)
        side.set_xlabel(f"range ({unit})")
        bty_note = " (range-dependent bed)" if provider.env.bathymetry is not None else (" (range-dependent SSP)" if provider.env.ssp_range is not None else "")
        side.set_title(f"Bellhop at {provider.frequency / 1e3:.3g} kHz from the sonar at {pos[0, 2]:.0f} m depth{bty_note}", loc="left", fontsize=9)
    elif eigen3d and p3 is not None and find_bellhop() is not None:
        from gpusonar.sim.bellhop import BellhopProvider
        from gpusonar.viz import trace as vtrace
        sec_target = pts[0] if len(pts) else (pos[0] + np.array([r_far * d[0], r_far * d[1], 0.0]))
        env2 = vtrace.section_env(p3, pos[0], sec_target)
        rt_sec = float(np.hypot(*(sec_target[:2] - pos[0, :2])))
        max_r = max(1.1 * rt_sec, r_far, float(p3.max_range))
        r_step = float(p3.ranges[1] - p3.ranges[0]) if len(p3.ranges) > 1 else max_r / 200.0
        z_step = float(p3.depths[1] - p3.depths[0]) if len(p3.depths) > 1 else env2.depth / 50.0
        prov2 = BellhopProvider(env2, p3.frequency, max_r, range_step=r_step, depth_step=z_step,
                                angles=p3.angles, wind_speed=p3.wind_speed)
        tl = _tl_from_provider(prov2, float(pos[0, 2]))
        lo = np.nanpercentile(tl, 2) if np.any(np.isfinite(tl)) else 40.0
        m = side.imshow(tl, extent=[prov2.ranges[0] * k, prov2.ranges[-1] * k, prov2.depths[-1], prov2.depths[0]],
                        aspect="auto", cmap="Blues_r", vmin=lo, vmax=lo + 60.0, interpolation="nearest", zorder=0)
        fig.colorbar(m, ax=side, label="2-D section transmission loss (dB), incoherent sum", shrink=0.85)
        side.grid(False)
        rr_b = np.linspace(prov2.ranges[0], prov2.ranges[-1], 241)
        _draw_seabed_section(side, rr_b, np.asarray(env2.depth_at(rr_b), dtype=float), float(env2.depth), k)
        for p_t in pts:
            rt_i = float(np.hypot(*(p_t[:2] - pos[0, :2])))
            side.plot(rt_i * k, p_t[2], marker="o", mfc="none", mec="#eb6834", mew=2, ms=10, ls="none", zorder=5)
        side.plot(prov2.ranges[0] * k, pos[0, 2], marker="^", color="#eb6834", ms=8, ls="none", zorder=5)
        side.set_ylim(env2.depth, 0.0)
        side.set_xlabel(f"range along target bearing ({unit})")
        side.set_title(f"2-D Bellhop section at {p3.frequency / 1e3:.3g} kHz on target bearing (3-D relief in plan)", loc="left", fontsize=9)
    else:
        for i, (label, mask) in enumerate(masks.items()):
            idx = np.flatnonzero(mask & near_plane)
            if not len(idx):
                continue
            show = idx if len(idx) <= 2500 else rng.choice(idx, 2500, replace=False)
            side.scatter(along[show] * k, pts[show, 2], s=16 if len(idx) < 20 else (5 if len(idx) < 400 else 1.5),
                         color=COLOURS[i] if i < len(COLOURS) else MUTED, linewidths=0, zorder=3)
        src_along = np.zeros(0, dtype=float)
        if len(src_pts):
            # One-way sources may lie off boresight (omnidirectional hydrophone): plot against horizontal separation if behind/off-axis.
            raw_along = (src_pts[:, :2] - pos[0, :2]) @ d
            horiz_r = np.linalg.norm(src_pts[:, :2] - pos[0, :2], axis=1)
            src_along = np.where(raw_along > 0.2 * horiz_r, raw_along, horiz_r)
            side.scatter(src_along * k, src_pts[:, 2], s=75, marker="*", color="#d6457a", zorder=6)
            for (s_label, s_pos), sa in zip(oneway_sources, src_along):
                side.annotate(f"source ({s_label})", (sa * k, s_pos[2]), textcoords="offset points", xytext=(-8, -10),
                              ha="right", fontsize=8, color="#d6457a")
        z0 = pos[0, 2]
        if bw_el:
            rr = np.array([0.0, r_far])
            for e in (el0 - bw_el / 2, el0 + bw_el / 2):
                side.plot(rr * np.cos(e) * k, z0 + rr * np.sin(e), color="#2a78d6", lw=1.0, zorder=2)
            side.fill_between(rr * k, z0 + rr * np.tan(el0 - bw_el / 2), z0 + rr * np.tan(el0 + bw_el / 2), color="#2a78d6",
                              alpha=0.07, zorder=1)
        side.plot(0.0, z0, marker="^", color=INK, ms=7, ls="none", zorder=6)
        z_parts = [np.array([z0], dtype=float)]
        if len(pts):
            z_parts.append(pts[near_plane, 2] if near_plane.any() else pts[:, 2])
        if len(src_pts):
            z_parts.append(src_pts[:, 2])
        zs = np.concatenate(z_parts)
        z_lo, z_hi = float(zs.min()), float(zs.max())
        if surface is not None:
            side.axhline(surface, color="#4aa3b8", lw=1.4)
            side.annotate("sea surface", (r_far * k, surface), textcoords="offset points", xytext=(-4, 4), ha="right", fontsize=8)
            z_lo = min(z_lo, surface)
        if bed is not None and top_bed is not None and top_bed.flat_depth is None:
            # the scenario's relief along the boresight (on `refracted` the paths themselves bounce from a flat bed)
            ra = np.linspace(0.0, 1.03 * r_far, 241)
            zb = np.asarray(top_bed.depth(pos[0, 0] + ra * d[0], pos[0, 1] + ra * d[1]), dtype=float)
            side.plot(ra * k, zb, color="#8a6a3b", lw=1.4)
            side.annotate("seabed (relief along the boresight)", (r_far * k, float(zb[-1])), textcoords="offset points",
                          xytext=(-4, 4), ha="right", fontsize=8)
            z_hi = max(z_hi, float(zb.max()))
        elif bed is not None:
            bed_lbl = "sediment interface" if tier == "sediment" else "seabed"
            side.axhline(bed, color="#8a6a3b", lw=1.4)
            side.annotate(bed_lbl, (r_far * k, bed), textcoords="offset points", xytext=(-4, 4), ha="right", fontsize=8)
            z_hi = max(z_hi, bed)
        if z_hi - z_lo < 1.0:
            z_lo, z_hi = z_lo - 2.0, z_hi + 2.0
        pad = 0.08 * max(z_hi - z_lo, 1e-3)
        side.set_ylim(z_hi + pad, z_lo - pad)
        a_min = min(float(along[near_plane].min()) if near_plane.any() else 0.0,
                    float(src_along.min()) if len(src_along) else 0.0, 0.0)
        side.set_xlim(a_min * k - 0.02 * r_far * k, 1.03 * r_far * k)
        side.set_xlabel(f"distance along the boresight ({unit})" if not len(src_pts) or len(pts) else f"range ({unit})")
        beam = f"vertical beam {np.degrees(bw_el):.3g} deg, boresight {-np.degrees(el0) + 0.0:+.3g} deg (up positive)" if bw_el else "no vertical beam limit"
        side.set_title(f"Side: {beam} (scales differ)", loc="left", fontsize=9)
    side.set_ylabel("z, depth (m); down is positive")

    # --- sound-speed profile -----------------------------------------------------------------
    if refracted:
        prof = cfg["propagation"]["profile"]
        z_p, c_p = np.asarray(prof["depth"], dtype=float), np.asarray(prof["speed"], dtype=float)
        ax = axes[2]
        ax.plot(c_p, z_p, color="#2a78d6", lw=2)
        ax.plot(c_p, z_p, "o", color="#2a78d6", ms=4)
        z_bot = cfg["propagation"].get("bottom_z")
        ax.set_ylim(float(z_bot) if z_bot is not None else float(z_p.max()), 0.0)
        ax.margins(x=0.3)
        ax.set_xlabel("sound speed (m/s)")
        ax.set_ylabel("depth (m)")
        ax.set_title("Depth profile (refracted tier)", loc="left", fontsize=9)
        ax.text(0.04, 0.03, "depth-only, piecewise linear;\nthe same at every range", transform=ax.transAxes, fontsize=8,
                va="bottom", bbox=dict(fc=SURFACE, ec=GRID))
        ax.ticklabel_format(useOffset=False)
    elif has_ssp_panel:
        from gpusonar.sim.bellhop import OceanEnvironment
        env = p3.env if p3 is not None else OceanEnvironment(**cfg["propagation"]["environment"])
        ax = axes[2]
        sec = env.section()
        if sec is not None:
            r_sec, z_sec, c_sec = sec
            ax.plot(c_sec[0], z_sec, color="#2a78d6", lw=2, label="0 m (sonar)")
            ax.plot(c_sec[0], z_sec, "o", color="#2a78d6", ms=3.5)
            ax.plot(c_sec[-1], z_sec, color="#eb6834", lw=1.8, ls="--", label=f"{r_sec[-1]:g} m")
            ax.plot(c_sec[-1], z_sec, "s", color="#eb6834", ms=3.5)
            ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
        else:
            z, c = env.profile()
            ax.plot(c, z, color="#2a78d6", lw=2)
            ax.plot(c, z, "o", color="#2a78d6", ms=4)
        ax.set_ylim(env.depth, 0.0)
        ax.margins(x=0.3)
        ax.set_xlabel("sound speed (m/s)")
        ax.set_ylabel("depth (m)")
        ax.set_title("Profile and bottom", loc="left", fontsize=9)
        ax.text(0.04, 0.03, f"bottom: {env.bottom_speed:.0f} m/s\n{env.bottom_density:.2g} g/cm3\n{env.bottom_attenuation:.2g} dB/wavelength",
                transform=ax.transAxes, fontsize=8, va="bottom", bbox=dict(fc=SURFACE, ec=GRID))
        ax.ticklabel_format(useOffset=False)

    f0, f1 = waveform_band_hz(sonar)
    extra = f", {len(oneway_sources)} source(s)" if oneway_sources else ""
    fig.suptitle(f"{name}: {cfg['sonar']} ({len(sonar.positions)} elements, {f0 / 1e3:.4g}-{f1 / 1e3:.4g} kHz), "
                 f"{tier}, {len(pts)} scatterers{extra}", fontsize=10)
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(ROOT / "docs" / "scenarios"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [n for n in args.only.split(",") if n] or sorted(list_configs("scenarios"))
    loss_path = out / "transmission_loss.json"
    losses = json.loads(loss_path.read_text()) if loss_path.exists() else {}
    for name in names:
        info = draw(name, out / f"{name}.png")
        if info:
            losses[name] = info
            loss_path.write_text(json.dumps(dict(sorted(losses.items())), indent=2) + "\n")
        print(f"[{name}] {out / (name + '.png')} {info or ''}", flush=True)


if __name__ == "__main__":
    main()
