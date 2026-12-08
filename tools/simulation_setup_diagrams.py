#!/usr/bin/env python3
"""Diagrams for docs/SIMULATION_SETUP.md: how a simulated ping is set up.

    tools/simulation_setup_diagrams.py          # writes docs/simulation_setup/*.png (7 figures)

Conventions follow tools/architecture_diagrams.py (its palette, Agg backend, one figure per file, direct labels, no
dual axes). Every number drawn is read from the configuration files through tools/system_summary.py's readers (no
compiled module needed); every code name printed on a figure is listed in CODE_NAMES with the file that defines it,
and tests/python/test_simulation_setup.py checks each name is still there.

What is drawn is geometry and bookkeeping, not a simulation: the curved rays of figure 5 are traced here by Snell's
law through the scene's own profile with a small fixed step (ours, for the picture only); the `refracted` tier
solves its eigenrays in closed form (python/gpusonar/sim/refraction.py), which this file does not call.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "simulation_setup"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Wedge  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


S = _load("system_summary")
A = _load("architecture_diagrams")
BLUE, ORANGE, AQUA, YELLOW, VIOLET = A.BLUE, A.ORANGE, A.AQUA, A.YELLOW, A.VIOLET
NAVY, INK, MUTED, GRID, PANEL_BG, SURFACE = A.NAVY, A.INK, A.MUTED, A.GRID, A.PANEL_BG, A.SURFACE
plt.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 9, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

# Every code name a figure prints, with the file that defines it (held by tests/python/test_simulation_setup.py).
CODE_NAMES = {
    "simulate_ping": "python/gpusonar/sim/simulator.py",
    "run_scenario": "python/gpusonar/sim/simulator.py",
    "two_way_paths": "python/gpusonar/sim/propagation.py",
    "tx_position": "python/gpusonar/sim/simulator.py",
    "rx_reference": "python/gpusonar/sim/simulator.py",
    "apparent_positions": "python/gpusonar/sim/propagation.py",
    "lever_arm": "python/gpusonar/sonar.py",
    "make_record": "python/gpusonar/sonar.py",
    "scene.evaluate": "python/gpusonar/sim/simulator.py",
    "ImageSourceProvider": "python/gpusonar/sim/propagation.py",
    "BellhopProvider": "python/gpusonar/sim/bellhop.py",
    "Bellhop3DProvider": "python/gpusonar/sim/bellhop3d.py",
    "RefractedProvider": "python/gpusonar/sim/refraction.py",
    "bearing_step": "python/gpusonar/sim/bellhop3d.py",
    "range_step": "python/gpusonar/sim/bellhop.py",
    "depth_step": "python/gpusonar/sim/bellhop.py",
    "synthesize_into": "python/gpusonar/sim/simulator.py",
    "_add_reverberation_items": "python/gpusonar/sim/simulator.py",
    "add_sources": "python/gpusonar/sim/simulator.py",
    "direct_arrival": "python/gpusonar/sim/simulator.py",
    "add_reference_signal": "python/gpusonar/sim/simulator.py",
    "apply_channel_errors": "python/gpusonar/sim/simulator.py",
    "add_noise": "python/gpusonar/sim/simulator.py",
    "apply_analog_filter": "python/gpusonar/sim/simulator.py",
    "apply_front_end": "python/gpusonar/sim/simulator.py",
    "apply_hardware_tvg": "python/gpusonar/sim/simulator.py",
    "apply_impairments": "python/gpusonar/sim/simulator.py",
    "apply_adc": "python/gpusonar/sim/simulator.py",
    "RecordWriter": "python/gpusonar/sim/simulator.py",
    "seafloor_patch": "python/gpusonar/sim/scene.py",
    "fan_image": "python/gpusonar/recon/fls.py",
    "sas_image": "python/gpusonar/recon/sas.py",
    "LiveChain": "python/gpusonar/live.py",
    "visible": "python/gpusonar/sim/scene.py",
}

FIGURES = ("frames", "image_source_paths", "bellhop_grid", "eigenray3d_bins", "refracted_rays", "reverb_and_seabed",
           "ping_pipeline", "validation_map")

# What checks each part (docs/SYSTEM_SUMMARY.md section 8): (part, [(check, kind)]). Kinds: "program" an outside
# program run as a separate process, "data" a public data set or benchmark, "analytic" a closed form or published
# formula, "own" our own code against itself, "none" nothing independent. Every test file named is checked to exist.
VALIDATION = [
    ("image_source tier", [("Bellhop (Pekeris)", "program"), ("SPARC", "program"), ("BOUNCE", "program"), ("NumPy = C++", "own")]),
    ("refracted tier", [("Bellhop at nodes (95.9 %)", "program"), ("SPARC (0 xfails, D-366)", "program"), ("closed forms", "analytic"), ("NumPy = C++", "own")]),
    ("eigenray / eigenray3d", [("own_rays = Bellhop 35/35", "program"), ("2-D vs 3-D + relief", "program"), ("bellhopcxx/cuda vs Fortran", "program")]),
    ("range-dependent TL", [("PyRAM (tests only)", "program"), ("KRAKEN", "program")]),
    ("sediment tier", [("J&R formulas", "analytic"), ("NumPy = C++", "own")]),
    ("reverberation & laws", [("TR 0702 / Dahl / J&R", "analytic"), ("UACR / Watermark / Smart Ocean", "data"), ("C++20 = Python (D-378)", "own")]),
    ("meshes (PO, SBR)", [("dihedral / trihedral", "analytic"), ("C++20 = NumPy (D-367)", "own"), ("measured target", "none")]),
    ("FLS / SAS imaging", [("PICMUS", "data"), ("Oculus, ARIS, inSAS (D-313)", "data"), ("reference backprojector", "own")]),
    ("long-range chain", [("SWellEx-96 (D-313)", "data"), ("Python = C++ engines", "own"), ("Flank recordings", "none")]),
    ("false alarms, depth, classifier", [("20k-ping FLK-3 proof (D-360)", "own"), ("real noise / real tracks", "none")]),
    ("Metal backend", [("ds_float + c++14 checks", "own"), ("compiled on Apple", "none")]),
]
VALIDATION_TESTS = ("test_propagation.py", "test_sparc_oracle.py", "test_wave_oracles.py", "test_refraction.py", "test_sim_cpp.py",
                    "test_seamount_3d.py", "test_bellhop_programs_equal.py", "test_ram_crosscheck.py", "test_kraken_crosscheck.py",
                    "test_mesh_kirchhoff_sbr.py", "test_picmus.py", "test_live_cpp.py", "test_metal_backend.py",
                    "test_open_fls_cal.py", "test_open_sas_cal.py", "test_open_array_32plus_cal.py", "test_sst_validation.py",
                    "test_sim_cpp_acoustic_laws.py", "test_realtime_kinematics.py")


def scenario(name: str) -> dict:
    return S.expanded(name)


def positions(sonar: dict) -> np.ndarray:
    """Element lever arms [N, 3] (python/gpusonar/sonar.py `_positions`, re-done here for the picture)."""
    arr = S._array(sonar)
    axis = np.asarray(arr.get("axis", [1, 0, 0]), float)
    axis /= np.linalg.norm(axis)
    if arr.get("layout", "uniform_line") == "stacked_lines":
        up = np.array([0.0, 0.0, -1.0]) - axis * -axis[2]
        up /= np.linalg.norm(up)
        parts = []
        for row in arr["rows"]:
            n = int(row.get("count", arr.get("count")))
            along = (np.arange(n) - (n - 1) / 2) * float(row.get("pitch", arr.get("pitch")))
            parts.append(along[:, None] * axis + float(row.get("up", 0.0)) * up)
        return np.vstack(parts)
    if arr.get("layout") == "line":
        return np.asarray(arr["positions"], float)[:, None] * axis
    n = int(arr["count"])
    return ((np.arange(n) - (n - 1) / 2) * float(arr["pitch"]))[:, None] * axis


def _arrow(ax, a, b, color=MUTED, lw=1.2, ls="-", style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, lw=lw, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# --- figure 1: frames and lever arms --------------------------------------------------------------------------------

def fig_frames(path):
    fls = scenario("fls_120k_transit")
    sas = scenario("sas_minsas_survey")
    pop = S.sonar_config("flank_long_range_3row")
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.6))
    # FLS Mills cross: receive line along y (athwartships), transmit line along z below it.
    s = fls["_sonar"]
    rx = positions(s) * 1000.0
    tx = s["transmit"]
    line = tx["line"]
    n = int(line["count"])
    z = (np.arange(n) - (n - 1) / 2) * float(line["pitch"]) * 1000.0 + float(tx["lever_arm"][2]) * 1000.0
    beam_id = tx.get("default_beam") or tx["beams"][0]["id"]
    beam = next(b for b in tx["beams"] if beam_id == b["id"] or beam_id in (b.get("aliases") or []))
    wide = beam["elements"]
    drv = np.zeros(n, bool)
    drv[wide["first"]:wide["first"] + wide["count"]] = True
    ax = axs[0]
    ax.scatter(rx[:, 1], rx[:, 2], s=6, color=BLUE)
    ax.scatter(np.zeros(n)[~drv], z[~drv], s=10, color=GRID, edgecolor=MUTED, lw=0.4)
    ax.scatter(np.zeros(n)[drv], z[drv], s=14, color=ORANGE)
    ax.invert_yaxis()
    ax.set_xlabel("y, body (m x 1e-3; + starboard)")
    ax.set_ylabel("z, body (m x 1e-3; + down)")
    ax.set_title(f"{fls['sonar']}: Mills cross, seen from ahead", fontsize=9.5, loc="left")
    ax.text(rx[-1, 1], 10, f"receive line: {len(rx)} x {float(S._array(s)['pitch']) * 1e3:g} mm", color=BLUE, ha="right", va="top")
    ax.text(12, z[-1], f"transmit line: {n} x {float(line['pitch']) * 1e3:.3f} mm\ncentre at lever_arm z = {float(tx['lever_arm'][2]):g} m\n"
                       f"orange: the {wide['count']} driven by\nthe default beam '{beam['id']}'", color=ORANGE, va="bottom", fontsize=8)
    _clean(ax)
    # SAS: one line along x, looking to starboard and down.
    s = sas["_sonar"]
    p = positions(s)
    ax = axs[1]
    ax.scatter(p[:, 0], p[:, 1], s=8, color=BLUE)
    ax.scatter([0], [0], marker="*", s=90, color=ORANGE, zorder=3)
    b = np.asarray(S._array(s)["boresight"], float)
    _arrow(ax, (0, 0), (0, 0.4 * b[1] / np.hypot(b[1], 1e-9)), color=NAVY)
    ax.text(0.02, 0.4, f"boresight {S._array(s)['boresight']}\n(starboard, {np.degrees(np.arcsin(b[2])):.0f} deg down)", color=NAVY, fontsize=8)
    ax.text(p[-1, 0], -0.06, f"receive line: {len(p)} x {float(S._array(s)['pitch']) * 1e3:.2f} mm along x", color=BLUE, ha="right")
    ax.text(0.03, -0.12, "projector at lever_arm [0, 0, 0]", color=ORANGE, fontsize=8)
    ax.set_xlim(-0.7, 0.7)
    ax.set_ylim(-0.2, 0.6)
    ax.set_xlabel("x, body (m; + forward)")
    ax.set_ylabel("y, body (m; + starboard)")
    ax.set_title(f"{sas['sonar']}: plan view", fontsize=9.5, loc="left")
    _clean(ax)
    # Flank face: three rows along x, projector at the bottom centre.
    p = positions(pop)
    ax = axs[2]
    ax.scatter(p[:, 0], p[:, 2], s=8, color=BLUE)
    lx = pop["transmit"]["lever_arm"]
    ax.scatter([lx[0]], [lx[2]], marker="*", s=110, color=ORANGE, zorder=3)
    ax.invert_yaxis()
    for row in S._array(pop)["rows"]:
        ax.text(p[:, 0].max() + 0.15, -float(row["up"]), f"up = {row['up']:g} m", va="center", fontsize=8, color=BLUE)
    ax.text(lx[0] + 0.15, lx[2], f"projector lever_arm {lx} m", color=ORANGE, va="center", fontsize=8)
    ax.set_xlabel("x, body (m; along the face)")
    ax.set_ylabel("z, body (m; + down)")
    ax.set_xlim(p[:, 0].min() - 0.3, p[:, 0].max() + 2.6)
    ax.set_title("flank_long_range_3row: the face, seen from outboard", fontsize=9.5, loc="left")
    _clean(ax)
    fig.suptitle("Body frame (x forward, y starboard, z down; rotated by roll, pitch, yaw into world NED). "
                 "Element positions are lever arms from the platform origin.", fontsize=9, x=0.01, ha="left", color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- figure 2: image-source paths and the apparent positions q, p ------------------------------------------------------

def fig_image_source(path):
    cfg = scenario("fls_120k_transit")
    prop = cfg["propagation"]
    zb = float(prop["bottom_z"])
    plat = np.asarray(cfg["platform"]["position"], float)
    tx_z = plat[2] + float(cfg["_sonar"]["transmit"]["lever_arm"][2])
    buoy = next(i for i in cfg["scene"] if i.get("label") == "mooring_buoy")
    tgt = np.array([buoy["centre"][0], buoy["centre"][2]])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axhspan(-6, 0, color=PANEL_BG)
    ax.axhline(0, color=NAVY, lw=1.2)
    ax.axhline(zb, color=YELLOW, lw=2)
    ax.text(-93, -1.5, "sea surface z = 0: R = -1 (no wind loss in this tier)", color=NAVY, fontsize=8)
    ax.text(235, zb - 1.5, f"bed z = {zb:g} m: Rayleigh, environment bottom {cfg['environment']['bottom']}", color=MUTED, fontsize=8, ha="right")
    src = np.array([0.0, tx_z])
    images = {"direct": tgt, "surface": np.array([tgt[0], -tgt[1]]), "bottom": np.array([tgt[0], 2 * zb - tgt[1]])}
    colors = {"direct": BLUE, "surface": AQUA, "bottom": ORANGE}
    for k, im in images.items():
        if k == "direct":
            ax.plot([src[0], tgt[0]], [src[1], tgt[1]], color=colors[k], lw=1.6)
        else:
            zp = 0.0 if k == "surface" else zb
            x_hit = src[0] + (zp - src[1]) / (im[1] - src[1]) * (im[0] - src[0])
            ax.plot([src[0], x_hit, tgt[0]], [src[1], zp, tgt[1]], color=colors[k], lw=1.6)
            ax.plot([x_hit, im[0]], [zp, im[1]], color=colors[k], lw=1.0, ls=":")
            ax.scatter([im[0]], [im[1]], s=28, color=colors[k], marker="x")
            ax.text(im[0] - 4, im[1] - (2.5 if k == "surface" else 4), f"{k} image (apparent position)", color=colors[k], fontsize=8,
                    va="center", ha="right")
    ax.scatter([0], [tx_z], marker="*", s=120, color=ORANGE, zorder=4)
    ax.scatter([0], [plat[2]], s=30, color=BLUE, zorder=4)
    ax.text(-3, tx_z + 3, f"tx_position z = {tx_z:g} m", ha="right", color=ORANGE, fontsize=8)
    ax.text(-3, plat[2] - 2.5, f"rx_reference (array centroid) z = {plat[2]:g} m", ha="right", color=BLUE, fontsize=8)
    ax.scatter([tgt[0]], [tgt[1]], s=60, color=INK, zorder=4)
    ax.text(tgt[0] + 3, tgt[1] + 3, f"{buoy['label']} ({tgt[0]:g} m ahead, {tgt[1]:g} m deep)", fontsize=8)
    ax.set_ylim(2 * zb - tgt[1] + 22, -2 * tgt[1] - 6)
    ax.set_xlim(-95, 240)
    ax.set_xlabel("horizontal range from the sonar (m)")
    ax.set_ylabel("depth z (m, + down)")
    ax.set_title(f"{cfg['name']} (image_source, ImageSourceProvider, max_order {prop.get('max_order')}): 3 outbound x 3 return eigenrays = 9 two-way "
                 "pairs per scatterer (two_way_paths)", fontsize=9.5, loc="left")
    ax.text(-93, 2 * zb - tgt[1] + 20, "q = tx_position + c x delay x launch (outbound), p = rx_reference + c x delay x launch (return, "
            "by reciprocity);\nthe echo kernel (synthesize_into) then takes straight lines q -> tx and p -> each element: "
            "per-element delays come from p's direction (apparent_positions)", fontsize=8, color=MUTED, va="bottom")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- figure 3: Bellhop's grid -----------------------------------------------------------------------------------------

def fig_bellhop(path):
    cfg = scenario("flank_12km")
    prop = cfg["propagation"]
    depth = float(prop["environment"]["depth"])
    dr, dz = float(prop["range_step"]), float(prop["depth_step"])
    plat = np.asarray(cfg["platform"]["position"], float)
    tx_z = plat[2] + float(cfg["_sonar"]["transmit"]["lever_arm"][2])
    ship = np.asarray(cfg["scene"][0]["positions"][2], float)
    rng = float(np.hypot(ship[0], ship[1]))
    grid_r = np.arange(1.0, float(prop["max_range"]) + dr, dr)       # sim/bellhop.py BellhopProvider.__init__ (min_range 1)
    grid_z = np.arange(0.5 * dz, depth, dz)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    ax.axhline(0, color=NAVY)
    ax.axhline(depth, color=YELLOW, lw=2)
    ax.scatter([0], [tx_z], marker="*", s=120, color=ORANGE, zorder=3)
    ax.text(150, tx_z, f"Bellhop source at the projector's depth, {tx_z:g} m (outbound);\nagain at rx_reference {plat[2]:g} m (return leg)",
            fontsize=8, color=ORANGE, va="center")
    ax.add_patch(plt.Rectangle((0, 0), float(prop["max_range"]), depth, fc=PANEL_BG, ec=GRID, zorder=0))
    ax.text(float(prop["max_range"]) / 2, depth * 0.72, f"receivers: ranges {grid_r[0]:g} to {grid_r[-1]:g} m every range_step {dr:g} m\n"
            f"x depths {grid_z[0]:g} to {grid_z[-1]:g} m every depth_step {dz:g} m: "
            f"{len(grid_r)} x {len(grid_z)} nodes (as BellhopProvider builds them)", ha="center", fontsize=8)
    ax.scatter([rng], [ship[2]], s=40, color=INK, zorder=3)
    ax.text(rng, ship[2] - 4, f"ship at {rng / 1000:.2f} km, {ship[2]:g} m", ha="right", fontsize=8)
    ax.set_ylim(depth + 8, -8)
    ax.set_xlim(-300, float(prop["max_range"]) + 300)
    ax.set_xlabel("horizontal range from the source (m): the same 2-D section on every bearing")
    ax.set_ylabel("depth (m)")
    ax.set_title(f"{cfg['name']}: one Bellhop run per source depth (BellhopProvider)", fontsize=9.5, loc="left")
    _clean(ax)
    ax = axs[1]
    k0 = int(round((rng - 1.0) / dr))
    rr = 1.0 + dr * np.arange(k0 - 2, k0 + 3)
    zz = np.arange(dz / 2, 12, dz)
    R, Z = np.meshgrid(rr, zz)
    ax.scatter(R, Z, s=14, color=GRID, edgecolor=MUTED, lw=0.4)
    ir = int(round((rng - 1.0) / dr))
    node = (1.0 + ir * dr, dz / 2 + round((ship[2] - dz / 2) / dz) * dz)
    ax.scatter([node[0]], [node[1]], s=50, color=BLUE, zorder=3)
    ax.scatter([rng], [ship[2]], s=40, color=INK, zorder=4)
    _arrow(ax, node, (rng, ship[2]), color=BLUE)
    ax.text(node[0], node[1] + 2.2, "nearest node: its arrivals\n(delays, angles, bounce counts)", color=BLUE, fontsize=8, ha="center")
    ax.text(rr[0], 11.5, "delay + (dr cos a + dz sin a) / c(point):\nfirst-order correction to the point", fontsize=8, color=MUTED)
    ax.set_ylim(12.5, -1)
    ax.set_xlabel("range (m)")
    ax.set_ylabel("depth (m)")
    ax.set_title("the lookup near the ship", fontsize=9.5, loc="left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- figure 4: Bellhop3D bins -----------------------------------------------------------------------------------------

def fig_eigenray3d(path):
    cfg = scenario("flank_seamount_3d")
    prop = cfg["propagation"]
    step = float(prop.get("bearing_step", 0.5))
    span = float(prop.get("azimuth_span", 120.0))
    pts = []
    for item in cfg["scene"]:
        if item.get("positions"):
            pts += item["positions"]
    pts = np.asarray(pts, float)
    plat = np.asarray(cfg["platform"]["position"], float)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    brg = np.degrees(np.arctan2(pts[:, 1] - plat[1], pts[:, 0] - plat[0]))
    mean = float(np.mean(brg))
    r = float(np.max(np.hypot(pts[:, 0] - plat[0], pts[:, 1] - plat[1]))) * 1.15
    ax.add_patch(Wedge((plat[1], plat[0]), r, 90 - (mean + span / 2), 90 - (mean - span / 2), fc=PANEL_BG, ec=GRID))
    for b in np.unique(np.rint(brg / step) * step):
        t = np.radians(b)
        ax.plot([plat[1], plat[1] + r * np.sin(t)], [plat[0], plat[0] + r * np.cos(t)], color=AQUA, lw=0.6)
    ax.scatter(pts[:, 1], pts[:, 0], s=12, color=INK)
    ax.scatter([plat[1]], [plat[0]], marker="*", s=120, color=ORANGE)
    ax.text(plat[1] + r * 0.03, plat[0] + r * 0.06, "source: one Bellhop3D run per position\n(x, y rounded to 1 m)", color=ORANGE, fontsize=8)
    ax.text(1.02, 0.75, f"n_beta azimuths over azimuth_span {span:g} deg\nabout the mean bearing of the points (shaded);\n\n"
            f"receivers only on the bearings the points need,\nsnapped to bearing_step {step:g} deg (green line);\n\n"
            "x the depths and ranges of the 2-D grid\n(range_step, depth_step), nodes not yet cached",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")
    ax.set_aspect("equal")
    ax.set_xlabel("east y (m)")
    ax.set_ylabel("north x (m)")
    ax.set_title(f"{cfg['name']} (eigenray3d, Bellhop3DProvider)", fontsize=9.5, loc="left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- figure 5: curved rays through the thermocline (drawn by Snell stepping here) -------------------------------------

def _trace(z0, a0, zc, cc, zmax, xmax, ds=0.25):
    """Ray (x, z) by Snell's law, a = grazing angle (+ down), small steps; reflects at 0 and zmax. Picture only."""
    c = lambda z: np.interp(z, zc, cc)  # noqa: E731
    p = np.cos(a0) / c(z0)
    x, z, sgn = 0.0, z0, np.sign(a0) or 1.0
    xs, zs = [x], [z]
    while x < xmax and len(xs) < 20000:
        cos_a = min(p * c(z), 1.0)
        sin_a = np.sqrt(max(1.0 - cos_a ** 2, 0.0))
        if sin_a < 1e-4:
            sgn = -sgn
            sin_a = 1e-4
        x += ds * cos_a
        z += sgn * ds * sin_a
        if z < 0:
            z, sgn = -z, 1.0
        if z > zmax:
            z, sgn = 2 * zmax - z, -1.0
        xs.append(x)
        zs.append(z)
    return np.array(xs), np.array(zs)


def fig_refracted(path):
    cfg = scenario("fls_120k_thermocline")
    prof = cfg["environment"]["profile"]
    zc, cc = np.asarray(prof["depth"], float), np.asarray(prof["speed"], float)
    zmax = float(cfg["environment"]["site_water_depth"])
    z0 = float(cfg["platform"]["position"][2])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 5]})
    ax = axs[0]
    ax.plot(cc, zc, color=NAVY, lw=1.8)
    ax.axhline(z0, color=ORANGE, lw=0.8, ls="--")
    ax.set_ylim(zmax, 0)
    ax.set_xlabel("c (m/s)")
    ax.set_ylabel("depth (m)")
    ax.set_title("profile", fontsize=9.5, loc="left")
    _clean(ax)
    ax = axs[1]
    for a in np.radians([-6, -4, -2, -1, 0.5, 1, 2, 4, 6]):
        x, z = _trace(z0, a, zc, cc, zmax, 300.0)
        ax.plot(x, z, color=BLUE, lw=0.8)
    for item in cfg["scene"]:
        c0 = item["centre"]
        ax.scatter([np.hypot(c0[0], c0[1])], [c0[2]], s=40, color=INK, zorder=3)
        ax.text(np.hypot(c0[0], c0[1]) + 3, c0[2], item["label"], fontsize=8, va="center")
    ax.scatter([0], [z0], marker="*", s=120, color=ORANGE, zorder=3)
    ax.axvline(float(cfg["truth"]["shadow_boundary_m"]), color=MUTED, ls=":")
    ax.text(float(cfg["truth"]["shadow_boundary_m"]) + 2, 13, f"shadow boundary at the sonar's depth, {cfg['truth']['shadow_boundary_m']:g} m\n(scenario truth: Bellhop and the tier)",
            fontsize=8, color=MUTED, va="top")
    ax.axhspan(18, 25, color=PANEL_BG, zorder=0)
    ax.text(298, 21.5, "thermocline 18-25 m", ha="right", va="center", fontsize=8, color=MUTED)
    ax.set_ylim(zmax, 0)
    ax.set_xlim(0, 300)
    ax.set_xlabel("horizontal range (m)")
    ax.set_title(f"{cfg['name']} (refracted, RefractedProvider): rays from the sonar at {z0:g} m bend in the profile.\n"
                 "Fan of -6 to +6 deg drawn here by Snell stepping (picture only); the tier solves each eigenray in closed form",
                 fontsize=9.5, loc="left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- figure 6: reverberation rings and the point seabed --------------------------------------------------------------

def fig_reverb(path):
    lr = scenario("flank_12km")
    sas = scenario("sas_minsas_survey")
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    win = lr["_sonar"]["receive"]["window"]["range"]
    for r in np.linspace(win[0], win[1], 8):
        ax.add_patch(Wedge((0, 0), r, 0, 180, width=60, fc=PANEL_BG, ec=GRID, lw=0.6))
    for t in np.radians(np.arange(0, 181, 10)):
        ax.plot([0, win[1] * np.cos(t)], [0, win[1] * np.sin(t)], color=AQUA, lw=0.5)
    ax.scatter([0], [0], marker="*", s=120, color=ORANGE)
    ax.text(0, -900, "one provider call from the array centre serves both legs (monostatic default)", ha="center", fontsize=8, color=ORANGE)
    ax.text(0, win[1] * 1.03, f"range rings across the window {win[0]:g}-{win[1]:g} m x azimuth sectors;\n"
            "power = sum over eigenray pairs x strength x ring area, then a Gaussian series per sector (reverb.py)",
            ha="center", fontsize=8, color=MUTED)
    items = ", ".join(str(i.get("model", "lambert")) + (f" {i['mu_db']:g} dB" if i.get("mu_db") is not None else "")
                      for i in lr["reverberation"])
    ax.text(0, win[0] * 0.5, f"{lr['name']}: {items}", ha="center", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlim(-win[1] * 1.05, win[1] * 1.05)
    ax.set_ylim(-1500, win[1] * 1.15)
    ax.axis("off")
    ax.set_title("long-range: boundary reverberation by the scattering function", fontsize=9.5, loc="left")
    ax = axs[1]
    floor = next(i for i in sas["scene"] if i["type"] == "seafloor")
    rng = np.random.default_rng(0)
    n = int(40 * float(floor["density"]))
    x = rng.uniform(*floor["x_range"], n)
    y = rng.uniform(*floor["y_range"], n)
    ax.scatter(y, x, s=2, color=MUTED)
    for leg in sas["platform"]["legs"]:
        st = np.asarray(leg["start"], float)
        d = np.array([np.cos(np.radians(leg["heading_deg"])), np.sin(np.radians(leg["heading_deg"]))])
        L = float(sas["platform"]["speed"]) * float(sas["pings"]["interval"]) * (int(leg["pings"]) - 1)
        _arrow(ax, (st[1], st[0]), (st[1] + L * d[1], st[0] + L * d[0]), color=ORANGE, lw=1.6)
    area = (floor["x_range"][1] - floor["x_range"][0]) * (floor["y_range"][1] - floor["y_range"][0])
    ax.text(floor["y_range"][1] + 1, floor["x_range"][1], f"scene seafloor: {floor['density']:g} points per m^2 "
            f"({int(area * float(floor['density']))} points; {n} drawn)\n"
            f"Lambert {floor['lambert_mu_db']:g} dB (seafloor_patch);\nthe same points every ping: coherent,\nso SAS can focus them",
            fontsize=8, va="top")
    ax.text(1, 2, "survey legs (platform.legs)", color=ORANGE, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("east y (m)")
    ax.set_ylabel("north x (m)")
    ax.set_title(f"{sas['name']}: SAS seabed as point scatterers", fontsize=9.5, loc="left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- figure 7: what simulate_ping does, in order ---------------------------------------------------------------------

PING_STAGES = [
    ("make_record", "empty record: geometry (tx lever_arm, element lever arms), sub-ping navigation.ins (D-377)", NAVY),
    ("scene.evaluate", "targets (+ retarded hit-time, D-377), C++20 MeshBVH PO/SBR (D-367), seabed points", BLUE),
    ("visible", "shadows: per-leg unfolded path (curved earliest path on refracted)", BLUE),
    ("two_way_paths", "tier's eigenrays from tx_position & rx_reference; 3-D Fermat ray Doppler (D-377)", BLUE),
    ("synthesize_into", "2-stage zero-atomic GPU / 0-ULP AVX2 echo kernel + sub-ping INS; host / CUDA / Metal", ORANGE),
    ("_add_reverberation_items", "C++20 acoustic_laws, 3-D relief, WorldTexture K-clutter & boundary/volume series", ORANGE),
    ("add_sources", "one-way radiating sources (Wales-Heitmeyer / DEMON ship stream)", ORANGE),
    ("direct_arrival", "projector heard directly (opt-in, bottom-centre T170)", ORANGE),
    ("add_reference_signal", "board sync bursts; true clocks then cleared", AQUA),
    ("apply_channel_errors", "per-channel gain / phase / position errors", AQUA),
    ("add_noise", "white noise; then ambient (Wenz / components, coherent) and fitted noise", AQUA),
    ("apply_analog_filter", "front-end filter (opt-in Butterworth / Chebyshev-I / Bessel)", AQUA),
    ("apply_front_end", "overload model, or apply_hardware_tvg", AQUA),
    ("apply_impairments", "I/Q impairments (opt-in)", AQUA),
    ("apply_adc", "quantise and clip (receiver.adc)", AQUA),
    ("RecordWriter", "run_scenario: records + truth into the container", NAVY),
]


def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(12, 7.6))
    ax.axis("off")
    n = len(PING_STAGES)
    for i, (name, what, col) in enumerate(PING_STAGES):
        y = n - i
        ax.add_patch(FancyBboxPatch((0.2, y - 0.38), 3.0, 0.76, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="none"))
        ax.text(1.7, y, name, ha="center", va="center", color="white", fontsize=8.5, family="monospace")
        ax.text(3.45, y, what, va="center", fontsize=8.5)
        if i < n - 1:
            _arrow(ax, (1.7, y - 0.4), (1.7, y - 0.6), color=MUTED)
    ax.text(8.6, n - 1, "then the chains read the record:", fontsize=9, weight="bold")
    for k, (name, what) in enumerate((("fan_image", "FLS fan (recon/fls.py)"), ("sas_image", "SAS stripmap (recon/sas.py)"),
                                      ("LiveChain", "live chain, Python or C++ (FLS deploy, long-range)"))):
        ax.add_patch(FancyBboxPatch((8.6, n - 2.2 - k * 1.1), 2.6, 0.76, boxstyle="round,pad=0.02,rounding_size=0.08", fc=VIOLET, ec="none"))
        ax.text(9.9, n - 1.82 - k * 1.1, name, ha="center", va="center", color="white", family="monospace", fontsize=8.5)
        ax.text(8.6, n - 2.45 - k * 1.1, what, fontsize=8)
    ax.set_xlim(0, 12)
    ax.set_ylim(0.3, n + 0.7)
    ax.set_title("simulate_ping, stage by stage (python/gpusonar/sim/simulator.py); blue: geometry and paths, orange: signal, "
                 "green: receiver", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --- the worked examples' numbers, for docs/SIMULATION_SETUP.md (generated, held by the test) ------------------------

EXAMPLES = (("FLS, a classic Mills cross", "fls_120k_transit"), ("SAS", "sas_minsas_survey"), ("long-range, 12 km", "flank_12km"))
DOC = ROOT / "docs" / "SIMULATION_SETUP.md"
BEGIN = "<!-- simulation_setup:examples (generated by tools/simulation_setup_diagrams.py --doc: do not edit) -->"
END = "<!-- /simulation_setup:examples -->"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def example_rows(name: str) -> list:
    cfg = scenario(name)
    s = cfg["_sonar"]
    env = cfg["environment"]
    arr = S._array(s)
    tx = s["transmit"]
    wf = tx["waveform"]
    rx = s["receive"]
    plat = cfg.get("platform") or {}
    pings = cfg.get("pings") or {}
    sfile = f"configs/sonars/{cfg['sonar']}.yaml (+ base, + sonar_overrides)"
    cfile = f"configs/scenarios/{name}.yaml"
    rows = [("sonar", f"`{cfg['sonar']}` ({S.FAMILY[s['mode']]}): {S.sonar_type(s)}", cfile),
            ("receive elements", f"{len(positions(s))} at pitch {_fmt(float(arr.get('pitch', float('nan'))))} m along {_fmt(arr.get('axis'))}"
             + (f", rows at up = {_fmt([r['up'] for r in arr['rows']])} m" if arr.get("rows") else ""), sfile),
            ("array boresight (body)", _fmt(arr.get("boresight")), sfile),
            ("transmitter", ("vertical line of " + f"{tx['line']['count']} at {_fmt(float(tx['line']['pitch']))} m, default beam {tx.get('default_beam')}, schedule {_fmt(tx.get('schedule') or [[tx.get('default_beam')]])}"
                             if tx.get("line") else f"point projector") + f", lever_arm {_fmt(tx.get('lever_arm', [0, 0, 0]))} m", sfile),
            ("pulse", f"{str(wf['type']).upper()} {_fmt(float(wf['f_start']))}-{_fmt(float(wf.get('f_stop', wf['f_start'])))} Hz, "
                      f"{_fmt(float(wf['duration']))} s, {_fmt(wf.get('source_level_db_rms', wf.get('source_level_db')))} dB re 1 uPa at 1 m (rms)", sfile),
            ("record", f"{rx.get('kind')} at {_fmt(float(rx['sample_rate']))} Hz, window over ranges {_fmt(rx['window'].get('range'))} m, "
                       f"{rx.get('adc_bits')}-bit ADC", sfile),
            ("water", f"c = {float(env['sound_speed']):.1f} m/s at the sonar" + (f", profile {_fmt(env['profile']['depth'])} m" if env.get('profile') else ", isovelocity")
                      + (f", depth {_fmt(float(env['site_water_depth']))} m" if env.get('site_water_depth') is not None else ", no bed in the site")
                      + (f", wind {_fmt(float(env['wind_speed']))} m/s" if env.get('wind_speed') is not None else ""), f"environment {env.get('name', 'inline')}"),
            ("tier", f"`{cfg['fidelity']}` ({'ours (paths: own)' if cfg['fidelity'] == 'eigenray' and (cfg.get('propagation') or {}).get('paths', 'own') == 'own' else S.PROGRAM[cfg['fidelity']]})", cfile),
            ("propagation", _fmt({k: v for k, v in (cfg.get('propagation') or {}).items() if k != 'environment'}) or "none", cfile + " (filled from the environment)")]
    if plat.get("legs"):
        rows.append(("platform", f"{len(plat['legs'])} legs at {_fmt(float(plat['speed']))} m/s: " + "; ".join(
            f"start {_fmt(l['start'])}, heading {_fmt(float(l['heading_deg']))} deg, {l['pings']} pings" for l in plat["legs"]), cfile))
    else:
        rows.append(("platform", f"position {_fmt(plat.get('position'))} m, velocity {_fmt(plat.get('velocity'))} m/s, rpy {_fmt(plat.get('rpy'))}", cfile))
    rows.append(("pings", f"{pings.get('count', 'per leg')} every {_fmt(float(pings.get('interval', 1.0)))} s", cfile))
    for item in cfg.get("scene") or []:
        where = item.get("centre") or item.get("origin") or (item.get("positions") or [None])[0] or item.get("min") or item.get("start")
        if item.get("x_range") is not None:
            where = f"x {_fmt(item['x_range'])}, y {_fmt(item['y_range'])} m"
        strength = item.get("target_strength_db", item.get("mu_db", item.get("lambert_mu_db")))
        rows.append((f"scene: {item['type']} `{item.get('label', '')}`", f"at {_fmt(where)}" + (f", {_fmt(strength)} dB" if strength is not None else "")
                     + (f", velocity {_fmt(item['velocity'])}" if item.get("velocity") else ""), cfile))
    for it in cfg.get("reverberation") or []:
        rows.append(("reverberation", _fmt({k: v for k, v in it.items()}), cfile))
    noise = (cfg.get("receiver") or {}).get("ambient_noise")
    rows.append(("noise", _fmt(noise) if noise else f"white rms {_fmt((cfg.get('receiver') or {}).get('noise_rms', 0.0))}", cfile))
    return rows


def examples_markdown() -> str:
    out = [BEGIN]
    for title, name in EXAMPLES:
        out += ["", f"#### {title}: `{name}`", "", "| quantity | value | from |", "| --- | --- | --- |"]
        out += [f"| {a} | {b.replace('|', '/')} | `{c}` |" for a, b, c in example_rows(name)]
    out += ["", END]
    return "\n".join(out)


def fill_doc(text: str) -> str:
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return head + examples_markdown() + tail


def fig_validation(path):
    colors = {"program": ORANGE, "data": AQUA, "analytic": BLUE, "own": GRID, "none": A.RED_ACCENT}
    words = {"program": "outside program, separate process", "data": "public data set / benchmark", "analytic": "closed form / published formula",
             "own": "our code against itself", "none": "NOTHING independent"}
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.axis("off")
    n = len(VALIDATION)
    for i, (part, checks) in enumerate(VALIDATION):
        y = n - i
        ax.text(0.1, y, part, va="center", fontsize=9, weight="bold")
        for j, (name, kind) in enumerate(checks):
            x = 2.9 + j * 2.6
            none = kind == "none"
            ax.add_patch(FancyBboxPatch((x, y - 0.33), 2.45, 0.66, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc=SURFACE if none else colors[kind], ec=colors[kind] if none else "none", lw=1.4, ls="--" if none else "-"))
            ax.text(x + 1.22, y, ("missing: " if none else "") + name, ha="center", va="center", fontsize=7.8,
                    color=colors[kind] if none else (INK if kind == "own" else "white"))
    for k, (kind, w) in enumerate(words.items()):
        ax.add_patch(FancyBboxPatch((0.1 + k * 2.6, -0.35), 0.3, 0.3, boxstyle="round,pad=0.01",
                                    fc=SURFACE if kind == "none" else colors[kind], ec=colors[kind], ls="--" if kind == "none" else "-"))
        ax.text(0.5 + k * 2.6, -0.2, w, va="center", fontsize=8)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(-0.7, n + 0.7)
    ax.set_title("What checks each part (docs/SYSTEM_SUMMARY.md section 8). Outside programs are never linked; PyRAM is imported by tests only",
                 fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


DRAW = {"validation_map": fig_validation, "frames": fig_frames, "image_source_paths": fig_image_source, "bellhop_grid": fig_bellhop,
        "eigenray3d_bins": fig_eigenray3d, "refracted_rays": fig_refracted, "reverb_and_seabed": fig_reverb,
        "ping_pipeline": fig_pipeline}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="", help="comma-separated figure names")
    ap.add_argument("--doc", action="store_true", help="rewrite the worked-example tables of docs/SIMULATION_SETUP.md only")
    args = ap.parse_args(argv)
    if args.doc:
        DOC.write_text(fill_doc(DOC.read_text(encoding="utf-8")), encoding="utf-8")
        print("wrote the worked examples of docs/SIMULATION_SETUP.md")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name in [n for n in args.only.split(",") if n] or FIGURES:
        DRAW[name](OUT / f"{name}.png")
        print(f"wrote docs/simulation_setup/{name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
