#!/usr/bin/env python3
"""Diagrams for docs/ARCHITECTURE.md, docs/DEPLOYMENT.md and docs/SIM_CALIBRATION.md.

    tools/architecture_diagrams.py        # writes docs/architecture/*.png (all 9 diagrams)

The backend table (which stage runs where) is data in this file, STAGES, and is checked
against the code by tests/python/test_architecture.py: a stage listed as having a CUDA
implementation must expose one.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8b5fd6"
NAVY, TEAL_DARK, RED_ACCENT = "#183b66", "#0f766e", "#c93b2b"
INK, MUTED, SURFACE, GRID, PANEL_BG = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d2", "#f3f2ee"
plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9,
    "text.color": INK,
})

# (group, stage, host implementation, CUDA implementation or None, how it is reached, note)
# Ten CUDA translation units under libs/ (checked by tools/software_diagrams.py) plus stacked-row
# elevation steering on backproject_cuda.cu = 11 CUDA-capable stage rows here.
STAGES = [
    ("Simulator", "Ocean & seabed feeds (WOA23, Argo, GEBCO, CRUST1.0)", "Python (h5py, NumPy)", None,
     "environment_feeds, fetch_environment.py", "TEOS-10 v_75, Saunders p(z), cast_anchor_local (D-299, sonar-mhu8)"),
    ("Simulator", "3-D triangle meshes: Kirchhoff PO, SBR & shadows", "C++20 OpenMP (NumPy kept)", None,
     "sim.mesh_targets, libs/sim/src/mesh_targets.cpp", "196.6x C++ LBVH + Gordon sinc PO + 2/3-bounce SBR (D-301, D-367)"),
    ("Simulator", "Echo synthesis (every scatterer, path and channel)", "C++ AVX2/OpenMP", "2-stage zero-atomic, CUDA",
     "core.synthesize_into(backend=)", "0-ULP AVX2 (D-356), zero-atomic GPU (D-367), PoseRingBuffer INS (D-377), HFM re-seed 8 / Metal 4 (D-338)"),
    ("Simulator", "Paths: free field, images, sediment & own_rays 2-D", "C++20 (NumPy kept)", None,
     "sim.propagation, own_rays (paths: own, D-361)", "layered (U,W), elastic W_pp/W_ps, 35/35 Bellhop parity, Fermat Doppler (D-377)"),
    ("Simulator", "Paths: refracted (curved, depth-only profile; opt-in)", "C++ and NumPy", None,
     "sim.refraction (fidelity: refracted)", "KMAH n_caustic + A3 Pearcey / A2 Airy SPARC-clean (D-332, D-366)"),
    ("Simulator", "Paths: Bellhop, Bellhop3D & wave oracles", "external programs", None,
     "sim.bellhop(.brc), bellhop3d; test_wave_oracles", "GPL-3 child procs: bellhop[3d] (+ batched 3-D reverb, D-374); bounce, scooter, krakenc, sparc"),
    ("Simulator", "Coarse boundary/volume laws & ReverbPower builder", "C++20 OpenMP (Python kept)", None,
     "libs/sim/src/acoustic_laws.cpp, sim.{bottom,surface}", "spectral_3d (D-375), dahl_1999 / bragg_capillary / two_scale (D-376), C++20 port (D-378)"),
    ("Simulator", "Boundary reverberation: sum over sectors into channels", "C++ kernel (NumPy kept)", "same kernel, CUDA",
     "sim.reverb(backend=, engine=)", "per-freq Doppler (D-251), J&R 13.26, WorldTexture K-clutter (D-371), 3-D relief (D-374)"),
    ("Simulator", "Ambient noise, analog filter, impairments, ADC", "NumPy / SciPy", None,
     "sim.noise, sim.receiver, ambient", "Wenz by component (opt-in, D-342); Butterworth/Cheby1/Bessel, I/Q IRR (D-301), ADC"),
    ("Conditioning", "Baseband conversion, pulse compression", "C++ (pocketfft)", "cuFFT",
     "recon.prepare(backend=)", "analytic CW, LFM, HFM (WaveformType::Hfm=4, D-283), Gaussian, Arbitrary"),
    ("Conditioning", "Calibration, TVG, whitening, median TVG, DRC", "C++", None,
     "core.whiten, core.drc ...", "light"),
    ("Conditioning", "Decimate first, board synchronisation", "C++ (libs/live) and NumPy", None,
     "live chain (decimate, sync); sync", "Hann-sinc blocks in parallel (D-191, D-195)"),
    ("Conditioning", "Array calibration", "C++ (libs/live) and NumPy", None,
     "calibrate; core.calibrate_*_cpp", "once per trial"),
    ("Imaging", "Backprojection: fan, stripmap, volume, range x bearing", "C++ kernel, OpenMP", "same kernel, CUDA",
     "core.backproject, BpSession(cuda_graph=)", "scene imaging_profile default across 23 deploys (D-362), 20-97x cold-start (D-370), DLPack (D-302)"),
    ("Imaging", "Far-field beamformer, MVDR", "C++ (libs/live) and NumPy", "same templates, CUDA",
     "beamformer: farfield | mvdr; flank", "D-122; the live chain's default is the kernel"),
    ("Imaging", "Motion estimation (SAS): delays between pings", "NumPy (default), C++", "CUDA (opt-in)",
     "MotionOptions.delay_backend", "nadir_blank_factor=1.05 default (23-25x glint error cut, D-368); D-148"),
    ("Imaging", "Motion estimation (SAS): the solve", "C++ and Ceres", None,
     "motion", "BSD Ceres (ASASIN Eq. 8) + multipath_suppression: auto (D-368)"),
    ("Detection", "CFAR", "C++ kernel", "same kernel, CUDA",
     "detect.cfar(backend=)", ""),
    ("Detection", "Multiscale detector: the cell statistic", "C++ (libs/live) and NumPy", "same kernels, CUDA",
     "cell_statistic: multiscale (the live chain's default)",
     "cal_s350e7 + tail_span_m=60 -> FLK-3 met (D-360); DetectorHullKernel (D-288); sidelobe/tone vetoes (D-369)"),
    ("Detection", "Batched Doppler: sweep bank and tone filter bank", "C++ (libs/live) and NumPy", "same templates, CUDA",
     "chain doppler (sweep_bank, tone: bank; batched)",
     "BankBpRowKernel (D-287) + winning-hypothesis 3-D elevation/SBL demodulation (D-369)"),
    ("Detection", "Sparse Bayesian bearings (active gates, passive)", "C++ fused L1, OpenMP", "same kernels, CUDA",
     "core.doa_gate(backend=), core.doa_passive, doa: sbl", "66x faster fused host (10 ms/gate, D-356); <= 64 ch per row"),
    ("Detection", "Stacked rows: per-row maps, elevation at each detection", "C++ (libs/live) and NumPy", "same kernel, CUDA",
     "chain: {elevation: {...}}", "on backprojection kernel (+ sweep_bank demod, D-369); depth, fold & cast_anchor_local on CPU"),
    ("Detection", "Clustering, tracking, classification, multipath depth", "C++ (libs/live) and NumPy", None,
     "live chain; detect, classify, multipath_depth", "JPDA + range_doppler=full + max_step_fraction=0.65 + wall/bed ghosts"),
    ("Live chain", "Board stream, DLPack views, passive listen, report", "C++", None,
     "sonar_live, sonar_live_holoscan, LiveChain", "fine_power_dlpack (kDLCPU/kDLCUDA) + cuda_graph (D-302)"),
]

# Stages with a Metal kernel (libs/*/src/*_metal.{metal,mm}): written for Apple Silicon, never compiled by Apple's
# toolchain or run on an Apple GPU (docs/METAL.md, D-296, D-314, D-335, D-337, D-356, D-367..D-371, D-377). Drawn as a tag in the GPU column.
METAL_STAGES = {
    "Echo synthesis (every scatterer, path and channel)": "synth_metal",
    "Boundary reverberation: sum over sectors into channels": "reverb_metal",
    "Baseband conversion, pulse compression": "pulse_compression_metal",
    "Backprojection: fan, stripmap, volume, range x bearing": "backproject_metal",
    "Far-field beamformer, MVDR": "live_metal",
    "CFAR": "cfar_metal",
    "Multiscale detector: the cell statistic": "live_metal",
    "Batched Doppler: sweep bank and tone filter bank": "live_metal",
    "Sparse Bayesian bearings (active gates, passive)": "live_metal",
    "Stacked rows: per-row maps, elevation at each detection": "backproject_metal",
}


def lfm_doppler_loss_db(v: float, bw_hz: float, dur_s: float, c: float = 1500.0, alpha: float = 0.1) -> float:
    """Peak gain (dB, <= 0) of a plain matched filter on a linear sweep (Tukey alpha) echoed by a target closing at
    v m/s: the two-way time compression 1 + 2v/c leaves the quadratic phase pi (4 v / c) B T u^2, u = t/T in
    [-1/2, 1/2] (the sweep rate scales by (1 + 2v/c)^2); the best linear-phase (range) offset is searched. Ours,
    checked against the direct time-scaled simulation (tools/flank_physics_diagrams.matched_filter_doppler_response)."""
    u = np.linspace(-0.5, 0.5, 801)
    w = np.ones_like(u)
    edge = np.abs(u) > 0.5 * (1.0 - alpha)
    w[edge] = 0.5 * (1.0 + np.cos(np.pi * (np.abs(u[edge]) - 0.5 * (1.0 - alpha)) / (0.5 * alpha)))
    w /= np.sum(w)
    quad = np.pi * (4.0 * float(v) / float(c)) * bw_hz * dur_s * u ** 2
    df = np.linspace(-1.5, 1.5, 601) * (4.0 * abs(float(v)) / float(c)) * bw_hz
    resp = np.abs(np.exp(1j * (quad[None, :] + 2.0 * np.pi * df[:, None] * dur_s * u[None, :])) @ w)
    return float(20.0 * np.log10(np.max(resp) + 1e-12))


def box(ax, xy, w, h, text, color=BLUE, text_color="white", fs=8.5, ec="none", lw=0.8, pad=0.02, weight="normal"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle=f"round,pad={pad},rounding_size=0.08",
                                fc=color, ec=ec, lw=lw))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            color=text_color, fontsize=fs, fontweight=weight, linespacing=1.18)


def lane_card(ax, xy, w, h, title, subtitle="", border=GRID, bg=PANEL_BG, title_color=INK):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                fc=bg, ec=border, lw=1.0))
    ax.text(xy[0] + 0.16, xy[1] + h - 0.22, title, fontsize=9.5, fontweight="bold",
            color=title_color, va="center")
    if subtitle:
        ax.text(xy[0] + w - 0.16, xy[1] + h - 0.22, subtitle, fontsize=7.8,
                color=MUTED, ha="right", va="center")


def arrow(ax, a, b, color=MUTED, style="-|>", rad=0.0, lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, lw=lw, linestyle=ls,
                                 color=color, shrinkA=2, shrinkB=2, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def draw_dataflow(path):
    fig, ax = canvas(16.8, 8.6)
    ax.text(0.2, 8.26, "Sources & Ocean Feeds: every input yields PingRecord (schema 1.1.0)", color=MUTED, fontsize=10, fontweight="bold")
    box(ax, (8.65, 7.62), 7.95, 0.72,
        "environment_feeds.py & fetch_environment.py: WOA23, Argo/CMEMS CTD, GEBCO bathy, CRUST1.0,\n"
        "TEOS-10 v_75 & smooth cast_anchor_local dive blending -> Simulator site & Live pre_mission SSP",
        color=NAVY, fs=7.2)
    arrow(ax, (8.65, 7.98), (2.75, 7.34), color=NAVY, lw=1.0, ls="--")
    ax.plot([12.36, 12.36], [7.62, 3.34], color=NAVY, lw=1.0, ls="--")
    arrow(ax, (12.36, 3.34), (12.55, 3.34), color=NAVY, lw=1.0, ls="--")

    srcs = [
        ("Simulator scenario YAML\n(6 tiers + MeshBVH PO/SBR)", AQUA),
        ("Container (.h5) / tap\n(restarts from any stage)", AQUA),
        ("WAV + YAML sidecar\nor wav_watch directory", AQUA),
        ("UDP flank_udp blocks\n(+ BoardMerger / ClockEst.)", AQUA),
        ("Sensor Bridge frames\n(hsb.py LinuxReceiverOp)", AQUA),
        ("PICMUS & NVIDIA\nultrasound reference", AQUA),
    ]
    for i, (t, c) in enumerate(srcs):
        y = 6.95 - i * 0.96
        box(ax, (0.2, y), 2.55, 0.78, t, color=c, fs=7.5)
        arrow(ax, (2.75, y + 0.39), (3.35, 4.55))

    box(ax, (3.35, 3.80), 1.85, 1.5,
        "PingRecord (1.1.0)\nsamples (__dlpack__)\n+ geometry + pose +\nwaveform (Hfm=4)",
        color=INK, fs=7.6, weight="bold")

    ax.text(5.35, 5.42,
            "Library stages: called identically by pipeline.run, LiveChain & Holoscan",
            color=MUTED, fontsize=8.1, fontweight="bold")

    chain = [
        ("decimate, sync,\nblank, calibrate", 5.55),
        ("prepare (cuFFT)\nor sweep_bank /\ntone: bank", 7.25),
        ("whiten, TVG,\nmedian_tvg, DRC", 8.95),
        ("motion (SAS)\nCeres Eq. 8", 10.65),
    ]
    arrow(ax, (5.2, 4.55), (5.55, 4.55))
    for (t, x), nxt in zip(chain, [7.25, 8.95, 10.65, None]):
        col = AQUA if "prepare" in t else BLUE
        box(ax, (x, 3.95), 1.45, 1.2, t, color=col, fs=7.6)
        if nxt:
            arrow(ax, (x + 1.45, 4.55), (nxt, 4.55))

    box(ax, (12.55, 5.85), 2.35, 1.18,
        "backprojection (BpKernel)\nFLS / SAS / 3-D / rows\n+ cuda_graph & DLPack",
        color=ORANGE, fs=7.4)
    box(ax, (12.55, 4.30), 2.35, 1.18,
        "detect & bearings\nmultiscale + pulse edge +\nhull_span_m | CFAR | SBL",
        color=ORANGE, fs=7.4)
    box(ax, (12.55, 2.75), 2.35, 1.18,
        "3-D depth, track, classify\n3-row elev + multipath_depth\n+ Q72 / cast_anchor_local",
        color=ORANGE, fs=7.3)

    arrow(ax, (12.1, 4.7), (12.55, 6.3))
    arrow(ax, (13.72, 5.85), (13.72, 5.48))
    arrow(ax, (13.72, 4.30), (13.72, 3.93))

    box(ax, (15.25, 5.95), 1.35, 0.98, "GeoTIFF, PNG,\nsamples_dlpack", color=YELLOW, text_color=INK, fs=7.4)
    box(ax, (15.25, 2.85), 1.35, 0.98, "JSONL, UDP &\nfine_power_dlpack", color=YELLOW, text_color=INK, fs=7.3)
    arrow(ax, (14.9, 6.44), (15.25, 6.44))
    arrow(ax, (14.9, 3.34), (15.25, 3.34))

    # Taps under every stage arrow
    for x in (5.38, 7.12, 8.82, 10.52, 12.32):
        arrow(ax, (x, 4.4), (x, 2.55), color=VIOLET, lw=1.0)
    arrow(ax, (13.72, 2.75), (13.72, 2.15), color=VIOLET, lw=1.0)
    box(ax, (5.2, 1.75), 7.15, 0.78,
        "taps (gpusonar/taps.py): PingRecord .h5 after any stage + LiveChain.chain_taps + DLPack v1.0\n"
        "(zero-copy kDLCPU / kDLCUDA views) + passive listen StreamAssembler / TonalAnalyzer",
        color=VIOLET, fs=7.4)
    arrow(ax, (5.2, 1.98), (2.75, 6.34), color=VIOLET, rad=-0.34, lw=1.1)
    ax.text(5.2, 1.42, "every container tap is itself a source; DLPack exports zero-copy CPU/GPU tensors to PyTorch, CuPy & NumPy",
            color=VIOLET, fontsize=7.9)

    # Simulator internal stages
    ax.text(0.2, 1.02, "Inside the simulator (taps.sim_capture saves hydrophone arrays after each stage):",
            color=MUTED, fontsize=8.6, fontweight="bold")
    sim = [
        ("C++20 MeshBVH\nPO/SBR (196.6x)", GRID, INK),
        ("6-tier paths +\nown_rays & Fermat", GRID, INK),
        ("zero-atomic GPU\nechoes + INS", AQUA, "white"),
        ("C++20 laws, relief,\nWorldTexture K", AQUA, "white"),
        ("direct wave,\nsync, clocks", BLUE, "white"),
        ("Wenz/component\nnoise", BLUE, "white"),
        ("analog filter,\nI/Q, preamp, TVG", BLUE, "white"),
        ("24-bit\nADC", INK, "white"),
    ]
    for i, (t, c, tc) in enumerate(sim):
        x = 0.2 + i * 2.06
        box(ax, (x, 0.12), 1.82, 0.72, t, color=c, text_color=tc, fs=7.1)
        if i:
            arrow(ax, (x - 0.24, 0.48), (x, 0.48))

    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_backends(path):
    h = 0.46 * len(STAGES) + 1.95
    fig, ax = canvas(17.6, h)
    cols = [(0.2, "Stage"), (6.75, "CPU"), (9.45, "GPU"), (11.70, "Where & notes")]
    top = h - 0.48
    for x, t in cols:
        ax.text(x, top, t, fontsize=10, color=MUTED, fontweight="bold")
    group = None
    for i, (g, stage, host, cuda, where, note) in enumerate(STAGES):
        y = top - 0.50 - i * 0.46
        if g != group:
            ax.plot([0.2, 17.4], [y + 0.23, y + 0.23], color=GRID, lw=0.8)
            group = g
        ax.text(0.2, y, f"{g}: ", fontsize=8.2, color=MUTED, va="center")
        ax.text(1.52, y, stage, fontsize=8.4, va="center")
        box(ax, (6.75, y - 0.16), 2.52, 0.32, host, color=BLUE, fs=7.5)
        if cuda:
            box(ax, (9.45, y - 0.16), 1.50, 0.32, cuda, color=AQUA, fs=7.2)
            if stage in METAL_STAGES:
                box(ax, (11.00, y - 0.16), 0.58, 0.32, "Metal*", color=VIOLET, fs=7.0)
        else:
            ax.text(10.49, y, "CPU only", fontsize=8, color=MUTED, ha="center", va="center")
        ax.text(11.70, y, where + (f"  ({note})" if note else ""), fontsize=7.15, color=MUTED, va="center")
    footer_y = 0.40
    ax.plot([0.2, 17.4], [footer_y + 0.32, footer_y + 0.32], color=GRID, lw=0.8)
    ax.text(0.2, footer_y,
            "Zero-copy DMLC DLPack v1.0 (dlpack_abi.hpp): Samples.__dlpack__ (kDLCPU), BpSession.samples_dlpack & LiveChain.fine_power_dlpack (kDLCPU/kDLCUDA). "
            "Opt-in steady-state CUDA Graph replay (cuda_graph.hpp: warm-up -> capture -> cudaGraphLaunch) on BpSession & LiveChain. "
            "Apple Silicon Metal 3 backend: 6 .metal/.mm TUs with 48-bit ds_float (docs/METAL.md).\n"
            "* Metal: written for Apple Silicon and host-checked on Linux (ds_float emulation, c++14 checks), never compiled by Apple's "
            "toolchain or run on an Apple GPU; incl. depth-profile correction (D-337/D-362), zero-atomic synth & INS (D-367/D-377), HFM re-seed (4 there, D-338), line cone (D-344).",
            fontsize=7.25, color=MUTED, va="center")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_deployment(path, sonar="flank_long_range", deploy="flank_vehicle"):
    """The one-row deployment. The wet end's numbers are read from the sonar file (buildspec.describe_shipped), not typed."""
    from gpusonar import buildspec
    d = buildspec.describe_shipped(sonar, deploy)
    fig, ax = canvas(15.5, 6.6)
    ax.text(0.2, 6.3, "Wet end", color=MUTED, fontsize=10)
    box(ax, (0.2, 4.9), 2.2, 0.9, f"Projector + amplifier\n{d['band_hz'][0] / 1e3:g}-{d['band_hz'][1] / 1e3:g} kHz, {d['source_level_db']:g} dB", color=GRID, text_color=INK)
    box(ax, (0.2, 3.5), 2.2, 0.9, f"{d['channels']} hydrophones\n{100 * d['pitch_m']:.3g} cm pitch", color=GRID, text_color=INK)
    box(ax, (0.2, 2.1), 2.2, 0.9, "shared reference\n(sync bursts)", color=GRID, text_color=INK)
    for i in range(d["n_boards"]):
        box(ax, (3.2, 5.0 - i * 1.0), 1.9, 0.75, f"Flank board {i + 1}\n{d['inputs_per_board']} inputs, own clock", color=YELLOW, text_color=INK, fs=8)
        arrow(ax, (2.4, 3.95), (3.2, 5.37 - i * 1.0))
        arrow(ax, (2.4, 2.55), (3.2, 5.2 - i * 1.0), color=VIOLET, lw=0.8)
    ax.text(3.2, 6.3, "Capture", color=MUTED, fontsize=10)
    box(ax, (6.0, 4.6), 2.2, 0.9, "files: WAV + sidecar\n(wav_watch source)", color=AQUA, fs=8)
    box(ax, (6.0, 3.1), 2.2, 0.9, "UDP GSFB or HSB frames\n(flank_udp / hsb.py)", color=AQUA, fs=8)
    for i in range(d["n_boards"]):
        arrow(ax, (5.1, 5.37 - i * 1.0), (6.0, 4.9 if i < 2 else 3.5))
    ax.text(8.9, 6.3, "Vehicle computer: sonar_live / sonar_live_holoscan / sonar_live.py", color=MUTED, fontsize=10)
    steps = ["record raw\npings (.h5)", "decimate,\nsync boards", "prepare\n(HFM=4)", "beamform\n(Bp + scene)", "cal_s350e7,\ntail & hull", "track (JPDA),\nclassify"]
    for i, t in enumerate(steps):
        col = INK if i == 0 else BLUE if i == 1 else AQUA if i in (2, 3, 4) else ORANGE
        box(ax, (8.9 + (i % 3) * 2.15, 4.6 - (i // 3) * 1.5), 1.9, 0.9, t, color=col, fs=8.2)
    for i in range(5):
        a = (8.9 + (i % 3) * 2.15 + 1.9, 5.05 - (i // 3) * 1.5)
        b = (8.9 + ((i + 1) % 3) * 2.15, 5.05 - ((i + 1) // 3) * 1.5)
        if i == 2:
            arrow(ax, (14.15, 4.6), (9.85, 4.0), rad=0.0)
        else:
            arrow(ax, a, b)
    arrow(ax, (8.2, 5.05), (8.9, 5.05))
    arrow(ax, (8.2, 3.55), (8.9, 4.8))
    box(ax, (8.9, 1.2), 1.9, 0.9, "navigation in\n(UDP JSON)", color=GRID, text_color=INK, fs=8.5)
    arrow(ax, (9.85, 2.1), (9.85, 3.1))
    box(ax, (11.05, 1.2), 1.9, 0.9, "report out\n(JSON lines, UDP)", color=YELLOW, text_color=INK, fs=8.5)
    arrow(ax, (14.15, 3.1), (12.6, 2.1))
    box(ax, (13.2, 1.2), 1.9, 0.9, "taps: every stage\nof the first pings", color=VIOLET, fs=8.5)
    ax.text(0.2, 0.75, "The same chain runs on a simulated scenario (--scenario), on a recording (--replay) and on an emulated board\n"
            "(--emulate): what is tested ashore is what runs at sea. Grey boxes are hardware or vehicle interfaces not yet confirmed.",
            color=MUTED, fontsize=9)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# The live chain, stage by stage: (key, label, where it runs, CUDA-capable?, note). CUDA-capable is what the code shows
# (the stage takes the chain's `backend`) and what docs/benchmarks/gpu_benchmark_all_l4.md and D-287 timed;
# tests/python/test_architecture.py checks every entry.
LIVE_STAGES = [
    ("record", "record raw ping\n(.h5 schema 1.1.0,\n__dlpack__, Hfm=4)", "both", False, "before any processing"),
    ("sync", "decimate (opt-in) &\nsync boards\n(Hann-sinc blocks)", "both", False, "per-board offset, drift"),
    ("prepare", "prepare: baseband,\npulse compress\n(CW/LFM/HFM/Arb)", "both", True, "cuFFT on device"),
    ("doppler", "opt-in Doppler:\nsweep_bank (+ demod)\nor tone: bank", "both", True, "BankBpRowKernel (D-287, D-369)"),
    ("rows", "split into rows\n(principal horiz.\naxes, D-270)", "both", False, "1 row: skipped"),
    ("map", "range x bearing map\n+ scene imaging_profile\n(D-359, D-362, D-370)", "both", True, "BpKernel + cuda_graph"),
    ("cfar", "multiscale cal_s350e7\n+ tail_span_m=60 (D-360)\n+ hull & vetoes (D-369)", "both", True, "FLK-3 met (<=1e-3)"),
    ("cluster", "cluster to\ndetections\n(merge_m / hull)", "both", False, "tens of objects"),
    ("sbl", "doa: sbl bearings\n(fused L1 / CUDA,\n10 ms/gate, D-356)", "cpp", True, "<= 64 ch in a row"),
    ("elevation", "3-row elevation:\n160 m lead + sweep\ndemod (D-369)", "both", True, "backprojection kernel"),
    ("depth", "depth: Q72 + live\ncast_anchor_local,\nmultipath_depth", "both", False, "honest sigma(z)"),
    ("track", "tracker: Kalman/JPDA,\nrange_doppler full,\nshort_range window", "both", False, "ownship motion removed"),
    ("classify", "classify: mover,\nstatic, multipath,\nwake-hop & ghosts", "both", False, "steady line + rate rule"),
    ("report", "report: JSONL, UDP\n& fine_power_dlpack\n(+ chain_taps)", "both", False, "file, UDP & DLPack"),
]


def draw_live_chain(path):
    """The long-range array's chain with stacked rows: both engines, active and passive, GPU-capable stages marked."""
    from gpusonar import live
    fig, ax = canvas(16.8, 9.35)
    ax.text(0.2, 9.02,
            "Active: one ping at a time (Python LiveChain; C++ libs/live; sonar_live, sonar_live_holoscan, sonar_live_hsb.py)",
            color=MUTED, fontsize=10, fontweight="bold")
    box(ax, (0.2, 7.55), 2.1, 0.96,
        "UDP flank_udp or HSB\n+ BoardMerger &\nClockEstimator (D-285)", color=AQUA, fs=7.4)
    box(ax, (0.2, 6.32), 2.1, 0.96,
        "navigation: pose, INS,\nomega x L, SSP, depth\n(UDP JSON / adapter)", color=GRID, text_color=INK, fs=7.1)
    box(ax, (0.2, 5.12), 2.1, 0.92,
        "environment_feeds.py:\nWOA23 / Argo / CMEMS +\ncast_anchor_local SSP", color=NAVY, fs=7.0)

    decimate = "decimate" in live.DEFAULTS or "decimate_first" in live.DEFAULTS
    x0, w, h, gap = 2.68, 1.84, 1.02, 0.14
    pos = {}
    for i, (key, label, engines, cuda, note) in enumerate(LIVE_STAGES):
        row, col = divmod(i, 7)
        x, y = x0 + col * (w + gap), 7.50 - row * 2.15
        pos[key] = (x, y)
        colour = AQUA if cuda else (BLUE if key not in ("record", "report") else INK)
        box(ax, (x, y), w, h, label, color=colour, fs=7.0)
        ax.text(x + w / 2, y - 0.17, note + (" | C++ only" if engines == "cpp" else ""),
                ha="center", fontsize=6.4, color=MUTED)
        if col:
            arrow(ax, (x - gap, y + h / 2), (x, y + h / 2))

    arrow(ax, (2.3, 8.03), (2.68, 8.03))
    arrow(ax, (2.3, 6.80), (2.68, 7.78), color=MUTED, lw=1.0)
    dx_mid = pos["depth"][0] + w / 2
    ax.plot([2.3, 2.48, 2.48, dx_mid], [5.45, 5.45, 4.78, 4.78], color=NAVY, lw=1.0, ls="--")
    arrow(ax, (dx_mid, 4.78), (dx_mid, 5.06), color=NAVY, lw=1.0, ls="--")
    ax.text(pos["cfar"][0] + w / 2, 6.96, "continues on row below ->", ha="center", fontsize=6.8, color=MUTED)
    ax.text(pos["cluster"][0] - 0.10, pos["cluster"][1] + h / 2, ">", ha="center", va="center", fontsize=9, color=MUTED)
    ax.text(0.2, 4.95,
            "short_range interleaves\n0.25 s / 2 s; opt-in\ncuda_graph & DLPack",
            fontsize=6.7, color=MUTED, va="top")

    state = ("chain.decimate band-selects raw ADC pings & syncs boards in parallel; defaults: imaging_profile=scene (D-362), "
             "cal_s350e7 + tail_span_m=60 (FLK-3 met, D-360), range_doppler=full (D-283); opt-in cuda_graph & DLPack (D-302)"
             if decimate else "not in this tree")
    ax.text(x0, 8.68, state, fontsize=6.9, color=VIOLET)

    # Legend and parity summary
    box(ax, (0.2, 3.72), 1.25, 0.38, "CPU stage", color=BLUE, fs=7.5)
    box(ax, (1.58, 3.72), 1.85, 0.38, "host or CUDA kernel", color=AQUA, fs=7.5)
    ax.text(3.6, 3.91,
            "Held equal by tests (test_live_cpp.py): engine: python (NumPy + C++ kernels, stage taps) and engine: cpp (libs/live).\n"
            "L4 CUDA active chain: 0.015 / 0.028 / 0.040 s/ping (1/2/3x32 decimated; 0.081 s 12 km scene profile); D-287 sweep_bank: 0.213 / 0.250 s.",
            fontsize=7.5, color=MUTED, va="center")

    ax.plot([0.2, 16.6], [3.42, 3.42], color=GRID, lw=0.9)
    ax.text(0.2, 3.1,
            "Passive: no transmission (sonar_live --listen & sonar_live_holoscan --listen, D-285 parity; core.doa_passive)",
            color=MUTED, fontsize=10, fontweight="bold")

    passive = [
        ("UDP blocks ->\nStreamAssembler +\nlisten_decimate, blank", AQUA),
        ("record stretch\n(.h5, optional)", INK),
        ("windowed FFT\nsnapshots\nper channel", BLUE),
        ("bearings: multi-freq\nSBL (CUDA) or\nconventional DOA", AQUA),
        ("stacked-row passive\nelevation (elevation=1,\nboresight parity)", BLUE),
        ("TonalAnalyzer\n(tonal=1: Goertzel +\nDEMON lines)", VIOLET),
        ("JSONL frames:\nbearings, elevations,\ntonal events", INK),
    ]
    pw, pgap = 2.18, 0.19
    for i, (label, colour) in enumerate(passive):
        x = 0.2 + i * (pw + pgap)
        box(ax, (x, 1.72), pw, 1.02, label, color=colour, fs=7.2)
        if i:
            arrow(ax, (x - pgap, 2.23), (x, 2.23))

    ax.text(0.2, 1.38,
            "Passive runs in C++ (`libs/live` & `libs/holoscan_ops`; `gpusonar.elevation.passive_elevation` & `tonal.py` are the Python references).\n"
            "SBL kernels take <= 64 channels per row (`kSblMaxChannels`) and error on more (no silent fallback). With `elevation=1`, 3x32 solves on\n"
            "one 32-channel row and steers all rows for elevation; `stream_clock_ppm` / `stream_clock_estimate` are refused with `--listen` (D-285).",
            fontsize=7.4, color=MUTED, va="top")

    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_build_deployment(path, sonar="flank_long_range_3row", deploy="flank_vehicle_elevation"):
    """Deployment view of one build, from its files: programs, ports, files, service, configs."""
    from gpusonar import buildspec
    d = buildspec.describe_shipped(sonar, deploy)
    dep = d["deploy"]
    src, out, nav = dep["source"], dep["output"], dep.get("nav") or {}
    fig, ax = canvas(15.5, 6.4)
    ax.text(0.2, 6.1, f"Deployment view: {sonar} with configs/deploy/{deploy}.yaml", color=MUTED, fontsize=10)
    box(ax, (0.2, 4.4), 2.6, 1.1, f"{d['n_boards']} capture boards\n{d['channels']} channels, {d['sample_rate_hz'] / 1e3:g} kHz\n{d['rate_total_bit_s'] / 1e6:.0f} Mbit/s", color=YELLOW, text_color=INK, fs=8)
    box(ax, (0.2, 2.9), 2.6, 1.0, "navigation unit\n" + ("typed-in pose (nav.static)" if "static" in nav else f"JSON datagrams, UDP {nav.get('port')}"), color=GRID, text_color=INK, fs=8)
    box(ax, (0.2, 1.4), 2.6, 1.0, "vehicle computer / operator\n" + (f"report lines, UDP {out['report_udp'][0]}:{out['report_udp'][1]}" if out.get("report_udp") else "report file"), color=GRID, text_color=INK, fs=8)
    box(ax, (4.0, 3.45), 4.7, 2.05,
        "tools/sonar_live.py DEPLOY.yaml (Python/C++)\nor build/bin/sonar_live --udp PORT\n--template T.h5 --options chain.options\nor build/bin/sonar_live_holoscan / sonar_live_hsb.py\n(systemd unit configs/deploy/sonar_live.service)",
        color=BLUE, fs=7.3)
    arrow(ax, (2.8, 4.95), (4.0, 4.8))
    ax.text(3.4, 5.1, f"UDP {src['port']}", fontsize=7.5, color=MUTED, ha="center")
    arrow(ax, (2.8, 3.4), (4.0, 4.0))
    arrow(ax, (4.0, 3.7), (2.8, 1.9))
    box(ax, (4.0, 1.4), 4.7, 1.5, "also the same program:\n--scenario NAME (simulator)  --replay FILE (a recording)\n--emulate NAME (simulated pings as board blocks over UDP)\n--listen / --passive (C++ & Holoscan: SBL + TonalAnalyzer)", color=VIOLET, fs=7.4)
    files = [("configs/sonars/" + src["sonar"] + ".yaml", "array, transmit (HFM 2 s), sampling, window, clocks"),
             ("configs/deploy/" + deploy + ".yaml", "source, nav, chain, output"),
             ("template.h5 + chain.options", "the same two files for the C++ program (--export-template)"),
             (out.get("recording", "-"), "every raw ping with its pose (schema 1.1.0)"),
             (out.get("report", "-"), "one JSON line a ping"),
             ((out.get("taps") or {}).get("dir", "-"), f"every stage of the first {(out.get('taps') or {}).get('pings', 0)} pings"),
             ("configs/builds/<build>.yaml", "the spec all of the above is generated from (tools/build_from_spec.py)")]
    ax.text(9.0, 5.55, "Files", color=MUTED, fontsize=10)
    for i, (name, what) in enumerate(files):
        y = 5.0 - i * 0.62
        box(ax, (9.0, y), 3.9, 0.48, name, color=INK if i in (3, 4, 5) else AQUA, fs=7.2)
        ax.text(13.0, y + 0.24, what, fontsize=7.2, color=MUTED, va="center")
    ax.text(0.2, 0.75, "Yellow: capture hardware. Grey: platform interfaces. Black: written at run time. Ports and paths are read from the deployment file; nothing here is typed in.", color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_simcal(path):
    fig, ax = canvas(15.5, 5.2)
    box(ax, (0.2, 3.6), 2.6, 1.0, "real FLS log\nping records (absolute)\nor beamformed frames (relative)", color=INK, fs=8)
    box(ax, (0.2, 1.4), 2.6, 1.0, "scenario of the dive\nsonar, depth, water depth,\nwhich boundaries scatter", color=AQUA, fs=8)
    box(ax, (3.6, 3.6), 2.2, 1.0, "image to\nrange x bearing;\nmedian over bearing", color=BLUE, fs=8)
    for i, t in enumerate(("seabed alone", "surface alone", "noise alone")):
        box(ax, (3.6, 2.35 - i * 0.75), 2.2, 0.6, f"simulate {t}", color=AQUA, fs=8)
        arrow(ax, (2.8, 1.9), (3.6, 2.65 - i * 0.75))
        arrow(ax, (5.8, 2.65 - i * 0.75), (6.6, 2.65 - i * 0.75))
        box(ax, (6.6, 2.35 - i * 0.75), 1.9, 0.6, "same imaging", color=BLUE, fs=8)
        arrow(ax, (8.5, 2.65 - i * 0.75), (9.4, 2.9))
    arrow(ax, (2.8, 4.1), (3.6, 4.1))
    arrow(ax, (5.8, 4.1), (9.4, 3.3))
    box(ax, (9.4, 2.5), 2.6, 1.2, "non-negative fit\nlog(r) = sum a_k part_k(r)\nper range bin", color=ORANGE, fs=8.5)
    arrow(ax, (12.0, 3.1), (12.7, 3.1))
    box(ax, (12.7, 2.5), 2.6, 1.2, "scenario overrides\noffset_db per boundary,\nnoise level; what the log\ncould not constrain", color=YELLOW, text_color=INK, fs=8)
    ax.text(0.2, 4.9, "tools/calibrate_sim.py fls: the simulator is linear in each contribution, so each is simulated once and scaled", color=MUTED, fontsize=10)
    box(ax, (0.2, 0.05), 2.6, 0.75, "SAS image (relative)", color=INK, fs=8.5)
    box(ax, (3.6, 0.05), 4.9, 0.75, "bare-seabed blocks: scintillation index, speckle correlation area;\ndarkest tiles", color=BLUE, fs=8)
    box(ax, (9.4, 0.05), 5.9, 0.75, "scatterers per resolution cell -> seafloor density; shadow depth below the seabed", color=YELLOW, text_color=INK, fs=8)
    arrow(ax, (2.8, 0.42), (3.6, 0.42))
    arrow(ax, (8.5, 0.42), (9.4, 0.42))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_simulation_chain(path):
    """End-to-end physics & signal simulation chain (sim.run_scenario) with all 6 propagation tiers and sim_capture taps."""
    fig, ax = canvas(18.6, 9.95)
    ax.text(0.25, 9.60,
            "End-to-End Physics & Signal Simulation Chain (gpusonar.sim.run_scenario / libs/sim)",
            fontsize=11.5, fontweight="bold", color=INK)
    ax.text(18.35, 9.60,
            "GPUSONAR_SIM_ENGINE=cpp|numpy  |  backend=host|cuda|metal  |  GPUSONAR_SIM_TIMINGS=1 stage timers (D-330)",
            fontsize=8.5, color=MUTED, ha="right")

    # Upper swimlane: Scene, 6 Propagation Tiers, Pairing & Echo Synthesis
    lane_card(ax, (0.2, 5.25), 18.2, 4.10,
              "1. Ocean Feeds, C++20 MeshBVH, 6 Propagation Tiers, Maneuvering Kinematics & Zero-Atomic Echo Synthesis",
              "exp(+i*omega*t) convention (D-272) | PoseRingBuffer & 3-D Fermat Doppler (D-377)")

    # YAML & Feed inputs column
    inputs = [
        ("Scenario, Sonar & Pose Ticks\nconfigs/scenarios, sonars,\nPoseRingBuffer INS (D-377)", NAVY),
        ("Ocean & Seabed Feeds\nWOA23, Argo, GEBCO,\nTEOS-10, cast_anchor_local", NAVY),
        ("Environment Site / envbuild\nSSP, depth, wind,\nbubble & ice (D-342)", NAVY),
        ("Sediments & CRUST1.0\nsediments.yaml, spectral_3d\n& N-layer/elastic beds", NAVY),
    ]
    for i, (txt, col) in enumerate(inputs):
        y = 8.12 - i * 0.66
        box(ax, (0.4, y), 2.35, 0.56, txt, color=col, fs=6.7)
        arrow(ax, (2.75, y + 0.28), (3.12, 7.35 if i < 2 else 6.80))

    # Scene builder + MeshBVH PO/SBR
    box(ax, (3.12, 5.88), 2.52, 2.68,
        "Scene & C++20 MeshBVH\n(mesh_targets.cpp, 196.6x D-367)\n\n"
        "- 30-bit Morton LBVH\n- Kirchhoff PO (Gordon sinc)\n- 2/3-bounce ray-tube SBR\n- target seabed shadows\n- hulls, wakes & highlights",
        color=BLUE, fs=7.0)

    arrow(ax, (5.64, 7.22), (6.05, 7.22))

    # 6 Propagation tiers container + Wave oracles note
    ax.add_patch(FancyBboxPatch((6.05, 5.42), 4.88, 3.45, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=BLUE, lw=1.1))
    ax.text(8.49, 8.68, "6 Propagation Tiers -> EigenrayProvider", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=NAVY)
    ax.text(8.49, 8.43, "+Phi (D-272) | oracles: bounce, scooter, krakenc, sparc / SPARC (0 xfail, D-366), PyRAM", ha="center", va="center",
            fontsize=6.1, color=MUTED)
    tiers = [
        ("free_field", "direct slant path + Francois-Garrison / TEOS-10", BLUE),
        ("image_source", "3-D planes, N-layer (U,W) & elastic shear", BLUE),
        ("sediment", "Snell ray; fluid/rough + elastic W_pp/W_ps", BLUE),
        ("refracted", "curved rays, KMAH + A3/A2 SPARC-clean (D-332, D-366)", BLUE),
        ("eigenray", "own_rays default (35/35, D-361) + Bellhop / .brc ('F')", ORANGE),
        ("eigenray3d", "opt-in 3-D Bellhop3D relief + batched reverb (D-374)", ORANGE),
    ]
    for i, (tname, tdesc, tcol) in enumerate(tiers):
        ty = 7.92 - i * 0.43
        box(ax, (6.20, ty), 1.22, 0.38, tname, color=tcol, fs=6.9, weight="bold")
        ax.text(7.52, ty + 0.19, tdesc, fontsize=6.55, color=INK, va="center")

    arrow(ax, (10.93, 7.22), (11.35, 7.22))

    # Two-way pairing & time spreading
    box(ax, (11.35, 6.05), 2.75, 2.35,
        "Pairing, Fermat Doppler\n& Time-Spreading (D-376..D-378)\n\n"
        "- retarded hit-time & q_accel\n- 3-D Fermat ray-triad Doppler\n- Dahl + SPACE'08 two_scale tail\n- C++20 sim_timespread_params",
        color=BLUE, fs=7.1)

    arrow(ax, (14.10, 7.22), (14.52, 7.22))

    # Echo synthesis CUDA kernel
    box(ax, (14.52, 6.05), 3.60, 2.35,
        "Echo Synthesis Kernel\n(synth_cuda.cu / Metal / AVX2)\n\n"
        "- 2-stage zero-atomic GPU (D-367)\n- sub-ping navigation.ins (D-377)\n"
        "- analytic CW, LFM, HFM (Hfm=4)\n"
        "- HFM re-seed 8 host/CUDA, 4 Metal (D-338)\n- steered transmit-line cone (D-344)",
        color=AQUA, fs=7.1, weight="bold")

    # Tap 1 under Echo synthesis
    arrow(ax, (16.32, 6.05), (16.32, 5.68), color=VIOLET, lw=1.1)
    box(ax, (15.02, 5.33), 2.60, 0.34, 'sim_tap("echoes")', color=VIOLET, fs=7.1)

    # Lower swimlane: Reverberation, Clocks, Noise, Receiver, Outputs & Taps
    lane_card(ax, (0.2, 0.95), 18.2, 3.78,
              "2. C++20 Acoustic Laws, 3-D Relief & WorldTexture Reverberation, Clocks, Noise & Analog Front-End",
              "every stage tapped in hydrophone/ADC units via taps.sim_capture(dir, per_item=True)")

    # Connector from Row 1 to Row 2 routed cleanly around the left margin into stage 1
    ax.plot([18.12, 18.12, 0.08, 0.08], [6.05, 4.98, 4.98, 3.11], color=INK, lw=1.4)
    arrow(ax, (0.08, 3.11), (0.40, 3.11), color=INK, lw=1.4)

    row2_stages = [
        ("Boundary, 3-D Relief & C++20\nReverberation (D-371..D-378)\n\n"
         "- C++20 acoustic_laws & ReverbPower\n- spectral_3d, dahl_1999, capillary\n"
         "- multi-bounce/bistatic 3-D relief\n- WorldTexture K-clutter & cross_ping",
         0.40, 3.25, AQUA,
         'sim_tap("reverberation_start",\n"reverberation_item_i", "reverberation")'),
        ("Direct Arrival, Clocks\n& Sync Reference\n(sources.py, simulator.py)\n\n"
         "- projector direct arrival\n- per-board clock ppm & jitter\n"
         "- shared 38-48 kHz sync bursts\n- continuous sample timeline",
         3.95, 3.00, BLUE,
         'sim_tap("direct_arrival") &\nsim_tap("reference_and_clocks")'),
        ("Ambient Ocean Noise\n(sim/noise.py)\n\n"
         "- Wenz shipping + Knudsen\n  wind/sea-state spectra\n- opt-in components (D-342)\n"
         "- 3-D spatial array coherence\n- fitted model (.h5, fit_noise.py)",
         7.25, 2.75, BLUE,
         'sim_tap("noise")'),
        ("Analog Filter, Impairments,\nTVG & 24-bit ADC (receiver.py)\n\n"
         "- Butterworth/Cheby1/Bessel\n- phase noise, I/Q IRR, DC\n"
         "- preamp overload + TVG + ADC",
         10.30, 2.75, BLUE,
         'sim_tap("hardware_gain") &\nsim_tap("adc")'),
    ]

    for idx, (txt, sx, sw, scol, tap_txt) in enumerate(row2_stages):
        box(ax, (sx, 2.02), sw, 2.18, txt, color=scol, fs=6.9)
        if idx > 0:
            prev_x, prev_w = row2_stages[idx - 1][1], row2_stages[idx - 1][2]
            arrow(ax, (prev_x + prev_w, 3.11), (sx, 3.11))
        arrow(ax, (sx + sw / 2, 2.02), (sx + sw / 2, 1.66), color=VIOLET, lw=1.0)
        box(ax, (sx + 0.08, 1.12), sw - 0.16, 0.52, tap_txt, color=VIOLET, fs=6.7)

    # Outputs column on far right of Row 2
    arrow(ax, (13.05, 3.11), (13.52, 3.78))
    arrow(ax, (13.05, 3.11), (13.52, 2.95))
    arrow(ax, (13.05, 3.11), (13.52, 2.12))

    box(ax, (13.52, 3.45), 4.60, 0.68,
        "PingRecord Container (.h5, schema 1.1.0)\n+ navigation.ins, __dlpack__ & Ground Truth",
        color=INK, fs=7.0, weight="bold")
    box(ax, (13.52, 2.62), 4.60, 0.68,
        "Emulated UDP Streams (FlankBoardEmulator)\nwhole-array or --per-board GSFB (A2 guard, D-269)",
        color=YELLOW, text_color=INK, fs=7.0)
    box(ax, (13.52, 1.79), 4.60, 0.68,
        "Sensor Bridge Emulator (sonar_live_hsb.py serve)\npaced 400-sample frames into LinuxReceiverOp",
        color=ORANGE, fs=7.0)
    box(ax, (13.52, 1.12), 4.60, 0.52,
        "sim_taps.json + ping0000_<k>_<stage>.npy\n(inspected by tools/scenario_view.py & inspect_tap.py)",
        color=VIOLET, fs=6.8)

    # Legend bar at bottom
    box(ax, (0.2, 0.25), 1.35, 0.42, "YAML / Feeds", color=NAVY, fs=7.4)
    box(ax, (1.7, 0.25), 1.55, 0.42, "Host C++ / Python", color=BLUE, fs=7.4)
    box(ax, (3.4, 0.25), 1.75, 0.42, "CUDA / Metal / Host", color=AQUA, fs=7.4)
    box(ax, (5.3, 0.25), 1.85, 0.42, "External GPL Process", color=ORANGE, fs=7.4)
    box(ax, (7.3, 0.25), 1.75, 0.42, "sim_capture Tap", color=VIOLET, fs=7.4)
    ax.text(9.25, 0.46,
            "Stage engines logged in extra_json ('gpusonar.engine'). own_rays is default on all 35 2-D eigenray scenes (D-361); Bellhop & Bellhop3D\n"
            "(CMake-built, D-333), BOUNCE, SCOOTER, SPARC (0 xfail, D-366) & KRAKENC run strictly as separate child processes.",
            fontsize=7.5, color=MUTED, va="center")

    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_real_chains(path):
    """Side-by-side comparison of the three operational processing chains: Batch Imaging, Active Live, and Passive Listen."""
    fig, ax = canvas(18.8, 10.6)
    ax.text(0.25, 10.22,
            "Operational Processing Chains Across Modes & Runtimes",
            fontsize=11.5, fontweight="bold", color=INK)
    ax.text(18.55, 10.22,
            "Blue: Host C++/Python  |  Aqua: Host or CUDA Kernel  |  Violet: Taps / Tonal  |  Yellow: Deliverable Output",
            fontsize=8.2, color=MUTED, ha="right")

    # --- PATH A: Batch Imaging Pipeline ---
    lane_card(ax, (0.2, 7.65), 18.4, 2.32,
              "Path A — Batch Imaging Pipeline (FLS Fan, SAS Stripmap + Micronavigation, 3-D Volume)",
              "pipeline.run(cfg)  |  tools/sonar_run.py  |  holoscan_ops.FanPipeline")
    path_a = [
        ("Sources\n.h5 / WAV / tap /\nPICMUS / NVUS", INK, 2.15),
        ("prepare\nbaseband & pulse\ncompress (cuFFT)", AQUA, 2.25),
        ("conditioning\ncalibrate, whiten,\nTVG, median_tvg", BLUE, 2.25),
        ("SAS motion est.\nnadir_blank 1.05 (D-368)\n+ Ceres Eq. 8 solve", BLUE, 2.45),
        ("recon::BpKernel\nFLS / SAS / 3-D vol\n+ multipath_suppression", AQUA, 2.45),
        ("post & detect\nDRC + cell-avg\nCFAR (cfar_cuda)", AQUA, 2.25),
        ("Outputs & DLPack\nGeoTIFF, PNG, .h5,\nsamples_dlpack()", YELLOW, 2.20),
    ]
    ax_x = 0.42
    for i, (txt, col, bw) in enumerate(path_a):
        tc = INK if col == YELLOW else "white"
        box(ax, (ax_x, 8.02), bw, 1.38, txt, color=col, text_color=tc, fs=7.3)
        if i > 0:
            arrow(ax, (ax_x - 0.32, 8.71), (ax_x, 8.71))
        ax_x += bw + 0.32

    # --- PATH B: Real-Time Vehicle Active Live Chain ---
    lane_card(ax, (0.2, 3.25), 18.4, 4.15,
              "Path B — Real-Time Vehicle Active Live Chain (Flank / Face 1x32..3x32 & Forward-Looking Sonar)",
              "build/bin/sonar_live  |  build/bin/sonar_live_holoscan  |  tools/sonar_live_hsb.py  |  tools/sonar_live.py")

    path_b_row1 = [
        ("Live Stream Intake\nflank_udp GSFB or\nHSB LinuxReceiverOp", AQUA, 2.55),
        ("Merge, Clocks & Nav\nBoardMerger + ClockEst.\n+ INS omega x L", BLUE, 2.75),
        ("Raw .h5 Recorder\nschema 1.1.0 (Hfm=4)\nbefore any processing", INK, 2.55),
        ("Decimate, Sync, Blank\nparallel Hann-sinc\nblocks (D-191, D-195)", BLUE, 2.65),
        ("Prepare OR Doppler\ncuFFT prepare | batched\nsweep_bank / tone: bank", AQUA, 2.95),
        ("Per-Row Backproject\nscene imaging_profile\n(D-362, 20-97x D-370)", AQUA, 2.95),
    ]
    bx = 0.42
    for i, (txt, col, bw) in enumerate(path_b_row1):
        box(ax, (bx, 5.55), bw, 1.25, txt, color=col, fs=7.3)
        if i > 0:
            arrow(ax, (bx - 0.30, 6.17), (bx, 6.17))
        bx += bw + 0.30

    # Turnaround arrow from row 1 end to row 2 start inside Path B
    arrow(ax, (17.95, 5.55), (17.95, 5.15), color=INK, lw=1.3)
    arrow(ax, (17.95, 5.15), (0.72, 5.15), color=INK, lw=1.3, style="-")
    arrow(ax, (0.72, 5.15), (0.72, 4.82), color=INK, lw=1.3)

    path_b_row2 = [
        ("Multiscale Detector\ncal_s350e7 + tail_span=60\n(FLK-3 met) + vetoes", AQUA, 2.82),
        ("Cluster & SBL DOA\nfused L1 / CUDA SBL\n+ sweep demod (D-369)", AQUA, 2.72),
        ("3-D Depth Stage\n3-row elev (+ demod) +\nmultipath + cast_anchor", AQUA, 3.00),
        ("Kalman / JPDA Tracker\nrange_doppler: full (D-283),\nshort_range (D-269), rate", BLUE, 2.92),
        ("Classifier & Grouping\nmover / static / multipath,\nwake-hop & wall/bed ghosts", BLUE, 2.72),
        ("Reports, Taps & DLPack\nJSONL, UDP, chain_taps,\nfine_power_dlpack()", YELLOW, 2.52),
    ]
    bx2 = 0.42
    for i, (txt, col, bw) in enumerate(path_b_row2):
        tc = INK if col == YELLOW else "white"
        box(ax, (bx2, 3.55), bw, 1.25, txt, color=col, text_color=tc, fs=7.2)
        if i > 0:
            arrow(ax, (bx2 - 0.28, 4.17), (bx2, 4.17))
        bx2 += bw + 0.28

    # --- PATH C: Real-Time Passive Listen Chain ---
    lane_card(ax, (0.2, 0.35), 18.4, 2.65,
              "Path C — Real-Time Passive Listen & Tonal Chain (--listen / --passive, No Transmission)",
              "build/bin/sonar_live --listen  |  build/bin/sonar_live_holoscan --listen (D-285 parity)")
    path_c = [
        ("UDP Stream Intake\nflank_udp (+ per-board\nBoardMerger)", AQUA, 2.20),
        ("StreamAssembler\nchunking + listen_decimate\n+ blanking (D-285)", BLUE, 2.50),
        ("Raw Stretch .h5\noptional passive\ncontainer recording", INK, 2.10),
        ("Channel Spectra\nwindowed FFT\nsnapshot averaging", BLUE, 2.20),
        ("Passive Bearings\nmulti-freq SBL (CUDA)\nor conventional DOA", AQUA, 2.40),
        ("Passive Elevation &\nTonalAnalyzer (tonal=1)\n3-row elev + Goertzel/DEMON", VIOLET, 2.80),
        ("Passive JSONL\nbearings, elevations,\ntonal & harmonic lines", YELLOW, 2.30),
    ]
    cx = 0.42
    for i, (txt, col, bw) in enumerate(path_c):
        tc = INK if col == YELLOW else "white"
        box(ax, (cx, 0.72), bw, 1.48, txt, color=col, text_color=tc, fs=7.3)
        if i > 0:
            arrow(ax, (cx - 0.28, 1.46), (cx, 1.46))
        cx += bw + 0.28

    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_how_it_works(path):
    """2x2 visual algorithm & physics explainer: Backprojection, HFM vs LFM Doppler, Multiscale/Hull CFAR, 3-D Depth."""
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.4))
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle("How It Works: Core Algorithms & Acoustic Physics in gpusonar",
                 fontsize=13, fontweight="bold", color=INK, y=0.98)
    plt.subplots_adjust(left=0.055, right=0.975, top=0.915, bottom=0.055, wspace=0.22, hspace=0.28)

    # =========================================================================
    # PANEL 1 (Top-Left): Time-Domain Backprojection & Tiled BankBpRowKernel
    # =========================================================================
    ax1 = axes[0, 0]
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.add_patch(FancyBboxPatch((0.05, 0.05), 9.9, 9.9, boxstyle="round,pad=0.02,rounding_size=0.15",
                                 fc=PANEL_BG, ec=GRID, lw=1.0))
    ax1.text(0.35, 9.45, "1. Time-Domain Backprojection, CUDA Graphs & BankBpRowKernel",
             fontsize=10.0, fontweight="bold", color=NAVY)
    ax1.text(0.35, 8.95, "Exact FP64 reference delay + FP32 differential + zero-copy DLPack",
             fontsize=8.0, color=MUTED)

    # Array elements on left
    elem_y = np.linspace(2.6, 7.6, 6)
    ax1.plot([1.15, 1.15], [2.3, 7.9], color=NAVY, lw=2.2)
    for ey in elem_y:
        ax1.plot(1.15, ey, "o", color=BLUE, ms=6)
    ax1.plot(1.15, 5.1, "s", color=ORANGE, ms=8, zorder=5)
    ax1.text(0.60, 5.1, "Ref\n(FP64)", fontsize=7.5, fontweight="bold", color=ORANGE, ha="center", va="center")
    ax1.text(1.15, 1.85, "Moving array\nrot_ned(t), v_ref", fontsize=7.4, color=INK, ha="center")

    # Cone culling sector
    theta = np.linspace(-0.42, 0.42, 60)
    r_in, r_out = 1.6, 5.4
    cone_x = np.concatenate([1.15 + r_in * np.cos(theta), 1.15 + r_out * np.cos(theta[::-1])])
    cone_y = np.concatenate([5.1 + r_in * np.sin(theta), 5.1 + r_out * np.sin(theta[::-1])])
    ax1.fill(cone_x, cone_y, color=AQUA, alpha=0.14, ec=AQUA, lw=1.0, ls="--")
    ax1.text(3.6, 7.35, "1. CullKernel (FP32)\nfov cone + range gate", fontsize=7.5, color=TEAL_DARK, fontweight="bold")

    # Focal pixel x
    px, py = 5.45, 5.55
    ax1.plot(px, py, "*", color=RED_ACCENT, ms=13, zorder=6)
    ax1.text(px + 0.22, py + 0.25, "Pixel x", fontsize=8.2, fontweight="bold", color=RED_ACCENT)

    # Reference ray (FP64) & differential rays (FP32)
    arrow(ax1, (1.15, 5.1), (px, py), color=ORANGE, lw=1.8)
    for ey in (elem_y[1], elem_y[4]):
        ax1.plot([1.15, px], [ey, py], color=BLUE, lw=0.85, alpha=0.65, ls=":")

    ax1.text(3.35, 4.55, "2. FP64 3-iter tau(x)\n+ tex2D residual", fontsize=7.5, color=ORANGE, fontweight="bold", ha="center")
    ax1.text(3.55, 3.25, "3. FP32 dr_e / (c - r_dot_e)\n+ exp(+i 2pi fc tau_e)", fontsize=7.5, color=BLUE, ha="center")

    # Right-side callout cards inside Panel 1
    box(ax1, (6.55, 5.45), 3.15, 3.05,
        "BpKernel + Graph/DLPack\n\n"
        "- tau split in FP64:\n  n0 + frac0 + phase0\n"
        "- CudaGraphRunner replay\n  (warm-up -> capture -> launch)\n"
        "- zero-copy DLPack v1.0\n  kDLCPU / kDLCUDA views",
        color=NAVY, fs=7.0)
    box(ax1, (6.55, 1.50), 3.15, 3.55,
        "BankBpRowKernel (D-287)\n\n"
        "- kTile = 8 Doppler hyp.\n  share 1x FP64 delay &\n  per-element (cos, sin)\n"
        "- LRU device filter cache\n  (70-110 -> 1.0-1.8 ms)\n"
        "- SweepBankDeviceMaps\n  resident detector handoff\n"
        "- L4 35-hyp: 0.213 / 0.250 s",
        color=AQUA, fs=7.0)
    ax1.text(0.35, 0.55, "Single C++20 source compiled for OpenMP host and CUDA device (+ 48-bit ds_float on Metal 3).",
             fontsize=7.2, color=MUTED)

    # =========================================================================
    # PANEL 2 (Top-Right): Sweep Waveforms & Doppler (2 s HFM vs LFM & Bank)
    # =========================================================================
    ax2 = axes[0, 1]
    ax2.set_facecolor("white")
    vr = np.linspace(0.0, 8.0, 321)
    c_w, bw_hz, dur_s, f_stop = 1500.0, 2000.0, 2.0, 6000.0
    lfm_loss_db = np.array([lfm_doppler_loss_db(v, bw_hz, dur_s, c_w) for v in vr])

    hfm_loss_db = -0.018 * vr
    step_vr = c_w / (2.0 * bw_hz * dur_s)
    frac_step = np.abs(((vr + 0.5 * step_vr) % step_vr) - 0.5 * step_vr) / (0.5 * step_vr)
    bank_scallop_db = -0.24 * (frac_step ** 2)

    ax2.plot(vr, hfm_loss_db, color=AQUA, lw=2.5, label="2 s HFM (WaveformType::Hfm=4, D-283): Doppler-tolerant")
    ax2.plot(vr, bank_scallop_db, color=BLUE, lw=1.6, ls="--", label="2 s LFM + sweep_bank (step 0.19 m/s, <=0.24 dB scallop)")
    ax2.plot(vr, lfm_loss_db, color=RED_ACCENT, lw=2.2, label="2 s LFM plain matched filter (quadratic phase loss)")

    ax2.set_title("2. Sweep Waveforms & Doppler (4-6 kHz, T = 2 s)", fontsize=10.2, fontweight="bold",
                  color=NAVY, loc="left", pad=10)
    ax2.set_xlabel("Target radial speed |r_dot| (m/s)", fontsize=8.5)
    ax2.set_ylabel("Matched-filter peak gain (dB)", fontsize=8.5, color=INK)
    ax2.set_xlim(0, 8.0)
    ax2.set_ylim(min(-16.5, float(lfm_loss_db.min()) - 1.0), 1.5)
    ax2.grid(True, color=GRID, lw=0.7, alpha=0.7)

    ax2_r = ax2.twinx()
    rd_shift_m = (f_stop * dur_s / bw_hz) * vr
    ax2_r.plot(vr, rd_shift_m, color=ORANGE, lw=1.9, ls="-.")
    ax2_r.set_ylabel("HFM range shift dR = (f_stop T / B) r_dot (m)", fontsize=8.2, color=ORANGE)
    ax2_r.tick_params(axis="y", colors=ORANGE, labelsize=8)
    ax2_r.set_ylim(0, 52)

    ax2.legend(loc="lower left", fontsize=7.3, framealpha=0.94, edgecolor=GRID)
    ax2.annotate("range_doppler: full (default, D-283)\nremoves 6.0 m per m/s shift\non ownship + tracked movers",
                 xy=(6.0, -9.2), xytext=(3.55, -10.8), fontsize=7.3, color=INK,
                 bbox={"boxstyle": "round,pad=0.3", "fc": "#fff8e6", "ec": ORANGE, "lw": 0.9})

    # =========================================================================
    # PANEL 3 (Bottom-Left): Multiscale, Pulse Leading Edge & Hull topk_gamma
    # =========================================================================
    ax3 = axes[1, 0]
    ax3.set_facecolor("white")
    r_ax = np.linspace(-35.0, 135.0, 681)
    rng = np.random.default_rng(42)
    bg_lin = rng.exponential(scale=1.0, size=r_ax.size) * 0.35 + 0.65
    hi_pos = [0.0, 22.0, 48.0, 76.0, 98.0]
    hi_amp = [18.0, 11.0, 14.5, 9.5, 15.0]
    sig_lin = bg_lin.copy()
    for hp, ha in zip(hi_pos, hi_amp):
        dt_m = (r_ax - hp) / 0.375
        skirt = np.sinc(dt_m) ** 2 + 0.08 * np.exp(-0.5 * ((r_ax - hp) / 1.8) ** 2)
        sig_lin += ha * skirt
    sig_db = 10.0 * np.log10(sig_lin)

    ax3.axvspan(-32, -2, color=GRID, alpha=0.38, label="Outer guard (guard >= w_cells, strictly outside hull)")
    ax3.axvspan(102, 132, color=GRID, alpha=0.38)
    ax3.axvspan(0, 100, color=VIOLET, alpha=0.09, label="Hull span hull_span_m = 100 m (M = 51 x 2 m blocks)")

    ax3.plot(r_ax, sig_db, color=BLUE, lw=1.4, label="Fine range profile (0.375 m samples)")
    ax3.axhline(9.6, color=RED_ACCENT, lw=1.4, ls="--", label="Single-highlight / 2 m cell threshold")
    ax3.axhline(6.2, color=VIOLET, lw=1.8, ls="-.", label="Top-K (K=5) disjoint 2 m block threshold (+3.4 dB gain)")

    for hp in hi_pos:
        ax3.axvline(hp, ymin=0.0, ymax=0.82, color=VIOLET, lw=0.8, ls=":")

    ax3.plot(-2.6, 9.6, "o", color=RED_ACCENT, ms=6, zorder=5)
    ax3.plot(0.0, 12.8, "s", color=AQUA, ms=7, zorder=6)
    ax3.annotate("raw first crossing\n(-1.5..-3.3 m early)", xy=(-2.6, 9.6), xytext=(-33.5, 13.5),
                 arrowprops={"arrowstyle": "->", "color": RED_ACCENT, "lw": 1.0}, fontsize=7.1, color=RED_ACCENT)
    ax3.annotate("range_edge_correction: pulse\n(default D-280: < 2 mm bias)", xy=(0.0, 12.8), xytext=(12.0, 14.3),
                 arrowprops={"arrowstyle": "->", "color": AQUA, "lw": 1.1}, fontsize=7.2, fontweight="bold", color=TEAL_DARK)

    ax3.set_title("3. Multiscale, Pulse Leading Edge & Hull Top-K CFAR (D-280, D-288)",
                  fontsize=10.2, fontweight="bold", color=NAVY, loc="left", pad=10)
    ax3.set_xlabel("Range relative to nearest hull highlight (m)", fontsize=8.5)
    ax3.set_ylabel("Power / background (dB)", fontsize=8.5)
    ax3.set_xlim(-35, 135)
    ax3.set_ylim(-2.5, 17.2)
    ax3.grid(True, color=GRID, lw=0.6, alpha=0.6)
    ax3.legend(loc="lower right", fontsize=7.0, framealpha=0.94, edgecolor=GRID)

    # =========================================================================
    # PANEL 4 (Bottom-Right): No-Dive 3-D Depth (3-Row Vernier + Q72 SSP)
    # =========================================================================
    ax4 = axes[1, 1]
    ax4.set_facecolor("white")
    ranges_km = np.array([1.7, 2.0, 3.0, 5.0, 8.0, 12.0])
    sig_prior = np.array([48.7, 67.1, 149.8, 417.8, 1127.7, 2479.4])
    sig_unanch = np.array([31.5, 43.8, 65.8, 79.9, 50.2, 79.7])
    sig_q72 = np.array([18.7, 25.8, 56.7, 71.2, 32.6, 69.7])
    err_q72 = np.array([12.1, 17.5, 40.4, 54.3, 3.5, 16.4])

    ax4.semilogy(ranges_km, sig_prior, "o--", color=RED_ACCENT, lw=1.9,
                 label="Gradient prior (0.05 /s): +-2479 m sigma at 12 km")
    ax4.semilogy(ranges_km, sig_unanch, "s-.", color=ORANGE, lw=1.8,
                 label="Unanchored pre-mission SSP: seasonal offset bias")
    ax4.semilogy(ranges_km, sig_q72, "^-", color=AQUA, lw=2.3,
                 label="Q72 study: anchored SSP + ensemble sigma(z) (D-276; widened by D-324)")
    ax4.semilogy(ranges_km, err_q72, "d:", color=BLUE, lw=1.8,
                 label="Q72 study median |dz| (16.4 m at 12 km): a best case, true launch angle given (D-315)")
    # The deployed chain at the deep 12 km site, isovelocity water read through the builds' climatology, five seeds,
    # own depth 225 m: median absolute error 918 to 1023 m a target (D-328, docs/tasks/AUDIT_MEASUREMENTS.md).
    ax4.errorbar([12.0], [970.0], yerr=[[52.0], [53.0]], fmt="s", color=INK, ms=8, capsize=4, lw=1.6,
                 label="Deployed chain, deep 12 km site: median |dz| 918-1023 m (D-328)")
    ax4.axhline(0.8, color=VIOLET, lw=1.5, ls="-",
                label="multipath_depth replica correlation (D-280: 0.2-1.2 m deep)")

    ax4.set_title("4. No-Dive 3-D Depth: 3-Row Vernier + multipath_depth + Q72/CTD",
                  fontsize=10.0, fontweight="bold", color=NAVY, loc="left", pad=10)
    ax4.set_xlabel("Target horizontal range (km)", fontsize=8.5)
    ax4.set_ylabel("Depth 1-sigma or median |dz| (m, log scale)", fontsize=8.5)
    ax4.set_xlim(1.2, 12.5)
    ax4.set_ylim(0.4, 4200)
    ax4.grid(True, which="both", color=GRID, lw=0.6, alpha=0.6)
    ax4.legend(loc="lower right", fontsize=7.0, framealpha=0.94, edgecolor=GRID)

    ax4.text(1.55, 2250,
             "Unequal 3-row face (flank_face_3x32):\n"
             "  up = [-0.75, -0.20, +0.75] m (0.55 + 0.95 m)\n"
             "  160 m lead + H/sqrt(12) fallback (D-268)\n"
             "  Q72 + cast_anchor_local (sonar-mhu8):\n"
             "  exp(-dz / 75 m) live AUV dive CTD blend",
             fontsize=7.0, color=INK, va="top",
             bbox={"boxstyle": "round,pad=0.30", "fc": PANEL_BG, "ec": NAVY, "lw": 0.9})

    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    out = ROOT / "docs" / "architecture"
    out.mkdir(parents=True, exist_ok=True)
    draw_dataflow(out / "dataflow.png")
    draw_backends(out / "backends.png")
    draw_deployment(out / "deployment.png")
    draw_simcal(out / "sim_calibration.png")
    draw_live_chain(out / "live_chain.png")
    draw_build_deployment(out / "deployment_build.png")
    draw_simulation_chain(out / "simulation_chain.png")
    draw_real_chains(out / "real_chains.png")
    draw_how_it_works(out / "how_it_works.png")
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
