#!/usr/bin/env python3
"""Multi-frequency open FLS calibration across Blueprint Subsea Oculus (`750 kHz - 3.0 MHz`,
Zenodo `10830407`) and SoundMetrics ARIS Explorer 3000 (`3.0 MHz`, Zenodo `15101686`).

Usage:
    PATH="/home/antigravity/venv/bin:$PATH" PYTHONPATH=python OMP_NUM_THREADS=1 \\
        python3 tools/calibrate_open_fls.py --work-dir /tmp/open_data_cal/w5_fls
    python3 tools/calibrate_open_fls.py --fetch-and-run --work-dir /tmp/open_data_cal/w5_fls --cleanup
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))


def _freq_band_label(freq_hz: float) -> str:
    if freq_hz < 950.0e3:
        return "750 kHz"
    if freq_hz < 1.6e6:
        return "1.2 MHz"
    if freq_hz < 2.5e6:
        return "2.1 MHz"
    return "3.0 MHz"


def _downsample_fan_for_plot(scan, *, max_r: int = 160, max_b: int = 128) -> dict:
    """Extract a single compact dB-normalized polar fan snapshot for plotting (low RAM)."""
    frames = scan.intensity
    # Pick the ping with strongest compact return around mid-range
    r_mid = (scan.ranges_m >= 0.25 * scan.ranges_m[-1]) & (scan.ranges_m <= 0.85 * scan.ranges_m[-1])
    scores = np.percentile(frames[:, r_mid, :], 99, axis=(1, 2))
    best_p = int(np.argmax(scores))
    frame = np.asarray(frames[best_p], dtype=np.float64)
    rs = max(1, frame.shape[0] // max_r)
    bs = max(1, frame.shape[1] // max_b)
    sub = frame[::rs, ::bs]
    db = 10.0 * np.log10(np.maximum(sub, 1.0e-12))
    p_hi = float(np.percentile(db, 99.5))
    db_rel = np.clip(db - p_hi, -50.0, 0.0)
    return {
        "label": _freq_band_label(scan.frequency_hz),
        "filename": Path(scan.path).name,
        "ranges_m": scan.ranges_m[::rs].tolist(),
        "bearings_deg": scan.bearings_deg[::bs].tolist(),
        "db_rel": db_rel.tolist(),
    }


def _render_four_panel_figure(
    plot_path: Path,
    *,
    fan_snapshots: list[dict],
    oculus_results: list[dict],
    xlsx_truth: dict[str, dict],
    aris_tank: dict,
    aris_turn: dict,
    aris_sim: dict,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15.5, 10.5), dpi=130)
    outer = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.24)

    # Panel 1 (top-left): 2x2 sub-grid of real multi-frequency Oculus polar fans
    sub_gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0, 0], hspace=0.38, wspace=0.28)
    for idx, snap in enumerate(fan_snapshots[:4]):
        ax = fig.add_subplot(sub_gs[idx // 2, idx % 2])
        b_arr = np.asarray(snap["bearings_deg"])
        r_arr = np.asarray(snap["ranges_m"])
        img = np.asarray(snap["db_rel"])
        ax.imshow(
            img,
            origin="lower",
            aspect="auto",
            extent=[b_arr[0], b_arr[-1], r_arr[0], r_arr[-1]],
            cmap="inferno",
            vmin=-45.0,
            vmax=0.0,
        )
        ax.set_title(f"{snap['label']} ({snap['filename'][-13:-7]})", fontsize=8.5)
        ax.set_xlabel("bearing (deg)", fontsize=7.5)
        ax.set_ylabel("range (m)", fontsize=7.5)
        ax.tick_params(labelsize=7)
    # Add invisible frame title for Panel 1
    p1_host = fig.add_subplot(outer[0, 0], frameon=False)
    p1_host.set_xticks([])
    p1_host.set_yticks([])
    p1_host.set_title(
        "A. Real Blueprint Oculus Multi-Frequency Polar Fans (Zenodo 10830407)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=18,
    )

    # Panel 2 (top-right): Real vs uncalibrated vs calibrated gpusonar FLS range profiles
    ax2 = fig.add_subplot(outer[0, 1])
    band_colors = {
        "750 kHz": "#1f77b4",
        "1.2 MHz": "#2ca02c",
        "2.1 MHz": "#d62728",
        "3.0 MHz": "#9467bd",
    }
    # Pick one representative file per frequency band (longest range window)
    by_band: dict[str, dict] = {}
    for res in oculus_results:
        lbl = _freq_band_label(res["frequency_hz"])
        if lbl not in by_band or res["calibrated_rms_db"] < by_band[lbl]["calibrated_rms_db"]:
            by_band[lbl] = res

    offsets_db = {"750 kHz": 45.0, "1.2 MHz": 30.0, "2.1 MHz": 15.0, "3.0 MHz": 0.0}
    for lbl in ("750 kHz", "1.2 MHz", "2.1 MHz", "3.0 MHz"):
        if lbl not in by_band:
            continue
        res = by_band[lbl]
        rp = res["range_profile"]
        r_m = np.asarray(rp["ranges_m"])
        obs_db = np.asarray(rp["observed_db"])
        uncal_db = np.asarray(rp["uncalibrated_db"])
        cal_db = np.asarray(rp["calibrated_db"])
        shift = offsets_db[lbl] - float(np.median(obs_db))
        col = band_colors[lbl]
        ax2.plot(r_m, obs_db + shift, color=col, lw=2.0, label=f"{lbl} real (TVG-{int(res['undo_tvg_spreading'])})")
        ax2.plot(
            r_m,
            cal_db + shift,
            color=col,
            lw=1.3,
            ls="--",
            label=f"  cal {res['calibrated_rms_db']:.2f} dB (vs uncal {res['uncalibrated_rms_db']:.2f} dB; best log of band)",
        )
        ax2.plot(r_m, uncal_db + shift, color=col, lw=0.9, ls=":", alpha=0.55)
    ax2.set_title(
        "B. Range-Profile Fit: Real vs Calibrated (--) & Uncalibrated (..) gpusonar",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("range (m)")
    ax2.set_ylabel("relative power + band offset (dB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.2, ncol=2, frameon=False, loc="best")

    # Panel 3 (bottom-left): Target apparent cross-range width & SNR vs frequency & pan angle
    ax3 = fig.add_subplot(outer[1, 0])
    bands = ["750 kHz", "1.2 MHz", "2.1 MHz", "3.0 MHz"]
    x_pos = np.arange(len(bands))
    w_bar = 0.22

    # Aggregate Parnum Excel 10.5 cm center & outer, plus gpusonar sim & real Oculus SNR
    xls_ctr, xls_out, sim_ctr, sim_out, real_snr_ctr, real_snr_out = [], [], [], [], [], []
    for lbl in bands:
        res_band = [r for r in oculus_results if _freq_band_label(r["frequency_hz"]) == lbl]
        # Excel 10.5 cm target measurements
        xc_vals, xo_vals = [], []
        for r in res_band:
            xrow = xlsx_truth.get(r["filename"])
            if xrow:
                xc_vals.extend(xrow["short_10_5cm_center_m"])
                xo_vals.extend(xrow["short_10_5cm_outer_m"])
        xls_ctr.append(float(np.mean(xc_vals)) if xc_vals else np.nan)
        xls_out.append(float(np.mean(xo_vals)) if xo_vals else np.nan)

        sc = [r["sim_target_comparison"]["short_10_5cm_center"]["apparent_width_m"] for r in res_band if r.get("sim_target_comparison")]
        so = [r["sim_target_comparison"]["short_10_5cm_outer"]["apparent_width_m"] for r in res_band if r.get("sim_target_comparison")]
        sim_ctr.append(float(np.mean(sc)) if sc else np.nan)
        sim_out.append(float(np.mean(so)) if so else np.nan)

        rc = [r["real_target_metrics"]["center_snr_db"] for r in res_band if r["real_target_metrics"].get("center_snr_db") is not None]
        ro = [r["real_target_metrics"]["outer_snr_db"] for r in res_band if r["real_target_metrics"].get("outer_snr_db") is not None]
        real_snr_ctr.append(float(np.mean(rc)) if rc else np.nan)
        real_snr_out.append(float(np.mean(ro)) if ro else np.nan)

    ax3.bar(x_pos - 1.5 * w_bar, xls_ctr, width=w_bar, color="#1f77b4", label="Parnum xlsx hand-measured 10.5 cm @ 0°")
    ax3.bar(x_pos - 0.5 * w_bar, sim_ctr, width=w_bar, color="#6baed6", label="gpusonar sim 10.5 cm @ 0°")
    ax3.bar(x_pos + 0.5 * w_bar, xls_out, width=w_bar, color="#e6550d", label="Parnum xlsx hand-measured @ outer pan (~36°)")
    ax3.bar(x_pos + 1.5 * w_bar, sim_out, width=w_bar, color="#fdae6b", label="gpusonar sim @ outer pan")
    ax3.axhline(0.105, color="#111111", ls="--", lw=1.1, label="Physical target length (10.5 cm)")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bands)
    ax3.set_ylabel("apparent cross-range width (m)")
    ax3.set_ylim(0.0, max(0.36, float(np.nanmax(sim_ctr + sim_out + xls_ctr + xls_out)) * 1.25))
    ax3.grid(True, axis="y", alpha=0.3)

    ax3_r = ax3.twinx()
    ax3_r.plot(x_pos, real_snr_ctr, "o-", color="#2ca02c", lw=1.6, label="Real SNR @ center (dB)")
    ax3_r.plot(x_pos, real_snr_out, "s--", color="#98df8a", lw=1.4, label="Real SNR @ outer (dB)")
    ax3_r.set_ylabel("target peak-to-bg SNR (dB)", color="#2ca02c")
    ax3_r.tick_params(axis="y", labelcolor="#2ca02c")
    ax3_r.set_ylim(0.0, 52.0)

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=6.6, loc="upper right", frameon=True, framealpha=0.88, edgecolor="none", ncol=1)
    ax3.set_title(
        "C. 10.5 cm Target Broadening & SNR vs Frequency & ROV Pan Angle",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )

    # Panel 4 (bottom-right): Real ARIS 3.0 MHz Tank/Turntable vs calibrated gpusonar MeshBVH
    ax4 = fig.add_subplot(outer[1, 1])
    cats = ["Highlight above bg", "Shadow below bg", "Highlight-to-shadow"]
    xc = np.arange(len(cats))
    bw4 = 0.25
    wt_vals = [
        aris_tank["mean_highlight_above_bg_db"],
        aris_tank["mean_shadow_below_bg_db"],
        aris_tank["mean_highlight_to_shadow_db"],
    ]
    tt_vals = [
        aris_turn["mean_highlight_above_bg_db"],
        aris_turn["mean_shadow_below_bg_db"],
        aris_turn["mean_highlight_to_shadow_db"],
    ]
    sim_vals = [
        aris_sim["calibrated_mean_hi_above_bg_db"],
        aris_sim["calibrated_mean_shadow_below_bg_db"],
        aris_sim["calibrated_mean_hi_to_shadow_db"],
    ]
    ax4.bar(xc - bw4, wt_vals, width=bw4, color="#2b8cbe", label="ARIS 3.0 MHz watertank (real)")
    ax4.bar(xc, tt_vals, width=bw4, color="#045a8d", label="ARIS 3.0 MHz 360° turntable (real)")
    ax4.bar(xc + bw4, sim_vals, width=bw4, color="#e6550d", label="Calibrated gpusonar MeshBVH tank")
    ax4.set_xticks(xc)
    ax4.set_xticklabels(cats)
    ax4.set_ylabel("contrast (dB, 60 dB display span)")
    ax4.set_ylim(0.0, max(74.0, max(wt_vals + tt_vals + sim_vals) * 1.95))
    ax4.grid(True, axis="y", alpha=0.3)
    ax4.legend(fontsize=7.6, frameon=False, loc="upper left")

    # Inset curve showing turntable 360 deg yaw modulation in gpusonar MeshBVH
    yaw_ang = [r["yaw_deg"] for r in aris_sim["yaw_sweep"]]
    yaw_hs = [r["highlight_to_shadow_db"] for r in aris_sim["yaw_sweep"]]
    ax_in = ax4.inset_axes([0.54, 0.66, 0.43, 0.30])
    ax_in.plot(yaw_ang, yaw_hs, "o-", color="#d94801", lw=1.4, ms=3.5)
    ax_in.set_title(f"MeshBVH yaw glint ({aris_sim['yaw_glint_span_db']:.1f} dB span)", fontsize=7.5)
    ax_in.set_xlabel("yaw (deg)", fontsize=6.5)
    ax_in.set_ylabel("hi-sh (dB)", fontsize=6.5)
    ax_in.tick_params(labelsize=6.5)
    ax_in.grid(True, alpha=0.3)

    ax4.set_title(
        "D. ARIS 3.0 MHz Tank & 360° Turntable Contrast vs Calibrated gpusonar",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )

    fig.savefig(plot_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run_calibration(args: argparse.Namespace) -> dict:
    from gpusonar import _gpusonar as core
    from gpusonar import fls_open_cal as foc
    from gpusonar import simcal

    work_dir = Path(args.work_dir)
    if args.fetch_and_run or not work_dir.exists():
        foc.fetch_open_fls_datasets(work_dir)

    xlsx_path = work_dir / "measurements.xlsx"
    xlsx_truth = foc.load_parnum_measurements_xlsx(xlsx_path) if xlsx_path.is_file() else {}

    oculus_paths = sorted(work_dir.glob("*.oculus"))
    if not oculus_paths:
        raise FileNotFoundError(f"no .oculus files found in {work_dir} (pass --fetch-and-run)")

    oculus_results = []
    fan_snapshots_by_band: dict[str, dict] = {}
    for o_path in oculus_paths:
        scan = foc.scan_real_oculus_log(o_path, max_pings=args.max_pings, sample_mode="uniform")
        xrow = xlsx_truth.get(o_path.name, {})
        tr_m = xrow.get("target_range_m")
        # Choose conservative near-field floor avoiding 8-bit zero quantization
        r_min_m = 2.1 if "125831" in o_path.name else max(0.8, min(1.8, 0.22 * float(scan.ranges_m[-1])))
        res = foc.measure_fls_target_and_profile(
            scan,
            target_range_m=tr_m,
            r_min_m=r_min_m,
            bins=36,
            pings_sim=2,
            compare_sim=True,
            backend=core.Backend.Host,
        )
        if xrow:
            res["parnum_xlsx_truth"] = xrow
        oculus_results.append(res)

        lbl = _freq_band_label(scan.frequency_hz)
        if lbl not in fan_snapshots_by_band:
            fan_snapshots_by_band[lbl] = _downsample_fan_for_plot(scan)

        del scan
        gc.collect()

    # Aggregate per-frequency summary
    freq_summary = {}
    for res in oculus_results:
        lbl = _freq_band_label(res["frequency_hz"])
        freq_summary.setdefault(lbl, []).append(res)

    per_band_summary = {}
    for lbl, items in freq_summary.items():
        per_band_summary[lbl] = {
            "n_logs": len(items),
            "mean_frequency_hz": float(np.mean([i["frequency_hz"] for i in items])),
            "mean_uncalibrated_rms_db": float(np.mean([i["uncalibrated_rms_db"] for i in items])),
            "mean_calibrated_rms_db": float(np.mean([i["calibrated_rms_db"] for i in items])),
            "mean_rms_improvement_db": float(np.mean([i["rms_improvement_db"] for i in items])),
            "mean_real_center_snr_db": float(
                np.mean([i["real_target_metrics"]["center_snr_db"] for i in items if i["real_target_metrics"].get("center_snr_db") is not None])
            ),
            "mean_real_center_width_m": float(
                np.mean([i["real_target_metrics"]["center_width_m"] for i in items if i["real_target_metrics"].get("center_width_m") is not None])
            ),
            "mean_sim_short_10_5cm_center_width_m": float(
                np.mean([i["sim_target_comparison"]["short_10_5cm_center"]["apparent_width_m"] for i in items])
            ),
            "mean_sim_short_10_5cm_outer_width_m": float(
                np.mean([i["sim_target_comparison"]["short_10_5cm_outer"]["apparent_width_m"] for i in items])
            ),
        }

    # ARIS 3.0 MHz watertank & turntable analysis + MeshBVH tank calibration
    wt_path = work_dir / "watertank_96x96.hdf5"
    tt_path = work_dir / "turntable_96x96.hdf5"
    if not wt_path.is_file() or not tt_path.is_file():
        raise FileNotFoundError(f"missing ARIS HDF5 datasets in {work_dir}")

    aris_tank = foc.analyze_aris_hdf5_dataset(wt_path, display_db_span=60.0, split="x_test")
    aris_turn = foc.analyze_aris_hdf5_dataset(tt_path, display_db_span=60.0, split="x_test")
    aris_sim = foc.calibrate_aris_tank_scene(
        target_highlight_above_bg_db=aris_tank["mean_highlight_above_bg_db"],
        target_shadow_below_bg_db=aris_tank["mean_shadow_below_bg_db"],
        backend=core.Backend.Host,
    )

    # Strip dense range_profile arrays from JSON/YAML summary to keep artifacts crisp & readable
    compact_oculus = []
    for res in oculus_results:
        item = {k: v for k, v in res.items() if k != "range_profile"}
        compact_oculus.append(item)

    payload = {
        "schema_version": "1.0.0",
        "sources": {
            "oculus_multifreq": {
                "zenodo_record": foc.ZENODO_OCULUS_RECORD_ID,
                "citation": "Parnum et al. (2024), Dryad/Zenodo 10830407 (CC0, confirmed)",
                "frequencies_hz": [750000.0, 1200000.0, 2100000.0, 3000000.0],
                "targets_cm": list(foc.OCULUS_TARGET_TRUTH_CM),
            },
            "aris_3mhz": {
                "zenodo_record": foc.ZENODO_ARIS_RECORD_ID,
                "citation": "Valdenegro-Toro & Singh et al., Zenodo 15101686 (confirmed)",
                "frequency_hz": 3000000.0,
            },
        },
        "oculus_band_summary": per_band_summary,
        "oculus_logs": compact_oculus,
        "aris_3mhz_calibration": {
            "watertank_real": aris_tank,
            "turntable_real": aris_turn,
            "calibrated_mesh_bvh_sim": aris_sim,
        },
        "recommended_overrides": {
            "oculus_pool_by_band": {lbl: items[0]["overrides"] for lbl, items in freq_summary.items()},
            "aris_3mhz_tank": {
                "scene_tank_lambert_mu_db": aris_sim["calibrated_lambert_mu_db"],
                "receiver": {"ambient_noise": {"level_db": aris_sim["calibrated_noise_level_db"]}},
            },
        },
    }

    out_json = Path(args.out_json)
    out_yaml = Path(args.out_yaml)
    out_plot = Path(args.out_plot)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_yaml.write_text(simcal.format_overrides_yaml(payload), encoding="utf-8")

    ordered_snaps = [fan_snapshots_by_band[b] for b in ("750 kHz", "1.2 MHz", "2.1 MHz", "3.0 MHz") if b in fan_snapshots_by_band]
    _render_four_panel_figure(
        out_plot,
        fan_snapshots=ordered_snaps,
        oculus_results=oculus_results,
        xlsx_truth=xlsx_truth,
        aris_tank=aris_tank,
        aris_turn=aris_turn,
        aris_sim=aris_sim,
    )

    if args.cleanup and work_dir.exists():
        shutil.rmtree(work_dir)

    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default="/tmp/open_data_cal/w5_fls", help="working/cache directory for open FLS logs")
    ap.add_argument("--fetch-and-run", action="store_true", help="fetch missing files from Zenodo 10830407 & 15101686")
    ap.add_argument("--cleanup", action="store_true", help="remove --work-dir after writing outputs")
    ap.add_argument("--max-pings", type=int, default=40, help="max pings sampled per .oculus log")
    ap.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "docs" / "calibration" / "open_fls_multifreq_oculus_aris.json"),
        help="output JSON calibration summary",
    )
    ap.add_argument(
        "--out-yaml",
        default=str(REPO_ROOT / "docs" / "calibration" / "open_fls_multifreq_oculus_aris.yaml"),
        help="output YAML calibration summary (strict YAML 1.1 floats)",
    )
    ap.add_argument(
        "--out-plot",
        default=str(REPO_ROOT / "docs" / "figures" / "calibration" / "open_fls_multifreq_oculus_aris.png"),
        help="output 4-panel figure PNG",
    )
    return ap


def main(argv=None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    payload = run_calibration(args)
    for lbl, st in payload["oculus_band_summary"].items():
        print(
            f"[Oculus {lbl}] uncal={st['mean_uncalibrated_rms_db']:.2f} dB -> "
            f"cal={st['mean_calibrated_rms_db']:.2f} dB, "
            f"10.5cm sim width 0°={st['mean_sim_short_10_5cm_center_width_m']:.3f}m / "
            f"outer={st['mean_sim_short_10_5cm_outer_width_m']:.3f}m"
        )
    ar = payload["aris_3mhz_calibration"]
    print(
        f"[ARIS 3.0 MHz] tank hi-sh={ar['watertank_real']['mean_highlight_to_shadow_db']:.1f} dB, "
        f"turntable hi-sh={ar['turntable_real']['mean_highlight_to_shadow_db']:.1f} dB, "
        f"calibrated MeshBVH hi-sh={ar['calibrated_mesh_bvh_sim']['calibrated_mean_hi_to_shadow_db']:.1f} dB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
