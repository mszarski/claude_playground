#!/usr/bin/env python3
"""Generate visual examples demonstrating the offline Physics-Grounded SAS Shadow-Prompt Pipeline
across real full-swath SAS (`ApertureLab SAS v1.1`), field marine wrecks (`SCTD`), and complex-valued
azimuth k-space sub-aperture SAS (`NSWC SASSED`).

Saves 4 high-resolution multi-panel PNGs under `sas_experiments/results/figures/`:
  1. `visual_example_1_swath_pipeline.png`
  2. `visual_example_2_shadow_vs_short_prompts.png`
  3. `visual_example_3_sctd_field_wrecks.png`
  4. `visual_example_4_sassed_subaperture_kspace.png`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List

import h5py
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from shadow_pipeline import (  # noqa: E402
    ClipstralBackend,
    PipelineConfig,
    SASShadowPromptPipeline,
    load_sonar_scenes,
    make_subaperture_looks,
)


def make_example_1_swath(backend: ClipstralBackend, fig_dir: Path) -> Path:
    """End-to-end Stage-1 CFAR + Stage-2 Shadow-Prompt pipeline on 8000x3200 boulder-field SAS swath."""
    raw_dir = EXP_ROOT / "data" / "aperturelab_sas" / "raw"
    swath_tif = sorted(raw_dir.rglob("si_0005*_tdbp_drc.tif"))[0]
    coco_path = swath_tif.with_name(swath_tif.name.replace("_drc.tif", "_coco.json"))
    coco = json.loads(coco_path.read_text())
    cats = {c["id"]: (c["name"], c.get("supercategory")) for c in coco["categories"]}
    gt_targets = [
        (cats[a["category_id"]][0], a["bbox"])
        for a in coco["annotations"]
        if cats[a["category_id"]][1] == "target"
    ]

    scene = load_sonar_scenes(swath_tif)[0]
    pipe = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_atr", mode="swath", shadow_dir="auto", max_proposals=12, offline=True),
        backend=backend,
    )
    rep = pipe.analyze_scene(scene)
    dets = rep["detections"]

    fig = plt.figure(figsize=(15.5, 8.6), dpi=160)
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.26)

    # Top panel spanning all 4 columns: full 8000x3200 SAS swath
    ax_main = fig.add_subplot(gs[0, :])
    W, H = scene.rgb_pil.size
    disp_w = 2000
    scale = disp_w / float(W)
    disp_img = scene.rgb_pil.resize((disp_w, int(round(H * scale))), Image.Resampling.BILINEAR)
    ax_main.imshow(disp_img, cmap="gray")

    # Plot GT targets (lime dashed circles)
    for idx_g, (tname, (bx, by, bw, bh)) in enumerate(gt_targets):
        cx, cy = (bx + 0.5 * bw) * scale, (by + 0.5 * bh) * scale
        circ = patches.Circle(
            (cx, cy),
            radius=28,
            linewidth=1.8,
            edgecolor="#22c55e",
            facecolor="none",
            linestyle="--",
            label="Ground-Truth Target" if idx_g == 0 else None,
        )
        ax_main.add_patch(circ)
        ax_main.text(cx - 26, max(18, cy - 34), f"GT: {tname}", color="#4ade80", fontsize=7.5, fontweight="bold")

    # Plot Stage-1 CFAR + Stage-2 Clipstral boxes
    shown_t, shown_c = False, False
    for det in dets:
        x1, y1, x2, y2 = [v * scale for v in det["bbox_xyxy"]]
        is_t = bool(det["is_predicted_target"])
        col = "#ef4444" if is_t else "#38bdf8"
        lbl = None
        if is_t and not shown_t:
            lbl = "Pipeline Alert (Target >= 0.50)"
            shown_t = True
        elif not is_t and not shown_c:
            lbl = "Suppressed Clutter (< 0.50)"
            shown_c = True
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2.0 if is_t else 1.4, edgecolor=col, facecolor="none", label=lbl
        )
        ax_main.add_patch(rect)
        ax_main.text(
            x1,
            min(disp_img.height - 6, y2 + 16),
            f"p={det['target_probability']:.2f}",
            color="white",
            fontsize=7.2,
            bbox={"facecolor": col, "alpha": 0.82, "pad": 1.4, "edgecolor": "none"},
        )

    ax_main.set_title(
        f"End-to-End Offline Swath Pipeline on 8000x3200 (200 m x 80 m) SAS Swath `si_0005` (~2,400 Boulders) — "
        f"Auto Shadow Dir: `{rep['shadow_dir_used']}`",
        fontsize=11,
        fontweight="bold",
    )
    ax_main.legend(loc="upper right", fontsize=8.5, framealpha=0.88)
    ax_main.set_xlabel("Across-Track Slant Range (pixels, downsampled 4x for display)")
    ax_main.set_ylabel("Along-Track Azimuth")

    # Bottom 4 panels: Top-2 alerted candidates + Bottom-2 suppressed boulder candidates
    pos_dets = [d for d in dets if d["is_predicted_target"]][:2]
    neg_dets = [d for d in reversed(dets) if not d["is_predicted_target"]][:2]
    chosen = (pos_dets + neg_dets)[:4]
    if len(chosen) < 4:
        chosen = dets[:4]

    for col_i, det in enumerate(chosen):
        ax = fig.add_subplot(gs[1, col_i])
        x1, y1, x2, y2 = det["bbox_xyxy"]
        crop = scene.rgb_pil.crop((x1, y1, x2, y2))
        ax.imshow(crop, cmap="gray")
        is_t = bool(det["is_predicted_target"])
        badge_col = "#dc2626" if is_t else "#0284c7"
        verdict = "ALERT: TARGET" if is_t else "REJECTED: CLUTTER"
        short_roi = det["roi_id"].split("_")[-1].upper()
        ax.set_title(
            f"{short_roi} ({x2 - x1}x{y2 - y1} px)\n{verdict} (p = {det['target_probability']:.3f})",
            fontsize=9.5,
            color=badge_col,
            fontweight="bold",
        )
        ax.set_xlabel(f"CFAR={det['cfar_score']:.2f} | Highlight -> Shadow ({det['shadow_dir']})", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(badge_col)
            sp.set_linewidth(2.2)

    out_p = fig_dir / "visual_example_1_swath_pipeline.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_example_2_prompt_physics(backend: ClipstralBackend, fig_dir: Path) -> Path:
    """Side-by-side comparison of Naive Short Prompts vs. Physics-Grounded Shadow Prompts + 4-Class Subtypes."""
    ap_dir = EXP_ROOT / "data" / "aperturelab_sas"
    ap_meta = json.loads((ap_dir / "metadata.json").read_text())

    # Select 1 representative chip for each target geometry + 1 textured boulder from rocky scenes
    wanted = [
        ("cylinder", "Target: Cylinder"),
        ("truncated_cone", "Target: Truncated Cone"),
        ("wedge_stl", "Target: Stealth Wedge"),
        ("wedge_belly", "Target: Belly Wedge"),
        ("rock", "Clutter: Glacial Boulder"),
    ]
    sample_paths: List[Path] = []
    titles: List[str] = []
    for cls_key, nice_title in wanted:
        matches = [c for c in ap_meta["chips"] if c["fine_class"] == cls_key and c["scene"] != "si_0000"]
        if not matches:
            matches = [c for c in ap_meta["chips"] if c["fine_class"] == cls_key]
        if cls_key == "rock":
            matches.sort(key=lambda c: abs(c["roi_wh"][0] - 150))
            pick = matches[0]
        else:
            matches.sort(key=lambda c: c["roi_wh"][0] / max(c["roi_wh"][1], 1), reverse=True)
            pick = matches[0]
        sample_paths.append(ap_dir / pick["shadow_roi_path"])
        titles.append(f"{nice_title}\n({pick['roi_wh'][0]}x{pick['roi_wh'][1]} px)")

    pipe_short = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_atr", prompt_style="short", mode="chip", shadow_dir="right", offline=True),
        backend=backend,
    )
    pipe_shadow = SASShadowPromptPipeline(
        config=PipelineConfig(
            profile="sas_atr", prompt_style="ensemble", mode="chip", shadow_dir="right", offline=True
        ),
        backend=backend,
    )
    pipe_sub = SASShadowPromptPipeline(
        config=PipelineConfig(
            profile="sas_mine_subtypes", prompt_style="ensemble", mode="chip", shadow_dir="right", offline=True
        ),
        backend=backend,
    )

    rep_short = pipe_short.run_on_paths(sample_paths)
    rep_shadow = pipe_shadow.run_on_paths(sample_paths)
    rep_sub = pipe_sub.run_on_paths(sample_paths)

    fig, axes = plt.subplots(
        3, 5, figsize=(16.0, 7.8), dpi=160, gridspec_kw={"height_ratios": [1.15, 0.85, 1.15], "hspace": 0.45, "wspace": 0.30}
    )

    for j, p in enumerate(sample_paths):
        im = Image.open(p)
        is_gt_target = j < 4
        axes[0, j].imshow(im, cmap="gray")
        axes[0, j].set_title(titles[j], fontsize=9.5, fontweight="bold", color="#1e293b")
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])
        axes[0, j].set_xlabel("Near-Range Highlight -> Down-Range Shadow", fontsize=7.5)

        # Row 2: Binary p(Target) — Naive Short Prompt vs Physics Shadow Prompt
        p_sh = float(rep_short[j]["detections"][0]["target_probability"])
        p_ph = float(rep_shadow[j]["detections"][0]["target_probability"])
        bars = axes[1, j].barh(
            ["Naive Noun\nPrompt", "Physics Shadow\nPrompt"],
            [p_sh, p_ph],
            color=["#94a3b8", "#16a34a" if (is_gt_target and p_ph >= 0.5) or (not is_gt_target and p_ph < 0.5) else "#ea580c"],
            height=0.55,
        )
        axes[1, j].axvline(0.50, color="#ef4444", linestyle="--", linewidth=1.1)
        axes[1, j].set_xlim(0, 1.08)
        axes[1, j].set_xlabel("Zero-Shot P(Target)", fontsize=8)
        axes[1, j].tick_params(axis="both", labelsize=8)
        if j > 0:
            axes[1, j].set_yticklabels([])
        for b in bars:
            w = b.get_width()
            axes[1, j].text(min(0.96, w + 0.03), b.get_y() + b.get_height() / 2, f"{w:.2f}", va="center", fontsize=8, fontweight="bold")

        # Row 3: 5-class Fine-Grained Shadow Silhouette Profile (`sas_mine_subtypes`)
        c_probs = rep_sub[j]["detections"][0]["class_probabilities"]
        cls_names = ["cylinder", "truncated_cone", "wedge_stealth", "wedge_belly", "natural_clutter"]
        short_lbls = ["Cylinder", "Trunc. Cone", "Stealth Wedge", "Belly Wedge", "Rock Clutter"]
        vals = [float(c_probs[k]) for k in cls_names]
        top_k_idx = int(np.argmax(vals))
        bar_cols = ["#2563eb" if idx == top_k_idx else "#cbd5e1" for idx in range(len(vals))]
        axes[2, j].barh(short_lbls[::-1], vals[::-1], color=bar_cols[::-1], height=0.62)
        axes[2, j].set_xlim(0, 1.05)
        axes[2, j].set_xlabel("Subtype Prob.", fontsize=8)
        axes[2, j].tick_params(axis="both", labelsize=7.8)
        if j > 0:
            axes[2, j].set_yticklabels([])
        for idx_v, v in enumerate(vals[::-1]):
            axes[2, j].text(min(0.93, v + 0.02), idx_v, f"{v:.2f}", va="center", fontsize=7.5)

    fig.suptitle(
        "Why Physics-Grounded Acoustic Shadow Prompts Work: Specular Highlight + 2D-RoPE Shadow Silhouette (`keep_ratio`)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    out_p = fig_dir / "visual_example_2_shadow_vs_short_prompts.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_example_3_sctd_wrecks(backend: ClipstralBackend, fig_dir: Path) -> Path:
    """Real field InSAS / Side-Scan Sonar scenes from held-out SCTD test split (`aircraft`, `ship`, `human`)."""
    sctd_dir = EXP_ROOT / "data" / "sctd"
    sc_meta = json.loads((sctd_dir / "metadata.json").read_text())

    picks = []
    for target_cls in ("aircraft", "ship", "human"):
        cands = [s for s in sc_meta["scenes"] if s["split"] == "test" and s["objects"][0]["label"] == target_cls]
        picks.append(cands[0])

    pipe = SASShadowPromptPipeline(
        config=PipelineConfig(profile="marine_wrecks", mode="chip", shadow_dir="any", offline=True),
        backend=backend,
    )
    img_paths = [sctd_dir / s["image_path"] for s in picks]
    reps = pipe.run_on_paths(img_paths)

    fig, axes = plt.subplots(
        2, 3, figsize=(14.5, 6.8), dpi=160, gridspec_kw={"height_ratios": [1.45, 0.85], "hspace": 0.34, "wspace": 0.26}
    )

    cls_order = ["ship", "aircraft", "human", "seabed_background"]
    nice_cls = ["Shipwreck", "Aircraft Wreck", "Human Target", "Empty Seabed"]

    for j, (scene_info, rep) in enumerate(zip(picks, reps)):
        im = Image.open(sctd_dir / scene_info["image_path"]).convert("RGB")
        axes[0, j].imshow(im)
        gt_lbl = scene_info["objects"][0]["label"]
        for obj in scene_info["objects"]:
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor="#22c55e", facecolor="none")
            axes[0, j].add_patch(rect)

        det = rep["detections"][0]
        pred_lbl = det["predicted_class"]
        ok = pred_lbl == gt_lbl
        axes[0, j].set_title(
            f"SCTD Test `{scene_info['stem']}` | GT: `{gt_lbl}`\n"
            f"Zero-Shot Pred: `{pred_lbl}` (p={det['predicted_probability']:.3f})",
            fontsize=10,
            fontweight="bold",
            color="#15803d" if ok else "#b45309",
        )
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])

        probs = [float(det["class_probabilities"][c]) for c in cls_order]
        top_i = int(np.argmax(probs))
        cols = ["#059669" if idx == top_i else "#94a3b8" for idx in range(len(probs))]
        axes[1, j].barh(nice_cls[::-1], probs[::-1], color=cols[::-1], height=0.58)
        axes[1, j].set_xlim(0, 1.08)
        axes[1, j].set_xlabel("Zero-Shot Probability (`marine_wrecks`)", fontsize=8.5)
        if j > 0:
            axes[1, j].set_yticklabels([])
        for idx_v, v in enumerate(probs[::-1]):
            axes[1, j].text(min(0.94, v + 0.02), idx_v, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "Field Sonar Zero-Shot Triage on Held-Out `SCTD` Test Scenes (`marine_wrecks` Shadow Profile — 0.972 Test ROC-AUC)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    out_p = fig_dir / "visual_example_3_sctd_field_wrecks.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_example_4_sassed_subaperture(backend: ClipstralBackend, fig_dir: Path) -> Path:
    """Real complex-valued NSWC SASSED k-space 8-look sub-aperture decomposition & preprocessing comparison."""
    sassed_dir = EXP_ROOT / "data" / "sassed" / "processed"
    sas_meta = json.loads((sassed_dir / "metadata.json").read_text())
    h5_path = EXP_ROOT / "data" / "sassed" / "raw" / "sassed.h5"

    ripple_chip = [c for c in sas_meta["chips"] if int(c["label"]) == 6][0]
    with h5py.File(h5_path, "r") as hf:
        ds = hf["data" if "data" in hf else "snippets"]
        y0, x0 = ripple_chip["y"], ripple_chip["x"]
        slc = ds[ripple_chip["scene_id"]][y0 : y0 + 256, x0 : x0 + 256].astype(np.complex64)

    looks = make_subaperture_looks(slc, num_looks=8)

    # Run pipeline on complex chip directly (with 8-look 3D-RoPE video fusion enabled)
    tmp_npy = EXP_ROOT / "runs" / "tmp_ripple_slc.npy"
    tmp_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(tmp_npy, slc)
    pipe = SASShadowPromptPipeline(
        config=PipelineConfig(profile="seabed_habitats", mode="chip", enable_subaperture_video=True, offline=True),
        backend=backend,
    )
    rep = pipe.run_on_paths([tmp_npy])[0]
    tmp_npy.unlink(missing_ok=True)

    im_lin = Image.open(sassed_dir / ripple_chip["linear_path"])
    im_log = Image.open(sassed_dir / ripple_chip["log_db_path"])
    im_mul = Image.open(sassed_dir / ripple_chip["multichannel_path"])

    fig = plt.figure(figsize=(15.5, 6.8), dpi=160)
    gs = gridspec.GridSpec(2, 8, height_ratios=[1.15, 0.95], hspace=0.36, wspace=0.22)

    # Top row: 3 preprocessing representations + 3D-RoPE habitat probability bar chart
    for idx_p, (im_p, ttl) in enumerate(
        [
            (im_lin, "1. Raw Linear |z|\n(Rayleigh Speckle Tail)"),
            (im_log, "2. Calibrated `log_dB`\n(20 log10|z|, [-22,+12] dB)"),
            (im_mul, "3. 3-Ch Physics Stack\n[log_dB, Despeckled, Sobel]"),
        ]
    ):
        ax = fig.add_subplot(gs[0, idx_p * 2 : idx_p * 2 + 2])
        ax.imshow(im_p, cmap="gray" if idx_p < 2 else None)
        ax.set_title(ttl, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    ax_prob = fig.add_subplot(gs[0, 6:8])
    c_probs = rep["detections"][0]["class_probabilities"]
    items = sorted(c_probs.items(), key=lambda kv: kv[1], reverse=True)[:5]
    lbls = [k.replace("_", " ") for k, _ in items][::-1]
    vals = [float(v) for _, v in items][::-1]
    ax_prob.barh(range(len(vals)), vals, color=["#cbd5e1"] * (len(vals) - 1) + ["#2563eb"], height=0.58)
    ax_prob.set_yticks([])
    ax_prob.set_xlim(0, 0.85)
    ax_prob.set_title("8-Look 3D-RoPE Scores\n(GT: fine sand ripples)", fontsize=9.2, fontweight="bold")
    ax_prob.tick_params(axis="x", labelsize=8)
    for i_v, (lbl_txt, v) in enumerate(zip(lbls, vals)):
        ax_prob.text(0.02, i_v, f"{lbl_txt} ({v:.2f})", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")

    # Bottom row: All 8 azimuth Doppler sub-aperture squint looks
    squint_angles = np.linspace(-7.5, +7.5, 8)
    for k_idx, (frame_im, ang) in enumerate(zip(looks, squint_angles)):
        ax = fig.add_subplot(gs[1, k_idx])
        ax.imshow(frame_im, cmap="gray")
        ax.set_title(f"Look {k_idx + 1}\n({ang:+.1f} deg)", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "NSWC `SASSED` Complex-Valued (`complex64`) SAS Preprocessing & 8-Look Azimuth k-Space Sub-Aperture Video Sequence",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    out_p = fig_dir / "visual_example_4_sassed_subaperture_kspace.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def main() -> None:
    fig_dir = EXP_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    backend = ClipstralBackend(image_size=168, offline=True)
    print(f"[Visuals] Loaded offline Clipstral from {backend.source_desc} in {backend.load_seconds}s")

    p1 = make_example_1_swath(backend, fig_dir)
    print(f"[Visuals] Saved -> {p1}")
    p2 = make_example_2_prompt_physics(backend, fig_dir)
    print(f"[Visuals] Saved -> {p2}")
    p3 = make_example_3_sctd_wrecks(backend, fig_dir)
    print(f"[Visuals] Saved -> {p3}")
    p4 = make_example_4_sassed_subaperture(backend, fig_dir)
    print(f"[Visuals] Saved -> {p4}")


if __name__ == "__main__":
    main()
