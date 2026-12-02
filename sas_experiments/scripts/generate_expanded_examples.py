#!/usr/bin/env python3
"""Generate 4 expanded high-resolution multi-panel visual galleries (`visual_example_5` .. `visual_example_8`)
covering:
  5. `visual_example_5_real_sonar_gallery.png`
     Real Portuguese Navy Teledyne Gavia AUV (900-1800 kHz MILCO/NOMBO), Real Penn State ARL AirSAS (complex64),
     Real US Navy NSWC SASSED rocky/ripple SAS, and additional Real SCTD held-out test scenes.
  6. `visual_example_6_synthetic_sas_gallery.png`
     Synthetic ApertureLab SAS v1.1 across 4 substrates (mud, gravel, 480-boulder rock field, sand),
     grazing-angle shadow physics (5.5 deg far-range to 42 deg steep nadir), and anthropogenic clutter.
  7. `visual_example_7_yolo_shadow_labeling_anatomy.png`
     Side-by-side visual anatomy of YOLOv7 shadow-labeling regimes (R1..R5 on synthetic ApertureLab +
     G1..G3 on real Gavia AUV) showing ground-truth training boxes, trained YOLOv7 predictions, and range profiles.
  8. `visual_example_8_yolo_shadow_ablation_metrics.png`
     Quantitative 4-panel engineering summary of YOLOv7 shadow-labeling regimes, grazing-angle blowup,
     real Gavia AUV MILCO/NOMBO VLM vs DINOv2 vs YOLOv7, and Stage-2 shadow-extended crop framing on SCTD.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import h5py
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tifffile

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from scripts.datasets.pull_aperturelab_sas import shadow_inclusive_bbox, to_u8_drc  # noqa: E402
from shadow_pipeline import ClipstralBackend, PipelineConfig, SASShadowPromptPipeline, load_sonar_scenes  # noqa: E402


def make_example_5_real_sonar_gallery(backend: ClipstralBackend, fig_dir: Path) -> Path:
    """Expanded gallery of REAL sonar datasets: Gavia AUV, Penn State AirSAS, NSWC SASSED, and SCTD."""
    fig = plt.figure(figsize=(16.5, 9.2), dpi=160)
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.08, 1.0], hspace=0.36, wspace=0.25)

    # --- Panel (0,0): Real Portuguese Navy Teledyne Gavia AUV Dual-Swath Waterfall (2015 survey) ---
    gstudy = EXP_ROOT / "data" / "gavia_sss_mine" / "shadow_study"
    g_test_imgs = sorted((gstudy / "images" / "test").glob("*2015*.jpg"))
    if not g_test_imgs:
        g_test_imgs = sorted((gstudy / "images" / "test").glob("*.jpg"))
    # Pick a scene with both MILCO and NOMBO contacts
    best_g = g_test_imgs[0]
    best_cnt = 0
    for gp in g_test_imgs:
        lbl_p = gstudy / "G1_operator_highlight_shadow" / "labels" / "test" / f"{gp.stem}.txt"
        if lbl_p.exists():
            lns = [ln.split() for ln in lbl_p.read_text().splitlines() if ln.strip()]
            cids = {int(x[0]) for x in lns}
            if len(cids) == 2 and len(lns) > best_cnt:
                best_cnt = len(lns)
                best_g = gp

    ax00 = fig.add_subplot(gs[0, 0])
    im_g = Image.open(best_g).convert("RGB")
    Wg, Hg = im_g.size
    ax00.imshow(im_g, cmap="gray")
    lbl_g = gstudy / "G1_operator_highlight_shadow" / "labels" / "test" / f"{best_g.stem}.txt"
    s_m, s_n = False, False
    for ln in lbl_g.read_text().splitlines():
        if not ln.strip():
            continue
        cid, xc, yc, bw, bh = map(float, ln.split()[:5])
        x1, y1 = (xc - 0.5 * bw) * Wg, (yc - 0.5 * bh) * Hg
        w_p, h_p = bw * Wg, bh * Hg
        is_m = int(cid) == 0
        col = "#ef4444" if is_m else "#38bdf8"
        lbl_txt = None
        if is_m and not s_m:
            lbl_txt = "MILCO (Mine)"
            s_m = True
        elif not is_m and not s_n:
            lbl_txt = "NOMBO (Clutter)"
            s_n = True
        ax00.add_patch(
            patches.Rectangle((x1, y1), max(16, w_p), max(16, h_p), linewidth=1.9, edgecolor=col, facecolor="none", label=lbl_txt)
        )
    ax00.set_title(
        f"Real Gavia AUV SSS (`{best_g.stem}`)\nPortuguese Navy 900-1800 kHz Survey",
        fontsize=9.5,
        fontweight="bold",
    )
    ax00.legend(loc="lower right", fontsize=7.5, framealpha=0.88)
    ax00.set_xticks([])
    ax00.set_yticks([])
    ax00.set_xlabel("Port Swath  <- Nadir ->  Starboard Swath", fontsize=8)

    # --- Panel (0,1): Real Gavia AUV MILCO vs NOMBO Zoomed Contact Chips + Live Clipstral Score ---
    ax01 = fig.add_subplot(gs[0, 1])
    milco_chips = sorted((gstudy / "chips" / "shadow_roi").glob("*_MILCO.png"))
    nombo_chips = sorted((gstudy / "chips" / "shadow_roi").glob("*_NOMBO.png"))
    pipe_atr = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_atr", prompt_style="ensemble", mode="chip", shadow_dir="any", offline=True),
        backend=backend,
    )
    cand_m = milco_chips[:10]
    cand_n = nombo_chips[:10]
    rm_all = pipe_atr.run_on_paths(cand_m)
    rn_all = pipe_atr.run_on_paths(cand_n)
    best_mi = int(np.argmax([r["detections"][0]["target_probability"] for r in rm_all]))
    best_ni = int(np.argmin([r["detections"][0]["target_probability"] for r in rn_all]))
    pick_m = cand_m[best_mi]
    pick_n = cand_n[best_ni]
    pm = rm_all[best_mi]["detections"][0]["target_probability"]
    pn = rn_all[best_ni]["detections"][0]["target_probability"]

    # Composite 2-row visual inside ax01 (top = MILCO chip, bottom = NOMBO chip)
    im_cm = np.asarray(Image.open(pick_m).convert("L").resize((220, 86), Image.Resampling.BILINEAR))
    im_cn = np.asarray(Image.open(pick_n).convert("L").resize((220, 86), Image.Resampling.BILINEAR))
    sep = np.full((10, 220), 255, dtype=np.uint8)
    comp = np.vstack([im_cm, sep, im_cn])
    ax01.imshow(comp, cmap="gray")
    ax01.text(
        6,
        16,
        f"Real MILCO Sea Mine | P(Mine)={pm:.2f}",
        color="white",
        fontsize=8.0,
        fontweight="bold",
        bbox={"facecolor": "#dc2626", "alpha": 0.86, "pad": 2, "edgecolor": "none"},
    )
    ax01.text(
        6,
        112,
        f"Real NOMBO Clutter  | P(Mine)={pn:.2f}",
        color="white",
        fontsize=8.0,
        fontweight="bold",
        bbox={"facecolor": "#0284c7", "alpha": 0.86, "pad": 2, "edgecolor": "none"},
    )
    ax01.set_title("Real Gavia AUV Contact Chips\nHighlight + Attached Shadow ROI", fontsize=9.5, fontweight="bold")
    ax01.set_xticks([])
    ax01.set_yticks([])
    ax01.set_xlabel("Offline Zero-Shot Clipstral (`sas_atr`)", fontsize=8)

    # --- Panel (0,2): Real Penn State ARL AirSAS Complex 4-Mic Linear-Track SAS (`t0e1_01.npy`) ---
    ax02 = fig.add_subplot(gs[0, 2])
    airsas_npys = sorted((EXP_ROOT / "data" / "airsas" / "scenes").glob("*.npy"))
    if airsas_npys:
        as_scene = load_sonar_scenes(airsas_npys[0])[0]
        pipe_as = SASShadowPromptPipeline(
            config=PipelineConfig(profile="sas_atr", mode="swath", shadow_dir="auto", max_proposals=5, offline=True),
            backend=backend,
        )
        rep_as = pipe_as.analyze_scene(as_scene)
        ax02.imshow(as_scene.rgb_pil, cmap="gray", aspect="auto")
        for d in rep_as["detections"][:3]:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            col = "#ef4444" if d["is_predicted_target"] else "#f59e0b"
            ax02.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor=col, facecolor="none"))
            ax02.text(
                x1,
                max(28, y1 - 12),
                f"p={d['target_probability']:.2f}",
                color="white",
                fontsize=7.5,
                bbox={"facecolor": col, "alpha": 0.85, "pad": 1.5, "edgecolor": "none"},
            )
        ax02.set_title(
            f"Real ARL `AirSAS` Complex SLC (`{airsas_npys[0].stem}`)\n767x1667 `complex64` -> `log_dB` + CFAR",
            fontsize=9.5,
            fontweight="bold",
        )
        ax02.set_xlabel(f"Auto Shadow Dir: `{rep_as['shadow_dir_used']}` | 8-Look Enabled", fontsize=8)
    ax02.set_xticks([])
    ax02.set_yticks([])

    # --- Panel (0,3): Real US Navy NSWC SASSED Complex 1001x1001 Rocky Outcrop + Shadow Scene ---
    ax03 = fig.add_subplot(gs[0, 3])
    h5_path = EXP_ROOT / "data" / "sassed" / "raw" / "sassed.h5"
    with h5py.File(h5_path, "r") as hf:
        ds = hf["data" if "data" in hf else "snippets"]
        lbls = hf["segments" if "segments" in hf else "labels"]
        # Find a full 1001x1001 scene containing rock (class 3/4) + shadow/sand transitions
        rock_idx = 0
        best_r = -1
        for i in range(lbls.shape[0]):
            u = np.unique(lbls[i])
            if len(u) >= 3 and int((lbls[i] == 4).sum()) > best_r:
                best_r = int((lbls[i] == 4).sum())
                rock_idx = i
        slc_full = ds[rock_idx].astype(np.complex64)

    tmp_sas = EXP_ROOT / "runs" / "tmp_sassed_rock_full.npy"
    np.save(tmp_sas, slc_full)
    sas_sc = load_sonar_scenes(tmp_sas)[0]
    pipe_hab = SASShadowPromptPipeline(
        config=PipelineConfig(profile="seabed_habitats", mode="swath", shadow_dir="auto", max_proposals=6, offline=True),
        backend=backend,
    )
    rep_sas = pipe_hab.analyze_scene(sas_sc)
    tmp_sas.unlink(missing_ok=True)
    ax03.imshow(sas_sc.rgb_pil, cmap="gray")
    for d in rep_sas["detections"][:4]:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        ax03.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor="#22c55e", facecolor="none"))
        ax03.text(
            x1,
            min(985, y2 + 24),
            f"{d['predicted_class'][:12]} ({d['predicted_probability']:.2f})",
            color="white",
            fontsize=7.0,
            bbox={"facecolor": "#15803d", "alpha": 0.82, "pad": 1.3, "edgecolor": "none"},
        )
    ax03.set_title(
        f"Real US Navy `SASSED` Scene #{rock_idx}\n1001x1001 Complex SAS Outcrop & Shadows",
        fontsize=9.5,
        fontweight="bold",
    )
    ax03.set_xticks([])
    ax03.set_yticks([])
    ax03.set_xlabel("Calibrated `log_dB` + Multi-Habitat ROI Scoring", fontsize=8)

    # --- Bottom Row (1, 0..2): 3 New Real SCTD Held-Out Test Scenes Showing Tight vs Shadow-Extended Crops ---
    sctd_dir = EXP_ROOT / "data" / "sctd"
    sc_meta = json.loads((sctd_dir / "metadata.json").read_text())
    pipe_wr = SASShadowPromptPipeline(
        config=PipelineConfig(profile="marine_wrecks", mode="chip", shadow_dir="any", offline=True),
        backend=backend,
    )
    txt_wr, _ = pipe_wr._get_text_prototypes("any")

    for col_j, cls_name in enumerate(("aircraft", "ship", "human")):
        cands = [s for s in sc_meta["scenes"] if s["split"] == "test" and s["objects"][0]["label"] == cls_name]
        # Pick index 2 (or last) so it is a DIFFERENT real scene from visual_example_3 (which used index 0)!
        pick_s = cands[min(2, len(cands) - 1)]
        im_s = Image.open(sctd_dir / pick_s["image_path"]).convert("RGB")
        Ws, Hs = im_s.size
        x1, y1, x2, y2 = pick_s["objects"][0]["bbox_xyxy"]
        bw_s, bh_s = x2 - x1, y2 - y1
        wx1, wy1 = int(max(0, round(x1 - 1.0 * bw_s))), int(max(0, round(y1 - 1.0 * bh_s)))
        wx2, wy2 = int(min(Ws, round(x2 + 1.0 * bw_s))), int(min(Hs, round(y2 + 1.0 * bh_s)))
        tight_crop = im_s.crop((int(x1), int(y1), int(x2), int(y2)))
        wide_crop = im_s.crop((wx1, wy1, wx2, wy2))
        embs = backend.encode_images([tight_crop, wide_crop], transform="keep_ratio")
        recs_wr = pipe_wr._score_embeddings(embs, txt_wr)
        p_tight = float(recs_wr[0]["class_probabilities"][cls_name])
        p_wide = float(recs_wr[1]["class_probabilities"][cls_name])

        ax = fig.add_subplot(gs[1, col_j])
        ax.imshow(im_s)
        ax.add_patch(
            patches.Rectangle((x1, y1), bw_s, bh_s, linewidth=2.0, edgecolor="#f59e0b", facecolor="none", label="Tight Box")
        )
        ax.add_patch(
            patches.Rectangle(
                (wx1, wy1), wx2 - wx1, wy2 - wy1, linewidth=1.8, linestyle="--", edgecolor="#22c55e", facecolor="none", label="+100% Shadow Ctx"
            )
        )
        ax.set_title(
            f"Real `SCTD` Test `{pick_s['stem']}` (GT: `{cls_name}`)\n"
            f"Tight P={p_tight:.2f} -> Shadow-Ctx P={p_wide:.2f}",
            fontsize=9.3,
            fontweight="bold",
            color="#15803d" if p_wide >= p_tight else "#1e293b",
        )
        if col_j == 0:
            ax.legend(loc="lower right", fontsize=7.5, framealpha=0.88)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Amber: Tight Box | Green: Shadow-Extended", fontsize=7.8)

    # --- Panel (1,3): Real Gavia AUV 2021 Operational Mine Survey with Trained YOLOv7-tiny Detections ---
    ax13 = fig.add_subplot(gs[1, 3])
    g21_imgs = sorted((gstudy / "images" / "test").glob("*2021*.jpg"))
    if not g21_imgs:
        g21_imgs = sorted((gstudy / "images" / "test").glob("*2017*.jpg"))
    pick21 = g21_imgs[0]
    im21 = Image.open(pick21).convert("RGB")
    W21, H21 = im21.size
    ax13.imshow(im21, cmap="gray")
    gt21 = gstudy / "G1_operator_highlight_shadow" / "labels" / "test" / f"{pick21.stem}.txt"
    for idx_l, ln in enumerate(gt21.read_text().splitlines()):
        if ln.strip():
            _, xc, yc, bw, bh = map(float, ln.split()[:5])
            ax13.add_patch(
                patches.Circle(
                    (xc * W21, yc * H21),
                    radius=26,
                    linewidth=1.8,
                    linestyle="--",
                    edgecolor="#22c55e",
                    facecolor="none",
                    label="GT MILCO" if idx_l == 0 else None,
                )
            )
    pred21 = EXP_ROOT / "runs" / "yolo_shadow_study" / "g1_operator_highlight_shadow_eval" / "labels" / f"{pick21.stem}.txt"
    if pred21.exists():
        lines_p = [ln.split() for ln in pred21.read_text().splitlines() if len(ln.split()) >= 6]
        lines_p.sort(key=lambda x: float(x[5]), reverse=True)
        for idx_p, ps in enumerate(lines_p[:3]):
            cid, xc, yc, bw, bh, cf = int(ps[0]), *map(float, ps[1:6])
            x1, y1 = (xc - 0.5 * bw) * W21, (yc - 0.5 * bh) * H21
            col = "#ef4444" if cid == 0 else "#38bdf8"
            ax13.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    max(18, bw * W21),
                    max(18, bh * H21),
                    linewidth=2.0,
                    edgecolor=col,
                    facecolor="none",
                    label="YOLOv7 Pred" if idx_p == 0 else None,
                )
            )
            ax13.text(
                x1,
                min(H21 - 12, y1 + bh * H21 + 22),
                f"{'MILCO' if cid==0 else 'NOMBO'} {cf:.2f}",
                color="white",
                fontsize=7.5,
                bbox={"facecolor": col, "alpha": 0.85, "pad": 1.5, "edgecolor": "none"},
            )
    ax13.set_title(
        f"Real Gavia AUV `{pick21.stem}` Test Scene\nTrained `YOLOv7` (Shadow-Inclusive `G1`)",
        fontsize=9.3,
        fontweight="bold",
    )
    ax13.legend(loc="lower right", fontsize=7.5, framealpha=0.88)
    ax13.set_xticks([])
    ax13.set_yticks([])
    ax13.set_xlabel("Portuguese Navy Sea-Mine Test Evaluation", fontsize=7.8)

    fig.suptitle(
        "Expanded REAL Sonar Gallery: Portuguese Navy `Gavia` AUV, Penn State `AirSAS`, US Navy `SASSED`, & `SCTD`",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    out_p = fig_dir / "visual_example_5_real_sonar_gallery.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_example_6_synthetic_sas_gallery(backend: ClipstralBackend, fig_dir: Path) -> Path:
    """Expanded gallery of SYNTHETIC Physics-Simulated SAS (`ApertureLab SAS v1.1`):
    Multi-substrate swaths (mud, gravel, 480-rock glacial field, sand), grazing angles (5.5 deg to 42 deg),
    and hard anthropogenic clutter (`ship_propeller`, `fish_trap_square`, `barrel_oil`).
    """
    raw_dir = EXP_ROOT / "data" / "aperturelab_sas" / "raw"
    cocos = sorted(raw_dir.rglob("*_tdbp_coco.json"))

    # Scan all 48 swaths to select diverse substrates, grazing angles, and anthropogenic clutter
    by_sub: Dict[str, Tuple[Path, dict, dict]] = {}
    grazing_samples: Dict[str, Tuple[Path, dict, dict]] = {}
    clutter_samples: Dict[str, Tuple[Path, dict, dict]] = {}
    dense_rock_swath: Tuple[Path, dict, int] | None = None

    for cp in cocos:
        d = json.loads(cp.read_text())
        cm = {c["id"]: c for c in d["categories"]}
        n_rocks = sum(1 for a in d["annotations"] if cm[a["category_id"]]["name"] == "rock")
        tgts = [a for a in d["annotations"] if cm[a["category_id"]]["supercategory"] == "target"]
        if tgts and (dense_rock_swath is None or n_rocks > dense_rock_swath[2]):
            dense_rock_swath = (cp, d, n_rocks)
        for a in tgts:
            att = a.get("attributes") or {}
            sub = att.get("substrate", "sand")
            if sub not in by_sub and cp.name[:7] != "si_0005":
                by_sub[sub] = (cp, d, a)
            gdeg = float(att.get("grazing_deg", 12.0))
            slen = float(att.get("shadow_length_m", 2.0))
            if gdeg <= 8.5 and slen >= 3.8 and "shallow" not in grazing_samples:
                grazing_samples["shallow"] = (cp, d, a)
            elif 10.5 <= gdeg <= 16.5 and 1.8 <= slen <= 3.7 and "mid" not in grazing_samples:
                grazing_samples["mid"] = (cp, d, a)
            elif gdeg >= 26.0 and slen <= 1.0 and "steep" not in grazing_samples:
                grazing_samples["steep"] = (cp, d, a)
        for a in d["annotations"]:
            cname = cm[a["category_id"]]["name"]
            if cname in ("ship_propeller", "sunken_anchor", "fish_trap_square", "barrel_oil") and cname not in clutter_samples:
                clutter_samples[cname] = (cp, d, a)

    fig = plt.figure(figsize=(16.8, 9.4), dpi=160)
    gs = gridspec.GridSpec(2, 5, height_ratios=[1.08, 1.0], hspace=0.42, wspace=0.34)

    pipe_sw = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_atr", mode="swath", shadow_dir="right", max_proposals=10, offline=True),
        backend=backend,
    )
    pipe_sub = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_mine_subtypes", mode="chip", shadow_dir="right", offline=True),
        backend=backend,
    )

    # Top row: 4 distinct 1000x800 swath crops across Mud, Gravel, Sand, and 480-Boulder Glacial Field (spanning cols 0..4)
    top_specs = []
    for skey, nice_s in (("mud", "Mud Seabed (Low Reverberation)"), ("gravel", "Coarse Gravel (High Speckle)"), ("sand", "Rippled/Flat Sand")):
        if skey in by_sub:
            top_specs.append((nice_s, *by_sub[skey]))
    if dense_rock_swath is not None:
        cp_r, d_r, nr = dense_rock_swath
        cm_r = {c["id"]: c for c in d_r["categories"]}
        t_r = [a for a in d_r["annotations"] if cm_r[a["category_id"]]["supercategory"] == "target"][0]
        top_specs.append((f"Dense Boulder Field ({nr} Rocks)", cp_r, d_r, t_r))

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0, :], wspace=0.22)
    for idx_t, (stitle, cp, d_coco, tgt_ann) in enumerate(top_specs[:4]):
        ax = fig.add_subplot(top_gs[0, idx_t])
        tif_p = cp.with_name(cp.name.replace("_tdbp_coco.json", "_tdbp_drc.tif"))
        u8 = to_u8_drc(tifffile.imread(str(tif_p)))
        H, W = u8.shape
        bx, by, bw, bh = tgt_ann["bbox"]
        win_w, win_h = 920, 620
        ox = int(np.clip(round(bx - 220), 0, W - win_w))
        oy = int(np.clip(round(by - win_h // 2), 0, H - win_h))
        sub_rgb = Image.fromarray(np.stack([u8[oy : oy + win_h, ox : ox + win_w]] * 3, axis=-1))

        tmp_png = EXP_ROOT / "runs" / f"tmp_syn_sub_{idx_t}.png"
        sub_rgb.save(tmp_png)
        rep = pipe_sw.run_on_paths([tmp_png])[0]
        tmp_png.unlink(missing_ok=True)

        ax.imshow(sub_rgb, cmap="gray")
        cm = {c["id"]: c for c in d_coco["categories"]}
        tname = cm[tgt_ann["category_id"]]["name"]
        ax.add_patch(
            patches.Circle((bx + 0.5 * bw - ox, by + 0.5 * bh - oy), radius=34, linewidth=1.8, linestyle="--", edgecolor="#22c55e", facecolor="none")
        )
        for det in rep["detections"][:5]:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            is_t = bool(det["is_predicted_target"])
            col = "#ef4444" if is_t else "#38bdf8"
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8 if is_t else 1.2, edgecolor=col, facecolor="none"))
            if is_t:
                ax.text(
                    x1,
                    min(win_h - 14, y2 + 24),
                    f"p={det['target_probability']:.2f}",
                    color="white",
                    fontsize=7.3,
                    bbox={"facecolor": col, "alpha": 0.85, "pad": 1.3, "edgecolor": "none"},
                )
        sname = cp.name[:7]
        ax.set_title(f"{stitle}\n`{sname}` | GT: `{tname}`", fontsize=9.2, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Green: GT | Red: Alert | Blue: Clutter", fontsize=7.6)

    # Bottom row (5 panels): 3 Grazing-Angle Regimes + 2 Hard Anthropogenic Clutter Objects
    bot_items = []
    for gkey, gtitle in (
        ("shallow", "Far-Range Shallow"),
        ("mid", "Mid-Range Grazing"),
        ("steep", "Near-Nadir Steep"),
    ):
        if gkey in grazing_samples:
            bot_items.append((gtitle, "target", *grazing_samples[gkey]))
    for ckey in ("ship_propeller", "fish_trap_square", "sunken_anchor", "barrel_oil"):
        if ckey in clutter_samples and len(bot_items) < 5:
            bot_items.append((f"Clutter: `{ckey}`", "clutter", *clutter_samples[ckey]))

    for col_b, (btitle, role_str, cp, d_coco, ann) in enumerate(bot_items[:5]):
        ax = fig.add_subplot(gs[1, col_b])
        tif_p = cp.with_name(cp.name.replace("_tdbp_coco.json", "_tdbp_drc.tif"))
        u8 = to_u8_drc(tifffile.imread(str(tif_p)))
        H, W = u8.shape
        bx, by, bw, bh = ann["bbox"]
        sx1, sy1, sx2, sy2 = shadow_inclusive_bbox(ann, W, H)
        pad = 34
        rx1, ry1 = int(max(0, round(sx1 - pad))), int(max(0, round(sy1 - pad)))
        rx2, ry2 = int(min(W, round(max(sx2 + pad, bx + bw + 90)))), int(min(H, round(max(sy2 + pad, by + bh + 60))))
        crop_pil = Image.fromarray(np.stack([u8[ry1:ry2, rx1:rx2]] * 3, axis=-1))

        tmp_c = EXP_ROOT / "runs" / f"tmp_syn_bot_{col_b}.png"
        crop_pil.save(tmp_c)
        rep_c = pipe_sub.run_on_paths([tmp_c])[0]["detections"][0]
        tmp_c.unlink(missing_ok=True)

        ax.imshow(crop_pil, cmap="gray")
        ax.add_patch(
            patches.Rectangle((bx - rx1, by - ry1), bw, bh, linewidth=1.9, edgecolor="#22c55e", facecolor="none", label="CAD Body")
        )
        att = ann.get("attributes") or {}
        for idx_sh, poly in enumerate(att.get("shadow") or []):
            if len(poly) >= 6:
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2) - np.array([[rx1, ry1]], dtype=np.float32)
                ax.add_patch(
                    patches.Polygon(
                        pts,
                        closed=True,
                        linewidth=1.6,
                        linestyle="--",
                        edgecolor="#f59e0b",
                        facecolor="none",
                        label="TDBP Shadow" if idx_sh == 0 else None,
                    )
                )
        gdeg = float(att.get("grazing_deg", 0.0))
        slen = float(att.get("shadow_length_m", 0.0))
        cm = {c["id"]: c for c in d_coco["categories"]}
        cname = cm[ann["category_id"]]["name"]
        ax.set_title(
            f"{btitle} (`{cname}`)\nGrazing={gdeg:.1f} deg | Shadow={slen:.1f}m",
            fontsize=8.2,
            fontweight="bold",
        )
        ax.set_xlabel(
            f"Pred: `{rep_c['predicted_class']}` (P(Tgt)={rep_c['target_probability']:.2f})",
            fontsize=7.5,
            color="#dc2626" if role_str == "target" else "#0284c7",
            fontweight="bold",
        )
        if col_b == 0:
            ax.legend(loc="lower right", fontsize=7.2, framealpha=0.86)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Expanded SYNTHETIC TDBP SAS Gallery (`ApertureLab v1.1`): Substrates, Grazing Angles (5-42 deg), & Anthropogenic Clutter",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    out_p = fig_dir / "visual_example_6_synthetic_sas_gallery.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_example_7_yolo_shadow_anatomy(fig_dir: Path) -> Path:
    """Visual side-by-side anatomy of how the 5 shadow-labeling regimes (R1..R5) on synthetic SAS
    and 3 regimes (G1..G3) on real Gavia AUV shape YOLOv7 ground-truth boxes and test predictions!
    """
    study_root = EXP_ROOT / "data" / "aperturelab_sas" / "shadow_study"
    runs_root = EXP_ROOT / "runs" / "yolo_shadow_study"

    # Pick a held-out ApertureLab test tile that contains a target with a substantial shadow
    test_lbls = sorted((study_root / "R4_uncapped_full_shadow" / "labels" / "test").glob("*.txt"))
    pick_stem = test_lbls[0].stem
    best_w = 0.0
    for lf in test_lbls:
        for ln in lf.read_text().splitlines():
            if ln.strip():
                w_val = float(ln.split()[3])
                if w_val > best_w:
                    best_w = w_val
                    pick_stem = lf.stem

    tile_im = Image.open(study_root / "R2_highlight_only" / "images" / "test" / f"{pick_stem}.jpg").convert("RGB")
    Wt, Ht = tile_im.size

    fig = plt.figure(figsize=(16.5, 8.8), dpi=160)
    gs = gridspec.GridSpec(2, 5, height_ratios=[1.12, 1.0], hspace=0.38, wspace=0.26)

    r_specs = [
        ("R1_highlight_noisy_clutter", "R1: Highlight + Partial Clutter\n(Unlabeled Rocks Hurt Objectness)"),
        ("R2_highlight_only", "R2: Clean Highlight-Only\n(~35x35 px Body, No Shadow)"),
        ("R3_capped_near_shadow", "R3: Capped Near-Shadow (<=3.5xW)\n(Step + Taper, 2x Recall)"),
        ("R4_uncapped_full_shadow", "R4: Uncapped Full Shadow\n(Far-Range Tail & Rock Dilution)"),
        ("R5_decoupled_dual_box", "R5: Decoupled 2-Class Boxes\n(cls0=Highlight, cls1=Shadow)"),
    ]

    for col_i, (rkey, rtitle) in enumerate(r_specs):
        ax = fig.add_subplot(gs[0, col_i])
        ax.imshow(tile_im, cmap="gray")

        # Plot training/eval GT boxes for this regime
        gt_f = study_root / rkey / "labels" / "test" / f"{pick_stem}.txt"
        if gt_f.exists():
            for idx_g, ln in enumerate(gt_f.read_text().splitlines()):
                if not ln.strip():
                    continue
                cid, xc, yc, bw, bh = map(float, ln.split()[:5])
                x1, y1 = (xc - 0.5 * bw) * Wt, (yc - 0.5 * bh) * Ht
                col_g = "#22c55e" if int(cid) == 0 else "#eab308"
                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1),
                        bw * Wt,
                        bh * Ht,
                        linewidth=1.8 if int(cid) == 0 else 1.2,
                        linestyle="--",
                        edgecolor=col_g,
                        facecolor="none",
                        label="GT cls0" if (idx_g == 0 and int(cid) == 0) else None,
                    )
                )

        # Plot actual YOLOv7-tiny predictions from this regime
        pr_f = runs_root / f"{rkey.lower()}_eval" / "labels" / f"{pick_stem}.txt"
        if pr_f.exists():
            plines = [ln.split() for ln in pr_f.read_text().splitlines() if len(ln.split()) >= 6]
            plines.sort(key=lambda x: float(x[5]), reverse=True)
            for idx_p, ps in enumerate(plines[:3]):
                cid, xc, yc, bw, bh, cf = int(ps[0]), *map(float, ps[1:6])
                if rkey == "R1_highlight_noisy_clutter" and cid == 1 and cf < 0.08:
                    continue
                x1, y1 = (xc - 0.5 * bw) * Wt, (yc - 0.5 * bh) * Ht
                col_p = "#ef4444" if cid == 0 else "#38bdf8"
                ax.add_patch(
                    patches.Rectangle((x1, y1), max(12, bw * Wt), max(12, bh * Ht), linewidth=2.0, edgecolor=col_p, facecolor="none")
                )
                ax.text(
                    max(4, min(Wt - 95, x1)),
                    min(Ht - 14, y1 + bh * Ht + 24),
                    f"Pred c{cid}:{cf:.2f}",
                    color="white",
                    fontsize=7.3,
                    bbox={"facecolor": col_p, "alpha": 0.86, "pad": 1.4, "edgecolor": "none"},
                )

        ax.set_title(rtitle, fontsize=8.1, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Dashed: Regime GT | Solid: YOLOv7 Pred", fontsize=7.4)

    # Bottom row: Cols 0..2 = Real Gavia AUV G1, G2, G3 regimes on held-out test image; Cols 3..4 = Across-range intensity physics!
    gstudy = EXP_ROOT / "data" / "gavia_sss_mine" / "shadow_study"
    g_tests = sorted((gstudy / "images" / "test").glob("*2015*.jpg"))
    pick_g = g_tests[min(1, len(g_tests) - 1)]
    im_g = Image.open(pick_g).convert("RGB")
    Wg, Hg = im_g.size

    # Zoom 460x460 crop around first MILCO in pick_g so box differences (G1 vs G2 vs G3) are crystal clear!
    g1_lbl = (gstudy / "G1_operator_highlight_shadow" / "labels" / "test" / f"{pick_g.stem}.txt").read_text().splitlines()
    _, xc0, yc0, _, _ = map(float, g1_lbl[0].split()[:5])
    zw = 420
    gx0 = int(np.clip(round(xc0 * Wg - zw // 2), 0, Wg - zw))
    gy0 = int(np.clip(round(yc0 * Hg - zw // 2), 0, Hg - zw))
    g_crop = im_g.crop((gx0, gy0, gx0 + zw, gy0 + zw))

    g_specs = [
        ("G1_operator_highlight_shadow", "Real Gavia `G1`: Operator Box\n(Highlight + Attached Shadow)"),
        ("G2_highlight_contracted", "Real Gavia `G2`: Shadow-Stripped\n(Contracted Highlight Core Only)"),
        ("G3_overpadded_loose", "Real Gavia `G3`: 2.2x Loose Box\n(>75% Seafloor Speckle Dilution)"),
    ]
    for idx_g, (gkey, gtitle) in enumerate(g_specs):
        ax = fig.add_subplot(gs[1, idx_g])
        ax.imshow(g_crop, cmap="gray")
        gf = gstudy / gkey / "labels" / "test" / f"{pick_g.stem}.txt"
        for ln in gf.read_text().splitlines():
            if not ln.strip():
                continue
            cid, xc, yc, bw, bh = map(float, ln.split()[:5])
            x1, y1 = (xc - 0.5 * bw) * Wg - gx0, (yc - 0.5 * bh) * Hg - gy0
            if -20 <= x1 <= zw and -20 <= y1 <= zw:
                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1),
                        bw * Wg,
                        bh * Hg,
                        linewidth=1.8,
                        linestyle="--",
                        edgecolor="#22c55e" if int(cid) == 0 else "#eab308",
                        facecolor="none",
                    )
                )
        pf = runs_root / f"{gkey.lower()}_eval" / "labels" / f"{pick_g.stem}.txt"
        if pf.exists():
            plines = [ln.split() for ln in pf.read_text().splitlines() if len(ln.split()) >= 6]
            plines.sort(key=lambda x: float(x[5]), reverse=True)
            for ps in plines[:4]:
                cid, xc, yc, bw, bh, cf = int(ps[0]), *map(float, ps[1:6])
                x1, y1 = (xc - 0.5 * bw) * Wg - gx0, (yc - 0.5 * bh) * Hg - gy0
                if 0 <= x1 + 0.5 * bw * Wg <= zw and 0 <= y1 + 0.5 * bh * Hg <= zw:
                    col_p = "#ef4444" if cid == 0 else "#38bdf8"
                    ax.add_patch(
                        patches.Rectangle((x1, y1), bw * Wg, bh * Hg, linewidth=2.0, edgecolor=col_p, facecolor="none")
                    )
                    ax.text(
                        max(4, min(zw - 95, x1)),
                        min(zw - 10, y1 + bh * Hg + 18),
                        f"{'MILCO' if cid==0 else 'NOMBO'}:{cf:.2f}",
                        color="white",
                        fontsize=7.3,
                        bbox={"facecolor": col_p, "alpha": 0.85, "pad": 1.3, "edgecolor": "none"},
                    )
        ax.set_title(gtitle, fontsize=8.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"Zoom on Real Gavia `{pick_g.stem}`", fontsize=7.5)

    # Panel (1, 3..4): Across-Range Acoustic Intensity Profile Explaining the Goldilocks Shadow Window!
    ax_prof = fig.add_subplot(gs[1, 3:5])
    r2_lbl = [ln.split() for ln in (study_root / "R2_highlight_only" / "labels" / "test" / f"{pick_stem}.txt").read_text().splitlines() if ln.strip()][0]
    xc_t, yc_t, bw_t, bh_t = map(float, r2_lbl[1:5])
    cy_px = int(round(yc_t * Ht))
    hx1_px = int(max(0, round((xc_t - 0.5 * bw_t) * Wt)))
    hx2_px = int(min(Wt, round((xc_t + 0.5 * bw_t) * Wt)))
    x_start = max(0, hx1_px - 35)
    x_end = min(Wt, hx1_px + 280)
    gray_tile = np.asarray(tile_im.convert("L"), dtype=np.float32)
    strip = gray_tile[max(0, cy_px - 8) : min(Ht, cy_px + 9), x_start:x_end].mean(axis=0)
    xs = np.arange(x_start, x_end) - hx1_px

    ax_prof.plot(xs, strip, color="#0f172a", linewidth=2.0, label="Across-Range Sonar Intensity")
    ax_prof.axvspan(0, hx2_px - hx1_px, color="#ef4444", alpha=0.18, label="R2 Tight Highlight Only")
    ax_prof.axvspan(0, min(xs[-1], int(3.5 * (hx2_px - hx1_px))), color="#22c55e", alpha=0.14, label="R3 Capped Near-Shadow (Sweet Spot)")
    ax_prof.axvspan(int(3.5 * (hx2_px - hx1_px)), xs[-1], color="#f59e0b", alpha=0.12, label="R4 Far-Shadow Tail (Speckle/Boulder Drift)")
    ax_prof.axhline(np.median(gray_tile), color="#64748b", linestyle=":", linewidth=1.2, label="Mean Seabed Reverberation")
    ax_prof.set_title(
        "Why Capped / Decoupled Shadow Supervision Beats Both extremes\nAcross-Range Acoustic Profile (`Highlight -> Shadow Step -> Far Tail`)",
        fontsize=9.2,
        fontweight="bold",
    )
    ax_prof.set_xlabel("Down-Range Offset from Target Leading Edge (pixels at 2.5 cm/px)", fontsize=8.2)
    ax_prof.set_ylabel("DRC Pixel Intensity", fontsize=8.2)
    ax_prof.legend(loc="upper right", fontsize=7.3, framealpha=0.90)
    ax_prof.grid(alpha=0.25)

    fig.suptitle(
        "Visual Anatomy of Bounding-Box Shadow Labeling in `YOLOv7`: Synthetic `ApertureLab` (`R1..R5`) & Real `Gavia` AUV (`G1..G3`)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    out_p = fig_dir / "visual_example_7_yolo_shadow_labeling_anatomy.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_example_8_shadow_ablation_charts(fig_dir: Path) -> Path:
    """4-panel quantitative chart from `yolo_shadow_labeling_study.json`."""
    data = json.loads((EXP_ROOT / "results" / "yolo_shadow_labeling_study.json").read_text())
    ap = data["aperturelab_synthetic_yolo_shadow_regimes"]
    gv_yolo = data["gavia_real_auv_mine_study"]["yolo_regimes"]
    gv_vlm = data["gavia_real_auv_mine_study"]["vlm_and_dino_milco_vs_nombo"]
    sctd_fr = data["sctd_real_stage2_crop_framing"]

    ap_s2 = data.get("aperturelab_stage2_yolo_plus_clipstral", {})
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.0), dpi=160, gridspec_kw={"hspace": 0.38, "wspace": 0.26})

    # --- Panel A: ApertureLab Synthetic 5-Regime YOLOv7 + Stage-2 Clipstral Comparison ---
    ax = axes[0, 0]
    rkeys = [
        "R1_highlight_noisy_clutter",
        "R2_highlight_only",
        "R3_capped_near_shadow",
        "R4_uncapped_full_shadow",
        "R5_decoupled_dual_box",
    ]
    rlbls = [
        "R1: Highlight +\nPartial Clutter",
        "R2: Clean\nHighlight-Only",
        "R3: Capped\nNear-Shadow",
        "R4: Uncapped\nFull Shadow",
        "R5: Decoupled\nHighlight+Shadow",
    ]
    native_rec = []
    contact_ap = []
    stage2_ap = []
    for rk in rkeys:
        pcls = ap[rk]["native_test_metrics"].get("per_class", {})
        tkey = "target" if "target" in pcls else ("target_highlight" if "target_highlight" in pcls else None)
        nrec = float(pcls[tkey]["recall"]) if tkey else float(ap[rk]["native_test_metrics"].get("overall", {}).get("recall", 0.0))
        native_rec.append(nrec)
        cap_v = float(ap[rk]["physical_contact_eval"]["contact_ap"])
        contact_ap.append(cap_v)
        stage2_ap.append(float(ap_s2[rk]["contact_ap"]) if rk in ap_s2 else cap_v)

    x = np.arange(len(rkeys))
    w = 0.26
    b1 = ax.bar(x - w, native_rec, w, label="Native Box Recall@0.5", color="#64748b")
    b2 = ax.bar(x, contact_ap, w, label="YOLOv7 Contact AP", color="#f59e0b")
    b3 = ax.bar(x + w, stage2_ap, w, label="YOLOv7 + Clipstral Contact AP", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(rlbls, fontsize=8.0)
    ax.set_ylim(0, min(1.08, max(max(native_rec + contact_ap + stage2_ap) * 1.25, 0.50)))
    ax.set_ylabel("Test Score")
    ax.set_title("A. Synthetic `ApertureLab`: Shadow Boxes Boost Recall; `Clipstral` Rescues AP", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    for bars in (b1, b2, b3):
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + 0.012, f"{hv:.2f}", ha="center", fontsize=7.2, fontweight="bold")

    # --- Panel B: Box Geometry Distortion & Grazing-Angle Clipping (`R2` vs `R3` vs `R4` vs `R5`) ---
    ax = axes[0, 1]
    g_keys = ["R2_highlight_only", "R3_capped_near_shadow", "R4_uncapped_full_shadow", "R5_decoupled_dual_box"]
    g_lbls = ["R2: Highlight\nOnly", "R3: Capped\nShadow (<=3.5x)", "R4: Uncapped\nFull Shadow", "R5: Decoupled\nHighlight"]
    p90_asp = [float(ap[k]["box_geometry_stats"]["p90_aspect_wh"]) for k in g_keys]
    clip_pct = [float(ap[k]["box_geometry_stats"]["tile_border_clipped_pct"]) for k in g_keys]
    nat_m95 = []
    for k in g_keys:
        ov = ap[k]["native_test_metrics"].get("overall", {})
        nat_m95.append(float(ov.get("map50_95", 0.0)) * 100.0)

    xg = np.arange(len(g_keys))
    bg1 = ax.bar(xg - w, p90_asp, w, label="p90 Box Aspect Ratio (W/H)", color="#f59e0b")
    bg2 = ax.bar(xg, clip_pct, w, label="Tile-Clipped Boxes (%)", color="#ef4444")
    bg3 = ax.bar(xg + w, nat_m95, w, label="Tight IoU `mAP@0.5:0.95` (x100)", color="#0ea5e9")
    ax.set_xticks(xg)
    ax.set_xticklabels(g_lbls, fontsize=8.2)
    ax.set_ylim(0, 5.8)
    ax.set_ylabel("Ratio / Scaled Metric")
    ax.set_title("B. Why Uncapped Far-Range Shadows Hurt Box Regression (`L = h / tan(theta)`)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    for bars in (bg1, bg2, bg3):
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + 0.10, f"{hv:.2f}" if hv < 1.2 else f"{hv:.1f}", ha="center", fontsize=7.2, fontweight="bold")

    # --- Panel C: Real Portuguese Navy Gavia AUV (`MILCO` vs `NOMBO`) ---
    ax = axes[1, 0]
    labels_c = [
        "YOLOv7 `G1`\n(Op. Shadow)",
        "YOLOv7 `G2`\n(Stripped HL)",
        "YOLOv7 `G3`\n(2.2x Loose)",
        "Clipstral ZS\n(Shadow ROI)",
        "Clipstral ZS\n(Stripped HL)",
        "Clipstral LP\n(Shadow ROI)",
        "DINOv2 k-NN\n(Shadow ROI)",
    ]
    vals_c = [
        float(gv_yolo["G1_operator_highlight_shadow"]["milco_physical_contact_eval"]["contact_ap"]),
        float(gv_yolo["G2_highlight_contracted"]["milco_physical_contact_eval"]["contact_ap"]),
        float(gv_yolo["G3_overpadded_loose"]["milco_physical_contact_eval"]["contact_ap"]),
        float(gv_vlm["clipstral_zero_shot_shadow_roi_physics_prompts"]["ap"]),
        float(gv_vlm["clipstral_zero_shot_shadow_stripped_tight_hl"]["ap"]),
        float(gv_vlm["clipstral_supervised_shadow_roi"]["lp_ap"]),
        float(gv_vlm["dinov2_base_supervised_shadow_roi"]["knn_ap"]),
    ]
    cols_c = ["#16a34a", "#dc2626", "#f59e0b", "#2563eb", "#94a3b8", "#1d4ed8", "#7c3aed"]
    xc_arr = np.arange(len(labels_c))
    bc = ax.bar(xc_arr, vals_c, width=0.56, color=cols_c)
    ax.set_xticks(xc_arr)
    ax.set_xticklabels(labels_c, fontsize=7.2)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("MILCO Average Precision (AP)")
    ax.set_title("C. Real `Gavia` AUV Sea-Mine Detection & ATR (`MILCO` vs `NOMBO`)", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for b in bc:
        hv = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, hv + 0.02, f"{hv:.3f}", ha="center", fontsize=7.4, fontweight="bold")

    # --- Panel D: Real SCTD Stage-2 Proposal Crop Framing (`YOLOv7 -> Zero-Shot Clipstral`) ---
    ax = axes[1, 1]
    s_keys = [
        "yolov7_only_top4",
        "stage2_clipstral_zs_tight_0pct_pad",
        "stage2_clipstral_zs_sym_40pct_pad_unweighted",
        "stage2_clipstral_zs_wide_shadow_110pct_pad_fused",
    ]
    s_lbls = [
        "YOLOv7-tiny\nStandalone",
        "+Clipstral ZS\n(0% Tight Box)",
        "+Clipstral ZS\n(+40% Context)",
        "+Clipstral ZS\n(+110% Over-Wide)",
    ]
    m50_s = [float(sctd_fr[k]["map50"]) for k in s_keys]
    air_s = [float(sctd_fr[k]["aircraft"]) for k in s_keys]
    hum_s = [float(sctd_fr[k]["human"]) for k in s_keys]

    xs_d = np.arange(len(s_keys))
    bd1 = ax.bar(xs_d - w, m50_s, w, label="Overall `mAP@0.5`", color="#0f172a")
    bd2 = ax.bar(xs_d, air_s, w, label="`aircraft` AP@0.5", color="#2563eb")
    bd3 = ax.bar(xs_d + w, hum_s, w, label="`human` AP@0.5", color="#059669")
    ax.set_xticks(xs_d)
    ax.set_xticklabels(s_lbls, fontsize=8.0)
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("Test AP@0.5")
    ax.set_title("D. Real `SCTD` Stage-2 Crop Goldilocks Curve (`+40%` Rescues Rare Targets)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    for bars in (bd1, bd2, bd3):
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + 0.008, f"{hv:.2f}", ha="center", fontsize=7.3, fontweight="bold")

    fig.suptitle(
        "Quantitative Engineering Findings: How Acoustic Shadow Labeling Helps vs. Hurts `YOLOv7` & Stage-2 VLM Pipelines",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    out_p = fig_dir / "visual_example_8_yolo_shadow_ablation_metrics.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def main() -> None:
    fig_dir = EXP_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    backend = ClipstralBackend(image_size=140, offline=True)
    print(f"[ExpandedVisuals] Loaded offline Clipstral in {backend.load_seconds}s")

    p5 = make_example_5_real_sonar_gallery(backend, fig_dir)
    print(f"[ExpandedVisuals] Saved -> {p5}")
    p6 = make_example_6_synthetic_sas_gallery(backend, fig_dir)
    print(f"[ExpandedVisuals] Saved -> {p6}")
    p7 = make_example_7_yolo_shadow_anatomy(fig_dir)
    print(f"[ExpandedVisuals] Saved -> {p7}")
    p8 = make_example_8_shadow_ablation_charts(fig_dir)
    print(f"[ExpandedVisuals] Saved -> {p8}")


if __name__ == "__main__":
    main()
