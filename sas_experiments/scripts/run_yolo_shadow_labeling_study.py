#!/usr/bin/env python3
"""Controlled empirical study of how bounding-box labeling conventions (especially acoustic shadows)
help or hurt YOLOv7 object detection and Two-Stage (YOLOv7 -> Clipstral / DINOv2) ATR across:

1. Synthetic Physics-Controlled SAS (`ApertureLab SAS v1.1`, 48 TDBP swaths, exact CAD highlight + shadow polygons):
   - R1_highlight_noisy_clutter : Tight highlight bbox + partial boulder clutter labels (objectness poisoning pitfall)
   - R2_highlight_only          : Clean target-only tight physical highlight footprint (~35x35 px, no shadow)
   - R3_capped_near_shadow      : Highlight + capped near-shadow (<= 3.5x object width, avoids far-range blowup)
   - R4_uncapped_full_shadow    : Full ray-traced union(highlight, shadow) (up to 599 px at shallow 5 deg grazing!)
   - R5_decoupled_dual_box      : Separate `target_highlight` (cls 0) + `target_shadow` (cls 1) multi-task supervision

2. Real Naval AUV Minehunting Sonar (`Teledyne Gavia AUV`, Portuguese Navy DMS-3 2015/2017/2021 surveys, 261 images):
   - G1_operator_highlight_shadow : Original naval operator boxes enclosing highlight + attached shadow (MILCO vs NOMBO)
   - G2_highlight_contracted      : Shadow-stripped boxes contracted onto the bright acoustic highlight core
   - G3_overpadded_loose          : Over-expanded 2.2x boxes (>75% background seafloor speckle dilution)
   - Plus Clipstral (Zero-Shot Shadow vs Naive Prompts, Linear Probe, k-NN) vs DINOv2-Base & Two-Stage Fusion!

3. Stage-2 Crop Framing Study on Real `SCTD` (`aircraft`, `human`, `ship`):
   - Compares tight YOLOv7 proposal crops vs. shadow-extended wide crops fed to offline Zero-Shot Clipstral.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
import tifffile
import torch
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from scripts.datasets.pull_aperturelab_sas import shadow_inclusive_bbox, to_u8_drc  # noqa: E402
from shadow_pipeline import ClipstralBackend, PipelineConfig, SASShadowPromptPipeline  # noqa: E402


def compute_contact_ap_and_froc(
    gt_by_tile: Dict[str, List[Tuple[float, float, float]]],
    preds_by_tile: Dict[str, List[Tuple[float, float, float]]],
    hit_radius_px: float = 36.0,
) -> Dict[str, object]:
    """Convention-invariant physical target localization metric!
    Evaluates predicted physical contact points `(px, py, score)` against true physical target centers
    `(gx, gy, shadow_len_m)` across all test tiles, regardless of how wide the shadow box was drawn.
    """
    all_tiles = sorted(gt_by_tile.keys())
    num_tiles = max(1, len(all_tiles))
    total_gt = sum(len(v) for v in gt_by_tile.values())
    if total_gt == 0:
        return {"contact_ap": 0.0, "recall_at_0_5_fpt": 0.0, "recall_at_1_0_fpt": 0.0}

    flat_preds: List[Tuple[float, str, float, float]] = []
    for t in all_tiles:
        for px, py, sc in preds_by_tile.get(t, []):
            flat_preds.append((sc, t, px, py))
    flat_preds.sort(key=lambda x: x[0], reverse=True)

    matched = {t: [False] * len(gt_by_tile[t]) for t in all_tiles}
    matched_by_regime = {"short_lt_2m": [0, 0], "mid_2_to_5m": [0, 0], "long_gt_5m": [0, 0]}
    for t, gts in gt_by_tile.items():
        for _, _, slen in gts:
            bucket = "short_lt_2m" if slen < 2.0 else ("mid_2_to_5m" if slen <= 5.0 else "long_gt_5m")
            matched_by_regime[bucket][1] += 1

    tps = []
    fps = []
    rec_05 = 0.0
    rec_10 = 0.0
    cum_tp = 0
    cum_fp = 0
    counted_regime = {t: [False] * len(gt_by_tile[t]) for t in all_tiles}

    for sc, t, px, py in flat_preds:
        gts = gt_by_tile[t]
        best_d = 1e9
        best_i = -1
        for idx, (gx, gy, _) in enumerate(gts):
            if matched[t][idx]:
                continue
            d = float(np.hypot(px - gx, py - gy))
            if d < best_d:
                best_d = d
                best_i = idx
        if best_i >= 0 and best_d <= hit_radius_px:
            matched[t][best_i] = True
            cum_tp += 1
            tps.append(1.0)
            fps.append(0.0)
            if cum_fp / num_tiles <= 1.0 and not counted_regime[t][best_i]:
                counted_regime[t][best_i] = True
                slen = gts[best_i][2]
                bucket = "short_lt_2m" if slen < 2.0 else ("mid_2_to_5m" if slen <= 5.0 else "long_gt_5m")
                matched_by_regime[bucket][0] += 1
        else:
            cum_fp += 1
            tps.append(0.0)
            fps.append(1.0)

        fpt = cum_fp / num_tiles
        if fpt <= 0.5:
            rec_05 = cum_tp / total_gt
        if fpt <= 1.0:
            rec_10 = cum_tp / total_gt

    if not tps:
        return {
            "contact_ap": 0.0,
            "recall_at_0_5_fpt": 0.0,
            "recall_at_1_0_fpt": 0.0,
            "regime_recall_at_1_fpt": {k: 0.0 for k in matched_by_regime},
        }

    tp_c = np.cumsum(tps)
    fp_c = np.cumsum(fps)
    rec = tp_c / total_gt
    prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    # 101-point COCO-style AP interpolation
    ap = 0.0
    for r_thr in np.linspace(0.0, 1.0, 101):
        p_at_r = prec[rec >= r_thr]
        ap += float(p_at_r.max()) if p_at_r.size else 0.0
    ap /= 101.0

    reg_rec = {
        k: round(v[0] / max(1, v[1]), 4) if v[1] > 0 else None for k, v in matched_by_regime.items()
    }
    return {
        "contact_ap": round(ap, 4),
        "recall_at_0_5_fpt": round(rec_05, 4),
        "recall_at_1_0_fpt": round(rec_10, 4),
        "max_recall": round(float(rec[-1]), 4),
        "total_gt_targets": total_gt,
        "regime_recall_at_1_fpt": reg_rec,
    }


def parse_yolo_test_metrics(stdout: str, class_names: List[str]) -> Dict[str, object]:
    metrics: Dict[str, object] = {"per_class": {}}
    pat = re.compile(
        r"^\s*([A-Za-z0-9_.-]+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$"
    )
    for line in stdout.splitlines():
        m = pat.match(line)
        if not m:
            continue
        cname, n_imgs, n_lbl, p, r, m50, m95 = m.groups()
        entry = {
            "images": int(n_imgs),
            "instances": int(n_lbl),
            "precision": float(p),
            "recall": float(r),
            "map50": float(m50),
            "map50_95": float(m95),
        }
        if cname == "all":
            metrics["overall"] = entry
        elif cname in class_names:
            metrics["per_class"][cname] = entry
    return metrics


def train_and_eval_yolov7_regime(
    regime_id: str,
    data_yaml: Path,
    epochs: int = 14,
    img_size: int = 320,
    batch_size: int = 8,
    freeze: int = 15,
    fliplr: float = 0.0,
) -> Tuple[Dict[str, object], Dict[str, List[dict]]]:
    yv7_dir = EXP_ROOT / "third_party" / "yolov7"
    weights_pt = EXP_ROOT / "weights" / "yolov7-tiny.pt"
    study_runs = EXP_ROOT / "runs" / "yolo_shadow_study"
    study_runs.mkdir(parents=True, exist_ok=True)

    dcfg = yaml.safe_load(data_yaml.read_text())
    nc = int(dcfg["nc"])
    class_names = list(dcfg["names"])

    base_cfg = yaml.safe_load((yv7_dir / "cfg" / "training" / "yolov7-tiny.yaml").read_text())
    base_cfg["nc"] = nc
    cfg_path = study_runs / f"{regime_id}_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False))

    hyp = yaml.safe_load((yv7_dir / "data" / "hyp.scratch.tiny.yaml").read_text())
    hyp["lr0"] = 0.0022
    hyp["warmup_epochs"] = 1.0
    hyp["lrf"] = 0.15
    hyp["hsv_h"] = 0.0
    hyp["hsv_s"] = 0.0
    hyp["fliplr"] = fliplr
    hyp["mosaic"] = 0.5
    hyp["paste_in"] = 0.0
    hyp["mixup"] = 0.0
    hyp_path = study_runs / f"{regime_id}_hyp.yaml"
    hyp_path.write_text(yaml.safe_dump(hyp, sort_keys=False))

    # IMPORTANT: WongKinYiu/yolov7 google_utils.attempt_download() calls .lower() on weight paths!
    # Using lowercase run_slug prevents case-sensitive Linux path misses during offline test.py evaluation.
    run_slug = regime_id.lower()
    run_dir = study_runs / run_slug
    eval_dir = study_runs / f"{run_slug}_eval"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    best_pt = run_dir / "weights" / "best.pt"
    anchor_bpr = None
    reanchored = False
    if best_pt.exists() and best_pt.stat().st_size < 30_000_000:
        print(f"\n[ShadowStudy:{regime_id}] Reusing completed checkpoint {best_pt}")
        train_sec = 0.0
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        train_cmd = [
            sys.executable,
            "train.py",
            "--workers",
            "0",
            "--device",
            "cpu",
            "--batch-size",
            str(batch_size),
            "--data",
            str(data_yaml.resolve()),
            "--img",
            str(img_size),
            str(img_size),
            "--cfg",
            str(cfg_path.resolve()),
            "--weights",
            str(weights_pt.resolve()),
            "--name",
            run_slug,
            "--hyp",
            str(hyp_path.resolve()),
            "--epochs",
            str(epochs),
            "--adam",
            "--freeze",
            str(freeze),
            "--cache-images",
            "--project",
            str(study_runs.resolve()),
            "--exist-ok",
        ]
        print(f"\n[ShadowStudy:{regime_id}] Training YOLOv7-tiny ({epochs} ep, {img_size}px, nc={nc})...")
        t0 = time.time()
        tr_proc = subprocess.run(train_cmd, cwd=str(yv7_dir), env=env, check=True, capture_output=True, text=True)
        train_sec = round(time.time() - t0, 2)
        bpr_matches = re.findall(r"Best Possible Recall \(BPR\)\s*=\s*([0-9.]+)", tr_proc.stdout + "\n" + tr_proc.stderr)
        anchor_bpr = float(bpr_matches[-1]) if bpr_matches else None
        reanchored = "Attempting to generate improved anchors" in (tr_proc.stdout + tr_proc.stderr)
        for ep_f in (run_dir / "weights").glob("epoch_*.pt"):
            ep_f.unlink(missing_ok=True)
        if not best_pt.exists():
            best_pt = run_dir / "weights" / "last.pt"

    test_cmd = [
        sys.executable,
        "test.py",
        "--data",
        str(data_yaml.resolve()),
        "--img",
        str(img_size),
        "--batch",
        str(batch_size),
        "--conf",
        "0.0001",
        "--iou",
        "0.5",
        "--device",
        "cpu",
        "--weights",
        str(best_pt.resolve()),
        "--task",
        "test",
        "--project",
        str(study_runs.resolve()),
        "--name",
        f"{run_slug}_eval",
        "--save-txt",
        "--save-conf",
        "--exist-ok",
    ]
    proc = subprocess.run(test_cmd, cwd=str(yv7_dir), env=env, check=True, capture_output=True, text=True)
    test_metrics = parse_yolo_test_metrics(proc.stdout + "\n" + proc.stderr, class_names)

    preds_by_stem: Dict[str, List[dict]] = {}
    lbl_dir = eval_dir / "labels"
    if lbl_dir.exists():
        for tf in sorted(lbl_dir.glob("*.txt")):
            arr_p = []
            for ln in tf.read_text().splitlines():
                ps = ln.split()
                if len(ps) >= 6:
                    cid = int(ps[0])
                    xc, yc, bw, bh, cf = map(float, ps[1:6])
                    if cf >= 0.0005:
                        arr_p.append(
                            {"class_id": cid, "class_name": class_names[cid], "xc": xc, "yc": yc, "w": bw, "h": bh, "conf": cf}
                        )
            arr_p.sort(key=lambda d: d["conf"], reverse=True)
            preds_by_stem[tf.stem] = arr_p[:25]

    summary = {
        "regime_id": regime_id,
        "nc": nc,
        "classes": class_names,
        "epochs": epochs,
        "img_size": img_size,
        "train_sec": train_sec,
        "anchor_initial_bpr": anchor_bpr,
        "autoanchor_triggered": reanchored,
        "native_test_metrics": test_metrics,
    }
    print(f"[ShadowStudy:{regime_id}] Done in {train_sec}s | Native test metrics: {test_metrics.get('overall')}")
    return summary, preds_by_stem


def build_and_run_aperturelab_shadow_study(max_new: int = 99) -> Dict[str, object]:
    """Build deterministic shared 640x640 tiles and 5 shadow-labeling label sets on ApertureLab SAS v1.1."""
    raw_dir = EXP_ROOT / "data" / "aperturelab_sas" / "raw"
    cocos = sorted(raw_dir.rglob("*_tdbp_coco.json"))
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(cocos))
    n = len(cocos)
    n_tr = int(round(0.70 * n))
    n_va = int(round(0.15 * n))
    scene_splits = {}
    for rank, sidx in enumerate(perm):
        scene_splits[int(sidx)] = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")

    study_root = EXP_ROOT / "data" / "aperturelab_sas" / "shadow_study"
    img_root = study_root / "images"
    tiles_exist = len(list((img_root / "train").glob("*.jpg"))) >= 90
    for sp in ("train", "val", "test"):
        if not tiles_exist:
            shutil.rmtree(img_root / sp, ignore_errors=True)
        (img_root / sp).mkdir(parents=True, exist_ok=True)

    regimes = {
        "R1_highlight_noisy_clutter": ["target", "clutter"],
        "R2_highlight_only": ["target"],
        "R3_capped_near_shadow": ["target"],
        "R4_uncapped_full_shadow": ["target"],
        "R5_decoupled_dual_box": ["target_highlight", "target_shadow"],
    }
    for rname in regimes:
        for sp in ("train", "val", "test"):
            if not tiles_exist:
                shutil.rmtree(study_root / rname / "labels" / sp, ignore_errors=True)
                shutil.rmtree(study_root / rname / "images" / sp, ignore_errors=True)
            (study_root / rname / "labels" / sp).mkdir(parents=True, exist_ok=True)
            (study_root / rname / "images" / sp).mkdir(parents=True, exist_ok=True)

    tile_size = 640
    test_gt_contacts: Dict[str, List[Tuple[float, float, float]]] = {}
    box_stats: Dict[str, Dict[str, List[float]]] = {
        r: {"widths_px": [], "aspects_wh": [], "clipped_frac": []} for r in regimes
    }

    for sidx, coco_path in enumerate(cocos):
        tif_path = coco_path.with_name(coco_path.name.replace("_tdbp_coco.json", "_tdbp_drc.tif"))
        coco = json.loads(coco_path.read_text())
        cat_map = {c["id"]: c for c in coco["categories"]}
        W = int(coco["images"][0].get("width", 8000))
        H = int(coco["images"][0].get("height", 3200))
        rgb = None
        sp = scene_splits[sidx]
        scene_name = coco["images"][0].get("scene", f"si_{sidx:04d}")

        anns = coco.get("annotations", [])
        targets = [a for a in anns if cat_map[a["category_id"]]["supercategory"] == "target"]
        placed = [
            a
            for a in anns
            if cat_map[a["category_id"]]["supercategory"] == "clutter"
            and (a.get("attributes") or {}).get("source") == "placed_object"
        ]
        rocks = [a for a in anns if cat_map[a["category_id"]]["name"] == "rock" and a.get("area", 0) >= 600.0]
        rng_s = np.random.RandomState(1000 + sidx)
        rng_s.shuffle(rocks)

        centers = []
        n_jitters = 2 if sp == "train" else 1
        for a in targets:
            bx, by, bw, bh = a["bbox"]
            for _ in range(n_jitters):
                jx = int(rng_s.randint(-85, 86))
                jy = int(rng_s.randint(-115, 116))
                ox = int(np.clip(round(bx + 0.5 * bw - 210 + jx), 0, W - tile_size))
                oy = int(np.clip(round(by + 0.5 * bh - tile_size // 2 + jy), 0, H - tile_size))
                centers.append((ox, oy))
        if not centers and sp != "train" and (placed or rocks):
            ref_a = (placed + rocks)[0]
            bx, by, bw, bh = ref_a["bbox"]
            ox = int(np.clip(round(bx - 220), 0, W - tile_size))
            oy = int(np.clip(round(by - tile_size // 2), 0, H - tile_size))
            centers.append((ox, oy))

        for tidx, (ox, oy) in enumerate(centers):
            tstem = f"{scene_name}_t{tidx:02d}"
            img_file = img_root / sp / f"{tstem}.jpg"
            if not img_file.exists():
                if rgb is None:
                    u8 = to_u8_drc(tifffile.imread(str(tif_path)))
                    rgb = np.stack([u8, u8, u8], axis=-1)
                Image.fromarray(rgb[oy : oy + tile_size, ox : ox + tile_size]).save(img_file, quality=95)

            if sp == "test":
                test_gt_contacts[tstem] = []

            lines_by_reg: Dict[str, List[str]] = {r: [] for r in regimes}

            # Partial clutter rocks for R1
            for ra in placed + rocks[:35]:
                bx, by, bw, bh = ra["bbox"]
                cx_r, cy_r = bx + 0.5 * bw, by + 0.5 * bh
                if ox + 8 <= cx_r <= ox + tile_size - 8 and oy + 8 <= cy_r <= oy + tile_size - 8:
                    lx1, ly1 = max(0.0, bx - ox), max(0.0, by - oy)
                    lx2, ly2 = min(float(tile_size), bx + bw - ox), min(float(tile_size), by + bh - oy)
                    if lx2 - lx1 >= 6 and ly2 - ly1 >= 6:
                        lines_by_reg["R1_highlight_noisy_clutter"].append(
                            f"1 {(0.5*(lx1+lx2))/tile_size:.6f} {(0.5*(ly1+ly2))/tile_size:.6f} {(lx2-lx1)/tile_size:.6f} {(ly2-ly1)/tile_size:.6f}"
                        )

            for ta in targets:
                bx, by, bw, bh = ta["bbox"]
                cx_t, cy_t = bx + 0.5 * bw, by + 0.5 * bh
                if not (ox + 10 <= cx_t <= ox + tile_size - 10 and oy + 10 <= cy_t <= oy + tile_size - 10):
                    continue
                slen_m = float((ta.get("attributes") or {}).get("shadow_length_m", 0.0))
                if sp == "test":
                    test_gt_contacts[tstem].append((cx_t - ox, cy_t - oy, slen_m))

                hx1, hy1 = max(0.0, bx - ox), max(0.0, by - oy)
                hx2, hy2 = min(float(tile_size), bx + bw - ox), min(float(tile_size), by + bh - oy)

                sx1_w, sy1_w, sx2_w, sy2_w = shadow_inclusive_bbox(ta, W, H)
                ux1_raw, uy1_raw = sx1_w - ox, sy1_w - oy
                ux2_raw, uy2_raw = sx2_w - ox, sy2_w - oy
                ux1, uy1 = max(0.0, ux1_raw), max(0.0, uy1_raw)
                ux2, uy2 = min(float(tile_size), ux2_raw), min(float(tile_size), uy2_raw)
                was_clipped = float(ux2_raw > tile_size or uy2_raw > tile_size or ux1_raw < 0 or uy1_raw < 0)

                cap_x2 = min(float(tile_size), max(hx2, min(ux2_raw, hx1 + 3.5 * bw)))
                cy1_cap, cy2_cap = min(hy1, uy1), max(hy2, uy2)

                def fmt_box(cls_i: int, x1: float, y1: float, x2: float, y2: float, rkey: str, clip_flag: float = 0.0) -> None:
                    w_px, h_px = x2 - x1, y2 - y1
                    if w_px < 5 or h_px < 5:
                        return
                    if cls_i == 0:
                        box_stats[rkey]["widths_px"].append(w_px)
                        box_stats[rkey]["aspects_wh"].append(w_px / max(1.0, h_px))
                        box_stats[rkey]["clipped_frac"].append(clip_flag)
                    lines_by_reg[rkey].append(
                        f"{cls_i} {(0.5*(x1+x2))/tile_size:.6f} {(0.5*(y1+y2))/tile_size:.6f} {w_px/tile_size:.6f} {h_px/tile_size:.6f}"
                    )

                fmt_box(0, hx1, hy1, hx2, hy2, "R1_highlight_noisy_clutter")
                fmt_box(0, hx1, hy1, hx2, hy2, "R2_highlight_only")
                fmt_box(0, hx1, cy1_cap, cap_x2, cy2_cap, "R3_capped_near_shadow")
                fmt_box(0, ux1, uy1, ux2, uy2, "R4_uncapped_full_shadow", clip_flag=was_clipped)
                fmt_box(0, hx1, hy1, hx2, hy2, "R5_decoupled_dual_box")

                att_sh = (ta.get("attributes") or {}).get("shadow") or []
                for poly in att_sh:
                    if len(poly) >= 4:
                        xs, ys = poly[0::2], poly[1::2]
                        sh1, shy1 = max(0.0, min(xs) - ox), max(0.0, min(ys) - oy)
                        sh2, shy2 = min(float(tile_size), max(xs) - ox), min(float(tile_size), max(ys) - oy)
                        if sh2 - sh1 >= 8 and shy2 - shy1 >= 6:
                            fmt_box(1, sh1, shy1, sh2, shy2, "R5_decoupled_dual_box")

            for rkey, rlines in lines_by_reg.items():
                r_img = study_root / rkey / "images" / sp / f"{tstem}.jpg"
                if not r_img.exists():
                    os.link(img_file, r_img)
                (study_root / rkey / "labels" / sp / f"{tstem}.txt").write_text(
                    "\n".join(rlines) + ("\n" if rlines else "")
                )

    results_ap: Dict[str, object] = {}
    for rkey, rnames in regimes.items():
        dyaml = study_root / rkey / "data.yaml"
        dyaml.write_text(
            yaml.safe_dump(
                {
                    "train": str((study_root / rkey / "images" / "train").resolve()),
                    "val": str((study_root / rkey / "images" / "val").resolve()),
                    "test": str((study_root / rkey / "images" / "test").resolve()),
                    "nc": len(rnames),
                    "names": rnames,
                },
                sort_keys=False,
            )
        )
        summary, preds = train_and_eval_yolov7_regime(
            rkey, dyaml, epochs=15, img_size=320, batch_size=8, freeze=15, fliplr=0.0
        )

        # Convert predicted boxes into physical near-range contact points (px, py, score)
        contact_preds: Dict[str, List[Tuple[float, float, float]]] = {}
        for tstem in test_gt_contacts:
            plist = preds.get(tstem, [])
            cpts = []
            shadows_p = [p for p in plist if p["class_id"] == 1] if rkey == "R5_decoupled_dual_box" else []
            for p in plist:
                if p["class_id"] != 0:
                    continue
                x1_p = (p["xc"] - 0.5 * p["w"]) * tile_size
                x2_p = (p["xc"] + 0.5 * p["w"]) * tile_size
                yc_p = p["yc"] * tile_size
                if rkey in ("R3_capped_near_shadow", "R4_uncapped_full_shadow"):
                    # Physical target sits at the near-range (left) head of the highlight+shadow box (~18 px in)
                    px_contact = min(x2_p, x1_p + 18.0)
                else:
                    px_contact = p["xc"] * tile_size

                score = p["conf"]
                # For R5 decoupled dual-box, also compute paired shadow verification boost if a shadow box lies down-range!
                if rkey == "R5_decoupled_dual_box" and shadows_p:
                    for sp_box in shadows_p:
                        sx1_p = (sp_box["xc"] - 0.5 * sp_box["w"]) * tile_size
                        syc_p = sp_box["yc"] * tile_size
                        if -20.0 <= sx1_p - x2_p <= 45.0 and abs(syc_p - yc_p) <= 28.0:
                            score = min(1.0, score + 0.35 * sp_box["conf"])
                            break
                cpts.append((px_contact, yc_p, score))

            # Also allow standalone high-confidence shadow detections in R5 to propose physical contact at their near-range edge!
            if rkey == "R5_decoupled_dual_box":
                for sp_box in shadows_p:
                    sx1_p = (sp_box["xc"] - 0.5 * sp_box["w"]) * tile_size
                    syc_p = sp_box["yc"] * tile_size
                    px_cand = max(0.0, sx1_p - 17.0)
                    if all(np.hypot(px_cand - ex, syc_p - ey) > 22.0 for ex, ey, _ in cpts):
                        cpts.append((px_cand, syc_p, 0.70 * sp_box["conf"]))

            contact_preds[tstem] = cpts

        bstat = box_stats[rkey]
        summary["box_geometry_stats"] = {
            "median_width_px": round(float(np.median(bstat["widths_px"])), 1) if bstat["widths_px"] else 0.0,
            "p90_width_px": round(float(np.percentile(bstat["widths_px"], 90)), 1) if bstat["widths_px"] else 0.0,
            "median_aspect_wh": round(float(np.median(bstat["aspects_wh"])), 2) if bstat["aspects_wh"] else 0.0,
            "p90_aspect_wh": round(float(np.percentile(bstat["aspects_wh"], 90)), 2) if bstat["aspects_wh"] else 0.0,
            "tile_border_clipped_pct": round(float(np.mean(bstat["clipped_frac"])) * 100.0, 1) if bstat["clipped_frac"] else 0.0,
        }
        summary["physical_contact_eval"] = compute_contact_ap_and_froc(test_gt_contacts, contact_preds, hit_radius_px=36.0)
        results_ap[rkey] = summary
        print(f"[ApertureLab:{rkey}] Physical Contact Eval -> {summary['physical_contact_eval']}")

    return results_ap


def contract_to_highlight_core(arr_gray: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float, float]:
    """Strip the dark acoustic shadow tail inside a naval operator box, tightening onto the bright highlight."""
    H, W = arr_gray.shape
    ix1, iy1 = int(max(0, round(x1))), int(max(0, round(y1)))
    ix2, iy2 = int(min(W, round(x2))), int(min(H, round(y2)))
    patch = arr_gray[iy1:iy2, ix1:ix2]
    if patch.size < 16 or (ix2 - ix1) < 12:
        return x1, y1, x2, y2
    col_profile = np.percentile(patch, 80, axis=0)
    thr = np.percentile(patch, 60)
    bright_cols = np.where(col_profile >= thr)[0]
    if bright_cols.size < 3:
        return x1, y1, x2, y2
    # Keep contiguous or span of bright acoustic return (at least 38% of original width, min 10 px)
    min_w = max(10.0, 0.38 * (x2 - x1))
    nx1 = float(ix1 + int(bright_cols[0]))
    nx2 = float(ix1 + int(bright_cols[-1]) + 1)
    if nx2 - nx1 < min_w:
        mid = 0.5 * (nx1 + nx2)
        nx1 = max(x1, mid - 0.5 * min_w)
        nx2 = min(x2, nx1 + min_w)
    return nx1, y1, nx2, y2


def build_and_run_gavia_yolo_part(max_new: int = 99) -> Tuple[Dict[str, object], List[dict]]:
    """Part 1 of Real Teledyne Gavia AUV Study: YOLOv7 shadow-box regimes (runs before loading 4.9 GB VLM)."""
    gavia_unp = EXP_ROOT / "data" / "gavia_sss_mine" / "unpacked"
    jpgs = sorted(gavia_unp.rglob("*.jpg"))
    records = []
    for jp in jpgs:
        tp = jp.with_suffix(".txt")
        if not tp.exists():
            continue
        boxes = []
        for ln in tp.read_text().splitlines():
            if ln.strip():
                ps = ln.split()
                boxes.append((int(ps[0]), float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])))
        if boxes:
            has_nombo = any(b[0] == 1 for b in boxes)
            records.append({"stem": jp.stem, "jpg": jp, "boxes": boxes, "strata": "both" if has_nombo else "milco_only"})

    rng = np.random.RandomState(42)
    for st_key in ("both", "milco_only"):
        sub = [r for r in records if r["strata"] == st_key]
        perm = rng.permutation(len(sub))
        n_tr = int(round(0.70 * len(sub)))
        n_va = int(round(0.15 * len(sub)))
        for rk, idx in enumerate(perm):
            sub[idx]["split"] = "train" if rk < n_tr else ("val" if rk < n_tr + n_va else "test")

    gstudy = EXP_ROOT / "data" / "gavia_sss_mine" / "shadow_study"
    img_root = gstudy / "images"
    for sp in ("train", "val", "test"):
        (img_root / sp).mkdir(parents=True, exist_ok=True)

    gregimes = ["G1_operator_highlight_shadow", "G2_highlight_contracted", "G3_overpadded_loose"]
    g_exist = len(list((img_root / "train").glob("*.jpg"))) >= 150
    for gr in gregimes:
        for sp in ("train", "val", "test"):
            if not g_exist:
                shutil.rmtree(gstudy / gr / "labels" / sp, ignore_errors=True)
            (gstudy / gr / "labels" / sp).mkdir(parents=True, exist_ok=True)
            img_d = gstudy / gr / "images" / sp
            if img_d.is_symlink():
                img_d.unlink()
            img_d.mkdir(parents=True, exist_ok=True)

    chips_dir = gstudy / "chips"
    (chips_dir / "shadow_roi").mkdir(parents=True, exist_ok=True)
    (chips_dir / "tight_hl").mkdir(parents=True, exist_ok=True)
    chip_manifest = []
    test_milco_gt: Dict[str, List[Tuple[float, float, float]]] = {}

    for rec in records:
        sp = rec["split"]
        stem = rec["stem"]
        im = Image.open(rec["jpg"]).convert("RGB")
        W, H = im.size
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        dst = img_root / sp / f"{stem}.jpg"
        if not dst.exists():
            im.save(dst, quality=95)
        if sp == "test":
            test_milco_gt[stem] = []

        l_g1, l_g2, l_g3 = [], [], []
        for bidx, (cid, xc, yc, bw, bh) in enumerate(rec["boxes"]):
            x1, y1 = (xc - 0.5 * bw) * W, (yc - 0.5 * bh) * H
            x2, y2 = (xc + 0.5 * bw) * W, (yc + 0.5 * bh) * H
            hx1, hy1, hx2, hy2 = contract_to_highlight_core(gray, x1, y1, x2, y2)
            hc_x, hc_y = 0.5 * (hx1 + hx2), 0.5 * (hy1 + hy2)
            if sp == "test" and cid == 0:
                test_milco_gt[stem].append((hc_x, hc_y, (x2 - x1) * 0.05))

            l_g1.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            l_g2.append(f"{cid} {hc_x/W:.6f} {hc_y/H:.6f} {(hx2-hx1)/W:.6f} {(hy2-hy1)/H:.6f}")
            pw, ph = 2.2 * (x2 - x1), 2.2 * (y2 - y1)
            px1, py1 = max(0.0, xc * W - 0.5 * pw), max(0.0, yc * H - 0.5 * ph)
            px2, py2 = min(float(W), xc * W + 0.5 * pw), min(float(H), yc * H + 0.5 * ph)
            l_g3.append(f"{cid} {(0.5*(px1+px2))/W:.6f} {(0.5*(py1+py2))/H:.6f} {(px2-px1)/W:.6f} {(py2-py1)/H:.6f}")

            mx, my = 0.45 * (x2 - x1), 0.45 * (y2 - y1)
            rx1, ry1 = int(max(0, round(x1 - mx))), int(max(0, round(y1 - my)))
            rx2, ry2 = int(min(W, round(x2 + mx))), int(min(H, round(y2 + my)))
            tx1, ty1 = int(max(0, round(hx1 - 4))), int(max(0, round(hy1 - 4)))
            tx2, ty2 = int(min(W, round(hx2 + 4))), int(min(H, round(hy2 + 4)))
            if rx2 - rx1 >= 14 and ry2 - ry1 >= 12 and tx2 - tx1 >= 10 and ty2 - ty1 >= 10:
                cid_str = "MILCO" if cid == 0 else "NOMBO"
                cname_f = f"{stem}_b{bidx}_{cid_str}.png"
                sh_p = chips_dir / "shadow_roi" / cname_f
                ti_p = chips_dir / "tight_hl" / cname_f
                if not sh_p.exists():
                    im.crop((rx1, ry1, rx2, ry2)).save(sh_p)
                if not ti_p.exists():
                    im.crop((tx1, ty1, tx2, ty2)).save(ti_p)
                chip_manifest.append(
                    {
                        "chip_name": cname_f,
                        "split": sp,
                        "label": 1 if cid == 0 else 0,
                        "class_str": cid_str,
                        "shadow_path": str(sh_p),
                        "tight_path": str(ti_p),
                    }
                )

        for gr, lines_g in (
            ("G1_operator_highlight_shadow", l_g1),
            ("G2_highlight_contracted", l_g2),
            ("G3_overpadded_loose", l_g3),
        ):
            g_img = gstudy / gr / "images" / sp / f"{stem}.jpg"
            if not g_img.exists():
                os.link(dst, g_img)
            lbl_f = gstudy / gr / "labels" / sp / f"{stem}.txt"
            if not lbl_f.exists():
                lbl_f.write_text("\n".join(lines_g) + "\n")

    yolo_gavia_res: Dict[str, object] = {}
    newly_g = 0
    for gr in gregimes:
        bp = EXP_ROOT / "runs" / "yolo_shadow_study" / gr.lower() / "weights" / "best.pt"
        is_cached = bp.exists() and bp.stat().st_size < 30_000_000
        if not is_cached and newly_g >= max_new:
            print(f"[Gavia] Reached --max-new={max_new}; deferring {gr} to next stage.")
            break
        dyaml = gstudy / gr / "data.yaml"
        dyaml.write_text(
            yaml.safe_dump(
                {
                    "train": str((gstudy / gr / "images" / "train").resolve()),
                    "val": str((gstudy / gr / "images" / "val").resolve()),
                    "test": str((gstudy / gr / "images" / "test").resolve()),
                    "nc": 2,
                    "names": ["MILCO", "NOMBO"],
                },
                sort_keys=False,
            )
        )
        summary, preds = train_and_eval_yolov7_regime(
            gr, dyaml, epochs=13, img_size=320, batch_size=8, freeze=15, fliplr=0.5
        )
        if not is_cached:
            newly_g += 1
        cpreds: Dict[str, List[Tuple[float, float, float]]] = {}
        for stem in test_milco_gt:
            pts = []
            im_p = img_root / "test" / f"{stem}.jpg"
            arr_g = np.asarray(Image.open(im_p).convert("L"), dtype=np.float32)
            H, W = arr_g.shape
            for p in preds.get(stem, []):
                if p["class_id"] != 0:
                    continue
                x1_p, y1_p = (p["xc"] - 0.5 * p["w"]) * W, (p["yc"] - 0.5 * p["h"]) * H
                x2_p, y2_p = (p["xc"] + 0.5 * p["w"]) * W, (p["yc"] + 0.5 * p["h"]) * H
                hx1, hy1, hx2, hy2 = contract_to_highlight_core(arr_g, x1_p, y1_p, x2_p, y2_p)
                pts.append((0.5 * (hx1 + hx2), 0.5 * (hy1 + hy2), p["conf"]))
            cpreds[stem] = pts
        summary["milco_physical_contact_eval"] = compute_contact_ap_and_froc(test_milco_gt, cpreds, hit_radius_px=34.0)
        yolo_gavia_res[gr] = summary
    return yolo_gavia_res, chip_manifest


def eval_gavia_vlm_part(chip_manifest: List[dict], clipstral_backend: ClipstralBackend) -> Dict[str, object]:
    """Part 2 of Real Teledyne Gavia AUV Study: Clipstral vs DINOv2 on MILCO vs NOMBO chips."""
    rng_g = np.random.RandomState(42)
    tr_pos = [c for c in chip_manifest if c["split"] in ("train", "val") and c["label"] == 1]
    tr_neg = [c for c in chip_manifest if c["split"] in ("train", "val") and c["label"] == 0]
    rng_g.shuffle(tr_pos)
    rng_g.shuffle(tr_neg)
    tr_c = tr_pos[:65] + tr_neg[:65]
    te_c = [c for c in chip_manifest if c["split"] == "test"]
    y_tr = np.array([c["label"] for c in tr_c])
    y_te = np.array([c["label"] for c in te_c])

    # Zero-shot & embeddings with Clipstral on shadow_roi vs tight_hl (batched!)
    pipe_sh = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_atr", prompt_style="ensemble", mode="chip", shadow_dir="any", offline=True),
        backend=clipstral_backend,
    )
    pipe_short = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_atr", prompt_style="short", mode="chip", shadow_dir="any", offline=True),
        backend=clipstral_backend,
    )
    te_sh_imgs = [Image.open(c["shadow_path"]).convert("RGB") for c in te_c]
    te_ti_imgs = [Image.open(c["tight_path"]).convert("RGB") for c in te_c]
    tr_sh_imgs = [Image.open(c["shadow_path"]).convert("RGB") for c in tr_c]

    emb_tr_clip = clipstral_backend.encode_images(tr_sh_imgs, transform="keep_ratio")
    emb_te_clip = clipstral_backend.encode_images(te_sh_imgs, transform="keep_ratio")
    emb_tr_clip_ti = clipstral_backend.encode_images(
        [Image.open(c["tight_path"]).convert("RGB") for c in tr_c], transform="keep_ratio"
    )
    emb_te_clip_ti = clipstral_backend.encode_images(te_ti_imgs, transform="keep_ratio")

    def zs_target_prob(img_e: np.ndarray, p_obj: SASShadowPromptPipeline) -> np.ndarray:
        protos, _ = p_obj._get_text_prototypes("any")
        recs = p_obj._score_embeddings(img_e, protos)
        return np.array([float(r["target_probability"]) for r in recs], dtype=np.float32)

    zs_shadow_probs = zs_target_prob(emb_te_clip, pipe_sh)
    zs_short_probs = zs_target_prob(emb_te_clip, pipe_short)
    zs_tight_probs = zs_target_prob(emb_te_clip_ti, pipe_sh)

    def eval_sup(Xtr: np.ndarray, Xte: np.ndarray) -> Dict[str, float]:
        clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(Xtr, y_tr)
        pr = clf.predict_proba(Xte)[:, 1]
        pd = clf.predict(Xte)
        knn = KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance")
        knn.fit(Xtr, y_tr)
        kpr = knn.predict_proba(Xte)[:, 1]
        return {
            "lp_acc": round(float(accuracy_score(y_te, pd)), 4),
            "lp_f1": round(float(f1_score(y_te, pd)), 4),
            "lp_roc_auc": round(float(roc_auc_score(y_te, pr)), 4),
            "lp_ap": round(float(average_precision_score(y_te, pr)), 4),
            "knn_roc_auc": round(float(roc_auc_score(y_te, kpr)), 4),
            "knn_ap": round(float(average_precision_score(y_te, kpr)), 4),
        }

    # DINOv2-Base comparison on Gavia MILCO vs NOMBO
    from transformers import AutoImageProcessor, AutoModel

    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino_mod = AutoModel.from_pretrained("facebook/dinov2-base").eval()

    def encode_dino(pil_list: List[Image.Image]) -> np.ndarray:
        outs = []
        with torch.inference_mode():
            for i in range(0, len(pil_list), 16):
                inp = dino_proc(images=pil_list[i : i + 16], return_tensors="pt")
                feat = dino_mod(**inp).last_hidden_state[:, 0]
                feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
                outs.append(feat.cpu().numpy())
        return np.concatenate(outs, axis=0)

    emb_tr_dino = encode_dino(tr_sh_imgs)
    emb_te_dino = encode_dino(te_sh_imgs)
    del dino_mod, dino_proc

    vlm_gavia = {
        "num_train_val_chips": len(tr_c),
        "num_test_chips": len(te_c),
        "test_milco_count": int(y_te.sum()),
        "test_nombo_count": int((1 - y_te).sum()),
        "clipstral_zero_shot_shadow_roi_physics_prompts": {
            "acc": round(float(accuracy_score(y_te, (zs_shadow_probs >= 0.5).astype(int))), 4),
            "roc_auc": round(float(roc_auc_score(y_te, zs_shadow_probs)), 4),
            "ap": round(float(average_precision_score(y_te, zs_shadow_probs)), 4),
        },
        "clipstral_zero_shot_shadow_roi_naive_short": {
            "acc": round(float(accuracy_score(y_te, (zs_short_probs >= 0.5).astype(int))), 4),
            "roc_auc": round(float(roc_auc_score(y_te, zs_short_probs)), 4),
            "ap": round(float(average_precision_score(y_te, zs_short_probs)), 4),
        },
        "clipstral_zero_shot_shadow_stripped_tight_hl": {
            "acc": round(float(accuracy_score(y_te, (zs_tight_probs >= 0.5).astype(int))), 4),
            "roc_auc": round(float(roc_auc_score(y_te, zs_tight_probs)), 4),
            "ap": round(float(average_precision_score(y_te, zs_tight_probs)), 4),
        },
        "clipstral_supervised_shadow_roi": eval_sup(emb_tr_clip, emb_te_clip),
        "clipstral_supervised_shadow_stripped_tight_hl": eval_sup(emb_tr_clip_ti, emb_te_clip_ti),
        "dinov2_base_supervised_shadow_roi": eval_sup(emb_tr_dino, emb_te_dino),
    }
    print(f"[Gavia Real AUV] VLM/DINO MILCO vs NOMBO -> {json.dumps(vlm_gavia, indent=2)}")
    return vlm_gavia


def run_sctd_stage2_crop_framing_study(clipstral_backend: ClipstralBackend) -> Dict[str, object]:
    """Test why tight YOLOv7 crops hurt Stage-2 Zero-Shot Clipstral on real SCTD, and whether
    shadow-preserving wide context expansion (+100% pad) recovers zero-shot Stage-2 mAP@0.5!
    """
    sctd_dir = EXP_ROOT / "data" / "sctd"
    sc_meta = json.loads((sctd_dir / "metadata.json").read_text())
    props = json.loads((EXP_ROOT / "results" / "yolov7_sctd_proposals.json").read_text())
    test_scenes = [s for s in sc_meta["scenes"] if s["split"] == "test"]
    classes = ["aircraft", "human", "ship"]

    pipe = SASShadowPromptPipeline(
        config=PipelineConfig(profile="marine_wrecks", mode="chip", shadow_dir="any", offline=True),
        backend=clipstral_backend,
    )
    txt_embs, _ = pipe._get_text_prototypes("any")
    spec_names = [s.name for s in pipe.specs]
    cls_map_idx = [spec_names.index("aircraft"), spec_names.index("human"), spec_names.index("ship")]

    def box_iou(a: List[float], b: List[float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)

    def eval_stage2(pad_frac: float, blend_yolo: float) -> Dict[str, float]:
        per_cls_ap = {}
        crops_batch: List[Image.Image] = []
        meta_batch = []
        for sc in test_scenes:
            stem = sc["stem"]
            im = Image.open(sctd_dir / sc["image_path"]).convert("RGB")
            W, H = im.size
            for p in props.get(stem, [])[:3]:
                x1, y1 = (p["xc"] - 0.5 * p["w"]) * W, (p["yc"] - 0.5 * p["h"]) * H
                x2, y2 = (p["xc"] + 0.5 * p["w"]) * W, (p["yc"] + 0.5 * p["h"]) * H
                pw, ph = x2 - x1, y2 - y1
                cx1 = int(max(0, round(x1 - pad_frac * pw)))
                cy1 = int(max(0, round(y1 - pad_frac * ph)))
                cx2 = int(min(W, round(x2 + pad_frac * pw)))
                cy2 = int(min(H, round(y2 + pad_frac * ph)))
                if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                    continue
                crops_batch.append(im.crop((cx1, cy1, cx2, cy2)))
                meta_batch.append((stem, [x1, y1, x2, y2], p["class_id"], p["conf"]))

        if blend_yolo < 1.0 and crops_batch:
            img_embs = clipstral_backend.encode_images(crops_batch, transform="keep_ratio")
            logits = pipe.config.softmax_temperature * (img_embs @ txt_embs.T)
            logits -= logits.max(axis=1, keepdims=True)
            probs_all = np.exp(logits)
            probs_all /= probs_all.sum(axis=1, keepdims=True)
        else:
            probs_all = None

        gt_by_cls = {cid: {} for cid in range(3)}
        for sc in test_scenes:
            for cid in range(3):
                gt_by_cls[cid][sc["stem"]] = [o["bbox_xyxy"] for o in sc["objects"] if classes.index(o["label"]) == cid]

        preds_by_cls = {0: [], 1: [], 2: []}
        for idx_m, (stem, box_xyxy, y_cid, y_conf) in enumerate(meta_batch):
            if blend_yolo >= 1.0:
                preds_by_cls[y_cid].append((y_conf, stem, box_xyxy))
            else:
                v_probs = probs_all[idx_m][cls_map_idx]
                v_probs = v_probs / max(1e-6, v_probs.sum())
                for cid in range(3):
                    y_prior = y_conf if cid == y_cid else 0.15 * y_conf
                    fused = (y_prior ** blend_yolo) * (float(v_probs[cid]) ** (1.0 - blend_yolo))
                    preds_by_cls[cid].append((fused, stem, box_xyxy))

        for cid, cname in enumerate(classes):
            n_gt = sum(len(v) for v in gt_by_cls[cid].values())
            plist = sorted(preds_by_cls[cid], key=lambda x: x[0], reverse=True)
            matched = {st: [False] * len(bxs) for st, bxs in gt_by_cls[cid].items()}
            tps, fps = [], []
            for sc_val, st, pb in plist:
                glist = gt_by_cls[cid][st]
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(glist):
                    if not matched[st][j]:
                        iv = box_iou(pb, gb)
                        if iv > best_iou:
                            best_iou, best_j = iv, j
                if best_iou >= 0.5 and best_j >= 0:
                    matched[st][best_j] = True
                    tps.append(1.0)
                    fps.append(0.0)
                else:
                    tps.append(0.0)
                    fps.append(1.0)
            if not tps or n_gt == 0:
                per_cls_ap[cname] = 0.0
                continue
            tpc, fpc = np.cumsum(tps), np.cumsum(fps)
            rec = tpc / n_gt
            prec = tpc / np.maximum(tpc + fpc, 1e-9)
            ap = sum(float(prec[rec >= r].max()) if prec[rec >= r].size else 0.0 for r in np.linspace(0, 1, 101)) / 101.0
            per_cls_ap[cname] = round(ap, 4)

        per_cls_ap["map50"] = round(float(np.mean([per_cls_ap[c] for c in classes])), 4)
        return per_cls_ap

    res = {
        "yolov7_only_top4": eval_stage2(pad_frac=0.0, blend_yolo=1.0),
        "stage2_clipstral_zs_tight_0pct_pad": eval_stage2(pad_frac=0.0, blend_yolo=0.0),
        "stage2_clipstral_zs_sym_40pct_pad_unweighted": eval_stage2(pad_frac=0.40, blend_yolo=0.0),
        "stage2_clipstral_zs_wide_shadow_110pct_pad_fused": eval_stage2(pad_frac=1.10, blend_yolo=0.35),
    }
    print(f"[SCTD Stage-2 Crop Framing] -> {json.dumps(res, indent=2)}")
    return res


def eval_aperturelab_stage2_with_clipstral(clipstral_backend: ClipstralBackend) -> Dict[str, object]:
    """Re-score ApertureLab YOLOv7 proposals from R2 (Highlight-Only), R3 (Capped Near-Shadow), and
    R4 (Uncapped Full Shadow) using offline Stage-2 Clipstral (`sas_atr` shadow silhouette prompts)!
    Tests whether Stage-2 Clipstral suppresses the boulder false positives induced by shadow-box training.
    """
    study_root = EXP_ROOT / "data" / "aperturelab_sas" / "shadow_study"
    runs_root = EXP_ROOT / "runs" / "yolo_shadow_study"
    tile_size = 640

    test_gt_contacts: Dict[str, List[Tuple[float, float, float]]] = {}
    for tf in sorted((study_root / "R2_highlight_only" / "labels" / "test").glob("*.txt")):
        gts = []
        for ln in tf.read_text().splitlines():
            if ln.strip():
                _, xc, yc, bw, _ = map(float, ln.split()[:5])
                gts.append((xc * tile_size, yc * tile_size, 2.0))
        test_gt_contacts[tf.stem] = gts

    pipe = SASShadowPromptPipeline(
        config=PipelineConfig(profile="sas_atr", prompt_style="ensemble", mode="chip", shadow_dir="right", offline=True),
        backend=clipstral_backend,
    )
    protos_r, _ = pipe._get_text_prototypes("right")

    stage2_out: Dict[str, object] = {}
    for rkey in ("R2_highlight_only", "R3_capped_near_shadow", "R4_uncapped_full_shadow"):
        lbl_dir = runs_root / f"{rkey.lower()}_eval" / "labels"
        crops: List[Image.Image] = []
        meta_p: List[Tuple[str, float, float, float]] = []
        for tstem in sorted(test_gt_contacts.keys()):
            im = Image.open(study_root / "images" / "test" / f"{tstem}.jpg").convert("RGB")
            pf = lbl_dir / f"{tstem}.txt"
            if not pf.exists():
                continue
            plines = [ln.split() for ln in pf.read_text().splitlines() if len(ln.split()) >= 6 and int(ln.split()[0]) == 0]
            plines.sort(key=lambda x: float(x[5]), reverse=True)
            for ps in plines[:12]:
                _, xc, yc, bw, bh, cf = map(float, ps[:6])
                x1, y1 = (xc - 0.5 * bw) * tile_size, (yc - 0.5 * bh) * tile_size
                x2, y2 = (xc + 0.5 * bw) * tile_size, (yc + 0.5 * bh) * tile_size
                px_contact = min(x2, x1 + 18.0) if rkey != "R2_highlight_only" else xc * tile_size
                cx1 = int(max(0, round(x1 - 24)))
                cy1 = int(max(0, round(y1 - 24)))
                cx2 = int(min(tile_size, round(max(x2 + 28, x1 + 145))))
                cy2 = int(min(tile_size, round(y2 + 24)))
                if cx2 - cx1 >= 24 and cy2 - cy1 >= 20:
                    crops.append(im.crop((cx1, cy1, cx2, cy2)))
                    meta_p.append((tstem, px_contact, yc * tile_size, cf))

        cpreds: Dict[str, List[Tuple[float, float, float]]] = {t: [] for t in test_gt_contacts}
        if crops:
            embs = clipstral_backend.encode_images(crops, transform="keep_ratio")
            recs = pipe._score_embeddings(embs, protos_r)
            for idx_m, (tstem, pxc, pyc, y_cf) in enumerate(meta_p):
                p_tgt = float(recs[idx_m]["target_probability"])
                fused = (max(y_cf, 1e-4) ** 0.30) * (p_tgt ** 0.70)
                cpreds[tstem].append((pxc, pyc, fused))

        stage2_out[rkey] = compute_contact_ap_and_froc(test_gt_contacts, cpreds, hit_radius_px=36.0)
    print(f"[ApertureLab Stage-2 Clipstral Fusion] -> {json.dumps(stage2_out, indent=2)}")
    return stage2_out


def main() -> None:
    import argparse
    import gc

    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["aperturelab", "gavia", "vlm", "all"], default="all")
    parser.add_argument("--max-new", type=int, default=2)
    args = parser.parse_args()

    t_start = time.time()
    out_path = EXP_ROOT / "results" / "yolo_shadow_labeling_study.json"
    state = json.loads(out_path.read_text()) if out_path.exists() else {}
    chips_json = EXP_ROOT / "runs" / "yolo_shadow_study" / "gavia_chip_manifest.json"

    if args.part in ("aperturelab", "all"):
        state["aperturelab_synthetic_yolo_shadow_regimes"] = build_and_run_aperturelab_shadow_study(max_new=args.max_new)
        out_path.write_text(json.dumps(state, indent=2))

    if args.part in ("gavia", "all"):
        yolo_gavia_res, chip_manifest = build_and_run_gavia_yolo_part(max_new=args.max_new)
        chips_json.parent.mkdir(parents=True, exist_ok=True)
        chips_json.write_text(json.dumps(chip_manifest))
        state.setdefault("gavia_real_auv_mine_study", {})["yolo_regimes"] = yolo_gavia_res
        out_path.write_text(json.dumps(state, indent=2))

    if args.part in ("vlm", "all"):
        gc.collect()
        chip_manifest = json.loads(chips_json.read_text())
        backend = ClipstralBackend(image_size=140, offline=True)
        print(f"[ShadowStudy] Loaded offline Clipstral in {backend.load_seconds}s")
        if "aperturelab_stage2_yolo_plus_clipstral" not in state:
            state["aperturelab_stage2_yolo_plus_clipstral"] = eval_aperturelab_stage2_with_clipstral(backend)
            out_path.write_text(json.dumps(state, indent=2))
        if "vlm_and_dino_milco_vs_nombo" not in state.get("gavia_real_auv_mine_study", {}):
            vlm_gavia = eval_gavia_vlm_part(chip_manifest, backend)
            state.setdefault("gavia_real_auv_mine_study", {})["vlm_and_dino_milco_vs_nombo"] = vlm_gavia
            out_path.write_text(json.dumps(state, indent=2))
        if "sctd_real_stage2_crop_framing" not in state:
            state["sctd_real_stage2_crop_framing"] = run_sctd_stage2_crop_framing_study(backend)
            out_path.write_text(json.dumps(state, indent=2))
        state["last_stage_sec"] = round(time.time() - t_start, 2)
        out_path.write_text(json.dumps(state, indent=2))

    print(f"\n[ShadowStudy:{args.part}] Saved state -> {out_path} ({round(time.time() - t_start, 2)}s)")


if __name__ == "__main__":
    main()
