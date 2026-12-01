#!/usr/bin/env python3
"""Download and preprocess ApertureLab Synthetic Aperture Sonar Dataset v1.1.

Source: `idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1_1` on Hugging Face (Sept 2026).
Each 8000x3200 (200 m x 80 m at 2.5 cm/px) TDBP DRC swath includes COCO polygons for:
  - 4 Target classes (`wedge_stl`, `wedge_belly`, `truncated_cone`, `cylinder`)
  - 24 Clutter classes (`rock`, `drum`, `tire`, `barrel_oil`, `fish_trap_square`, `rock_pile`, ...)
  - Explicit down-range acoustic `shadow` polygons in `annotation['attributes']['shadow']`!

Outputs under `--out-dir`:
  - `raw/`             : Downloaded `*_tdbp_drc.tif` and `*_tdbp_coco.json` swaths
  - `yolo/`            : 640x640 SAS detection tiles (`target` vs `clutter_object` or 4-class targets) + `aperturelab.yaml`
  - `chips/shadow_roi/`: Wide native-aspect-ratio crops spanning highlight + full down-range acoustic shadow!
  - `chips/tight_sq/`  : Tight highlight-centered square crops (ablates shadow context & aspect ratio)
  - `chips/multichan/` : 3-channel acoustic stack (DRC log intensity, local speckle std, cross-range/range gradient)
  - `swaths_preview/`  : Downsampled full-swath images (1036 px wide) for `V*` full-swath vs. chip testing
  - `metadata.json`    : Complete manifest for YOLOv7, Clipstral, and DINOv2 evaluation
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from huggingface_hub import HfApi, hf_hub_download
import numpy as np
from PIL import Image
import tifffile
from tqdm import tqdm
import yaml

REPO_ID = "idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1_1"
TARGET_NAMES = ["wedge_stl", "wedge_belly", "truncated_cone", "cylinder"]

APERTURELAB_PROMPTS = {
    "target_vs_clutter": {
        "target_short": "underwater naval mine target",
        "clutter_short": "natural seafloor rock boulder clutter",
        "target_phenomenology": (
            "High-resolution synthetic aperture sonar snippet showing a smooth, symmetric man-made "
            "geometric mine target (cylinder, truncated cone, or faceted wedge) producing a crisp "
            "specular highlight edge on the left and casting a clean, straight-edged elongated dark "
            "acoustic shadow down-range to the right."
        ),
        "clutter_phenomenology": (
            "High-resolution synthetic aperture sonar snippet showing irregular natural seabed rock, "
            "boulder, or rough clutter with jagged, diffuse acoustic backscatter and an uneven, "
            "rounded or fragmented down-range shadow."
        ),
    },
    "target_subtypes": {
        "wedge_stl": {
            "short": "stealthy faceted wedge mine",
            "phenomenology": (
                "Synthetic aperture sonar target snippet of a low-profile angular faceted wedge object "
                "with sharp planar highlight facets and a triangular pointed down-range acoustic shadow."
            ),
        },
        "wedge_belly": {
            "short": "rounded belly wedge target",
            "phenomenology": (
                "Synthetic aperture sonar target snippet of a broad wedge-shaped bottom object with "
                "a curved belly echo highlight and a wide tapering wedge shadow extending to the right."
            ),
        },
        "truncated_cone": {
            "short": "truncated cone frustum mine",
            "phenomenology": (
                "Synthetic aperture sonar target snippet of a circular truncated-cone bottom object "
                "showing a curved crescent front highlight, circular top rim echo, and a symmetric "
                "trapezoidal down-range acoustic shadow."
            ),
        },
        "cylinder": {
            "short": "elongated cylindrical mine or torpedo casing",
            "phenomenology": (
                "Synthetic aperture sonar target snippet of an elongated cylindrical object showing a "
                "bright linear side-wall highlight bar and a long rectangular parallel-sided dark "
                "acoustic shadow down-range."
            ),
        },
    },
}


def to_u8_drc(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        arr = arr[..., 0]
    f = arr.astype(np.float32)
    sub = f[::4, ::4]
    sub_fin = sub[np.isfinite(sub)]
    if sub_fin.size == 0:
        return np.zeros_like(f, dtype=np.uint8)
    lo, hi = np.percentile(sub_fin, [0.2, 99.8])
    norm = np.clip(np.nan_to_num((f - lo) / (hi - lo + 1e-6), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def make_multichannel(u8_gray: np.ndarray) -> np.ndarray:
    f = u8_gray.astype(np.float32) / 255.0
    mean_loc = cv2.blur(f, (9, 9))
    sq_loc = cv2.blur(f * f, (9, 9))
    std_loc = np.sqrt(np.maximum(sq_loc - mean_loc * mean_loc, 0.0))
    s_lo, s_hi = np.percentile(std_loc, [1.0, 99.0])
    std_u8 = (np.clip((std_loc - s_lo) / (s_hi - s_lo + 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)

    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)  # range-direction highlight->shadow step
    g_lo, g_hi = np.percentile(np.abs(gx), [1.0, 99.0])
    gx_u8 = (np.clip((np.abs(gx) - g_lo) / (g_hi - g_lo + 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.stack([u8_gray, std_u8, gx_u8], axis=-1)


def shadow_inclusive_bbox(ann: dict, W: int, H: int) -> Tuple[float, float, float, float]:
    bx, by, bw, bh = ann["bbox"]
    x1, y1, x2, y2 = bx, by, bx + bw, by + bh
    attrs = ann.get("attributes") or {}
    shadow_polys = attrs.get("shadow") or []
    for poly in shadow_polys:
        if len(poly) >= 4:
            xs = poly[0::2]
            ys = poly[1::2]
            x1 = min(x1, min(xs))
            y1 = min(y1, min(ys))
            x2 = max(x2, max(xs))
            y2 = max(y2, max(ys))
    return (
        max(0.0, x1),
        max(0.0, y1),
        min(float(W), x2),
        min(float(H), y2),
    )


def prepare_aperturelab(out_dir: Path, max_scenes: int = 48, hf_token: Optional[str] = None) -> Path:
    from huggingface_hub import snapshot_download

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=hf_token)
    info = api.dataset_info(REPO_ID)
    coco_files = sorted(
        s.rfilename for s in (info.siblings or []) if s.rfilename.endswith("_tdbp_coco.json")
    )
    selected_cocos = coco_files[:max_scenes]
    wanted = []
    for c_rel in selected_cocos:
        wanted.append(c_rel)
        wanted.append(c_rel.replace("_tdbp_coco.json", "_tdbp_drc.tif"))
    print(f"[ApertureLab] Parallel-downloading {len(selected_cocos)} SAS swaths from {REPO_ID}...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=wanted,
        max_workers=8,
        token=hf_token,
    )

    # Deterministic 70 / 15 / 15 scene split
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(selected_cocos))
    n = len(selected_cocos)
    n_tr = int(round(0.70 * n))
    n_va = int(round(0.15 * n))
    scene_splits: Dict[int, str] = {}
    for rank, sidx in enumerate(perm):
        if rank < n_tr:
            scene_splits[int(sidx)] = "train"
        elif rank < n_tr + n_va:
            scene_splits[int(sidx)] = "val"
        else:
            scene_splits[int(sidx)] = "test"

    yolo_dir = out_dir / "yolo"
    for sp in ("train", "val", "test"):
        (yolo_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    for sub in ("shadow_roi", "tight_sq", "multichan"):
        (out_dir / "chips" / sub).mkdir(parents=True, exist_ok=True)
    (out_dir / "swaths_preview").mkdir(parents=True, exist_ok=True)

    # YOLO classes: 0 = man_made_target (cats 1..4), 1 = placed_clutter_or_large_rock
    yolo_names = ["target", "clutter"]
    tile_size = 640

    chips_meta: List[dict] = []
    swaths_meta: List[dict] = []
    yolo_tile_count = 0

    for sidx, coco_rel in enumerate(tqdm(selected_cocos, desc="ApertureLab swaths")):
        tif_rel = coco_rel.replace("_tdbp_coco.json", "_tdbp_drc.tif")
        coco_path = raw_dir / coco_rel
        tif_path = raw_dir / tif_rel

        coco = json.loads(coco_path.read_text())
        cat_map = {c["id"]: c for c in coco["categories"]}
        arr = tifffile.imread(str(tif_path))
        u8 = to_u8_drc(arr)
        H, W = u8.shape
        rgb_gray = np.stack([u8, u8, u8], axis=-1)

        split = scene_splits[sidx]
        scene_name = coco["images"][0].get("scene", f"si_{sidx:04d}")

        # Save a 1036-px wide full-swath preview for V* full-scene evaluation
        scale = 1036.0 / float(W)
        prev_h = max(28, int(round(H * scale)))
        prev_u8 = cv2.resize(u8, (1036, prev_h), interpolation=cv2.INTER_AREA)
        prev_rel = f"swaths_preview/{scene_name}.png"
        Image.fromarray(np.stack([prev_u8, prev_u8, prev_u8], axis=-1)).save(out_dir / prev_rel)

        anns = coco.get("annotations", [])
        targets = [a for a in anns if cat_map[a["category_id"]]["supercategory"] == "target"]
        placed_clutter = [
            a
            for a in anns
            if cat_map[a["category_id"]]["supercategory"] == "clutter"
            and (a.get("attributes") or {}).get("source") == "placed_object"
        ]
        rocks = [
            a
            for a in anns
            if cat_map[a["category_id"]]["name"] == "rock" and a.get("area", 0) >= 600.0
        ]
        rng.shuffle(rocks)
        sampled_clutter = placed_clutter + rocks[: max(4, 2 * max(1, len(targets)))]

        swaths_meta.append(
            {
                "scene": scene_name,
                "split": split,
                "preview_path": prev_rel,
                "has_target": len(targets) > 0,
                "target_subtypes": sorted({cat_map[t["category_id"]]["name"] for t in targets}),
                "num_targets": len(targets),
                "num_placed_clutter": len(placed_clutter),
            }
        )

        # Extract chips for all targets + sampled hard clutter (placed clutter + large boulders)
        for role_group, group_anns in (("target", targets), ("clutter", sampled_clutter)):
            for a in group_anns:
                cname = cat_map[a["category_id"]]["name"]
                bx, by, bw, bh = a["bbox"]
                sx1, sy1, sx2, sy2 = shadow_inclusive_bbox(a, W, H)

                # 1. Highlight + full shadow native-aspect-ratio ROI (+28 px acoustic seabed margin)
                margin = 28
                rx1 = int(max(0, round(sx1 - margin)))
                ry1 = int(max(0, round(sy1 - margin)))
                rx2 = int(min(W, round(sx2 + margin)))
                ry2 = int(min(H, round(sy2 + margin)))
                if rx2 - rx1 < 24 or ry2 - ry1 < 24:
                    continue

                # 2. Tight highlight-centered square crop (no elongated shadow tail)
                side = int(max(64, round(max(bw, bh) * 1.5)))
                cx, cy = bx + 0.5 * bw, by + 0.5 * bh
                tx1 = int(max(0, min(W - side, round(cx - 0.5 * side))))
                ty1 = int(max(0, min(H - side, round(cy - 0.5 * side))))
                tx2, ty2 = min(W, tx1 + side), min(H, ty1 + side)

                chip_id = f"{scene_name}_ann{a['id']}_{role_group}_{cname}"
                Image.fromarray(rgb_gray[ry1:ry2, rx1:rx2]).save(out_dir / "chips" / "shadow_roi" / f"{chip_id}.png")
                Image.fromarray(rgb_gray[ty1:ty2, tx1:tx2]).save(out_dir / "chips" / "tight_sq" / f"{chip_id}.png")
                Image.fromarray(make_multichannel(u8[ry1:ry2, rx1:rx2])).save(
                    out_dir / "chips" / "multichan" / f"{chip_id}.png"
                )

                chips_meta.append(
                    {
                        "chip_id": chip_id,
                        "scene": scene_name,
                        "split": split,
                        "binary_role": role_group,
                        "binary_id": 1 if role_group == "target" else 0,
                        "fine_class": cname,
                        "clutter_source": (a.get("attributes") or {}).get("source", "target"),
                        "shadow_length_m": (a.get("attributes") or {}).get("shadow_length_m", 0.0),
                        "roi_wh": [rx2 - rx1, ry2 - ry1],
                        "shadow_roi_path": f"chips/shadow_roi/{chip_id}.png",
                        "tight_sq_path": f"chips/tight_sq/{chip_id}.png",
                        "multichan_path": f"chips/multichan/{chip_id}.png",
                    }
                )

        # Build 640x640 YOLOv7 tiles centered around targets and placed clutter (with random jitter)
        tile_centers = []
        for a in targets + placed_clutter[:6]:
            bx, by, bw, bh = a["bbox"]
            jx = int(rng.randint(-140, 141))
            jy = int(rng.randint(-140, 141))
            ox = int(np.clip(round(bx + 0.5 * bw - tile_size // 2 + jx), 0, W - tile_size))
            oy = int(np.clip(round(by + 0.5 * bh - tile_size // 2 + jy), 0, H - tile_size))
            tile_centers.append((ox, oy))
        if not tile_centers:
            tile_centers.append((int(rng.randint(0, W - tile_size)), int(rng.randint(0, H - tile_size))))

        all_detectable = targets + placed_clutter + rocks[:40]
        for tidx, (ox, oy) in enumerate(tile_centers):
            tile_rgb = rgb_gray[oy : oy + tile_size, ox : ox + tile_size]
            lines = []
            for a in all_detectable:
                # Include highlight+shadow envelope up to 240 px so detector learns shadow cue too, or highlight bbox
                bx, by, bw, bh = a["bbox"]
                cx_a, cy_a = bx + 0.5 * bw, by + 0.5 * bh
                if not (ox + 8 <= cx_a <= ox + tile_size - 8 and oy + 8 <= cy_a <= oy + tile_size - 8):
                    continue
                lx1 = max(0.0, bx - ox)
                ly1 = max(0.0, by - oy)
                lx2 = min(float(tile_size), bx + bw - ox)
                ly2 = min(float(tile_size), by + bh - oy)
                if lx2 - lx1 < 6 or ly2 - ly1 < 6:
                    continue
                is_tgt = cat_map[a["category_id"]]["supercategory"] == "target"
                cls_idx = 0 if is_tgt else 1
                xc = (0.5 * (lx1 + lx2)) / tile_size
                yc = (0.5 * (ly1 + ly2)) / tile_size
                wn = (lx2 - lx1) / tile_size
                hn = (ly2 - ly1) / tile_size
                lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            tname = f"{scene_name}_tile{tidx:02d}"
            Image.fromarray(tile_rgb).save(yolo_dir / "images" / split / f"{tname}.jpg", quality=95)
            (yolo_dir / "labels" / split / f"{tname}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            yolo_tile_count += 1

    yaml_path = yolo_dir / "aperturelab.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "train": str((yolo_dir / "images" / "train").resolve()),
                "val": str((yolo_dir / "images" / "val").resolve()),
                "test": str((yolo_dir / "images" / "test").resolve()),
                "nc": len(yolo_names),
                "names": yolo_names,
            },
            sort_keys=False,
        )
    )

    meta_path = out_dir / "metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "dataset": "ApertureLab_SAS_v1.1",
                "num_swaths": len(swaths_meta),
                "num_chips": len(chips_meta),
                "num_yolo_tiles": yolo_tile_count,
                "target_subtypes": TARGET_NAMES,
                "yolo_classes": yolo_names,
                "yolo_yaml": str(yaml_path.resolve()),
                "prompts": APERTURELAB_PROMPTS,
                "swaths": swaths_meta,
                "chips": chips_meta,
            },
            indent=2,
        )
    )
    print(
        f"[ApertureLab] Saved {len(swaths_meta)} swaths, {len(chips_meta)} target/clutter chips, "
        f"and {yolo_tile_count} YOLOv7 tiles -> {meta_path}"
    )
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("sas_experiments/data/aperturelab_sas"))
    parser.add_argument("--max-scenes", type=int, default=48, help="Number of 8000x3200 SAS swaths to pull")
    args = parser.parse_args()
    prepare_aperturelab(args.out_dir, max_scenes=args.max_scenes, hf_token=os.environ.get("HF_TOKEN"))


if __name__ == "__main__":
    main()
