#!/usr/bin/env python3
"""Download and preprocess SCTD 1.0 (Sonar Common Target Detection Dataset).

Source: MingqiangNing/SCTD (IEEE TGRS 2021) — 497 field images collected by
interferometric SAS (InSAS), Side-Scan Sonar (SSS), and Forward-Looking Sonar (FLS)
with 596 bounding boxes across 3 classes: `aircraft`, `human`, and `ship`.

Outputs under `--out-dir`:
  - `raw/SCTD.zip` and extracted Pascal-VOC dataset
  - `yolo/` : YOLOv7-ready directory (`images/{train,val,test}`, `labels/{train,val,test}`, `sctd.yaml`)
  - `chips/`: Cropped target ROIs (both tight bbox + 40% acoustic context margin) & negative background chips
  - `metadata.json`: Full scene + ROI manifest for Clipstral, DINOv2, and YOLOv7 evaluation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image
import requests
from tqdm import tqdm
import yaml

SCTD_ZIP_URL = "https://raw.githubusercontent.com/MingqiangNing/SCTD/master/SCTD.zip"
SCTD_CLASSES = ["aircraft", "human", "ship"]
CLASS_ALIASES = {
    "aircraft": "aircraft",
    "plane": "aircraft",
    "airplane": "aircraft",
    "aeroplane": "aircraft",
    "human": "human",
    "person": "human",
    "victim": "human",
    "body": "human",
    "drowning": "human",
    "ship": "ship",
    "boat": "ship",
    "wreck": "ship",
    "shipwreck": "ship",
}

SCTD_PROMPTS: Dict[str, Dict[str, str]] = {
    "aircraft": {
        "short": "sunken aircraft wreck",
        "phenomenology": (
            "Underwater synthetic aperture or side-scan sonar image showing a sunken aircraft wreck "
            "with symmetric swept wing and fuselage bright acoustic highlights casting sharp geometric "
            "wing-shaped dark acoustic shadows across the seabed."
        ),
    },
    "human": {
        "short": "submerged human body on the seafloor",
        "phenomenology": (
            "Underwater high-resolution sonar image showing a compact, elongated submerged human figure "
            "or torso-and-limb acoustic highlight resting on the bottom with a short, narrow down-range "
            "acoustic shadow."
        ),
    },
    "ship": {
        "short": "sunken shipwreck hull on the seabed",
        "phenomenology": (
            "Underwater synthetic aperture or side-scan sonar image showing a large elongated sunken "
            "shipwreck hull with strong linear keel and deckhouse specular echoes and a broad, deep "
            "dark acoustic shadow cast down-range across the sediment."
        ),
    },
    "background": {
        "short": "empty sandy or muddy seafloor background",
        "phenomenology": (
            "Underwater sonar image showing uninterrupted natural seafloor sediment and acoustic speckle "
            "clutter with no man-made wreck structure, hull, wings, or prominent geometric shadow."
        ),
    },
}


def download_sctd(zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists() and zip_path.stat().st_size > 50_000_000:
        print(f"[SCTD] Using cached {zip_path} ({zip_path.stat().st_size / 1048576:.1f} MB)")
        return zip_path
    print("[SCTD] Downloading SCTD.zip (79.3 MB) from GitHub...")
    with requests.get(SCTD_ZIP_URL, stream=True, allow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        tmp = zip_path.with_suffix(".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="SCTD.zip") as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp.rename(zip_path)
    return zip_path


def parse_voc_xml(xml_path: Path) -> List[Tuple[str, List[float]]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes: List[Tuple[str, List[float]]] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        cname = CLASS_ALIASES.get(raw_name)
        if cname is None:
            for k, v in CLASS_ALIASES.items():
                if k in raw_name:
                    cname = v
                    break
        if cname is None:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        xmin = float(bb.findtext("xmin", "0"))
        ymin = float(bb.findtext("ymin", "0"))
        xmax = float(bb.findtext("xmax", "0"))
        ymax = float(bb.findtext("ymax", "0"))
        if xmax > xmin + 2 and ymax > ymin + 2:
            boxes.append((cname, [xmin, ymin, xmax, ymax]))
    return boxes


def box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def prepare_sctd(out_dir: Path) -> Path:
    raw_dir = out_dir / "raw"
    zip_path = download_sctd(raw_dir / "SCTD.zip")
    unpack_dir = raw_dir / "unpacked"
    if not unpack_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(unpack_dir)

    xml_files = sorted(unpack_dir.rglob("*.xml"))
    img_index: Dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG"):
        for p in unpack_dir.rglob(ext):
            img_index[p.stem] = p

    records = []
    for xp in xml_files:
        ip = img_index.get(xp.stem)
        if ip is None:
            continue
        boxes = parse_voc_xml(xp)
        if not boxes:
            continue
        with Image.open(ip) as im:
            W, H = im.size
        primary_cls = boxes[0][0]
        records.append({"stem": xp.stem, "img_path": ip, "width": W, "height": H, "boxes": boxes, "primary_class": primary_cls})

    print(f"[SCTD] Matched {len(records)} annotated sonar scenes.")

    # Stratified deterministic 70 / 15 / 15 split by primary class
    rng = np.random.RandomState(42)
    by_cls: Dict[str, List[dict]] = {c: [] for c in SCTD_CLASSES}
    for r in records:
        by_cls[r["primary_class"]].append(r)

    for c, items in by_cls.items():
        perm = rng.permutation(len(items))
        n = len(items)
        n_tr = int(round(0.70 * n))
        n_va = int(round(0.15 * n))
        for rank, idx in enumerate(perm):
            if rank < n_tr:
                items[idx]["split"] = "train"
            elif rank < n_tr + n_va:
                items[idx]["split"] = "val"
            else:
                items[idx]["split"] = "test"

    yolo_dir = out_dir / "yolo"
    chips_dir = out_dir / "chips"
    for sp in ("train", "val", "test"):
        (yolo_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    (chips_dir / "context").mkdir(parents=True, exist_ok=True)
    (chips_dir / "tight").mkdir(parents=True, exist_ok=True)
    (chips_dir / "background").mkdir(parents=True, exist_ok=True)

    scenes_out = []
    chips_out = []

    for rec in records:
        sp = rec["split"]
        stem = rec["stem"]
        W, H = rec["width"], rec["height"]
        im = Image.open(rec["img_path"]).convert("RGB")
        dst_img = yolo_dir / "images" / sp / f"{stem}.jpg"
        im.save(dst_img, quality=95)

        lbl_lines = []
        gt_boxes_xyxy = []
        for obj_idx, (cname, (x1, y1, x2, y2)) in enumerate(rec["boxes"]):
            x1, y1 = max(0.0, min(W - 1.0, x1)), max(0.0, min(H - 1.0, y1))
            x2, y2 = max(x1 + 1.0, min(float(W), x2)), max(y1 + 1.0, min(float(H), y2))
            gt_boxes_xyxy.append([x1, y1, x2, y2])
            cid = SCTD_CLASSES.index(cname)
            xc = ((x1 + x2) * 0.5) / W
            yc = ((y1 + y2) * 0.5) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            lbl_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            # Save tight crop & 40%-padded context crop (captures surrounding shadow + seabed)
            bw_px, bh_px = x2 - x1, y2 - y1
            pad_x, pad_y = 0.40 * bw_px, 0.40 * bh_px
            cx1, cy1 = int(max(0, round(x1 - pad_x))), int(max(0, round(y1 - pad_y)))
            cx2, cy2 = int(min(W, round(x2 + pad_x))), int(min(H, round(y2 + pad_y)))
            tx1, ty1, tx2, ty2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

            chip_id = f"{stem}_obj{obj_idx}_{cname}"
            im.crop((cx1, cy1, cx2, cy2)).save(chips_dir / "context" / f"{chip_id}.png")
            im.crop((tx1, ty1, tx2, ty2)).save(chips_dir / "tight" / f"{chip_id}.png")
            chips_out.append(
                {
                    "chip_id": chip_id,
                    "scene_stem": stem,
                    "split": sp,
                    "label": cname,
                    "class_id": cid,
                    "area_ratio": round((bw_px * bh_px) / float(W * H), 5),
                    "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "context_path": f"chips/context/{chip_id}.png",
                    "tight_path": f"chips/tight/{chip_id}.png",
                }
            )

        # Extract 1 background negative patch per scene if space permits (IoU < 0.02 with all targets)
        bg_side = max(96, min(224, min(W, H) // 3))
        for _ in range(25):
            if W <= bg_side + 4 or H <= bg_side + 4:
                break
            bx1 = float(rng.randint(0, W - bg_side))
            by1 = float(rng.randint(0, H - bg_side))
            cand = [bx1, by1, bx1 + bg_side, by1 + bg_side]
            if all(box_iou(cand, g) < 0.02 for g in gt_boxes_xyxy):
                bg_id = f"{stem}_bg0"
                im.crop((int(bx1), int(by1), int(bx1 + bg_side), int(by1 + bg_side))).save(
                    chips_dir / "background" / f"{bg_id}.png"
                )
                chips_out.append(
                    {
                        "chip_id": bg_id,
                        "scene_stem": stem,
                        "split": sp,
                        "label": "background",
                        "class_id": 3,
                        "area_ratio": round((bg_side * bg_side) / float(W * H), 5),
                        "bbox_xyxy": cand,
                        "context_path": f"chips/background/{bg_id}.png",
                        "tight_path": f"chips/background/{bg_id}.png",
                    }
                )
                break

        (yolo_dir / "labels" / sp / f"{stem}.txt").write_text("\n".join(lbl_lines) + "\n")
        scenes_out.append(
            {
                "stem": stem,
                "split": sp,
                "image_path": f"yolo/images/{sp}/{stem}.jpg",
                "width": W,
                "height": H,
                "primary_class": rec["primary_class"],
                "primary_class_id": SCTD_CLASSES.index(rec["primary_class"]),
                "objects": [{"label": c, "bbox_xyxy": [round(v, 1) for v in b]} for c, b in rec["boxes"]],
            }
        )

    yolo_yaml = {
        "train": str((yolo_dir / "images" / "train").resolve()),
        "val": str((yolo_dir / "images" / "val").resolve()),
        "test": str((yolo_dir / "images" / "test").resolve()),
        "nc": len(SCTD_CLASSES),
        "names": SCTD_CLASSES,
    }
    yaml_path = yolo_dir / "sctd.yaml"
    yaml_path.write_text(yaml.safe_dump(yolo_yaml, sort_keys=False))

    meta_path = out_dir / "metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "dataset": "SCTD_1.0",
                "classes": SCTD_CLASSES,
                "prompts": SCTD_PROMPTS,
                "num_scenes": len(scenes_out),
                "num_chips": len(chips_out),
                "yolo_yaml": str(yaml_path.resolve()),
                "scenes": scenes_out,
                "chips": chips_out,
            },
            indent=2,
        )
    )
    print(f"[SCTD] Prepared {len(scenes_out)} YOLO scenes & {len(chips_out)} chips -> {meta_path}")
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("sas_experiments/data/sctd"))
    args = parser.parse_args()
    prepare_sctd(args.out_dir)


if __name__ == "__main__":
    main()
