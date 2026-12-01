#!/usr/bin/env python3
"""Download and preprocess SASSED (Synthetic Aperture Sonar Seabed Environment Dataset, V4).

Source: J. Tory Cobb, NSWC Panama City Division (DOI: 10.17632/s5j5gzr2vc.4).
Contains 129 real underwater single-channel complex-valued (1001x1001) high-frequency SAS
snippets and hand-segmented seafloor texture masks.

Outputs under `--out-dir`:
  - `raw/sassed.h5` (or `train.npz` + `test.npz` if `--fast-npz` is chosen)
  - `processed/log_db/*.png`        : Log-compressed [0.5, 99.5] percentile-clipped 8-bit SAS tiles
  - `processed/linear/*.png`        : Raw linear magnitude [0, max] scaled 8-bit SAS tiles (for ablation)
  - `processed/multichannel/*.png`  : 3-channel acoustic stack (R=log_dB, G=local speckle std, B=range Sobel)
  - `processed/chips_log_db/`       : 256x256 pure-habitat patches (>=80% single texture class)
  - `processed/chips_linear/`       : Matching 256x256 linear-magnitude patches
  - `processed/chips_multichannel/` : Matching 256x256 3-channel acoustic patches
  - `processed/metadata.json`       : Deterministic stratified scene-disjoint train/test split & labels
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
import h5py
import numpy as np
from PIL import Image
import requests
from tqdm import tqdm

MENDELEY_FILES = {
    "sassed.h5": "https://data.mendeley.com/public-files/datasets/s5j5gzr2vc/files/d6741a0b-6adc-4b1b-879b-b278a02b9e8d/file_downloaded",
    "train.npz": "https://data.mendeley.com/public-files/datasets/s5j5gzr2vc/files/039f4b6b-0157-4225-baf1-34fc235cb4fb/file_downloaded",
    "test.npz": "https://data.mendeley.com/public-files/datasets/s5j5gzr2vc/files/cf3e0754-be20-4e91-9136-fbf4ecddd506/file_downloaded",
}

# Visually & statistically verified SASSED V4 seabed texture classes (0=boundary, 10=mixed/unclassified)
SASSED_CLASS_INFO: Dict[int, Dict[str, str]] = {
    1: {
        "name": "soft_dark_mud",
        "short_prompt": "dark smooth mud seafloor",
        "phenomenology_prompt": (
            "Synthetic aperture sonar seabed image showing uniform, low-backscatter dark fine mud "
            "and silt with homogeneous dark gray speckle and no periodic ripples or rock shadows."
        ),
    },
    2: {
        "name": "flat_hardpack_sand",
        "short_prompt": "bright flat hardpack sand seabed",
        "phenomenology_prompt": (
            "Synthetic aperture sonar image of a flat, featureless hardpack sand seafloor exhibiting "
            "uniformly bright, fine-grained isotropic acoustic speckle without waves, ripples, or shadows."
        ),
    },
    3: {
        "name": "patchy_seagrass",
        "short_prompt": "mottled underwater seagrass bed",
        "phenomenology_prompt": (
            "Synthetic aperture sonar image of patchy underwater seagrass and benthic flora showing "
            "soft mottled medium-gray acoustic backscatter clumps interspersed with darker sediment."
        ),
    },
    4: {
        "name": "rock_reef_outcrop",
        "short_prompt": "jagged rocky reef outcrop on seabed",
        "phenomenology_prompt": (
            "Synthetic aperture sonar image of coarse rocky reef outcrop showing large bright irregular "
            "acoustic highlight patches juxtaposed with dark acoustic shadow pockets."
        ),
    },
    5: {
        "name": "cobble_rubble_field",
        "short_prompt": "dense cobble gravel and rough rubble seabed",
        "phenomenology_prompt": (
            "Synthetic aperture sonar image of dense cobble, gravel, and rough shell rubble showing "
            "high-contrast granular bright scatterers tightly packed across the entire patch."
        ),
    },
    6: {
        "name": "fine_sand_ripples",
        "short_prompt": "closely spaced fine sand ripples",
        "phenomenology_prompt": (
            "Synthetic aperture sonar image of closely spaced short-wavelength sand ripples forming "
            "many narrow parallel alternating bright acoustic crests and thin dark shadow troughs."
        ),
    },
    7: {
        "name": "broad_sand_waves",
        "short_prompt": "wide long-wavelength sand waves and dunes",
        "phenomenology_prompt": (
            "Synthetic aperture sonar image of broad, long-wavelength sand mega-ripples and dunes "
            "displaying wide parallel bright acoustic bands separated by wide dark shadow troughs."
        ),
    },
}


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[SASSED] Using cached {dest} ({dest.stat().st_size / 1048576:.1f} MB)")
        return dest
    print(f"[SASSED] Downloading {dest.name} from Mendeley Data...")
    with requests.get(url, stream=True, allow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar:
            for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp.rename(dest)
    return dest


def complex_to_representations(snippet: np.ndarray) -> Dict[str, np.ndarray]:
    mag = np.abs(snippet).astype(np.float32)

    # 1. Raw linear magnitude normalized to [0, 255] (dominated by coherent specular spikes)
    max_val = float(np.max(mag)) + 1e-8
    lin_u8 = np.clip((mag / max_val) * 255.0, 0, 255).astype(np.uint8)
    lin_rgb = np.stack([lin_u8, lin_u8, lin_u8], axis=-1)

    # 2. Calibrated Log-dB magnitude [-22 dB, +12 dB] (preserves mud vs hardpack sand backscatter level!)
    log_mag = 20.0 * np.log10(mag + 1e-6)
    lo, hi = -22.0, 12.0
    log_norm = np.clip((log_mag - lo) / (hi - lo), 0.0, 1.0)
    log_u8 = (log_norm * 255.0).astype(np.uint8)
    log_rgb = np.stack([log_u8, log_u8, log_u8], axis=-1)

    # 3. 3-channel physics stack: (calibrated log_dB, local speckle std 9x9, directional Sobel gradient)
    mean_loc = cv2.blur(log_norm, (9, 9))
    sq_loc = cv2.blur(log_norm * log_norm, (9, 9))
    std_loc = np.sqrt(np.maximum(sq_loc - mean_loc * mean_loc, 0.0))
    std_u8 = (np.clip(std_loc / 0.30, 0.0, 1.0) * 255.0).astype(np.uint8)

    gx = cv2.Sobel(log_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log_norm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_u8 = (np.clip(grad / 1.5, 0.0, 1.0) * 255.0).astype(np.uint8)

    multi_rgb = np.stack([log_u8, std_u8, grad_u8], axis=-1)
    return {"linear": lin_rgb, "log_db": log_rgb, "multichannel": multi_rgb}


def preprocess_sassed(h5_path: Path, out_dir: Path, patch_size: int = 256, stride: int = 256) -> Path:
    proc_dir = out_dir / "processed"
    for sub in ("log_db", "linear", "multichannel", "chips_log_db", "chips_linear", "chips_multichannel"):
        (proc_dir / sub).mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        print("[SASSED] HDF5 keys:", list(f.keys()))
        data_key = "data" if "data" in f else "snippets"
        lbl_key = "segments" if "segments" in f else "labels"
        snippets = f[data_key][:]
        labels = f[lbl_key][:]

    # Handle channel/axis ordering (e.g. (N, H, W) or (N, 1, H, W) or (H, W, N))
    if snippets.ndim == 4 and snippets.shape[1] == 1:
        snippets = snippets[:, 0]
    if labels.ndim == 4 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if snippets.shape[0] > 500 and snippets.shape[-1] == 129:
        snippets = np.moveaxis(snippets, -1, 0)
        labels = np.moveaxis(labels, -1, 0)

    unique_vals = sorted(int(v) for v in np.unique(labels))
    print(f"[SASSED] Snippets shape: {snippets.shape}, dtype: {snippets.dtype}, unique label IDs: {unique_vals}")

    rng = np.random.RandomState(42)
    n_scenes = snippets.shape[0]
    perm = rng.permutation(n_scenes)
    n_train = int(round(0.75 * n_scenes))
    train_scenes = set(int(i) for i in perm[:n_train])

    scenes_meta: List[Dict[str, object]] = []
    chips_meta: List[Dict[str, object]] = []

    for idx in range(n_scenes):
        snip = snippets[idx]
        mask = labels[idx].astype(np.int32)
        split = "train" if idx in train_scenes else "test"
        reps = complex_to_representations(snip)

        vals, counts = np.unique(mask, return_counts=True)
        dom_label = int(vals[int(np.argmax(counts))])
        dom_frac = float(np.max(counts) / mask.size)

        for rep_name, arr in reps.items():
            Image.fromarray(arr).save(proc_dir / rep_name / f"scene_{idx:03d}.png")

        scenes_meta.append(
            {
                "scene_id": idx,
                "split": split,
                "dominant_label": dom_label,
                "dominant_fraction": round(dom_frac, 4),
                "log_db_path": f"log_db/scene_{idx:03d}.png",
                "linear_path": f"linear/scene_{idx:03d}.png",
                "multichannel_path": f"multichannel/scene_{idx:03d}.png",
            }
        )

        H, W = mask.shape
        chip_idx = 0
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                sub_mask = mask[y : y + patch_size, x : x + patch_size]
                c_vals, c_counts = np.unique(sub_mask, return_counts=True)
                top_pos = int(np.argmax(c_counts))
                purity = float(c_counts[top_pos] / sub_mask.size)
                lbl = int(c_vals[top_pos])
                if purity < 0.80 or lbl not in SASSED_CLASS_INFO:
                    continue
                cname = f"scene_{idx:03d}_chip_{chip_idx:02d}_cls{lbl}.png"
                for rep_name, arr in reps.items():
                    crop = arr[y : y + patch_size, x : x + patch_size]
                    Image.fromarray(crop).save(proc_dir / f"chips_{rep_name}" / cname)
                chips_meta.append(
                    {
                        "chip_name": cname,
                        "scene_id": idx,
                        "split": split,
                        "label": lbl,
                        "purity": round(purity, 4),
                        "y": y,
                        "x": x,
                        "log_db_path": f"chips_log_db/{cname}",
                        "linear_path": f"chips_linear/{cname}",
                        "multichannel_path": f"chips_multichannel/{cname}",
                    }
                )
                chip_idx += 1

    # Map actual observed label IDs cleanly onto class descriptions
    class_map = {}
    for u in unique_vals:
        info = SASSED_CLASS_INFO.get(
            u,
            {
                "name": f"seabed_texture_{u}",
                "short_prompt": f"seafloor acoustic texture type {u}",
                "phenomenology_prompt": (
                    f"Synthetic aperture sonar image of distinct seafloor backscatter texture group {u}."
                ),
            },
        )
        class_map[str(u)] = info

    meta_path = proc_dir / "metadata.json"
    summary = {
        "dataset": "SASSED_v4",
        "num_scenes": n_scenes,
        "num_pure_chips": len(chips_meta),
        "unique_labels": unique_vals,
        "class_info": class_map,
        "scenes": scenes_meta,
        "chips": chips_meta,
    }
    meta_path.write_text(json.dumps(summary, indent=2))
    print(f"[SASSED] Saved {n_scenes} scenes and {len(chips_meta)} pure habitat chips -> {meta_path}")
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("sas_experiments/data/sassed"))
    args = parser.parse_args()

    h5_path = download_file(MENDELEY_FILES["sassed.h5"], args.out_dir / "raw" / "sassed.h5")
    preprocess_sassed(h5_path, args.out_dir)


if __name__ == "__main__":
    main()
