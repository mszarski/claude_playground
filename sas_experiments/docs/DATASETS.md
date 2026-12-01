# Sonar & Synthetic Aperture Sonar (SAS) Dataset Catalog

This document catalogs publicly documented **Synthetic Aperture Sonar (SAS)**, **Side-Scan Sonar (SSS)**, **Forward-Looking Sonar (FLS)**, and **Sonar–Language / Multimodal** datasets relevant to evaluating multimodal foundation encoders (such as `mistralai/Mistral-Multimodal-Embed-1B` / Clipstral), self-supervised vision encoders (`facebook/dinov2-base`), and object detectors (`YOLOv7`).

Retrieval scripts for **all** datasets listed below—including datasets not used in our primary benchmark suite—are provided under [`scripts/datasets/`](../scripts/datasets/).

---

## Summary Matrix

| Dataset ID | Modality | Real vs. Sim | Samples / Scale | Annotations | Access | Used in Benchmark? |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`sassed`** | High-Freq SAS | **Real (Field)** | `129` complex `1001×1001` snippets | Pixel-wise seabed texture masks (7 classes) | Direct HTTP (Mendeley Data, CC BY 4.0) | **Yes** |
| **`sctd`** | InSAS + SSS + FLS | **Real (Field)** | `497` high-res images (`596` objects) | Bounding boxes (`aircraft`, `human`, `ship`) | Direct GitHub (`MingqiangNing/SCTD`) | **Yes** |
| **`aperturelab_sas_v1_1`** | Stripmap SAS (`2.5 cm`/px) | **Physics Sim (TDBP)** | `1,000` swaths (`200 m × 80 m`) | Separate target & acoustic-shadow COCO polygons + DEM | Hugging Face (`idg101/...`, ungated) | **Yes** |
| **`aperturelab_sas_v1`** | Stripmap SAS | **Physics Sim (TDBP)** | Earlier v1.0 release | Target & shadow COCO polygons | Hugging Face (`idg101/...`, ungated) | Retrieval script |
| **`airsas`** | In-Air SAS (4-mic array) | **Real (Lab Acoustic)** | `611` `.h5` complex scenes (`~86 GB`) | 4 target classes × 4 seabed/burial complexities | Figshare (`26961892`, CC BY 4.0) | Retrieval script (supports single-scene range fetch) |
| **`seafloor_ai`** | Hydrographic Backscatter + Bathymetry | **Real (Field, 62 surveys)** | `696K` tiles, `696K` captions, `7M` QA | Segmentation masks + geological text descriptions | Hugging Face (`deeprealaiml/SeafloorAI`, **manual gate**) | Retrieval script (`HF_TOKEN`) |
| **`sonarvision_v6`** | Multi-source Sonar | **Real (Curated)** | Multi-source sonar benchmarks | Detection / classification | Hugging Face (`Dinoman1221/sonarvision-multisource-v6`, **manual gate**) | Retrieval script (`HF_TOKEN`) |
| **`gavia_sss_mine`** | AUV Side-Scan Sonar | **Real (Field, 2010–2021)** | Multi-year Teledyne Gavia AUV surveys | Mine-Like Object (MLO) bounding boxes | Figshare (`24574879`, `18–377 MB` zips) | Retrieval script |
| **`ocean_instruction`** | Multi-sonar + Text | **Real (Curated)** | `26,356` sonar image–instruction pairs | Bilingual VQA & target recognition captions | Hugging Face (`zjunlp/OceanInstruction`, ungated) | Retrieval script |
| **`aperturelab_sss_v1`** | Side-Scan Sonar | **Physics Sim** | Synthetic SSS scenes | COCO object & shadow annotations | Hugging Face (`idg101/Aperture_Lab_Synthetic_Side_Scan_Sonar_v1`, ungated) | Retrieval script |
| **`seabed_objects_klsg`** | Side-Scan Sonar | **Real (Field)** | `385` ships, `62` planes, `578` seafloor | Image-level class labels | GitHub (`Jorwnpay/TGRS_BETL`) / Kaggle | Retrieval script |
| **`sss_seafloor_sediments`** | Side-Scan Sonar | **Real (Field)** | `713` tiles (`384×384` SSL + semantic masks) | Fine-grained seabed sediment masks | Zenodo (`10209445`, `~50 GB` split zip) | Retrieval script |
| **`subpipe`** | SSS + RGB + AUV Nav | **Real (Field)** | Submarine pipeline survey (`SubPipeMini2` `4.7 GB`) | SSS pipeline boxes + RGB masks + poses | Zenodo (`12666132`) | Retrieval script |
| **`uxo_acoustic_optical`** | ARIS 3000 FLS + GoPro | **Real (Field)** | `74,000+` frames across ~100 trajectories | 3 UXO targets with cross-modal pose alignment | Zenodo (`13778485`) | Retrieval script |
| **`sovis`** | Oculus M750d FLS + RGB | **Real (Field, 17 dives)** | `69,481` synced pairs + `106K` raw pings | `306` matched sonar boxes, `706` RGB boxes | Hugging Face (`weitung1121/SOVIS`, ungated) | Retrieval script |
| **`ai4shipwrecks`** | AUV Side-Scan Sonar | **Real (Field)** | Thunder Bay National Marine Sanctuary | Binary shipwreck & debris segmentation masks | University of Michigan / GitHub scripts | Retrieval script |

---

## 1. Primary Benchmark Datasets (Pulled & Evaluated)

### 1.1 SASSED — Synthetic Aperture Sonar Seabed Environment Dataset
* **Curator / Origin:** J. Tory Cobb, Naval Surface Warfare Center Panama City Division (NSWC PCD), Approved for Public Release.
* **DOI / URL:** `10.17632/s5j5gzr2vc.4` — https://data.mendeley.com/datasets/s5j5gzr2vc/4
* **Format & Physics:** `129` single-channel high-frequency **complex-valued** (`I + jQ`) SAS snippets at `1001 × 1001` pixels stored in HDF5 (`snippets` complex array + `labels` integer segmentation mask), exhibiting genuine multi-look Gamma/K-distributed coherent acoustic speckle.
* **Classes:** Hand-segmented seafloor texture groups (e.g., hardpack sand, mud, sea grass, rock, sand ripple, shadow/background).
* **Why It Matters for Clipstral:** Tests whether frozen natural-image encoders can separate real underwater SAS acoustic textures, whether **log-dB dynamic-range compression** beats linear amplitude on raw complex SAS returns, and whether acoustic texture descriptions improve zero-shot text classification.
* **Pull Command:**
  ```bash
  python sas_experiments/scripts/datasets/pull_sassed.py --out-dir sas_experiments/data/sassed
  ```

### 1.2 SCTD — Sonar Common Target Detection Dataset
* **Origin:** Zhang et al., *"Self-Trained Target Detection of Radar and Sonar Images Using Automatic Deep Learning"*, IEEE TGRS 2021.
* **URL:** https://github.com/MingqiangNing/SCTD *(Note: `SCTD 3.0` with 240/450 kHz SAS at `automlresearch/SCTD-3.0` is currently under review.)*
* **Format & Physics:** `497` field sonar images collected across **interferometric SAS (InSAS)**, Side-Scan Sonar (SSS), and Forward-Looking Sonar (FLS), containing `596` Pascal-VOC annotated targets across `3` classes: `aircraft`, `human` (drowning victim), and `ship` (shipwreck).
* **Why It Matters for Clipstral & YOLOv7:** Provides real marine wreck/target bounding boxes at varying target-to-background area ratios, allowing direct comparison between a supervised detector (`YOLOv7`), frozen visual features (`DINOv2` vs. `Clipstral`), full-image vs. ROI-chip classification (`V*` small-detail test), and a **two-stage `YOLOv7 → Clipstral/DINOv2` ATR pipeline**.
* **Pull Command:**
  ```bash
  python sas_experiments/scripts/datasets/pull_sctd.py --out-dir sas_experiments/data/sctd
  ```

### 1.3 ApertureLab Synthetic SAS Dataset v1.1
* **Curator / Origin:** Isaac Gerg (Sept 2026), generated with physics-based Time-Domain Backprojection (TDBP) and Dynamic Range Compression (DRC).
* **URL:** https://huggingface.co/datasets/idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1_1
* **Format & Physics:** `1,000` georeferenced swaths (`200 m × 80 m` at `2.5 cm` pixel spacing), each accompanied by:
  * `*_tdbp_drc.tif`: DRC-processed SAS backscatter image,
  * `*_tdbp_coco.json`: COCO annotations distinguishing **target highlight footprints**, **acoustic shadow polygons**, `4` man-made target classes, and `23` rock/clutter classes,
  * `*_dem.png` & `*_rocks.csv`: Digital Elevation Model and boulder catalog.
* **Why It Matters for Clipstral & YOLOv7:** Realistically captures the core SAS Automatic Target Recognition (ATR) problem—distinguishing proud geometric targets from rock clutter using **highlight + down-range acoustic shadow geometry**, and quantifying performance on full high-res swaths vs. prescreened target chips.
* **Pull Command:**
  ```bash
  python sas_experiments/scripts/datasets/pull_aperturelab_sas.py \
    --out-dir sas_experiments/data/aperturelab_sas \
    --max-scenes 60
  ```

---

## 2. Additional Public & Gated Sonar Datasets (Cataloged & Scripted)

All remaining datasets can be inspected or downloaded via [`scripts/datasets/pull_all_catalog.py`](../scripts/datasets/pull_all_catalog.py):

```bash
# List all 16 cataloged datasets and verify live endpoint reachability
python sas_experiments/scripts/datasets/pull_all_catalog.py --list --check-remote

# Pull any specific dataset (reads HF_TOKEN from environment for gated HF repos)
python sas_experiments/scripts/datasets/pull_all_catalog.py --dataset gavia_sss_mine --subset 2017
python sas_experiments/scripts/datasets/pull_all_catalog.py --dataset airsas --max-scenes 10
python sas_experiments/scripts/datasets/pull_all_catalog.py --dataset ocean_instruction --max-samples 500
python sas_experiments/scripts/datasets/pull_all_catalog.py --dataset seafloor_ai
```

### Notable Restricted / Request-Only Field SAS Collections (Not Publicly Hosted)
For completeness, several widely cited SAS benchmarks in academic literature are **not** openly downloadable and require institutional data-sharing requests:
1. **NATO STO CMRE MUSCLE SAS Dataset:** High-frequency (`300 kHz`) AUV SAS minehunting imagery collected off Latvia/Mediterranean; restricted to NATO member defense/academic partners.
2. **NTNU / FFI Kongsberg HISAS 1030 Surveys (Tautra Cold-Water Coral Reef & Skagerrak Munitions):** Overlapping multi-pass `100 kHz` interferometric SAS surveys studied in Horsley et al. (*arXiv:2611.10770*, Nov 2026) and Ødegård et al.; held by survey owners and available upon author/owner request.
