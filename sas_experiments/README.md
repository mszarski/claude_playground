# Synthetic Aperture Sonar (SAS) Evaluation: Clipstral vs. DINOv2 vs. YOLOv7

This directory benchmarks **[`mistralai/Mistral-Multimodal-Embed-1B` (Clipstral)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)**, **[`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base)**, and **[`YOLOv7`](https://github.com/WongKinYiu/yolov7)** across real-world and physics-simulated **Synthetic Aperture Sonar (SAS)** and marine target datasets.

## Documentation & Results

* **[`docs/SHADOW_PIPELINE.md`](docs/SHADOW_PIPELINE.md)** — **Portable Physics-Grounded SAS Shadow-Prompt Pipeline** (`CUDA` / Apple `MPS` / `CPU` across Linux, macOS, and Windows) with Stage-1 CFAR highlight–shadow ROI extraction, directional shadow adaptation, CLI, and Python API.
* **[`docs/DATASETS.md`](docs/DATASETS.md)** — Full catalog of **16** SAS, Side-Scan Sonar (SSS), Forward-Looking Sonar (FLS), and Sonar–Language datasets (both used and unused in this benchmark), including access status and download instructions.
* **[`RESULTS.md`](RESULTS.md)** — Complete experimental setup, quantitative tables, ablations, and architectural recommendations.
* **[`results/`](results/)** — Raw JSON metrics (`yolov7_sctd.json`, `yolov7_aperturelab.json`, `embedding_experiments.json`, `catalog_remote_status.json`) and generated comparison plots (`results/figures/*.png`).

## Directory Structure

```text
sas_experiments/
├── README.md
├── RESULTS.md
├── requirements.txt                     # Full benchmark & YOLOv7 dependencies
├── requirements-portable.txt            # Minimal cross-platform dependencies for shadow_pipeline
├── run_shadow_pipeline.sh               # Portable Linux/macOS launcher (CUDA / MPS / CPU)
├── run_shadow_pipeline.ps1              # Portable Windows PowerShell launcher
├── run_all.sh                           # Full benchmark reproduction pipeline
├── shadow_pipeline/                     # Reusable Python package (prompts, CFAR, Clipstral engine)
│   ├── __init__.py
│   ├── prompts.py
│   ├── preprocess.py
│   └── engine.py
├── docs/
│   ├── SHADOW_PIPELINE.md               # Cross-platform pipeline guide & Python API
│   └── DATASETS.md                      # 16-dataset sonar & SAS catalog
├── scripts/
│   ├── run_shadow_pipeline.py           # Standalone CLI for SAS shadow-prompt inference
│   ├── setup_yolov7.sh                  # Clones & patches WongKinYiu/yolov7 for Py3.12 + Torch 2.x
│   ├── train_eval_yolov7.py             # Trains yolov7-tiny & exports test proposals
│   ├── run_embedding_experiments.py     # Clipstral vs DINOv2 + SAS ablations + Two-Stage YOLOv7
│   ├── generate_plots.py                # Renders summary figures
│   └── datasets/
│       ├── pull_all_catalog.py          # Unified CLI downloader for all 16 cataloged datasets
│       ├── pull_sassed.py               # NSWC SASSED real complex-valued SAS downloader/preprocessor
│       ├── pull_sctd.py                 # SCTD field target detection downloader & YOLOv7 converter
│       └── pull_aperturelab_sas.py      # ApertureLab SAS v1.1 swath tiler & shadow-ROI extractor
├── tests/
│   └── test_shadow_pipeline.py          # Fast unit & integration tests
└── results/
    ├── catalog_remote_status.json
    ├── yolov7_sctd.json
    ├── yolov7_aperturelab.json
    ├── embedding_experiments.json
    └── figures/
```

## Quick Start

Set `HF_TOKEN` in your shell environment (or run `hf auth login`; never hardcode tokens in files):

```bash
export HF_TOKEN="hf_your_read_token"

# 1. Run the portable Physics-Grounded SAS Shadow-Prompt Pipeline on any image, swath (.tif), or .h5:
./sas_experiments/run_shadow_pipeline.sh --list-profiles
./sas_experiments/run_shadow_pipeline.sh --input /path/to/sonar_swath.tif --profile sas_atr --save-overlays

# 2. Inspect or fetch any of the 16 cataloged sonar datasets:
python sas_experiments/scripts/datasets/pull_all_catalog.py --list

# 3. Reproduce the complete SASSED + SCTD + ApertureLab SAS benchmark suite:
bash sas_experiments/run_all.sh
```
