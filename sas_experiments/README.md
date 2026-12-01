# Synthetic Aperture Sonar (SAS) Evaluation: Clipstral vs. DINOv2 vs. YOLOv7

This directory benchmarks **[`mistralai/Mistral-Multimodal-Embed-1B` (Clipstral)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)**, **[`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base)**, and **[`YOLOv7`](https://github.com/WongKinYiu/yolov7)** across real-world and physics-simulated **Synthetic Aperture Sonar (SAS)** and marine target datasets.

## Documentation & Results

* **[`docs/DATASETS.md`](docs/DATASETS.md)** — Full catalog of **16** SAS, Side-Scan Sonar (SSS), Forward-Looking Sonar (FLS), and Sonar–Language datasets (both used and unused in this benchmark), including access status and download instructions.
* **[`RESULTS.md`](RESULTS.md)** — Complete experimental setup, quantitative tables, ablations, and architectural recommendations.
* **[`results/`](results/)** — Raw JSON metrics (`yolov7_sctd.json`, `yolov7_aperturelab.json`, `embedding_experiments.json`, `catalog_remote_status.json`) and generated comparison plots (`results/figures/*.png`).

## Directory Structure

```text
sas_experiments/
├── README.md
├── RESULTS.md
├── requirements.txt
├── run_all.sh                           # One-command reproducible pipeline
├── docs/
│   └── DATASETS.md                      # 16-dataset sonar & SAS catalog
├── scripts/
│   ├── setup_yolov7.sh                  # Clones & patches WongKinYiu/yolov7 for Py3.12 + Torch 2.x
│   ├── train_eval_yolov7.py             # Trains yolov7-tiny & exports test proposals
│   ├── run_embedding_experiments.py     # Clipstral vs DINOv2 + SAS ablations + Two-Stage YOLOv7
│   ├── generate_plots.py                # Renders summary figures
│   └── datasets/
│       ├── pull_all_catalog.py          # Unified CLI downloader for all 16 cataloged datasets
│       ├── pull_sassed.py               # NSWC SASSED real complex-valued SAS downloader/preprocessor
│       ├── pull_sctd.py                 # SCTD field target detection downloader & YOLOv7 converter
│       └── pull_aperturelab_sas.py      # ApertureLab SAS v1.1 swath tiler & shadow-ROI extractor
└── results/
    ├── catalog_remote_status.json
    ├── yolov7_sctd.json
    ├── yolov7_aperturelab.json
    ├── embedding_experiments.json
    └── figures/
```

## Quick Start

Set `HF_TOKEN` in your shell environment (never hardcode tokens in files) and run:

```bash
export HF_TOKEN="hf_your_read_token"

# Inspect or fetch any of the 16 cataloged sonar datasets:
python sas_experiments/scripts/datasets/pull_all_catalog.py --list

# Run the complete SASSED + SCTD + ApertureLab SAS benchmark suite:
bash sas_experiments/run_all.sh
```
