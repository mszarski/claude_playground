# Portable Physics-Grounded SAS Shadow-Prompt Pipeline

This pipeline packages our experimental findings into a **self-contained, cross-platform zero-shot sonar detection & classification system** built on **[`mistralai/Mistral-Multimodal-Embed-1B` (Clipstral)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)** that runs cleanly on **any computer**:

* **NVIDIA CUDA GPUs (`cuda`):** Automatically selects `bfloat16` (Ampere/Hopper) or `float16` (Turing/Volta) at `336px` native aspect ratio (`~15 ms/crop`).
* **Apple Silicon Macs (`mps`):** Automatically selects Metal Performance Shaders `float16` at `336px`.
* **Linux / macOS / Windows CPUs (`cpu`):** Automatically detects whether hardware `avx512_bf16` is present and defaults to native AVX2/FMA/NEON `float32` at `196px` (`~0.9 s/crop`, avoiding the `12.5×` software-emulated `bfloat16` slowdown while matching `448px` zero-shot accuracy).

---

## 1. Architecture: Why Two Stages + Physics Shadow Prompts?

```mermaid
flowchart LR
    A["Input Sonar / SAS<br/>(.tif, .png, .jpg, .npy, .h5)"] --> B["Dynamic-Range Calibration<br/>(20 log10|z| dB + Optional 3-Ch)"]
    B --> C{"Image > 768 px?<br/>(--mode auto)"}
    C -- "Yes (Full Swath)" --> D["Stage 1: Multiscale CFAR<br/>Highlight-Shadow Detector"]
    D --> E["Crop [Highlight + Down-Range Shadow]<br/>at Native Aspect Ratio (keep_ratio)"]
    C -- "No (Target Chip)" --> E
    E --> F["Stage 2: Clipstral 2D-RoPE ViT<br/>(+ 3D-RoPE 8-Look k-Space Video if Complex)"]
    P["Physics-Grounded Acoustic<br/>Shadow Prompt Bank / Custom Queries"] --> G["Clipstral Bidirectional<br/>Text Tower (Cached)"]
    F --> H["Calibrated Target Probability,<br/>JSON + CSV + Annotated Overlays"]
    G --> H
```

1. **Solves `V*` Global Swath Dilution:** Feeding full `8000×3200` SAS swaths directly into any global ViT collapses to random chance (`0.33–0.42` ROC-AUC). Stage 1 uses a multiscale highlight–shadow CFAR matched filter (`propose_highlight_shadow_rois`) that preserves `2–3 px` specular facets on stealthy targets and crops elongated `[highlight + down-range shadow]` strips.
2. **Preserves Shadow Aspect Ratio (`transform="keep_ratio"`):** Clipstral's 2D-RoPE encodes `3:1–8:1` shadow strips without square distortion (`+5.5` pts zero-shot ROC-AUC over `squash`; `+12.3` pts over highlight-only crops).
3. **Physics-Grounded Acoustic Phenomenology Prompts:** Describing near-range specular echo highlights paired with down-range geometric dark shadows increases zero-shot Average Precision by **`2.34×`** (`0.228` → `0.534` on `ApertureLab SAS`) and **`+10.9` pts** (`0.798` → `0.908` on `SCTD`).
4. **Directional Shadow Adaptation (`--shadow-dir auto`):** Automatically estimates whether acoustic range/shadows point `right` (starboard), `left` (port), `down`, or `up`, and adapts both the CFAR ROI cropper and the directional text prompts accordingly.

---

## 2. One-Command Quick Start on Any OS

First, accept the model license on [`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) and authenticate once (`export HF_TOKEN=hf_...` or `hf auth login`).

### Linux & macOS (Apple Silicon / Intel)

The bootstrap script automatically creates `.venv` (via `uv` if installed, else `python3 -m venv`) and installs GPU/MPS/CPU PyTorch wheels matching your hardware:

```bash
# 1. Inspect detected hardware & built-in physics-grounded shadow prompt profiles:
./sas_experiments/run_shadow_pipeline.sh --list-profiles

# 2. Run end-to-end detection + shadow-prompt ATR on a full 8000x3200 SAS GeoTIFF swath or folder:
export HF_TOKEN="hf_your_token"
./sas_experiments/run_shadow_pipeline.sh \
  --input /path/to/swaths_or_images \
  --profile sas_atr \
  --save-overlays \
  --save-crops \
  --out-dir ./sas_outputs

# 3. Classify fine-grained mine/UXO shadow silhouettes (cylinder, truncated_cone, wedge_stealth, wedge_belly):
./sas_experiments/run_shadow_pipeline.sh \
  --input /path/to/target_chips \
  --profile sas_mine_subtypes \
  --out-dir ./sas_subtype_outputs

# 4. Run custom open-vocabulary queries (terse queries are auto-enriched with highlight-shadow physics):
./sas_experiments/run_shadow_pipeline.sh \
  --input /path/to/sonar_scene.png \
  --query "cylindrical_uxo: elongated metallic cylinder casting a parallel-sided dark shadow" \
  --query "crab_pot: square wire-mesh trap casting a faint rectangular shadow" \
  --save-overlays
```

### Windows (PowerShell)

```powershell
$env:HF_TOKEN = "hf_your_token"
.\sas_experiments\run_shadow_pipeline.ps1 --input C:\data\sonar_swath.tif --profile sas_atr --save-overlays
```

---

## 3. Local & Air-Gapped Offline Use (Fetch Once, Run Anywhere Offline)

Yes—you can fetch the complete `mistralai/Mistral-Multimodal-Embed-1B` bundle (`~2.50 GB`, including `model.safetensors`, `tokenizer.json`, configs, and custom Python modules as standalone files without symlinks) **once** while online, and then run **100% locally offline** with zero internet access and zero `HF_TOKEN`.

### Step A: Fetch Standalone Weights Once (Online Machine)

```bash
# Linux / macOS — saves to sas_experiments/weights/Mistral-Multimodal-Embed-1B by default:
export HF_TOKEN="hf_your_token"
./sas_experiments/fetch_weights.sh

# Or fetch to a USB drive / shared folder for transfer to an air-gapped workstation:
./sas_experiments/fetch_weights.sh --out-dir /mnt/usb/Mistral-Multimodal-Embed-1B
```

```powershell
# Windows PowerShell:
$env:HF_TOKEN = "hf_your_token"
.\sas_experiments\fetch_weights.ps1
```

### Step B: Run Locally Offline (No Internet or `HF_TOKEN` Needed)

* If weights are in the default `sas_experiments/weights/Mistral-Multimodal-Embed-1B` folder, the pipeline **auto-detects them automatically** and enables `local_files_only=True`:
  ```bash
  ./sas_experiments/run_shadow_pipeline.sh \
    --offline \
    --input /path/to/sonar_swath.tif \
    --profile sas_atr \
    --save-overlays
  ```
* If weights were copied to a custom path on an air-gapped machine, pass `--model-dir` (or set `SAS_MODEL_DIR`):
  ```bash
  ./sas_experiments/run_shadow_pipeline.sh \
    --model-dir /mnt/usb/Mistral-Multimodal-Embed-1B \
    --offline \
    --input /path/to/sonar_swath.tif \
    --profile sas_atr
  ```
* Verify an offline bundle at any time without running inference:
  ```bash
  ./sas_experiments/fetch_weights.sh --verify-only --out-dir /mnt/usb/Mistral-Multimodal-Embed-1B
  ```

---

## 4. Built-In Prompt Profiles & Custom JSON Bank

| Profile (`--profile`) | Target & Clutter Classes | Primary Use Case |
| :--- | :--- | :--- |
| `sas_atr` *(default)* | `man_made_target` vs. `clutter_or_seabed` | Binary MCM / UXO target triage in rocky/boulder swaths |
| `sas_mine_subtypes` | `cylinder`, `truncated_cone`, `wedge_stealth`, `wedge_belly`, `natural_clutter` | Fine-grained 3D geometric shadow silhouette classification |
| `marine_wrecks` | `ship`, `aircraft`, `human`, `seabed_background` | Wreck hunting, side-scan survey, and underwater SAR (`SCTD`) |
| `seabed_habitats` | `soft_dark_mud`, `flat_hardpack_sand`, `patchy_seagrass`, `rock_reef_outcrop`, `cobble_rubble_field`, `fine_sand_ripples`, `broad_sand_waves` | Benthic habitat & sediment mapping (`SASSED`) |

To export all built-in templates to an editable JSON file and run with your customized file:

```bash
./sas_experiments/run_shadow_pipeline.sh --export-prompts my_custom_prompts.json
# Edit my_custom_prompts.json, then pass one profile section or class list:
jq '.sas_atr' my_custom_prompts.json > my_atr.json
./sas_experiments/run_shadow_pipeline.sh --input /path/to/images --prompts-file my_atr.json
```

---

## 5. Python API Usage (Online or Offline)

```python
from pathlib import Path
from sas_experiments.shadow_pipeline import PipelineConfig, SASShadowPromptPipeline

cfg = PipelineConfig(
    profile="sas_atr",          # or custom_queries=["pipeline_valve: ..."]
    mode="auto",                # "chip" (<=768px) or "swath" (Stage-1 CFAR + Stage-2 VLM)
    shadow_dir="auto",          # auto-detects right / left / down / up shadow geometry
    transform="keep_ratio",     # preserves elongated shadow aspect ratio via 2D-RoPE
    model_dir=None,             # auto-uses sas_experiments/weights/Mistral-Multimodal-Embed-1B if present, or pass Path(...)
    offline=True,               # strict local_files_only=True (zero network calls)
    device="auto",              # auto-selects cuda / mps / cpu + optimal dtype
)

pipeline = SASShadowPromptPipeline(config=cfg)
reports = pipeline.run_on_paths([Path("my_sas_swath.tif")])

for scene_report in reports:
    for det in scene_report["detections"]:
        print(det["roi_id"], det["bbox_xyxy"], det["predicted_class"], det["target_probability"])
```
