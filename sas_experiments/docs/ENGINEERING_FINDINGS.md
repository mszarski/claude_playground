# Engineering Findings: Physics-Grounded SAS Vision-Language & Detection Pipelines

This document records the key **acoustic physics**, **vision-language modeling (`Clipstral` vs. `DINOv2` vs. `YOLOv7`)**, **signal-processing**, and **cross-platform systems engineering** findings uncovered while building and benchmarking the Synthetic Aperture Sonar (SAS) pipeline in [`sas_experiments/`](../).

---

## Summary Matrix of Findings

| # | Engineering Area | Key Empirical Finding | Measured Impact | Production Action Taken |
| :- | :--- | :--- | :--- | :--- |
| **1** | **Prompt Engineering** | Generic noun prompts fail on SAS ATR; **highlight + down-range shadow phenomenology prompts** unlock zero-shot alignment | **`+55.6` pts Acc** (`24.1%` → `79.6%`) & **`2.34×` AP** (`0.228` → `0.534`) on `ApertureLab`; **`+10.9` pts Macro-AP** on `SCTD` | Codified in [`shadow_pipeline/prompts.py`](../shadow_pipeline/prompts.py) (`sas_atr`, `sas_mine_subtypes`, `marine_wrecks`, `seabed_habitats`) |
| **2** | **Swath Scale (`V*` Limit)** | Global ViT pooling on `8000×3200` (`25.6 MP`) swaths dilutes `<0.05%`-area targets to chance; highlight-only `YOLOv7-tiny` collapses in boulder fields | Full-swath ROC-AUC = **`0.333–0.417`** (chance); highlight-only `YOLOv7` `target AP@0.5 = 0.0054` vs. **`0.915–0.927` ROC-AUC** on shadow ROIs | Built two-stage pipeline: Stage-1 multiscale CFAR highlight–shadow detector → Stage-2 Clipstral |
| **3** | **2D-RoPE Geometry** | Severing down-range shadow tails or warping `3:1–8:1` strips to squares destroys 3D target silhouette cues | `keep_ratio` shadow strip beats tight highlight crop by **`+12.3` pts ZS ROC-AUC** (`0.718` vs. `0.596`) and beats `squash` by **`+5.5` pts** | Default `transform="keep_ratio"` + asymmetric `[near_pad, +1.65 * shadow_len]` cropping |
| **4** | **SAS Dynamic Range** | Calibrated fixed-window `20 log10(|z|)` `log_dB` preserves impedance contrast; 3-ch `[log_dB, Lee, Sobel]` helps Clipstral but hurts DINOv2 | `log_dB` adds **`+14.4` pts ZS AP** over linear; 3-ch lifts Clipstral to **`0.897` AUC** on `SASSED` (`-10.3` pts acc on DINOv2) | Automatic complex/HDR `log_dB` calibration (`[-22, +12]` dB) + opt-in `--multichannel` for Clipstral |
| **5** | **k-Space Multi-Look Video** | Splitting complex azimuth Doppler spectra into 8 squint looks exploits Clipstral's `3D-RoPE temporal_encoder` | Lifts ZS acc **`16.7%` → `25.0%`**, `k-NN` **`76.9%` → `100%`**, and beats `frame_mean` by **`+7.3` pts Macro-AP** (`0.761` vs. `0.688`) | Automatic 8-look k-space fusion in [`SASShadowPromptPipeline`](../shadow_pipeline/engine.py) for `.h5`/`.npy` complex inputs |
| **6** | **CPU Precision & Resolution** | On CPUs without `AVX512_BF16`, PyTorch `bfloat16` falls back to software emulation; `168px` matches `448px` zero-shot accuracy | `float32` is **`12.5×` faster** than `bfloat16` on AVX2 CPUs (`0.97s` vs. `12.2s/img`); `168px` gives **`6.4×` speedup** over `448px` at `79.63%` acc | [`auto_select_device_and_dtype`](../shadow_pipeline/engine.py) inspects CPU flags (`avx512_bf16`/`amx_bf16`), `cuda`, and Apple `mps` |
| **7** | **CFAR Halo & Stealth Facets** | Narrow CFAR background windows (`41×41`) create false trailing-edge bright halos behind dark shadows; pre-blurring washes out `2–3 px` stealth-wedge rims | Fixed `100%` of shadow-direction inversions across synthetic & real `8000×3200` swaths | Wide-scale (`>=151px`) IQR background + native-resolution `3×3` morphological peak/core pooling before `2×` stride |
| **8** | **Air-Gapped Packaging** | Hugging Face default cache uses cross-directory symlinks and online Hub checks that break on air-gapped sonar workstations | `9.04s` cold CPU startup under `env -i`, empty `HF_HOME`, `HF_HUB_OFFLINE=1`, and zero `HF_TOKEN` | [`fetch_model_weights.py`](../scripts/fetch_model_weights.py) materializes symlink-free standalone files + `local_files_only=True` |
| **9** | **Backbone Trade-Off** | Clipstral wins zero-shot, cropped SAS ATR, few-shot (`2..8`-shot), and 4-class shadow subtypes; DINOv2 wins pure seabed texture & `SCTD` box re-scoring | **4-class subtypes:** Clipstral **`0.979` AUC** vs. DINOv2 `0.890`; **`SCTD` Two-Stage `mAP@0.5`:** `YOLOv7 + DINOv2` **`0.320` (`+21.5%`)** | Use Clipstral for open-vocab / shadow-silhouette ATR; use DINOv2 (`2.05×` faster, `86M`) for supervised seabed & box re-scoring |

---

## Detailed Engineering Breakdown & Visual Evidence

### 1. Why Physics-Grounded Shadow Prompts Outperform Object Labels (`+55.6` pts Acc)

Clipstral's vision-language pretraining comes from optical web images/video rather than acoustic sonar. Consequently, querying with domain-naive nouns (`"underwater naval mine"` vs. `"natural seafloor boulder"`) fails on `ApertureLab SAS` (`24.07%` accuracy, `0.5682` ROC-AUC, `0.2276` Average Precision).

However, high-frequency SAS (`100–300 kHz`, `2.5 cm` resolution) obeys geometric shadow projection very similar to low-grazing-angle optical/radar illumination:
* **Man-made targets (`cylinder`, `truncated_cone`, `wedge`):** Smooth metallic/composite hulls produce a sharp, localized **near-range specular highlight** followed immediately down-range by a **straight-edged, pitch-dark geometric shadow silhouette** (rectangular, trapezoidal, or triangular).
* **Natural glacial boulders/cobbles:** Rough micro-topography scatters sound diffusely across the body and casts rounded, irregular shadows.

Explicitly encoding these physical cues in the text tower (`shadow_pipeline/prompts.py`) raises zero-shot accuracy to **`79.63%`**, ROC-AUC to **`0.7182`**, and Average Precision to **`0.5335` (`2.34×`)**—and raises 4-class subtype zero-shot ROC-AUC from `0.6469` → **`0.7940`**.

![Physics Shadow Prompts vs Naive Short Prompts](../results/figures/visual_example_2_shadow_vs_short_prompts.png)

---

### 2. Solving the `V*` Swath Bottleneck & Highlight-Only Detector Collapse

On `8000×3200` (`200 m × 80 m`) swaths containing `~2,400` boulders:
* **Global swath embeddings fail (`0.333–0.417` ROC-AUC):** A `0.8 m` target occupies `<0.05%` of pixels; global max/CLS pooling is dominated entirely by background geology.
* **Highlight-only CNN detectors (`YOLOv7-tiny`) fail (`test mAP@0.5 = 0.0201`, `target AP@0.5 = 0.0054`):** Standard COCO bounding boxes enclose only the `~30–45 px` target body. On stealthy faceted targets (`wedge_stl`), mean pixel intensity inside the target box (`104.8`) is nearly indistinguishable from surrounding seabed (`95.4`)—only a `2–3 px` specular leading edge (`p95 = 227`, `max = 247`) and a pitch-black triangular shadow (`min = 1`) betray the object.

Our Stage-1 detector ([`propose_highlight_shadow_rois`](../shadow_pipeline/preprocess.py)) solves both issues without requiring training labels:
1. Applies native-resolution `3×3` `dilate`/`erode` before `2×` spatial striding so `2–3 px` stealth specular facets are never averaged away.
2. Computes wide-window (`91–181 px`) CFAR contrast and pairs near-range highlights against a multiscale (`16, 34, 68` strided px) down-range dark-shadow bank.
3. Crops asymmetric `[near_pad, +1.65 * shadow_length]` rectangular strips at native aspect ratio (`keep_ratio`) for Stage-2 Clipstral scoring.

![End-to-End 8000x3200 Swath Detection Pipeline](../results/figures/visual_example_1_swath_pipeline.png)

---

### 3. Eliminating the CFAR Trailing-Edge Shadow-Recovery Halo Bug

During unit testing across all four sonar orientations (`right`, `left`, `down`, `up`), we uncovered a classic signal-processing pitfall:
* When background normalization uses a medium local mean (`41×41` box filter), a large pitch-black shadow (`pixel ≈ 6` vs. seabed `≈ 110`) drags the local mean down to `~55` near the shadow's far-range trailing edge.
* Normal `110`-intensity seabed pixels immediately *behind* the shadow then exhibit false contrast `z = (110 - 55) / 30 = +1.83`, creating a synthetic bright "highlight" on the *wrong* side of the shadow and flipping `estimate_shadow_direction` (`right → left`, `down → up`).
* **Fix:** Switching [`estimate_shadow_direction`](../shadow_pipeline/preprocess.py) to a wide (`>=151 px`) background estimate + global interquartile-range (`IQR / 1.349`) scale factor + `5%` nadir border trim achieved **100% directional accuracy** across all synthetic orientations and real `ApertureLab SAS` swaths.

---

### 4. Field Marine Target Triage & Two-Stage Box Re-Scoring (`SCTD`)

On field InSAS / Side-Scan / Forward-Looking sonar scenes (`SCTD`):
* **Zero-Shot Triage:** Clipstral (`marine_wrecks` profile) achieves **`81.13%` test accuracy**, **`0.9717` macro OvR ROC-AUC**, and **`0.9075` Macro-AP** with zero sonar training examples.
* **Supervised Two-Stage Detection:** Standalone `YOLOv7-tiny` localizes large `ship` wrecks (`AP@0.5 = 0.576`) but collapses on rare classes (`human AP@0.5 = 0.000` on top-4 proposals). Re-scoring `YOLOv7-tiny` candidate boxes with a lightweight linear probe on frozen `DINOv2-Base` embeddings lifts overall test `mAP@0.5` from **`0.2635` → `0.3201` (`+21.5%` relative)** and rescues `human AP@0.5` to `0.1774`.

![SCTD Field Sonar Wreck & Target Triage](../results/figures/visual_example_3_sctd_field_wrecks.png)

---

### 5. Complex SAS Calibration & Azimuth k-Space 8-Look Video (`NSWC SASSED`)

Using complex-valued (`complex64`) SAS data from `sassed.h5`:
* **Fixed-Window `log_dB` Calibration:** Mapping $20 \log_{10}(|z| + 10^{-6})$ onto a calibrated `[-22, +12]` dB window preserves absolute acoustic impedance (`-9.86 dB` soft mud vs. `-0.05 dB` hardpack sand) while taming heavy Rayleigh speckle tails (`+14.4` pts zero-shot Macro-AP and `+9.3` pts linear-probe ROC-AUC over linear magnitude).
* **3-Channel Physics Stack Divergence:** Feeding `[R = log_dB, G = Lee-despeckled, B = Sobel gradient]` improves Clipstral linear-probe ROC-AUC (`0.8411` → **`0.8970`**), whereas DINOv2 degrades (`94.87%` → `84.62%` accuracy) because self-supervised ViTs are tightly coupled to natural RGB channel correlations.
* **Azimuth k-Space Sub-Aperture Video:** Windowing the azimuth Doppler FFT into 8 directional squint looks (`-7.5°` to `+7.5°`) and passing them through Clipstral's `3D-RoPE temporal_encoder` improves zero-shot accuracy (`16.7%` → `25.0%`), cosine `k-NN` (`76.9%` → `100.0%`), and beats naive `frame_mean` pooling by **`+7.32` pts Macro-AP** (`0.7610` vs. `0.6878`).

![SASSED Complex Preprocessing & 8-Look k-Space Video](../results/figures/visual_example_4_sassed_subaperture_kspace.png)

---

### 6. Cross-Platform Hardware, Precision & Air-Gapped Deployment

1. **Avoiding the `12.5×` CPU `bfloat16` Trap:** Clipstral's weights ship in `bfloat16`. On x86_64/ARM CPUs lacking dedicated `AVX512_BF16` or `AMX_BF16` instructions, PyTorch emulates `bfloat16` in software (`12.2 s/img`), whereas casting to `torch.float32` unlocks native AVX2/FMA/NEON SIMD (`0.97 s/img` at `168px`, **`12.5×` faster**). [`auto_select_device_and_dtype`](../shadow_pipeline/engine.py) automatically selects `bfloat16`/`float16` on `cuda`, `float16` on Apple `mps`, and `float32` on non-`AVX512_BF16` CPUs.
2. **Dynamic Resolution Sweet Spot:** Evaluating `ApertureLab SAS` at `168px` vs. `448px` (`keep_ratio`) yielded identical `79.63%` zero-shot accuracy (`0.7182` vs. `0.6955` ROC-AUC) while reducing CPU latency by **`6.4×`**.
3. **Symlink-Free Offline Model Packaging:** Because `mistralai/Mistral-Multimodal-Embed-1B` uses `trust_remote_code=True` (`auto_map` referencing 4 custom `.py` files), [`fetch_model_weights.py`](../scripts/fetch_model_weights.py) uses `snapshot_download(..., local_dir=...)` to materialize real standalone files (zero external cache symlinks) and verifies `local_files_only=True` under `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1`.
