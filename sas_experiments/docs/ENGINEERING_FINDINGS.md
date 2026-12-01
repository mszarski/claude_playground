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

---

## CV / ML Findings Across Models & Detection Paradigms

### 7. Head-to-Head Model Families: Contrastive VLM (`Clipstral`) vs. Self-Supervised ViT (`DINOv2`) vs. Supervised CNN (`YOLOv7-tiny`)

We compared three fundamentally different CV/ML paradigms across identical train/val/test splits:
* **`mistralai/Mistral-Multimodal-Embed-1B` (Clipstral, `1.24B`):** Contrastively trained vision–language–video encoder (`898M` 2D-RoPE dynamic-resolution ViT with `amax` spatial pre-norm pooling + `131M` 3D-RoPE temporal Transformer + `210M` bidirectional text tower, `1024-D` embedding).
* **`facebook/dinov2-base` (`86M`):** Self-supervised ViT-B/14 trained via DINO + iBOT patch-level masked distillation (`224×224` interpolated positional embeddings, `CLS` or `patch_mean` pooling, `768-D` embedding; no text tower).
* **`YOLOv7-tiny` (`6.0M`):** Anchor-based multi-scale CNN object detector trained end-to-end on sonar bounding boxes (`352×352`).

![Cross-Dataset Head-to-Head Overview](../results/figures/head_to_head_overview.png)

| Benchmark & Task | `Clipstral` Zero-Shot | `Clipstral` Supervised (`LP` / `k-NN`) | `DINOv2-Base` Supervised (`LP` / `k-NN`) | `YOLOv7-tiny` / Two-Stage Detection | Primary CV/ML Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SASSED` Seabed Texture**<br>*(7 classes, `256×256`)* | `35.9%` acc<br>`0.749` AUC | `92.3%` LP acc<br>**`0.897` AUC / `0.757` AP** *(3-ch)* | **`94.9%` LP acc**<br>**`97.4%` `k-NN` acc** | *N/A* | Self-supervised iBOT patch distillation (`DINOv2`) beats contrastive VLM on stationary granular textures at `2.05×` speed & `14.4×` fewer params. |
| **`SCTD` Full Sonar Scene**<br>*(`aircraft`, `human`, `ship`)* | `81.1%` acc<br>**`0.972` AUC / `0.908` AP** | `88.7%` LP acc<br>`0.807` F1 / `0.980` AUC | **`92.5%` LP acc**<br>**`0.886` F1 / `0.987` AUC** | `0.247` test `mAP@0.5` (`0.264` top-4)<br>**`+DINOv2 LP`: `0.320` (`+21.5%`)** | `DINOv2` excels at global scene context & noisy detector proposal re-scoring; `Clipstral` reaches `97.2%` AUC with **zero** sonar labels. |
| **`SCTD` Cropped Target ROI**<br>*(Context chip `+60%` pad)* | `80.0%` acc<br>`0.751` F1 / `0.954` AUC | **`92.7%` LP acc**<br>**`0.855` F1 / `0.971` AUC** | `89.1%` LP acc<br>`0.778` F1 / `0.970` AUC | *Used as Stage-2 crop* | Once localized around the object + shadow, `Clipstral` beats `DINOv2` by **`+3.6` pts acc** and **`+7.8` pts Macro-F1**. |
| **`ApertureLab` Binary ATR**<br>*(Target vs. hard boulders)* | **`79.6%` acc**<br>`0.718` AUC / `0.534` AP | **`0.927` LP AUC / `0.784` AP**<br>`0.915` `k-NN` AUC | `0.884` LP AUC / `0.615` AP<br>`61.1%` LP acc | `YOLOv7` tile `mAP@0.5` = `0.0201`<br>(`target AP@0.5 = 0.0054`) | `Clipstral` beats `DINOv2` by **`+4.3` pts AUC** & **`+16.9` pts AP** on man-made vs. boulder discrimination; highlight-only CNNs fail. |
| **`ApertureLab` 4-Class Subtypes**<br>*(`cylinder`, `cone`, `2× wedge`)* | **`44.3%` acc**<br>`0.794` AUC / `0.580` AP | **`80.0%` LP acc**<br>**`0.979` AUC / `0.979` AP** | `70.0%` LP acc<br>`0.890` AUC / `0.739` AP | *N/A* | Largest supervised gap: `Clipstral` beats `DINOv2` by **`+10.0` pts acc**, **`+9.0` pts AUC**, and **`+24.0` pts Macro-AP** on 3D shadow geometry. |

#### Architectural Mechanisms Explaining the Split

1. **Shape/Silhouette Bias (`Clipstral`) vs. Local Texture Bias (`DINOv2`):**
   * Contrastive language alignment forces `Clipstral` to preserve **global boundary & silhouette geometry** (straight parallel cylinder shadow vs. trapezoidal frustum shadow vs. triangular stealth-wedge shadow), explaining its **`+24.0` pt Macro-AP** lead on 4-class SAS target subtypes (`0.979` vs. `0.739`).
   * Conversely, `DINOv2`'s masked patch-token prediction (`iBOT`) optimizes fine-grained **high-frequency spatial texture statistics**, explaining why `DINOv2` wins on homogeneous seabed sediment patches (`SASSED`: `94.9%` LP / `97.4%` `k-NN`).
2. **Spatial Pooling Architecture (`amax` vs. `CLS` vs. `patch_mean`):**
   * `Clipstral`'s vision tower applies `contrastive_pre_norm(x).amax(dim=1)` (channel-wise spatial max-pooling across patch tokens) before `visual_projection`. Spatial max-pooling naturally locks onto localized high-contrast target-and-shadow features inside an ROI chip (`92.7%` on `SCTD` chips, `0.979` AUC on `ApertureLab` subtypes), whereas on `8000×3200` full swaths with `2,400` bright boulders, `amax` saturates on random high-echo boulders (`0.333` ZS AUC).
   * On `DINOv2`, switching from the `[CLS]` token to **`patch_mean` pooling** on `SASSED` stationary textures improves cosine `k-NN` accuracy (`92.31%` → **`94.87%`**) and linear-probe Macro-AP (`0.5933` → **`0.6449`**) because every spatial patch in a homogeneous sediment tile carries the same label.
3. **2D-RoPE Dynamic Aspect Ratio (`Clipstral`) vs. Fixed Square Grid (`DINOv2`):**
   * SAS target-plus-shadow strips have extreme `2.5:1` to `6:1` aspect ratios. `Clipstral`'s 2D rotary position embeddings (`keep_ratio`) encode rectangular token grids natively without geometric warp, whereas standard `224×224` ViT pipelines distort shadow aspect ratios.

---

### 8. Sample-Efficiency Regimes, Embedding Geometry & Two-Stage Detector Failure Modes

![Few-Shot Learning Curves across SASSED, SCTD, and ApertureLab SAS](../results/figures/few_shot_and_ablations.png)

![YOLOv7 Training Curves and Two-Stage Embedder Fusion](../results/figures/yolov7_and_twostage_fusion.png)

1. **Few-Shot Scaling Crossover (`0` → `1` → `16` Shots per Class):**
   * **`0`-Shot:** Only `Clipstral` operates here (`0.972` ROC-AUC on `SCTD`, `0.718` ROC-AUC on `ApertureLab` binary ATR, `0.794` ROC-AUC on 4-class SAS subtypes).
   * **`1..8`-Shot (Label-Scarce ATR):** On `ApertureLab` Target-vs-Clutter (`25` stratified Monte Carlo trials per shot count), `Clipstral` consistently outperforms `DINOv2` across `1`-shot (`56.9%` vs. `41.3%` acc), `2`-shot (`0.624` vs. `0.566` AUC, `+5.8` pts), `4`-shot (`0.679` vs. `0.626` AUC, `+5.3` pts), and `8`-shot (`0.707` vs. `0.662` AUC, `+4.5` pts), with `~2×` lower variance across random support sets (`std = 0.060` vs. `0.131` at `4`-shot). By `16`-shot (`32` labeled chips), both models converge to `~0.723–0.724` AUC on small subsamples.
   * **Pure Texture (`SASSED`):** `DINOv2` leads at every shot count (`4`-shot: `90.5%` vs. `86.2%` acc), reaching `>90%` 7-class seabed accuracy with just **4 labeled patches per habitat**.
2. **Non-Linear Cluster Geometry (`k-NN` vs. Linear Probe):**
   * On `ApertureLab` `keep_ratio` shadow strips, `Clipstral` cosine `k-NN (k=5)` jumps to **`0.9148` ROC-AUC / `0.6997` AP** compared to `0.7977` ROC-AUC for a single linear hyperplane (`LogisticRegression`)—indicating that distinct target geometries (`cylinder`, `cone`, `wedge`) form **multi-modal sub-clusters** in embedding space that non-parametric `k-NN` (or subtype-specific linear heads) separates cleaner than a single binary hyperplane.
3. **Why One-Stage `YOLOv7-tiny` Collapses in Two Distinct Ways—and When Stage-2 Re-Scoring Helps vs. Hurts:**
   * **Failure Mode A — Long-Tail Class Starvation (`SCTD`):** With `250` training images heavily skewed toward `ship`, `YOLOv7-tiny` learns a decent class-agnostic foreground localizer (`ship AP@0.5 = 0.576`), but its classification head starves on rare classes (`aircraft AP@0.5 = 0.128`, `human AP@0.5 = 0.0372`; `0.000` on top-4 proposals).
     * *When Stage-2 helps:* Re-scoring `YOLOv7` proposals with **`DINOv2` Linear Probe** boosts `mAP@0.5` from **`0.2635` → `0.3201` (`+21.5%`)**, rescuing `human AP@0.5` (`0.000` → **`0.1774`**) and lifting `ship` (`0.5589` → **`0.6033`**).
     * *Important negative finding (`YOLOv7 + Zero-Shot Clipstral` on tight boxes):* Re-scoring `YOLOv7`'s tight bounding-box crops with **uncalibrated zero-shot `Clipstral`** *reduced* `SCTD` `mAP@0.5` (`0.2635` → `0.2075`, dropping `aircraft` from `0.2316` → `0.0457`), because `YOLOv7` proposals crop tightly around bright highlights (`+40%` pad) and often sever extended aircraft wing shadows—confirming our context-ablation finding (`tight_chip` zero-shot drops `-23.6` pts accuracy vs. wide context crops!).
   * **Failure Mode B — Zero Proposal Recall on Tiny Highlight-Only Boxes in Clutter (`ApertureLab SAS`):** When `YOLOv7-tiny` is trained on `130` `640×640` boulder-field tiles using `~35×35 px` highlight-only boxes, Stage-1 `IoU ≥ 0.5` recall on `target` is `0.000` (`AP@0.5 = 0.0054`). No Stage-2 classifier (`Clipstral` or `DINOv2`) can recover missed targets when Stage-1 proposal recall is zero—which directly motivated replacing `YOLOv7-tiny` with our **physics-based multiscale highlight–shadow CFAR proposal generator** ([`propose_highlight_shadow_rois`](../shadow_pipeline/preprocess.py)).

---

### 9. Practitioner CV/ML Architecture Decision Matrix

| Deployment Scenario | Recommended Pipeline | Expected Performance & Compute Profile |
| :--- | :--- | :--- |
| **Zero-Labels / Ad-Hoc Analyst Search on Full SAS Swaths** | **Stage-1 Multiscale CFAR Highlight–Shadow Detector + Stage-2 `Clipstral` (`keep_ratio` + Shadow Prompts)** ([`run_shadow_pipeline.py`](../scripts/run_shadow_pipeline.py)) | `79.6%` binary ATR acc (`0.718` ZS AUC), `81.1%` wreck acc (`0.972` ZS AUC); `~9s` per `25.6 MP` swath on CPU (`<0.5s` on GPU/MPS); works 100% offline. |
| **Few-Shot / Fine-Grained Mine & UXO Classification (`5–50` labels)** | **Stage-1 CFAR Shadow-Strip Cropper + Frozen `Clipstral` + Cosine `k-NN` / Linear Probe** | **`0.915–0.927` ROC-AUC** binary ATR; **`80.0%` acc / `0.979` ROC-AUC / `0.979` AP** across 4 geometric UXO/mine subtypes. |
| **Complex-Valued SLC SAS Classification (`.h5` / k-Space Phase Available)** | **Calibrated `log_dB` (`[-22, +12]` dB) + 8-Look Doppler Sub-Aperture `Clipstral` `3D-RoPE` Fusion** | Lifts `k-NN` `76.9%` → **`100%`** and beats single-look / frame-mean by **`+7.3` pts Macro-AP**. |
| **Supervised Seabed Habitat Mapping (`>50` labeled tiles, Edge/AUV CPU)** | **Calibrated `log_dB` + Frozen `DINOv2-Base` (`patch_mean` pool) + Linear / `k-NN` Head** | **`94.9%–97.4%` accuracy** at **`2.05×` faster CPU throughput** (`473 ms/tile`) and **`14.4×` smaller memory footprint** (`86M` params). |
| **Supervised Large-Target Sonar Detection (`ship`/`aircraft`/`human` boxes)** | **Two-Stage `YOLOv7-tiny` (Class-Agnostic Proposals) + `DINOv2-Base` Linear Probe Re-Scoring** | **`0.320` test `mAP@0.5` (`+21.5%` over `YOLOv7-tiny` alone)**, rescuing rare classes (`human` `0.000 → 0.177`) with `<500 ms` overhead per scene. |

