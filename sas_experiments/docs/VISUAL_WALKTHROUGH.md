# Visual Walkthrough: Real & Synthetic SAS Examples + YOLOv7 Shadow-Labeling Study

All figures below are committed directly in [`../results/figures/`](../results/figures/) on branch `feat/sas-clipstral-experiments` so they render natively on GitHub and offline locally (see also [`visual_walkthrough.html`](visual_walkthrough.html) for an offline interactive browser viewer and [`ENGINEERING_FINDINGS.md`](ENGINEERING_FINDINGS.md) for the complete technical write-up).

---

## 1. Expanded Real Sonar Gallery Across 4 Field & Lab Sensors

Real acoustic imagery across **four distinct sonar instruments**:
* **Row 1 — Portuguese Navy `Teledyne Gavia` AUV (`900–1800 kHz` Side-Scan Sonar, `PMC10879765`):** Full `1024×1024` seabed swath containing both `MILCO` (sea mine) and `NOMBO` (natural boulder clutter), plus zoomed `[highlight + shadow]` chips where Clipstral (`sas_atr`) assigns `p(target) = 0.72` to the mine and `p(target) = 0.43` to the rock.
* **Row 2 — Real Complex-Valued SAS (`Penn State ARL AirSAS` + `US Navy NSWC SASSED`):** Real 4-microphone `AirSAS` (`complex64` target cylinder + down-range shadow, `p = 0.65`) and NSWC `SASSED` rocky reef outcrop (`rock_reef_outcrop` `#1`).
* **Row 3 — Held-Out Field `SCTD` Scenes:** Sunken twin-wing `aircraft` (`p = 0.49`), `ship` wreck (`p = 0.73`), and `human` target (`p = 0.50`) scenes ranked `#1` zero-shot.

![Expanded Real Field Sonar Gallery across 4 Sensors](../results/figures/visual_example_5_real_sonar_gallery.png)

---

## 2. Expanded Synthetic SAS Physics Gallery (`ApertureLab SAS v1.1`)

Controlled physics-simulated SAS (`2.5 cm/px`) isolating grazing angle, seabed sediment, boulder density, and anthropogenic clutter:
* **Row 1 — Grazing-Angle Shadow Law (`L = h / tan(theta_g)`):** Shallow far-range grazing (`6.1°`) stretches a `0.5 m` target's shadow to **`4.94 m` (`198 px`)**, whereas steep near-range grazing (`30.7°`) compresses it to **`1.03 m` (`41 px`)**.
* **Row 2 — Sediment & Clutter Regimes:** Clean `mud` vs. coarse `gravel` vs. `592`-rock `rock_field` glacial boulders across `wedge_stl`, `truncated_cone`, and `cylinder`.
* **Row 3 — Man-Made Debris vs. Mines:** Rejecting `ship_propeller` (`p = 0.36`) and `fish_trap_square` (`p = 0.38`) while alerting on `wedge_belly` (`p = 0.61`).

![Expanded Synthetic SAS Physics Gallery across Grazing Angles & Seabeds](../results/figures/visual_example_6_synthetic_sas_gallery.png)

---

## 3. How Shadow Labeling Helps vs. Hurts `YOLOv7`: Visual Anatomy

Side-by-side comparison of **5 synthetic `ApertureLab` bounding-box regimes (`R1..R5`)**, **3 real `Gavia` AUV regimes (`G1..G3`)**, and across-range acoustic intensity profiles:
* **Row 1 (`R1..R5`):** Shows why partial clutter labels (`R1`), uncapped far-range shadow tails (`R4`, swallowing boulders `+200 px` down-range), and split 2-class highlight/shadow boxes (`R5`) hurt `YOLOv7-tiny`, while capped near-shadow boxes (`R3`, `<= 3.5xW`) capture the step-edge + shadow taper cleanly (`2x` recall).
* **Row 2 (`G1..G3` + Across-Range Intensity Profile):** Real navy operator `[highlight + shadow]` boxes (`G1`) vs. shadow-contracted boxes (`G2`) vs. `2.2x` over-padded boxes (`G3`).

![YOLOv7 Shadow Labeling Anatomy across Synthetic & Real Sonar](../results/figures/visual_example_7_yolo_shadow_labeling_anatomy.png)

---

## 4. Controlled `YOLOv7` Shadow-Labeling Benchmark & Stage-2 `Clipstral` Rescue

Quantitative ablation from [`../results/yolo_shadow_labeling_study.json`](../results/yolo_shadow_labeling_study.json):
1. **Recall vs. Unlabeled Boulder False Alarms (`ApertureLab`):** Capped near-shadow labels (`R3`) **double target recall (`0.20 -> 0.40`)**, while Stage-2 `Clipstral` suppresses boulder false alarms and lifts `R4` Contact AP by **`+92.2%`** (`0.1334 -> 0.2564`).
2. **Real `Gavia` AUV (`MILCO` + `NOMBO` Labeled):** Operator highlight+shadow boxes (`G1`) achieve **`+66%` higher precision** (`0.221` vs. `0.133`) and **`+79%` higher tight `mAP@0.5:0.95`** than highlight-contracted `G2`, whereas `2.2x` loose boxes (`G3`) cut Contact AP by **`-42.3%`**.
3. **Stage-2 Crop Framing (`SCTD`):** `+40%` shadow context rescues rare `aircraft` (`0 -> 0.239`) and `human` (`0 -> 0.143`), lifting `mAP@0.5` **`+17.3%`**, while `+110%` over-padding dilutes small targets.

![YOLOv7 Shadow Labeling Ablation Metrics & Two-Stage Clipstral Rescue](../results/figures/visual_example_8_yolo_shadow_ablation_metrics.png)

---

## 5. End-to-End `8000×3200` (`25.6 MP`) SAS Swath Detection (`ApertureLab SAS v1.1`)

Stage-1 multiscale CFAR (`propose_highlight_shadow_rois`) automatically detects `shadow_dir="right"`, extracts candidate `[highlight + down-range shadow]` strips amidst `~2,400` glacial boulders, and feeds them to Stage-2 Clipstral (`sas_atr`):

![End-to-End 8000x3200 Swath Detection Pipeline](../results/figures/visual_example_1_swath_pipeline.png)

---

## 6. Physics Shadow Prompts vs. Naive Labels & 5-Class Shadow Silhouettes

![Physics Shadow Prompts vs Naive Short Prompts](../results/figures/visual_example_2_shadow_vs_short_prompts.png)

---

## 7. Real Field Sonar Wreck & SAR Triage (`SCTD` Held-Out Test Split)

![SCTD Field Sonar Wreck and Target Triage](../results/figures/visual_example_3_sctd_field_wrecks.png)

---

## 8. Complex SAS (`complex64`) Calibration & 8-Look k-Space Video (`NSWC SASSED`)

![SASSED Complex Preprocessing and 8-Look k-Space Video](../results/figures/visual_example_4_sassed_subaperture_kspace.png)

---

## 9. Quantitative Cross-Model Benchmark Charts (`Clipstral` vs. `DINOv2` vs. `YOLOv7-tiny`)

![Cross-Dataset Head-to-Head Overview](../results/figures/head_to_head_overview.png)

![Few-Shot Learning Curves across SASSED, SCTD, and ApertureLab SAS](../results/figures/few_shot_and_ablations.png)

![YOLOv7 Training Curves and Two-Stage Embedder Fusion](../results/figures/yolov7_and_twostage_fusion.png)
