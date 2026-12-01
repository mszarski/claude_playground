#!/usr/bin/env python3
"""Generate publication-quality comparison figures from SAS experiment JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_all(results_dir: Path) -> None:
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    emb_path = results_dir / "embedding_experiments.json"
    y_sctd_path = results_dir / "yolov7_sctd.json"
    y_ap_path = results_dir / "yolov7_aperturelab.json"

    emb = json.loads(emb_path.read_text())

    # -----------------------------------------------------------------------
    # Figure 1: Cross-Dataset Head-to-Head (Clipstral ZS vs Clipstral LP vs DINOv2 LP)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    # Panel A: SASSED Real Underwater SAS Seabed Classification (Test Acc & Macro-F1)
    sas = emb["sassed"]
    sas_models = [
        "Clipstral ZS\n(Short)",
        "Clipstral ZS\n(Phenom.)",
        "Clipstral\nLinear Probe",
        "DINOv2\nLinear Probe",
        "Clipstral\nk-NN (k=5)",
        "DINOv2\nk-NN (k=5)",
    ]
    sas_acc = [
        sas["zero_shot_clipstral_test"]["log_db_short_prompts"]["accuracy"],
        sas["zero_shot_clipstral_test"]["log_db_phenomenology_prompts"]["accuracy"],
        sas["preprocessing_ablation_probes"]["clipstral_log_db"]["linear_probe"]["accuracy"],
        sas["preprocessing_ablation_probes"]["dinov2_cls_log_db"]["linear_probe"]["accuracy"],
        sas["preprocessing_ablation_probes"]["clipstral_log_db"]["knn_5"]["accuracy"],
        sas["preprocessing_ablation_probes"]["dinov2_cls_log_db"]["knn_5"]["accuracy"],
    ]
    sas_f1 = [
        sas["zero_shot_clipstral_test"]["log_db_short_prompts"]["macro_f1"],
        sas["zero_shot_clipstral_test"]["log_db_phenomenology_prompts"]["macro_f1"],
        sas["preprocessing_ablation_probes"]["clipstral_log_db"]["linear_probe"]["macro_f1"],
        sas["preprocessing_ablation_probes"]["dinov2_cls_log_db"]["linear_probe"]["macro_f1"],
        sas["preprocessing_ablation_probes"]["clipstral_log_db"]["knn_5"]["macro_f1"],
        sas["preprocessing_ablation_probes"]["dinov2_cls_log_db"]["knn_5"]["macro_f1"],
    ]
    x = np.arange(len(sas_models))
    w = 0.36
    axes[0].bar(x - w / 2, sas_acc, w, label="Accuracy", color="#2563eb")
    axes[0].bar(x + w / 2, sas_f1, w, label="Macro-F1", color="#60a5fa")
    axes[0].set_title("SASSED (Real Field SAS Seabed)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sas_models, rotation=28, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel B: SCTD Real Marine Targets (Full Scene vs Context Chip)
    sc = emb["sctd"]
    sc_models = [
        "Clipstral ZS\nFull Scene",
        "Clipstral ZS\nROI (Short)",
        "Clipstral ZS\nROI (Phenom.)",
        "Clipstral LP\nFull Scene",
        "DINOv2 LP\nFull Scene",
        "Clipstral LP\nROI Chip",
        "DINOv2 LP\nROI Chip",
    ]
    sc_acc = [
        sc["zero_shot_clipstral_test"]["full_scene_phenomenology_prompts"]["accuracy"],
        sc["zero_shot_clipstral_test"]["context_chip_short_prompts"]["accuracy"],
        sc["zero_shot_clipstral_test"]["context_chip_phenomenology_prompts"]["accuracy"],
        sc["supervised_probes"]["clipstral_full_scene"]["linear_probe"]["accuracy"],
        sc["supervised_probes"]["dinov2_full_scene"]["linear_probe"]["accuracy"],
        sc["supervised_probes"]["clipstral_context_chip"]["linear_probe"]["accuracy"],
        sc["supervised_probes"]["dinov2_context_chip"]["linear_probe"]["accuracy"],
    ]
    sc_f1 = [
        sc["zero_shot_clipstral_test"]["full_scene_phenomenology_prompts"]["macro_f1"],
        sc["zero_shot_clipstral_test"]["context_chip_short_prompts"]["macro_f1"],
        sc["zero_shot_clipstral_test"]["context_chip_phenomenology_prompts"]["macro_f1"],
        sc["supervised_probes"]["clipstral_full_scene"]["linear_probe"]["macro_f1"],
        sc["supervised_probes"]["dinov2_full_scene"]["linear_probe"]["macro_f1"],
        sc["supervised_probes"]["clipstral_context_chip"]["linear_probe"]["macro_f1"],
        sc["supervised_probes"]["dinov2_context_chip"]["linear_probe"]["macro_f1"],
    ]
    x2 = np.arange(len(sc_models))
    axes[1].bar(x2 - w / 2, sc_acc, w, label="Accuracy", color="#059669")
    axes[1].bar(x2 + w / 2, sc_f1, w, label="Macro-F1", color="#6ee7b7")
    axes[1].set_title("SCTD (Real Marine Wrecks & Targets)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(sc_models, rotation=28, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper left", fontsize=8.5)

    # Panel C: ApertureLab SAS v1.1 Target vs Hard Clutter (ROC-AUC & AP)
    ap = emb["aperturelab_sas"]
    ap_models = [
        "Clipstral ZS\n(Short)",
        "Clipstral ZS\n(Phenom.)",
        "Clipstral ZS\n(Squash)",
        "Clipstral ZS\n(Tight Sq)",
        "Clipstral LP\n(Shadow ROI)",
        "DINOv2 LP\n(Shadow ROI)",
    ]
    ap_auc = [
        ap["target_vs_clutter_zero_shot_clipstral_test"]["shadow_roi_keep_ratio_short_prompts"]["roc_auc"],
        ap["target_vs_clutter_zero_shot_clipstral_test"]["shadow_roi_keep_ratio_phenomenology_prompts"]["roc_auc"],
        ap["target_vs_clutter_zero_shot_clipstral_test"]["shadow_roi_squash_phenomenology_prompts"]["roc_auc"],
        ap["target_vs_clutter_zero_shot_clipstral_test"]["tight_highlight_sq_phenomenology_prompts"]["roc_auc"],
        ap["target_vs_clutter_probes"]["clipstral_shadow_roi_keep_ratio"]["linear_probe"]["roc_auc"],
        ap["target_vs_clutter_probes"]["dinov2_shadow_roi"]["linear_probe"]["roc_auc"],
    ]
    ap_ap = [
        ap["target_vs_clutter_zero_shot_clipstral_test"]["shadow_roi_keep_ratio_short_prompts"]["avg_precision"],
        ap["target_vs_clutter_zero_shot_clipstral_test"]["shadow_roi_keep_ratio_phenomenology_prompts"]["avg_precision"],
        ap["target_vs_clutter_zero_shot_clipstral_test"]["shadow_roi_squash_phenomenology_prompts"]["avg_precision"],
        ap["target_vs_clutter_zero_shot_clipstral_test"]["tight_highlight_sq_phenomenology_prompts"]["avg_precision"],
        ap["target_vs_clutter_probes"]["clipstral_shadow_roi_keep_ratio"]["linear_probe"]["avg_precision"],
        ap["target_vs_clutter_probes"]["dinov2_shadow_roi"]["linear_probe"]["avg_precision"],
    ]
    x3 = np.arange(len(ap_models))
    axes[2].bar(x3 - w / 2, ap_auc, w, label="ROC-AUC", color="#d97706")
    axes[2].bar(x3 + w / 2, ap_ap, w, label="Avg Precision", color="#fcd34d")
    axes[2].set_title("ApertureLab SAS v1.1 (Target vs Clutter ATR)")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(ap_models, rotation=28, ha="right", fontsize=8.5)
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "head_to_head_overview.png")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Low-Shot Learning Curves (1, 2, 4, 8, 16 shots/class) & SAS Ablations
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=160)
    shots = [1, 2, 4, 8, 16]

    for ax_idx, (ds_key, fs_key, title) in enumerate(
        [
            ("sassed", "few_shot_log_db", "SASSED Few-Shot Accuracy"),
            ("sctd", "few_shot_context_chips", "SCTD Few-Shot Accuracy"),
            ("aperturelab_sas", "few_shot_target_vs_clutter", "ApertureLab SAS Few-Shot ROC-AUC"),
        ]
    ):
        fs = emb[ds_key][fs_key]
        c_key = "clipstral_shadow_roi" if "clipstral_shadow_roi" in fs else "clipstral"
        d_key = "dinov2_shadow_roi" if "dinov2_shadow_roi" in fs else "dinov2"
        metric_field = "auc_mean" if ax_idx == 2 else "accuracy_mean"

        c_vals = [fs[c_key][f"{s}_shot"][metric_field] for s in shots]
        d_vals = [fs[d_key][f"{s}_shot"][metric_field] for s in shots]

        axes[ax_idx].plot(shots, c_vals, "o-", lw=2.2, color="#dc2626", label="Clipstral (1.24B)")
        axes[ax_idx].plot(shots, d_vals, "s--", lw=2.2, color="#1d4ed8", label="DINOv2-Base (86M)")
        axes[ax_idx].set_xscale("log", base=2)
        axes[ax_idx].set_xticks(shots)
        axes[ax_idx].set_xticklabels([str(s) for s in shots])
        axes[ax_idx].set_xlabel("Labeled Examples per Class (Shots)")
        axes[ax_idx].set_ylabel("ROC-AUC" if ax_idx == 2 else "Test Accuracy")
        axes[ax_idx].set_title(title)
        axes[ax_idx].grid(True, alpha=0.25)
        axes[ax_idx].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "few_shot_and_ablations.png")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: YOLOv7 Training Curves & Two-Stage YOLOv7 + Clipstral / DINOv2 mAP@0.5
    # -----------------------------------------------------------------------
    if y_sctd_path.exists() and y_ap_path.exists():
        y_sc = json.loads(y_sctd_path.read_text())
        y_ap = json.loads(y_ap_path.read_text())

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=160)

        for idx, (y_obj, title, color) in enumerate(
            [(y_sc, "YOLOv7-tiny Val mAP@0.5 (SCTD)", "#059669"), (y_ap, "YOLOv7-tiny Val mAP@0.5 (ApertureLab SAS)", "#d97706")]
        ):
            hist = y_obj.get("val_history", [])
            ep = list(range(1, len(hist) + 1))
            m50 = [h["map50"] for h in hist]
            rec = [h["recall"] for h in hist]
            axes[idx].plot(ep, m50, "-", lw=2.2, color=color, label="Val mAP@0.5")
            axes[idx].plot(ep, rec, "--", lw=1.6, color="#6b7280", label="Val Recall")
            axes[idx].set_xlabel("Epoch")
            axes[idx].set_ylabel("Score")
            axes[idx].set_ylim(0, 1.02)
            axes[idx].set_title(title)
            axes[idx].grid(True, alpha=0.25)
            axes[idx].legend()

        # Panel 3: Two-Stage Fusion mAP@0.5 Comparison
        fusion_sc = emb["sctd"].get("two_stage_yolov7_fusion_map50", {})
        fusion_ap = emb["aperturelab_sas"].get("two_stage_yolov7_fusion_map50", {})
        if fusion_sc and fusion_ap:
            labels_f = ["YOLOv7\nAlone", "YOLOv7 +\nClipstral ZS", "YOLOv7 +\nClipstral LP", "YOLOv7 +\nDINOv2 LP"]
            keys_f = [
                "yolov7_proposals_alone",
                "yolov7_plus_clipstral_zeroshot",
                "yolov7_plus_clipstral_linear_probe",
                "yolov7_plus_dinov2_linear_probe",
            ]
            sc_m = [fusion_sc[k]["map50"] for k in keys_f]
            ap_m = [fusion_ap[k]["map50"] for k in keys_f]
            xf = np.arange(len(labels_f))
            axes[2].bar(xf - 0.18, sc_m, 0.35, label="SCTD Test mAP@0.5", color="#059669")
            axes[2].bar(xf + 0.18, ap_m, 0.35, label="ApertureLab Test mAP@0.5", color="#d97706")
            axes[2].set_xticks(xf)
            axes[2].set_xticklabels(labels_f, fontsize=8.5)
            axes[2].set_ylim(0, 1.02)
            axes[2].set_title("Two-Stage Detector + Embedder Fusion")
            axes[2].grid(axis="y", alpha=0.25)
            axes[2].legend()

        fig.tight_layout()
        fig.savefig(fig_dir / "yolov7_and_twostage_fusion.png")
        plt.close(fig)

    print(f"[Plots] Saved figures to {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("sas_experiments/results"))
    args = parser.parse_args()
    plot_all(args.results_dir)


if __name__ == "__main__":
    main()
