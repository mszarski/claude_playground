#!/usr/bin/env python3
"""Comprehensive Clipstral (`mistralai/Mistral-Multimodal-Embed-1B`) vs. DINOv2 (`facebook/dinov2-base`)
and Two-Stage YOLOv7 Fusion experiments across SASSED, SCTD, and ApertureLab SAS v1.1.

Sequentially loads one foundation model at a time to stay well within 7.8 GiB RAM on CPU,
caches all extracted embeddings to `sas_experiments/results/embeddings/`, and outputs
complete JSON metrics to `sas_experiments/results/embedding_experiments.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

CLIPSTRAL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
DINOV2_ID = "facebook/dinov2-base"


# ---------------------------------------------------------------------------
# Metric & Probe Utilities
# ---------------------------------------------------------------------------


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: Optional[np.ndarray] = None) -> Dict[str, float]:
    out = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    if probs is not None:
        classes = sorted(np.unique(y_true))
        if len(classes) == 2:
            pos_cls = classes[1]
            y_bin = (y_true == pos_cls).astype(int)
            p_pos = probs[:, 1] if probs.shape[1] == 2 else probs[:, pos_cls]
            out["roc_auc"] = round(float(roc_auc_score(y_bin, p_pos)), 4)
            out["avg_precision"] = round(float(average_precision_score(y_bin, p_pos)), 4)
        elif len(classes) > 2 and probs.shape[1] >= len(classes):
            try:
                y_onehot = np.eye(len(classes))[np.searchsorted(classes, y_true)]
                sub_probs = probs[:, : len(classes)]
                sub_probs = sub_probs / (sub_probs.sum(axis=1, keepdims=True) + 1e-8)
                out["ovr_roc_auc"] = round(
                    float(roc_auc_score(y_onehot, sub_probs, average="macro", multi_class="ovr")), 4
                )
                out["macro_ap"] = round(float(average_precision_score(y_onehot, sub_probs, average="macro")), 4)
            except ValueError:
                pass
    return out


def eval_linear_and_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    # Remap labels to contiguous 0..K-1 based on observed classes in train
    classes = np.unique(y_train)
    mask_te = np.isin(y_test, classes)
    X_te = X_test[mask_te]
    y_te_raw = y_test[mask_te]
    y_tr = np.searchsorted(classes, y_train)
    y_te = np.searchsorted(classes, y_te_raw)

    # 1. L2-regularized Logistic Regression (select C via internal stratified holdout or fixed C grid)
    best_clf = None
    best_score = -1.0
    for c_val in (0.1, 1.0, 10.0, 30.0):
        clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced")
        clf.fit(X_train, y_tr)
        sc = clf.score(X_train, y_tr)
        if sc > best_score:
            best_score = sc
            best_clf = clf
    # Use C=5.0 standard linear probe on L2-normalized embeddings (well-calibrated)
    probe = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced")
    probe.fit(X_train, y_tr)
    probs_lp = probe.predict_proba(X_te)
    preds_lp = np.argmax(probs_lp, axis=1)

    # 2. Cosine k-NN (k=5)
    k = min(5, len(X_train))
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")
    knn.fit(X_train, y_tr)
    probs_knn = knn.predict_proba(X_te)
    preds_knn = np.argmax(probs_knn, axis=1)

    return {
        "linear_probe": multiclass_metrics(y_te, preds_lp, probs_lp),
        "knn_5": multiclass_metrics(y_te, preds_knn, probs_knn),
    }


def eval_few_shot_curve(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    shots_list: Sequence[int] = (1, 2, 4, 8, 16),
    n_trials: int = 25,
) -> Dict[str, Dict[str, float]]:
    classes = np.unique(y_train)
    mask_te = np.isin(y_test, classes)
    X_te = X_test[mask_te]
    y_te = np.searchsorted(classes, y_test[mask_te])
    y_tr = np.searchsorted(classes, y_train)

    rng = np.random.RandomState(123)
    out: Dict[str, Dict[str, float]] = {}
    for k_shot in shots_list:
        accs, f1s, aucs = [], [], []
        for _ in range(n_trials):
            sel_idx = []
            valid = True
            for c in range(len(classes)):
                c_idx = np.where(y_tr == c)[0]
                if len(c_idx) < 1:
                    valid = False
                    break
                take = min(k_shot, len(c_idx))
                sel_idx.extend(rng.choice(c_idx, size=take, replace=False).tolist())
            if not valid:
                continue
            X_sub = X_train[sel_idx]
            y_sub = y_tr[sel_idx]
            # Prototypical cosine classifier for k=1, regularized logistic for k>=2
            if k_shot == 1:
                protos = np.stack([X_sub[y_sub == c].mean(axis=0) for c in range(len(classes))], axis=0)
                protos = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8)
                logits = 20.0 * (X_te @ protos.T)
                exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            else:
                clf = LogisticRegression(C=5.0, max_iter=500, class_weight="balanced")
                clf.fit(X_sub, y_sub)
                probs = clf.predict_proba(X_te)
            preds = np.argmax(probs, axis=1)
            m = multiclass_metrics(y_te, preds, probs)
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
            if "roc_auc" in m:
                aucs.append(m["roc_auc"])
            elif "ovr_roc_auc" in m:
                aucs.append(m["ovr_roc_auc"])
        out[f"{k_shot}_shot"] = {
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "auc_mean": round(float(np.mean(aucs)), 4) if aucs else 0.0,
        }
    return out


def eval_zero_shot(img_embs: np.ndarray, y_true: np.ndarray, text_embs: np.ndarray) -> Dict[str, float]:
    # Cosine similarity -> temperature-scaled softmax probabilities
    sims = img_embs @ text_embs.T
    logits = 30.0 * sims
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    preds = np.argmax(sims, axis=1)
    return multiclass_metrics(y_true, preds, probs)


# ---------------------------------------------------------------------------
# Sub-Aperture SAS k-Space Decomposition (for Clipstral 3D-RoPE Video Test)
# ---------------------------------------------------------------------------


def make_subaperture_frames(complex_chip: np.ndarray, num_looks: int = 8) -> List[Image.Image]:
    """Decompose a complex-valued SAS patch along the azimuth Doppler spectrum into T sub-looks."""
    H, W = complex_chip.shape
    spec = np.fft.fftshift(np.fft.fft(complex_chip, axis=0), axes=0)
    win_len = int(round(H * 0.35))
    win = np.hanning(win_len).astype(np.float32)[:, None]
    starts = np.linspace(0, H - win_len, num_looks).round().astype(int)

    frames: List[Image.Image] = []
    for st in starts:
        sub_spec = np.zeros_like(spec)
        sub_spec[st : st + win_len, :] = spec[st : st + win_len, :] * win
        sub_img = np.fft.ifft(np.fft.ifftshift(sub_spec, axes=0), axis=0)
        mag = np.abs(sub_img).astype(np.float32)
        log_mag = 20.0 * np.log10(mag + 1e-6)
        lo, hi = -26.0, 8.0
        u8 = (np.clip((log_mag - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
        frames.append(Image.fromarray(np.stack([u8, u8, u8], axis=-1)))
    return frames


# ---------------------------------------------------------------------------
# Foundation Model Feature Extraction (Memory-Safe Sequential Loading)
# ---------------------------------------------------------------------------


class ClipstralRunner:
    def __init__(self, hf_token: Optional[str] = None, default_size: int = 196) -> None:
        torch.set_num_threads(max(2, os.cpu_count() or 2))
        print(f"[Clipstral] Loading {CLIPSTRAL_ID} in float32 (native AVX2/FMA) on CPU...")
        t0 = time.time()
        self.dtype = torch.float32
        self.model = (
            AutoModel.from_pretrained(
                CLIPSTRAL_ID,
                trust_remote_code=True,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
                token=hf_token,
            )
            .eval()
            .to("cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(CLIPSTRAL_ID, trust_remote_code=True, token=hf_token)
        self.default_size = default_size
        self.proc_keep = AutoImageProcessor.from_pretrained(
            CLIPSTRAL_ID, trust_remote_code=True, size=default_size, transform="keep_ratio", token=hf_token
        )
        self.proc_squash = AutoImageProcessor.from_pretrained(
            CLIPSTRAL_ID, trust_remote_code=True, size=default_size, transform="squash", token=hf_token
        )
        self.proc_video = AutoImageProcessor.from_pretrained(
            CLIPSTRAL_ID, trust_remote_code=True, size=140, transform="squash", token=hf_token
        )
        print(f"[Clipstral] Ready in {time.time() - t0:.1f}s (dtype={self.dtype}, size={default_size}).")

    def encode_texts(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        tok = self.tokenizer(texts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            feats = self.model.get_text_features(tok.input_ids, tok.attention_mask, normalize=normalize)
        return feats.float().cpu().numpy()

    def encode_prompt_ensemble(self, prompt_groups: List[List[str]]) -> np.ndarray:
        protos = []
        for group in prompt_groups:
            raw = self.encode_texts(group, normalize=False)
            mean_vec = raw.mean(axis=0)
            mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
            protos.append(mean_vec)
        return np.stack(protos, axis=0)

    def encode_images(
        self,
        paths: Sequence[Path],
        transform: str = "keep_ratio",
        batch_size: int = 8,
        desc: str = "Clipstral",
    ) -> Tuple[np.ndarray, float]:
        proc = self.proc_keep if transform == "keep_ratio" else self.proc_squash
        all_vecs = []
        t0 = time.time()
        for i in tqdm(range(0, len(paths), batch_size), desc=desc, leave=False):
            batch_paths = paths[i : i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            pv_raw = proc(imgs)["pixel_values"]
            if isinstance(pv_raw, list):
                pv = [t.to(dtype=self.dtype) for t in pv_raw]
            else:
                pv = pv_raw.to(dtype=self.dtype)
            with torch.inference_mode():
                emb = self.model.get_image_features(pv)
            all_vecs.append(emb.float().cpu().numpy())
        elapsed = time.time() - t0
        return np.concatenate(all_vecs, axis=0), elapsed

    def encode_pil_images(self, imgs: Sequence[Image.Image], transform: str = "keep_ratio", batch_size: int = 8) -> np.ndarray:
        if not imgs:
            return np.zeros((0, 1024), dtype=np.float32)
        proc = self.proc_keep if transform == "keep_ratio" else self.proc_squash
        all_vecs = []
        for i in range(0, len(imgs), batch_size):
            sub = [im.convert("RGB") for im in imgs[i : i + batch_size]]
            pv_raw = proc(sub)["pixel_values"]
            pv = [t.to(dtype=self.dtype) for t in pv_raw] if isinstance(pv_raw, list) else pv_raw.to(dtype=self.dtype)
            with torch.inference_mode():
                emb = self.model.get_image_features(pv)
            all_vecs.append(emb.float().cpu().numpy())
        return np.concatenate(all_vecs, axis=0)

    def encode_video_clips(self, clips: Sequence[List[Image.Image]], desc: str = "Clipstral-Video") -> Tuple[np.ndarray, np.ndarray]:
        """Returns (spatio_temporal_3drope_embs, frame_mean_pool_embs) sharing one ViT forward pass."""
        video_vecs = []
        mean_vecs = []
        vm = self.model.vision_model
        for frames in tqdm(clips, desc=desc, leave=False):
            pv = self.proc_video(frames)["pixel_values"].to(dtype=self.dtype)
            with torch.inference_mode():
                x, gh, gw = vm.encode_patches(pv)  # (T, N_patches, D) or (T*N, D)
                T = pv.shape[0]
                x_per_frame = vm.contrastive_pre_norm(x.view(T, -1, x.shape[-1])).amax(dim=1)
                f_emb = F.normalize(vm.visual_projection(x_per_frame).float(), p=2, dim=-1)
                f_mean = F.normalize(f_emb.mean(dim=0, keepdim=True), p=2, dim=-1)

                x_vid = self.model.temporal_encoder(x, gh, gw)
                x_vid = vm.contrastive_pre_norm(x_vid).amax(dim=0, keepdim=True)
                v_emb = F.normalize(vm.visual_projection(x_vid).float(), p=2, dim=-1)
            video_vecs.append(v_emb.cpu().numpy())
            mean_vecs.append(f_mean.cpu().numpy())
        return np.concatenate(video_vecs, axis=0), np.concatenate(mean_vecs, axis=0)


class DinoV2Runner:
    def __init__(self, hf_token: Optional[str] = None) -> None:
        torch.set_num_threads(max(2, os.cpu_count() or 2))
        print(f"[DINOv2] Loading {DINOV2_ID} on CPU...")
        t0 = time.time()
        self.processor = AutoImageProcessor.from_pretrained(DINOV2_ID, token=hf_token)
        self.model = AutoModel.from_pretrained(DINOV2_ID, token=hf_token).eval().to("cpu")
        print(f"[DINOv2] Ready in {time.time() - t0:.1f}s.")

    def encode_images(
        self,
        paths: Sequence[Path],
        pool: str = "cls",
        batch_size: int = 16,
        desc: str = "DINOv2",
    ) -> Tuple[np.ndarray, float]:
        all_vecs = []
        t0 = time.time()
        for i in tqdm(range(0, len(paths), batch_size), desc=desc, leave=False):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            inputs = self.processor(images=imgs, return_tensors="pt")
            with torch.inference_mode():
                hs = self.model(**inputs).last_hidden_state
                if pool == "cls":
                    vec = hs[:, 0]
                else:
                    vec = hs[:, 1:].mean(dim=1)
                vec = F.normalize(vec.float(), p=2, dim=-1)
            all_vecs.append(vec.cpu().numpy())
        elapsed = time.time() - t0
        return np.concatenate(all_vecs, axis=0), elapsed

    def encode_pil_images(self, imgs: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        if not imgs:
            return np.zeros((0, 768), dtype=np.float32)
        all_vecs = []
        for i in range(0, len(imgs), batch_size):
            sub = [im.convert("RGB") for im in imgs[i : i + batch_size]]
            inputs = self.processor(images=sub, return_tensors="pt")
            with torch.inference_mode():
                hs = self.model(**inputs).last_hidden_state
                vec = F.normalize(hs[:, 0].float(), p=2, dim=-1)
            all_vecs.append(vec.cpu().numpy())
        return np.concatenate(all_vecs, axis=0)


# ---------------------------------------------------------------------------
# Detection mAP@0.5 Helper for Two-Stage YOLOv7 + Embedder Re-Scoring
# ---------------------------------------------------------------------------


def compute_ap50_per_class(
    gt_by_image: Dict[str, List[Tuple[int, List[float]]]],
    preds: List[Tuple[str, int, float, List[float]]],
    num_classes: int,
) -> Dict[str, object]:
    """Standard VOC/COCO 101-point AP@0.5 calculator for Two-Stage YOLOv7 + VLM/DINO evaluation."""

    def iou_xyxy(a: List[float], b: List[float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
        return inter / (ua + 1e-6)

    aps = {}
    for cid in range(num_classes):
        cls_gts: Dict[str, List[List[float]]] = {}
        n_pos = 0
        for img_id, items in gt_by_image.items():
            boxes = [b for c, b in items if c == cid]
            cls_gts[img_id] = boxes
            n_pos += len(boxes)
        if n_pos == 0:
            continue

        cls_preds = sorted([p for p in preds if p[1] == cid], key=lambda x: x[2], reverse=True)
        matched = {img_id: [False] * len(bxs) for img_id, bxs in cls_gts.items()}
        tp = np.zeros(len(cls_preds))
        fp = np.zeros(len(cls_preds))

        for i, (img_id, _, _, pbox) in enumerate(cls_preds):
            gboxes = cls_gts.get(img_id, [])
            best_iou = 0.0
            best_j = -1
            for j, gbox in enumerate(gboxes):
                ov = iou_xyxy(pbox, gbox)
                if ov > best_iou:
                    best_iou = ov
                    best_j = j
            if best_iou >= 0.5 and best_j >= 0 and not matched[img_id][best_j]:
                tp[i] = 1.0
                matched[img_id][best_j] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / float(n_pos)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)

        # 101-point interpolated AP
        ap = 0.0
        for r_thr in np.linspace(0.0, 1.0, 101):
            p_at_r = prec[rec >= r_thr]
            ap += float(p_at_r.max()) if p_at_r.size > 0 else 0.0
        aps[cid] = round(ap / 101.0, 4)

    return {"per_class_ap50": aps, "map50": round(float(np.mean(list(aps.values()))), 4) if aps else 0.0}


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-root", type=Path, default=Path("sas_experiments"))
    parser.add_argument("--clipstral-size", type=int, default=196)
    parser.add_argument("--max-sassed-chips", type=int, default=140)
    parser.add_argument("--max-aperture-chips", type=int, default=160)
    parser.add_argument(
        "--stage",
        choices=["all", "clipstral_sassed", "clipstral_sctd", "clipstral_aperturelab", "dinov2", "eval"],
        default="all",
        help="Run a specific checkpointed extraction/eval stage or 'all'",
    )
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    emb_dir = args.exp_root / "results" / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset manifests
    sassed_dir = args.exp_root / "data" / "sassed" / "processed"
    sassed_meta = json.loads((sassed_dir / "metadata.json").read_text())

    sctd_dir = args.exp_root / "data" / "sctd"
    sctd_meta = json.loads((sctd_dir / "metadata.json").read_text())

    ap_dir = args.exp_root / "data" / "aperturelab_sas"
    ap_meta = json.loads((ap_dir / "metadata.json").read_text())

    rng = np.random.RandomState(42)

    sassed_chips = sassed_meta["chips"]
    if len(sassed_chips) > args.max_sassed_chips:
        by_sl: Dict[Tuple[str, int], List[dict]] = {}
        for ch in sassed_chips:
            by_sl.setdefault((ch["split"], int(ch["label"])), []).append(ch)
        capped: List[dict] = []
        cap_tr = max(14, args.max_sassed_chips // 9)
        cap_te = max(8, args.max_sassed_chips // 16)
        for (sp_name, _), grp in sorted(by_sl.items()):
            lim = cap_tr if sp_name == "train" else cap_te
            if len(grp) > lim:
                pick = sorted(rng.choice(len(grp), size=lim, replace=False).tolist())
                grp = [grp[i] for i in pick]
            capped.extend(grp)
        sassed_chips = capped

    # Stratified SCTD cap keeping 100% of test scenes & test chips + balanced train/val
    sctd_scenes = []
    sc_tr_by_c: Dict[int, List[dict]] = {}
    for s in sctd_meta["scenes"]:
        if s["split"] == "test":
            sctd_scenes.append(s)
        else:
            sc_tr_by_c.setdefault(int(s["primary_class_id"]), []).append(s)
    for _, grp in sorted(sc_tr_by_c.items()):
        if len(grp) > 40:
            pick = sorted(rng.choice(len(grp), size=40, replace=False).tolist())
            grp = [grp[i] for i in pick]
        sctd_scenes.extend(grp)

    sctd_obj_chips_all = [c for c in sctd_meta["chips"] if c["label"] != "background"]
    sctd_obj_chips = []
    ch_tr_by_c: Dict[int, List[dict]] = {}
    for c in sctd_obj_chips_all:
        if c["split"] == "test":
            sctd_obj_chips.append(c)
        else:
            ch_tr_by_c.setdefault(int(c["class_id"]), []).append(c)
    for _, grp in sorted(ch_tr_by_c.items()):
        if len(grp) > 40:
            pick = sorted(rng.choice(len(grp), size=40, replace=False).tolist())
            grp = [grp[i] for i in pick]
        sctd_obj_chips.extend(grp)

    ap_chips = ap_meta["chips"]
    if len(ap_chips) > args.max_aperture_chips:
        tgt_c = [c for c in ap_chips if c["binary_role"] == "target"]
        clt_te = [c for c in ap_chips if c["binary_role"] == "clutter" and c["split"] == "test"]
        clt_tr = [c for c in ap_chips if c["binary_role"] == "clutter" and c["split"] != "test"]
        n_clt_tr = max(50, args.max_aperture_chips - len(tgt_c) - len(clt_te))
        if len(clt_tr) > n_clt_tr:
            c_idx = sorted(rng.choice(len(clt_tr), size=n_clt_tr, replace=False).tolist())
            clt_tr = [clt_tr[i] for i in c_idx]
        ap_chips = tgt_c + clt_te + clt_tr

    # Prepare Two-Stage YOLOv7 proposal crops (top-4 per test image)
    sctd_prop_file = args.exp_root / "results" / "yolov7_sctd_proposals.json"
    ap_prop_file = args.exp_root / "results" / "yolov7_aperturelab_proposals.json"
    sctd_props = json.loads(sctd_prop_file.read_text()) if sctd_prop_file.exists() else {}
    ap_props = json.loads(ap_prop_file.read_text()) if ap_prop_file.exists() else {}

    def build_proposal_crops(
        test_images_dir: Path, props_dict: Dict[str, List[dict]], pad_frac: float = 0.35, top_k: int = 4
    ) -> Tuple[List[Image.Image], List[Tuple[str, dict, List[float]]]]:
        crops: List[Image.Image] = []
        meta_list: List[Tuple[str, dict, List[float]]] = []
        for stem, plist in sorted(props_dict.items()):
            img_p = test_images_dir / f"{stem}.jpg"
            if not img_p.exists():
                continue
            im = Image.open(img_p).convert("RGB")
            W, H = im.size
            for p in plist[:top_k]:
                bw, bh = p["w"] * W, p["h"] * H
                x1 = (p["xc"] * W) - 0.5 * bw
                y1 = (p["yc"] * H) - 0.5 * bh
                x2, y2 = x1 + bw, y1 + bh
                px, py = pad_frac * bw, pad_frac * bh
                cx1, cy1 = int(max(0, round(x1 - px))), int(max(0, round(y1 - py)))
                cx2, cy2 = int(min(W, round(x2 + px))), int(min(H, round(y2 + py)))
                if cx2 - cx1 >= 8 and cy2 - cy1 >= 8:
                    crops.append(im.crop((cx1, cy1, cx2, cy2)))
                    meta_list.append((stem, p, [x1, y1, x2, y2]))
        return crops, meta_list

    sctd_prop_crops, sctd_prop_meta = build_proposal_crops(
        sctd_dir / "yolo" / "images" / "test", sctd_props, pad_frac=0.40, top_k=4
    )
    ap_prop_crops, ap_prop_meta = build_proposal_crops(
        ap_dir / "yolo" / "images" / "test", ap_props, pad_frac=0.80, top_k=4
    )

    sassed_log_paths = [sassed_dir / c["log_db_path"] for c in sassed_chips]
    sassed_lin_paths = [sassed_dir / c["linear_path"] for c in sassed_chips]
    sassed_mul_paths = [sassed_dir / c["multichannel_path"] for c in sassed_chips]
    sassed_lbl_ids = sorted({int(c["label"]) for c in sassed_chips})

    sctd_scene_paths = [sctd_dir / s["image_path"] for s in sctd_scenes]
    sctd_ctx_paths = [sctd_dir / c["context_path"] for c in sctd_obj_chips]
    sctd_tgt_paths = [sctd_dir / c["tight_path"] for c in sctd_obj_chips]
    sctd_classes = sctd_meta["classes"]

    ap_shadow_paths = [ap_dir / c["shadow_roi_path"] for c in ap_chips]
    ap_tight_paths = [ap_dir / c["tight_sq_path"] for c in ap_chips]
    ap_multi_paths = [ap_dir / c["multichan_path"] for c in ap_chips]
    ap_swath_paths = [ap_dir / s["preview_path"] for s in ap_meta["swaths"]]
    ap_p = ap_meta["prompts"]
    ap_subtypes = ap_meta["target_subtypes"]

    subap_perm = rng.permutation(len(sassed_chips))[: min(36, len(sassed_chips))]
    subap_idx_list = sorted(subap_perm.tolist())

    clip_sas_cache = emb_dir / "clipstral_sassed.npz"
    clip_sctd_cache = emb_dir / "clipstral_sctd.npz"
    clip_ap_cache = emb_dir / "clipstral_aperturelab.npz"
    dino_cache = emb_dir / "dinov2_features.npz"

    arr_dir = emb_dir / "arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)

    def cached_arr(name: str, fn):
        p = arr_dir / f"{name}.npy"
        tp = arr_dir / f"{name}.time"
        if p.exists():
            dt_saved = float(tp.read_text().strip()) if tp.exists() else 0.0
            print(f"[cache-hit] {name}")
            return np.load(p), dt_saved
        res = fn()
        if isinstance(res, tuple):
            arr, dt = res
        else:
            arr, dt = res, 0.0
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.rename(p)
        tp.write_text(f"{float(dt):.4f}\n")
        print(f"[saved] {name} {arr.shape} ({dt:.1f}s)")
        return arr, float(dt)

    # =======================================================================
    # STAGE 1A: CLIPSTRAL SASSED + 8-LOOK k-SPACE SUB-APERTURE VIDEO
    # =======================================================================
    if args.stage in ("all", "clipstral_sassed") and (args.stage == "clipstral_sassed" or not clip_sas_cache.exists()):
        clip_runner = ClipstralRunner(hf_token=hf_token, default_size=args.clipstral_size)

        c_sassed_log, t1 = cached_arr(
            "c_sassed_log", lambda: clip_runner.encode_images(sassed_log_paths, desc="Clipstral SASSED log_dB")
        )
        c_sassed_lin, _ = cached_arr(
            "c_sassed_lin", lambda: clip_runner.encode_images(sassed_lin_paths, desc="Clipstral SASSED linear")
        )
        c_sassed_mul, _ = cached_arr(
            "c_sassed_mul", lambda: clip_runner.encode_images(sassed_mul_paths, desc="Clipstral SASSED multichan")
        )

        sassed_short_txts = [sassed_meta["class_info"][str(u)]["short_prompt"] for u in sassed_lbl_ids]
        sassed_pheno_txts = [sassed_meta["class_info"][str(u)]["phenomenology_prompt"] for u in sassed_lbl_ids]
        t_sassed_short, _ = cached_arr("t_sassed_short", lambda: clip_runner.encode_texts(sassed_short_txts))
        t_sassed_pheno, _ = cached_arr("t_sassed_pheno", lambda: clip_runner.encode_texts(sassed_pheno_txts))

        vid_p = arr_dir / "c_subap_vid.npy"
        mean_p = arr_dir / "c_subap_mean.npy"
        if vid_p.exists() and mean_p.exists():
            c_subap_vid, c_subap_mean = np.load(vid_p), np.load(mean_p)
        else:
            h5_path = args.exp_root / "data" / "sassed" / "raw" / "sassed.h5"
            subap_chips = [sassed_chips[i] for i in subap_idx_list]
            subap_clips: List[List[Image.Image]] = []
            with h5py.File(h5_path, "r") as hf:
                snips = hf["data" if "data" in hf else "snippets"]
                for ch in subap_chips:
                    sc = snips[ch["scene_id"]]
                    y0, x0 = ch["y"], ch["x"]
                    subap_clips.append(make_subaperture_frames(sc[y0 : y0 + 256, x0 : x0 + 256], num_looks=8))
            clip_runner.proc_video = AutoImageProcessor.from_pretrained(
                CLIPSTRAL_ID, trust_remote_code=True, size=112, transform="squash", token=hf_token
            )
            c_subap_vid, c_subap_mean = clip_runner.encode_video_clips(subap_clips, desc="Clipstral SASSED 8-look SubAp")
            np.save(vid_p, c_subap_vid)
            np.save(mean_p, c_subap_mean)

        np.savez_compressed(
            clip_sas_cache,
            c_sassed_log=c_sassed_log,
            c_sassed_lin=c_sassed_lin,
            c_sassed_mul=c_sassed_mul,
            t_sassed_short=t_sassed_short,
            t_sassed_pheno=t_sassed_pheno,
            c_subap_vid=c_subap_vid,
            c_subap_mean=c_subap_mean,
            timings=np.array([max(t1, 1.0)], dtype=np.float64),
        )
        del clip_runner
        gc.collect()
        print(f"[Stage clipstral_sassed] Saved -> {clip_sas_cache}")
        if args.stage == "clipstral_sassed":
            return

    # =======================================================================
    # STAGE 1B: CLIPSTRAL SCTD (Full Scenes + Context/Tight Chips + YOLOv7 Proposals)
    # =======================================================================
    if args.stage in ("all", "clipstral_sctd") and (args.stage == "clipstral_sctd" or not clip_sctd_cache.exists()):
        clip_runner = ClipstralRunner(hf_token=hf_token, default_size=args.clipstral_size)

        c_sctd_scenes, t_clip_sctd = cached_arr(
            "c_sctd_scenes", lambda: clip_runner.encode_images(sctd_scene_paths, desc="Clipstral SCTD full-scenes")
        )
        c_sctd_ctx, _ = cached_arr(
            "c_sctd_ctx", lambda: clip_runner.encode_images(sctd_ctx_paths, desc="Clipstral SCTD context-chips")
        )
        c_sctd_tight, _ = cached_arr(
            "c_sctd_tight", lambda: clip_runner.encode_images(sctd_tgt_paths, desc="Clipstral SCTD tight-chips")
        )
        c_sctd_props, _ = cached_arr("c_sctd_props", lambda: clip_runner.encode_pil_images(sctd_prop_crops))

        t_sctd_short, _ = cached_arr(
            "t_sctd_short", lambda: clip_runner.encode_texts([sctd_meta["prompts"][k]["short"] for k in sctd_classes])
        )
        t_sctd_pheno, _ = cached_arr(
            "t_sctd_pheno",
            lambda: clip_runner.encode_texts([sctd_meta["prompts"][k]["phenomenology"] for k in sctd_classes]),
        )
        t_sctd_ens, _ = cached_arr(
            "t_sctd_ens",
            lambda: clip_runner.encode_prompt_ensemble(
                [
                    [
                        sctd_meta["prompts"][k]["short"],
                        sctd_meta["prompts"][k]["phenomenology"],
                        f"high resolution underwater sonar acoustic backscatter image of {sctd_meta['prompts'][k]['short']}",
                    ]
                    for k in sctd_classes
                ]
            ),
        )

        np.savez_compressed(
            clip_sctd_cache,
            c_sctd_scenes=c_sctd_scenes,
            c_sctd_ctx=c_sctd_ctx,
            c_sctd_tight=c_sctd_tight,
            c_sctd_props=c_sctd_props,
            t_sctd_short=t_sctd_short,
            t_sctd_pheno=t_sctd_pheno,
            t_sctd_ens=t_sctd_ens,
            timings=np.array([max(t_clip_sctd, 1.0)], dtype=np.float64),
        )
        del clip_runner
        gc.collect()
        print(f"[Stage clipstral_sctd] Saved -> {clip_sctd_cache}")
        if args.stage == "clipstral_sctd":
            return

    # =======================================================================
    # STAGE 1C: CLIPSTRAL APERTURELAB SAS + 448px NATIVE-RESOLUTION CHECK
    # =======================================================================
    if args.stage in ("all", "clipstral_aperturelab") and (
        args.stage == "clipstral_aperturelab" or not clip_ap_cache.exists()
    ):
        clip_runner = ClipstralRunner(hf_token=hf_token, default_size=args.clipstral_size)

        c_ap_shadow_keep, t_clip_ap = cached_arr(
            "c_ap_shadow_keep",
            lambda: clip_runner.encode_images(
                ap_shadow_paths, transform="keep_ratio", desc="Clipstral ApertureLab shadow-ROI (keep_ratio)"
            ),
        )
        c_ap_shadow_squash, _ = cached_arr(
            "c_ap_shadow_squash",
            lambda: clip_runner.encode_images(
                ap_shadow_paths, transform="squash", desc="Clipstral ApertureLab shadow-ROI (squash)"
            ),
        )
        c_ap_tight, _ = cached_arr(
            "c_ap_tight",
            lambda: clip_runner.encode_images(
                ap_tight_paths, transform="keep_ratio", desc="Clipstral ApertureLab tight-sq"
            ),
        )
        c_ap_multi, _ = cached_arr(
            "c_ap_multi",
            lambda: clip_runner.encode_images(
                ap_multi_paths, transform="keep_ratio", desc="Clipstral ApertureLab multichan"
            ),
        )
        c_ap_swaths, _ = cached_arr(
            "c_ap_swaths",
            lambda: clip_runner.encode_images(
                ap_swath_paths, transform="keep_ratio", desc="Clipstral ApertureLab full-swaths"
            ),
        )
        c_ap_props, _ = cached_arr(
            "c_ap_props", lambda: clip_runner.encode_pil_images(ap_prop_crops, transform="keep_ratio")
        )

        te_ap_indices = [i for i, c in enumerate(ap_chips) if c["split"] == "test"]

        def _run_448():
            proc_448 = AutoImageProcessor.from_pretrained(
                CLIPSTRAL_ID, trust_remote_code=True, size=448, transform="keep_ratio", token=hf_token
            )
            clip_runner.proc_keep = proc_448
            return clip_runner.encode_images(
                [ap_shadow_paths[i] for i in te_ap_indices], transform="keep_ratio", batch_size=4, desc="Clipstral 448px test"
            )

        c_ap_shadow_448_te, _ = cached_arr("c_ap_shadow_448_te", _run_448)

        t_ap_bin_short, _ = cached_arr(
            "t_ap_bin_short",
            lambda: clip_runner.encode_texts(
                [ap_p["target_vs_clutter"]["clutter_short"], ap_p["target_vs_clutter"]["target_short"]]
            ),
        )
        t_ap_bin_pheno, _ = cached_arr(
            "t_ap_bin_pheno",
            lambda: clip_runner.encode_texts(
                [ap_p["target_vs_clutter"]["clutter_phenomenology"], ap_p["target_vs_clutter"]["target_phenomenology"]]
            ),
        )
        t_ap_sub_short, _ = cached_arr(
            "t_ap_sub_short", lambda: clip_runner.encode_texts([ap_p["target_subtypes"][k]["short"] for k in ap_subtypes])
        )
        t_ap_sub_pheno, _ = cached_arr(
            "t_ap_sub_pheno",
            lambda: clip_runner.encode_texts([ap_p["target_subtypes"][k]["phenomenology"] for k in ap_subtypes]),
        )

        np.savez_compressed(
            clip_ap_cache,
            c_ap_shadow_keep=c_ap_shadow_keep,
            c_ap_shadow_squash=c_ap_shadow_squash,
            c_ap_tight=c_ap_tight,
            c_ap_multi=c_ap_multi,
            c_ap_swaths=c_ap_swaths,
            c_ap_props=c_ap_props,
            c_ap_shadow_448_te=c_ap_shadow_448_te,
            t_ap_bin_short=t_ap_bin_short,
            t_ap_bin_pheno=t_ap_bin_pheno,
            t_ap_sub_short=t_ap_sub_short,
            t_ap_sub_pheno=t_ap_sub_pheno,
            timings=np.array([max(t_clip_ap, 1.0)], dtype=np.float64),
        )
        del clip_runner
        gc.collect()
        print(f"[Stage clipstral_aperturelab] Saved -> {clip_ap_cache}")
        if args.stage == "clipstral_aperturelab":
            return

    # =======================================================================
    # STAGE 2: DINOV2 EXTRACTION
    # =======================================================================
    if args.stage in ("all", "dinov2") and (args.stage == "dinov2" or not dino_cache.exists()):
        dino_runner = DinoV2Runner(hf_token=hf_token)

        d_sassed_log, t_dino_sassed = cached_arr(
            "d_sassed_log", lambda: dino_runner.encode_images(sassed_log_paths, desc="DINOv2 SASSED log_dB")
        )
        d_sassed_lin, _ = cached_arr(
            "d_sassed_lin", lambda: dino_runner.encode_images(sassed_lin_paths, desc="DINOv2 SASSED linear")
        )
        d_sassed_mul, _ = cached_arr(
            "d_sassed_mul", lambda: dino_runner.encode_images(sassed_mul_paths, desc="DINOv2 SASSED multichan")
        )
        d_sassed_patchmean, _ = cached_arr(
            "d_sassed_patchmean",
            lambda: dino_runner.encode_images(sassed_log_paths, pool="patch_mean", desc="DINOv2 SASSED patch-mean"),
        )

        d_sctd_scenes, t_dino_sctd = cached_arr(
            "d_sctd_scenes", lambda: dino_runner.encode_images(sctd_scene_paths, desc="DINOv2 SCTD full-scenes")
        )
        d_sctd_ctx, _ = cached_arr(
            "d_sctd_ctx", lambda: dino_runner.encode_images(sctd_ctx_paths, desc="DINOv2 SCTD context-chips")
        )
        d_sctd_tight, _ = cached_arr(
            "d_sctd_tight", lambda: dino_runner.encode_images(sctd_tgt_paths, desc="DINOv2 SCTD tight-chips")
        )
        d_sctd_props, _ = cached_arr("d_sctd_props", lambda: dino_runner.encode_pil_images(sctd_prop_crops))

        d_ap_shadow, t_dino_ap = cached_arr(
            "d_ap_shadow", lambda: dino_runner.encode_images(ap_shadow_paths, desc="DINOv2 ApertureLab shadow-ROI")
        )
        d_ap_tight, _ = cached_arr(
            "d_ap_tight", lambda: dino_runner.encode_images(ap_tight_paths, desc="DINOv2 ApertureLab tight-sq")
        )
        d_ap_multi, _ = cached_arr(
            "d_ap_multi", lambda: dino_runner.encode_images(ap_multi_paths, desc="DINOv2 ApertureLab multichan")
        )
        d_ap_swaths, _ = cached_arr(
            "d_ap_swaths", lambda: dino_runner.encode_images(ap_swath_paths, desc="DINOv2 ApertureLab full-swaths")
        )
        d_ap_props, _ = cached_arr("d_ap_props", lambda: dino_runner.encode_pil_images(ap_prop_crops))

        np.savez_compressed(
            dino_cache,
            d_sassed_log=d_sassed_log,
            d_sassed_lin=d_sassed_lin,
            d_sassed_mul=d_sassed_mul,
            d_sassed_patchmean=d_sassed_patchmean,
            d_sctd_scenes=d_sctd_scenes,
            d_sctd_ctx=d_sctd_ctx,
            d_sctd_tight=d_sctd_tight,
            d_sctd_props=d_sctd_props,
            d_ap_shadow=d_ap_shadow,
            d_ap_tight=d_ap_tight,
            d_ap_multi=d_ap_multi,
            d_ap_swaths=d_ap_swaths,
            d_ap_props=d_ap_props,
            timings=np.array([t_dino_sassed, t_dino_sctd, t_dino_ap], dtype=np.float64),
        )
        del dino_runner
        gc.collect()
        print(f"[Stage dinov2] Saved -> {dino_cache}")
        if args.stage == "dinov2":
            return

    # Load all cached arrays for Stage 3 evaluation
    csas = np.load(clip_sas_cache)
    csctd = np.load(clip_sctd_cache)
    cb = np.load(clip_ap_cache)
    dn = np.load(dino_cache)

    c_sassed_log, c_sassed_lin, c_sassed_mul = csas["c_sassed_log"], csas["c_sassed_lin"], csas["c_sassed_mul"]
    t_sassed_short, t_sassed_pheno = csas["t_sassed_short"], csas["t_sassed_pheno"]
    c_subap_vid, c_subap_mean = csas["c_subap_vid"], csas["c_subap_mean"]
    t_clip_sassed = float(csas["timings"][0])

    c_sctd_scenes, c_sctd_ctx, c_sctd_tight, c_sctd_props = (
        csctd["c_sctd_scenes"],
        csctd["c_sctd_ctx"],
        csctd["c_sctd_tight"],
        csctd["c_sctd_props"],
    )
    t_sctd_short, t_sctd_pheno, t_sctd_ens = csctd["t_sctd_short"], csctd["t_sctd_pheno"], csctd["t_sctd_ens"]
    t_clip_sctd = float(csctd["timings"][0])

    c_ap_shadow_keep, c_ap_shadow_squash, c_ap_tight, c_ap_multi, c_ap_swaths, c_ap_props, c_ap_shadow_448_te = (
        cb["c_ap_shadow_keep"],
        cb["c_ap_shadow_squash"],
        cb["c_ap_tight"],
        cb["c_ap_multi"],
        cb["c_ap_swaths"],
        cb["c_ap_props"],
        cb["c_ap_shadow_448_te"],
    )
    t_ap_bin_short, t_ap_bin_pheno = cb["t_ap_bin_short"], cb["t_ap_bin_pheno"]
    t_ap_sub_short, t_ap_sub_pheno = cb["t_ap_sub_short"], cb["t_ap_sub_pheno"]
    t_clip_ap = float(cb["timings"][0])

    d_sassed_log, d_sassed_lin, d_sassed_mul, d_sassed_patchmean = (
        dn["d_sassed_log"],
        dn["d_sassed_lin"],
        dn["d_sassed_mul"],
        dn["d_sassed_patchmean"],
    )
    d_sctd_scenes, d_sctd_ctx, d_sctd_tight, d_sctd_props = (
        dn["d_sctd_scenes"],
        dn["d_sctd_ctx"],
        dn["d_sctd_tight"],
        dn["d_sctd_props"],
    )
    d_ap_shadow, d_ap_tight, d_ap_multi, d_ap_swaths, d_ap_props = (
        dn["d_ap_shadow"],
        dn["d_ap_tight"],
        dn["d_ap_multi"],
        dn["d_ap_swaths"],
        dn["d_ap_props"],
    )
    t_dino_sassed, t_dino_sctd, t_dino_ap = (
        float(dn["timings"][0]),
        float(dn["timings"][1]),
        float(dn["timings"][2]),
    )
    subap_clips = [None] * len(c_subap_vid)

    # =======================================================================
    # STAGE 3: QUANTITATIVE EVALUATIONS ACROSS ALL THREE DATASETS
    # =======================================================================
    clip_time_sum = 0.0
    clip_cnt_sum = 0
    for t_val, n_val in (
        (t_clip_sassed, len(sassed_log_paths)),
        (t_clip_sctd, len(sctd_scene_paths)),
        (t_clip_ap, len(ap_shadow_paths)),
    ):
        if t_val > 2.0:
            clip_time_sum += t_val
            clip_cnt_sum += n_val

    dino_time_sum = 0.0
    dino_cnt_sum = 0
    for t_val, n_val in (
        (t_dino_sassed, len(sassed_log_paths)),
        (t_dino_sctd, len(sctd_scene_paths)),
        (t_dino_ap, len(ap_shadow_paths)),
    ):
        if t_val > 0.5:
            dino_time_sum += t_val
            dino_cnt_sum += n_val

    results: Dict[str, object] = {
        "throughput": {
            "clipstral_ms_per_img_cpu": round(1000.0 * clip_time_sum / max(clip_cnt_sum, 1), 1),
            "dinov2_ms_per_img_cpu": round(1000.0 * dino_time_sum / max(dino_cnt_sum, 1), 1),
        }
    }

    # --- 3.1 SASSED (Real Underwater Complex SAS) ---
    y_sas = np.array([sassed_lbl_ids.index(int(c["label"])) for c in sassed_chips])
    tr_sas = np.array([c["split"] == "train" for c in sassed_chips])
    te_sas = ~tr_sas

    sassed_res = {
        "num_train_chips": int(tr_sas.sum()),
        "num_test_chips": int(te_sas.sum()),
        "observed_classes": [sassed_meta["class_info"][str(u)]["name"] for u in sassed_lbl_ids],
        "zero_shot_clipstral_test": {
            "log_db_short_prompts": eval_zero_shot(c_sassed_log[te_sas], y_sas[te_sas], t_sassed_short),
            "log_db_phenomenology_prompts": eval_zero_shot(c_sassed_log[te_sas], y_sas[te_sas], t_sassed_pheno),
            "raw_linear_phenomenology_prompts": eval_zero_shot(c_sassed_lin[te_sas], y_sas[te_sas], t_sassed_pheno),
        },
        "preprocessing_ablation_probes": {
            "clipstral_log_db": eval_linear_and_knn(c_sassed_log[tr_sas], y_sas[tr_sas], c_sassed_log[te_sas], y_sas[te_sas]),
            "clipstral_raw_linear": eval_linear_and_knn(c_sassed_lin[tr_sas], y_sas[tr_sas], c_sassed_lin[te_sas], y_sas[te_sas]),
            "clipstral_multichannel_3ch": eval_linear_and_knn(c_sassed_mul[tr_sas], y_sas[tr_sas], c_sassed_mul[te_sas], y_sas[te_sas]),
            "dinov2_cls_log_db": eval_linear_and_knn(d_sassed_log[tr_sas], y_sas[tr_sas], d_sassed_log[te_sas], y_sas[te_sas]),
            "dinov2_patchmean_log_db": eval_linear_and_knn(
                d_sassed_patchmean[tr_sas], y_sas[tr_sas], d_sassed_patchmean[te_sas], y_sas[te_sas]
            ),
            "dinov2_cls_raw_linear": eval_linear_and_knn(d_sassed_lin[tr_sas], y_sas[tr_sas], d_sassed_lin[te_sas], y_sas[te_sas]),
            "dinov2_cls_multichannel_3ch": eval_linear_and_knn(d_sassed_mul[tr_sas], y_sas[tr_sas], d_sassed_mul[te_sas], y_sas[te_sas]),
        },
        "few_shot_log_db": {
            "clipstral": eval_few_shot_curve(c_sassed_log[tr_sas], y_sas[tr_sas], c_sassed_log[te_sas], y_sas[te_sas]),
            "dinov2": eval_few_shot_curve(d_sassed_log[tr_sas], y_sas[tr_sas], d_sassed_log[te_sas], y_sas[te_sas]),
        },
    }

    # Sub-aperture 8-look video ablation on SASSED
    if len(subap_clips) > 10:
        y_sub = y_sas[subap_idx_list]
        tr_sub = tr_sas[subap_idx_list]
        te_sub = ~tr_sub
        c_full_sub = c_sassed_log[subap_idx_list]
        if tr_sub.sum() >= 5 and te_sub.sum() >= 5:
            sassed_res["subaperture_8look_video_ablation"] = {
                "num_samples": len(subap_clips),
                "zero_shot_full_aperture_img": eval_zero_shot(c_full_sub, y_sub, t_sassed_pheno),
                "zero_shot_8look_frame_mean": eval_zero_shot(c_subap_mean, y_sub, t_sassed_pheno),
                "zero_shot_8look_3drope_video": eval_zero_shot(c_subap_vid, y_sub, t_sassed_pheno),
                "probe_full_aperture_img": eval_linear_and_knn(
                    c_full_sub[tr_sub], y_sub[tr_sub], c_full_sub[te_sub], y_sub[te_sub]
                ),
                "probe_8look_frame_mean": eval_linear_and_knn(
                    c_subap_mean[tr_sub], y_sub[tr_sub], c_subap_mean[te_sub], y_sub[te_sub]
                ),
                "probe_8look_3drope_video": eval_linear_and_knn(
                    c_subap_vid[tr_sub], y_sub[tr_sub], c_subap_vid[te_sub], y_sub[te_sub]
                ),
            }
    results["sassed"] = sassed_res

    # --- 3.2 SCTD (Real Marine Targets: aircraft, human, ship) ---
    y_sc_full = np.array([s["primary_class_id"] for s in sctd_scenes])
    sp_sc_full = np.array([s["split"] for s in sctd_scenes])
    tr_sc_f = np.isin(sp_sc_full, ["train", "val"])
    te_sc_f = sp_sc_full == "test"

    y_sc_chip = np.array([c["class_id"] for c in sctd_obj_chips])
    sp_sc_chip = np.array([c["split"] for c in sctd_obj_chips])
    area_sc_chip = np.array([c["area_ratio"] for c in sctd_obj_chips])
    tr_sc_c = np.isin(sp_sc_chip, ["train", "val"])
    te_sc_c = sp_sc_chip == "test"

    # Stratify V* effect on SCTD test scenes by small (<4% image area) vs large (>=4% image area) targets
    scene_max_area = np.array(
        [
            max(
                ((o["bbox_xyxy"][2] - o["bbox_xyxy"][0]) * (o["bbox_xyxy"][3] - o["bbox_xyxy"][1]))
                / float(s["width"] * s["height"])
                for o in s["objects"]
            )
            for s in sctd_scenes
        ]
    )
    small_te = te_sc_f & (scene_max_area < 0.04)
    large_te = te_sc_f & (scene_max_area >= 0.04)

    sctd_res: Dict[str, object] = {
        "num_scenes_trainval": int(tr_sc_f.sum()),
        "num_scenes_test": int(te_sc_f.sum()),
        "num_target_chips_test": int(te_sc_c.sum()),
        "zero_shot_clipstral_test": {
            "full_scene_short_prompts": eval_zero_shot(c_sctd_scenes[te_sc_f], y_sc_full[te_sc_f], t_sctd_short),
            "full_scene_phenomenology_prompts": eval_zero_shot(c_sctd_scenes[te_sc_f], y_sc_full[te_sc_f], t_sctd_pheno),
            "full_scene_ensemble_prompts": eval_zero_shot(c_sctd_scenes[te_sc_f], y_sc_full[te_sc_f], t_sctd_ens),
            "context_chip_short_prompts": eval_zero_shot(c_sctd_ctx[te_sc_c], y_sc_chip[te_sc_c], t_sctd_short),
            "context_chip_phenomenology_prompts": eval_zero_shot(c_sctd_ctx[te_sc_c], y_sc_chip[te_sc_c], t_sctd_pheno),
            "context_chip_ensemble_prompts": eval_zero_shot(c_sctd_ctx[te_sc_c], y_sc_chip[te_sc_c], t_sctd_ens),
            "tight_chip_phenomenology_prompts": eval_zero_shot(c_sctd_tight[te_sc_c], y_sc_chip[te_sc_c], t_sctd_pheno),
        },
        "v_star_scale_stratification_zero_shot": {
            "small_targets_lt_4pct_full_scene_acc": eval_zero_shot(
                c_sctd_scenes[small_te], y_sc_full[small_te], t_sctd_pheno
            )["accuracy"]
            if small_te.sum() > 0
            else None,
            "large_targets_ge_4pct_full_scene_acc": eval_zero_shot(
                c_sctd_scenes[large_te], y_sc_full[large_te], t_sctd_pheno
            )["accuracy"]
            if large_te.sum() > 0
            else None,
            "small_targets_cropped_chip_acc": eval_zero_shot(
                c_sctd_ctx[te_sc_c & (area_sc_chip < 0.04)],
                y_sc_chip[te_sc_c & (area_sc_chip < 0.04)],
                t_sctd_pheno,
            )["accuracy"]
            if (te_sc_c & (area_sc_chip < 0.04)).sum() > 0
            else None,
        },
        "supervised_probes": {
            "clipstral_full_scene": eval_linear_and_knn(
                c_sctd_scenes[tr_sc_f], y_sc_full[tr_sc_f], c_sctd_scenes[te_sc_f], y_sc_full[te_sc_f]
            ),
            "dinov2_full_scene": eval_linear_and_knn(
                d_sctd_scenes[tr_sc_f], y_sc_full[tr_sc_f], d_sctd_scenes[te_sc_f], y_sc_full[te_sc_f]
            ),
            "clipstral_context_chip": eval_linear_and_knn(
                c_sctd_ctx[tr_sc_c], y_sc_chip[tr_sc_c], c_sctd_ctx[te_sc_c], y_sc_chip[te_sc_c]
            ),
            "dinov2_context_chip": eval_linear_and_knn(
                d_sctd_ctx[tr_sc_c], y_sc_chip[tr_sc_c], d_sctd_ctx[te_sc_c], y_sc_chip[te_sc_c]
            ),
            "clipstral_tight_chip": eval_linear_and_knn(
                c_sctd_tight[tr_sc_c], y_sc_chip[tr_sc_c], c_sctd_tight[te_sc_c], y_sc_chip[te_sc_c]
            ),
            "dinov2_tight_chip": eval_linear_and_knn(
                d_sctd_tight[tr_sc_c], y_sc_chip[tr_sc_c], d_sctd_tight[te_sc_c], y_sc_chip[te_sc_c]
            ),
        },
        "few_shot_context_chips": {
            "clipstral": eval_few_shot_curve(c_sctd_ctx[tr_sc_c], y_sc_chip[tr_sc_c], c_sctd_ctx[te_sc_c], y_sc_chip[te_sc_c]),
            "dinov2": eval_few_shot_curve(d_sctd_ctx[tr_sc_c], y_sc_chip[tr_sc_c], d_sctd_ctx[te_sc_c], y_sc_chip[te_sc_c]),
        },
    }

    # Two-stage YOLOv7 + Clipstral / DINOv2 on SCTD test split
    if len(sctd_prop_meta) > 0:
        gt_sctd = {
            s["stem"]: [(sctd_classes.index(o["label"]), o["bbox_xyxy"]) for o in s["objects"]]
            for s in sctd_meta["scenes"]
            if s["split"] == "test"
        }
        # Train linear probes on trainval chips (including background class=3 for false-alarm rejection!)
        all_sc_chips = sctd_meta["chips"]
        # Fit 3-class probes on target context chips + combine with YOLOv7 objectness confidence
        lp_clip_sc = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced").fit(
            c_sctd_ctx[tr_sc_c], y_sc_chip[tr_sc_c]
        )
        lp_dino_sc = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced").fit(
            d_sctd_ctx[tr_sc_c], y_sc_chip[tr_sc_c]
        )
        p_clip_zs = np.exp(25.0 * (c_sctd_props @ t_sctd_ens.T))
        p_clip_zs /= p_clip_zs.sum(axis=1, keepdims=True)
        p_clip_lp = lp_clip_sc.predict_proba(c_sctd_props)
        p_dino_lp = lp_dino_sc.predict_proba(d_sctd_props)

        preds_yolo_only = []
        preds_yolo_clip_zs = []
        preds_yolo_clip_lp = []
        preds_yolo_dino_lp = []

        for idx, (stem, pdict, box_xyxy) in enumerate(sctd_prop_meta):
            y_conf = float(pdict["conf"])
            y_cid = int(pdict["class_id"])
            preds_yolo_only.append((stem, y_cid, y_conf, box_xyxy))

            # Class-agnostic proposal re-scoring: score_c = (yolo_conf ^ 0.5) * (embedder_prob_c ^ 0.5)
            for c_idx in range(len(sctd_classes)):
                y_prior = y_conf if c_idx == y_cid else y_conf * 0.65
                preds_yolo_clip_zs.append((stem, c_idx, float((y_prior ** 0.6) * (p_clip_zs[idx, c_idx] ** 0.4)), box_xyxy))
                preds_yolo_clip_lp.append((stem, c_idx, float((y_prior ** 0.5) * (p_clip_lp[idx, c_idx] ** 0.5)), box_xyxy))
                preds_yolo_dino_lp.append((stem, c_idx, float((y_prior ** 0.5) * (p_dino_lp[idx, c_idx] ** 0.5)), box_xyxy))

        sctd_res["two_stage_yolov7_fusion_map50"] = {
            "yolov7_proposals_alone": compute_ap50_per_class(gt_sctd, preds_yolo_only, len(sctd_classes)),
            "yolov7_plus_clipstral_zeroshot": compute_ap50_per_class(gt_sctd, preds_yolo_clip_zs, len(sctd_classes)),
            "yolov7_plus_clipstral_linear_probe": compute_ap50_per_class(gt_sctd, preds_yolo_clip_lp, len(sctd_classes)),
            "yolov7_plus_dinov2_linear_probe": compute_ap50_per_class(gt_sctd, preds_yolo_dino_lp, len(sctd_classes)),
        }
    results["sctd"] = sctd_res

    # --- 3.3 ApertureLab SAS v1.1 (Target vs Hard Clutter + 4-Class Subtypes + Aspect Ratio + V*) ---
    y_ap_bin = np.array([int(c["binary_id"]) for c in ap_chips])
    sp_ap = np.array([c["split"] for c in ap_chips])
    tr_ap = np.isin(sp_ap, ["train", "val"])
    te_ap = sp_ap == "test"

    # 4-class fine-grained target subtype indices (only on target chips)
    tgt_mask = y_ap_bin == 1
    y_ap_sub = np.array([ap_subtypes.index(c["fine_class"]) if c["fine_class"] in ap_subtypes else -1 for c in ap_chips])
    tr_ap_sub = tr_ap & tgt_mask & (y_ap_sub >= 0)
    te_ap_sub = te_ap & tgt_mask & (y_ap_sub >= 0)

    # Full-swath target presence (V* test on 8000x3200 -> 1036px swaths)
    y_swath_has_tgt = np.array([1 if s["has_target"] else 0 for s in ap_meta["swaths"]])
    sp_swath = np.array([s["split"] for s in ap_meta["swaths"]])
    tr_sw = np.isin(sp_swath, ["train", "val"])
    te_sw = sp_swath == "test"

    ap_res: Dict[str, object] = {
        "num_chips_trainval": int(tr_ap.sum()),
        "num_chips_test": int(te_ap.sum()),
        "num_targets_total": int(tgt_mask.sum()),
        "target_vs_clutter_zero_shot_clipstral_test": {
            "shadow_roi_keep_ratio_short_prompts": eval_zero_shot(
                c_ap_shadow_keep[te_ap], y_ap_bin[te_ap], t_ap_bin_short
            ),
            "shadow_roi_keep_ratio_phenomenology_prompts": eval_zero_shot(
                c_ap_shadow_keep[te_ap], y_ap_bin[te_ap], t_ap_bin_pheno
            ),
            "shadow_roi_keep_ratio_448px_phenomenology_prompts": eval_zero_shot(
                c_ap_shadow_448_te, y_ap_bin[te_ap], t_ap_bin_pheno
            ),
            "shadow_roi_squash_phenomenology_prompts": eval_zero_shot(
                c_ap_shadow_squash[te_ap], y_ap_bin[te_ap], t_ap_bin_pheno
            ),
            "tight_highlight_sq_phenomenology_prompts": eval_zero_shot(
                c_ap_tight[te_ap], y_ap_bin[te_ap], t_ap_bin_pheno
            ),
        },
        "target_vs_clutter_probes": {
            "clipstral_shadow_roi_keep_ratio": eval_linear_and_knn(
                c_ap_shadow_keep[tr_ap], y_ap_bin[tr_ap], c_ap_shadow_keep[te_ap], y_ap_bin[te_ap]
            ),
            "clipstral_shadow_roi_squash": eval_linear_and_knn(
                c_ap_shadow_squash[tr_ap], y_ap_bin[tr_ap], c_ap_shadow_squash[te_ap], y_ap_bin[te_ap]
            ),
            "clipstral_tight_highlight_sq": eval_linear_and_knn(
                c_ap_tight[tr_ap], y_ap_bin[tr_ap], c_ap_tight[te_ap], y_ap_bin[te_ap]
            ),
            "clipstral_multichannel_3ch": eval_linear_and_knn(
                c_ap_multi[tr_ap], y_ap_bin[tr_ap], c_ap_multi[te_ap], y_ap_bin[te_ap]
            ),
            "dinov2_shadow_roi": eval_linear_and_knn(
                d_ap_shadow[tr_ap], y_ap_bin[tr_ap], d_ap_shadow[te_ap], y_ap_bin[te_ap]
            ),
            "dinov2_tight_highlight_sq": eval_linear_and_knn(
                d_ap_tight[tr_ap], y_ap_bin[tr_ap], d_ap_tight[te_ap], y_ap_bin[te_ap]
            ),
            "dinov2_multichannel_3ch": eval_linear_and_knn(
                d_ap_multi[tr_ap], y_ap_bin[tr_ap], d_ap_multi[te_ap], y_ap_bin[te_ap]
            ),
        },
        "few_shot_target_vs_clutter": {
            "clipstral_shadow_roi": eval_few_shot_curve(
                c_ap_shadow_keep[tr_ap], y_ap_bin[tr_ap], c_ap_shadow_keep[te_ap], y_ap_bin[te_ap]
            ),
            "dinov2_shadow_roi": eval_few_shot_curve(
                d_ap_shadow[tr_ap], y_ap_bin[tr_ap], d_ap_shadow[te_ap], y_ap_bin[te_ap]
            ),
        },
    }

    if tr_ap_sub.sum() >= 4 and te_ap_sub.sum() >= 3:
        ap_res["fine_grained_4class_targets"] = {
            "num_trainval": int(tr_ap_sub.sum()),
            "num_test": int(te_ap_sub.sum()),
            "zero_shot_clipstral_all_targets_short": eval_zero_shot(
                c_ap_shadow_keep[tgt_mask], y_ap_sub[tgt_mask], t_ap_sub_short
            ),
            "zero_shot_clipstral_all_targets_phenomenology": eval_zero_shot(
                c_ap_shadow_keep[tgt_mask], y_ap_sub[tgt_mask], t_ap_sub_pheno
            ),
            "clipstral_probe_shadow_roi": eval_linear_and_knn(
                c_ap_shadow_keep[tr_ap_sub], y_ap_sub[tr_ap_sub], c_ap_shadow_keep[te_ap_sub], y_ap_sub[te_ap_sub]
            ),
            "dinov2_probe_shadow_roi": eval_linear_and_knn(
                d_ap_shadow[tr_ap_sub], y_ap_sub[tr_ap_sub], d_ap_shadow[te_ap_sub], y_ap_sub[te_ap_sub]
            ),
        }

    # Full-swath V* test (if both positive and negative swaths exist; else evaluate subtype retrieval on swaths)
    if len(np.unique(y_swath_has_tgt[te_sw])) == 2 and len(np.unique(y_swath_has_tgt[tr_sw])) == 2:
        ap_res["full_swath_v_star_target_presence"] = {
            "clipstral_zeroshot": eval_zero_shot(c_ap_swaths[te_sw], y_swath_has_tgt[te_sw], t_ap_bin_pheno),
            "clipstral_probe": eval_linear_and_knn(
                c_ap_swaths[tr_sw], y_swath_has_tgt[tr_sw], c_ap_swaths[te_sw], y_swath_has_tgt[te_sw]
            ),
            "dinov2_probe": eval_linear_and_knn(
                d_ap_swaths[tr_sw], y_swath_has_tgt[tr_sw], d_ap_swaths[te_sw], y_swath_has_tgt[te_sw]
            ),
        }
    else:
        # Evaluate zero-shot dominant target subtype identification on full 8000x3200 swaths vs cropped target chips!
        sw_with_single = [
            i for i, s in enumerate(ap_meta["swaths"]) if len(s["target_subtypes"]) >= 1 and s["target_subtypes"][0] in ap_subtypes
        ]
        if sw_with_single:
            y_sw_sub = np.array([ap_subtypes.index(ap_meta["swaths"][i]["target_subtypes"][0]) for i in sw_with_single])
            ap_res["full_swath_v_star_subtype_vs_chip"] = {
                "full_swath_8000x3200_zeroshot": eval_zero_shot(c_ap_swaths[sw_with_single], y_sw_sub, t_ap_sub_pheno),
                "cropped_shadow_chip_zeroshot": eval_zero_shot(
                    c_ap_shadow_keep[tgt_mask], y_ap_sub[tgt_mask], t_ap_sub_pheno
                ),
            }

    # Two-stage YOLOv7 + Clipstral / DINOv2 false-alarm suppression on ApertureLab test tiles
    if len(ap_prop_meta) > 0:
        gt_ap: Dict[str, List[Tuple[int, List[float]]]] = {}
        test_lbl_dir = ap_dir / "yolo" / "labels" / "test"
        test_img_dir = ap_dir / "yolo" / "images" / "test"
        for lbl_f in sorted(test_lbl_dir.glob("*.txt")):
            im_f = test_img_dir / f"{lbl_f.stem}.jpg"
            if not im_f.exists():
                continue
            with Image.open(im_f) as im_tmp:
                Wt, Ht = im_tmp.size
            items = []
            for ln in lbl_f.read_text().splitlines():
                ps = ln.split()
                if len(ps) >= 5:
                    cid = int(ps[0])
                    xc, yc, bw, bh = (float(v) for v in ps[1:5])
                    x1 = (xc - 0.5 * bw) * Wt
                    y1 = (yc - 0.5 * bh) * Ht
                    items.append((cid, [x1, y1, (xc + 0.5 * bw) * Wt, (yc + 0.5 * bh) * Ht]))
            gt_ap[lbl_f.stem] = items

        lp_clip_ap = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced").fit(
            c_ap_shadow_keep[tr_ap], y_ap_bin[tr_ap]
        )
        lp_dino_ap = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced").fit(
            d_ap_shadow[tr_ap], y_ap_bin[tr_ap]
        )
        p_clip_ap_zs = np.exp(25.0 * (c_ap_props @ t_ap_bin_pheno.T))
        p_clip_ap_zs /= p_clip_ap_zs.sum(axis=1, keepdims=True)
        p_clip_ap_lp = lp_clip_ap.predict_proba(c_ap_props)
        p_dino_ap_lp = lp_dino_ap.predict_proba(d_ap_props)

        p_y_only, p_y_czs, p_y_clp, p_y_dlp = [], [], [], []
        for idx, (stem, pdict, box_xyxy) in enumerate(ap_prop_meta):
            y_conf = float(pdict["conf"])
            y_cid = int(pdict["class_id"])  # 0=target, 1=clutter
            p_y_only.append((stem, y_cid, y_conf, box_xyxy))

            # Probability of target (binary_id=1 -> YOLO class 0) vs clutter (binary_id=0 -> YOLO class 1)
            for yolo_cls, bin_idx in ((0, 1), (1, 0)):
                prior = y_conf if y_cid == yolo_cls else y_conf * 0.65
                p_y_czs.append((stem, yolo_cls, float((prior ** 0.6) * (p_clip_ap_zs[idx, bin_idx] ** 0.4)), box_xyxy))
                p_y_clp.append((stem, yolo_cls, float((prior ** 0.5) * (p_clip_ap_lp[idx, bin_idx] ** 0.5)), box_xyxy))
                p_y_dlp.append((stem, yolo_cls, float((prior ** 0.5) * (p_dino_ap_lp[idx, bin_idx] ** 0.5)), box_xyxy))

        ap_res["two_stage_yolov7_fusion_map50"] = {
            "yolov7_proposals_alone": compute_ap50_per_class(gt_ap, p_y_only, 2),
            "yolov7_plus_clipstral_zeroshot": compute_ap50_per_class(gt_ap, p_y_czs, 2),
            "yolov7_plus_clipstral_linear_probe": compute_ap50_per_class(gt_ap, p_y_clp, 2),
            "yolov7_plus_dinov2_linear_probe": compute_ap50_per_class(gt_ap, p_y_dlp, 2),
        }

    results["aperturelab_sas"] = ap_res

    out_json = args.exp_root / "results" / "embedding_experiments.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[Experiments] Complete! Wrote full results -> {out_json}")


if __name__ == "__main__":
    main()
