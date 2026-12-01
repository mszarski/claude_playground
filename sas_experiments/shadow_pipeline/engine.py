"""Cross-platform execution engine for the Physics-Grounded SAS Shadow-Prompt Pipeline.

Automatically configures optimal device & floating-point precision on ANY machine:
  - NVIDIA CUDA GPUs (`cuda`)  -> `bfloat16` (Ampere+) or `float16` (Turing/Volta)
  - Apple Silicon Macs (`mps`) -> `float16`
  - x86_64 / ARM CPUs (`cpu`)  -> `bfloat16` ONLY if hardware `avx512_bf16` exists, else native `float32`
                                  (avoids the 12.5x software-emulated `bfloat16` CPU slowdown).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import platform
import time
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .preprocess import (
    CandidateShadowROI,
    LoadedSonarScene,
    load_sonar_scenes,
    make_subaperture_looks,
    propose_highlight_shadow_rois,
)
from .prompts import ClassPromptSpec, build_prompt_specs

CLIPSTRAL_MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
DEFAULT_LOCAL_WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights" / "Mistral-Multimodal-Embed-1B"

REQUIRED_CLIPSTRAL_FILES: Tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "configuration_mistral_contrastive.py",
    "modeling_mistral_contrastive.py",
    "image_processing_mistral_contrastive.py",
    "image_transforms.py",
)


def _is_complete_local_bundle(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file() and (path / "model.safetensors").is_file()


def resolve_model_source(
    model_dir: Optional[str | Path] = None,
    offline: bool = False,
) -> Tuple[str, bool, str]:
    """Resolve `(pretrained_source, local_files_only, source_description)`.

    Priority:
      1. Explicit `model_dir` (`--model-dir` or `PipelineConfig.model_dir`)
      2. `$SAS_MODEL_DIR` environment variable
      3. Default local directory `sas_experiments/weights/Mistral-Multimodal-Embed-1B` (auto-detected!)
      4. Hugging Face Hub repo `mistralai/Mistral-Multimodal-Embed-1B` (or local HF cache if `offline=True`)
    """
    env_offline = (
        os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )
    force_local = bool(offline or env_offline)

    candidates: List[Tuple[Path, str]] = []
    if model_dir is not None and str(model_dir).strip():
        p = Path(model_dir).expanduser()
        if p.exists() or "/" in str(model_dir) or "\\" in str(model_dir) or str(model_dir).startswith("."):
            if not _is_complete_local_bundle(p):
                raise FileNotFoundError(
                    f"Local model directory '{p}' does not contain a complete Clipstral bundle "
                    "(expected `config.json` and `model.safetensors`).\n"
                    "Fetch weights first with:\n"
                    f"  HF_TOKEN=hf_... python sas_experiments/scripts/fetch_model_weights.py --out-dir {p}"
                )
            return str(p.resolve()), True, f"local directory ({p.resolve()})"
        # Allow passing an alternate HF repo ID string if desired
        return str(model_dir), force_local, f"HF repo ({model_dir})"

    env_dir = os.environ.get("SAS_MODEL_DIR")
    if env_dir and env_dir.strip():
        candidates.append((Path(env_dir).expanduser(), "$SAS_MODEL_DIR"))
    candidates.append((DEFAULT_LOCAL_WEIGHTS_DIR, "auto-detected default weights dir"))

    for cand_path, label in candidates:
        if _is_complete_local_bundle(cand_path):
            resolved = str(cand_path.resolve())
            return resolved, True, f"local offline bundle ({label}: {resolved})"

    mode_note = "local HF cache only (--offline)" if force_local else "Hugging Face Hub"
    return CLIPSTRAL_MODEL_ID, force_local, f"{CLIPSTRAL_MODEL_ID} ({mode_note})"


def _cpu_supports_native_bf16() -> bool:
    if platform.system().lower() != "linux":
        return False
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.exists():
        return False
    try:
        txt = cpuinfo.read_text(errors="ignore").lower()
        return "avx512_bf16" in txt or "amx_bf16" in txt
    except OSError:
        return False


def auto_select_device_and_dtype(
    requested_device: str = "auto",
    requested_dtype: str = "auto",
) -> Tuple[str, torch.dtype, str]:
    """Select `(device, torch_dtype, reason)` safely across CUDA, Apple MPS, and CPU."""
    if requested_device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = requested_device

    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if requested_dtype != "auto":
        dt = dtype_map[requested_dtype.lower()]
        return device, dt, f"user-specified ({device}, {dt})"

    if device.startswith("cuda"):
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, "CUDA GPU with native bfloat16 TensorCores"
        return device, torch.float16, "CUDA GPU (float16 TensorCores)"
    if device == "mps":
        return device, torch.float16, "Apple Silicon Metal Performance Shaders (float16)"

    if _cpu_supports_native_bf16():
        return "cpu", torch.bfloat16, "CPU with hardware AVX512_BF16/AMX_BF16"
    return "cpu", torch.float32, "CPU native AVX2/FMA/NEON float32 (avoids slow emulated bf16)"


def resolve_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    """Resolve Hugging Face token from argument, environment, or local HF CLI cache."""
    if explicit_token:
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    try:
        from huggingface_hub import get_token

        cached = get_token()
        if cached:
            return cached
    except Exception:
        pass
    return None


class EmbedderBackend(Protocol):
    """Protocol allowing real Clipstral or lightweight mock backends for instant unit tests."""

    def encode_texts(self, texts: List[str], normalize: bool = True) -> np.ndarray: ...

    def encode_images(self, images: Sequence[Image.Image], transform: str = "keep_ratio") -> np.ndarray: ...

    def encode_video(self, frames: Sequence[Image.Image]) -> np.ndarray: ...


class ClipstralBackend:
    """Production `mistralai/Mistral-Multimodal-Embed-1B` backend supporting offline local weights."""

    def __init__(
        self,
        model_id: Optional[str | Path] = None,
        device: str = "auto",
        dtype: str = "auto",
        image_size: int = 0,
        batch_size: int = 8,
        hf_token: Optional[str] = None,
        offline: bool = False,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.model_source, self.local_files_only, self.source_desc = resolve_model_source(
            model_dir=model_id, offline=offline
        )
        self.device, self.dtype, self.hw_reason = auto_select_device_and_dtype(device, dtype)
        if self.device == "cpu":
            torch.set_num_threads(max(2, os.cpu_count() or 2))

        # Default resolution: 336px on GPU/MPS, 196px on CPU (matches 448px zero-shot accuracy at ~5x speed)
        self.image_size = image_size if image_size > 0 else (196 if self.device == "cpu" else 336)
        self.batch_size = batch_size
        token = None if self.local_files_only else resolve_hf_token(hf_token)

        t0 = time.time()
        common_kw = {
            "trust_remote_code": True,
            "local_files_only": self.local_files_only,
            "token": token,
        }
        try:
            self.model = (
                AutoModel.from_pretrained(
                    self.model_source,
                    dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    **common_kw,
                )
                .eval()
                .to(self.device)
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_source, **common_kw)
            self.proc_keep = AutoImageProcessor.from_pretrained(
                self.model_source, size=self.image_size, transform="keep_ratio", **common_kw
            )
            self.proc_squash = AutoImageProcessor.from_pretrained(
                self.model_source, size=self.image_size, transform="squash", **common_kw
            )
            self.proc_video = AutoImageProcessor.from_pretrained(
                self.model_source, size=min(140, self.image_size), transform="squash", **common_kw
            )
        except OSError as exc:
            msg = str(exc)
            if self.local_files_only:
                raise RuntimeError(
                    f"Offline model load failed from '{self.model_source}'.\n"
                    "Fetch standalone local weights once while connected to the internet:\n"
                    "  HF_TOKEN=hf_... ./sas_experiments/run_shadow_pipeline.sh --fetch-weights\n"
                    "Then run offline anywhere without internet or HF_TOKEN."
                ) from exc
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    f"Access to '{self.model_source}' requires Hugging Face authentication (or local weights).\n"
                    "  Option A (Local/Offline): Fetch once with `HF_TOKEN=hf_... ./sas_experiments/run_shadow_pipeline.sh --fetch-weights`\n"
                    "  Option B (Online Hub):    Accept license at https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B and set `export HF_TOKEN=hf_...`."
                ) from exc
            raise
        self.load_seconds = round(time.time() - t0, 2)

    def encode_texts(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        tok = self.tokenizer(texts, padding=True, return_tensors="pt")
        input_ids = tok.input_ids.to(self.device)
        attn_mask = tok.attention_mask.to(self.device)
        with torch.inference_mode():
            feats = self.model.get_text_features(input_ids, attn_mask, normalize=normalize)
        return feats.float().cpu().numpy()

    def encode_images(self, images: Sequence[Image.Image], transform: str = "keep_ratio") -> np.ndarray:
        if not images:
            return np.zeros((0, 1024), dtype=np.float32)
        proc = self.proc_keep if transform == "keep_ratio" else self.proc_squash
        out: List[np.ndarray] = []
        for i in range(0, len(images), self.batch_size):
            batch = [im.convert("RGB") for im in images[i : i + batch_size_step(self.batch_size)]]
            pv_raw = proc(batch)["pixel_values"]
            if isinstance(pv_raw, list):
                pv = [t.to(device=self.device, dtype=self.dtype) for t in pv_raw]
            else:
                pv = pv_raw.to(device=self.device, dtype=self.dtype)
            with torch.inference_mode():
                emb = self.model.get_image_features(pv)
            out.append(emb.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def encode_video(self, frames: Sequence[Image.Image]) -> np.ndarray:
        pv = self.proc_video([f.convert("RGB") for f in frames])["pixel_values"].to(
            device=self.device, dtype=self.dtype
        )
        vm = self.model.vision_model
        with torch.inference_mode():
            x, gh, gw = vm.encode_patches(pv)
            x_vid = self.model.temporal_encoder(x, gh, gw)
            x_vid = vm.contrastive_pre_norm(x_vid).amax(dim=0, keepdim=True)
            v_emb = F.normalize(vm.visual_projection(x_vid).float(), p=2, dim=-1)
        return v_emb.cpu().numpy()[0]


def batch_size_step(bs: int) -> int:
    return max(1, int(bs))


@dataclass
class PipelineConfig:
    """Configuration for `SASShadowPromptPipeline`."""

    profile: str = "sas_atr"
    custom_queries: List[str] = field(default_factory=list)
    prompts_file: Optional[Path] = None
    prompt_style: str = "ensemble"  # "ensemble", "phenomenology", or "short"
    mode: str = "auto"  # "auto", "chip", or "swath"
    shadow_dir: str = "auto"  # "auto", "right", "left", "down", "up"
    transform: str = "keep_ratio"  # "keep_ratio" (2D-RoPE native aspect) or "squash"
    multichannel: bool = False  # 3-channel `[log_dB, Lee-despeckled, Sobel-gradient]`
    enable_subaperture_video: bool = True  # Use 8-look k-space 3D-RoPE video if input is complex SAS
    max_chip_dim: int = 768  # Images larger than this in `auto` mode trigger Stage-1 CFAR ROI extraction
    max_proposals: int = 12
    min_cfar_score: float = 0.08
    softmax_temperature: float = 30.0
    target_threshold: float = 0.50
    model_dir: Optional[str | Path] = None  # Local weights path (auto-detects sas_experiments/weights/Mistral-Multimodal-Embed-1B)
    offline: bool = False  # Enforce strict local_files_only=True (zero network calls)
    device: str = "auto"
    dtype: str = "auto"
    image_size: int = 0
    batch_size: int = 8
    hf_token: Optional[str] = None


class SASShadowPromptPipeline:
    """End-to-end Physics-Grounded SAS Shadow-Prompt Pipeline."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        backend: Optional[EmbedderBackend] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.specs: List[ClassPromptSpec] = build_prompt_specs(
            profile=self.config.profile,
            custom_queries=self.config.custom_queries or None,
            prompts_file=self.config.prompts_file,
        )
        self.backend: EmbedderBackend = backend or ClipstralBackend(
            model_id=self.config.model_dir,
            device=self.config.device,
            dtype=self.config.dtype,
            image_size=self.config.image_size,
            batch_size=self.config.batch_size,
            hf_token=self.config.hf_token,
            offline=self.config.offline,
        )
        self._prompt_cache: Dict[str, Tuple[np.ndarray, Dict[str, List[str]]]] = {}

    def _get_text_prototypes(self, shadow_dir: str) -> Tuple[np.ndarray, Dict[str, List[str]]]:
        key = shadow_dir if shadow_dir in ("right", "left", "down", "up") else "any"
        if key in self._prompt_cache:
            return self._prompt_cache[key]

        protos: List[np.ndarray] = []
        rendered_by_class: Dict[str, List[str]] = {}
        for spec in self.specs:
            txts = spec.render(style=self.config.prompt_style, shadow_dir=key)
            rendered_by_class[spec.name] = txts
            raw_vecs = self.backend.encode_texts(txts, normalize=False)
            mean_vec = raw_vecs.mean(axis=0)
            mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
            protos.append(mean_vec)

        mat = np.stack(protos, axis=0)
        self._prompt_cache[key] = (mat, rendered_by_class)
        return mat, rendered_by_class

    def _score_embeddings(self, img_embs: np.ndarray, text_protos: np.ndarray) -> List[Dict[str, object]]:
        sims = img_embs @ text_protos.T
        logits = self.config.softmax_temperature * sims
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        target_indices = [i for i, s in enumerate(self.specs) if s.is_target]
        records: List[Dict[str, object]] = []
        for row_idx in range(len(img_embs)):
            p_row = probs[row_idx]
            s_row = sims[row_idx]
            top_idx = int(np.argmax(p_row))
            top_spec = self.specs[top_idx]
            t_prob = float(p_row[target_indices].sum()) if target_indices else float(p_row[top_idx])
            is_pred_tgt = bool(top_spec.is_target and t_prob >= self.config.target_threshold)

            records.append(
                {
                    "predicted_class": top_spec.name,
                    "predicted_probability": round(float(p_row[top_idx]), 4),
                    "target_probability": round(t_prob, 4),
                    "is_predicted_target": is_pred_tgt,
                    "class_probabilities": {
                        self.specs[i].name: round(float(p_row[i]), 4) for i in range(len(self.specs))
                    },
                    "cosine_similarities": {
                        self.specs[i].name: round(float(s_row[i]), 4) for i in range(len(self.specs))
                    },
                }
            )
        return records

    def analyze_scene(self, scene: LoadedSonarScene) -> Dict[str, object]:
        """Run Stage-1 ROI selection (if swath) + Stage-2 physics-grounded shadow prompt scoring."""
        t0 = time.time()
        H, W = scene.gray_u8.shape
        effective_mode = self.config.mode
        if effective_mode == "auto":
            effective_mode = "swath" if max(H, W) > self.config.max_chip_dim else "chip"

        if effective_mode == "chip":
            dir_key = "any" if self.config.shadow_dir == "auto" else self.config.shadow_dir
            text_protos, rendered_prompts = self._get_text_prototypes(dir_key)

            emb = self.backend.encode_images([scene.rgb_pil], transform=self.config.transform)
            if self.config.enable_subaperture_video and scene.complex_slc is not None and min(H, W) >= 64:
                looks = make_subaperture_looks(scene.complex_slc, num_looks=8)
                vid_vec = self.backend.encode_video(looks)[None, :]
                emb = 0.5 * emb + 0.5 * vid_vec
                emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)

            scored = self._score_embeddings(emb, text_protos)[0]
            det = {
                "roi_id": f"{scene.scene_id}_full",
                "bbox_xyxy": [0, 0, W, H],
                "highlight_center_xy": [round(W / 2.0, 1), round(H / 2.0, 1)],
                "cfar_score": None,
                "shadow_dir": dir_key,
                **scored,
            }
            return {
                "source_path": scene.source_path,
                "scene_id": scene.scene_id,
                "image_wh": [W, H],
                "mode_used": "chip",
                "shadow_dir_used": dir_key,
                "elapsed_sec": round(time.time() - t0, 3),
                "num_candidates": 1,
                "num_predicted_targets": int(det["is_predicted_target"]),
                "max_target_probability": det["target_probability"],
                "detections": [det],
                "prompts_used": rendered_prompts,
            }

        # Swath mode: Stage-1 Highlight-Shadow CFAR -> Stage-2 Clipstral 2D-RoPE Shadow Prompts
        rois: List[CandidateShadowROI] = propose_highlight_shadow_rois(
            scene,
            shadow_dir=self.config.shadow_dir,
            max_proposals=self.config.max_proposals,
            min_cfar_score=self.config.min_cfar_score,
        )
        resolved_dir = rois[0].shadow_dir if rois else (
            "right" if self.config.shadow_dir == "auto" else self.config.shadow_dir
        )
        text_protos, rendered_prompts = self._get_text_prototypes(resolved_dir)

        if not rois:
            return {
                "source_path": scene.source_path,
                "scene_id": scene.scene_id,
                "image_wh": [W, H],
                "mode_used": "swath",
                "shadow_dir_used": resolved_dir,
                "elapsed_sec": round(time.time() - t0, 3),
                "num_candidates": 0,
                "num_predicted_targets": 0,
                "max_target_probability": 0.0,
                "detections": [],
                "prompts_used": rendered_prompts,
            }

        embs = self.backend.encode_images([r.crop_pil for r in rois], transform=self.config.transform)
        if self.config.enable_subaperture_video:
            for idx, r in enumerate(rois):
                if r.complex_crop is not None and min(r.complex_crop.shape) >= 48:
                    looks = make_subaperture_looks(r.complex_crop, num_looks=8)
                    vid_vec = self.backend.encode_video(looks)
                    fused = 0.5 * embs[idx] + 0.5 * vid_vec
                    embs[idx] = fused / (np.linalg.norm(fused) + 1e-8)

        scored_list = self._score_embeddings(embs, text_protos)
        detections: List[Dict[str, object]] = []
        for r, sc in zip(rois, scored_list):
            detections.append(
                {
                    "roi_id": r.roi_id,
                    "bbox_xyxy": list(r.bbox_xyxy),
                    "highlight_center_xy": [round(r.highlight_center_xy[0], 1), round(r.highlight_center_xy[1], 1)],
                    "cfar_score": r.cfar_score,
                    "shadow_dir": r.shadow_dir,
                    **sc,
                }
            )

        # Rank detections by combined Stage-2 target probability (primary) and Stage-1 CFAR score
        detections.sort(key=lambda d: (float(d["target_probability"]), float(d["cfar_score"] or 0.0)), reverse=True)
        n_tgts = sum(1 for d in detections if d["is_predicted_target"])
        max_tp = max((float(d["target_probability"]) for d in detections), default=0.0)

        return {
            "source_path": scene.source_path,
            "scene_id": scene.scene_id,
            "image_wh": [W, H],
            "mode_used": "swath",
            "shadow_dir_used": resolved_dir,
            "elapsed_sec": round(time.time() - t0, 3),
            "num_candidates": len(detections),
            "num_predicted_targets": n_tgts,
            "max_target_probability": round(max_tp, 4),
            "detections": detections,
            "prompts_used": rendered_prompts,
        }

    def run_on_paths(
        self,
        paths: Sequence[Path],
        max_h5_scenes: int = 16,
    ) -> List[Dict[str, object]]:
        results: List[Dict[str, object]] = []
        for p in paths:
            for sc in load_sonar_scenes(p, multichannel=self.config.multichannel, max_h5_scenes=max_h5_scenes):
                results.append(self.analyze_scene(sc))
        return results
