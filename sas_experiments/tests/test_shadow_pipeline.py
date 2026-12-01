"""Unit and integration tests for the portable Physics-Grounded SAS Shadow-Prompt Pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import List, Sequence

import numpy as np
from PIL import Image
import torch

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from shadow_pipeline import (  # noqa: E402
    PipelineConfig,
    SASShadowPromptPipeline,
    auto_select_device_and_dtype,
    build_prompt_specs,
    calibrate_complex_sas_to_u8,
    draw_detections_overlay,
    estimate_shadow_direction,
    export_profiles_json,
    load_sonar_scenes,
    propose_highlight_shadow_rois,
)


class MockContrastiveBackend:
    """Deterministic lightweight mock embedder that scores bright-left + dark-right shadow strips as targets."""

    def encode_texts(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            is_tgt = any(
                k in tl
                for k in ("geometric", "cylinder", "cone", "wedge", "shipwreck", "aircraft", "human", "metallic")
            ) and not any(n in tl for n in ("irregular natural", "uninterrupted natural", "no symmetric"))
            v = np.array([1.0, 0.2, 0.0, 0.0] if is_tgt else [0.1, 1.0, 0.0, 0.0], dtype=np.float32)
            if normalize:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.stack(vecs, axis=0)

    def encode_images(self, images: Sequence[Image.Image], transform: str = "keep_ratio") -> np.ndarray:
        vecs = []
        for im in images:
            arr = np.asarray(im.convert("L"), dtype=np.float32)
            w = arr.shape[1]
            # Measure highlight-on-left vs dark-shadow-on-right contrast
            left_p95 = float(np.percentile(arr[:, : max(2, w // 2)], 95))
            right_p10 = float(np.percentile(arr[:, w // 2 :], 10))
            contrast = left_p95 - right_p10
            v = np.array([1.0, 0.1, 0.0, 0.0] if contrast > 110.0 else [0.1, 1.0, 0.0, 0.0], dtype=np.float32)
            vecs.append(v / np.linalg.norm(v))
        return np.stack(vecs, axis=0)

    def encode_video(self, frames: Sequence[Image.Image]) -> np.ndarray:
        return self.encode_images(frames).mean(axis=0)


def _make_synthetic_swath(h: int = 900, w: int = 1400, shadow_dir: str = "right") -> np.ndarray:
    rng = np.random.RandomState(7)
    swath = np.clip(110.0 + rng.normal(0.0, 14.0, size=(h, w)), 30, 190).astype(np.uint8)
    # Plant a sharp target at (x=600, y=420) with bright highlight + crisp dark shadow
    if shadow_dir == "right":
        swath[405:440, 585:615] = 248
        swath[405:440, 615:695] = 6
    elif shadow_dir == "left":
        swath[405:440, 615:645] = 248
        swath[405:440, 535:615] = 6
    elif shadow_dir == "down":
        swath[405:435, 585:620] = 248
        swath[435:515, 585:620] = 6
    elif shadow_dir == "up":
        swath[435:465, 585:620] = 248
        swath[355:435, 585:620] = 6
    return swath


def test_hardware_auto_selection() -> None:
    dev, dt, reason = auto_select_device_and_dtype("cpu", "auto")
    assert dev == "cpu"
    assert dt in (torch.float32, torch.bfloat16)
    assert len(reason) > 5


def test_shadow_direction_and_cfar_proposals(tmp_path: Path) -> None:
    for direction in ("right", "left", "down", "up"):
        swath = _make_synthetic_swath(shadow_dir=direction)
        assert estimate_shadow_direction(swath) == direction

    swath_path = tmp_path / "synth_swath.png"
    Image.fromarray(_make_synthetic_swath(shadow_dir="right")).save(swath_path)
    scene = load_sonar_scenes(swath_path)[0]
    rois = propose_highlight_shadow_rois(scene, shadow_dir="auto", max_proposals=5)
    assert len(rois) >= 1
    top = rois[0]
    assert top.shadow_dir == "right"
    x1, y1, x2, y2 = top.bbox_xyxy
    # Verify cropped ROI encloses BOTH the highlight [585..615] AND down-range shadow [615..695]
    assert x1 <= 595 and x2 >= 685
    assert y1 <= 410 and y2 >= 435


def test_end_to_end_pipeline_swath_and_complex_chip(tmp_path: Path) -> None:
    # 1. Swath mode test + overlay rendering
    swath_path = tmp_path / "swath_scene.png"
    Image.fromarray(_make_synthetic_swath(h=900, w=1400, shadow_dir="right")).save(swath_path)

    cfg = PipelineConfig(profile="sas_atr", mode="auto", max_proposals=4)
    pipe = SASShadowPromptPipeline(config=cfg, backend=MockContrastiveBackend())
    reports = pipe.run_on_paths([swath_path])
    assert len(reports) == 1
    rep = reports[0]
    assert rep["mode_used"] == "swath"
    assert rep["num_predicted_targets"] >= 1
    assert rep["detections"][0]["predicted_class"] == "man_made_target"

    sc = load_sonar_scenes(swath_path)[0]
    overlay = draw_detections_overlay(sc, rep["detections"])
    assert overlay.size[0] > 0 and overlay.size[1] > 0

    # 2. Complex-valued `.npy` SAS chip with 8-look k-space sub-aperture fusion
    rng = np.random.RandomState(11)
    slc = (0.3 * (rng.randn(128, 160) + 1j * rng.randn(128, 160))).astype(np.complex64)
    slc[40:88, 20:55] *= 15.0  # Strong highlight on left
    slc[40:88, 55:130] *= 0.02  # Deep acoustic shadow on right
    u8 = calibrate_complex_sas_to_u8(slc)
    assert u8.dtype == np.uint8 and u8.shape == (128, 160)

    slc_path = tmp_path / "complex_target.npy"
    np.save(slc_path, slc)

    custom_cfg = PipelineConfig(
        custom_queries=["cylinder_mine: cylindrical metallic target"],
        mode="auto",
        enable_subaperture_video=True,
    )
    pipe_custom = SASShadowPromptPipeline(config=custom_cfg, backend=MockContrastiveBackend())
    c_rep = pipe_custom.run_on_paths([slc_path])[0]
    assert c_rep["mode_used"] == "chip"
    assert c_rep["detections"][0]["predicted_class"] == "cylinder_mine"

    # 3. Export & reload custom JSON prompts
    exported = export_profiles_json(tmp_path / "exported_prompts.json")
    all_profs = exported.read_text()
    assert "sas_mine_subtypes" in all_profs
    specs = build_prompt_specs(profile="sas_mine_subtypes")
    assert len(specs) == 5

    # 4. Local offline weights directory resolution
    from shadow_pipeline import resolve_model_source

    fake_bundle = tmp_path / "local_clipstral"
    fake_bundle.mkdir()
    (fake_bundle / "config.json").write_text("{}")
    (fake_bundle / "model.safetensors").write_bytes(b"0123")
    src, local_only, desc = resolve_model_source(model_dir=fake_bundle, offline=False)
    assert src == str(fake_bundle.resolve())
    assert local_only is True
    assert "local directory" in desc
