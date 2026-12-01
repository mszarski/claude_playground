#!/usr/bin/env python3
"""Portable CLI for the Physics-Grounded SAS Shadow-Prompt Pipeline.

Runs seamlessly on any Linux, macOS (Apple Silicon MPS / Intel), or Windows computer
(CUDA GPU, Apple MPS, or CPU) on single sonar chips, folders of images, full 8000x3200
GeoTIFF SAS swaths, or complex-valued `.h5`/`.npy` single-look SAS arrays.

Examples:
  # 1. Inspect built-in physics-grounded prompt profiles (no model download needed):
  python sas_experiments/scripts/run_shadow_pipeline.py --list-profiles

  # 2. Score SAS target chips or full 8000x3200 swaths with the binary ATR shadow profile:
  python sas_experiments/scripts/run_shadow_pipeline.py \
    --input path/to/swath_or_folder \
    --profile sas_atr \
    --save-overlays \
    --out-dir outputs/sas_atr_run

  # 3. Classify fine-grained mine/UXO shadow shapes (cylinder, cone, stealth wedge, clutter):
  python sas_experiments/scripts/run_shadow_pipeline.py \
    --input path/to/target_chips \
    --profile sas_mine_subtypes

  # 4. Run custom open-vocabulary acoustic queries (auto-enriched with highlight-shadow physics):
  python sas_experiments/scripts/run_shadow_pipeline.py \
    --input path/to/sonar_image.png \
    --query "torpedo_mine: elongated cylindrical casing with sharp rectangular down-range shadow" \
    --query "lobster_trap: square wire-mesh trap casting a faint lattice acoustic shadow"
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
import sys
from typing import List

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from shadow_pipeline import (  # noqa: E402
    BUILTIN_PROFILES,
    ClipstralBackend,
    PipelineConfig,
    SASShadowPromptPipeline,
    auto_select_device_and_dtype,
    draw_detections_overlay,
    export_profiles_json,
    load_sonar_scenes,
)

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy", ".npz", ".h5", ".hdf5"}


def collect_input_paths(inputs: List[str]) -> List[Path]:
    found: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTS:
                    found.append(child)
        elif p.is_file():
            found.append(p)
        else:
            matches = [Path(m) for m in sorted(glob.glob(raw, recursive=True)) if Path(m).is_file()]
            found.extend(matches)
    # Deduplicate preserving order
    seen = set()
    unique: List[Path] = []
    for f in found:
        rp = f.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(f)
    return unique


def print_profiles() -> None:
    dev, dt, reason = auto_select_device_and_dtype()
    print(f"Detected local hardware: device='{dev}', dtype='{dt}' ({reason})\n")
    print("Available Physics-Grounded Shadow Prompt Profiles:")
    print("=" * 72)
    for name, info in BUILTIN_PROFILES.items():
        print(f"\n[{name}] — {info['description']}")
        for spec in info["classes"]:  # type: ignore[attr-defined]
            role = "TARGET " if spec.is_target else "CLUTTER"
            rendered = spec.render(style="phenomenology", shadow_dir="right")[0]
            print(f"  - ({role}) {spec.name}:")
            print(f"      {rendered}")


def write_csv_summary(records: List[dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scene_id",
        "source_path",
        "mode_used",
        "roi_id",
        "bbox_xyxy",
        "shadow_dir",
        "cfar_score",
        "predicted_class",
        "predicted_probability",
        "target_probability",
        "is_predicted_target",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sc in records:
            for det in sc["detections"]:
                writer.writerow(
                    {
                        "scene_id": sc["scene_id"],
                        "source_path": sc["source_path"],
                        "mode_used": sc["mode_used"],
                        "roi_id": det["roi_id"],
                        "bbox_xyxy": json.dumps(det["bbox_xyxy"]),
                        "shadow_dir": det["shadow_dir"],
                        "cfar_score": det["cfar_score"],
                        "predicted_class": det["predicted_class"],
                        "predicted_probability": det["predicted_probability"],
                        "target_probability": det["target_probability"],
                        "is_predicted_target": det["is_predicted_target"],
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        help="Input sonar file(s), directory, or glob pattern (.png/.jpg/.tif/.npy/.npz/.h5)",
    )
    parser.add_argument(
        "--profile",
        "-p",
        default="sas_atr",
        choices=sorted(BUILTIN_PROFILES.keys()),
        help="Built-in physics-grounded acoustic phenomenology prompt profile (default: sas_atr)",
    )
    parser.add_argument(
        "--query",
        "-q",
        action="append",
        default=[],
        help="Custom open-vocabulary class prompt, e.g. 'cylinder_uxo: cylindrical object with crisp shadow' (repeatable)",
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=None,
        help="Path to custom JSON file defining class prompt templates",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["ensemble", "phenomenology", "short"],
        default="ensemble",
        help="Prompt formulation: 'ensemble' (default, physics + anchor), 'phenomenology', or 'short' (naive baseline)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "chip", "swath"],
        default="auto",
        help="'auto' runs direct VLM on chips <=768px and Stage-1 CFAR highlight-shadow detector on larger swaths",
    )
    parser.add_argument(
        "--shadow-dir",
        choices=["auto", "right", "left", "down", "up"],
        default="auto",
        help="Acoustic range / shadow direction ('auto' estimates from highlight->shadow edge asymmetry)",
    )
    parser.add_argument(
        "--transform",
        choices=["keep_ratio", "squash"],
        default="keep_ratio",
        help="2D-RoPE aspect-ratio handling ('keep_ratio' preserves elongated shadow geometry)",
    )
    parser.add_argument(
        "--multichannel",
        action="store_true",
        help="Feed 3-channel physics stack [log_dB, Lee-despeckled, Sobel-gradient] into Clipstral",
    )
    parser.add_argument(
        "--no-subaperture-video",
        action="store_true",
        help="Disable 8-look k-space 3D-RoPE sub-aperture video fusion on complex-valued .h5/.npy inputs",
    )
    parser.add_argument("--top-k", type=int, default=12, help="Max Stage-1 CFAR candidate ROIs per swath")
    parser.add_argument("--target-threshold", type=float, default=0.50, help="Target probability alert threshold")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Local Clipstral directory (auto-detects sas_experiments/weights/Mistral-Multimodal-Embed-1B if present)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Strict offline mode (`local_files_only=True`): zero network calls or HF_TOKEN needed",
    )
    parser.add_argument(
        "--fetch-weights",
        action="store_true",
        help="Download standalone Clipstral weights locally (into --model-dir or default weights dir) and exit",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument(
        "--size",
        type=int,
        default=0,
        help="Clipstral longest-edge resolution in px (0 = auto: 336 on GPU/MPS, 196 on CPU)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-h5-scenes", type=int, default=8, help="Max scenes to read per multi-scene .h5/.npz")
    parser.add_argument("--hf-token", default=None, help="Optional HF token (only needed when fetching online)")
    parser.add_argument("--out-dir", "-o", type=Path, default=Path("sas_shadow_outputs"))
    parser.add_argument("--save-overlays", action="store_true", help="Save annotated bounding-box PNG visualizations")
    parser.add_argument("--save-crops", action="store_true", help="Save cropped `[highlight + shadow]` candidate PNGs")
    parser.add_argument("--list-profiles", action="store_true", help="Print hardware info and built-in shadow prompts")
    parser.add_argument("--export-prompts", type=Path, default=None, help="Export editable JSON prompt bank and exit")

    args = parser.parse_args()

    if args.list_profiles:
        print_profiles()
        return

    if args.export_prompts is not None:
        dest = export_profiles_json(args.export_prompts)
        print(f"Exported editable physics-grounded prompt profiles -> {dest}")
        return

    if args.fetch_weights:
        from fetch_model_weights import DEFAULT_LOCAL_WEIGHTS_DIR, fetch_clipstral_weights

        dest_dir = args.model_dir if args.model_dir is not None else DEFAULT_LOCAL_WEIGHTS_DIR
        fetch_clipstral_weights(out_dir=dest_dir, hf_token=args.hf_token)
        return

    if not args.input:
        parser.error(
            "Provide `--input <file_or_dir>` (or use `--fetch-weights`, `--list-profiles`, or `--export-prompts`)."
        )

    paths = collect_input_paths(args.input)
    if not paths:
        raise SystemExit(f"No supported sonar files found matching: {args.input}")

    cfg = PipelineConfig(
        profile=args.profile,
        custom_queries=args.query,
        prompts_file=args.prompts_file,
        prompt_style=args.prompt_style,
        mode=args.mode,
        shadow_dir=args.shadow_dir,
        transform=args.transform,
        multichannel=args.multichannel,
        enable_subaperture_video=not args.no_subaperture_video,
        max_proposals=args.top_k,
        target_threshold=args.target_threshold,
        model_dir=args.model_dir,
        offline=args.offline,
        device=args.device,
        dtype=args.dtype,
        image_size=args.size,
        batch_size=args.batch_size,
        hf_token=args.hf_token,
    )

    backend = ClipstralBackend(
        model_id=cfg.model_dir,
        device=cfg.device,
        dtype=cfg.dtype,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        hf_token=cfg.hf_token,
        offline=cfg.offline,
    )
    print(
        f"[SAS Shadow Pipeline] Ready in {backend.load_seconds}s | source={backend.source_desc} | "
        f"device={backend.device} dtype={backend.dtype} ({backend.hw_reason}) | size={backend.image_size}px"
    )

    pipe = SASShadowPromptPipeline(config=cfg, backend=backend)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.out_dir / "overlays"
    crop_dir = args.out_dir / "crops"

    all_scene_reports: List[dict] = []
    for p in paths:
        scenes = load_sonar_scenes(p, multichannel=cfg.multichannel, max_h5_scenes=args.max_h5_scenes)
        for sc in scenes:
            rep = pipe.analyze_scene(sc)
            all_scene_reports.append(rep)

            top_det = rep["detections"][0] if rep["detections"] else None
            summary_str = (
                f"top={top_det['predicted_class']} (p_target={top_det['target_probability']:.3f})"
                if top_det
                else "no candidates"
            )
            print(
                f"  [{sc.scene_id}] mode={rep['mode_used']} dir={rep['shadow_dir_used']} "
                f"rois={rep['num_candidates']} alerts={rep['num_predicted_targets']} | {summary_str} "
                f"({rep['elapsed_sec']}s)"
            )

            if args.save_overlays and rep["detections"]:
                overlay_dir.mkdir(parents=True, exist_ok=True)
                ov = draw_detections_overlay(sc, rep["detections"])
                ov.save(overlay_dir / f"{sc.scene_id}_annotated.png")

            if args.save_crops and rep["detections"]:
                crop_dir.mkdir(parents=True, exist_ok=True)
                for det in rep["detections"]:
                    x1, y1, x2, y2 = det["bbox_xyxy"]
                    sc.rgb_pil.crop((x1, y1, x2, y2)).save(
                        crop_dir / f"{det['roi_id']}_{det['predicted_class']}_{det['target_probability']:.2f}.png"
                    )

    json_out = args.out_dir / "predictions.json"
    csv_out = args.out_dir / "predictions.csv"
    payload = {
        "hardware": {
            "device": backend.device,
            "dtype": str(backend.dtype),
            "reason": backend.hw_reason,
            "image_size_px": backend.image_size,
        },
        "config": {
            "profile": cfg.profile if not cfg.custom_queries else "custom_queries",
            "prompt_style": cfg.prompt_style,
            "mode": cfg.mode,
            "shadow_dir": cfg.shadow_dir,
            "transform": cfg.transform,
            "multichannel": cfg.multichannel,
            "target_threshold": cfg.target_threshold,
        },
        "num_scenes": len(all_scene_reports),
        "scenes": all_scene_reports,
    }
    json_out.write_text(json.dumps(payload, indent=2) + "\n")
    write_csv_summary(all_scene_reports, csv_out)
    print(f"\n[SAS Shadow Pipeline] Saved JSON -> {json_out}")
    print(f"[SAS Shadow Pipeline] Saved CSV  -> {csv_out}")
    if args.save_overlays:
        print(f"[SAS Shadow Pipeline] Overlays   -> {overlay_dir}/")


if __name__ == "__main__":
    main()
