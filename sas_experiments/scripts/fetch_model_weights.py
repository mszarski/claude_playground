#!/usr/bin/env python3
"""Download self-contained local weights & custom model code for offline / air-gapped use.

Downloads `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral, ~2.50 GB) as real standalone files
(no broken cache symlinks) into `sas_experiments/weights/Mistral-Multimodal-Embed-1B` (or a custom
`--out-dir`) and verifies `local_files_only=True` offline loading without network or `HF_TOKEN`.

Once fetched:
  - `./sas_experiments/run_shadow_pipeline.sh --input <sonar_file>` automatically detects
    `sas_experiments/weights/Mistral-Multimodal-Embed-1B` and runs 100% locally offline!
  - Or copy the folder to any air-gapped computer and pass `--model-dir /path/to/Mistral-Multimodal-Embed-1B --offline`.

Examples:
  # Fetch default Clipstral weights (~2.5 GB) using $HF_TOKEN or `hf auth login` cache:
  HF_TOKEN=hf_... python sas_experiments/scripts/fetch_model_weights.py

  # Fetch to a custom portable USB / network-share directory + include DINOv2-Base:
  HF_TOKEN=hf_... python sas_experiments/scripts/fetch_model_weights.py \
    --out-dir /mnt/usb/Mistral-Multimodal-Embed-1B \
    --include-dinov2
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from shadow_pipeline.engine import (  # noqa: E402
    CLIPSTRAL_MODEL_ID,
    DEFAULT_LOCAL_WEIGHTS_DIR,
    REQUIRED_CLIPSTRAL_FILES,
    resolve_hf_token,
)

DINOV2_MODEL_ID = "facebook/dinov2-base"


def verify_offline_bundle(model_dir: Path, verify_full_weights: bool = False) -> Dict[str, int]:
    """Verify all required weights, configs, and custom Python modules exist and load with `local_files_only=True`."""
    missing = [f for f in REQUIRED_CLIPSTRAL_FILES if not (model_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete local Clipstral bundle at {model_dir}; missing files: {missing}"
        )

    sizes = {f: (model_dir / f).stat().st_size for f in REQUIRED_CLIPSTRAL_FILES}
    if sizes["model.safetensors"] < 100_000_000:
        raise RuntimeError(
            f"model.safetensors at {model_dir} appears truncated ({sizes['model.safetensors']} bytes)."
        )

    # Verify Hugging Face Transformers can instantiate config, tokenizer, and 2D-RoPE image processor
    # in strict offline mode (`local_files_only=True`) with zero network calls.
    prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    prev_tf_offline = os.environ.get("TRANSFORMERS_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoTokenizer

        _ = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        proc = AutoImageProcessor.from_pretrained(
            model_dir, trust_remote_code=True, size=168, transform="keep_ratio", local_files_only=True
        )
        assert len(tok("acoustic shadow").input_ids) > 0
        assert proc is not None

        if verify_full_weights:
            import torch

            mdl = AutoModel.from_pretrained(
                model_dir,
                trust_remote_code=True,
                local_files_only=True,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            ).eval()
            del mdl
    finally:
        if prev_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
        if prev_tf_offline is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = prev_tf_offline

    return sizes


def fetch_clipstral_weights(
    out_dir: Path = DEFAULT_LOCAL_WEIGHTS_DIR,
    hf_token: Optional[str] = None,
    revision: Optional[str] = None,
    verify_full_weights: bool = False,
) -> Path:
    """Download standalone `mistralai/Mistral-Multimodal-Embed-1B` files into `out_dir`."""
    from huggingface_hub import snapshot_download

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    token = resolve_hf_token(hf_token)

    print(f"[Fetch Weights] Downloading '{CLIPSTRAL_MODEL_ID}' -> {out_dir}")
    print("[Fetch Weights] Materializing standalone files (no external symlinks; portable across machines)...")
    try:
        snapshot_download(
            repo_id=CLIPSTRAL_MODEL_ID,
            revision=revision,
            local_dir=str(out_dir),
            token=token,
            max_workers=4,
        )
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            raise SystemExit(
                f"ERROR: Cannot download gated repository '{CLIPSTRAL_MODEL_ID}' without a valid token.\n"
                "  1. Accept the model license at https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B\n"
                "  2. Pass `--hf-token hf_...`, set `export HF_TOKEN=hf_...`, or run `hf auth login`."
            ) from exc
        raise

    print("[Fetch Weights] Verifying strict offline (`local_files_only=True`) bundle integrity...")
    sizes = verify_offline_bundle(out_dir, verify_full_weights=verify_full_weights)
    total_mb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / (1024 * 1024)

    manifest = {
        "model_id": CLIPSTRAL_MODEL_ID,
        "revision": revision or "main",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_size_mb": round(total_mb, 2),
        "offline_verified": True,
        "required_files_bytes": sizes,
    }
    (out_dir / "local_bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"[Fetch Weights] SUCCESS! Standalone bundle ready at: {out_dir} ({total_mb:.1f} MB)")
    print("[Fetch Weights] You can now run completely offline (no internet or HF_TOKEN required):")
    print(f"  ./sas_experiments/run_shadow_pipeline.sh --model-dir {out_dir} --offline --input <sonar_file>")
    return out_dir


def fetch_dinov2_weights(out_dir: Path, hf_token: Optional[str] = None) -> Path:
    from huggingface_hub import snapshot_download

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    token = resolve_hf_token(hf_token)
    print(f"[Fetch Weights] Downloading '{DINOV2_MODEL_ID}' -> {out_dir} ...")
    snapshot_download(
        repo_id=DINOV2_MODEL_ID,
        local_dir=str(out_dir),
        token=token,
        ignore_patterns=["*.ot", "*.msgpack", "*.h5", " flax_*", "tf_*"],
        max_workers=4,
    )
    total_mb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / (1024 * 1024)
    print(f"[Fetch Weights] DINOv2 bundle ready at: {out_dir} ({total_mb:.1f} MB)")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_LOCAL_WEIGHTS_DIR,
        help=f"Destination directory for Clipstral weights (default: {DEFAULT_LOCAL_WEIGHTS_DIR})",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face read token (defaults to $HF_TOKEN or cached `hf auth login` token)",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional git revision / commit hash of mistralai/Mistral-Multimodal-Embed-1B to pin",
    )
    parser.add_argument(
        "--include-dinov2",
        action="store_true",
        help="Also download facebook/dinov2-base locally alongside Clipstral",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not download; verify an existing local weights folder works in strict offline mode",
    )
    parser.add_argument(
        "--verify-full-weights",
        action="store_true",
        help="Also instantiate the full 1.24B safetensors weights in RAM during offline verification",
    )
    args = parser.parse_args()

    if args.verify_only:
        sizes = verify_offline_bundle(args.out_dir.resolve(), verify_full_weights=args.verify_full_weights)
        print(f"[Verify Offline] OK: {args.out_dir.resolve()} ({sum(sizes.values()) / (1024 * 1024):.1f} MB)")
        return

    fetch_clipstral_weights(
        out_dir=args.out_dir,
        hf_token=args.hf_token,
        revision=args.revision,
        verify_full_weights=args.verify_full_weights,
    )
    if args.include_dinov2:
        dino_dir = args.out_dir.resolve().parent / "dinov2-base"
        fetch_dinov2_weights(out_dir=dino_dir, hf_token=args.hf_token)


if __name__ == "__main__":
    main()
