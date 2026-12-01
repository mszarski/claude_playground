#!/usr/bin/env bash
# Cross-platform bootstrap launcher for the Physics-Grounded SAS Shadow-Prompt Pipeline
# Supports Linux (NVIDIA CUDA or CPU) and macOS (Apple Silicon MPS or Intel).
#
# Examples:
#   ./sas_experiments/run_shadow_pipeline.sh --list-profiles
#   HF_TOKEN=hf_... ./sas_experiments/run_shadow_pipeline.sh --input my_swath.tif --profile sas_atr --save-overlays
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SAS_VENV_DIR:-$SCRIPT_DIR/.venv}"
PY="$VENV_DIR/bin/python"

if [ ! -x "$PY" ]; then
  echo "[SAS Shadow Pipeline] Bootstrapping virtual environment at $VENV_DIR..."
  OS_NAME="$(uname -s)"
  EXTRA_INDEX_ARGS=()
  # On Linux machines without an NVIDIA GPU, pull the compact CPU-only PyTorch wheel (~200 MB vs ~2.5 GB)
  if [ "$OS_NAME" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    EXTRA_INDEX_ARGS=(--extra-index-url https://download.pytorch.org/whl/cpu)
  fi

  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python 3.12 || uv venv "$VENV_DIR"
    uv pip install --python "$PY" "${EXTRA_INDEX_ARGS[@]}" \
      --index-strategy unsafe-best-match \
      -r "$SCRIPT_DIR/requirements-portable.txt"
  else
    python3 -m venv "$VENV_DIR"
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install "${EXTRA_INDEX_ARGS[@]}" -r "$SCRIPT_DIR/requirements-portable.txt"
  fi
fi

exec "$PY" "$SCRIPT_DIR/scripts/run_shadow_pipeline.py" "$@"
