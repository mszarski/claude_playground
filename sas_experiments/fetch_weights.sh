#!/usr/bin/env bash
# One-command model weight fetcher for offline / local SAS Shadow Pipeline use.
# Bootstraps `.venv` if needed, downloads standalone `mistralai/Mistral-Multimodal-Embed-1B`
# weights + custom Python modules into `sas_experiments/weights/Mistral-Multimodal-Embed-1B`
# (or `--out-dir /custom/path`), and verifies `local_files_only=True` offline loading.
#
# Usage:
#   HF_TOKEN=hf_... ./sas_experiments/fetch_weights.sh
#   HF_TOKEN=hf_... ./sas_experiments/fetch_weights.sh --out-dir /mnt/usb/Mistral-Multimodal-Embed-1B --include-dinov2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SAS_VENV_DIR:-$SCRIPT_DIR/.venv}"
PY="$VENV_DIR/bin/python"

if [ ! -x "$PY" ]; then
  "$SCRIPT_DIR/run_shadow_pipeline.sh" --list-profiles >/dev/null
fi

exec "$PY" "$SCRIPT_DIR/scripts/fetch_model_weights.py" "$@"
