#!/usr/bin/env bash
# End-to-end reproducible runner for SAS / Sonar experiments:
#   1. Pulls & preprocesses SASSED, SCTD, and ApertureLab SAS v1.1
#   2. Sets up WongKinYiu/yolov7 and trains/evaluates yolov7-tiny on SCTD & ApertureLab SAS
#   3. Evaluates Clipstral (mistralai/Mistral-Multimodal-Embed-1B) vs DINOv2 (facebook/dinov2-base)
#      across zero-shot, linear/k-NN/few-shot probes, SAS physics ablations, and Two-Stage YOLOv7 fusion
#   4. Generates summary plots under sas_experiments/results/figures/
#
# Usage:
#   HF_TOKEN=hf_... bash sas_experiments/run_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PY="$SCRIPT_DIR/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[Setup] Creating virtual environment at $SCRIPT_DIR/.venv..."
  uv venv "$SCRIPT_DIR/.venv" --python 3.12
  uv pip install --python "$PY" \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    -r "$SCRIPT_DIR/requirements.txt"
fi

echo "=== Step 1: Pull & Preprocess SASSED, SCTD, and ApertureLab SAS v1.1 ==="
"$PY" "$SCRIPT_DIR/scripts/datasets/pull_sctd.py" --out-dir "$SCRIPT_DIR/data/sctd"
"$PY" "$SCRIPT_DIR/scripts/datasets/pull_sassed.py" --out-dir "$SCRIPT_DIR/data/sassed"
"$PY" "$SCRIPT_DIR/scripts/datasets/pull_aperturelab_sas.py" --out-dir "$SCRIPT_DIR/data/aperturelab_sas" --max-scenes "${MAX_APERTURE_SCENES:-48}"

echo "=== Step 2: Setup & Train YOLOv7 (yolov7-tiny) ==="
bash "$SCRIPT_DIR/scripts/setup_yolov7.sh"
"$PY" "$SCRIPT_DIR/scripts/train_eval_yolov7.py" \
  --exp-root "$SCRIPT_DIR" \
  --dataset both \
  --epochs-sctd "${EPOCHS_SCTD:-10}" \
  --epochs-aperturelab "${EPOCHS_APERTURELAB:-15}" \
  --img-size "${YOLO_IMG_SIZE:-352}"

echo "=== Step 3: Run Clipstral vs DINOv2 + Two-Stage YOLOv7 Fusion ==="
"$PY" "$SCRIPT_DIR/scripts/run_embedding_experiments.py" \
  --exp-root "$SCRIPT_DIR" \
  --clipstral-size "${CLIPSTRAL_SIZE:-168}" \
  --max-sassed-chips "${MAX_SASSED_CHIPS:-100}" \
  --max-aperture-chips "${MAX_APERTURE_CHIPS:-120}"

echo "=== Step 4: Generate Figures ==="
"$PY" "$SCRIPT_DIR/scripts/generate_plots.py" --results-dir "$SCRIPT_DIR/results"

echo "=== Done! Results written to $SCRIPT_DIR/results/ ==="
