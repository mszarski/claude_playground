#!/usr/bin/env bash
# Clones WongKinYiu/yolov7 into sas_experiments/third_party/yolov7, downloads
# yolov7-tiny.pt pretrained weights, and patches PyTorch >=2.6 (weights_only=False)
# and NumPy >=2.0 (np.int / np.float / np.trapz -> np.trapezoid) so YOLOv7 runs cleanly on Python 3.12.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
YV7_DIR="$EXP_ROOT/third_party/yolov7"
WEIGHTS_DIR="$EXP_ROOT/weights"

mkdir -p "$EXP_ROOT/third_party" "$WEIGHTS_DIR"

if [ ! -d "$YV7_DIR/.git" ]; then
  echo "[YOLOv7] Cloning WongKinYiu/yolov7..."
  git clone --depth 1 https://github.com/WongKinYiu/yolov7.git "$YV7_DIR"
else
  echo "[YOLOv7] Resetting $YV7_DIR to clean upstream before applying patches..."
  git -C "$YV7_DIR" checkout -- .
fi

if [ ! -f "$WEIGHTS_DIR/yolov7-tiny.pt" ]; then
  echo "[YOLOv7] Downloading yolov7-tiny.pt pretrained checkpoint..."
  curl -sL "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt" \
    -o "$WEIGHTS_DIR/yolov7-tiny.pt"
fi

echo "[YOLOv7] Applying Python 3.12 / PyTorch 2.6+ / NumPy 2.x compatibility patches..."
"$EXP_ROOT/.venv/bin/python" - "$YV7_DIR" <<'PY'
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])


def patch_torch_load(src: str) -> str:
    out = []
    idx = 0
    needle = "torch.load("
    while True:
        pos = src.find(needle, idx)
        if pos < 0:
            out.append(src[idx:])
            break
        out.append(src[idx:pos])
        depth = 0
        end = pos + len(needle) - 1
        while end < len(src):
            ch = src[end]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        call_str = src[pos : end + 1]
        if "weights_only" not in call_str and "path/to/model.pt" not in call_str:
            call_str = call_str[:-1] + ", weights_only=False)"
        out.append(call_str)
        idx = end + 1
    return "".join(out)


for py in root.rglob("*.py"):
    txt = py.read_text(encoding="utf-8", errors="ignore")
    orig = txt

    # 1. PyTorch >= 2.6 defaults torch.load(..., weights_only=True); balance parens properly
    txt = patch_torch_load(txt)

    # 2. NumPy 2.x removed np.int, np.float, np.bool, np.object, and np.trapz
    txt = re.sub(r"\bnp\.int\b(?!\d)", "int", txt)
    txt = re.sub(r"\bnp\.float\b(?!\d)", "float", txt)
    txt = re.sub(r"\bnp\.bool\b(?!_)", "bool", txt)
    txt = re.sub(r"\bnp\.object\b", "object", txt)
    txt = re.sub(r"\bnp\.trapz\b", "np.trapezoid", txt)

    # 3. Ensure integer grid indices in loss.py for newer PyTorch versions
    if py.name == "loss.py":
        txt = txt.replace(
            "indices.append((b, a, gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)))",
            "indices.append((b, a, gj.clamp_(0, int(gain[3]) - 1), gi.clamp_(0, int(gain[2]) - 1)))",
        )
        txt = txt.replace(
            "indices.append((b, a, gj.clamp_(0, gain[3].long() - 1), gi.clamp_(0, gain[2].long() - 1)))",
            "indices.append((b, a, gj.clamp_(0, int(gain[3]) - 1), gi.clamp_(0, int(gain[2]) - 1)))",
        )
        txt = txt.replace("device='cuda:0'", "device=targets.device")

    # 4. Fix case-sensitive Linux path bug in google_utils.attempt_download (.lower() misses mixed-case dirs)
    if py.name == "google_utils.py":
        txt = txt.replace(
            "file = Path(str(file).strip().replace(\"'\", '').lower())",
            "raw_f = Path(str(file).strip().replace(\"'\", ''))\n    file = raw_f if raw_f.exists() else Path(str(raw_f).lower())",
        )

    if txt != orig:
        py.write_text(txt, encoding="utf-8")
print("[YOLOv7] Compatibility patches applied successfully.")
PY
