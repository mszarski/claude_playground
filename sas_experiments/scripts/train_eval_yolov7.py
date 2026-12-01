#!/usr/bin/env python3
"""Train and evaluate WongKinYiu/yolov7 (`yolov7-tiny`) on SCTD and ApertureLab SAS v1.1.

Runs genuine YOLOv7 training from pretrained `yolov7-tiny.pt` weights, evaluates on the
held-out `test` split (Precision, Recall, mAP@0.5, mAP@0.5:0.95), parses training history,
and exports test-set bounding-box proposals (with confidence scores) for Two-Stage
`YOLOv7 + Clipstral / DINOv2` ATR fusion experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Dict, List
import yaml


def make_custom_yolov7_tiny_cfg(base_cfg: Path, out_cfg: Path, nc: int) -> Path:
    cfg = yaml.safe_load(base_cfg.read_text())
    cfg["nc"] = nc
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out_cfg


def parse_yolov7_results_file(results_txt: Path) -> List[Dict[str, float]]:
    history: List[Dict[str, float]] = []
    if not results_txt.exists():
        return history
    for line in results_txt.read_text().splitlines():
        parts = line.split()
        # YOLOv7 results.txt columns:
        # 0:epoch, 1:gpu_mem, 2:box, 3:obj, 4:cls, 5:total, 6:labels, 7:img_size,
        # 8:P, 9:R, 10:mAP@.5, 11:mAP@.5:.95, 12:val_box, 13:val_obj, 14:val_cls
        if len(parts) >= 12:
            try:
                history.append(
                    {
                        "epoch": parts[0],
                        "train_loss": float(parts[5]),
                        "precision": float(parts[8]),
                        "recall": float(parts[9]),
                        "map50": float(parts[10]),
                        "map50_95": float(parts[11]),
                    }
                )
            except ValueError:
                continue
    return history


def parse_test_stdout(stdout: str, class_names: List[str]) -> Dict[str, object]:
    metrics: Dict[str, object] = {"per_class": {}}
    # Match lines like: "all   75   90   0.782   0.744   0.791   0.432"
    pattern = re.compile(
        r"^\s*([A-Za-z0-9_.-]+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$"
    )
    for line in stdout.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        cname, n_imgs, n_labels, p, r, map50, map95 = m.groups()
        entry = {
            "images": int(n_imgs),
            "instances": int(n_labels),
            "precision": float(p),
            "recall": float(r),
            "map50": float(map50),
            "map50_95": float(map95),
        }
        if cname == "all":
            metrics["overall"] = entry
        elif cname in class_names:
            metrics["per_class"][cname] = entry
    return metrics


def run_yolov7_task(
    task_name: str,
    data_yaml: Path,
    exp_root: Path,
    epochs: int = 25,
    batch_size: int = 16,
    img_size: int = 416,
) -> Dict[str, object]:
    yv7_dir = exp_root / "third_party" / "yolov7"
    weights_pt = exp_root / "weights" / "yolov7-tiny.pt"
    runs_dir = exp_root / "runs" / "yolov7"
    runs_dir.mkdir(parents=True, exist_ok=True)

    dcfg = yaml.safe_load(data_yaml.read_text())
    nc = int(dcfg["nc"])
    class_names = list(dcfg["names"])

    custom_cfg = make_custom_yolov7_tiny_cfg(
        yv7_dir / "cfg" / "training" / "yolov7-tiny.yaml",
        runs_dir / f"{task_name}_yolov7_tiny.yaml",
        nc=nc,
    )
    base_hyp = yaml.safe_load((yv7_dir / "data" / "hyp.scratch.tiny.yaml").read_text())
    base_hyp["lr0"] = 0.0015
    base_hyp["warmup_epochs"] = 1.0
    base_hyp["lrf"] = 0.1
    base_hyp["hsv_h"] = 0.0
    base_hyp["hsv_s"] = 0.0
    base_hyp["mosaic"] = 0.5
    base_hyp["paste_in"] = 0.0
    base_hyp["mixup"] = 0.0
    hyp_yaml = runs_dir / f"{task_name}_hyp_sonar.yaml"
    hyp_yaml.write_text(yaml.safe_dump(base_hyp, sort_keys=False))

    run_dir = runs_dir / task_name
    last_ckpt = run_dir / "weights" / "last.pt"
    saved_warm = runs_dir / f"{task_name}_warm.pt"
    init_weights = weights_pt
    prior_history: List[Dict[str, float]] = []
    if last_ckpt.exists() or saved_warm.exists():
        import torch

        if str(yv7_dir) not in sys.path:
            sys.path.insert(0, str(yv7_dir))
        if last_ckpt.exists():
            prior_history = parse_yolov7_results_file(run_dir / "results.txt")
            best_prev = run_dir / "weights" / "best.pt"
            shutil.copy2(best_prev if best_prev.exists() else last_ckpt, saved_warm)
            shutil.rmtree(run_dir)
        ck = torch.load(saved_warm, map_location="cpu", weights_only=False)
        ck["optimizer"] = None
        ck["epoch"] = -1
        ck["training_results"] = None
        torch.save(ck, saved_warm)
        init_weights = saved_warm

    train_cmd = [
        sys.executable,
        "train.py",
        "--workers",
        "0",
        "--device",
        "cpu",
        "--batch-size",
        str(batch_size),
        "--data",
        str(data_yaml.resolve()),
        "--img",
        str(img_size),
        str(img_size),
        "--cfg",
        str(custom_cfg.resolve()),
        "--weights",
        str(init_weights.resolve()),
        "--name",
        task_name,
        "--hyp",
        str(hyp_yaml.resolve()),
        "--epochs",
        str(epochs),
        "--adam",
        "--freeze",
        "15",
        "--cache-images",
        "--project",
        str(runs_dir.resolve()),
        "--exist-ok",
    ]

    print(f"[YOLOv7:{task_name}] Training yolov7-tiny for {epochs} epochs at {img_size}px...")
    t0 = time.time()
    subprocess.run(train_cmd, cwd=str(yv7_dir), check=True)
    train_sec = time.time() - t0

    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"

    test_out_dir = runs_dir / f"{task_name}_test_eval"
    if test_out_dir.exists():
        shutil.rmtree(test_out_dir)

    test_cmd = [
        sys.executable,
        "test.py",
        "--data",
        str(data_yaml.resolve()),
        "--img",
        str(img_size),
        "--batch",
        str(batch_size),
        "--conf",
        "0.001",
        "--iou",
        "0.5",
        "--device",
        "cpu",
        "--weights",
        str(best_pt.resolve()),
        "--task",
        "test",
        "--project",
        str(runs_dir.resolve()),
        "--name",
        f"{task_name}_test_eval",
        "--save-txt",
        "--save-conf",
        "--exist-ok",
    ]
    print(f"[YOLOv7:{task_name}] Evaluating best checkpoint on held-out test split...")
    t1 = time.time()
    proc = subprocess.run(test_cmd, cwd=str(yv7_dir), check=True, capture_output=True, text=True)
    eval_sec = time.time() - t1
    print(proc.stdout)

    parsed_test = parse_test_stdout(proc.stdout + "\n" + proc.stderr, class_names)
    history = prior_history + parse_yolov7_results_file(run_dir / "results.txt")

    # Export candidate proposals (conf >= 0.01, top 15 per image) for Two-Stage VLM/DINO fusion
    labels_dir = test_out_dir / "labels"
    proposals: Dict[str, List[Dict[str, float]]] = {}
    if labels_dir.exists():
        for txt_file in sorted(labels_dir.glob("*.txt")):
            preds = []
            for ln in txt_file.read_text().splitlines():
                vals = ln.split()
                if len(vals) >= 6:
                    cid = int(vals[0])
                    xc, yc, bw, bh, conf = (float(x) for x in vals[1:6])
                    if conf >= 0.01:
                        preds.append(
                            {
                                "class_id": cid,
                                "class_name": class_names[cid],
                                "xc": xc,
                                "yc": yc,
                                "w": bw,
                                "h": bh,
                                "conf": conf,
                            }
                        )
            preds.sort(key=lambda d: d["conf"], reverse=True)
            proposals[txt_file.stem] = preds[:15]

    out_summary = {
        "task": task_name,
        "model": "yolov7-tiny",
        "epochs": epochs,
        "img_size": img_size,
        "batch_size": batch_size,
        "train_wall_sec": round(train_sec, 2),
        "test_eval_wall_sec": round(eval_sec, 2),
        "best_weights": str(best_pt),
        "test_metrics": parsed_test,
        "val_history": history,
        "num_test_images_with_proposals": len(proposals),
    }

    res_dir = exp_root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / f"yolov7_{task_name}.json").write_text(json.dumps(out_summary, indent=2))
    (res_dir / f"yolov7_{task_name}_proposals.json").write_text(json.dumps(proposals, indent=2))
    print(f"[YOLOv7:{task_name}] Saved metrics -> {res_dir / f'yolov7_{task_name}.json'}")
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-root", type=Path, default=Path("sas_experiments"))
    parser.add_argument("--dataset", choices=["sctd", "aperturelab", "both"], default="both")
    parser.add_argument("--epochs-sctd", type=int, default=25)
    parser.add_argument("--epochs-aperturelab", type=int, default=25)
    parser.add_argument("--img-size", type=int, default=416)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.dataset in ("sctd", "both"):
        run_yolov7_task(
            "sctd",
            args.exp_root / "data" / "sctd" / "yolo" / "sctd.yaml",
            args.exp_root,
            epochs=args.epochs_sctd,
            batch_size=args.batch_size,
            img_size=args.img_size,
        )
    if args.dataset in ("aperturelab", "both"):
        run_yolov7_task(
            "aperturelab",
            args.exp_root / "data" / "aperturelab_sas" / "yolo" / "aperturelab.yaml",
            args.exp_root,
            epochs=args.epochs_aperturelab,
            batch_size=args.batch_size,
            img_size=args.img_size,
        )


if __name__ == "__main__":
    main()
