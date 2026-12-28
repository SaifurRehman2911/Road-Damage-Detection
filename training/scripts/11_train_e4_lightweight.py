"""
11_train_e4_lightweight.py
Phase 3 — Optional Experiment E4 (Lighter Variant Comparison: yolo12n):
Trains a lightweight YOLOv12-nano (`yolo12n`) on the exact same balanced
Pakistani dataset split and seed as E2 so accuracy vs. size/GFLOPs/latency
trade-offs can be measured fairly. Run only after E1 and E2 are complete.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from utils_io import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 E4: Lightweight YOLOv12n comparison.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    review_dir = project_root / cfg["paths"]["manual_review_dir"]
    if (review_dir / "REVIEW_PENDING.txt").exists():
        print("BLOCKED: Complete val/test label verification and E1/E2 before running E4.")
        return 2

    t_cfg = cfg["training"]
    aug = t_cfg["augment"]
    epochs = args.epochs if args.epochs is not None else t_cfg["epochs"]
    batch = args.batch if args.batch is not None else t_cfg["batch"]
    imgsz = args.imgsz if args.imgsz is not None else t_cfg["imgsz"]
    device = cfg["hardware"]["device"]
    workers = cfg["hardware"]["cpu_workers"]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    seed_yaml = dataset_dir / f"data_seed{args.seed}.yaml"
    data_yaml = seed_yaml if seed_yaml.exists() else (dataset_dir / "data.yaml")
    runs_dir = project_root / cfg["paths"]["results_dir"] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    local_nano = project_root / "models" / "yolo12n.pt"
    model_src = str(local_nano) if local_nano.exists() else t_cfg["lightweight_model"]
    print(f"[E4 Lightweight] Training {model_src} on {data_yaml.name} (seed={args.seed}, epochs={epochs}, batch={batch}, imgsz={imgsz})...")
    model = YOLO(model_src)
    run_name = f"E4_yolo12n_seed{args.seed}"
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=t_cfg["patience"],
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        seed=args.seed,
        deterministic=True,
        freeze=int(t_cfg.get("freeze", 10)),
        lr0=t_cfg["lr0"],
        lrf=t_cfg["lrf"],
        weight_decay=t_cfg["weight_decay"],
        fliplr=aug["fliplr"],
        flipud=aug["flipud"],
        degrees=aug["degrees"],
        hsv_h=aug["hsv_h"],
        hsv_s=aug["hsv_s"],
        hsv_v=aug["hsv_v"],
        mosaic=aug["mosaic"],
        mixup=aug["mixup"],
        scale=aug["scale"],
        translate=aug["translate"],
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        plots=True,
        save=True,
        cache=False,
    )

    res_csv = runs_dir / run_name / "results.csv"
    if res_csv.exists():
        df = pd.read_csv(res_csv)
        df.columns = [c.strip() for c in df.columns]
        best = df.loc[df["metrics/mAP50(B)"].idxmax()].to_dict()
        (runs_dir / "E4_val_best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        print(f"[E4 Lightweight] Best val mAP50: {best.get('metrics/mAP50(B)'):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
