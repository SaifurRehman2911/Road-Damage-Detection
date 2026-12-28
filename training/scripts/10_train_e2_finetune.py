"""
10_train_e2_finetune.py
Phase 3 — Experiment E2 (Fine-tuning YOLOv12s on Pakistani Road Damage Train Split):
  - Starts from pretrained RDD2022 YOLOv12s weights (models/yolo12s_RDD2022_best.pt).
  - Builds a deterministic, background-balanced training manifest from the train split
    (100% of positive train images + bg_to_pos_ratio * background road frames) so the
    detector does not collapse on 95% empty background frames and trains cleanly on CPU.
  - Applies data augmentation ONLY on the training split (flip, HSV contrast,
    rotation, mosaic); val and test are completely untouched.
  - Fixes random seeds and runs 3 seeds (42, 123, 2025), reporting mean and spread.
  - Saves weights, training curves, configs, and per-seed summaries under results/runs/E2_yolo12s_seed<seed>/.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from utils_io import load_config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_pretrained_weights(project_root: Path, configured_path: str) -> Path:
    cfg_p = project_root / configured_path
    if cfg_p.exists():
        return cfg_p
    for pat in ("models/*.pt", "*.pt"):
        hits = [p for p in project_root.glob(pat) if p.is_file() and "yolo12n" not in p.name.lower()]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Pretrained RDD2022 weights not found at {cfg_p}")


def build_balanced_train_yaml(dataset_dir: Path, bg_ratio: float, seed: int) -> tuple[Path, dict]:
    """
    Creates a deterministic background-balanced train manifest strictly inside the
    train split (never touching val or test), preventing background collapse.
    """
    train_img_dir = dataset_dir / "images" / "train"
    train_lbl_dir = dataset_dir / "labels" / "train"
    pos_imgs = []
    bg_imgs = []
    for p in sorted(train_img_dir.glob("*.jpg")):
        lbl = train_lbl_dir / f"{p.stem}.txt"
        if lbl.exists() and lbl.stat().st_size > 0:
            pos_imgs.append(p.resolve())
        else:
            bg_imgs.append(p.resolve())

    rng = random.Random(seed)
    n_bg = min(len(bg_imgs), max(len(pos_imgs), int(round(len(pos_imgs) * bg_ratio))))
    sampled_bg = rng.sample(bg_imgs, n_bg) if n_bg > 0 else []
    selected = sorted(pos_imgs + sampled_bg)

    manifest = dataset_dir / f"train_balanced_seed{seed}.txt"
    manifest.write_text("\n".join(str(p).replace("\\", "/") for p in selected) + "\n", encoding="utf-8")

    seed_yaml = dataset_dir / f"data_seed{seed}.yaml"
    data_cfg = {
        "path": str(dataset_dir.resolve()).replace("\\", "/"),
        "train": manifest.name,
        "val": "images/val",
        "test": "images/test",
        "nc": 3,
        "names": {0: "pothole", 1: "severe_pothole", 2: "crack"},
    }
    with open(seed_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)

    info = {
        "total_train_pool": len(pos_imgs) + len(bg_imgs),
        "positive_train_images": len(pos_imgs),
        "sampled_background_images": len(sampled_bg),
        "balanced_train_images": len(selected),
    }
    return seed_yaml, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 E2: Fine-tune YOLOv12s on Pakistani road dataset (multi-seed).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--freeze", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    review_dir = project_root / cfg["paths"]["manual_review_dir"]
    if (review_dir / "REVIEW_PENDING.txt").exists():
        print("BLOCKED: Val & test verification is still pending (data/manual_review/REVIEW_PENDING.txt).")
        return 2

    t_cfg = cfg["training"]
    aug = t_cfg["augment"]
    seeds = args.seeds if args.seeds else cfg["project"]["seeds"]
    epochs = args.epochs if args.epochs is not None else t_cfg["epochs"]
    batch = args.batch if args.batch is not None else t_cfg["batch"]
    imgsz = args.imgsz if args.imgsz is not None else t_cfg["imgsz"]
    freeze = args.freeze if args.freeze is not None else int(t_cfg.get("freeze", 10))
    bg_ratio = float(t_cfg.get("bg_to_pos_ratio", 2.0))
    device = cfg["hardware"]["device"]
    workers = cfg["hardware"]["cpu_workers"]

    weights = find_pretrained_weights(project_root, cfg["paths"]["pretrained_model"])
    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    runs_dir = project_root / cfg["paths"]["results_dir"] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    seed_summaries = []
    for seed in seeds:
        seed_yaml, bal_info = build_balanced_train_yaml(dataset_dir, bg_ratio=bg_ratio, seed=seed)
        print(f"\n=== [E2 Fine-Tune] Seed {seed} | {bal_info} | epochs={epochs}, batch={batch}, imgsz={imgsz}, freeze={freeze} ===")
        seed_everything(seed)
        model = YOLO(str(weights))
        run_name = f"E2_yolo12s_seed{seed}"
        model.train(
            data=str(seed_yaml),
            epochs=epochs,
            patience=t_cfg["patience"],
            batch=batch,
            imgsz=imgsz,
            device=device,
            workers=workers,
            seed=seed,
            deterministic=True,
            freeze=freeze,
            lr0=t_cfg["lr0"],
            lrf=t_cfg["lrf"],
            weight_decay=t_cfg["weight_decay"],
            # Train-only augmentations (val & test untouched)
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
        best_metrics = {
            "seed": seed,
            "run_name": run_name,
            "best_weights": str(runs_dir / run_name / "weights" / "best.pt"),
            **bal_info,
        }
        if res_csv.exists():
            df = pd.read_csv(res_csv)
            df.columns = [c.strip() for c in df.columns]
            if "metrics/mAP50(B)" in df.columns and len(df) > 0:
                best_row = df.loc[df["metrics/mAP50(B)"].idxmax()]
                best_metrics.update(
                    {
                        "best_epoch": int(best_row["epoch"]),
                        "val_precision": round(float(best_row.get("metrics/precision(B)", 0.0)), 4),
                        "val_recall": round(float(best_row.get("metrics/recall(B)", 0.0)), 4),
                        "val_mAP50": round(float(best_row.get("metrics/mAP50(B)", 0.0)), 4),
                        "val_mAP50_95": round(float(best_row.get("metrics/mAP50-95(B)", 0.0)), 4),
                    }
                )
        seed_summaries.append(best_metrics)

    summary_df = pd.DataFrame(seed_summaries)
    summary_df.to_csv(runs_dir / "E2_multiseed_val_summary.csv", index=False)

    agg = {}
    for col in ("val_precision", "val_recall", "val_mAP50", "val_mAP50_95"):
        if col in summary_df.columns:
            agg[col] = {
                "mean": round(float(summary_df[col].mean()), 4),
                "std": round(float(summary_df[col].std(ddof=1)) if len(summary_df) > 1 else 0.0, 4),
            }
    with open(runs_dir / "E2_multiseed_val_aggregate.json", "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "per_seed": seed_summaries, "aggregate": agg}, f, indent=2)

    print("\n=== [E2 Fine-Tune] Multi-Seed Validation Summary ===")
    print(summary_df.to_string(index=False))
    print(f"Aggregate (mean +/- std): {json.dumps(agg, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
