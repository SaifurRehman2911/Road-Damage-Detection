"""
09_eval_e1_domain_gap.py
Phase 3 — Experiment E1 (Domain Gap Baseline):
Evaluates the ORIGINAL pretrained RDD2022 YOLOv12s model on the HUMAN-CORRECTED
Pakistani test set, mapping its RDD2022 predictions (D00/D10/D20 -> crack,
D40 -> pothole / severe_pothole via ANNOTATION_GUIDE.md rule).

Safety guard: Refuses to run if data/manual_review/REVIEW_PENDING.txt exists,
preventing circular evaluation on model-generated labels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils_io import load_config

# Reuse class mapping & metric helpers
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics_lib import compute_coco_and_prf_metrics, load_yolo_gt_dir

ID_TO_NAME = {0: "pothole", 1: "severe_pothole", 2: "crack"}


def map_rdd_box(rdd_cls_name: str, xc: float, yc: float, w: float, h: float, cfg: dict) -> int | None:
    norm = rdd_cls_name.strip().upper()
    if norm.startswith(("D00", "D10", "D20")) or "CRACK" in norm:
        return 2
    if norm.startswith("D40") or "POTHOLE" in norm:
        rule = cfg["severe_pothole_rule"]
        area = w * h
        if area >= rule["min_rel_area"] or w >= rule["min_rel_width"] or (yc >= rule["foreground_y_min"] and area >= rule["foreground_rel_area"]):
            return 1
        return 0
    return None


def find_pretrained_weights(project_root: Path, configured_path: str) -> Path:
    cfg_p = project_root / configured_path
    if cfg_p.exists():
        return cfg_p
    for pat in ("models/*.pt", "*.pt"):
        hits = [p for p in project_root.glob(pat) if p.is_file() and "yolo12n" not in p.name.lower()]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Pretrained RDD2022 weights not found at {cfg_p}")


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    review_dir = project_root / cfg["paths"]["manual_review_dir"]
    if (review_dir / "REVIEW_PENDING.txt").exists():
        print("BLOCKED: Human manual review of val & test labels is still pending (data/manual_review/REVIEW_PENDING.txt).")
        print("Do NOT run test evaluation until corrected labels are imported via scripts/08b_import_verified_labels.py.")
        return 2

    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    test_img_dir = dataset_dir / "images" / "test"
    test_lbl_dir = dataset_dir / "labels" / "test"
    out_dir = project_root / cfg["paths"]["results_dir"] / "phase4" / "E1_domain_gap"
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = find_pretrained_weights(project_root, cfg["paths"]["pretrained_model"])
    from ultralytics import YOLO
    model = YOLO(str(weights))

    test_images = sorted(test_img_dir.glob("*.jpg"))
    gt_by_img = load_yolo_gt_dir(test_img_dir, test_lbl_dir)

    print(f"[E1 Domain Gap] Running {weights.name} on {len(test_images)} human-verified Pakistani test images...")
    preds_by_img: dict[str, list[dict[str, Any]]] = {}
    batch_size = cfg["training"]["batch"]
    for i in range(0, len(test_images), batch_size):
        batch = test_images[i: i + batch_size]
        results = model.predict(
            source=[str(p) for p in batch],
            conf=0.001,  # low threshold for full PR curve / mAP50 / mAP50-95
            iou=0.60,
            imgsz=cfg["training"]["imgsz"],
            device=cfg["hardware"]["device"],
            verbose=False,
        )
        for p, res in zip(batch, results):
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for (xc, yc, w, h), cf, cid in zip(xywhn, confs, clss):
                    mapped = map_rdd_box(str(model.names.get(int(cid), "")), float(xc), float(yc), float(w), float(h), cfg)
                    if mapped is None:
                        continue
                    dets.append(
                        {
                            "cls_id": mapped,
                            "conf": float(cf),
                            "xc": float(xc),
                            "yc": float(yc),
                            "w": float(w),
                            "h": float(h),
                        }
                    )
            preds_by_img[p.stem] = dets

    metrics = compute_coco_and_prf_metrics(
        gt_by_img=gt_by_img,
        preds_by_img=preds_by_img,
        class_names=ID_TO_NAME,
        conf_eval=cfg["annotation"]["default_conf_threshold"],
    )

    with open(out_dir / "e1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(metrics["per_class"]).to_csv(out_dir / "e1_per_class_metrics.csv", index=False)

    print("\n=== Experiment E1 (Domain Gap: Original RDD2022 YOLOv12s -> Pakistani Test Set) ===")
    print(pd.DataFrame(metrics["per_class"]).to_string(index=False))
    print(f"Overall: {metrics['overall']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
