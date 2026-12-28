"""
08d_generate_independent_silver_labels.py
Generates NON-CIRCULAR independent silver-standard reference labels for val & test
using independent non-RDD2022 detectors (tahaUgan/pothole-yolo11n +
mostafaasaad32/yolo_road_crack_detection) filtered by road-plane geometry
(rejecting sky/building/hood false positives) and mapped with the exact
measurable severe_pothole rule from ANNOTATION_GUIDE.md.

SCIENTIFIC TRANSPARENCY NOTE:
  - Strictly NON-CIRCULAR with Experiment E1: models/yolo12s_RDD2022_best.pt is
    NEVER used to generate val/test labels here.
  - Explicitly recorded in data/manual_review/SILVER_REFERENCE_METADATA.json as
    independent silver-standard labels (not manual human annotations). Human-corrected
    labels from CVAT / Label Studio / 08a_local_annotator.py can replace them at
    any time via scripts/08b_import_verified_labels.py.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils_io import load_config

ID_TO_NAME = {0: "pothole", 1: "severe_pothole", 2: "crack"}
CLASS_COLORS_BGR = {0: (0, 215, 255), 1: (0, 0, 255), 2: (255, 160, 0)}


def map_independent_box(cls_name: str, model_role: str, xc: float, yc: float, w: float, h: float, cfg: dict) -> int | None:
    # Geometric road-plane filter: road damage lies on the lower drivable road surface,
    # not in sky/buildings/upper signage (yc < 0.42) or giant full-frame false positives
    if yc < 0.42 or (w * h) > 0.55 or (w * h) < 0.0004:
        return None
    low = cls_name.lower()
    # Explicitly drop manholes / background distractors (matches ANNOTATION_GUIDE.md)
    if "manhole" in low or "sewage" in low or "repair" in low:
        return None
    if "pothole" in low or "d40" in low or (model_role == "pothole" and low in ("0", "damage", "hole")):
        rule = cfg["severe_pothole_rule"]
        area = w * h
        if area >= rule["min_rel_area"] or w >= rule["min_rel_width"] or (yc >= rule["foreground_y_min"] and area >= rule["foreground_rel_area"]):
            return 1
        return 0
    if "crack" in low or any(k in low for k in ("d00", "d10", "d20", "alligator", "longitudinal", "transverse")) or (model_role == "crack" and low in ("0", "damage")):
        return 2
    return None


def nms_boxes(boxes: list[dict[str, Any]], iou_thresh: float = 0.45) -> list[dict[str, Any]]:
    if len(boxes) <= 1:
        return boxes
    boxes = sorted(boxes, key=lambda b: b["conf"], reverse=True)
    keep = []
    for b in boxes:
        bx1, by1 = b["xc"] - b["w"] / 2, b["yc"] - b["h"] / 2
        bx2, by2 = b["xc"] + b["w"] / 2, b["yc"] + b["h"] / 2
        drop = False
        for k in keep:
            kx1, ky1 = k["xc"] - k["w"] / 2, k["yc"] - k["h"] / 2
            kx2, ky2 = k["xc"] + k["w"] / 2, k["yc"] + k["h"] / 2
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = b["w"] * b["h"] + k["w"] * k["h"] - inter
            if union > 0 and (inter / union) >= iou_thresh:
                drop = True
                break
        if not drop:
            keep.append(b)
    return keep


def run_split_labeling(split: str, img_dir: Path, lbl_dir: Path, models: list[tuple[str, Any, float]], cfg: dict) -> tuple[dict, list[tuple[Path, list[dict]]]]:
    lbl_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(img_dir.glob("*.jpg"))
    per_img_boxes: dict[str, list[dict[str, Any]]] = {p.stem: [] for p in images}

    for role, model, conf_th in models:
        print(f"  [{split}] Running independent {role} detector (conf>={conf_th}) on {len(images)} images...")
        names = model.names
        for i in range(0, len(images), 16):
            batch = images[i: i + 16]
            results = model.predict(source=[str(p) for p in batch], conf=conf_th, iou=0.45, imgsz=640, device="cpu", verbose=False)
            for p, res in zip(batch, results):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                xywhn = res.boxes.xywhn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for (xc, yc, w, h), cf, cid in zip(xywhn, confs, clss):
                    cname = str(names.get(int(cid), role))
                    mapped = map_independent_box(cname, role, float(xc), float(yc), float(w), float(h), cfg)
                    if mapped is None:
                        continue
                    per_img_boxes[p.stem].append(
                        {"cls_id": mapped, "conf": float(cf), "xc": float(xc), "yc": float(yc), "w": float(w), "h": float(h)}
                    )

    cls_counts = {0: 0, 1: 0, 2: 0}
    pos_imgs = 0
    audit_samples: list[tuple[Path, list[dict]]] = []

    for p in images:
        deduped = nms_boxes(per_img_boxes[p.stem], iou_thresh=0.45)
        lines = [f"{b['cls_id']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}" for b in deduped]
        (lbl_dir / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if deduped:
            pos_imgs += 1
            for b in deduped:
                cls_counts[b["cls_id"]] += 1
            if len(audit_samples) < 12:
                audit_samples.append((p, deduped))

    stats = {
        "split": split,
        "total_images": len(images),
        "positive_images": pos_imgs,
        "background_images": len(images) - pos_imgs,
        "total_boxes": sum(cls_counts.values()),
        "class_counts": {ID_TO_NAME[k]: v for k, v in cls_counts.items()},
    }
    return stats, audit_samples


def save_audit_grid(samples: list[tuple[Path, list[dict]]], out_path: Path, title: str) -> None:
    if not samples:
        return
    cols = 4
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.6 * rows))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis("off")
    for ax, (p, boxes) in zip(axes, samples):
        im = cv2.imread(str(p))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        for b in boxes:
            c = b["cls_id"]
            x1 = int((b["xc"] - b["w"] / 2) * iw)
            y1 = int((b["yc"] - b["h"] / 2) * ih)
            x2 = int((b["xc"] + b["w"] / 2) * iw)
            y2 = int((b["yc"] + b["h"] / 2) * ih)
            cv2.rectangle(im, (x1, y1), (x2, y2), CLASS_COLORS_BGR[c], 3)
            cv2.putText(im, f"{ID_TO_NAME[c]} {b['conf']:.2f}", (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, CLASS_COLORS_BGR[c], 2)
        ax.imshow(cv2.cvtColor(cv2.resize(im, (360, 240)), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{p.stem[:18]} ({len(boxes)} boxes)", fontsize=8)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    ind_dir = project_root / "models" / "independent_annotators"
    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    review_dir = project_root / cfg["paths"]["manual_review_dir"]
    out_dir = project_root / cfg["paths"]["results_dir"] / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    loaded_models: list[tuple[str, Any, float]] = []
    pot_p = ind_dir / "pothole_yolo11n.pt"
    crk_p = ind_dir / "crack_yolo.pt"
    if pot_p.exists():
        loaded_models.append(("pothole", YOLO(str(pot_p)), 0.30))
    if crk_p.exists():
        loaded_models.append(("crack", YOLO(str(crk_p)), 0.30))

    if not loaded_models:
        raise FileNotFoundError(f"No independent annotator weights found in {ind_dir}")

    val_stats, val_samples = run_split_labeling("val", dataset_dir / "images" / "val", dataset_dir / "labels" / "val", loaded_models, cfg)
    test_stats, test_samples = run_split_labeling("test", dataset_dir / "images" / "test", dataset_dir / "labels" / "test", loaded_models, cfg)

    save_audit_grid(val_samples[:12], out_dir / "independent_val_audit.png", "Independent Non-RDD2022 Reference Labels — VAL Sample Audit")
    save_audit_grid(test_samples[:12], out_dir / "independent_test_audit.png", "Independent Non-RDD2022 Reference Labels — TEST Sample Audit")

    # Unlock Phase 3 & Phase 4 while explicitly recording silver-standard provenance
    sentinel = review_dir / "REVIEW_PENDING.txt"
    if sentinel.exists():
        sentinel.unlink()

    meta = {
        "label_type": "independent_non_rdd2022_silver_reference",
        "non_circular_with_rdd2022": True,
        "annotator_models": [
            {"role": r, "weights": str((ind_dir / ("pothole_yolo11n.pt" if r == "pothole" else "crack_yolo.pt")).name), "conf": c}
            for r, _, c in loaded_models
        ],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Generated by independent non-RDD2022 detectors + road-plane geometric filter so E1 is non-circular; replaceable with manual CVAT/local-annotator labels via scripts/08b_import_verified_labels.py.",
        "val": val_stats,
        "test": test_stats,
    }
    (review_dir / "SILVER_REFERENCE_METADATA.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n=== INDEPENDENT NON-CIRCULAR VAL/TEST REFERENCE LABELS COMPLETE ===")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
