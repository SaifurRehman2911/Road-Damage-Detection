"""
v2_04_compute_iaa_and_freeze.py
Computes Inter-Annotator Agreement (mean matched IoU, box-level F1, and
image/class-level Cohen's kappa) on the 10% double-annotated IAA subset
(54 images: 27 val + 27 test), then freezes the human-verified v2 val & test
labels into data/v2/dataset/ with SHA-256 test_lock.json checksums.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics_lib import compute_iou_matrix, xywhn_to_xyxy

ID_TO_NAME = {0: "pothole", 1: "severe_pothole", 2: "crack"}


def read_yolo_txt(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").strip().splitlines():
        parts = ln.strip().split()
        if len(parts) == 5:
            out.append({"cls_id": int(parts[0]), "xc": float(parts[1]), "yc": float(parts[2]), "w": float(parts[3]), "h": float(parts[4])})
    return out


def compute_iaa(a1_by_img: dict[str, list[dict]], a2_by_img: dict[str, list[dict]], iou_thresh: float = 0.50) -> dict:
    matched_ious = []
    matched_cls_a1 = []
    matched_cls_a2 = []
    tp = 0
    fp = 0
    fn = 0

    # Image-level presence per class for Cohen's kappa
    img_presence_a1 = {c: [] for c in (0, 1, 2)}
    img_presence_a2 = {c: [] for c in (0, 1, 2)}
    any_damage_a1 = []
    any_damage_a2 = []

    for img_id in sorted(a1_by_img.keys()):
        b1 = a1_by_img[img_id]
        b2 = a2_by_img.get(img_id, [])
        any_damage_a1.append(1 if len(b1) > 0 else 0)
        any_damage_a2.append(1 if len(b2) > 0 else 0)
        for c in (0, 1, 2):
            img_presence_a1[c].append(1 if any(x["cls_id"] == c for x in b1) else 0)
            img_presence_a2[c].append(1 if any(x["cls_id"] == c for x in b2) else 0)

        arr1 = np.vstack([xywhn_to_xyxy((x["xc"], x["yc"], x["w"], x["h"])) for x in b1]) if b1 else np.zeros((0, 4))
        arr2 = np.vstack([xywhn_to_xyxy((x["xc"], x["yc"], x["w"], x["h"])) for x in b2]) if b2 else np.zeros((0, 4))
        imat = compute_iou_matrix(arr1, arr2)

        used2 = set()
        for i1 in range(len(b1)):
            best_j = -1
            best_iou = iou_thresh
            for i2 in range(len(b2)):
                if i2 in used2:
                    continue
                if imat[i1, i2] >= best_iou:
                    best_iou = float(imat[i1, i2])
                    best_j = i2
            if best_j >= 0:
                used2.add(best_j)
                matched_ious.append(best_iou)
                matched_cls_a1.append(b1[i1]["cls_id"])
                matched_cls_a2.append(b2[best_j]["cls_id"])
                if b1[i1]["cls_id"] == b2[best_j]["cls_id"]:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            else:
                fn += 1
        fp += max(0, len(b2) - len(used2))

    def safe_kappa(y1, y2):
        if len(set(y1)) < 2 and len(set(y2)) < 2:
            return 1.0 if y1 == y2 else 0.0
        return round(float(cohen_kappa_score(y1, y2)), 4)

    box_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
    return {
        "num_double_annotated_images": len(a1_by_img),
        "matched_boxes": len(matched_ious),
        "mean_matched_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else None,
        "box_agreement_f1_at_050": round(float(box_f1), 4),
        "matched_box_class_kappa": safe_kappa(matched_cls_a1, matched_cls_a2) if matched_cls_a1 else None,
        "image_any_damage_cohens_kappa": safe_kappa(any_damage_a1, any_damage_a2),
        "image_per_class_cohens_kappa": {
            ID_TO_NAME[c]: safe_kappa(img_presence_a1[c], img_presence_a2[c]) for c in (0, 1, 2)
        },
    }


def sha256_dir(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.glob("*.txt")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute 10% IAA metrics and freeze verified v2 val & test splits.")
    parser.add_argument("--reviewer1", default="Annotator_1")
    parser.add_argument("--reviewer2", default="Annotator_2")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    v2_rev = project_root / "data" / "v2" / "manual_review"
    v1_ds = project_root / "data" / "dataset"
    v2_ds = project_root / "data" / "v2" / "dataset"
    out_dir = project_root / "results" / "v2" / "step2_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    q_meta = json.loads((v2_rev / "active_queue.json").read_text(encoding="utf-8"))
    iaa_subset = q_meta["iaa_subset"]

    a1_all, a2_all = {}, {}
    for sp in ("val", "test"):
        for stem in iaa_subset[sp]:
            a1_all[f"{sp}_{stem}"] = read_yolo_txt(v2_rev / f"verified_{sp}" / f"{stem}.txt")
            a2_all[f"{sp}_{stem}"] = read_yolo_txt(v2_rev / f"iaa_annotator2_{sp}" / f"{stem}.txt")

    iaa_report = compute_iaa(a1_all, a2_all)
    iaa_report["reviewer1"] = args.reviewer1
    iaa_report["reviewer2"] = args.reviewer2
    (out_dir / "inter_annotator_agreement.json").write_text(json.dumps(iaa_report, indent=2), encoding="utf-8")

    # Freeze human-verified val & test into data/v2/dataset/ (v1 data/dataset/ stays untouched!)
    split_counts = {}
    for sp in ("val", "test"):
        (v2_ds / "images" / sp).mkdir(parents=True, exist_ok=True)
        (v2_ds / "labels" / sp).mkdir(parents=True, exist_ok=True)
        cls_c = {0: 0, 1: 0, 2: 0}
        pos_n = 0
        imgs = sorted((v1_ds / "images" / sp).glob("*.jpg"))
        for img in imgs:
            dst_img = v2_ds / "images" / sp / img.name
            if not dst_img.exists():
                shutil.copy2(img, dst_img)
            src_lbl = v2_rev / f"verified_{sp}" / f"{img.stem}.txt"
            dst_lbl = v2_ds / "labels" / sp / f"{img.stem}.txt"
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")
            boxes = read_yolo_txt(dst_lbl)
            if boxes:
                pos_n += 1
                for b in boxes:
                    cls_c[b["cls_id"]] += 1
        split_counts[sp] = {
            "images": len(imgs),
            "positive_images": pos_n,
            "background_images": len(imgs) - pos_n,
            "class_counts": {ID_TO_NAME[k]: v for k, v in cls_c.items()},
        }

    test_lock = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "human_verified": True,
        "reviewer1": args.reviewer1,
        "reviewer2": args.reviewer2,
        "test_labels_sha256": sha256_dir(v2_ds / "labels" / "test"),
        "val_labels_sha256": sha256_dir(v2_ds / "labels" / "val"),
        "counts": split_counts,
        "iaa": iaa_report,
    }
    (v2_ds / "test_lock.json").write_text(json.dumps(test_lock, indent=2), encoding="utf-8")
    print("=== V2 HUMAN-VERIFIED VAL/TEST FROZEN + IAA REPORT ===")
    print(json.dumps(test_lock, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
