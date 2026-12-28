"""
v2_03_active_learning_queue.py
Builds the Active-Learning Human Review Priority Queue for val (268) and test (267),
plus a deterministic 10% stratified Double-Annotation (IAA) subset (54 images: 27 val + 27 test).

Priority tiers (so humans label the most informative / uncertain / error-prone images FIRST):
  Tier 1 (CRITICAL — Disagreement / Pre-filled detections):
      Images where RDD2022 or independent silver detectors fired >= 0.25 (including all
      41 val and 31 test silver-positive frames where Step 1 found ~56% mirror/shoulder FPs).
  Tier 2 (ACTIVE LEARNING — High Uncertainty):
      Images where max detection confidence falls in the uncertain band [0.08, 0.25) —
      highest marginal information gain per human review!
  Tier 3 (FAST VERIFICATION — Clean / Background):
      Remaining confident background road frames (quick Spacebar advance).

Also pre-populates data/v2/manual_review/verified_{val,test}/ with cleaned candidate
drafts (filtering out upper-horizon yc < 0.42 & extreme corner-edge mirror boxes)
WITHOUT modifying v1's data/dataset/labels/{val,test}/.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_io import load_config
from eval_metrics_lib import load_yolo_gt_dir

ID_TO_NAME = {0: "pothole", 1: "severe_pothole", 2: "crack"}


def map_rdd_box(rdd_cls_name: str, xc: float, yc: float, w: float, h: float, cfg: dict) -> int | None:
    if yc < 0.42:
        return None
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


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    v2_rev_dir = project_root / "data" / "v2" / "manual_review"
    out_dir = project_root / "results" / "v2" / "step2_data"
    v2_rev_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources_df = pd.read_csv(project_root / cfg["paths"]["sources_csv"])
    meta_by_id = sources_df[sources_df["status"] == "usable"].set_index("image_id").to_dict(orient="index")
    cabin_csv = project_root / "results" / "v2" / "step1_diagnosis" / "cabin_nondashcam_candidates.csv"
    cabin_ids = set(pd.read_csv(cabin_csv)["image_id"].tolist()) if cabin_csv.exists() else set()

    from ultralytics import YOLO
    rdd_model = YOLO(str(project_root / cfg["paths"]["pretrained_model"]))
    e2_s42_model = YOLO(str(project_root / "results" / "runs" / "E2_yolo12s_seed42" / "weights" / "best.pt"))

    queue_rows = []
    iaa_subset: dict[str, list[str]] = {"val": [], "test": []}
    rng = random.Random(42)

    for sp in ("val", "test"):
        img_dir = dataset_dir / "images" / sp
        lbl_dir = dataset_dir / "labels" / sp
        verified_dir = v2_rev_dir / f"verified_{sp}"
        verified_dir.mkdir(parents=True, exist_ok=True)

        gt_silver = load_yolo_gt_dir(img_dir, lbl_dir)
        img_paths = sorted(img_dir.glob("*.jpg"))
        print(f"[ActiveQueue] Computing active-learning uncertainty scores on {sp} ({len(img_paths)} images)...")

        # Run low-threshold inference with E1 (RDD2022) and E2 (v1 seed42) to find uncertain / disagreeing frames
        max_conf_e1: dict[str, float] = {}
        max_conf_e2: dict[str, float] = {}
        e2_draft_boxes: dict[str, list[dict[str, Any]]] = {}

        for i in range(0, len(img_paths), 16):
            batch = img_paths[i: i + 16]
            r1 = rdd_model.predict(source=[str(p) for p in batch], conf=0.05, iou=0.5, imgsz=416, device="cpu", verbose=False)
            r2 = e2_s42_model.predict(source=[str(p) for p in batch], conf=0.05, iou=0.5, imgsz=416, device="cpu", verbose=False)
            for p, res1, res2 in zip(batch, r1, r2):
                c1 = float(res1.boxes.conf.max()) if (res1.boxes is not None and len(res1.boxes) > 0) else 0.0
                c2 = float(res2.boxes.conf.max()) if (res2.boxes is not None and len(res2.boxes) > 0) else 0.0
                max_conf_e1[p.stem] = c1
                max_conf_e2[p.stem] = c2
                dboxes = []
                if res2.boxes is not None and len(res2.boxes) > 0:
                    xywhn = res2.boxes.xywhn.cpu().numpy()
                    confs = res2.boxes.conf.cpu().numpy()
                    clss = res2.boxes.cls.cpu().numpy().astype(int)
                    for (xc, yc, w, h), cf, cid in zip(xywhn, confs, clss):
                        if cf >= 0.20 and yc >= 0.42 and cid in ID_TO_NAME:
                            dboxes.append({"cls_id": int(cid), "xc": float(xc), "yc": float(yc), "w": float(w), "h": float(h)})
                e2_draft_boxes[p.stem] = dboxes

        sp_rows = []
        for p in img_paths:
            stem = p.stem
            silver_boxes = gt_silver.get(stem, [])
            c1 = max_conf_e1.get(stem, 0.0)
            c2 = max_conf_e2.get(stem, 0.0)
            max_c = max(c1, c2)

            # Active-learning uncertainty score: highest near decision boundary (0.15-0.30) or model disagreement
            disagreement = abs(c1 - c2)
            boundary_unc = max(0.0, 1.0 - abs(max_c - 0.22) / 0.22) if max_c >= 0.05 else 0.0
            has_silver = len(silver_boxes) > 0
            is_cabin = stem in cabin_ids

            if has_silver or max_c >= 0.25:
                tier = 1
                tier_label = "T1_DETECTED_OR_SILVER"
            elif max_c >= 0.08 or is_cabin:
                tier = 2
                tier_label = "T2_ACTIVE_UNCERTAIN"
            else:
                tier = 3
                tier_label = "T3_FAST_BG_CHECK"

            priority_score = (3.0 if tier == 1 else (2.0 if tier == 2 else 1.0)) + 0.5 * boundary_unc + 0.5 * disagreement + (0.4 if has_silver else 0.0)

            # Seed verified draft ONLY if not already edited by human
            dst_txt = verified_dir / f"{stem}.txt"
            if not dst_txt.exists():
                # Keep silver boxes that are clearly on road plane (yc in [0.45, 0.92]) as first draft
                draft = [b for b in silver_boxes if 0.45 <= b["yc"] <= 0.92]
                if not draft and e2_draft_boxes.get(stem):
                    draft = e2_draft_boxes[stem]
                lines = [f"{b['cls_id']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}" for b in draft]
                dst_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            m = meta_by_id.get(stem, {})
            sp_rows.append(
                {
                    "split": sp,
                    "priority_tier": tier,
                    "tier_label": tier_label,
                    "priority_score": round(priority_score, 4),
                    "image_id": stem,
                    "image_rel_path": f"data/dataset/images/{sp}/{stem}.jpg",
                    "city": m.get("city", ""),
                    "video_id": m.get("video_id", ""),
                    "cabin_warning": is_cabin,
                    "v1_silver_boxes": len(silver_boxes),
                    "e1_max_conf": round(c1, 4),
                    "e2_max_conf": round(c2, 4),
                }
            )

        # Sort split by priority_tier ASC, priority_score DESC
        sp_rows.sort(key=lambda r: (r["priority_tier"], -r["priority_score"]))
        queue_rows.extend(sp_rows)

        # Pick deterministic 10% stratified IAA subset (27 val + 27 test = 54 images: ~50% T1/T2 + ~50% T3)
        t12 = [r["image_id"] for r in sp_rows if r["priority_tier"] in (1, 2)]
        t3 = [r["image_id"] for r in sp_rows if r["priority_tier"] == 3]
        n_iaa = max(1, int(round(len(sp_rows) * 0.10)))
        n_pos_iaa = min(len(t12), max(1, n_iaa // 2 + 2))
        n_bg_iaa = min(len(t3), n_iaa - n_pos_iaa)
        picked = rng.sample(t12, n_pos_iaa) + rng.sample(t3, n_bg_iaa)
        iaa_subset[sp] = picked

        # Seed empty annotator-2 IAA dir (blinded second pass!)
        iaa_dir = v2_rev_dir / f"iaa_annotator2_{sp}"
        iaa_dir.mkdir(parents=True, exist_ok=True)
        for stem in picked:
            p2 = iaa_dir / f"{stem}.txt"
            if not p2.exists():
                p2.write_text("", encoding="utf-8")

    q_df = pd.DataFrame(queue_rows)
    q_df.to_csv(out_dir / "HUMAN_REVIEW_QUEUE.csv", index=False)

    queue_meta = {
        "order": {
            "val": q_df[q_df["split"] == "val"]["image_id"].tolist(),
            "test": q_df[q_df["split"] == "test"]["image_id"].tolist(),
        },
        "tiers": {
            sp: {
                r["image_id"]: {
                    "tier": int(r["priority_tier"]),
                    "tier_label": r["tier_label"],
                    "city": r["city"],
                    "cabin_warning": bool(r["cabin_warning"]),
                    "e1_conf": float(r["e1_max_conf"]),
                    "e2_conf": float(r["e2_max_conf"]),
                }
                for _, r in q_df[q_df["split"] == sp].iterrows()
            }
            for sp in ("val", "test")
        },
        "iaa_subset": iaa_subset,
    }
    (v2_rev_dir / "active_queue.json").write_text(json.dumps(queue_meta, indent=2), encoding="utf-8")

    summary = {
        "val_tiers": q_df[q_df["split"] == "val"]["tier_label"].value_counts().to_dict(),
        "test_tiers": q_df[q_df["split"] == "test"]["tier_label"].value_counts().to_dict(),
        "iaa_10pct_counts": {k: len(v) for k, v in iaa_subset.items()},
    }
    (out_dir / "active_learning_queue_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ACTIVE-LEARNING HUMAN REVIEW QUEUE READY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
