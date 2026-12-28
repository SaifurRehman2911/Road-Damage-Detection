"""
v2_01_diagnose_v1.py
STEP 1 — DIAGNOSE v1 BEFORE CHANGING ANYTHING.
Strictly non-destructive (reads v1 artifacts only; writes to results/v2/step1_diagnosis/).
Test set is NEVER used for tuning or error-driven hyperparameter choices — only audited
for label quality / provenance / box-size statistics as required in Step 1.1–1.3.

Produces:
  1. 200-image stratified label-quality audit pack (120 train + 80 test) with contact sheets
     and audit CSV (audit_200_manifest.csv) + provenance verification.
  2. Class mapping & severe_pothole rule consistency audit (box-area/width/yc distributions).
  3. Data problems report: per-class counts, imbalance ratios, COCO small/medium/large
     box-size distribution, cross-split sequence & pHash leakage check, image quality,
     and automated non-dashcam / cabin-interior frame detection.
  4. Full error breakdown STRICTLY ON VAL (E1 zero-shot vs E2 3-seed mean +/- std):
     per-class AP, Precision-Recall curves, confusion matrix, recall/precision across
     confidence thresholds [0.01..0.50], FP vs FN breakdown, and per-condition slice
     failures (dusk/glare/wet/dusty/shadow/far-distance/small-object).
  5. Metric verification check: side-by-side comparison of eval_metrics_lib.py vs
     Ultralytics native model.val() on the exact same val split & checkpoint.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_io import load_config
from eval_metrics_lib import (
    compute_ap_101,
    compute_coco_and_prf_metrics,
    compute_iou_matrix,
    load_yolo_gt_dir,
    xywhn_to_xyxy,
)

ID_TO_NAME = {0: "pothole", 1: "severe_pothole", 2: "crack"}
CLASS_COLORS_BGR = {0: (0, 215, 255), 1: (0, 0, 255), 2: (255, 160, 0)}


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


def detect_cabin_or_nondashcam(bgr: np.ndarray) -> tuple[bool, dict[str, float]]:
    """
    Detects interior passenger-cabin / non-dashcam frames (heavy dark seat/pillar occlusions
    covering left/right/upper borders or abnormally dark lower-corner cabin framing).
    """
    small = cv2.resize(bgr, (256, 192), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    left_strip = gray[:, : int(w * 0.22)]
    right_strip = gray[:, int(w * 0.78):]
    top_strip = gray[: int(h * 0.18), :]
    center_road = gray[int(h * 0.55):, int(w * 0.25): int(w * 0.75)]

    dark_left = float(np.mean(left_strip < 38))
    dark_right = float(np.mean(right_strip < 38))
    dark_top = float(np.mean(top_strip < 35))
    bright_center = float(np.mean(center_road > 65))

    # Cabin-framed shots typically have very dark pillar/seat borders on sides/top around a bright windshield
    is_cabin = (dark_left > 0.48 or dark_right > 0.48 or (dark_top > 0.55 and bright_center > 0.50))
    return is_cabin, {
        "dark_left": round(dark_left, 3),
        "dark_right": round(dark_right, 3),
        "dark_top": round(dark_top, 3),
    }


def compute_pr_curve_for_class(
    gt_by_img: dict[str, list[dict[str, Any]]],
    preds_by_img: dict[str, list[dict[str, Any]]],
    cls_id: int,
    iou_thresh: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, float]:
    gt_cls: dict[str, np.ndarray] = {}
    matched: dict[str, np.ndarray] = {}
    total_gt = 0
    for img_id, boxes in gt_by_img.items():
        c_boxes = [xywhn_to_xyxy((b["xc"], b["yc"], b["w"], b["h"])) for b in boxes if b["cls_id"] == cls_id]
        if c_boxes:
            arr = np.vstack(c_boxes)
            gt_cls[img_id] = arr
            matched[img_id] = np.zeros(len(arr), dtype=bool)
            total_gt += len(arr)
    if total_gt == 0:
        return np.array([]), np.array([]), float("nan")

    all_preds = []
    for img_id, dets in preds_by_img.items():
        for d in dets:
            if d["cls_id"] == cls_id:
                all_preds.append((d["conf"], img_id, xywhn_to_xyxy((d["xc"], d["yc"], d["w"], d["h"]))))
    if not all_preds:
        return np.array([0.0]), np.array([0.0]), 0.0

    all_preds.sort(key=lambda x: x[0], reverse=True)
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)
    for i, (_, img_id, pbox) in enumerate(all_preds):
        if img_id not in gt_cls:
            fp[i] = 1.0
            continue
        ious = compute_iou_matrix(pbox[None, :], gt_cls[img_id])[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thresh and not matched[img_id][best_j]:
            tp[i] = 1.0
            matched[img_id][best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    ap50 = compute_ap_101(recalls, precisions)
    return recalls, precisions, ap50


def render_contact_sheet(
    items: list[tuple[Path, list[dict[str, Any]], str]],
    out_path: Path,
    title: str,
    max_tiles: int = 16,
) -> None:
    sel = items[:max_tiles]
    if not sel:
        return
    cols = 4
    rows = (len(sel) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.4 * rows))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis("off")
    for ax, (img_p, boxes, label) in zip(axes, sel):
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        for b in boxes:
            c = b["cls_id"]
            x1 = int((b["xc"] - b["w"] / 2) * iw)
            y1 = int((b["yc"] - b["h"] / 2) * ih)
            x2 = int((b["xc"] + b["w"] / 2) * iw)
            y2 = int((b["yc"] + b["h"] / 2) * ih)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), CLASS_COLORS_BGR[c], 3)
            cv2.putText(bgr, ID_TO_NAME[c], (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, CLASS_COLORS_BGR[c], 2)
        ax.imshow(cv2.cvtColor(cv2.resize(bgr, (360, 240)), cv2.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=8)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def predict_model(model, img_paths: list[Path], imgsz: int, is_rdd_zeroshot: bool = False, cfg: dict | None = None) -> dict[str, list[dict[str, Any]]]:
    preds: dict[str, list[dict[str, Any]]] = {}
    for i in range(0, len(img_paths), 12):
        batch = img_paths[i: i + 12]
        results = model.predict(source=[str(p) for p in batch], conf=0.001, iou=0.60, imgsz=imgsz, device="cpu", verbose=False)
        for p, res in zip(batch, results):
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for (xc, yc, w, h), cf, cid in zip(xywhn, confs, clss):
                    if is_rdd_zeroshot:
                        assert cfg is not None
                        mapped = map_rdd_box(str(model.names.get(int(cid), "")), float(xc), float(yc), float(w), float(h), cfg)
                        if mapped is None:
                            continue
                        target_c = mapped
                    else:
                        if int(cid) not in ID_TO_NAME:
                            continue
                        target_c = int(cid)
                    dets.append({"cls_id": target_c, "conf": float(cf), "xc": float(xc), "yc": float(yc), "w": float(w), "h": float(h)})
            preds[p.stem] = dets
    return preds


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    out_dir = project_root / "results" / "v2" / "step1_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    sources_df = pd.read_csv(project_root / cfg["paths"]["sources_csv"])
    usable_df = sources_df[sources_df["status"] == "usable"].copy()
    meta_by_id = usable_df.set_index("image_id").to_dict(orient="index")

    print("=== [STEP 1.1–1.3] Auditing Labels, Class Mapping, Box Sizes, Leakage & Non-Dashcam Frames ===")

    gt_splits = {}
    split_box_records = []
    cabin_flags = []
    rule_inconsistencies = []

    for sp in ("train", "val", "test"):
        img_dir = dataset_dir / "images" / sp
        lbl_dir = dataset_dir / "labels" / sp
        gt = load_yolo_gt_dir(img_dir, lbl_dir)
        gt_splits[sp] = gt

        for img_id, boxes in gt.items():
            img_p = img_dir / f"{img_id}.jpg"
            m = meta_by_id.get(img_id, {})
            iw = int(m.get("orig_width") or 1280)
            ih = int(m.get("orig_height") or 720)

            # Check cabin / non-dashcam framing
            bgr = cv2.imread(str(img_p))
            if bgr is not None:
                is_cab, cab_m = detect_cabin_or_nondashcam(bgr)
                if is_cab:
                    cabin_flags.append({"split": sp, "image_id": img_id, "city": m.get("city", ""), "video_id": m.get("video_id", ""), **cab_m})

            for b in boxes:
                rel_area = b["w"] * b["h"]
                # COCO pixel area at 640x640 and native resolution
                px_area_640 = (b["w"] * 640.0) * (b["h"] * 640.0)
                px_area_416 = (b["w"] * 416.0) * (b["h"] * 416.0)
                coco_bin_416 = "small(<32^2)" if px_area_416 < 1024 else ("medium(32^2-96^2)" if px_area_416 < 9216 else "large(>96^2)")
                coco_bin_640 = "small(<32^2)" if px_area_640 < 1024 else ("medium(32^2-96^2)" if px_area_640 < 9216 else "large(>96^2)")

                # Verify severe_pothole rule consistency
                if b["cls_id"] in (0, 1):
                    rule = cfg["severe_pothole_rule"]
                    should_be_severe = (
                        rel_area >= rule["min_rel_area"]
                        or b["w"] >= rule["min_rel_width"]
                        or (b["yc"] >= rule["foreground_y_min"] and rel_area >= rule["foreground_rel_area"])
                    )
                    expected_cid = 1 if should_be_severe else 0
                    if expected_cid != b["cls_id"]:
                        rule_inconsistencies.append({"split": sp, "image_id": img_id, "actual": b["cls_id"], "expected": expected_cid, "area": rel_area})

                split_box_records.append(
                    {
                        "split": sp,
                        "image_id": img_id,
                        "cls_id": b["cls_id"],
                        "cls_name": ID_TO_NAME[b["cls_id"]],
                        "xc": b["xc"],
                        "yc": b["yc"],
                        "w": b["w"],
                        "h": b["h"],
                        "rel_area": rel_area,
                        "px_area_416": px_area_416,
                        "px_area_640": px_area_640,
                        "coco_bin_416": coco_bin_416,
                        "coco_bin_640": coco_bin_640,
                        "distance_zone": "far(yc<0.65)" if b["yc"] < 0.65 else "near(yc>=0.65)",
                    }
                )

    box_df = pd.DataFrame(split_box_records)
    box_df.to_csv(out_dir / "all_boxes_audit.csv", index=False)
    cabin_df = pd.DataFrame(cabin_flags)
    cabin_df.to_csv(out_dir / "cabin_nondashcam_candidates.csv", index=False)

    # 1. Build 200-image stratified label-quality audit pack (120 train + 80 test)
    rng = random.Random(42)
    audit_rows = []
    train_pos = [(dataset_dir / "images/train" / f"{k}.jpg", v, f"TRAIN POS | {k[:14]} ({len(v)}b)") for k, v in gt_splits["train"].items() if len(v) > 0]
    train_bg = [(dataset_dir / "images/train" / f"{k}.jpg", v, f"TRAIN BG | {k[:14]} ({meta_by_id.get(k,{}).get('city','')})") for k, v in gt_splits["train"].items() if len(v) == 0]
    test_pos = [(dataset_dir / "images/test" / f"{k}.jpg", v, f"TEST POS | {k[:14]} ({len(v)}b)") for k, v in gt_splits["test"].items() if len(v) > 0]
    test_bg = [(dataset_dir / "images/test" / f"{k}.jpg", v, f"TEST BG | {k[:14]} ({meta_by_id.get(k,{}).get('city','')})") for k, v in gt_splits["test"].items() if len(v) == 0]

    # Sample 120 train (all 59 pos + 61 random bg) and 80 test (all 31 pos + 49 random bg) = 200 images
    samp_tr_pos = rng.sample(train_pos, min(59, len(train_pos)))
    samp_tr_bg = rng.sample(train_bg, min(120 - len(samp_tr_pos), len(train_bg)))
    samp_te_pos = rng.sample(test_pos, min(31, len(test_pos)))
    samp_te_bg = rng.sample(test_bg, min(80 - len(samp_te_pos), len(test_bg)))

    for sp_tag, bucket_tag, lst in [
        ("train", "positive", samp_tr_pos),
        ("train", "background", samp_tr_bg),
        ("test", "positive", samp_te_pos),
        ("test", "background", samp_te_bg),
    ]:
        for img_p, boxes, _ in lst:
            m = meta_by_id.get(img_p.stem, {})
            audit_rows.append(
                {
                    "split": sp_tag,
                    "label_bucket": bucket_tag,
                    "image_id": img_p.stem,
                    "city": m.get("city", ""),
                    "video_id": m.get("video_id", ""),
                    "num_boxes": len(boxes),
                    "classes": ",".join(ID_TO_NAME[b["cls_id"]] for b in boxes),
                    "label_source": "rdd2022_pseudo" if sp_tag == "train" else "independent_silver_non_rdd2022",
                    "human_verified": False,
                }
            )
    pd.DataFrame(audit_rows).to_csv(out_dir / "audit_200_manifest.csv", index=False)

    # Render visual audit sheets for direct inspection
    render_contact_sheet(samp_tr_pos[:16], out_dir / "audit_train_pos_sheet1.png", "Step 1 Audit: Train Positive Pseudo-Labels (RDD2022) — Sample 16 of 59")
    render_contact_sheet(samp_tr_bg[:16], out_dir / "audit_train_bg_sheet1.png", "Step 1 Audit: Train 'Background' (0 RDD2022 Boxes) — Checking Missed Damage")
    render_contact_sheet(samp_te_pos[:16], out_dir / "audit_test_pos_sheet1.png", "Step 1 Audit: Test Positive Reference Labels (Independent Silver) — Sample 16 of 31")
    render_contact_sheet(samp_te_bg[:16], out_dir / "audit_test_bg_sheet1.png", "Step 1 Audit: Test 'Background' (0 Silver Boxes) — Checking Missed Damage")

    # Render detected cabin / non-dashcam sample grid
    if len(cabin_df) > 0:
        cab_items = []
        for _, r in cabin_df.head(16).iterrows():
            p = dataset_dir / "images" / r["split"] / f"{r['image_id']}.jpg"
            cab_items.append((p, gt_splits[r["split"]].get(r["image_id"], []), f"{r['split']} | {r['city']} (L:{r['dark_left']},R:{r['dark_right']})"))
        render_contact_sheet(cab_items, out_dir / "audit_cabin_nondashcam.png", f"Step 1 Audit: Cabin / Non-Dashcam Framing Candidates ({len(cabin_df)} total detected)")

    # 2. Cross-split leakage audit (sequence IDs + pHash cross-split minimum Hamming distance)
    seq_sets = {sp: set(usable_df[usable_df["split"] == sp]["video_id"].astype(str)) for sp in ("train", "val", "test")}
    seq_overlap = {
        "train_val": len(seq_sets["train"] & seq_sets["val"]),
        "train_test": len(seq_sets["train"] & seq_sets["test"]),
        "val_test": len(seq_sets["val"] & seq_sets["test"]),
    }

    def hex_to_bits(h_str: str) -> np.ndarray:
        val = int(str(h_str), 16)
        return np.array([(val >> i) & 1 for i in range(64)], dtype=np.float32) * 2.0 - 1.0

    phash_cross = {}
    split_pm = {}
    for sp in ("train", "val", "test"):
        sub = usable_df[usable_df["split"] == sp]
        split_pm[sp] = np.vstack([hex_to_bits(x) for x in sub["phash"]])
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        dots = split_pm[a] @ split_pm[b].T
        dists = np.rint((64.0 - dots) * 0.5).astype(np.int32)
        min_d = int(dists.min())
        le10 = int(np.sum(dists <= 10))
        le12 = int(np.sum(dists <= 12))
        phash_cross[f"{a}_vs_{b}"] = {"min_hamming": min_d, "pairs_le_10": le10, "pairs_le_12": le12}

    # Plot box-size distribution across splits
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for sp, col in [("train", "#2563eb"), ("val", "#10b981"), ("test", "#f59e0b")]:
        sub = box_df[box_df["split"] == sp]
        if len(sub) > 0:
            axes[0].hist(sub["rel_area"] * 100.0, bins=25, alpha=0.55, label=f"{sp} (n={len(sub)})", color=col)
    axes[0].axvline(3.5, color="#dc2626", ls="--", lw=1.8, label="severe_pothole area=3.5%")
    axes[0].set_xlabel("Relative Box Area (% of Image)")
    axes[0].set_ylabel("Box Count")
    axes[0].set_title("Bounding Box Relative Area Distribution by Split")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    size_ct = pd.crosstab(box_df["split"], box_df["coco_bin_416"])
    size_ct.plot(kind="bar", ax=axes[1], color=["#ef4444", "#3b82f6", "#10b981"])
    axes[1].set_title("COCO Object Size Bins at Training Resolution (416px)")
    axes[1].set_ylabel("Box Count")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "box_size_distribution.png", dpi=150)
    plt.close(fig)

    # 3. STEP 1.4 — ERROR BREAKDOWN STRICTLY ON VAL (E1 vs E2 3-seed) + PR CURVES + CONF SWEEP
    print("\n=== [STEP 1.4 & 1.5] Running VAL Error Breakdown, PR Curves, Conf Sweep & Ultralytics Metric Verification ===")
    from ultralytics import YOLO

    val_img_dir = dataset_dir / "images" / "val"
    val_img_paths = sorted(val_img_dir.glob("*.jpg"))
    val_gt = gt_splits["val"]

    # Predict E1 zero-shot on VAL (at both 416 and 640 to check resolution impact immediately!)
    rdd_model = YOLO(str(project_root / cfg["paths"]["pretrained_model"]))
    e1_val_preds_416 = predict_model(rdd_model, val_img_paths, imgsz=416, is_rdd_zeroshot=True, cfg=cfg)
    e1_val_preds_640 = predict_model(rdd_model, val_img_paths, imgsz=640, is_rdd_zeroshot=True, cfg=cfg)

    # Predict all 3 v1 E2 seeds on VAL
    e2_val_preds = {}
    e2_val_metrics = []
    for seed in (42, 123, 2025):
        wp = project_root / "results" / "runs" / f"E2_yolo12s_seed{seed}" / "weights" / "best.pt"
        m = YOLO(str(wp))
        pr = predict_model(m, val_img_paths, imgsz=416, is_rdd_zeroshot=False)
        e2_val_preds[seed] = pr
        met = compute_coco_and_prf_metrics(val_gt, pr, ID_TO_NAME, conf_eval=0.25)
        e2_val_metrics.append({"seed": seed, "metrics": met})

    # Also run Ultralytics NATIVE model.val() on E2 seed 42 to verify metric parity (Step 1.5!)
    print("[Metric Check] Running Ultralytics native model.val() on E2_yolo12s_seed42 (imgsz=416)...")
    m42 = YOLO(str(project_root / "results/runs/E2_yolo12s_seed42/weights/best.pt"))
    native_val = m42.val(data=str(dataset_dir / "data.yaml"), split="val", imgsz=416, device="cpu", verbose=False, plots=False)
    native_summary = {
        "ultralytics_native_val_mAP50": round(float(native_val.box.map50), 4),
        "ultralytics_native_val_mAP50_95": round(float(native_val.box.map), 4),
        "ultralytics_native_val_P": round(float(native_val.box.mp), 4),
        "ultralytics_native_val_R": round(float(native_val.box.mr), 4),
        "ultralytics_native_per_class_ap50": {ID_TO_NAME[i]: round(float(native_val.box.ap50[i]), 4) for i in range(len(native_val.box.ap50))},
        "custom_eval_lib_val_mAP50": e2_val_metrics[0]["metrics"]["overall"]["mAP50"],
        "custom_eval_lib_val_mAP50_95": e2_val_metrics[0]["metrics"]["overall"]["mAP50_95"],
        "custom_eval_lib_val_P_at_025": e2_val_metrics[0]["metrics"]["overall"]["precision_micro"],
        "custom_eval_lib_val_R_at_025": e2_val_metrics[0]["metrics"]["overall"]["recall_micro"],
        "custom_eval_lib_per_class_ap50": {r["class_name"]: r["mAP50"] for r in e2_val_metrics[0]["metrics"]["per_class"]},
    }
    print("[Metric Check] Native vs Custom:", json.dumps(native_summary, indent=2))

    # Confidence threshold sweep on VAL (E1@416, E1@640, E2 seed 42, E2 seed 123, E2 seed 2025)
    conf_grid = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    conf_rows = []
    for tag, pr_dict in [
        ("E1_RDD2022_416", e1_val_preds_416),
        ("E1_RDD2022_640", e1_val_preds_640),
        ("E2_seed42_416", e2_val_preds[42]),
        ("E2_seed123_416", e2_val_preds[123]),
        ("E2_seed2025_416", e2_val_preds[2025]),
    ]:
        for cf in conf_grid:
            m = compute_coco_and_prf_metrics(val_gt, pr_dict, ID_TO_NAME, conf_eval=cf)
            ov = m["overall"]
            conf_rows.append(
                {
                    "model": tag,
                    "conf_threshold": cf,
                    "tp": ov["total_tp"],
                    "fp": ov["total_fp"],
                    "fn": ov["total_fn"],
                    "precision": ov["precision_micro"],
                    "recall": ov["recall_micro"],
                    "f1": ov["f1_micro"],
                    "mAP50": ov["mAP50"],
                    "mAP50_95": ov["mAP50_95"],
                }
            )
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(out_dir / "val_conf_threshold_sweep.csv", index=False)

    # Plot PR curves & Confidence-vs-Recall/F1 on VAL
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    # Left: Per-class PR curves on VAL for E2_seed42 (highest val mAP50) vs E1@640
    for cid, cname, col in [(0, "pothole", "#f59e0b"), (1, "severe_pothole", "#ef4444"), (2, "crack", "#2563eb")]:
        rec, prec, ap = compute_pr_curve_for_class(val_gt, e2_val_preds[42], cid)
        if len(rec) > 0:
            axes[0].plot(rec, prec, lw=2.2, color=col, label=f"E2_s42 {cname} (AP50={ap:.3f})")
        rec1, prec1, ap1 = compute_pr_curve_for_class(val_gt, e1_val_preds_640, cid)
        if len(rec1) > 0:
            axes[0].plot(rec1, prec1, lw=1.4, ls="--", color=col, alpha=0.75, label=f"E1@640 {cname} (AP50={ap1:.3f})")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Per-Class Precision–Recall Curves on Pakistani VAL Split")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Right: F1 & Recall across confidence thresholds on VAL
    for tag, col in [("E1_RDD2022_416", "#64748b"), ("E1_RDD2022_640", "#0ea5e9"), ("E2_seed42_416", "#2563eb"), ("E2_seed123_416", "#10b981"), ("E2_seed2025_416", "#f59e0b")]:
        sub = conf_df[conf_df["model"] == tag]
        axes[1].plot(sub["conf_threshold"], sub["f1"], marker="o", lw=2, color=col, label=f"{tag} F1")
    axes[1].axvline(0.25, color="#dc2626", ls="--", lw=1.5, label="v1 default conf=0.25")
    axes[1].set_xlabel("Confidence Threshold")
    axes[1].set_ylabel("Micro F1 on VAL")
    axes[1].set_title("VAL Micro-F1 Across Confidence Thresholds (Calibration Check)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "val_pr_and_conf_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrix on VAL (E2 seed 42 at optimal val conf vs conf=0.25)
    best_val_conf_row = conf_df[conf_df["model"] == "E2_seed42_416"].sort_values("f1", ascending=False).iloc[0]
    opt_conf = float(best_val_conf_row["conf_threshold"])
    met_val_025 = compute_coco_and_prf_metrics(val_gt, e2_val_preds[42], ID_TO_NAME, conf_eval=0.25)
    met_val_opt = compute_coco_and_prf_metrics(val_gt, e2_val_preds[42], ID_TO_NAME, conf_eval=opt_conf)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    labels = ["pothole", "severe_pothole", "crack", "background"]
    sns.heatmap(np.array(met_val_025["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("VAL Confusion Matrix — E2_seed42 (conf=0.25)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Reference")

    sns.heatmap(np.array(met_val_opt["confusion_matrix"]), annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title(f"VAL Confusion Matrix — E2_seed42 (val-opt conf={opt_conf})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Reference")
    plt.tight_layout()
    fig.savefig(out_dir / "val_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Per-condition failure breakdown on VAL (dusk, glare, wet, dusty, shadow, far, near, small)
    val_slices: dict[str, set[str]] = {
        "all_val": set(val_gt.keys()),
        "day": set(),
        "dusk_lowlight": set(),
        "bright_glare": set(),
        "wet_reflective": set(),
        "hazy_dusty": set(),
        "heavy_shadows": set(),
        "small_boxes_lt1pct": set(),
        "far_damage_yc_lt065": set(),
        "near_damage_yc_ge065": set(),
        "cabin_nondashcam": set(cabin_df[cabin_df["split"] == "val"]["image_id"].tolist()) if len(cabin_df) > 0 else set(),
    }
    for img_id, boxes in val_gt.items():
        m = meta_by_id.get(img_id, {})
        lt = str(m.get("lighting", ""))
        wt = str(m.get("weather", ""))
        if lt in val_slices:
            val_slices[lt].add(img_id)
        if wt in val_slices:
            val_slices[wt].add(img_id)
        if any((b["w"] * b["h"]) < 0.01 for b in boxes):
            val_slices["small_boxes_lt1pct"].add(img_id)
        if any(b["yc"] < 0.65 for b in boxes):
            val_slices["far_damage_yc_lt065"].add(img_id)
        if any(b["yc"] >= 0.65 for b in boxes):
            val_slices["near_damage_yc_ge065"].add(img_id)
        bgr = cv2.imread(str(val_img_dir / f"{img_id}.jpg"))
        if bgr is not None:
            lower = cv2.resize(bgr, (256, 192))[96:, :]
            gl = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gl < 55)) > 0.14 and float(np.mean(gl > 130)) > 0.15:
                val_slices["heavy_shadows"].add(img_id)

    cond_rows = []
    for sname, ids in val_slices.items():
        sub_gt = {k: val_gt[k] for k in ids}
        sub_pr = {k: e2_val_preds[42].get(k, []) for k in ids}
        if not ids:
            cond_rows.append({"slice": sname, "images": 0, "gt_boxes": 0, "mAP50": None, "P@0.25": None, "R@0.25": None, "F1@0.25": None, "R@opt": None, "F1@opt": None})
            continue
        m25 = compute_coco_and_prf_metrics(sub_gt, sub_pr, ID_TO_NAME, conf_eval=0.25)["overall"]
        mop = compute_coco_and_prf_metrics(sub_gt, sub_pr, ID_TO_NAME, conf_eval=opt_conf)["overall"]
        cond_rows.append(
            {
                "slice": sname,
                "images": len(ids),
                "gt_boxes": m25["total_gt"],
                "mAP50": m25["mAP50"],
                "mAP50_95": m25["mAP50_95"],
                "P@0.25": m25["precision_micro"],
                "R@0.25": m25["recall_micro"],
                "F1@0.25": m25["f1_micro"],
                "R@opt": mop["recall_micro"],
                "F1@opt": mop["f1_micro"],
            }
        )
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(out_dir / "val_condition_breakdown.csv", index=False)

    # Compile comprehensive diagnosis JSON
    class_counts_by_split = {
        sp: {
            "images": len(gt_splits[sp]),
            "pos_images": sum(1 for v in gt_splits[sp].values() if len(v) > 0),
            "bg_images": sum(1 for v in gt_splits[sp].values() if len(v) == 0),
            "pothole": int(sum(1 for v in gt_splits[sp].values() for b in v if b["cls_id"] == 0)),
            "severe_pothole": int(sum(1 for v in gt_splits[sp].values() for b in v if b["cls_id"] == 1)),
            "crack": int(sum(1 for v in gt_splits[sp].values() for b in v if b["cls_id"] == 2)),
        }
        for sp in ("train", "val", "test")
    }

    e1_416_val = compute_coco_and_prf_metrics(val_gt, e1_val_preds_416, ID_TO_NAME, conf_eval=0.25)["overall"]
    e1_640_val = compute_coco_and_prf_metrics(val_gt, e1_val_preds_640, ID_TO_NAME, conf_eval=0.25)["overall"]
    e2_val_map50s = [x["metrics"]["overall"]["mAP50"] for x in e2_val_metrics]
    e2_val_map5095s = [x["metrics"]["overall"]["mAP50_95"] for x in e2_val_metrics]

    diag = {
        "class_counts_by_split": class_counts_by_split,
        "severe_pothole_rule_inconsistencies": len(rule_inconsistencies),
        "box_size_summary_416px": box_df.groupby(["split", "coco_bin_416"]).size().unstack(fill_value=0).to_dict(),
        "box_size_summary_640px": box_df.groupby(["split", "coco_bin_640"]).size().unstack(fill_value=0).to_dict(),
        "cabin_nondashcam_counts_by_split": cabin_df["split"].value_counts().to_dict() if len(cabin_df) > 0 else {},
        "sequence_leakage": seq_overlap,
        "phash_cross_split_audit": phash_cross,
        "metric_verification_native_vs_custom": native_summary,
        "val_e1_416_overall": e1_416_val,
        "val_e1_640_overall": e1_640_val,
        "val_e2_3seed_mAP50": {"mean": round(float(np.mean(e2_val_map50s)), 4), "std": round(float(np.std(e2_val_map50s, ddof=1)), 4), "per_seed": e2_val_map50s},
        "val_e2_3seed_mAP50_95": {"mean": round(float(np.mean(e2_val_map5095s)), 4), "std": round(float(np.std(e2_val_map5095s, ddof=1)), 4), "per_seed": e2_val_map5095s},
        "val_optimal_conf_e2_s42": {"conf": opt_conf, "f1": round(float(best_val_conf_row["f1"]), 4), "recall": round(float(best_val_conf_row["recall"]), 4), "precision": round(float(best_val_conf_row["precision"]), 4)},
    }
    (out_dir / "diagnosis_summary.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print("\n=== STEP 1 DIAGNOSIS SUMMARY ===")
    print(json.dumps(diag, indent=2))
    print("\nVAL Condition Breakdown:")
    print(cond_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
