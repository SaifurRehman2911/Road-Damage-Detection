"""
eval_metrics_lib.py
Exact, reproducible object-detection evaluation utilities:
  - Per-class & overall Precision, Recall, F1, AP@0.50 (mAP50), AP@0.50:0.95 (mAP50-95)
  - Confusion matrix (including Background FP & Missed FN)
  - Slice-based error analysis (small potholes, clustered potholes, high-shadow, strong lane-marking images)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def xywhn_to_xyxy(box: tuple[float, float, float, float]) -> np.ndarray:
    xc, yc, w, h = box
    return np.array([xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0], dtype=np.float64)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """boxes_a: (N, 4) xyxy, boxes_b: (M, 4) xyxy -> IoU (N, M)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = np.maximum(0.0, (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
    area_b = np.maximum(0.0, (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def load_yolo_gt_dir(img_dir: Path, lbl_dir: Path) -> dict[str, list[dict[str, Any]]]:
    gt: dict[str, list[dict[str, Any]]] = {}
    for img_path in sorted(img_dir.glob("*.jpg")):
        stem = img_path.stem
        txt = lbl_dir / f"{stem}.txt"
        boxes = []
        if txt.exists():
            content = txt.read_text(encoding="utf-8").strip()
            for line in content.splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                boxes.append(
                    {
                        "cls_id": int(parts[0]),
                        "xc": float(parts[1]),
                        "yc": float(parts[2]),
                        "w": float(parts[3]),
                        "h": float(parts[4]),
                    }
                )
        gt[stem] = boxes
    return gt


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-point interpolated AP: mean_{r in 0..1 step 0.01} max_{r' >= r} p(r')."""
    if len(recalls) == 0:
        return 0.0
    x = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in x:
        mask = recalls >= r
        if np.any(mask):
            ap += float(np.max(precisions[mask]))
    return ap / 101.0


def compute_ap_for_class_at_iou(
    gt_by_img: dict[str, list[dict[str, Any]]],
    preds_by_img: dict[str, list[dict[str, Any]]],
    cls_id: int,
    iou_thresh: float,
) -> float:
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
        return float("nan")

    all_preds = []
    for img_id, dets in preds_by_img.items():
        for d in dets:
            if d["cls_id"] == cls_id:
                all_preds.append((d["conf"], img_id, xywhn_to_xyxy((d["xc"], d["yc"], d["w"], d["h"]))))
    if not all_preds:
        return 0.0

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
    return compute_ap_101(recalls, precisions)


def compute_coco_and_prf_metrics(
    gt_by_img: dict[str, list[dict[str, Any]]],
    preds_by_img: dict[str, list[dict[str, Any]]],
    class_names: dict[int, str],
    conf_eval: float = 0.25,
    iou_match: float = 0.50,
) -> dict[str, Any]:
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    nc = len(class_names)
    # Confusion matrix: rows = GT (0..nc-1, nc=background), cols = Pred (0..nc-1, nc=background/missed)
    conf_mat = np.zeros((nc + 1, nc + 1), dtype=int)

    tp_c = {c: 0 for c in class_names}
    fp_c = {c: 0 for c in class_names}
    fn_c = {c: 0 for c in class_names}
    gt_c = {c: 0 for c in class_names}

    fp_examples = []
    fn_examples = []

    for img_id, gboxes in gt_by_img.items():
        pboxes = [d for d in preds_by_img.get(img_id, []) if d["conf"] >= conf_eval]
        pboxes.sort(key=lambda x: x["conf"], reverse=True)

        g_arr = np.vstack([xywhn_to_xyxy((b["xc"], b["yc"], b["w"], b["h"])) for b in gboxes]) if gboxes else np.zeros((0, 4))
        p_arr = np.vstack([xywhn_to_xyxy((b["xc"], b["yc"], b["w"], b["h"])) for b in pboxes]) if pboxes else np.zeros((0, 4))
        iou_mat = compute_iou_matrix(p_arr, g_arr)

        for b in gboxes:
            gt_c[b["cls_id"]] += 1

        used_g = set()
        for pi, pb in enumerate(pboxes):
            best_g = -1
            best_iou = iou_match
            for gi in range(len(gboxes)):
                if gi in used_g:
                    continue
                if iou_mat[pi, gi] >= best_iou:
                    best_iou = iou_mat[pi, gi]
                    best_g = gi
            if best_g >= 0:
                used_g.add(best_g)
                gc = gboxes[best_g]["cls_id"]
                pc = pb["cls_id"]
                conf_mat[gc, pc] += 1
                if gc == pc:
                    tp_c[pc] += 1
                else:
                    fp_c[pc] += 1
                    fn_c[gc] += 1
                    fp_examples.append({"image_id": img_id, "type": "misclassified", "gt_cls": gc, "pred": pb})
            else:
                pc = pb["cls_id"]
                conf_mat[nc, pc] += 1
                fp_c[pc] += 1
                fp_examples.append({"image_id": img_id, "type": "background_fp", "gt_cls": None, "pred": pb})

        for gi, gb in enumerate(gboxes):
            if gi not in used_g:
                gc = gb["cls_id"]
                conf_mat[gc, nc] += 1
                fn_c[gc] += 1
                fn_examples.append({"image_id": img_id, "gt": gb})

    per_class_rows = []
    map50_list = []
    map5095_list = []

    for cid, cname in class_names.items():
        tp, fp, fn = tp_c[cid], fp_c[cid], fn_c[cid]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        aps = [compute_ap_for_class_at_iou(gt_by_img, preds_by_img, cid, float(t)) for t in iou_thresholds]
        ap50 = aps[0]
        ap5095 = float(np.nanmean(aps)) if not np.all(np.isnan(aps)) else float("nan")
        if not np.isnan(ap50):
            map50_list.append(ap50)
        if not np.isnan(ap5095):
            map5095_list.append(ap5095)

        per_class_rows.append(
            {
                "class_id": cid,
                "class_name": cname,
                "gt_count": gt_c[cid],
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "mAP50": round(ap50, 4) if not np.isnan(ap50) else None,
                "mAP50_95": round(ap5095, 4) if not np.isnan(ap5095) else None,
            }
        )

    tot_tp = sum(tp_c.values())
    tot_fp = sum(fp_c.values())
    tot_fn = sum(fn_c.values())
    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "conf_eval": conf_eval,
        "iou_match": iou_match,
        "per_class": per_class_rows,
        "overall": {
            "precision_micro": round(micro_p, 4),
            "recall_micro": round(micro_r, 4),
            "f1_micro": round(micro_f1, 4),
            "mAP50": round(float(np.mean(map50_list)), 4) if map50_list else 0.0,
            "mAP50_95": round(float(np.mean(map5095_list)), 4) if map5095_list else 0.0,
            "total_gt": sum(gt_c.values()),
            "total_tp": tot_tp,
            "total_fp": tot_fp,
            "total_fn": tot_fn,
        },
        "confusion_matrix": conf_mat.tolist(),
        "fp_examples": fp_examples,
        "fn_examples": fn_examples,
    }
