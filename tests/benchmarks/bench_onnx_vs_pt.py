"""
bench_onnx_vs_pt.py
Step 3 Performance & Parity Verification:
  1) Benchmarks raw ONNX FP32 across intra_op_num_threads in [4, 6, 8, 10, 12] on Intel i7-1355U.
  2) Tests Dynamic INT8 quantization (onnxruntime.quantization.quantize_dynamic) speed & parity.
  3) Compares raw ONNX FP32 vs PyTorch Ultralytics (.pt) on 20 real road images and reports
     exact box IoU, class match rate, and max confidence difference.
  4) Also benchmarks optional fast-mode M_yolo12n.onnx.
Saves JSON report to app/scripts/onnx_parity_report.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import cv2
import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

from backend.config import get_settings
from backend.inference import RoadHazardONNXEngine


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return inter / u if u > 0 else 0.0


def main() -> None:
    cfg = get_settings()
    v8s_onnx = Path(cfg["models"]["accurate"]["onnx_abs"])
    v8s_pt = Path(cfg["models"]["accurate"]["pt_abs"])
    y12n_onnx = Path(cfg["models"]["fast"]["onnx_abs"])

    # Gather 20 real road images (without modifying data/)
    img_paths = sorted((ROOT / "data" / "v2" / "external_rdd_india" / "images").glob("*.jpg"))[:15]
    img_paths += sorted((ROOT / "data" / "cleaned").glob("*.jpg"))[:5]
    imgs = [cv2.imread(str(p)) for p in img_paths]
    imgs = [im for im in imgs if im is not None]
    print(f"[Parity] Loaded {len(imgs)} real road images for benchmark & parity check.")

    # 1) Thread count sweep on YOLOv8s FP32 ONNX
    thread_results = {}
    best_threads = 6
    best_med = 1e9
    for nt in [4, 6, 8, 10, 12]:
        eng = RoadHazardONNXEngine(
            v8s_onnx, cfg["classes"], cfg["severity"],
            imgsz=640, conf_threshold=0.25, nms_iou_threshold=0.50, intra_op_threads=nt,
        )
        eng.warmup()
        times = []
        for im in imgs[:12]:
            res = eng.predict_bgr(im, draw_annotated=False)
            times.append(res.model_ms)
        eng.close()
        med = float(np.median(times))
        p95 = float(np.percentile(times, 95))
        thread_results[str(nt)] = {"median_ms": round(med, 2), "p95_ms": round(p95, 2)}
        print(f"  [FP32 Threads={nt:2d}] median={med:.1f} ms | p95={p95:.1f} ms")
        if med < best_med:
            best_med = med
            best_threads = nt
    print(f"[Best FP32 Threads] intra_op_threads={best_threads} (median={best_med:.1f} ms)")

    # 2) Compare Raw ONNX FP32 vs PyTorch Ultralytics on all 20 images
    eng_fp32 = RoadHazardONNXEngine(
        v8s_onnx, cfg["classes"], cfg["severity"],
        imgsz=640, conf_threshold=0.25, nms_iou_threshold=0.50, intra_op_threads=best_threads,
    )
    eng_fp32.warmup()
    pt_model = YOLO(str(v8s_pt))
    # Warmup PT
    pt_model.predict(imgs[0], imgsz=640, conf=0.25, iou=0.50, device="cpu", verbose=False)

    pt_times, onnx_times, onnx_e2e_times = [], [], []
    matched_ious, conf_diffs = [], []
    pt_total_boxes, onnx_total_boxes, exact_matches = 0, 0, 0

    for im in imgs:
        t0 = time.perf_counter()
        pt_r = pt_model.predict(im, imgsz=640, conf=0.25, iou=0.50, device="cpu", verbose=False)[0]
        pt_times.append((time.perf_counter() - t0) * 1000.0)
        pt_boxes = []
        if pt_r.boxes is not None and len(pt_r.boxes) > 0:
            xyxy = pt_r.boxes.xyxy.cpu().numpy()
            clss = pt_r.boxes.cls.cpu().numpy().astype(int)
            confs = pt_r.boxes.conf.cpu().numpy()
            for b, c, s in zip(xyxy, clss, confs):
                pt_boxes.append((int(c), float(s), b.tolist()))

        t1 = time.perf_counter()
        o_r = eng_fp32.predict_bgr(im, draw_annotated=True)
        onnx_e2e_times.append((time.perf_counter() - t1) * 1000.0)
        onnx_times.append(o_r.model_ms)
        o_boxes = [(d["class_id"], d["confidence"], d["box_px"]) for d in o_r.detections]

        pt_total_boxes += len(pt_boxes)
        onnx_total_boxes += len(o_boxes)
        used = set()
        for pc, ps, pb in pt_boxes:
            best_iou, best_j, best_diff = 0.0, -1, 1.0
            for j, (oc, os_, ob) in enumerate(o_boxes):
                if j in used or oc != pc:
                    continue
                iv = iou_xyxy(pb, ob)
                if iv > best_iou:
                    best_iou, best_j, best_diff = iv, j, abs(ps - os_)
            if best_j >= 0 and best_iou >= 0.85:
                used.add(best_j)
                exact_matches += 1
                matched_ious.append(best_iou)
                conf_diffs.append(best_diff)

    eng_fp32.close()
    parity = {
        "n_images": len(imgs),
        "pt_total_boxes": pt_total_boxes,
        "onnx_total_boxes": onnx_total_boxes,
        "matched_boxes_iou85": exact_matches,
        "match_rate_pct": round(100.0 * exact_matches / max(pt_total_boxes, 1), 2),
        "mean_matched_iou": round(float(np.mean(matched_ious)) if matched_ious else 1.0, 5),
        "mean_conf_abs_diff": round(float(np.mean(conf_diffs)) if conf_diffs else 0.0, 5),
        "max_conf_abs_diff": round(float(np.max(conf_diffs)) if conf_diffs else 0.0, 5),
        "pt_median_ms": round(float(np.median(pt_times)), 2),
        "onnx_model_median_ms": round(float(np.median(onnx_times)), 2),
        "onnx_model_p95_ms": round(float(np.percentile(onnx_times, 95)), 2),
        "onnx_e2e_with_draw_median_ms": round(float(np.median(onnx_e2e_times)), 2),
    }
    print("[Parity ONNX FP32 vs PyTorch]:", json.dumps(parity, indent=2))

    # 3) Test Dynamic INT8 Quantization (saved in app/storage/tmp_int8/ — never touches results/)
    int8_dir = APP_DIR / "storage" / "quant_test"
    int8_dir.mkdir(parents=True, exist_ok=True)
    int8_path = int8_dir / "FINAL_yolov8s_seed42_int8_dynamic.onnx"
    int8_report = {}
    try:
        quantize_dynamic(
            model_input=str(v8s_onnx),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        eng_i8 = RoadHazardONNXEngine(
            int8_path, cfg["classes"], cfg["severity"],
            imgsz=640, conf_threshold=0.25, nms_iou_threshold=0.50, intra_op_threads=best_threads,
        )
        eng_i8.warmup()
        i8_times = []
        i8_total_boxes = 0
        for im in imgs:
            r8 = eng_i8.predict_bgr(im, draw_annotated=False)
            i8_times.append(r8.model_ms)
            i8_total_boxes += len(r8.detections)
        eng_i8.close()
        int8_report = {
            "status": "tested_not_deployed",
            "reason": (
                "mitangshu11 validation split resides on Kaggle (not local disk), so the <1.0 mAP50 val-drop "
                "gate cannot be verified locally; plus see measured latency/box delta below."
            ),
            "size_mb": round(int8_path.stat().st_size / (1024**2), 2),
            "fp32_size_mb": round(v8s_onnx.stat().st_size / (1024**2), 2),
            "int8_median_ms": round(float(np.median(i8_times)), 2),
            "int8_p95_ms": round(float(np.percentile(i8_times, 95)), 2),
            "int8_total_boxes_on_20": i8_total_boxes,
            "fp32_total_boxes_on_20": onnx_total_boxes,
        }
        # Clean temporary test artifact so storage stays lean
        int8_path.unlink(missing_ok=True)
    except Exception as exc:
        int8_report = {"status": "failed", "error": str(exc)}
    print("[INT8 Dynamic Quant Test]:", json.dumps(int8_report, indent=2))

    # 4) Fast-Mode M_yolo12n ONNX benchmark
    eng_fast = RoadHazardONNXEngine(
        y12n_onnx, cfg["classes"], cfg["severity"],
        imgsz=640, conf_threshold=0.25, nms_iou_threshold=0.50, intra_op_threads=best_threads,
    )
    eng_fast.warmup()
    f_times = [eng_fast.predict_bgr(im, draw_annotated=False).model_ms for im in imgs[:12]]
    eng_fast.close()
    fast_report = {
        "model": "M_yolo12n.onnx",
        "intra_op_threads": best_threads,
        "median_ms": round(float(np.median(f_times)), 2),
        "p95_ms": round(float(np.percentile(f_times, 95)), 2),
    }
    print("[Fast Mode M_yolo12n ONNX]:", json.dumps(fast_report, indent=2))

    out_json = APP_DIR / "scripts" / "onnx_parity_report.json"
    out_json.write_text(
        json.dumps(
            {
                "best_intra_op_threads": best_threads,
                "thread_sweep_fp32": thread_results,
                "fp32_vs_pytorch_parity": parity,
                "dynamic_int8_experiment": int8_report,
                "fast_mode_yolo12n": fast_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Saved] {out_json}")


if __name__ == "__main__":
    main()
