"""
12_evaluate_and_analyze.py
Phase 4 — Full Evaluation, Model Benchmarking, Export (ONNX + TFLite),
Slice-Based Error Analysis, FP/FN Galleries, and Grad-CAM Heatmaps.

Produces:
  1. Per-class & overall Precision, Recall, F1, mAP50, mAP50-95 on human-corrected test set
     for E1 (RDD2022 zero-shot), E2 (fine-tuned YOLOv12s multi-seed mean +/- std), and optional E4 (yolo12n).
  2. Model footprint & speed: disk size (MB), parameter count, GFLOPs, batch-1 latency (ms) and FPS
     for PyTorch (.pt), ONNX (.onnx), and TFLite (.tflite, if export toolchain available; logs honestly if skipped).
  3. Error analysis:
     - Confusion matrix PNG + CSV
     - Visual gallery of False Positives and False Negatives
     - Slice metrics: small potholes (rel_area < 0.01), clustered potholes (>=3 boxes/img),
       heavy-shadow road scenes, and strong lane-marking road scenes
     - Grad-CAM visual explanation heatmaps overlaid on real test detections
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from utils_io import load_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics_lib import compute_coco_and_prf_metrics, load_yolo_gt_dir

ID_TO_NAME = {0: "pothole", 1: "severe_pothole", 2: "crack"}
CLASS_COLORS_BGR = {0: (0, 215, 255), 1: (0, 0, 255), 2: (255, 160, 0)}


def predict_model_on_dir(model, image_paths: list[Path], imgsz: int, device: str, batch_size: int = 8) -> dict[str, list[dict[str, Any]]]:
    preds: dict[str, list[dict[str, Any]]] = {}
    for i in range(0, len(image_paths), batch_size):
        batch = image_paths[i: i + batch_size]
        results = model.predict(source=[str(p) for p in batch], conf=0.001, iou=0.60, imgsz=imgsz, device=device, verbose=False)
        for p, res in zip(batch, results):
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for (xc, yc, w, h), cf, cid in zip(xywhn, confs, clss):
                    if int(cid) in ID_TO_NAME:
                        dets.append({"cls_id": int(cid), "conf": float(cf), "xc": float(xc), "yc": float(yc), "w": float(w), "h": float(h)})
            preds[p.stem] = dets
    return preds


def benchmark_pytorch_model(model, sample_img: np.ndarray, imgsz: int, device: str, weights_path: Path, n_warmup: int = 5, n_runs: int = 25) -> dict[str, Any]:
    # Parameters & GFLOPs from Ultralytics model.info()
    try:
        info = model.info(detailed=False, verbose=False)
        # Ultralytics info() returns (layers, params, gradients, gflops)
        params = int(info[1]) if len(info) >= 2 else sum(p.numel() for p in model.model.parameters())
        gflops = float(info[3]) if len(info) >= 4 else float("nan")
    except Exception:
        params = sum(p.numel() for p in model.model.parameters())
        gflops = float("nan")

    for _ in range(n_warmup):
        model.predict(sample_img, imgsz=imgsz, device=device, verbose=False)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(sample_img, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    p50_ms = float(np.median(times))
    return {
        "format": "PyTorch (.pt)",
        "path": str(weights_path),
        "size_mb": round(weights_path.stat().st_size / 1e6, 2),
        "params": params,
        "gflops": round(gflops, 2) if not np.isnan(gflops) else None,
        "latency_mean_ms": round(mean_ms, 2),
        "latency_p50_ms": round(p50_ms, 2),
        "fps_batch1": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def export_and_benchmark_onnx_tflite(model, weights_path: Path, imgsz: int, exports_dir: Path, n_runs: int = 25) -> list[dict[str, Any]]:
    exports_dir.mkdir(parents=True, exist_ok=True)
    results = []
    dummy_nchw = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

    # 1. ONNX Export + ONNXRuntime CPU Benchmark
    try:
        onnx_exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False))
        dst_onnx = exports_dir / f"{weights_path.parent.parent.name}_best.onnx"
        if onnx_exported.exists():
            dst_onnx.write_bytes(onnx_exported.read_bytes())
        import onnxruntime as ort
        sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        for _ in range(5):
            sess.run(None, {inp_name: dummy_nchw})
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            sess.run(None, {inp_name: dummy_nchw})
            times.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(times))
        results.append(
            {
                "format": "ONNX (onnxruntime CPU)",
                "path": str(dst_onnx),
                "size_mb": round(dst_onnx.stat().st_size / 1e6, 2),
                "params": None,
                "gflops": None,
                "latency_mean_ms": round(mean_ms, 2),
                "latency_p50_ms": round(float(np.median(times)), 2),
                "fps_batch1": round(1000.0 / max(mean_ms, 1e-6), 2),
                "status": "ok",
            }
        )
    except Exception as e:
        results.append({"format": "ONNX", "status": f"failed: {e}"})

    # 2. TFLite Export + Benchmark (check deps first so sandboxed run never stalls on pip auto-install)
    import importlib.util
    has_tf_stack = bool(importlib.util.find_spec("onnx2tf") and (importlib.util.find_spec("tensorflow") or importlib.util.find_spec("ai_edge_litert")))
    if not has_tf_stack:
        results.append(
            {
                "format": "TFLite (CPU)",
                "path": None,
                "size_mb": None,
                "params": None,
                "gflops": None,
                "latency_mean_ms": None,
                "latency_p50_ms": None,
                "fps_batch1": None,
                "status": "skipped: tensorflow + onnx2tf (~600 MB) not installed in .venv; install to enable TFLite export",
            }
        )
    else:
        try:
            tflite_exported = Path(model.export(format="tflite", imgsz=imgsz))
            dst_tflite = exports_dir / f"{weights_path.parent.parent.name}_best.tflite"
            if tflite_exported.exists():
                dst_tflite.write_bytes(tflite_exported.read_bytes())
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
            interp = Interpreter(model_path=str(dst_tflite))
            interp.allocate_tensors()
            inp_det = interp.get_input_details()[0]
            inp_shape = inp_det["shape"]
            dummy_tf = np.random.rand(*inp_shape).astype(inp_det["dtype"])
            for _ in range(5):
                interp.set_tensor(inp_det["index"], dummy_tf)
                interp.invoke()
            times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                interp.set_tensor(inp_det["index"], dummy_tf)
                interp.invoke()
                times.append((time.perf_counter() - t0) * 1000.0)
            mean_ms = float(np.mean(times))
            results.append(
                {
                    "format": "TFLite (CPU)",
                    "path": str(dst_tflite),
                    "size_mb": round(dst_tflite.stat().st_size / 1e6, 2),
                    "params": None,
                    "gflops": None,
                    "latency_mean_ms": round(mean_ms, 2),
                    "latency_p50_ms": round(float(np.median(times)), 2),
                    "fps_batch1": round(1000.0 / max(mean_ms, 1e-6), 2),
                    "status": "ok",
                }
            )
        except Exception as e:
            results.append({"format": "TFLite (CPU)", "status": f"failed: {e}"})

    return results


def plot_confusion_matrix(cm: np.ndarray, out_path: Path, title: str) -> None:
    labels = ["pothole", "severe_pothole", "crack", "background"]
    fig, ax = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_gallery(examples: list[dict[str, Any]], test_img_dir: Path, out_path: Path, mode: str, max_items: int = 12) -> None:
    if not examples:
        return
    selected = examples[:max_items]
    cols = 4
    rows_n = (len(selected) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(15, 3.6 * rows_n))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis("off")

    for ax, ex in zip(axes, selected):
        img_p = test_img_dir / f"{ex['image_id']}.jpg"
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        box = ex["pred"] if mode == "FP" else ex["gt"]
        cid = box["cls_id"]
        x1 = int((box["xc"] - box["w"] / 2) * iw)
        y1 = int((box["yc"] - box["h"] / 2) * ih)
        x2 = int((box["xc"] + box["w"] / 2) * iw)
        y2 = int((box["yc"] + box["h"] / 2) * ih)
        color = (0, 0, 255) if mode == "FP" else (0, 255, 0)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 3)
        rgb = cv2.cvtColor(cv2.resize(bgr, (360, 240)), cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        if mode == "FP":
            ax.set_title(f"FP ({ex['type']}): {ID_TO_NAME[cid]} ({box['conf']:.2f})\n{ex['image_id'][:18]}", fontsize=8)
        else:
            ax.set_title(f"FN (missed): {ID_TO_NAME[cid]}\n{ex['image_id'][:18]}", fontsize=8)

    fig.suptitle(f"Error Analysis Gallery — Top {mode}s on Pakistani Test Set", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def compute_slice_analysis(
    gt_by_img: dict[str, list[dict[str, Any]]],
    preds_by_img: dict[str, list[dict[str, Any]]],
    test_img_dir: Path,
    conf_eval: float,
) -> pd.DataFrame:
    """
    Evaluates performance on key road-damage challenge slices:
      - small_potholes: images with >=1 GT pothole/severe_pothole having area < 0.01
      - clustered_potholes: images with >=3 GT boxes total
      - heavy_shadows: road lower-half has high dark-shadow fraction + strong contrast
      - strong_lane_markings: road lower-half has bright high-contrast white/yellow line pixels
    """
    slices: dict[str, set[str]] = {
        "all_test": set(gt_by_img.keys()),
        "small_potholes": set(),
        "clustered_damage_ge3": set(),
        "heavy_shadows": set(),
        "strong_lane_markings": set(),
    }
    for img_id, gboxes in gt_by_img.items():
        if any(b["cls_id"] in (0, 1) and (b["w"] * b["h"] < 0.01) for b in gboxes):
            slices["small_potholes"].add(img_id)
        if len(gboxes) >= 3:
            slices["clustered_damage_ge3"].add(img_id)

        bgr = cv2.imread(str(test_img_dir / f"{img_id}.jpg"))
        if bgr is not None:
            small = cv2.resize(bgr, (256, 192))
            lower = small[int(192 * 0.50):, :]
            gray_l = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
            hsv_l = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
            # Shadow slice: high fraction of dark pixels (<55) coexisting with bright sunlit road (>130)
            if float(np.mean(gray_l < 55)) > 0.14 and float(np.mean(gray_l > 130)) > 0.15:
                slices["heavy_shadows"].add(img_id)
            # Lane markings slice: bright white or yellow painted markings on road plane
            white_mark = (hsv_l[:, :, 1] < 45) & (hsv_l[:, :, 2] > 205)
            yellow_mark = (hsv_l[:, :, 0] >= 15) & (hsv_l[:, :, 0] <= 35) & (hsv_l[:, :, 1] > 90) & (hsv_l[:, :, 2] > 160)
            lane_frac = float(np.mean(white_mark | yellow_mark))
            if 0.015 <= lane_frac <= 0.25:
                slices["strong_lane_markings"].add(img_id)

    rows = []
    for sname, ids in slices.items():
        if not ids:
            rows.append({"slice": sname, "num_images": 0, "mAP50": None, "precision": None, "recall": None, "f1": None})
            continue
        sub_gt = {k: gt_by_img[k] for k in ids}
        sub_pr = {k: preds_by_img.get(k, []) for k in ids}
        m = compute_coco_and_prf_metrics(sub_gt, sub_pr, ID_TO_NAME, conf_eval=conf_eval)
        ov = m["overall"]
        rows.append(
            {
                "slice": sname,
                "num_images": len(ids),
                "gt_boxes": ov["total_gt"],
                "precision": ov["precision_micro"],
                "recall": ov["recall_micro"],
                "f1": ov["f1_micro"],
                "mAP50": ov["mAP50"],
                "mAP50_95": ov["mAP50_95"],
            }
        )
    return pd.DataFrame(rows)


def generate_gradcam_heatmaps(
    model,
    test_img_dir: Path,
    preds_by_img: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    imgsz: int = 512,
    num_samples: int = 6,
) -> None:
    """
    Computes genuine Grad-CAM activation heatmaps from the last backbone/neck
    convolutional layer of the YOLO12 PyTorch model on high-confidence detections.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pick images with highest-confidence detections
    scored = []
    for img_id, dets in preds_by_img.items():
        if dets:
            scored.append((max(d["conf"] for d in dets), img_id, dets))
    scored.sort(reverse=True)
    selected = scored[:num_samples]
    if not selected:
        return

    nn_model = model.model
    nn_model.eval()
    for p in nn_model.parameters():
        p.requires_grad_(True)

    # Hook ALL FPN scale layers feeding the Detect head (P3, P4, P5) so small cracks,
    # medium potholes, and large severe potholes all produce crisp non-zero Grad-CAM maps.
    detect_layer = nn_model.model[-1]
    from_indices = getattr(detect_layer, "f", [-2])
    if isinstance(from_indices, int):
        from_indices = [from_indices]
    target_layers = [nn_model.model[i] for i in from_indices]

    activations: dict[int, torch.Tensor] = {}
    gradients: dict[int, torch.Tensor] = {}
    hooks = []

    for idx_l, tl in enumerate(target_layers):
        def _make_fh(k):
            def _fh(_m, _inp, out):
                activations[k] = out
            return _fh
        def _make_bh(k):
            def _bh(_m, _gin, gout):
                gradients[k] = gout[0]
            return _bh
        hooks.append(tl.register_forward_hook(_make_fh(idx_l)))
        hooks.append(tl.register_full_backward_hook(_make_bh(idx_l)))

    panels = []
    try:
        for _, img_id, dets in selected:
            bgr = cv2.imread(str(test_img_dir / f"{img_id}.jpg"))
            if bgr is None:
                continue
            resized = cv2.resize(bgr, (imgsz, imgsz))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            x.requires_grad_(True)

            activations.clear()
            gradients.clear()
            nn_model.zero_grad()
            out = nn_model(x)
            raw = out[0] if isinstance(out, (tuple, list)) else out
            # Sum top-10 highest class scores for smooth, stable multi-scale gradients
            cls_scores = raw[:, 4:, :].reshape(-1)
            topk_vals, _ = torch.topk(cls_scores, k=min(10, cls_scores.numel()))
            score = topk_vals.sum()
            score.backward()

            fused_cam = np.zeros((imgsz, imgsz), dtype=np.float32)
            active_scales = 0
            for k in sorted(activations.keys()):
                if k not in gradients:
                    continue
                act = activations[k].detach()[0]
                grad = gradients[k].detach()[0]
                if float(grad.abs().sum()) <= 1e-12:
                    continue
                weights = grad.mean(dim=(1, 2), keepdim=True)
                cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
                if cam.max() > 0:
                    cam = cam / cam.max()
                    fused_cam += cv2.resize(cam, (imgsz, imgsz))
                    active_scales += 1

            if active_scales > 0:
                fused_cam = fused_cam / float(active_scales)
                if fused_cam.max() > 0:
                    fused_cam = fused_cam / fused_cam.max()

            heatmap = cv2.applyColorMap(np.uint8(255 * fused_cam), cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(resized, 0.55, heatmap, 0.45, 0)

            for d in [d for d in dets if d["conf"] >= 0.25][:5]:
                x1 = int((d["xc"] - d["w"] / 2) * imgsz)
                y1 = int((d["yc"] - d["h"] / 2) * imgsz)
                x2 = int((d["xc"] + d["w"] / 2) * imgsz)
                y2 = int((d["yc"] + d["h"] / 2) * imgsz)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(overlay, f"{ID_TO_NAME[d['cls_id']]} {d['conf']:.2f}", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            cv2.imwrite(str(out_dir / f"gradcam_{img_id}.jpg"), overlay)
            panels.append((cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), img_id))
    finally:
        for h in hooks:
            h.remove()

    if panels:
        cols = 3
        rn = (len(panels) + cols - 1) // cols
        fig, axes = plt.subplots(rn, cols, figsize=(13, 4.2 * rn))
        axes = np.atleast_1d(axes).flatten()
        for ax in axes:
            ax.axis("off")
        for ax, (im, img_id) in zip(axes, panels):
            ax.imshow(im)
            ax.set_title(f"Grad-CAM: {img_id[:20]}", fontsize=9)
        fig.suptitle("Grad-CAM Spatial Explanations on Pakistani Test Detections", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_dir / "gradcam_grid.png", dpi=150)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4: Evaluate E1/E2/E4, benchmark exports, and run error analysis + Grad-CAM.")
    parser.add_argument("--conf", type=float, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    review_dir = project_root / cfg["paths"]["manual_review_dir"]
    if (review_dir / "REVIEW_PENDING.txt").exists():
        print("BLOCKED: Human review of val & test labels is still pending (data/manual_review/REVIEW_PENDING.txt).")
        print("Do NOT run Phase 4 test evaluation until corrected labels are imported via scripts/08b_import_verified_labels.py.")
        return 2

    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    test_img_dir = dataset_dir / "images" / "test"
    test_lbl_dir = dataset_dir / "labels" / "test"
    runs_dir = project_root / cfg["paths"]["results_dir"] / "runs"
    exports_dir = project_root / cfg["paths"]["results_dir"] / "exports"
    out_dir = project_root / cfg["paths"]["results_dir"] / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)

    conf_eval = args.conf if args.conf is not None else cfg["annotation"]["default_conf_threshold"]
    imgsz = cfg["training"]["imgsz"]
    device = cfg["hardware"]["device"]

    test_images = sorted(test_img_dir.glob("*.jpg"))
    gt_by_img = load_yolo_gt_dir(test_img_dir, test_lbl_dir)
    sample_img = cv2.imread(str(test_images[0])) if test_images else np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    from ultralytics import YOLO

    # Gather E2 seed checkpoints
    e2_weights = sorted(runs_dir.glob("E2_yolo12s_seed*/weights/best.pt"))
    e4_weights = sorted(runs_dir.glob("E4_yolo12n_seed*/weights/best.pt"))
    if not e2_weights:
        print("ERROR: No E2 trained checkpoints found under results/runs/E2_yolo12s_seed*/weights/best.pt")
        return 1

    comparison_rows = []

    # Load E1 domain gap metrics if already computed
    e1_json = out_dir / "E1_domain_gap" / "e1_metrics.json"
    if e1_json.exists():
        e1_m = json.loads(e1_json.read_text(encoding="utf-8"))
        ov = e1_m["overall"]
        comparison_rows.append(
            {
                "experiment": "E1_RDD2022_ZeroShot",
                "precision": ov["precision_micro"],
                "recall": ov["recall_micro"],
                "f1": ov["f1_micro"],
                "mAP50": ov["mAP50"],
                "mAP50_95": ov["mAP50_95"],
            }
        )

    # Evaluate each E2 seed on human-verified test set
    e2_seed_metrics = []
    best_e2_map50 = -1.0
    best_e2_tuple = None  # (weights_path, model, preds, metrics)

    for wp in e2_weights:
        seed_tag = wp.parent.parent.name
        print(f"\n[Phase 4] Evaluating {seed_tag} on Pakistani test set ({len(test_images)} images)...")
        m = YOLO(str(wp))
        preds = predict_model_on_dir(m, test_images, imgsz=imgsz, device=device, batch_size=cfg["training"]["batch"])
        met = compute_coco_and_prf_metrics(gt_by_img, preds, ID_TO_NAME, conf_eval=conf_eval)
        (out_dir / f"{seed_tag}_test_metrics.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
        pd.DataFrame(met["per_class"]).to_csv(out_dir / f"{seed_tag}_per_class.csv", index=False)

        ov = met["overall"]
        row = {
            "experiment": seed_tag,
            "precision": ov["precision_micro"],
            "recall": ov["recall_micro"],
            "f1": ov["f1_micro"],
            "mAP50": ov["mAP50"],
            "mAP50_95": ov["mAP50_95"],
        }
        e2_seed_metrics.append(row)
        comparison_rows.append(row)

        if ov["mAP50"] > best_e2_map50:
            best_e2_map50 = ov["mAP50"]
            best_e2_tuple = (wp, m, preds, met)

    # Compute E2 multi-seed mean +/- std
    e2_df = pd.DataFrame(e2_seed_metrics)
    e2_agg = {
        "experiment": f"E2_YOLOv12s_Mean(n={len(e2_df)})",
        "precision": round(float(e2_df["precision"].mean()), 4),
        "recall": round(float(e2_df["recall"].mean()), 4),
        "f1": round(float(e2_df["f1"].mean()), 4),
        "mAP50": round(float(e2_df["mAP50"].mean()), 4),
        "mAP50_95": round(float(e2_df["mAP50_95"].mean()), 4),
        "mAP50_std": round(float(e2_df["mAP50"].std(ddof=1)) if len(e2_df) > 1 else 0.0, 4),
        "f1_std": round(float(e2_df["f1"].std(ddof=1)) if len(e2_df) > 1 else 0.0, 4),
    }
    (out_dir / "E2_test_multiseed_aggregate.json").write_text(json.dumps(e2_agg, indent=2), encoding="utf-8")

    # Optional E4 lightweight variant
    benchmarks = []
    for wp in e4_weights:
        tag = wp.parent.parent.name
        print(f"\n[Phase 4] Evaluating {tag} on Pakistani test set...")
        m4 = YOLO(str(wp))
        p4 = predict_model_on_dir(m4, test_images, imgsz=imgsz, device=device, batch_size=cfg["training"]["batch"])
        met4 = compute_coco_and_prf_metrics(gt_by_img, p4, ID_TO_NAME, conf_eval=conf_eval)
        (out_dir / f"{tag}_test_metrics.json").write_text(json.dumps(met4, indent=2), encoding="utf-8")
        pd.DataFrame(met4["per_class"]).to_csv(out_dir / f"{tag}_per_class.csv", index=False)
        ov4 = met4["overall"]
        comparison_rows.append(
            {
                "experiment": tag,
                "precision": ov4["precision_micro"],
                "recall": ov4["recall_micro"],
                "f1": ov4["f1_micro"],
                "mAP50": ov4["mAP50"],
                "mAP50_95": ov4["mAP50_95"],
            }
        )
        bm4 = benchmark_pytorch_model(m4, sample_img, imgsz, device, wp)
        bm4["model"] = tag
        benchmarks.append(bm4)
        for eb4 in export_and_benchmark_onnx_tflite(m4, wp, imgsz, exports_dir):
            eb4["model"] = tag
            benchmarks.append(eb4)

    # Save experiment comparison table + chart
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(out_dir / "experiment_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_cols = ["precision", "recall", "f1", "mAP50", "mAP50_95"]
    comp_df.set_index("experiment")[plot_cols].plot(kind="bar", ax=ax, width=0.75)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Pakistani Test Set Performance Comparison (E1 vs E2 vs E4)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "experiment_comparison.png", dpi=150)
    plt.close(fig)

    # Deep analysis on best E2 checkpoint:
    assert best_e2_tuple is not None
    best_wp, best_model, best_preds, best_met = best_e2_tuple

    # 1. Benchmark PyTorch + ONNX + TFLite
    print("\n[Phase 4] Benchmarking PyTorch, ONNX, and TFLite (batch=1) on CPU...")
    bm_pt = benchmark_pytorch_model(best_model, sample_img, imgsz, device, best_wp)
    bm_pt["model"] = best_wp.parent.parent.name
    benchmarks.insert(0, bm_pt)
    export_bms = export_and_benchmark_onnx_tflite(best_model, best_wp, imgsz, exports_dir)
    for eb in export_bms:
        eb["model"] = best_wp.parent.parent.name
        benchmarks.append(eb)
    pd.DataFrame(benchmarks).to_csv(out_dir / "deployment_benchmarks.csv", index=False)

    # 2. Confusion matrix
    cm = np.array(best_met["confusion_matrix"])
    plot_confusion_matrix(cm, out_dir / "confusion_matrix_best_e2.png", f"Confusion Matrix — {best_wp.parent.parent.name} (Test Set)")
    pd.DataFrame(cm, index=["pothole", "severe_pothole", "crack", "background"], columns=["pothole", "severe_pothole", "crack", "background"]).to_csv(
        out_dir / "confusion_matrix_best_e2.csv"
    )

    # 3. FP & FN galleries
    plot_error_gallery(best_met["fp_examples"], test_img_dir, out_dir / "gallery_false_positives.png", mode="FP")
    plot_error_gallery(best_met["fn_examples"], test_img_dir, out_dir / "gallery_false_negatives.png", mode="FN")

    # 4. Slice-based error analysis (small/clustered potholes, shadows, lane markings)
    slice_df = compute_slice_analysis(gt_by_img, best_preds, test_img_dir, conf_eval=conf_eval)
    slice_df.to_csv(out_dir / "slice_error_analysis.csv", index=False)

    # 5. Grad-CAM heatmaps
    print("[Phase 4] Generating Grad-CAM heatmaps on test detections...")
    generate_gradcam_heatmaps(best_model, test_img_dir, best_preds, out_dir / "gradcam", imgsz=imgsz)

    print("\n=== PHASE 4 EVALUATION & ANALYSIS COMPLETE ===")
    print("\nExperiment Comparison:")
    print(comp_df.to_string(index=False))
    print("\nDeployment Benchmarks:")
    print(pd.DataFrame(benchmarks).to_string(index=False))
    print("\nSlice Error Analysis:")
    print(slice_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
