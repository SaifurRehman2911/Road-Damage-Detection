"""
inference.py — High-performance raw ONNX Runtime detector (no Ultralytics wrapper at runtime).
Features:
  - Exact Ultralytics letterbox (640x640, pad color 114) matching PyTorch preprocessing
  - Thread-local preallocated float32 input buffer [1, 3, 640, 640] (zero per-request malloc)
  - Tuned ORT SessionOptions (ORT_ENABLE_ALL, ORT_SEQUENTIAL, configurable intra_op_num_threads)
  - Vectorized class-aware NumPy NMS
  - Fast startup warmup on dummy image
  - ThreadPoolExecutor(max_workers=2) for responsive async FastAPI serving
"""
from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .severity import classify_detection_severity, compute_primary_damage_type, compute_worst_severity

BOX_COLORS = {
    "pothole": (0, 185, 255),        # Amber-yellow (BGR)
    "severe_pothole": (40, 40, 235), # Red (BGR)
    "speed_breaker": (40, 175, 65),  # Green (BGR)
    "unpaved_road": (0, 130, 240),   # Orange (BGR)
}


@dataclass
class InferenceResult:
    detections: list[dict[str, Any]]
    worst_severity: str
    primary_damage_type: str
    model_ms: float
    preprocess_ms: float
    postprocess_ms: float
    annotated_jpeg: bytes
    img_width: int
    img_height: int


def letterbox(
    bgr: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, int, int]:
    """Exact Ultralytics square letterbox returning (padded_bgr, scale, pad_left, pad_top)."""
    h, w = bgr.shape[:2]
    scale = min(new_shape / float(h), new_shape / float(w))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    dw = (new_shape - new_w) / 2.0
    dh = (new_shape - new_h) / 2.0

    if (w, h) != (new_w, new_h):
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


def fast_nms_numpy(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.50,
    max_det: int = 100,
) -> np.ndarray:
    """Fast vectorized class-aware NMS in pure NumPy using coordinate offset."""
    if len(scores) == 0:
        return np.empty(0, dtype=np.int64)
    # Offset each class by 4096px so NMS operates per-class in one vectorized pass
    offsets = class_ids.astype(np.float32) * 4096.0
    x1 = boxes_xyxy[:, 0] + offsets
    y1 = boxes_xyxy[:, 1] + offsets
    x2 = boxes_xyxy[:, 2] + offsets
    y2 = boxes_xyxy[:, 3] + offsets
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return np.array(keep, dtype=np.int64)


def draw_detections(bgr: np.ndarray, detections: list[dict[str, Any]]) -> bytes:
    """Draws crisp bounding boxes with class, severity, and confidence %, returns JPEG bytes."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    thick = max(2, int(round(max(w, h) / 420.0)))
    font_scale = max(0.50, min(0.85, max(w, h) / 1450.0))

    for det in detections:
        x1, y1, x2, y2 = det["box_px"]
        cname = det["class_name"]
        sev = det.get("severity")
        conf_pct = int(round(det["confidence"] * 100))
        color = BOX_COLORS.get(cname, (255, 200, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)

        label = f"{cname}"
        if sev:
            label += f" [{sev}]"
        label += f" {conf_pct}%"

        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thick - 1))
        ty = max(th + 8, y1)
        cv2.rectangle(vis, (x1, ty - th - 8), (min(w, x1 + tw + 10), ty + 2), color, -1)
        cv2.putText(
            vis, label, (x1 + 5, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), max(1, thick - 1), cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise RuntimeError("Failed to encode annotated JPEG")
    return buf.tobytes()


class RoadHazardONNXEngine:
    def __init__(
        self,
        onnx_path: str | Path,
        class_names: dict[int, str],
        severity_thresholds: dict[str, float],
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        nms_iou_threshold: float = 0.50,
        max_det: int = 100,
        intra_op_threads: int = 6,
        inter_op_threads: int = 1,
        worker_threads: int = 2,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")
        self.class_names = class_names
        self.severity_thresholds = severity_thresholds
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.max_det = int(max_det)
        self.intra_op_threads = int(intra_op_threads)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.intra_op_num_threads = self.intra_op_threads
        sess_opts.inter_op_num_threads = int(inter_op_threads)
        try:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "1")
        except Exception:
            pass

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self._tls = threading.local()
        self._executor = ThreadPoolExecutor(max_workers=worker_threads, thread_name_prefix="onnx-infer")
        self.warmup_ms = 0.0

    def _get_buffer(self) -> np.ndarray:
        buf = getattr(self._tls, "input_buf", None)
        if buf is None:
            buf = np.empty((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
            self._tls.input_buf = buf
        return buf

    def warmup(self) -> float:
        t0 = time.perf_counter()
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        self.session.run([self.output_name], {self.input_name: dummy})
        self.warmup_ms = (time.perf_counter() - t0) * 1000.0
        return self.warmup_ms

    def predict_bgr(self, bgr: np.ndarray, draw_annotated: bool = True) -> InferenceResult:
        h, w = bgr.shape[:2]

        # 1) Preprocess into preallocated buffer
        t0 = time.perf_counter()
        padded, scale, pad_l, pad_t = letterbox(bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        buf = self._get_buffer()
        np.multiply(rgb.transpose(2, 0, 1), (1.0 / 255.0), out=buf[0], casting="unsafe")
        preprocess_ms = (time.perf_counter() - t0) * 1000.0

        # 2) Pure ONNX Runtime inference
        t1 = time.perf_counter()
        raw_out = self.session.run([self.output_name], {self.input_name: buf})[0]
        model_ms = (time.perf_counter() - t1) * 1000.0

        # 3) Postprocess: decode [1, 4+nc, 8400] -> NMS -> un-letterbox -> severity
        t2 = time.perf_counter()
        preds = raw_out[0].T  # (8400, 4 + nc)
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]

        mask = confs >= self.conf_threshold
        detections: list[dict[str, Any]] = []
        if np.any(mask):
            p_filt = preds[mask, :4]
            c_filt = confs[mask]
            id_filt = cls_ids[mask]

            # [cx, cy, bw, bh] -> [x1, y1, x2, y2] in 640px letterbox space
            half_w = p_filt[:, 2] * 0.5
            half_h = p_filt[:, 3] * 0.5
            boxes_xyxy = np.stack(
                [p_filt[:, 0] - half_w, p_filt[:, 1] - half_h, p_filt[:, 0] + half_w, p_filt[:, 1] + half_h],
                axis=1,
            )
            keep = fast_nms_numpy(boxes_xyxy, c_filt, id_filt, self.nms_iou_threshold, self.max_det)
            inv_scale = 1.0 / scale
            for idx in keep:
                bx1 = float(np.clip((boxes_xyxy[idx, 0] - pad_l) * inv_scale, 0.0, w))
                by1 = float(np.clip((boxes_xyxy[idx, 1] - pad_t) * inv_scale, 0.0, h))
                bx2 = float(np.clip((boxes_xyxy[idx, 2] - pad_l) * inv_scale, 0.0, w))
                by2 = float(np.clip((boxes_xyxy[idx, 3] - pad_t) * inv_scale, 0.0, h))
                bw_n = max(0.0, (bx2 - bx1) / float(w))
                bh_n = max(0.0, (by2 - by1) / float(h))
                if bw_n < 0.002 or bh_n < 0.002:
                    continue
                xc_n = ((bx1 + bx2) * 0.5) / float(w)
                yc_n = ((by1 + by2) * 0.5) / float(h)
                raw_cls = self.class_names.get(int(id_filt[idx]), str(int(id_filt[idx])))
                final_cls, sev = classify_detection_severity(raw_cls, xc_n, yc_n, bw_n, bh_n, self.severity_thresholds)
                detections.append(
                    {
                        "class_id": int(id_filt[idx]),
                        "raw_class_name": raw_cls,
                        "class_name": final_cls,
                        "confidence": round(float(c_filt[idx]), 4),
                        "severity": sev,
                        "ai_label": "AI estimate, unverified",
                        "box_norm": [round(xc_n, 5), round(yc_n, 5), round(bw_n, 5), round(bh_n, 5)],
                        "box_px": [int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))],
                        "area_ratio": round(bw_n * bh_n, 5),
                    }
                )

        annotated_jpeg = draw_detections(bgr, detections) if draw_annotated else b""
        postprocess_ms = (time.perf_counter() - t2) * 1000.0

        return InferenceResult(
            detections=detections,
            worst_severity=compute_worst_severity(detections),
            primary_damage_type=compute_primary_damage_type(detections),
            model_ms=round(model_ms, 2),
            preprocess_ms=round(preprocess_ms, 2),
            postprocess_ms=round(postprocess_ms, 2),
            annotated_jpeg=annotated_jpeg,
            img_width=w,
            img_height=h,
        )

    async def predict_bgr_async(self, bgr: np.ndarray, draw_annotated: bool = True) -> InferenceResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.predict_bgr, bgr, draw_annotated)

    def close(self) -> None:
        self._executor.shutdown(wait=False)
