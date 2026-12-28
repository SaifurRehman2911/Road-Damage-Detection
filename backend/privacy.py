"""
privacy.py — Reuses the project's YuNet face + Pakistani license-plate anonymization
from scripts/06_anonymize_privacy.py, strips all EXIF metadata, and generates
stored anonymized JPEGs, annotated JPEGs, and 320px thumbnails.
Never writes an unblurred original image to permanent disk.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .inference import draw_detections


class PrivacyAnonymizer:
    def __init__(
        self,
        yunet_model_path: str | Path,
        face_score_threshold: float = 0.55,
        pad_ratio: float = 0.15,
        blur_kernel: int = 51,
    ) -> None:
        self.yunet_path = Path(yunet_model_path)
        self.score_threshold = float(face_score_threshold)
        self.pad_ratio = float(pad_ratio)
        self.blur_kernel = int(blur_kernel)
        self._lock = threading.Lock()
        self._detector = None
        if self.yunet_path.exists() and self.yunet_path.stat().st_size >= 100_000:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                (640, 640),
                score_threshold=self.score_threshold,
                nms_threshold=0.3,
                top_k=500,
            )

    def detect_faces(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self._detector is None:
            return []
        h, w = bgr.shape[:2]
        scale = min(1.0, 960.0 / max(w, h))
        rw, rh = max(32, int(w * scale)), max(32, int(h * scale))
        small = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        with self._lock:
            self._detector.setInputSize((rw, rh))
            _, faces = self._detector.detect(small)
        boxes: list[tuple[int, int, int, int]] = []
        if faces is not None and len(faces) > 0:
            inv = 1.0 / scale
            for f in faces:
                x, y, bw, bh = f[:4]
                boxes.append((int(x * inv), int(y * inv), int(bw * inv), int(bh * inv)))
        return boxes

    @staticmethod
    def detect_plates(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Exact contour + stroke-gradient Pakistani plate detector from scripts/06_anonymize_privacy.py."""
        h, w = bgr.shape[:2]
        y0, y1 = int(h * 0.25), int(h * 0.94)
        roi = bgr[y0:y1, :]
        if roi.size == 0:
            return []
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = cv2.convertScaleAbs(grad_x)
        blur = cv2.GaussianBlur(grad_x, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kw = max(13, int(w * 0.022))
        kh = max(3, int(h * 0.008))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        closed = cv2.erode(closed, None, iterations=1)
        closed = cv2.dilate(closed, None, iterations=1)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        min_pw = max(24, int(w * 0.025))
        max_pw = int(w * 0.24)
        min_ph = max(10, int(h * 0.015))
        max_ph = int(h * 0.11)

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if not (min_pw <= bw <= max_pw and min_ph <= bh <= max_ph):
                continue
            ar = bw / float(bh)
            if not (1.8 <= ar <= 5.2):
                continue
            area = cv2.contourArea(cnt)
            if area / float(bw * bh) < 0.45:
                continue
            patch_g = gray[y : y + bh, x : x + bw]
            patch_s = hsv[y : y + bh, x : x + bw, 1]
            if float(np.mean(patch_g)) < 95.0 or float(np.std(patch_g)) < 28.0 or float(np.mean(patch_s)) > 110.0:
                continue
            boxes.append((x, y + y0, bw, bh))
        return boxes

    def _blur_region(self, img: np.ndarray, box: tuple[int, int, int, int]) -> None:
        h, w = img.shape[:2]
        x, y, bw, bh = box
        px, py = int(bw * self.pad_ratio), int(bh * self.pad_ratio)
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(w, x + bw + px), min(h, y + bh + py)
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        k = self.blur_kernel if self.blur_kernel % 2 == 1 else self.blur_kernel + 1
        k = min(k, max(3, (min(roi.shape[0], roi.shape[1]) // 2) * 2 + 1))
        sw, sh = max(2, (x2 - x1) // 8), max(2, (y2 - y1) // 8)
        pix = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
        pix = cv2.resize(pix, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (k, k), 0)

    def anonymize_bgr(self, bgr: np.ndarray) -> tuple[np.ndarray, int, int]:
        out = bgr.copy()
        faces = self.detect_faces(out)
        plates = self.detect_plates(out)
        for fb in faces:
            self._blur_region(out, fb)
        for pb in plates:
            self._blur_region(out, pb)
        return out, len(faces), len(plates)


def resize_long_edge(bgr: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return bgr
    scale = max_edge / float(longest)
    return cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def save_anonymized_artifacts(
    anonymizer: PrivacyAnonymizer,
    bgr: np.ndarray,
    detections: list[dict],
    img_path: Path,
    thumb_path: Path,
    annotated_path: Path,
    max_long_edge: int = 1280,
    thumb_edge: int = 320,
    jpeg_quality: int = 82,
) -> tuple[int, int]:
    """
    Runs YuNet face + plate blur, strips EXIF (OpenCV JPEG encode writes zero EXIF!),
    saves anonymized full image, anonymized annotated image, and 320px thumbnail.
    """
    anon_bgr, n_faces, n_plates = anonymizer.anonymize_bgr(bgr)
    stored = resize_long_edge(anon_bgr, max_long_edge)
    cv2.imwrite(str(img_path), stored, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])

    thumb = resize_long_edge(anon_bgr, thumb_edge)
    cv2.imwrite(str(thumb_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 78])

    # Re-render annotated boxes onto anonymized copy so annotated image also never leaks faces/plates
    ann_bytes = draw_detections(anon_bgr, detections)
    annotated_path.write_bytes(ann_bytes)
    return n_faces, n_plates
