"""
06_anonymize_privacy.py
Phase 1 Step 7: Blurs human faces and vehicle license/number plates before
storing images into the final cleaned dataset (data/cleaned/).

Detectors used (100% local, reproducible, zero external API calls):
  1. Faces: OpenCV Zoo YuNet neural face detector (cv2.FaceDetectorYN,
     models/yunet/face_detection_yunet_2023mar.onnx, MIT licence, OpenCV 5.1 compatible)
  2. Number plates: Contour + stroke-gradient Pakistani license plate detector
     tuned for white/yellow/green rectangular plates in the vehicle band.
  3. Anonymization: Pixelation + strong Gaussian blur (kernel 51x51) with 15% padding.

Outputs:
  - Anonymized images in data/cleaned/<image_id>.jpg
  - Updated data/sources.csv (status="usable")
  - results/phase1/privacy_report.json
  - results/phase1/privacy_samples.png (visual audit grid)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils_io import load_config, write_sources_all


def load_yunet_detector(project_root: Path, score_threshold: float = 0.55):
    model_path = project_root / "models" / "yunet" / "face_detection_yunet_2023mar.onnx"
    if not model_path.exists() or model_path.stat().st_size < 100_000:
        raise FileNotFoundError(f"YuNet face detector model missing at {model_path}")
    return cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (640, 640),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=500,
    )


def detect_faces_yunet(detector, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, w = bgr.shape[:2]
    # Run YuNet at max 960px wide for speed & accuracy on small street faces
    scale = min(1.0, 960.0 / max(w, h))
    rw, rh = max(32, int(w * scale)), max(32, int(h * scale))
    small = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    detector.setInputSize((rw, rh))
    _, faces = detector.detect(small)
    boxes: list[tuple[int, int, int, int]] = []
    if faces is not None and len(faces) > 0:
        inv = 1.0 / scale
        for f in faces:
            x, y, bw, bh = f[:4]
            boxes.append((int(x * inv), int(y * inv), int(bw * inv), int(bh * inv)))
    return boxes


def detect_pakistani_plate_contours(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Rectangular license plate detector tuned for Pakistani front/rear plates
    (aspect ratio 1.8..5.2, bright/white/yellow/green background with dark text strokes,
    located in the middle-to-lower vehicle band of street-level images).
    """
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.25), int(h * 0.94)
    roi = bgr[y0:y1, :]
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
        patch_g = gray[y:y + bh, x:x + bw]
        patch_s = hsv[y:y + bh, x:x + bw, 1]
        if float(np.mean(patch_g)) < 95.0 or float(np.std(patch_g)) < 28.0 or float(np.mean(patch_s)) > 110.0:
            continue
        boxes.append((x, y + y0, bw, bh))
    return boxes


def blur_region(img: np.ndarray, box: tuple[int, int, int, int], pad_ratio: float, ksize: int) -> None:
    h, w = img.shape[:2]
    x, y, bw, bh = box
    px = int(bw * pad_ratio)
    py = int(bh * pad_ratio)
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(w, x + bw + px)
    y2 = min(h, y + bh + py)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    k = ksize if ksize % 2 == 1 else ksize + 1
    k = min(k, max(3, (min(roi.shape[0], roi.shape[1]) // 2) * 2 + 1))
    small_w = max(2, (x2 - x1) // 8)
    small_h = max(2, (y2 - y1) // 8)
    pix = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    pix = cv2.resize(pix, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    blurred = cv2.GaussianBlur(pix, (k, k), 0)
    img[y1:y2, x1:x2] = blurred


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    p_cfg = cfg["privacy"]
    sources_csv = project_root / cfg["paths"]["sources_csv"]
    cleaned_dir = project_root / cfg["paths"]["cleaned_dir"]
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    out_dir = project_root / cfg["paths"]["results_dir"] / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    face_detector = load_yunet_detector(project_root, score_threshold=0.55)
    print("[Privacy] Loaded OpenCV Zoo YuNet neural face detector (cv2.FaceDetectorYN)")

    with open(sources_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    targets = [r for r in rows if r.get("status") in ("kept_pre_privacy", "usable")]
    print(f"[Privacy] Anonymizing {len(targets)} cleaned images (faces + license plates)...")

    total_faces = 0
    total_plates = 0
    images_with_blur = 0
    sample_previews: list[tuple[np.ndarray, str]] = []

    for idx, row in enumerate(rows):
        if row.get("status") not in ("kept_pre_privacy", "usable"):
            continue
        raw_path = project_root / row["local_path"]
        if not raw_path.exists():
            row["status"] = "rejected"
            row["reject_reason"] = "missing_raw_before_privacy"
            continue

        bgr = cv2.imread(str(raw_path))
        if bgr is None:
            continue

        face_boxes = detect_faces_yunet(face_detector, bgr)
        plate_boxes = detect_pakistani_plate_contours(bgr)

        for fb in face_boxes:
            blur_region(bgr, fb, p_cfg["box_pad_ratio"], p_cfg["blur_kernel_size"])
        for pb in plate_boxes:
            blur_region(bgr, pb, p_cfg["box_pad_ratio"], p_cfg["blur_kernel_size"])

        if face_boxes or plate_boxes:
            images_with_blur += 1
            total_faces += len(face_boxes)
            total_plates += len(plate_boxes)
            # Prioritize showing samples with faces + plates in audit grid
            if len(sample_previews) < 9 and (face_boxes or len(sample_previews) < 4):
                vis = bgr.copy()
                for x, y, bw, bh in face_boxes:
                    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                for x, y, bw, bh in plate_boxes:
                    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 165, 255), 2)
                rgb = cv2.cvtColor(cv2.resize(vis, (360, 240)), cv2.COLOR_BGR2RGB)
                sample_previews.append((rgb, f"{row['city']} (Faces:{len(face_boxes)}, Plates:{len(plate_boxes)})"))

        out_file = cleaned_dir / f"{row['image_id']}.jpg"
        cv2.imwrite(str(out_file), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        row["status"] = "usable"

        if (idx + 1) % 300 == 0:
            print(f"  [Privacy] Processed {idx + 1}/{len(rows)} rows (faces={total_faces}, plates={total_plates})")

    write_sources_all(sources_csv, rows)

    usable_count = sum(1 for r in rows if r.get("status") == "usable")
    report = {
        "usable_images_anonymized": usable_count,
        "images_with_regions_blurred": images_with_blur,
        "total_face_regions_blurred": total_faces,
        "total_plate_regions_blurred": total_plates,
        "face_detector": "OpenCV Zoo YuNet (face_detection_yunet_2023mar.onnx, score>=0.55)",
        "plate_detector": "Contour + Sobel-X stroke density Pakistani plate detector",
    }
    with open(out_dir / "privacy_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if sample_previews:
        cols = 3
        r_cnt = (len(sample_previews) + cols - 1) // cols
        fig, axes = plt.subplots(r_cnt, cols, figsize=(12, 3.6 * r_cnt))
        axes = np.atleast_1d(axes).flatten()
        for ax in axes:
            ax.axis("off")
        for ax, (im, title) in zip(axes, sample_previews):
            ax.imshow(im)
            ax.set_title(title, fontsize=9)
        fig.suptitle("Privacy Anonymization Audit (Green=YuNet Blurred Face, Orange=Blurred Plate)", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_dir / "privacy_samples.png", dpi=150)
        plt.close(fig)

    print(f"[Privacy] Done! {json.dumps(report, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
