"""
seed_demo_lahore.py — Seeds 10 clearly labeled DEMO SAMPLE reports across Lahore
using real road images from app/tests/data/, real ONNX inference, and real YuNet
face + Pakistani number-plate anonymization.

Also exports app/DEMO/lahore_sample_reports.json for the deliverables folder.
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from backend.config import ANNOTATED_DIR, IMAGES_DIR, THUMBS_DIR, get_settings
from backend.db import Report, make_engine, make_session_factory
from backend.exif_utils import validate_and_decode_image
from backend.inference import RoadHazardONNXEngine
from backend.privacy import PrivacyAnonymizer, save_anonymized_artifacts

SAMPLE_DIR = PROJ_ROOT / "tests" / "data"
DEMO_DIR = PROJ_ROOT / "docs" / "demo"

LAHORE_SAMPLES = [
    {
        "title": "UET Lahore Main Gate (GT Road)",
        "lat": 31.5790,
        "lng": 74.3562,
        "status": "verified",
        "confirmations": 4,
        "hours_ago": 2,
        "notes": "[DEMO SAMPLE] Surface deterioration near UET Lahore Gate 1 on GT Road eastbound lane.",
    },
    {
        "title": "Mall Road near Charing Cross",
        "lat": 31.5588,
        "lng": 74.3260,
        "status": "unverified",
        "confirmations": 2,
        "hours_ago": 5,
        "notes": "[DEMO SAMPLE] Reported road irregularity near Punjab Assembly / Charing Cross intersection.",
    },
    {
        "title": "Liberty Market Roundabout",
        "lat": 31.5110,
        "lng": 74.3422,
        "status": "verified",
        "confirmations": 3,
        "hours_ago": 8,
        "notes": "[DEMO SAMPLE] Heavy traffic wear approaching Liberty Roundabout service lane.",
    },
    {
        "title": "Canal Bank Road (Punjab University Underpass)",
        "lat": 31.5015,
        "lng": 74.3075,
        "status": "unverified",
        "confirmations": 1,
        "hours_ago": 11,
        "notes": "[DEMO SAMPLE] Road surface defect near Campus Bridge / Canal Bank Road.",
    },
    {
        "title": "Johar Town Main Boulevard (Expo Centre)",
        "lat": 31.4697,
        "lng": 74.2728,
        "status": "unverified",
        "confirmations": 2,
        "hours_ago": 15,
        "notes": "[DEMO SAMPLE] Commuter report near Expo Centre Johar Town corridor.",
    },
    {
        "title": "DHA Phase 5 Main Boulevard",
        "lat": 31.4628,
        "lng": 74.4090,
        "status": "repaired",
        "confirmations": 5,
        "hours_ago": 26,
        "notes": "[DEMO SAMPLE] Marked repaired after municipal patching in DHA Phase 5.",
    },
    {
        "title": "Model Town Link Road",
        "lat": 31.4805,
        "lng": 74.3168,
        "status": "verified",
        "confirmations": 3,
        "hours_ago": 30,
        "notes": "[DEMO SAMPLE] Speed-calming / surface hazard along Model Town Link Road.",
    },
    {
        "title": "Gulberg Main Boulevard (MM Alam Junction)",
        "lat": 31.5159,
        "lng": 74.3516,
        "status": "unverified",
        "confirmations": 1,
        "hours_ago": 36,
        "notes": "[DEMO SAMPLE] Urban asphalt hazard reported near Gulberg III.",
    },
    {
        "title": "Shahdara Chowk (Ravi Bridge Approach)",
        "lat": 31.6164,
        "lng": 74.2932,
        "status": "verified",
        "confirmations": 6,
        "hours_ago": 44,
        "notes": "[DEMO SAMPLE] High-traffic truck route road damage near Shahdara flyover.",
    },
    {
        "title": "Lahore Ring Road (Bhatta Chowk Interchange)",
        "lat": 31.4944,
        "lng": 74.4152,
        "status": "unverified",
        "confirmations": 2,
        "hours_ago": 52,
        "notes": "[DEMO SAMPLE] Approach ramp wear near Bhatta Chowk interchange.",
    },
]


def seed_lahore_demo(clear_existing_demo: bool = True) -> list[dict]:
    cfg = get_settings()
    engine = make_engine(cfg["runtime"]["db_path"])
    SessionLocal = make_session_factory(engine)
    m_cfg = cfg["models"][cfg["runtime"]["model_mode"]]
    detector = RoadHazardONNXEngine(
        onnx_path=m_cfg["onnx_abs"],
        class_names=cfg["classes"],
        severity_thresholds=cfg["severity"],
        imgsz=cfg["inference"]["imgsz"],
        conf_threshold=cfg["inference"]["conf_threshold"],
        nms_iou_threshold=cfg["inference"]["nms_iou_threshold"],
        max_det=cfg["inference"]["max_detections"],
        intra_op_threads=cfg["runtime"]["intra_op_threads"],
        inter_op_threads=cfg["inference"]["inter_op_threads"],
        worker_threads=1,
    )
    detector.warmup()
    anonymizer = PrivacyAnonymizer(
        yunet_model_path=cfg["privacy"]["yunet_abs"],
        face_score_threshold=cfg["privacy"]["face_score_threshold"],
        pad_ratio=cfg["privacy"]["blur_pad_ratio"],
        blur_kernel=cfg["privacy"]["blur_kernel"],
    )

    preferred = [
        "demo_ext_rdd_India_India_000544.jpg",
        "ext_rdd_India_India_000011.jpg",
        "demo_ext_rdd_India_India_000781.jpg",
        "demo_ext_rdd_India_India_001142.jpg",
        "ext_rdd_India_India_000057.jpg",
        "demo_ext_rdd_India_India_001561.jpg",
        "ext_rdd_India_India_000130.jpg",
        "demo_ext_rdd_India_India_002487.jpg",
        "kartaview_006dcfcf28f7.jpg",
        "kartaview_0071de579a5a.jpg",
    ]
    imgs = [SAMPLE_DIR / name for name in preferred if (SAMPLE_DIR / name).exists()]
    if len(imgs) < len(LAHORE_SAMPLES):
        fallback = sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and p not in imgs)
        imgs.extend(fallback[: len(LAHORE_SAMPLES) - len(imgs)])
    assert len(imgs) >= len(LAHORE_SAMPLES), f"Need at least {len(LAHORE_SAMPLES)} images in {SAMPLE_DIR}"

    db = SessionLocal()
    exported = []
    now = datetime.now(timezone.utc)
    try:
        if clear_existing_demo:
            db.query(Report).delete()
            db.commit()

        for idx, (loc, img_path) in enumerate(zip(LAHORE_SAMPLES, imgs), start=1):
            bgr, _ = validate_and_decode_image(img_path.read_bytes())
            inf = detector.predict_bgr(bgr, draw_annotated=False)
            fname = f"demo_lahore_{idx:02d}_{uuid.uuid4().hex[:8]}.jpg"
            u_cfg = cfg["uploads"]
            n_faces, n_plates = save_anonymized_artifacts(
                anonymizer,
                bgr,
                inf.detections,
                IMAGES_DIR / fname,
                THUMBS_DIR / fname,
                ANNOTATED_DIR / fname,
                max_long_edge=u_cfg["max_stored_long_edge"],
                thumb_edge=u_cfg["thumbnail_long_edge"],
                jpeg_quality=u_cfg["jpeg_quality"],
            )
            max_conf = max((d["confidence"] for d in inf.detections), default=0.0)
            ts = now - timedelta(hours=loc["hours_ago"])
            rep = Report(
                latitude=loc["lat"],
                longitude=loc["lng"],
                accuracy_m=10.0,
                location_source="pin",
                damage_type=inf.primary_damage_type,
                worst_severity=inf.worst_severity,
                max_confidence=round(float(max_conf), 4),
                detections_json=json.dumps(inf.detections),
                notes=loc["notes"],
                status=loc["status"],
                confirmations=loc["confirmations"],
                model_id=m_cfg["id"],
                image_filename=fname,
                thumb_filename=fname,
                annotated_filename=fname,
                privacy_status="anonymized",
                faces_blurred=n_faces,
                plates_blurred=n_plates,
                is_demo=True,
                created_at=ts,
                updated_at=ts,
            )
            db.add(rep)
            db.commit()
            db.refresh(rep)
            exported.append(
                {
                    "id": rep.id,
                    "label": "DEMO SAMPLE",
                    "location_name": loc["title"],
                    "source_sample_image": img_path.name,
                    "latitude": rep.latitude,
                    "longitude": rep.longitude,
                    "damage_type": rep.damage_type,
                    "worst_severity": rep.worst_severity,
                    "max_confidence": rep.max_confidence,
                    "num_detections": len(inf.detections),
                    "status": rep.status,
                    "confirmations": rep.confirmations,
                    "faces_blurred": n_faces,
                    "plates_blurred": n_plates,
                    "model_ms": inf.model_ms,
                    "notes": rep.notes,
                }
            )
    finally:
        db.close()
        detector.close()
        engine.dispose()

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    out_json = DEMO_DIR / "lahore_sample_reports.json"
    out_json.write_text(json.dumps(exported, indent=2), encoding="utf-8")
    print(f"[SEEDED] {len(exported)} clearly labeled DEMO SAMPLE reports around Lahore -> {out_json}")
    for row in exported:
        print(
            f"  #{row['id']:02d} {row['location_name']:<46} | {row['damage_type']:<14} | "
            f"sev={row['worst_severity']:<8} | conf={row['max_confidence']:.2f} | "
            f"dets={row['num_detections']} | {row['model_ms']:.1f}ms"
        )
    return exported


if __name__ == "__main__":
    seed_lahore_demo()
