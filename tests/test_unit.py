"""
Unit tests for RoadWatch PK core logic:
  1. Severity classification boundary values (ANNOTATION_GUIDE.md)
  2. EXIF GPS DMS parsing & upload validation
  3. 25 m Haversine de-duplication & worst-severity merging
  4. GeoJSON export structure & coordinate ordering ([lng, lat])
"""
from __future__ import annotations

import json
import struct
from io import BytesIO

import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.db import Base, Report
from backend.dedup import (
    canonical_damage_family,
    find_duplicate_report,
    haversine_meters,
    merge_into_existing,
)
from backend.exif_utils import _dms_to_decimal, extract_exif_gps, validate_and_decode_image
from backend.severity import (
    classify_detection_severity,
    compute_primary_damage_type,
    compute_worst_severity,
)


# ---------------------------------------------------------------------------
# 1. Severity boundary tests
# ---------------------------------------------------------------------------
class TestSeverityRules:
    def test_mild_below_0010(self):
        # A = 0.099 * 0.10 = 0.0099 < 0.010 -> mild
        cls_name, sev = classify_detection_severity("pothole", 0.50, 0.40, 0.099, 0.10)
        assert cls_name == "pothole"
        assert sev == "mild"

    def test_moderate_at_exact_0010(self):
        # A = 0.10 * 0.10 = 0.010 -> moderate
        cls_name, sev = classify_detection_severity("pothole", 0.50, 0.40, 0.10, 0.10)
        assert cls_name == "pothole"
        assert sev == "moderate"

    def test_moderate_just_below_0035(self):
        # A = 0.17 * 0.20 = 0.034 < 0.035, yc = 0.45 < 0.55 -> moderate
        cls_name, sev = classify_detection_severity("pothole", 0.50, 0.45, 0.17, 0.20)
        assert cls_name == "pothole"
        assert sev == "moderate"

    def test_severe_at_exact_0035(self):
        # A = 0.175 * 0.20 = 0.035 -> severe
        cls_name, sev = classify_detection_severity("pothole", 0.50, 0.40, 0.175, 0.20)
        assert cls_name == "severe_pothole"
        assert sev == "severe"

    def test_severe_by_width_boundary(self):
        # w = 0.25, A = 0.25 * 0.05 = 0.0125 -> severe by w >= 0.25
        cls_name, sev = classify_detection_severity("pothole", 0.50, 0.40, 0.25, 0.05)
        assert cls_name == "severe_pothole"
        assert sev == "severe"

    def test_foreground_near_camera_boundary(self):
        # A = 0.20 * 0.125 = 0.025; yc = 0.54 -> moderate, yc = 0.55 -> severe
        c1, s1 = classify_detection_severity("pothole", 0.50, 0.54, 0.20, 0.125)
        c2, s2 = classify_detection_severity("pothole", 0.50, 0.55, 0.20, 0.125)
        assert (c1, s1) == ("pothole", "moderate")
        assert (c2, s2) == ("severe_pothole", "severe")

    def test_model_severe_pothole_always_severe(self):
        # Even small box predicted directly as severe_pothole remains severe
        cls_name, sev = classify_detection_severity("severe_pothole", 0.5, 0.3, 0.05, 0.05)
        assert cls_name == "severe_pothole"
        assert sev == "severe"

    def test_non_pothole_classes_have_no_severity_score(self):
        for cname in ("speed_breaker", "unpaved_road"):
            out_cls, sev = classify_detection_severity(cname, 0.5, 0.6, 0.40, 0.20)
            assert out_cls == cname
            assert sev is None

    def test_worst_severity_and_primary_type(self):
        assert compute_worst_severity([]) == "none"
        assert compute_primary_damage_type([]) == "none"
        dets = [
            {"class_name": "pothole", "severity": "mild", "confidence": 0.90},
            {"class_name": "speed_breaker", "severity": None, "confidence": 0.85},
        ]
        assert compute_worst_severity(dets) == "moderate"
        dets.append({"class_name": "severe_pothole", "severity": "severe", "confidence": 0.55})
        assert compute_worst_severity(dets) == "severe"
        assert compute_primary_damage_type(dets) == "severe_pothole"


# ---------------------------------------------------------------------------
# 2. EXIF GPS parsing & upload validation
# ---------------------------------------------------------------------------
def _make_jpeg_with_gps(lat_deg=31, lat_min=34, lat_sec=44.4, lat_ref="N",
                        lng_deg=74, lng_min=21, lng_sec=22.32, lng_ref="E") -> bytes:
    """Builds a minimal valid JPEG containing a standards-compliant TIFF EXIF GPS IFD."""
    from PIL.TiffImagePlugin import IFDRational

    im = Image.new("RGB", (96, 72), color=(110, 120, 130))
    exif = Image.Exif()
    exif[0x8825] = {
        1: lat_ref,
        2: (IFDRational(lat_deg, 1), IFDRational(lat_min, 1), IFDRational(int(round(lat_sec * 100)), 100)),
        3: lng_ref,
        4: (IFDRational(lng_deg, 1), IFDRational(lng_min, 1), IFDRational(int(round(lng_sec * 100)), 100)),
    }
    buf = BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


class TestExifGps:
    def test_dms_to_decimal_hemispheres(self):
        assert abs(_dms_to_decimal(((31, 1), (34, 1), (4440, 100)), "N") - 31.5790) < 1e-4
        assert abs(_dms_to_decimal(((33, 1), (51, 1), (5400, 100)), "S") + 33.8650) < 1e-4
        assert abs(_dms_to_decimal(((74, 1), (21, 1), (2232, 100)), "E") - 74.3562) < 1e-4
        assert abs(_dms_to_decimal(((122, 1), (25, 1), (900, 100)), "W") + 122.4191667) < 1e-4

    def test_extract_exif_gps_from_jpeg(self):
        raw = _make_jpeg_with_gps()
        gps = extract_exif_gps(raw)
        assert gps is not None
        assert abs(gps["latitude"] - 31.5790) < 1e-4
        assert abs(gps["longitude"] - 74.3562) < 1e-4

    def test_extract_exif_gps_none_when_missing(self):
        buf = BytesIO()
        Image.new("RGB", (64, 64)).save(buf, format="JPEG")
        assert extract_exif_gps(buf.getvalue()) is None

    def test_validate_rejects_non_image_and_oversized(self):
        with pytest.raises(ValueError, match="Unsupported file format"):
            validate_and_decode_image(b"not an image at all")
        with pytest.raises(ValueError, match="too large"):
            validate_and_decode_image(b"\xff\xd8\xff" + b"0" * 100, max_bytes=50)


# ---------------------------------------------------------------------------
# 3. 25m Haversine de-duplication
# ---------------------------------------------------------------------------
class TestDeduplication:
    def _mem_session(self):
        eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(eng)
        return sessionmaker(bind=eng)()

    def test_haversine_accuracy(self):
        # ~111.32 m per 0.001 deg latitude
        d = haversine_meters(31.5790, 74.3562, 31.5790 + 0.00018, 74.3562)
        assert 19.0 < d < 21.0

    def test_dedup_merges_within_25m_same_family_and_keeps_worst_severity(self):
        db = self._mem_session()
        base = Report(
            latitude=31.579000,
            longitude=74.356200,
            location_source="gps",
            damage_type="pothole",
            worst_severity="mild",
            max_confidence=0.61,
            detections_json="[]",
            status="unverified",
            confirmations=1,
            model_id="FINAL_yolov8s_seed42",
            image_filename="a.jpg",
            thumb_filename="a.jpg",
            annotated_filename="a.jpg",
        )
        db.add(base)
        db.commit()

        # 18m north, severe_pothole (same 'pothole' family) -> MUST match
        dup = find_duplicate_report(db, 31.579162, 74.356200, "severe_pothole", radius_meters=25.0)
        assert dup is not None
        matched_rep, dist_m = dup
        assert matched_rep.id == base.id
        assert dist_m < 25.0

        merge_into_existing(matched_rep, "severe_pothole", "severe", 0.88)
        db.commit()
        assert matched_rep.confirmations == 2
        assert matched_rep.worst_severity == "severe"
        assert matched_rep.damage_type == "severe_pothole"
        assert matched_rep.max_confidence == 0.88

        # Different hazard type (speed_breaker) at exact same spot -> must NOT merge
        assert find_duplicate_report(db, 31.579000, 74.356200, "speed_breaker", radius_meters=25.0) is None

        # 35m away (~0.000315 deg lat), same family -> must NOT merge
        assert find_duplicate_report(db, 31.579315, 74.356200, "pothole", radius_meters=25.0) is None
        db.close()

    def test_canonical_damage_family(self):
        assert canonical_damage_family("pothole") == "pothole"
        assert canonical_damage_family("severe_pothole") == "pothole"
        assert canonical_damage_family("speed_breaker") == "speed_breaker"
        assert canonical_damage_family("none") == "none"


# ---------------------------------------------------------------------------
# 4. GeoJSON output validation (RFC 7946 FeatureCollection)
# ---------------------------------------------------------------------------
def test_geojson_export_structure(tmp_path, monkeypatch):
    monkeypatch.setenv("ROADWATCH_DB_PATH", str(tmp_path / "unit_geo.db"))
    monkeypatch.setenv("ADMIN_PASSWORD", "test-secret")
    from fastapi.testclient import TestClient
    from backend.main import STATE, create_app

    app = create_app()
    with TestClient(app) as client:
        db = STATE.SessionLocal()
        try:
            db.add(
                Report(
                    latitude=31.5497,
                    longitude=74.3436,
                    location_source="pin",
                    damage_type="severe_pothole",
                    worst_severity="severe",
                    max_confidence=0.81,
                    detections_json=json.dumps([{"class_name": "severe_pothole", "confidence": 0.81, "severity": "severe"}]),
                    status="unverified",
                    confirmations=3,
                    model_id="FINAL_yolov8s_seed42",
                    image_filename="g.jpg",
                    thumb_filename="g.jpg",
                    annotated_filename="g.jpg",
                )
            )
            db.commit()
        finally:
            db.close()

        resp = client.get("/api/reports/export.geojson")
        assert resp.status_code == 200
        geo = resp.json()
        assert geo["type"] == "FeatureCollection"
        assert len(geo["features"]) == 1
        feat = geo["features"][0]
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] == "Point"
        # RFC 7946 requires [longitude, latitude]
        assert feat["geometry"]["coordinates"] == [74.3436, 31.5497]
        assert feat["properties"]["worst_severity"] == "severe"
        assert feat["properties"]["confirmations"] == 3
