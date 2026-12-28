"""
API integration tests for RoadWatch PK (FastAPI TestClient + real ONNX model + sample images).
Uses an isolated temporary SQLite database and real images copied into app/tests/data/.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import STATE, create_app

SAMPLE_DIR = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("rw_api_test")
    db_path = tmp_dir / "test_api.db"
    import os

    old_db = os.environ.get("ROADWATCH_DB_PATH")
    old_pw = os.environ.get("ADMIN_PASSWORD")
    old_rate = os.environ.get("RATE_LIMIT_ANALYZE_PER_MIN")
    os.environ["ROADWATCH_DB_PATH"] = str(db_path)
    os.environ["ADMIN_PASSWORD"] = "admin-test-pass"
    os.environ["RATE_LIMIT_ANALYZE_PER_MIN"] = "120"

    app = create_app()
    with TestClient(app) as client:
        yield client

    if old_db is None:
        os.environ.pop("ROADWATCH_DB_PATH", None)
    else:
        os.environ["ROADWATCH_DB_PATH"] = old_db
    if old_pw is None:
        os.environ.pop("ADMIN_PASSWORD", None)
    else:
        os.environ["ADMIN_PASSWORD"] = old_pw
    if old_rate is None:
        os.environ.pop("RATE_LIMIT_ANALYZE_PER_MIN", None)
    else:
        os.environ["RATE_LIMIT_ANALYZE_PER_MIN"] = old_rate


def _sample_images() -> list[Path]:
    imgs = sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    assert len(imgs) >= 5, f"Expected >= 5 sample images in {SAMPLE_DIR}"
    return imgs


def test_health_and_meta(api_client: TestClient):
    r_h = api_client.get("/api/health")
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["status"] == "ok"
    assert h["startup_ms"] < 5000.0

    r_m = api_client.get("/api/meta")
    assert r_m.status_code == 200
    m = r_m.json()
    assert m["model_id"] == "FINAL_yolov8s_seed42"
    assert "33%" in m["disclaimer"]
    assert m["thresholds"]["dedup_radius_m"] == 25.0


def test_upload_validation_rejects_bad_files(api_client: TestClient):
    r_txt = api_client.post("/api/analyze", files={"file": ("evil.txt", b"hello world", "text/plain")})
    assert r_txt.status_code == 400

    r_fake = api_client.post("/api/analyze", files={"file": ("fake.jpg", b"not-a-jpeg-header", "image/jpeg")})
    assert r_fake.status_code == 400


def test_analyze_multiple_sample_images_and_submit_without_second_model_run(api_client: TestClient):
    imgs = _sample_images()[:6]
    tokens = []
    for img_path in imgs:
        res = api_client.post(
            "/api/analyze",
            files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["analysis_token"]
        assert body["annotated_image_data_url"].startswith("data:image/jpeg;base64,")
        assert "AI estimate" in body["message"] or body["no_damage_detected"]
        for d in body["detections"]:
            assert d["ai_label"] == "AI estimate, unverified"
            assert 0.0 <= d["confidence"] <= 1.0
        tokens.append(body)

    # Submit first analyzed report and verify ZERO second model run by monkeypatching detector
    orig_predict = STATE.detector.predict_bgr_async

    async def _forbid_second_run(*args, **kwargs):
        raise AssertionError("Model must NOT be called a second time during POST /api/reports!")

    STATE.detector.predict_bgr_async = _forbid_second_run
    try:
        sub = api_client.post(
            "/api/reports",
            json={
                "analysis_token": tokens[0]["analysis_token"],
                "latitude": 31.57900,
                "longitude": 74.35620,
                "accuracy_m": 12.0,
                "location_source": "gps",
                "notes": "UET gate test report",
            },
        )
        assert sub.status_code in (200, 201), sub.text
        sdata = sub.json()
        assert sdata["merged"] is False
        assert sdata["submit_ms"] < 250.0
        rep = sdata["report"]
        assert rep["status"] == "unverified"
        assert rep["confirmations"] == 1

        # Token is one-time use -> reusing it must return 400
        reuse = api_client.post(
            "/api/reports",
            json={
                "analysis_token": tokens[0]["analysis_token"],
                "latitude": 31.57900,
                "longitude": 74.35620,
                "location_source": "pin",
            },
        )
        assert reuse.status_code == 400
    finally:
        STATE.detector.predict_bgr_async = orig_predict

    # Wait briefly for background privacy worker pool to finish YuNet/plate anonymization (~40ms)
    import time as _t

    detail = {}
    for _ in range(40):
        detail = api_client.get(f"/api/reports/{rep['id']}").json()
        if detail["privacy_status"] == "anonymized":
            break
        _t.sleep(0.05)
    assert detail["privacy_status"] == "anonymized"
    img_resp = api_client.get(detail["image_url"])
    assert img_resp.status_code == 200
    with Image.open(BytesIO(img_resp.content)) as saved_im:
        assert len(saved_im.getexif()) == 0, "Stored copy must have EXIF stripped!"
    thumb_resp = api_client.get(detail["thumb_url"])
    assert thumb_resp.status_code == 200


def test_none_report_allowed_and_dedup_within_25m(api_client: TestClient):
    # Clean gray image -> guarantees 0 detections ("none")
    buf = BytesIO()
    Image.new("RGB", (640, 480), color=(140, 145, 150)).save(buf, format="JPEG", quality=85)
    clean_bytes = buf.getvalue()

    a1 = api_client.post("/api/analyze", files={"file": ("clean1.jpg", clean_bytes, "image/jpeg")}).json()
    assert a1["no_damage_detected"] is True
    assert a1["worst_severity"] == "none"
    assert "no road damage detected" in a1["message"].lower()

    r1 = api_client.post(
        "/api/reports",
        json={
            "analysis_token": a1["analysis_token"],
            "latitude": 31.52000,
            "longitude": 74.35000,
            "location_source": "pin",
            "notes": "Clean road baseline",
        },
    )
    assert r1.status_code in (200, 201)
    r1_data = r1.json()
    assert r1_data["merged"] is False
    rep_id = r1_data["report"]["id"]

    # Second "none" report 10m away -> merges and increments confirmations to 2
    a2 = api_client.post("/api/analyze", files={"file": ("clean2.jpg", clean_bytes, "image/jpeg")}).json()
    r2 = api_client.post(
        "/api/reports",
        json={
            "analysis_token": a2["analysis_token"],
            "latitude": 31.52009,
            "longitude": 74.35000,
            "location_source": "gps",
        },
    )
    assert r2.status_code in (200, 201)
    r2_data = r2.json()
    assert r2_data["merged"] is True
    assert r2_data["report"]["id"] == rep_id
    assert r2_data["report"]["confirmations"] == 2
    assert r2_data["merged_distance_m"] < 25.0


def test_map_bbox_filters_exports_and_admin_workflow(api_client: TestClient):
    # Map bbox around Lahore
    m = api_client.get(
        "/api/reports/map",
        params={"min_lat": 31.4, "max_lat": 31.7, "min_lng": 74.2, "max_lng": 74.5},
    )
    assert m.status_code == 200
    mdata = m.json()
    assert mdata["count"] >= 2

    # Dashboard list + CSV + GeoJSON
    lst = api_client.get("/api/reports").json()
    assert lst["total"] >= 2
    target_id = lst["items"][0]["id"]

    csv_r = api_client.get("/api/reports/export.csv")
    assert csv_r.status_code == 200
    assert "worst_severity" in csv_r.text

    geo_r = api_client.get("/api/reports/export.geojson")
    assert geo_r.status_code == 200
    assert geo_r.json()["type"] == "FeatureCollection"

    # Admin auth: wrong password rejected
    bad_v = api_client.post("/api/admin/verify", json={"password": "wrong"})
    assert bad_v.status_code == 401
    bad_p = api_client.patch(
        f"/api/admin/reports/{target_id}/status",
        headers={"X-Admin-Password": "wrong"},
        json={"status": "verified"},
    )
    assert bad_p.status_code == 401

    # Valid admin password updates status workflow
    ok_v = api_client.post("/api/admin/verify", json={"password": "admin-test-pass"})
    assert ok_v.status_code == 200
    for st in ("verified", "repaired"):
        ok_p = api_client.patch(
            f"/api/admin/reports/{target_id}/status",
            headers={"X-Admin-Password": "admin-test-pass"},
            json={"status": st},
        )
        assert ok_p.status_code == 200
        assert ok_p.json()["status"] == st
