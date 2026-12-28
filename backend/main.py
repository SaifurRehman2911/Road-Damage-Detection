"""
main.py — RoadWatch PK single-process FastAPI backend + static frontend server.
Run with:
  uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import base64
import csv
import hmac
import io
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func
from sqlalchemy.orm import Session

from .cache import AnalysisTokenCache
from .config import ANNOTATED_DIR, FRONTEND_DIST, IMAGES_DIR, THUMBS_DIR, get_settings
from .db import Report, make_engine, make_session_factory
from .dedup import find_duplicate_report, merge_into_existing
from .exif_utils import validate_and_decode_image
from .inference import RoadHazardONNXEngine
from .privacy import PrivacyAnonymizer, save_anonymized_artifacts
from .rate_limit import SlidingWindowLimiter
from .schemas import (
    AdminVerifyRequest,
    AnalyzeResponse,
    ReportOut,
    ReportSubmitRequest,
    ReportSubmitResponse,
    StatusUpdateRequest,
)

HONESTY_DISCLAIMER = (
    "Research prototype. Pothole detection is imperfect "
    "(test mAP50 about 66% overall, about 33% for potholes). Not for safety-critical use."
)


class AppState:
    def __init__(self) -> None:
        self.settings: dict[str, Any] = {}
        self.engine = None
        self.SessionLocal = None
        self.detector: RoadHazardONNXEngine | None = None
        self.anonymizer: PrivacyAnonymizer | None = None
        self.privacy_pool: ThreadPoolExecutor | None = None
        self.cache: AnalysisTokenCache | None = None
        self.limiter = SlidingWindowLimiter(window_sec=60.0)
        self.startup_ms: float = 0.0
        self.active_model_cfg: dict[str, Any] = {}


STATE = AppState()


def _init_runtime() -> None:
    t0 = time.perf_counter()
    cfg = get_settings()
    STATE.settings = cfg
    mode = cfg["runtime"]["model_mode"]
    m_cfg = cfg["models"][mode]
    STATE.active_model_cfg = m_cfg

    STATE.engine = make_engine(cfg["runtime"]["db_path"])
    STATE.SessionLocal = make_session_factory(STATE.engine)

    STATE.detector = RoadHazardONNXEngine(
        onnx_path=m_cfg["onnx_abs"],
        class_names=cfg["classes"],
        severity_thresholds=cfg["severity"],
        imgsz=cfg["inference"]["imgsz"],
        conf_threshold=cfg["inference"]["conf_threshold"],
        nms_iou_threshold=cfg["inference"]["nms_iou_threshold"],
        max_det=cfg["inference"]["max_detections"],
        intra_op_threads=cfg["runtime"]["intra_op_threads"],
        inter_op_threads=cfg["inference"]["inter_op_threads"],
        worker_threads=cfg["inference"]["worker_threads"],
    )
    STATE.detector.warmup()

    STATE.anonymizer = PrivacyAnonymizer(
        yunet_model_path=cfg["privacy"]["yunet_abs"],
        face_score_threshold=cfg["privacy"]["face_score_threshold"],
        pad_ratio=cfg["privacy"]["blur_pad_ratio"],
        blur_kernel=cfg["privacy"]["blur_kernel"],
    )
    STATE.privacy_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="privacy-bg")
    STATE.cache = AnalysisTokenCache(
        ttl_sec=cfg["inference"]["analysis_cache_ttl_sec"],
        max_items=cfg["inference"]["analysis_cache_max_items"],
    )
    STATE.startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(
        f"[RoadWatch PK] Ready in {STATE.startup_ms:.0f} ms | "
        f"model={m_cfg['id']} ({mode}) | warmup={STATE.detector.warmup_ms:.1f} ms | "
        f"threads={cfg['runtime']['intra_op_threads']}"
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _init_runtime()
    try:
        yield
    finally:
        if STATE.privacy_pool is not None:
            STATE.privacy_pool.shutdown(wait=True)
        if STATE.detector is not None:
            STATE.detector.close()
        if STATE.engine is not None:
            STATE.engine.dispose()


def create_app() -> FastAPI:
    cfg = get_settings()
    app = FastAPI(
        title="RoadWatch PK API",
        version=cfg["app"]["version"],
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=500)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg["runtime"]["cors_origins"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "X-Admin-Password"],
    )

    def get_db():
        db = STATE.SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def _client_ip(request: Request) -> str:
        if request.client and request.client.host:
            return request.client.host
        return "127.0.0.1"

    def _enforce_rate(request: Request, bucket: str, limit: int) -> None:
        ok, retry_after = STATE.limiter.allow(_client_ip(request), bucket, limit)
        if not ok:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Try again in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    def _serialize_report(r: Report) -> ReportOut:
        try:
            dets = json.loads(r.detections_json or "[]")
        except Exception:
            dets = []
        return ReportOut(
            id=r.id,
            latitude=r.latitude,
            longitude=r.longitude,
            accuracy_m=r.accuracy_m,
            location_source=r.location_source,
            damage_type=r.damage_type,
            worst_severity=r.worst_severity,
            max_confidence=round(float(r.max_confidence or 0.0), 4),
            detections=dets,
            notes=r.notes or "",
            status=r.status,
            confirmations=int(r.confirmations or 1),
            model_id=r.model_id,
            image_url=f"/api/media/images/{r.image_filename}",
            thumb_url=f"/api/media/thumbs/{r.thumb_filename}",
            annotated_url=f"/api/media/annotated/{r.annotated_filename}",
            privacy_status=r.privacy_status,
            faces_blurred=int(r.faces_blurred or 0),
            plates_blurred=int(r.plates_blurred or 0),
            is_demo=bool(r.is_demo),
            created_at=r.created_at.isoformat() if r.created_at else "",
            updated_at=r.updated_at.isoformat() if r.updated_at else "",
        )

    def _bg_anonymize_and_save(
        report_id: int,
        bgr,
        detections: list[dict[str, Any]],
        img_name: str,
        thumb_name: str,
        ann_name: str,
    ) -> None:
        u_cfg = STATE.settings["uploads"]
        n_faces, n_plates = save_anonymized_artifacts(
            STATE.anonymizer,
            bgr,
            detections,
            IMAGES_DIR / img_name,
            THUMBS_DIR / thumb_name,
            ANNOTATED_DIR / ann_name,
            max_long_edge=u_cfg["max_stored_long_edge"],
            thumb_edge=u_cfg["thumbnail_long_edge"],
            jpeg_quality=u_cfg["jpeg_quality"],
        )
        db = STATE.SessionLocal()
        try:
            rep = db.get(Report, report_id)
            if rep is not None:
                rep.privacy_status = "anonymized"
                rep.faces_blurred = n_faces
                rep.plates_blurred = n_plates
                db.commit()
        finally:
            db.close()

    def _verify_admin_pw(pw: str | None) -> None:
        expected = STATE.settings["runtime"]["admin_password"]
        if not pw or not hmac.compare_digest(pw, expected):
            raise HTTPException(status_code=401, detail="Invalid admin password.")

    def _apply_filters(query, severity, damage_type, status, date_from, date_to):
        if severity and severity != "all":
            query = query.filter(Report.worst_severity == severity)
        if damage_type and damage_type != "all":
            query = query.filter(Report.damage_type == damage_type)
        if status and status != "all":
            query = query.filter(Report.status == status)
        if date_from:
            try:
                dt = datetime.fromisoformat(date_from.replace("Z", "+00:00"))
                query = query.filter(Report.created_at >= dt)
            except ValueError:
                pass
        if date_to:
            try:
                dt = datetime.fromisoformat(date_to.replace("Z", "+00:00"))
                query = query.filter(Report.created_at <= dt)
            except ValueError:
                pass
        return query

    # ------------------------------------------------------------------
    # Health & Meta
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "startup_ms": STATE.startup_ms,
            "model_id": STATE.active_model_cfg.get("id"),
            "model_mode": STATE.settings["runtime"]["model_mode"],
            "warmup_ms": round(STATE.detector.warmup_ms, 2) if STATE.detector else 0.0,
        }

    @app.get("/api/meta")
    def meta():
        m = STATE.active_model_cfg
        return {
            "app_name": STATE.settings["app"]["name"],
            "app_version": STATE.settings["app"]["version"],
            "model_date": STATE.settings["app"]["model_date"],
            "model_mode": STATE.settings["runtime"]["model_mode"],
            "model_id": m["id"],
            "model_display_name": m["display_name"],
            "reported_metrics": {
                "test_map50": m["reported_test_map50"],
                "pothole_ap50": m["reported_pothole_ap50"],
                "severe_pothole_ap50": m["reported_severe_pothole_ap50"],
                "speed_breaker_ap50": m["reported_speed_breaker_ap50"],
                "unpaved_road_ap50": m["reported_unpaved_road_ap50"],
            },
            "thresholds": {
                "imgsz": STATE.settings["inference"]["imgsz"],
                "conf_threshold": STATE.settings["inference"]["conf_threshold"],
                "nms_iou_threshold": STATE.settings["inference"]["nms_iou_threshold"],
                "dedup_radius_m": STATE.settings["dedup"]["radius_meters"],
                "severity": STATE.settings["severity"],
            },
            "classes": STATE.settings["classes"],
            "disclaimer": HONESTY_DISCLAIMER,
        }

    # ------------------------------------------------------------------
    # Analyze Uploaded Photo (ONNX Runtime in ThreadPool, Token Cached)
    # ------------------------------------------------------------------
    @app.post("/api/analyze", response_model=AnalyzeResponse)
    async def analyze_image(request: Request, file: UploadFile = File(...)):
        _enforce_rate(request, "analyze", STATE.settings["rate_limit"]["analyze_per_minute"])
        t_start = time.perf_counter()

        content_type = (file.content_type or "").lower().split(";")[0].strip()
        allowed = set(STATE.settings["uploads"]["allowed_mimes"])
        if content_type and content_type not in allowed and content_type != "application/octet-stream":
            raise HTTPException(status_code=400, detail=f"Unsupported media type '{content_type}'. Use JPEG, PNG, or WebP.")

        max_bytes = int(STATE.settings["uploads"]["max_bytes"])
        raw_bytes = await file.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds 10 MB maximum size.")

        t_dec0 = time.perf_counter()
        try:
            bgr, exif_gps = validate_and_decode_image(
                raw_bytes,
                max_bytes=max_bytes,
                max_long_edge=int(STATE.settings["uploads"]["max_stored_long_edge"]),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        inf = await STATE.detector.predict_bgr_async(bgr, draw_annotated=True)
        token = STATE.cache.put(
            bgr=bgr,
            detections=inf.detections,
            worst_severity=inf.worst_severity,
            primary_damage_type=inf.primary_damage_type,
            model_id=STATE.active_model_cfg["id"],
            model_ms=inf.model_ms,
            exif_gps=exif_gps,
        )

        b64_ann = base64.b64encode(inf.annotated_jpeg).decode("ascii")
        no_dmg = len(inf.detections) == 0
        msg = (
            "No road damage detected. You can still submit a 'none' report if you believe this road is damaged or clean."
            if no_dmg
            else f"Detected {len(inf.detections)} hazard(s) — AI estimate, unverified."
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return AnalyzeResponse(
            analysis_token=token,
            model_id=STATE.active_model_cfg["id"],
            model_display_name=STATE.active_model_cfg["display_name"],
            detections=inf.detections,
            worst_severity=inf.worst_severity,
            primary_damage_type=inf.primary_damage_type,
            no_damage_detected=no_dmg,
            message=msg,
            annotated_image_data_url=f"data:image/jpeg;base64,{b64_ann}",
            exif_gps=exif_gps,
            timing_ms={
                "decode_ms": round(decode_ms, 2),
                "preprocess_ms": inf.preprocess_ms,
                "model_ms": inf.model_ms,
                "postprocess_ms": inf.postprocess_ms,
                "total_ms": round(total_ms, 2),
            },
            disclaimer=HONESTY_DISCLAIMER,
        )

    # ------------------------------------------------------------------
    # Submit Report (Zero 2nd Model Run, 25m Dedup, Async Privacy Blur)
    # ------------------------------------------------------------------
    @app.post("/api/reports", response_model=ReportSubmitResponse)
    def submit_report(
        request: Request,
        payload: ReportSubmitRequest,
        background_tasks: BackgroundTasks,
        db: Session = Depends(get_db),
    ):
        _enforce_rate(request, "submit", STATE.settings["rate_limit"]["submit_per_minute"])
        t0 = time.perf_counter()

        cached = STATE.cache.pop(payload.analysis_token)
        if cached is None:
            raise HTTPException(
                status_code=400,
                detail="Analysis token expired or invalid. Please re-analyze the photo before submitting.",
            )

        radius_m = float(STATE.settings["dedup"]["radius_meters"])
        dup = find_duplicate_report(
            db,
            latitude=payload.latitude,
            longitude=payload.longitude,
            damage_type=cached.primary_damage_type,
            radius_meters=radius_m,
        )
        if dup is not None:
            existing, dist_m = dup
            merge_into_existing(
                existing,
                new_damage_type=cached.primary_damage_type,
                new_worst_severity=cached.worst_severity,
                new_max_conf=cached.max_confidence,
            )
            if payload.notes.strip():
                existing.notes = (existing.notes + " | " + payload.notes.strip())[:500] if existing.notes else payload.notes.strip()
            existing.updated_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(existing)
            return ReportSubmitResponse(
                report=_serialize_report(existing),
                merged=True,
                merged_distance_m=round(dist_m, 2),
                submit_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        uid = f"rw_{int(time.time() * 1000)}_{secrets.token_hex(4)}"
        img_name = f"{uid}.jpg"
        thumb_name = f"{uid}_thumb.jpg"
        ann_name = f"{uid}_ann.jpg"

        rep = Report(
            latitude=round(payload.latitude, 7),
            longitude=round(payload.longitude, 7),
            accuracy_m=payload.accuracy_m,
            location_source=payload.location_source,
            damage_type=cached.primary_damage_type,
            worst_severity=cached.worst_severity,
            max_confidence=cached.max_confidence,
            detections_json=json.dumps(cached.detections),
            notes=payload.notes.strip(),
            status="unverified",
            confirmations=1,
            model_id=cached.model_id,
            image_filename=img_name,
            thumb_filename=thumb_name,
            annotated_filename=ann_name,
            privacy_status="pending",
            is_demo=0,
        )
        db.add(rep)
        db.commit()
        db.refresh(rep)

        # Dispatch YuNet face + plate blur + EXIF-stripped save + thumbnail to dedicated
        # background worker pool so the HTTP response & keep-alive socket return immediately.
        if STATE.privacy_pool is not None:
            STATE.privacy_pool.submit(
                _bg_anonymize_and_save,
                rep.id,
                cached.bgr,
                cached.detections,
                img_name,
                thumb_name,
                ann_name,
            )
        else:
            background_tasks.add_task(
                _bg_anonymize_and_save,
                rep.id,
                cached.bgr,
                cached.detections,
                img_name,
                thumb_name,
                ann_name,
            )
        return ReportSubmitResponse(
            report=_serialize_report(rep),
            merged=False,
            merged_distance_m=None,
            submit_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # ------------------------------------------------------------------
    # Fast BBox Map Query (Scales to 5,000+ Markers in < 50 ms)
    # ------------------------------------------------------------------
    @app.get("/api/reports/map")
    def map_reports(
        min_lat: float = Query(-90.0, ge=-90.0, le=90.0),
        max_lat: float = Query(90.0, ge=-90.0, le=90.0),
        min_lng: float = Query(-180.0, ge=-180.0, le=180.0),
        max_lng: float = Query(180.0, ge=-180.0, le=180.0),
        severity: str | None = None,
        damage_type: str | None = None,
        status: str | None = None,
        limit: int = Query(5000, ge=1, le=10000),
        db: Session = Depends(get_db),
    ):
        t0 = time.perf_counter()
        q = (
            db.query(
                Report.id,
                Report.latitude,
                Report.longitude,
                Report.damage_type,
                Report.worst_severity,
                Report.max_confidence,
                Report.status,
                Report.confirmations,
                Report.thumb_filename,
                Report.is_demo,
                Report.created_at,
            )
            .filter(
                Report.latitude >= min_lat,
                Report.latitude <= max_lat,
                Report.longitude >= min_lng,
                Report.longitude <= max_lng,
            )
        )
        q = _apply_filters(q, severity, damage_type, status, None, None)
        rows = q.order_by(Report.created_at.desc()).limit(limit).all()
        items = [
            {
                "id": r.id,
                "lat": r.latitude,
                "lng": r.longitude,
                "type": r.damage_type,
                "sev": r.worst_severity,
                "conf": round(float(r.max_confidence or 0.0), 3),
                "status": r.status,
                "confirmations": int(r.confirmations or 1),
                "thumb": f"/api/media/thumbs/{r.thumb_filename}",
                "demo": bool(r.is_demo),
                "ts": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]
        return {
            "count": len(items),
            "query_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "items": items,
        }

    # ------------------------------------------------------------------
    # Dashboard List, Counts, CSV & GeoJSON Export
    # ------------------------------------------------------------------
    @app.get("/api/reports")
    def list_reports(
        severity: str | None = None,
        damage_type: str | None = None,
        status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        db: Session = Depends(get_db),
    ):
        base_q = _apply_filters(db.query(Report), severity, damage_type, status, date_from, date_to)
        total = base_q.count()
        rows = base_q.order_by(Report.created_at.desc()).offset(offset).limit(limit).all()

        # Global summary counts
        sev_counts = dict(db.query(Report.worst_severity, func.count(Report.id)).group_by(Report.worst_severity).all())
        status_counts = dict(db.query(Report.status, func.count(Report.id)).group_by(Report.status).all())
        type_counts = dict(db.query(Report.damage_type, func.count(Report.id)).group_by(Report.damage_type).all())
        total_confirm = int(db.query(func.coalesce(func.sum(Report.confirmations), 0)).scalar() or 0)

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "counts": {
                "by_severity": {k: int(sev_counts.get(k, 0)) for k in ("severe", "moderate", "mild", "none")},
                "by_status": {k: int(status_counts.get(k, 0)) for k in ("unverified", "verified", "rejected", "repaired")},
                "by_type": {k: int(v) for k, v in type_counts.items()},
                "total_reports": sum(int(v) for v in status_counts.values()),
                "total_confirmations": total_confirm,
            },
            "items": [_serialize_report(r).model_dump() for r in rows],
        }

    @app.get("/api/reports/export.csv")
    def export_csv(
        severity: str | None = None,
        damage_type: str | None = None,
        status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        db: Session = Depends(get_db),
    ):
        rows = (
            _apply_filters(db.query(Report), severity, damage_type, status, date_from, date_to)
            .order_by(Report.created_at.desc())
            .all()
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "id", "created_at", "latitude", "longitude", "accuracy_m", "location_source",
            "damage_type", "worst_severity", "max_confidence", "status", "confirmations",
            "model_id", "is_demo", "notes",
        ])
        for r in rows:
            writer.writerow([
                r.id, r.created_at.isoformat() if r.created_at else "", r.latitude, r.longitude,
                r.accuracy_m if r.accuracy_m is not None else "", r.location_source,
                r.damage_type, r.worst_severity, r.max_confidence, r.status, r.confirmations,
                r.model_id, bool(r.is_demo), r.notes or "",
            ])
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="roadwatch_pk_reports.csv"'},
        )

    @app.get("/api/reports/export.geojson")
    def export_geojson(
        severity: str | None = None,
        damage_type: str | None = None,
        status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        db: Session = Depends(get_db),
    ):
        rows = (
            _apply_filters(db.query(Report), severity, damage_type, status, date_from, date_to)
            .order_by(Report.created_at.desc())
            .all()
        )
        features = []
        for r in rows:
            try:
                dets = json.loads(r.detections_json or "[]")
            except Exception:
                dets = []
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [r.longitude, r.latitude]},
                "properties": {
                    "id": r.id,
                    "damage_type": r.damage_type,
                    "worst_severity": r.worst_severity,
                    "max_confidence": r.max_confidence,
                    "status": r.status,
                    "confirmations": r.confirmations,
                    "location_source": r.location_source,
                    "accuracy_m": r.accuracy_m,
                    "model_id": r.model_id,
                    "ai_label": "AI estimate, unverified",
                    "is_demo": bool(r.is_demo),
                    "notes": r.notes or "",
                    "detections_count": len(dets),
                    "created_at": r.created_at.isoformat() if r.created_at else "",
                },
            })
        fc = {"type": "FeatureCollection", "features": features}
        return Response(
            content=json.dumps(fc),
            media_type="application/geo+json",
            headers={"Content-Disposition": 'attachment; filename="roadwatch_pk_reports.geojson"'},
        )

    @app.get("/api/reports/{report_id}", response_model=ReportOut)
    def get_report(report_id: int, db: Session = Depends(get_db)):
        rep = db.get(Report, report_id)
        if rep is None:
            raise HTTPException(status_code=404, detail="Report not found.")
        return _serialize_report(rep)

    # ------------------------------------------------------------------
    # Admin Workflow (Password from .env)
    # ------------------------------------------------------------------
    @app.post("/api/admin/verify")
    def admin_verify(body: AdminVerifyRequest):
        _verify_admin_pw(body.password)
        return {"authenticated": True}

    @app.patch("/api/admin/reports/{report_id}/status", response_model=ReportOut)
    def admin_update_status(
        report_id: int,
        body: StatusUpdateRequest,
        x_admin_password: str | None = Header(default=None),
        db: Session = Depends(get_db),
    ):
        _verify_admin_pw(x_admin_password)
        rep = db.get(Report, report_id)
        if rep is None:
            raise HTTPException(status_code=404, detail="Report not found.")
        rep.status = body.status
        rep.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(rep)
        return _serialize_report(rep)

    # ------------------------------------------------------------------
    # Safe Anonymized Media Serving (Zero Path Traversal, Browser Cached)
    # ------------------------------------------------------------------
    @app.get("/api/media/{kind}/{filename}")
    def serve_media(kind: str, filename: str):
        base_map = {"images": IMAGES_DIR, "thumbs": THUMBS_DIR, "annotated": ANNOTATED_DIR}
        base = base_map.get(kind)
        if base is None:
            raise HTTPException(status_code=404, detail="Unknown media bucket.")
        safe_name = Path(filename).name
        if safe_name != filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        fpath = base / safe_name
        # Wait briefly if background privacy anonymizer is finishing a fresh submission
        if not fpath.exists():
            for _ in range(15):
                time.sleep(0.05)
                if fpath.exists():
                    break
        if not fpath.exists():
            raise HTTPException(status_code=404, detail="Anonymized media not ready yet.")
        return FileResponse(
            fpath,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # ------------------------------------------------------------------
    # Pre-Built Static Frontend SPA (Single-Process Serving)
    # ------------------------------------------------------------------
    if (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/", include_in_schema=False)
    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str = ""):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        if FRONTEND_DIST.exists():
            cand = (FRONTEND_DIST / full_path).resolve()
            if full_path and cand.is_file() and str(cand).startswith(str(FRONTEND_DIST.resolve())):
                return FileResponse(cand)
            idx = FRONTEND_DIST / "index.html"
            if idx.exists():
                return FileResponse(idx)
        return HTMLResponse(
            "<h1>RoadWatch PK</h1><p>Frontend not built yet. Run <code>npm run build</code> in <code>app/frontend</code>.</p>",
            status_code=200,
        )

    return app


app = create_app()
