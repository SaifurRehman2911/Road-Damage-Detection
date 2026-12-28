"""
db.py — SQLite WAL-mode database via SQLAlchemy with spatial/status/time indexes.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    latitude = Column(Float, nullable=False, index=True)
    longitude = Column(Float, nullable=False, index=True)
    accuracy_m = Column(Float, nullable=True)
    location_source = Column(String(32), nullable=False, default="gps")  # gps | exif | pin
    damage_type = Column(String(32), nullable=False, index=True)         # pothole | severe_pothole | speed_breaker | unpaved_road | none
    worst_severity = Column(String(16), nullable=False, index=True)      # none | mild | moderate | severe
    max_confidence = Column(Float, nullable=False, default=0.0)
    detections_json = Column(Text, nullable=False, default="[]")
    notes = Column(String(500), nullable=False, default="")
    status = Column(String(20), nullable=False, default="unverified", index=True)  # unverified | verified | rejected | repaired
    confirmations = Column(Integer, nullable=False, default=1)
    model_id = Column(String(64), nullable=False, default="FINAL_yolov8s_seed42")
    image_filename = Column(String(128), nullable=False)
    thumb_filename = Column(String(128), nullable=False)
    annotated_filename = Column(String(128), nullable=False)
    privacy_status = Column(String(24), nullable=False, default="pending")  # pending | anonymized
    faces_blurred = Column(Integer, nullable=False, default=0)
    plates_blurred = Column(Integer, nullable=False, default=0)
    is_demo = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    __table_args__ = (
        Index("ix_reports_lat_lng", "latitude", "longitude"),
        Index("ix_reports_status_created", "status", "created_at"),
        Index("ix_reports_type_lat_lng", "damage_type", "latitude", "longitude"),
    )


def make_engine(db_path: str | Path):
    db_p = Path(db_path)
    db_p.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_p.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA temp_store=MEMORY;")
        cur.execute("PRAGMA cache_size=-32000;")  # 32 MB page cache
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    return engine


def make_session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
