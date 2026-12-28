"""
schemas.py — Pydantic v2 schemas for RoadWatch PK API.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DetectionOut(BaseModel):
    class_id: int
    raw_class_name: str
    class_name: str
    confidence: float
    severity: Literal["mild", "moderate", "severe"] | None = None
    ai_label: str = "AI estimate, unverified"
    box_norm: list[float]
    box_px: list[int]
    area_ratio: float


class AnalyzeResponse(BaseModel):
    analysis_token: str
    model_id: str
    model_display_name: str
    detections: list[DetectionOut]
    worst_severity: Literal["none", "mild", "moderate", "severe"]
    primary_damage_type: str
    no_damage_detected: bool
    message: str
    annotated_image_data_url: str
    exif_gps: dict[str, float] | None = None
    timing_ms: dict[str, float]
    disclaimer: str


class ReportSubmitRequest(BaseModel):
    analysis_token: str = Field(..., min_length=8, max_length=128)
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    accuracy_m: float | None = Field(default=None, ge=0.0, le=100000.0)
    location_source: Literal["gps", "exif", "pin"] = "gps"
    notes: str = Field(default="", max_length=500)


class ReportOut(BaseModel):
    id: int
    latitude: float
    longitude: float
    accuracy_m: float | None
    location_source: str
    damage_type: str
    worst_severity: str
    max_confidence: float
    detections: list[dict[str, Any]]
    notes: str
    status: str
    confirmations: int
    model_id: str
    image_url: str
    thumb_url: str
    annotated_url: str
    privacy_status: str
    faces_blurred: int
    plates_blurred: int
    is_demo: bool
    created_at: str
    updated_at: str


class ReportSubmitResponse(BaseModel):
    report: ReportOut
    merged: bool
    merged_distance_m: float | None = None
    submit_ms: float


class StatusUpdateRequest(BaseModel):
    status: Literal["unverified", "verified", "rejected", "repaired"]


class AdminVerifyRequest(BaseModel):
    password: str
