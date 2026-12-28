"""
dedup.py — 25-meter Haversine de-duplication for same-type road hazard reports.
Merges duplicate reports by incrementing `confirmations` and keeping the worst severity.
"""
from __future__ import annotations

import math
from typing import Any

from sqlalchemy.orm import Session

from .db import Report
from .severity import max_severity

EARTH_RADIUS_M = 6_371_000.0


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def canonical_damage_family(damage_type: str) -> str:
    dt = damage_type.strip().lower()
    if dt in ("pothole", "severe_pothole"):
        return "pothole"
    return dt


def find_duplicate_report(
    db: Session,
    latitude: float,
    longitude: float,
    damage_type: str,
    radius_meters: float = 25.0,
) -> tuple[Report, float] | None:
    """
    Fast indexed bbox prefilter (~0.0004 deg ~ 44m) followed by exact Haversine check.
    Matches reports of the same damage family (pothole + severe_pothole share 'pothole')
    whose status is not 'rejected' or 'repaired'.
    """
    target_family = canonical_damage_family(damage_type)
    # 1 deg lat ~ 111.32 km -> 25m ~ 0.000225 deg; use generous 0.00045 deg bbox
    lat_pad = max(0.00045, (radius_meters / 111_000.0) * 1.5)
    cos_lat = max(0.2, math.cos(math.radians(latitude)))
    lng_pad = lat_pad / cos_lat

    candidates = (
        db.query(Report)
        .filter(
            Report.latitude >= latitude - lat_pad,
            Report.latitude <= latitude + lat_pad,
            Report.longitude >= longitude - lng_pad,
            Report.longitude <= longitude + lng_pad,
            Report.status.notin_(["rejected", "repaired"]),
        )
        .all()
    )
    best: tuple[Report, float] | None = None
    for cand in candidates:
        if canonical_damage_family(cand.damage_type) != target_family:
            continue
        dist = haversine_meters(latitude, longitude, cand.latitude, cand.longitude)
        if dist <= radius_meters:
            if best is None or dist < best[1]:
                best = (cand, dist)
    return best


def merge_into_existing(
    existing: Report,
    new_damage_type: str,
    new_worst_severity: str,
    new_max_conf: float,
) -> Report:
    existing.confirmations = int(existing.confirmations or 1) + 1
    merged_sev = max_severity(existing.worst_severity, new_worst_severity)
    existing.worst_severity = merged_sev
    if merged_sev == "severe" and canonical_damage_family(existing.damage_type) == "pothole":
        existing.damage_type = "severe_pothole"
    elif new_damage_type == "severe_pothole" and existing.damage_type == "pothole":
        existing.damage_type = "severe_pothole"
    existing.max_confidence = round(max(float(existing.max_confidence or 0.0), float(new_max_conf)), 4)
    return existing
