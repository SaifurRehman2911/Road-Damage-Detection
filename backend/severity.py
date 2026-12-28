"""
severity.py — Reconciled deterministic severity classification (ANNOTATION_GUIDE.md).

Rules (all thresholds loaded from app/config.yaml):
  - Potholes (`pothole`, `severe_pothole`) with normalized box (xc, yc, w, h), A = w * h:
      * severe:   model_class == "severe_pothole"
                  OR A >= severe_min_area (0.035)
                  OR w >= severe_min_width (0.25)
                  OR (yc >= severe_fg_min_yc (0.55) AND A >= severe_fg_min_area (0.025))
      * mild:     not severe AND A < mild_max_area (0.010)
      * moderate: not severe AND A >= mild_max_area (0.010)
  - Non-pothole hazards (`speed_breaker`, `unpaved_road`):
      * severity = None (type label only, no pothole severity score).
  - Report-level `worst_severity` (for map coloring & dashboard sorting):
      * severe -> "severe" (red)
      * moderate OR any non-pothole hazard without severe pothole -> "moderate" (orange)
      * mild -> "mild" (green)
      * no detections -> "none" (grey)
"""
from __future__ import annotations

from typing import Any

SEVERITY_RANK = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}

DEFAULT_THRESHOLDS = {
    "mild_max_area": 0.010,
    "severe_min_area": 0.035,
    "severe_min_width": 0.25,
    "severe_fg_min_yc": 0.55,
    "severe_fg_min_area": 0.025,
}


def classify_detection_severity(
    class_name: str,
    xc: float,
    yc: float,
    w: float,
    h: float,
    thresholds: dict[str, float] | None = None,
) -> tuple[str, str | None]:
    """
    Returns (final_damage_type, severity_or_none).
    - Promotes `pothole` -> `severe_pothole` when severe geometric rule triggers.
    - Returns severity in {"mild", "moderate", "severe"} for potholes, None otherwise.
    """
    th = thresholds or DEFAULT_THRESHOLDS
    cname = class_name.strip().lower()
    if cname not in ("pothole", "severe_pothole"):
        return cname, None

    area = max(0.0, float(w)) * max(0.0, float(h))
    eps = 1e-12
    is_severe = (
        cname == "severe_pothole"
        or (area + eps) >= float(th["severe_min_area"])
        or (float(w) + eps) >= float(th["severe_min_width"])
        or ((float(yc) + eps) >= float(th["severe_fg_min_yc"]) and (area + eps) >= float(th["severe_fg_min_area"]))
    )
    if is_severe:
        return "severe_pothole", "severe"
    if (area + eps) < float(th["mild_max_area"]):
        return "pothole", "mild"
    return "pothole", "moderate"


def compute_worst_severity(detections: list[dict[str, Any]]) -> str:
    """
    Computes report-level worst severity across all detections for marker color:
      - severe (red) > moderate (orange) > mild (green) > none (grey).
      - Non-pothole hazards (speed_breaker, unpaved_road) have severity=None individually,
        and map to marker level 'moderate' (orange) if no severe pothole is present.
    """
    if not detections:
        return "none"
    best = "none"
    for d in detections:
        sev = d.get("severity")
        if sev in SEVERITY_RANK:
            cand = sev
        else:
            # Type-only hazard (speed_breaker / unpaved_road)
            cand = "moderate"
        if SEVERITY_RANK[cand] > SEVERITY_RANK[best]:
            best = cand
    return best


def compute_primary_damage_type(detections: list[dict[str, Any]]) -> str:
    """Picks canonical damage type for 25m de-duplication & dashboard badges."""
    if not detections:
        return "none"
    # Prioritize highest-severity detection, tie-break by highest confidence
    def _key(d: dict[str, Any]) -> tuple[int, float]:
        sev = d.get("severity")
        rank = SEVERITY_RANK.get(sev, 2) if sev is not None else 2
        return (rank, float(d.get("confidence", 0.0)))

    top = max(detections, key=_key)
    dtype = str(top.get("class_name", "none"))
    # Merge pothole / severe_pothole under canonical "pothole" family for dedup?
    # Keep exact class_name for display; dedup helper normalizes pothole family cleanly.
    return dtype


def max_severity(sev_a: str, sev_b: str) -> str:
    ra = SEVERITY_RANK.get(sev_a, 0)
    rb = SEVERITY_RANK.get(sev_b, 0)
    return sev_a if ra >= rb else sev_b
