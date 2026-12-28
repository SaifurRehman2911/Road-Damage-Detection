"""
cache.py — Short-lived thread-safe TTL LRU cache storing analysis results by token
so POST /api/reports submits in < 50 ms with ZERO second model run.
"""
from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CachedAnalysis:
    token: str
    created_at: float
    bgr: np.ndarray
    detections: list[dict[str, Any]]
    worst_severity: str
    primary_damage_type: str
    max_confidence: float
    model_id: str
    model_ms: float
    exif_gps: dict[str, float] | None


class AnalysisTokenCache:
    def __init__(self, ttl_sec: int = 900, max_items: int = 128) -> None:
        self.ttl_sec = int(ttl_sec)
        self.max_items = int(max_items)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, CachedAnalysis] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._store.items() if now - v.created_at > self.ttl_sec]
        for k in expired:
            self._store.pop(k, None)

    def put(
        self,
        bgr: np.ndarray,
        detections: list[dict[str, Any]],
        worst_severity: str,
        primary_damage_type: str,
        model_id: str,
        model_ms: float,
        exif_gps: dict[str, float] | None,
    ) -> str:
        token = secrets.token_urlsafe(18)
        now = time.time()
        max_conf = max((float(d["confidence"]) for d in detections), default=0.0)
        entry = CachedAnalysis(
            token=token,
            created_at=now,
            bgr=bgr,
            detections=detections,
            worst_severity=worst_severity,
            primary_damage_type=primary_damage_type,
            max_confidence=round(max_conf, 4),
            model_id=model_id,
            model_ms=model_ms,
            exif_gps=exif_gps,
        )
        with self._lock:
            self._evict_expired(now)
            self._store[token] = entry
            self._store.move_to_end(token)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)
        return token

    def pop(self, token: str) -> CachedAnalysis | None:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            return self._store.pop(token, None)

    def get(self, token: str) -> CachedAnalysis | None:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            return self._store.get(token)
