"""
config.py — Single source of truth for RoadWatch PK settings.
Loads app/config.yaml + optional app/.env (never stores secrets in code).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
STORAGE_DIR = PROJECT_ROOT / "data" / "app_storage"
IMAGES_DIR = STORAGE_DIR / "images"
THUMBS_DIR = STORAGE_DIR / "thumbs"
ANNOTATED_DIR = STORAGE_DIR / "annotated"
DB_PATH = STORAGE_DIR / "roadwatch.db"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def _ensure_dirs() -> None:
    for d in (STORAGE_DIR, IMAGES_DIR, THUMBS_DIR, ANNOTATED_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_settings() -> dict[str, Any]:
    _ensure_dirs()
    env_file = BACKEND_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    cfg_path = BACKEND_DIR / "config.yaml"
    cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # Optional rate-limit env overrides (useful for benchmarking & tests)
    if os.getenv("RATE_LIMIT_ANALYZE_PER_MIN"):
        cfg["rate_limit"]["analyze_per_minute"] = int(os.getenv("RATE_LIMIT_ANALYZE_PER_MIN"))
    if os.getenv("RATE_LIMIT_SUBMIT_PER_MIN"):
        cfg["rate_limit"]["submit_per_minute"] = int(os.getenv("RATE_LIMIT_SUBMIT_PER_MIN"))

    # Environment overrides
    model_mode = os.getenv("MODEL_MODE", cfg["app"]["default_model_mode"]).strip().lower()
    if model_mode not in cfg["models"]:
        model_mode = cfg["app"]["default_model_mode"]
    cfg["runtime"] = {
        "host": os.getenv("HOST", "127.0.0.1"),
        "port": int(os.getenv("PORT", "8000")),
        "model_mode": model_mode,
        "admin_password": os.getenv("ADMIN_PASSWORD", "roadwatch-admin-change-me"),
        "cors_origins": [
            o.strip()
            for o in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
            if o.strip()
        ],
        "intra_op_threads": int(os.getenv("INTRA_OP_THREADS", str(cfg["inference"]["intra_op_threads"]))),
        "db_path": os.getenv("ROADWATCH_DB_PATH", str(DB_PATH)),
    }

    # Resolve relative paths against BACKEND_DIR cleanly
    for m_key, m_cfg in cfg["models"].items():
        m_cfg["onnx_abs"] = str((BACKEND_DIR / m_cfg["onnx_path"]).resolve())
        m_cfg["pt_abs"] = str((BACKEND_DIR / m_cfg["pt_path"]).resolve())
    cfg["privacy"]["yunet_abs"] = str((BACKEND_DIR / cfg["privacy"]["yunet_model_path"]).resolve())
    cfg["classes"] = {int(k): str(v) for k, v in cfg["classes"].items()}
    return cfg
