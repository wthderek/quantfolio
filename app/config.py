from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SQLITE_PATH = os.getenv(
    "SQLITE_PATH",
    str(BASE_DIR / "data_cache" / "quantfolio.db"),
)

_raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
)
CORS_ORIGINS: list[str] = [o.strip() for o in _raw_origins.split(",") if o.strip()]

CACHE_TTL_HOURS: float = float(os.getenv("CACHE_TTL_HOURS", "12"))
DEFAULT_MARGIN_SPREAD: float = float(os.getenv("DEFAULT_MARGIN_SPREAD", "0.015"))
DEFAULT_RF_FALLBACK_ANNUAL: float = 0.02
TRADING_DAYS_PER_YEAR: int = 252
