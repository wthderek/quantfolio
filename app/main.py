from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.api.routes import _cache, router
from app.config import CORS_ORIGINS
from app.data.universe import ALL_UNIVERSE_ASSETS

INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _cache.init_db()
    _cache.seed_etf_universe(ALL_UNIVERSE_ASSETS)
    yield


app = FastAPI(
    title="QuantFolio API",
    description="Free, open-source portfolio backtesting, optimization, and improvement engine.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS if CORS_ORIGINS else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML.read_text(encoding="utf-8"))
