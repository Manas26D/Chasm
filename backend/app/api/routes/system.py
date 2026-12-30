"""Health, dashboard and (non-secret) settings endpoints."""

from __future__ import annotations

import logging
import tempfile
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.services.dashboard import dashboard_summary
from app.services.explanations.gemini import GeminiClient, LLMError
from app.services.generation import sdv_available, sdv_version

logger = logging.getLogger("chasm.system")
router = APIRouter(prefix="/api", tags=["system"])
DB = Annotated[Session, Depends(get_db)]


def _storage_writable() -> bool:
    """Uploads, generated datasets and the SQLite file need a writable data directory."""
    try:
        directory = get_settings().tmp_dir
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix="health-", delete=True) as handle:
            handle.write(b"ok")
        return True
    except OSError:
        return False


@router.get("/health", summary="Service health (503 when the database or storage is unusable)")
def health(db: DB) -> JSONResponse:
    settings = get_settings()
    try:
        db.execute(text("SELECT 1"))
        database = "ok"
    except SQLAlchemyError:
        logger.exception("Health check: database unavailable")
        database = "unavailable"
    storage = "ok" if _storage_writable() else "not writable"
    healthy = database == "ok" and storage == "ok"
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "ok" if healthy else "degraded",
            "version": settings.version,
            "database": database,
            "storage": storage,
            "sdv_available": sdv_available(),
            "gemini_configured": settings.gemini_configured,
        },
    )


@router.get("/dashboard", summary="Dashboard aggregates from completed analyses")
def dashboard(db: DB) -> dict[str, Any]:
    return dashboard_summary(db)


@router.get("/settings", summary="Effective configuration (secrets are never returned)")
def read_settings() -> dict[str, Any]:
    s = get_settings()
    return {
        "version": s.version,
        "llm": {
            "provider": "gemini",
            "configured": s.gemini_configured,
            "model": s.gemini_model,
            "timeout_seconds": s.gemini_timeout_seconds,
            "data_sent": "Aggregate metrics only; raw dataset records are never sent.",
        },
        "limits": {
            "max_upload_mb": s.max_upload_mb,
            "max_rows": s.max_rows,
            "max_columns": s.max_columns,
            "ml_max_rows": s.ml_max_rows,
            "privacy_max_rows": s.privacy_max_rows,
            "coverage_max_rows": s.coverage_max_rows,
            "analysis_workers": s.analysis_workers,
            "generation_max_rows": s.generation_max_rows,
            "generation_max_epochs": s.generation_max_epochs,
        },
        "generation": {"sdv_available": sdv_available(), "sdv_version": sdv_version()},
        "storage": {"database": "postgresql" if s.resolved_database_url.startswith("postgres") else "sqlite"},
    }


@router.post("/settings/llm/test", summary="Check that the configured Gemini key works")
def test_llm() -> dict[str, Any]:
    client = GeminiClient(get_settings())
    try:
        return {**client.ping(), "model": get_settings().gemini_model}
    except LLMError as exc:
        return {"ok": False, "kind": exc.kind, "message": exc.message}
