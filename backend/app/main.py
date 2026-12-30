"""Chasm API application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analyses, datasets, generation, system
from app.core.config import get_settings
from app.core.database import init_engine
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.services import jobs

logger = logging.getLogger("chasm")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    init_engine()
    jobs.recover_interrupted_jobs()
    logger.info(
        "Chasm %s started (Gemini %s)",
        settings.version,
        "configured" if settings.gemini_configured else "not configured",
    )
    yield
    jobs.shutdown()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Chasm API",
        version=settings.version,
        description="Synthetic Data Gap Analyzer: compare real and synthetic tabular data for fidelity, coverage, "
        "downstream ML utility, privacy risk and subgroup fairness.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
        expose_headers=["Content-Disposition"],
    )
    register_exception_handlers(app)
    for module in (system, datasets, analyses, generation):
        app.include_router(module.router)
    return app


app = create_app()
