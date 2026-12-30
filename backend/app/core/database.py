"""SQLAlchemy engine/session management (SQLite by default, PostgreSQL via CHASM_DATABASE_URL)."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


logger = logging.getLogger("chasm.database")
_CONNECT_ATTEMPTS = 10  # ≈ 30 s in total with the backoff below

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _build_engine(url: str) -> Engine:
    connect_args: dict[str, object] = {}
    if url.startswith("sqlite"):
        # Background worker threads share the engine.
        connect_args = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _):  # pragma: no cover - trivial
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def init_engine(url: str | None = None) -> Engine:
    """(Re)initialise the global engine and create tables."""
    global _engine, _session_factory
    settings = get_settings()
    settings.ensure_directories()
    if _engine is not None:
        _engine.dispose()
    _engine = _build_engine(url or settings.resolved_database_url)
    _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)

    from app.models import orm  # noqa: F401  (register models)

    # A database server started alongside the API (docker compose) may need a few seconds before it
    # accepts connections: retry with backoff instead of failing the first start.
    for attempt in range(1, _CONNECT_ATTEMPTS + 1):
        try:
            Base.metadata.create_all(_engine)
            return _engine
        except OperationalError:
            if attempt == _CONNECT_ATTEMPTS:
                raise
            logger.warning("Database not reachable yet (attempt %d/%d); retrying", attempt, _CONNECT_ATTEMPTS)
            time.sleep(min(0.5 * 2 ** (attempt - 1), 5.0))
    raise AssertionError("unreachable")  # pragma: no cover


def get_engine() -> Engine:
    if _engine is None:
        init_engine()
    assert _engine is not None
    return _engine


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope for background jobs and services."""
    if _session_factory is None:
        init_engine()
    assert _session_factory is not None
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    with session_scope() as session:
        yield session
