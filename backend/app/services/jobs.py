"""Background job execution using a bounded thread pool.

Long-running analyses and generation jobs run off the request thread. Their state is persisted
in the database (pending → running → completed | failed) so the frontend can poll it.
Jobs left ``pending``/``running`` by a previous process are marked failed at startup.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime

from sqlalchemy import update

from app.core.config import get_settings
from app.core.database import session_scope

logger = logging.getLogger("chasm.jobs")
_executor: ThreadPoolExecutor | None = None


def get_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=get_settings().analysis_workers, thread_name_prefix="chasm-job")
    return _executor


def submit(fn: Callable[..., None], *args: object) -> Future[None] | None:
    if get_settings().run_jobs_inline:
        fn(*args)
        return None
    future = get_executor().submit(fn, *args)

    def _log_failure(f: Future[None]) -> None:
        exc = f.exception()
        if exc is not None:  # job functions record their own failures; this is a last-resort log
            logger.error("Background job raised %s", type(exc).__name__)

    future.add_done_callback(_log_failure)
    return future


def shutdown() -> None:
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False, cancel_futures=True)
        _executor = None


def recover_interrupted_jobs() -> int:
    from app.models.orm import Analysis, GenerationJob

    message = "Interrupted: the server restarted before this job finished. Run it again."
    count = 0
    with session_scope() as session:
        for model in (Analysis, GenerationJob):
            result = session.execute(
                update(model)
                .where(model.status.in_(("pending", "running")))
                .values(status="failed", error=message, stage="Interrupted", completed_at=datetime.now(UTC))
            )
            count += result.rowcount or 0
    if count:
        logger.warning("Marked %d interrupted job(s) as failed", count)
    return count
