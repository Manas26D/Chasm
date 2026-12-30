"""Dataset registry operations (database + storage)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import NotFoundError
from app.models.orm import Analysis, Dataset, GenerationJob, new_id
from app.services import storage
from app.services.profiling import profile_dataframe
from app.utils.files import remove_quietly, safe_display_name, strip_extension

logger = logging.getLogger("chasm.datasets")


def get_dataset(session: Session, dataset_id: str) -> Dataset:
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise NotFoundError(f"Dataset '{dataset_id}' was not found.", code="dataset_not_found")
    return dataset


def list_datasets(session: Session, role: str | None = None) -> list[Dataset]:
    query = select(Dataset).order_by(Dataset.created_at.desc())
    if role:
        query = query.where(Dataset.role == role)
    return list(session.scalars(query))


def register_frame(
    session: Session,
    frame: pd.DataFrame,
    *,
    name: str,
    role: str,
    source: str,
    original_filename: str | None = None,
    description: str = "",
    parent_dataset_id: str | None = None,
    delimiter: str = ",",
    encoding: str = "utf-8",
    stored_file: Path | None = None,
) -> Dataset:
    """Store and profile a dataset. ``stored_file``: a canonical CSV of ``frame`` to move into storage
    instead of re-serialising the frame."""
    dataset_id = new_id()
    path, size = storage.store_file(dataset_id, stored_file) if stored_file else storage.write_frame(dataset_id, frame)
    try:
        dataset = Dataset(
            id=dataset_id,
            name=name[:255],
            original_filename=(original_filename or f"{name}.csv")[:255],
            role=role,
            source=source,
            file_path=str(path),
            n_rows=int(frame.shape[0]),
            n_columns=int(frame.shape[1]),
            size_bytes=int(size),
            delimiter=delimiter,
            encoding=encoding,
            description=description,
            parent_dataset_id=parent_dataset_id,
            profile=profile_dataframe(frame),
        )
        session.add(dataset)
        session.flush()
    except Exception:
        storage.delete_file(path)
        raise
    logger.info("Registered dataset %s (%s, %s, %d rows)", dataset_id, role, source, frame.shape[0])
    return dataset


def create_from_upload(
    session: Session, stream: BinaryIO, filename: str | None, role: str, name: str | None = None
) -> tuple[Dataset, list[str]]:
    settings = get_settings()
    display = safe_display_name(filename)
    temp_path = storage.stream_to_temp(stream, settings.max_upload_bytes)
    try:
        parsed = storage.parse_csv_file(temp_path)
        dataset_name = (name or "").strip() or strip_extension(display)
        dataset = register_frame(
            session,
            parsed.frame,
            name=safe_display_name(dataset_name, fallback="dataset"),
            role=role,
            source="upload",
            original_filename=display,
            delimiter=parsed.delimiter,
            encoding=parsed.encoding,
            stored_file=temp_path if parsed.canonical else None,
        )
    finally:
        remove_quietly(temp_path)  # already moved into storage when canonical
    return dataset, parsed.warnings + list((dataset.profile or {}).get("warnings", []))


def load_dataset_frame(dataset: Dataset) -> pd.DataFrame:
    return storage.load_frame(dataset.file_path)


def delete_dataset(session: Session, dataset_id: str) -> dict[str, list[str]]:
    """Delete a dataset, datasets derived from it, and every analysis/generation job that uses them."""
    root = get_dataset(session, dataset_id)
    to_delete: list[Dataset] = [root]
    frontier = [root.id]
    while frontier:  # derived datasets (splits, generated outputs)
        children = list(session.scalars(select(Dataset).where(Dataset.parent_dataset_id.in_(frontier))))
        children = [c for c in children if c not in to_delete]
        to_delete.extend(children)
        frontier = [c.id for c in children]
    ids = [d.id for d in to_delete]

    analyses = list(
        session.scalars(
            select(Analysis).where(
                or_(
                    Analysis.real_dataset_id.in_(ids),
                    Analysis.synthetic_dataset_id.in_(ids),
                    Analysis.holdout_dataset_id.in_(ids),
                )
            )
        )
    )
    jobs = list(
        session.scalars(
            select(GenerationJob).where(
                or_(
                    GenerationJob.real_dataset_id.in_(ids),
                    GenerationJob.output_dataset_id.in_(ids),
                    GenerationJob.train_dataset_id.in_(ids),
                )
            )
        )
    )
    result = {
        "deleted_dataset_ids": ids,
        "deleted_analysis_ids": [a.id for a in analyses],
        "deleted_generation_job_ids": [j.id for j in jobs],
    }
    for obj in [*analyses, *jobs]:
        session.delete(obj)
    session.flush()
    paths = [d.file_path for d in to_delete]
    for dataset in to_delete:
        session.delete(dataset)
    session.flush()
    for path in paths:
        storage.delete_file(path)
    logger.info("Deleted %d dataset(s), %d analysis(es), %d generation job(s)", len(ids), len(analyses), len(jobs))
    return result


def deletion_impact(session: Session, dataset_id: str) -> dict[str, int]:
    root = get_dataset(session, dataset_id)
    derived = list(session.scalars(select(Dataset).where(Dataset.parent_dataset_id == root.id)))
    ids = [root.id] + [d.id for d in derived]
    n_analyses = len(
        list(
            session.scalars(
                select(Analysis.id).where(
                    or_(
                        Analysis.real_dataset_id.in_(ids),
                        Analysis.synthetic_dataset_id.in_(ids),
                        Analysis.holdout_dataset_id.in_(ids),
                    )
                )
            )
        )
    )
    return {"derived_datasets": len(derived), "analyses": n_analyses}
