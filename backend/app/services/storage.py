"""Dataset file storage: validated CSV ingestion, normalised on-disk copies, cached loading.

Uploaded files are never executed or interpreted beyond CSV parsing. They are streamed to a
temporary file with a hard size limit, parsed with pandas, validated, and re-written as a
normalised UTF-8, comma-separated CSV named ``<dataset_id>.csv`` inside the data directory.
"""

from __future__ import annotations

import codecs
import csv
import io
import logging
import shutil
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from app.core.config import get_settings
from app.core.errors import PayloadTooLargeError, ValidationFailedError
from app.utils.files import remove_quietly

logger = logging.getLogger("chasm.storage")

_CHUNK = 1024 * 1024
_SNIFF_BYTES = 64 * 1024
_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


@dataclass
class ParsedCsv:
    frame: pd.DataFrame
    delimiter: str
    encoding: str
    warnings: list[str] = field(default_factory=list)
    # True when the file is already in the stored form (UTF-8 without BOM, commas, clean headers): reading
    # it back with load_frame yields exactly ``frame``, so it can be stored without re-serialising.
    canonical: bool = False


def stream_to_temp(source: BinaryIO, max_bytes: int) -> Path:
    """Copy an upload stream to a temp file, aborting as soon as it exceeds ``max_bytes``."""
    settings = get_settings()
    settings.ensure_directories()
    import tempfile

    handle = tempfile.NamedTemporaryFile(delete=False, dir=settings.tmp_dir, suffix=".upload")
    written = 0
    try:
        with handle:
            while chunk := source.read(_CHUNK):
                written += len(chunk)
                if written > max_bytes:
                    raise PayloadTooLargeError(
                        f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.",
                        details={"limit_bytes": max_bytes},
                    )
                handle.write(chunk)
    except Exception:
        remove_quietly(handle.name)
        raise
    return Path(handle.name)


def _detect_encoding(path: Path) -> str:
    for encoding in _ENCODINGS:
        try:
            with open(path, encoding=encoding) as fh:
                while fh.read(_CHUNK):
                    pass
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"  # pragma: no cover - latin-1 decodes any byte sequence


def _detect_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def parse_csv_file(path: Path) -> ParsedCsv:
    """Parse and validate a CSV file. Raises ``ValidationFailedError`` with a readable message."""
    settings = get_settings()
    size = path.stat().st_size
    if size == 0:
        raise ValidationFailedError("The file is empty.", code="empty_file")

    with open(path, "rb") as fh:
        head = fh.read(_SNIFF_BYTES)
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        # UTF-16 text (e.g. Excel "Unicode" exports) contains NUL bytes but is not binary.
        return _parse_frame(path, "utf-16", head.decode("utf-16", errors="ignore"), settings, has_bom=True)
    if b"\x00" in head:
        raise ValidationFailedError(
            "The file appears to be binary (e.g. Excel or compressed), not a text CSV file.",
            code="not_csv",
        )

    encoding = _detect_encoding(path)
    has_bom = head.startswith(codecs.BOM_UTF8)
    return _parse_frame(path, encoding, head.decode(encoding, errors="ignore"), settings, has_bom=has_bom)


def _parse_frame(path: Path, encoding: str, sample: str, settings: Any, *, has_bom: bool) -> ParsedCsv:
    # Cut the sample at the last newline so the sniffer sees complete rows.
    if "\n" in sample:
        sample = sample[: sample.rfind("\n")]
    delimiter = _detect_delimiter(sample)
    warnings: list[str] = []

    # Inspect the raw header: pandas would silently rename duplicate columns to "x.1".
    try:
        header = next(csv.reader(io.StringIO(sample.splitlines()[0] if sample else ""), delimiter=delimiter))
    except StopIteration:
        header = []
    stripped = [name.strip() for name in header]
    duplicates = sorted({name for name in stripped if stripped.count(name) > 1 and name})
    if duplicates:
        raise ValidationFailedError(
            "The header contains duplicate column names.",
            code="duplicate_columns",
            details={"columns": duplicates[:20]},
        )

    try:
        frame = pd.read_csv(
            path,
            sep=delimiter,
            encoding=encoding,
            on_bad_lines="error",
            low_memory=False,
            skip_blank_lines=True,
        )
    except pd.errors.EmptyDataError as exc:
        raise ValidationFailedError("The file contains no columns or data.", code="empty_file") from exc
    except pd.errors.ParserError as exc:
        # The pandas message names the offending line number; it does not echo row contents.
        message = str(exc).splitlines()[0][:300]
        raise ValidationFailedError(f"The CSV file is malformed: {message}", code="malformed_csv") from exc
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValidationFailedError("The file could not be parsed as CSV.", code="malformed_csv") from exc

    if frame.shape[1] == 0:
        raise ValidationFailedError("The file has no columns.", code="empty_file")
    if frame.shape[0] == 0:
        raise ValidationFailedError("The file has a header but no data rows.", code="no_rows")
    if frame.shape[0] > settings.max_rows:
        raise ValidationFailedError(
            f"The file has {frame.shape[0]:,} rows; the limit is {settings.max_rows:,}.",
            code="too_many_rows",
        )
    if frame.shape[1] > settings.max_columns:
        raise ValidationFailedError(
            f"The file has {frame.shape[1]:,} columns; the limit is {settings.max_columns:,}.",
            code="too_many_columns",
        )

    renamed = {column: str(column).strip() for column in frame.columns if str(column) != str(column).strip()}
    if renamed:
        frame = frame.rename(columns=renamed)
        warnings.append(f"Trimmed surrounding whitespace from {len(renamed)} column name(s).")
    unnamed = [str(c) for c in frame.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        warnings.append(
            f"{len(unnamed)} column(s) have no header name ({', '.join(unnamed[:5])}); "
            "these are often exported row indexes."
        )
    if frame.shape[1] == 1:
        warnings.append("Only one column was detected. Check that the delimiter is correct.")
    if delimiter != ",":
        warnings.append(f"Detected delimiter {delimiter!r}; the stored copy uses commas.")
    if encoding not in ("utf-8-sig", "utf-8"):
        warnings.append(f"File decoded as {encoding}; the stored copy uses UTF-8.")
    frame.columns = [str(c) for c in frame.columns]
    canonical = delimiter == "," and encoding in ("utf-8-sig", "utf-8") and not has_bom and not renamed
    return ParsedCsv(frame=frame, delimiter=delimiter, encoding=encoding, warnings=warnings, canonical=canonical)


def dataset_path(dataset_id: str) -> Path:
    return get_settings().upload_dir / f"{dataset_id}.csv"


def write_frame(dataset_id: str, frame: pd.DataFrame) -> tuple[Path, int]:
    settings = get_settings()
    settings.ensure_directories()
    target = dataset_path(dataset_id)
    tmp = target.with_suffix(".csv.partial")
    frame.to_csv(tmp, index=False, encoding="utf-8")
    shutil.move(str(tmp), str(target))
    return target, target.stat().st_size


def store_file(dataset_id: str, source: Path) -> tuple[Path, int]:
    """Move an already-canonical CSV into storage (see ``ParsedCsv.canonical``)."""
    settings = get_settings()
    settings.ensure_directories()
    target = dataset_path(dataset_id)
    tmp = target.with_suffix(".csv.partial")
    shutil.move(str(source), str(tmp))
    shutil.move(str(tmp), str(target))
    return target, target.stat().st_size


# --- Cached loading ------------------------------------------------------------------

_CACHE_LIMIT = 8
# Total memory the cache may hold. Frames are measured on insert; one larger than the whole budget is
# returned without being cached, so a few very large uploads cannot pin gigabytes of RAM.
_CACHE_BYTES = 512 * 1024 * 1024
_cache: OrderedDict[tuple[str, float], tuple[pd.DataFrame, int]] = OrderedDict()
_cache_lock = threading.Lock()


def load_frame(path: str | Path) -> pd.DataFrame:
    """Load a stored (normalised) dataset. Returns a copy; callers may mutate it freely."""
    file_path = Path(path)
    if not file_path.exists():
        raise ValidationFailedError("The dataset file is missing from storage.", code="dataset_file_missing")
    key = (str(file_path), file_path.stat().st_mtime)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key][0].copy()
    frame = pd.read_csv(file_path, low_memory=False)
    frame.columns = [str(c) for c in frame.columns]
    size = int(frame.memory_usage(deep=True).sum())
    if size > _CACHE_BYTES:
        return frame
    with _cache_lock:
        _cache[key] = (frame, size)
        while len(_cache) > _CACHE_LIMIT or sum(n for _, n in _cache.values()) > _CACHE_BYTES:
            _cache.popitem(last=False)
    return frame.copy()


def evict(path: str | Path) -> None:
    with _cache_lock:
        for key in [k for k in _cache if k[0] == str(Path(path))]:
            del _cache[key]


def delete_file(path: str | Path) -> None:
    evict(path)
    remove_quietly(path)
    logger.info("Deleted dataset file %s", Path(path).name)
