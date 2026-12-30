"""Filename sanitisation and small filesystem helpers."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._ -]+")


def safe_display_name(filename: str | None, fallback: str = "dataset.csv", max_length: int = 120) -> str:
    """Return a filename safe to display and store as metadata.

    Strips directory components (``../../etc/passwd`` -> ``passwd``), control characters
    and anything outside a conservative character set. Stored files never use this name:
    they are always written as ``<uuid>.csv`` inside the data directory.
    """
    if not filename:
        return fallback
    name = filename.replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFKC", name)
    name = "".join(ch for ch in name if ch.isprintable())
    name = _SAFE_CHARS.sub("_", name).strip(" .")
    if not name:
        return fallback
    return name[:max_length]


def strip_extension(name: str) -> str:
    return name[:-4] if name.lower().endswith(".csv") else name


def remove_quietly(path: Path | str | None) -> None:
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass
