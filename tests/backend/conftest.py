"""Shared fixtures. Each test session uses an isolated temporary data directory and SQLite file."""

from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_TMP = tempfile.mkdtemp(prefix="chasm-tests-")
os.environ["CHASM_DATA_DIR"] = _TMP
os.environ["CHASM_RUN_JOBS_INLINE"] = "true"
os.environ["CHASM_GEMINI_API_KEY"] = ""
os.environ["CHASM_LOG_LEVEL"] = "WARNING"

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import get_settings  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "sample_data"


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def make_customers(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    income = (20_000 + age * 900 + rng.normal(0, 8_000, n)).round()
    region = rng.choice(["north", "south", "east", "west"], n, p=[0.4, 0.3, 0.2, 0.1])
    group = rng.choice(["a", "b"], n, p=[0.6, 0.4])
    score = 0.00004 * income + 0.6 * (region == "north") - 2.4 + rng.normal(0, 0.6, n)
    target = np.where(score > 0, "yes", "no")
    return pd.DataFrame({"age": age, "income": income, "region": region, "group": group, "target": target})


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def upload(
    client: TestClient,
    frame_or_bytes: pd.DataFrame | bytes,
    role: str,
    filename: str = "data.csv",
    name: str | None = None,
):
    content = frame_or_bytes if isinstance(frame_or_bytes, bytes) else csv_bytes(frame_or_bytes)
    data = {"role": role}
    if name:
        data["name"] = name
    return client.post("/api/datasets/upload", files={"file": (filename, io.BytesIO(content), "text/csv")}, data=data)


@pytest.fixture
def real_frame() -> pd.DataFrame:
    return make_customers(400, seed=1)


@pytest.fixture
def synth_frame() -> pd.DataFrame:
    return make_customers(400, seed=2)
