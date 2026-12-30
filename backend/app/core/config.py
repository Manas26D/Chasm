"""Application configuration, loaded from environment variables (prefix ``CHASM_``).

Every setting has a safe default so the application runs with no ``.env`` file.
Secrets (the Gemini API key) are read here only and are never returned by the API.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> repository root is three levels above ``app``.
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CHASM_",
        env_file=(str(REPO_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Chasm"
    version: str = "1.0.0"

    # --- Storage -------------------------------------------------------------
    data_dir: Path = Field(default=REPO_ROOT / "data")
    database_url: str = ""
    sample_dir: Path = Field(default=REPO_ROOT / "sample_data")

    # --- Upload limits -------------------------------------------------------
    max_upload_mb: int = Field(default=50, ge=1, le=2048)
    max_rows: int = Field(default=500_000, ge=10)
    max_columns: int = Field(default=500, ge=1)

    # --- Analysis resource limits -------------------------------------------
    analysis_workers: int = Field(default=2, ge=1, le=16)
    ml_max_rows: int = Field(default=50_000, ge=100)
    privacy_max_rows: int = Field(default=20_000, ge=100)
    coverage_max_rows: int = Field(default=20_000, ge=100)
    # Threads per model fit (0 = every CPU available to the process).
    ml_threads: int = Field(default=0, ge=0, le=64)
    # Run background jobs synchronously inside the request (used by some tests).
    run_jobs_inline: bool = False

    # --- Synthetic generation -----------------------------------------------
    generation_max_rows: int = Field(default=50_000, ge=10)
    generation_max_epochs: int = Field(default=500, ge=1)

    # --- AI explanations -----------------------------------------------------
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = Field(default=30.0, gt=0)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # --- HTTP ---------------------------------------------------------------
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080"

    log_level: str = "INFO"

    @field_validator("data_dir", "sample_dir", mode="before")
    @classmethod
    def _resolve_dirs(cls, value: object, info: ValidationInfo) -> Path:
        if value in (None, ""):
            return REPO_ROOT / ("data" if info.field_name == "data_dir" else "sample_data")
        path = Path(str(value))
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    # --- Derived values -----------------------------------------------------
    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def report_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'chasm.sqlite3').as_posix()}"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.get_secret_value().strip())

    def ensure_directories(self) -> None:
        for directory in (self.data_dir, self.upload_dir, self.report_dir, self.tmp_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
