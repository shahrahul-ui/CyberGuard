
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import make_url


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _read_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc

    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return value


def _read_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc

    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return value


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    database_url: str = field(repr=False)
    model_path: Path
    model_threshold: float
    model_name: str
    allowed_origins: list[str]
    log_level: str
    db_pool_size: int
    db_max_overflow: int
    db_pool_recycle: int


def load_settings() -> Settings:
    database_url = os.getenv("DATABASE_URL", "").strip()

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Create a project-root .env file "
            "using .env.example as the template."
        )

    try:
        parsed_url = make_url(database_url)
    except Exception:
        raise ValueError("DATABASE_URL is not a valid database URL.") from None

    if parsed_url.drivername not in {
        "postgresql",
        "postgresql+psycopg2",
        "postgresql+psycopg",
    }:
        raise ValueError(
            "DATABASE_URL must use a supported PostgreSQL driver."
        )

    if not parsed_url.host or not parsed_url.database:
        raise ValueError(
            "DATABASE_URL must include a database host and database name."
        )

    model_path_value = os.getenv(
        "MODEL_PATH",
        "trained_models/random_forest_chronological.joblib",
    ).strip()

    if not model_path_value:
        raise ValueError("MODEL_PATH cannot be empty.")

    model_path = Path(model_path_value)

    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path

    threshold = _read_float("MODEL_THRESHOLD", 0.65, 0.0, 1.0)

    model_name = os.getenv("MODEL_NAME", "Random Forest").strip()

    if not model_name:
        raise ValueError("MODEL_NAME cannot be empty.")

    origins_raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500",
    )

    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in origins_raw.split(",")
        if origin.strip()
    ]

    if not allowed_origins:
        raise ValueError("ALLOWED_ORIGINS must contain at least one origin.")

    if "*" in allowed_origins:
        raise ValueError("Wildcard CORS origins are not allowed.")

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()

    if log_level not in {
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    }:
        raise ValueError(
            "LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL."
        )

    return Settings(
        base_dir=BASE_DIR,
        database_url=database_url,
        model_path=model_path,
        model_threshold=threshold,
        model_name=model_name,
        allowed_origins=allowed_origins,
        log_level=log_level,
        db_pool_size=_read_int("DB_POOL_SIZE", 5, 1, 50),
        db_max_overflow=_read_int("DB_MAX_OVERFLOW", 10, 0, 100),
        db_pool_recycle=_read_int("DB_POOL_RECYCLE", 1800, 60, 86400),
    )


settings = load_settings()
