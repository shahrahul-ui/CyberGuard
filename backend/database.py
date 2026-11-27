from __future__ import annotations

import logging
from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from backend.config import settings


logger = logging.getLogger("cyberguard.database")

# pool_pre_ping checks pooled connections before handing them to a request.
# pool_recycle limits the lifetime of long-idle connections.
# hide_parameters prevents bound values (which may contain sensitive data)
# from being included in SQLAlchemy's SQL logs and exception diagnostics.
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_recycle=settings.db_pool_recycle,
    pool_timeout=30,
    hide_parameters=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False,
)

Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """Create one session per request; rollback failures and always close it."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        # A failed request must not leave an open/failed transaction in the
        # session. The original exception is re-raised for FastAPI handling.
        try:
            db.rollback()
        except SQLAlchemyError:
            logger.exception("Database rollback failed while handling a request error")
        raise
    finally:
        try:
            db.close()
        except SQLAlchemyError:
            logger.exception("Database session close failed")


def check_database_connection() -> bool:
    """Run a lightweight database round-trip without exposing connection data."""
    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1")).scalar_one()
            return result == 1
    except SQLAlchemyError:
        logger.exception("Database connectivity check failed")
        return False


def dispose_database_connections() -> None:
    """Close idle pooled connections, for example during application shutdown."""
    try:
        engine.dispose()
        logger.info("Database connection pool disposed")
    except SQLAlchemyError:
        logger.exception("Could not dispose the database connection pool")
