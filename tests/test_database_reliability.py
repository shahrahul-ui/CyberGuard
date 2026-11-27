"""
CyberGuard database reliability tests.

Copy this file to:
    tests/test_database_reliability.py

Run from the project root:
    python -m pytest tests/test_database_reliability.py -v

These tests replace the database session and engine with test doubles.
They do not connect to or modify your real PostgreSQL database.
"""

from contextlib import contextmanager

import pytest
from sqlalchemy.exc import SQLAlchemyError

from backend import database


class FakeSession:
    def __init__(self, rollback_error=None, close_error=None):
        self.rollback_calls = 0
        self.close_calls = 0
        self.rollback_error = rollback_error
        self.close_error = close_error

    def rollback(self):
        self.rollback_calls += 1
        if self.rollback_error:
            raise self.rollback_error

    def close(self):
        self.close_calls += 1
        if self.close_error:
            raise self.close_error


def test_get_db_yields_session_and_closes_it(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(database, "SessionLocal", lambda: session)

    generator = database.get_db()
    yielded_session = next(generator)

    assert yielded_session is session

    with pytest.raises(StopIteration):
        next(generator)

    assert session.rollback_calls == 0
    assert session.close_calls == 1


def test_get_db_rolls_back_after_request_exception_and_closes(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(database, "SessionLocal", lambda: session)

    generator = database.get_db()
    assert next(generator) is session

    with pytest.raises(RuntimeError, match="simulated request failure"):
        generator.throw(RuntimeError("simulated request failure"))

    assert session.rollback_calls == 1
    assert session.close_calls == 1


def test_get_db_preserves_original_error_if_rollback_fails(monkeypatch):
    session = FakeSession(rollback_error=SQLAlchemyError("rollback failed"))
    monkeypatch.setattr(database, "SessionLocal", lambda: session)

    generator = database.get_db()
    next(generator)

    with pytest.raises(RuntimeError, match="original request failure"):
        generator.throw(RuntimeError("original request failure"))

    assert session.rollback_calls == 1
    assert session.close_calls == 1


def test_check_database_connection_returns_true_when_select_one_succeeds(monkeypatch):
    class FakeResult:
        def scalar_one(self):
            return 1

    class FakeConnection:
        def execute(self, statement):
            assert str(statement) == "SELECT 1"
            return FakeResult()

    @contextmanager
    def fake_connect():
        yield FakeConnection()

    class FakeEngine:
        connect = staticmethod(fake_connect)

    monkeypatch.setattr(database, "engine", FakeEngine())

    assert database.check_database_connection() is True


def test_check_database_connection_returns_false_on_sqlalchemy_error(monkeypatch):
    class FakeEngine:
        @staticmethod
        def connect():
            raise SQLAlchemyError("simulated connection failure")

    monkeypatch.setattr(database, "engine", FakeEngine())

    assert database.check_database_connection() is False


def test_dispose_database_connections_calls_engine_dispose(monkeypatch):
    class FakeEngine:
        def __init__(self):
            self.dispose_called = False

        def dispose(self):
            self.dispose_called = True

    fake_engine = FakeEngine()
    monkeypatch.setattr(database, "engine", fake_engine)

    database.dispose_database_connections()

    assert fake_engine.dispose_called is True


def test_dispose_database_connections_handles_sqlalchemy_error(monkeypatch):
    class FakeEngine:
        def dispose(self):
            raise SQLAlchemyError("simulated dispose failure")

    monkeypatch.setattr(database, "engine", FakeEngine())

    # The function should log the failure rather than propagate it.
    database.dispose_database_connections()
