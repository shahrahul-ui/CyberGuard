
"""
CyberGuard API security and regression tests.

Run from the project root:
    python -m pytest tests/test_api.py -v

Run the complete test suite:
    python -m pytest -v

Tests use fake database sessions and do not modify real PostgreSQL data.
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from backend import main


ALLOWED_ORIGIN = "http://127.0.0.1:5500"
BLOCKED_ORIGIN = "http://malicious-example.com"


# ---------------------------------------------------------------------
# 1. Fake database objects
# ---------------------------------------------------------------------

class FakeQuery:
    """Minimal SQLAlchemy query substitute for API tests."""

    def __init__(self, records):
        self.records = list(records)

    def filter(self, condition):
        field_name = condition.left.key
        expected_value = condition.right.value

        self.records = [
            record for record in self.records
            if getattr(record, field_name) == expected_value
        ]
        return self

    def count(self):
        return len(self.records)

    def order_by(self, *args):
        # Test records are supplied in descending ID order.
        return self

    def offset(self, value):
        self.records = self.records[value:]
        return self

    def limit(self, value):
        self.records = self.records[:value]
        return self

    def all(self):
        return self.records


class FakeDatabaseSession:
    """Fake SQLAlchemy session that never connects to PostgreSQL."""

    def __init__(self, records=None, commit_error=None, query_error=None):
        self.records = records or []
        self.added_objects = []
        self.rollback_called = False
        self.commit_error = commit_error
        self.query_error = query_error

    def add(self, obj):
        self.added_objects.append(obj)

    def commit(self):
        if self.commit_error:
            raise self.commit_error

    def refresh(self, obj):
        obj.id = 999
        obj.created_at = datetime.now(timezone.utc)

    def rollback(self):
        self.rollback_called = True

    def query(self, model):
        if self.query_error:
            raise self.query_error

        return FakeQuery(self.records)


def make_record(
    record_id,
    prediction,
    alert_status,
    severity,
    benign_probability=80.0,
    infiltration_probability=20.0,
):
    """Create a fake prediction history record."""

    return SimpleNamespace(
        id=record_id,
        prediction=prediction,
        alert_status=alert_status,
        severity=severity,
        benign_probability=benign_probability,
        infiltration_probability=infiltration_probability,
        model_name="Random Forest",
        created_at=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------
# 2. Fixtures and helpers
# ---------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    main._request_timestamps.clear()

    main.app.dependency_overrides[main.get_db] = (
        lambda: FakeDatabaseSession()
    )

    # Prevent API tests from disposing the real database engine.
    monkeypatch.setattr(
        main,
        "dispose_database_connections",
        lambda: None,
    )

    with TestClient(main.app) as test_client:
        yield test_client

    main.app.dependency_overrides.clear()
    main._request_timestamps.clear()


def override_database(session):
    """Replace the database dependency for an individual test."""

    main.app.dependency_overrides[main.get_db] = lambda: session


def valid_payload():
    """Create a payload with all 78 expected model features."""

    return {
        "features": {
            name: 1.0
            for name in main.expected_features
        }
    }


def sample_records():
    """Create sample records for history and dashboard tests."""

    return [
        make_record(
            3, "Infiltration", "ALERT", "HIGH", 20.0, 80.0
        ),
        make_record(
            2, "Benign", "NORMAL", "NONE", 90.0, 10.0
        ),
        make_record(
            1, "Infiltration", "ALERT", "HIGH", 15.0, 85.0
        ),
    ]


# ---------------------------------------------------------------------
# 3. Health and security tests
# ---------------------------------------------------------------------

def test_health_endpoint_reports_loaded_model(client):
    response = client.get("/health")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["expected_features"] == 78
    assert body["threshold"] == main.THRESHOLD


def test_security_headers_are_present(client):
    response = client.get("/health")

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"

    assert response.headers["Referrer-Policy"] == (
        "strict-origin-when-cross-origin"
    )

    assert response.headers["Permissions-Policy"] == (
        "camera=(), microphone=(), geolocation=()"
    )

    assert response.headers["Cache-Control"] == "no-store"


def test_cors_allows_configured_frontend_origin(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200

    assert (
        response.headers["access-control-allow-origin"]
        == ALLOWED_ORIGIN
    )


def test_cors_does_not_allow_unconfigured_origin(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": BLOCKED_ORIGIN,
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400

    assert (
        "access-control-allow-origin"
        not in response.headers
    )


# ---------------------------------------------------------------------
# 4. Prediction input validation tests
# ---------------------------------------------------------------------

def test_prediction_rejects_empty_features(client):
    response = client.post(
        "/predict",
        json={"features": {}},
    )

    assert response.status_code == 422


def test_prediction_rejects_string_feature_value(client):
    payload = valid_payload()

    first_feature = main.expected_features[0]
    payload["features"][first_feature] = "not-a-number"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_prediction_rejects_unknown_feature(client):
    payload = valid_payload()

    removed_feature = main.expected_features[0]
    del payload["features"][removed_feature]

    payload["features"]["unexpected_feature"] = 1.0

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    detail = response.json()["detail"]

    assert isinstance(detail, dict)
    assert "unexpected_feature" in detail["extra_features"]
    assert removed_feature in detail["missing_features"]


def test_prediction_rejects_missing_feature(client):
    payload = valid_payload()

    removed_feature = main.expected_features[0]
    del payload["features"][removed_feature]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    detail = response.json()["detail"]

    assert isinstance(detail, dict)
    assert removed_feature in detail["missing_features"]


@pytest.mark.parametrize(
    "invalid_value",
    [
        "NaN",
        "Infinity",
        "-Infinity",
    ],
)
def test_prediction_rejects_non_finite_values(client, invalid_value):
    payload = valid_payload()

    first_feature = main.expected_features[0]
    payload["features"][first_feature] = invalid_value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

# ---------------------------------------------------------------------
# 5. Prediction functionality tests
# ---------------------------------------------------------------------

def test_prediction_accepts_valid_features_and_saves_record(
    client,
    monkeypatch,
):
    class FakeModel:
        def predict_proba(self, frame):
            assert list(frame.columns) == main.expected_features
            assert frame.shape == (1, 78)

            return [[0.80, 0.20]]

    monkeypatch.setattr(main, "model", FakeModel())

    response = client.post(
        "/predict",
        json=valid_payload(),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["prediction"] == "Benign"
    assert body["alert_status"] == "NORMAL"
    assert body["severity"] == "NONE"

    assert body["probability"]["benign"] == 80.0
    assert body["probability"]["infiltration"] == 20.0

    assert body["threshold"] == main.THRESHOLD
    assert body["prediction_id"] == 999


def test_prediction_model_failure_returns_500(client, monkeypatch):
    class BrokenModel:
        def predict_proba(self, frame):
            raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(main, "model", BrokenModel())

    response = client.post(
        "/predict",
        json=valid_payload(),
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Prediction could not be completed. Check the server logs."
    )


def test_prediction_database_commit_failure_returns_503(client):
    fake_session = FakeDatabaseSession(
        commit_error=SQLAlchemyError("Simulated database failure")
    )

    override_database(fake_session)

    response = client.post(
        "/predict",
        json=valid_payload(),
    )

    assert response.status_code == 503
    assert "could not be saved" in response.json()["detail"]
    assert fake_session.rollback_called is True


# ---------------------------------------------------------------------
# 6. Prediction history tests
# ---------------------------------------------------------------------

def test_prediction_history_returns_records(client):
    fake_session = FakeDatabaseSession(records=sample_records())
    override_database(fake_session)

    response = client.get("/predictions")

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["total_records"] == 3
    assert body["total_returned"] == 3
    assert len(body["predictions"]) == 3


def test_prediction_history_filters_by_prediction(client):
    fake_session = FakeDatabaseSession(records=sample_records())
    override_database(fake_session)

    response = client.get(
        "/predictions",
        params={"prediction": "Infiltration"},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total_records"] == 2

    assert all(
        item["prediction"] == "Infiltration"
        for item in body["predictions"]
    )


def test_prediction_history_supports_pagination(client):
    fake_session = FakeDatabaseSession(records=sample_records())
    override_database(fake_session)

    response = client.get(
        "/predictions",
        params={"skip": 1, "limit": 1},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total_records"] == 3
    assert body["total_returned"] == 1
    assert len(body["predictions"]) == 1


def test_prediction_history_rejects_invalid_limit(client):
    response = client.get(
        "/predictions",
        params={"limit": 101},
    )

    assert response.status_code == 422


def test_prediction_history_database_failure_returns_503(client):
    fake_session = FakeDatabaseSession(
        query_error=SQLAlchemyError("Simulated database failure")
    )

    override_database(fake_session)

    response = client.get("/predictions")

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Prediction history is temporarily unavailable."
    )


# ---------------------------------------------------------------------
# 7. Dashboard statistics tests
# ---------------------------------------------------------------------

def test_dashboard_statistics_returns_correct_counts(client):
    fake_session = FakeDatabaseSession(records=sample_records())
    override_database(fake_session)

    response = client.get("/dashboard/stats")

    assert response.status_code == 200

    statistics = response.json()["statistics"]

    assert statistics["total_predictions"] == 3
    assert statistics["benign_count"] == 1
    assert statistics["infiltration_count"] == 2
    assert statistics["alert_count"] == 2
    assert statistics["normal_count"] == 1
    assert statistics["high_severity_count"] == 2


def test_dashboard_statistics_database_failure_returns_503(client):
    fake_session = FakeDatabaseSession(
        query_error=SQLAlchemyError("Simulated database failure")
    )

    override_database(fake_session)

    response = client.get("/dashboard/stats")

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Dashboard statistics are temporarily unavailable."
    )


# ---------------------------------------------------------------------
# 8. Rate limiting tests
# ---------------------------------------------------------------------

def test_prediction_rate_limit_returns_429_after_ten_requests(client):
    statuses = [
        client.post("/predict", json={}).status_code
        for _ in range(main.RATE_LIMITS["/predict"] + 1)
    ]

    assert statuses[:10] == [422] * 10
    assert statuses[10] == 429

    response = client.post("/predict", json={})

    assert response.status_code == 429
    assert response.headers["Retry-After"].isdigit()
    assert response.headers["X-RateLimit-Limit"] == "10"
    assert response.headers["X-RateLimit-Remaining"] == "0"


def test_prediction_history_rate_limit_returns_429(client):
    statuses = [
        client.get("/predictions").status_code
        for _ in range(main.RATE_LIMITS["/predictions"] + 1)
    ]

    assert statuses[:60] == [200] * 60
    assert statuses[60] == 429


def test_dashboard_rate_limit_returns_429(client):
    statuses = [
        client.get("/dashboard/stats").status_code
        for _ in range(main.RATE_LIMITS["/dashboard/stats"] + 1)
    ]

    assert statuses[:60] == [200] * 60
    assert statuses[60] == 429


# ---------------------------------------------------------------------
# 9. Database health tests
# ---------------------------------------------------------------------

def test_database_health_endpoint_reports_unavailable_database(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "check_database_connection",
        lambda: False,
    )

    response = client.get("/health/database")

    assert response.status_code == 503

    assert "Database is unavailable" in (
        response.json()["detail"]
    )
