from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import (
    check_database_connection,
    dispose_database_connections,
    get_db,
)
from backend.models.prediction import Prediction


# ---------------------------------------------------------------------
# 1. Application configuration
# ---------------------------------------------------------------------

MODEL_PATH = settings.model_path
THRESHOLD = settings.model_threshold
MODEL_NAME = settings.model_name
EXPECTED_ORIGINS = settings.allowed_origins

logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("cyberguard.api")


# ---------------------------------------------------------------------
# 2. Load the trained model
# ---------------------------------------------------------------------

logger.info("Loading Random Forest model from %s", MODEL_PATH)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        "Trained Random Forest model file is missing. "
        "Check trained_models/random_forest_chronological.joblib."
    )

try:
    model = joblib.load(MODEL_PATH)
    expected_features = list(
        model.named_steps["imputer"].feature_names_in_
    )
except Exception as exc:
    logger.exception("Failed to load the trained model")
    raise RuntimeError("The trained model could not be loaded.") from exc

if len(expected_features) != 78:
    raise RuntimeError(
        f"Model feature configuration mismatch: expected 78 features, "
        f"found {len(expected_features)}."
    )

logger.info("Random Forest loaded; expected feature count: %d", len(expected_features))


# ---------------------------------------------------------------------
# 3. Create FastAPI application and CORS configuration
# ---------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and database connection-pool shutdown."""
    logger.info("CyberGuard application starting")
    try:
        yield
    finally:
        logger.info("CyberGuard application shutting down")
        dispose_database_connections()
app = FastAPI(
    title="AI Cyber Threat Detection API",
    description=(
        "Machine learning API for classifying network flows as "
        "Benign or Infiltration."
    ),
    version="1.5.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=EXPECTED_ORIGINS,
    # This API does not currently use cookie-based authentication.
    # Keep credentials disabled unless that requirement changes.
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


# ---------------------------------------------------------------------
# 4. Basic in-memory rate limiting
# ---------------------------------------------------------------------

# Limits are per client IP and use a rolling 60-second window.
# /predict is more expensive because it runs the ML model and writes to the DB.
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMITS = {
    "/predict": 10,
    "/predictions": 60,
    "/dashboard/stats": 60,
}

_request_timestamps = defaultdict(deque)
_rate_limit_lock = asyncio.Lock()


@app.middleware("http")
async def rate_limit_requests(request: Request, call_next):
    """Apply per-IP rolling-window limits to selected API endpoints."""
    limit = RATE_LIMITS.get(request.url.path)

    if limit is None:
        return await call_next(request)

    client_ip = request.client.host if request.client else "unknown"
    bucket_key = (client_ip, request.url.path)
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS

    async with _rate_limit_lock:
        timestamps = _request_timestamps[bucket_key]

        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()

        if len(timestamps) >= limit:
            retry_after = max(
                1,
                int(RATE_LIMIT_WINDOW_SECONDS - (now - timestamps[0])),
            )
            response = JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        "Rate limit exceeded. Please wait before sending "
                        "another request."
                    )
                },
                headers={"Retry-After": str(retry_after)},
            )
            response.headers["X-RateLimit-Limit"] = str(limit)
            response.headers["X-RateLimit-Remaining"] = "0"
            response.headers["X-RateLimit-Reset"] = str(retry_after)
            return response

        timestamps.append(now)
        remaining = limit - len(timestamps)

        # Remove expired buckets for inactive clients to bound memory use.
        stale_keys = [
            key for key, values in _request_timestamps.items()
            if not values or values[-1] <= cutoff
        ]
        for key in stale_keys:
            _request_timestamps.pop(key, None)

    response = await call_next(request)
    response.headers["X-RateLimit-Limit"] = str(limit)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    response.headers["X-RateLimit-Reset"] = str(RATE_LIMIT_WINDOW_SECONDS)
    return response


@app.middleware("http")
async def add_security_headers(request, call_next):
    """Add baseline browser security headers to API responses."""
    response = await call_next(request)

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )
    response.headers["Cache-Control"] = "no-store"

    return response


# ---------------------------------------------------------------------
# 4. Strict request validation
# ---------------------------------------------------------------------

NumericValue = StrictInt | StrictFloat | None


class PredictionRequest(BaseModel):
    """Request body for one network-flow prediction."""

    model_config = ConfigDict(extra="forbid")

    features: dict[str, NumericValue] = Field(
        ...,
        min_length=1,
        max_length=78,
        description="Exactly the 78 numeric network-flow features expected by the model.",
    )

    @model_validator(mode="after")
    def validate_feature_values(self) -> "PredictionRequest":
        for feature_name, value in self.features.items():
            if value is None:
                # Missing numeric values are permitted because the fitted
                # pipeline's median imputer handles them.
                continue

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f'Feature "{feature_name}" must be a number or null.'
                )

            if not math.isfinite(float(value)):
                raise ValueError(
                    f'Feature "{feature_name}" must be finite; NaN and infinity are not allowed.'
                )

        return self


# ---------------------------------------------------------------------
# 5. Health endpoints
# ---------------------------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "AI Cyber Threat Detection API is running",
        "model": MODEL_NAME,
        "status": "active",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_name": MODEL_NAME,
        "threshold": THRESHOLD,
        "expected_features": len(expected_features),
    }


@app.get("/health/database")
def database_health_check():
    """Report database reachability without exposing credentials or SQL errors."""
    connected = check_database_connection()
    if not connected:
        raise HTTPException(
            status_code=503,
            detail="Database is unavailable. Check the server logs.",
        )
    return {
        "status": "healthy",
        "database_connected": True,
        "check": "SELECT 1",
    }


# ---------------------------------------------------------------------
# 6. Prediction endpoint
# ---------------------------------------------------------------------

@app.post("/predict")
def predict(
    request: PredictionRequest,
    db: Session = Depends(get_db),
):
    received_features = request.features

    missing_features = [
        feature for feature in expected_features
        if feature not in received_features
    ]
    extra_features = [
        feature for feature in received_features
        if feature not in expected_features
    ]

    if missing_features or extra_features:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "The request must contain exactly the 78 expected model features.",
                "missing_features": missing_features,
                "extra_features": extra_features,
            },
        )

    try:
        values = [
            np.nan if received_features[feature] is None
            else float(received_features[feature])
            for feature in expected_features
        ]

        input_data = pd.DataFrame(
            [values],
            columns=expected_features,
        )

        probabilities = model.predict_proba(input_data)[0]
        infiltration_probability = float(probabilities[1])
        benign_probability = float(probabilities[0])

        if not (
            math.isfinite(infiltration_probability)
            and math.isfinite(benign_probability)
        ):
            logger.error("Model returned a non-finite probability")
            raise HTTPException(
                status_code=500,
                detail="The model returned an invalid prediction result.",
            )

    except HTTPException:
        raise
    except Exception:
        logger.exception("Model inference failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed. Check the server logs.",
        )

    if infiltration_probability >= THRESHOLD:
        prediction_label = "Infiltration"
        alert_status = "ALERT"
        severity = "HIGH"
    else:
        prediction_label = "Benign"
        alert_status = "NORMAL"
        severity = "NONE"

    db_prediction = Prediction(
        prediction=prediction_label,
        benign_probability=round(benign_probability * 100, 2),
        infiltration_probability=round(infiltration_probability * 100, 2),
        threshold=THRESHOLD,
        alert_status=alert_status,
        severity=severity,
        model_name=MODEL_NAME,
    )

    try:
        db.add(db_prediction)
        db.commit()
        db.refresh(db_prediction)
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database transaction failed while saving prediction")
        raise HTTPException(
            status_code=503,
            detail="The prediction was calculated but could not be saved. Database service is unavailable.",
        )
    except Exception:
        db.rollback()
        logger.exception("Unexpected error while saving prediction")
        raise HTTPException(
            status_code=500,
            detail="The prediction could not be saved. Check the server logs.",
        )

    return {
        "success": True,
        "prediction_id": db_prediction.id,
        "prediction": prediction_label,
        "alert_status": alert_status,
        "severity": severity,
        "probability": {
            "benign": round(benign_probability * 100, 2),
            "infiltration": round(infiltration_probability * 100, 2),
        },
        "threshold": THRESHOLD,
        "model": MODEL_NAME,
        "created_at": db_prediction.created_at,
    }


# ---------------------------------------------------------------------
# 7. Prediction history
# ---------------------------------------------------------------------

@app.get("/predictions")
def get_predictions(
    db: Session = Depends(get_db),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    prediction: Literal["Benign", "Infiltration"] | None = None,
    alert_status: Literal["NORMAL", "ALERT"] | None = None,
    severity: Literal["NONE", "HIGH"] | None = None,
):
    try:
        query = db.query(Prediction)

        if prediction is not None:
            query = query.filter(Prediction.prediction == prediction)

        if alert_status is not None:
            query = query.filter(Prediction.alert_status == alert_status)

        if severity is not None:
            query = query.filter(Prediction.severity == severity)

        total = query.count()
        records = (
            query.order_by(Prediction.id.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )

        return {
            "success": True,
            "total_records": total,
            "total_returned": len(records),
            "predictions": [
                {
                    "id": item.id,
                    "prediction": item.prediction,
                    "benign_probability": item.benign_probability,
                    "infiltration_probability": item.infiltration_probability,
                    "alert_status": item.alert_status,
                    "severity": item.severity,
                    "model": item.model_name,
                    "created_at": item.created_at,
                }
                for item in records
            ],
        }

    except SQLAlchemyError:
        logger.exception("Database query failed while retrieving prediction history")
        raise HTTPException(
            status_code=503,
            detail="Prediction history is temporarily unavailable.",
        )


# ---------------------------------------------------------------------
# 8. Dashboard statistics
# ---------------------------------------------------------------------

@app.get("/dashboard/stats")
def dashboard_stats(db: Session = Depends(get_db)):
    try:
        total_predictions = db.query(Prediction).count()
        benign_count = (
            db.query(Prediction)
            .filter(Prediction.prediction == "Benign")
            .count()
        )
        infiltration_count = (
            db.query(Prediction)
            .filter(Prediction.prediction == "Infiltration")
            .count()
        )
        alert_count = (
            db.query(Prediction)
            .filter(Prediction.alert_status == "ALERT")
            .count()
        )
        normal_count = (
            db.query(Prediction)
            .filter(Prediction.alert_status == "NORMAL")
            .count()
        )
        high_severity_count = (
            db.query(Prediction)
            .filter(Prediction.severity == "HIGH")
            .count()
        )

        return {
            "success": True,
            "statistics": {
                "total_predictions": total_predictions,
                "benign_count": benign_count,
                "infiltration_count": infiltration_count,
                "alert_count": alert_count,
                "normal_count": normal_count,
                "high_severity_count": high_severity_count,
            },
        }

    except SQLAlchemyError:
        logger.exception("Database query failed while calculating dashboard statistics")
        raise HTTPException(
            status_code=503,
            detail="Dashboard statistics are temporarily unavailable.",
        )


logger.info("CyberGuard API initialization completed")