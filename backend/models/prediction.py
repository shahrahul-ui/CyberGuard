
from sqlalchemy import Column, Integer, String, Float, DateTime
from sqlalchemy.sql import func

from backend.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)

    prediction = Column(String(50), nullable=False)

    benign_probability = Column(Float, nullable=False)

    infiltration_probability = Column(Float, nullable=False)

    threshold = Column(Float, nullable=False)

    alert_status = Column(String(20), nullable=False)

    severity = Column(String(20), nullable=False)

    model_name = Column(String(50), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
