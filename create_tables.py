
from backend.database import engine, Base
from backend.models.prediction import Prediction

# Create all registered database tables
Base.metadata.create_all(bind=engine)

print("Database tables created successfully!")
print("Created table: predictions")
