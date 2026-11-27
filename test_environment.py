
import sys
import pandas as pd
import numpy as np
import sklearn
import fastapi
import sqlalchemy
import xgboost
import shap

print("AI Cyber Threat Detection Environment")
print("--------------------------------------")

print("Python:", sys.version.split()[0])
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)
print("FastAPI:", fastapi.__version__)
print("SQLAlchemy:", sqlalchemy.__version__)
print("XGBoost:", xgboost.__version__)
print("SHAP:", shap.__version__)

print("\nEnvironment setup successful!")
