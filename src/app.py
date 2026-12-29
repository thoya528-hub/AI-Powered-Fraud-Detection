from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
from pathlib import Path
import pandas as pd

# Create FastAPI application
app = FastAPI(
    title="AI-Powered Fraud Detection API",
    description="API to predict fraudulent credit card transactions",
    version="1.0"
)

# Load trained Random Forest model
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "best_fraud_detection_model.pkl"
)

model = joblib.load(MODEL_PATH)

# Define input data format
class Transaction(BaseModel):
    features: list[float] = Field(
        min_length=30,
        max_length=30
    )

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Fraud Detection API is running!"
    }

# Fraud prediction endpoint
# Fraud prediction endpoint
@app.post("/predict")
def predict_fraud(transaction: Transaction):

    try:
        feature_names = [
            "Time",
            "V1", "V2", "V3", "V4", "V5", "V6", "V7",
            "V8", "V9", "V10", "V11", "V12", "V13",
            "V14", "V15", "V16", "V17", "V18", "V19",
            "V20", "V21", "V22", "V23", "V24", "V25",
            "V26", "V27", "V28",
            "Amount"
        ]

        transaction_df = pd.DataFrame(
            [transaction.features],
            columns=feature_names
        )

        prediction = model.predict(transaction_df)[0]

        probability = model.predict_proba(transaction_df)[0][1]

        result = "Fraudulent" if prediction == 1 else "Genuine"

        return {
            "prediction": result,
            "fraud_probability": round(float(probability), 4)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))