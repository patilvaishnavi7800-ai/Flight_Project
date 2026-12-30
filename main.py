
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

app = FastAPI(
    title="Flight Delay Predictor API",
    description="Machine Learning API for flight delay prediction",
    version="1.0"
)

# Load trained model
try:
    saved_data = joblib.load(MODEL_PATH)
    model = saved_data["pipeline"]
except Exception as e:
    model = None
    print("Model loading error:", e)


class FlightData(BaseModel):
    AIRLINE: str
    ORIGIN: str
    DEST: str
    MONTH: int
    CRS_DEP_TIME: int
    DISTANCE: float


@app.get("/")
def home():
    return {
        "message": "Flight Delay Predictor API is running!"
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(data: FlightData):

    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Machine learning model is not loaded."
        )

    if not 1 <= data.MONTH <= 12:
        raise HTTPException(status_code=400, detail="MONTH must be 1 to 12.")

    if not 0 <= data.CRS_DEP_TIME <= 2359:
        raise HTTPException(status_code=400, detail="Invalid departure time.")

    if data.ORIGIN == data.DEST:
        raise HTTPException(status_code=400, detail="Origin and destination must differ.")

    try:
        input_data = pd.DataFrame([{
            "AIRLINE": data.AIRLINE,
            "ORIGIN": data.ORIGIN,
            "DEST": data.DEST,
            "MONTH": data.MONTH,
            "CRS_DEP_TIME": data.CRS_DEP_TIME,
            "DISTANCE": data.DISTANCE
        }])

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        return {
            "prediction": prediction,
            "result": "Delayed" if prediction == 1 else "On Time",
            "delay_threshold": "More than 15 minutes",
            "on_time_probability": round(float(probabilities[0]), 4),
            "delay_probability": round(float(probabilities[1]), 4)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
