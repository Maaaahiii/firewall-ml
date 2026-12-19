import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "firewall_model.pkl")
features = joblib.load(BASE_DIR / "firewall_features.pkl")
encoder = joblib.load(BASE_DIR / "firewall_label_encoder.pkl")

with open(BASE_DIR / "firewall_decision_weights.json") as f:
    decision_weights = np.asarray(json.load(f), dtype=float)

app = FastAPI(
    title="FirewallGuard ML API",
    description="Firewall Traffic Classification using XGBoost",
    version="1.0.0",
)


class FirewallInput(BaseModel):
    bytes_sent: float = Field(ge=0, allow_inf_nan=False)
    bytes_received: float = Field(ge=0, allow_inf_nan=False)
    elapsed_time_sec: float = Field(ge=0, allow_inf_nan=False)
    packets: float = Field(ge=0, allow_inf_nan=False)


@app.get("/")
def home():
    return {"message": "FirewallGuard ML API is running", "status": "active"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": type(model).__name__,
        "features": len(features),
        "classes": len(encoder.classes_),
    }


@app.post("/predict")
def predict_firewall_traffic(data: FirewallInput):
    try:
        row = {
            "Bytes Sent": data.bytes_sent,
            "Bytes Received": data.bytes_received,
            "Elapsed Time (sec)": data.elapsed_time_sec,
            "Packets": data.packets,
        }
        input_df = pd.DataFrame([row], columns=features)
        probabilities = model.predict_proba(input_df)[0]
        adjusted_scores = probabilities * decision_weights
        predicted_index = int(np.argmax(adjusted_scores))
        predicted_class = str(encoder.inverse_transform([predicted_index])[0])
        return {
            "predicted_action": predicted_class,
            "probabilities": {
                str(encoder.classes_[i]): round(float(probabilities[i]), 6)
                for i in range(len(encoder.classes_))
            },
            "decision_scores": {
                str(encoder.classes_[i]): round(float(adjusted_scores[i]), 6)
                for i in range(len(encoder.classes_))
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
