"""
Fraud detection API.
Run from the project root:  uvicorn api.main:app --reload
Docs:                       http://127.0.0.1:8000/docs
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / "models" / "fraud_model.joblib")
model = bundle["model"]
threshold = bundle["threshold"]
FEATURES = bundle["feature_columns"]

app = FastAPI(title="Fraud Detection API", version="1.0")

# Open CORS for the demo; restrict allow_origins to your Vercel URL later.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "model": bundle["model_name"], "threshold": threshold}


@app.get("/samples")
def samples():
    path = ROOT / "models" / "samples.json"
    if not path.exists():
        return []
    return json.loads(path.read_text())


@app.post("/predict")
def predict(tx: Transaction):
    missing = [c for c in FEATURES if c not in tx.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")

    row = pd.DataFrame([[tx.features[c] for c in FEATURES]], columns=FEATURES)
    prob = float(model.predict_proba(row)[0, 1])
    return {
        "fraud_probability": prob,
        "is_fraud": prob >= threshold,
        "threshold": threshold,
        "model": bundle["model_name"],
    }
