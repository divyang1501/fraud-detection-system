from fastapi import FastAPI
from pydantic import BaseModel
import joblib, numpy as np

app   = FastAPI(title="Fraud Detection API")
model = joblib.load("models/xgb_fraud.pkl")

class Transaction(BaseModel):
    features: list[float]   # 30 values: V1-V28 + Time + Amount

@app.get("/")
def root():
    return {"status": "Fraud Detection API running"}

@app.post("/predict")
def predict(tx: Transaction):
    arr  = np.array(tx.features).reshape(1, -1)
    pred = model.predict(arr)[0]
    prob = model.predict_proba(arr)[0][1]
    return {
        "is_fraud": bool(pred),
        "fraud_probability": round(float(prob), 4),
        "risk_level": "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.3 else "LOW"
    }