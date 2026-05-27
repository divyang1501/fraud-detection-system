from fastapi import FastAPI
from pydantic import BaseModel
import joblib, numpy as np

app   = FastAPI(title="Fraud Detection API")
import os
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "xgb_fraud.pkl")
scaler_time_path = os.path.join(BASE_DIR, "models", "scaler_time.pkl")
scaler_amount_path = os.path.join(BASE_DIR, "models", "scaler_amount.pkl")

model = joblib.load(model_path)
scaler_time = joblib.load(scaler_time_path)
scaler_amount = joblib.load(scaler_amount_path)

class Transaction(BaseModel):
    features: list[float]   # 30 values: Time + V1-V28 + Amount

@app.get("/")
def root():
    return {"status": "Fraud Detection API running"}

@app.post("/predict")
def predict(tx: Transaction):
    if len(tx.features) != 30:
        return {"error": "Input must contain exactly 30 features (Time, V1-V28, Amount)"}
        
    arr = np.array(tx.features).reshape(1, -1)
    
    # Scale Time (index 0) and Amount (index 29)
    arr[0, 0] = scaler_time.transform([[arr[0, 0]]])[0, 0]
    arr[0, 29] = scaler_amount.transform([[arr[0, 29]]])[0, 0]
    
    pred = model.predict(arr)[0]
    prob = model.predict_proba(arr)[0][1]
    return {
        "is_fraud": bool(pred),
        "fraud_probability": round(float(prob), 4),
        "risk_level": "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.3 else "LOW"
    }