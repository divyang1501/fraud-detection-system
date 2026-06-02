from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import os
import random

app = FastAPI(title="FraudGuard AI - Advanced API")

# Enable CORS for the frontend React application
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "xgb_fraud.pkl")
scaler_time_path = os.path.join(BASE_DIR, "models", "scaler_time.pkl")
scaler_amount_path = os.path.join(BASE_DIR, "models", "scaler_amount.pkl")
test_data_path = os.path.join(BASE_DIR, "models", "test_data.pkl")

# Load models and scalers
try:
    model = joblib.load(model_path)
    scaler_time = joblib.load(scaler_time_path)
    scaler_amount = joblib.load(scaler_amount_path)
    print("Model and scalers loaded successfully.")
except Exception as e:
    print(f"Error loading models or scalers: {e}")
    model, scaler_time, scaler_amount = None, None, None

# Load test data for diagnostics and live simulation
try:
    X_test, y_test = joblib.load(test_data_path)
    print(f"Test data loaded successfully: {len(X_test)} rows.")
except Exception as e:
    print(f"Error loading test data: {e}")
    X_test, y_test = None, None

class Transaction(BaseModel):
    features: list[float]  # 30 values: Time + V1-V28 + Amount

# Helper function to downsample curves
def downsample_points(x, y, target_points=100):
    total = len(x)
    if total <= target_points:
        return [{"x": float(a), "y": float(b)} for a, b in zip(x, y)]
    indices = np.linspace(0, total - 1, target_points, dtype=int)
    return [{"x": float(x[i]), "y": float(y[i])} for i in indices]

@app.get("/")
def root():
    return {
        "status": "Fraud Detection API running",
        "model_loaded": model is not None,
        "test_data_loaded": X_test is not None
    }

@app.post("/predict")
def predict(tx: Transaction):
    if model is None or scaler_time is None or scaler_amount is None:
        raise HTTPException(status_code=500, detail="Model elements not loaded on server.")
        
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

@app.get("/api/sample-data")
def get_sample_data():
    if X_test is None:
        raise HTTPException(status_code=500, detail="Test data not available.")
    
    # Select first 200 rows of test dataset
    df_sample = pd.DataFrame(X_test[:200], columns=['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'])
    df_sample['Class'] = y_test[:200].values if hasattr(y_test, 'values') else y_test[:200]
    
    # Inverse scale Time and Amount for presentation
    df_sample['Time'] = scaler_time.inverse_transform(df_sample[['Time']]).flatten()
    df_sample['Amount'] = scaler_amount.inverse_transform(df_sample[['Amount']]).flatten()
    
    # Replace NaN or Inf just in case
    df_sample = df_sample.replace([np.inf, -np.inf], 0).fillna(0)
    
    return df_sample.to_dict(orient="records")

@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    if model is None or scaler_time is None or scaler_amount is None:
        raise HTTPException(status_code=500, detail="Model is not loaded on server.")
        
    try:
        df = pd.read_csv(file.file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {str(e)}")
        
    # 1. Detect Time column (case-insensitive & fuzzy matching)
    time_candidates = ['time', 'timestamp', 'date', 'datetime', 'trans_date_trans_time', 'txn_time', 'transaction_time', 'date_time']
    time_col = None
    for candidate in time_candidates:
        matches = [col for col in df.columns if col.lower() == candidate.lower()]
        if matches:
            time_col = matches[0]
            break
    if not time_col:
        for col in df.columns:
            if any(kw in col.lower() for kw in ['time', 'date', 'timestamp', 'epoch', 'dt']):
                time_col = col
                break
    if not time_col:
        if 'Time' in df.columns:
            time_col = 'Time'
        else:
            raise HTTPException(status_code=400, detail="Could not identify a 'Time' or timestamp column in the uploaded dataset. Please ensure your dataset contains a time column.")

    # 2. Detect Amount column (case-insensitive & fuzzy matching)
    amount_candidates = ['amount', 'amt', 'price', 'val', 'value', 'charge', 'txn_amt']
    amount_col = None
    for candidate in amount_candidates:
        matches = [col for col in df.columns if col.lower() == candidate.lower()]
        if matches:
            amount_col = matches[0]
            break
    if not amount_col:
        for col in df.columns:
            if any(kw in col.lower() for kw in ['amount', 'amt', 'price', 'charge', 'val', 'value', 'usd', 'cost', 'fee']):
                amount_col = col
                break
    if not amount_col:
        if 'Amount' in df.columns:
            amount_col = 'Amount'
        else:
            raise HTTPException(status_code=400, detail="Could not identify an 'Amount' or price column in the uploaded dataset. Please ensure your dataset contains an amount column.")

    # Convert Time column to numeric or relative seconds
    time_series = df[time_col].copy()
    if not pd.api.types.is_numeric_dtype(time_series):
        try:
            dt_series = pd.to_datetime(time_series, errors='coerce')
            if dt_series.notna().sum() > 0:
                dt_series = dt_series.fillna(dt_series.dropna().min())
                min_dt = dt_series.min()
                time_series = (dt_series - min_dt).dt.total_seconds()
            else:
                time_series = pd.to_numeric(time_series, errors='coerce').fillna(0.0)
        except Exception:
            time_series = pd.to_numeric(time_series, errors='coerce').fillna(0.0)
    else:
        time_series = pd.to_numeric(time_series, errors='coerce').fillna(0.0)

    # Clean and convert Amount column to numeric (handling currency symbols and commas)
    amount_series = df[amount_col].copy()
    if not pd.api.types.is_numeric_dtype(amount_series):
        try:
            cleaned_amt = amount_series.astype(str).str.replace(r'[^\d.]', '', regex=True)
            amount_series = pd.to_numeric(cleaned_amt, errors='coerce').fillna(0.0)
        except Exception:
            amount_series = pd.to_numeric(amount_series, errors='coerce').fillna(0.0)
    else:
        amount_series = pd.to_numeric(amount_series, errors='coerce').fillna(0.0)

    # 3. Handle V1-V28 features (align and fill missing features with 0.0)
    pca_features = [f'V{i}' for i in range(1, 29)]
    df_model = pd.DataFrame()
    df_model['Time'] = time_series
    
    for feat in pca_features:
        matches = [col for col in df.columns if col.lower() == feat.lower()]
        if matches:
            df_model[feat] = pd.to_numeric(df[matches[0]], errors='coerce').fillna(0.0)
        else:
            df_model[feat] = 0.0
            
    df_model['Amount'] = amount_series
    
    # Process and Predict using standard scaled features
    df_scaled = df_model.copy()
    df_scaled['Time'] = scaler_time.transform(df_scaled[['Time']])
    df_scaled['Amount'] = scaler_amount.transform(df_scaled[['Amount']])
    
    preds = model.predict(df_scaled)
    probs = model.predict_proba(df_scaled)[:, 1]
    
    # Create final UI dataset
    df_result = df.copy()
    # Normalize Time and Amount keys in results for standard chart rendering
    df_result['Time'] = time_series
    df_result['Amount'] = amount_series
    df_result['Fraud_Probability'] = probs
    df_result['Predicted_Class'] = preds
    
    # 4. Construct descriptive metadata (e.g. merchant, category, trans_num, id)
    desc_cols = [col for col in df.columns if col not in [time_col, amount_col] and not col.startswith('V') and col.lower() not in ['class', 'predicted_class', 'fraud_probability']]
    metadata_cols = [col for col in desc_cols if df[col].dtype == object or any(kw in col.lower() for kw in ['id', 'num', 'merchant', 'category', 'cust', 'type'])]
    if not metadata_cols:
        metadata_cols = [col for col in desc_cols if df[col].dtype == object]
        
    def make_desc(row):
        parts = []
        for col in metadata_cols[:4]:
            val = row[col]
            if pd.notna(val):
                parts.append(f"{col}: {val}")
        return ", ".join(parts) if parts else "N/A"

    # Compute Metrics
    total_txs = len(df)
    flagged_fraud = int(np.sum(preds))
    fraud_rate = float((flagged_fraud / total_txs) * 100) if total_txs > 0 else 0.0
    total_flagged_amt = float(df_result[df_result['Predicted_Class'] == 1]['Amount'].sum())
    avg_risk = float(np.mean(probs)) * 100 if total_txs > 0 else 0.0
    
    # Build chart data
    # 1. Class Distribution
    class_dist = [
        {"name": "Legitimate", "value": total_txs - flagged_fraud},
        {"name": "Fraudulent", "value": flagged_fraud}
    ]
    
    # 2. Risk Levels
    low_risk = int(np.sum(probs <= 0.3))
    med_risk = int(np.sum((probs > 0.3) & (probs <= 0.7)))
    high_risk = int(np.sum(probs > 0.7))
    risk_dist = [
        {"name": "Low Risk (≤30%)", "value": low_risk},
        {"name": "Medium Risk (30-70%)", "value": med_risk},
        {"name": "High Risk (>70%)", "value": high_risk}
    ]
    
    # 3. Probability Histogram Bins (10 bins)
    hist, bin_edges = np.histogram(probs, bins=10, range=(0, 1))
    prob_bins = []
    for i in range(len(hist)):
        bin_label = f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}"
        prob_bins.append({"bin": bin_label, "count": int(hist[i])})
        
    # 4. Dynamic Correlation Matrix
    all_numeric_cols = df_result.select_dtypes(include=[np.number]).columns.tolist()
    candidate_cols = [col for col in all_numeric_cols if col not in ['Predicted_Class', 'Class', 'Time', 'Amount', 'Fraud_Probability']]
    
    pca_cols = [f'V{i}' for i in range(1, 9)]
    pca_lower = [f'v{i}' for i in range(1, 9)]
    if all(any(c.lower() == p for c in df_result.columns) for p in pca_lower):
        feature_cols = []
        for p in pca_lower:
            match = [c for c in df_result.columns if c.lower() == p][0]
            feature_cols.append(match)
    else:
        feature_cols = candidate_cols[:8]
        
    corr_cols = []
    if 'Time' in df_result.columns:
        corr_cols.append('Time')
    if 'Amount' in df_result.columns:
        corr_cols.append('Amount')
    corr_cols.append('Fraud_Probability')
    corr_cols.extend(feature_cols)
    corr_cols = list(dict.fromkeys([c for c in corr_cols if c in df_result.columns]))
    
    corr_matrix = df_result[corr_cols].corr().fillna(0).values
    correlation_data = {
        "columns": corr_cols,
        "matrix": [[float(val) for val in row] for row in corr_matrix]
    }
    
    # 5. Scatter Plot (Downsampled to avoid web browser crashes)
    df_fraud = df_result[df_result['Predicted_Class'] == 1]
    df_clean = df_result[df_result['Predicted_Class'] == 0]
    
    max_clean_samples = max(100, 1000 - len(df_fraud))
    if len(df_clean) > max_clean_samples:
        df_clean_sampled = df_clean.sample(n=max_clean_samples, random_state=42)
    else:
        df_clean_sampled = df_clean
        
    df_scatter = pd.concat([df_fraud, df_clean_sampled]).sort_values(by="Time")
    scatter_data = []
    for _, row in df_scatter.iterrows():
        scatter_data.append({
            "time": float(row['Time']),
            "amount": float(row['Amount']),
            "probability": round(float(row['Fraud_Probability']), 4),
            "class": int(row['Predicted_Class']),
            "risk": "HIGH" if row['Fraud_Probability'] > 0.7 else "MEDIUM" if row['Fraud_Probability'] > 0.3 else "LOW"
        })
        
    # Top 10 High Risk
    top_10 = df_result.sort_values(by="Fraud_Probability", ascending=False).head(10)
    top_10_list = []
    for _, row in top_10.iterrows():
        top_10_list.append({
            "time": float(row['Time']),
            "amount": float(row['Amount']),
            "probability": round(float(row['Fraud_Probability']), 4),
            "risk": "HIGH" if row['Fraud_Probability'] > 0.7 else "MEDIUM" if row['Fraud_Probability'] > 0.3 else "LOW",
            "description": make_desc(row)
        })
        
    # All Predictions List (Limit to first 1000 for display performance)
    all_predictions = []
    for _, row in df_result.head(1000).iterrows():
        all_predictions.append({
            "time": float(row['Time']),
            "amount": float(row['Amount']),
            "probability": round(float(row['Fraud_Probability']), 4),
            "class": int(row['Predicted_Class']),
            "risk": "HIGH" if row['Fraud_Probability'] > 0.7 else "MEDIUM" if row['Fraud_Probability'] > 0.3 else "LOW",
            "description": make_desc(row)
        })
        
    # Include Class evaluation if present in uploaded data (case-insensitive check)
    label_candidates = ['class', 'label', 'is_fraud', 'fraud', 'actual_class']
    label_col = None
    for candidate in label_candidates:
        matches = [col for col in df.columns if col.lower() == candidate.lower()]
        if matches:
            label_col = matches[0]
            break
            
    has_labels = label_col is not None
    evaluation_summary = None
    if has_labels:
        from sklearn.metrics import classification_report, confusion_matrix
        y_true = df[label_col].astype(int)
        y_pred = preds.astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        report = classification_report(y_true, y_pred, output_dict=True)
        evaluation_summary = {
            "accuracy": float(report['accuracy']),
            "precision": float(report['1']['precision']) if '1' in report else 0.0,
            "recall": float(report['1']['recall']) if '1' in report else 0.0,
            "f1": float(report['1']['f1-score']) if '1' in report else 0.0,
            "confusion_matrix": {
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1])
            }
        }
        
    return {
        "kpis": {
            "total_transactions": total_txs,
            "flagged_fraud": flagged_fraud,
            "fraud_rate_pct": round(fraud_rate, 2),
            "flagged_volume_usd": round(total_flagged_amt, 2),
            "avg_risk_pct": round(avg_risk, 1)
        },
        "charts": {
            "class_distribution": class_dist,
            "risk_distribution": risk_dist,
            "probability_bins": prob_bins,
            "correlation_matrix": correlation_data,
            "scatter_plot": scatter_data
        },
        "top_suspicious": top_10_list,
        "predictions": all_predictions,
        "has_labels": has_labels,
        "evaluation_summary": evaluation_summary
    }

@app.get("/api/model-diagnostics")
def get_model_diagnostics():
    if model is None or X_test is None or y_test is None:
        raise HTTPException(status_code=500, detail="Models or test data not loaded.")
        
    try:
        from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve, auc
        
        # Predict on entire test set
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        # Calculate standard metrics
        cm = confusion_matrix(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True)
        
        # Calculate ROC Curve
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        roc_points = downsample_points(fpr, tpr, 80)
        
        # Calculate Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, probs)
        pr_auc = auc(recall, precision)
        pr_points = downsample_points(recall, precision, 80)
        
        # Feature importance
        feat_importances = []
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            for name, imp in zip(feature_names, importances):
                feat_importances.append({"feature": name, "importance": float(imp)})
            feat_importances = sorted(feat_importances, key=lambda x: x['importance'], reverse=True)
            
        return {
            "accuracy": float(report['accuracy']),
            "precision": float(report['1']['precision']),
            "recall": float(report['1']['recall']),
            "f1": float(report['1']['f1-score']),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "confusion_matrix": {
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1])
            },
            "roc_curve": roc_points,
            "pr_curve": pr_points,
            "feature_importance": feat_importances
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error running diagnostics: {str(e)}")

@app.get("/api/live-stream-transaction")
def get_live_stream_transaction():
    if X_test is None or model is None:
        raise HTTPException(status_code=500, detail="Models or test data not loaded.")
        
    # Pick a random row
    idx = random.randint(0, len(X_test) - 1)
    row = X_test.iloc[idx] if hasattr(X_test, 'iloc') else X_test[idx]
    true_class = int(y_test.iloc[idx]) if hasattr(y_test, 'iloc') else int(y_test[idx])
    
    # Run prediction
    arr = np.array(row).reshape(1, -1)
    pred = model.predict(arr)[0]
    prob = model.predict_proba(arr)[0][1]
    
    # Convert row to numpy array to avoid KeyError when X_test is a pandas DataFrame
    row_np = np.array(row)
    
    # Reconstruct unscaled Time and Amount
    time_unscaled = float(scaler_time.inverse_transform([[row_np[0]]])[0, 0])
    amount_unscaled = float(scaler_amount.inverse_transform([[row_np[29]]])[0, 0])
    
    # We will simulate a slight noise in Time or Amount to make it feel like "live" traffic
    # Time will be represented as current simulated timestamp
    # Add random decimal noise to the PCA features to simulate minor unique transaction signatures
    features_list = [float(v) for v in row_np]
    
    # Replace scaled Time and Amount with their raw counterparts for client delivery
    # The client can pass them back to /predict or keep them as metadata
    features_list[0] = time_unscaled
    features_list[29] = amount_unscaled
    
    return {
        "features": features_list,
        "time": round(time_unscaled, 2),
        "amount": round(amount_unscaled, 2),
        "probability": round(float(prob), 4),
        "is_fraud": bool(pred),
        "risk_level": "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.3 else "LOW",
        "true_class": true_class
    }