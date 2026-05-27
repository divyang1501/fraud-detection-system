import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "data", "creditcard.csv")
scaler_path = os.path.join(BASE_DIR, "models", "scaler.pkl")

print("Loading data...")
df = pd.read_csv(data_path)

print("Fitting scaler...")
scaler_amount = StandardScaler()
scaler_time = StandardScaler()

# We fit them separately or together.
# In preprocess.py, they are fit separately:
# df['Amount'] = scaler.fit_transform(df[['Amount']])
# df['Time']   = scaler.fit_transform(df[['Time']])
# So we should save both, or a single scaler that fits both.
# Let's check preprocess.py:
# scaler = StandardScaler()
# df['Amount'] = scaler.fit_transform(df[['Amount']])
# df['Time']   = scaler.fit_transform(df[['Time']])
# Wait! In preprocess.py, it uses the SAME scaler instance `scaler` for both columns!
# That means it fits on Amount (overwriting the fit state), then fits on Time (overwriting again).
# Let's trace preprocess.py carefully:
# Line 6: scaler = StandardScaler()
# Line 7: df['Amount'] = scaler.fit_transform(df[['Amount']])
# This fits scaler on Amount.
# Line 8: df['Time']   = scaler.fit_transform(df[['Time']])
# This fits the SAME scaler on Time.
# Wait, fit_transform on a StandardScaler resets the state and refits!
# So the final state of `scaler` in preprocess.py is fitted ONLY on Time!
# Wait, let's verify if that's true.
# Yes, `fit_transform` on StandardScaler resets `mean_` and `var_`.
# However, during training:
# `df['Amount']` is scaled using the scaler fitted on `Amount`.
# `df['Time']` is scaled using the scaler fitted on `Time`.
# If they used the same scaler variable, the scaler's state at the end is only matching `Time`.
# To correctly reproduce the exact scaling that was done to the training data, we must:
# 1. Scale `Amount` with a StandardScaler fitted on `Amount`.
# 2. Scale `Time` with a StandardScaler fitted on `Time`.
# We should save two separate scalers: `scaler_amount.pkl` and `scaler_time.pkl`!
# This is a critical observation. Let's save both.

scaler_amount.fit(df[['Amount']])
scaler_time.fit(df[['Time']])

joblib.dump(scaler_amount, os.path.join(BASE_DIR, "models", "scaler_amount.pkl"))
joblib.dump(scaler_time, os.path.join(BASE_DIR, "models", "scaler_time.pkl"))

print("Scalers saved successfully!")
