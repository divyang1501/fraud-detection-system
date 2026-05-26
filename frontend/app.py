import streamlit as st
import requests, json, random

st.set_page_config(page_title="Fraud Detector", page_icon="🔍")
st.title("Credit Card Fraud Detection")

st.sidebar.header("Transaction Input")
amount = st.sidebar.slider("Transaction Amount ($)", 0.0, 5000.0, 100.0)
st.sidebar.write("(Other features auto-filled for demo)")

if st.button("Analyse Transaction"):
    features = [random.gauss(0, 1) for _ in range(28)] + [0.0, amount]
    response = requests.post(
        "http://localhost:8000/predict",
        json={"features": features}
    )
    result = response.json()
    
    col1, col2 = st.columns(2)
    col1.metric("Fraud Probability", f"{result['fraud_probability']*100:.1f}%")
    col2.metric("Risk Level", result['risk_level'])
    
    if result['is_fraud']:
        st.error("⚠️ FRAUD DETECTED — Transaction flagged!")
    else:
        st.success("✅ Transaction appears legitimate")