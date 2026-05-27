import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, precision_recall_curve, auc

# Page configuration
st.set_page_config(
    page_title="FraudGuard AI - Advanced Fraud Detection Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "xgb_fraud.pkl")
test_data_path = os.path.join(BASE_DIR, "models", "test_data.pkl")
scaler_time_path = os.path.join(BASE_DIR, "models", "scaler_time.pkl")
scaler_amount_path = os.path.join(BASE_DIR, "models", "scaler_amount.pkl")

# Load model and scalers
@st.cache_resource
def load_resources():
    try:
        model = joblib.load(model_path)
        scaler_time = joblib.load(scaler_time_path)
        scaler_amount = joblib.load(scaler_amount_path)
        return model, scaler_time, scaler_amount
    except Exception as e:
        st.error(f"Error loading models/scalers: {e}")
        return None, None, None

model, scaler_time, scaler_amount = load_resources()

# Custom CSS for modern styling (Glassmorphism headers, subtle borders, card style)
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        text-align: center;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e6ebf4;
        border-radius: 8px;
        padding: 1.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .dark .metric-card {
        background-color: #1e1e1e;
        border: 1px solid #2d2d2d;
    }
    </style>
""", unsafe_allow_html=True)

# App Header
st.markdown("""
    <div class="main-header">
        <h1>🛡️ FraudGuard AI</h1>
        <p>Enterprise Fraud Detection & Advanced Transaction Analytics Platform</p>
    </div>
""", unsafe_allow_html=True)

# Navigation
st.sidebar.image("https://img.icons8.com/color/96/shield.png", width=80)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Screen:",
    ["📊 Batch Analytics & Upload", "🔍 Single Transaction Predictor", "⚙️ Model Insights"]
)

# Helper function to process data and predict
def run_predictions(df_input, is_scaled=False):
    df_processed = df_input.copy()
    
    # Required features check
    required_features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    missing_features = [col for col in required_features if col not in df_processed.columns]
    
    if missing_features:
        st.error(f"Missing required columns in dataset: {missing_features}")
        return None, None
    
    # Scale Time and Amount if the input is raw (unscaled)
    X = df_processed[required_features].copy()
    if not is_scaled:
        X['Time'] = scaler_time.transform(X[['Time']])
        X['Amount'] = scaler_amount.transform(X[['Amount']])
    
    # Run prediction
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    
    return preds, probs

# PAGE 1: BATCH ANALYTICS & UPLOAD
if page == "📊 Batch Analytics & Upload":
    st.header("Batch File Analytics")
    st.write("Upload a transaction dataset (CSV) or load our evaluation dataset to run instant fraud analysis.")

    # Data Source Selection
    col_src1, col_src2 = st.columns([1, 1])
    
    with col_src1:
        uploaded_file = st.file_uploader("Upload CSV Transaction Data", type=["csv"], help="Must contain Time, V1-V28, and Amount columns.")
        
    with col_src2:
        st.write("OR")
        load_sample = st.button("🚀 Load Pre-Processed Evaluation Dataset", use_container_width=True)
        if load_sample:
            st.session_state['use_sample'] = True
            if 'uploaded_file' in st.session_state:
                del st.session_state['uploaded_file']
            st.success("Successfully loaded pre-processed evaluation dataset!")
            
    # Check session state
    if uploaded_file is not None:
        st.session_state['uploaded_file'] = uploaded_file
        if 'use_sample' in st.session_state:
            del st.session_state['use_sample']

    # Load appropriate dataframe
    df = None
    data_is_scaled = False
    
    if st.session_state.get('uploaded_file') is not None:
        try:
            df = pd.read_csv(st.session_state['uploaded_file'])
            data_is_scaled = False
            st.info(f"Loaded uploaded file: {st.session_state['uploaded_file'].name} ({len(df):,} transactions)")
        except Exception as e:
            st.error(f"Error loading CSV: {e}")
            
    elif st.session_state.get('use_sample', False):
        try:
            X_test, y_test = joblib.load(test_data_path)
            df = pd.DataFrame(X_test, columns=['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'])
            df['Class'] = y_test.values if hasattr(y_test, 'values') else y_test
            data_is_scaled = True
            
            # Create a display copy (unscaled) for graphs/viewing
            df_display = df.copy()
            df_display['Amount'] = scaler_amount.inverse_transform(df[['Amount']])
            df_display['Time'] = scaler_time.inverse_transform(df[['Time']])
            
            st.info(f"Loaded sample test dataset ({len(df):,} transactions). Amounts and times have been reconstructed for display.")
        except Exception as e:
            st.error(f"Error loading sample dataset: {e}")

    # Analyze if data is loaded
    if df is not None:
        # Run inference
        with st.spinner("Analyzing transactions using FraudGuard XGBoost engine..."):
            preds, probs = run_predictions(df, is_scaled=data_is_scaled)
            
        if preds is not None:
            # Create display version of df
            df_display = df.copy()
            if data_is_scaled:
                df_display['Amount'] = scaler_amount.inverse_transform(df[['Amount']])
                df_display['Time'] = scaler_time.inverse_transform(df[['Time']])
            
            df_display['Fraud Probability'] = probs
            df_display['Predicted Class'] = preds
            df_display['Risk Level'] = df_display['Fraud Probability'].apply(
                lambda p: '🔴 HIGH RISK' if p > 0.7 else '🟡 MEDIUM RISK' if p > 0.3 else '🟢 LOW RISK'
            )

            # KPIs
            total_txs = len(df)
            flagged_fraud = int(np.sum(preds))
            fraud_rate = (flagged_fraud / total_txs) * 100
            total_flagged_amt = df_display[df_display['Predicted Class'] == 1]['Amount'].sum()
            avg_risk = float(np.mean(probs)) * 100

            # Display KPI metrics
            st.write("### 🔑 Key Performance Indicators")
            kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
            
            with kpi_col1:
                st.markdown(f"""
                    <div class="metric-card">
                        <h3>Transactions</h3>
                        <h2>{total_txs:,}</h2>
                        <small>Total Analyzed</small>
                    </div>
                """, unsafe_allow_html=True)
                
            with kpi_col2:
                st.markdown(f"""
                    <div class="metric-card">
                        <h3>Flagged Fraud</h3>
                        <h2 style="color: #d9534f;">{flagged_fraud:,}</h2>
                        <small>Transactions Flagged</small>
                    </div>
                """, unsafe_allow_html=True)
                
            with kpi_col3:
                st.markdown(f"""
                    <div class="metric-card">
                        <h3>Fraud Rate</h3>
                        <h2>{fraud_rate:.2f}%</h2>
                        <small>Percentage Flagged</small>
                    </div>
                """, unsafe_allow_html=True)
                
            with kpi_col4:
                st.markdown(f"""
                    <div class="metric-card">
                        <h3>Flagged Volume</h3>
                        <h2 style="color: #d9534f;">${total_flagged_amt:,.2f}</h2>
                        <small>Total Suspicious Value</small>
                    </div>
                """, unsafe_allow_html=True)
                
            with kpi_col5:
                st.markdown(f"""
                    <div class="metric-card">
                        <h3>Avg Fraud Risk</h3>
                        <h2>{avg_risk:.1f}%</h2>
                        <small>Overall risk score</small>
                    </div>
                """, unsafe_allow_html=True)

            st.write("---")

            # Navigation Tabs
            tab1, tab2, tab3 = st.tabs(["📊 Visual Analytics", "📋 Transaction Logs & Export", "🛡️ Model Performance Evaluation"])
            
            with tab1:
                st.subheader("Interactive Visualizations")
                
                # Visualizations layout
                vis_row1_col1, vis_row1_col2 = st.columns(2)
                
                with vis_row1_col1:
                    # Pie Chart: Fraud vs Legitimate
                    fig_pie = px.pie(
                        names=['Legitimate', 'Fraudulent'],
                        values=[total_txs - flagged_fraud, flagged_fraud],
                        color=['Legitimate', 'Fraudulent'],
                        color_discrete_map={'Legitimate': '#2ecc71', 'Fraudulent': '#e74c3c'},
                        hole=0.4,
                        title="<b>Distribution of Predicted Transaction Classes</b>"
                    )
                    fig_pie.update_layout(margin=dict(t=50, b=20, l=20, r=20))
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                with vis_row1_col2:
                    # Histogram: Fraud Risk Probabilities
                    fig_risk_dist = px.histogram(
                        df_display,
                        x="Fraud Probability",
                        nbins=50,
                        color="Risk Level",
                        color_discrete_map={'🟢 LOW RISK': '#2ecc71', '🟡 MEDIUM RISK': '#f1c40f', '🔴 HIGH RISK': '#e74c3c'},
                        title="<b>Distribution of Fraud Risk Probabilities</b>",
                        labels={"Fraud Probability": "Fraud Risk Probability"}
                    )
                    fig_risk_dist.update_layout(yaxis_title="Count", margin=dict(t=50, b=20, l=20, r=20))
                    st.plotly_chart(fig_risk_dist, use_container_width=True)

                vis_row2_col1, vis_row2_col2 = st.columns(2)
                
                with vis_row2_col1:
                    # Scatter Plot: Amount vs Risk Probability
                    fig_scatter = px.scatter(
                        df_display,
                        x="Amount",
                        y="Fraud Probability",
                        color="Risk Level",
                        color_discrete_map={'🟢 LOW RISK': '#2ecc71', '🟡 MEDIUM RISK': '#f1c40f', '🔴 HIGH RISK': '#e74c3c'},
                        hover_data=['Time'],
                        title="<b>Transaction Amount vs. Fraud Probability</b>",
                        labels={"Amount": "Transaction Amount ($)", "Fraud Probability": "Risk Score"}
                    )
                    fig_scatter.update_layout(margin=dict(t=50, b=20, l=20, r=20))
                    st.plotly_chart(fig_scatter, use_container_width=True)
                    
                with vis_row2_col2:
                    # Correlation Heatmap
                    corr_cols = ['Time', 'Amount', 'Fraud Probability'] + [f'V{i}' for i in range(1, 9)]
                    corr_matrix = df_display[corr_cols].corr()
                    fig_heatmap = px.imshow(
                        corr_matrix,
                        labels=dict(color="Correlation"),
                        x=corr_cols,
                        y=corr_cols,
                        color_continuous_scale="RdBu_r",
                        title="<b>Correlation Heatmap (Time, Amount, Prob, V1-V8)</b>"
                    )
                    fig_heatmap.update_layout(margin=dict(t=50, b=20, l=20, r=20))
                    st.plotly_chart(fig_heatmap, use_container_width=True)

            with tab2:
                st.subheader("Transaction Logs & Flagged Activities")
                
                # Filters
                filter_col1, filter_col2 = st.columns([1, 2])
                with filter_col1:
                    selected_risk = st.multiselect(
                        "Filter by Risk Level:",
                        options=['🟢 LOW RISK', '🟡 MEDIUM RISK', '🔴 HIGH RISK'],
                        default=['🟡 MEDIUM RISK', '🔴 HIGH RISK']
                    )
                with filter_col2:
                    search_amount = st.slider("Filter by Amount ($):", 0.0, float(df_display['Amount'].max()), (0.0, float(df_display['Amount'].max())))

                # Filter df
                filtered_df = df_display[
                    (df_display['Risk Level'].isin(selected_risk)) &
                    (df_display['Amount'] >= search_amount[0]) &
                    (df_display['Amount'] <= search_amount[1])
                ]
                
                # Sort options
                sort_col = st.selectbox("Sort predictions by:", ["Fraud Probability (Highest First)", "Amount (Highest First)", "Time"])
                if sort_col == "Fraud Probability (Highest First)":
                    filtered_df = filtered_df.sort_values(by="Fraud Probability", ascending=False)
                elif sort_col == "Amount (Highest First)":
                    filtered_df = filtered_df.sort_values(by="Amount", ascending=False)
                else:
                    filtered_df = filtered_df.sort_values(by="Time")

                # Export CSV
                csv_data = df_display.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Export Full Prediction Dataset to CSV",
                    data=csv_data,
                    file_name="fraudguard_predictions_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.write(f"Showing {len(filtered_df):,} of {len(df_display):,} transactions matching filters:")
                st.dataframe(
                    filtered_df[['Time', 'Amount', 'Fraud Probability', 'Risk Level', 'Predicted Class'] + [f'V{i}' for i in range(1, 11)]],
                    use_container_width=True
                )

                # Show Top Suspicious Transactions
                st.subheader("🔴 Top 10 Most Suspicious Transactions")
                top_suspicious = df_display.sort_values(by="Fraud Probability", ascending=False).head(10)
                st.table(top_suspicious[['Time', 'Amount', 'Fraud Probability', 'Risk Level']])

            with tab3:
                st.subheader("Model Validation & Evaluation")
                
                if 'Class' in df.columns:
                    y_true = df['Class']
                    y_pred = preds
                    y_prob = probs
                    
                    # Compute metrics
                    cm = confusion_matrix(y_true, y_pred)
                    report = classification_report(y_true, y_pred, output_dict=True)
                    
                    eval_col1, eval_col2 = st.columns(2)
                    
                    with eval_col1:
                        st.markdown("#### Performance Metrics")
                        metric_df = pd.DataFrame({
                            "Metric": ["Accuracy", "Precision (Fraud)", "Recall (Fraud)", "F1-Score (Fraud)"],
                            "Value": [
                                f"{report['accuracy'] * 100:.2f}%",
                                f"{report['1']['precision'] * 100:.2f}%",
                                f"{report['1']['recall'] * 100:.2f}%",
                                f"{report['1']['f1-score'] * 100:.2f}%"
                            ]
                        })
                        st.table(metric_df)
                        
                        # Confusion Matrix plot
                        fig_cm = px.imshow(
                            cm,
                            x=['Legitimate (Actual)', 'Fraud (Actual)'],
                            y=['Legitimate (Pred)', 'Fraud (Pred)'],
                            labels=dict(x="Actual Class", y="Predicted Class", color="Count"),
                            text_auto=True,
                            color_continuous_scale="Blues",
                            title="Confusion Matrix"
                        )
                        fig_cm.update_layout(margin=dict(t=50, b=20, l=20, r=20))
                        st.plotly_chart(fig_cm, use_container_width=True)
                        
                    with eval_col2:
                        # ROC Curve
                        fpr, tpr, thresholds_roc = roc_curve(y_true, y_prob)
                        roc_auc = auc(fpr, tpr)
                        
                        fig_roc = go.Figure()
                        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC Curve (AUC = {roc_auc:.4f})', line=dict(color='#2980b9', width=3)))
                        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Random Guess'))
                        fig_roc.update_layout(
                            title="Receiver Operating Characteristic (ROC) Curve",
                            xaxis_title="False Positive Rate",
                            yaxis_title="True Positive Rate",
                            margin=dict(t=50, b=20, l=20, r=20)
                        )
                        st.plotly_chart(fig_roc, use_container_width=True)
                        
                        # Precision-Recall Curve
                        precision, recall, thresholds_pr = precision_recall_curve(y_true, y_prob)
                        pr_auc = auc(recall, precision)
                        
                        fig_pr = go.Figure()
                        fig_pr.add_trace(go.Scatter(x=recall, y=precision, mode='lines', name=f'PR Curve (AUC = {pr_auc:.4f})', line=dict(color='#d35400', width=3)))
                        fig_pr.update_layout(
                            title="Precision-Recall Curve (PR-AUC)",
                            xaxis_title="Recall (Sensitivity)",
                            yaxis_title="Precision",
                            margin=dict(t=50, b=20, l=20, r=20)
                        )
                        st.plotly_chart(fig_pr, use_container_width=True)
                else:
                    st.warning("Model evaluation metrics and validation graphs are only available when the uploaded dataset contains the true label column named exactly `'Class'` (0 for legitimate, 1 for fraud).")

# PAGE 2: SINGLE TRANSACTION PREDICTOR
elif page == "🔍 Single Transaction Predictor":
    st.header("Single Transaction Fraud Risk Assessor")
    st.write("Manually enter transaction parameter details to run the real-time XGBoost fraud risk analyzer.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Transaction Metadata")
        time = st.number_input("Transaction Time (seconds since first transaction)", min_value=0.0, value=0.0)
        amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=10.00)

        # Tabbed structure to input V1 to V28 features neatly
        st.subheader("PCA Anonymized Transaction Features (V1-V28)")
        tab_v1, tab_v2, tab_v3 = st.tabs(["V1 - V10", "V11 - V20", "V21 - V28"])
        
        v_features = {}
        
        with tab_v1:
            for i in range(1, 11):
                v_features[f'V{i}'] = st.number_input(f"Feature V{i}", value=0.0, step=0.1, format="%.4f")
                
        with tab_v2:
            for i in range(11, 21):
                v_features[f'V{i}'] = st.number_input(f"Feature V{i}", value=0.0, step=0.1, format="%.4f")
                
        with tab_v3:
            for i in range(21, 29):
                v_features[f'V{i}'] = st.number_input(f"Feature V{i}", value=0.0, step=0.1, format="%.4f")

    with col2:
        st.subheader("Prediction Result")
        predict_button = st.button("🔮 Analyze Transaction Risk", use_container_width=True)
        
        if predict_button:
            # Construct features array
            features = [time] + [v_features[f'V{i}'] for i in range(1, 29)] + [amount]
            arr = np.array([features])
            
            # Apply scaling
            arr[0, 0] = scaler_time.transform([[arr[0, 0]]])[0, 0]
            arr[0, 29] = scaler_amount.transform([[arr[0, 29]]])[0, 0]
            
            # Run prediction
            pred = model.predict(arr)[0]
            prob = model.predict_proba(arr)[0][1]
            
            # Formatting results
            risk_percent = prob * 100
            
            if pred == 1:
                st.error("### 🔴 Transaction Flagged as Fraudulent")
                st.markdown(f"**Risk Score: `{risk_percent:.2f}%`**")
                st.warning("Suspicious transaction behaviors detected matching high-probability historical fraud vectors.")
            else:
                st.success("### 🟢 Transaction Approved (Legitimate)")
                st.markdown(f"**Risk Score: `{risk_percent:.2f}%`**")
                st.info("Transaction conforms to normal purchasing and frequency profiles.")

            # Gauge Chart for Risk Score
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_percent,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Fraud Risk Index (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#d9534f" if pred == 1 else "#337ab7"},
                    'steps': [
                        {'range': [0, 30], 'color': "#d4edda"},
                        {'range': [30, 70], 'color': "#fff3cd"},
                        {'range': [70, 100], 'color': "#f8d7da"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig_gauge.update_layout(margin=dict(t=50, b=20, l=20, r=20), height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)

# PAGE 3: MODEL INSIGHTS
elif page == "⚙️ Model Insights":
    st.header("Model Intelligence & Feature Diagnostics")
    st.write("Understand the engine behind FraudGuard AI. Below is the feature importance and model diagnostic dashboard.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("⚡ Global Feature Importance")
        st.write("The horizontal bar chart shows which parameters contribute most to the model's decision-making process.")
        
        # Get feature importances from XGBoost
        try:
            importances = model.feature_importances_
            feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            
            feat_imp_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=True)
            
            fig_imp = px.bar(
                feat_imp_df.tail(15), # show top 15
                x='Importance',
                y='Feature',
                orientation='h',
                color='Importance',
                color_continuous_scale='Viridis',
                title="Top 15 Most Important Decision Features"
            )
            fig_imp.update_layout(yaxis_title="Feature Name", xaxis_title="Information Gain (Gini)", margin=dict(t=50, b=20, l=20, r=20))
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception as e:
            st.error(f"Could not compute feature importance: {e}")

    with col2:
        st.subheader("📖 Anonymized PCA Metadata Info")
        st.info("""
            **What are V1 to V28?**
            Due to privacy and confidentiality concerns, the actual customer card numbers, merchant details, locations, and personal identifiers have been transformed using **Principal Component Analysis (PCA)**. 
            
            * **Time**: Number of seconds elapsed between this transaction and the first transaction in the dataset.
            * **Amount**: Transaction purchase value in USD.
            * **V1 - V28**: The principal components obtained with PCA. The columns capture abstract patterns of behavior (e.g., location anomalies, merchant categories, purchase frequencies, and velocity).
        """)
        
        st.subheader("📈 Model Optimization Summary")
        st.markdown("""
            * **Algorithm**: Extreme Gradient Boosting Classifier (`XGBoost`)
            * **Optimization metric**: Area Under Precision-Recall Curve (`AUCPR`)
            * **Handling Imbalance**: Synthetic Minority Over-sampling Technique (`SMOTE`) + class weighting (`scale_pos_weight`)
            * **Parameters**: 200 estimators, max depth 6, learning rate 0.1
        """)