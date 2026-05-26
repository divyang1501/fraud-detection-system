import joblib, shap
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    average_precision_score, roc_auc_score
)

model = joblib.load('models/xgb_fraud.pkl')
X_test, y_test = joblib.load('models/test_data.pkl')

y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred))
print("PR-AUC:", average_precision_score(y_test, y_proba))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# SHAP explainability
explainer = shap.TreeExplainer(model)
shap_vals  = explainer.shap_values(X_test[:500])
shap.summary_plot(shap_vals, X_test[:500])