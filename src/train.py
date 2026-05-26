import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from preprocess import preprocess, apply_smote

df = pd.read_csv('data/creditcard.csv')
X, y = preprocess(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train_res, y_train_res = apply_smote(X_train, y_train)

# XGBoost (best performer on this dataset)
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
    eval_metric='aucpr',
    use_label_encoder=False,
    random_state=42
)
model.fit(X_train_res, y_train_res)

joblib.dump(model, 'models/xgb_fraud.pkl')
joblib.dump((X_test, y_test), 'models/test_data.pkl')
print("Model saved.")