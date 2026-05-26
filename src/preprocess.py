from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def preprocess(df):
    # Scale Amount and Time (V1-V28 already PCA-scaled)
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df['Time']   = scaler.fit_transform(df[['Time']])
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y

def apply_smote(X_train, y_train):
    sm = SMOTE(random_state=42)
    return sm.fit_resample(X_train, y_train)