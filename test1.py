import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier, plot_importance
import matplotlib.pyplot as plt

# ================= 1. Chargement du dataset =================
df = pd.read_csv("realistic_cdr_fraud_dataset_part_3.csv", parse_dates=["timestamp"])

# ================= 2. Suppression des colonnes inutiles =================
cols_to_drop = ['operator', 'device_model', 'roaming', 'call_hour', 'call_weekday']
df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

# ================= 3. Trier par caller_number et timestamp =================
df = df.sort_values(['caller_number', 'timestamp'])

# ================= 4. Feature: nombre de callee uniques dans la dernière minute =================
df['recent_callee_count'] = 0
for caller, group in df.groupby('caller_number'):
    group_sorted = group.set_index('timestamp')
    rolling_count = group_sorted['callee_number'].rolling('1min').apply(lambda x: x.nunique(), raw=False)
    df.loc[group.index, 'recent_callee_count'] = rolling_count.values

# ================= 5. Extraction de caractéristiques temporelles =================
df['hour'] = df['timestamp'].dt.hour
df['call_duration_min'] = df['call_duration'] / 60

# ================= 6. Remplir valeurs manquantes =================
df['fraud_type'] = df['fraud_type'].fillna('Normal')

# ================= 7. Colonnes pour features =================
features = [
    'call_duration_min', 'hour', 'mcc', 'imei', 'imsi',
    'call_type', 'caller_number', 'callee_number', 'recent_callee_count'
]

df = df[features + ['fraud_type']]

# ================= 8. Encodage des variables catégorielles =================
label_encoders = {}
for col in ['call_type', 'mcc', 'imei', 'imsi', 'caller_number', 'callee_number']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# ================= 9. Encodage de la cible =================
target_encoder = LabelEncoder()
df['fraud_type'] = target_encoder.fit_transform(df['fraud_type'])

# ================= 10. Séparation X / y =================
X = df.drop(columns=['fraud_type'])
y = df['fraud_type']

# ================= 11. Split train/test =================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ================= 12. Normalisation =================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ================= 13. Modèle XGBoost =================
clf = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='mlogloss'
)
clf.fit(X_train_scaled, y_train)

# ================= 14. Évaluation =================
y_pred = clf.predict(X_test_scaled)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))
print("=== Matrice de Confusion ===")
print(confusion_matrix(y_test, y_pred))

# ================= 15. Importance des features =================
plt.figure(figsize=(8,5))
plot_importance(clf, importance_type='weight', max_num_features=10)
plt.title("Importance des variables - XGBoost")
plt.show()

# ================= 16. Fonction pour prédire un nouveau dataframe =================
def predict_dataframe(new_df):
    new_df = new_df.copy()
    
    # Feature temporelle
    new_df['hour'] = pd.to_datetime(new_df['timestamp']).dt.hour
    new_df['call_duration_min'] = new_df['call_duration'] / 60
    
    # Feature recent_callee_count
    new_df['recent_callee_count'] = 0
    for caller, group in new_df.groupby('caller_number'):
        group_sorted = group.set_index('timestamp')
        rolling_count = group_sorted['callee_number'].rolling('1min').apply(lambda x: x.nunique(), raw=False)
        new_df.loc[group.index, 'recent_callee_count'] = rolling_count.values
    
    # Préparer features
    new_X = new_df[features].copy()
    
    # Encodage label encoder
    for col in ['call_type', 'mcc', 'imei', 'imsi', 'caller_number', 'callee_number']:
        if col in new_X.columns:
            le = label_encoders[col]
            new_X[col] = new_X[col].astype(str).map(lambda x: x if x in le.classes_ else le.classes_[0])
            new_X[col] = le.transform(new_X[col])
        else:
            new_X[col] = 0
    
    # Normalisation
    new_X_scaled = scaler.transform(new_X)
    
    # Prédiction
    preds = clf.predict(new_X_scaled)
    preds_labels = target_encoder.inverse_transform(preds)
    probs = clf.predict_proba(new_X_scaled).max(axis=1)
    
    new_df['predicted_fraud_type'] = preds_labels
    new_df['confidence'] = probs.round(2)
    return new_df

# ================= 17. Utilisation sur un nouveau CSV =================
new_calls_df = pd.read_csv("cdr_200_without_labels.csv", parse_dates=["timestamp"])
result_df = predict_dataframe(new_calls_df)

print(result_df[['timestamp', 'caller_number', 'callee_number', 'call_type', 
                 'call_duration_min', 'recent_callee_count', 
                 'predicted_fraud_type', 'confidence']])

result_df.to_csv("new_calls_predictions.csv", index=False)
