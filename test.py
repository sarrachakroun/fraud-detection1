import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ----------------- Chargement du dataset -----------------
df = pd.read_csv("realistic_cdr_fraud_dataset_part_4.csv", parse_dates=["timestamp"])

# Colonnes à supprimer
cols_to_drop = ['operator', 'device_model', 'roaming', 'call_hour', 'call_weekday']
df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

# Trier pour features temporelles
df = df.sort_values(['caller_number', 'timestamp'])
df.set_index('timestamp', inplace=True)

# Feature: nombre de callee uniques dans la dernière minute
df['recent_callee_count'] = df.groupby('caller_number')['callee_number'] \
    .rolling('1min', min_periods=1).apply(lambda x: x.nunique(), raw=False) \
    .reset_index(level=0, drop=True)

df.reset_index(inplace=True)
df['hour'] = df['timestamp'].dt.hour
df['call_duration_min'] = df['call_duration'] / 60
df['fraud_type'] = df['fraud_type'].fillna('Normal')

# ================= Features dérivées =================
imei_counts = df.groupby('imei')['imsi'].nunique()
df['shared_imei_flag'] = df['imei'].map(lambda x: imei_counts.get(x,0) > 1)
imsi_counts = df.groupby('imsi')['caller_number'].nunique()
df['sim_cloning_flag'] = df['imsi'].map(lambda x: imsi_counts.get(x,0) > 1)

features = [
    'call_duration_min',
    'hour',
    'mcc',
    'call_type',
    'recent_callee_count',
    'shared_imei_flag',
    'sim_cloning_flag'
]

df = df[features + ['fraud_type']]

# Encodage variables catégorielles
label_encoders = {}
for col in ['call_type', 'mcc']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Séparation X / y
X = df.drop(columns=['fraud_type'])
y = df['fraud_type']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print("=== Matrice de Confusion ===")
print(confusion_matrix(y_test, y_pred))

# ----------------- Fonction prédiction -----------------
def predict_dataframe(new_df):
    new_df = new_df.copy()
    new_df['original_index'] = np.arange(len(new_df))  # conserver l’ordre original
    new_df.drop(columns=[c for c in cols_to_drop if c in new_df.columns], inplace=True)
    new_df['timestamp'] = pd.to_datetime(new_df['timestamp'])
    
    # Trier pour calculer recent_callee_count
    new_df_sorted = new_df.sort_values(['caller_number', 'timestamp']).copy()
    new_df_sorted.set_index('timestamp', inplace=True)
    new_df_sorted['recent_callee_count'] = new_df_sorted.groupby('caller_number')['callee_number'] \
        .rolling('1min', min_periods=1).apply(lambda x: x.nunique(), raw=False) \
        .reset_index(level=0, drop=True)
    
    new_df_sorted.reset_index(inplace=True)
    new_df_sorted['hour'] = new_df_sorted['timestamp'].dt.hour
    new_df_sorted['call_duration_min'] = new_df_sorted['call_duration'] / 60

    # Shared IMEI / SIM Cloning
    imei_counts_new = new_df_sorted.groupby('imei')['imsi'].nunique()
    new_df_sorted['shared_imei_flag'] = new_df_sorted['imei'].map(lambda x: imei_counts_new.get(x,0) > 1)
    imsi_counts_new = new_df_sorted.groupby('imsi')['caller_number'].nunique()
    new_df_sorted['sim_cloning_flag'] = new_df_sorted['imsi'].map(lambda x: imsi_counts_new.get(x,0) > 1)

    # Features
    new_X = new_df_sorted[features].copy()
    for col in ['call_type', 'mcc']:
        le = label_encoders[col]
        new_X[col] = new_X[col].astype(str)
        new_X[col] = new_X[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
        new_X[col] = le.transform(new_X[col])

    new_X_scaled = scaler.transform(new_X)
    preds = clf.predict(new_X_scaled)
    probs = clf.predict_proba(new_X_scaled).max(axis=1)

    new_df_sorted['predicted_fraud_type'] = preds
    new_df_sorted['confidence'] = probs.round(2)

    # Remettre l’ordre original
    new_df_sorted = new_df_sorted.sort_values('original_index').drop(columns=['original_index'])
    return new_df_sorted

# ----------------- Utilisation -----------------
new_calls_df = pd.read_csv("cdr_200_without_labels.csv")
result_df = predict_dataframe(new_calls_df)

print(result_df[['timestamp','caller_number','callee_number','call_type',
                 'call_duration_min','recent_callee_count',
                 'shared_imei_flag','sim_cloning_flag',
                 'predicted_fraud_type','confidence']])

result_df.to_csv("new_calls_predictions.csv", index=False)
