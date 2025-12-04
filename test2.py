import pandas as pd 
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer

# ========== 1. Load Data ==========
def load_data(filename):
    try:
        df = pd.read_csv(filename)
        for fmt in ['%Y-%m-%d %H:%M:%S', '%m/%d/%Y %H:%M', '%Y-%m-%d', '%d-%m-%Y %H:%M:%S']:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], format=fmt)
                break
            except ValueError:
                continue
        else:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

        df['call_duration'] = pd.to_numeric(df['call_duration'], errors='coerce')
        print("✅ Data loaded successfully!")
        print(f"📊 Shape: {df.shape}")
        print("\nData Types:\n", df.dtypes)
        print("\nFirst 3 rows:\n", df.head(3))
        return df
    except FileNotFoundError:
        print(f"❌ File '{filename}' not found.")
        raise
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise

filename = "realistic_cdr_fraud_dataset_part_1.csv"
df = load_data(filename)

# ========== 2. Preprocessing ==========
df['fraud_type'] = df['fraud_type'].fillna('None').astype(str)
df['is_fraud'] = np.where(df['fraud_type'] == 'None', 0, 1)

if pd.api.types.is_datetime64_any_dtype(df['timestamp']):
    df['hour'] = df['timestamp'].dt.hour
    df['dayofweek'] = df['timestamp'].dt.dayofweek
else:
    df['hour'] = 0
    df['dayofweek'] = 0

df['call_duration_min'] = df['call_duration'] / 60
df['call_type'] = df['call_type'].fillna('Unknown')
df['caller_number'] = df['caller_number'].astype(str)
df['callee_number'] = df['callee_number'].astype(str)

# ========== 3. Feature Engineering ==========
df['premium_number'] = df['callee_number'].str.startswith('+2169').astype(int)
df['short_call'] = (df['call_duration'] <= 10).astype(int)
df['international_call'] = (df['call_type'] == 'International').astype(int)

# Frequency encoding
df['caller_freq'] = df['caller_number'].map(df['caller_number'].value_counts())
df['callee_freq'] = df['callee_number'].map(df['callee_number'].value_counts())

# Prefix encoding
df['caller_prefix'] = df['caller_number'].str[:6]
df['callee_prefix'] = df['callee_number'].str[:6]

fraud_type_le = LabelEncoder()
df['fraud_type_encoded'] = fraud_type_le.fit_transform(df['fraud_type'])

cols_to_drop = ['timestamp', 'call_end_time', 'fraud_type', 'imsi', 'imei']  # keep caller and callee
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

# ========== 4. Encode Categorical ==========
cat_cols = df.select_dtypes(include=['object', 'bool']).columns.tolist()
for col in cat_cols:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# ========== 5. Detecting if it's Fraud (Binary) ==========
X = df.drop(columns=['is_fraud', 'fraud_type_encoded'])
y = df['is_fraud']

imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200, 
    random_state=42, 
    class_weight='balanced',
    max_depth=10,
    min_samples_leaf=2
)
clf.fit(X_train, y_train)

# ========== 6. Classifying Fraud Type ==========
df_fraud_only = df[df['is_fraud'] == 1].copy()
X_fraud = df_fraud_only.drop(columns=['is_fraud', 'fraud_type_encoded'])
y_fraud = df_fraud_only['fraud_type_encoded']

X_fraud_imputed = imputer.transform(X_fraud)
X_fraud_scaled = scaler.transform(X_fraud_imputed)

# Remove rare fraud types with <2 samples
fraud_counts = y_fraud.value_counts()
valid_fraud_types = fraud_counts[fraud_counts >= 2].index
mask = y_fraud.isin(valid_fraud_types)

X_fraud_filtered = X_fraud_scaled[mask]
y_fraud_filtered = y_fraud[mask]

Xf_train, Xf_test, yf_train, yf_test = train_test_split(
    X_fraud_filtered, y_fraud_filtered, test_size=0.3, random_state=42, stratify=y_fraud_filtered
)

fraud_type_clf = RandomForestClassifier(
    n_estimators=200, 
    random_state=42,
    class_weight='balanced',
    max_depth=10,
    min_samples_leaf=2
)
fraud_type_clf.fit(Xf_train, yf_train)

# ========== 7. Evaluation ==========
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

print("\n=== Confusion Matrix ===")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print(f"\n=== ROC AUC Score: {roc_auc_score(y_test, y_prob):.4f} ===")

# Fraud Type Evaluation
yf_pred = fraud_type_clf.predict(Xf_test)
from sklearn.utils.multiclass import unique_labels
labels = unique_labels(yf_test, yf_pred)
print("\n=== Fraud Type Classification Report ===")
print(classification_report(yf_test, yf_pred, labels=labels, target_names=fraud_type_le.inverse_transform(labels)))

cm_fraud = confusion_matrix(yf_test, yf_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_fraud, annot=True, fmt='d', cmap='Oranges',
            xticklabels=fraud_type_le.classes_, yticklabels=fraud_type_le.classes_)
plt.xlabel("Predicted Fraud Type")
plt.ylabel("Actual Fraud Type")
plt.title("Fraud Type Confusion Matrix")
plt.tight_layout()
plt.show()

# ========== 8. Feature Importance ==========
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': clf.feature_importances_
}).sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance.head(15))
plt.title('Top 15 Feature Importance')
plt.tight_layout()
plt.show()

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

# ========== 9. Predict on Full Dataset ==========
y_pred_is_fraud = clf.predict(X_scaled)
X_predicted_fraud = X_scaled[y_pred_is_fraud == 1]
fraud_type_pred = fraud_type_clf.predict(X_predicted_fraud)
fraud_type_labels = fraud_type_le.inverse_transform(fraud_type_pred)

df['predicted_is_fraud'] = y_pred_is_fraud
df['predicted_fraud_type'] = 'None'
df.loc[df['predicted_is_fraud'] == 1, 'predicted_fraud_type'] = fraud_type_labels

df.to_csv("cdr_with_fraud_predictions.csv", index=False)
print("\n📁 Predictions saved to: cdr_with_fraud_predictions.csv")


# ========== 10. Make Prediction on Unlabeled CSV ==========
unlabeled_file = "cdr_200_with_labels.csv"  # Replace with your actual file path

if os.path.exists(unlabeled_file):
    df_unlabeled = pd.read_csv(unlabeled_file)

    # Basic Parsing
    df_unlabeled['timestamp'] = pd.to_datetime(df_unlabeled['timestamp'], errors='coerce')
    df_unlabeled['call_duration'] = pd.to_numeric(df_unlabeled['call_duration'], errors='coerce')
    df_unlabeled['call_duration_min'] = df_unlabeled['call_duration'] / 60

    # Feature Engineering
    df_unlabeled['hour'] = df_unlabeled['timestamp'].dt.hour
    df_unlabeled['dayofweek'] = df_unlabeled['timestamp'].dt.dayofweek
    df_unlabeled['premium_number'] = df_unlabeled['callee_number'].astype(str).str.startswith('+2169').astype(int)
    df_unlabeled['short_call'] = (df_unlabeled['call_duration'] <= 10).astype(int)
    df_unlabeled['international_call'] = (df_unlabeled['call_type'] == 'International').astype(int)
    df_unlabeled['caller_freq'] = df_unlabeled['caller_number'].map(df_unlabeled['caller_number'].value_counts())
    df_unlabeled['callee_freq'] = df_unlabeled['callee_number'].map(df_unlabeled['callee_number'].value_counts())
    df_unlabeled['caller_prefix'] = df_unlabeled['caller_number'].astype(str).str[:6]
    df_unlabeled['callee_prefix'] = df_unlabeled['callee_number'].astype(str).str[:6]

    # Drop unused columns (same as training)
    drop_cols = ['timestamp', 'call_end_time', 'imsi', 'imei', 'fraud_type', 'is_fraud']
    df_unlabeled = df_unlabeled.drop(columns=[col for col in drop_cols if col in df_unlabeled.columns])

    # Encode categorical (reuse logic)
    for col in df_unlabeled.select_dtypes(include=['object', 'bool']).columns:
        df_unlabeled[col] = LabelEncoder().fit_transform(df_unlabeled[col].astype(str))

    # Align features
    for col in X.columns:
        if col not in df_unlabeled.columns:
            df_unlabeled[col] = 0  # add missing with 0
    df_unlabeled = df_unlabeled[X.columns]  # same order

    # Preprocess
    X_unlabeled_imputed = imputer.transform(df_unlabeled)
    X_unlabeled_scaled = scaler.transform(X_unlabeled_imputed)

    # Predict
    pred_is_fraud = clf.predict(X_unlabeled_scaled)
    pred_fraud_type = ['None'] * len(pred_is_fraud)

    if sum(pred_is_fraud) > 0:
        X_fraud_predicted = X_unlabeled_scaled[pred_is_fraud == 1]
        fraud_type_predicted = fraud_type_clf.predict(X_fraud_predicted)
        fraud_type_labels = fraud_type_le.inverse_transform(fraud_type_predicted)
        idxs = np.where(pred_is_fraud == 1)[0]
        for i, idx in enumerate(idxs):
            pred_fraud_type[idx] = fraud_type_labels[i]


    # Save results
    df_results = df_unlabeled.copy()
    df_results['predicted_is_fraud'] = pred_is_fraud
    df_results['predicted_fraud_type'] = pred_fraud_type

    df_results.to_csv("unlabeled_with_predictions.csv", index=False)
    print("✅ Predictions saved to: unlabeled_with_predictions.csv")

else:
    print(f"❌ Unlabeled file not found: {unlabeled_file}")