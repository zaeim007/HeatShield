import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ============================================
# 1. Load processed dataset
# ============================================

df = pd.read_csv("data/heatshield_processed.csv")

df["DATE"] = pd.to_datetime(df["DATE"])


# ============================================
# 2. Sort chronologically
# ============================================

df = df.sort_values("DATE").reset_index(drop=True)


# ============================================
# 3. Features and target
# ============================================

features = [
    "TMAX",
    "TMIN",
    "LATITUDE",
    "LONGITUDE",
    "ELEVATION"
]

X = df[features]

y = df["Heatwave_Tomorrow"]


# ============================================
# 4. Time-based train/test split
# ============================================

# Training: 2015 - 2022
# Testing: 2023 - 2024

train_mask = df["DATE"].dt.year <= 2022
test_mask = df["DATE"].dt.year >= 2023

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]


print("Training period:")
print(df.loc[train_mask, "DATE"].min())
print("to")
print(df.loc[train_mask, "DATE"].max())

print("\nTesting period:")
print(df.loc[test_mask, "DATE"].min())
print("to")
print(df.loc[test_mask, "DATE"].max())

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


# ============================================
# 5. Define Logistic Regression model
# ============================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        random_state=42,
        max_iter=1000
    ))
])


# ============================================
# 6. Train model
# ============================================

print("\n")
print("=" * 60)
print("LOGISTIC REGRESSION")
print("=" * 60)

model.fit(X_train, y_train)


# ============================================
# 7. Predictions
# ============================================

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# ============================================
# 8. Evaluation
# ============================================

accuracy = accuracy_score(y_test, y_pred)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

print("\nAccuracy:")
print(accuracy)

print("\nROC-AUC:")
print(roc_auc)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ============================================
# 9. Save final model
# ============================================

joblib.dump(
    model,
    "models/heatwave_model.pkl"
)

joblib.dump(
    features,
    "models/features.pkl"
)


print("\n")
print("=" * 60)
print("FINAL MODEL SAVED")
print("=" * 60)

print("Model: Logistic Regression")
print("Saved to: models/heatwave_model.pkl")
print("Features saved to: models/features.pkl")