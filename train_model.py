import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

INPUT_FILE = os.path.join(DATA_DIR, "master_labeled.csv")
MODEL_FILE = os.path.join(MODEL_DIR, "rf_stock_model.pkl")

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

# Features & target
FEATURES = [
    "SMA_20",
    "SMA_50",
    "EMA_20",
    "RSI_14",
    "ATR_14",
    "Momentum_10",
    "ROC_10",
    "Volume"
]
TARGET = "Target"

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# Time-based train-test split
# -----------------------------
split_date = df["Date"].quantile(0.8)

train_idx = df["Date"] <= split_date
test_idx = df["Date"] > split_date

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# -----------------------------
# Train model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=400,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save model
# -----------------------------
joblib.dump(model, MODEL_FILE)
print(f"\n✅ Model saved at: {MODEL_FILE}")
