import pandas as pd
import os

# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

INPUT_FILE = os.path.join(DATA_DIR, "master_with_features.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "master_labeled.csv")

THRESHOLD = 0.002  # 0.2% movement threshold

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
df = df.sort_values(by=["Stock", "Date"])

# -----------------------------
# CREATE TARGET
# -----------------------------
df["Future_Close"] = df.groupby("Stock")["Close"].shift(-1)

df["Return_1d"] = (df["Future_Close"] / df["Close"]) - 1

df["Target"] = (df["Return_1d"] > THRESHOLD).astype(int)

# -----------------------------
# CLEAN
# -----------------------------
df = df.dropna(subset=["Future_Close", "Return_1d"])

# -----------------------------
# SAVE
# -----------------------------
df.to_csv(OUTPUT_FILE, index=False)

print("✅ Labels created with threshold-based target")
print("Target distribution:")
print(df["Target"].value_counts(normalize=True))
