import pandas as pd
import os

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT_FILE = os.path.join(DATA_DIR, "master_dataset.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "master_with_features.csv")

# -----------------------------
# Load master dataset
# -----------------------------
df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

# normalize column names
df.columns = df.columns.str.strip()

# -----------------------------
# Force numeric price columns
# -----------------------------
price_cols = ["Open", "High", "Low", "Close", "Volume"]
for col in price_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# 🔑 DROP INVALID ROWS (CRITICAL FIX)
df = df.dropna(subset=["Close", "Stock"])

# -----------------------------
# Sort correctly for time series
# -----------------------------
df = df.sort_values(by=["Stock", "Date"])

# -----------------------------
# Technical Indicators (per stock)
# -----------------------------
def add_indicators(group):
    group = group.copy()

    close = group["Close"]
    high = group["High"]
    low = group["Low"]

    # Trend
    group["SMA_20"] = close.rolling(20).mean()
    group["SMA_50"] = close.rolling(50).mean()
    group["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    group["RSI_14"] = 100 - (100 / (1 + rs))

    # 🔥 NEW — Volatility (ATR)
    group["ATR_14"] = (high - low).rolling(14).mean()

    # 🔥 NEW — Momentum
    group["Momentum_10"] = close - close.shift(10)

    # 🔥 NEW — Rate of Change
    group["ROC_10"] = close.pct_change(10)

    return group.dropna()

# -----------------------------
# Apply indicators per stock
# -----------------------------
df_features = (
    df.groupby("Stock", group_keys=False)
      .apply(add_indicators)
)

# -----------------------------
# Save output
# -----------------------------
df_features.to_csv(OUTPUT_FILE, index=False)

print("✅ Feature engineering completed successfully")
print("Saved to:", OUTPUT_FILE)
print("Final shape:", df_features.shape)
print("Columns:", df_features.columns.tolist())
