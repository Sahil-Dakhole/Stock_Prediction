import pandas as pd
import os
import numpy as np

# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

DATA_FILE = os.path.join(DATA_DIR, "master_labeled.csv")

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
df = df.sort_values(by=["Stock", "Date"])

# -----------------------------
# RETURNS
# -----------------------------
df["Market_Return"] = df.groupby("Stock")["Close"].pct_change()

# Strategy return: only when AI says BUY (Target = 1)
df["Strategy_Return"] = df["Market_Return"] * df["Target"]

df = df.dropna(subset=["Market_Return", "Strategy_Return"])

# -----------------------------
# AGGREGATE METRICS
# -----------------------------
total_market_return = (1 + df["Market_Return"]).prod() - 1
total_strategy_return = (1 + df["Strategy_Return"]).prod() - 1

win_rate = df[df["Target"] == 1]["Market_Return"].gt(0).mean()

# Sharpe Ratio (simple, daily)
sharpe_ratio = (
    df["Strategy_Return"].mean() /
    df["Strategy_Return"].std()
) * np.sqrt(252)

# Max Drawdown
cumulative = (1 + df["Strategy_Return"]).cumprod()
rolling_max = cumulative.cummax()
drawdown = (cumulative - rolling_max) / rolling_max
max_drawdown = drawdown.min()

# -----------------------------
# OUTPUT RESULTS
# -----------------------------
print("📊 BACKTEST RESULTS (ALL STOCKS COMBINED)")
print("----------------------------------------")
print(f"Market Return (Buy & Hold): {total_market_return:.2%}")
print(f"AI Strategy Return:        {total_strategy_return:.2%}")
print(f"Win Rate:                 {win_rate:.2%}")
print(f"Sharpe Ratio:             {sharpe_ratio:.2f}")
print(f"Max Drawdown:             {max_drawdown:.2%}")
