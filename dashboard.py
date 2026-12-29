import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sentiment_analysis import get_sentiment

# -----------------------------
# TRANSACTION COST SETTINGS
# -----------------------------
TRANSACTION_COST = 0.001   # 0.10%
SLIPPAGE_COST = 0.0005     # 0.05%
TOTAL_COST = TRANSACTION_COST + SLIPPAGE_COST

# -----------------------------
# PATH SETUP
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

DATA_FILE = os.path.join(DATA_DIR, "master_with_features.csv")
LABELED_DATA_FILE = os.path.join(DATA_DIR, "master_labeled.csv")
MODEL_FILE = os.path.join(MODEL_DIR, "rf_stock_model.pkl")

# -----------------------------
# STREAMLIT CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Stock Market Intelligence System",
    layout="wide"
)

st.title("📈 AI Stock Market Intelligence System")

# -----------------------------
# LOAD DATA & MODEL
# -----------------------------
def load_data():
    return pd.read_csv(DATA_FILE, parse_dates=["Date"])

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

def load_labeled_data():
    return pd.read_csv(LABELED_DATA_FILE, parse_dates=["Date"])

df = load_data()
labeled_df = load_labeled_data()
model = load_model()

# 🔥 FORCE FEATURE ALIGNMENT (BULLETPROOF)
FEATURES = list(model.feature_names_in_)

# -----------------------------
# SIDEBAR – STOCK SELECTION
# -----------------------------
st.sidebar.header("⚙️ Controls")

stock = st.sidebar.selectbox(
    "Select Stock",
    sorted(df["Stock"].unique())
)

stock_df = df[df["Stock"] == stock].sort_values("Date")

# -----------------------------
# PRICE CHART
# -----------------------------
st.subheader(f"📊 Price Chart – {stock}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(stock_df["Date"], stock_df["Close"], label="Close", linewidth=2)
ax.plot(stock_df["Date"], stock_df["SMA_20"], label="SMA 20")
ax.plot(stock_df["Date"], stock_df["EMA_20"], label="EMA 20")
ax.legend()
st.pyplot(fig)

# -----------------------------
# SENTIMENT ANALYSIS
# -----------------------------
st.subheader("📰 News Sentiment Analysis")

with st.spinner("Fetching latest news sentiment..."):
    sentiment_score = get_sentiment(stock)

if sentiment_score > 0.05:
    st.success(f"Positive Sentiment 😊 ({sentiment_score})")
elif sentiment_score < -0.05:
    st.error(f"Negative Sentiment 😟 ({sentiment_score})")
else:
    st.warning(f"Neutral Sentiment 😐 ({sentiment_score})")

# -----------------------------
# ML PREDICTION (PROBABILITY)
# -----------------------------
st.subheader("🤖 Machine Learning Prediction")

latest_row = stock_df.iloc[-1]

X_latest = pd.DataFrame(
    [latest_row[FEATURES]],
    columns=FEATURES
)

prob_buy = model.predict_proba(X_latest)[0][1]

st.write(f"Probability of price going UP: **{prob_buy:.2%}**")

BUY_THRESHOLD = 0.53
SELL_THRESHOLD = 0.47


if prob_buy > BUY_THRESHOLD:
    ml_signal = "BUY"
    st.success("ML Signal: BUY 📈")
elif prob_buy < SELL_THRESHOLD:
    ml_signal = "SELL"
    st.error("ML Signal: SELL 📉")
else:
    ml_signal = "HOLD"
    st.warning("ML Signal: HOLD ⚠️")

# -----------------------------
# FINAL AI DECISION
# -----------------------------
st.subheader("🚀 Final AI Trading Decision")

if ml_signal == "BUY" and sentiment_score > 0:
    st.success("STRONG BUY 🚀")
elif ml_signal == "BUY":
    st.warning("BUY ⚠️ (Sentiment Weak)")
elif ml_signal == "SELL" and sentiment_score < 0:
    st.error("STRONG SELL 🔻")
elif ml_signal == "SELL":
    st.warning("SELL ⚠️")
else:
    st.warning("HOLD ⏸️")

# -----------------------------
# BACKTESTING
# -----------------------------
st.subheader("📈 Backtesting Performance")

bt_df = labeled_df[labeled_df["Stock"] == stock].sort_values("Date")

bt_df["Market_Return"] = bt_df["Close"].pct_change()

bt_features = bt_df[FEATURES]
bt_df["Prob_BUY"] = model.predict_proba(bt_features)[:, 1]

bt_df["Strategy_Signal"] = 0
bt_df.loc[bt_df["Prob_BUY"] > BUY_THRESHOLD, "Strategy_Signal"] = 1
bt_df.loc[bt_df["Prob_BUY"] < SELL_THRESHOLD, "Strategy_Signal"] = -1

bt_df["Strategy_Return_Gross"] = bt_df["Market_Return"] * bt_df["Strategy_Signal"]
bt_df["Trade"] = bt_df["Strategy_Signal"].abs()

bt_df["Strategy_Return_Net"] = (
    bt_df["Strategy_Return_Gross"] - bt_df["Trade"] * TOTAL_COST
)

bt_df = bt_df.dropna()

bt_df["Cumulative_Market"] = (1 + bt_df["Market_Return"]).cumprod()
bt_df["Cumulative_Strategy"] = (1 + bt_df["Strategy_Return_Net"]).cumprod()

fig_bt, ax_bt = plt.subplots(figsize=(10, 4))
ax_bt.plot(bt_df["Date"], bt_df["Cumulative_Market"], label="Buy & Hold")
ax_bt.plot(bt_df["Date"], bt_df["Cumulative_Strategy"], label="AI Strategy")
ax_bt.legend()
st.pyplot(fig_bt)

# -----------------------------
# METRICS
# -----------------------------
total_market_return = bt_df["Cumulative_Market"].iloc[-1] - 1
total_strategy_return = bt_df["Cumulative_Strategy"].iloc[-1] - 1

win_rate = (bt_df["Strategy_Return_Net"] > 0).mean()

sharpe_ratio = (
    bt_df["Strategy_Return_Net"].mean()
    / bt_df["Strategy_Return_Net"].std()
) * (252 ** 0.5)

rolling_max = bt_df["Cumulative_Strategy"].cummax()
drawdown = (bt_df["Cumulative_Strategy"] - rolling_max) / rolling_max
max_drawdown = drawdown.min()

col1, col2, col3, col4 = st.columns(4)
col1.metric("📊 Market Return", f"{total_market_return:.2%}")
col2.metric("🤖 AI Return (After Costs)", f"{total_strategy_return:.2%}")
col3.metric("✅ Win Rate", f"{win_rate:.2%}")
col4.metric("📉 Max Drawdown", f"{max_drawdown:.2%}")

st.metric("📐 Sharpe Ratio", f"{sharpe_ratio:.2f}")
