import pandas as pd
import os
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_FILE = os.path.join(MODEL_DIR, "rf_stock_model.pkl")
DATA_FILE = os.path.join(DATA_DIR, "master_with_features.csv")

model = joblib.load(MODEL_FILE)

FEATURES = ["SMA_20", "SMA_50", "EMA_20", "RSI_14", "Volume"]

def predict_stock(stock_symbol):
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])

    stock_df = df[df["Stock"] == stock_symbol].sort_values("Date")

    latest = stock_df.iloc[-1]

    X = latest[FEATURES].values.reshape(1, -1)

    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][pred]

    direction = "UP 📈" if pred == 1 else "DOWN 📉"

    print(f"\nStock: {stock_symbol}")
    print(f"Prediction: {direction}")
    print(f"Confidence: {prob:.2f}")

# Example
if __name__ == "__main__":
    predict_stock("RELIANCE.NS")
