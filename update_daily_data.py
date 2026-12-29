import yfinance as yf
import pandas as pd
import os
from datetime import timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

def update_stock(stock):
    file_path = os.path.join(DATA_DIR, f"{stock}.csv")

    if not os.path.exists(file_path):
        return

    # 🔹 Read existing data
    df_existing = pd.read_csv(file_path, index_col=0)

    # 🔑 FORCE datetime index (THIS FIXES THE ERROR)
    df_existing.index = pd.to_datetime(df_existing.index, errors="coerce")
    df_existing = df_existing.dropna()

    if df_existing.empty:
        return

    last_date = df_existing.index.max()

    # next day after last saved date
    start_date = last_date + timedelta(days=1)

    # 🔹 Download only new data
    df_new = yf.download(stock, start=start_date, progress=False)

    if df_new.empty:
        print(f"No new data for {stock}")
        return

    # 🔹 Append and save
    df_updated = pd.concat([df_existing, df_new])
    df_updated = df_updated[~df_updated.index.duplicated(keep="last")]

    df_updated.to_csv(file_path)
    print(f"Updated {stock}")

def update_all_stocks():
    for file in os.listdir(DATA_DIR):
        if not file.endswith(".csv"):
            continue
        if file in ["master_dataset.csv", "master_with_features.csv", "master_labeled.csv", "nifty500.csv"]:
            continue

        stock = file.replace(".csv", "")
        print(f"Updating {stock}")
        update_stock(stock)

if __name__ == "__main__":
    update_all_stocks()
