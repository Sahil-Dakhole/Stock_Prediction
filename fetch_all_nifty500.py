import yfinance as yf
import os
from load_stock_universe import load_nifty500

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

stocks = load_nifty500()

START_DATE = "2019-01-01"

success, failed = 0, 0

for stock in stocks:
    try:
        print(f"Downloading {stock}...")
        df = yf.download(stock, start=START_DATE, progress=False)

        if df.empty:
            print(f"⚠️ No data for {stock}")
            failed += 1
            continue

        df.to_csv(os.path.join(DATA_DIR, f"{stock}.csv"))
        success += 1

    except Exception as e:
        print(f"❌ Failed {stock}: {e}")
        failed += 1

print("\nDownload completed")
print(f"Success: {success}")
print(f"Failed: {failed}")
