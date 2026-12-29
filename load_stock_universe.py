import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

def load_nifty500():
    file_path = os.path.join(DATA_DIR, "nifty500.csv")
    df = pd.read_csv(file_path)

    symbols = df["Symbol"].astype(str).tolist()
    return [symbol + ".NS" for symbol in symbols]
