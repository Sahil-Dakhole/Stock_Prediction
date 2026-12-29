import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_FILE = os.path.join(DATA_DIR, "master_dataset.csv")

all_dfs = []

for file in os.listdir(DATA_DIR):
    if not file.endswith(".csv"):
        continue
    if file in ["master_dataset.csv", "master_with_features.csv", "nifty500.csv"]:
        continue

    stock = file.replace(".csv", "")  # 🔑 CORRECT STOCK ID
    file_path = os.path.join(DATA_DIR, file)

    try:
        df = pd.read_csv(file_path)

        # normalize columns
        df.columns = df.columns.str.strip()

        # handle Date
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        else:
            df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], errors="coerce")
            df.rename(columns={df.columns[0]: "Date"}, inplace=True)

        df = df.dropna(subset=["Date"])

        # force numeric prices
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["Close"])

        # 🔑 SET STOCK PROPERLY
        df["Stock"] = stock

        all_dfs.append(df)

    except Exception as e:
        print(f"Skipping {file}: {e}")

master_df = pd.concat(all_dfs, ignore_index=True)
master_df.sort_values(by=["Stock", "Date"], inplace=True)

master_df.to_csv(OUTPUT_FILE, index=False)

print("✅ master_dataset.csv rebuilt correctly")
print("Shape:", master_df.shape)
print("Columns:", master_df.columns.tolist())
