import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

df = pd.read_csv(os.path.join(DATA_DIR, "master_dataset.csv"))

print("Columns:")
print(df.columns.tolist())

print("\nSample rows:")
print(df.head())

print("\nDtypes:")
print(df.dtypes)
