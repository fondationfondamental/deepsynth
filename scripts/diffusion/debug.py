import sys
import pandas as pd
import numpy as np

csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/BP_processed.csv"
cond_cols = ["altman_", "fast30", "aim_", "edulevel"]

df = pd.read_csv(csv_path, header=None, sep=",", low_memory=False, encoding="utf-8-sig")
column_names = df.iloc[0].astype(str).str.strip()
df_data = df.iloc[2:].copy()
df_data.columns = column_names

for col in cond_cols:
    raw = pd.to_numeric(df_data[col], errors="coerce")
    non_nan = raw.dropna()
    print(f"\n--- {col} ---")
    print("unique raw values:", sorted(non_nan.unique().tolist()))
    print("count of NaN (true missing/unparseable):", raw.isna().sum())
    # flag suspicious sentinels: negative-but-not-NaN, or big round numbers like 99/999
    suspicious = non_nan[(non_nan < 0) | (non_nan.isin([9, 99, 999, -9, -99, -999]))]
    if not suspicious.empty:
        print("⚠️ SUSPICIOUS VALUES (possible non-NaN missing sentinel):",
              sorted(suspicious.unique().tolist()))