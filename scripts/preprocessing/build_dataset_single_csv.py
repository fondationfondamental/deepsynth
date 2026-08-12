"""scripts/preprocessing/build_dataset_single_csv.py

Build the processed dataset from a single, already-merged CSV file.

Adapted from test_dataset.py: instead of reading many per-table CSVs and
inner-joining them on usubjid after filtering to the baseline visit
(id_visit == 2), this version reads ONE CSV that already contains all
variables merged, with exactly one row per patient (baseline only).

Input format
------------
  Row 0 : column names
  Row 1 : variable types  ("cat", "ord", "continue", "heure")
          Columns with no type (empty cell) are ignored, EXCEPT the usubjid
          column (kept as the patient identifier even though untyped).
  Row 2+: one row per patient (baseline visit only — no visit filtering
          is performed here).

Output
------
  <output_csv>
    Row 0 : metadata (column types)
    Row 1+ : encoded patient data
  <output_meta>  : JSON legend (categorical/ordinal code -> original value)
  <output_qt>    : pickled dict of fitted QuantileTransformers (continuous cols)
"""

import argparse
import csv
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MISSING_THRESHOLD = 0.95   # drop columns with more than 95% missing/−1
DOMINANCE_THRESH  = 0.98   # drop cat/ord columns where one value > 98%
VALID_TYPES       = {"cat", "ord", "continue", "heure"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the processed dataset from a single, already-merged CSV file."
    )
    parser.add_argument(
        "--input_csv", type=str, required=True,
        help="Path to the single CSV containing all variables, one row per patient (baseline only).",
    )
    parser.add_argument(
        "--output_csv", type=str, default="data/BP_processed_single.csv",
        help="Path to write the processed CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output_meta", type=str, default="data/BP_processed_metadata_single.json",
        help="Path to write the metadata/legend JSON (default: %(default)s)",
    )
    parser.add_argument(
        "--output_qt", type=str, default="data/BP_processed_quantile_transformers_single.pkl",
        help="Path to write the fitted QuantileTransformers pickle (default: %(default)s)",
    )
    return parser.parse_args()


args = parse_args()

INPUT_CSV   = args.input_csv
OUTPUT_CSV  = args.output_csv
OUTPUT_META = args.output_meta
OUTPUT_QT   = args.output_qt


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _detect_encoding(path: str) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as fh:
                fh.read()
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_separator(path: str) -> str:
    enc = _detect_encoding(path)
    with open(path, encoding=enc) as fh:
        first_line = fh.readline()
    counts = {"\t": first_line.count("\t"), ";": first_line.count(";"), ",": first_line.count(",")}
    return max(counts, key=counts.get)


def read_single_table(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read the single merged CSV, keep usubjid + typed columns, drop high-missing cols."""
    enc = _detect_encoding(path)
    sep = _detect_separator(path)

    raw = pd.read_csv(
        path, header=None, sep=sep, engine="c",
        low_memory=False, encoding=enc
    )
    raw = raw.dropna(axis=1, how="all")
    raw.replace("#NOM?", np.nan, inplace=True)

    # Find the header row (first row with more than 1 non-null cell)
    header_idx = next(
        i for i, row in raw.iterrows() if row.notna().sum() > 1
    )
    columns  = raw.iloc[header_idx].astype(str).str.strip().str.lower()
    type_row = raw.iloc[header_idx + 1].astype(str).str.lower().str.strip()
    type_row.index = columns

    df = raw.iloc[header_idx + 2:].copy()
    df.columns = columns
    df.reset_index(drop=True, inplace=True)
    df.replace("#NOM?", np.nan, inplace=True)

    # Identify typed data columns
    typed_cols = [c for c in columns if type_row[c] in VALID_TYPES]
    if not typed_cols:
        raise ValueError(f"{path}: no typed column found — check the header rows.")

    # Identify the patient identifier column
    usubjid_col = next((c for c in columns if c.startswith("usubjid")), None)
    if usubjid_col is None:
        raise ValueError(f"{path}: no usubjid column found.")

    if usubjid_col != "usubjid":
        df       = df.rename(columns={usubjid_col: "usubjid"})
        type_row = type_row.rename(index={usubjid_col: "usubjid"})

    # Keep only usubjid + typed columns
    keep = ["usubjid"] + [c for c in typed_cols if c in df.columns and c != "usubjid"]
    df       = df[keep]
    type_row = type_row.reindex(keep)

    # Drop columns with too many missing values
    data_cols = [c for c in df.columns if c != "usubjid"]
    drop = []
    for col in data_cols:
        s    = df[col]
        miss = s.isna() | s.eq(-1) | s.astype(str).eq("-1")
        if miss.mean() > MISSING_THRESHOLD:
            drop.append(col)
    if drop:
        df       = df.drop(columns=drop)
        type_row = type_row.drop(index=drop, errors="ignore")

    n_kept = len([c for c in df.columns if c != "usubjid"])
    print(f"{len(df)} patients, {n_kept} columns kept ({len(drop)} dropped for missingness)")

    return df, type_row


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------


def filter_dominant(df, cols, threshold=DOMINANCE_THRESH):
    kept, removed = [], {}
    for col in cols:
        if col not in df.columns:
            continue
        s    = df[col]
        mask = s.notna() & ~s.eq(-1) & ~s.astype(str).eq("-1")
        if not mask.any():
            kept.append(col)
            continue
        vc = s[mask].value_counts(normalize=True)
        if vc.iloc[0] > threshold:
            removed[col] = f"{vc.iloc[0]:.1%} {vc.index[0]}"
        else:
            kept.append(col)
    if removed:
        print(f"  Removed {len(removed)} dominant columns: "
              + ", ".join(f"{c}({v})" for c, v in list(removed.items())[:5]))
    return kept


def encode_categorical(df, cols):
    X, cards, legends = [], [], {}
    for col in cols:
        s    = df[col]
        mask = s.notna() & ~s.eq(-1) & ~s.astype(str).eq("-1")
        enc  = np.full(len(df), -1, dtype=np.int64)
        if mask.any():
            codes, uniques = pd.factorize(s[mask].astype(str), sort=True)
            enc[mask.values] = codes
            cards.append(len(uniques))
            legends[col] = list(uniques)
        else:
            cards.append(0)
            legends[col] = []
        X.append(enc)
    arr = np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64)
    return arr, cards, legends


def encode_ordinal(df, cols):
    X, cards, legends = [], [], {}
    for col in cols:
        s    = df[col]
        mask = s.notna() & ~s.eq(-1) & ~s.astype(str).eq("-1")
        enc  = np.full(len(df), -1, dtype=np.int64)
        if mask.any():
            vals = s[mask]
            num  = pd.to_numeric(vals, errors="coerce")
            if num.notna().all():
                uniques = np.sort(num.unique())
                mapping = {v: i for i, v in enumerate(uniques)}
                enc[mask.values] = num.map(mapping).astype(np.int64)
            else:
                uniques = np.sort(vals.astype(str).unique())
                mapping = {v: i for i, v in enumerate(uniques)}
                enc[mask.values] = vals.astype(str).map(mapping).astype(np.int64)
            cards.append(len(uniques))
            legends[col] = list(uniques)
        else:
            cards.append(0)
            legends[col] = []
        X.append(enc)
    arr = np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64)
    return arr, cards, legends


def encode_time_cyclic(t):
    try:
        h, m = map(int, str(t).split(":"))
        minutes = h * 60 + m
        return np.sin(2 * np.pi * minutes / 1440), np.cos(2 * np.pi * minutes / 1440)
    except Exception:
        return np.nan, np.nan


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

print("=" * 60)
print(f"Reading {INPUT_CSV}")
print("=" * 60)

df_merged, metadata = read_single_table(INPUT_CSV)
df_merged = df_merged.sort_values(
    "usubjid", key=lambda x: pd.to_numeric(x, errors="coerce")
).reset_index(drop=True)

print(f"\n{df_merged.shape[0]} patients, {df_merged.shape[1] - 1} variables")

continuous_cols = metadata[metadata == "continue"].index.tolist()
cat_cols        = metadata[metadata == "cat"].index.tolist()
ord_cols        = metadata[metadata == "ord"].index.tolist()
time_cols       = metadata[metadata == "heure"].index.tolist()

print(f"Column types: {len(continuous_cols)} continuous, "
      f"{len(cat_cols)} cat, {len(ord_cols)} ord, {len(time_cols)} heure")

# ------------------------------------------------------------------
# Continuous: clip + QuantileTransformer
# ------------------------------------------------------------------
for col in continuous_cols:
    df_merged[col] = pd.to_numeric(
        df_merged[col].astype(str).str.replace("<", "", regex=False),
        errors="coerce",
    )

X_num_raw = df_merged[continuous_cols].to_numpy(dtype=np.float32)
for i in range(X_num_raw.shape[1]):
    col = X_num_raw[:, i]
    valid = ~np.isnan(col)
    if valid.sum() > 0:
        X_num_raw[:, i] = np.clip(col, np.nanpercentile(col, 2),
                                       np.nanpercentile(col, 98))

# Time columns → sin/cos
time_features, time_names = [], []
for col in time_cols:
    encoded = df_merged[col].apply(encode_time_cyclic)
    time_features.append([v[0] for v in encoded])
    time_features.append([v[1] for v in encoded])
    time_names += [f"{col}_sin", f"{col}_cos"]

X_num = X_num_raw.copy()
if time_features:
    X_time = np.stack(time_features, axis=1).astype(np.float32)
    X_num  = np.concatenate([X_num, X_time], axis=1)
    num_cols = continuous_cols + time_names
else:
    num_cols = continuous_cols

quantile_transformers = {}
for i in range(X_num.shape[1]):
    col  = X_num[:, i]
    mask = ~np.isnan(col)
    if mask.sum() > 0:
        qt = QuantileTransformer(
            n_quantiles=min(1000, int(mask.sum())),
            output_distribution="normal",
            random_state=42,
        )
        col[mask] = qt.fit_transform(col[mask].reshape(-1, 1)).flatten()
        quantile_transformers[num_cols[i]] = qt
    X_num[:, i] = col

with open(OUTPUT_QT, "wb") as f:
    pickle.dump(quantile_transformers, f)

# ------------------------------------------------------------------
# Cat / Ord: dominance filter then encode
# ------------------------------------------------------------------
print("\nFiltering dominant categories (>98%)...")
cat_cols_f = filter_dominant(df_merged, cat_cols)
ord_cols_f = filter_dominant(df_merged, ord_cols)

removed = (set(cat_cols) - set(cat_cols_f)) | (set(ord_cols) - set(ord_cols_f))
if removed:
    metadata = metadata.drop(list(removed), errors="ignore")

X_cat, cat_cards, cat_legends = encode_categorical(df_merged, cat_cols_f)
X_ord, ord_cards, ord_legends = encode_ordinal(df_merged, ord_cols_f)

# ------------------------------------------------------------------
# Assemble and save
# ------------------------------------------------------------------
df_ids = df_merged[["usubjid"]].copy()
df_processed = pd.concat(
    [
        df_ids,
        pd.DataFrame(X_num, columns=num_cols),
        pd.DataFrame(X_cat, columns=cat_cols_f),
        pd.DataFrame(X_ord, columns=ord_cols_f),
    ],
    axis=1,
)

meta_row = metadata.reindex(df_processed.columns).fillna("").to_frame().T
for col in time_names:
    meta_row[col] = "continue"

df_export = pd.concat([meta_row, df_processed], ignore_index=True)
df_export.to_csv(OUTPUT_CSV, index=False, quoting=csv.QUOTE_MINIMAL,
                 encoding="utf-8-sig")

print(f"\nDataset saved to {OUTPUT_CSV}")
print(f"  {df_processed.shape[0]} patients × {df_processed.shape[1] - 1} variables")

# ------------------------------------------------------------------
# Export JSON legend (code -> original category value, per cat/ord column)
# ------------------------------------------------------------------


def _build_categorical_struct(legends):
    struct = {}
    for col, cats in legends.items():
        code_to_value = {str(i): str(v) for i, v in enumerate(cats)}
        value_to_code = {str(v): i for i, v in enumerate(cats)}
        struct[col] = {
            "cardinality": len(cats),
            # -1 is the missing-value sentinel used throughout the encoded CSV,
            # not one of the fitted categories below.
            "missing_code": -1,
            "code_to_value": code_to_value,
            "value_to_code": value_to_code,
        }
    return struct


categorical_struct = _build_categorical_struct(cat_legends)
categorical_struct.update(_build_categorical_struct(ord_legends))

meta = {
    "continuous_cols": continuous_cols,
    "ordinal_cols": ord_cols_f,
    "cat_cols": cat_cols_f,
    "heure_cols": time_cols,
    "categorical": categorical_struct,
}
with open(OUTPUT_META, "w") as f:
    json.dump(meta, f, indent=4, ensure_ascii=False)

print(f"Metadata legend saved to {OUTPUT_META}")
