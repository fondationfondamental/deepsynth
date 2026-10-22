"""deepsynth/preprocessing/build_dataset.py

Build the processed dataset from EITHER a single merged CSV OR a folder of
per-table CSVs. Every dataset-specific setting is an argument (in the pipeline
they come from the run config); nothing about a particular dataset is hardcoded.

Input format (every CSV, both modes)
------------------------------------
  Row 0 : column names
  Row 1 : variable types  ("cat", "ord", "continue", "heure")
          Columns with no type (empty cell) are ignored. The patient-id column must
          have NO type (it is not a variable to model): a typed id stops the run.
  Row 2+: patient data

The patient-id column (name starting with --patient_id_prefix) is renamed --patient_id_name,
the name it keeps in the processed dataset and in the joins between tables.

--mode single : one CSV, already merged, one row per patient (no visit filter).
--mode tables : every *.csv of --data_dir is read. In each table the patient-id
                column is renamed --patient_id_name, and a visit-key column
                (name starting with --visit_key_prefix, renamed --visit_key_name
                for the comparison) is used to keep one visit per patient: the
                visit table (--visit_table) gives, for each patient, the visit key
                of the row where --visit_column == --visit_value. Tables are then
                inner-joined on the patient id (patients missing from any table
                are dropped). Tables without any typed column are skipped.
                Use --no_visit_filter if the tables already have one row per patient.

Output
------
  <output_csv>  Row 0 : metadata (column types), Row 1+ : encoded patient data
  <output_meta> : JSON legend (categorical/ordinal code -> original value)
  <output_qt>   : pickled dict of fitted QuantileTransformers (continuous cols)
"""

import argparse
import csv
import json
import os
import pickle
from functools import reduce

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

VALID_TYPES = {"cat", "ord", "continue", "heure"}   # the type labels of the input format


def parse_args():
    p = argparse.ArgumentParser(
        description="Build the processed dataset from a single CSV or a folder of tables."
    )
    p.add_argument("--mode", choices=["single", "tables"], required=True)
    p.add_argument("--input_csv", help="[single] merged CSV")
    p.add_argument("--data_dir", help="[tables] folder with the per-table CSVs")
    p.add_argument("--patient_id_prefix", required=True,
                   help="column-name prefix of the patient id in the input files")
    p.add_argument("--patient_id_name", required=True,
                   help="name given to the patient-id column (processed dataset, joins); no input column may have it")
    p.add_argument("--visit_table", help="[tables] visit table file name inside --data_dir")
    p.add_argument("--visit_column", help="[tables] column of the visit table to test")
    p.add_argument("--visit_value", help="[tables] value of --visit_column that selects the visit to keep")
    p.add_argument("--visit_key_prefix", help="[tables] column-name prefix of the visit key")
    p.add_argument("--visit_key_name", help="[tables] name given to the visit-key column while the visits are compared")
    p.add_argument("--no_visit_filter", action="store_true",
                   help="[tables] do not filter visits (tables must have one row per patient)")
    p.add_argument("--max_missing", type=float, required=True,
                   help="drop columns with a missing share above this (0-1)")
    p.add_argument("--max_dominance", type=float, required=True,
                   help="drop cat/ord columns where one value exceeds this share (0-1)")
    p.add_argument("--clip_lower", type=float, required=True, help="lower clipping percentile of continuous columns")
    p.add_argument("--clip_upper", type=float, required=True, help="upper clipping percentile of continuous columns")
    p.add_argument("--qt_n_quantiles", type=int, required=True, help="max n_quantiles of the QuantileTransformer")
    p.add_argument("--qt_seed", type=int, required=True, help="random_state of the QuantileTransformer")
    p.add_argument("--output_csv", required=True)
    p.add_argument("--output_meta", required=True)
    p.add_argument("--output_qt", required=True)
    a = p.parse_args()
    if a.mode == "single" and not a.input_csv:
        p.error("--mode single requires --input_csv")
    if a.mode == "tables":
        if not a.data_dir:
            p.error("--mode tables requires --data_dir")
        if not a.no_visit_filter:
            missing = [n for n in ("visit_table", "visit_column", "visit_value", "visit_key_prefix", "visit_key_name")
                       if getattr(a, n) is None]
            if missing:
                p.error("--mode tables needs " + ", ".join("--" + m for m in missing)
                        + " (or --no_visit_filter)")
    return a


args = parse_args()

MODE              = args.mode
INPUT_CSV         = args.input_csv
DATA_DIR          = args.data_dir
PATIENT_ID_PREFIX = args.patient_id_prefix
PATIENT_ID        = args.patient_id_name
USE_VISIT_FILTER  = args.mode == "tables" and not args.no_visit_filter
VISIT_KEY_PREFIX  = args.visit_key_prefix if USE_VISIT_FILTER else None
VISIT_KEY         = args.visit_key_name if USE_VISIT_FILTER else None
MISSING_THRESHOLD = args.max_missing
DOMINANCE_THRESH  = args.max_dominance
OUTPUT_CSV        = args.output_csv
OUTPUT_META       = args.output_meta
OUTPUT_QT         = args.output_qt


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


def check_id_column(path: str, columns: list, type_row: pd.Series, id_col: str) -> None:
    """The patient id is not a variable: its cell in the type row must be empty, and no other
    column may already have the name --patient_id_name."""
    if type_row[id_col] in VALID_TYPES:
        raise ValueError(
            f"{path}: the patient-id column '{id_col}' has the type '{type_row[id_col]}'. "
            "The patient id is not a variable to model: leave its cell in the type row empty."
        )
    if id_col != PATIENT_ID and PATIENT_ID in columns:
        raise ValueError(
            f"{path}: a column is already named '{PATIENT_ID}' (input.patient_id_name). "
            "Choose another patient_id_name."
        )


def read_table(path: str) -> tuple[pd.DataFrame, pd.Series] | None:
    """Read one CSV, keep only typed columns + merge keys, drop high-missing cols.

    Returns (df, metadata) or None when the table has no typed column.
    """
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
        print(f"  [SKIP] {os.path.basename(path)} — no typed column")
        return None

    # Identify the merge keys (patient id, visit key)
    id_col    = next((c for c in columns if c.startswith(PATIENT_ID_PREFIX)), None)
    visit_col = (next((c for c in columns if c.startswith(VISIT_KEY_PREFIX)), None)
                 if VISIT_KEY_PREFIX else None)

    if id_col is None:
        print(f"  [SKIP] {os.path.basename(path)} — no column starting with '{PATIENT_ID_PREFIX}'")
        return None
    check_id_column(path, list(columns), type_row, id_col)
    if visit_col and VISIT_KEY != visit_col and VISIT_KEY in list(columns):
        raise ValueError(f"{path}: a column is already named '{VISIT_KEY}' (input.visit.key_name). "
                         "Choose another key_name.")

    # Rename the merge keys to the common names
    rename = {id_col: PATIENT_ID}
    if visit_col:
        rename[visit_col] = VISIT_KEY

    df       = df.rename(columns=rename)
    type_row = type_row.rename(index=rename)

    # Keep only merge keys + typed columns
    merge_keys = [c for c in [PATIENT_ID, VISIT_KEY] if c in df.columns]
    keep = merge_keys + [c for c in typed_cols if c in df.columns]
    df       = df[keep]
    type_row = type_row.reindex(keep)

    # Drop columns with too many missing values
    data_cols = [c for c in df.columns if c not in (PATIENT_ID, VISIT_KEY)]
    drop = []
    for col in data_cols:
        s    = df[col]
        miss = s.isna() | s.eq(-1) | s.astype(str).eq("-1")
        if miss.mean() > MISSING_THRESHOLD:
            drop.append(col)
    if drop:
        df       = df.drop(columns=drop)
        type_row = type_row.drop(index=drop, errors="ignore")

    n_kept = len([c for c in df.columns if c not in (PATIENT_ID, VISIT_KEY)])
    print(f"  {os.path.basename(path)}: {n_kept} columns kept "
          f"({len(drop)} dropped for missingness)")

    return df, type_row


def read_single_table(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read the single merged CSV, keep the patient id + typed columns, drop high-missing cols."""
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
    id_col = next((c for c in columns if c.startswith(PATIENT_ID_PREFIX)), None)
    if id_col is None:
        raise ValueError(f"{path}: no column starting with '{PATIENT_ID_PREFIX}' (input.patient_id_prefix).")
    check_id_column(path, list(columns), type_row, id_col)

    if id_col != PATIENT_ID:
        df       = df.rename(columns={id_col: PATIENT_ID})
        type_row = type_row.rename(index={id_col: PATIENT_ID})

    # Keep only the patient id + typed columns
    keep = [PATIENT_ID] + [c for c in typed_cols if c in df.columns and c != PATIENT_ID]
    df       = df[keep]
    type_row = type_row.reindex(keep)

    # Drop columns with too many missing values
    data_cols = [c for c in df.columns if c != PATIENT_ID]
    drop = []
    for col in data_cols:
        s    = df[col]
        miss = s.isna() | s.eq(-1) | s.astype(str).eq("-1")
        if miss.mean() > MISSING_THRESHOLD:
            drop.append(col)
    if drop:
        df       = df.drop(columns=drop)
        type_row = type_row.drop(index=drop, errors="ignore")

    n_kept = len([c for c in df.columns if c != PATIENT_ID])
    print(f"{len(df)} patients, {n_kept} columns kept ({len(drop)} dropped for missingness)")

    return df, type_row


# ---------------------------------------------------------------------------
# Visit filter + merge
# ---------------------------------------------------------------------------


def load_allowed_visits(visites_path: str) -> dict:
    """Return {patient id: visit key} for the rows of the visit table where
    --visit_column == --visit_value."""
    enc = _detect_encoding(visites_path)
    sep = _detect_separator(visites_path)
    vis = pd.read_csv(visites_path, sep=sep, encoding=enc, low_memory=False)
    vis.columns = vis.columns.str.strip().str.lower()
    pid = next((c for c in vis.columns if c.startswith(PATIENT_ID_PREFIX)), None)
    vkey = next((c for c in vis.columns if c.startswith(VISIT_KEY_PREFIX)), None)
    if pid is None or vkey is None or args.visit_column.lower() not in vis.columns:
        raise ValueError(
            f"{visites_path}: needs a column starting with '{PATIENT_ID_PREFIX}', one starting "
            f"with '{VISIT_KEY_PREFIX}' and the column '{args.visit_column}'. Found: {list(vis.columns)}"
        )
    col = vis[args.visit_column.lower()]
    try:
        selected = pd.to_numeric(col, errors="coerce") == float(args.visit_value)
    except ValueError:
        selected = col.astype(str).str.strip() == str(args.visit_value)
    v0 = vis[selected][[pid, vkey]].rename(columns={pid: PATIENT_ID, vkey: VISIT_KEY})
    v0 = v0.drop_duplicates(PATIENT_ID)
    return dict(zip(v0[PATIENT_ID].astype(str), v0[VISIT_KEY].astype(str)))


def keep_selected_visit(df: pd.DataFrame, allowed: dict) -> pd.DataFrame:
    """Keep only the row whose visit key matches the selected visit of each patient."""
    if type(df[PATIENT_ID].iloc[0]) == str:
        df[PATIENT_ID] = df[PATIENT_ID].astype(float).astype(int)
    if VISIT_KEY not in df.columns:
            return df
    if type(df[VISIT_KEY].iloc[0]) == str:
        df[VISIT_KEY] = df[VISIT_KEY].astype(float).astype(int)
    
    df = df.copy()
    df["_allowed_vn"] = df[PATIENT_ID].astype(str).map(allowed)
    df = df[df[VISIT_KEY].astype(str) == df["_allowed_vn"]]
    df = df.drop(columns=[VISIT_KEY, "_allowed_vn"])
    return df.reset_index(drop=True)


def smart_merge(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    return pd.merge(left, right, on=PATIENT_ID, how="inner")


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
print(f"Reading {INPUT_CSV if MODE == 'single' else 'tables from ' + DATA_DIR}")
print("=" * 60)

if MODE == "single":
    df_merged, metadata = read_single_table(INPUT_CSV)
    df_merged = df_merged.sort_values(
        PATIENT_ID, key=lambda x: pd.to_numeric(x, errors="coerce")
    ).reset_index(drop=True)
    print(f"\n{df_merged.shape[0]} patients, {df_merged.shape[1] - 1} variables")
else:
    allowed_visits = None
    if USE_VISIT_FILTER:
        visites_path = os.path.join(DATA_DIR, args.visit_table)
        allowed_visits = load_allowed_visits(visites_path)
        print(f"{args.visit_column} == {args.visit_value}: {len(allowed_visits)} patients")

    dfs, metas = [], []
    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.endswith(".csv"):
            continue
        result = read_table(os.path.join(DATA_DIR, fname))
        if result is None:
            continue
        df, meta = result
        dfs.append(df)
        metas.append(meta)

    print(f"\n{len(dfs)} tables loaded")
    if not dfs:
        raise ValueError(f"No usable table (typed columns + '{PATIENT_ID_PREFIX}*' column) in {DATA_DIR}")

    if USE_VISIT_FILTER:
        dfs = [keep_selected_visit(df, allowed_visits) for df in dfs]
    else:
        for df in dfs:
            if df[PATIENT_ID].duplicated().any():
                raise ValueError("--no_visit_filter: a table has several rows per patient; "
                                 "configure the visit filter instead.")

    df_merged = reduce(smart_merge, dfs)
    df_merged = df_merged.loc[:, ~df_merged.columns.duplicated()]
    df_merged = df_merged.sort_values(
        PATIENT_ID, key=lambda x: pd.to_numeric(x, errors="coerce")
    ).reset_index(drop=True)

    print(f"\nAfter inner join: {df_merged.shape[0]} patients, "
          f"{df_merged.shape[1] - 1} variables")

    # Merge metadata (column types)
    metadata = pd.concat(metas)
    metadata = metadata[~metadata.index.duplicated(keep="first")]
    metadata = metadata.reindex(df_merged.columns)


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
        X_num_raw[:, i] = np.clip(col, np.nanpercentile(col, args.clip_lower),
                                       np.nanpercentile(col, args.clip_upper))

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
            n_quantiles=min(args.qt_n_quantiles, int(mask.sum())),
            output_distribution="normal",
            random_state=args.qt_seed,
        )
        col[mask] = qt.fit_transform(col[mask].reshape(-1, 1)).flatten()
        quantile_transformers[num_cols[i]] = qt
    X_num[:, i] = col

with open(OUTPUT_QT, "wb") as f:
    pickle.dump(quantile_transformers, f)

# ------------------------------------------------------------------
# Cat / Ord: dominance filter then encode
# ------------------------------------------------------------------
print(f"\nFiltering dominant categories (>{DOMINANCE_THRESH:.0%})...")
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
df_ids = df_merged[[PATIENT_ID]].copy()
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
