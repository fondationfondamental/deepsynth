"""scripts/preprocessing/test_dataset.py

Intent:
    Build some datasets in order to test our models.
"""

import csv
from functools import reduce
import numpy as np
import pandas as pd


def read_dataset_with_metadata(
    path, rename_dict, keep_cols=None, missing_threshold=None
):
    """
    Read a .csv file and return a DataFrame with metadata.

    Args:
        path (str): Path to the .csv file.
        rename_dict (dict): Dictionary to rename columns.
        keep_cols (list): List of columns to keep.
        missing_threshold (float): Threshold for missing values.

    Returns:
        pd.DataFrame: DataFrame with metadata.
    """
    raw = pd.read_csv(
        path, header=None, sep=",", engine="c", low_memory=False, encoding="utf-8-sig"
    )
    raw = raw.dropna(axis=1, how="all")
    raw.replace("#NOM?", np.nan, inplace=True)
    header_row = next(i for i, row in raw.iterrows() if row.notna().sum() > 1)

    columns = raw.iloc[header_row].astype(str).str.strip()
    metadata = raw.iloc[header_row + 1].astype(str).str.lower().str.strip()
    metadata.index = columns

    df = raw.iloc[header_row + 2 :].copy()
    df.columns = columns
    df.reset_index(drop=True, inplace=True)
    df.columns = df.columns.str.lower().str.strip()

    rename_dict = {k.strip().lower(): v for k, v in rename_dict.items()}
    df = df.rename(columns=rename_dict)
    metadata = metadata.rename(index=rename_dict)

    df.replace("#NOM?", np.nan, inplace=True)

    if keep_cols:
        keep_cols = [c.lower().strip() for c in keep_cols]
        merge_keys = [c for c in ["usubjid", "visitnum"] if c in df.columns]
        cols = merge_keys + [c for c in keep_cols if c in df.columns]
        df = df.loc[:, cols]
        metadata = metadata.reindex(cols)

    if missing_threshold is not None:
        merge_keys = [c for c in ["usubjid", "visitnum"] if c in df.columns]
        data_cols = [c for c in df.columns if c not in merge_keys]
        drop_cols = []
        for col in data_cols:
            series = df[col]
            missing_mask = series.isna()
            missing_mask |= series.eq(-1)
            missing_mask |= series.astype(str).eq("-1")
            if missing_mask.mean() > missing_threshold:
                drop_cols.append(col)
        if drop_cols:
            df = df.drop(columns=drop_cols)
            metadata = metadata.drop(index=drop_cols, errors="ignore")

    return df, metadata


# First testing dataset

# mathys_cols = [f"mathys{str(i).zfill(2)}" for i in range(1, 28)]
# bdhi_cols = [f"bdhi{str(i).zfill(2)}" for i in range(1, 75)]

# datasets = [
#    (
#        "data/Training_VAE/BP_social_vae.csv",
#        {"usubjid_social": "usubjid", "visitnum_social": "visitnum"},
#        None,
#        0.8,
#    ),
#    (
#        "data/Training_VAE/BP_autoquestionnaires_vae.csv",
#        {"usubjid_autoquestionnaires": "usubjid", "visitnum_autoquestionnaires": "visitnum"},
#        mathys_cols,
#        0.6,
#    ),
#    (
#        "data/Training_VAE/BP_autoquestionnaires_vae.csv",
#        {"usubjid_autoquestionnaires": "usubjid", "visitnum_autoquestionnaires": "visitnum"},
#        bdhi_cols,
#       0.8,
#    ),
# ]

psqi_cols = [
    "psqi01",
    "psqi02",
    "psqi03",
    "psqi04",
    "psqi05a",
    "psqi05b",
    "psqi05c",
    "psqi05d",
    "psqi05e",
    "psqi05f",
    "psqi05g",
    "psqi05h",
    "psqi05i",
    "psqi05j",
    "psqi06",
    "psqi07",
    "psqi08",
    "psqi09",
]
eq5d_cols = [f"eq5d02{str(i).zfill(2)}" for i in range(1, 7)]
stai_cols = [f"staya{str(i).zfill(2)}" for i in range(1, 22)]
altman_cols = [f"altman{str(i).zfill(2)}" for i in range(1, 6)]
qidsr_cols = [f"qidsr{str(i).zfill(3)}" for i in range(101, 117)]
asrs_cols = [f"asrs{str(i).zfill(2)}" for i in range(1, 19)]
isf_cols = [
    "isf01",
    *[f"isf01{chr(i)}" for i in range(ord("a"), ord("a") + 5)],  # isf01a → isf01e
    "isf05a",
    "isf07",
    "isf08",
    "isf08a",
    "isf09",
    "isf09a",
]
css_cols = [f"css01{str(i).zfill(2)}" for i in range(1, 13)]
medical_cols = [
    "cetrempremier_episode",
    "agedebutpremier_episode",
    "ppartpremier_episode",
    "cyclopremier_episode",
    "mhoccur_edm_lt",
    "evnum_edm_lt",
    "mhoccur_edm_psy_lt",
    "evnum_edm_psy_lt",
    "mhoccur_ehman_lt",
    "evnum_ehman_lt",
    "mhoccur_epman_lt",
    "evnum_epman_lt",
    "mhoccur_epman_psy_lt",
    "evnum_epman_psy_lt",
    "mhoccur_epmixt_lt",
    "evnum_epmixt_psy_lt",
    "mhoccur_epind_lt",
    "evnum_epind_lt",
    "cyclerap",
    "remisc",
    "saison",
    "agetrt",
]
comorb_cols = [
    "rad_tb_anx",
    "ceoccurtroubpanago",
    "agedebuttroubpanago",
    "occurtroubpanago",
    "ceoccurtroubpansago",
    "agedebutagostroubpan",
    "occuragostroubpan",
    "ceoccuragostroubpan",
    "agedebutphobiesoc",
    "occurphobiesoc",
    "ceoccurphobiesoc",
    "ceoccurphobie_sp_cifi",
    "agedebutphobie_sp_cifi",
    "occurphobie_sp_cifi",
    "ceoccurtoc",
    "agedebuttoc",
    "occurtoc",
    "ceoccurspt",
    "agedebutspt",
    "occurspt",
    "ceoccuranxietegeneral",
    "agedebutanxietegeneral",
    "occuranxietegeneral",
    "cedecodtroubanxaffmed",
    "agedebuttroubanxaffmed",
    "occurtroubanxaffmed",
    "cedecodtroubanxindsub",
    "agedebuttroubanxindsub",
    "occurtroubanxindsub",
    "agedebuttroubanxnonspe",
    "occurtroubanxnonspe",
]
madrs_cols = [f"madrs{str(i).zfill(2)}" for i in range(1, 11)]
ymrs_cols = [f"ymrs{str(i).zfill(2)}" for i in range(1, 12)]

datasets = [
    (
        "data/Training_VAE/BP_social_vae.csv",
        {"usubjid_social": "usubjid", "visitnum_social": "visitnum"},
        None,
        0.8,
    ),
    (
        "data/Training_VAE/BP_biologique_vae.csv",
        {
            "usubjid_bilan_biologique": "usubjid",
            "visitnum_bilan_biologique": "visitnum",
        },
        None,
        0.8,
    ),
    (
        "data/Training_VAE/BP_autoquestionnaires_vae.csv",
        {
            "usubjid_autoquestionnaires": "usubjid",
            "visitnum_autoquestionnaires": "visitnum",
        },
        psqi_cols + eq5d_cols + stai_cols + altman_cols + qidsr_cols + asrs_cols,
        0.8,
    ),
    (
        "data/Training_VAE/BP_evalmedicale_vae.csv",
        {
            "usubjid_evaluation_medicale": "usubjid",
            "visitnum_evaluation_medicale": "visitnum",
        },
        medical_cols,
        0.8,
    ),
    (
        "data/Training_VAE/BP_substances_vae.csv",
        {
            "usubjid_substances_comorbidites": "usubjid",
            "visitnum_substances_comorbidites": "visitnum",
        },
        comorb_cols,
        0.8,
    ),
    (
        "data/Training_VAE/BP_hetero_vae.csv",
        {
            "usubjid_heteroquestionnaires": "usubjid",
            "visitnum_heteroquestionnaires": "visitnum",
        },
        madrs_cols + ymrs_cols,
        0.8,
    ),
]


dfs, metas = [], []
for path, rename, keep_cols, missing_threshold in datasets:
    df, meta = read_dataset_with_metadata(path, rename, keep_cols, missing_threshold)
    dfs.append(df)
    metas.append(meta)
    print()


def smart_merge(left, right):
    """Merge each dataframe on usubjid and visitnum if available"""
    merge_keys = ["usubjid"]
    if "visitnum" in left.columns and "visitnum" in right.columns:
        merge_keys.append("visitnum")
    return pd.merge(left, right, on=merge_keys, how="outer")


df_merged = reduce(smart_merge, dfs)

# Remove duplicated columns
df_merged = df_merged.loc[:, ~df_merged.columns.duplicated()]

# Keep only V0
if "visitnum" in df_merged.columns:
    df_merged = df_merged.sort_values(["usubjid", "visitnum"]).drop_duplicates(
        subset="usubjid", keep="first"
    )

df_merged = df_merged.sort_values(
    "usubjid", key=lambda x: pd.to_numeric(x, errors="coerce")
).reset_index(drop=True)


# Get column types (metadata)
metadata = pd.concat(metas)
metadata = metadata[~metadata.index.duplicated(keep="first")]
metadata = metadata.reindex(df_merged.columns)

continuous_cols = metadata[metadata == "continue"].index.tolist()
cat_cols = metadata[metadata == "cat"].index.tolist()
ord_cols = metadata[metadata == "ord"].index.tolist()
time_cols = metadata[metadata == "heure"].index.tolist()


# Continuous variables processing
for col in continuous_cols:
    df_merged[col] = pd.to_numeric(
        df_merged[col].astype(str).str.replace("<", "", regex=False), errors="coerce"
    )
X_num_raw = df_merged[continuous_cols].to_numpy(dtype=np.float32)
for i in range(X_num_raw.shape[1]):
    col_data = X_num_raw[:, i]
    valid_mask = ~np.isnan(col_data)
    if valid_mask.sum() > 0:
        q98 = np.nanpercentile(col_data, 98)
        q2 = np.nanpercentile(col_data, 2)
        X_num_raw[:, i] = np.clip(col_data, q2, q98)

non_missing = ~np.isnan(X_num_raw)
count = non_missing.sum(axis=0)
sum_vals = np.nansum(X_num_raw, axis=0)
num_mean = sum_vals / np.where(count == 0, 1.0, count)

sq_diff = np.where(non_missing, (X_num_raw - num_mean) ** 2, 0.0)
var = sq_diff.sum(axis=0) / np.where(count == 0, 1.0, count)
num_std = np.sqrt(var)
num_mean = np.where(count == 0, 0.0, num_mean)
num_std = np.where((count == 0) | (num_std == 0), 1.0, num_std)
X_num = (X_num_raw - num_mean) / num_std
num_cols = continuous_cols.copy()


# Encode time HH:MM to sin/cos (cyclical representation on 24h)
def encode_time_cyclic(t):
    try:
        h, m = map(int, str(t).split(":"))
        minutes = h * 60 + m
        return np.sin(2 * np.pi * minutes / 1440), np.cos(2 * np.pi * minutes / 1440)
    except:
        return np.nan, np.nan


time_features, time_feature_names = [], []
for col in time_cols:
    encoded = df_merged[col].apply(encode_time_cyclic)
    time_features.append([v[0] for v in encoded])
    time_features.append([v[1] for v in encoded])
    time_feature_names += [f"{col}_sin", f"{col}_cos"]

if time_features:
    X_time = np.stack(time_features, axis=1).astype(np.float32)
    X_num = np.concatenate([X_num, X_time], axis=1)
    num_cols += time_feature_names


def filter_dominant_categories(df, cols, threshold=0.9):
    """
    Filter categorical columns where one category represents more than 90% of the data.

    Args:
        df (pd.DataFrame): DataFrame to analyze
        cols (list): List of categorical columns to check
        threshold (float): Dominance threshold (default: 0.9 = 90%)
    """
    cols_filtered = []
    removed_info = {}

    for col in cols:
        if col not in df.columns:
            continue
        series = df[col]
        mask = series.notna() & (series != -1) & (series.astype(str) != "-1")

        if not mask.any():
            cols_filtered.append(col)
            continue

        valid_values = series.loc[mask]
        value_counts = valid_values.value_counts(normalize=True)

        if value_counts.iloc[0] > threshold:
            dominant_value = value_counts.index[0]
            dominant_pct = value_counts.iloc[0]
            removed_info[col] = {
                "dominant_value": dominant_value,
                "percentage": dominant_pct,
                "total_valid": len(valid_values),
                "unique_values": len(value_counts),
            }
            print(f"Category removed: {col}")
            print(f"Dominant value: {dominant_value} ({dominant_pct:.1%})")
            print(f"Unique values: {len(value_counts)}")
        else:
            cols_filtered.append(col)

    if removed_info:
        print(
            f"\nSummary: {len(removed_info)} columns removed for dominance >{threshold:.0%}"
        )
        print(f"Columns kept: {len(cols_filtered)}/{len(cols)}")
    else:
        print(f"No columns removed (no category >{threshold:.0%})")

    return cols_filtered, removed_info


def encode_categorical(df, cols):
    """
    Encode categorical columns to integers.

    Args:
        df (pd.DataFrame): DataFrame to encode
        cols (list): List of categorical columns to encode

    Returns:
        tuple[np.ndarray, list]: Encoded array and cardinalities
    """
    X, cardinalities = [], []
    for col in cols:
        series = df[col]
        mask = series.notna()
        mask &= ~((series == -1) | (series.astype(str) == "-1"))
        encoded = np.full(len(df), -1, dtype=np.int64)
        if mask.any():
            values = series.loc[mask].astype(str)
            codes, uniques = pd.factorize(values, sort=True)
            encoded[mask.values] = codes.astype(np.int64)
            cardinalities.append(len(uniques))
        else:
            cardinalities.append(0)
        X.append(encoded)
    return (
        np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64)
    ), cardinalities


def encode_ordinal(df, cols):
    """
    Encode ordinal columns to integers.

    Args:
        df (pd.DataFrame): DataFrame to encode
        cols (list): List of ordinal columns to encode

    Returns:
        tuple[np.ndarray, list]: Encoded array and cardinalities
    """
    X, cardinalities = [], []
    for col in cols:
        series = df[col]
        mask = series.notna()
        mask &= ~((series == -1) | (series.astype(str) == "-1"))
        encoded = np.full(len(df), -1, dtype=np.int64)
        if mask.any():
            values = series.loc[mask]
            numeric_values = pd.to_numeric(values, errors="coerce")
            if numeric_values.notna().all():
                uniques = np.sort(numeric_values.unique())
                mapping = {v: i for i, v in enumerate(uniques)}
                encoded[mask.values] = numeric_values.map(mapping).astype(np.int64)
            else:
                uniques = np.sort(values.astype(str).unique())
                mapping = {v: i for i, v in enumerate(uniques)}
                encoded[mask.values] = values.astype(str).map(mapping).astype(np.int64)
            cardinalities.append(len(uniques))
        else:
            cardinalities.append(0)
        X.append(encoded)
    return (
        np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64)
    ), cardinalities


print("\n Filtering dominant categories (>90%)...")
print(f"Categorical columns before filtering: {len(cat_cols)}")
cat_cols_filtered, cat_removed_info = filter_dominant_categories(
    df_merged, cat_cols, threshold=0.9
)

print(f"\nFiltering dominant ordinals (>90%)...")
print(f"Ordinal columns before filtering: {len(ord_cols)}")
ord_cols_filtered, ord_removed_info = filter_dominant_categories(
    df_merged, ord_cols, threshold=0.9
)

all_removed_cols = list(cat_removed_info.keys()) + list(ord_removed_info.keys())
if all_removed_cols:
    print(f"\nUpdating metadata for {len(all_removed_cols)} removed columns")
    metadata = metadata.drop(all_removed_cols, errors="ignore")

X_cat, cat_cardinalities = encode_categorical(df_merged, cat_cols_filtered)
X_ord, ord_cardinalities = encode_ordinal(df_merged, ord_cols_filtered)


df_ids = df_merged[["usubjid"]].copy()
df_processed = pd.concat(
    [
        df_ids,
        pd.DataFrame(X_num, columns=num_cols),
        pd.DataFrame(X_cat, columns=cat_cols_filtered),
        pd.DataFrame(X_ord, columns=ord_cols_filtered),
    ],
    axis=1,
)
meta_row = metadata.reindex(df_processed.columns).fillna("").to_frame().T

for col in time_feature_names:
    meta_row[col] = "continue"
df_export = pd.concat([meta_row, df_processed], ignore_index=True)

df_export.to_csv(
    "data/AllSZ_processed_test2.csv",
    index=False,
    quoting=csv.QUOTE_MINIMAL,
    encoding="utf-8-sig",
)
print("Dataset saved to data/AllSZ_processed_test2.csv")
