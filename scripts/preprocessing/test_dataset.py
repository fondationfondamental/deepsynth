import csv
from functools import reduce

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler

try:
    from scripts.vae.phased_search import evaluate_model
    from scripts.vae.vae_tabular import encode_dataset_and_save, train_vae
except ImportError:
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from vae.phased_search import evaluate_model
    from vae.vae_tabular import encode_dataset_and_save, train_vae


# LECTURE DES FICHIERS CSV + METADATA 

def read_dataset_with_metadata(path, rename_dict, keep_cols=None, missing_threshold=None):
    # Lecture brute
    raw = pd.read_csv(path, header=None, sep=",", engine="c", low_memory=False, encoding="utf-8-sig")
    raw = raw.dropna(axis=1, how="all")
    raw.replace("#NOM?", np.nan, inplace=True)

    # Détection automatique de la ligne d'en-tête
    header_row = next(i for i, row in raw.iterrows() if row.notna().sum() > 1)

    # Extraction des colonnes + metadata
    columns = raw.iloc[header_row].astype(str).str.strip()
    metadata = raw.iloc[header_row + 1].astype(str).str.lower().str.strip()
    metadata.index = columns

    # Données utiles
    df = raw.iloc[header_row + 2:].copy()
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


# CHARGEMENT DE TOUS LES DATASETS

mathys_cols = [f"mathys{str(i).zfill(2)}" for i in range(1, 28)]
bdhi_cols = [f"bdhi{str(i).zfill(2)}" for i in range(1, 75)]

datasets = [
    (
        "data/Training_VAE/BP_social_vae.csv",
        {"usubjid_social": "usubjid", "visitnum_social": "visitnum"},
        None,
        0.8,
    ),
    (
        "data/Training_VAE/BP_autoquestionnaires_vae.csv",
        {"usubjid_autoquestionnaires": "usubjid", "visitnum_autoquestionnaires": "visitnum"},
        mathys_cols,
        0.6,
    ),
    (
        "data/Training_VAE/BP_autoquestionnaires_vae.csv",
        {"usubjid_autoquestionnaires": "usubjid", "visitnum_autoquestionnaires": "visitnum"},
        bdhi_cols,
        0.8,
    ),
]

dfs, metas = [], []
for path, rename, keep_cols, missing_threshold in datasets:
    df, meta = read_dataset_with_metadata(path, rename, keep_cols, missing_threshold)
    dfs.append(df)
    metas.append(meta)


# Fusionne DataFrames sur usubjid (+ visitnum si dispo)
def smart_merge(left, right):
    merge_keys = ["usubjid"]
    if "visitnum" in left.columns and "visitnum" in right.columns:
        merge_keys.append("visitnum")
    return pd.merge(left, right, on=merge_keys, how="outer")


df_merged = reduce(smart_merge, dfs)

# Suppression des colonnes dupliquées
df_merged = df_merged.loc[:, ~df_merged.columns.duplicated()]

# Garder uniquement V0
if "visitnum" in df_merged.columns:
    df_merged = (
        df_merged
        .sort_values(["usubjid", "visitnum"])
        .drop_duplicates(subset="usubjid", keep="first")
    )

# Tri croissant par usubjid
df_merged = df_merged.sort_values(
    "usubjid", key=lambda x: pd.to_numeric(x, errors="coerce")
).reset_index(drop=True)


# RÉCUPÉRATION TYPES DE COLONNES (METADATA)
metadata = pd.concat(metas)
metadata = metadata[~metadata.index.duplicated(keep="first")]
metadata = metadata.reindex(df_merged.columns)

continuous_cols = metadata[metadata == "continue"].index.tolist()
cat_cols        = metadata[metadata == "cat"].index.tolist()
ord_cols        = metadata[metadata == "ord"].index.tolist()
time_cols       = metadata[metadata == "heure"].index.tolist()


# ENCODAGE DES VARIABLES CONTINUES

for col in continuous_cols:
    df_merged[col] = pd.to_numeric(
        df_merged[col].astype(str).str.replace("<", "", regex=False),
        errors="coerce"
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

# Encode une heure HH:MM en sin/cos (représentation cyclique sur 24h)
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


def encode_categorical(df, cols):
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
    return np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64), cardinalities


def encode_ordinal(df, cols):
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
    return np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64), cardinalities


X_cat, cat_cardinalities = encode_categorical(df_merged, cat_cols)
X_ord, ord_cardinalities = encode_ordinal(df_merged, ord_cols)

# ASSEMBLAGE FINAL

df_ids = df_merged[["usubjid"]].copy()

df_processed = pd.concat([
    df_ids,
    pd.DataFrame(X_num, columns=num_cols),
    pd.DataFrame(X_cat, columns=cat_cols),
    pd.DataFrame(X_ord, columns=ord_cols),
], axis=1)

meta_row = metadata.reindex(df_processed.columns).fillna("").to_frame().T

for col in time_feature_names:
    meta_row[col] = "continue"

df_export = pd.concat([meta_row, df_processed], ignore_index=True)

df_export.to_csv("data/AllSZ_processed_test.csv", index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")
print("Dataset saved to data/AllSZ_processed_test.csv")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


best_cfg = dict(
    batch_size=256,
    epochs=60,
    z_dim=64,
    beta_init=0.1,
    beta_min=0.0,
    beta_max=0.5,
    target_kld=3.0,
    Kp=0.05,
    Ki=0.002,
    emb_dim=3,
    hidden_dim=128,
    nhead=8,
)

metrics_rows = []
for run_idx in range(5):
    seed = 42 + run_idx
    set_seed(seed)
    model = train_vae(
        X_num=X_num,
        X_cat=X_cat,
        X_ord=X_ord,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        out_prefix=f"vae_run{run_idx + 1}",
        batch_size=best_cfg["batch_size"],
        epochs=best_cfg["epochs"],
        z_dim=best_cfg["z_dim"],
        beta_init=best_cfg["beta_init"],
        beta_min=best_cfg["beta_min"],
        beta_max=best_cfg["beta_max"],
        target_kld=best_cfg["target_kld"],
        Kp=best_cfg["Kp"],
        Ki=best_cfg["Ki"],
        hidden_dim=best_cfg["hidden_dim"],
        nhead=best_cfg["nhead"],
    )

    ckpt_path = f"vae_test_run{run_idx + 1}_vae.pth"
    torch.save(model.state_dict(), ckpt_path)

    out_file = f"data/AllSZ_latents_test_run{run_idx + 1}.npy"
    encode_dataset_and_save(
        model=model,
        X_num=X_num,
        X_cat=X_cat,
        X_ord=X_ord,
        out_file=out_file,
    )

    metrics = evaluate_model(
        model=model,
        X_num=X_num,
        X_cat=X_cat,
        X_ord=X_ord,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        batch_size=best_cfg["batch_size"],
        target_kld=best_cfg["target_kld"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    metrics_rows.append({
        "run": run_idx + 1,
        "seed": seed,
        "latents_file": out_file,
        **best_cfg,
        **metrics,
    })

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv("data/AllSZ_run_metrics_test.csv", index=False)

