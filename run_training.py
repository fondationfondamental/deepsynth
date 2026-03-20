import csv
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from functools import reduce

from scripts.vae_tabular import train_vae


# LECTURE DES FICHIERS CSV + METADATA 

def read_dataset_with_metadata(path, rename_dict):
    # Lecture brute
    raw = pd.read_csv(path, header=None, sep=",", low_memory=False, encoding="utf-8-sig")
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

    return df, metadata


# CHARGEMENT DE TOUS LES DATASETS

datasets = [
    ("data/Training_VAE/BP_patient_vae.csv",            {"usubjid_patients": "usubjid"}),
    ("data/Training_VAE/BP_antecedents_vae.csv",        {"usubjid_antecedents": "usubjid", "visitnum_antecedents": "visitnum"}),
    ("data/Training_VAE/BP_traitements_vae.csv",        {"usubjid_traitements": "usubjid", "visitnum_traitements": "visitnum"}),
    ("data/Training_VAE/BP_constantes_vae.csv",         {"usubjid_constantes_et_ecg": "usubjid", "visitnum_constantes_et_ecg": "visitnum"}),
    ("data/Training_VAE/BP_hetero_vae.csv",             {"usubjid_heteroquestionnaires": "usubjid", "visitnum_heteroquestionnaires": "visitnum"}),
    ("data/Training_VAE/BP_neuro_vae.csv",              {"usubjid_neuropsychologie": "usubjid", "visitnum_neuropsychologie": "visitnum"}),
    ("data/Training_VAE/BP_perinatalite_vae.csv",       {"usubjid_perinatalite": "usubjid", "visitnum_perinatalite": "visitnum"}),
    ("data/Training_VAE/BP_social_vae.csv",             {"usubjid_social": "usubjid", "visitnum_social": "visitnum"}),
    ("data/Training_VAE/BP_evalmedicale_vae.csv",       {"usubjid_evaluation_medicale": "usubjid", "visitnum_evaluation_medicale": "visitnum"}),
    ("data/Training_VAE/BP_soins_suivi_vae.csv",        {"usubjid_soin_suivi_hosp_arret_travail": "usubjid", "visitnum_soin_suivi_hosp_arret_travail": "visitnum"}),
    ("data/Training_VAE/BP_substances_vae.csv",         {"usubjid_substances_comorbidites": "usubjid", "visitnum_substances_comorbidites": "visitnum"}),
    ("data/Training_VAE/BP_suicide_vae.csv",            {"usubjid_suicide": "usubjid", "visitnum_suicide": "visitnum"}),
    ("data/Training_VAE/BP_autoquestionnaires_vae.csv", {"usubjid_autoquestionnaires": "usubjid", "visitnum_autoquestionnaires": "visitnum"}),
    ("data/Training_VAE/BP_biologique_vae.csv",         {"usubjid_bilan_biologique": "usubjid", "visitnum_bilan_biologique": "visitnum"}),
]

dfs, metas = [], []
for path, rename in datasets:
    df, meta = read_dataset_with_metadata(path, rename)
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

# Standardisation
scaler = StandardScaler()
X_num = scaler.fit_transform(df_merged[continuous_cols].to_numpy(dtype=np.float32))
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
        le = LabelEncoder()
        mask = df[col].notna()
        encoded = np.full(len(df), np.nan)
        encoded[mask] = le.fit_transform(df.loc[mask, col])
        X.append(encoded)
        cardinalities.append(len(le.classes_))
    return np.stack(X, axis=1) if X else np.empty((len(df), 0)), cardinalities


X_cat, cat_cardinalities = encode_categorical(df_merged, cat_cols)
X_ord, ord_cardinalities = encode_categorical(df_merged, ord_cols)


# ASSEMBLAGE FINAL

df_ids = df_merged[["usubjid"]].copy()

df_processed = pd.concat([
    df_ids,
    pd.DataFrame(X_num, columns=num_cols),
    pd.DataFrame(X_cat, columns=cat_cols),
    pd.DataFrame(X_ord, columns=ord_cols),
], axis=1)

meta_row = metadata.reindex(df_processed.columns).fillna("").to_frame().T
df_export = pd.concat([meta_row, df_processed], ignore_index=True)

df_export.to_csv("data/AllSZ_processed.csv", index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")



#model = train_vae(
#     X_num=X_num,
#     X_cat=X_cat,
#     X_ord=X_ord,
#     X_time=X_time,
#     cat_cardinalities=cat_cardinalities,
#     ord_cardinalities=ord_cardinalities
#)

#from scripts.vae_tabular import encode_dataset_and_save

#encode_dataset_and_save(
#    model=model,
#    X_num=X_num,
#    X_cat=X_cat,
#    X_ord=X_ord,
#    X_time=X_time,
#    cat_cardinalities=cat_cardinalities,
#    ord_cardinalities=ord_cardinalities,
#    out_file="data/AllSZ_latents.npy"
#)

