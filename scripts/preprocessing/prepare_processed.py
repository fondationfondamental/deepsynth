import argparse
import csv
from functools import reduce

import numpy as np
import pandas as pd


def read_dataset_with_metadata(path, rename_dict):
    raw = pd.read_csv(path, header=None, sep=",", low_memory=False, encoding="utf-8-sig")
    raw = raw.dropna(axis=1, how="all")
    raw.replace("#NOM?", np.nan, inplace=True)

    header_row = next(i for i, row in raw.iterrows() if row.notna().sum() > 1)
    columns = raw.iloc[header_row].astype(str).str.strip()
    metadata = raw.iloc[header_row + 1].astype(str).str.lower().str.strip()
    metadata.index = columns

    df = raw.iloc[header_row + 2:].copy()
    df.columns = columns
    df.reset_index(drop=True, inplace=True)
    df.columns = df.columns.str.lower().str.strip()

    rename_dict = {k.strip().lower(): v for k, v in rename_dict.items()}
    df = df.rename(columns=rename_dict)
    metadata = metadata.rename(index=rename_dict)

    df.replace("#NOM?", np.nan, inplace=True)

    return df, metadata


def prepare_processed(out_csv: str) -> None:
    datasets = [
        ("data/Training_VAE/BP_patient_vae.csv", {"usubjid_patients": "usubjid"}),
        ("data/Training_VAE/BP_antecedents_vae.csv", {"usubjid_antecedents": "usubjid", "visitnum_antecedents": "visitnum"}),
        ("data/Training_VAE/BP_traitements_vae.csv", {"usubjid_traitements": "usubjid", "visitnum_traitements": "visitnum"}),
        ("data/Training_VAE/BP_constantes_vae.csv", {"usubjid_constantes_et_ecg": "usubjid", "visitnum_constantes_et_ecg": "visitnum"}),
        ("data/Training_VAE/BP_hetero_vae.csv", {"usubjid_heteroquestionnaires": "usubjid", "visitnum_heteroquestionnaires": "visitnum"}),
        ("data/Training_VAE/BP_neuro_vae.csv", {"usubjid_neuropsychologie": "usubjid", "visitnum_neuropsychologie": "visitnum"}),
        ("data/Training_VAE/BP_perinatalite_vae.csv", {"usubjid_perinatalite": "usubjid", "visitnum_perinatalite": "visitnum"}),
        ("data/Training_VAE/BP_social_vae.csv", {"usubjid_social": "usubjid", "visitnum_social": "visitnum"}),
        ("data/Training_VAE/BP_evalmedicale_vae.csv", {"usubjid_evaluation_medicale": "usubjid", "visitnum_evaluation_medicale": "visitnum"}),
        ("data/Training_VAE/BP_soins_suivi_vae.csv", {"usubjid_soin_suivi_hosp_arret_travail": "usubjid", "visitnum_soin_suivi_hosp_arret_travail": "visitnum"}),
        ("data/Training_VAE/BP_substances_vae.csv", {"usubjid_substances_comorbidites": "usubjid", "visitnum_substances_comorbidites": "visitnum"}),
        ("data/Training_VAE/BP_suicide_vae.csv", {"usubjid_suicide": "usubjid", "visitnum_suicide": "visitnum"}),
        ("data/Training_VAE/BP_autoquestionnaires_vae.csv", {"usubjid_autoquestionnaires": "usubjid", "visitnum_autoquestionnaires": "visitnum"}),
        ("data/Training_VAE/BP_biologique_vae.csv", {"usubjid_bilan_biologique": "usubjid", "visitnum_bilan_biologique": "visitnum"}),
    ]

    dfs, metas = [], []
    for path, rename in datasets:
        df, meta = read_dataset_with_metadata(path, rename)
        dfs.append(df)
        metas.append(meta)

    def smart_merge(left, right):
        merge_keys = ["usubjid"]
        if "visitnum" in left.columns and "visitnum" in right.columns:
            merge_keys.append("visitnum")
        return pd.merge(left, right, on=merge_keys, how="outer")

    df_merged = reduce(smart_merge, dfs)
    df_merged = df_merged.loc[:, ~df_merged.columns.duplicated()]

    if "visitnum" in df_merged.columns:
        df_merged = (
            df_merged
            .sort_values(["usubjid", "visitnum"])
            .drop_duplicates(subset="usubjid", keep="first")
        )

    df_merged = df_merged.sort_values(
        "usubjid", key=lambda x: pd.to_numeric(x, errors="coerce")
    ).reset_index(drop=True)

    metadata = pd.concat(metas)
    metadata = metadata[~metadata.index.duplicated(keep="first")]
    metadata = metadata.reindex(df_merged.columns)

    continuous_cols = metadata[metadata == "continue"].index.tolist()
    cat_cols = metadata[metadata == "cat"].index.tolist()
    ord_cols = metadata[metadata == "ord"].index.tolist()
    time_cols = metadata[metadata == "heure"].index.tolist()

    for col in continuous_cols:
        df_merged[col] = pd.to_numeric(
            df_merged[col].astype(str).str.replace("<", "", regex=False),
            errors="coerce",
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

    def encode_time_cyclic(t):
        try:
            h, m = map(int, str(t).split(":"))
            minutes = h * 60 + m
            return np.sin(2 * np.pi * minutes / 1440), np.cos(2 * np.pi * minutes / 1440)
        except Exception:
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

    df_ids = df_merged[["usubjid"]].copy()

    df_processed = pd.concat(
        [
            df_ids,
            pd.DataFrame(X_num, columns=num_cols),
            pd.DataFrame(X_cat, columns=cat_cols),
            pd.DataFrame(X_ord, columns=ord_cols),
        ],
        axis=1,
    )

    meta_row = metadata.reindex(df_processed.columns).fillna("").to_frame().T
    for col in time_feature_names:
        meta_row[col] = "continue"

    df_export = pd.concat([meta_row, df_processed], ignore_index=True)
    df_export.to_csv(
        out_csv,
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        encoding="utf-8-sig",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_csv", default="data/AllSZ_processed.csv")
    args = p.parse_args()

    prepare_processed(args.out_csv)
    print(f"Processed CSV saved to {args.out_csv}")


if __name__ == "__main__":
    main()
