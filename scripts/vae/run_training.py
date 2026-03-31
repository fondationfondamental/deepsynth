import csv
from functools import reduce
import os
import sys
import numpy as np
import pandas as pd
import torch
import random
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, random_split

from vae_tabular import encode_dataset_and_save, train_vae
from phased_search import evaluate_model


def load_preprocessed_data(filename):
    """Charge un fichier CSV pré-traité avec metadata"""
    df = pd.read_csv(
        filename, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )

    column_names = df.iloc[0].astype(str).str.strip()

    metadata_row = df.iloc[1].astype(str).str.strip()
    metadata_row.index = column_names

    df_data = df.iloc[2:].copy()
    df_data.columns = column_names

    for col in df_data.columns:
        metadata_type = metadata_row[col]
        if metadata_type == "continue":
            df_data[col] = pd.to_numeric(df_data[col], errors="coerce").astype(
                np.float32
            )
        elif metadata_type in ["cat", "ord"]:
            df_data[col] = pd.to_numeric(df_data[col], errors="coerce").astype(np.int64)

    return df_data, metadata_row


df_processed, metadata = load_preprocessed_data("data/AllSZ_processed_test.csv")

continuous_cols = metadata[metadata == "continue"].index.tolist()
# continuous_cols = []
cat_cols = metadata[metadata == "cat"].index.tolist()
ord_cols = metadata[metadata == "ord"].index.tolist()
time_cols = metadata[metadata == "heure"].index.tolist()

continuous_cols = [col for col in continuous_cols if col != "usubjid"]
cat_cols = [col for col in cat_cols if col != "usubjid"]
ord_cols = [col for col in ord_cols if col != "usubjid"]
time_cols = [col for col in time_cols if col != "usubjid"]

X_num = (
    df_processed[continuous_cols].to_numpy(dtype=np.float32)
    if continuous_cols
    else np.empty((len(df_processed), 0), dtype=np.float32)
)
X_cat = (
    df_processed[cat_cols].to_numpy(dtype=np.int64)
    if cat_cols
    else np.empty((len(df_processed), 0), dtype=np.int64)
)
X_ord = (
    df_processed[ord_cols].to_numpy(dtype=np.int64)
    if ord_cols
    else np.empty((len(df_processed), 0), dtype=np.int64)
)


def get_cardinalities(X):
    if X.shape[1] == 0:
        return []
    return [
        int(np.max(X[:, col][X[:, col] != -1]) + 1) if np.any(X[:, col] != -1) else 0
        for col in range(X.shape[1])
    ]


cat_cardinalities = get_cardinalities(X_cat)
ord_cardinalities = get_cardinalities(X_ord)

print(f"Données chargées: {len(df_processed)} patients")
print(f"Variables continues: {len(continuous_cols)}")
print(f"Variables catégorielles: {len(cat_cols)}")
print(f"Variables ordinales: {len(ord_cols)}")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


import json

try:
    with open("exp/vae/best_vae_config.json", "r") as f:
        best_cfg = json.load(f)
    print(f"Configuration chargée depuis best_vae_config.json: {best_cfg}")
except FileNotFoundError:
    print("best_vae_config.json non trouvé, utilisation de la configuration par défaut")
    best_cfg = {
        "batch_size": 128,
        "epochs": 60,
        "z_dim": 64,
        "beta_init": 0.1,
        "beta_min": 0.0,
        "beta_max": 0.5,
        "target_kld": 3.0,
        "Kp": 0.05,
        "Ki": 0.001,
        "emb_dim": 4,
        "hidden_dim": 128,
        "nhead": 8,
    }

metrics_rows = []
for run_idx in range(3):
    seed = 42 + run_idx
    set_seed(seed)

    from io import StringIO

    class OutputCapture:
        def __init__(self):
            self.original_stdout = sys.stdout
            self.captured_output = StringIO()

        def write(self, text):
            self.original_stdout.write(text)
            self.original_stdout.flush()
            self.captured_output.write(text)

        def flush(self):
            self.original_stdout.flush()
            self.captured_output.flush()

    output_capture = OutputCapture()
    sys.stdout = output_capture

    try:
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
    finally:
        sys.stdout = output_capture.original_stdout

    import re

    beta_final = None
    output_lines = output_capture.captured_output.getvalue().split("\n")
    for line in reversed(output_lines):
        if "beta=" in line and "Epoch" in line:
            match = re.search(r"beta=(\d+\.\d+)", line)
            if match:
                beta_final = float(match.group(1))
                break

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

    out_file = f"exp/vae/latents/AllSZ_latents_run{run_idx + 1}.npy"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    encode_dataset_and_save(
        model=model,
        X_num=X_num,
        X_cat=X_cat,
        X_ord=X_ord,
        out_file=out_file,
    )

    beta_ok = True
    if beta_final is not None:
        if beta_final <= 0.001 or beta_final >= best_cfg["beta_max"]:
            beta_ok = False
            print(f"Run {run_idx + 1}: beta={beta_final:.6f} HORS LIMITES - exclusion")
        else:
            print(f"Run {run_idx + 1}: beta={beta_final:.6f} OK")
    else:
        print(f"Run {run_idx + 1}: beta inconnu")

    metrics_rows.append(
        {
            "run": run_idx + 1,
            "seed": seed,
            "latents_file": out_file,
            "beta_final": beta_final,
            "beta_ok": beta_ok,
            **best_cfg,
            **metrics,
        }
    )

import json

os.makedirs("exp/vae", exist_ok=True)
config = {
    "continuous_cols": continuous_cols,
    "cat_cols": cat_cols,
    "ord_cols": ord_cols,
}
with open("exp/vae/train_config.json", "w") as f:
    json.dump(config, f)

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv("exp/vae/AllSZ_run_metrics.csv", index=False)

print("\n" + "=" * 60)
print("SÉLECTION DU MEILLEUR RUN")
print("=" * 60)

valid_runs = metrics_df[metrics_df["beta_ok"] == True]

if len(valid_runs) == 0:
    print("Aucun run avec beta acceptable trouvé")
    print("Tous les runs ont beta <= 0.001 ou beta >= beta_max")
    print("Essaye d'ajuster les paramètres Kp, Ki ou les limites beta")
else:
    print(f"{len(valid_runs)} run(s) valides trouvés sur {len(metrics_df)} total")

    best_run = valid_runs.loc[valid_runs["score"].idxmin()]

    print(f"MEILLEUR RUN SÉLECTIONNÉ:")
    print(f"Run {best_run['run']} (seed {best_run['seed']})")
    print(f"Score: {best_run['score']:.4f}")
    print(f"Beta final: {best_run['beta_final']:.6f}")
    print(f"KLD: {best_run['kld_mean']:.4f}")
    print(f"Latent variance: {best_run['latent_var']:.4f}")
    print(f"Latent independence: {best_run['latent_indep']:.4f}")
    print(f"Dead dims: {int(best_run['dead_dims'])}")

    excluded_runs = metrics_df[metrics_df["beta_ok"] == False]
    if len(excluded_runs) > 0:
        print(f"\n RUNS EXCLUS (beta hors limites):")
        for _, run in excluded_runs.iterrows():
            print(f"   Run {run['run']}: beta={run['beta_final']:.6f}")

print("\n" + "=" * 60)
