import argparse
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, random_split

from scripts.vae.vae_tabular import TabularDataset, train_vae, vae_loss


@dataclass
class SearchConfig:
    emb_dim: int = 4
    z_dim: int = 32
    batch_size: int = 128
    epochs: int = 40
    hidden_dim: int = 256
    nhead: int = 4
    target_kld: float = 2.0
    beta_init: float = 0.1
    beta_min: float = 0.0
    beta_max: float = 0.5
    Kp: float = 0.01
    Ki: float = 0.001


def read_dataset_with_metadata(path, rename_dict=None):
    rename_dict = rename_dict or {}
    df = pd.read_csv(path, header=None, sep=",", low_memory=False, encoding="utf-8-sig")
    df = df.dropna(axis=1, how="all")
    header_row = next(i for i, row in df.iterrows() if row.notna().sum() > 1)
    columns = df.iloc[header_row].astype(str).str.strip()
    metadata = df.iloc[header_row + 1].astype(str).str.lower().str.strip()
    metadata.index = columns
    df = df.iloc[header_row + 2:].copy()
    df.columns = columns
    df.reset_index(drop=True, inplace=True)
    df.columns = df.columns.str.lower().str.strip()
    rename_dict = {k.strip().lower(): v for k, v in rename_dict.items()}
    df = df.rename(columns=rename_dict)
    metadata = metadata.rename(index=rename_dict)
    return df, metadata


def encode_categorical(df, cols):
    X = []
    cardinalities = []
    for col in cols:
        le = LabelEncoder()
        mask = df[col].notna()
        encoded = np.full(len(df), -1, dtype=np.int32)
        encoded[mask] = le.fit_transform(df.loc[mask, col]).astype(np.int32)
        X.append(encoded)
        cardinalities.append(len(le.classes_))
    return np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int32), cardinalities


def load_dataset(csv_path):
    df, metadata = read_dataset_with_metadata(csv_path)
    continuous_cols = metadata[metadata == "continue"].index.tolist()
    cat_cols = metadata[metadata == "cat"].index.tolist()
    ord_cols = metadata[metadata == "ord"].index.tolist()

    X_cat, cat_cardinalities = encode_categorical(df, cat_cols)
    X_ord, ord_cardinalities = encode_categorical(df, ord_cols)
    X_num = df[continuous_cols].to_numpy(dtype=np.float32)

    return X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities


def evaluate_model(model, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities,
                   batch_size, target_kld, device):
    full_ds = TabularDataset(X_num, X_cat, X_ord)
    val_size = int(len(full_ds) * 0.2)
    train_size = len(full_ds) - val_size
    _, val_ds = random_split(full_ds, [train_size, val_size])
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model.eval()
    val_loss = 0.0
    val_samples = 0
    mu_vals = []
    logvar_vals = []
    kld_total = 0.0
    kld_batches = 0

    with torch.no_grad():
        for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in val_dl:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            x_ord = x_ord.to(device)
            mask_num = mask_num.to(device)
            mask_cat = mask_cat.to(device)
            mask_ord = mask_ord.to(device)
            bs = x_num.shape[0]

            num_out, cat_logits, ord_logits, mu, logvar, num_mask_logits, cat_mask_logits, ord_mask_logits = model(
                x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord
            )

            loss, _, _, _, _ = vae_loss(
                num_out, cat_logits, ord_logits,
                x_num, x_cat, x_ord,
                mask_num, mask_cat, mask_ord,
                mu, logvar,
                cat_cardinalities,
                ord_cardinalities,
                beta=1.0,
                num_mask_logits=num_mask_logits, cat_mask_logits=cat_mask_logits, ord_mask_logits=ord_mask_logits
            )
            val_loss += loss.item() * bs
            val_samples += bs
            mu_vals.append(mu.cpu().numpy())
            logvar_vals.append(logvar.cpu().numpy())
            kld_batch = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            kld_total += kld_batch.item()
            kld_batches += 1

    val_loss /= val_samples
    kld_mean = kld_total / max(kld_batches, 1)

    mu_np = np.concatenate(mu_vals, axis=0)
    logvar_np = np.concatenate(logvar_vals, axis=0)
    kl_per_dim = -0.5 * (1 + logvar_np - mu_np ** 2 - np.exp(logvar_np))
    kl_per_dim = kl_per_dim.mean(axis=0)
    dead_dims = int((kl_per_dim < 0.05).sum())

    df_latent = pd.DataFrame(mu_np, columns=[f"z{i}" for i in range(mu_np.shape[1])])
    latent_var = df_latent.var(axis=0).mean()
    latent_corr = df_latent.corr(method="spearman")
    latent_indep = 1 - np.abs(
        latent_corr.values[np.triu_indices_from(latent_corr.values, k=1)]
    ).mean()

    z_dim = max(mu_np.shape[1], 1)
    kld_gap = abs(kld_mean - target_kld) / max(target_kld, 1e-6)
    dead_ratio = dead_dims / z_dim
    latent_var_norm = latent_var / (latent_var + 1.0)
    latent_indep_norm = latent_indep

    score = (
        1.0 * val_loss +
        0.5 * kld_gap +
        0.5 * dead_ratio +
        0.3 * (1.0 - latent_var_norm) +
        0.3 * (1.0 - latent_indep_norm)
    )

    return {
        "val_elbo": val_loss,
        "kld_mean": kld_mean,
        "latent_var": latent_var,
        "latent_indep": latent_indep,
        "dead_dims": dead_dims,
        "score": score,
    }


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_eval(cfg, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device, seed=None):
    if seed is not None:
        _set_seed(seed)
    model = train_vae(
        X_num=X_num,
        X_cat=X_cat,
        X_ord=X_ord,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        out_prefix="tmp_vae",
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        z_dim=cfg.z_dim,
        val_ratio=0.2,
        patience=8,
        beta_init=cfg.beta_init,
        beta_min=cfg.beta_min,
        beta_max=cfg.beta_max,
        target_kld=cfg.target_kld,
        Kp=cfg.Kp,
        Ki=cfg.Ki,
        hidden_dim=cfg.hidden_dim,
        nhead=cfg.nhead,
        device=device,
    )

    torch.save(model.state_dict(), "tmp_vae_vae.pth")

    metrics = evaluate_model(
        model,
        X_num,
        X_cat,
        X_ord,
        cat_cardinalities,
        ord_cardinalities,
        cfg.batch_size,
        cfg.target_kld,
        device,
    )
    return metrics


def _aggregate_metrics(metrics_list):
    keys = ["val_elbo", "kld_mean", "latent_var", "latent_indep", "dead_dims", "score"]
    aggregated = {}
    for key in keys:
        values = np.array([m[key] for m in metrics_list], dtype=np.float64)
        mean_val = float(values.mean())
        std_val = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        denom = abs(mean_val) if abs(mean_val) > 1e-12 else 1e-12
        aggregated[f"{key}_mean"] = mean_val
        aggregated[f"{key}_cv"] = 100.0 * std_val / denom
    return aggregated


def run_phase(label, configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device, n_runs=3):
    results = []
    for cfg in configs:
        metrics_runs = []
        for run_idx in range(n_runs):
            metrics = train_and_eval(
                cfg,
                X_num,
                X_cat,
                X_ord,
                cat_cardinalities,
                ord_cardinalities,
                device,
                seed=42 + run_idx,
            )
            metrics_runs.append(metrics)
        aggregated = _aggregate_metrics(metrics_runs)
        results.append({"phase": label, "n_runs": n_runs, **cfg.__dict__, **aggregated})
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed_csv", default="data/AllSZ_processed_test.csv")
    p.add_argument("--phases", default="phase1,phase2,phase3")
    p.add_argument("--results_csv", default="phased_search_results.csv")
    p.add_argument("--best_config", default="best_vae_config.json")
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    args = p.parse_args()

    device = args.device
    X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities = load_dataset(args.processed_csv)

    base = SearchConfig()
    run_phases = {p.strip() for p in args.phases.split(",") if p.strip()}

    phase1_configs = []
    for z_dim in [32, 64]:
        for target_kld in [3.0]:
            phase1_configs.append(SearchConfig(**{**base.__dict__, "z_dim": z_dim, "target_kld": target_kld}))

    phase1_results = []
    phase2_results = []
    phase3_results = []

    if "phase1" in run_phases:
        phase1_results = run_phase(
            "phase1", phase1_configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device
        )
        best_phase1 = min(phase1_results, key=lambda r: r["score_mean"])
    else:
        best_phase1 = None

    if "phase2" in run_phases:
        if best_phase1 is None:
            raise ValueError("Phase 2 requires phase 1 results.")
        phase2_configs = []
        for Kp in [0.01, 0.05]:
            for Ki in [0.001, 0.002]:
                cfg = SearchConfig(**{
                    **base.__dict__,
                    "z_dim": best_phase1["z_dim"],
                    "target_kld": best_phase1["target_kld"],
                    "Kp": Kp,
                    "Ki": Ki,
                })
                phase2_configs.append(cfg)

        phase2_results = run_phase(
            "phase2", phase2_configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device
        )
        best_phase2 = min(phase2_results, key=lambda r: r["score_mean"])
    else:
        best_phase2 = None

    if "phase3" in run_phases:
        if best_phase2 is None:
            raise ValueError("Phase 3 requires phase 2 results.")
        phase3_configs = []
        for batch_size in [128, 256]:
            for epochs in [40, 60]:
                cfg = SearchConfig(**{
                    **base.__dict__,
                    "z_dim": best_phase2["z_dim"],
                    "target_kld": best_phase2["target_kld"],
                    "Kp": best_phase2["Kp"],
                    "Ki": best_phase2["Ki"],
                    "batch_size": batch_size,
                    "epochs": epochs,
                })
                phase3_configs.append(cfg)

        phase3_results = run_phase(
            "phase3", phase3_configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device
        )
        best_phase3 = min(phase3_results, key=lambda r: r["score_mean"])
    else:
        best_phase3 = None

    results = phase1_results + phase2_results + phase3_results
    results_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(args.results_csv) or ".", exist_ok=True)
    results_df.to_csv(args.results_csv, index=False)

    if "phase3" in run_phases:
        best_cfg = best_phase3
    elif "phase2" in run_phases:
        best_cfg = best_phase2
    else:
        best_cfg = best_phase1

    merged_best = {**base.__dict__, **best_cfg}
    os.makedirs(os.path.dirname(args.best_config) or ".", exist_ok=True)
    with open(args.best_config, "w", encoding="utf-8") as f:
        json.dump(merged_best, f, indent=2)

    print(f"Results saved to {args.results_csv}")
    print(f"Best config saved to {args.best_config}")


if __name__ == "__main__":
    main()
