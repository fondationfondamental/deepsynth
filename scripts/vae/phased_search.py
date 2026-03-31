import random
from dataclasses import dataclass
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, random_split

from vae_tabular import TabularDataset, train_vae, vae_loss
import json


def get_config_key(cfg):
    key_parts = [
        cfg.z_dim,
        cfg.target_kld,
        cfg.beta_max,
        cfg.Kp,
        cfg.Ki,
        cfg.emb_dim,
        cfg.batch_size,
        cfg.epochs,
        cfg.hidden_dim,
        cfg.nhead,
        cfg.beta_init,
        cfg.beta_min,
    ]
    return tuple(key_parts)


config_cache = {}


@dataclass
class SearchConfig:
    emb_dim: int = 3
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
    X_num = None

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

            num_out, cat_logits, ord_logits, num_mask_logits, cat_mask_logits, ord_mask_logits, mu, logvar = model(
                x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord
            )

            loss, _, _, _, _, _ = vae_loss(
                num_out, cat_logits, ord_logits, num_mask_logits, cat_mask_logits, ord_mask_logits,
                x_num, x_cat, x_ord,
                mask_num, mask_cat, mask_ord,
                mu, logvar,
                cat_cardinalities,
                ord_cardinalities,
                beta=1.0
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
    
    import sys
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
            emb_dim=cfg.emb_dim,
            device=device,
        )
    finally:
        sys.stdout = output_capture.original_stdout
    

    import re
    beta_final = None
    output_lines = output_capture.captured_output.getvalue().split('\n')
    for line in reversed(output_lines):
        if 'beta=' in line and 'Epoch' in line:
            match = re.search(r'beta=(\d+\.\d+)', line)
            if match:
                beta_final = float(match.group(1))
                break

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
    
    beta_ok = True
    if beta_final is not None:
        if beta_final <= 0.001 or beta_final >= 0.49:
            beta_ok = False
    
    metrics['beta_final'] = beta_final
    metrics['beta_ok'] = beta_ok
    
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
    global config_cache
    results = []
    for cfg in configs:
        config_key = get_config_key(cfg)
        
        if config_key in config_cache:
            print(f"Configuration déjà testée, récupération des résultats depuis le cache: {cfg.__dict__}")
            cached_result = config_cache[config_key]
            results.append(cached_result)
            print(f"  Score moyen (cache): {cached_result['score_mean']:.4f}")
            continue
        
        metrics_runs = []
        beta_ok_runs = []
        
        print(f"Testing configuration: {cfg.__dict__}")
        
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
            beta_ok_runs.append(metrics['beta_ok'])
            
            beta_status = "OK" if metrics['beta_ok'] else "HORS LIMITES"
            print(f"  Run {run_idx + 1}: beta={metrics['beta_final']:.6f} {beta_status}")
        
        valid_runs = sum(beta_ok_runs)
        
        if valid_runs == 0:
            print(f"Configuration rejetée: tous les runs ont beta hors limites")
            continue  
        elif valid_runs < n_runs:
            print(f"Configuration partielle: {valid_runs}/{n_runs} runs valides")
        else:
            print(f"Configuration valide: tous les runs OK")
        
        valid_metrics = [m for m in metrics_runs if m['beta_ok']]
        
        if len(valid_metrics) > 0:
            aggregated = _aggregate_metrics(valid_metrics)
            aggregated['valid_runs'] = len(valid_metrics)
            aggregated['total_runs'] = n_runs
            aggregated['beta_success_rate'] = len(valid_metrics) / n_runs
            result = {"phase": label, "n_runs": n_runs, **cfg.__dict__, **aggregated}
            results.append(result)
            
            config_cache[config_key] = result
            print(f"  Résultats sauvegardés dans le cache")
        else:
            print(f"Aucun run valide à agréger")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Phased VAE hyperparameter search")
    parser.add_argument("--processed_csv", type=str, default="AllSZ_processed_test.csv", 
                       help="Path to processed CSV file")
    parser.add_argument("--phases", type=str, default="phase1,phase2,phase3,phase4",
                       help="Comma-separated list of phases to run")
    parser.add_argument("--results_csv", type=str, default="phased_search_results.csv",
                       help="Output CSV file for results")
    parser.add_argument("--best_config", type=str, default="best_vae_config.json",
                       help="Output JSON file for best configuration")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities = load_dataset(args.processed_csv)

    base = SearchConfig()
    run_phases = {phase.strip() for phase in args.phases.split(",")}

    phase1_configs = []
    for z_dim in [32, 64]:
        for target_kld in [3.0]:
            phase1_configs.append(SearchConfig(**{**base.__dict__, "z_dim": z_dim, "target_kld": target_kld}))

    phase1_results = []
    phase2_results = []
    phase3_results = []
    phase4_results = []

    if "phase1" in run_phases:
        phase1_results = run_phase(
            "phase1", phase1_configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device
        )
        best_phase1 = min(phase1_results, key=lambda r: r["score_mean"])
    else:
        best_phase1 = {"z_dim": 64, "target_kld": 3.0}

    if "phase2" in run_phases:
        if best_phase1 is None:
            raise ValueError("Phase 2 requires phase 1 results.")
        phase2_configs = []
        for beta_max in [0.5]:
            for Kp in [0.01, 0.05]:
                for Ki in [0.001, 0.002]:
                    cfg = SearchConfig(**{
                        **base.__dict__,
                        "z_dim": best_phase1["z_dim"],
                        "target_kld": best_phase1["target_kld"],
                        "beta_max": beta_max,
                        "Kp": Kp,
                        "Ki": Ki,
                    })
                    phase2_configs.append(cfg)

        phase2_results = run_phase(
            "phase2", phase2_configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device
        )
        best_phase2 = min(phase2_results, key=lambda r: r["score_mean"])
    else:
        best_phase2 = {"z_dim": 64, "target_kld": 3.0, "beta_max": 0.5, "Kp": 0.05, "Ki": 0.001}

    if "phase3" in run_phases:
        if best_phase2 is None:
            raise ValueError("Phase 3 requires phase 2 results.")
        phase3_configs = []
        for emb_dim in [3, 4]:
            for batch_size in [128, 256]:
                for epochs in [40, 60]:
                    cfg = SearchConfig(**{
                        **base.__dict__,
                        "z_dim": best_phase2["z_dim"],
                        "target_kld": best_phase2["target_kld"],
                        "beta_max": best_phase2["beta_max"],
                        "Kp": best_phase2["Kp"],
                        "Ki": best_phase2["Ki"],
                        "emb_dim": emb_dim,
                        "batch_size": batch_size,
                        "epochs": epochs,
                    })
                    phase3_configs.append(cfg)

        phase3_results = run_phase(
            "phase3", phase3_configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device
        )
        best_phase3 = min(phase3_results, key=lambda r: r["score_mean"])
    else:
        best_phase3 = {"z_dim": 64, "target_kld": 3.0, "beta_max": 0.5, "Kp": 0.05, "Ki": 0.001, "emb_dim": 4, "batch_size": 128, "epochs": 60}

    if "phase4" in run_phases:
        if best_phase3 is None:
            raise ValueError("Phase 4 requires phase 3 results.")
        phase4_configs = []
        for hidden_dim in [128, 256]:
            for nhead in [4, 8]:
                cfg = SearchConfig(**{
                    **base.__dict__,
                    "z_dim": best_phase3["z_dim"],
                    "target_kld": best_phase3["target_kld"],
                    "beta_max": best_phase3.get("beta_max", base.beta_max),
                    "Kp": best_phase3.get("Kp", base.Kp),
                    "Ki": best_phase3.get("Ki", base.Ki),
                    "emb_dim": best_phase3.get("emb_dim", base.emb_dim),
                    "batch_size": best_phase3.get("batch_size", base.batch_size),
                    "epochs": best_phase3.get("epochs", base.epochs),
                    "hidden_dim": hidden_dim,
                    "nhead": nhead,
                })
                phase4_configs.append(cfg)

        phase4_results = run_phase(
            "phase4", phase4_configs, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device
        )
        best_phase4 = min(phase4_results, key=lambda r: r["score_mean"])
    else:
        best_phase4 = {"z_dim": 64, "target_kld": 3.0, "beta_max": 0.5, "Kp": 0.05, "Ki": 0.001, "emb_dim": 4, "batch_size": 128, "epochs": 60, "hidden_dim": 128, "nhead": 8}

    results = phase1_results + phase2_results + phase3_results + phase4_results
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.results_csv, index=False)
    print(f"Results saved to {args.results_csv}")
    
    if results:
        best_config = min(results, key=lambda r: r["score_mean"])
        
        best_params = {
            "emb_dim": best_config["emb_dim"],
            "z_dim": best_config["z_dim"],
            "batch_size": best_config["batch_size"],
            "epochs": best_config["epochs"],
            "hidden_dim": best_config["hidden_dim"],
            "nhead": best_config["nhead"],
            "target_kld": best_config["target_kld"],
            "beta_init": best_config["beta_init"],
            "beta_min": best_config["beta_min"],
            "beta_max": best_config["beta_max"],
            "Kp": best_config["Kp"],
            "Ki": best_config["Ki"]
        }
        
        with open(args.best_config, "w") as f:
            json.dump(best_params, f, indent=2)
        
        print(f"Best configuration saved to {args.best_config}")
        print(f"Best score: {best_config['score_mean']:.6f}")
        print(f"Best phase: {best_config['phase']}")
    else:
        print("No results found, using default configuration")
        default_params = {
            "emb_dim": base.emb_dim,
            "z_dim": base.z_dim,
            "batch_size": base.batch_size,
            "epochs": base.epochs,
            "hidden_dim": base.hidden_dim,
            "nhead": base.nhead,
            "target_kld": base.target_kld,
            "beta_init": base.beta_init,
            "beta_min": base.beta_min,
            "beta_max": base.beta_max,
            "Kp": base.Kp,
            "Ki": base.Ki
        }
        with open(args.best_config, "w") as f:
            json.dump(default_params, f, indent=2)
        print(f"Default configuration saved to {args.best_config}")


if __name__ == "__main__":
    main()
