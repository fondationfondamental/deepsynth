"""Diagnostic script for VAE continuous variables issues.

This script adds debug prints to identify why the VAE performs poorly on continuous variables.
"""

import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from vae_tabular import TabVAE, TabularDataset, vae_loss


def load_data_for_diagnostic():
    """Load the processed dataset for diagnostics."""
    csv_path = "../../data/AllSZ_processed_test2.csv"

    raw = pd.read_csv(
        csv_path, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )
    column_names = raw.iloc[0].astype(str).str.strip()
    metadata = raw.iloc[1].astype(str).str.strip()
    metadata.index = column_names

    df = raw.iloc[2:].copy()
    df.columns = column_names

    # Load only continuous columns
    cont_cols = [c for c in metadata[metadata == "continue"].index if c != "usubjid"]

    print(f"\n{'='*60}")
    print(f"TEST 1: DATA LOADING")
    print(f"{'='*60}")
    print(f"Continuous columns found: {len(cont_cols)}")
    print(f"First 5 columns: {cont_cols[:5]}")

    # Convert to numeric
    for col in cont_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    X_num = df[cont_cols].to_numpy(dtype=np.float32)

    print(f"\nX_num shape: {X_num.shape}")
    print(f"X_num dtype: {X_num.dtype}")
    print(
        f"X_num NaN count: {np.isnan(X_num).sum()} ({100*np.isnan(X_num).sum()/X_num.size:.1f}%)"
    )
    print(f"X_num range: [{np.nanmin(X_num):.2f}, {np.nanmax(X_num):.2f}]")
    print(f"X_num mean: {np.nanmean(X_num):.2f}, std: {np.nanstd(X_num):.2f}")

    # Check for extreme values
    extreme_count = np.sum((np.abs(X_num) > 100) & ~np.isnan(X_num))
    print(
        f"Values with |x| > 100: {extreme_count} ({100*extreme_count/X_num.size:.1f}%)"
    )

    # Empty arrays for cat/ord
    X_cat = np.empty((X_num.shape[0], 0), dtype=np.int64)
    X_ord = np.empty((X_num.shape[0], 0), dtype=np.int64)

    return X_num, X_cat, X_ord, [], []


def test_loss_components():
    """Test 2: Analyze loss function components."""
    print(f"\n{'='*60}")
    print(f"TEST 2: LOSS FUNCTION COMPONENTS")
    print(f"{'='*60}")

    X_num, X_cat, X_ord, cat_card, ord_card = load_data_for_diagnostic()

    # Load config from best_vae_config.json
    with open("../../exp/vae/best_vae_config.json") as f:
        cfg = json.load(f)

    # Create dataset and loader
    dataset = TabularDataset(X_num, X_cat, X_ord)
    loader = DataLoader(dataset, batch_size=cfg.get("batch_size", 128), shuffle=False)

    # Load most recent checkpoint (from vae_search)
    checkpoint_path = "../../exp/vae/tmp_vae_vae.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create model with hyperparameters matching the checkpoint
    # tmp_vae_vae.pth was trained with hidden_dim=128, nhead=4
    with open("../../exp/vae/best_vae_config.json") as f:
        cfg = json.load(f)

    model = TabVAE(
        n_num=X_num.shape[1],
        cat_cardinalities=cat_card,
        ord_cardinalities=ord_card,
        z_dim=cfg.get("z_dim", 64),
        hidden_dim=cfg.get("hidden_dim", 256),
        nhead=cfg.get("nhead", 8),
        emb_dim=cfg.get("emb_dim", 4),
    ).to(device)

    # Load weights
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Analyze first batch
    batch = next(iter(loader))
    x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord = [b.to(device) for b in batch]

    with torch.no_grad():
        (
            num_out,
            cat_logits,
            ord_logits,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
            mu,  # ← mu en avant-dernier
            logvar,  # ← logvar en dernier
        ) = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)

        total_loss, rec_num, rec_cat, rec_ord, kld, mask_loss = vae_loss(
            num_out,
            cat_logits,
            ord_logits,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
            x_num,
            x_cat,
            x_ord,
            mask_num,
            mask_cat,
            mask_ord,
            mu,
            logvar,  # ← ajouter ces deux arguments
            cat_card,
            ord_card,
            beta=0.3,
        )

    print(f"\nLoss components:")
    print(f"  rec_num:    {rec_num.item():.6f}")
    print(f"  rec_cat:    {rec_cat.item():.6f}")
    print(f"  rec_ord:    {rec_ord.item():.6f}")
    print(f"  KLD:        {kld.item():.6f}")
    print(f"  mask_loss:  {mask_loss.item():.6f}")
    print(f"  total_loss: {total_loss.item():.6f}")

    if rec_num.item() > 0:
        print(f"\nRatios:")
        print(f"  KLD/rec_num:       {kld.item()/rec_num.item():.2f}x")
        print(f"  mask_loss/rec_num: {mask_loss.item()/rec_num.item():.2f}x")


def test_reconstructions():
    """Test 3: Analyze reconstruction quality."""
    print(f"\n{'='*60}")
    print(f"TEST 3: RECONSTRUCTION QUALITY")
    print(f"{'='*60}")

    X_num, X_cat, X_ord, cat_card, ord_card = load_data_for_diagnostic()

    # Load config from best_vae_config.json
    with open("../../exp/vae/best_vae_config.json") as f:
        cfg = json.load(f)

    # Create dataset and loader
    dataset = TabularDataset(X_num, X_cat, X_ord)
    loader = DataLoader(dataset, batch_size=cfg.get("batch_size", 128), shuffle=False)

    # Load most recent checkpoint (from vae_search)
    checkpoint_path = "../../exp/vae/tmp_vae_vae.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create model with hyperparameters matching the checkpoint
    # tmp_vae_vae.pth was trained with hidden_dim=128, nhead=4
    with open("../../exp/vae/best_vae_config.json") as f:
        cfg = json.load(f)

    model = TabVAE(
        n_num=X_num.shape[1],
        cat_cardinalities=cat_card,
        ord_cardinalities=ord_card,
        z_dim=cfg.get("z_dim", 64),
        hidden_dim=cfg.get("hidden_dim", 256),
        nhead=cfg.get("nhead", 8),
        emb_dim=cfg.get("emb_dim", 4),
    ).to(device)

    # Load weights
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Analyze first batch
    batch = next(iter(loader))
    x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord = [b.to(device) for b in batch]

    with torch.no_grad():
        (
            num_out,
            cat_logits,
            ord_logits,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
            mu,  # ← mu en avant-dernier
            logvar,  # ← logvar en dernier
        ) = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)

    print(f"\nInput statistics:")
    print(f"  x_num range:  [{x_num.min():.2f}, {x_num.max():.2f}]")
    print(f"  x_num mean:   {x_num.mean():.2f}")
    print(f"  x_num std:    {x_num.std():.2f}")

    print(f"\nOutput statistics:")
    print(f"  num_out range: [{num_out.min():.2f}, {num_out.max():.2f}]")
    print(f"  num_out mean:  {num_out.mean():.2f}")
    print(f"  num_out std:   {num_out.std():.2f}")

    # MSE per feature
    mse_per_feature = ((num_out - x_num) ** 2).mean(dim=0)
    print(f"\nMSE per feature (first 10):")
    for i in range(min(10, mse_per_feature.shape[0])):
        print(f"  Feature {i:2d}: MSE={mse_per_feature[i].item():.4f}")

    # Check if model is just outputting mean
    print(f"\nChecking if model outputs constant values:")
    output_std_per_feature = num_out.std(dim=0)
    constant_features = (output_std_per_feature < 0.01).sum().item()
    print(f"  Features with std < 0.01: {constant_features}/{num_out.shape[1]}")

    # Sample comparisons
    print(f"\nSample comparisons (first 3 samples, first 5 features):")
    for i in range(min(3, x_num.shape[0])):
        print(f"  Sample {i}:")
        for j in range(min(5, x_num.shape[1])):
            print(
                f"    Feature {j}: true={x_num[i,j].item():.2f}, pred={num_out[i,j].item():.2f}, diff={abs(x_num[i,j]-num_out[i,j]).item():.2f}"
            )


def test_masks():
    """Test 4: Analyze mask behavior."""
    print(f"\n{'='*60}")
    print(f"TEST 4: MASK ANALYSIS")
    print(f"{'='*60}")

    X_num, X_cat, X_ord, cat_card, ord_card = load_data_for_diagnostic()

    # Create dataset and loader
    dataset = TabularDataset(X_num, X_cat, X_ord)
    loader = DataLoader(dataset, batch_size=128, shuffle=False)

    # Analyze first batch
    batch = next(iter(loader))
    x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord = batch

    print(f"\nMask statistics:")
    print(f"  mask_num shape: {mask_num.shape}")
    print(f"  mask_num sum:   {mask_num.sum().item()} / {mask_num.numel()}")
    print(f"  mask_num ratio: {mask_num.mean().item():.2%}")

    if mask_num.sum() == 0:
        print(f"\nWARNING: mask_num is all zeros! No numeric loss will be computed.")

    # Check per-feature mask ratios
    mask_ratio_per_feature = mask_num.mean(dim=0)
    print(f"\nMask ratio per feature (first 10):")
    for i in range(min(10, mask_ratio_per_feature.shape[0])):
        print(f"  Feature {i:2d}: {mask_ratio_per_feature[i].item():.2%}")


def test_preprocessing_quality():
    """Test 5: Analyze preprocessing quality and identify problematic features."""
    print(f"\n{'='*60}")
    print(f"TEST 5: PREPROCESSING QUALITY ANALYSIS")
    print(f"{'='*60}")

    # Load raw data to analyze preprocessing
    csv_path = "../../data/AllSZ_processed_test2.csv"
    raw = pd.read_csv(
        csv_path, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )
    column_names = raw.iloc[0].astype(str).str.strip()
    metadata = raw.iloc[1].astype(str).str.strip()
    metadata.index = column_names

    df = raw.iloc[2:].copy()
    df.columns = column_names

    # Get continuous columns
    cont_cols = [c for c in metadata[metadata == "continue"].index if c != "usubjid"]

    print(f"\nPreprocessing Analysis for {len(cont_cols)} continuous features:")

    # Analyze each continuous feature
    feature_analysis = []
    for i, col in enumerate(cont_cols):
        # Raw data analysis
        raw_values = df[col].copy()
        raw_values = pd.to_numeric(raw_values, errors="coerce")

        # Convert to numpy for final data (like in load_data_for_diagnostic)
        final_values = raw_values.to_numpy(dtype=np.float32)

        # Statistics
        total_count = len(final_values)
        nan_count = np.isnan(final_values).sum()
        valid_count = total_count - nan_count
        nan_ratio = nan_count / total_count

        # Distribution stats (only on valid values)
        if valid_count > 0:
            valid_values = final_values[~np.isnan(final_values)]
            mean_val = np.mean(valid_values)
            std_val = np.std(valid_values)
            min_val = np.min(valid_values)
            max_val = np.max(valid_values)
            range_val = max_val - min_val

            # Check for potential issues
            issues = []
            if nan_ratio > 0.5:
                issues.append("High NaN ratio (>50%)")
            if std_val < 0.01:
                issues.append("Very low variance")
            if range_val > 10:
                issues.append("Large range")
            if np.abs(mean_val) > 5:
                issues.append("High absolute mean")

            feature_analysis.append(
                {
                    "feature": col,
                    "index": i,
                    "nan_ratio": nan_ratio,
                    "valid_count": valid_count,
                    "mean": mean_val,
                    "std": std_val,
                    "range": range_val,
                    "issues": issues,
                }
            )
        else:
            feature_analysis.append(
                {
                    "feature": col,
                    "index": i,
                    "nan_ratio": 1.0,
                    "valid_count": 0,
                    "issues": ["All NaN"],
                }
            )

    # Sort by NaN ratio (most problematic first)
    feature_analysis.sort(key=lambda x: x["nan_ratio"], reverse=True)

    print(f"\nTop 10 most problematic features (by NaN ratio):")
    print(
        f"{'Index':<6} {'Feature':<25} {'NaN%':<8} {'Valid':<8} {'Mean':<8} {'Std':<8} {'Issues'}"
    )
    print(f"{'-'*6} {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*30}")

    for feat in feature_analysis[:10]:
        issues_str = ", ".join(feat["issues"]) if feat["issues"] else "None"
        print(
            f"{feat['index']:<6} {feat['feature'][:24]:<25} {feat['nan_ratio']*100:>7.1f}% "
            f"{feat['valid_count']:>7} {feat.get('mean', 0):>7.2f} "
            f"{feat.get('std', 0):>7.2f} {issues_str}"
        )

    # Summary statistics
    high_nan_features = [f for f in feature_analysis if f["nan_ratio"] > 0.5]
    low_variance_features = [
        f for f in feature_analysis if "Very low variance" in f.get("issues", [])
    ]

    print(f"\nSummary:")
    print(f"  Features with >50% NaN: {len(high_nan_features)}/{len(cont_cols)}")
    print(
        f"  Features with very low variance: {len(low_variance_features)}/{len(cont_cols)}"
    )
    print(
        f"  Average NaN ratio: {np.mean([f['nan_ratio'] for f in feature_analysis]):.1%}"
    )

    return feature_analysis


def main():
    """Run all diagnostic tests."""
    print("\n" + "=" * 60)
    print("VAE CONTINUOUS VARIABLES DIAGNOSTIC")
    print("=" * 60)

    try:
        # Test 1: Data loading
        load_data_for_diagnostic()

        # Test 2: Loss components
        test_loss_components()

        # Test 3: Reconstructions
        test_reconstructions()

        # Test 4: Masks
        test_masks()

        # Test 5: Preprocessing quality
        test_preprocessing_quality()

        print(f"\n{'='*60}")
        print("DIAGNOSTIC COMPLETE")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error during diagnostic: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
