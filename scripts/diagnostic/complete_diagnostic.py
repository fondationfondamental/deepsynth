"""
complete_diagnostic.py

Comprehensive diagnostic analysis of latent representations and synthetic data
after latent rescaling.

This script evaluates both latent-space behavior and decoded synthetic data quality
for a VAE + diffusion pipeline.

Main analyses performed:

1. Latent space diagnostics
   - Distribution statistics of VAE latents
   - Comparison with diffusion-generated latents
   - Variance consistency checks
   - Percentile distribution comparisons

2. Decoded synthetic data quality
   - Compares real, VAE-generated, and diffusion-generated samples

3. Reconstruction quality assessment
   - Uses Wasserstein distance to evaluate distribution fidelity
   - Detects whether diffusion improves or degrades decoded outputs

4. Variance preservation
   - Verifies whether biological variables preserve realistic variability

5. Intra-scale correlation structure
   - Evaluates preservation of item-level relationships
   - Checks multi-item scale consistency

6. Global diagnostics
   - Summarizes performance metrics
"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, skew, kurtosis
import os

print("COMPREHENSIVE DIAGNOSTIC - LATENTS & SYNTHETIC DATA")

# ============================================================================
# PART 1: LATENT ANALYSIS
# ============================================================================

print("\nPART 1: LATENT ANALYSIS")

# Load VAE latents
vae_latents = np.load("exp/vae/latents/AllSZ_latents_run2.npy")

print("\n VAE Latents")
print(f"  Shape: {vae_latents.shape}")
print(f"  Mean:  {vae_latents.mean():.4f}")
print(f"  Std:   {vae_latents.std():.4f}")
print(f"  Min:   {vae_latents.min():.4f}")
print(f"  Max:   {vae_latents.max():.4f}")

# Look for diffusion-generated latents
diff_latents_path = "exp/diffusion/run/X_num_train.npy"

if os.path.exists(diff_latents_path):

    diff_latents = np.load(diff_latents_path)

    print("\n Diffusion Latents (Generated)")
    print(f"  Path:  {diff_latents_path}")
    print(f"  Shape: {diff_latents.shape}")
    print(f"  Mean:  {diff_latents.mean():.4f}")
    print(f"  Std:   {diff_latents.std():.4f}")
    print(f"  Min:   {diff_latents.min():.4f}")
    print(f"  Max:   {diff_latents.max():.4f}")

    print("\n VAE vs Diffusion Comparison")

    std_ratio = diff_latents.std() / vae_latents.std()

    print(f"  Variance ratio (Diff/VAE): " f"{std_ratio:.3f}x")

    if std_ratio > 1.2:
        print("  ❌ Diffusion generates latents " "with excessive variance")

    elif std_ratio < 0.8:
        print("  ⚠️ Diffusion generates latents " "with too little variance")

    else:
        print("  ✅ Diffusion latent variance is appropriate")

    print("\n Percentiles")
    print("           VAE      Diffusion")

    for p in [1, 5, 25, 50, 75, 95, 99]:

        vae_p = np.percentile(vae_latents, p)

        diff_p = np.percentile(diff_latents, p)

        print(f"  P{p:2d}: " f"{vae_p:7.3f} " f"{diff_p:7.3f}")

else:
    print(f"\n Diffusion latents not found " f"at {diff_latents_path}")


# ============================================================================
# PART 2: DECODED DATA ANALYSIS
# ============================================================================

print("\n PART 2: DECODED DATA ANALYSIS")

real = pd.read_csv("data/AllSZ_processed_test2.csv", skiprows=[1])

vae_decoded = pd.read_csv("exp/vae/synth_vae_best_encoded.csv", skiprows=[1])

diff_decoded = pd.read_csv(
    "exp/diffusion/synth_diffusion_best_encoded.csv", skiprows=[1]
)

for df in [real, vae_decoded, diff_decoded]:
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

print("\n Shapes")
print(f"  Real:       {real.shape}")
print(f"  VAE:        {vae_decoded.shape}")
print(f"  Diffusion:  {diff_decoded.shape}")

numeric_cols = [
    c for c in vae_decoded.columns if c in real.columns and c in diff_decoded.columns
]

numeric_cols = [c for c in numeric_cols if c != "usubjid"]

print(f"\n Number of numeric columns: " f"{len(numeric_cols)}")


# ============================================================================
# PART 3: RECONSTRUCTION QUALITY
# ============================================================================

print("\n PART 3: RECONSTRUCTION QUALITY (Wasserstein Distance)")

w1_vae = []
w1_diff = []
var_names = []

print("\nTop 20 variables:")
print(
    f"{'Variable':<30s} | "
    f"{'VAE W1':>8s} | "
    f"{'Diff W1':>8s} | "
    f"{'Δ':>8s} | Status"
)
print("-" * 80)

for col in numeric_cols[:20]:

    try:
        real_vals = real[col].dropna().values
        vae_vals = vae_decoded[col].dropna().values
        diff_vals = diff_decoded[col].dropna().values

        if len(real_vals) > 10 and len(vae_vals) > 10 and len(diff_vals) > 10:

            w1_v = wasserstein_distance(real_vals, vae_vals)

            w1_d = wasserstein_distance(real_vals, diff_vals)

            w1_vae.append(w1_v)
            w1_diff.append(w1_d)
            var_names.append(col)

            deterioration = (w1_d - w1_v) / w1_v * 100 if w1_v > 0 else 0

            status = "✅" if deterioration < 20 else "⚠️" if deterioration < 50 else "❌"

            print(
                f"{col:<30s} | "
                f"{w1_v:8.4f} | "
                f"{w1_d:8.4f} | "
                f"{deterioration:+7.1f}% | "
                f"{status}"
            )
    except:
        pass

print(
    f"\n{'MEAN':<30s} | "
    f"{np.mean(w1_vae):8.4f} | "
    f"{np.mean(w1_diff):8.4f} | "
    f"{(np.mean(w1_diff)-np.mean(w1_vae))/np.mean(w1_vae)*100:+7.1f}%"
)


# ============================================================================
# PART 4: VARIABLE VARIANCE
# ============================================================================

print("\n PART 4: VARIABLE VARIANCE")

print("\nKey biological variables:")
print(
    f"{'Variable':<30s} | "
    f"{'Real Std':>9s} | "
    f"{'VAE Std':>9s} | "
    f"{'Diff Std':>9s} | "
    f"{'Ratio':>6s}"
)
print("-" * 80)

bio_vars = [
    "sodium_lbstresc",
    "k_lbstresc",
    "creat_lbstresc",
    "ca_lbstresc",
    "hdl_lbstresc",
    "gluc_lbstresc",
    "hba1c_lbstresc",
]

var_real_all = []
var_vae_all = []
var_diff_all = []

for var in bio_vars:

    if (
        var in real.columns
        and var in vae_decoded.columns
        and var in diff_decoded.columns
    ):

        r_std = real[var].std()
        v_std = vae_decoded[var].std()
        d_std = diff_decoded[var].std()

        ratio = d_std / r_std if r_std > 0 else 0

        var_real_all.append(r_std)
        var_vae_all.append(v_std)
        var_diff_all.append(d_std)

        status = "✅" if 0.8 < ratio < 1.2 else "⚠️" if 0.6 < ratio < 1.5 else "❌"

        print(
            f"{var:<30s} | "
            f"{r_std:9.4f} | "
            f"{v_std:9.4f} | "
            f"{d_std:9.4f} | "
            f"{ratio:5.2f}x {status}"
        )

print(
    f"\n{'MEAN':<30s} | "
    f"{np.mean(var_real_all):9.4f} | "
    f"{np.mean(var_vae_all):9.4f} | "
    f"{np.mean(var_diff_all):9.4f} | "
    f"{np.mean(var_diff_all)/np.mean(var_real_all):5.2f}x"
)


# ============================================================================
# PART 5: INTRA-SCALE CORRELATIONS
# ============================================================================

print("\n PART 5: INTRA-SCALE CORRELATIONS")


def compute_intra_scale_corr(df, items):
    """
    Computes mean inter-item
    correlation within a scale.
    """

    if len(items) < 2:
        return np.nan

    subset = df[items].dropna()

    if len(subset) < 10:
        return np.nan

    corr_matrix = subset.corr().values

    mask = ~np.eye(corr_matrix.shape[0], dtype=bool)

    correlations = np.abs(corr_matrix[mask])

    return np.mean(correlations)


scales = {
    "psqi": [c for c in numeric_cols if c.startswith("psqi")],
    "staya": [c for c in numeric_cols if c.startswith("staya")],
    "altman": [c for c in numeric_cols if c.startswith("altman")],
    "qidsr": [c for c in numeric_cols if c.startswith("qidsr")],
    "madrs": [c for c in numeric_cols if c.startswith("madrs")],
    "ymrs": [c for c in numeric_cols if c.startswith("ymrs")],
}

print(
    f"{'Scale':<12s} | "
    f"{'Items':>6s} | "
    f"{'Real':>7s} | "
    f"{'VAE':>7s} | "
    f"{'Diff':>7s} | "
    f"{'Δ VAE':>8s} | "
    f"{'Δ Diff':>8s} | Status"
)
print("-" * 95)

for scale_name, items in scales.items():

    if len(items) >= 2:

        corr_real = compute_intra_scale_corr(real, items)

        corr_vae = compute_intra_scale_corr(vae_decoded, items)

        corr_diff = compute_intra_scale_corr(diff_decoded, items)

        if not np.isnan(corr_real):

            delta_vae = (corr_vae - corr_real) / corr_real * 100 if corr_real > 0 else 0

            delta_diff = (
                (corr_diff - corr_real) / corr_real * 100 if corr_real > 0 else 0
            )

            status = (
                "✅" if abs(delta_diff) < 20 else "⚠️" if abs(delta_diff) < 40 else "❌"
            )

            print(
                f"{scale_name:<12s} | "
                f"{len(items):6d} | "
                f"{corr_real:7.3f} | "
                f"{corr_vae:7.3f} | "
                f"{corr_diff:7.3f} | "
                f"{delta_vae:+7.1f}% | "
                f"{delta_diff:+7.1f}% | "
                f"{status}"
            )


# ============================================================================
# PART 6: SUMMARY
# ============================================================================

print("\n PART 6: SUMMARY")

avg_deterioration = (np.mean(w1_diff) - np.mean(w1_vae)) / np.mean(w1_vae) * 100

avg_var_ratio = np.mean(var_diff_all) / np.mean(var_real_all)

print("\n GLOBAL METRICS:")
print("  Mean Wasserstein distance:")
print(f"    VAE:        {np.mean(w1_vae):.4f}")
print(f"    Diffusion:  {np.mean(w1_diff):.4f}")
print(f"    Δ:          {avg_deterioration:+.1f}%")

print(f"\n  Variance ratio (Diff/Real): " f"{avg_var_ratio:.2f}x")

if os.path.exists(diff_latents_path):
    print(f"  Latent variance ratio " f"(Diff/VAE): {std_ratio:.2f}x")
