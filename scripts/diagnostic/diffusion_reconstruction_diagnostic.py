"""
diffusion_reconstruction_diagnostic.py

Diagnostic analysis of diffusion reconstruction quality.

This script evaluates whether the diffusion model preserves or degrades synthetic data
quality relative to the baseline VAE decoder.

Main analyses performed:

1. Variable-level reconstruction quality
   - Uses Wasserstein distance to compare real, VAE-generated,
     and diffusion-generated distributions
   - Detects variable-specific reconstruction deterioration

2. Intra-scale correlation preservation
   - Evaluates whether multi-item scales preserve internal consistency
   - Measures whether diffusion alters inter-item dependency structure

3. Variance preservation
   - Compares whether synthetic variables retain realistic variability
"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt

print("DIFFUSION RECONSTRUCTION QUALITY DIAGNOSTIC")


real = pd.read_csv("data/AllSZ_processed_test2.csv", skiprows=[1])
vae_decoded = pd.read_csv("exp/vae/synth_vae_best_encoded.csv", skiprows=[1])
diff_decoded = pd.read_csv(
    "exp/diffusion/synth_diffusion_best_encoded.csv", skiprows=[1]
)

for df in [real, vae_decoded, diff_decoded]:
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

print(f"Real shape: {real.shape}")
print(f"VAE decoded shape: " f"{vae_decoded.shape}")
print(f"Diffusion decoded shape: " f"{diff_decoded.shape}")

# Common numeric columns only
numeric_cols = [
    c for c in vae_decoded.columns if c in real.columns and c in diff_decoded.columns
]

numeric_cols = [c for c in numeric_cols if c != "usubjid"]

print(f"\nNumber of numeric columns: " f"{len(numeric_cols)}")


# ============================================================================
# 1. VARIABLE-LEVEL RECONSTRUCTION QUALITY
# ============================================================================


print("\n 1. VARIABLE-LEVEL RECONSTRUCTION QUALITY " "(Wasserstein Distance)")

w1_vae = []
w1_diff = []
var_names = []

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

            status = "❌" if deterioration > 20 else "✅"

            print(
                f"{status} "
                f"{col:30s} | "
                f"VAE: {w1_v:.4f} | "
                f"Diff: {w1_d:.4f} | "
                f"Δ: {deterioration:+.1f}%"
            )

    except:
        pass

print(f"\nMean W1 VAE:       " f"{np.mean(w1_vae):.4f}")

print(f"Mean W1 Diffusion: " f"{np.mean(w1_diff):.4f}")

print(
    f"Average deterioration: "
    f"{(np.mean(w1_diff)-np.mean(w1_vae))/np.mean(w1_vae)*100:.1f}%"
)


# ============================================================================
# 2. INTRA-SCALE CORRELATIONS
# ============================================================================

print("\n 2. INTRA-SCALE CORRELATIONS " "(Multi-item scales)")

scales = {
    "psqi": [c for c in numeric_cols if c.startswith("psqi")],
    "staya": [c for c in numeric_cols if c.startswith("staya")],
    "altman": [c for c in numeric_cols if c.startswith("altman")],
    "qidsr": [c for c in numeric_cols if c.startswith("qidsr")],
    "madrs": [c for c in numeric_cols if c.startswith("madrs")],
    "ymrs": [c for c in numeric_cols if c.startswith("ymrs")],
}


def compute_intra_scale_corr(df, items):
    """
    Computes average inter-item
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


for scale_name, items in scales.items():

    if len(items) >= 2:

        corr_real = compute_intra_scale_corr(real, items)

        corr_vae = compute_intra_scale_corr(vae_decoded, items)

        corr_diff = compute_intra_scale_corr(diff_decoded, items)

        if not np.isnan(corr_real):

            deterioration_vae = (
                (corr_vae - corr_real) / corr_real * 100 if corr_real > 0 else 0
            )

            deterioration_diff = (
                (corr_diff - corr_real) / corr_real * 100 if corr_real > 0 else 0
            )

            status = "❌" if abs(deterioration_diff) > 30 else "✅"

            print(
                f"{status} "
                f"{scale_name:10s} "
                f"({len(items):2d} items) | "
                f"Real: {corr_real:.3f} | "
                f"VAE: {corr_vae:.3f} "
                f"({deterioration_vae:+.1f}%) | "
                f"Diff: {corr_diff:.3f} "
                f"({deterioration_diff:+.1f}%)"
            )


# ============================================================================
# 3. VARIABLE VARIANCE
# ============================================================================

print("\n 3. VARIABLE VARIANCE")

var_real = []
var_vae = []
var_diff = []

for col in numeric_cols[:20]:

    try:
        vr = real[col].dropna().var()
        vv = vae_decoded[col].dropna().var()
        vd = diff_decoded[col].dropna().var()

        if vr > 0:
            var_real.append(vr)
            var_vae.append(vv)
            var_diff.append(vd)

    except:
        pass

print(f"Mean variance Real:      " f"{np.mean(var_real):.4f}")

print(
    f"Mean variance VAE:       "
    f"{np.mean(var_vae):.4f} "
    f"({(np.mean(var_vae)/np.mean(var_real)-1)*100:+.1f}%)"
)

print(
    f"Mean variance Diffusion: "
    f"{np.mean(var_diff):.4f} "
    f"({(np.mean(var_diff)/np.mean(var_real)-1)*100:+.1f}%)"
)
