"""
analyse_vae_improvements.py

Detailed analysis of the Variational Autoencoder to identify improvement opportunities.

This script compares real data, VAE-generated synthetic data, and diffusion-generated synthetic data
to assess the VAE performance across several dimensions:

1. Variance preservation:
   Detects whether the VAE suffers from excessive compression and loses variability.

2. Variable-level performance comparison:
   Identifies where diffusion improves the VAE the most using Wasserstein distance.

3. Strong-performing variables:
   Highlights variables already well modeled by the VAE.

4. Correlation structure preservation:
   Evaluates how well the VAE preserves dependencies between variables.

"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, pearsonr

print("VAE ANALYSIS")

real = pd.read_csv("data/AllSZ_processed_test2.csv", skiprows=[1])
vae_decoded = pd.read_csv("exp/vae/synth_vae_best_encoded.csv", skiprows=[1])
diff_decoded = pd.read_csv(
    "exp/diffusion/synth_diffusion_best_encoded.csv", skiprows=[1]
)

for df in [real, vae_decoded, diff_decoded]:
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

numeric_cols = [
    c for c in vae_decoded.columns if c in real.columns and c in diff_decoded.columns
]
numeric_cols = [c for c in numeric_cols if c != "usubjid"]

# ============================================================================
# 1. VARIANCE ISSUE
# ============================================================================

print("\n" + "1. Variance Analysis")

print("\n" + "Variance per variable (sample):")
print(f"{'Variable':<30s} | {'Real Std':>9s} | {'VAE Std':>9s} | {'Ratio':>7s} | Loss")
print("-" * 75)

var_ratios = []

for col in numeric_cols[:15]:
    r_std = real[col].std()
    v_std = vae_decoded[col].std()

    if r_std > 0:
        ratio = v_std / r_std
        var_ratios.append(ratio)

        loss = (1 - ratio) * 100
        status = "✅" if ratio > 0.9 else "⚠️" if ratio > 0.7 else "❌"

        print(
            f"{col:<30s} | "
            f"{r_std:9.4f} | "
            f"{v_std:9.4f} | "
            f"{ratio:6.2f}x | "
            f"{loss:+5.1f}% {status}"
        )

print(
    f"\n{'MEAN':<30s} | {'':>9s} | {'':>9s} | "
    f"{np.mean(var_ratios):6.2f}x | "
    f"{(1-np.mean(var_ratios))*100:+5.1f}%"
)

if np.mean(var_ratios) < 0.85:
    print("\n BIG PROBLEM: The VAE is losing variance (excessive compression)")
    print(f"   → Average loss: {(1-np.mean(var_ratios))*100:.1f}%")

elif np.mean(var_ratios) < 0.95:
    print("\n The VAE loses some variance")
    print(f"   → Average loss: {(1-np.mean(var_ratios))*100:.1f}%")

else:
    print("\n Variance is well preserved")


# ============================================================================
# 2. VARIABLES WHERE DIFFUSION IMPROVES THE MOST
# ============================================================================

print("\n" + "2. VARIABLES WHERE DIFFUSION IMPROVES THE VAE THE MOST")

print("\nTop 10 improvements from diffusion:")
print(f"{'Variable':<30s} | {'VAE W1':>8s} | {'Diff W1':>8s} | {'Improvement':>13s}")
print("-" * 75)

improvements = []

for col in numeric_cols:
    try:
        real_vals = real[col].dropna().values
        vae_vals = vae_decoded[col].dropna().values
        diff_vals = diff_decoded[col].dropna().values

        if len(real_vals) > 10 and len(vae_vals) > 10 and len(diff_vals) > 10:

            w1_v = wasserstein_distance(real_vals, vae_vals)
            w1_d = wasserstein_distance(real_vals, diff_vals)

            improvement = ((w1_v - w1_d) / w1_v * 100) if w1_v > 0 else 0

            improvements.append((col, w1_v, w1_d, improvement))
    except:
        pass

improvements.sort(key=lambda x: x[3], reverse=True)

for col, w1_v, w1_d, imp in improvements[:10]:
    print(f"{col:<30s} | " f"{w1_v:8.4f} | " f"{w1_d:8.4f} | " f"{imp:+12.1f}%")


# ============================================================================
# 3. VARIABLES WHERE THE VAE ALREADY PERFORMS WELL
# ============================================================================

print("\n" + "3. VARIABLES WHERE THE VAE ALREADY PERFORMS WELL")

print("\nVariables with low W1 distance (VAE already strong):")
print(f"{'Variable':<30s} | {'VAE W1':>8s} | {'Diff W1':>8s} | {'Δ':>8s}")
print("-" * 70)

improvements.sort(key=lambda x: x[1])

for col, w1_v, w1_d, imp in improvements[:10]:
    delta = w1_d - w1_v
    status = "✅" if delta < 0 else "⚠️"

    print(
        f"{col:<30s} | " f"{w1_v:8.4f} | " f"{w1_d:8.4f} | " f"{delta:+7.4f} {status}"
    )


# ============================================================================
# 4. CORRELATION ANALYSIS
# ============================================================================

print("\n" + "4. CORRELATION ANALYSIS")

real_corr = real[numeric_cols].corr()
vae_corr = vae_decoded[numeric_cols].corr()
diff_corr = diff_decoded[numeric_cols].corr()

mask = ~np.eye(len(numeric_cols), dtype=bool)

real_corr_vals = np.abs(real_corr.values[mask])

vae_corr_vals = np.abs(vae_corr.values[mask])

diff_corr_vals = np.abs(diff_corr.values[mask])

print("\nAverage correlation (absolute value):")
print(f"  Real:      {real_corr_vals.mean():.4f}")
print(
    f"  VAE:       {vae_corr_vals.mean():.4f} "
    f"({(vae_corr_vals.mean()/real_corr_vals.mean()-1)*100:+.1f}%)"
)
print(
    f"  Diffusion: {diff_corr_vals.mean():.4f} "
    f"({(diff_corr_vals.mean()/real_corr_vals.mean()-1)*100:+.1f}%)"
)

corr_vae_real, _ = pearsonr(real_corr_vals, vae_corr_vals)

corr_diff_real, _ = pearsonr(real_corr_vals, diff_corr_vals)

print("\nCorrelation structure preservation:")
print(f"  VAE vs Real:       {corr_vae_real:.4f}")
print(f"  Diffusion vs Real: {corr_diff_real:.4f}")

if corr_vae_real < 0.85:
    print("\n⚠️ The VAE does not preserve correlation structure well")
else:
    print("\n✅ The VAE preserves correlation structure well")


# ============================================================================
# 5. SPECIFIC RECOMMENDATIONS
# ============================================================================

print("\n" + "5. VAE IMPROVEMENT RECOMMENDATIONS")

print("\nDIAGNOSTIC:")

avg_var_ratio = np.mean(var_ratios)

avg_improvement = np.mean([x[3] for x in improvements])

print(f"  • Average variance loss: {(1-avg_var_ratio)*100:.1f}%")
print(f"  • Average improvement from diffusion: {avg_improvement:.1f}%")
print(f"  • VAE vs Real correlation: {corr_vae_real:.4f}")
