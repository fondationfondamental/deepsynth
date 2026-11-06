"""
correlation_preservation_analysis.py

Detailed analysis of correlation structure preservation in synthetic data generation.

This script compares real data, VAE-generated synthetic data, and diffusion-generated
synthetic data to evaluate how well dependency structures between variables are preserved.

Main analyses performed:

1. Global correlation statistics
   - Mean and maximum pairwise correlations
   - Number of strong correlations preserved

2. Correlation preservation quality
   - Measures deviations between synthetic and real correlation matrices
   - Quantifies average and worst correlation reconstruction errors

3. Variable-pair diagnostics
   - Identifies pairs with the largest correlation losses
   - Highlights where VAE or diffusion struggle most

4. Structural similarity assessment
   - Computes correlation between entire correlation matrices
   - Evaluates whether synthetic models preserve global dependency patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data

real_data = pd.read_csv("data/AllSZ_processed_test2.csv", low_memory=False)
vae_data = pd.read_csv("exp/vae/synth_vae_best_encoded.csv", low_memory=False)
diff_data = pd.read_csv(
    "exp/diffusion/synth_diffusion_best_encoded.csv", low_memory=False
)
real_data = real_data.iloc[1:]
vae_data = vae_data.iloc[1:]
diff_data = diff_data.iloc[1:]

real_numeric = real_data.apply(pd.to_numeric, errors="coerce")
vae_numeric = vae_data.apply(pd.to_numeric, errors="coerce")
diff_numeric = diff_data.apply(pd.to_numeric, errors="coerce")

# Compute correlation matrices

real_corr = real_numeric.corr()
vae_corr = vae_numeric.corr()
diff_corr = diff_numeric.corr()

common_cols = real_corr.columns.intersection(vae_corr.columns).intersection(
    diff_corr.columns
)
real_corr = real_corr.loc[common_cols, common_cols]
vae_corr = vae_corr.loc[common_cols, common_cols]
diff_corr = diff_corr.loc[common_cols, common_cols]

print("CORRELATION ANALYSIS")
print(f"\nNumber of analyzed columns: {len(common_cols)}")


# ============================================================================
# GLOBAL STATISTICS
# ============================================================================

print("\n GLOBAL STATISTICS")

# Extract off-diagonal correlations
mask = np.triu(np.ones_like(real_corr, dtype=bool), k=1)

real_corr_values = real_corr.where(mask).stack().values
vae_corr_values = vae_corr.where(mask).stack().values
diff_corr_values = diff_corr.where(mask).stack().values

print("\nMean correlations (off-diagonal):")
print(f"  Real data:          " f"{np.abs(real_corr_values).mean():.4f}")
print(f"  Decoded VAE:        " f"{np.abs(vae_corr_values).mean():.4f}")
print(f"  Decoded diffusion:  " f"{np.abs(diff_corr_values).mean():.4f}")

print("\nMaximum correlations (off-diagonal):")
print(f"  Real data:          " f"{np.abs(real_corr_values).max():.4f}")
print(f"  Decoded VAE:        " f"{np.abs(vae_corr_values).max():.4f}")
print(f"  Decoded diffusion:  " f"{np.abs(diff_corr_values).max():.4f}")

# Strong correlations (>0.5)
real_strong = (np.abs(real_corr_values) > 0.5).sum()
vae_strong = (np.abs(vae_corr_values) > 0.5).sum()
diff_strong = (np.abs(diff_corr_values) > 0.5).sum()

print("\nNumber of strong correlations (|r| > 0.5):")
print(f"  Real data:          {real_strong}")
print(f"  Decoded VAE:        {vae_strong}")
print(f"  Decoded diffusion:  {diff_strong}")


# ============================================================================
# CORRELATION PRESERVATION
# ============================================================================

print("\n CORRELATION PRESERVATION")

diff_vae_real = np.abs(vae_corr - real_corr).where(mask).stack()

diff_diff_real = np.abs(diff_corr - real_corr).where(mask).stack()

print("\nAverage difference |corr_synth - corr_real|:")
print(f"  VAE vs Real:        " f"{diff_vae_real.mean():.4f}")

print(f"  Diffusion vs Real:  " f"{diff_diff_real.mean():.4f}")

print("\nMaximum difference |corr_synth - corr_real|:")
print(f"  VAE vs Real:        " f"{diff_vae_real.max():.4f}")

print(f"  Diffusion vs Real:  " f"{diff_diff_real.max():.4f}")


# ============================================================================
# TOP CORRELATION LOSSES
# ============================================================================

print("\nTOP 10 VARIABLE PAIRS WITH LARGEST CORRELATION LOSS (VAE)")

top_vae_loss = diff_vae_real.nlargest(10)

for (col1, col2), diff in top_vae_loss.items():

    real_val = real_corr.loc[col1, col2]
    vae_val = vae_corr.loc[col1, col2]

    print(
        f"{col1[:25]:25s} <-> {col2[:25]:25s}: "
        f"Real={real_val:6.3f}, "
        f"VAE={vae_val:6.3f}, "
        f"Diff={diff:.3f}"
    )


print("\nTOP 10 VARIABLE PAIRS WITH LARGEST CORRELATION LOSS (DIFFUSION)")

top_diff_loss = diff_diff_real.nlargest(10)

for (col1, col2), diff in top_diff_loss.items():

    real_val = real_corr.loc[col1, col2]
    diff_val = diff_corr.loc[col1, col2]

    print(
        f"{col1[:25]:25s} <-> {col2[:25]:25s}: "
        f"Real={real_val:6.3f}, "
        f"Diffusion={diff_val:6.3f}, "
        f"Diff={diff:.3f}"
    )


# ============================================================================
# GLOBAL STRUCTURAL SIMILARITY
# ============================================================================

print("\nGLOBAL CORRELATION BETWEEN MATRICES")

corr_vae_real = np.corrcoef(real_corr_values, vae_corr_values)[0, 1]

corr_diff_real = np.corrcoef(real_corr_values, diff_corr_values)[0, 1]

print("Correlation between correlation matrices:")
print(f"  VAE vs Real:        " f"{corr_vae_real:.4f}")

print(f"  Diffusion vs Real:  " f"{corr_diff_real:.4f}")


# ============================================================================
# CONCLUSION
# ============================================================================

print("\nCONCLUSION")

if corr_vae_real < 0.7:
    print("❌ VAE does NOT preserve correlations well (r < 0.7)")
else:
    print("✅ VAE preserves correlations well")

if corr_diff_real < 0.7:
    print("❌ Diffusion does NOT preserve correlations well (r < 0.7)")
else:
    print("✅ Diffusion preserves correlations well")

if corr_diff_real < corr_vae_real:

    degradation = ((corr_vae_real - corr_diff_real) / corr_vae_real) * 100

    print(
        f"\n⚠️ Diffusion degrades correlations "
        f"by {degradation:.1f}% relative to the VAE"
    )
