"""
vae_latent_distribution_analysis.py

Analysis of the VAE latent distribution to diagnose variance-related issues.

This script evaluates whether the latent space learned by the VAE is well aligned
with the expected Gaussian prior N(0, I), or exhibits variance distortions that may
impact diffusion training and decoded sample quality.

Main analyses performed:

1. Global latent distribution statistics
   - Mean, standard deviation, range, and percentiles
   - Detects global latent over-dispersion or collapse

2. Per-dimension diagnostics
   - Measures latent variance dimension by dimension
   - Detects low-variance ("dead") or high-variance dimensions

3. Distribution shape analysis
   - Evaluates skewness and kurtosis
   - Checks deviation from Gaussian behavior

4. Extreme value analysis
   - Quantifies tail behavior and outlier frequency
   - Detects whether clipping or normalization may be needed
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

print("VAE LATENT DISTRIBUTION ANALYSIS")


latents = np.load("exp/vae/latents/AllSZ_latents_run2.npy")
print(f"\nLatents shape: " f"{latents.shape}")

# ============================================================================
# GLOBAL STATISTICS
# ============================================================================

print("\n GLOBAL STATISTICS")
print(f"Mean (global):     " f"{latents.mean():.4f}")
print(f"Std (global):      " f"{latents.std():.4f}")
print(f"Min:               " f"{latents.min():.4f}")
print(f"Max:               " f"{latents.max():.4f}")
print(f"Median:            " f"{np.median(latents):.4f}")


# ============================================================================
# PER-DIMENSION STATISTICS
# ============================================================================

print("\n PER-DIMENSION STATISTICS")

means = latents.mean(axis=0)
stds = latents.std(axis=0)
mins = latents.min(axis=0)
maxs = latents.max(axis=0)

print(f"Mean of means:     " f"{means.mean():.4f}")
print(f"Mean of stds:      " f"{stds.mean():.4f}")
print(f"Std of stds:       " f"{stds.std():.4f}")
print(f"Min std:           " f"{stds.min():.4f}")
print(f"Max std:           " f"{stds.max():.4f}")


# ============================================================================
# EXTREME VARIANCE DIMENSIONS
# ============================================================================

print("\n DIMENSIONS WITH EXTREME VARIANCE")

low_var_dims = np.where(stds < 0.5)[0]
high_var_dims = np.where(stds > 2.0)[0]

print(f"Dimensions with std < 0.5: " f"{len(low_var_dims)} / {latents.shape[1]}")
print(f"Dimensions with std > 2.0: " f"{len(high_var_dims)} / {latents.shape[1]}")

if len(low_var_dims) > 0:

    print("\nExamples of low-variance dimensions:")

    for dim in low_var_dims[:5]:

        print(
            f"  Dim {dim:3d}: "
            f"std={stds[dim]:.4f}, "
            f"range=[{mins[dim]:.2f}, {maxs[dim]:.2f}]"
        )


if len(high_var_dims) > 0:

    print("\nExamples of high-variance dimensions:")

    for dim in high_var_dims[:5]:

        print(
            f"  Dim {dim:3d}: "
            f"std={stds[dim]:.4f}, "
            f"range=[{mins[dim]:.2f}, {maxs[dim]:.2f}]"
        )


# ============================================================================
# PERCENTILES
# ============================================================================

print("\n PERCENTILES (Global)")

percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]

for p in percentiles:

    val = np.percentile(latents, p)

    print(f"P{p:2d}: " f"{val:7.4f}")


# ============================================================================
# DISTRIBUTION SHAPE
# ============================================================================

print("\n DISTRIBUTION SHAPE")

print(f"Skewness: " f"{skew(latents.flatten()):.4f} " "(0 = symmetric)")

print(f"Kurtosis: " f"{kurtosis(latents.flatten()):.4f} " "(0 = Gaussian)")


# ============================================================================
# EXTREME VALUES
# ============================================================================

extreme_low = (latents < -5).sum() / latents.size * 100

extreme_high = (latents > 5).sum() / latents.size * 100

outside_4 = ((latents < -4) | (latents > 4)).sum() / latents.size * 100

print(f"\nValues < -5: " f"{extreme_low:.2f}%")

print(f"Values > +5: " f"{extreme_high:.2f}%")

print(f"Values outside [-4,+4]: " f"{outside_4:.2f}%")
