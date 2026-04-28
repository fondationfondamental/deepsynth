"""
latent_distribution_comparison.py

Compares diffusion-generated latent samples against original VAE latent representations.

This script evaluates whether the diffusion model reproduces the latent distribution
learned by the VAE or introduces distortions that may degrade decoded synthetic data.

Main analyses performed:

1. Latent distribution comparison
   - Compares mean, variance, range, and distributional spread
   - Detects over-dispersion or under-dispersion in diffusion latents

2. Variance consistency diagnostics
   - Measures variance ratio between diffusion and VAE latent spaces
   - Flags latent inflation or collapse

3. Percentile distribution analysis
   - Compares quantiles to identify tail distortions

4. Extreme value analysis
   - Measures frequency of outlier latent values
   - Detects abnormal sampling behavior
"""

import numpy as np
import pandas as pd
import os

print("LATENT COMPARISON: VAE vs DIFFUSION")

# ============================================================================
# LOAD LATENTS
# ============================================================================

vae_latents = np.load("exp/vae/latents/AllSZ_latents_run2.npy")

print(f"\nVAE latents shape: " f"{vae_latents.shape}")

# Search for diffusion-generated latents
diff_latents_path = None

for root, dirs, files in os.walk("exp/diffusion/run"):
    for file in files:

        if "sampled_latents" in file and file.endswith(".npy"):
            diff_latents_path = os.path.join(root, file)
            break

    if diff_latents_path:
        break


if diff_latents_path:

    diff_latents = np.load(diff_latents_path)

    print(f"Diffusion latents path: " f"{diff_latents_path}")
    print(f"Diffusion latents shape: " f"{diff_latents.shape}")

else:

    print("Diffusion latents not found")

    for i in range(1, 10):

        path = f"exp/diffusion/run/run{i}/" "sampled_latents.npy"

        if os.path.exists(path):

            diff_latents = np.load(path)
            diff_latents_path = path

            print(f"Diffusion latents path: {path}")

            print(f"Diffusion latents shape: " f"{diff_latents.shape}")
            break

    if not diff_latents_path:

        print("Unable to locate diffusion latents")

        print("\nAvailable .npy files in " "exp/diffusion/run:")

        for root, dirs, files in os.walk("exp/diffusion/run"):
            for file in files:
                if file.endswith(".npy"):
                    print(f"  {os.path.join(root,file)}")

        exit(1)


# ============================================================================
# COMPARATIVE STATISTICS
# ============================================================================

print("\n COMPARATIVE STATISTICS")

print("\nVAE Latents:")
print(f"  Mean: {vae_latents.mean():.4f}")
print(f"  Std:  {vae_latents.std():.4f}")
print(f"  Min:  {vae_latents.min():.4f}")
print(f"  Max:  {vae_latents.max():.4f}")

print("\nDiffusion Latents:")
print(f"  Mean: {diff_latents.mean():.4f}")
print(f"  Std:  {diff_latents.std():.4f}")
print(f"  Min:  {diff_latents.min():.4f}")
print(f"  Max:  {diff_latents.max():.4f}")


# ============================================================================
# DIFFERENCE ANALYSIS
# ============================================================================

print("\n DIFFERENCE ANALYSIS")

std_ratio = diff_latents.std() / vae_latents.std()

print(f"\nVariance ratio (Diff/VAE): " f"{std_ratio:.2f}x")

if std_ratio > 1.5:

    print("🔴 PROBLEM: Diffusion generates latents " "with TOO MUCH variance")

    print(f"   → Diffusion variance: " f"{diff_latents.std():.4f}")

    print(f"   → VAE variance:       " f"{vae_latents.std():.4f}")

    print(f"   → Ratio:              " f"{std_ratio:.2f}x")

elif std_ratio < 0.7:

    print("⚠️ Diffusion generates latents " "with too little variance")

else:
    print("✅ Diffusion latent variance is appropriate")


# ============================================================================
# PERCENTILES
# ============================================================================

print("\n PERCENTILES")

print("\n           VAE      Diffusion")

for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:

    vae_p = np.percentile(vae_latents, p)

    diff_p = np.percentile(diff_latents, p)

    print(f"P{p:2d}: " f"{vae_p:7.3f} " f"{diff_p:7.3f}")


# ============================================================================
# EXTREME VALUES
# ============================================================================

print("\n EXTREME VALUES")

for threshold in [3, 4, 5]:

    vae_extreme = (
        ((vae_latents < -threshold) | (vae_latents > threshold)).sum()
        / vae_latents.size
        * 100
    )

    diff_extreme = (
        ((diff_latents < -threshold) | (diff_latents > threshold)).sum()
        / diff_latents.size
        * 100
    )

    print(
        f"Outside [-{threshold}, +{threshold}]: "
        f"VAE: {vae_extreme:.2f}% | "
        f"Diffusion: {diff_extreme:.2f}%"
    )
