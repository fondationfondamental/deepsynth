#!/usr/bin/env python3
"""
Analyze the best VAE latent space from metrics CSV.

This script:
1. Reads the AllSZ_run_metrics.csv file
2. Selects the run with the lowest score
3. Loads the corresponding latent .npy file
4. Runs comprehensive latent space quality analysis

Usage:
    python analyze_best_latent.py --metrics_csv exp/vae/AllSZ_run_metrics.csv --output_dir latent_analysis
"""

import argparse
import numpy as np
import pandas as pd
import torch
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from scripts.vae.latent_space_analysis import (
    compute_covariance_spectrum,
    compute_normality_tests,
    compute_mmd_to_normal,
    compute_wasserstein_to_normal,
    detect_holes_in_latent_space,
    detect_dead_dimensions,
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE


def load_best_latent_from_metrics(metrics_csv: str) -> tuple:
    """
    Load the best latent representation based on metrics CSV.

    Args:
        metrics_csv: Path to the metrics CSV file

    Returns:
        Tuple of (latents, best_run_info)
    """
    # Read metrics
    metrics_df = pd.read_csv(metrics_csv)

    print(f"Found {len(metrics_df)} runs in metrics file")
    print(f"Columns: {metrics_df.columns.tolist()}")

    # Find best run (lowest score)
    best_idx = metrics_df["score"].idxmin()
    best_run = metrics_df.iloc[best_idx]

    print(f"\n🏆 Best run: {best_run['run']}")
    print(f"   Score: {best_run['score']:.4f}")
    print(f"   Latent file: {best_run['latents_file']}")
    print(f"   z_dim: {best_run['z_dim']}")
    print(f"   KLD mean: {best_run['kld_mean']:.4f}")
    print(f"   Dead dims: {best_run['dead_dims']}")

    # Load latent file
    latents_path = best_run["latents_file"]
    if not os.path.exists(latents_path):
        raise FileNotFoundError(f"Latent file not found: {latents_path}")

    latents = np.load(latents_path)
    print(f"\n📊 Loaded latents: shape {latents.shape}")

    return latents, best_run


def analyze_latent_numpy(latents: np.ndarray, output_dir: str = None) -> dict:
    """
    Perform comprehensive latent space analysis on numpy array.

    Args:
        latents: Latent representations (n_samples, latent_dim)
        output_dir: Directory to save results

    Returns:
        Dict containing all metrics
    """
    print(f"\n{'='*60}")
    print("LATENT SPACE QUALITY ANALYSIS")
    print(f"{'='*60}")
    print(f"Analyzing {len(latents)} samples with {latents.shape[1]} dimensions")

    all_metrics = {}

    # 1. Covariance spectrum analysis with detailed eigenvalues
    print("\n1️⃣  Computing covariance spectrum...")
    cov_metrics = compute_covariance_spectrum(latents)
    all_metrics.update({f"cov_{k}": v for k, v in cov_metrics.items()})

    # Compute eigenvalues for detailed analysis
    cov_matrix = np.cov(latents.T)
    eigenvalues = np.linalg.eigvalsh(cov_matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]  # Sort descending

    # Store all eigenvalues
    for i, eigval in enumerate(eigenvalues):
        all_metrics[f"eigenvalue_{i+1}"] = eigval

    # Compute cumulative variance explained
    total_var = np.sum(eigenvalues)
    cumulative_var = np.cumsum(eigenvalues) / total_var

    # Find how many dimensions explain 90%, 95%, 99% of variance
    dims_90 = np.searchsorted(cumulative_var, 0.90) + 1
    dims_95 = np.searchsorted(cumulative_var, 0.95) + 1
    dims_99 = np.searchsorted(cumulative_var, 0.99) + 1

    all_metrics["dims_for_90pct_variance"] = dims_90
    all_metrics["dims_for_95pct_variance"] = dims_95
    all_metrics["dims_for_99pct_variance"] = dims_99
    all_metrics["effective_rank"] = np.exp(
        np.sum(eigenvalues / total_var * np.log(eigenvalues / total_var + 1e-12))
    )

    # Dominance metrics
    all_metrics["top1_variance_ratio"] = eigenvalues[0] / total_var
    all_metrics["top5_variance_ratio"] = np.sum(eigenvalues[:5]) / total_var
    all_metrics["top10_variance_ratio"] = np.sum(eigenvalues[:10]) / total_var

    print(f"   ✓ Condition number: {cov_metrics['cov_spectrum_condition_number']:.2f}")
    print(f"   ✓ Spectrum ratio: {cov_metrics['cov_spectrum_ratio']:.2f}")
    print(f"   ✓ Effective rank: {all_metrics['effective_rank']:.2f}")
    print(
        f"   ✓ Top eigenvalue explains: {all_metrics['top1_variance_ratio']*100:.2f}% of variance"
    )
    print(
        f"   ✓ Top 5 eigenvalues explain: {all_metrics['top5_variance_ratio']*100:.2f}% of variance"
    )
    print(
        f"   ✓ Top 10 eigenvalues explain: {all_metrics['top10_variance_ratio']*100:.2f}% of variance"
    )
    print(f"   ✓ Dims for 90% variance: {dims_90}/{latents.shape[1]}")
    print(f"   ✓ Dims for 95% variance: {dims_95}/{latents.shape[1]}")

    # 2. Normality tests
    print("\n2️⃣  Testing normality...")
    normality_metrics = compute_normality_tests(latents)
    all_metrics.update({f"normality_{k}": v for k, v in normality_metrics.items()})
    print(f"   ✓ KS p-value: {normality_metrics['ks_p_value']:.6f}")
    print(f"   ✓ Mean skewness: {normality_metrics['mean_skewness']:.4f}")
    print(f"   ✓ Mean kurtosis: {normality_metrics['mean_kurtosis']:.4f}")

    # 3. MMD to normal
    print("\n3️⃣  Computing MMD to normal distribution...")
    mmd_metrics = compute_mmd_to_normal(latents, n_samples=min(1000, len(latents)))
    all_metrics.update({f"mmd_{k}": v for k, v in mmd_metrics.items()})
    print(f"   ✓ Mean MMD: {mmd_metrics['mmd_mean']:.6f}")

    # 4. Wasserstein to normal
    print("\n4️⃣  Computing Wasserstein distance to prior...")
    wasserstein_metrics = compute_wasserstein_to_normal(latents)
    all_metrics.update({f"wasserstein_{k}": v for k, v in wasserstein_metrics.items()})
    print(f"   ✓ Mean Wasserstein: {wasserstein_metrics['mean_wasserstein']:.4f}")
    print(f"   ✓ Global Wasserstein: {wasserstein_metrics['global_wasserstein']:.4f}")

    # 5. Hole detection
    print("\n5️⃣  Detecting holes in latent space...")
    hole_metrics = detect_holes_in_latent_space(latents)
    all_metrics.update({f"hole_{k}": v for k, v in hole_metrics.items()})
    print(f"   ✓ Hole candidate ratio: {hole_metrics['hole_candidate_ratio']:.3f}")
    print(f"   ✓ Density CV: {hole_metrics['density_cv']:.3f}")

    # 6. Dead dimension detection
    print("\n6️⃣  Detecting dead dimensions...")
    dead_metrics = detect_dead_dimensions(latents)
    all_metrics.update({f"dead_{k}": v for k, v in dead_metrics.items()})
    print(f"   ✓ Dead dimensions: {dead_metrics['total_dead_dims']}/{latents.shape[1]}")
    print(f"   ✓ Active dimensions: {dead_metrics['active_dims']}")
    print(f"   ✓ Dead ratio: {dead_metrics['total_dead_ratio']:.3f}")

    # 8. Additional metrics
    info_capacity = np.sum(np.var(latents, axis=0))
    all_metrics["information_capacity"] = info_capacity
    print(f"\n8️⃣  Information capacity: {info_capacity:.3f}")

    # Print summary
    print(f"\n{'='*60}")
    print("QUALITY SUMMARY")
    print(f"{'='*60}")

    # Eigenvalue dominance assessment
    print("\n📊 EIGENVALUE SPECTRUM ANALYSIS:")
    if all_metrics["top1_variance_ratio"] > 0.3:
        print(
            f"   ⚠️  STRONG dominance: λ1 explains {all_metrics['top1_variance_ratio']*100:.1f}% of variance"
        )
        print("   → Risk for cross-modal collapse!")
    elif all_metrics["top1_variance_ratio"] > 0.15:
        print(
            f"   ⚠️  Moderate dominance: λ1 explains {all_metrics['top1_variance_ratio']*100:.1f}% of variance"
        )
    else:
        print(
            f"   ✅ Balanced spectrum: λ1 explains {all_metrics['top1_variance_ratio']*100:.1f}% of variance"
        )

    if dims_90 < latents.shape[1] * 0.5:
        print(f"   ⚠️  Only {dims_90}/{latents.shape[1]} dims needed for 90% variance")
        print("   → Many dimensions are underutilized")
    else:
        print(
            f"   ✅ Good dimension utilization: {dims_90}/{latents.shape[1]} dims for 90% variance"
        )

    effective_rank_ratio = all_metrics["effective_rank"] / latents.shape[1]
    if effective_rank_ratio < 0.5:
        print(
            f"   ⚠️  Low effective rank: {all_metrics['effective_rank']:.1f}/{latents.shape[1]} ({effective_rank_ratio*100:.1f}%)"
        )
    else:
        print(
            f"   ✅ Good effective rank: {all_metrics['effective_rank']:.1f}/{latents.shape[1]} ({effective_rank_ratio*100:.1f}%)"
        )

    # Normality assessment
    print("\n🔍 NORMALITY TESTS:")
    ks_p = normality_metrics["ks_p_value"]
    if ks_p > 0.05:
        print("   ✅ Latent space appears normally distributed (KS test)")
    else:
        print("   ❌ Latent space deviates from normal distribution")

    # Dead dimensions assessment
    dead_ratio = dead_metrics["total_dead_ratio"]
    if dead_ratio < 0.1:
        print("✅ Few dead dimensions detected")
    elif dead_ratio < 0.3:
        print("⚠️  Moderate number of dead dimensions")
    else:
        print("❌ Many dead dimensions - consider reducing latent size")

    # Information capacity
    if info_capacity > latents.shape[1] * 0.5:
        print("✅ Good information capacity")
    else:
        print("⚠️  Low information capacity")

    # Hole detection
    hole_ratio = hole_metrics["hole_candidate_ratio"]
    if hole_ratio < 0.1:
        print("✅ Few holes detected in latent space")
    else:
        print("⚠️  Potential holes in latent space")

    # Generate visualizations if output directory specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n📊 Generating visualizations...")

        # 1. Latent dimension distributions
        plt.figure(figsize=(15, 10))
        n_dims = min(latents.shape[1], 16)
        for i in range(n_dims):
            plt.subplot(4, 4, i + 1)
            plt.hist(latents[:, i], bins=50, alpha=0.7, density=True, edgecolor="black")

            # Overlay standard normal
            x = np.linspace(-4, 4, 100)
            plt.plot(
                x,
                np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
                "r--",
                linewidth=2,
                label="N(0,1)",
            )

            plt.title(f"Dim {i}", fontsize=10)
            plt.axvline(0, color="red", linestyle="--", alpha=0.3)
            if i == 0:
                plt.legend(fontsize=8)

        plt.suptitle(
            "Latent Dimension Distributions vs Standard Normal",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(
            f"{output_dir}/latent_distributions.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"   ✓ Saved: {output_dir}/latent_distributions.png")

        # 2. Correlation matrix
        plt.figure(figsize=(10, 8))
        corr_matrix = np.corrcoef(latents.T)
        sns.heatmap(
            corr_matrix,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            cbar_kws={"label": "Correlation"},
        )
        plt.title("Latent Dimension Correlation Matrix", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(
            f"{output_dir}/correlation_matrix.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"   ✓ Saved: {output_dir}/correlation_matrix.png")

        # 3. Variance per dimension
        plt.figure(figsize=(12, 5))
        dim_vars = np.var(latents, axis=0)
        plt.subplot(1, 2, 1)
        plt.bar(range(len(dim_vars)), dim_vars, alpha=0.7, edgecolor="black")
        plt.axhline(1.0, color="red", linestyle="--", label="Expected (1.0)")
        plt.xlabel("Dimension")
        plt.ylabel("Variance")
        plt.title("Variance per Latent Dimension")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.bar(
            range(len(dim_vars)), np.sort(dim_vars)[::-1], alpha=0.7, edgecolor="black"
        )
        plt.axhline(1.0, color="red", linestyle="--", label="Expected (1.0)")
        plt.xlabel("Dimension (sorted)")
        plt.ylabel("Variance")
        plt.title("Sorted Variance per Dimension")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/variance_analysis.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"   ✓ Saved: {output_dir}/variance_analysis.png")

        # 3b. Eigenvalue spectrum plot (λ1...λ64)
        plt.figure(figsize=(15, 10))

        # Plot 1: All eigenvalues
        plt.subplot(2, 2, 1)
        plt.plot(
            range(1, len(eigenvalues) + 1), eigenvalues, "o-", linewidth=2, markersize=4
        )
        plt.xlabel("Eigenvalue Index", fontsize=12)
        plt.ylabel("Eigenvalue (λᵢ)", fontsize=12)
        plt.title(
            "Covariance Spectrum: All Eigenvalues", fontsize=14, fontweight="bold"
        )
        plt.grid(True, alpha=0.3)
        plt.yscale("log")

        # Plot 2: Top 20 eigenvalues
        plt.subplot(2, 2, 2)
        top_n = min(20, len(eigenvalues))
        plt.bar(range(1, top_n + 1), eigenvalues[:top_n], alpha=0.7, edgecolor="black")
        plt.xlabel("Eigenvalue Index", fontsize=12)
        plt.ylabel("Eigenvalue (λᵢ)", fontsize=12)
        plt.title(f"Top {top_n} Eigenvalues", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3, axis="y")

        # Plot 3: Cumulative variance explained
        plt.subplot(2, 2, 3)
        plt.plot(range(1, len(cumulative_var) + 1), cumulative_var * 100, linewidth=2)
        plt.axhline(90, color="red", linestyle="--", alpha=0.7, label="90%")
        plt.axhline(95, color="orange", linestyle="--", alpha=0.7, label="95%")
        plt.axhline(99, color="green", linestyle="--", alpha=0.7, label="99%")
        plt.axvline(dims_90, color="red", linestyle=":", alpha=0.5)
        plt.axvline(dims_95, color="orange", linestyle=":", alpha=0.5)
        plt.xlabel("Number of Dimensions", fontsize=12)
        plt.ylabel("Cumulative Variance Explained (%)", fontsize=12)
        plt.title("Cumulative Variance Explained", fontsize=14, fontweight="bold")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot 4: Eigenvalue ratios (λᵢ/λ₁)
        plt.subplot(2, 2, 4)
        eigenvalue_ratios = eigenvalues / eigenvalues[0]
        plt.plot(
            range(1, len(eigenvalue_ratios) + 1),
            eigenvalue_ratios,
            "o-",
            linewidth=2,
            markersize=4,
        )
        plt.xlabel("Eigenvalue Index", fontsize=12)
        plt.ylabel("λᵢ / λ₁", fontsize=12)
        plt.title(
            "Eigenvalue Ratios (normalized by λ₁)", fontsize=14, fontweight="bold"
        )
        plt.grid(True, alpha=0.3)
        plt.yscale("log")

        plt.tight_layout()
        plt.savefig(
            f"{output_dir}/eigenvalue_spectrum.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"   ✓ Saved: {output_dir}/eigenvalue_spectrum.png")

        # 3c. Detailed eigenvalue table (top 20)
        eigenvalue_df = pd.DataFrame(
            {
                "Index": range(1, min(21, len(eigenvalues) + 1)),
                "Eigenvalue": eigenvalues[:20],
                "Variance_Explained_%": (eigenvalues[:20] / total_var * 100),
                "Cumulative_%": cumulative_var[:20] * 100,
                "Ratio_to_λ1": eigenvalue_ratios[:20],
            }
        )
        eigenvalue_df.to_csv(f"{output_dir}/eigenvalue_spectrum.csv", index=False)
        print(f"   ✓ Saved: {output_dir}/eigenvalue_spectrum.csv")

        # 4. 2D projections
        if latents.shape[1] >= 2:
            plt.figure(figsize=(15, 5))

            # First two dimensions
            plt.subplot(1, 3, 1)
            plt.scatter(latents[:, 0], latents[:, 1], alpha=0.5, s=1)
            plt.xlabel("Latent Dim 0")
            plt.ylabel("Latent Dim 1")
            plt.title("First Two Dimensions")
            plt.grid(True, alpha=0.3)

            # Highest variance dimensions
            top_dims = np.argsort(dim_vars)[::-1][:2]
            plt.subplot(1, 3, 2)
            plt.scatter(
                latents[:, top_dims[0]], latents[:, top_dims[1]], alpha=0.5, s=1
            )
            plt.xlabel(f"Latent Dim {top_dims[0]}")
            plt.ylabel(f"Latent Dim {top_dims[1]}")
            plt.title("Top 2 Variance Dimensions")
            plt.grid(True, alpha=0.3)

            # t-SNE projection
            if len(latents) > 100:
                print(f"   ⏳ Computing t-SNE projection...")
                tsne = TSNE(
                    n_components=2,
                    random_state=42,
                    perplexity=min(30, len(latents) - 1),
                )
                latents_tsne = tsne.fit_transform(latents[:5000])

                plt.subplot(1, 3, 3)
                plt.scatter(latents_tsne[:, 0], latents_tsne[:, 1], alpha=0.5, s=1)
                plt.xlabel("t-SNE 1")
                plt.ylabel("t-SNE 2")
                plt.title("t-SNE Projection")
                plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(
                f"{output_dir}/latent_projections.png", dpi=150, bbox_inches="tight"
            )
            plt.close()
            print(f"   ✓ Saved: {output_dir}/latent_projections.png")

        # Save metrics to CSV
        metrics_df = pd.DataFrame([all_metrics])
        metrics_df.to_csv(f"{output_dir}/latent_quality_metrics.csv", index=False)
        print(f"   ✓ Saved: {output_dir}/latent_quality_metrics.csv")

        # Save summary report
        with open(f"{output_dir}/quality_report.txt", "w") as f:
            f.write("=" * 60 + "\n")
            f.write("LATENT SPACE QUALITY REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Latent dimensions: {latents.shape[1]}\n")
            f.write(f"Number of samples: {len(latents)}\n\n")

            f.write("EIGENVALUE SPECTRUM:\n")
            f.write(f"  Top eigenvalue (λ1): {eigenvalues[0]:.4f}\n")
            f.write(
                f"  λ1 variance ratio: {all_metrics['top1_variance_ratio']*100:.2f}%\n"
            )
            f.write(
                f"  Top 5 variance ratio: {all_metrics['top5_variance_ratio']*100:.2f}%\n"
            )
            f.write(
                f"  Top 10 variance ratio: {all_metrics['top10_variance_ratio']*100:.2f}%\n"
            )
            f.write(
                f"  Effective rank: {all_metrics['effective_rank']:.2f}/{latents.shape[1]}\n"
            )
            f.write(f"  Dims for 90% variance: {dims_90}/{latents.shape[1]}\n")
            f.write(f"  Dims for 95% variance: {dims_95}/{latents.shape[1]}\n")
            f.write(f"  Dims for 99% variance: {dims_99}/{latents.shape[1]}\n\n")

            f.write("NORMALITY TESTS:\n")
            f.write(f"  KS test p-value: {normality_metrics['ks_p_value']:.6f}\n")
            f.write(f"  Mean skewness: {normality_metrics['mean_skewness']:.4f}\n")
            f.write(f"  Mean kurtosis: {normality_metrics['mean_kurtosis']:.4f}\n\n")

            f.write("DISTANCE TO PRIOR:\n")
            f.write(f"  Mean MMD: {mmd_metrics['mmd_mean']:.6f}\n")
            f.write(
                f"  Mean Wasserstein: {wasserstein_metrics['mean_wasserstein']:.4f}\n\n"
            )

            f.write("DIMENSION ANALYSIS:\n")
            f.write(
                f"  Active dimensions: {dead_metrics['active_dims']}/{latents.shape[1]}\n"
            )
            f.write(f"  Dead ratio: {dead_metrics['total_dead_ratio']:.3f}\n")
            f.write(f"  Information capacity: {info_capacity:.3f}\n\n")

            f.write("GEOMETRY:\n")
            f.write(
                f"  Hole candidate ratio: {hole_metrics['hole_candidate_ratio']:.3f}\n"
            )
            f.write(f"  Density CV: {hole_metrics['density_cv']:.3f}\n")
            f.write(
                f"  Condition number: {cov_metrics['cov_spectrum_condition_number']:.2f}\n\n"
            )

            f.write("QUALITY ASSESSMENT:\n")

            # Eigenvalue dominance
            if all_metrics["top1_variance_ratio"] > 0.3:
                f.write(
                    f"  ✗ STRONG eigenvalue dominance (λ1: {all_metrics['top1_variance_ratio']*100:.1f}%)\n"
                )
                f.write("     → High risk for cross-modal collapse\n")
            elif all_metrics["top1_variance_ratio"] > 0.15:
                f.write(
                    f"  ~ Moderate eigenvalue dominance (λ1: {all_metrics['top1_variance_ratio']*100:.1f}%)\n"
                )
            else:
                f.write(
                    f"  ✓ Balanced eigenvalue spectrum (λ1: {all_metrics['top1_variance_ratio']*100:.1f}%)\n"
                )

            if ks_p > 0.05:
                f.write("  ✓ Normally distributed\n")
            else:
                f.write("  ✗ Deviates from normal\n")

            if dead_ratio < 0.1:
                f.write("  ✓ Few dead dimensions\n")
            elif dead_ratio < 0.3:
                f.write("  ~ Moderate dead dimensions\n")
            else:
                f.write("  ✗ Many dead dimensions\n")

            if info_capacity > latents.shape[1] * 0.5:
                f.write("  ✓ Good information capacity\n")
            else:
                f.write("  ~ Low information capacity\n")

            if hole_ratio < 0.1:
                f.write("  ✓ Few holes detected\n")
            else:
                f.write("  ~ Potential holes present\n")

        print(f"   ✓ Saved: {output_dir}/quality_report.txt")
        print(f"\n📁 All results saved to: {output_dir}/")

    return all_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Analyze best VAE latent space from metrics CSV"
    )
    parser.add_argument(
        "--metrics_csv",
        type=str,
        default="exp/vae/AllSZ_run_metrics.csv",
        help="Path to metrics CSV file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="latent_quality_analysis",
        help="Output directory for results",
    )

    args = parser.parse_args()

    # Load best latent
    latents, best_run = load_best_latent_from_metrics(args.metrics_csv)

    # Analyze
    metrics = analyze_latent_numpy(latents, args.output_dir)

    print(f"\n{'='*60}")
    print("✅ ANALYSIS COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
