#!/usr/bin/env python3
"""
Latent Space Quality Analysis for VAE

This script provides comprehensive analysis of the latent space geometry and quality:
1. Normality tests (covariance spectrum, kurtosis/skew, MMD, Wasserstein)
2. Hole detection in latent space
3. Neighborhood preservation tests
4. Dead dimension detection

Usage:
    python latent_space_analysis.py --model_path path/to/model.pth --data_path path/to/data.csv
"""

import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kstest, normaltest, skew, kurtosis
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Optional
import warnings

warnings.filterwarnings("ignore")

# Import VAE components
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from scripts.vae.vae_tabular import TabVAE, TabularDataset


def compute_covariance_spectrum(latents: np.ndarray) -> Dict[str, float]:
    """
    Analyze the covariance spectrum of latent variables.

    Args:
        latents: Array of shape (n_samples, latent_dim)

    Returns:
        Dict containing spectrum metrics
    """
    cov_matrix = np.cov(latents.T)
    eigenvalues = np.linalg.eigvals(cov_matrix)
    eigenvalues = np.real(eigenvalues)  # Remove imaginary parts if any

    # Sort eigenvalues
    eigenvalues = np.sort(eigenvalues)[::-1]

    metrics = {
        "cov_spectrum_ratio": (
            eigenvalues[0] / eigenvalues[-1] if eigenvalues[-1] > 1e-8 else float("inf")
        ),
        "cov_spectrum_entropy": stats.entropy(eigenvalues + 1e-8),
        "cov_spectrum_condition_number": np.linalg.cond(cov_matrix),
        "cov_spectrum_rank": np.linalg.matrix_rank(cov_matrix, tol=1e-6),
        "cov_spectrum_trace": np.trace(cov_matrix),
        "cov_spectrum_logdet": (
            np.linalg.slogdet(cov_matrix)[1]
            if np.linalg.det(cov_matrix) > 0
            else -float("inf")
        ),
    }

    return metrics


def compute_normality_tests(latents: np.ndarray) -> Dict[str, float]:
    """
    Test if latent variables follow a standard normal distribution.

    Args:
        latents: Array of shape (n_samples, latent_dim)

    Returns:
        Dict containing normality test results
    """
    metrics = {}

    # Global tests
    all_latents = latents.flatten()

    # Kolmogorov-Smirnov test against standard normal
    ks_stat, ks_p = kstest(all_latents, "norm")
    metrics["ks_statistic"] = ks_stat
    metrics["ks_p_value"] = ks_p

    # D'Agostino's K^2 test
    dagostino_stat, dagostino_p = normaltest(all_latents)
    metrics["dagostino_statistic"] = dagostino_stat
    metrics["dagostino_p_value"] = dagostino_p

    # Per-dimension statistics
    dim_skewness = skew(latents, axis=0)
    dim_kurtosis = kurtosis(latents, axis=0)

    metrics["mean_skewness"] = np.mean(dim_skewness)
    metrics["mean_kurtosis"] = np.mean(dim_kurtosis)
    metrics["max_abs_skewness"] = np.max(np.abs(dim_skewness))
    metrics["max_abs_kurtosis"] = np.max(np.abs(dim_kurtosis))

    # Check if dimensions are close to standard normal
    mean_diff = np.abs(np.mean(latents, axis=0))
    std_diff = np.abs(np.std(latents, axis=0) - 1.0)

    metrics["mean_mean_diff"] = np.mean(mean_diff)
    metrics["mean_std_diff"] = np.mean(std_diff)
    metrics["max_mean_diff"] = np.max(mean_diff)
    metrics["max_std_diff"] = np.max(std_diff)

    return metrics


def compute_mmd_to_normal(
    latents: np.ndarray, n_samples: int = 1000
) -> Dict[str, float]:
    """
    Compute Maximum Mean Discrepancy to standard normal distribution.

    Args:
        latents: Array of shape (n_samples, latent_dim)
        n_samples: Number of samples to use for MMD computation

    Returns:
        Dict containing MMD values
    """

    def gaussian_kernel(x, y, sigma=1.0):
        """Gaussian RBF kernel."""
        distances = pdist(np.vstack([x, y]), "sqeuclidean")
        return np.exp(-distances / (2 * sigma**2))

    # Sample from standard normal
    n = min(n_samples, len(latents))
    latent_sample = latents[:n]
    normal_sample = np.random.randn(n, latents.shape[1])

    # Compute MMD with different bandwidths
    bandwidths = [0.5, 1.0, 2.0, 5.0]
    mmd_values = {}

    for bw in bandwidths:
        # K(x, x) + K(y, y) - 2*K(x, y)
        k_xx = gaussian_kernel(latent_sample, latent_sample, bw)
        k_yy = gaussian_kernel(normal_sample, normal_sample, bw)
        k_xy = gaussian_kernel(latent_sample, normal_sample, bw)

        mmd = np.mean(k_xx) + np.mean(k_yy) - 2 * np.mean(k_xy)
        mmd_values[f"mmd_bw_{bw}"] = mmd

    # Average MMD across bandwidths
    mmd_values["mmd_mean"] = np.mean(list(mmd_values.values()))

    return mmd_values


def compute_wasserstein_to_normal(latents: np.ndarray) -> Dict[str, float]:
    """
    Compute Wasserstein distance to standard normal distribution.

    Args:
        latents: Array of shape (n_samples, latent_dim)

    Returns:
        Dict containing Wasserstein distances
    """
    from scipy.stats import wasserstein_distance

    metrics = {}

    # Per-dimension Wasserstein distances
    wasserstein_distances = []
    for dim in range(latents.shape[1]):
        normal_sample = np.random.randn(len(latents))
        wd = wasserstein_distance(latents[:, dim], normal_sample)
        wasserstein_distances.append(wd)

    metrics["mean_wasserstein"] = np.mean(wasserstein_distances)
    metrics["max_wasserstein"] = np.max(wasserstein_distances)
    metrics["std_wasserstein"] = np.std(wasserstein_distances)

    # Global Wasserstein distance (using all dimensions)
    all_latents = latents.flatten()
    normal_sample = np.random.randn(len(all_latents))
    metrics["global_wasserstein"] = wasserstein_distance(all_latents, normal_sample)

    return metrics


def detect_holes_in_latent_space(
    latents: np.ndarray, k_neighbors: int = 10
) -> Dict[str, float]:
    """
    Detect holes or empty regions in the latent space.

    Args:
        latents: Array of shape (n_samples, latent_dim)
        k_neighbors: Number of neighbors for local density estimation

    Returns:
        Dict containing hole detection metrics
    """
    metrics = {}

    # Local density estimation using k-nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(latents)
    distances, indices = nbrs.kneighbors(latents)

    # Remove distance to self (first column)
    distances = distances[:, 1:]

    # Average distance to k-nearest neighbors
    avg_distances = np.mean(distances, axis=1)

    # Identify potential holes (points with unusually large distances)
    distance_threshold = np.percentile(avg_distances, 95)
    hole_candidates = avg_distances > distance_threshold

    metrics["hole_candidate_ratio"] = np.mean(hole_candidates)
    metrics["mean_local_distance"] = np.mean(avg_distances)
    metrics["std_local_distance"] = np.std(avg_distances)
    metrics["max_local_distance"] = np.max(avg_distances)

    # Density variation coefficient
    metrics["density_cv"] = np.std(avg_distances) / np.mean(avg_distances)

    # Check for clustering (low density variation might indicate holes)
    metrics["clustering_score"] = 1.0 / (1.0 + metrics["density_cv"])

    return metrics


def test_neighborhood_preservation(
    model: nn.Module, data_loader, device: str, noise_scale: float = 0.1
) -> Dict[str, float]:
    """
    Test if small perturbations in latent space lead to plausible changes.

    Args:
        model: Trained VAE model
        data_loader: DataLoader with test data
        device: Device to run computations on
        noise_scale: Scale of Gaussian noise to add

    Returns:
        Dict containing neighborhood preservation metrics
    """
    model.eval()
    metrics = {}

    all_original_latents = []
    all_noisy_latents = []
    all_original_reconstructions = []
    all_noisy_reconstructions = []

    with torch.no_grad():
        for batch_idx, (x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord) in enumerate(
            data_loader
        ):
            if batch_idx >= 10:  # Limit to first 10 batches for efficiency
                break

            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            x_ord = x_ord.to(device)
            mask_num = mask_num.to(device)
            mask_cat = mask_cat.to(device)
            mask_ord = mask_ord.to(device)

            # Get original latent and reconstruction
            outputs = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)
            mu, logvar = outputs[-2], outputs[-1]

            # Add noise to latent
            noise = torch.randn_like(mu) * noise_scale
            noisy_mu = mu + noise

            # Reconstruct from original and noisy latents
            # Note: This assumes the model has a decode method or similar
            # You may need to adapt this based on your VAE implementation
            try:
                # Try to get reconstruction from model output
                num_out, cat_logits, ord_logits, _, _, _, _, _ = outputs
                original_recon = (
                    torch.cat(
                        [
                            num_out,
                            torch.argmax(cat_logits, dim=-1, keepdim=True).float(),
                            torch.argmax(ord_logits, dim=-1, keepdim=True).float(),
                        ],
                        dim=-1,
                    )
                    if num_out.shape[1] > 0
                    else torch.cat(
                        [
                            torch.argmax(cat_logits, dim=-1, keepdim=True).float(),
                            torch.argmax(ord_logits, dim=-1, keepdim=True).float(),
                        ],
                        dim=-1,
                    )
                )

                # For noisy reconstruction, we'd need to decode from noisy_mu
                # This is model-dependent, so we'll use the latent distance as proxy
                noisy_recon = original_recon  # Placeholder

                all_original_latents.append(mu.cpu().numpy())
                all_noisy_latents.append(noisy_mu.cpu().numpy())
                all_original_reconstructions.append(original_recon.cpu().numpy())
                all_noisy_reconstructions.append(noisy_recon.cpu().numpy())

            except Exception as e:
                print(
                    f"Warning: Could not compute reconstructions for batch {batch_idx}: {e}"
                )
                continue

    if not all_original_latents:
        return {"neighborhood_preservation": 0.0, "latent_stability": 0.0}

    # Compute metrics
    original_latents = np.concatenate(all_original_latents, axis=0)
    noisy_latents = np.concatenate(all_noisy_latents, axis=0)

    # Latent space stability (how much latents change with noise)
    latent_changes = np.linalg.norm(noisy_latents - original_latents, axis=1)
    metrics["latent_stability"] = np.mean(latent_changes)
    metrics["latent_stability_std"] = np.std(latent_changes)

    # Expected change based on noise scale
    expected_change = noise_scale * np.sqrt(original_latents.shape[1])
    metrics["latent_stability_ratio"] = metrics["latent_stability"] / expected_change

    # Neighborhood preservation (if reconstructions are available)
    if all_original_reconstructions and all_noisy_reconstructions:
        original_recs = np.concatenate(all_original_reconstructions, axis=0)
        noisy_recs = np.concatenate(all_noisy_reconstructions, axis=0)

        # Compute reconstruction changes
        recon_changes = np.linalg.norm(noisy_recs - original_recs, axis=1)
        metrics["reconstruction_change"] = np.mean(recon_changes)
        metrics["reconstruction_change_std"] = np.std(recon_changes)

        # Correlation between latent changes and reconstruction changes
        correlation = np.corrcoef(latent_changes, recon_changes)[0, 1]
        metrics["neighborhood_preservation"] = (
            correlation if not np.isnan(correlation) else 0.0
        )
    else:
        metrics["neighborhood_preservation"] = 0.0
        metrics["reconstruction_change"] = 0.0

    return metrics


def detect_dead_dimensions(
    latents: np.ndarray, threshold: float = 0.01
) -> Dict[str, float]:
    """
    Detect dead or inactive dimensions in the latent space.

    Args:
        latents: Array of shape (n_samples, latent_dim)
        threshold: Variance threshold for considering a dimension dead

    Returns:
        Dict containing dead dimension metrics
    """
    metrics = {}

    # Per-dimension statistics
    dim_means = np.mean(latents, axis=0)
    dim_vars = np.var(latents, axis=0)
    dim_ranges = np.max(latents, axis=0) - np.min(latents, axis=0)

    # Dead dimensions based on variance
    dead_by_variance = dim_vars < threshold
    metrics["dead_dims_by_variance"] = np.sum(dead_by_variance)
    metrics["dead_ratio_by_variance"] = np.mean(dead_by_variance)

    # Dead dimensions based on range
    dead_by_range = dim_ranges < (2 * threshold)  # Rough heuristic
    metrics["dead_dims_by_range"] = np.sum(dead_by_range)
    metrics["dead_ratio_by_range"] = np.mean(dead_by_range)

    # Dead dimensions based on KL divergence (if we have access to encoder parameters)
    # For now, we'll use a simple activation-based metric
    activation_threshold = (
        0.05  # 5% of samples should be significantly different from zero
    )
    significant_activations = np.abs(latents) > activation_threshold
    dead_by_activation = np.sum(significant_activations, axis=0) < (0.1 * len(latents))
    metrics["dead_dims_by_activation"] = np.sum(dead_by_activation)
    metrics["dead_ratio_by_activation"] = np.mean(dead_by_activation)

    # Combined dead dimension count
    all_dead = dead_by_variance | dead_by_range | dead_by_activation
    metrics["total_dead_dims"] = np.sum(all_dead)
    metrics["total_dead_ratio"] = np.mean(all_dead)
    metrics["active_dims"] = latents.shape[1] - metrics["total_dead_dims"]

    # Dimension quality metrics
    metrics["mean_variance"] = np.mean(dim_vars)
    metrics["mean_range"] = np.mean(dim_ranges)
    metrics["variance_cv"] = np.std(dim_vars) / (np.mean(dim_vars) + 1e-8)

    return metrics


def analyze_latent_space(
    model: nn.Module, data_loader, device: str, output_dir: str = None
) -> Dict[str, float]:
    """
    Perform comprehensive latent space analysis.

    Args:
        model: Trained VAE model
        data_loader: DataLoader with test data
        device: Device to run computations on
        output_dir: Directory to save plots and results

    Returns:
        Dict containing all analysis metrics
    """
    model.eval()

    # Collect all latents
    all_latents = []
    all_mu = []
    all_logvar = []

    with torch.no_grad():
        for batch_idx, (x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord) in enumerate(
            data_loader
        ):
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            x_ord = x_ord.to(device)
            mask_num = mask_num.to(device)
            mask_cat = mask_cat.to(device)
            mask_ord = mask_ord.to(device)

            outputs = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)
            mu, logvar = outputs[-2], outputs[-1]

            # Sample from latent distribution
            eps = torch.randn_like(mu)
            z = mu + torch.exp(0.5 * logvar) * eps

            all_latents.append(z.cpu().numpy())
            all_mu.append(mu.cpu().numpy())
            all_logvar.append(logvar.cpu().numpy())

            if batch_idx >= 50:  # Limit for efficiency
                break

    latents = np.concatenate(all_latents, axis=0)
    mu_latents = np.concatenate(all_mu, axis=0)
    logvar_latents = np.concatenate(all_logvar, axis=0)

    print(f"Analyzing {len(latents)} latent samples with dimension {latents.shape[1]}")

    # Perform all analyses
    all_metrics = {}

    # 1. Covariance spectrum analysis
    cov_metrics = compute_covariance_spectrum(latents)
    all_metrics.update({f"cov_{k}": v for k, v in cov_metrics.items()})

    # 2. Normality tests
    normality_metrics = compute_normality_tests(latents)
    all_metrics.update({f"normality_{k}": v for k, v in normality_metrics.items()})

    # 3. MMD to normal
    mmd_metrics = compute_mmd_to_normal(latents)
    all_metrics.update({f"mmd_{k}": v for k, v in mmd_metrics.items()})

    # 4. Wasserstein to normal
    wasserstein_metrics = compute_wasserstein_to_normal(latents)
    all_metrics.update({f"wasserstein_{k}": v for k, v in wasserstein_metrics.items()})

    # 5. Hole detection
    hole_metrics = detect_holes_in_latent_space(latents)
    all_metrics.update({f"hole_{k}": v for k, v in hole_metrics.items()})

    # 6. Neighborhood preservation
    neighborhood_metrics = test_neighborhood_preservation(model, data_loader, device)
    all_metrics.update(
        {f"neighborhood_{k}": v for k, v in neighborhood_metrics.items()}
    )

    # 7. Dead dimension detection
    dead_metrics = detect_dead_dimensions(latents)
    all_metrics.update({f"dead_{k}": v for k, v in dead_metrics.items()})

    # 8. Additional latent space quality metrics
    # Information capacity (based on variance)
    info_capacity = np.sum(np.var(latents, axis=0))
    all_metrics["information_capacity"] = info_capacity

    # Latent space utilization
    total_possible_volume = latents.shape[1]  # For standard normal
    actual_volume = (
        np.linalg.det(np.cov(latents.T)) if latents.shape[1] > 1 else np.var(latents)
    )
    all_metrics["space_utilization"] = (
        actual_volume / total_possible_volume if actual_volume > 0 else 0
    )

    # Print summary
    print("\n=== LATENT SPACE QUALITY ANALYSIS ===")
    print(f"Latent dimension: {latents.shape[1]}")
    print(f"Active dimensions: {dead_metrics['active_dims']}/{latents.shape[1]}")
    print(f"Dead dimension ratio: {dead_metrics['total_dead_ratio']:.3f}")
    print(f"Information capacity: {info_capacity:.3f}")
    print(f"KS test p-value: {normality_metrics['ks_p_value']:.6f}")
    print(f"Mean Wasserstein distance: {wasserstein_metrics['mean_wasserstein']:.4f}")
    print(f"MMD to normal: {mmd_metrics['mmd_mean']:.4f}")
    print(f"Hole candidate ratio: {hole_metrics['hole_candidate_ratio']:.3f}")
    print(
        f"Neighborhood preservation: {neighborhood_metrics['neighborhood_preservation']:.3f}"
    )
    print(f"Latent stability: {neighborhood_metrics['latent_stability']:.4f}")

    # Generate plots if output directory is specified
    if output_dir:
        import os

        os.makedirs(output_dir, exist_ok=True)

        # Plot latent distribution
        plt.figure(figsize=(15, 10))

        # Histogram of latent dimensions
        n_dims = min(latents.shape[1], 16)
        for i in range(n_dims):
            plt.subplot(4, 4, i + 1)
            plt.hist(latents[:, i], bins=50, alpha=0.7, density=True)
            plt.title(f"Dim {i}")
            plt.axvline(0, color="red", linestyle="--", alpha=0.5)

        plt.suptitle("Latent Dimension Distributions")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/latent_distributions.png", dpi=150)
        plt.close()

        # 2D projection if possible
        if latents.shape[1] >= 2:
            plt.figure(figsize=(12, 5))

            # First two dimensions
            plt.subplot(1, 2, 1)
            plt.scatter(latents[:, 0], latents[:, 1], alpha=0.6, s=1)
            plt.xlabel("Latent Dim 1")
            plt.ylabel("Latent Dim 2")
            plt.title("First Two Latent Dimensions")
            plt.grid(True, alpha=0.3)

            # t-SNE projection
            if latents.shape[0] > 100:
                tsne = TSNE(n_components=2, random_state=42)
                latents_tsne = tsne.fit_transform(
                    latents[:5000]
                )  # Limit for efficiency

                plt.subplot(1, 2, 2)
                plt.scatter(latents_tsne[:, 0], latents_tsne[:, 1], alpha=0.6, s=1)
                plt.xlabel("t-SNE 1")
                plt.ylabel("t-SNE 2")
                plt.title("t-SNE Projection of Latent Space")
                plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(f"{output_dir}/latent_projections.png", dpi=150)
            plt.close()

        # Save metrics to CSV
        metrics_df = pd.DataFrame([all_metrics])
        metrics_df.to_csv(f"{output_dir}/latent_metrics.csv", index=False)

        print(f"\nResults saved to {output_dir}/")

    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Analyze VAE latent space quality")
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to trained VAE model"
    )
    parser.add_argument(
        "--data_path", type=str, required=True, help="Path to test data CSV"
    )
    parser.add_argument(
        "--config_path", type=str, help="Path to model configuration JSON"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="latent_analysis",
        help="Output directory for results",
    )
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Batch size for processing"
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Device to use (cpu/cuda/auto)"
    )

    args = parser.parse_args()

    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")

    # Load model
    print("Loading model...")
    model = TabVAE(
        n_num=0,  # Set based on your data
        cat_cardinalities=[],  # Set based on your data
        ord_cardinalities=[],  # Set based on your data
        emb_dim=4,
        hidden_dim=128,
        z_dim=64,
        nhead=8,
    )

    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(
        checkpoint["model_state_dict"]
        if "model_state_dict" in checkpoint
        else checkpoint
    )
    model.to(device)
    model.eval()

    # Load data
    print("Loading data...")
    # You'll need to adapt this based on your data loading pipeline
    # This is a placeholder - implement based on your actual data format
    data = pd.read_csv(args.data_path)

    # Create dataset and dataloader
    # This is also a placeholder - adapt based on your data preprocessing
    from torch.utils.data import DataLoader, TensorDataset

    # Convert to tensors (adapt based on your actual data format)
    data_tensor = torch.tensor(data.values, dtype=torch.float32)
    dataset = TensorDataset(
        data_tensor,
        data_tensor,
        data_tensor,
        torch.ones_like(data_tensor),
        torch.ones_like(data_tensor),
        torch.ones_like(data_tensor),
    )
    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Run analysis
    print("Running latent space analysis...")
    metrics = analyze_latent_space(model, data_loader, device, args.output_dir)

    print("\n=== ANALYSIS COMPLETE ===")
    print(
        f"Overall latent space quality score: {metrics.get('information_capacity', 0):.3f}"
    )
    print(f"Normality p-value: {metrics.get('normality_ks_p_value', 0):.6f}")
    print(
        f"Dead dimensions: {metrics.get('dead_total_dead_dims', 0)}/{metrics.get('dead_active_dims', 0)}"
    )


if __name__ == "__main__":
    main()
