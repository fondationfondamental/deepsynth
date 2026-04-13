"""Analyze the quality of non-NaN value distributions in synthetic data."""

import pandas as pd
import numpy as np
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt


def analyze_value_distributions():
    """Analyze distribution quality for non-NaN values."""
    print("=" * 60)
    print("ANALYSIS OF VALUE DISTRIBUTIONS (NON-NaN)")
    print("=" * 60)

    # Load real data
    real_path = "../../data/AllSZ_processed_test2.csv"
    real = pd.read_csv(real_path, header=None, sep=",", low_memory=False)

    # Get metadata
    column_names = real.iloc[0].astype(str).str.strip()
    metadata = real.iloc[1].astype(str).str.strip()
    metadata.index = column_names

    real_df = real.iloc[2:].copy()
    real_df.columns = column_names

    # Get continuous columns
    cont_cols = [c for c in metadata[metadata == "continue"].index if c != "usubjid"]

    # Load synthetic data
    syn_path = "../../exp/vae/synth_vae_best_encoded.csv"
    syn = pd.read_csv(syn_path, header=None)
    syn_df = syn.iloc[1:].copy()
    syn_df.columns = cont_cols

    print(f"\nAnalyzing {len(cont_cols)} continuous features...")

    # Analyze each feature
    w1_distances = {}
    feature_stats = []

    for col in cont_cols:
        # Real data
        real_values = pd.to_numeric(real_df[col], errors="coerce").dropna()

        # Synthetic data
        syn_values = pd.to_numeric(syn_df[col], errors="coerce").dropna()

        if len(real_values) > 0 and len(syn_values) > 0:
            # Statistics
            real_mean, real_std = real_values.mean(), real_values.std()
            syn_mean, syn_std = syn_values.mean(), syn_values.std()

            # Wasserstein distance
            w1 = wasserstein_distance(real_values, syn_values)
            w1_distances[col] = w1

            # Quality metrics
            mean_diff = abs(real_mean - syn_mean)
            std_ratio = syn_std / real_std if real_std > 0 else 1.0

            feature_stats.append(
                {
                    "feature": col,
                    "real_count": len(real_values),
                    "syn_count": len(syn_values),
                    "real_mean": real_mean,
                    "syn_mean": syn_mean,
                    "real_std": real_std,
                    "syn_std": syn_std,
                    "mean_diff": mean_diff,
                    "std_ratio": std_ratio,
                    "w1_distance": w1,
                }
            )

    # Sort by W1 distance (worst first)
    feature_stats.sort(key=lambda x: x["w1_distance"], reverse=True)

    print(f"\nTop 10 worst features by Wasserstein distance:")
    print(
        f"{'Feature':<25} {'RealN':<6} {'SynN':<6} {'W1':<8} {'MeanDiff':<9} {'StdRatio':<9}"
    )
    print(f"{'-'*25} {'-'*6} {'-'*6} {'-'*8} {'-'*9} {'-'*9}")

    for stats in feature_stats[:10]:
        print(
            f"{stats['feature'][:24]:<25} {stats['real_count']:>6} {stats['syn_count']:>6} "
            f"{stats['w1_distance']:>7.3f} {stats['mean_diff']:>8.3f} "
            f"{stats['std_ratio']:>8.2f}"
        )

    # Summary statistics
    w1_values = list(w1_distances.values())
    mean_w1 = np.mean(w1_values)
    median_w1 = np.median(w1_values)

    print(f"\nDistribution quality summary:")
    print(f"  Mean W1 distance: {mean_w1:.3f}")
    print(f"  Median W1 distance: {median_w1:.3f}")
    print(f"  Features with W1 > 1.0: {sum(1 for w in w1_values if w > 1.0)}")
    print(f"  Features with W1 > 0.5: {sum(1 for w in w1_values if w > 0.5)}")

    # Check for specific issues
    high_mean_diff = [s for s in feature_stats if s["mean_diff"] > 1.0]
    bad_std_ratio = [
        s for s in feature_stats if s["std_ratio"] < 0.5 or s["std_ratio"] > 2.0
    ]

    print(f"\nIssue analysis:")
    print(f"  Features with mean difference > 1.0: {len(high_mean_diff)}")
    print(f"  Features with bad std ratio (<0.5 or >2.0): {len(bad_std_ratio)}")

    return feature_stats


if __name__ == "__main__":
    analyze_value_distributions()
