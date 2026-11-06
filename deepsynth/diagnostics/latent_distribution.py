import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PATH = "data/AllSZ_latents_run4.npy"
SAVE_PREFIX = "best_latent"
OUTPUT_DIR = "exp/Face_BP"
BINS = 60
SHOW = True
THRESHOLD = 0.05


def load_latents(path):
    latents = np.load(path)
    if latents.ndim == 1:
        latents = latents[:, None]
    return latents


def analyze_latents(latents):
    mu_dim = latents.mean(axis=0)
    sigma_dim = latents.std(axis=0)
    var_dim = sigma_dim ** 2
    kl_per_dim = 0.5 * (var_dim + mu_dim ** 2 - 1.0 - np.log(var_dim + 1e-8))
    return mu_dim, sigma_dim, kl_per_dim


def plot_mu_sigma(mu_dim, sigma_dim, save_prefix, show=True):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(mu_dim, bins=BINS, color="#4C78A8", alpha=0.8)
    axes[0].set_title("Distribution of mu (per dimension)")
    axes[0].set_xlabel("μ")
    axes[0].set_ylabel("count")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(sigma_dim, bins=BINS, color="#F58518", alpha=0.8)
    axes[1].set_title("Distribution of sigma (per dimension)")
    axes[1].set_xlabel("σ")
    axes[1].set_ylabel("count")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{save_prefix}_mu_sigma.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()


def plot_kl(kl_per_dim, save_prefix, show=True):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(len(kl_per_dim)), kl_per_dim, color="#54A24B")
    ax.axhline(THRESHOLD, color="#E45756", linestyle="--", label=f"threshold {THRESHOLD:.2f}")
    ax.set_title("Approximate KL per dimension (vs N(0,1))")
    ax.set_xlabel("dimension")
    ax.set_ylabel("mean KL")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(f"{save_prefix}_kl_per_dim.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()


if __name__ == "__main__":
    latents = load_latents(PATH)
    mu_dim, sigma_dim, kl_per_dim = analyze_latents(latents)

    pd.DataFrame({"mu": mu_dim, "sigma": sigma_dim}).to_csv(
        os.path.join(OUTPUT_DIR, f"{SAVE_PREFIX}_mu_sigma.csv"), index=False
    )
    pd.DataFrame({"kl": kl_per_dim}).to_csv(
        os.path.join(OUTPUT_DIR, f"{SAVE_PREFIX}_kl_per_dim.csv"), index=False
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(OUTPUT_DIR, f"{SAVE_PREFIX}_mu.npy"), mu_dim)
    np.save(os.path.join(OUTPUT_DIR, f"{SAVE_PREFIX}_sigma.npy"), sigma_dim)
    np.save(os.path.join(OUTPUT_DIR, f"{SAVE_PREFIX}_kl_per_dim.npy"), kl_per_dim)

    plot_mu_sigma(mu_dim, sigma_dim, os.path.join(OUTPUT_DIR, SAVE_PREFIX), show=SHOW)
    plot_kl(kl_per_dim, os.path.join(OUTPUT_DIR, SAVE_PREFIX), show=SHOW)

    dead_dims = int((kl_per_dim < THRESHOLD).sum())
    print(
        f"Saved: {SAVE_PREFIX}_mu_sigma.png, {SAVE_PREFIX}_kl_per_dim.png, "
        f"{SAVE_PREFIX}_mu_sigma.csv, {SAVE_PREFIX}_kl_per_dim.csv"
    )
    print(f"Dimensions with KL < {THRESHOLD}: {dead_dims}/{len(kl_per_dim)}")
