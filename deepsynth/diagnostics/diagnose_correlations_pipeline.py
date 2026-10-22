"""
diagnose_correlations_pipeline.py

Pipeline de test des corrélations étape par étape.

Objectif : identifier à quelle étape les corrélations entre variables
sont perdues dans la pipeline VAE → Latents → Diffusion → Décodage.

Étapes testées :
  0. Données réelles (baseline)
  1. Reconstruction VAE cat/ord   (encode + decode)
  2. Reconstruction VAE continue  (encode + decode)
  3. Reconstruction VAE combinée  (cat + cont réunis)
  4. Espace latent joint           (corrélations dans les 192 dims)
  5. Données synthétiques finales  (après diffusion + décodage)

Pour chaque étape :
  - Matrice de corrélation Spearman
  - Mean |r| hors-diagonale
  - Nombre de paires fortement corrélées (|r| > 0.3 et > 0.5)
  - Erreur de préservation : mean |r_synth - r_real|
  - Corrélation entre matrices (similarité globale)
  - Top 10 paires avec la plus grande perte de corrélation
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import warnings

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIG
# ============================================================================

REAL_CSV = "data/AllSZ_processed_test2.csv"
RECON_CAT_CSV = "exp/vae_cat/reconstructed_cat.csv"
RECON_CONT_CSV = "exp/vae_continue/reconstructed_cont.csv"
SYNTH_CSV = "exp/diffusion/synthetic_data_full.csv"
LATENTS_JOINT = "exp/joint_latents/latents_joint.npy"
OUT_DIR = "exp/diagnostic_correlations"

import os

os.makedirs(OUT_DIR, exist_ok=True)

STRONG_THRESH_LOW = 0.3
STRONG_THRESH_HIGH = 0.5


# ============================================================================
# HELPERS
# ============================================================================


def load_tabular(path, skip_meta=True):
    """Load a CSV with optional metadata row (row 0 = types)."""
    df = pd.read_csv(path, low_memory=False)
    if skip_meta:
        df = df.iloc[1:].reset_index(drop=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    # Drop near-constant columns
    df = df.loc[:, df.nunique() > 1]
    df = df.loc[:, df.count() > 10]
    return df


def spearman_matrix(df):
    """Compute Spearman correlation matrix, return DataFrame."""
    return df.corr(method="spearman")


def upper_triangle(corr):
    """Extract upper-triangle values (excluding diagonal)."""
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    return corr.values[mask]


def compare_to_real(real_corr, synth_corr):
    """Compare two correlation matrices on common columns."""
    common = real_corr.columns.intersection(synth_corr.columns)
    if len(common) < 2:
        return None
    r = real_corr.loc[common, common]
    s = synth_corr.loc[common, common]
    r_vals = upper_triangle(r)
    s_vals = upper_triangle(s)
    delta = np.abs(r_vals - s_vals)
    mat_corr = np.corrcoef(r_vals, s_vals)[0, 1]
    return {
        "n_cols": len(common),
        "real_mean_abs_r": np.abs(r_vals).mean(),
        "synth_mean_abs_r": np.abs(s_vals).mean(),
        "mean_delta": delta.mean(),
        "max_delta": delta.max(),
        "matrix_corr": mat_corr,
        "strong_real_03": (np.abs(r_vals) > STRONG_THRESH_LOW).sum(),
        "strong_synth_03": (np.abs(s_vals) > STRONG_THRESH_LOW).sum(),
        "strong_real_05": (np.abs(r_vals) > STRONG_THRESH_HIGH).sum(),
        "strong_synth_05": (np.abs(s_vals) > STRONG_THRESH_HIGH).sum(),
        "common_cols": common,
        "real_corr": r,
        "synth_corr": s,
        "delta_vals": delta,
        "r_vals": r_vals,
        "s_vals": s_vals,
    }


def top_losses(real_corr, synth_corr, common_cols, n=10):
    """Return the n variable pairs with largest |r_synth - r_real|."""
    r = real_corr.loc[common_cols, common_cols]
    s = synth_corr.loc[common_cols, common_cols]
    diff = (s - r).abs()
    mask = np.triu(np.ones(diff.shape, dtype=bool), k=1)
    diff_masked = diff.where(mask)
    pairs = diff_masked.stack().nlargest(n)
    results = []
    for (c1, c2), d in pairs.items():
        results.append(
            {
                "var1": c1,
                "var2": c2,
                "real_r": r.loc[c1, c2],
                "synth_r": s.loc[c1, c2],
                "delta": d,
            }
        )
    return results


def print_step(name, stats, top10=None):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    if stats is None:
        print("  ⚠️  Pas assez de colonnes communes.")
        return
    print(f"  Colonnes communes      : {stats['n_cols']}")
    print(f"  Mean |r| réel          : {stats['real_mean_abs_r']:.4f}")
    print(f"  Mean |r| synthétique   : {stats['synth_mean_abs_r']:.4f}")
    print(
        f"  Mean |Δr|              : {stats['mean_delta']:.4f}  {'✅ bon' if stats['mean_delta'] < 0.05 else '⚠️ moyen' if stats['mean_delta'] < 0.10 else '❌ dégradé'}"
    )
    print(f"  Max  |Δr|              : {stats['max_delta']:.4f}")
    print(
        f"  Corrélation matrices   : {stats['matrix_corr']:.4f}  {'✅' if stats['matrix_corr'] > 0.9 else '⚠️' if stats['matrix_corr'] > 0.7 else '❌'}"
    )
    print(
        f"  Paires fortes |r|>0.3  : réel={stats['strong_real_03']}, synth={stats['strong_synth_03']}"
    )
    print(
        f"  Paires fortes |r|>0.5  : réel={stats['strong_real_05']}, synth={stats['strong_synth_05']}"
    )
    if top10:
        print(f"\n  Top {len(top10)} paires avec la plus grande perte de corrélation:")
        for p in top10:
            print(
                f"    {p['var1'][:22]:22s} <-> {p['var2'][:22]:22s}  réel={p['real_r']:+.3f}  synth={p['synth_r']:+.3f}  Δ={p['delta']:.3f}"
            )


def save_heatmap(real_corr, synth_corr, common_cols, title, out_path):
    """Save side-by-side heatmap of real vs synthetic correlations."""
    r = real_corr.loc[common_cols, common_cols]
    s = synth_corr.loc[common_cols, common_cols]
    n = min(len(common_cols), 40)  # limit for readability
    cols = common_cols[:n]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    kw = dict(vmin=-1, vmax=1, cmap="RdBu_r", xticklabels=False, yticklabels=False)
    sns.heatmap(r.loc[cols, cols], ax=axes[0], **kw)
    axes[0].set_title("Données réelles")
    sns.heatmap(s.loc[cols, cols], ax=axes[1], **kw)
    axes[1].set_title(title)
    fig.suptitle(f"Matrices de corrélation Spearman ({n} vars)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def save_scatter(r_vals, s_vals, title, out_path):
    """Scatter plot r_real vs r_synth for all variable pairs."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(r_vals, s_vals, alpha=0.15, s=5, color="steelblue")
    lim = [-1, 1]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("r réel")
    ax.set_ylabel("r synthétique")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    mc = np.corrcoef(r_vals, s_vals)[0, 1]
    ax.set_title(f"{title}\n(corrélation matrices = {mc:.3f})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


# ============================================================================
# LOAD DATA
# ============================================================================

print("Chargement des données...")

df_real = load_tabular(REAL_CSV, skip_meta=True)
print(f"  Réel         : {df_real.shape}")

df_recon_cat = load_tabular(RECON_CAT_CSV, skip_meta=False)
print(f"  Recon cat    : {df_recon_cat.shape}")

df_recon_cont = load_tabular(RECON_CONT_CSV, skip_meta=False)
print(f"  Recon cont   : {df_recon_cont.shape}")

df_synth = load_tabular(SYNTH_CSV, skip_meta=False)
print(f"  Synthétique  : {df_synth.shape}")

latents_joint = np.load(LATENTS_JOINT)
print(f"  Latents joint: {latents_joint.shape}")

# ============================================================================
# STEP 0 – REAL DATA BASELINE
# ============================================================================

print("\n" + "=" * 60)
print("  STEP 0 — Données réelles (baseline)")
print("=" * 60)

real_corr = spearman_matrix(df_real)
r_real_vals = upper_triangle(real_corr)
print(f"  Variables analysées    : {len(df_real.columns)}")
print(f"  Mean |r|               : {np.abs(r_real_vals).mean():.4f}")
print(f"  Paires fortes |r|>0.3  : {(np.abs(r_real_vals) > 0.3).sum()}")
print(f"  Paires fortes |r|>0.5  : {(np.abs(r_real_vals) > 0.5).sum()}")

# ============================================================================
# STEP 1 – VAE CAT/ORD RECONSTRUCTION
# ============================================================================

recon_cat_corr = spearman_matrix(df_recon_cat)
stats1 = compare_to_real(real_corr, recon_cat_corr)
top1 = top_losses(real_corr, recon_cat_corr, stats1["common_cols"]) if stats1 else []
print_step("STEP 1 — Reconstruction VAE cat/ord", stats1, top1)
if stats1:
    save_heatmap(
        real_corr,
        recon_cat_corr,
        stats1["common_cols"],
        "VAE cat/ord recon",
        f"{OUT_DIR}/step1_vae_cat_heatmap.png",
    )
    save_scatter(
        stats1["r_vals"],
        stats1["s_vals"],
        "Step 1 – VAE cat/ord",
        f"{OUT_DIR}/step1_vae_cat_scatter.png",
    )

# ============================================================================
# STEP 2 – VAE CONTINUE RECONSTRUCTION
# ============================================================================

recon_cont_corr = spearman_matrix(df_recon_cont)
stats2 = compare_to_real(real_corr, recon_cont_corr)
top2 = top_losses(real_corr, recon_cont_corr, stats2["common_cols"]) if stats2 else []
print_step("STEP 2 — Reconstruction VAE continue", stats2, top2)
if stats2:
    save_heatmap(
        real_corr,
        recon_cont_corr,
        stats2["common_cols"],
        "VAE continue recon",
        f"{OUT_DIR}/step2_vae_cont_heatmap.png",
    )
    save_scatter(
        stats2["r_vals"],
        stats2["s_vals"],
        "Step 2 – VAE continue",
        f"{OUT_DIR}/step2_vae_cont_scatter.png",
    )

# ============================================================================
# STEP 3 – RECONSTRUCTION COMBINÉE (cat + cont fusionnés)
# ============================================================================

# Merge les deux reconstructions sur les patients communs (par position)
common_recon_cols = df_recon_cat.columns.tolist() + df_recon_cont.columns.tolist()
n_min = min(len(df_recon_cat), len(df_recon_cont))
df_recon_all = pd.concat(
    [
        df_recon_cat.iloc[:n_min].reset_index(drop=True),
        df_recon_cont.iloc[:n_min].reset_index(drop=True),
    ],
    axis=1,
)
# Remove duplicate columns if any
df_recon_all = df_recon_all.loc[:, ~df_recon_all.columns.duplicated()]

recon_all_corr = spearman_matrix(df_recon_all)
stats3 = compare_to_real(real_corr, recon_all_corr)
top3 = top_losses(real_corr, recon_all_corr, stats3["common_cols"]) if stats3 else []
print_step("STEP 3 — Reconstruction VAE combinée (cat + cont)", stats3, top3)
if stats3:
    save_heatmap(
        real_corr,
        recon_all_corr,
        stats3["common_cols"],
        "VAE combiné recon",
        f"{OUT_DIR}/step3_vae_all_heatmap.png",
    )
    save_scatter(
        stats3["r_vals"],
        stats3["s_vals"],
        "Step 3 – VAE combiné",
        f"{OUT_DIR}/step3_vae_all_scatter.png",
    )

# ============================================================================
# STEP 4 – ESPACE LATENT JOINT
# ============================================================================

print(f"\n{'='*60}")
print(f"  STEP 4 — Espace latent joint ({latents_joint.shape[1]} dimensions)")
print(f"{'='*60}")

df_lat = pd.DataFrame(
    latents_joint, columns=[f"z{i}" for i in range(latents_joint.shape[1])]
)
lat_corr = spearman_matrix(df_lat)
lat_vals = upper_triangle(lat_corr)
print(f"  Dimensions latentes    : {latents_joint.shape[1]}")
print(
    f"  Mean |r| entre dims    : {np.abs(lat_vals).mean():.4f}  {'✅ indépendantes' if np.abs(lat_vals).mean() < 0.1 else '⚠️ corrélées'}"
)
print(f"  Paires fortement corrélées (|r|>0.3) : {(np.abs(lat_vals) > 0.3).sum()}")
print(f"  Paires fortement corrélées (|r|>0.5) : {(np.abs(lat_vals) > 0.5).sum()}")

# Heatmap latent
fig, ax = plt.subplots(figsize=(10, 9))
sns.heatmap(
    lat_corr,
    vmin=-1,
    vmax=1,
    cmap="RdBu_r",
    xticklabels=False,
    yticklabels=False,
    ax=ax,
)
ax.set_title(f"Corrélations espace latent joint ({latents_joint.shape[1]} dims)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/step4_latent_heatmap.png", dpi=120)
plt.close()

# Variance per dimension
lat_var = np.var(latents_joint, axis=0)
print(f"\n  Variance par dimension latente:")
print(f"    Mean  : {lat_var.mean():.4f}")
print(f"    Min   : {lat_var.min():.4f}  (dims mortes si ≈0)")
print(f"    Max   : {lat_var.max():.4f}")
print(
    f"    Dims avec var < 0.01 : {(lat_var < 0.01).sum()} (dims potentiellement mortes)"
)

# ============================================================================
# STEP 5 – DONNÉES SYNTHÉTIQUES FINALES
# ============================================================================

# Diagnostic variance avant corrélation
print(f"\n{'='*60}")
print("  STEP 5 — Diagnostic variance données synthétiques")
print(f"{'='*60}")
synth_var = df_synth.var()
n_constant = (synth_var < 1e-6).sum()
n_low_var = (synth_var < 0.01).sum()
print(f"  Variables avec variance ≈ 0 (< 1e-6) : {n_constant}")
print(f"  Variables avec variance faible (< 0.01): {n_low_var}")
if n_constant > 0:
    print(f"  Variables constantes (top 20):")
    for col in synth_var[synth_var < 1e-6].head(20).index:
        real_v = df_real[col].var() if col in df_real.columns else float("nan")
        print(f"    {col:<40} var_synth={synth_var[col]:.2e}  var_réel={real_v:.4f}")

# Drop constant columns before computing correlation
df_synth_noncst = df_synth.loc[:, synth_var >= 1e-6]
print(
    f"\n  Variables non-constantes retenues pour corrélation: {len(df_synth_noncst.columns)}"
)

synth_corr = spearman_matrix(df_synth_noncst)
stats5 = compare_to_real(real_corr, synth_corr)
top5 = top_losses(real_corr, synth_corr, stats5["common_cols"]) if stats5 else []
print_step("STEP 5 — Données synthétiques finales (diffusion + décodage)", stats5, top5)
if stats5:
    save_heatmap(
        real_corr,
        synth_corr,
        stats5["common_cols"],
        "Synthétique final",
        f"{OUT_DIR}/step5_synth_heatmap.png",
    )
    save_scatter(
        stats5["r_vals"],
        stats5["s_vals"],
        "Step 5 – Synthétique final",
        f"{OUT_DIR}/step5_synth_scatter.png",
    )

# ============================================================================
# RÉSUMÉ COMPARATIF
# ============================================================================

print(f"\n{'='*60}")
print("  RÉSUMÉ — Dégradation des corrélations par étape")
print(f"{'='*60}")

steps = [
    ("Réel (baseline)", None),
    ("Step 1 – VAE cat/ord recon", stats1),
    ("Step 2 – VAE cont recon", stats2),
    ("Step 3 – VAE combiné recon", stats3),
    ("Step 5 – Synthétique final", stats5),
]

print(f"\n  {'Étape':<35} {'Mean |Δr|':>10} {'Mat. corr':>10} {'Fortes >0.5':>12}")
print(f"  {'-'*35} {'-'*10} {'-'*10} {'-'*12}")
print(
    f"  {'Réel (baseline)':<35} {'—':>10} {'1.0000':>10} {(np.abs(r_real_vals)>0.5).sum():>12}"
)
for name, s in steps[1:]:
    if s is None:
        print(f"  {name:<35} {'N/A':>10} {'N/A':>10} {'N/A':>12}")
    else:
        flag = (
            "✅" if s["matrix_corr"] > 0.9 else "⚠️" if s["matrix_corr"] > 0.7 else "❌"
        )
        print(
            f"  {name:<35} {s['mean_delta']:>10.4f} {s['matrix_corr']:>10.4f} {flag}  {s['strong_synth_05']:>5}"
        )

# Diagnostic de la source principale de dégradation
print(f"\n{'='*60}")
print("  DIAGNOSTIC")
print(f"{'='*60}")

delta_vae = stats3["mean_delta"] if stats3 else None
delta_synth = stats5["mean_delta"] if stats5 else None

if delta_vae is not None and delta_synth is not None:
    if delta_vae > 0.07:
        print("\n  ❌ Le VAE lui-même dégrade les corrélations")
        print(
            "     → Piste : augmenter beta, ajouter une perte de corrélation dans la loss VAE"
        )
        print("     → Piste : augmenter la capacité du décodeur")
    elif delta_synth > delta_vae + 0.03:
        print(
            "\n  ⚠️  Le VAE préserve bien les corrélations mais la diffusion les dégrade"
        )
        print(
            "     → Piste : vérifier que les latents diffusion ont la même distribution que les latents VAE"
        )
        print("     → Piste : réduire le guidance scale, vérifier le scheduler")
        print("     → Piste : ajouter une correlation loss dans le training diffusion")
    else:
        print("\n  ✅ La dégradation est faible à chaque étape (mean |Δr| < 0.07)")

    print(f"\n  Dégradation VAE seul   : {delta_vae:.4f}")
    print(f"  Dégradation totale     : {delta_synth:.4f}")
    added_by_diff = delta_synth - delta_vae if delta_synth > delta_vae else 0
    print(f"  Dégradation ajoutée par la diffusion : {added_by_diff:.4f}")

print(f"\n✓ Résultats sauvegardés dans : {OUT_DIR}/")
print("  Figures générées :")
for f in os.listdir(OUT_DIR):
    if f.endswith(".png"):
        print(f"    - {OUT_DIR}/{f}")
