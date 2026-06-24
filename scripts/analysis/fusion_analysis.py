"""
Cross-attention fusion layer analysis.
Compares latents and reconstructed data from two pipelines:
  - WITH fusion (cross-attention)
  - WITHOUT fusion (simple concatenation)
"""

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# 1. LATENT SPACE COMPARISON
# ─────────────────────────────────────────────
print("=" * 60)
print("1. LATENT SPACE COMPARISON")
print("=" * 60)

z_with    = np.load("exp/joint_latents/latents_joint.npy")
z_without = np.load("exp/joint_latents_nocross/latents_joint.npy")

print(f"\nShape  WITH fusion   : {z_with.shape}")
print(f"Shape  WITHOUT fusion: {z_without.shape}")

assert z_with.shape == z_without.shape, (
    f"Shape mismatch: {z_with.shape} vs {z_without.shape}"
)

n_samples, n_dims = z_with.shape

# Basic stats
for label, z in [("WITH fusion", z_with), ("WITHOUT fusion", z_without)]:
    print(f"\n  [{label}]")
    print(f"    mean = {z.mean():.6f}")
    print(f"    std  = {z.std():.6f}")
    print(f"    min  = {z.min():.6f}")
    print(f"    max  = {z.max():.6f}")

# Per-row L2 distance
diff        = z_with - z_without
l2_per_row  = np.linalg.norm(diff, axis=1)          # shape (n_samples,)
print(f"\nPer-row L2 distance  ||z_fusion - z_nocross||")
print(f"    mean L2  = {l2_per_row.mean():.6f}")
print(f"    max  L2  = {l2_per_row.max():.6f}")
print(f"    median L2= {np.median(l2_per_row):.6f}")

# Fraction of dims changed by > 0.1 std
#   "changed" means |mean_diff_across_rows| > 0.1 * std(z_with, axis=0)
mean_diff_per_dim = np.abs(diff.mean(axis=0))        # shape (n_dims,)
std_with_per_dim  = z_with.std(axis=0)
threshold         = 0.1 * std_with_per_dim
frac_changed      = (mean_diff_per_dim > threshold).mean()
print(f"\nFraction of latent dims with |mean Δ| > 0.1·std : {frac_changed:.4f}  "
      f"({int(frac_changed * n_dims)}/{n_dims})")

# Relative L2 (normalised by the norm of z_without)
norm_without = np.linalg.norm(z_without, axis=1)
rel_l2       = l2_per_row / (norm_without + 1e-8)
print(f"\nRelative L2  (||Δ|| / ||z_nocross||)")
print(f"    mean = {rel_l2.mean():.6f}")
print(f"    max  = {rel_l2.max():.6f}")


# ─────────────────────────────────────────────
# 2. CROSS-CORRELATION IN DECODED SPACE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. CROSS-CORRELATION IN DECODED SPACE")
print("=" * 60)


def load_csv_with_meta(path):
    """Load CSV where row 0 is the type metadata row.

    Column type encoding in the metadata row:
      - 'cat'  → categorical
      - 'ord'  → ordinal
      - <float> → continuous (the float is the normalisation mean/std stored there)
      - NaN   → unknown / skip
    """
    # Read everything as strings so type tags stay as text
    raw  = pd.read_csv(path, header=0, dtype=str, low_memory=False)
    meta = raw.iloc[0].copy()          # series: col → type string or numeric string
    data = raw.iloc[1:].reset_index(drop=True).copy()

    # Convert data to numeric, coerce errors → NaN
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Mask -1 as NaN (sentinel for missing in this dataset)
    data = data.where(data != -1, other=np.nan)
    return meta, data


meta_with, df_with       = load_csv_with_meta("exp/joint_latents/reconstructed_joint.csv")
meta_without, df_without = load_csv_with_meta("exp/joint_latents_nocross/reconstructed_nocross.csv")

# Verify both CSVs share the same columns
assert list(meta_with.index) == list(meta_without.index), \
    "CSV columns differ between the two reconstructions."

# Identify column groups:
#   cat/ord  → metadata cell is exactly 'cat' or 'ord'
#   continuous → metadata cell is a float string (not 'cat'/'ord', not NaN)
cat_ord_cols = [c for c in meta_with.index if meta_with[c] in ("cat", "ord")]
cont_cols    = [c for c in meta_with.index
                if meta_with[c] not in ("cat", "ord") and pd.notna(meta_with[c])]

print(f"\nColumn counts — cat/ord: {len(cat_ord_cols)} | continuous: {len(cont_cols)}")
print(f"  Sample cat/ord cols : {cat_ord_cols[:5]}")
print(f"  Sample cont    cols : {cont_cols[:5]}")


def cross_corr_matrix(df, cat_ord_cols, cont_cols):
    """Compute Pearson correlation between every cat/ord col and every cont col."""
    results = []
    for c_cat in cat_ord_cols:
        for c_cont in cont_cols:
            vals = df[[c_cat, c_cont]].dropna()
            if len(vals) < 10:
                continue
            r = vals[c_cat].corr(vals[c_cont])
            if not np.isnan(r):
                results.append((c_cat, c_cont, r))
    return results   # list of (col_cat, col_cont, corr)


print("\nComputing cross-correlations (this may take a moment) …")
cc_with    = cross_corr_matrix(df_with,    cat_ord_cols, cont_cols)
cc_without = cross_corr_matrix(df_without, cat_ord_cols, cont_cols)

# Build dicts for lookup
cc_with_dict    = {(a, b): r for a, b, r in cc_with}
cc_without_dict = {(a, b): r for a, b, r in cc_without}

# Common pairs
common_pairs = set(cc_with_dict.keys()) & set(cc_without_dict.keys())

r_with_arr    = np.array([cc_with_dict[p]    for p in common_pairs])
r_without_arr = np.array([cc_without_dict[p] for p in common_pairs])

print(f"\nNumber of variable pairs analysed : {len(common_pairs)}")
print(f"\n  Mean |r|  WITH fusion   : {np.abs(r_with_arr).mean():.6f}")
print(f"  Mean |r|  WITHOUT fusion: {np.abs(r_without_arr).mean():.6f}")

# Top 5 pairs by |corr_with - corr_without|
delta_abs = np.abs(r_with_arr - r_without_arr)
sorted_idx = np.argsort(delta_abs)[::-1]

print("\nTop 5 pairs with largest change in cross-correlation:")
header = f"  {'cat/ord col':<30} {'cont col':<30} {'r_with':>10} {'r_without':>10} {'|Δr|':>8}"
print(header)
print("  " + "-" * (len(header) - 2))

pairs_list = list(common_pairs)
for i in sorted_idx[:5]:
    pair = pairs_list[i]
    r_w  = cc_with_dict[pair]
    r_wo = cc_without_dict[pair]
    print(f"  {pair[0]:<30} {pair[1]:<30} {r_w:>10.4f} {r_wo:>10.4f} {abs(r_w - r_wo):>8.4f}")


# ─────────────────────────────────────────────
# 3. CONCLUSION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. CONCLUSION")
print("=" * 60)

# Thresholds for verdicts (heuristic)
MEAN_L2_THRESHOLD   = 0.5    # if mean L2 > this → latents changed significantly
FRAC_DIM_THRESHOLD  = 0.20   # if > 20% of dims changed → structural change
CORR_DELTA_THRESHOLD= 0.01   # if mean |Δr| > this → cross-correlations changed

mean_corr_delta = np.abs(r_with_arr - r_without_arr).mean()
mean_abs_with   = np.abs(r_with_arr).mean()
mean_abs_without= np.abs(r_without_arr).mean()

print(f"\nLatent space verdict:")
if l2_per_row.mean() > MEAN_L2_THRESHOLD:
    print(f"  [YES] Fusion changed latents significantly — mean L2 = {l2_per_row.mean():.4f} (threshold {MEAN_L2_THRESHOLD})")
else:
    print(f"  [MINOR] Fusion had limited effect on latents — mean L2 = {l2_per_row.mean():.4f} (threshold {MEAN_L2_THRESHOLD})")

if frac_changed > FRAC_DIM_THRESHOLD:
    print(f"  [YES] {frac_changed*100:.1f}% of latent dims shifted by > 0.1·std — structural change detected")
else:
    print(f"  [NO]  Only {frac_changed*100:.1f}% of latent dims shifted by > 0.1·std — mostly preserved structure")

print(f"\nDecoded cross-correlation verdict:")
print(f"  mean |r| WITH fusion   = {mean_abs_with:.6f}")
print(f"  mean |r| WITHOUT fusion= {mean_abs_without:.6f}")
print(f"  mean |Δr| across pairs = {mean_corr_delta:.6f}")

if mean_corr_delta > CORR_DELTA_THRESHOLD:
    direction = "stronger" if mean_abs_with > mean_abs_without else "weaker"
    print(f"  [YES] Cross-correlations changed (mean |Δr|={mean_corr_delta:.4f}) — "
          f"fusion produced {direction} cat↔cont associations")
else:
    print(f"  [NO]  Cross-correlations barely changed (mean |Δr|={mean_corr_delta:.4f}) — "
          f"fusion did not materially alter variable relationships in decoded space")

print("\nOverall assessment:")
latent_changed = (l2_per_row.mean() > MEAN_L2_THRESHOLD) or (frac_changed > FRAC_DIM_THRESHOLD)
corr_changed   = mean_corr_delta > CORR_DELTA_THRESHOLD

if latent_changed and corr_changed:
    print("  The cross-attention fusion layer learned something meaningful:")
    print("  it modified the latent representation AND produced different")
    print("  cross-correlations between categorical and continuous variables.")
elif latent_changed and not corr_changed:
    print("  The fusion layer changed the latent space but the decoded outputs")
    print("  are statistically similar — the effect may not generalise beyond latents.")
elif not latent_changed and corr_changed:
    print("  The latent spaces are similar but cross-correlations differ in decoded space —")
    print("  small but targeted latent shifts led to meaningful output differences.")
else:
    print("  Neither the latent space nor the decoded cross-correlations changed")
    print("  substantially — the cross-attention fusion layer does NOT appear to")
    print("  have learned a meaningful transformation beyond simple concatenation.")

print("\nDone.")
