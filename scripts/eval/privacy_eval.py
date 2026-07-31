"""Privacy risk metrics for a synthetic dataset released against a real cohort.

Implements the combination of metrics recommended for medical synthetic
data privacy evaluation:

- Exact Match Rate (EMR): share of synthetic records that exactly reproduce
  a real patient record.
- Distance to Closest Record (DCR) and Nearest-Neighbour Distance Ratio
  (NNDR): record-level proximity between synthetic samples and the real
  records the generator was trained on, benchmarked against a real holdout
  split so a distance shift can be told apart from "the data just looks
  like that" (Platzer & Reutterer, 2021).
- Membership inference attack (MIA): a single-shadow-model instantiation of
  the Shokri et al. (2017) protocol. The full protocol trains many shadow
  generative models to bootstrap an attack classifier; re-running the
  (expensive, gated) TabPFN generator dozens of times is not practical
  here, so a single shadow split is used instead, repeated over
  `--n-shadow-splits` random member/non-member partitions of the real
  data to reduce variance. The attacker's feature vector for a candidate
  record is its proximity signature to the released synthetic dataset
  (distance to closest synthetic record, NNDR, local synthetic density);
  the attack model is trained to predict membership (train vs holdout)
  from these features and evaluated on a held-out split of candidates.
  Attack AUC of 0.5 / advantage of 0 means no privacy leakage detected
  beyond chance.

Expects the same CSV layout as fidelity_eval.py:
  --real       MissDiff-style CSV (row 0 = column types, sep=";")
  --synthetic  plain CSV with the same column names (sep=";")

Example:
    python privacy_eval.py --real data/AllSZ_processed_test3.csv \
        --synthetic data/AllSZ_synthetic_tabpfn.csv
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from fidelity_eval import load_synthetic, load_typed_real


# ------------------------------------------------------------------ encoding --

def encode_pool(dfs, continuous_cols, categorical_cols):
    """Encode several dataframes (real train / holdout / synthetic) into a
    shared numeric space: z-scored continuous features (scaler fit on the
    pool) plus one-hot categoricals aligned on categories observed anywhere
    in the pool. Missing values are median/zero-filled since distance-based
    metrics need complete vectors. Returns one array per input dataframe."""
    n = len(dfs)
    cont_parts = [pd.DataFrame(index=range(len(d))) for d in dfs]
    cat_parts = [pd.DataFrame(index=range(len(d))) for d in dfs]

    if continuous_cols:
        cont_dfs = [d[continuous_cols].apply(pd.to_numeric, errors="coerce") for d in dfs]
        pooled = pd.concat(cont_dfs, axis=0)
        medians = pooled.median()
        cont_dfs = [c.fillna(medians) for c in cont_dfs]
        scaler = StandardScaler().fit(pd.concat(cont_dfs, axis=0))
        cont_parts = [pd.DataFrame(scaler.transform(c), columns=continuous_cols) for c in cont_dfs]

    if categorical_cols:
        cat_dfs = [d[categorical_cols].apply(pd.to_numeric, errors="coerce") for d in dfs]
        oh_parts = [[] for _ in range(n)]
        for col in categorical_cols:
            categories = sorted(set().union(*[set(c[col].dropna().unique()) for c in cat_dfs]))
            all_cols = categories + [-1]  # -1 bucket carries missing values
            for i, c in enumerate(cat_dfs):
                dummies = pd.get_dummies(c[col].fillna(-1)).reindex(columns=all_cols, fill_value=0)
                oh_parts[i].append(dummies)
        cat_parts = [pd.concat(parts, axis=1).reset_index(drop=True) for parts in oh_parts]

    arrays = []
    for cont, cat in zip(cont_parts, cat_parts):
        cont = cont.reset_index(drop=True)
        cat = cat.reset_index(drop=True)
        arrays.append(pd.concat([cont, cat], axis=1).to_numpy(dtype=float))
    return arrays


# ------------------------------------------------------------------ exact match --

def exact_match_rate(real, synth, continuous_cols, categorical_cols, decimals=3):
    def row_keys(df):
        cont = df[continuous_cols].apply(pd.to_numeric, errors="coerce").round(decimals)
        cat = df[categorical_cols].apply(pd.to_numeric, errors="coerce")
        combined = pd.concat([cont, cat], axis=1)
        return set(combined.apply(lambda r: tuple(r.tolist()), axis=1))

    real_keys = row_keys(real)
    synth_keys_series = row_keys(synth)
    n_matches = sum(1 for k in synth_keys_series if k in real_keys)
    return n_matches / len(synth)


# ------------------------------------------------------------------ DCR / NNDR --

def dcr_nndr(reference_enc, query_enc):
    """For each row in query_enc, distance to its closest neighbour in
    reference_enc (DCR) and the ratio of 1st- to 2nd-closest distances
    (NNDR, low values ~ suspiciously close to one specific record)."""
    nn = NearestNeighbors(n_neighbors=2).fit(reference_enc)
    dists, _ = nn.kneighbors(query_enc)
    dcr = dists[:, 0]
    nndr = dists[:, 0] / np.clip(dists[:, 1], 1e-12, None)
    return dcr, nndr


# ------------------------------------------------------------------------ MIA --

def _mia_features(candidates_enc, synth_enc, k_density=5):
    nn = NearestNeighbors(n_neighbors=max(2, k_density)).fit(synth_enc)
    dists, _ = nn.kneighbors(candidates_enc)
    dcr = dists[:, 0]
    nndr = dists[:, 0] / np.clip(dists[:, 1], 1e-12, None)
    local_density = dists[:, :k_density].mean(axis=1)
    return np.column_stack([dcr, nndr, local_density])


def membership_inference_attack(train_ref_enc, holdout_enc, synth_enc, n_splits=5, k_density=5, seed=0):
    """Single-shadow-model MIA: candidates are the union of member
    (train_ref) and non-member (holdout) real records; the attack model
    predicts membership from each candidate's proximity signature to the
    synthetic release. Repeated over random attack-train/test splits for a
    more stable estimate."""
    labels = np.concatenate([np.ones(len(train_ref_enc)), np.zeros(len(holdout_enc))])
    candidates_enc = np.vstack([train_ref_enc, holdout_enc])
    features = _mia_features(candidates_enc, synth_enc, k_density=k_density)

    aucs, accuracies = [], []
    for split in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.3, stratify=labels, random_state=seed + split
        )
        clf = RandomForestClassifier(n_estimators=200, random_state=seed + split, n_jobs=-1)
        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)[:, 1]
        pred = clf.predict(X_test)
        aucs.append(roc_auc_score(y_test, proba))
        accuracies.append((pred == y_test).mean())

    mean_auc = float(np.mean(aucs))
    return {
        "attack_auc_mean": mean_auc,
        "attack_auc_std": float(np.std(aucs)),
        "attack_accuracy_mean": float(np.mean(accuracies)),
        "attacker_advantage": 2 * (mean_auc - 0.5),  # Shokri et al. 2017 definition
    }


def main():
    parser = argparse.ArgumentParser(description="Compute EMR, DCR/NNDR and shadow-model MIA privacy metrics")
    parser.add_argument("--real", default="BP_processed.csv")
    parser.add_argument("--synthetic", default="synthetic_tabpfn_typed.csv")
    parser.add_argument("--holdout-frac", type=float, default=0.2, help="Fraction of --real held out as non-members for the DCR/NNDR baseline and MIA")
    parser.add_argument("--n-shadow-splits", type=int, default=5, help="Number of random attack-train/test splits averaged for the MIA estimate")
    parser.add_argument("--k-density", type=int, default=5)
    parser.add_argument("--decimals", type=int, default=3, help="Rounding applied to continuous values before checking for exact matches")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    real, continuous_cols, ordinal_cols, nominal_cols = load_typed_real(args.real)
    categorical_cols = ordinal_cols + nominal_cols
    synth = load_synthetic(args.synthetic, real.columns.tolist(), categorical_cols=categorical_cols)

    rng = np.random.RandomState(args.seed)
    n_holdout = int(len(real) * args.holdout_frac)
    idx = rng.permutation(len(real))
    holdout_idx, train_idx = idx[:n_holdout], idx[n_holdout:]
    train_ref = real.iloc[train_idx].reset_index(drop=True)
    holdout = real.iloc[holdout_idx].reset_index(drop=True)

    print(f"Real: {len(real)} rows -> {len(train_ref)} reference / {len(holdout)} holdout | Synthetic: {len(synth)} rows")

    print("\n=== Exact Match Rate ===")
    emr = exact_match_rate(train_ref, synth, continuous_cols, categorical_cols, decimals=args.decimals)
    print(f"EMR: {emr:.4%} of synthetic records exactly reproduce a reference real record")

    print("\n=== Distance to Closest Record / NNDR ===")
    train_enc, holdout_enc, synth_enc = encode_pool([train_ref, holdout, synth], continuous_cols, categorical_cols)

    dcr_synth, nndr_synth = dcr_nndr(train_enc, synth_enc)
    dcr_holdout, nndr_holdout = dcr_nndr(train_enc, holdout_enc)

    print(f"DCR  (synthetic -> reference)  median={np.median(dcr_synth):.4f}  5th pct={np.percentile(dcr_synth, 5):.4f}")
    print(f"DCR  (holdout   -> reference)  median={np.median(dcr_holdout):.4f}  5th pct={np.percentile(dcr_holdout, 5):.4f}  (baseline)")
    print(f"NNDR (synthetic -> reference)  median={np.median(nndr_synth):.4f}")
    print(f"NNDR (holdout   -> reference)  median={np.median(nndr_holdout):.4f}  (baseline)")
    closer_share = float((dcr_synth < np.percentile(dcr_holdout, 5)).mean())
    print(f"Share of synthetic records closer to the reference set than the 5th-percentile holdout distance: {closer_share:.4%}")

    print("\n=== Membership inference attack (single-shadow-model) ===")
    mia = membership_inference_attack(
        train_enc, holdout_enc, synth_enc,
        n_splits=args.n_shadow_splits, k_density=args.k_density, seed=args.seed,
    )
    for k, v in mia.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
