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

from deepsynth.evaluation.fidelity import load_synthetic, load_typed_real


# ------------------------------------------------------------------ encoding --

def encode_pool(fit_dfs, transform_dfs, continuous_cols, categorical_cols):
    """Fit a numeric scaler and a categorical vocabulary ONLY on `fit_dfs`,
    then encode `transform_dfs` (any dataframes, typically fit_dfs plus the
    synthetic data) into that SAME fixed space: z-scored continuous
    features plus one-hot categoricals aligned on the categories observed
    in `fit_dfs`. Missing values are median/zero-filled since distance-based
    metrics need complete vectors. Returns one array per dataframe in
    `transform_dfs`, in order.

    IMPORTANT (privacy evaluation specifically): `fit_dfs` should be REAL
    data only (e.g. [train_ref, holdout]) - see main(). An earlier version
    of this function fit the scaler/vocabulary on a pool that included the
    synthetic data. That means changing the synthetic data (e.g. after
    retuning the generator's hyperparameters) shifted the encoding of the
    REAL reference/holdout data too, which in turn moved the "baseline"
    distances (DCR/NNDR holdout->reference) this script reports as an
    invariant yardstick - making two evaluation runs with different
    synthetic data not actually comparable, even at a fixed seed, because
    the yardstick itself had moved. Fitting only on real data fixes the
    yardstick once, independent of whatever synthetic dataset is later
    projected into it - any category value produced by the generator that
    was never observed in the real fit data falls into the same "-1"
    missing-value bucket as a genuinely missing value, rather than being
    silently pooled into the vocabulary."""
    medians = None
    scaler = None
    categories_by_col = {}

    if continuous_cols:
        fit_cont = pd.concat(
            [d[continuous_cols].apply(pd.to_numeric, errors="coerce") for d in fit_dfs], axis=0
        )
        medians = fit_cont.median()
        scaler = StandardScaler().fit(fit_cont.fillna(medians))

    if categorical_cols:
        fit_cat = [d[categorical_cols].apply(pd.to_numeric, errors="coerce") for d in fit_dfs]
        for col in categorical_cols:
            categories_by_col[col] = sorted(
                set().union(*[set(c[col].dropna().unique()) for c in fit_cat])
            )

    arrays = []
    for d in transform_dfs:
        cont_part = pd.DataFrame(index=range(len(d)))
        cat_part = pd.DataFrame(index=range(len(d)))

        if continuous_cols:
            cont = d[continuous_cols].apply(pd.to_numeric, errors="coerce").fillna(medians)
            cont_part = pd.DataFrame(scaler.transform(cont), columns=continuous_cols)

        if categorical_cols:
            cat = d[categorical_cols].apply(pd.to_numeric, errors="coerce")
            oh_cols = []
            for col in categorical_cols:
                all_cols = categories_by_col[col] + [-1]
                dummies = pd.get_dummies(cat[col].fillna(-1)).reindex(columns=all_cols, fill_value=0)
                oh_cols.append(dummies)
            cat_part = pd.concat(oh_cols, axis=1).reset_index(drop=True)

        cont_part = cont_part.reset_index(drop=True)
        cat_part = cat_part.reset_index(drop=True)
        arrays.append(pd.concat([cont_part, cat_part], axis=1).to_numpy(dtype=float))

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
    train_enc, holdout_enc, synth_enc = encode_pool(
        fit_dfs=[train_ref, holdout], transform_dfs=[train_ref, holdout, synth],
        continuous_cols=continuous_cols, categorical_cols=categorical_cols,
    )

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
