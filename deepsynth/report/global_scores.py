"""Global scores of a synthetic table against the real one.

Accuracy   : 1 - total variation distance between the binned distributions of the real and the
             synthetic data, for single variables, pairs of variables and triples of variables.
Similarity : cross-validated AUC of a classifier that tries to tell real rows from synthetic ones
             (0.5 = it cannot), MMD and a Frechet distance on a numeric encoding of the rows.
             MMD and Frechet are computed by the evaluation step's own global_fidelity, on the data
             prepared as that step prepares it, so the report and the step's log show the same numbers.
Distances  : share of synthetic rows identical to a real row, distance to the closest real record
             (DCR) and nearest-neighbour distance ratio (NNDR), each against the same measure
             between a real record and the other real records.

Every accuracy and similarity score is computed three times so it can be judged:
  - synthetic vs real (all rows),
  - synthetic vs real on half samples (random half of each),
  - real vs real on half samples (the two random halves of the real data).
Two samples of the same data never match perfectly, and smaller samples differ more by chance, so the
two half-sample results are the fair pair to compare. No patient is held out of the training of the
generative models, so a true holdout is not available as a reference.

Any failure stops the computation: nothing is skipped silently.
"""

from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors

from deepsynth.evaluation.fidelity import _encode_numeric, global_fidelity, mark_missing

_DIRECT_COUNT_LIMIT = 2_000_000     # up to this many joint cells, counts are taken directly (no sorting)
_MAX_ENCODED_WIDTH = 5_000          # most columns of the numeric encoding of the rows (memory guard)


# ---------------------------------------------------------------------------
# Accuracy: binned distributions
# ---------------------------------------------------------------------------

def _numeric_codes(ref: pd.Series, other: pd.Series, n_bins: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Bin codes of two numeric series on quantile bins of `ref`; missing values get their own code."""
    r = pd.to_numeric(ref, errors="coerce").to_numpy(dtype=float)
    o = pd.to_numeric(other, errors="coerce").to_numpy(dtype=float)
    values = r[~np.isnan(r)]
    if len(values) == 0:
        raise ValueError(f"column '{ref.name}': no numeric value in the reference data")
    inner = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))[1:-1]
    missing_code = len(inner) + 1

    def code(x: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(x), missing_code, np.digitize(x, inner))

    return code(r), code(o), missing_code + 1


def _category_codes(ref: pd.Series, other: pd.Series) -> tuple[np.ndarray, np.ndarray, int]:
    """Category codes of two series on the union of their categories (numbers are rounded first)."""
    both = pd.concat([ref, other], ignore_index=True)
    num = pd.to_numeric(both, errors="coerce")
    labels = num.round() if num.notna().sum() >= 0.98 * both.notna().sum() else both
    labels = labels.astype(object).where(labels.notna(), "missing").astype(str)
    codes, uniques = pd.factorize(labels)
    return codes[: len(ref)], codes[len(ref):], len(uniques)


def build_codes(ref: pd.DataFrame, other: pd.DataFrame, kinds: dict[str, str], n_bins: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer codes of every variable of `ref` and `other` (bins from `ref`), and their number of codes."""
    cols_ref, cols_other, sizes = [], [], []
    for col in ref.columns:
        if kinds[col] == "numeric":
            a, b, k = _numeric_codes(ref[col], other[col], n_bins)
        else:
            a, b, k = _category_codes(ref[col], other[col])
        cols_ref.append(a)
        cols_other.append(b)
        sizes.append(k)
    return np.column_stack(cols_ref).astype(np.int64), np.column_stack(cols_other).astype(np.int64), np.array(sizes)


def _tvd(key_a: np.ndarray, key_b: np.ndarray, size: int) -> float:
    """Total variation distance between the distributions of two integer keys (values < size)."""
    if size <= _DIRECT_COUNT_LIMIT:
        pa = np.bincount(key_a, minlength=size) / len(key_a)
        pb = np.bincount(key_b, minlength=size) / len(key_b)
    else:
        both = np.concatenate([key_a, key_b])
        uniq, inv = np.unique(both, return_inverse=True)
        pa = np.bincount(inv[: len(key_a)], minlength=len(uniq)) / len(key_a)
        pb = np.bincount(inv[len(key_a):], minlength=len(uniq)) / len(key_b)
    return 0.5 * float(np.abs(pa - pb).sum())


def accuracy_scores(codes_a: np.ndarray, codes_b: np.ndarray, sizes: np.ndarray,
                    pairs: np.ndarray, triples: np.ndarray) -> dict[str, float]:
    """1 - TVD averaged over the variables, the given pairs and the given triples."""
    p = codes_a.shape[1]
    uni = [1 - _tvd(codes_a[:, j], codes_b[:, j], int(sizes[j])) for j in range(p)]
    bi = [
        1 - _tvd(codes_a[:, i] * sizes[j] + codes_a[:, j], codes_b[:, i] * sizes[j] + codes_b[:, j],
                 int(sizes[i] * sizes[j]))
        for i, j in pairs
    ]
    tri = [
        1 - _tvd((codes_a[:, i] * sizes[j] + codes_a[:, j]) * sizes[k] + codes_a[:, k],
                 (codes_b[:, i] * sizes[j] + codes_b[:, j]) * sizes[k] + codes_b[:, k],
                 int(sizes[i] * sizes[j] * sizes[k]))
        for i, j, k in triples
    ]
    return {"univariate": float(np.mean(uni)), "bivariate": float(np.mean(bi)), "trivariate": float(np.mean(tri))}


# ---------------------------------------------------------------------------
# Numeric encoding of the rows (similarity and distances)
# ---------------------------------------------------------------------------

def evaluation_view(a: pd.DataFrame, b: pd.DataFrame, types: dict[str, str]
                    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Two tables prepared as the evaluation step prepares them (deepsynth/evaluation/fidelity.py).

    The missing code -1 of the categorical/ordinal columns becomes NaN, and the column lists are in
    the evaluation step's order: continuous, then ordinal, then categorical columns, each in table order.

    Args:
        a (pd.DataFrame): First table.
        b (pd.DataFrame): Second table (same columns).
        types (dict[str, str]): Column -> "continue", "ord" or "cat".

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]: The two prepared copies, the continuous
            columns and the categorical (ordinal + nominal) columns.
    """
    continuous = [c for c in a.columns if types[c] == "continue"]
    categorical = [c for c in a.columns if types[c] == "ord"] + [c for c in a.columns if types[c] == "cat"]
    return (mark_missing(a.copy(), categorical), mark_missing(b.copy(), categorical), continuous, categorical)


def _encode(a: pd.DataFrame, b: pd.DataFrame, continuous: list[str], categorical: list[str]
            ) -> tuple[np.ndarray, np.ndarray]:
    """The evaluation step's numeric encoding of two prepared tables (see evaluation_view).

    Continuous columns are standardised and categorical columns one-hot, with one column for missing.
    The encoding must stay below _MAX_ENCODED_WIDTH columns.

    Args:
        a (pd.DataFrame): First prepared table.
        b (pd.DataFrame): Second prepared table.
        continuous (list[str]): Its continuous columns.
        categorical (list[str]): Its categorical (ordinal + nominal) columns.

    Returns:
        tuple[np.ndarray, np.ndarray]: The encoded rows of a and of b.

    Raises:
        ValueError: If the encoding would be wider than _MAX_ENCODED_WIDTH columns.
    """
    widths = {c: len(set(a[c].dropna().unique()) | set(b[c].dropna().unique())) + 1 for c in categorical}
    width = len(continuous) + sum(widths.values())
    if width > _MAX_ENCODED_WIDTH:
        worst = sorted(widths, key=widths.get, reverse=True)[:5]
        raise ValueError(
            f"The numeric encoding of the rows would have {width} columns (limit {_MAX_ENCODED_WIDTH}): "
            f"too many distinct values in the non-numeric columns {[(c, widths[c]) for c in worst]}. "
            "Check the column types in row 0 of the processed dataset."
        )
    return _encode_numeric(a, b, continuous, categorical)


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def similarity_scores(a: pd.DataFrame, b: pd.DataFrame, types: dict[str, str], folds: int, seed: int) -> dict[str, float]:
    """Discriminator AUC (cross-validated), MMD (RBF) and Frechet distance between two tables.

    MMD and Frechet come from the evaluation step's own global_fidelity, so they are exactly its numbers.

    Args:
        a (pd.DataFrame): First table.
        b (pd.DataFrame): Second table (same columns).
        types (dict[str, str]): Column -> "continue", "ord" or "cat".
        folds (int): Folds of the discriminator's cross-validation.
        seed (int): Seed of the discriminator and of its folds.

    Returns:
        dict[str, float]: discriminator_auc, mmd and frechet.
    """
    a, b, continuous, categorical = evaluation_view(a, b, types)
    xa, xb = _encode(a, b, continuous, categorical)              # first: it refuses a too-wide encoding
    fidelity = global_fidelity(a, b, continuous, categorical)

    z = np.vstack([xa, xb])
    y = np.r_[np.zeros(len(xa)), np.ones(len(xb))]
    auc = cross_val_score(
        HistGradientBoostingClassifier(random_state=seed), z, y,
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed), scoring="roc_auc",
    ).mean()
    return {"discriminator_auc": float(auc), "mmd": fidelity["mmd2_rbf"], "frechet": fidelity["frechet_distance"]}


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

def _row_hashes(df: pd.DataFrame, decimals: int) -> np.ndarray:
    rounded = df.apply(pd.to_numeric, errors="coerce").round(decimals).fillna(-1e9)
    return pd.util.hash_pandas_object(rounded, index=False).to_numpy()


def distance_scores(real: pd.DataFrame, synth: pd.DataFrame, types: dict[str, str], decimals: int) -> dict[str, float]:
    """Synthetic -> real against real -> other real: identical rows, closest-record distance, NNDR.

    The distances use the evaluation step's encoding (see evaluation_view); identical rows are found
    on the tables as they are.

    Args:
        real (pd.DataFrame): The real table.
        synth (pd.DataFrame): The synthetic table (same columns).
        types (dict[str, str]): Column -> "continue", "ord" or "cat".
        decimals (int): Decimals kept when looking for identical rows.

    Returns:
        dict[str, float]: The shares of identical rows, and the DCR and NNDR summaries.
    """
    xr, xs = _encode(*evaluation_view(real, synth, types))

    nn = NearestNeighbors(n_neighbors=3).fit(xr)
    d_syn, _ = nn.kneighbors(xs, n_neighbors=2)
    d_real, idx = nn.kneighbors(xr, n_neighbors=3)
    d_real = np.sort(np.where(idx == np.arange(len(xr))[:, None], np.inf, d_real), axis=1)   # drop the record itself

    def ratio(d: np.ndarray) -> np.ndarray:
        return d[:, 0] / np.clip(d[:, 1], 1e-12, None)

    h_real, h_syn = _row_hashes(real, decimals), _row_hashes(synth, decimals)
    uniq, counts = np.unique(h_real, return_counts=True)
    return {
        "identical_synth": float(np.isin(h_syn, h_real).mean()),
        "identical_real": float(np.isin(h_real, uniq[counts > 1]).mean()),
        "dcr_median_synth": float(np.median(d_syn[:, 0])),
        "dcr_median_real": float(np.median(d_real[:, 0])),
        "dcr_p5_synth": float(np.percentile(d_syn[:, 0], 5)),
        "dcr_p5_real": float(np.percentile(d_real[:, 0], 5)),
        "nndr_median_synth": float(np.median(ratio(d_syn))),
        "nndr_median_real": float(np.median(ratio(d_real[:, :2]))),
    }


# ---------------------------------------------------------------------------
# All scores
# ---------------------------------------------------------------------------

def compute_global_scores(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    types: dict[str, str],
    *,
    n_bins: int,
    max_pairs: int,
    max_triples: int,
    folds: int,
    decimals: int,
    seed: int,
) -> dict:
    """Accuracy, similarity and distance scores of `synth` against `real` (same columns).

    `types` gives each column's type: "continue", "ord" or "cat" (row 0 of the processed dataset).

    Returns {"full", "half_synth", "half_real"} (accuracy + similarity scores), "distances", and the sizes.
    """
    bad = {c: types.get(c) for c in real.columns if types.get(c) not in ("continue", "ord", "cat")}
    if bad:
        raise ValueError(f"Every column needs the type 'continue', 'ord' or 'cat'; got {dict(list(bad.items())[:5])}")
    kinds = {c: ("numeric" if types[c] == "continue" else "categorical") for c in real.columns}
    columns = list(real.columns)
    if list(synth.columns) != columns:
        synth = synth[columns]
    p = len(columns)
    if p < 3:
        raise ValueError(f"The global scores need at least 3 variables, got {p}.")
    if len(real) < 4 or len(synth) < 4:
        raise ValueError("The global scores need at least 4 real and 4 synthetic rows.")

    rng = np.random.default_rng(seed)

    # the same pairs and triples of variables are used by every accuracy comparison
    pairs = np.array(list(zip(*np.triu_indices(p, k=1))))
    if len(pairs) > max_pairs:
        pairs = pairs[rng.choice(len(pairs), size=max_pairs, replace=False)]
    triples = np.array([rng.choice(p, size=3, replace=False) for _ in range(min(max_triples, comb(p, 3)))])

    # two random halves of the real data and a random half of the synthetic data, all of the same size
    half = len(real) // 2
    half = min(half, len(synth))
    perm_real, perm_syn = rng.permutation(len(real)), rng.permutation(len(synth))
    real_a = real.iloc[perm_real[:half]].reset_index(drop=True)
    real_b = real.iloc[perm_real[half: 2 * half]].reset_index(drop=True)
    synth_half = synth.iloc[perm_syn[:half]].reset_index(drop=True)

    def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
        codes_a, codes_b, sizes = build_codes(a, b, kinds, n_bins)
        out = accuracy_scores(codes_a, codes_b, sizes, pairs, triples)
        out.update(similarity_scores(a, b, types, folds, seed))
        return out

    return {
        "full": compare(real, synth),
        "half_synth": compare(real_a, synth_half),
        "half_real": compare(real_a, real_b),
        "distances": distance_scores(real, synth, types, decimals),
        "sizes": {"real": len(real), "synthetic": len(synth), "half": half,
                  "variables": p, "pairs": len(pairs), "triples": len(triples)},
    }
