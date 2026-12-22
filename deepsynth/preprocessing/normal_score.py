"""Normal scores of a continuous column: the map from original units to N(0, 1) used by build_dataset.

Before any model sees the data, each continuous column (and each sin/cos column of a time of day) is turned
into scores on a bell curve: the median patient gets about 0, a patient above 98 % of the others about +2.
preprocessing.normal_score says how, with three values:

    sklearn_quantile   scikit-learn's QuantileTransformer(output_distribution="normal"), for every column
                       (the behaviour of every run before this setting existed). It can send patients to
                       the isolated scores -5.199 / +5.199, a fixed bound of scikit-learn where a bell curve
                       puts 1 patient in 10 million. On build_dataset's float32 values this happens to the
                       lowest level of columns whose lowest value is 0 or small (Likert items, sum scores,
                       counts: often 10-50 % of the patients), to every patient of a constant column whose value is 0
                       or small, to
                       both levels of a 0/1 column, and to the lowest and highest patient of an unclipped
                       column.
    mid_rank           MidRankNormalTransformer below, for every column: each distinct value gets the normal
                       quantile of its middle rank. Tied patients (a floor level, the patients on a clip
                       value) share one score next to their neighbours (a 25 % floor: Phi^-1(0.125) =
                       -1.15); the most extreme of n distinct values gets Phi^-1(1 - 0.5/n) (2.89 for
                       n = 263). On an ordinary column the scores are almost those of sklearn_quantile.
                       Back to values: each distinct value owns its range of ranks, and a score gives the
                       value whose range holds its rank (a 25 % floor gets 25 % of the scores back). The
                       output holds only values of the training data: integers stay integers.
    auto               decided per column, from the column's own data (choose_normal_score): the column is
                       fitted with sklearn_quantile; if any of its patients gets -5.199 or +5.199, the method
                       broke on this column and it is fitted again with mid_rank; otherwise it keeps the
                       sklearn_quantile scores unchanged. No column is named anywhere: the same rule decides
                       for any dataset.

The choice of every column, and why, is printed by build_dataset, saved in processed/normal_scores.json and
shown in the report (section "Preprocessing").

Both transformers have fit_transform / inverse_transform on one column of shape (n, 1), and both are
pickled in processed/quantile_transformers.pkl, so the code that maps synthetic values back to original
units (decode_dataset.inverse_quantile, evaluation/tails.py, evaluation/tstr_trtr.py) works with either.
"""

import numpy as np
from scipy.stats import norm
from sklearn.preprocessing import QuantileTransformer

from deepsynth.config import NORMAL_SCORES

SKLEARN_BOUND = float(norm.ppf(1 - 1e-7))   # scikit-learn's bound for the normal output: 5.1993...
BOUND_TOLERANCE = 1e-3                       # a score this close to the bound counts as on it


def _column(x: np.ndarray, name: str) -> np.ndarray:
    """One column of shape (n, 1) as a flat float64 array.

    Args:
        x (np.ndarray): The values, shape (n, 1).
        name (str): What the values are, for the error message.

    Returns:
        np.ndarray: The values, shape (n,).

    Raises:
        ValueError: If x is not of shape (n, 1).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 1:
        raise ValueError(f"{name}: expected one column of shape (n, 1), got shape {x.shape}")
    return x[:, 0]


class MidRankNormalTransformer:
    """Map one column to normal scores by mid-ranks, and back to the training value whose ranks hold the score.

    Attributes:
        values_ (np.ndarray): The distinct training values, increasing.
        scores_ (np.ndarray): Their normal scores, increasing.
    """

    def __init__(self) -> None:
        """An unfitted transformer."""
        self.values_: np.ndarray | None = None
        self.scores_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "MidRankNormalTransformer":
        """Learn the score of each distinct value of the observed (non-missing) training values.

        Distinct values v_1 < ... < v_m with counts c_1 ... c_m, n = sum(c): the mid-rank probability of
        v_j is p_j = (c_1 + ... + c_{j-1} + c_j / 2) / n (tied rows share their average rank), and its
        score is z_j = Phi^-1(p_j). One distinct value: p = 0.5, score 0.

        Args:
            x (np.ndarray): The training values, shape (n, 1), no missing value.

        Returns:
            MidRankNormalTransformer: self, fitted.

        Raises:
            ValueError: If x is not one column, is empty, or holds a missing or infinite value.
        """
        values = _column(x, "fit")
        if values.size == 0:
            raise ValueError("fit: no value to fit")
        if not np.all(np.isfinite(values)):
            raise ValueError("fit: the training values must be observed (no missing or infinite value)")
        distinct, counts = np.unique(values, return_counts=True)
        below = np.cumsum(counts) - counts                 # rows strictly below each distinct value
        self.values_ = distinct
        self.scores_ = norm.ppf((below + counts / 2) / values.size)
        return self

    def _fitted(self) -> tuple[np.ndarray, np.ndarray]:
        """The fitted values and scores.

        Returns:
            tuple[np.ndarray, np.ndarray]: values_, scores_.

        Raises:
            ValueError: If the transformer is not fitted.
        """
        if self.values_ is None or self.scores_ is None:
            raise ValueError("MidRankNormalTransformer is not fitted: call fit first")
        return self.values_, self.scores_

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Values to scores: a training value gets its score, a value between two training values the
        linear interpolation, a value outside the training range the score of the nearest end.

        Args:
            x (np.ndarray): The values, shape (n, 1); missing values stay missing.

        Returns:
            np.ndarray: The scores, shape (n, 1).

        Raises:
            ValueError: If the transformer is not fitted or x is not one column.
        """
        values, scores = self._fitted()
        return _interpolate(_column(x, "transform"), values, scores)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        """Scores to values: the training value whose range of ranks holds the score's rank.

        Each distinct value v_j owns the ranks (upper_{j-1}, upper_j] (see _rank_limits). A score z has the
        rank p = Phi(z) and gives back the first value whose upper limit is >= p. A training score gives back
        exactly its own value, a floor level held by 26 % of the patients gets 26 % of the scores, and a score
        beyond either end gives the end value, so a value never leaves the observed (clipped) range. The output
        holds only training values (no interpolation between them).

        Args:
            z (np.ndarray): The scores, shape (n, 1); missing values stay missing.

        Returns:
            np.ndarray: The values, shape (n, 1).

        Raises:
            ValueError: If the transformer is not fitted or z is not one column.
        """
        values, scores = self._fitted()
        z = _column(z, "inverse_transform")
        out = np.full(z.shape, np.nan)
        known = ~np.isnan(z)
        index = np.searchsorted(_rank_limits(scores), norm.cdf(z[known]), side="left")
        out[known] = values[np.minimum(index, values.size - 1)]
        return out.reshape(-1, 1)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """fit, then transform the same values.

        Args:
            x (np.ndarray): The training values, shape (n, 1), no missing value.

        Returns:
            np.ndarray: Their scores, shape (n, 1).

        Raises:
            ValueError: See fit.
        """
        return self.fit(x).transform(x)


def _rank_limits(scores: np.ndarray) -> np.ndarray:
    """The upper rank limit of each distinct training value, rebuilt from the saved scores.

    fit gives v_j the mid-rank p_j = Phi(score_j), the middle of its range (upper_{j-1}, upper_j], so
    upper_j = 2 p_j - upper_{j-1}, with upper_0 = 0. Only the scores are needed, so transformers pickled
    before this function existed work too. The last limit is set to 1 and the limits are made non-decreasing,
    against rounding errors.

    Args:
        scores (np.ndarray): The increasing scores of the distinct training values.

    Returns:
        np.ndarray: The upper limits, same shape, non-decreasing, the last one exactly 1.
    """
    ranks = norm.cdf(scores)
    limits = np.empty_like(ranks)
    previous = 0.0
    for j, rank in enumerate(ranks):
        previous = 2.0 * rank - previous
        limits[j] = previous
    limits[-1] = 1.0
    return np.maximum.accumulate(limits)


def _interpolate(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """np.interp (clamped at both ends) that keeps missing values missing.

    Args:
        x (np.ndarray): Where to interpolate, shape (n,).
        xp (np.ndarray): Increasing points.
        fp (np.ndarray): Their values.

    Returns:
        np.ndarray: The interpolated values, shape (n, 1).
    """
    out = np.full(x.shape, np.nan)
    known = ~np.isnan(x)
    out[known] = np.interp(x[known], xp, fp)
    return out.reshape(-1, 1)


def normal_transformer(kind: str, n_quantiles: int, seed: int,
                       n_observed: int) -> QuantileTransformer | MidRankNormalTransformer:
    """A new, unfitted normal-score transformer of one column.

    Args:
        kind (str): "sklearn_quantile" or "mid_rank" (one method; "auto" is decided by choose_normal_score).
        n_quantiles (int): Quantiles of the scikit-learn transformer (preprocessing.quantile_transformer),
            capped at the number of observed values. Not used by mid_rank.
        seed (int): Seed of the scikit-learn transformer. Not used by mid_rank.
        n_observed (int): Number of observed values of the column.

    Returns:
        QuantileTransformer | MidRankNormalTransformer: The transformer.

    Raises:
        ValueError: If kind is unknown.
    """
    if kind == "sklearn_quantile":
        return QuantileTransformer(n_quantiles=min(n_quantiles, n_observed), output_distribution="normal",
                                   random_state=seed)
    if kind == "mid_rank":
        return MidRankNormalTransformer()
    raise ValueError(f"unknown normal score {kind!r}, expected one of {list(NORMAL_SCORES)}")


def share_at_bound(scores: np.ndarray) -> float:
    """The share of the observed scores at scikit-learn's -5.199 or +5.199.

    Args:
        scores (np.ndarray): The scores of one column, any shape; NaN = missing.

    Returns:
        float: The share (0 without an observed score).
    """
    observed = np.asarray(scores, dtype=np.float64).ravel()
    observed = observed[~np.isnan(observed)]
    if observed.size == 0:
        return 0.0
    return float(np.mean(np.abs(observed) >= SKLEARN_BOUND - BOUND_TOLERANCE))


def choose_normal_score(setting: str, values: np.ndarray, n_quantiles: int,
                        seed: int) -> tuple[QuantileTransformer | MidRankNormalTransformer, np.ndarray,
                                            dict[str, object]]:
    """Fit the normal score of one column as preprocessing.normal_score says, and record the choice.

    The column is always fitted with sklearn_quantile first, to measure the share of its patients at
    +-5.199 (shown in the report as the reason). Then:
        sklearn_quantile: that fit is used;
        mid_rank: the column is fitted with mid_rank;
        auto: mid_rank if that share is above 0 (the method broke on this column), else that fit is used.

    Args:
        setting (str): preprocessing.normal_score: "sklearn_quantile", "mid_rank" or "auto".
        values (np.ndarray): The observed (clipped) values of the column, shape (n, 1), no missing value.
        n_quantiles (int): preprocessing.quantile_transformer.n_quantiles.
        seed (int): preprocessing.quantile_transformer.seed.

    Returns:
        tuple: The fitted transformer, the scores (shape (n, 1)), and the record of the choice:
            method ("sklearn_quantile" or "mid_rank"), share_at_bound_with_sklearn (share of the patients
            at +-5.199 with sklearn_quantile) and reason (one sentence).

    Raises:
        ValueError: If the setting is unknown.
    """
    if setting not in NORMAL_SCORES:
        raise ValueError(f"unknown normal score {setting!r}, expected one of {list(NORMAL_SCORES)}")
    sklearn = normal_transformer("sklearn_quantile", n_quantiles, seed, len(values))
    sklearn_scores = sklearn.fit_transform(values)
    share = share_at_bound(sklearn_scores)
    at_bound = f"{100 * share:.1f}% of its patients at +-5.2 with sklearn_quantile"
    if setting == "sklearn_quantile":
        method, reason = "sklearn_quantile", f"set in the config ({at_bound})"
    elif setting == "mid_rank":
        method, reason = "mid_rank", f"set in the config ({at_bound})"
    elif share > 0:
        method, reason = "mid_rank", f"auto: {at_bound}, so mid_rank"
    else:
        method, reason = "sklearn_quantile", "auto: no patient at +-5.2 with sklearn_quantile, so kept"
    record = {"method": method, "share_at_bound_with_sklearn": share, "reason": reason}
    if method == "sklearn_quantile":
        return sklearn, sklearn_scores, record
    mid = MidRankNormalTransformer()
    return mid, mid.fit_transform(values), record


def describe_choices(setting: str, choices: dict[str, dict[str, object]]) -> str:
    """The choices of build_dataset in a few lines: names and shares only, never a value.

    Args:
        setting (str): preprocessing.normal_score.
        choices (dict[str, dict[str, object]]): column -> record (see choose_normal_score).

    Returns:
        str: The text printed by build_dataset.
    """
    mid = [c for c, r in choices.items() if r["method"] == "mid_rank"]
    lines = [f"Normal score (preprocessing.normal_score: {setting}): {len(mid)} of {len(choices)} columns use "
             f"mid_rank, {len(choices) - len(mid)} use sklearn_quantile."]
    if setting == "auto" and mid:
        lines.append("  switched to mid_rank (share of patients at +-5.2 with sklearn_quantile): "
                     + ", ".join(f"{c} {100 * float(choices[c]['share_at_bound_with_sklearn']):.1f}%" for c in mid))
    return "\n".join(lines)
