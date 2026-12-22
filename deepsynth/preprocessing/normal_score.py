"""Normal scores of a continuous column: the map from original units to N(0, 1) used by build_dataset.

Two kinds, chosen by preprocessing.normal_score:

    sklearn_quantile   scikit-learn's QuantileTransformer(output_distribution="normal"). It can send the
                       lowest and highest training values to -5.199 and +5.199 (a fixed bound of
                       scikit-learn, not a property of the data): on build_dataset's float32 values, the
                       lowest level of few-level columns (often 10-50 % of the rows), constant and two-value
                       columns, and the clipped minimum of some continuous columns (float rounding).
    mid_rank           MidRankNormalTransformer below: each distinct value gets the normal quantile of its
                       mid-rank, so the most extreme of n values gets about Phi^-1(1 - 0.5/n) (2.89 for
                       n = 263), and tied values (a floor level, the rows on a clip value) share one score
                       next to their neighbours (a 25 % floor: Phi^-1(0.125) = -1.15).

Both have fit_transform / inverse_transform on one column of shape (n, 1), and both are pickled in
processed/quantile_transformers.pkl, so the code that maps synthetic values back to original units
(decode_dataset.inverse_quantile, evaluation/tails.py, evaluation/tstr_trtr.py) works with either.
"""

import numpy as np
from scipy.stats import norm
from sklearn.preprocessing import QuantileTransformer

from deepsynth.config import NORMAL_SCORES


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
    """Map one column to normal scores by mid-ranks, and back by linear interpolation.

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
        """Scores to values, by linear interpolation; a score outside the training scores gives the
        nearest end value, so a value never leaves the observed (clipped) range.

        Args:
            z (np.ndarray): The scores, shape (n, 1); missing values stay missing.

        Returns:
            np.ndarray: The values, shape (n, 1).

        Raises:
            ValueError: If the transformer is not fitted or z is not one column.
        """
        values, scores = self._fitted()
        return _interpolate(_column(z, "inverse_transform"), scores, values)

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
        kind (str): "sklearn_quantile" or "mid_rank" (preprocessing.normal_score).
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
