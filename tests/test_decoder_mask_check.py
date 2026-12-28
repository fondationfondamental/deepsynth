"""The check of the decoder's missing-value input (deepsynth/analysis/decoder_mask_check.py), on fake data only."""

import numpy as np
import pandas as pd
import pytest
import torch

from deepsynth.analysis.decoder_mask_check import (EMPTIED, PREDICTED, REAL_PATTERN, column_scores, decode_three_ways,
                                                   mixture_means, on_output_levels, own_correlation,
                                                   pair_table, pattern_error, presence_at_rate,
                                                   spearman_pairs, table_scores)
from deepsynth.preprocessing.normal_score import MidRankNormalTransformer


class _PatternDecoder:
    """A stand-in decoder: column 0 is drawn around 0 with the patient's own pattern, around 5 without it."""

    def __init__(self, seen: np.ndarray) -> None:
        """Remember the real pattern.

        Args:
            seen (np.ndarray): The real pattern, shape (patients, columns).
        """
        self.seen = torch.from_numpy(seen.astype(np.float32))

    def decode_from_latent(self, z: torch.Tensor, pattern: torch.Tensor) -> tuple:
        """The nine outputs of TabVAE.decode_from_latent, one mixture component.

        Args:
            z (torch.Tensor): The latents.
            pattern (torch.Tensor): The missing-value pattern.

        Returns:
            tuple: The outputs.
        """
        right = (pattern == self.seen).all(dim=1, keepdim=True).float()
        mu = (5 * (1 - right)).expand_as(pattern).unsqueeze(-1)
        return mu[..., 0], torch.zeros_like(mu), mu, torch.full_like(mu, -5.0), [], [], 10 * self.seen - 5, [], []


def _real(n: int = 200) -> pd.DataFrame:
    """Two score columns; the second is missing for half of the patients.

    Args:
        n (int): The patients.

    Returns:
        pd.DataFrame: The scores.
    """
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    table.loc[::2, "b"] = np.nan
    return table


def test_only_the_third_way_gives_the_decoder_the_real_pattern() -> None:
    """Patients with a missing cell are decoded wrongly with ones everywhere, and rightly with their pattern."""
    real = _real()
    tables = decode_three_ways(_PatternDecoder(real.notna().to_numpy()), torch.zeros(len(real), 3), real, n_draws=2)
    assert [len(tables[w]) for w in (PREDICTED, EMPTIED, REAL_PATTERN)] == [2, 2, 2]
    incomplete = real["b"].isna()
    assert tables[EMPTIED][0].loc[incomplete, "a"].mean() == pytest.approx(5, abs=0.1)
    assert tables[REAL_PATTERN][0]["a"].mean() == pytest.approx(0, abs=0.1)
    assert (tables[REAL_PATTERN][0].isna() == real.isna()).all().all()


def test_latents_of_another_number_of_patients_are_refused() -> None:
    """The rows must be the same patients."""
    real = _real(10)
    with pytest.raises(ValueError, match="9 latents but 10 patients"):
        decode_three_ways(_PatternDecoder(real.notna().to_numpy()), torch.zeros(9, 3), real)


def test_presence_follows_the_real_rate() -> None:
    """A column with 25 % observed keeps its 25 % highest probabilities."""
    probabilities = np.linspace(0, 1, 100).reshape(-1, 1)
    present = presence_at_rate(probabilities, np.array([0.25]))
    assert present.sum() == 25 and present[-25:].all()


def test_column_scores_and_an_empty_column() -> None:
    """A shift of +1 gives distance 1 and shift +1; an empty column gives no score."""
    real = pd.DataFrame({"a": [0.0, 1.0, np.nan], "b": [0.0, 1.0, 2.0]})
    other = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [np.nan] * 3})
    scores = column_scores(real, other)
    assert scores.loc["a"].tolist() == pytest.approx([1.0, 1.0]) and scores.loc["b"].isna().all()


def test_a_table_equal_to_the_real_one_scores_zero() -> None:
    """Every score is 0, before and after the conversion to original units."""
    values = _real()
    transformers = {}
    real = values.copy()
    for column in values:
        known = values[column].notna()
        transformers[column] = MidRankNormalTransformer()
        real.loc[known, column] = transformers[column].fit_transform(values.loc[known, [column]].to_numpy()).ravel()
    assert all(v == pytest.approx(0, abs=1e-9) for v in table_scores(real, real, transformers, [0.05]).values()
               if v is not None)


def test_output_levels_hold_only_the_real_levels() -> None:
    """Smooth scores of a five-level column fall back on the five real scores."""
    rng = np.random.default_rng(1)
    transformer = MidRankNormalTransformer()
    real = pd.DataFrame({"a": transformer.fit_transform(rng.integers(0, 5, 300).reshape(-1, 1)).ravel()})
    smooth = pd.DataFrame({"a": rng.normal(size=300)})
    first, second = on_output_levels(real, smooth, {"a": transformer})
    assert np.allclose(first["a"], real["a"]) and second["a"].nunique() == 5


def test_pattern_error_sees_a_lost_pattern() -> None:
    """Two columns always missing together, against missing independently."""
    rng = np.random.default_rng(2)
    missing = rng.random(2000) < 0.5
    real = pd.DataFrame({"a": np.where(missing, np.nan, 1.0), "b": np.where(missing, np.nan, 1.0)})
    other = pd.DataFrame({"a": np.where(missing, np.nan, 1.0), "b": np.where(rng.random(2000) < 0.5, np.nan, 1.0)})
    assert pattern_error(real, real) == 0 and pattern_error(real, other) == pytest.approx(1, abs=0.1)
    assert pattern_error(real.fillna(1), real.fillna(1)) is None


def test_pairs_keep_the_strong_ones_largest_loss_first() -> None:
    """Weak real correlations are left out; the pair that lost the most is first."""
    real = pd.Series({("a", "b"): 0.9, ("a", "c"): 0.5, ("b", "c"): 0.1})
    final = pd.Series({("a", "b"): 0.8, ("a", "c"): 0.0, ("b", "c"): 0.0})
    assert list(pair_table({"final": final}, real).index) == ["a x c", "a x b"]


def test_ordinal_pairs_are_not_listed_among_themselves() -> None:
    """Every pair has at least one continuous column."""
    pairs = spearman_pairs(pd.DataFrame({"a": [1.0, 2, 3]}), pd.DataFrame({"o": [1, 2, 3], "p": [3, 2, 1]}))
    assert list(pairs.index) == [("a", "o"), ("a", "p")] and pairs.tolist() == pytest.approx([1, -1])


def test_own_correlation_compares_each_patient_with_themselves() -> None:
    """The same order gives 1, a missing cell is left out, a constant decoded column gives no correlation."""
    real = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [1.0, 2.0, 3.0, 4.0]})
    decoded = pd.DataFrame({"a": [10.0, 20.0, 30.0, -5.0], "b": [0.0] * 4})
    result = own_correlation(real, decoded)
    assert result["a"] == pytest.approx(1) and np.isnan(result["b"])


def test_mixture_means_use_the_real_pattern() -> None:
    """The stand-in decoder gives 0 everywhere only when it receives each patient's own pattern."""
    real = _real(20)
    means = mixture_means(_PatternDecoder(real.notna().to_numpy()), torch.zeros(20, 3), real)
    assert means.shape == real.shape and (means == 0).all().all()
