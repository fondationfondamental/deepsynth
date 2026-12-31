"""The check of the decoder's missing-value input (deepsynth/analysis/decoder_mask_check.py), on fake data only."""

import numpy as np
import pandas as pd
import pytest
import torch

from deepsynth.analysis.decoder_mask_check import (EMPTIED, HALVES, PREDICTED, PREDICTED_PATTERN, REAL_PATTERN,
                                                   column_scores, decode_ways, missing_pattern_verdict,
                                                   mixture_means, on_output_levels, own_correlation,
                                                   pair_table, pattern_error, pipeline_way, presence_at_rate,
                                                   remembered_verdict, spearman_pairs, table_scores)
from deepsynth.preprocessing.normal_score import MidRankNormalTransformer
from deepsynth.vae_continue.decode import decode_latents
from deepsynth.vae_continue.model import TabVAE, observed_cells


class _PatternDecoder:
    """A stand-in decoder: column 0 is drawn around 0 with the patient's own pattern, around 5 without it."""

    def __init__(self, seen: np.ndarray) -> None:
        """Remember the real pattern.

        Args:
            seen (np.ndarray): The real pattern, shape (patients, columns).
        """
        self.seen = torch.from_numpy(seen.astype(np.float32))
        self.received: list[torch.Tensor] = []

    def decode_from_latent(self, z: torch.Tensor, pattern: torch.Tensor) -> tuple:
        """The nine outputs of TabVAE.decode_from_latent, one mixture component.

        Args:
            z (torch.Tensor): The latents.
            pattern (torch.Tensor): The missing-value pattern.

        Returns:
            tuple: The outputs.
        """
        self.received.append(pattern.clone())
        right = (pattern == self.seen).all(dim=1, keepdim=True).float()
        mu = (5 * (1 - right)).expand_as(pattern).unsqueeze(-1)
        return mu[..., 0], torch.zeros_like(mu), mu, torch.full_like(mu, -5.0), [], [], 10 * self.seen - 5, [], []


class _LatentHeadDecoder(_PatternDecoder):
    """The same stand-in, trained with missing_head_input "latent": its missing-cell head gives fixed logits."""

    missing_head_input = "latent"

    def __init__(self, seen: np.ndarray, logits: torch.Tensor) -> None:
        """Remember the real pattern and the logits of the missing-cell head.

        Args:
            seen (np.ndarray): The real pattern, shape (patients, columns).
            logits (torch.Tensor): The logits the head returns, same shape.
        """
        super().__init__(seen)
        self.logits = logits

    def dec_mask_latent(self, z: torch.Tensor) -> torch.Tensor:
        """The missing-cell head: the fixed logits, whatever the latent.

        Args:
            z (torch.Tensor): The latents.

        Returns:
            torch.Tensor: The logits.
        """
        return self.logits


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


def test_an_old_model_keeps_its_three_ways() -> None:
    """latent_and_pattern: patients with a missing cell are decoded wrongly with ones everywhere, rightly with theirs."""
    real = _real()
    decoder = _PatternDecoder(real.notna().to_numpy())
    tables = decode_ways(decoder, torch.zeros(len(real), 3), real, n_draws=2)
    assert pipeline_way(decoder) == PREDICTED and list(tables) == [PREDICTED, EMPTIED, REAL_PATTERN]
    assert [len(t) for t in tables.values()] == [2, 2, 2]
    incomplete = real["b"].isna()
    assert tables[EMPTIED][0].loc[incomplete, "a"].mean() == pytest.approx(5, abs=0.1)
    assert tables[REAL_PATTERN][0]["a"].mean() == pytest.approx(0, abs=0.1)
    assert (tables[REAL_PATTERN][0].isna() == real.isna()).all().all()


def test_a_latent_model_is_decoded_with_its_predicted_pattern() -> None:
    """missing_head_input latent: two ways; the decoder gets exactly the pattern of the output table."""
    real = _real(20)
    logits = torch.from_numpy(np.random.default_rng(3).normal(size=(20, 2)).astype(np.float32))
    decoder = _LatentHeadDecoder(real.notna().to_numpy(), logits)
    tables = decode_ways(decoder, torch.zeros(20, 3), real, n_draws=2)
    expected = observed_cells(torch.sigmoid(logits), real.notna().to_numpy().mean(axis=0)).numpy() > 0
    assert pipeline_way(decoder) == PREDICTED_PATTERN and list(tables) == [PREDICTED_PATTERN, REAL_PATTERN]
    assert all(np.array_equal(t.notna().to_numpy(), expected) for t in tables[PREDICTED_PATTERN])
    assert np.array_equal(decoder.received[0].numpy() > 0, expected)
    assert (tables[REAL_PATTERN][0].isna() == real.isna()).all().all()


def test_a_trained_latent_model_gets_the_pattern_of_the_decoding_step(tmp_path) -> None:
    """A real TabVAE: the missing cells of the check are those decode.py writes, each column with its real share."""
    torch.manual_seed(0)
    real = _real(40)
    real.loc[1::4, "a"] = np.nan
    model = TabVAE(n_num=2, hidden_dim=8, z_dim=4, n_gmm_components=2, missing_head_input="latent").eval()
    z = torch.randn(40, 4)
    processed = tmp_path / "processed.csv"
    pd.concat([pd.DataFrame([["continue", "continue"]], columns=real.columns), real.astype(object)]).to_csv(
        processed, index=False)
    written, _, _ = decode_latents(z.numpy(), model, torch.device("cpu"), processed_csv=str(processed),
                                   continuous_cols=list(real.columns))
    tables = decode_ways(model, z, real, n_draws=1)
    assert np.array_equal(tables[PREDICTED_PATTERN][0].notna().to_numpy(), ~np.isnan(written))
    assert tables[PREDICTED_PATTERN][0].notna().sum().tolist() == real.notna().sum().tolist()


@pytest.mark.parametrize("decoder_kind", ["latent_and_pattern", "latent"])
def test_latents_of_another_number_of_patients_are_refused(decoder_kind: str) -> None:
    """The rows must be the same patients, whatever the way."""
    real = _real(10)
    seen = real.notna().to_numpy()
    decoder = _PatternDecoder(seen) if decoder_kind == "latent_and_pattern" else _LatentHeadDecoder(
        seen, torch.zeros(10, 2))
    with pytest.raises(ValueError, match="9 latents but 10 patients"):
        decode_ways(decoder, torch.zeros(9, 3), real)


def _scores(output: float | None, best: float, halves: float) -> dict[str, dict[str, float | None]]:
    """Summary lines with the same numbers for both scores of the missing-pattern verdict.

    Args:
        output (float | None): The score of the pipeline's way.
        best (float): The score with the real pattern.
        halves (float): The score of two halves of the real patients.

    Returns:
        dict[str, dict[str, float | None]]: line name -> scores.
    """
    return {PREDICTED_PATTERN: {"distance": output, "in values": output},
            REAL_PATTERN: {"distance": best, "in values": best},
            HALVES: {"distance": halves, "in values": halves}}


@pytest.mark.parametrize(("output", "verdict"), [
    (0.05, "PASS"),            # no loss at all
    (0.075, "PASS"),           # loses 0.025, exactly the gap of two halves
    (0.0751, "FAIL"),          # loses a little more
    (None, "not computed"),
])
def test_missing_pattern_verdict(output: float | None, verdict: str) -> None:
    """The pipeline's way may lose at most what two halves of the real patients differ by."""
    lines = missing_pattern_verdict(_scores(output, 0.05, 0.025), PREDICTED_PATTERN)
    assert len(lines) == 3 and lines[0].startswith("Missing pattern: predicted pattern")
    assert all(line.endswith(verdict) for line in lines[1:])


def test_missing_pattern_verdict_of_an_old_model_uses_its_way() -> None:
    """latent_and_pattern: the way compared is the old decoding."""
    scores = _scores(0.2, 0.05, 0.025)
    scores[PREDICTED] = scores.pop(PREDICTED_PATTERN)
    lines = missing_pattern_verdict(scores, PREDICTED)
    assert PREDICTED in lines[0] and lines[1].endswith("FAIL")


def test_a_nan_score_is_not_computed() -> None:
    """NaN is not compared."""
    assert missing_pattern_verdict(_scores(0.05, 0.05, float("nan")), PREDICTED_PATTERN)[1].endswith("not computed")


def test_every_column_remembered_passes() -> None:
    """Every column at or above 0.7, the limit itself included."""
    assert remembered_verdict(pd.Series({"a": 0.95, "b": 0.7})) == [
        "Columns remembered: own, mean >= 0.7: PASS, 2 columns"]


def test_forgotten_columns_are_named_lowest_first() -> None:
    """A column below the limit or without a correlation fails; those without one come first."""
    lines = remembered_verdict(pd.Series({"a": 0.95, "b": 0.52, "c": np.nan, "d": 0.69}))
    assert lines == ["Columns remembered: own, mean >= 0.7: FAIL, 3 of 4 columns: c (none), b (0.52), d (0.69)"]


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
