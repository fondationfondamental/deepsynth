"""Tail recall (do the same patients stay extreme?) and the tail mass error, on fake data only."""

import json

import numpy as np
import pandas as pd
import pytest

from deepsynth.evaluation.tails import (PAIRED_STAGES, TAIL_ERROR_FLOOR, describe, stage_table, tail_mass_error,
                                        tail_mass_ratio, tail_ratio_error, tail_recall, tail_scores)
from deepsynth.report.generate import _tails_section_html
from test_tails import SETTINGS, _clipped


def _normal(n: int = 2000, seed: int = 0) -> np.ndarray:
    """Standard normal values.

    Args:
        n (int): How many.
        seed (int): The seed.

    Returns:
        np.ndarray: The values.
    """
    return np.random.default_rng(seed).normal(size=n)


# ---------------------------------------------------------------------------
# tail_recall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["upper", "lower"])
def test_an_identical_reconstruction_keeps_every_extreme_patient(side: str) -> None:
    """Same values: recall 1, no move; 100 of 2000 patients beyond the 5 % threshold.

    Args:
        side (str): The tail.
    """
    r = _normal()
    out = tail_recall(r, r.copy(), 0.05, side)
    assert out["recall"] == 1.0 and out["shrinkage"] == 0.0 and out["patients"] == 100


@pytest.mark.parametrize("side", ["upper", "lower"])
def test_halving_the_values_loses_extremes_and_pulls_them_inward(side: str) -> None:
    """Reconstruction = 0.5 x real (mean 0): recall below 1 and a negative shrinkage on both sides.

    Args:
        side (str): The tail.
    """
    r = _normal()
    out = tail_recall(r, 0.5 * r, 0.05, side)
    assert out["recall"] < 1 and out["shrinkage"] < 0


@pytest.mark.parametrize("side", ["upper", "lower"])
def test_pushing_outward_is_a_positive_shrinkage(side: str) -> None:
    """Reconstruction = 2 x real: every extreme patient stays extreme, moved outward (> 0).

    Args:
        side (str): The tail.
    """
    r = _normal()
    out = tail_recall(r, 2 * r, 0.05, side)
    assert out["recall"] == 1.0 and out["shrinkage"] > 0


def test_the_right_count_of_wrong_patients_has_a_ratio_of_1_but_a_recall_of_0() -> None:
    """The case recall exists for: the extremes are reshuffled among patients. The tail mass ratio sees nothing
    wrong; the recall sees that none of the extreme patients is still extreme."""
    r = np.arange(1000, dtype=float)
    shuffled = np.roll(r, 500)
    assert tail_mass_ratio(r, shuffled, 0.05, "upper") == pytest.approx(1.0)
    assert tail_recall(r, shuffled, 0.05, "upper")["recall"] == 0.0


def test_a_patient_missing_in_the_reconstruction_is_left_out() -> None:
    """A NaN reconstruction is not counted as kept nor as lost; a NaN real value is never extreme."""
    r = np.arange(100, dtype=float)
    rec = r.copy()
    rec[99] = np.nan                       # one of the 5 top patients has no reconstructed value
    out = tail_recall(r, rec, 0.05, "upper")
    assert out["patients"] == 4 and out["recall"] == 1.0
    real_with_hole = r.copy()
    real_with_hole[0] = np.nan
    assert tail_recall(real_with_hole, real_with_hole.copy(), 0.05, "lower")["patients"] > 0


def test_ties_at_the_threshold_are_not_extreme() -> None:
    """A tail made only of ties has no patient beyond the threshold: undefined, not 0."""
    r = np.ones(50)
    assert tail_recall(r, r.copy(), 0.05, "upper") == {"recall": None, "shrinkage": None, "patients": 0}


def test_invalid_inputs_are_refused() -> None:
    """Different lengths, no real value, a level out of range, an unknown side."""
    r = _normal(100)
    with pytest.raises(ValueError, match="length"):
        tail_recall(r, r[:50], 0.05, "upper")
    with pytest.raises(ValueError):
        tail_recall(np.full(10, np.nan), np.zeros(10), 0.05, "upper")
    with pytest.raises(ValueError, match="level"):
        tail_recall(r, r, 0.6, "upper")
    with pytest.raises(ValueError, match="side"):
        tail_recall(r, r, 0.05, "middle")


# ---------------------------------------------------------------------------
# The tail mass error
# ---------------------------------------------------------------------------


def test_a_ratio_of_1_has_no_error() -> None:
    """Exactly 0 at ratio 1 (the plan's |log(ratio + 0.05)| would give 0.049)."""
    assert tail_ratio_error(1.0) == 0.0


def test_half_and_twice_are_about_equally_bad() -> None:
    """0.5 and 2.0: 0.65 and 0.67."""
    assert tail_ratio_error(0.5) == pytest.approx(0.65, abs=0.01)
    assert tail_ratio_error(2.0) == pytest.approx(0.67, abs=0.01)


def test_no_extreme_at_all_stays_finite() -> None:
    """Ratio 0: log(0.05 / 1.05), about 3.0."""
    assert tail_ratio_error(0.0) == pytest.approx(abs(np.log(TAIL_ERROR_FLOOR / (1 + TAIL_ERROR_FLOOR))))
    assert tail_ratio_error(0.0) == pytest.approx(3.04, abs=0.01)


def test_an_undefined_ratio_has_no_error_and_a_bad_one_is_refused() -> None:
    """None stays None; a negative or infinite ratio is a bug upstream."""
    assert tail_ratio_error(None) is None
    for bad in (-0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            tail_ratio_error(bad)


def test_tail_mass_error_of_a_copy_is_0_and_of_a_clipped_table_is_positive() -> None:
    """Same table: 0; the tails clipped at p2/p98: every 1 % ratio is 0, so the error is large."""
    real = pd.DataFrame({"a": _normal(seed=1), "b": _normal(seed=2)})
    assert tail_mass_error(real, real.copy(), [0.01, 0.05]) == 0.0
    clipped = real.apply(lambda c: pd.Series(_clipped(c.to_numpy())))
    assert tail_mass_error(real, clipped, [0.01]) == pytest.approx(tail_ratio_error(0.0))


def test_tail_mass_error_refuses_a_missing_column() -> None:
    """The synthetic table must have every real column."""
    real = pd.DataFrame({"a": _normal(100), "b": _normal(100)})
    with pytest.raises(ValueError, match="lacks"):
        tail_mass_error(real, real[["a"]], [0.05])


# ---------------------------------------------------------------------------
# In the tail scores, the tables and the report
# ---------------------------------------------------------------------------


def _scores(n: int = 2000) -> dict:
    """The tail scores of a clipped stage (paired) and a copy as final synthetic table (not paired).

    Args:
        n (int): Number of patients.

    Returns:
        dict: The tail scores, through JSON (as the report reads them).
    """
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"age": rng.normal(40, 10, n), "dose": rng.lognormal(3, 0.5, n)})
    clipped = raw.apply(lambda c: pd.Series(_clipped(c.to_numpy())))
    stages = [(PAIRED_STAGES[0], "processed/dataset.csv", clipped),
              ("Final synthetic data", "diffusion/synthetic_data_full.csv", raw.copy())]
    ordinal = pd.DataFrame({"grade": rng.integers(0, 4, n).astype(float)})
    return json.loads(json.dumps(tail_scores(raw, stages, ordinal, ordinal.copy(), SETTINGS)))


def test_the_paired_stage_has_recall_and_the_final_one_does_not() -> None:
    """Clipping at p2/p98: no patient stays beyond the 1 % threshold, and they are pulled inward."""
    scores = _scores()
    clipped, final = scores["stages"][0], scores["stages"][1]
    assert clipped["summary"]["mean_recall"]["upper"]["0.01"] == 0.0
    assert clipped["summary"]["median_shrinkage"]["lower"]["0.01"] < 0
    assert "mean_recall" not in final["summary"]
    assert clipped["summary"]["tail_mass_error"] > 0 and final["summary"]["tail_mass_error"] == 0.0


def test_the_stage_table_shows_the_new_columns() -> None:
    """Recall at the widest level (5 %): defined for the paired stage, n/a for the final one. A clip at p2/p98
    leaves every patient beyond p95 still beyond it (recall 1); only the 1 % tail is cut (previous test)."""
    table = stage_table(_scores())
    assert {"Tail mass error", "Extreme patients kept, 5%", "Pull toward the middle, 5%"} <= set(table.columns)
    assert table["Extreme patients kept, 5%"].iloc[0] == 1.0
    assert pd.isna(table["Extreme patients kept, 5%"].iloc[1])
    assert "Extreme patients kept, 5%" in describe(_scores())


def test_older_tail_scores_show_n_a() -> None:
    """A tail_scores.json written before these scores existed: the columns are there, empty."""
    scores = _scores()
    for stage in scores["stages"]:
        for key in ("tail_mass_error", "mean_recall", "median_shrinkage"):
            stage["summary"].pop(key, None)
    table = stage_table(scores)
    assert table[["Tail mass error", "Extreme patients kept, 5%"]].isna().all().all()
    assert "Tail mass error" in _tails_section_html(scores)


def test_a_paired_stage_with_other_rows_is_refused() -> None:
    """A reconstruction with a different number of rows cannot be paired with the real patients."""
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"age": rng.normal(40, 10, 300)})
    stages = [(PAIRED_STAGES[1], "vae_continue/reconstructed_cont.csv", raw.iloc[:200].copy())]
    ordinal = pd.DataFrame({"grade": rng.integers(0, 4, 300).astype(float)})
    with pytest.raises(ValueError, match="200 rows, the real data 300"):
        tail_scores(raw, stages, ordinal, ordinal.copy(), SETTINGS)


def test_the_new_scores_hold_no_real_minimum_or_maximum() -> None:
    """Privacy: the recall entries are shares, medians of moves and counts, never a real extreme value."""
    scores = _scores()
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"age": rng.normal(40, 10, 2000), "dose": rng.lognormal(3, 0.5, 2000)})
    recall = json.dumps([v["recall"] for v in scores["stages"][0]["variables"].values()])
    for col in raw.columns:
        assert repr(float(raw[col].min())) not in recall and repr(float(raw[col].max())) not in recall
