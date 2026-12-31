"""The check of a score against its items (deepsynth/analysis/score_formula.py), on fake data only."""

import numpy as np
import pandas as pd
import pytest

from deepsynth.analysis.score_formula import agreement, fitted_formula, formula_report, parse_formula


def _items(rows: int = 300) -> pd.DataFrame:
    """Three made-up items with levels 0 to 4.

    Args:
        rows (int): The number of patients.

    Returns:
        pd.DataFrame: The items a, b, c.
    """
    return pd.DataFrame(np.random.default_rng(0).integers(0, 5, (rows, 3)).astype(float), columns=["a", "b", "c"])


def test_an_item_that_counts_twice_is_found() -> None:
    """score = a + 2 b + c + 1: the weights and the constant come back."""
    items = _items()
    weights, constant = fitted_formula(items, items["a"] + 2 * items["b"] + items["c"] + 1)
    assert weights.to_numpy() == pytest.approx([1, 2, 1]) and constant == pytest.approx(1)


def test_the_weight_of_a_constant_item_is_unknown() -> None:
    """An item with one single value cannot tell its weight."""
    items = _items().assign(c=0.0)
    assert np.isnan(fitted_formula(items, items["a"] + items["b"])[0]["c"])


def test_agreement_is_the_share_of_equal_scores() -> None:
    """One score of four differs."""
    assert agreement(pd.Series([1.0, 2, 3, 4]), pd.Series([1.0, 2, 3, 5])) == 0.75


def test_the_report_counts_the_missing_cells_and_tells_the_formulas_apart() -> None:
    """The plain sum fails where b is not 0; the weighted formula agrees for everybody."""
    items = _items()
    score = (items["a"] + 2 * items["b"] + items["c"]).rename("total")
    score.iloc[0], items.iloc[1, 0] = np.nan, np.nan
    report = formula_report(score, items)
    assert "every item known  298" in report
    assert "an item missing      1" in report and "no score        1" in report
    assert "rounded to whole     100.00%" in report and "plain sum of the items       100.00%" not in report


def test_too_few_patients_give_no_formula() -> None:
    """Four patients cannot fix three weights and a constant."""
    items = _items(4)
    assert "Too few patients" in formula_report(items.sum(axis=1).rename("total"), items)


def test_a_formula_argument_is_read() -> None:
    """Names are lower-cased and stripped; a formula without items is refused."""
    assert parse_formula("Total=A, b,c") == ("total", ["a", "b", "c"])
    with pytest.raises(ValueError, match="expected score="):
        parse_formula("total=")
