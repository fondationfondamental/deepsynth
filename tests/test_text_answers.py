"""The list of text answers (deepsynth/analysis/text_answers.py), on fake data only."""

import pandas as pd

from deepsynth.analysis.text_answers import format_answers, text_answers


def test_cells_are_sorted_into_numbers_commas_and_texts() -> None:
    """Missing cells are left out; the most frequent text is first."""
    values = pd.Series(["1", "2.5", "0,85", "-0,1", ">60", "unknown", " unknown ", "1,2,3", None, "-1"])
    numbers, commas, texts = text_answers(values, (-1,))
    assert (numbers, commas) == (2, 2)
    assert texts.to_dict() == {"unknown": 2, "1,2,3": 1, ">60": 1} and texts.index[0] == "unknown"


def test_a_column_of_numbers_has_no_text() -> None:
    """Nothing to list."""
    numbers, commas, texts = text_answers(pd.Series([1, 2, 3]), ())
    assert (numbers, commas, len(texts)) == (3, 0, 0)


def test_an_empty_column() -> None:
    """No observed cell: three empty counts."""
    numbers, commas, texts = text_answers(pd.Series([None, None], dtype=object), ())
    assert (numbers, commas, len(texts)) == (0, 0, 0)


def test_long_lists_are_cut() -> None:
    """Thirty texts are shown, the others are counted."""
    texts = pd.Series(1, index=[f"text {i}" for i in range(35)])
    assert format_answers("a", "ord", 0, 0, texts).endswith("and 5 other texts")
