"""The structure log of the input columns (deepsynth/analysis/column_structure.py), on fake data only."""

from pathlib import Path

import pandas as pd
import pytest

from deepsynth.analysis.column_structure import (cell_shape, columns_not_read, describe_column, format_structure,
                                                 isolated_ends, structure_table, text_cells_table, type_check)


def test_counts_of_a_whole_number_column() -> None:
    """Six patients, one empty and one missing code: 4 observed, 3 levels, half at the lowest one."""
    row = describe_column(pd.Series(["7", "7", "8", "9", None, "-1"]), "continue", (-1,))
    assert (row["observed"], row["distinct"], row["numbers"]) == (4, 3, "whole")
    assert row["missing"] == pytest.approx(2 / 6)
    assert (row["top"], row["lowest"], row["highest"]) == (0.5, 0.5, 0.25)
    assert row["check"] == "only 3 levels: ord?"


def test_cells_that_are_not_numbers_are_counted_as_build_dataset_reads_them() -> None:
    """A leading "<" is removed; ">300" is missing for a continue column, and the remark says how many."""
    row = describe_column(pd.Series(["<5", ">300", "1.5", "2.5"]), "continue", ())
    assert row["observed"] == 3 and row["numbers"] == "decimal"
    assert row["check"].startswith("1 cells are not numbers")


def test_the_same_number_written_two_ways_is_one_level() -> None:
    """"1" and "1.0" are one ordinal level, as in encode_ordinal."""
    assert describe_column(pd.Series(["1", "1.0", "2"]), "ord", ())["distinct"] == 2


@pytest.mark.parametrize("values", [[], [None, None]])
def test_a_column_without_a_value(values: list[None]) -> None:
    """No observed value: no share, and a remark.

    Args:
        values (list[None]): The cells.
    """
    row = describe_column(pd.Series(values, dtype=object), "ord", ())
    assert row["observed"] == 0 and row["top"] is None and row["check"] == "no usable value"


@pytest.mark.parametrize("arguments, remark", [
    (("continue", "decimal", 500, 0, 900), ""),
    (("continue", "whole", 2, 0, 900), "two values: cat?"),
    (("ord", "whole", 11, 0, 900), "11 levels: continue?"),
    (("ord", "text", 4, 90, 90), "levels are text: is their order the right one?"),
    (("ord", "text", 9, 3, 90), "3 text cells: all the levels are sorted as text, 10 before 2"),
    (("cat", "whole", 2, 0, 900), ""),
    (("cat", "whole", 4, 0, 900), "4 number codes: ord if they have an order"),
    (("cat", "text", 51, 90, 90), "51 categories: too many?"),
    (("cat", "text", 1, 5, 5), "one single value"),
])
def test_remarks(arguments: tuple[str, str, int, int, int], remark: str) -> None:
    """The remark of each kind of column.

    Args:
        arguments (tuple[str, str, int, int, int]): type, numbers, distinct, not_numbers, cells.
        remark (str): The expected remark.
    """
    assert type_check(*arguments) == remark


def test_the_log_holds_no_value() -> None:
    """The cells (unusual numbers and words) are nowhere in the text; the names and counts are."""
    table = pd.DataFrame({"a": ["81723", "81723", "99817"], "b": ["zebra", "lynx", "lynx"], "c": ["7.123"] * 3})
    rows = structure_table(table, {"a": "continue", "b": "cat", "c": "ord"}, {}, {"a"})
    text = format_structure(rows, text_cells_table(table, {"a": "continue"}, {}), 3)
    assert not any(v in text for v in ("81723", "99817", "zebra", "lynx", "7.123"))
    assert list(rows.index) == ["b", "c", "a"] and rows.loc["a", "used"] == "yes" and rows.loc["b", "used"] == "no"
    assert "3 patients, 3 typed columns: 1 cat, 1 ord, 1 continue." in text


@pytest.mark.parametrize("cell, shape", [(">300", ">N"), ("1-5", "N-N"), ("not known", "word word"),
                                         ("2,5 ans", "N word"), ("?", "?")])
def test_the_shape_of_a_text_cell_hides_its_content(cell: str, shape: str) -> None:
    """Numbers and words are replaced, signs stay.

    Args:
        cell (str): The cell.
        shape (str): The expected shape.
    """
    assert cell_shape(cell) == shape


def test_only_columns_that_mix_numbers_and_text_are_listed() -> None:
    """A pure number column and a pure text column are left out; the shapes are counted."""
    table = pd.DataFrame({"mixed": ["1", "10", ">20", ">52"], "numbers": ["1", "2", "3", "<4"],
                          "words": ["low", "high", "low", "low"], "nominal": ["1", "x", "2", "y"]})
    types = {"mixed": "ord", "numbers": "continue", "words": "ord", "nominal": "cat"}
    rows = text_cells_table(table, types, {})
    assert list(rows.index) == ["mixed"]
    assert rows.loc["mixed", ["numbers", "text", "different", "shapes"]].tolist() == [2, 2, 2, ">N (2)"]


@pytest.mark.parametrize("values, remarks", [
    ([12, 20, 35, 61, 999, 999], ["highest value isolated (2 patients): special code?"]),
    ([-99, 12, 20, 35, 61], ["lowest value isolated (1 patients): special code?"]),
    ([12, 20, 35, 61, 70], []),
    ([0, 1, 99], []),
    ([], []),
])
def test_an_isolated_end_value_is_reported_without_the_value(values: list[int], remarks: list[str]) -> None:
    """An "unknown" code far from the other numbers is named with its number of patients.

    Args:
        values (list[int]): The observed numbers.
        remarks (list[str]): The expected remarks.
    """
    assert isolated_ends(pd.Series(values, dtype=float)) == remarks


def test_columns_that_are_not_read_are_named(tmp_path: Path) -> None:
    """Only the first row is used; the names are compared without case and spaces.

    Args:
        tmp_path (Path): The temporary folder of the test.
    """
    path = tmp_path / "data.csv"
    path.write_text("id,Total, Item1 ,item2\n1,5,2,3\n2,7,3,4\n", encoding="utf-8")
    assert columns_not_read([str(path)], {"id", "total"}) == {"data.csv": ["item1", "item2"]}
