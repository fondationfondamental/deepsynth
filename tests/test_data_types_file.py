"""The types file (deepsynth/preprocessing/data_types_file.py): reading, checking, and the type-row test.

The files are tiny YAML texts written for each test (no patient data).
"""

from pathlib import Path

import pytest

from deepsynth.preprocessing.data_types_file import looks_like_type_row, read_types_file


def _write(tmp_path: Path, text: str) -> str:
    """Write a types file.

    Args:
        tmp_path (Path): The test folder.
        text (str): The YAML text.

    Returns:
        str: The path of the file.
    """
    path = tmp_path / "types.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_reads_columns_and_ignored_files(tmp_path: Path) -> None:
    """A file entry gives {column: type}; a whole file set to ignore gives None."""
    path = _write(tmp_path, '"visits.csv": ignore\n"demography.csv":\n  "usubjid": ignore\n  "sex": cat\n  "age": continue\n')
    assert read_types_file(path) == {
        "visits.csv": None,
        "demography.csv": {"usubjid": "ignore", "sex": "cat", "age": "continue"},
    }


def test_names_and_types_are_lower_cased_and_stripped(tmp_path: Path) -> None:
    """Column names are normalised like the pipeline does; a label can be written in capitals."""
    path = _write(tmp_path, '"a.csv":\n  " Age ": Continue\n  "Sex": " CAT "\n')
    assert read_types_file(path) == {"a.csv": {"age": "continue", "sex": "cat"}}


def test_accented_names_survive(tmp_path: Path) -> None:
    """Non-ASCII column names are read back unchanged."""
    path = _write(tmp_path, '"a.csv":\n  "âge (années)": continue\n')
    assert read_types_file(path) == {"a.csv": {"âge (années)": "continue"}}


def test_quoted_names_that_yaml_would_read_as_booleans(tmp_path: Path) -> None:
    """A column called no, yes or null is text when it is in double quotes."""
    path = _write(tmp_path, '"a.csv":\n  "no": cat\n  "yes": cat\n  "null": ord\n')
    assert read_types_file(path) == {"a.csv": {"no": "cat", "yes": "cat", "null": "ord"}}


@pytest.mark.parametrize("text, message", [
    ('"a.csv":\n  "age":\n', "'age' has no type"),
    ('"a.csv":\n  "age": numeric\n', "'age' has the type 'numeric'"),
    ('"a.csv":\n', "expected the columns of the file"),
    ('"a.csv": cat\n', "expected the columns of the file"),
    ('"a.csv": {}\n', "expected the columns of the file"),
    ('"a.csv":\n  no: cat\n', "is not text: put it in double quotes"),
    ('"a.csv":\n  "Age": cat\n  "age": ord\n', "listed twice"),
    ('2024:\n  "age": cat\n', "the file name 2024 is not text"),
])
def test_problems_are_reported(tmp_path: Path, text: str, message: str) -> None:
    """Each kind of mistake is an error that says what to fix.

    Args:
        tmp_path (Path): The test folder.
        text (str): A types file with one mistake.
        message (str): Part of the expected error message.
    """
    with pytest.raises(ValueError, match="") as error:
        read_types_file(_write(tmp_path, text))
    assert message in str(error.value)


def test_every_problem_is_listed(tmp_path: Path) -> None:
    """Two mistakes in two files: both are in the message."""
    path = _write(tmp_path, '"a.csv":\n  "age":\n"b.csv":\n  "sex": numeric\n')
    with pytest.raises(ValueError) as error:
        read_types_file(path)
    assert "'age' has no type" in str(error.value) and "'sex' has the type 'numeric'" in str(error.value)


@pytest.mark.parametrize("text", ["", "[]", "just text", "- a.csv\n- b.csv\n", "a: [unclosed"])
def test_a_file_that_is_not_a_types_file(tmp_path: Path, text: str) -> None:
    """Empty, a list, plain text, or invalid YAML: an error, not a crash.

    Args:
        tmp_path (Path): The test folder.
        text (str): The content of the file.
    """
    with pytest.raises(ValueError):
        read_types_file(_write(tmp_path, text))


def test_missing_file(tmp_path: Path) -> None:
    """A types file that does not exist is an error that names it."""
    with pytest.raises(ValueError, match="nope.yaml"):
        read_types_file(str(tmp_path / "nope.yaml"))


@pytest.mark.parametrize("cells, expected", [
    (["", "cat", "continue", "ord"], True),
    ([float("nan"), "cat", "heure"], True),
    (["", " CAT ", "Continue"], True),
    (["cat"], True),
    (["1001", "cat", "continue"], True),        # the id cell was filled by mistake: still a type row
    (["", "", ""], False),                     # nothing at all
    ([], False),
    (["", "cat", "continu", "ord"], True),     # a typo in one label does not hide the row
    (["1001", "cat", "34", "f"], False),       # a patient row: one cell in four
])
def test_looks_like_type_row(cells: list, expected: bool) -> None:
    """A row is a type row if at least half of its non-empty cells are type labels.

    Args:
        cells (list): The cells of a row.
        expected (bool): The expected answer.
    """
    assert looks_like_type_row(cells) is expected


def test_removed_and_commented_lines_are_not_used(tmp_path: Path) -> None:
    """A column or a file that is deleted or commented out is simply not listed: it is not used."""
    path = _write(tmp_path, (
        "# a comment\n"
        '"demography.csv":\n'
        '  "sex": cat\n'
        '  # "age": continue\n'
        '  "wake": heure\n'
        '# "visits.csv":\n'
        '#   "id_visit": ord\n'
    ))
    assert read_types_file(path) == {"demography.csv": {"sex": "cat", "wake": "heure"}}


def test_a_file_with_every_column_commented_out_is_an_error(tmp_path: Path) -> None:
    """A file name left with no column under it is ambiguous: the message says to write ignore or remove it."""
    path = _write(tmp_path, '"demography.csv":\n  # "sex": cat\n"clinical.csv":\n  "severity": ord\n')
    with pytest.raises(ValueError, match="demography.csv: expected the columns of the file"):
        read_types_file(path)
