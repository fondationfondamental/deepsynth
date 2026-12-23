"""The tool that guesses the column types (deepsynth/preprocessing/infer_data_types.py).

Every input file is a tiny CSV written for each test (no patient data).
"""

from pathlib import Path

import pandas as pd
import pytest

from deepsynth.preprocessing.infer_data_types import (
    FileTypes, describe_results, format_types_file, infer_column_type, infer_file, infer_input,
    list_csv_files, main,
)
from deepsynth.preprocessing.data_types_file import read_types_file


def _series(values: list) -> pd.Series:
    """A column as the tool receives it: text, with NaN for a missing value.

    Args:
        values (list): The cells.

    Returns:
        pd.Series: The column.
    """
    return pd.Series(values, dtype=object)


def _write(path: Path, rows: list[list[str]], sep: str = ",", encoding: str = "utf-8") -> Path:
    """Write a CSV.

    Args:
        path (Path): The file to write.
        rows (list[list[str]]): The rows, each a list of cells.
        sep (str): The separator.
        encoding (str): The text encoding.

    Returns:
        Path: The file.
    """
    path.write_bytes("\n".join(sep.join(row) for row in rows).encode(encoding) + b"\n")
    return path


def _labels(file: FileTypes) -> dict[str, str]:
    """{column: label} of a result.

    Args:
        file (FileTypes): The types of one file.

    Returns:
        dict[str, str]: Column -> label.
    """
    return {c: g.label for c, g in file.columns.items()}


# ---------------------------------------------------------------------------
# One column
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("values, label", [
    (["f", "m", "f", "m", "f"], "cat"),                                  # text, few values
    ([str(i) for i in range(60)], "continue"),                           # many numbers, even if distinct: continuous
    (["0", "1", "0", "1", "1"], "cat"),                                  # binary integers
    (["0", "1", "2", "3", "2", "1"], "ord"),                             # few integer levels
    ([str(i) for i in range(40)], "continue"),                           # many integer values
    (["1.5", "2.25", "3.1", "2.25"], "continue"),                        # not integers
    (["<5", "7", "12", "3"], "continue"),                                # a "<" value is censored
    (["08:30", "12:15", "7:05", "23:59"], "heure"),
    ([float("nan"), "", "-1", float("nan")], "ignore"),                  # nothing left: all missing
    (["a", "a", "a", float("nan")], "ignore"),                           # one value: constant
])
def test_infer_column_type(values: list, label: str) -> None:
    """Each rule gives its label.

    Args:
        values (list): The cells of a column.
        label (str): The expected label.
    """
    assert infer_column_type(_series(values)).label == label


def test_free_text_is_ignored_with_its_distinct_count() -> None:
    """Text with more than max_categories values is ignored, and the comment gives the count only."""
    guess = infer_column_type(_series([f"note number {i}" for i in range(80)]))
    assert (guess.label, guess.comment) == ("ignore", "text, 80 distinct values")


def test_missing_values_are_left_out_of_the_count() -> None:
    """With --missing-code -1, -1 and empty cells are missing: a 0/1 column with -1 is still binary, so cat."""
    values = _series(["0", "1", "-1", "", float("nan"), "1", "0"])
    assert infer_column_type(values, missing_codes=("-1",)).label == "cat"


def test_without_a_missing_code_minus_one_is_a_level() -> None:
    """No --missing-code: -1 is a value, so 0/1/-1 has 3 integer levels (ord); empty cells stay missing."""
    assert infer_column_type(_series(["0", "1", "-1", "", float("nan"), "1", "0"])).label == "ord"


def test_ord_and_borderline_integers_are_flagged_for_a_check() -> None:
    """A guess between cat and ord, or between ord and continue, is marked uncertain; the clear cases are not."""
    ord_guess = infer_column_type(_series([str(i % 4) for i in range(40)]))
    borderline = infer_column_type(_series([str(i % 15) for i in range(90)]))
    clear = infer_column_type(_series([str(i) for i in range(200)]))
    assert (ord_guess.label, ord_guess.uncertain, ord_guess.comment) == ("ord", True, "guess: 4 integer values")
    assert (borderline.label, borderline.uncertain) == ("continue", True)
    assert (clear.label, clear.uncertain) == ("continue", False)


def test_thresholds_can_be_changed() -> None:
    """max_ord_levels and max_categories move the limits."""
    levels = _series([str(i % 8) for i in range(40)])
    assert infer_column_type(levels, max_ord_levels=10).label == "ord"
    assert infer_column_type(levels, max_ord_levels=5).label == "continue"
    words = _series([f"w{i % 6}" for i in range(30)])
    assert infer_column_type(words, max_categories=10).label == "cat"
    assert infer_column_type(words, max_categories=4).label == "ignore"


def test_times_with_seconds_are_not_times() -> None:
    """The pipeline reads H:M only, so HH:MM:SS values are text, not heure."""
    assert infer_column_type(_series(["08:30:00", "12:15:30", "07:05:10"])).label == "cat"


def test_a_decimal_comma_is_reported() -> None:
    """3,5 is text for the pipeline: the column is flagged, and the comment says why."""
    guess = infer_column_type(_series(["3,5", "2,25", "10,1", "3,5"]))
    assert guess.uncertain and "decimal comma" in guess.comment


def test_a_mostly_numeric_text_column_is_flagged() -> None:
    """A numeric column with a few text values and many distinct values is ignored, with a hint."""
    values = [str(i) for i in range(100)] + ["unknown", "n.d."]
    guess = infer_column_type(_series(values))
    assert guess.label == "ignore" and guess.uncertain and "mostly numeric (2 values are not numbers)" in guess.comment


def test_no_cell_value_in_the_comments() -> None:
    """The comments of the guesses hold counts, never a value of the data."""
    secret = "SECRET-VALUE"
    guesses = [infer_column_type(_series([f"{secret}-{i}" for i in range(80)])),
               infer_column_type(_series([f"{secret}-{i % 3}" for i in range(30)]))]
    assert all(secret not in g.comment for g in guesses)


# ---------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------


def _patients(path: Path, extra_header: list[str] | None = None, **kwargs: str) -> Path:
    """A 60-patient CSV with one column of each kind.

    Args:
        path (Path): The file to write.
        extra_header (list[str] | None): Rows to write before the names row (a title, for example).
        **kwargs (str): Passed to _write (sep, encoding).

    Returns:
        Path: The file.
    """
    header = ["usubjid", "sex", "age", "sleep", "wake_time", "comment", "blank"]
    rows = [header] + [[f"P{i}", "f" if i % 2 else "m", str(20 + i), str(i % 4), f"{6 + i % 3}:30",
                        f"free text {i}" * 2 + f" {i}", ""] for i in range(60)]
    return _write(path, (extra_header or []) + rows, **kwargs)


def test_every_kind_of_column(tmp_path: Path) -> None:
    """The id, categories, a number, an ordinal, a time, free text and an empty column."""
    file = infer_file(str(_patients(tmp_path / "p.csv")), id_prefix="usubjid", max_categories=20)
    assert _labels(file) == {"usubjid": "ignore", "sex": "cat", "age": "continue", "sleep": "ord",
                             "wake_time": "heure", "comment": "ignore", "blank": "ignore"}
    assert file.columns["blank"].comment == "empty"
    assert file.columns["usubjid"].comment == "patient id"
    assert file.ignored is None


def test_separators_and_encodings_are_detected(tmp_path: Path) -> None:
    """A semicolon file, a tab file and a cp1252 file with an accented name give the same types."""
    rows = [["id", "âge", "sexe"]] + [[str(i), str(30 + i), "f" if i % 2 else "m"] for i in range(40)]
    expected = {"id": "continue", "âge": "continue", "sexe": "cat"}
    for sep, encoding in ((";", "utf-8"), ("\t", "utf-8"), (";", "cp1252")):
        path = _write(tmp_path / f"x_{ord(sep)}_{encoding}.csv", rows, sep=sep, encoding=encoding)
        assert _labels(infer_file(str(path))) == expected


def test_title_rows_before_the_names_are_skipped(tmp_path: Path) -> None:
    """The names row is the first row with more than one non-empty cell, as in the pipeline."""
    padding = [""] * 6                                  # a spreadsheet export pads the title rows to the full width
    path = _patients(tmp_path / "p.csv", extra_header=[["Export of 2026", *padding], ["confidential", *padding]])
    assert "sex" in infer_file(str(path)).columns


def test_missing_markers_are_missing(tmp_path: Path) -> None:
    """NA, #NOM? and empty cells are missing: a column made of them is empty."""
    rows = [["id", "x", "y"]] + [[str(i), "NA" if i % 2 else "#NOM?", "f" if i % 3 else "m"] for i in range(30)]
    labels = _labels(infer_file(str(_write(tmp_path / "m.csv", rows))))
    assert labels["x"] == "ignore" and labels["y"] == "cat"


def test_a_type_row_is_skipped_unless_asked(tmp_path: Path) -> None:
    """A file that already has a type row: skipped (and told), or copied with keep_existing."""
    rows = [["usubjid", "sex", "age", "site", "note"], ["", "cat", "continue", "", "banana"]]
    rows += [[f"P{i}", "f" if i % 2 else "m", str(20 + i), "x", str(i * 1.5)] for i in range(40)]
    path = str(_write(tmp_path / "t.csv", rows))

    guessed = infer_file(path, id_prefix="usubjid")
    assert _labels(guessed)["age"] == "continue"                         # the type row is not counted as data
    assert any("type row" in n for n in guessed.notes)

    copied = infer_file(path, keep_existing=True)
    assert _labels(copied) == {"usubjid": "ignore", "sex": "cat", "age": "continue", "site": "ignore",
                               "note": "continue"}                        # the unknown label 'banana': guessed, flagged
    assert copied.columns["site"].comment == "empty type cell in the file"
    assert copied.columns["note"].uncertain and "banana" in copied.columns["note"].comment
    assert copied.notes == []


def test_prefixes_are_ignored(tmp_path: Path) -> None:
    """Columns starting with an ignore prefix are ignored, whatever their values."""
    rows = [["usubjid", "visitnum", "visit_date", "age"]] + [[f"P{i}", str(i % 5), str(i), str(20 + i)] for i in range(30)]
    file = infer_file(str(_write(tmp_path / "v.csv", rows)), id_prefix="USUBJID", ignore_prefixes=("visit",))
    assert _labels(file) == {"usubjid": "ignore", "visitnum": "ignore", "visit_date": "ignore", "age": "continue"}


def test_a_file_without_the_id_is_ignored(tmp_path: Path) -> None:
    """No column starts with the id prefix: the file cannot be joined, so it is ignored as a whole."""
    path = _write(tmp_path / "codes.csv", [["code", "label"], ["1", "a"], ["2", "b"]])
    file = infer_file(str(path), id_prefix="usubjid")
    assert file.ignored == "no column starting with 'usubjid'" and file.columns == {}


def test_a_file_with_nothing_to_model_is_ignored(tmp_path: Path) -> None:
    """Only the id and an empty column: nothing is left, the whole file is ignored."""
    rows = [["usubjid", "const", "blank"]] + [[f"P{i}", "same", ""] for i in range(10)]
    file = infer_file(str(_write(tmp_path / "e.csv", rows)), id_prefix="usubjid")
    assert file.ignored == "no column left to model"


def test_unnamed_columns_are_left_out(tmp_path: Path) -> None:
    """A column with data but no name cannot be typed: it is left out, and the user is told."""
    rows = [["id", "", "age"]] + [[str(i), "x", str(20 + i)] for i in range(30)]
    file = infer_file(str(_write(tmp_path / "u.csv", rows)))
    assert list(file.columns) == ["id", "age"] and file.notes == ["1 column(s) with no name were left out"]


@pytest.mark.parametrize("content, message", [
    (b"", "the file is empty"),
    (b"just one cell per row\nstill one\n", "no names row"),
    (b"id,age,id\n1,2,3\n", "used twice"),
])
def test_unreadable_files_are_errors(tmp_path: Path, content: bytes, message: str) -> None:
    """An empty file, a file with no names row and duplicate names are errors that name the file.

    Args:
        tmp_path (Path): The test folder.
        content (bytes): The content of the CSV.
        message (str): Part of the expected message.
    """
    path = tmp_path / "bad.csv"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message) as error:
        infer_file(str(path))
    assert "bad.csv" in str(error.value)


# ---------------------------------------------------------------------------
# A folder
# ---------------------------------------------------------------------------


def _folder(tmp_path: Path) -> Path:
    """A folder with two data tables, a visit table, a table with no id, and a note that is not a CSV.

    Args:
        tmp_path (Path): The test folder.

    Returns:
        Path: The folder.
    """
    folder = tmp_path / "tables"
    folder.mkdir()
    _write(folder / "demography.csv", [["usubjid", "sex", "age"]] +
           [[f"P{i}", "f" if i % 2 else "m", str(20 + i)] for i in range(30)])
    _write(folder / "clinical.csv", [["usubjid", "severity"]] + [[f"P{i}", str(i % 4)] for i in range(30)])
    _write(folder / "visits.csv", [["usubjid", "id_visit"]] + [[f"P{i}", str(1 + i % 2)] for i in range(30)])
    _write(folder / "codes.csv", [["code", "label"], ["1", "a"], ["2", "b"]])
    (folder / "readme.txt").write_text("not a table")
    return folder


def test_a_folder_gives_one_entry_per_csv_in_order(tmp_path: Path) -> None:
    """Every .csv of the folder, sorted; other files are not listed."""
    folder = _folder(tmp_path)
    assert [Path(p).name for p in list_csv_files(str(folder))] == ["clinical.csv", "codes.csv", "demography.csv", "visits.csv"]
    assert list(infer_input(str(folder), id_prefix="usubjid")) == ["clinical.csv", "codes.csv", "demography.csv", "visits.csv"]


def test_ignore_file_does_not_read_the_file(tmp_path: Path) -> None:
    """A file named by --ignore-file is ignored without being opened: even an unreadable one is fine."""
    folder = _folder(tmp_path)
    (folder / "visits.csv").write_bytes(b"\xff\xfe\x00\x00 not a csv \x00")
    results = infer_input(str(folder), ("VISIT*.csv",), id_prefix="usubjid")
    assert results["visits.csv"].ignored == "--ignore-file"
    assert results["codes.csv"].ignored == "no column starting with 'usubjid'"
    assert _labels(results["demography.csv"]) == {"usubjid": "ignore", "sex": "cat", "age": "continue"}


def test_a_helper_table_is_pointed_out_in_the_summary(tmp_path: Path) -> None:
    """The visit table has an id but only one variable: the summary says it may be a helper table."""
    text = describe_results(infer_input(str(_folder(tmp_path)), id_prefix="usubjid"))
    visits = next(line for line in text.splitlines() if line.startswith("visits.csv"))
    assert "only 1 variable(s) left: a helper table?" in visits
    assert "ignored (no column starting with 'usubjid')" in text


@pytest.mark.parametrize("path_name, message", [("missing", "no such file or folder"), ("empty", "no .csv file")])
def test_bad_inputs(tmp_path: Path, path_name: str, message: str) -> None:
    """A path that does not exist, and a folder without CSV, are errors.

    Args:
        tmp_path (Path): The test folder.
        path_name (str): The path, inside the test folder.
        message (str): Part of the expected message.
    """
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match=message):
        infer_input(str(tmp_path / path_name))


# ---------------------------------------------------------------------------
# The types file and the command line
# ---------------------------------------------------------------------------


def test_the_written_file_is_read_back_identically(tmp_path: Path) -> None:
    """What the tool writes is a valid types file with the same content, with quotes where YAML would misread."""
    rows = [["id", "no", "null", "âge"]] + [[str(i), "f" if i % 2 else "m", str(i % 3), str(30 + i)] for i in range(40)]
    results = infer_input(str(_write(tmp_path / "q.csv", rows)))
    results["extra.csv"] = FileTypes(ignored="--ignore-file")
    path = tmp_path / "types.yaml"
    path.write_text(format_types_file(results), encoding="utf-8")
    expected = {name: ({c: g.label for c, g in f.columns.items()} if f.ignored is None else None)
                for name, f in results.items()}
    assert read_types_file(str(path)) == expected
    assert '"no": cat' in path.read_text(encoding="utf-8")


def test_main_writes_the_file_and_prints_the_summary(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The command line writes the types file and prints one line per file; no cell value is shown anywhere."""
    folder = _folder(tmp_path)
    _write(folder / "demography.csv", [["usubjid", "city"]] + [[f"P{i}", f"SECRET-CITY-{i}"] for i in range(80)])
    output = tmp_path / "types.yaml"
    main([str(folder), "-o", str(output), "--id-prefix", "usubjid", "--ignore-file", "visits.csv"])
    out = capsys.readouterr().out
    written = read_types_file(str(output))
    assert written["visits.csv"] is None and written["codes.csv"] is None
    assert written["demography.csv"] is None              # only the id and free text: nothing left to model
    assert "SECRET-CITY" not in out and "SECRET-CITY" not in output.read_text(encoding="utf-8")
    assert f"Types written to {output}" in out


def test_main_does_not_overwrite_without_force(tmp_path: Path) -> None:
    """An existing output may hold hand edits: it is kept unless --force is given."""
    source = _write(tmp_path / "a.csv", [["id", "x"]] + [[str(i), str(i % 3)] for i in range(10)])
    output = tmp_path / "types.yaml"
    output.write_text("my edits\n")
    with pytest.raises(SystemExit, match="already exists"):
        main([str(source), "-o", str(output)])
    assert output.read_text() == "my edits\n"
    main([str(source), "-o", str(output), "--force"])
    assert "a.csv" in read_types_file(str(output))


def test_main_reports_an_unreadable_input_as_an_error(tmp_path: Path) -> None:
    """A missing input: exit with an 'error:' message, and no output file is created."""
    output = tmp_path / "types.yaml"
    with pytest.raises(SystemExit, match="error: .*no such file or folder"):
        main([str(tmp_path / "missing.csv"), "-o", str(output)])
    assert not output.exists()


def test_main_rejects_silly_thresholds(tmp_path: Path) -> None:
    """A threshold below 2 makes no sense: the command line refuses it."""
    with pytest.raises(SystemExit):
        main([str(tmp_path), "-o", str(tmp_path / "t.yaml"), "--max-ord-levels", "1"])
