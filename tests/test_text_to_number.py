"""Text cells of the number columns (input.text_to_number, input.decimal_comma, input.unread_text), on fake data only.

text_to_number and decimal_comma are TEMPORARY settings (preprocessing/text_to_number.py): the data should be cleaned
upstream. unread_text: stop stays.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from deepsynth.config import load_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import build_dataset, encode_ordinal, load_raw_continuous
from deepsynth.preprocessing.decode_dataset import decode_dataset
from deepsynth.preprocessing.text_to_number import (check_text_columns, check_unread_text, number_as_cell,
                                                    read_number_answers, text_to_number_from_config,
                                                    write_texts_back, written_back_texts)
from test_pipeline_smoke import FIXTURE, N_PATIENTS, _fake_columns, _tiny_config, _write_csv

NO_CODES = {"cat": [], "ord": [], "continue": [], "heure": [], "columns": {}}


def _table(**columns: list) -> pd.DataFrame:
    """A table of raw cells, as the CSV reader gives them (text, missing as NaN).

    Args:
        **columns (list): name -> cells.

    Returns:
        pd.DataFrame: The table (object columns).
    """
    return pd.DataFrame({name: pd.Series(cells, dtype=object) for name, cells in columns.items()})


# ---------------------------------------------------------------------------
# read_number_answers
# ---------------------------------------------------------------------------


def test_a_listed_text_becomes_its_number_and_other_columns_keep_theirs() -> None:
    """">60" (spaces around too) becomes "61" in the listed column only; numbers and empty cells are unchanged."""
    table = _table(a=[">60", " >60 ", "12.5", np.nan], b=[">60", "3", "4", "5"])
    reading = read_number_answers(table, {"a": "continue", "b": "continue"}, {"a": {">60": 61.0}}, False, NO_CODES)
    assert table["a"].tolist()[:3] == ["61", "61", "12.5"] and pd.isna(table["a"][3])
    assert table["b"].tolist() == [">60", "3", "4", "5"]
    assert reading.mapped == {"a": 2} and reading.unread == {"b": ("continue", 1)}


def test_the_levels_of_a_labelled_scale_are_sorted_as_numbers() -> None:
    """"0 = never" ... "10 = always" with 1 and 2: the levels are 0, 1, 2, 10, not sorted as text."""
    table = _table(x=["0 = never", "1", "2", "10 = always", "1"])
    texts = {"x": {"0 = never": 0.0, "10 = always": 10.0}}
    read_number_answers(table, {"x": "ord"}, texts, False, NO_CODES)
    codes, cards, legends = encode_ordinal(table, ["x"], NO_CODES)
    assert codes[:, 0].tolist() == [0, 1, 2, 3, 1] and cards == [4] and list(legends["x"]) == [0, 1, 2, 10]


def test_a_text_ordinal_column_gets_its_order_from_the_map() -> None:
    """Answers in words only: their numbers give their order (in text order it would be different)."""
    table = _table(x=["more than a year ago", "last year", "last week", "last year"])
    texts = {"x": {"last week": 1.0, "last year": 2.0, "more than a year ago": 3.0}}
    reading = read_number_answers(table, {"x": "ord"}, texts, False, NO_CODES)
    codes, _, _ = encode_ordinal(table, ["x"], NO_CODES)
    assert codes[:, 0].tolist() == [2, 1, 0, 1] and reading.unread == {}


@pytest.mark.parametrize("decimal_comma, expected, unread", [
    (True, ["0.85", "-3.2", "1.000,5", "1,2,3", "4"], 2),
    (False, ["0,85", "-3,2", "1.000,5", "1,2,3", "4"], 4),
])
def test_the_decimal_comma(decimal_comma: bool, expected: list[str], unread: int) -> None:
    """true: digits, one comma, digits is a number; a comma and a point, or two commas, never. false: unchanged.

    Args:
        decimal_comma (bool): input.decimal_comma.
        expected (list[str]): The cells after reading.
        unread (int): The cells left that are not numbers.
    """
    table = _table(x=["0,85", "-3,2", "1.000,5", "1,2,3", "4"])
    reading = read_number_answers(table, {"x": "continue"}, {}, decimal_comma, NO_CODES)
    assert table["x"].tolist() == expected and reading.unread == {"x": ("continue", unread)}


def test_the_text_left_is_counted_per_column() -> None:
    """continue: "<5" is read as 5 and missing codes are missing, ">300" is left; ord: text in words is left, even
    without any number; cat columns are not looked at."""
    table = _table(c=["<5", ">300", "NR", "", "2"], o=["low", "high", "low", np.nan, np.nan],
                   k=["yes", "no", "x", "y", "z"])
    missing_values = {**NO_CODES, "columns": {"c": ["NR"]}}
    reading = read_number_answers(table, {"c": "continue", "o": "ord", "k": "cat"}, {}, False, missing_values)
    assert reading.unread == {"c": ("continue", 1), "o": ("ord", 3)}


def test_without_map_and_comma_the_table_is_unchanged() -> None:
    """legacy settings: no cell changes, whatever it holds."""
    table = _table(c=[">300", "0,5", " 7 ", np.nan], o=["0 = never", "1", "x", "2"])
    before = table.copy()
    read_number_answers(table, {"c": "continue", "o": "ord"}, {}, False, NO_CODES)
    pd.testing.assert_frame_equal(table, before)


def test_only_numbers_not_written_as_numbers_are_written_back_as_text() -> None:
    """10 is written "10" by some patients: it stays a number when decoded; 0 is only "0 = never": written back. A
    text of the map that no cell holds is not written back."""
    table = _table(x=["0 = never", "10 = always", "10", "5"])
    texts = {"x": {"0 = never": 0.0, "10 = always": 10.0, "unused": 7.0}}
    reading = read_number_answers(table, {"x": "ord"}, texts, False, NO_CODES)
    assert reading.written_as_text == {"x": {"0": "0 = never"}}


def test_the_first_spelling_listed_that_the_data_holds_is_written_back() -> None:
    """Three spellings of 75.5; the first one listed is in no cell: the second one is written back. Every spelling
    the data holds becomes 75.5."""
    table = _table(score=["71 - 80", "71-80", "55"])
    texts = {"score": {"80-71": 75.5, "71-80": 75.5, "71 - 80": 75.5}}
    reading = read_number_answers(table, {"score": "continue"}, texts, False, NO_CODES)
    assert table["score"].tolist() == ["75.5", "75.5", "55"]
    assert reading.written_as_text == {"score": {"75.5": "71-80"}}


@pytest.mark.parametrize("found, written, expected", [
    ({"a", "b"}, [], {"1": "a"}),
    ({"b"}, [], {"1": "b"}),
    ({"a", "b"}, [1.0], {}),
    (set(), [], {}),
])
def test_written_back_texts(found: set, written: list, expected: dict) -> None:
    """"a" and "b" are both 1, "c" is 2 and in no cell: the first text the data holds is written back; none when the
    data also holds 1 as a number, or holds none of the texts.

    Args:
        found (set): The texts the cells hold.
        written (list): The other cells, as numbers.
        expected (dict): Number -> text written back.
    """
    texts = {"a": 1.0, "b": 1.0, "c": 2.0}
    assert written_back_texts(texts, found, pd.Series(written, dtype=float)) == expected


def test_a_number_is_written_as_a_cell_of_the_input() -> None:
    """Whole numbers without ".0" (so "0 = never" and "0" are one level), others as they are."""
    assert [number_as_cell(n) for n in (61.0, 0.0, -2.0, 0.85)] == ["61", "0", "-2", "0.85"]


# ---------------------------------------------------------------------------
# The alert on the text left
# ---------------------------------------------------------------------------


def test_stop_names_the_columns_and_their_counts_never_the_text() -> None:
    """unread_text: stop raises, with the column, its type and its count."""
    with pytest.raises(ValueError, match=r"input.unread_text: stop") as error:
        check_unread_text({"lab": ("continue", 3), "scale": ("ord", 2)}, "stop")
    message = str(error.value)
    assert "lab (continue): 3 cells" in message and "scale (ord): 2 cells" in message


def test_legacy_warns_with_the_columns_and_goes_on(capsys: pytest.CaptureFixture) -> None:
    """unread_text: legacy prints the columns and their counts; nothing when no text is left.

    Args:
        capsys (pytest.CaptureFixture): Captured output (pytest fixture).
    """
    check_unread_text({"lab": ("continue", 3)}, "legacy")
    assert "WARNING" in capsys.readouterr().out
    check_unread_text({}, "legacy")
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# The map is checked against the input
# ---------------------------------------------------------------------------


TYPES = {"lab": "continue", "scale": "ord", "sex": "cat"}


def test_a_map_that_can_be_applied_passes() -> None:
    """Typed continue and ord columns, and a column dropped for missingness (it exists)."""
    check_text_columns({"lab": {">60": 61.0}, "scale": {"never": 0.0}, "sparse": {"x": 1.0}}, TYPES, ["sparse"],
                       NO_CODES)


@pytest.mark.parametrize("text_to_number, missing_values, message", [
    ({"lav": {">60": 61.0}}, NO_CODES, "lav: not a typed column"),
    ({"sex": {"male": 1.0}}, NO_CODES, "sex: a cat column"),
    ({"lab": {"NR": 1.0}}, {**NO_CODES, "continue": ["NR"]}, "'NR': also a missing code"),
    ({"lab": {">60": 9999.0}}, {**NO_CODES, "columns": {"lab": [9999]}}, "'9999': also a missing code"),
])
def test_a_map_that_cannot_be_applied_is_refused(text_to_number: dict, missing_values: dict, message: str) -> None:
    """An unknown column, a cat column, a text or a number that is a missing code of the column.

    Args:
        text_to_number (dict): input.text_to_number.
        missing_values (dict): input.missing_values.
        message (str): Part of the expected message.
    """
    with pytest.raises(ValueError, match=message):
        check_text_columns(text_to_number, TYPES, [], missing_values)


# ---------------------------------------------------------------------------
# Writing the texts back
# ---------------------------------------------------------------------------


def test_texts_are_written_back_in_place_of_their_number() -> None:
    """61, "61.0" and 61 with a rounding error become ">60"; 60.7, other numbers and missing cells stay."""
    values = pd.Series([61.0, "61.0", 61.0 * (1 + 1e-12), 60.7, np.nan, None], dtype=object)
    out = write_texts_back(values, {"61": ">60"})
    assert out.tolist()[:4] == [">60", ">60", ">60", 60.7] and pd.isna(out[4]) and out[5] is None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_with(tmp_path: Path, **input_keys: object):
    """Load the fixture config with keys of the input section replaced (a value None removes the key).

    Args:
        tmp_path (Path): Where to write the config.
        **input_keys (object): input keys -> their value.

    Returns:
        Config: The loaded config.
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    for key, value in input_keys.items():
        if value is None:
            del cfg["input"][key]
        else:
            cfg["input"][key] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


@pytest.mark.parametrize("key, line", [
    ("text_to_number", "text_to_number: {}"), ("decimal_comma", "decimal_comma: false"),
    ("unread_text", "unread_text: legacy"),
])
def test_a_config_without_the_key_says_how_to_keep_its_behaviour(key: str, line: str, tmp_path: Path) -> None:
    """A config written before the key existed: the message gives the line to add.

    Args:
        key (str): The input key left out.
        line (str): The line the message must give.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, **{key: None})
    message = str(error.value)
    assert f"  - input.{key}: missing." in message
    assert f"add this line under input:\n          {line}" in message


@pytest.mark.parametrize("keys, message", [
    ({"text_to_number": [1]}, "input.text_to_number: expected column names"),
    ({"text_to_number": {"Lab": {">60": 61}}}, "input.text_to_number.Lab: write the column name in lower case"),
    ({"text_to_number": {"lab": 61}}, "input.text_to_number.lab: expected the texts of the column"),
    ({"text_to_number": {"lab": {}}}, "input.text_to_number.lab: expected the texts of the column"),
    ({"text_to_number": {"lab": {"60": 61}}}, "input.text_to_number.lab: '60' is not a text answer"),
    ({"text_to_number": {"lab": {" ": 61}}}, "input.text_to_number.lab: ' ' is not a text answer"),
    ({"text_to_number": {"lab": {">60": True}}}, "input.text_to_number.lab.>60: expected a number"),
    ({"text_to_number": {"lab": {">60": "61"}}}, "input.text_to_number.lab.>60: expected a number"),
    ({"text_to_number": {"lab": {">60": float("nan")}}}, "input.text_to_number.lab.>60: expected a number"),
    ({"text_to_number": {"lab": {">60": 61, " >60": 62}}},
     "input.text_to_number.lab: '>60' and ' >60' are the same text"),
    ({"decimal_comma": "yes"}, "input.decimal_comma: expected true or false"),
    ({"unread_text": "warn"}, "input.unread_text: must be one of ['legacy', 'stop']"),
])
def test_invalid_settings_are_refused(keys: dict, message: str, tmp_path: Path) -> None:
    """Not a mapping, a name not in lower case, a column without texts, a text that is a number or empty, a number
    that is not a finite number, two texts equal without their spaces, and invalid values of decimal_comma and
    unread_text.

    Args:
        keys (dict): The input keys to set.
        message (str): Start of the expected problem.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, **keys)
    assert f"  - {message}" in str(error.value), str(error.value)


def test_the_map_is_read_as_plain_dicts(tmp_path: Path) -> None:
    """The loaded config gives column -> text -> number (a float).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = _load_with(tmp_path, text_to_number={"lab": {">60": 61, "0.5 = half": 0.5}})
    assert text_to_number_from_config(cfg.input.text_to_number) == {"lab": {">60": 61.0, "0.5 = half": 0.5}}


def test_several_spellings_of_one_answer_can_have_the_same_number(tmp_path: Path) -> None:
    """"71-80" and "71 - 80" mean the same range: both are accepted with the number 75.5.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = _load_with(tmp_path, text_to_number={"score": {"71-80": 75.5, "71 - 80": 75.5, "80-71": 75.5}})
    assert text_to_number_from_config(cfg.input.text_to_number) == {
        "score": {"71-80": 75.5, "71 - 80": 75.5, "80-71": 75.5}}


@pytest.mark.parametrize("text", ["90_81", "1_000"])
def test_a_text_with_an_underscore_is_a_text_answer(text: str, tmp_path: Path) -> None:
    """Python's float() reads "90_81" as 9081, the cells are not: the config accepts it as a text answer.

    Args:
        text (str): A text that Python's float() reads as a number.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = _load_with(tmp_path, text_to_number={"score": {text: 85.5}})
    assert text_to_number_from_config(cfg.input.text_to_number) == {"score": {text: 85.5}}


def test_a_text_with_an_underscore_is_read_as_its_number() -> None:
    """The cell "90_81" is read through the map, and is not text left."""
    table = _table(score=["90_81", "55", np.nan])
    reading = read_number_answers(table, {"score": "continue"}, {"score": {"90_81": 85.5}}, False, NO_CODES)
    assert table["score"].tolist()[:2] == ["85.5", "55"]
    assert reading.mapped == {"score": 1}
    assert reading.unread == {}


# ---------------------------------------------------------------------------
# The whole preprocessing step, and decoding back
# ---------------------------------------------------------------------------


def _text_config(tmp_path: Path, **input_keys: object) -> str:
    """The tiny config on the smoke test's fake CSV, plus a continuous column with ">300" on every 9th patient and a
    decimal comma on every 13th, and an ord scale 1 to 9 with "0 = never" on every 6th patient.

    Args:
        tmp_path (Path): Where to write the input and the config.
        **input_keys (object): input keys to set.

    Returns:
        str: The config path.
    """
    rng = np.random.default_rng(3)
    columns = _fake_columns(N_PATIENTS, seed=0)
    lab = np.round(rng.normal(5, 2, N_PATIENTS), 2).astype(str).astype(object)
    lab[4::13] = '"0,5"'                                # quoted: the CSV is comma-separated
    lab[::9] = ">300"                                   # after the commas: every 9th patient has it
    scale = rng.integers(1, 10, N_PATIENTS).astype(str).astype(object)
    scale[::6] = "0 = never"
    columns.update({"lab_text": ("continue", lab), "scale_text": ("ord", scale)})
    _write_csv(tmp_path / "patients.csv", columns)
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, {"mode": "single", "csv": str(tmp_path / "patients.csv"), **input_keys})
    return str(config)


MAP = {"lab_text": {">300": 301}, "scale_text": {"0 = never": 0}}
ABOVE = np.arange(N_PATIENTS) % 9 == 0          # the patients with ">300"
NEVER = np.arange(N_PATIENTS) % 6 == 0          # the patients with "0 = never"


def test_extreme_text_answers_are_trained_and_written_back(tmp_path: Path) -> None:
    """">300" is kept as 301, the highest normal score; "0 = never" is the lowest level; decoding the processed
    dataset writes both texts back for exactly those patients. With every text read, stop does not stop.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    config = _text_config(tmp_path, text_to_number=MAP, decimal_comma=True, unread_text="stop")
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    build_dataset(load_config(config), experiment)
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    data = pd.read_csv(experiment.dataset_csv, skiprows=[1])
    assert meta["written_as_text"] == {"lab_text": {"301": ">300"}, "scale_text": {"0": "0 = never"}}
    assert data["lab_text"].notna().all()
    highest = data["lab_text"].max()
    assert (data["lab_text"][ABOVE] == highest).all() and (data["lab_text"][~ABOVE] < highest).all()
    assert (data["scale_text"][NEVER] == 0).all() and (data["scale_text"][~NEVER] > 0).all()
    decoded = tmp_path / "decoded.csv"
    decode_dataset(input_csv=experiment.dataset_csv, output_csv=str(decoded), metadata_json=experiment.metadata_json,
                   quantile_transformers_pkl=experiment.quantile_transformers)
    back = pd.read_csv(decoded, dtype=str)
    assert (back["lab_text"] == ">300").tolist() == ABOVE.tolist()
    assert (back["scale_text"] == "0 = never").tolist() == NEVER.tolist()


def test_the_raw_values_of_the_tails_read_the_text_answers(tmp_path: Path) -> None:
    """evaluate_tails reads the real values as build_dataset does: ">300" is 301, "0,5" is 0.5.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    raw = load_raw_continuous(load_config(_text_config(tmp_path, text_to_number=MAP, decimal_comma=True)))
    assert (raw["lab_text"].to_numpy()[ABOVE] == 301).all() and raw["lab_text"].notna().all()


def test_stop_stops_the_build_on_text_left(tmp_path: Path) -> None:
    """No map and no decimal comma: build_dataset stops, naming both columns, never a text.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    with pytest.raises(ValueError, match="input.unread_text: stop") as error:
        build_dataset(load_config(_text_config(tmp_path, unread_text="stop")), experiment)
    message = str(error.value)
    assert "lab_text (continue)" in message and "scale_text (ord)" in message
    assert ">300" not in message and "never" not in message
