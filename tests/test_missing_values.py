"""Which input cells are missing (input.missing_values, preprocessing/missing_values.py), on fake data only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from deepsynth.config import load_config
from deepsynth.evaluation.tails import check_same_patients
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import (_Keys, build_dataset, continuous_to_numeric, drop_missing_columns,
                                                   encode_categorical, encode_ordinal, filter_dominant,
                                                   load_raw_continuous)
from deepsynth.preprocessing.infer_data_types import infer_file, main, parse_args
from deepsynth.preprocessing.missing_values import (blank_missing, check_column_codes, codes_for, missing_mask,
                                                    missing_values_from_config, read_as_number)
from test_pipeline_smoke import FIXTURE, N_PATIENTS, _fake_columns, _tiny_config, _write_csv

NO_CODES = {"cat": [], "ord": [], "continue": [], "heure": [], "columns": {}}


def _cells(values: list) -> pd.Series:
    """Cells of one column, as the CSV reader gives them (text, missing as NaN).

    Args:
        values (list): The cells.

    Returns:
        pd.Series: The column (object dtype).
    """
    return pd.Series(values, dtype=object)


# ---------------------------------------------------------------------------
# missing_mask, blank_missing, codes_for
# ---------------------------------------------------------------------------


def test_a_number_code_matches_every_way_of_writing_it() -> None:
    """-1, "-1", "-1.0" and " -1 " are the same number; 1 and -10 are not -1."""
    cells = _cells(["-1", "-1.0", " -1 ", -1, -1.0, "1", "-10", "x"])
    assert missing_mask(cells, (-1,)).tolist() == [True] * 5 + [False] * 3


def test_a_code_written_as_text_in_the_config_is_still_a_number() -> None:
    """The code "-1" (text in the YAML) matches the cell "-1.0", as the number -1 does."""
    assert missing_mask(_cells(["-1.0", "2"]), ("-1",)).tolist() == [True, False]


@pytest.mark.parametrize("value, expected", [
    (-1, -1.0), (2.5, 2.5), (np.int64(3), 3.0), ("-1", -1.0), (" -1.0 ", -1.0), ("1e3", 1000.0), (".5", 0.5),
    ("90_81", None), ("1_000", None), ("NR", None), ("0,85", None), ("", None), ("  ", None),
    (None, None), (True, None), (float("nan"), None), ("nan", None),
])
def test_a_value_is_a_number_as_the_cells_are_read(value: object, expected: float | None) -> None:
    """Numbers and number texts are numbers; a digit group with an underscore (a number for Python's float(), not
    for the cells), a word, a decimal comma, an empty text, None, true and not-a-number are not.

    Args:
        value (object): A code, a text of the config or a cell.
        expected (float | None): Its number, or None.
    """
    assert read_as_number(value) == expected


def test_a_text_code_with_an_underscore_matches_that_text() -> None:
    """The code "90_81" is text, as the cell is: it matches "90_81", not the cell 9081."""
    assert missing_mask(_cells(["90_81", " 90_81 ", "9081", "90"]), ("90_81",)).tolist() == [True, True, False, False]


def test_a_text_code_matches_that_text_only() -> None:
    """"NR" matches "NR" (spaces around removed), not "nr" or "NRX"."""
    assert missing_mask(_cells(["NR", " NR ", "nr", "NRX", "5"]), ("NR",)).tolist() == [True, True, False, False, False]


def test_empty_blank_and_excel_error_cells_are_always_missing() -> None:
    """Without any code: NaN, "", "   " and "#NOM?" are missing; -1 and 0 are values."""
    cells = _cells([np.nan, "", "   ", "#NOM?", "-1", "0"])
    assert missing_mask(cells, ()).tolist() == [True, True, True, True, False, False]


def test_codes_also_work_on_numbers() -> None:
    """A column already converted to numbers: 9999.0 matches the code 9999."""
    assert missing_mask(pd.Series([9999.0, 1.5, np.nan]), (9999,)).tolist() == [True, False, True]


def test_blank_missing_sets_only_the_missing_cells_to_nan() -> None:
    """The codes become NaN; the other cells are unchanged."""
    out = blank_missing(_cells(["3", "-9", "4", ""]), (-9,))
    assert out.isna().tolist() == [False, True, False, True] and out[0] == "3" and out[2] == "4"


def test_codes_for_gives_the_codes_of_one_type() -> None:
    """The codes of a type; a type left out has none."""
    assert codes_for({"cat": [-1, -9]}, "cat", "x") == (-1, -9)
    assert codes_for({"cat": [-1]}, "ord", "x") == ()


def test_codes_for_refuses_an_unknown_type() -> None:
    """Only cat, ord, continue and heure have codes."""
    with pytest.raises(ValueError, match="unknown column type"):
        codes_for(NO_CODES, "date", "x")


def test_a_listed_column_gets_its_codes_and_those_of_its_type() -> None:
    """The codes of the type first, then those of the column; another column of the same type keeps the type's."""
    missing_values = {**NO_CODES, "cat": [-1], "columns": {"a": [9999, "NR"]}}
    assert codes_for(missing_values, "cat", "a") == (-1, 9999, "NR")
    assert codes_for(missing_values, "cat", "b") == (-1,)


def test_a_code_of_the_type_and_of_the_column_is_kept_once() -> None:
    """-1 given to the type and to the column: once."""
    assert codes_for({**NO_CODES, "ord": [-1], "columns": {"a": [-1, 0]}}, "ord", "a") == (-1, 0)


def test_without_columns_no_column_has_its_own_codes() -> None:
    """A mapping without "columns" (written before the setting existed) reads as columns: {}."""
    assert codes_for({"continue": [9999]}, "continue", "a") == (9999,)


def test_the_same_value_is_missing_in_the_listed_column_only() -> None:
    """9999 listed for column a: missing in a, a measurement in b, both continuous."""
    df = pd.DataFrame({"a": ["9999", "1.5"], "b": ["9999", "1.5"]})
    continuous_to_numeric(df, ["a", "b"], {**NO_CODES, "columns": {"a": [9999]}})
    assert df["a"].isna().tolist() == [True, False] and df["b"].tolist() == [9999.0, 1.5]


@pytest.mark.parametrize("encode", [encode_categorical, encode_ordinal])
def test_the_encoders_use_the_codes_of_each_column(encode) -> None:
    """0 listed for column a: missing in a, a category of b, and -1 (code of both types) missing in both.

    Args:
        encode: encode_categorical or encode_ordinal.
    """
    df = pd.DataFrame({"a": ["0", "1", "2", "-1"], "b": ["0", "1", "2", "-1"]})
    codes, cards, _ = encode(df, ["a", "b"], {**NO_CODES, "cat": [-1], "ord": [-1], "columns": {"a": [0]}})
    assert codes[:, 0].tolist() == [-1, 0, 1, -1] and codes[:, 1].tolist() == [0, 1, 2, -1] and cards == [2, 3]


def test_the_dominance_filter_uses_the_codes_of_each_column() -> None:
    """99 % 0 in two cat columns: 0 listed for a only, so a is judged on its two other values and b is dominated."""
    df = pd.DataFrame({"a": ["0"] * 198 + ["x", "y"], "b": ["0"] * 198 + ["x", "y"]})
    assert filter_dominant(df, ["a", "b"], 0.98, {**NO_CODES, "columns": {"a": [0]}}, "cat") == ["a"]


def test_the_config_block_is_read_as_plain_dicts(tmp_path: Path) -> None:
    """The codes of single columns come back as a dict, not as the attributes of the loaded config.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = _load_with(tmp_path, {**NO_CODES, "columns": {"a": 9999, "b": [0, "NR"]}})
    assert missing_values_from_config(cfg.input.missing_values)["columns"] == {"a": [9999], "b": [0, "NR"]}


def test_codes_of_a_column_that_is_not_typed_are_refused() -> None:
    """The message names the column of the config; typed columns pass."""
    missing_values = {**NO_CODES, "columns": {"a": [1], "typo": [1]}}
    check_column_codes(missing_values, ["a", "typo", "c"])
    with pytest.raises(ValueError, match=r"input.missing_values.columns: typo: not a typed column"):
        check_column_codes(missing_values, ["a", "c"])


def test_minus_one_alone_gives_the_same_cells_as_the_old_rule() -> None:
    """With the code -1, the cells read as missing are those of the rule written in the code before
    input.missing_values existed (isna, == -1 or the text "-1"), on cells written as the CSV reader gives them."""
    rng = np.random.default_rng(0)
    cells = _cells(list(rng.choice(np.array(["a", "b", "-1", "0", "2"], dtype=object), 500)) + [np.nan] * 20)
    old = cells.isna() | cells.eq(-1) | cells.astype(str).eq("-1")
    assert missing_mask(cells, (-1,)).equals(old)


# ---------------------------------------------------------------------------
# Every rule of build_dataset uses the codes of the column's type
# ---------------------------------------------------------------------------


def test_the_missing_filter_uses_the_codes_of_each_type() -> None:
    """-1 listed for cat only: a cat column 60 % -1 is dropped (60 % missing > 50 %), a continuous one is kept."""
    df = pd.DataFrame({"x": ["-1"] * 6 + ["a"] * 4, "y": ["-1"] * 6 + ["2.5"] * 4})
    types = pd.Series({"x": "cat", "y": "continue"})
    keys = _Keys(patient_id_prefix="id", patient_id="id", visit_key_prefix=None, visit_key=None,
                 max_missing=0.5, missing_values={**NO_CODES, "cat": [-1]})
    df, types, dropped = drop_missing_columns(df, types, ["x", "y"], keys)
    assert dropped == ["x"] and list(df.columns) == ["y"] and list(types.index) == ["y"]


def test_the_dominance_filter_leaves_the_codes_out() -> None:
    """99 % -9 and two other values: with the code -9 the two others decide (50/50, kept); without, dominated."""
    df = pd.DataFrame({"x": ["-9"] * 198 + ["a", "b"]})
    assert filter_dominant(df, ["x"], 0.98, {**NO_CODES, "cat": [-9]}, "cat") == ["x"]
    assert filter_dominant(df, ["x"], 0.98, NO_CODES, "cat") == []


@pytest.mark.parametrize("encode", [encode_categorical, encode_ordinal])
def test_the_encoders_give_minus_one_to_every_code(encode) -> None:
    """The codes, written any way, get the missing code -1 and are not a category of the legend.

    Args:
        encode: encode_categorical or encode_ordinal.
    """
    df = pd.DataFrame({"x": ["1", "-9", "2", "-9.0", " -9 ", "", "1"]})
    codes, cards, legends = encode(df, ["x"], {"cat": [-9], "ord": [-9]})
    assert codes[:, 0].tolist() == [0, -1, 1, -1, -1, -1, 0] and cards == [2]
    assert [str(v) for v in legends["x"]] in (["1", "2"], ["1.0", "2.0"])


def test_continuous_codes_become_missing_and_other_numbers_stay() -> None:
    """Code 9999 for continuous columns: 9999 becomes NaN, -1 stays the measurement -1, "<5" becomes 5."""
    df = pd.DataFrame({"y": ["9999", "-1", "<5", "3.2", ""]})
    continuous_to_numeric(df, ["y"], {**NO_CODES, "continue": [9999]})
    assert df["y"].isna().tolist() == [True, False, False, False, True]
    assert df["y"].tolist()[1:4] == [-1.0, 5.0, 3.2]


# ---------------------------------------------------------------------------
# The whole preprocessing step on a fake file
# ---------------------------------------------------------------------------


def _config(tmp_path: Path, missing_values: dict) -> str:
    """The tiny config on the smoke test's fake CSV, plus a cat column using -9 and a continuous one using
    9999 for "not collected" (and a real -1 measurement).

    Args:
        tmp_path (Path): Where to write the input and the config.
        missing_values (dict): input.missing_values.

    Returns:
        str: The config path.
    """
    rng = np.random.default_rng(1)
    columns = _fake_columns(N_PATIENTS, seed=0)
    columns["answer"] = ("cat", np.where(np.arange(N_PATIENTS) % 5 == 0, "-9", rng.choice(["yes", "no"], N_PATIENTS)))
    lab = np.round(rng.normal(5, 2, N_PATIENTS), 2).astype(str)
    lab[::7], lab[3] = "9999", "-1"
    columns["lab"] = ("continue", lab)
    _write_csv(tmp_path / "patients.csv", columns)
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, {"mode": "single", "csv": str(tmp_path / "patients.csv"), "missing_values": missing_values})
    return str(config)


def test_build_dataset_reads_the_codes_of_the_config(tmp_path: Path) -> None:
    """-9 (cat) and 9999 (continuous) are missing in the processed dataset; the -1 measurement is kept; the raw
    continuous values of evaluate_tails are read the same way.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = load_config(_config(tmp_path, {"cat": [-1, -9], "ord": -1, "continue": [9999], "heure": [], "columns": {}}))
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    build_dataset(cfg, experiment)
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    data = pd.read_csv(experiment.dataset_csv, skiprows=[1])
    assert sorted(meta["categorical"]["answer"]["value_to_code"]) == ["no", "yes"]
    assert (data["answer"] == -1).sum() == (np.arange(N_PATIENTS) % 5 == 0).sum()
    raw = load_raw_continuous(cfg)
    assert raw["lab"].isna().sum() == len(range(0, N_PATIENTS, 7)) and (raw["lab"] == -1).sum() == 1
    assert data["lab"].isna().sum() == raw["lab"].isna().sum()
    check_same_patients(raw, experiment.dataset_csv, meta["continuous_cols"], cfg.input.patient_id_name)


def test_without_codes_the_same_cells_are_values(tmp_path: Path) -> None:
    """No codes: -9 is a category and 9999 a measurement.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = load_config(_config(tmp_path, NO_CODES))
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    build_dataset(cfg, experiment)
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    assert "-9" in meta["categorical"]["answer"]["value_to_code"]
    assert (load_raw_continuous(cfg)["lab"] == 9999).sum() == len(range(0, N_PATIENTS, 7))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_with(tmp_path: Path, missing_values: object):
    """Load the fixture config with input.missing_values replaced.

    Args:
        tmp_path (Path): Where to write the config.
        missing_values (object): The value to put in input.missing_values.

    Returns:
        Config: The loaded config.
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    cfg["input"]["missing_values"] = missing_values
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


def test_one_code_or_a_list_both_give_lists(tmp_path: Path) -> None:
    """cat: -1 becomes [-1]; a list stays a list; [] stays empty; text codes are allowed.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = _load_with(tmp_path, {"cat": -1, "ord": [-1, -9], "continue": [], "heure": "NR", "columns": {"a": 9999}})
    assert missing_values_from_config(cfg.input.missing_values) == {"cat": [-1], "ord": [-1, -9], "continue": [],
                                                                    "heure": ["NR"], "columns": {"a": [9999]}}


@pytest.mark.parametrize("missing_values, message", [
    ({**NO_CODES, "date": [-1]}, "input.missing_values.date: unknown column type"),
    ({"cat": [], "ord": [], "continue": []}, "input.missing_values.heure: required"),
    ({**NO_CODES, "cat": True}, "input.missing_values.cat: expected a number or a text"),
    ({**NO_CODES, "cat": None}, "input.missing_values.cat: expected a number or a text"),
    ({**NO_CODES, "ord": [-1, ""]}, "input.missing_values.ord: expected a number or a text"),
    ({**NO_CODES, "ord": [[-1]]}, "input.missing_values.ord: expected a number or a text"),
    ([-1], "input.missing_values: required"),
    (None, "input.missing_values: required"),
    ({**NO_CODES, "columns": None}, "input.missing_values.columns: expected column names with their codes"),
    ({**NO_CODES, "columns": [9999]}, "input.missing_values.columns: expected column names with their codes"),
    ({**NO_CODES, "columns": {"Lab": 9999}}, "input.missing_values.columns.Lab: write the column name in lower case"),
    ({**NO_CODES, "columns": {" lab": 9999}}, "input.missing_values.columns. lab: write the column name in lower case"),
    ({**NO_CODES, "columns": {12: 9999}}, "input.missing_values.columns: the column name 12 must be text"),
    ({**NO_CODES, "columns": {"lab": True}}, "input.missing_values.columns.lab: expected a number or a text"),
    ({**NO_CODES, "columns": {"lab": None}}, "input.missing_values.columns.lab: expected a number or a text"),
    ({**NO_CODES, "columns": {"lab": [[1]]}}, "input.missing_values.columns.lab: expected a number or a text"),
])
def test_invalid_settings_are_refused(missing_values: object, message: str, tmp_path: Path) -> None:
    """An unknown type, a type left out, true/false, an empty value, a nested list, or not a section; for single
    columns: not a mapping, a name not as the input names are read (lower case, no spaces around), a number as a name,
    an invalid code.

    Args:
        missing_values (object): The invalid setting.
        message (str): Start of the expected problem.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, missing_values)
    assert f"  - {message}" in str(error.value), str(error.value)


def test_a_config_without_columns_says_how_to_keep_its_behaviour(tmp_path: Path) -> None:
    """A config written before input.missing_values.columns existed: the message gives the line to add.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, {"cat": -1, "ord": -1, "continue": [], "heure": []})
    message = str(error.value)
    assert "  - input.missing_values.columns: missing." in message
    assert "To keep this config working exactly as before, add this line under input.missing_values:" in message
    assert "\n          columns: {}\n" in message


def test_codes_of_single_columns_can_be_set_on_the_command_line(tmp_path: Path) -> None:
    """--set input.missing_values.columns.<name>=<code> adds a column to the block.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    _load_with(tmp_path, NO_CODES)
    cfg = load_config(str(tmp_path / "cfg.yaml"), ["input.missing_values.columns.lab=9999"])
    assert missing_values_from_config(cfg.input.missing_values)["columns"] == {"lab": [9999]}


# ---------------------------------------------------------------------------
# Codes of single columns, on the whole preprocessing step
# ---------------------------------------------------------------------------


def _paired_config(tmp_path: Path, columns: dict) -> str:
    """The tiny config on the smoke test's fake CSV, plus two pairs of columns with the same cells: two continuous
    ones using 9999 on every 7th patient, two cat ones using 0 on every 5th patient and -1 on every 11th, and a cat
    column 97 % empty (dropped by max_missing 0.95 of the fixture).

    Args:
        tmp_path (Path): Where to write the input and the config.
        columns (dict): input.missing_values.columns (the codes of the types: cat -1, ord -1, none for the others).

    Returns:
        str: The config path.
    """
    rng = np.random.default_rng(2)
    columns_data = _fake_columns(N_PATIENTS, seed=0)
    lab = np.round(rng.normal(5, 2, N_PATIENTS), 2).astype(str)
    lab[::7] = "9999"
    answer = rng.choice(["yes", "no"], N_PATIENTS).astype(object)
    answer[::5], answer[::11] = "0", "-1"
    sparse = np.where(np.arange(N_PATIENTS) < 5, "a", "").astype(object)
    columns_data.update({"lab_a": ("continue", lab), "lab_b": ("continue", lab),
                         "answer_a": ("cat", answer), "answer_b": ("cat", answer), "sparse": ("cat", sparse)})
    _write_csv(tmp_path / "patients.csv", columns_data)
    config = tmp_path / "cfg.yaml"
    missing_values = {"cat": [-1], "ord": [-1], "continue": [], "heure": [], "columns": columns}
    _tiny_config(config, {"mode": "single", "csv": str(tmp_path / "patients.csv"), "missing_values": missing_values})
    return str(config)


def _build(config: str, folder: Path) -> tuple[pd.DataFrame, dict]:
    """Run build_dataset on a config.

    Args:
        config (str): The config path.
        folder (Path): The experiment folder to create.

    Returns:
        tuple[pd.DataFrame, dict]: processed/dataset.csv (without the type row) and metadata.json.
    """
    experiment = Experiment(folder)
    experiment.create()
    build_dataset(load_config(config), experiment)
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    return pd.read_csv(experiment.dataset_csv, skiprows=[1]), meta


def test_build_dataset_uses_the_codes_of_each_column(tmp_path: Path) -> None:
    """9999 and 0 listed for lab_a and answer_a: missing there, a value and a category in lab_b and answer_b. -1,
    the code of cat, stays missing in both cat columns. The raw values of evaluate_tails are read the same way.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg_path = _paired_config(tmp_path, {"lab_a": 9999, "answer_a": [0]})
    data, meta = _build(cfg_path, tmp_path / "experiment")
    n_9999 = len(range(0, N_PATIENTS, 7))
    assert data["lab_a"].isna().sum() == n_9999 and data["lab_b"].isna().sum() == 0
    assert sorted(meta["categorical"]["answer_a"]["value_to_code"]) == ["no", "yes"]
    assert sorted(meta["categorical"]["answer_b"]["value_to_code"]) == ["0", "no", "yes"]
    minus_one = (np.arange(N_PATIENTS) % 11 == 0).sum()
    assert (data["answer_b"] == -1).sum() == minus_one
    rows = np.arange(N_PATIENTS)
    assert (data["answer_a"] == -1).sum() == ((rows % 5 == 0) | (rows % 11 == 0)).sum()
    raw = load_raw_continuous(load_config(cfg_path))
    assert raw["lab_a"].isna().sum() == n_9999 and (raw["lab_b"] == 9999).sum() == n_9999


def test_codes_of_a_column_that_does_not_exist_stop_the_build(tmp_path: Path) -> None:
    """A name that is not a typed input column stops build_dataset, with the name and without any value.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(ValueError, match=r"input.missing_values.columns: lab_c: not a typed column") as error:
        _build(_paired_config(tmp_path, {"lab_c": 9999}), tmp_path / "experiment")
    assert "9999" not in str(error.value)


def test_codes_of_a_column_dropped_for_missingness_are_accepted(tmp_path: Path) -> None:
    """sparse exists but is dropped by max_missing: its codes are not refused, and it is not in the dataset.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    data, _ = _build(_paired_config(tmp_path, {"sparse": ["a"]}), tmp_path / "experiment")
    assert "sparse" not in data.columns


def test_a_listed_code_that_no_cell_holds_changes_nothing(tmp_path: Path) -> None:
    """columns: {} and a column listed with a code none of its cells hold give the same files, byte for byte.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    outputs = []
    for name, columns in (("none", {}), ("unused", {"lab_a": [-12345]})):
        folder = tmp_path / name
        folder.mkdir()
        _build(_paired_config(folder, columns), folder / "experiment")
        experiment = Experiment(folder / "experiment")
        outputs.append((Path(experiment.dataset_csv).read_bytes(), Path(experiment.metadata_json).read_bytes()))
    assert outputs[0] == outputs[1]


# ---------------------------------------------------------------------------
# infer_data_types
# ---------------------------------------------------------------------------


def test_infer_data_types_takes_repeated_missing_codes() -> None:
    """--missing-code can be given several times; without it there is none."""
    args = parse_args(["data", "-o", "t.yaml", "--missing-code", "-1", "--missing-code", "NR"])
    assert args.missing_code == ["-1", "NR"]
    assert parse_args(["data", "-o", "t.yaml"]).missing_code == []


def test_infer_data_types_reads_the_codes_of_single_columns() -> None:
    """COLUMN=CODE, repeatable; the name is read in lower case as the input names; none by default."""
    args = parse_args(["data", "-o", "t.yaml", "--column-missing-code", "Score_A=9999",
                       "--column-missing-code", "score_a = NR", "--column-missing-code", "b=0"])
    assert args.column_missing_codes == {"score_a": ("9999", "NR"), "b": ("0",)}
    assert parse_args(["data", "-o", "t.yaml"]).column_missing_codes == {}


@pytest.mark.parametrize("item", ["score_a", "=9999", "score_a="])
def test_infer_data_types_refuses_a_column_code_without_column_or_code(item: str) -> None:
    """No "=", no column or no code: the command line stops.

    Args:
        item (str): The invalid value of --column-missing-code.
    """
    with pytest.raises(SystemExit):
        parse_args(["data", "-o", "t.yaml", "--column-missing-code", item])


def _two_answers_csv(path: Path) -> Path:
    """A CSV with two 0/1 columns that both hold 9999 on some rows (no type row).

    Args:
        path (Path): The CSV to write.

    Returns:
        Path: The path.
    """
    answers = ["0", "1"] * 10 + ["9999"] * 2
    columns = {"usubjid": ("", [str(i) for i in range(len(answers))]),
               "score_a": ("", answers), "score_b": ("", answers)}
    _write_csv(path, columns, with_types=False)
    return path


def test_a_column_code_changes_the_guess_of_its_column_only(tmp_path: Path) -> None:
    """9999 missing in score_a: 0/1 left, so cat; score_b keeps 9999 as a third level, so ord.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    path = str(_two_answers_csv(tmp_path / "answers.csv"))
    file = infer_file(path, id_prefix="usubjid", column_missing_codes={"score_a": ("9999",)})
    assert file.columns["score_a"].label == "cat" and file.columns["score_b"].label == "ord"
    plain = infer_file(path, id_prefix="usubjid")
    assert plain.columns["score_a"].label == "ord" and plain.columns["score_b"].label == "ord"


def test_a_column_code_for_an_unknown_column_stops_without_writing(tmp_path: Path) -> None:
    """A column in no file read: the tool stops, names it, and writes no types file.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    path = str(_two_answers_csv(tmp_path / "answers.csv"))
    output = tmp_path / "types.yaml"
    with pytest.raises(SystemExit, match="--column-missing-code: score_c: no such column"):
        main([path, "-o", str(output), "--id-prefix", "usubjid", "--column-missing-code", "score_c=9999"])
    assert not output.exists()
