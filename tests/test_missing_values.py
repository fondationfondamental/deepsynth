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
from deepsynth.preprocessing.infer_data_types import parse_args
from deepsynth.preprocessing.missing_values import blank_missing, codes_for, missing_mask
from test_pipeline_smoke import FIXTURE, N_PATIENTS, _fake_columns, _tiny_config, _write_csv

NO_CODES = {"cat": [], "ord": [], "continue": [], "heure": []}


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
    assert codes_for({"cat": [-1, -9]}, "cat") == (-1, -9)
    assert codes_for({"cat": [-1]}, "ord") == ()


def test_codes_for_refuses_an_unknown_type() -> None:
    """Only cat, ord, continue and heure have codes."""
    with pytest.raises(ValueError, match="unknown column type"):
        codes_for(NO_CODES, "date")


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
    assert filter_dominant(df, ["x"], 0.98, (-9,)) == ["x"]
    assert filter_dominant(df, ["x"], 0.98, ()) == []


@pytest.mark.parametrize("encode", [encode_categorical, encode_ordinal])
def test_the_encoders_give_minus_one_to_every_code(encode) -> None:
    """The codes, written any way, get the missing code -1 and are not a category of the legend.

    Args:
        encode: encode_categorical or encode_ordinal.
    """
    df = pd.DataFrame({"x": ["1", "-9", "2", "-9.0", " -9 ", "", "1"]})
    codes, cards, legends = encode(df, ["x"], (-9,))
    assert codes[:, 0].tolist() == [0, -1, 1, -1, -1, -1, 0] and cards == [2]
    assert [str(v) for v in legends["x"]] in (["1", "2"], ["1.0", "2.0"])


def test_continuous_codes_become_missing_and_other_numbers_stay() -> None:
    """Code 9999 for continuous columns: 9999 becomes NaN, -1 stays the measurement -1, "<5" becomes 5."""
    df = pd.DataFrame({"y": ["9999", "-1", "<5", "3.2", ""]})
    continuous_to_numeric(df, ["y"], (9999,))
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
    cfg = load_config(_config(tmp_path, {"cat": [-1, -9], "ord": -1, "continue": [9999], "heure": []}))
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
    cfg = _load_with(tmp_path, {"cat": -1, "ord": [-1, -9], "continue": [], "heure": "NR"})
    assert vars(cfg.input.missing_values) == {"cat": [-1], "ord": [-1, -9], "continue": [], "heure": ["NR"]}


@pytest.mark.parametrize("missing_values, message", [
    ({**NO_CODES, "date": [-1]}, "input.missing_values.date: unknown column type"),
    ({"cat": [], "ord": [], "continue": []}, "input.missing_values.heure: required"),
    ({**NO_CODES, "cat": True}, "input.missing_values.cat: expected a number or a text"),
    ({**NO_CODES, "cat": None}, "input.missing_values.cat: expected a number or a text"),
    ({**NO_CODES, "ord": [-1, ""]}, "input.missing_values.ord: expected a number or a text"),
    ({**NO_CODES, "ord": [[-1]]}, "input.missing_values.ord: expected a number or a text"),
    ([-1], "input.missing_values: required"),
    (None, "input.missing_values: required"),
])
def test_invalid_settings_are_refused(missing_values: object, message: str, tmp_path: Path) -> None:
    """An unknown type, a type left out, true/false, an empty value, a nested list, or not a section.

    Args:
        missing_values (object): The invalid setting.
        message (str): Start of the expected problem.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, missing_values)
    assert f"  - {message}" in str(error.value), str(error.value)


# ---------------------------------------------------------------------------
# infer_data_types
# ---------------------------------------------------------------------------


def test_infer_data_types_takes_repeated_missing_codes() -> None:
    """--missing-code can be given several times; without it there is none."""
    args = parse_args(["data", "-o", "t.yaml", "--missing-code", "-1", "--missing-code", "NR"])
    assert args.missing_code == ["-1", "NR"]
    assert parse_args(["data", "-o", "t.yaml"]).missing_code == []
