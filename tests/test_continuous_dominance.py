"""Continuous columns where one value dominates (preprocessing.continuous_dominance), on fake data only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepsynth.config import load_config
from deepsynth.evaluation.tails import check_same_patients
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import (build_dataset, continuous_to_numeric, dominant_continuous,
                                                   load_raw_continuous, select_continuous)
from test_pipeline_smoke import N_PATIENTS, _fake_columns, _tiny_config, _write_csv


def _raw_table() -> pd.DataFrame:
    """Fake continuous columns: 99 % one value, 50/50, all missing, ordinary, and 99 % of -1.

    Returns:
        pd.DataFrame: 200 rows, as numbers.
    """
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "almost_constant": np.r_[np.full(198, 0.42), [0.3, 0.5]],
        "half_half": np.repeat([1.0, 2.0], 100),
        "all_missing": np.full(200, np.nan),
        "ordinary": rng.normal(40, 12, 200),
        "mostly_missing_code": np.r_[np.full(198, -1.0), rng.normal(size=2)],
    })


def _table() -> pd.DataFrame:
    """The fake columns read with -1 as the missing code of continuous columns (input.missing_values).

    Returns:
        pd.DataFrame: 200 rows, -1 turned into NaN.
    """
    table = _raw_table()
    continuous_to_numeric(table, list(table.columns), {"continue": [-1]})
    return table


def test_a_column_with_one_value_above_the_threshold_is_dominated() -> None:
    """99 % one value: dominated with its share; 50/50 and an ordinary column are not."""
    assert dominant_continuous(_table(), list(_table().columns), 0.98) == {"almost_constant": pytest.approx(0.99)}


def test_the_threshold_is_strict() -> None:
    """A share equal to the threshold is not above it: kept, as by the cat/ord filter."""
    assert dominant_continuous(_table(), ["half_half"], 0.5) == {}
    assert dominant_continuous(_table(), ["half_half"], 0.49) == {"half_half": 0.5}


def test_missing_and_the_missing_code_are_not_values() -> None:
    """No observed value: not dominated. -1 is the missing code: the 2 other values decide (50/50)."""
    assert dominant_continuous(_table(), ["all_missing", "mostly_missing_code"], 0.98) == {}


def test_without_the_code_minus_one_is_a_value() -> None:
    """-1 not listed in input.missing_values: it is a measurement, 99 % of the column, so dominated."""
    table = _raw_table()
    continuous_to_numeric(table, ["mostly_missing_code"], {"continue": []})
    assert dominant_continuous(table, ["mostly_missing_code"], 0.98) == {"mostly_missing_code": pytest.approx(0.99)}


def test_keep_keeps_every_column_and_drop_leaves_out_the_dominated_ones() -> None:
    """keep: the columns unchanged (the behaviour before the setting). drop: without the dominated column."""
    cols = list(_table().columns)
    assert select_continuous(_table(), cols, "keep", 0.98) == cols
    assert select_continuous(_table(), cols, "drop", 0.98) == [c for c in cols if c != "almost_constant"]


@pytest.mark.parametrize("setting, action", [("drop", "dropped"), ("keep", "kept")])
def test_the_printout_gives_names_and_shares_never_the_value(setting: str, action: str,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    """The dominated column is printed with its share and what was done; its dominant value is not.

    Args:
        setting (str): preprocessing.continuous_dominance.
        action (str): The word printed for it.
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    select_continuous(_table(), list(_table().columns), setting, 0.98, verbose=True)
    printed = capsys.readouterr().out
    assert "almost_constant (99.0%)" in printed and action in printed and "0.42" not in printed


def test_nothing_is_printed_without_a_dominated_column(capsys: pytest.CaptureFixture[str]) -> None:
    """No dominated column: no line.

    Args:
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    select_continuous(_table(), ["ordinary"], "drop", 0.98, verbose=True)
    assert capsys.readouterr().out == ""


def _config(tmp_path: Path, setting: str) -> str:
    """The tiny config on the smoke test's fake single CSV plus a continuous column at 99 % one value.

    Args:
        tmp_path (Path): Where to write the input and the config.
        setting (str): preprocessing.continuous_dominance.

    Returns:
        str: The config path.
    """
    columns = _fake_columns(N_PATIENTS, seed=0)
    columns["eq_index"] = ("continue", np.r_[np.full(N_PATIENTS - 1, "0.8"), ["0.6"]])
    _write_csv(tmp_path / "patients.csv", columns)
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, {"mode": "single", "csv": str(tmp_path / "patients.csv")})
    config.write_text(config.read_text().replace("continuous_dominance: keep", f"continuous_dominance: {setting}"))
    return str(config)


@pytest.mark.parametrize("setting, present", [("keep", True), ("drop", False)])
def test_build_dataset_drops_the_column_only_with_drop(setting: str, present: bool, tmp_path: Path) -> None:
    """The 99 % column is in the dataset and the metadata with keep, in neither with drop; the raw values read
    for the tail metrics have exactly the columns of the dataset in both cases.

    Args:
        setting (str): preprocessing.continuous_dominance.
        present (bool): Whether the column must be in the output.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = load_config(_config(tmp_path, setting))
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    build_dataset(cfg, experiment)
    columns = pd.read_csv(experiment.dataset_csv, nrows=0).columns
    continuous = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))["continuous_cols"]
    assert ("eq_index" in columns) == present and ("eq_index" in continuous) == present
    check_same_patients(load_raw_continuous(cfg), experiment.dataset_csv, continuous, cfg.input.patient_id_name)


def test_an_unknown_setting_is_refused(tmp_path: Path) -> None:
    """continuous_dominance must be keep or drop.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit, match="preprocessing.continuous_dominance"):
        load_config(_config(tmp_path, "remove"))
