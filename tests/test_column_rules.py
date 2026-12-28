"""Which columns are trained and what the output contains (preprocessing.column_rules), on fake data only."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from deepsynth.config import load_config
from deepsynth.evaluation.fidelity import load_typed_real
from deepsynth.evaluation.tails import check_same_patients
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import build_dataset, load_raw_continuous
from deepsynth.preprocessing.column_rules import (SINGLE_VALUE, TOO_FEW_OBSERVED, TRAINED, add_observed_helpers,
                                                  check_conditioning, describe_decisions, judge_column,
                                                  judge_columns)
from deepsynth.preprocessing.decode_dataset import write_back
from test_pipeline_smoke import FIXTURE, N_PATIENTS, ROOT, _fake_columns, _tiny_config, _write_csv

CODES = {"cat": [-1], "ord": [-1], "continue": [], "heure": []}


def _judge(values: list, column_type: str, max_missing: float = 0.95, min_observed: int | None = None):
    """The decision for one made-up column.

    Args:
        values (list): Its cells.
        column_type (str): Its type.
        max_missing (float): preprocessing.max_missing.
        min_observed (int | None): preprocessing.min_observed.

    Returns:
        ColumnDecision: The decision.
    """
    return judge_column(pd.Series(values, dtype=object), "x", column_type, CODES, max_missing, min_observed)


# ---------------------------------------------------------------------------
# The three rules, for each type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("column_type, one_value", [("cat", "a"), ("ord", "2"), ("continue", 3.5),
                                                    ("heure", "08:30")])
def test_one_single_value_is_written_back(column_type: str, one_value: object) -> None:
    """One observed value (empty cells around it): single_value, with that value and its count.

    Args:
        column_type (str): The column type.
        one_value (object): The single value.
    """
    d = _judge([one_value] * 8 + [np.nan, ""], column_type)
    assert (d.rule, d.observed, d.patients) == (SINGLE_VALUE, 8, 10)
    assert d.value == (3.5 if column_type == "continue" else str(one_value))


@pytest.mark.parametrize("column_type, values", [("cat", ["a"] * 99 + ["b"]), ("ord", ["1"] * 99 + ["2"]),
                                                 ("continue", [0.0] * 99 + [1.0]),
                                                 ("heure", ["08:30"] * 99 + ["09:00"])])
def test_a_column_at_99_percent_one_value_is_trained(column_type: str, values: list) -> None:
    """Two values, even 99 % / 1 %: trained.

    Args:
        column_type (str): The column type.
        values (list): Its cells.
    """
    assert _judge(values, column_type).rule == TRAINED


def test_too_many_missing_cells_is_too_few_observed() -> None:
    """97 % missing with max_missing 0.95: left out; a missing code counts as missing."""
    assert _judge(["a", "b", "c"] + [np.nan] * 97, "cat").rule == TOO_FEW_OBSERVED
    assert _judge(["a", "b", "c"] + ["-1"] * 97, "cat").rule == TOO_FEW_OBSERVED


def test_min_observed_counts_patients_not_shares() -> None:
    """3 observed: kept without a minimum, left out with min_observed 5; exactly the minimum is enough."""
    values = ["a", "b", "c", np.nan]
    assert _judge(values, "cat", max_missing=0.5).rule == TRAINED
    assert _judge(values, "cat", max_missing=0.5, min_observed=5).rule == TOO_FEW_OBSERVED
    assert _judge(values, "cat", max_missing=0.5, min_observed=3).rule == TRAINED


def test_a_column_without_any_value_is_too_few_observed() -> None:
    """Only empty cells: left out, even with max_missing 1."""
    assert _judge([np.nan, ""], "cat", max_missing=1.0).rule == TOO_FEW_OBSERVED


def test_values_are_told_apart_as_the_encoders_do() -> None:
    """ord: "1" and "1.0" are one number (one level). cat: they are two texts (two categories)."""
    assert _judge(["1", "1.0", "1"], "ord").rule == SINGLE_VALUE
    assert _judge(["1", "1.0", "1"], "cat").rule == TRAINED


def test_a_helper_is_added_only_for_a_written_back_column_with_missing_cells() -> None:
    """Constant with empty cells: a yes/no helper; constant and full, or trained: none."""
    df = pd.DataFrame({"part": ["a", np.nan, "a"], "full": ["a", "a", "a"], "mixed": ["a", "b", np.nan]})
    decisions = judge_columns(df, {"part": "cat", "full": "cat", "mixed": "cat"}, CODES, 0.95, None)
    assert add_observed_helpers(df, decisions, CODES) == ["part__observed"]
    assert df["part__observed"].tolist() == ["yes", "no", "yes"]


def test_a_column_name_ending_with_the_helper_suffix_is_refused() -> None:
    """The suffix is reserved for the helpers."""
    with pytest.raises(ValueError, match="reserved"):
        judge_columns(pd.DataFrame({"a__observed": ["x", "y"]}), {"a__observed": "cat"}, CODES, 0.95, None)


def test_a_conditioning_column_must_be_trained() -> None:
    """A conditioning column with a single value stops the run, with its rule and count."""
    decisions = judge_columns(pd.DataFrame({"sex": ["F"] * 4}), {"sex": "cat"}, CODES, 0.95, None)
    with pytest.raises(ValueError, match=r"sex \(single_value, 4 observed\)"):
        check_conditioning(decisions, ["sex"])


def test_the_log_gives_names_rules_and_counts_never_a_value() -> None:
    """The constant value 7.25 is not printed; its name, rule and count are."""
    df = pd.DataFrame({"const": [7.25] * 4, "ok": [1.0, 2.0, 3.0, 4.0]})
    text = describe_decisions(judge_columns(df, {"const": "continue", "ok": "continue"}, CODES, 0.95, None))
    assert "const (continue): single_value, 4 of 4 observed" in text and "7.25" not in text


# ---------------------------------------------------------------------------
# The written-back output
# ---------------------------------------------------------------------------


def test_write_back_fills_the_value_and_removes_the_helpers() -> None:
    """Full: the value on every row. With a helper: the value where it says yes, empty elsewhere. No helper
    column in the output; with drop_dominant (no "written_back") nothing changes."""
    meta = {"written_back": {"full": {"type": "continue", "value": 2.5, "helper": None},
                             "part": {"type": "cat", "value": "a", "helper": "part__observed"}}}
    out = write_back({"age": [1, 2, 3], "part__observed": ["yes", "no", "yes"]}, meta, 3)
    assert list(out) == ["age", "full", "part"]
    assert list(out["full"]) == [2.5] * 3 and list(out["part"]) == ["a", None, "a"]
    assert write_back({"age": [1, 2]}, {}, 2) == {"age": [1, 2]}


# ---------------------------------------------------------------------------
# build_dataset on a fake file
# ---------------------------------------------------------------------------


def _extra_columns() -> dict:
    """Made-up columns, one per case: constant and full, constant with empty cells, 99 % one value, 3 observed.

    Returns:
        dict: name -> (type, values as text).
    """
    n = N_PATIENTS
    part = np.where(np.arange(n) % 4 == 0, "", "u")
    sparse = np.full(n, "", dtype=object)
    sparse[:3] = ["1.5", "2.5", "3.5"]
    almost = np.full(n, "k", dtype=object)
    almost[0] = "m"
    return {"flat_value": ("continue", np.full(n, "4.0")), "flat_answer": ("cat", part),
            "almost_one": ("cat", almost), "sparse_lab": ("continue", sparse)}


def _config(tmp_path: Path, column_rules: str, extra: dict, min_observed: int | None = 10) -> str:
    """The tiny config on the smoke test's fake CSV plus `extra` columns.

    Args:
        tmp_path (Path): Where to write the input and the config.
        column_rules (str): preprocessing.column_rules.
        extra (dict): Columns to add (name -> (type, values)).
        min_observed (int | None): preprocessing.min_observed.

    Returns:
        str: The config path.
    """
    columns = {**_fake_columns(N_PATIENTS, seed=0), **extra}
    _write_csv(tmp_path / "patients.csv", columns)
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, {"mode": "single", "csv": str(tmp_path / "patients.csv")})
    cfg = yaml.safe_load(config.read_text())
    cfg["preprocessing"].update({"column_rules": column_rules, "min_observed": min_observed})
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(config)


def _build(config: str, folder: Path) -> Experiment:
    """Run build_dataset.

    Args:
        config (str): The config path.
        folder (Path): The experiment folder to create.

    Returns:
        Experiment: The experiment.
    """
    experiment = Experiment(folder)
    experiment.create()
    build_dataset(load_config(config), experiment)
    return experiment


def test_keep_dominant_writes_the_right_columns(tmp_path: Path) -> None:
    """Constant columns and the 3-observed column are not trained; the 99 % column and the helper are; the
    metadata says what to write back and what was left out; evaluate_tails reads the same continuous columns.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    config = _config(tmp_path, "keep_dominant", _extra_columns())
    experiment = _build(config, tmp_path / "experiment")
    columns = set(pd.read_csv(experiment.dataset_csv, nrows=0).columns)
    assert {"almost_one", "flat_answer__observed"} <= columns
    assert not columns & {"flat_value", "flat_answer", "sparse_lab"}
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    assert meta["written_back"] == {"flat_value": {"type": "continue", "value": 4.0, "helper": None},
                                    "flat_answer": {"type": "cat", "value": "u", "helper": "flat_answer__observed"}}
    assert {r["column"]: r["rule"] for r in meta["not_learned"]} == {
        "flat_value": SINGLE_VALUE, "flat_answer": SINGLE_VALUE, "sparse_lab": TOO_FEW_OBSERVED}
    cfg = load_config(config)
    check_same_patients(load_raw_continuous(cfg), experiment.dataset_csv, meta["continuous_cols"],
                        cfg.input.patient_id_name)


def test_drop_dominant_keeps_todays_rules(tmp_path: Path) -> None:
    """drop_dominant: the 99 % cat column is dropped, the constant continuous column is trained, no helper and
    no record of the new rules.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment = _build(_config(tmp_path, "drop_dominant", _extra_columns(), None), tmp_path / "experiment")
    columns = set(pd.read_csv(experiment.dataset_csv, nrows=0).columns)
    assert "almost_one" not in columns and "flat_value" in columns
    assert not any(c.endswith("__observed") for c in columns)
    assert "written_back" not in json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))


def test_a_constant_column_without_missing_cells_does_not_change_the_trained_data(tmp_path: Path) -> None:
    """keep_dominant: the processed dataset is byte for byte the same with or without a constant full column,
    so the main scores cannot change.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    without = _build(_config(tmp_path / "a", "keep_dominant", {}), tmp_path / "a" / "experiment")
    flat = {"flat_value": _extra_columns()["flat_value"]}
    with_flat = _build(_config(tmp_path / "b", "keep_dominant", flat), tmp_path / "b" / "experiment")
    assert Path(without.dataset_csv).read_bytes() == Path(with_flat.dataset_csv).read_bytes()


def test_the_scores_leave_the_helpers_out(tmp_path: Path) -> None:
    """load_typed_real (used by every score) never returns a helper column.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment = _build(_config(tmp_path, "keep_dominant", _extra_columns()), tmp_path / "experiment")
    data, continuous, ordinal, nominal = load_typed_real(experiment.dataset_csv)
    assert "flat_answer__observed" not in set(data.columns) | set(nominal)


def test_a_column_full_before_the_join_but_empty_after_it_is_left_out(tmp_path: Path) -> None:
    """Tables mode: a column filled at visit 1 only is half empty in its table (kept table by table by
    drop_dominant) but empty at the selected visit 2: keep_dominant leaves it out.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    tables = tmp_path / "tables"
    tables.mkdir()
    n = N_PATIENTS
    ids = [f"P{i:04d}" for i in range(n)]
    visit = ["1"] * n + ["2"] * n
    _write_csv(tables / "visits.csv", {"usubjid": ("", ids + ids), "visitnum": ("", visit), "id_visit": ("", visit)},
               with_types=False)
    fake = _fake_columns(n, seed=0)
    columns = {"usubjid": ("", ids + ids), "visitnum": ("", visit)}
    columns.update({c: (fake[c][0], list(fake[c][1]) * 2) for c in ("sex", "arm", "age", "bmi")})
    columns["early_score"] = ("continue", [str(i % 7) for i in range(n)] + [""] * n)
    _write_csv(tables / "patients.csv", columns)
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, {"mode": "tables", "dir": str(tables)})
    cfg = yaml.safe_load(config.read_text())
    cfg["preprocessing"].update({"column_rules": "keep_dominant", "min_observed": None})
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    experiment = _build(str(config), tmp_path / "experiment")
    assert "early_score" not in pd.read_csv(experiment.dataset_csv, nrows=0).columns
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    assert {"column": "early_score", "type": "continue", "rule": TOO_FEW_OBSERVED, "observed": 0,
            "patients": n} in meta["not_learned"]


def test_a_conditioning_column_with_one_value_stops_build_dataset(tmp_path: Path) -> None:
    """sex (a conditioning column of the fixture) with a single value: a clear error.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    config = _config(tmp_path, "keep_dominant", {"sex": ("cat", np.full(N_PATIENTS, "F"))})
    with pytest.raises(ValueError, match="conditioning.columns"):
        _build(config, tmp_path / "experiment")


@pytest.mark.slow
def test_the_whole_pipeline_writes_the_constant_columns_back(tmp_path: Path) -> None:
    """keep_dominant through all the steps: the final table has the constant columns back (empty where the
    helper says so), no helper and no left-out column; the report lists the columns not learned.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture); the experiment folder is created in it.
    """
    config = _config(tmp_path, "keep_dominant", _extra_columns())
    done = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--config", config],
                          cwd=tmp_path, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, f"the pipeline failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    exp = next((tmp_path / "experiments").iterdir())
    decoded = pd.read_csv(exp / "diffusion" / "synthetic_data_decoded.csv", low_memory=False)
    assert (decoded["flat_value"] == 4.0).all()
    assert set(decoded["flat_answer"].dropna()) == {"u"} and decoded["flat_answer"].notna().any()
    assert "almost_one" in decoded.columns and "sparse_lab" not in decoded.columns
    assert not any(c.endswith("__observed") for c in decoded.columns)
    report = (exp / "diffusion" / "report.html").read_text(encoding="utf-8")
    assert "Columns not learned by the model" in report and "sparse_lab" in report


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key, value, message", [
    ("column_rules", "v2", "preprocessing.column_rules: must be one of"),
    ("min_observed", 0, "preprocessing.min_observed: expected an integer >= 1"),
    ("min_observed", True, "preprocessing.min_observed: expected an integer >= 1"),
    ("min_observed", "10", "preprocessing.min_observed: expected an integer >= 1"),
])
def test_invalid_settings_are_refused(key: str, value: object, message: str, tmp_path: Path) -> None:
    """An unknown rule set, a minimum below 1, true/false or text.

    Args:
        key (str): The preprocessing key.
        value (object): The invalid value.
        message (str): Start of the expected problem.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    cfg["preprocessing"][key] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(SystemExit) as error:
        load_config(str(path))
    assert f"  - {message}" in str(error.value), str(error.value)


def test_min_observed_must_be_written(tmp_path: Path) -> None:
    """The key is required (null for no minimum).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    del cfg["preprocessing"]["min_observed"]
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(SystemExit, match="preprocessing.min_observed: required"):
        load_config(str(path))
