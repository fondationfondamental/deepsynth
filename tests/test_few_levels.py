"""Continuous columns with few distinct values: a warning and a report section, the data unchanged (fake data only)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepsynth.preprocessing import build_dataset as build_module
from deepsynth.preprocessing.build_dataset import describe_few_levels, few_level_continuous, few_levels_record
from deepsynth.preprocessing.infer_data_types import MAX_ORD_LEVELS
from deepsynth.report.generate import _few_levels_section_html
from test_column_rules import _build, _config
from test_pipeline_smoke import N_PATIENTS


def _table(levels: dict[str, int], n: int = 200) -> pd.DataFrame:
    """A made-up table: one numeric column per entry, cycling through that many integer levels.

    Args:
        levels (dict[str, int]): column -> number of distinct values.
        n (int): Number of rows.

    Returns:
        pd.DataFrame: The table.
    """
    return pd.DataFrame({col: (np.arange(n) % k).astype(float) for col, k in levels.items()})


# ---------------------------------------------------------------------------
# few_level_continuous
# ---------------------------------------------------------------------------


def test_an_item_with_5_levels_is_reported() -> None:
    """5 integer levels: reported with its count."""
    assert few_level_continuous(_table({"item": 5}), ["item"]) == {"item": 5}


def test_a_column_with_40_levels_is_not_reported() -> None:
    """40 levels: a real continuous measure, no warning."""
    assert few_level_continuous(_table({"lab": 40}), ["lab"]) == {}


def test_the_limit_is_inclusive() -> None:
    """Exactly MAX_ORD_LEVELS is reported, one more is not."""
    df = _table({"at_limit": MAX_ORD_LEVELS, "above": MAX_ORD_LEVELS + 1})
    assert few_level_continuous(df, ["at_limit", "above"]) == {"at_limit": MAX_ORD_LEVELS}


def test_missing_cells_are_not_a_level() -> None:
    """NaN cells do not count as one more value."""
    df = _table({"item": 3})
    df.loc[::5, "item"] = np.nan
    assert few_level_continuous(df, ["item"]) == {"item": 3}


def test_constant_and_empty_columns_are_not_reported() -> None:
    """One value is left to the column rules; no observed value has nothing to count."""
    df = pd.DataFrame({"flat": [4.0] * 10, "empty": [np.nan] * 10})
    assert few_level_continuous(df, ["flat", "empty"]) == {}


def test_only_the_given_columns_are_checked_in_their_order() -> None:
    """Columns outside `cols` are ignored; the result follows the order of `cols`."""
    df = _table({"b": 4, "a": 3, "other": 2})
    assert list(few_level_continuous(df, ["b", "a"])) == ["b", "a"]


def test_a_limit_below_2_is_refused() -> None:
    """max_levels < 2 cannot select anything: an error, not a silent empty result."""
    with pytest.raises(ValueError, match="at least 2"):
        few_level_continuous(_table({"item": 3}), ["item"], max_levels=1)


# ---------------------------------------------------------------------------
# Log line and metadata record
# ---------------------------------------------------------------------------


def test_the_log_shows_names_and_counts_never_a_value() -> None:
    """The log names the column and its count; no value of the column appears."""
    df = pd.DataFrame({"item": [17.0, 23.0, 31.0] * 10})
    text = describe_few_levels(few_level_continuous(df, ["item"]))
    assert "item: 3 distinct values" in text and "consider ord" in text
    assert not any(v in text for v in ("17", "23", "31"))


def test_no_log_without_a_column() -> None:
    """Nothing to report: nothing printed."""
    assert describe_few_levels({}) == ""


def test_the_record_is_a_list_of_names_and_counts() -> None:
    """The metadata.json entry: one {"column", "levels"} per column, an empty list if none."""
    assert few_levels_record({"item": 5}) == [{"column": "item", "levels": 5}]
    assert few_levels_record({}) == []


# ---------------------------------------------------------------------------
# build_dataset
# ---------------------------------------------------------------------------


def _item_column() -> dict:
    """A made-up item typed continue with 5 answers.

    Returns:
        dict: name -> (type, values as text).
    """
    return {"item_score": ("continue", [str(i % 5) for i in range(N_PATIENTS)])}


@pytest.mark.parametrize("column_rules", ["drop_dominant", "keep_dominant"])
def test_build_dataset_records_the_item(tmp_path: Path, column_rules: str,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    """With both column rules: the item is printed and recorded; the item is still trained as continuous.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        column_rules (str): preprocessing.column_rules.
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    experiment = _build(_config(tmp_path, column_rules, _item_column(), None), tmp_path / "experiment")
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    assert {"column": "item_score", "levels": 5} in meta["few_level_continuous"]
    assert "item_score" in meta["continuous_cols"]
    assert "item_score: 5 distinct values" in capsys.readouterr().out


def test_build_dataset_writes_an_empty_record_when_nothing_qualifies(tmp_path: Path) -> None:
    """The entry is always written, so the report can tell "none found" from "not checked".

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    lab = {"lab": ("continue", [f"{i * 0.37:.2f}" for i in range(N_PATIENTS)])}
    experiment = _build(_config(tmp_path, "drop_dominant", lab, None), tmp_path / "experiment")
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    assert not any(r["column"] == "lab" for r in meta["few_level_continuous"])
    assert isinstance(meta["few_level_continuous"], list)


def test_the_warning_does_not_change_the_trained_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The processed dataset and the normal-score transformers are byte for byte the same with the check
    switched off: only metadata.json gains the record.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        monkeypatch (pytest.MonkeyPatch): To switch the check off (pytest fixture).
    """
    config = _config(tmp_path, "drop_dominant", _item_column(), None)
    with_check = _build(config, tmp_path / "with")
    monkeypatch.setattr(build_module, "few_level_continuous", lambda df, cols: {})
    without_check = _build(config, tmp_path / "without")
    for name in ("dataset_csv", "quantile_transformers"):
        assert Path(getattr(with_check, name)).read_bytes() == Path(getattr(without_check, name)).read_bytes()


# ---------------------------------------------------------------------------
# Report section
# ---------------------------------------------------------------------------


def test_the_report_shows_the_table() -> None:
    """A recorded column: its name and count in a table."""
    html = _few_levels_section_html([{"column": "item_score", "levels": 5}])
    assert "Continuous columns with few distinct values" in html
    assert "<td>item_score</td>" in html and "<td class='num'>5</td>" in html


def test_the_report_says_none_for_an_empty_record() -> None:
    """Checked, nothing found: the section says so."""
    html = _few_levels_section_html([])
    assert f"No continuous column has {MAX_ORD_LEVELS} or fewer distinct values." in html
    assert "<table>" not in html


def test_the_report_leaves_the_section_out_for_older_runs() -> None:
    """No record in metadata.json (made before the check existed): no section."""
    assert _few_levels_section_html(None) == ""


def test_the_report_escapes_column_names() -> None:
    """A column name is user input: escaped in the HTML."""
    assert "a&lt;b" in _few_levels_section_html([{"column": "a<b", "levels": 3}])
