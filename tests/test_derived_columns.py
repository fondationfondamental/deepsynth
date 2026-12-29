"""Tests of the totals computed after the generation (decoding.derived_columns, TEMPORARY).

deepsynth/preprocessing/derived_columns.py, its use in build_dataset and decode_dataset, its config checks and the
report section "Totals computed after generation". Made-up data only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from deepsynth.config import load_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import build_dataset, load_raw_continuous
from deepsynth.preprocessing.decode_dataset import decode_dataset
from deepsynth.preprocessing.derived_columns import (check_formula_columns, check_formulas, check_items_in_output,
                                                     derived_columns_from_config, derived_numbers, formula_columns,
                                                     item_numbers, real_numbers)
from deepsynth.report.derived_totals import DerivedTotals, compare_total, extreme_shares, load_derived_totals
from deepsynth.report.generate import _derived_totals_section_html

from test_pipeline_smoke import FIXTURE, N_PATIENTS, _fake_columns, _tiny_config, _write_csv

NO_CODES = {"cat": [], "ord": [], "continue": [], "heure": [], "columns": {}}
# total = 1 + q1 + q2 + 2 x (yes 1, no 0)
FORMULA = {"total": {"constant": 1.0, "items": {"q1": {"weight": 1.0, "values": {}},
                                                "q2": {"weight": 1.0, "values": {}},
                                                "q3": {"weight": 2.0, "values": {"yes": 1.0, "no": 0.0}}}}}
TYPES = {"total": "continue", "q1": "ord", "q2": "ord", "q3": "cat"}


def _cells(total: list, q1: list, q2: list, q3: list) -> pd.DataFrame:
    """A merged table as read: text cells.

    Args:
        total (list): The cells of the total.
        q1 (list): The cells of item q1.
        q2 (list): The cells of item q2.
        q3 (list): The cells of item q3 (yes/no).

    Returns:
        pd.DataFrame: The table.
    """
    return pd.DataFrame({"total": total, "q1": q1, "q2": q2, "q3": q3}, dtype=object)


# ---------------------------------------------------------------------------
# Reading the cells as numbers
# ---------------------------------------------------------------------------


def test_a_text_is_worth_its_value_and_a_number_is_itself() -> None:
    """Texts are compared without their spaces; empty cells are missing; other text is counted, never kept."""
    numbers, unread = item_numbers(pd.Series([" yes", "no ", "1", 2.5, "", None, "maybe"], dtype=object),
                                   {"yes": 1.0, "no": 0.0})
    assert numbers.tolist()[:4] == [1.0, 0.0, 1.0, 2.5]
    assert numbers[4:].isna().all() and unread == 1


def test_the_real_numbers_blank_the_missing_codes() -> None:
    """A missing code of the item (here 9 in q1) is missing, not 9."""
    table = _cells(["4", "6"], ["9", "2"], ["1", "1"], ["yes", "yes"])
    codes = {**NO_CODES, "columns": {"q1": [9]}}
    numbers = real_numbers(table, TYPES, FORMULA, codes)
    assert list(numbers.columns) == ["total", "q1", "q2", "q3"]
    assert pd.isna(numbers["q1"][0]) and numbers["q1"][1] == 2 and numbers["q3"].tolist() == [1.0, 1.0]


def test_a_cell_that_cannot_be_read_stops_with_counts_and_no_cell() -> None:
    """A total with text, an item text outside its values: the columns and counts, never the text."""
    table = _cells(["4", "high"], ["1", "2"], ["1", "1"], ["yes", "perhaps"])
    with pytest.raises(ValueError) as error:
        real_numbers(table, TYPES, FORMULA, NO_CODES)
    message = str(error.value)
    assert "total: 1 cells are not a number" in message
    assert "q3: 1 cells are neither a number nor a text of its values" in message
    assert "high" not in message and "perhaps" not in message


# ---------------------------------------------------------------------------
# Checks on the real data
# ---------------------------------------------------------------------------


def test_a_formula_that_holds_passes() -> None:
    """Every complete patient matches; a patient with a missing item is not checked."""
    table = _cells(["4", "6", "9"], ["1", "1", ""], ["2", "2", "1"], ["no", "yes", "yes"])
    check_formulas(real_numbers(table, TYPES, FORMULA, NO_CODES), FORMULA)


def test_a_wrong_formula_stops_with_the_share_and_no_value() -> None:
    """One of the two complete patients does not match: 50.0% of 2, no value of the data."""
    table = _cells(["4", "17"], ["1", "1"], ["2", "2"], ["no", "yes"])
    with pytest.raises(ValueError) as error:
        check_formulas(real_numbers(table, TYPES, FORMULA, NO_CODES), FORMULA)
    message = str(error.value)
    assert "total: 50.0% of the 2 patients with the total and all its items match the formula" in message
    assert "17" not in message


def test_a_formula_without_a_complete_patient_cannot_be_checked() -> None:
    """No patient has the total and all its items: stop."""
    table = _cells(["", "6"], ["1", ""], ["2", "2"], ["no", "yes"])
    with pytest.raises(ValueError, match="total: no patient has the total and all its items"):
        check_formulas(real_numbers(table, TYPES, FORMULA, NO_CODES), FORMULA)


@pytest.mark.parametrize("types, message", [
    ({"total": "continue", "q1": "ord", "q2": "ord"}, "q3: not a typed column of the input files"),
    ({**TYPES, "q2": "heure"}, "q2: typed heure"),
])
def test_a_column_that_cannot_be_summed_is_refused(types: dict, message: str) -> None:
    """An item absent from the input (or dropped for missingness), or a time of day.

    Args:
        types (dict): The types of the input.
        message (str): The expected problem.
    """
    with pytest.raises(ValueError, match=message):
        check_formula_columns(FORMULA, types)


def test_an_item_left_out_of_the_training_stops() -> None:
    """An item not in the output (neither trained nor written back) stops; all present passes."""
    check_items_in_output(FORMULA, ["q1", "q2", "q3", "other"])
    with pytest.raises(ValueError, match="items left out of the training, so absent from the synthetic data: q2"):
        check_items_in_output(FORMULA, ["q1", "q3"])


def test_each_column_is_listed_once() -> None:
    """Two totals sharing an item: each total, then its items, each column once."""
    item = {"weight": 1.0, "values": {}}
    derived = {"a": {"constant": 0.0, "items": {"x": item, "y": item}}, "b": {"constant": 0.0, "items": {"y": item}}}
    assert formula_columns(derived) == ["a", "x", "y", "b"]


# ---------------------------------------------------------------------------
# The totals of the decoded table
# ---------------------------------------------------------------------------


def test_every_synthetic_total_is_its_formula_and_a_missing_item_gives_a_missing_total() -> None:
    """The decoded items: numbers as text or floats, a text item, a missing item."""
    decoded = pd.DataFrame({"q1": ["1", 2.0, "3", None], "q2": [0.5, "1", "2", "1"], "q3": ["yes", "no", "yes", "no"]})
    numbers = derived_numbers(decoded, FORMULA)
    assert list(numbers.columns) == ["total", "q1", "q2", "q3"]
    assert numbers["total"][:3].tolist() == [1 + 1 + 0.5 + 2, 1 + 2 + 1 + 0, 1 + 3 + 2 + 2]
    assert pd.isna(numbers["total"][3])


def test_a_decoded_table_without_an_item_is_refused() -> None:
    """The decoded table does not come from the real data: stop, naming the item."""
    with pytest.raises(ValueError, match="q3: not in the decoded table"):
        derived_numbers(pd.DataFrame({"q1": [1], "q2": [1]}), FORMULA)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_with(tmp_path: Path, derived: object, conditioning: list | None = None):
    """Load the fixture config with decoding.derived_columns replaced (None removes the key).

    Args:
        tmp_path (Path): Where to write the config.
        derived (object): The value of decoding.derived_columns.
        conditioning (list | None): conditioning.columns, if given.

    Returns:
        Config: The loaded config.
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    if derived is None:
        del cfg["decoding"]["derived_columns"]
    else:
        cfg["decoding"]["derived_columns"] = derived
    if conditioning is not None:
        cfg["conditioning"]["columns"] = conditioning
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


def test_a_config_without_the_key_says_how_to_keep_its_behaviour(tmp_path: Path) -> None:
    """A config written before decoding.derived_columns existed: the message gives the line to add.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, None)
    message = str(error.value)
    assert "  - decoding.derived_columns: missing." in message
    assert "add this line under decoding:\n          derived_columns: {}" in message


TOTAL = {"constant": 0, "items": {"q1": 1, "q2": 1}}


@pytest.mark.parametrize("derived, message", [
    ([1], "decoding.derived_columns: expected the totals with their formulas"),
    ({"Total": TOTAL}, "decoding.derived_columns.Total: write the column name in lower case"),
    ({"total": 3}, "decoding.derived_columns.total: expected {constant: <number>, items:"),
    ({"total": {"items": {"q1": 1}}}, "decoding.derived_columns.total.constant: expected a number"),
    ({"total": {"constant": True, "items": {"q1": 1}}}, "decoding.derived_columns.total.constant: expected a number"),
    ({"total": {"constant": 0, "items": {}}}, "decoding.derived_columns.total.items: expected the items"),
    ({"total": {"constant": 0, "items": {"Q1": 1}}}, "decoding.derived_columns.total.items.Q1: write the column name"),
    ({"total": {"constant": 0, "items": {"q1": "one"}}}, "decoding.derived_columns.total.items.q1: expected a weight"),
    ({"total": {"constant": 0, "items": {"q1": {"weight": 1}}}},
     "decoding.derived_columns.total.items.q1.values: required with weight"),
    ({"total": {"constant": 0, "items": {"q1": {"weight": "x", "values": {"yes": 1}}}}},
     "decoding.derived_columns.total.items.q1.weight: expected a number"),
    ({"total": {"constant": 0, "items": {"q1": {"weight": 1, "values": {}}}}},
     "decoding.derived_columns.total.items.q1.values: expected the text answers"),
    ({"total": {"constant": 0, "items": {"q1": {"weight": 1, "values": {"2": 2}}}}},
     "decoding.derived_columns.total.items.q1.values: '2' is not a text answer"),
    ({"total": {"constant": 0, "items": {"q1": {"weight": 1, "values": {"yes": float("nan")}}}}},
     "decoding.derived_columns.total.items.q1.values.yes: expected a number"),
    ({"total": {"constant": 0, "items": {"q1": {"weight": 1, "values": {"yes": 1, " yes": 2}}}}},
     "decoding.derived_columns.total.items.q1.values: 'yes' and ' yes' are the same text"),
    ({"total": {"constant": 0, "items": {"q1": {"weight": 1, "values": {"yes": 1}, "wieght": 2}}}},
     "decoding.derived_columns.total.items.q1.wieght: unknown key"),
    ({"total": {"constant": 0, "items": {"total": 1, "q1": 1}}},
     "decoding.derived_columns.total: a total cannot be one of its own items"),
    ({"total": TOTAL, "grand": {"constant": 0, "items": {"total": 1}}},
     "decoding.derived_columns.total: a total cannot be an item of another total (grand)"),
])
def test_invalid_formulas_are_refused(derived: object, message: str, tmp_path: Path) -> None:
    """Every refusal of the config, each naming its key.

    Args:
        derived (object): The value of decoding.derived_columns.
        message (str): Start of the expected problem.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, derived)
    assert f"  - {message}" in str(error.value), str(error.value)


def test_a_total_cannot_be_a_conditioning_column(tmp_path: Path) -> None:
    """A total is not trained, so it cannot condition the generation.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, {"sex": TOTAL})
    assert "  - decoding.derived_columns.sex: a total cannot be a conditioning column" in str(error.value)


def test_the_formulas_are_read_as_plain_dicts(tmp_path: Path) -> None:
    """A number item gets its weight and no values; a text item its weight and values; numbers are floats.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    text_item = {"weight": 2, "values": {"yes": 1, "no": 0}}
    cfg = _load_with(tmp_path, {"total": {"constant": 1, "items": {"q1": 1, "q2": 1, "q3": text_item}}})
    assert derived_columns_from_config(cfg.decoding.derived_columns) == FORMULA


# ---------------------------------------------------------------------------
# The whole preprocessing step, decoding and the report
# ---------------------------------------------------------------------------

ITEM_MISSING = np.arange(N_PATIENTS) % 10 == 0      # the patients without q2, so without a total


def _totals_config(tmp_path: Path, derived: dict, wrong_patient: int | None = None) -> str:
    """The tiny config on the smoke test's fake CSV, plus three items and their total (1 + q1 + q2 + 2 x q3).

    Args:
        tmp_path (Path): Where to write the input and the config.
        derived (dict): decoding.derived_columns.
        wrong_patient (int | None): A patient whose total does not match the formula.

    Returns:
        str: The config path.
    """
    rng = np.random.default_rng(5)
    q1, q2 = rng.integers(0, 4, N_PATIENTS), rng.integers(0, 4, N_PATIENTS)
    q3 = rng.choice(["yes", "no"], N_PATIENTS)
    total = (1 + q1 + q2 + 2 * (q3 == "yes")).astype(float)
    q2_cells = q2.astype(str).astype(object)
    q2_cells[ITEM_MISSING] = ""
    total_cells = total.astype(str).astype(object)
    total_cells[ITEM_MISSING] = ""
    if wrong_patient is not None:
        total_cells[wrong_patient] = str(total[wrong_patient] + 1)
    columns = _fake_columns(N_PATIENTS, seed=0)
    columns.update({"q1": ("ord", q1.astype(str)), "q2": ("ord", q2_cells), "q3": ("cat", q3),
                    "total": ("continue", total_cells)})
    _write_csv(tmp_path / "patients.csv", columns)
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, {"mode": "single", "csv": str(tmp_path / "patients.csv")})
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["decoding"]["derived_columns"] = derived
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(config)


CONFIG_FORMULA = {"total": {"constant": 1, "items": {"q1": 1, "q2": 1,
                                                     "q3": {"weight": 2, "values": {"yes": 1, "no": 0}}}}}


def _build(tmp_path: Path, derived: dict, wrong_patient: int | None = None) -> Experiment:
    """Run build_dataset on the fake data with these totals.

    Args:
        tmp_path (Path): Temporary folder.
        derived (dict): decoding.derived_columns.
        wrong_patient (int | None): A patient whose total does not match the formula.

    Returns:
        Experiment: The experiment folder.
    """
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    build_dataset(load_config(_totals_config(tmp_path, derived, wrong_patient)), experiment)
    return experiment


def test_the_total_is_not_trained_and_the_real_totals_are_saved(tmp_path: Path) -> None:
    """The total is not in the processed dataset; its items are; the formula and the real totals are saved.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment = _build(tmp_path, CONFIG_FORMULA)
    data = pd.read_csv(experiment.dataset_csv)
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    assert "total" not in data.columns and {"q1", "q2", "q3"} <= set(data.columns)
    assert "total" not in meta["continuous_cols"] and meta["derived_columns"] == FORMULA
    real = pd.read_csv(experiment.derived_totals_real_csv)
    assert list(real.columns) == ["patient_id", "total", "q1", "q2", "q3"] and len(real) == N_PATIENTS
    assert real["total"].isna().tolist() == ITEM_MISSING.tolist()


def test_without_totals_nothing_is_added(tmp_path: Path) -> None:
    """derived_columns: {}: the total is trained as before, no totals file, no "derived_columns" in the metadata.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment = _build(tmp_path, {})
    meta = json.loads(Path(experiment.metadata_json).read_text(encoding="utf-8"))
    assert "total" in meta["continuous_cols"] and "derived_columns" not in meta
    assert not Path(experiment.derived_totals_real_csv).exists()


def test_a_wrong_total_in_the_real_data_stops_the_build(tmp_path: Path) -> None:
    """One patient's total is its formula + 1: stop with the share, no file of the dataset written.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(ValueError, match=r"total: 99\.3% of the 135 patients"):
        _build(tmp_path, CONFIG_FORMULA, wrong_patient=1)
    assert not Path(tmp_path / "experiment" / "processed" / "dataset.csv").exists()


def test_the_raw_values_of_the_tails_leave_the_total_out(tmp_path: Path) -> None:
    """evaluate_tails compares the trained continuous columns only: the total is not one.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    raw = load_raw_continuous(load_config(_totals_config(tmp_path, CONFIG_FORMULA)))
    assert "total" not in raw.columns and "age" in raw.columns


def test_decoding_computes_the_totals_and_the_report_compares_them(tmp_path: Path) -> None:
    """Decoding the processed dataset: each total equals its formula of the decoded items (missing where q2 is),
    the totals file holds the same numbers, and the report section reads them.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment = _build(tmp_path, CONFIG_FORMULA)
    decoded_csv, numbers_csv = tmp_path / "decoded.csv", tmp_path / "numbers.csv"
    decode_dataset(input_csv=experiment.dataset_csv, output_csv=str(decoded_csv),
                   metadata_json=experiment.metadata_json, quantile_transformers_pkl=experiment.quantile_transformers,
                   derived_totals_csv=str(numbers_csv))
    decoded = pd.read_csv(decoded_csv)
    expected = 1 + decoded["q1"] + decoded["q2"] + 2 * (decoded["q3"] == "yes")
    assert np.allclose(decoded["total"], expected, equal_nan=True)
    assert decoded["total"].isna().tolist() == ITEM_MISSING.tolist()
    numbers = pd.read_csv(numbers_csv)
    assert np.allclose(numbers["total"], decoded["total"], equal_nan=True)
    totals = DerivedTotals(pd.read_csv(experiment.derived_totals_real_csv), numbers, FORMULA)
    metrics = compare_total(totals, "total")
    assert metrics["real"]["missing"] == pytest.approx(ITEM_MISSING.mean())
    assert [i["item"] for i in metrics["items"]] == ["q1", "q2", "q3"]
    assert all(i["difference"] == pytest.approx(0) for i in metrics["items"])   # decoded from the real data
    html = _derived_totals_section_html(totals, {"original": "#000000", "synthetic": "#3366cc"}, 10, 10, "sans-serif")
    assert 'id="derived-totals"' in html and "<h3>total</h3>" in html


# ---------------------------------------------------------------------------
# The report metrics
# ---------------------------------------------------------------------------


def test_the_extremes_are_counted_beyond_the_real_percentiles() -> None:
    """Real 0..99: the 1st percentile is 0.99, so 1% of the real values are below it; a synthetic set that piles up
    at the ends has more patients beyond each threshold."""
    real = pd.Series(np.arange(100, dtype=float))
    synthetic = pd.Series([-5.0] * 10 + [50.0] * 80 + [200.0] * 10)
    rows = {(r["side"], r["percentile"]): r for r in extreme_shares(real, synthetic)}
    assert rows[("below", 1)]["real"] == pytest.approx(0.01) and rows[("below", 1)]["synthetic"] == pytest.approx(0.1)
    assert rows[("above", 99)]["real"] == pytest.approx(0.01) and rows[("above", 99)]["synthetic"] == pytest.approx(0.1)


def test_the_totals_are_loaded_only_when_the_experiment_has_some(tmp_path: Path) -> None:
    """No "derived_columns" in the metadata: None (no section); with it but no file: an error naming the step.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    real, synthetic = tmp_path / "real.csv", tmp_path / "synthetic.csv"
    assert load_derived_totals({}, str(real), str(synthetic)) is None
    with pytest.raises(FileNotFoundError, match="written by the step build_dataset"):
        load_derived_totals({"derived_columns": FORMULA}, str(real), str(synthetic))
    pd.DataFrame({"total": [1.0]}).to_csv(real, index=False)
    pd.DataFrame({"total": [2.0]}).to_csv(synthetic, index=False)
    loaded = load_derived_totals({"derived_columns": FORMULA}, str(real), str(synthetic))
    assert loaded.formulas == FORMULA and loaded.synthetic["total"].tolist() == [2.0]
