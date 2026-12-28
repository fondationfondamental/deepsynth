"""The visit filter of build_dataset: keep, for each patient, the row of the selected visit.

Patient ids and visit keys can be numbers ("1001", "1001.0" and 1001 are the same patient) or text
("P0001", "V2"). The tables are read as text; the visit table is read with its own types.
"""

from pathlib import Path

import pandas as pd
import pytest

from deepsynth.preprocessing.build_dataset import _as_key, _Keys, keep_selected_visit, load_allowed_visits

KEYS = _Keys(patient_id_prefix="usubjid", patient_id="patient_id", visit_key_prefix="visitnum",
             visit_key="visit_key", max_missing=0.95,
             missing_values={"cat": [], "ord": [], "continue": [], "heure": []})


def _allowed(tmp_path: Path, rows: list[str]) -> dict:
    """The selected visit of each patient, read from a visit table (id_visit == 2 is selected).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        rows (list[str]): Lines "usubjid,visitnum,id_visit" of the visit table.

    Returns:
        dict: Patient id -> visit key, as build_dataset gets it.
    """
    path = tmp_path / "visits.csv"
    path.write_text("usubjid,visitnum,id_visit\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return load_allowed_visits(str(path), KEYS, "id_visit", 2)


def _table(ids: list[str], visits: list[str], values: list[str]) -> pd.DataFrame:
    """A table as read_table gives it: text values, merge keys renamed.

    Args:
        ids (list[str]): Patient ids, one per row.
        visits (list[str]): Visit keys, one per row.
        values (list[str]): A data column, one per row.

    Returns:
        pd.DataFrame: The table.
    """
    return pd.DataFrame({"patient_id": ids, "visit_key": visits, "score": values})


@pytest.mark.parametrize("table_ids", [["1001", "1001", "1002", "1002"], ["1001.0", "1001.0", "1002.0", "1002.0"]])
def test_numeric_ids_keep_the_selected_visit(tmp_path: Path, table_ids: list[str]) -> None:
    """Numeric ids, written "1001" or "1001.0", match the visit table and become numbers, as before.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        table_ids (list[str]): The ids as they are written in the table.
    """
    allowed = _allowed(tmp_path, ["1001,1,1", "1001,2,2", "1002,1,1", "1002,3,2"])
    kept = keep_selected_visit(_table(table_ids, ["1", "2", "1", "3"], ["a1", "a2", "b1", "b3"]), allowed, KEYS)
    assert kept["patient_id"].tolist() == [1001, 1002]
    assert kept["score"].tolist() == ["a2", "b3"]                      # visit 2 of 1001, visit 3 of 1002
    assert "visit_key" not in kept.columns


def test_text_ids_keep_the_selected_visit(tmp_path: Path) -> None:
    """Text ids ("P0001") match the visit table as text and stay text.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    allowed = _allowed(tmp_path, ["P0001,1,1", "P0001,2,2", "P0002,1,2", "P0002,2,1"])
    kept = keep_selected_visit(_table(["P0001", "P0001", "P0002", "P0002"], ["1", "2", "1", "2"],
                                      ["a1", "a2", "b1", "b2"]), allowed, KEYS)
    assert kept["patient_id"].tolist() == ["P0001", "P0002"]
    assert kept["score"].tolist() == ["a2", "b1"]


def test_text_visit_keys_keep_the_selected_visit(tmp_path: Path) -> None:
    """Text visit keys ("V2") are compared as text.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    allowed = _allowed(tmp_path, ["1001,V1,1", "1001,V2,2"])
    kept = keep_selected_visit(_table(["1001", "1001"], ["V1", "V2"], ["a1", "a2"]), allowed, KEYS)
    assert kept["score"].tolist() == ["a2"]


def test_a_patient_missing_from_the_visit_table_is_dropped(tmp_path: Path) -> None:
    """A patient without a selected visit in the visit table has no row left.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    allowed = _allowed(tmp_path, ["1001,2,2"])
    kept = keep_selected_visit(_table(["1001", "1002"], ["2", "2"], ["a2", "b2"]), allowed, KEYS)
    assert kept["patient_id"].tolist() == [1001]


@pytest.mark.parametrize("values, expected", [
    (["1001", "1002.0", "7"], [1001, 1002, 7]),                 # all numbers: whole numbers
    (["P0001", "1002"], ["P0001", "1002"]),                     # one is text: all kept as text
    ([" 12", "13 "], [12, 13]),                                 # numbers with spaces: numbers, as before
])
def test_as_key(values: list[str], expected: list) -> None:
    """Numbers become whole numbers; as soon as one value is text, all stay text.

    Args:
        values (list[str]): Ids as read from a table.
        expected (list): What they are compared as.
    """
    assert _as_key(pd.Series(values)).tolist() == expected


def test_as_key_leaves_numbers_alone() -> None:
    """Ids that are already numbers are returned unchanged."""
    ids = pd.Series([1001, 1002])
    assert _as_key(ids) is ids
