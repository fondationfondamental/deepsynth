"""The report's MMD and Frechet distance are exactly the evaluation step's (SCIENCE_NOTES.md §18).

Both read the same CSV files: the processed dataset (with its type row) and the synthetic table.
Missing categorical values are stored as -1; both must treat them as missing, with one one-hot column.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepsynth.evaluation.fidelity import global_fidelity, load_synthetic, load_typed_real
from deepsynth.report.generate import read_report_inputs
from deepsynth.report.global_scores import _encode, compute_global_scores, evaluation_view

TYPES = {"age": "continue", "score": "continue", "sex": "cat", "site": "cat", "grade": "ord", "level": "ord"}
SETTINGS = dict(n_bins=5, max_pairs=10, max_triples=10, folds=2, decimals=4, seed=0)


def _table(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """A table in the encoded layout: continuous floats, category codes, about 30 % of -1 (missing).

    Args:
        rng (np.random.Generator): Random numbers.
        n (int): Number of rows.

    Returns:
        pd.DataFrame: The table (columns of TYPES, interleaved like a real dataset).
    """
    df = pd.DataFrame({
        "age": rng.normal(40, 10, n), "sex": rng.integers(0, 2, n), "grade": rng.integers(0, 4, n),
        "score": rng.normal(0, 1, n), "site": rng.integers(0, 5, n), "level": rng.integers(0, 3, n),
    })
    for c in ("sex", "site", "grade", "level"):
        df.loc[rng.random(n) < 0.3, c] = -1
    return df


def _files(tmp_path: Path) -> tuple[str, str]:
    """Write a processed dataset (type row first, as build_dataset does) and a synthetic table.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).

    Returns:
        tuple[str, str]: The paths of the processed and the synthetic CSV.
    """
    rng = np.random.default_rng(0)
    real, synth = _table(rng, 80), _table(rng, 80)
    real.insert(0, "patient_id", np.arange(1001, 1081))                # the id has no type
    processed, synthetic = tmp_path / "dataset.csv", tmp_path / "synthetic.csv"
    type_row = pd.DataFrame([{c: TYPES.get(c, "") for c in real.columns}])
    pd.concat([type_row, real.astype(object)]).to_csv(processed, index=False)
    synth.to_csv(synthetic, index=False)
    return str(processed), str(synthetic)


def _report_inputs(processed: str, synthetic: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """The tables and types exactly as write_report reads them (read_report_inputs), without the id.

    Args:
        processed (str): The processed dataset.
        synthetic (str): The synthetic table.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]: Real, synthetic, column types.
    """
    real, synth, types = read_report_inputs(processed, synthetic, "patient_id")
    columns = list(types)
    return real[columns].reset_index(drop=True), synth[columns], types


def test_the_report_gives_exactly_the_evaluation_numbers(tmp_path: Path) -> None:
    """MMD and Frechet of the report's "all rows" column == the evaluation step's, digit for digit.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    processed, synthetic = _files(tmp_path)
    real, continuous, ordinal, nominal = load_typed_real(processed)                    # the evaluation step
    synth = load_synthetic(synthetic, real.columns.tolist(), categorical_cols=ordinal + nominal)
    evaluation = global_fidelity(real, synth, continuous, ordinal + nominal)

    report = compute_global_scores(*_report_inputs(processed, synthetic), **SETTINGS)["full"]
    assert report["mmd"] == evaluation["mmd2_rbf"]
    assert report["frechet"] == evaluation["frechet_distance"]


def test_missing_has_one_one_hot_column(tmp_path: Path) -> None:
    """Each categorical column gets one column per category plus one for missing, never two for missing.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    real, synth, types = _report_inputs(*_files(tmp_path))
    a, b, continuous, categorical = evaluation_view(real, synth, types)
    xa, _ = _encode(a, b, continuous, categorical)
    categories = {c: len(set(real[c][real[c] != -1]) | set(synth[c][synth[c] != -1])) for c in categorical}
    assert xa.shape[1] == len(continuous) + sum(n + 1 for n in categories.values())


def test_the_column_order_is_the_evaluation_order() -> None:
    """Continuous, then ordinal, then categorical columns, each in table order (as load_typed_real lists them)."""
    df = _table(np.random.default_rng(1), 10)
    _, _, continuous, categorical = evaluation_view(df, df, TYPES)
    assert continuous == ["age", "score"] and categorical == ["grade", "level", "sex", "site"]


def test_the_tables_given_are_not_changed() -> None:
    """Preparing the tables works on copies: the -1 codes of the caller's tables stay."""
    df = _table(np.random.default_rng(2), 20)
    before = df.copy()
    evaluation_view(df, df, TYPES)
    pd.testing.assert_frame_equal(df, before)


def test_an_unknown_column_type_is_refused(tmp_path: Path) -> None:
    """A column without the type continue, ord or cat stops the scores with a clear error.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    real, synth, types = _report_inputs(*_files(tmp_path))
    with pytest.raises(ValueError, match="'continue', 'ord' or 'cat'"):
        compute_global_scores(real, synth, {**types, "age": "heure"}, **SETTINGS)
