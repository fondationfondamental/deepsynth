"""What does each input column look like, and does its declared type fit? (column names and counts only)

A diagnostic, not a pipeline step: it trains nothing and changes no file of the experiment. It reads the input
as build_dataset reads it (same visit filter, join and missing codes) and writes one text file,
diagnostics/column_structure.log. Per typed column:

    type       the declared type (cat, ord, continue, heure)
    used       yes if the experiment trained on this column
    observed   patients with a value
    missing    share of patients without one
    distinct   number of distinct observed values
    per value  observed / distinct: 1 = nearly every patient has their own value, 100 = a few repeated levels
    numbers    whole, decimal, or text (at least one cell that is not a number)
    top        share of the observed patients who have the most frequent value
    lowest     share of the observed patients at the lowest value (numbers only)
    highest    share of the observed patients at the highest value (numbers only)
    check      why the declared type may not fit (empty: nothing to check)

A second table lists the continue and ord columns that mix numbers and text cells: how many cells are text, and
their shapes, where every number is written N and every word is written word (">300" and ">52" are both ">N",
"not known" is "word word"). The shape tells whether such a cell is an answer that was not collected or a value
beyond a limit, which matters: build_dataset reads it as missing in a continue column, and in an ord column a single
one makes it sort all the levels as text ("10" before "2").

The check also names a lowest or highest value that is isolated: further from its neighbour than the range of all the
other values. It is often a code such as "unknown" that is read as a number (then add it to input.missing_values),
sometimes a true extreme.

The last lines name the columns of the input files that are not read (no type, or ignore), such as the items of a
score: only the first row of each file, the column names, is read for this.

No cell value and no patient id is printed or saved. The checks are suggestions made from counts: only somebody
who knows what a column means can say whether its levels have an order.

    python -m deepsynth.analysis.column_structure --config <run config> --experiment experiments/<folder>
"""

import json
import os
import re
from glob import glob

import numpy as np
import pandas as pd

from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.build_dataset import _detect_encoding, _detect_separator, input_settings, read_input
from deepsynth.preprocessing.data_types_file import VALID_TYPES
from deepsynth.preprocessing.infer_data_types import MAX_CATEGORIES, MAX_ORD_LEVELS
from deepsynth.preprocessing.missing_values import (MissingCode, MissingValues, codes_for, missing_mask,
                                                    missing_values_from_config)

LOG_NAME = "column_structure.log"
MAX_SHAPES = 6                                         # shapes listed per column, the most frequent first
WHOLE, DECIMAL, TEXT = "whole", "decimal", "text"      # the kinds of cells


def type_check(column_type: str, kind: str, distinct: int, not_numbers: int, cells: int) -> str:
    """Why the declared type of a column may not fit its values.

    Args:
        column_type (str): The declared type: cat, ord, continue or heure.
        kind (str): WHOLE, DECIMAL or TEXT.
        distinct (int): The number of distinct observed values (of the numbers only, for a continue column).
        not_numbers (int): The observed cells that are not numbers (after removing a leading "<").
        cells (int): The observed cells, numbers and text.

    Returns:
        str: The remark ("" if there is nothing to check).
    """
    remarks = []
    if distinct == 0:
        return "no usable value"
    if distinct == 1:
        return "one single value"
    if column_type == "continue":
        if not_numbers:
            remarks.append(f"{not_numbers} cells are not numbers: read as missing")
        if distinct == 2:
            remarks.append("two values: cat?")
        elif distinct <= MAX_ORD_LEVELS:
            remarks.append(f"only {distinct} levels: ord?")
    elif column_type == "ord":
        if kind == TEXT and not_numbers < cells:
            remarks.append(f"{not_numbers} text cells: all the levels are sorted as text, 10 before 2")
        elif kind == TEXT:
            remarks.append("levels are text: is their order the right one?")
        if distinct > MAX_ORD_LEVELS:
            remarks.append(f"{distinct} levels: continue?")
    elif column_type == "cat":
        if distinct > MAX_CATEGORIES:
            remarks.append(f"{distinct} categories: too many?")
        elif kind != TEXT and distinct > 2:
            remarks.append(f"{distinct} number codes: ord if they have an order")
    return "; ".join(remarks)


def isolated_ends(numbers: pd.Series) -> list[str]:
    """Which end values are further from their neighbour than the range of all the other values.

    Args:
        numbers (pd.Series): The observed numbers of a column.

    Returns:
        list[str]: One remark per isolated end, with its number of patients (never the value).
    """
    levels = np.sort(numbers.unique())
    if len(levels) < 4:                     # too few levels to speak of a range of the others
        return []
    remarks = []
    if levels[1] - levels[0] > levels[-1] - levels[1]:
        remarks.append(f"lowest value isolated ({int((numbers == levels[0]).sum())} patients): special code?")
    if levels[-1] - levels[-2] > levels[-2] - levels[0]:
        remarks.append(f"highest value isolated ({int((numbers == levels[-1]).sum())} patients): special code?")
    return remarks


def describe_column(values: pd.Series, column_type: str, codes: tuple[MissingCode, ...]) -> dict[str, object]:
    """The counts of one column.

    Args:
        values (pd.Series): The raw cells of the column.
        column_type (str): Its declared type.
        codes (tuple[MissingCode, ...]): The missing codes of the column (input.missing_values).

    Returns:
        dict[str, object]: type, observed, missing, distinct, per_value, numbers, top, lowest, highest, check.
            A share is None if no patient has a value (lowest, highest: also for text).
    """
    present = values[~missing_mask(values, codes)].astype(str).str.strip()
    numbers = pd.to_numeric(present.str.replace("<", "", regex=False), errors="coerce")
    not_numbers = int(numbers.isna().sum())
    if column_type == "continue":                       # what build_dataset keeps: the numbers
        used, kind_of = numbers.dropna(), numbers.dropna()
    else:
        used = present if not_numbers else numbers      # "1" and "1.0" are one level
        kind_of = numbers
    if len(kind_of) and kind_of.notna().all():
        kind = WHOLE if bool((kind_of % 1 == 0).all()) else DECIMAL
    else:
        kind = TEXT
    counts = used.value_counts()
    observed, distinct = len(used), len(counts)
    is_number = observed > 0 and kind != TEXT
    remarks = [type_check(column_type, kind, distinct, not_numbers, len(present)), *isolated_ends(numbers.dropna())]
    return {
        "type": column_type, "observed": observed, "missing": 1 - observed / len(values) if len(values) else None,
        "distinct": distinct, "per_value": observed / distinct if distinct else None, "numbers": kind,
        "top": float(counts.iloc[0] / observed) if observed else None,
        "lowest": float(np.mean(used == used.min())) if is_number else None,
        "highest": float(np.mean(used == used.max())) if is_number else None,
        "check": "; ".join(remark for remark in remarks if remark),
    }


def cell_shape(cell: str) -> str:
    """The shape of a text cell: every number becomes N, every word becomes word, the signs stay.

    Args:
        cell (str): The cell.

    Returns:
        str: E.g. ">N" for ">300", "word word" for "not known", at most 30 characters.
    """
    shape = re.sub(r"[^\W\d_]+", "\0", cell)                    # \0 marks a word until the numbers are replaced
    return re.sub(r"\d+(?:[.,]\d+)?", "N", shape).replace("\0", "word")[:30]


def text_cells_table(table: pd.DataFrame, types: dict[str, str],
                     missing_values: MissingValues) -> pd.DataFrame:
    """The continue and ord columns that hold both numbers and text cells.

    Args:
        table (pd.DataFrame): The merged input table, raw cells.
        types (dict[str, str]): column -> declared type.
        missing_values (MissingValues): input.missing_values.

    Returns:
        pd.DataFrame: type, numbers, text (cells), share (text among the observed cells), different (distinct text
            cells) and shapes (with their number of cells), one row per column.
    """
    rows = {}
    for column, column_type in types.items():
        if column_type not in ("continue", "ord"):
            continue
        values = table[column]
        present = values[~missing_mask(values, codes_for(missing_values, column_type, column))].astype(str).str.strip()
        is_text = pd.to_numeric(present.str.replace("<", "", regex=False), errors="coerce").isna()
        text = present[is_text]
        if len(text) == 0 or len(text) == len(present):
            continue
        shapes = text.map(cell_shape).value_counts()
        shown = ", ".join(f"{shape} ({n})" for shape, n in shapes.iloc[:MAX_SHAPES].items())
        rows[column] = {"type": column_type, "numbers": int((~is_text).sum()), "text": len(text),
                        "share": f"{100 * is_text.mean():.1f}%", "different": int(text.nunique()),
                        "shapes": shown + (", ..." if len(shapes) > MAX_SHAPES else "")}
    return pd.DataFrame.from_dict(rows, orient="index")


def structure_table(table: pd.DataFrame, types: dict[str, str], missing_values: MissingValues,
                    trained: set[str]) -> pd.DataFrame:
    """The counts of every typed column.

    Args:
        table (pd.DataFrame): The merged input table, raw cells.
        types (dict[str, str]): column -> declared type.
        missing_values (MissingValues): input.missing_values.
        trained (set[str]): The columns the experiment trained on.

    Returns:
        pd.DataFrame: One row per column (index: its name), grouped by type.
    """
    rows = {}
    for column in sorted(types, key=lambda c: VALID_TYPES.index(types[c])):
        row = describe_column(table[column], types[column], codes_for(missing_values, types[column], column))
        rows[column] = {"used": "yes" if column in trained else "no", **row}
    return pd.DataFrame.from_dict(rows, orient="index")


def format_structure(rows: pd.DataFrame, text_cells: pd.DataFrame, n_patients: int) -> str:
    """The text of the log file.

    Args:
        rows (pd.DataFrame): See structure_table.
        text_cells (pd.DataFrame): See text_cells_table (may be empty).
        n_patients (int): The number of patients of the table.

    Returns:
        str: The summary, then the two tables.
    """
    def percent(x: float | None) -> str:
        """A share as a percentage ("-" if there is none)."""
        return "-" if pd.isna(x) else f"{100 * x:.1f}%"

    order = ["type", "used", "observed", "missing", "distinct", "per_value", "numbers", "top", "lowest", "highest",
             "check"]
    shown = rows[order].copy()
    for column in ("missing", "top", "lowest", "highest"):
        shown[column] = [percent(x) for x in rows[column]]
    shown["per_value"] = ["-" if pd.isna(x) else f"{x:.1f}" for x in rows["per_value"]]
    width = max((len(c) for c in rows["check"]), default=0)
    shown["check"] = [c.ljust(width) for c in rows["check"]]
    per_type = ", ".join(f"{n} {t}" for t, n in rows["type"].value_counts(sort=False).items())
    lines = ["Structure of the input columns: names and counts only, no value.",
             f"{n_patients} patients, {len(rows)} typed columns: {per_type}.",
             f"{int((rows['check'] != '').sum())} columns have a remark in the last column (check).", "",
             shown.rename(columns={"per_value": "per value"}).to_string(), "",
             "Columns that mix numbers and text cells (N = a number, word = a word):", "",
             text_cells.to_string() if len(text_cells) else "none"]
    return "\n".join(lines) + "\n"


def columns_not_read(paths: list[str], read: set[str]) -> dict[str, list[str]]:
    """The names of the columns of the input files that the pipeline does not read.

    Args:
        paths (list[str]): The CSV files.
        read (set[str]): The names of the columns it reads (lower-cased, the patient id included).

    Returns:
        dict[str, list[str]]: File name -> its other columns, in the order of the file.
    """
    result = {}
    for path in paths:
        header = pd.read_csv(path, header=None, nrows=1, dtype=str, sep=_detect_separator(path),
                             encoding=_detect_encoding(path))
        names = [str(name).strip().lower() for name in header.iloc[0].dropna()]
        result[os.path.basename(path)] = [name for name in names if name not in read]
    return result


def column_structure(cfg: Config, experiment: Experiment) -> None:
    """Write the structure of every typed input column (names and counts only) to a log file.

    Args:
        cfg (Config): The run config (input, preprocessing).
        experiment (Experiment): The experiment folder (reads processed/metadata.json, writes the log in
            diagnostics/).

    Raises:
        FileNotFoundError: If metadata.json is missing (written by build_dataset).
    """
    if not os.path.isfile(experiment.metadata_json):
        raise FileNotFoundError(f"{experiment.metadata_json} not found: it is written by the step build_dataset")
    with open(experiment.metadata_json, encoding="utf-8") as f:
        meta = json.load(f)
    trained = {c for key in ("continuous_cols", "cat_cols", "ordinal_cols", "heure_cols") for c in meta[key]}
    table, metadata = read_input(**input_settings(cfg))
    types = {c: t for c, t in metadata.items() if t in VALID_TYPES}
    missing_values = missing_values_from_config(cfg.input.missing_values)
    rows = structure_table(table, types, missing_values, trained)
    paths = [cfg.input.csv] if cfg.input.mode == "single" else sorted(glob(os.path.join(cfg.input.dir, "*.csv")))
    others = columns_not_read(paths, set(table.columns))
    os.makedirs(experiment.diagnostics_dir, exist_ok=True)
    path = os.path.join(experiment.diagnostics_dir, LOG_NAME)
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_structure(rows, text_cells_table(table, types, missing_values), len(table)))
        f.write("\nColumns of the input files that are not read (names only; the patient id may be among them):\n")
        f.writelines(f"\n{name}: {len(names)}\n  {', '.join(names)}\n" for name, names in others.items())
    print(f"\nStructure of {len(rows)} columns written to {path}")


if __name__ == "__main__":
    run_from_command_line(column_structure)
