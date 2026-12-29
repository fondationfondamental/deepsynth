"""deepsynth/preprocessing/build_dataset.py

Build the processed dataset from EITHER a single merged CSV OR a folder of
per-table CSVs. Every dataset-specific setting is an argument (in the pipeline
they come from the run config); nothing about a particular dataset is hardcoded.

    build_dataset(...)   the step (cfg, experiment), called by run_pipeline.py
    run alone: python -m deepsynth.preprocessing.build_dataset --config <config> --experiment <experiment folder>

Input format (every CSV, both modes)
------------------------------------
  Row 0 : column names
  Row 1 : variable types  ("cat", "ord", "continue", "heure")
          Columns with no type (empty cell) are ignored. The patient-id column must
          have NO type (it is not a variable to model): a typed id stops the run.
  Row 2+: patient data

With a types file (input.types_file, see deepsynth/preprocessing/data_types_file.py) there is
no type row: row 1 is already data, and the types come from the entry of the file in the types
file. A column set to ignore or not listed is treated exactly like an empty type cell. A file
set to ignore or not listed is skipped, and so is the visit table.

The patient-id column (name starting with patient_id_prefix) is renamed patient_id_name,
the name it keeps in the processed dataset and in the joins between tables.

mode "single" : one CSV, already merged, one row per patient (no visit filter).
mode "tables" : every *.csv of data_dir is read. In each table the patient-id
                column is renamed patient_id_name, and a visit-key column
                (name starting with visit_key_prefix, renamed visit_key_name
                for the comparison) is used to keep one visit per patient: the
                visit table (visit_table) gives, for each patient, the visit key
                of the row where visit_column == visit_value. Tables are then
                inner-joined on the patient id (patients missing from any table
                are dropped). Tables without any typed column are skipped.
                Use no_visit_filter if the tables already have one row per patient.

Output
------
  <output_csv>  Row 0 : metadata (column types), Row 1+ : encoded patient data
  <output_meta> : JSON legend (categorical/ordinal code -> original value)
  <output_qt>   : pickled dict of fitted normal-score transformers (continuous cols;
                  preprocessing.normal_score, see normal_score.py)
  normal_scores.json : the normal score chosen for each column, and why (shown in the report)
  derived_totals_real.csv : with decoding.derived_columns only (TEMPORARY), the real totals and their items as
                  numbers; the totals are not trained (see derived_columns.py)
"""

import csv
import json
import os
import pickle
from dataclasses import dataclass
from functools import reduce

import numpy as np
import pandas as pd

from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.column_rules import (TRAINED, ColumnDecision, add_observed_helpers, check_conditioning,
                                                  describe_decisions, judge_columns, not_learned_record,
                                                  written_back_record)
from deepsynth.preprocessing.data_types_file import check_csv_against_types, read_types_file
from deepsynth.preprocessing.derived_columns import (DerivedColumns, check_formula_columns, check_formulas,
                                                     check_items_in_output, derived_columns_from_config, real_numbers)
from deepsynth.preprocessing.infer_data_types import MAX_ORD_LEVELS
from deepsynth.preprocessing.missing_values import (MissingValues, blank_missing, check_column_codes, codes_for,
                                                    missing_mask, missing_values_from_config)
from deepsynth.preprocessing.normal_score import choose_normal_score, describe_choices
from deepsynth.preprocessing.text_to_number import (TextMap, check_text_columns, check_unread_text, describe_reading,
                                                    read_number_answers, text_to_number_from_config,
                                                    written_as_text_record)

VALID_TYPES = {"cat", "ord", "continue", "heure"}   # the type labels of the input format


@dataclass(frozen=True)
class _Keys:
    """The merge keys and the missing-value settings, the same for every table read."""
    patient_id_prefix: str          # name prefix of the patient-id column in the input files
    patient_id: str                 # name given to the patient-id column (processed dataset, joins)
    visit_key_prefix: str | None    # name prefix of the visit-key column (None: no visit filter)
    visit_key: str | None           # name given to the visit-key column while visits are compared
    max_missing: float | None       # drop columns with a missing share above this (None: not when reading)
    missing_values: MissingValues   # input.missing_values: the missing codes of each column type and column

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _detect_encoding(path: str) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as fh:
                fh.read()
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_separator(path: str) -> str:
    enc = _detect_encoding(path)
    with open(path, encoding=enc) as fh:
        first_line = fh.readline()
    counts = {"\t": first_line.count("\t"), ";": first_line.count(";"), ",": first_line.count(",")}
    return max(counts, key=counts.get)


def check_id_column(path: str, columns: list, type_row: pd.Series, id_col: str, patient_id: str) -> None:
    """The patient id is not a variable: its cell in the type row must be empty, and no other
    column may already have the name patient_id_name."""
    if type_row[id_col] in VALID_TYPES:
        raise ValueError(
            f"{path}: the patient-id column '{id_col}' has the type '{type_row[id_col]}'. "
            "The patient id is not a variable to model: leave its cell in the type row empty."
        )
    if id_col != patient_id and patient_id in columns:
        raise ValueError(
            f"{path}: a column is already named '{patient_id}' (input.patient_id_name). "
            "Choose another patient_id_name."
        )


def split_header(path: str, raw: pd.DataFrame,
                 listed: dict[str, str] | None) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Split a raw CSV into its column names, the type of each column, and the data rows.

    The names row is the first row with more than one non-empty cell.

    Args:
        path (str): The CSV file, for the messages.
        raw (pd.DataFrame): The cells of the file, read with header=None.
        listed (dict[str, str] | None): The entry of the file in the types file (column -> type).
            None: the types are the row under the names, and the data starts after it.

    Returns:
        tuple[pd.Series, pd.Series, pd.DataFrame]: The column names (lower-cased, stripped), the
            type of each column (indexed by name), and the data rows (columns named).

    Raises:
        ValueError: With a types file, if a listed column is not in the file or if the row under
            the names is still a type row (see check_csv_against_types).
    """
    header_idx = next(
        i for i, row in raw.iterrows() if row.notna().sum() > 1
    )
    columns = raw.iloc[header_idx].astype(str).str.strip().str.lower()
    if listed is None:
        type_row = raw.iloc[header_idx + 1].astype(str).str.lower().str.strip()
        first_data_row = header_idx + 2
    else:
        under = raw.iloc[header_idx + 1].tolist() if header_idx + 1 < len(raw) else []
        problems = check_csv_against_types(path, columns.tolist(), under, listed)
        if problems:
            raise ValueError("\n".join(problems))
        # A column set to ignore or not listed gets the text "nan": exactly what an empty type
        # cell gives above, so that the processed dataset is the same byte for byte.
        type_row = pd.Series([listed[c] if listed.get(c) in VALID_TYPES else "nan" for c in columns])
        first_data_row = header_idx + 1
    type_row.index = columns

    df = raw.iloc[first_data_row:].copy()
    df.columns = columns
    df.reset_index(drop=True, inplace=True)
    df.replace("#NOM?", np.nan, inplace=True)
    return columns, type_row, df


def drop_missing_columns(df: pd.DataFrame, type_row: pd.Series, data_cols: list[str],
                         keys: _Keys) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Drop the columns whose missing share is above max_missing.

    Missing = empty, "#NOM?", or a missing code of the column (its type's and its own, input.missing_values, see
    missing_values.py).

    Args:
        df (pd.DataFrame): The table (raw cells).
        type_row (pd.Series): The type of each column of df (indexed by name).
        data_cols (list[str]): The typed columns to check (not the merge keys).
        keys (_Keys): max_missing (None: nothing is dropped) and missing_values.

    Returns:
        tuple[pd.DataFrame, pd.Series, list[str]]: The table and its types without the dropped columns,
            and the dropped columns.
    """
    drop = []
    if keys.max_missing is None:       # column_rules keep_dominant: judged once, on the final table
        return df, type_row, drop
    for col in data_cols:
        codes = codes_for(keys.missing_values, type_row[col], col)
        if missing_mask(df[col], codes).mean() > keys.max_missing:
            drop.append(col)
    if drop:
        df = df.drop(columns=drop)
        type_row = type_row.drop(index=drop, errors="ignore")
    return df, type_row, drop


def read_table(path: str, keys: _Keys,
               listed: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.Series, list[str]] | None:
    """Read one CSV, keep only typed columns + merge keys, drop high-missing cols.

    `listed` is the entry of the file in the types file (None: the types are its row 2).
    Returns (df, metadata, columns dropped for missingness) or None when the table has no typed column.
    """
    enc = _detect_encoding(path)
    sep = _detect_separator(path)

    raw = pd.read_csv(
        path, header=None, sep=sep, engine="c",
        low_memory=False, encoding=enc
    )
    raw = raw.dropna(axis=1, how="all")
    raw.replace("#NOM?", np.nan, inplace=True)

    columns, type_row, df = split_header(path, raw, listed)

    # Identify typed data columns
    typed_cols = [c for c in columns if type_row[c] in VALID_TYPES]
    if not typed_cols:
        print(f"  [SKIP] {os.path.basename(path)} — no typed column")
        return None

    # Identify the merge keys (patient id, visit key)
    id_col    = next((c for c in columns if c.startswith(keys.patient_id_prefix)), None)
    visit_col = (next((c for c in columns if c.startswith(keys.visit_key_prefix)), None)
                 if keys.visit_key_prefix else None)

    if id_col is None:
        print(f"  [SKIP] {os.path.basename(path)} — no column starting with '{keys.patient_id_prefix}'")
        return None
    check_id_column(path, list(columns), type_row, id_col, keys.patient_id)
    if visit_col and keys.visit_key != visit_col and keys.visit_key in list(columns):
        raise ValueError(f"{path}: a column is already named '{keys.visit_key}' (input.visit.key_name). "
                         "Choose another key_name.")

    # Rename the merge keys to the common names
    rename = {id_col: keys.patient_id}
    if visit_col:
        rename[visit_col] = keys.visit_key

    df       = df.rename(columns=rename)
    type_row = type_row.rename(index=rename)

    # Keep only merge keys + typed columns
    merge_keys = [c for c in [keys.patient_id, keys.visit_key] if c in df.columns]
    keep = merge_keys + [c for c in typed_cols if c in df.columns]
    df       = df[keep]
    type_row = type_row.reindex(keep)

    data_cols = [c for c in df.columns if c not in (keys.patient_id, keys.visit_key)]
    df, type_row, drop = drop_missing_columns(df, type_row, data_cols, keys)

    n_kept = len([c for c in df.columns if c not in (keys.patient_id, keys.visit_key)])
    print(f"  {os.path.basename(path)}: {n_kept} columns kept "
          f"({len(drop)} dropped for missingness)")

    return df, type_row, drop


def read_single_table(path: str, keys: _Keys,
                      listed: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Read the single merged CSV, keep the patient id + typed columns, drop high-missing cols.

    `listed` is the entry of the file in the types file (None: the types are its row 2).
    Returns (df, metadata, columns dropped for missingness).
    """
    enc = _detect_encoding(path)
    sep = _detect_separator(path)

    raw = pd.read_csv(
        path, header=None, sep=sep, engine="c",
        low_memory=False, encoding=enc
    )
    raw = raw.dropna(axis=1, how="all")
    raw.replace("#NOM?", np.nan, inplace=True)

    columns, type_row, df = split_header(path, raw, listed)

    # Identify typed data columns
    typed_cols = [c for c in columns if type_row[c] in VALID_TYPES]
    if not typed_cols:
        raise ValueError(f"{path}: no typed column found — check the header rows.")

    # Identify the patient identifier column
    id_col = next((c for c in columns if c.startswith(keys.patient_id_prefix)), None)
    if id_col is None:
        raise ValueError(f"{path}: no column starting with '{keys.patient_id_prefix}' (input.patient_id_prefix).")
    check_id_column(path, list(columns), type_row, id_col, keys.patient_id)

    if id_col != keys.patient_id:
        df       = df.rename(columns={id_col: keys.patient_id})
        type_row = type_row.rename(index={id_col: keys.patient_id})

    # Keep only the patient id + typed columns
    keep = [keys.patient_id] + [c for c in typed_cols if c in df.columns and c != keys.patient_id]
    df       = df[keep]
    type_row = type_row.reindex(keep)

    data_cols = [c for c in df.columns if c != keys.patient_id]
    df, type_row, drop = drop_missing_columns(df, type_row, data_cols, keys)

    n_kept = len([c for c in df.columns if c != keys.patient_id])
    print(f"{len(df)} patients, {n_kept} columns kept ({len(drop)} dropped for missingness)")

    return df, type_row, drop


# ---------------------------------------------------------------------------
# Visit filter + merge
# ---------------------------------------------------------------------------


def load_allowed_visits(visites_path: str, keys: _Keys, visit_column: str, visit_value: str | int | float) -> dict:
    """Return {patient id: visit key} for the rows of the visit table where
    visit_column == visit_value."""
    enc = _detect_encoding(visites_path)
    sep = _detect_separator(visites_path)
    vis = pd.read_csv(visites_path, sep=sep, encoding=enc, low_memory=False)
    vis.columns = vis.columns.str.strip().str.lower()
    pid = next((c for c in vis.columns if c.startswith(keys.patient_id_prefix)), None)
    vkey = next((c for c in vis.columns if c.startswith(keys.visit_key_prefix)), None)
    if pid is None or vkey is None or visit_column.lower() not in vis.columns:
        raise ValueError(
            f"{visites_path}: needs a column starting with '{keys.patient_id_prefix}', one starting "
            f"with '{keys.visit_key_prefix}' and the column '{visit_column}'. Found: {list(vis.columns)}"
        )
    col = vis[visit_column.lower()]
    try:
        selected = pd.to_numeric(col, errors="coerce") == float(visit_value)
    except ValueError:
        selected = col.astype(str).str.strip() == str(visit_value)
    v0 = vis[selected][[pid, vkey]].rename(columns={pid: keys.patient_id, vkey: keys.visit_key})
    v0 = v0.drop_duplicates(keys.patient_id)
    return dict(zip(v0[keys.patient_id].astype(str), v0[keys.visit_key].astype(str)))


def _as_key(values: pd.Series) -> pd.Series:
    """Patient ids or visit keys, made comparable with those of the visit table.

    All numbers: converted to whole numbers ("1001", "1001.0" and 1001 are the same patient).
    Otherwise (e.g. "P0001", "V2"): kept as text, and compared as text.

    Args:
        values (pd.Series): The ids or visit keys of one table.

    Returns:
        pd.Series: The values to compare.
    """
    if type(values.iloc[0]) != str:
        return values
    if pd.to_numeric(values, errors="coerce").notna().all():
        return values.astype(float).astype(int)
    return values


def keep_selected_visit(df: pd.DataFrame, allowed: dict, keys: _Keys) -> pd.DataFrame:
    """Keep only the row whose visit key matches the selected visit of each patient."""
    df[keys.patient_id] = _as_key(df[keys.patient_id])
    if keys.visit_key not in df.columns:
            return df
    df[keys.visit_key] = _as_key(df[keys.visit_key])

    df = df.copy()
    df["_allowed_vn"] = df[keys.patient_id].astype(str).map(allowed)
    df = df[df[keys.visit_key].astype(str) == df["_allowed_vn"]]
    df = df.drop(columns=[keys.visit_key, "_allowed_vn"])
    return df.reset_index(drop=True)


def smart_merge(left: pd.DataFrame, right: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    return pd.merge(left, right, on=patient_id, how="inner")


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------


def filter_dominant(df: pd.DataFrame, cols: list[str], threshold: float, missing_values: MissingValues,
                    column_type: str) -> list[str]:
    """The cat/ord columns where no value is more than `threshold` of the observed cells.

    Args:
        df (pd.DataFrame): The merged table (raw cells).
        cols (list[str]): The columns of one type.
        threshold (float): preprocessing.max_dominance.
        missing_values (MissingValues): input.missing_values: each column's codes are its type's and its own.
        column_type (str): The type of the columns, cat or ord.

    Returns:
        list[str]: The kept columns (a column without an observed cell is kept).
    """
    kept, removed = [], {}
    for col in cols:
        if col not in df.columns:
            continue
        s    = df[col]
        mask = ~missing_mask(s, codes_for(missing_values, column_type, col))
        if not mask.any():
            kept.append(col)
            continue
        vc = s[mask].value_counts(normalize=True)
        if vc.iloc[0] > threshold:
            removed[col] = f"{vc.iloc[0]:.1%}"
        else:
            kept.append(col)
    if removed:
        print(f"  Removed {len(removed)} dominant columns: "
              + ", ".join(f"{c}({v})" for c, v in list(removed.items())[:5]))
    return kept


def encode_categorical(df: pd.DataFrame, cols: list[str],
                       missing_values: MissingValues) -> tuple[np.ndarray, list[int], dict[str, list]]:
    """Encode cat columns as integer codes 0, 1, 2, ... in sorted text order; missing cells get -1.

    Args:
        df (pd.DataFrame): The merged table (raw cells).
        cols (list[str]): The cat columns.
        missing_values (MissingValues): input.missing_values: each column's codes are its type's and its own.

    Returns:
        tuple[np.ndarray, list[int], dict[str, list]]: The codes (patients x columns), the number of
            categories of each column, and each column's categories in code order.
    """
    X, cards, legends = [], [], {}
    for col in cols:
        s    = df[col]
        mask = ~missing_mask(s, codes_for(missing_values, "cat", col))
        enc  = np.full(len(df), -1, dtype=np.int64)
        if mask.any():
            codes, uniques = pd.factorize(s[mask].astype(str), sort=True)
            enc[mask.values] = codes
            cards.append(len(uniques))
            legends[col] = list(uniques)
        else:
            cards.append(0)
            legends[col] = []
        X.append(enc)
    arr = np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64)
    return arr, cards, legends


def encode_ordinal(df: pd.DataFrame, cols: list[str],
                   missing_values: MissingValues) -> tuple[np.ndarray, list[int], dict[str, list]]:
    """Encode ord columns as integer codes 0, 1, 2, ... in increasing order; missing cells get -1.

    Levels are sorted as numbers when every observed cell is a number, otherwise as text.

    Args:
        df (pd.DataFrame): The merged table (raw cells).
        cols (list[str]): The ord columns.
        missing_values (MissingValues): input.missing_values: each column's codes are its type's and its own.

    Returns:
        tuple[np.ndarray, list[int], dict[str, list]]: The codes (patients x columns), the number of
            levels of each column, and each column's levels in code order.
    """
    X, cards, legends = [], [], {}
    for col in cols:
        s    = df[col]
        mask = ~missing_mask(s, codes_for(missing_values, "ord", col))
        enc  = np.full(len(df), -1, dtype=np.int64)
        if mask.any():
            vals = s[mask]
            num  = pd.to_numeric(vals, errors="coerce")
            if num.notna().all():
                uniques = np.sort(num.unique())
                mapping = {v: i for i, v in enumerate(uniques)}
                enc[mask.values] = num.map(mapping).astype(np.int64)
            else:
                uniques = np.sort(vals.astype(str).unique())
                mapping = {v: i for i, v in enumerate(uniques)}
                enc[mask.values] = vals.astype(str).map(mapping).astype(np.int64)
            cards.append(len(uniques))
            legends[col] = list(uniques)
        else:
            cards.append(0)
            legends[col] = []
        X.append(enc)
    arr = np.stack(X, axis=1) if X else np.empty((len(df), 0), dtype=np.int64)
    return arr, cards, legends


def encode_time_cyclic(t):
    try:
        h, m = map(int, str(t).split(":"))
        minutes = h * 60 + m
        return np.sin(2 * np.pi * minutes / 1440), np.cos(2 * np.pi * minutes / 1440)
    except Exception:
        return np.nan, np.nan

def _build_categorical_struct(legends):
    struct = {}
    for col, cats in legends.items():
        code_to_value = {str(i): str(v) for i, v in enumerate(cats)}
        value_to_code = {str(v): i for i, v in enumerate(cats)}
        struct[col] = {
            "cardinality": len(cats),
            # -1 is the missing-value sentinel used throughout the encoded CSV,
            # not one of the fitted categories below.
            "missing_code": -1,
            "code_to_value": code_to_value,
            "value_to_code": value_to_code,
        }
    return struct


InputValue = str | int | float | bool | None   # one setting of read_input


def input_settings(cfg: Config) -> dict[str, InputValue | MissingValues | TextMap]:
    """The settings of read_input, read from the config exactly as build_dataset reads them.

    Args:
        cfg (Config): The run config (input, preprocessing.max_missing).

    Returns:
        dict[str, InputValue | MissingValues]: The keyword arguments of read_input.
    """
    inp = cfg.input
    mode = inp.mode
    visit = inp.visit if mode == "tables" else None
    return dict(
        mode=mode,
        input_csv=inp.csv if mode == "single" else None,
        types_file=inp.types_file,
        data_dir=inp.dir if mode == "tables" else None,
        patient_id_prefix=inp.patient_id_prefix,
        patient_id_name=inp.patient_id_name,
        visit_table=visit.table if visit else None,
        visit_column=visit.column if visit else None,
        visit_value=visit.value if visit else None,
        visit_key_prefix=visit.key_prefix if visit else None,
        visit_key_name=visit.key_name if visit else None,
        no_visit_filter=mode == "tables" and visit is None,
        max_missing=cfg.preprocessing.max_missing if cfg.preprocessing.column_rules == "drop_dominant" else None,
        missing_values=missing_values_from_config(inp.missing_values),
        text_to_number=text_to_number_from_config(inp.text_to_number),
    )


def read_input(*, mode: str, input_csv: str | None, types_file: str | None, data_dir: str | None,
               patient_id_prefix: str, patient_id_name: str, visit_table: str | None, visit_column: str | None,
               visit_value: str | int | float | None, visit_key_prefix: str | None, visit_key_name: str | None,
               no_visit_filter: bool, max_missing: float | None,
               missing_values: MissingValues, text_to_number: TextMap) -> tuple[pd.DataFrame, pd.Series]:
    """Read the input files into one table, one row per patient, sorted by patient id.

    Reads the single CSV or every table of the folder, keeps the selected visit, joins the tables
    on the patient id and drops near-empty columns. The values are the raw cells: nothing is
    converted, clipped or encoded.

    Args:
        mode (str): "single" (one merged CSV) or "tables" (a folder of CSVs).
        input_csv (str | None): The merged CSV (mode "single").
        types_file (str | None): The types file (None: the types are row 2 of each CSV).
        data_dir (str | None): The folder of tables (mode "tables").
        patient_id_prefix (str): Name prefix of the patient-id column in the input files.
        patient_id_name (str): Name given to the patient-id column.
        visit_table (str | None): The visit table, in data_dir (None: no visit filter).
        visit_column (str | None): The column of the visit table that selects the visit.
        visit_value (str | int | float | None): The value of visit_column of the visit to keep.
        visit_key_prefix (str | None): Name prefix of the visit-key column.
        visit_key_name (str | None): Name given to the visit-key column while visits are compared.
        no_visit_filter (bool): Mode "tables" without visit filter (one row per patient already).
        max_missing (float | None): Drop the columns with a missing share above this, table by table (None:
            keep them; preprocessing.column_rules keep_dominant judges them on the final table).
        missing_values (MissingValues): input.missing_values: the missing codes of each column type and column.
        text_to_number (TextMap): input.text_to_number (TEMPORARY): only checked here, applied by
            text_to_number.read_number_answers.

    Returns:
        tuple[pd.DataFrame, pd.Series]: The merged table (patient id column + typed columns) and the
            type of each of its columns (indexed by column name; the patient id has no type).

    Raises:
        ValueError: If the input files do not match the format (see the module docstring), or if
            input.missing_values.columns names a column that is not a typed column of the input, or if
            input.text_to_number cannot be applied (see text_to_number.check_text_columns).
    """
    use_visit_filter = mode == "tables" and not no_visit_filter
    keys = _Keys(
        patient_id_prefix=patient_id_prefix,
        patient_id=patient_id_name,
        visit_key_prefix=visit_key_prefix if use_visit_filter else None,
        visit_key=visit_key_name if use_visit_filter else None,
        max_missing=max_missing,
        missing_values=missing_values,
    )

    # The column types: from the types file, or (None) from row 2 of each CSV.
    types = read_types_file(types_file) if types_file is not None else None

    print("=" * 60)
    print(f"Reading {input_csv if mode == 'single' else 'tables from ' + data_dir}")
    print(f"Types from {types_file if types is not None else 'row 2 of each CSV'}")
    print("=" * 60)

    if mode == "single":
        listed = None
        if types is not None:
            name = os.path.basename(input_csv)
            if types.get(name) is None:
                raise ValueError(f"{input_csv}: '{name}' is not in the types file {types_file}, "
                                 "or is set to ignore: there is nothing to model")
            listed = types[name]
        df_merged, metadata, dropped = read_single_table(input_csv, keys, listed)
        df_merged = df_merged.sort_values(
            patient_id_name, key=lambda x: pd.to_numeric(x, errors="coerce")
        ).reset_index(drop=True)
        print(f"\n{df_merged.shape[0]} patients, {df_merged.shape[1] - 1} variables")
    else:
        allowed_visits = None
        if use_visit_filter:
            visites_path = os.path.join(data_dir, visit_table)
            allowed_visits = load_allowed_visits(visites_path, keys, visit_column, visit_value)
            print(f"{visit_column} == {visit_value}: {len(allowed_visits)} patients")

        dfs, metas, dropped = [], [], []
        for fname in sorted(os.listdir(data_dir)):
            if not fname.endswith(".csv"):
                continue
            listed = None
            if types is not None:
                if fname == visit_table:                     # the visit table is never a data table
                    print(f"  [SKIP] {fname} — the visit table")
                    continue
                if types.get(fname) is None:
                    print(f"  [SKIP] {fname} — not used by the types file (ignore, or not listed)")
                    continue
                listed = types[fname]
            result = read_table(os.path.join(data_dir, fname), keys, listed)
            if result is None:
                continue
            df, meta, dropped_here = result
            dfs.append(df)
            metas.append(meta)
            dropped += dropped_here

        print(f"\n{len(dfs)} tables loaded")
        if not dfs:
            raise ValueError(f"No usable table (typed columns + '{patient_id_prefix}*' column) in {data_dir}")

        if use_visit_filter:
            dfs = [keep_selected_visit(df, allowed_visits, keys) for df in dfs]
        else:
            for df in dfs:
                if df[patient_id_name].duplicated().any():
                    raise ValueError("no_visit_filter: a table has several rows per patient; "
                                     "configure the visit filter instead.")

        df_merged = reduce(lambda left, right: smart_merge(left, right, patient_id_name), dfs)
        df_merged = df_merged.loc[:, ~df_merged.columns.duplicated()]
        df_merged = df_merged.sort_values(
            patient_id_name, key=lambda x: pd.to_numeric(x, errors="coerce")
        ).reset_index(drop=True)

        print(f"\nAfter inner join: {df_merged.shape[0]} patients, "
              f"{df_merged.shape[1] - 1} variables")

        # Merge metadata (column types)
        metadata = pd.concat(metas)
        metadata = metadata[~metadata.index.duplicated(keep="first")]
        metadata = metadata.reindex(df_merged.columns)

    # A column dropped for missingness exists: it counts, so its codes are not refused
    typed = {c: t for c, t in metadata.items() if t in VALID_TYPES}
    check_column_codes(missing_values, list(typed) + dropped)
    check_text_columns(text_to_number, typed, dropped, missing_values)
    return df_merged, metadata


def continuous_to_numeric(df: pd.DataFrame, cols: list[str], missing_values: MissingValues) -> None:
    """Convert the continuous columns to numbers, in place.

    The missing cells (empty, "#NOM?" or a missing code of the column, see missing_values.py) become NaN first. Then a
    leading "<" is removed ("<5" becomes 5). Any other text that is not a number, including ">300",
    becomes missing; input.unread_text warns about it or stops the run first (text_to_number.py).

    Args:
        df (pd.DataFrame): The merged table (see read_input).
        cols (list[str]): The continuous columns to convert.
        missing_values (MissingValues): input.missing_values: each column's codes are its type's and its own.
    """
    for col in cols:
        cells = blank_missing(df[col], codes_for(missing_values, "continue", col))
        df[col] = pd.to_numeric(cells.astype(str).str.replace("<", "", regex=False), errors="coerce")


def dominant_continuous(df: pd.DataFrame, cols: list[str], threshold: float) -> dict[str, float]:
    """The continuous columns where one value is more than `threshold` of the observed values.

    Observed = not NaN: the missing codes are already NaN (continuous_to_numeric).
    A column without an observed value is not dominated (it is kept, as by filter_dominant).

    Args:
        df (pd.DataFrame): The merged table, continuous columns already numbers (continuous_to_numeric).
        cols (list[str]): The continuous columns.
        threshold (float): preprocessing.max_dominance, e.g. 0.98.

    Returns:
        dict[str, float]: column -> share of its most frequent value, for the dominated columns only.
    """
    dominated = {}
    for col in cols:
        observed = df[col].dropna()
        if len(observed) == 0:
            continue
        share = float(observed.value_counts(normalize=True).iloc[0])
        if share > threshold:
            dominated[col] = share
    return dominated


def few_level_continuous(df: pd.DataFrame, cols: list[str], max_levels: int = MAX_ORD_LEVELS) -> dict[str, int]:
    """The continuous columns with few distinct observed values: possibly ordinal items typed `continue`.

    Such a column is modelled as a smooth curve; typed `ord`, it would get one probability per level. Nothing is
    changed here: the result is a warning, and the type is decided in the types file. A column with one value is
    left to the column rules; a column without an observed value has nothing to count.

    Args:
        df (pd.DataFrame): The merged table, continuous columns already numbers (continuous_to_numeric).
        cols (list[str]): The trained continuous columns.
        max_levels (int): The most distinct values for a warning; the type inference limit between ord and
            continuous (infer_data_types.MAX_ORD_LEVELS).

    Returns:
        dict[str, int]: column -> number of distinct observed values, for the columns with 2 to max_levels values,
            in the order of cols.

    Raises:
        ValueError: If max_levels is below 2.
    """
    if max_levels < 2:
        raise ValueError(f"max_levels must be at least 2, got {max_levels}")
    levels = {col: int(df[col].dropna().nunique()) for col in cols}
    return {col: n for col, n in levels.items() if 2 <= n <= max_levels}


def describe_few_levels(few_levels: dict[str, int], max_levels: int = MAX_ORD_LEVELS) -> str:
    """The build log lines for few_level_continuous: names and counts, never a value.

    Args:
        few_levels (dict[str, int]): column -> number of distinct values (few_level_continuous).
        max_levels (int): The limit used, shown in the heading.

    Returns:
        str: The lines to print ("" if no column).
    """
    if not few_levels:
        return ""
    lines = [f"Continuous columns with at most {max_levels} distinct values "
             f"(modelled as a smooth curve; consider ord in the types file):"]
    lines += [f"  {col}: {n} distinct values" for col, n in few_levels.items()]
    return "\n".join(lines)


def few_levels_record(few_levels: dict[str, int]) -> list[dict[str, str | int]]:
    """The metadata.json entry "few_level_continuous", shown in the report: names and counts, never a value.

    Args:
        few_levels (dict[str, int]): column -> number of distinct values (few_level_continuous).

    Returns:
        list[dict[str, str | int]]: One {"column", "levels"} per column (empty if none).
    """
    return [{"column": col, "levels": n} for col, n in few_levels.items()]


def select_continuous(df: pd.DataFrame, cols: list[str], setting: str, threshold: float,
                      verbose: bool = False) -> list[str]:
    """The continuous columns kept by preprocessing.continuous_dominance.

    keep: every column (the behaviour before this setting existed). drop: the columns where one value is more
    than `threshold` of the observed values are left out: such a column carries little more than its missing
    pattern. Either way the dominated columns are printed if verbose, with their share only (never the value).

    Args:
        df (pd.DataFrame): The merged table, continuous columns already numbers.
        cols (list[str]): The continuous columns.
        setting (str): preprocessing.continuous_dominance: "keep" or "drop".
        threshold (float): preprocessing.max_dominance.
        verbose (bool): Print the dominated columns.

    Returns:
        list[str]: The kept columns, in their order.
    """
    dominated = dominant_continuous(df, cols, threshold)
    if verbose and dominated:
        action = "dropped" if setting == "drop" else "kept (continuous_dominance: keep)"
        print(f"Continuous columns where one value is more than {threshold:.0%} of the patients: "
              f"{len(dominated)} {action}: " + ", ".join(f"{c} ({100 * s:.1f}%)" for c, s in dominated.items()))
    if setting == "keep":
        return list(cols)
    return [c for c in cols if c not in dominated]


def clip_continuous(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Clip each column to its own percentiles (preprocessing.clip_percentiles), ignoring missing values.

    Args:
        values (np.ndarray): The continuous values, shape (patients, columns); NaN = missing. Changed in place.
        lower (float): The lower percentile, e.g. 2.
        upper (float): The upper percentile, e.g. 98.

    Returns:
        np.ndarray: The same array, clipped (missing values stay missing; an empty column is left as is).
    """
    for i in range(values.shape[1]):
        col = values[:, i]
        if (~np.isnan(col)).sum() > 0:
            values[:, i] = np.clip(col, np.nanpercentile(col, lower), np.nanpercentile(col, upper))
    return values


def column_decisions(df: pd.DataFrame, metadata: pd.Series, cfg: Config) -> list[ColumnDecision]:
    """The rule of every typed column of the final table (preprocessing.column_rules keep_dominant).

    Args:
        df (pd.DataFrame): The merged table, continuous columns already numbers (continuous_to_numeric).
        metadata (pd.Series): The type of each column (the patient id has none).
        cfg (Config): The run config (input.missing_values, preprocessing.max_missing, min_observed).

    Returns:
        list[ColumnDecision]: One decision per typed column (see column_rules.py).
    """
    types = {c: t for c, t in metadata.items() if t in VALID_TYPES}
    return judge_columns(df, types, missing_values_from_config(cfg.input.missing_values), cfg.preprocessing.max_missing,
                         cfg.preprocessing.min_observed)


def kept_continuous(df: pd.DataFrame, metadata: pd.Series, cols: list[str], cfg: Config,
                    verbose: bool = False) -> list[str]:
    """The continuous columns that are trained, by preprocessing.column_rules.

    drop_dominant: preprocessing.continuous_dominance (select_continuous). keep_dominant: the columns whose rule
    is "trained" (column_rules.py).

    Args:
        df (pd.DataFrame): The merged table, continuous columns already numbers.
        metadata (pd.Series): The type of each column.
        cols (list[str]): The continuous columns.
        cfg (Config): The run config.
        verbose (bool): Print the dominated columns (drop_dominant only).

    Returns:
        list[str]: The kept columns, in their order.
    """
    pre = cfg.preprocessing
    if pre.column_rules == "drop_dominant":
        return select_continuous(df, cols, pre.continuous_dominance, pre.max_dominance, verbose=verbose)
    trained = {d.column for d in column_decisions(df, metadata, cfg) if d.rule == TRAINED}
    return [c for c in cols if c in trained]


def take_out_totals(df: pd.DataFrame, metadata: pd.Series, derived: DerivedColumns,
                    missing_values: MissingValues) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Check the totals of decoding.derived_columns (TEMPORARY) on the real data, and take them out of the training.

    The checks use the cells as read (after input.text_to_number, before any clipping), see derived_columns.py.

    Args:
        df (pd.DataFrame): The merged table (see read_input).
        metadata (pd.Series): The type of each column.
        derived (DerivedColumns): decoding.derived_columns (not empty).
        missing_values (MissingValues): input.missing_values.

    Returns:
        tuple[pd.DataFrame, pd.Series, pd.DataFrame]: The table and the types without the totals, and the real
            totals and items as numbers (same rows as the table).

    Raises:
        ValueError: If a total or an item is not a usable column, holds a cell that cannot be read as a number, or
            if a real total does not match its formula (names and shares only, never a value).
    """
    types = metadata.to_dict()
    check_formula_columns(derived, types)
    numbers = real_numbers(df, types, derived, missing_values)
    check_formulas(numbers, derived)
    print("Totals computed after the generation, not trained (decoding.derived_columns): "
          + ", ".join(f"{total} ({len(formula['items'])} items)" for total, formula in derived.items()))
    totals = list(derived)
    return df.drop(columns=totals), metadata.drop(totals), numbers


def load_raw_continuous(cfg: Config) -> pd.DataFrame:
    """The real continuous values in original units, before any clipping (used by evaluate_tails).

    The same patients and continuous columns (after preprocessing.column_rules), in the same order,
    as the processed dataset. Nothing is written to disk.

    Args:
        cfg (Config): The run config (input, preprocessing).

    Returns:
        pd.DataFrame: One column per continuous variable (type "continue"; time-of-day columns are
            not included), indexed by patient id.

    Raises:
        ValueError: If the input files do not match the format (see the module docstring).
    """
    settings = input_settings(cfg)
    df_merged, metadata = read_input(**settings)
    read_number_answers(df_merged, metadata.to_dict(), settings["text_to_number"], cfg.input.decimal_comma,
                        settings["missing_values"])
    metadata = metadata.drop(list(derived_columns_from_config(cfg.decoding.derived_columns)))   # not trained
    continuous_cols = metadata[metadata == "continue"].index.tolist()
    continuous_to_numeric(df_merged, continuous_cols, settings["missing_values"])
    continuous_cols = kept_continuous(df_merged, metadata, continuous_cols, cfg)
    return df_merged.set_index(cfg.input.patient_id_name)[continuous_cols]


def build_dataset(cfg: Config, experiment: Experiment) -> None:
    """Build the processed dataset from the raw tables (encoded CSV, JSON legend, quantile transformers).

    Args:
        cfg (Config): The run config (input, preprocessing).
        experiment (Experiment): The experiment folder (writes processed/dataset.csv, metadata.json and
            quantile_transformers.pkl; derived_totals_real.csv with decoding.derived_columns).

    Raises:
        ValueError: If the input files do not match the format (see the module docstring), or if the totals of
            decoding.derived_columns do not hold on the real data (see derived_columns.py).
    """
    inp, pre = cfg.input, cfg.preprocessing
    mode = inp.mode
    input_csv = inp.csv if mode == "single" else None
    types_file = inp.types_file
    data_dir = inp.dir if mode == "tables" else None
    patient_id_prefix = inp.patient_id_prefix
    patient_id_name = inp.patient_id_name
    visit = inp.visit if mode == "tables" else None
    visit_table = visit.table if visit else None
    visit_column = visit.column if visit else None
    visit_value = visit.value if visit else None
    visit_key_prefix = visit.key_prefix if visit else None
    visit_key_name = visit.key_name if visit else None
    no_visit_filter = mode == "tables" and visit is None
    max_missing = pre.max_missing
    missing_values = missing_values_from_config(inp.missing_values)
    text_to_number = text_to_number_from_config(inp.text_to_number)      # TEMPORARY, see text_to_number.py
    derived = derived_columns_from_config(cfg.decoding.derived_columns)   # TEMPORARY, see derived_columns.py
    max_dominance = pre.max_dominance
    clip_lower, clip_upper = pre.clip_percentiles
    normal_score = pre.normal_score
    qt_n_quantiles = pre.quantile_transformer.n_quantiles
    qt_seed = pre.quantile_transformer.seed
    output_csv = experiment.dataset_csv
    output_meta = experiment.metadata_json
    output_qt = experiment.quantile_transformers
    output_choices = experiment.normal_scores_json

    keep_dominant = pre.column_rules == "keep_dominant"
    df_merged, metadata = read_input(
        mode=mode, input_csv=input_csv, types_file=types_file, data_dir=data_dir,
        patient_id_prefix=patient_id_prefix, patient_id_name=patient_id_name, visit_table=visit_table,
        visit_column=visit_column, visit_value=visit_value, visit_key_prefix=visit_key_prefix,
        visit_key_name=visit_key_name, no_visit_filter=no_visit_filter,
        max_missing=None if keep_dominant else max_missing, missing_values=missing_values,
        text_to_number=text_to_number,
    )

    continuous_cols = metadata[metadata == "continue"].index.tolist()
    cat_cols        = metadata[metadata == "cat"].index.tolist()
    ord_cols        = metadata[metadata == "ord"].index.tolist()
    time_cols       = metadata[metadata == "heure"].index.tolist()

    print(f"Column types: {len(continuous_cols)} continuous, "
          f"{len(cat_cols)} cat, {len(ord_cols)} ord, {len(time_cols)} heure")

    # ------------------------------------------------------------------
    # Continuous: clip + normal score (preprocessing.normal_score)
    # ------------------------------------------------------------------
    # Text answers of the number columns (TEMPORARY settings), then the text left: an alert, or stop
    reading = read_number_answers(df_merged, metadata.to_dict(), text_to_number, inp.decimal_comma, missing_values)
    if describe_reading(reading):
        print(describe_reading(reading))
    check_unread_text(reading.unread, inp.unread_text)

    # Totals of decoding.derived_columns (TEMPORARY): checked on the real data, not trained, computed after decoding
    real_totals = None
    if derived:
        df_merged, metadata, real_totals = take_out_totals(df_merged, metadata, derived, missing_values)
        continuous_cols, cat_cols, ord_cols = ([c for c in cols if c not in derived]
                                               for cols in (continuous_cols, cat_cols, ord_cols))

    continuous_to_numeric(df_merged, continuous_cols, missing_values)
    decisions, helpers = [], []
    if keep_dominant:
        # Each column judged once, on the final table (column_rules.py); only the trained ones go on
        decisions = column_decisions(df_merged, metadata, cfg)
        check_conditioning(decisions, list(cfg.conditioning.columns))
        print(describe_decisions(decisions))
        trained = {d.column for d in decisions if d.rule == TRAINED}
        helpers = add_observed_helpers(df_merged, decisions, missing_values)
        metadata = pd.concat([metadata.drop([d.column for d in decisions if d.rule != TRAINED]),
                              pd.Series("cat", index=helpers, dtype=object)])
        continuous_cols = [c for c in continuous_cols if c in trained]
        cat_cols = [c for c in cat_cols if c in trained] + helpers
        ord_cols = [c for c in ord_cols if c in trained]
        time_cols = [c for c in time_cols if c in trained]
    else:
        kept = select_continuous(df_merged, continuous_cols, pre.continuous_dominance, max_dominance, verbose=True)
        metadata = metadata.drop([c for c in continuous_cols if c not in kept])
        continuous_cols = kept

    # Warning only: continuous columns that look like ordinal items (the data is not changed)
    few_levels = few_level_continuous(df_merged, continuous_cols)
    if few_levels:
        print(describe_few_levels(few_levels))

    X_num_raw = clip_continuous(df_merged[continuous_cols].to_numpy(dtype=np.float32), clip_lower, clip_upper)

    # Time columns → sin/cos
    time_features, time_names = [], []
    for col in time_cols:
        encoded = blank_missing(df_merged[col], codes_for(missing_values, "heure", col)).apply(encode_time_cyclic)
        time_features.append([v[0] for v in encoded])
        time_features.append([v[1] for v in encoded])
        time_names += [f"{col}_sin", f"{col}_cos"]

    X_num = X_num_raw.copy()
    if time_features:
        X_time = np.stack(time_features, axis=1).astype(np.float32)
        X_num  = np.concatenate([X_num, X_time], axis=1)
        num_cols = continuous_cols + time_names
    else:
        num_cols = continuous_cols

    # Normal score of each column: one method for all, or decided per column (auto); see normal_score.py
    quantile_transformers, choices = {}, {}
    for i in range(X_num.shape[1]):
        col  = X_num[:, i]
        mask = ~np.isnan(col)
        if mask.sum() > 0:
            qt, scores, choices[num_cols[i]] = choose_normal_score(normal_score, col[mask].reshape(-1, 1),
                                                                   qt_n_quantiles, qt_seed)
            col[mask] = scores.flatten()
            quantile_transformers[num_cols[i]] = qt
        X_num[:, i] = col

    with open(output_qt, "wb") as f:
        pickle.dump(quantile_transformers, f)
    print(describe_choices(normal_score, choices))
    with open(output_choices, "w", encoding="utf-8") as f:
        json.dump({"setting": normal_score, "columns": choices}, f, indent=2)

    # ------------------------------------------------------------------
    # Cat / Ord: dominance filter then encode
    # ------------------------------------------------------------------
    if keep_dominant:                  # dominated columns are kept and trained
        cat_cols_f, ord_cols_f = cat_cols, ord_cols
    else:
        print(f"\nFiltering dominant categories (>{max_dominance:.0%})...")
        cat_cols_f = filter_dominant(df_merged, cat_cols, max_dominance, missing_values, "cat")
        ord_cols_f = filter_dominant(df_merged, ord_cols, max_dominance, missing_values, "ord")

    removed = (set(cat_cols) - set(cat_cols_f)) | (set(ord_cols) - set(ord_cols_f))
    if removed:
        metadata = metadata.drop(list(removed), errors="ignore")
    if derived:                        # every item must be in the output: trained, or written back
        check_items_in_output(derived, continuous_cols + cat_cols_f + ord_cols_f + list(written_back_record(decisions)))

    X_cat, cat_cards, cat_legends = encode_categorical(df_merged, cat_cols_f, missing_values)
    X_ord, ord_cards, ord_legends = encode_ordinal(df_merged, ord_cols_f, missing_values)

    # ------------------------------------------------------------------
    # Assemble and save
    # ------------------------------------------------------------------
    df_ids = df_merged[[patient_id_name]].copy()
    df_processed = pd.concat(
        [
            df_ids,
            pd.DataFrame(X_num, columns=num_cols),
            pd.DataFrame(X_cat, columns=cat_cols_f),
            pd.DataFrame(X_ord, columns=ord_cols_f),
        ],
        axis=1,
    )

    meta_row = metadata.reindex(df_processed.columns).fillna("").to_frame().T
    for col in time_names:
        meta_row[col] = "continue"

    df_export = pd.concat([meta_row, df_processed], ignore_index=True)
    df_export.to_csv(output_csv, index=False, quoting=csv.QUOTE_MINIMAL,
                     encoding="utf-8-sig")

    print(f"\nDataset saved to {output_csv}")
    print(f"  {df_processed.shape[0]} patients × {df_processed.shape[1] - 1} variables")



    categorical_struct = _build_categorical_struct(cat_legends)
    categorical_struct.update(_build_categorical_struct(ord_legends))

    meta = {
        "continuous_cols": continuous_cols,
        "ordinal_cols": ord_cols_f,
        "cat_cols": cat_cols_f,
        "heure_cols": time_cols,
        "categorical": categorical_struct,
        "few_level_continuous": few_levels_record(few_levels),   # names and counts, no value (report)
    }
    written_as_text = written_as_text_record(reading, continuous_cols + ord_cols_f)
    if written_as_text:                # only with input.text_to_number: the other metadata files stay as before
        meta["written_as_text"] = written_as_text                # number -> text, written back by decode_dataset
    if derived:                        # only with decoding.derived_columns: the other metadata files stay as before
        meta["derived_columns"] = derived                        # computed by decode_dataset from the decoded items
        real_totals.insert(0, patient_id_name, df_merged[patient_id_name])
        real_totals.to_csv(experiment.derived_totals_real_csv, index=False)
        print(f"Real totals and items saved to {experiment.derived_totals_real_csv}")
    if keep_dominant:
        meta["column_rules"] = "keep_dominant"
        meta["not_learned"] = not_learned_record(decisions)     # names, rules and counts, no value
        meta["written_back"] = written_back_record(decisions)   # what decode_dataset writes back
    with open(output_meta, "w") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)

    print(f"Metadata legend saved to {output_meta}")


if __name__ == "__main__":
    run_from_command_line(build_dataset)
