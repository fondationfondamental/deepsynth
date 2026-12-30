"""deepsynth/preprocessing/missing_values.py

The one place that decides which cells of the input files are missing (input.missing_values).

The raw files come from outside: whoever collected the data chose how to write "not collected" (an empty
cell, -1, 9999, "NR", ...). The config lists those codes for each column type, and for single columns, e.g.

    missing_values:
      cat: -1               # one code
      ord: [-1, -9]         # several codes
      continue: []          # none: only empty cells are missing
      heure: []
      columns:              # codes of single columns, added to the codes of their type ({}: none)
        <column a>: 9999
        <column b>: [0, 9]

The codes of a column are its type's codes plus its own: 0 can be missing in one column and a real answer in another
column of the same type.

Always missing, whatever the config: an empty or blank cell, and "#NOM?" (an Excel error). pandas already
reads NA, N/A, NaN, null, None and #N/A as missing.

A code and a cell are compared as numbers when both are numbers (-1, "-1", "-1.0" and " -1 " are the same),
otherwise as text, without the surrounding spaces ("NR" matches "NR" only). A number is what pandas reads as one
(read_as_number): "90_81" is text, although Python's float() reads it as 9081.

This is about the input only. The processed dataset always writes missing as -1 (cat/ord codes) or as an
empty cell (continuous and time columns), whatever the codes of the input.

    read_as_number(value)                           a code, a text of the config or a cell as a number, as cells are read
    missing_mask(values, codes)                     True where a cell is missing
    blank_missing(values, codes)                    the values, missing cells set to NaN
    codes_for(missing_values, column_type, column)  the codes of one column: its type's, then its own
    missing_values_from_config(block)               input.missing_values of the loaded config, as plain dicts
    check_column_codes(missing_values, columns)     refuse codes given to a column that is not a typed input column
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import pandas as pd

COLUMN_TYPES = ("cat", "ord", "continue", "heure")   # the types that input.missing_values gives codes for
ALWAYS_MISSING_TEXT = ("", "#NOM?")                  # missing whatever the config (after removing spaces)
COLUMNS_KEY = "columns"                              # input.missing_values.columns: the codes of single columns

MissingCode = int | float | str                       # one code, as written in the config
ColumnCodes = Mapping[str, Sequence[MissingCode]]     # column name -> its own codes
# column type -> its codes, and "columns" -> ColumnCodes (left out: no column has its own codes)
MissingValues = Mapping[str, Sequence[MissingCode] | ColumnCodes]


def read_as_number(value: object) -> float | None:
    """The value as a number, as the cells of the input are read (pandas.to_numeric), or None if it is text.

    The config and the cells must agree on what is a number. Python's float() also reads "90_81" as 9081 (digits
    grouped by an underscore), which the cells never do: such a text could then be neither a missing code nor a text
    answer.

    Args:
        value (object): A code or a text of the config, or one cell.

    Returns:
        float | None: The number, or None if it is not one (text, empty, true/false, None, or a not-a-number).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return None if math.isnan(value) else float(value)
    number = pd.to_numeric(pd.Series([str(value).strip()]), errors="coerce").iloc[0]
    return None if pd.isna(number) else float(number)


def missing_mask(values: pd.Series, codes: Sequence[MissingCode]) -> pd.Series:
    """Which cells of a column are missing: empty, "#NOM?", or equal to one of the codes.

    Args:
        values (pd.Series): The cells of one column (text as read from the CSV, or numbers).
        codes (Sequence[MissingCode]): The missing codes of the column's type.

    Returns:
        pd.Series: True where the cell is missing (same index as values).
    """
    absent = values.isna()
    text = values.astype(str).str.strip()
    missing = absent | text.isin(ALWAYS_MISSING_TEXT)
    numbers = [n for n in (read_as_number(c) for c in codes) if n is not None]
    words = [str(c).strip() for c in codes if read_as_number(c) is None]
    if numbers:
        missing |= pd.to_numeric(text.where(~absent), errors="coerce").isin(numbers)
    if words:
        missing |= text.isin(words) & ~absent
    return missing


def blank_missing(values: pd.Series, codes: Sequence[MissingCode]) -> pd.Series:
    """The same column with every missing cell (see missing_mask) set to NaN; the other cells are unchanged.

    Args:
        values (pd.Series): The cells of one column.
        codes (Sequence[MissingCode]): The missing codes of the column's type.

    Returns:
        pd.Series: A copy, missing cells as NaN.
    """
    return values.mask(missing_mask(values, codes), np.nan)


def column_codes(missing_values: MissingValues) -> ColumnCodes:
    """The codes given to single columns (input.missing_values.columns).

    Args:
        missing_values (MissingValues): input.missing_values.

    Returns:
        ColumnCodes: column name -> its own codes (empty when the entry is left out).
    """
    columns = missing_values.get(COLUMNS_KEY, {})
    return columns if isinstance(columns, Mapping) else {}


def codes_for(missing_values: MissingValues, column_type: str, column: str) -> tuple[MissingCode, ...]:
    """The missing codes of one column: the codes of its type, then its own, each code once.

    Args:
        missing_values (MissingValues): input.missing_values (column type -> codes, "columns" -> column -> codes).
        column_type (str): The column's type, one of COLUMN_TYPES.
        column (str): The column's name, as read from the input (lower case).

    Returns:
        tuple[MissingCode, ...]: Its codes (empty: only empty cells are missing).

    Raises:
        ValueError: If column_type is not one of COLUMN_TYPES.
    """
    if column_type not in COLUMN_TYPES:
        raise ValueError(f"unknown column type {column_type!r}: expected one of {list(COLUMN_TYPES)}")
    type_codes = missing_values.get(column_type, ())
    own_codes = column_codes(missing_values).get(column, ())
    return tuple(dict.fromkeys((*type_codes, *own_codes)))     # same order, duplicates removed


def missing_values_from_config(block: SimpleNamespace) -> dict[str, list[MissingCode] | dict[str, list[MissingCode]]]:
    """input.missing_values of the loaded config as plain dicts, both levels.

    The loaded config turns every section into attributes, the codes of single columns included; as_dict reads one
    level only, so it would leave the columns as attributes, where codes_for cannot find them.

    Args:
        block (SimpleNamespace): cfg.input.missing_values.

    Returns:
        dict[str, list[MissingCode] | dict[str, list[MissingCode]]]: column type -> codes, and "columns" -> column
            name -> codes.
    """
    values = dict(vars(block))
    columns = values.get(COLUMNS_KEY, {})
    values[COLUMNS_KEY] = dict(vars(columns)) if isinstance(columns, SimpleNamespace) else dict(columns)
    return values


def check_column_codes(missing_values: MissingValues, typed_columns: Iterable[str]) -> None:
    """Refuse codes given to a column that is not a typed column of the input files.

    Args:
        missing_values (MissingValues): input.missing_values.
        typed_columns (Iterable[str]): Every typed column of the input, also those dropped for missingness.

    Raises:
        ValueError: Naming the columns of the config that are not typed input columns (never a value of the data).
    """
    unknown = sorted(set(column_codes(missing_values)) - set(typed_columns))
    if unknown:
        raise ValueError(
            f"input.missing_values.columns: {', '.join(unknown)}: not a typed column of the input files. The names "
            "are compared in lower case, as the input files are read. A column without a type (or 'ignore' in the "
            "types file) is not used, so it cannot have missing codes: check the spelling, or remove the line.")
