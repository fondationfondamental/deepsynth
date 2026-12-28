"""deepsynth/preprocessing/missing_values.py

The one place that decides which cells of the input files are missing (input.missing_values).

The raw files come from outside: whoever collected the data chose how to write "not collected" (an empty
cell, -1, 9999, "NR", ...). The config lists those codes for each column type, e.g.

    missing_values:
      cat: -1               # one code
      ord: [-1, -9]         # several codes
      continue: []          # none: only empty cells are missing
      heure: []

Always missing, whatever the config: an empty or blank cell, and "#NOM?" (an Excel error). pandas already
reads NA, N/A, NaN, null, None and #N/A as missing.

A code and a cell are compared as numbers when both are numbers (-1, "-1", "-1.0" and " -1 " are the same),
otherwise as text, without the surrounding spaces ("NR" matches "NR" only).

This is about the input only. The processed dataset always writes missing as -1 (cat/ord codes) or as an
empty cell (continuous and time columns), whatever the codes of the input.

    missing_mask(values, codes)            True where a cell is missing
    blank_missing(values, codes)           the values, missing cells set to NaN
    codes_for(missing_values, column_type) the codes of one column type
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

COLUMN_TYPES = ("cat", "ord", "continue", "heure")   # the types that input.missing_values gives codes for
ALWAYS_MISSING_TEXT = ("", "#NOM?")                  # missing whatever the config (after removing spaces)

MissingCode = int | float | str                       # one code, as written in the config
MissingValues = Mapping[str, Sequence[MissingCode]]   # column type -> its codes


def _as_number(code: MissingCode) -> float | None:
    """The code as a number, or None if it is text that is not a number.

    Args:
        code (MissingCode): One missing code.

    Returns:
        float | None: The number, or None.
    """
    try:
        return float(code)
    except (TypeError, ValueError):
        return None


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
    numbers = [n for n in (_as_number(c) for c in codes) if n is not None]
    words = [str(c).strip() for c in codes if _as_number(c) is None]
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


def codes_for(missing_values: MissingValues, column_type: str) -> tuple[MissingCode, ...]:
    """The missing codes of one column type.

    Args:
        missing_values (MissingValues): input.missing_values (column type -> codes).
        column_type (str): One of COLUMN_TYPES.

    Returns:
        tuple[MissingCode, ...]: Its codes (empty: only empty cells are missing).

    Raises:
        ValueError: If column_type is not one of COLUMN_TYPES.
    """
    if column_type not in COLUMN_TYPES:
        raise ValueError(f"unknown column type {column_type!r}: expected one of {list(COLUMN_TYPES)}")
    return tuple(missing_values.get(column_type, ()))
