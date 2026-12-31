"""deepsynth/preprocessing/derived_columns.py

Totals computed after the generation (decoding.derived_columns).

A total score next to its items is a formula of them: generated as a column of its own, it does not match its items.
So the total is not generated. It is taken out of the training, and computed at the end from the decoded items.

TEMPORARY: totals that are sums of items are typical of questionnaires, the data of the current comparison. DeepSynth
is meant to be generic, so this setting is kept for now only; whether it stays will be decided later.

    decoding:
      derived_columns:             # TEMPORARY ({} = none)
        <total>:
          constant: 0
          items:
            <item 1>: 1                                          # a number item: its weight
            <item 2>: {weight: 1, values: {"yes": 1, "no": 0}}   # a text item: its weight and what each answer is worth

total = constant + sum of weight x item. If an item is missing, the total is missing.

- build_dataset checks the formula on the real data, as read (before any clipping), and stops if it does not hold:
  every real patient with the total and all its items must match it. The messages name the columns, never a value.
- The total keeps its type in the types file but is not trained. Its items are trained as usual (a text item stays a
  text column for the model: its values are used only to compute the total). An item that is not in the output (left
  out by the column rules) stops build_dataset: the synthetic data would have no value for it.
- build_dataset writes the real totals and items, as numbers, in processed/derived_totals_real.csv.
- decode_dataset adds the totals to the decoded table, and can write the synthetic totals and items, as numbers
  (diffusion/derived_totals_synthetic.csv). The report compares the two files in a section of its own.

    derived_columns_from_config(block)                        decoding.derived_columns as plain dicts
    formula_columns(derived)                                  each total, then its items, each column once
    check_formula_columns(derived, types)                     refuse a total or an item that is not a usable column
    real_numbers(table, types, derived, missing_values)       the real totals and items as numbers; stop on text
    check_formulas(numbers, derived)                          stop if a real total does not match its formula
    check_items_in_output(derived, output_columns)            stop if an item is not in the output
    derived_numbers(table, derived)                           the totals computed from decoded items, and the items
"""

import math
from collections.abc import Iterable, Mapping
from types import SimpleNamespace
from typing import TypedDict

import pandas as pd

from deepsynth.preprocessing.missing_values import MissingValues, blank_missing, codes_for

SETTING = "decoding.derived_columns"
NUMBER_TYPES = ("cat", "ord", "continue")   # the types whose cells can be numbers (heure is a time of day)
TOLERANCE = 1e-6                           # the largest difference between a real total and its formula


class ItemFormula(TypedDict):
    """One item of a total: its weight, and what each of its text answers is worth ({}: a number item)."""
    weight: float
    values: dict[str, float]


class TotalFormula(TypedDict):
    """One total: constant + sum of weight x item."""
    constant: float
    items: dict[str, ItemFormula]


DerivedColumns = dict[str, TotalFormula]    # total -> its formula


def derived_columns_from_config(block: SimpleNamespace) -> DerivedColumns:
    """decoding.derived_columns of the loaded config as plain dicts (the loaded config turns them into attributes).

    A number item becomes {"weight": w, "values": {}}.

    Args:
        block (SimpleNamespace): cfg.decoding.derived_columns.

    Returns:
        DerivedColumns: total -> {"constant", "items": item -> {"weight", "values"}}.
    """
    derived: DerivedColumns = {}
    for total, formula in vars(block).items():
        items: dict[str, ItemFormula] = {}
        for item, spec in vars(formula.items).items():
            if isinstance(spec, SimpleNamespace):
                items[item] = {"weight": float(spec.weight),
                               "values": {text: float(n) for text, n in vars(spec.values).items()}}
            else:
                items[item] = {"weight": float(spec), "values": {}}
        derived[total] = {"constant": float(formula.constant), "items": items}
    return derived


def formula_columns(derived: DerivedColumns) -> list[str]:
    """Every column of the formulas: each total, then its items, each column once.

    Args:
        derived (DerivedColumns): decoding.derived_columns.

    Returns:
        list[str]: The columns, in this order.
    """
    columns = [name for total, formula in derived.items() for name in [total, *formula["items"]]]
    return list(dict.fromkeys(columns))


def check_formula_columns(derived: DerivedColumns, types: Mapping[str, str]) -> None:
    """Refuse a total or an item that is not a typed column of the input, or is a time of day.

    Args:
        derived (DerivedColumns): decoding.derived_columns.
        types (Mapping[str, str]): The type of every column read (after the columns dropped for missingness).

    Raises:
        ValueError: With one line per column refused (names only).
    """
    problems = []
    for column in formula_columns(derived):
        column_type = types.get(column)
        if column_type is None:
            problems.append(f"{column}: not a typed column of the input files (or dropped for too many missing "
                            "cells, preprocessing.max_missing)")
        elif column_type not in NUMBER_TYPES:
            problems.append(f"{column}: typed {column_type}: a total and its items must be typed "
                            f"{', '.join(NUMBER_TYPES)}")
    if problems:
        raise ValueError(f"{SETTING}:\n  " + "\n  ".join(problems))


def item_numbers(cells: pd.Series, values: Mapping[str, float]) -> tuple[pd.Series, int]:
    """The cells of one column as numbers: a text of `values` is worth its number, a number is itself.

    A text is compared without the spaces around it. Empty cells are missing.

    Args:
        cells (pd.Series): The cells (text as read, or numbers); the missing cells already empty.
        values (Mapping[str, float]): What each text answer is worth ({}: numbers only).

    Returns:
        tuple[pd.Series, int]: The numbers (NaN where missing or unreadable), and how many cells are neither empty,
            nor a text of `values`, nor a number.
    """
    text = cells.map(lambda cell: "" if pd.isna(cell) else str(cell).strip())
    by_text = text.map(lambda t: values.get(t, math.nan)).astype(float)
    by_number = pd.to_numeric(text.where(text != ""), errors="coerce").astype(float)
    numbers = by_text.where(by_text.notna(), by_number)
    return numbers, int(((text != "") & numbers.isna()).sum())


def real_numbers(table: pd.DataFrame, types: Mapping[str, str], derived: DerivedColumns,
                 missing_values: MissingValues) -> pd.DataFrame:
    """The real totals and items as numbers, in original units (missing codes are missing).

    Args:
        table (pd.DataFrame): The merged table, as read (after input.text_to_number).
        types (Mapping[str, str]): The type of every column.
        derived (DerivedColumns): decoding.derived_columns (columns already checked, check_formula_columns).
        missing_values (MissingValues): input.missing_values.

    Returns:
        pd.DataFrame: One column per formula column (formula_columns), same rows as table.

    Raises:
        ValueError: If a cell of a total is not a number, or a cell of an item is neither a number nor a text of
            its values: the columns and their counts, never a cell.
    """
    item_values: dict[str, dict[str, float]] = {}
    for formula in derived.values():
        for item, spec in formula["items"].items():
            item_values[item] = spec["values"]
    numbers, problems = {}, []
    for column in formula_columns(derived):
        values = item_values.get(column, {}) if column not in derived else {}
        cells = blank_missing(table[column], codes_for(missing_values, types[column], column))
        numbers[column], unread = item_numbers(cells, values)
        if unread:
            what = "not a number" if not values else "neither a number nor a text of its values"
            problems.append(f"{column}: {unread} cells are {what}")
    if problems:
        raise ValueError(f"{SETTING}:\n  " + "\n  ".join(problems)
                         + "\n  Give each text its number (in the values of the item, or in input.text_to_number), "
                         "or its missing code (input.missing_values.columns).")
    return pd.DataFrame(numbers, index=table.index)


def formula_values(numbers: pd.DataFrame, formula: TotalFormula) -> pd.Series:
    """constant + sum of weight x item, row by row; missing where an item is missing.

    Args:
        numbers (pd.DataFrame): The items as numbers (at least the items of the formula).
        formula (TotalFormula): One total.

    Returns:
        pd.Series: The total of each row.
    """
    weights = pd.Series({item: spec["weight"] for item, spec in formula["items"].items()}, dtype=float)
    weighted = numbers[list(weights.index)].mul(weights, axis=1)
    return weighted.sum(axis=1, skipna=False) + formula["constant"]


def check_formulas(numbers: pd.DataFrame, derived: DerivedColumns, tolerance: float = TOLERANCE) -> None:
    """Stop unless every real patient with a total and all its items matches its formula.

    Args:
        numbers (pd.DataFrame): The real totals and items (real_numbers).
        derived (DerivedColumns): decoding.derived_columns.
        tolerance (float): The largest difference allowed between a total and its formula.

    Raises:
        ValueError: If no patient has a total and all its items, or one of them does not match: the total and the
            share of patients that match, never a value.
    """
    problems = []
    for total, formula in derived.items():
        computed = formula_values(numbers, formula)
        complete = numbers[total].notna() & computed.notna()
        if not complete.any():
            problems.append(f"{total}: no patient has the total and all its items: the formula cannot be checked")
            continue
        matches = ((numbers[total] - computed).abs() <= tolerance)[complete]
        if not matches.all():
            problems.append(f"{total}: {matches.mean():.1%} of the {int(complete.sum())} patients with the total and "
                            "all its items match the formula (score_formula finds the weights)")
    if problems:
        raise ValueError(f"{SETTING}: the formula does not hold on the real data:\n  " + "\n  ".join(problems))


def check_items_in_output(derived: DerivedColumns, output_columns: Iterable[str]) -> None:
    """Stop if an item is not in the output: the synthetic data would have no value for it.

    Args:
        derived (DerivedColumns): decoding.derived_columns.
        output_columns (Iterable[str]): The columns of the decoded table (trained, or written back).

    Raises:
        ValueError: With the items left out (names only).
    """
    output = set(output_columns)
    absent = list(dict.fromkeys(item for formula in derived.values() for item in formula["items"]
                                if item not in output))
    if absent:
        raise ValueError(f"{SETTING}: items left out of the training, so absent from the synthetic data: "
                         f"{', '.join(absent)} (see the column rules above)")


def derived_numbers(table: pd.DataFrame, derived: DerivedColumns) -> pd.DataFrame:
    """The totals computed from the decoded items, and the items, as numbers.

    Args:
        table (pd.DataFrame): The decoded table (before any text is written back).
        derived (DerivedColumns): metadata.json "derived_columns".

    Returns:
        pd.DataFrame: One column per formula column (formula_columns), same rows as table.

    Raises:
        ValueError: If a decoded item is missing from the table, or holds a cell that is neither a number nor a
            text of its values (the real data was checked, so this means the table does not come from it).
    """
    numbers, problems = {}, []
    for formula in derived.values():
        for item, spec in formula["items"].items():
            if item not in table.columns:
                problems.append(f"{item}: not in the decoded table")
                continue
            numbers[item], unread = item_numbers(table[item], spec["values"])
            if unread:
                problems.append(f"{item}: {unread} cells are neither a number nor a text of its values")
    if problems:
        raise ValueError(f"{SETTING}:\n  " + "\n  ".join(problems))
    items = pd.DataFrame(numbers, index=table.index)
    totals = {total: formula_values(items, formula) for total, formula in derived.items()}
    columns = {column: totals[column] if column in totals else items[column] for column in formula_columns(derived)}
    return pd.DataFrame(columns, index=table.index)
