"""deepsynth/preprocessing/text_to_number.py

Text cells in the number columns (continue and ord) of the input files.

A number column can hold text beside its numbers: a value beyond a limit (">60"), a number with its label
("0 = never"), an ordered answer written in words ("last year"), or a number with a decimal comma ("0,85").
Read as numbers, these cells are lost (they become missing) or misplaced (the levels of an ord column are sorted as
text: 0, 1, 10, 2).

TEMPORARY: DeepSynth does not clean data. The data should be cleaned upstream, by the quality control of the data,
before DeepSynth reads it. input.text_to_number and input.decimal_comma exist only so that a run can read the same
uncleaned input as earlier runs and be compared with them; they will be removed. What stays for good is the alert,
input.unread_text: stop, which stops build_dataset and names the columns that still hold text, without changing or
printing any value.

    input:
      text_to_number:              # TEMPORARY: what each text answer is worth ({} = none)
        <column a>: {">60": 61}
        <column b>: {"last week": 1, "last year": 2}
      decimal_comma: false         # TEMPORARY: true = "0,85" is 0.85
      unread_text: legacy          # legacy (as before) | stop

- A text is compared without the spaces around it. Its cell becomes the number, written as text ("61", "0.5"), so the
  rest of the pipeline reads it as any other number. This happens before the column rules and the encoding.
- With decimal_comma, a cell made of digits, one comma and digits ("0,85", "-3,2") becomes "0.85"; a cell with a comma
  and a point ("1.000,5") is never converted.
- A text left that is not a number is "unread": in a continue column it becomes missing (a leading "<" is removed, as
  before: "<5" is read as 5), in an ord column every level is sorted as text. legacy prints the columns and their
  counts; stop raises an error with them. Neither ever shows the text.
- decode_dataset writes the text back in place of its number, unless the real data also held that number written as a
  number (then the number is written). Several spellings of one answer can have the same number ("71-80" and
  "71 - 80"): the first one listed that the data holds is written back.

    text_to_number_from_config(block)                                    input.text_to_number as plain dicts
    check_text_columns(text_to_number, types, dropped, missing_values)   refuse a map that cannot be applied
    read_number_answers(table, types, text_to_number, decimal_comma, missing_values)   apply it, in place
    written_back_texts(texts, found, written)                            number -> the text decode_dataset writes back
    check_unread_text(unread, setting)                                   alert, or stop, on the text left
    written_as_text_record(reading, columns)                             what decode_dataset writes back
"""

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace

import pandas as pd

from deepsynth.preprocessing.missing_values import MissingValues, codes_for, missing_mask

NUMBER_TYPES = ("continue", "ord")             # the column types whose text cells can be read as numbers
COLUMN_TYPES = ("cat", "ord", "continue", "heure")   # the types of the input format
UNREAD_TEXT = ("legacy", "stop")               # input.unread_text
DECIMAL_COMMA = re.compile(r"[+-]?\d+,\d+")    # digits, one comma, digits: the whole cell

TextMap = Mapping[str, Mapping[str, float]]    # column -> text -> the number it is worth


@dataclass
class NumberReading:
    """What read_number_answers did to the number columns (names and counts; numbers and texts of the config only)."""
    mapped: dict[str, int] = field(default_factory=dict)           # column -> cells read through text_to_number
    commas: dict[str, int] = field(default_factory=dict)           # column -> cells read with a decimal comma
    unread: dict[str, tuple[str, int]] = field(default_factory=dict)   # column -> (type, cells still text)
    written_as_text: dict[str, dict[str, str]] = field(default_factory=dict)   # column -> number -> text to write back


def number_as_cell(number: float) -> str:
    """A number written as a cell of the input: "61" for a whole number, "0.85" otherwise.

    Whole numbers are written without ".0" so that a mapped "0 = never" and a cell "0" are the same level.

    Args:
        number (float): The number.

    Returns:
        str: Its text.
    """
    return str(int(number)) if float(number).is_integer() else repr(float(number))


def text_to_number_from_config(block: SimpleNamespace) -> dict[str, dict[str, float]]:
    """input.text_to_number of the loaded config as plain dicts (the loaded config turns them into attributes).

    Args:
        block (SimpleNamespace): cfg.input.text_to_number.

    Returns:
        dict[str, dict[str, float]]: column -> text -> number.
    """
    return {column: {text: float(number) for text, number in vars(texts).items()}
            for column, texts in vars(block).items()}


def check_text_columns(text_to_number: TextMap, types: Mapping[str, str], dropped: Iterable[str],
                       missing_values: MissingValues) -> None:
    """Refuse a text map that cannot be applied to the input.

    Args:
        text_to_number (TextMap): input.text_to_number.
        types (Mapping[str, str]): The type of every typed column read (the patient id has none).
        dropped (Iterable[str]): The typed columns dropped for missingness: they exist, their map is not used.
        missing_values (MissingValues): input.missing_values.

    Raises:
        ValueError: If a column is not a typed column of the input, is not continue or ord, or if a text or a number
            of a column is one of its missing codes (only names and the config's texts are shown, never the data).
    """
    dropped = set(dropped)
    problems = []
    for column, texts in text_to_number.items():
        column_type = types.get(column)
        if column_type not in COLUMN_TYPES:
            if column not in dropped:        # a dropped column exists: its map is simply not used
                problems.append(f"{column}: not a typed column of the input files (names are compared in lower case)")
            continue
        if column_type not in NUMBER_TYPES:
            problems.append(f"{column}: a {column_type} column; text answers are read as numbers in continue and ord "
                            "columns only")
            continue
        codes = codes_for(missing_values, column_type, column)
        cells = pd.Series([*texts, *(number_as_cell(n) for n in texts.values())], dtype=object)
        clashing = cells[missing_mask(cells, codes)].tolist()
        if clashing:
            problems.append(f"{column}: {', '.join(repr(c) for c in clashing)}: also a missing code of the column "
                            "(input.missing_values). A text that means 'unknown' is a missing code, not a number")
    if problems:
        raise ValueError("input.text_to_number:\n  " + "\n  ".join(problems))


def written_back_texts(texts: Mapping[str, float], found: set[str], written: pd.Series) -> dict[str, str]:
    """The text to write back in place of each number of one column: the first text listed that the data holds.

    A number that the data also holds written as a number is not written back (the number stays).

    Args:
        texts (Mapping[str, float]): The column's texts (spaces around removed) and their numbers, in config order.
        found (set[str]): The texts that the column's cells hold.
        written (pd.Series): The column's other observed cells, as numbers (NaN where not a number).

    Returns:
        dict[str, str]: Number (as a cell, see number_as_cell) -> its text.
    """
    numbers_to_text: dict[str, str] = {}
    for text, number in texts.items():
        if text in found and not written.eq(float(number)).any():
            numbers_to_text.setdefault(number_as_cell(number), text)
    return numbers_to_text


def read_number_answers(table: pd.DataFrame, types: Mapping[str, str], text_to_number: TextMap,
                        decimal_comma: bool, missing_values: MissingValues) -> NumberReading:
    """Read the text answers of the continue and ord columns as numbers, in place, and count the text left.

    A cell that is neither a listed text nor a decimal comma (when decimal_comma) is not changed, so with an empty map
    and decimal_comma false the table is unchanged.

    Args:
        table (pd.DataFrame): The merged input table, raw cells (see build_dataset.read_input). Changed in place.
        types (Mapping[str, str]): column -> type; only the continue and ord columns of the table are read.
        text_to_number (TextMap): input.text_to_number.
        decimal_comma (bool): input.decimal_comma.
        missing_values (MissingValues): input.missing_values (missing cells are never text left).

    Returns:
        NumberReading: The cells read, the text left, and the numbers to write back as text.
    """
    reading = NumberReading()
    for column, column_type in types.items():
        if column_type not in NUMBER_TYPES or column not in table.columns:
            continue
        values = table[column]
        observed = ~missing_mask(values, codes_for(missing_values, column_type, column))
        cells = values[observed].astype(str).str.strip()
        texts = {str(text).strip(): number for text, number in text_to_number.get(column, {}).items()}
        is_mapped = cells.isin(list(texts))
        is_comma = (~is_mapped & cells.str.fullmatch(DECIMAL_COMMA)) if decimal_comma else pd.Series(False, cells.index)
        # A number also written as a number in the real data is written back as a number, not as its text
        plain = cells[~is_mapped].where(~is_comma[~is_mapped], cells[~is_mapped].str.replace(",", ".", regex=False))
        written = pd.to_numeric(plain, errors="coerce")
        found = set(cells[is_mapped])
        reading.written_as_text[column] = written_back_texts(texts, found, written)
        if is_mapped.any():
            table.loc[cells.index[is_mapped], column] = cells[is_mapped].map(lambda t: number_as_cell(texts[t]))
            reading.mapped[column] = int(is_mapped.sum())
        if is_comma.any():
            table.loc[cells.index[is_comma], column] = cells[is_comma].str.replace(",", ".", regex=False)
            reading.commas[column] = int(is_comma.sum())
        left = table.loc[cells.index, column].astype(str).str.strip()
        if column_type == "continue":                  # "<5" is read as 5 (continuous_to_numeric)
            left = left.str.replace("<", "", regex=False)
        unread = int(pd.to_numeric(left, errors="coerce").isna().sum())
        if unread:
            reading.unread[column] = (column_type, unread)
    reading.written_as_text = {c: m for c, m in reading.written_as_text.items() if m}
    return reading


def describe_reading(reading: NumberReading) -> str:
    """The lines printed about the text read as numbers (names and counts only).

    Args:
        reading (NumberReading): See read_number_answers.

    Returns:
        str: The lines, or "" if no cell was read through text_to_number or decimal_comma.
    """
    lines = [f"  {c}: {n} text answers read as numbers (input.text_to_number)" for c, n in reading.mapped.items()]
    lines += [f"  {c}: {n} numbers with a decimal comma (input.decimal_comma)" for c, n in reading.commas.items()]
    if not lines:
        return ""
    return "\n".join(["Text cells read as numbers (TEMPORARY settings: clean the data upstream instead):", *lines])


def check_unread_text(unread: Mapping[str, tuple[str, int]], setting: str) -> None:
    """Alert on the text left in the number columns (legacy), or stop (stop). The text itself is never shown.

    Args:
        unread (Mapping[str, tuple[str, int]]): column -> (type, cells still text), see read_number_answers.
        setting (str): input.unread_text, "legacy" or "stop".

    Raises:
        ValueError: With stop, if a column still holds text.
    """
    if not unread:
        return
    lines = [f"  {c} ({t}): {n} cells" for c, (t, n) in unread.items()]
    effect = ("continue: such a cell is read as missing; ord: the levels of the column are sorted as text, not as "
              "numbers")
    advice = ("Clean these cells in the data, or give each text its missing code in input.missing_values.columns. "
              "To see the texts in your terminal only: python -m deepsynth.analysis.text_answers --config <config>")
    if setting == "stop":
        raise ValueError("input.unread_text: stop: these number columns hold text that is not a number "
                         f"({effect}):\n" + "\n".join(lines) + f"\n{advice}")
    print(f"WARNING: these number columns hold text that is not a number ({effect}):\n" + "\n".join(lines)
          + f"\n  {advice}\n  input.unread_text: stop makes this an error.")


def written_as_text_record(reading: NumberReading, columns: Iterable[str]) -> dict[str, dict[str, str]]:
    """The numbers decode_dataset writes back as their text, for the columns of the processed dataset only.

    Args:
        reading (NumberReading): See read_number_answers.
        columns (Iterable[str]): The continue and ord columns kept in the processed dataset.

    Returns:
        dict[str, dict[str, str]]: column -> number (as text) -> its text; empty if none.
    """
    kept = set(columns)
    return {c: m for c, m in reading.written_as_text.items() if c in kept}


def write_texts_back(values: pd.Series, numbers_to_text: Mapping[str, str]) -> pd.Series:
    """The decoded values of one column with each listed number replaced by its text (decode_dataset).

    A decoded value is the number when it equals it up to rounding errors (relative 1e-9).

    Args:
        values (pd.Series): The decoded values (numbers, or numbers written as text; missing as NaN or None).
        numbers_to_text (Mapping[str, str]): number (as text) -> its text (metadata "written_as_text").

    Returns:
        pd.Series: A copy, object type, with the texts written back.
    """
    out = values.astype(object).copy()
    numbers = pd.to_numeric(values, errors="coerce")
    for number, text in numbers_to_text.items():
        target = float(number)
        same = numbers.map(lambda v: not math.isnan(v) and math.isclose(v, target, rel_tol=1e-9, abs_tol=1e-12))
        out[same.astype(bool)] = text
    return out
