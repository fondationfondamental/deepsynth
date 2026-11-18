"""deepsynth/preprocessing/data_types_file.py

The types file: a YAML that gives the type of every column of the input CSV files. It is written by
deepsynth/preprocessing/infer_data_types.py (and can be edited by hand).

    "demography.csv":              one entry per CSV file, named after the file
      "usubjid": ignore            one line per column: cat, ord, continue, heure, or ignore
      "sex": cat
      "age": continue
    "visits.csv": ignore           a whole file can be ignored: it is not used as a data table

"ignore" is explicit: an empty value is an error, so a column or a file is never left out by accident.
Column names are written in double quotes (YAML reads a bare no, yes or null as a boolean or null).

    read_types_file(path)          the types file as {file name: {column: type}}, checked
    looks_like_type_row(cells)     whether a row of a CSV is a row of type labels (cat, ord, ...)
    check_csv_against_types(...)   the problems between one CSV and its entry of the types file
                                   (used by the dry run and by build_dataset, so they cannot disagree)
"""

from typing import Iterable

import yaml

VALID_TYPES = ("cat", "ord", "continue", "heure")   # the type labels of the input format
IGNORE = "ignore"                                   # the label of a column or a file that is not used


def _is_empty(cell: object) -> bool:
    """Whether a cell of a CSV is empty (missing or only spaces).

    Args:
        cell (object): A cell as read by pandas (text, NaN or None).

    Returns:
        bool: True if the cell is missing or blank.
    """
    return cell is None or (isinstance(cell, float) and cell != cell) or str(cell).strip() == ""


def looks_like_type_row(cells: Iterable[object]) -> bool:
    """Whether a row is a row of type labels: at least half of its non-empty cells are type labels.

    The patient id has no type, so its cell may be empty. A typo in one label (",cat,continu,ord")
    does not hide the row: it would otherwise be read as a patient. A patient row never has that many
    cells equal to cat, ord, continue or heure.

    Args:
        cells (Iterable[object]): The cells of one row of a CSV.

    Returns:
        bool: True for a type row such as ",cat,continue,ord".
    """
    texts = [str(c).strip().lower() for c in cells if not _is_empty(c)]
    return bool(texts) and 2 * sum(t in VALID_TYPES for t in texts) >= len(texts)


def _read_columns(where: str, entry: dict, problems: list[str]) -> dict[str, str]:
    """The columns of one file entry: {column: type}, with every problem appended to problems.

    Args:
        where (str): "<types file>: <csv file>", for the messages.
        entry (dict): The YAML mapping of the file: column name -> type label.
        problems (list[str]): The problems found, appended to.

    Returns:
        dict[str, str]: Column (lower-cased, stripped) -> label (cat, ord, continue, heure or ignore).
    """
    columns: dict[str, str] = {}
    for column, label in entry.items():
        if not isinstance(column, str):
            problems.append(f"{where}: the column name {column!r} is not text: put it in double quotes")
            continue
        name = column.strip().lower()
        if label is None:
            problems.append(f"{where}: '{column}' has no type: write one of "
                            f"{', '.join(VALID_TYPES)}, or {IGNORE}")
            continue
        text = str(label).strip().lower()
        if text not in (*VALID_TYPES, IGNORE):
            problems.append(f"{where}: '{column}' has the type {label!r}: expected one of "
                            f"{', '.join(VALID_TYPES)}, or {IGNORE}")
        elif name in columns:
            problems.append(f"{where}: the column '{name}' is listed twice")
        else:
            columns[name] = text
    return columns


def read_types_file(path: str) -> dict[str, dict[str, str] | None]:
    """Read and check a types file.

    Args:
        path (str): The YAML types file.

    Returns:
        dict[str, dict[str, str] | None]: For each CSV file name: {column: type} (the column names
            lower-cased and stripped, the types cat, ord, continue, heure or ignore), or None if the
            whole file is ignored.

    Raises:
        ValueError: If the file cannot be read, is not valid YAML, or has a problem (every problem is
            listed in the message): an empty or unknown type, a file with no column, a column name
            that is not text, a column listed twice.
    """
    try:
        with open(path, encoding="utf-8-sig") as f:
            raw = yaml.safe_load(f)
    except OSError as e:
        raise ValueError(f"{path}: cannot be read ({e.strerror})") from e
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: not valid YAML ({e})") from e
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected one entry per CSV file (file name, then its columns), or 'ignore'")

    problems: list[str] = []
    result: dict[str, dict[str, str] | None] = {}
    for file_name, entry in raw.items():
        where = f"{path}: {file_name}"
        if not isinstance(file_name, str):
            problems.append(f"{path}: the file name {file_name!r} is not text: put it in double quotes")
        elif isinstance(entry, str) and entry.strip().lower() == IGNORE:
            result[file_name] = None
        elif isinstance(entry, dict) and entry:
            result[file_name] = _read_columns(where, entry, problems)
        else:
            problems.append(f"{where}: expected the columns of the file (name: type), or '{IGNORE}' "
                            "to skip the whole file")
    if problems:
        raise ValueError("\n".join(problems))
    return result


def check_csv_against_types(where: str, names: list[str], row_under_names: Iterable[object],
                            listed: dict[str, str]) -> list[str]:
    """The problems between one CSV and its entry of the types file.

    - A column listed in the types file that is not a column of the CSV: almost always a typo, and the
      column meant to be used would be missing.
    - The row under the column names is still a type row: with a types file that row is data, so it
      would be read as one more patient.

    Args:
        where (str): The CSV, for the messages (e.g. "demography.csv").
        names (list[str]): Its column names (lower-cased, stripped).
        row_under_names (Iterable[object]): The cells of the row right under the names.
        listed (dict[str, str]): Its entry of the types file: column -> type (see read_types_file).

    Returns:
        list[str]: One message per problem (empty if none).
    """
    present = set(names)
    problems = [f"{where}: '{column}' is in the types file but is not a column of the file (typo?)"
                for column in listed if column not in present]
    if looks_like_type_row(row_under_names):
        problems.append(f"{where}: the row under the column names is a type row. With a types file this row "
                        "is read as a patient: delete it from the CSV, or set input.types_file to null")
    return problems
