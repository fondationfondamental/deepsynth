"""deepsynth/preprocessing/infer_data_types.py

Guess the type of every column of the input CSV files, and write them in a types file (YAML), so that
nobody has to type the second row of each file by hand.

    python -m deepsynth.preprocessing.infer_data_types data/my_data.csv -o types.yaml
    python -m deepsynth.preprocessing.infer_data_types data/tables/ -o types.yaml \\
        --id-prefix usubjid --ignore-prefix visitnum --ignore-file visits.csv

In the file, a column is used only if it is listed with a type: to leave one out, write ignore,
delete its line or comment it out.

The input is one CSV, or a folder (every *.csv of the folder). The output has one entry per file: its
columns with a type (cat, ord, continue, heure or ignore), or the word ignore for a whole file. The
format is described in deepsynth/preprocessing/data_types_file.py.

The CSV files are read as the pipeline reads them (same encoding and separator guess, same names row,
same missing values), so the tool sees what the pipeline will see. The tool never prints or writes a
cell value: the comments and the summary hold column names and counts only.

How a column is typed, in this order:
    1. its name starts with --id-prefix (the patient id) or --ignore-prefix       -> ignore
    2. every value is missing (empty, NA, #NOM?, a --missing-code or one of its own) -> ignore
    3. one distinct value                                                         -> ignore
    4. at least 95% of the values look like H:M or HH:MM                          -> heure
    5. every value is a number (a leading "<" is removed, as the pipeline does):
         a "<" value, or a non-integer                                            -> continue
         integers, at most 2 distinct values                                      -> cat
         integers, 3 to --max-ord-levels distinct values                          -> ord (a guess)
         more integer values                                                      -> continue
    6. text, at most --max-categories distinct values                             -> cat
       text, more distinct values (free text)                                     -> ignore

A whole file is ignored when: it matches --ignore-file (it is not even read), it has no column starting
with --id-prefix (it cannot be joined to the patients), or no column is left to model.

Missing cells are decided as in the pipeline (deepsynth/preprocessing/missing_values.py): empty cells and
#NOM? always, plus the codes given with --missing-code (e.g. --missing-code -1). The tool runs before the
types are known, so such a code counts as missing in every column while guessing. A code that means "not
collected" in one column only is given with --column-missing-code (e.g. --column-missing-code my_column=9999): it
is missing in that column only, so it is not counted as a level when that column's type is guessed. In the run
config, input.missing_values then gives the codes of each type, and input.missing_values.columns those of single
columns.

    infer_column_type(values, ...)   the type of one column
    infer_file(path, ...)            the types of the columns of one CSV file
    infer_input(path, ...)           the types of one CSV file or of a folder of them
    format_types_file(results)       the text of the types file
    describe_results(results)        the summary printed by the command line
"""

import argparse
import fnmatch
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from deepsynth.preprocessing.check_input import HEADER_SCAN_ROWS, guess_format
from deepsynth.preprocessing.data_types_file import IGNORE, VALID_TYPES, looks_like_type_row
from deepsynth.preprocessing.missing_values import MissingCode, missing_mask

MAX_ORD_LEVELS = 10          # integers with more distinct values are continuous
MAX_CATEGORIES = 50          # text with more distinct values is free text
TIME_SHARE = 0.95            # share of the values that must look like a time to type a column "heure"
NUMERIC_SHARE = 0.9          # share of numbers above which a text column is reported as "mostly numeric"
HELPER_MAX_VARIABLES = 2     # a file with so few variables left may be a helper table (visits, keys)
LIST_MAX = 8                 # columns listed per line of the summary
TIME_PATTERN = r"^\d{1,2}:\d{2}$"             # H:M or HH:MM, the only time format the pipeline reads
DECIMAL_COMMA_PATTERN = r"^-?\d+,\d+$"        # 3,5


@dataclass(frozen=True)
class Guess:
    """The type given to one column."""
    label: str                  # cat, ord, continue, heure or ignore
    comment: str = ""           # why (counts only, never a cell value)
    uncertain: bool = False     # True if the user should check it


@dataclass
class FileTypes:
    """The types of one CSV file."""
    ignored: str | None = None                                  # why the whole file is ignored (None: it is used)
    columns: dict[str, Guess] = field(default_factory=dict)     # column -> its type
    notes: list[str] = field(default_factory=list)              # things to tell the user about this file


# ---------------------------------------------------------------------------
# One column
# ---------------------------------------------------------------------------


def infer_column_type(values: pd.Series, max_ord_levels: int = MAX_ORD_LEVELS,
                      max_categories: int = MAX_CATEGORIES, missing_codes: tuple[MissingCode, ...] = ()) -> Guess:
    """Guess the type of one column from its values (rules 2 to 6 of the module docstring).

    Args:
        values (pd.Series): The values of the column as text (missing values as NaN).
        max_ord_levels (int): Integer columns with up to this many distinct values are ord.
        max_categories (int): Text columns with up to this many distinct values are cat.
        missing_codes (tuple[MissingCode, ...]): Codes that mean "not collected" (--missing-code); empty
            cells and #NOM? are always missing.

    Returns:
        Guess: The label, and why (counts only).
    """
    present = values[~missing_mask(values, missing_codes)].astype(str).str.strip()
    if present.empty:
        return Guess(IGNORE, "empty")
    distinct = int(present.nunique())
    if distinct == 1:
        return Guess(IGNORE, "constant")
    if present.str.match(TIME_PATTERN).mean() >= TIME_SHARE:
        return Guess("heure")

    numbers = pd.to_numeric(present.str.replace("<", "", regex=False), errors="coerce")
    if numbers.notna().all():
        if present.str.startswith("<").any():
            return Guess("continue", "has values starting with '<'")
        if not (numbers % 1 == 0).all():
            return Guess("continue")
        levels = int(numbers.nunique())
        if levels <= 2:
            return Guess("cat")
        if levels <= max_ord_levels:
            return Guess("ord", f"guess: {levels} integer values", uncertain=True)
        if levels <= 2 * max_ord_levels:
            return Guess("continue", f"check: {levels} integer values, maybe ord", uncertain=True)
        return Guess("continue")

    # text
    notes, uncertain = [], False
    if present.str.match(DECIMAL_COMMA_PATTERN).mean() >= NUMERIC_SHARE:
        notes.append("decimal comma: the pipeline cannot read these numbers, use a dot")
        uncertain = True
    if distinct <= max_categories:
        return Guess("cat", "; ".join(notes), uncertain)
    notes.insert(0, f"text, {distinct} distinct values")
    not_numbers = int(numbers.isna().sum())
    if not_numbers / len(present) <= 1 - NUMERIC_SHARE:
        notes.append(f"mostly numeric ({not_numbers} values are not numbers): maybe continue")
        uncertain = True
    return Guess(IGNORE, "; ".join(notes), uncertain)


# ---------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------


def _read_raw(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Read a CSV as the pipeline does, everything as text.

    No header row, the encoding and the separator guessed, the columns that are empty everywhere
    dropped, "#NOM?" (an Excel error) turned into a missing value.

    Args:
        path (str): The CSV file.
        nrows (int | None): Read only this many rows (None: all).

    Returns:
        pd.DataFrame: The cells of the file, column by column.

    Raises:
        ValueError: If the file is empty or cannot be read as a CSV.
    """
    enc, sep = guess_format(path)
    try:
        raw = pd.read_csv(path, header=None, sep=sep, engine="c", low_memory=False, encoding=enc,
                          encoding_errors="replace", dtype=str, nrows=nrows)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"{path}: the file is empty") from e
    except (pd.errors.ParserError, UnicodeError) as e:
        raise ValueError(f"{path}: cannot be read as a CSV ({e})") from e
    return raw.mask(raw == "#NOM?").dropna(axis=1, how="all")


def _find_names(path: str, raw: pd.DataFrame) -> tuple[int, list[int], list[str]]:
    """Find the names row: the first row with more than one non-empty cell.

    Args:
        path (str): The CSV file, for the error message.
        raw (pd.DataFrame): Its cells (see _read_raw).

    Returns:
        tuple[int, list[int], list[str]]: The index of the names row, the position of each named column,
            and the names (lower-cased, stripped). A column with no name is left out.

    Raises:
        ValueError: If there is no names row.
    """
    counts = raw.notna().sum(axis=1).tolist()
    header = next((i for i, n in enumerate(counts) if n > 1), None)
    if header is None:
        raise ValueError(f"{path}: no names row found (the first row with more than one non-empty cell)")
    positions, names = [], []
    for position, cell in enumerate(raw.iloc[header]):
        if not pd.isna(cell) and str(cell).strip():
            positions.append(position)
            names.append(str(cell).strip().lower())
    return header, positions, names


def _read_data(path: str) -> tuple[pd.DataFrame, dict[str, str] | None, int]:
    """Read a CSV: the data under the names row, and the type row if there is one.

    Args:
        path (str): The CSV file.

    Returns:
        tuple[pd.DataFrame, dict[str, str] | None, int]: The data (one column per named column), the
            type row as {column: cell} (None if the row under the names is not a type row), and the
            number of columns with no name (left out).

    Raises:
        ValueError: If the file cannot be read, has no names row, or two columns have the same name.
    """
    raw = _read_raw(path)
    header, positions, names = _find_names(path, raw)
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"{path}: these column names are used twice, rename them: {duplicates}")
    under = raw.iloc[header + 1] if header + 1 < len(raw) else None
    has_type_row = under is not None and looks_like_type_row(under.iloc[positions])
    existing = None
    if has_type_row:
        existing = {n: ("" if pd.isna(c) else str(c).strip().lower())
                    for n, c in zip(names, under.iloc[positions])}
    data = raw.iloc[header + (2 if has_type_row else 1):, positions]
    data.columns = names
    return data, existing, raw.shape[1] - len(positions)


def _clean(label: str) -> str:
    """A type cell, shortened and on one line, to quote it in a comment.

    Args:
        label (str): The cell.

    Returns:
        str: At most 20 characters, without line breaks.
    """
    return " ".join(label.split())[:20]


def _guess_column(column: str, values: pd.Series, existing: dict[str, str] | None, id_prefix: str | None,
                  ignore_prefixes: list[str], max_ord_levels: int, max_categories: int,
                  missing_codes: tuple[MissingCode, ...]) -> Guess:
    """The type of one column: from the file's own type row, from its name, or from its values.

    Args:
        column (str): The column name (lower-cased).
        values (pd.Series): Its values as text.
        existing (dict[str, str] | None): The file's type row to copy (None: infer).
        id_prefix (str | None): Name prefix of the patient id.
        ignore_prefixes (list[str]): Name prefixes of the other columns to ignore.
        max_ord_levels (int): See infer_column_type.
        max_categories (int): See infer_column_type.
        missing_codes (tuple[MissingCode, ...]): See infer_column_type.

    Returns:
        Guess: The type and why.
    """
    if existing is not None:
        label = existing[column]
        if label in VALID_TYPES:
            return Guess(label, "from the file")
        if label == "":
            return Guess(IGNORE, "empty type cell in the file")
        guess = infer_column_type(values, max_ord_levels, max_categories, missing_codes)
        return Guess(guess.label, f"the file says '{_clean(label)}'; " + guess.comment, uncertain=True)
    if id_prefix and column.startswith(id_prefix):
        return Guess(IGNORE, "patient id")
    if any(column.startswith(p) for p in ignore_prefixes):
        return Guess(IGNORE, "prefix to ignore")
    return infer_column_type(values, max_ord_levels, max_categories, missing_codes)


def infer_file(path: str, id_prefix: str | None = None, ignore_prefixes: tuple[str, ...] = (),
               keep_existing: bool = False, max_ord_levels: int = MAX_ORD_LEVELS,
               max_categories: int = MAX_CATEGORIES, missing_codes: tuple[MissingCode, ...] = (),
               column_missing_codes: Mapping[str, tuple[MissingCode, ...]] | None = None) -> FileTypes:
    """Guess the types of the columns of one CSV file.

    Args:
        path (str): The CSV file.
        id_prefix (str | None): Name prefix of the patient id: that column is ignored, and a file with
            no such column is ignored as a whole.
        ignore_prefixes (tuple[str, ...]): Name prefixes of other columns to ignore (e.g. the visit key).
        keep_existing (bool): If the file has a type row, copy its labels (an empty cell is ignore)
            instead of guessing. Without it, that row is skipped.
        max_ord_levels (int): See infer_column_type.
        max_categories (int): See infer_column_type.
        missing_codes (tuple[MissingCode, ...]): Codes missing in every column (see infer_column_type).
        column_missing_codes (Mapping[str, tuple[MissingCode, ...]] | None): column (lower case) -> codes missing in
            that column only, added to missing_codes (None: none).

    Returns:
        FileTypes: The types of the columns, or why the whole file is ignored.

    Raises:
        ValueError: If the file cannot be read, has no names row, or two columns have the same name.
    """
    id_prefix = id_prefix.lower() if id_prefix else None
    prefixes = [p.lower() for p in ignore_prefixes]
    if id_prefix:
        _, _, names = _find_names(path, _read_raw(path, nrows=HEADER_SCAN_ROWS))
        if not any(n.startswith(id_prefix) for n in names):
            return FileTypes(ignored=f"no column starting with '{id_prefix}'")

    data, existing, unnamed = _read_data(path)
    result = FileTypes()
    if unnamed:
        result.notes.append(f"{unnamed} column(s) with no name were left out")
    if existing is not None and not keep_existing:
        result.notes.append("the row under the names is a type row: skipped (--keep-existing copies it)")
        existing = None
    own_codes = column_missing_codes or {}
    for column in data.columns:
        codes = (*missing_codes, *own_codes.get(column, ()))
        result.columns[column] = _guess_column(column, data[column], existing, id_prefix, prefixes,
                                               max_ord_levels, max_categories, codes)
    if all(g.label == IGNORE for g in result.columns.values()):
        result.ignored = "no column left to model"
    return result


def list_csv_files(path: str) -> list[str]:
    """The CSV files to read: the file itself, or every *.csv of a folder (not its sub-folders).

    Args:
        path (str): A CSV file or a folder.

    Returns:
        list[str]: The paths, sorted by name.

    Raises:
        ValueError: If the path does not exist, or is a folder without any .csv file.
    """
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        raise ValueError(f"{path}: no such file or folder")
    files = sorted(f for f in os.listdir(path) if f.endswith(".csv"))
    if not files:
        raise ValueError(f"{path}: no .csv file in this folder")
    return [os.path.join(path, f) for f in files]


def infer_input(path: str, ignore_files: tuple[str, ...] = (), **options: object) -> dict[str, FileTypes]:
    """Guess the types of one CSV file, or of every CSV file of a folder.

    Args:
        path (str): A CSV file or a folder.
        ignore_files (tuple[str, ...]): File names (patterns allowed, e.g. "visit*.csv") to ignore
            without reading them.
        **options (object): The options of infer_file (id_prefix, ignore_prefixes, keep_existing,
            max_ord_levels, max_categories, missing_codes, column_missing_codes).

    Returns:
        dict[str, FileTypes]: For each file name (in the order of the folder), its types.

    Raises:
        ValueError: If a path is not found or a file cannot be read (see infer_file, list_csv_files).
    """
    patterns = [p.lower() for p in ignore_files]
    results = {}
    for file_path in list_csv_files(path):
        name = os.path.basename(file_path)
        if any(fnmatch.fnmatchcase(name.lower(), p) for p in patterns):
            results[name] = FileTypes(ignored="--ignore-file")
        else:
            results[name] = infer_file(file_path, **options)
    return results


# ---------------------------------------------------------------------------
# The types file and the summary
# ---------------------------------------------------------------------------


def _quote(text: str) -> str:
    """A name as a double-quoted YAML text (so that no, yes or null stay text).

    Args:
        text (str): A file or column name.

    Returns:
        str: The quoted text.
    """
    return json.dumps(text, ensure_ascii=False)


def format_types_file(results: dict[str, FileTypes]) -> str:
    """The text of the types file.

    Args:
        results (dict[str, FileTypes]): The types of each file.

    Returns:
        str: The YAML, with the reason of each guess as a comment.
    """
    lines = [
        "# Types of the input columns: cat | ord | continue | heure | ignore",
        f"# A column is used only if it is listed with a type. To leave one out, write {IGNORE}, delete its line",
        "# or comment it out (#). The same holds for a file: it is not used as a data table.",
        "# Guessed by deepsynth/preprocessing/infer_data_types.py: check the lines that have a comment, then edit freely.",
    ]
    for name, file in results.items():
        lines.append("")
        if file.ignored is not None:
            lines.append(f"{_quote(name)}: {IGNORE}   # {file.ignored}")
            continue
        lines.append(f"{_quote(name)}:")
        entries = [(f"  {_quote(column)}: {guess.label}", guess.comment) for column, guess in file.columns.items()]
        width = max(len(entry) for entry, _ in entries) + 3
        lines += [entry.ljust(width) + f"# {comment}" if comment else entry for entry, comment in entries]
    return "\n".join(lines) + "\n"


def _listed(items: list[str]) -> str:
    """At most LIST_MAX items, then "+N more".

    Args:
        items (list[str]): The items.

    Returns:
        str: The items joined by commas.
    """
    shown = ", ".join(items[:LIST_MAX])
    return shown + (f", +{len(items) - LIST_MAX} more" if len(items) > LIST_MAX else "")


def describe_results(results: dict[str, FileTypes]) -> str:
    """The summary printed after the types are written: one block per file.

    Args:
        results (dict[str, FileTypes]): The types of each file.

    Returns:
        str: The lines to print (column names and counts only, no cell value).
    """
    width = max(len(name) for name in results)
    lines = []
    for name, file in results.items():
        if file.ignored is not None:
            lines.append(f"{name:<{width}} : ignored ({file.ignored})")
            continue
        counts = [f"{n} {label}" for label in (*VALID_TYPES, IGNORE)
                  if (n := sum(g.label == label for g in file.columns.values()))]
        line = f"{name:<{width}} : {len(file.columns)} columns -> " + ", ".join(counts)
        variables = sum(g.label != IGNORE for g in file.columns.values())
        if variables <= HELPER_MAX_VARIABLES:
            line += (f"   <- only {variables} variable(s) left: a helper table? "
                     f"use --ignore-file or edit the YAML")
        lines.append(line)
        ignored = [f"{c} ({g.comment})" if g.comment else c for c, g in file.columns.items() if g.label == IGNORE]
        if ignored:
            lines.append(f"    ignored  : {_listed(ignored)}")
        check = [f"{c} ({g.comment})" if g.comment else c for c, g in file.columns.items() if g.uncertain]
        if check:
            lines.append(f"    to check : {_listed(check)}")
        lines += [f"    note     : {note}" for note in file.notes]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_column_codes(items: list[str]) -> dict[str, tuple[str, ...]]:
    """The --column-missing-code options: each "COLUMN=CODE", a column given several times gets several codes.

    Args:
        items (list[str]): The values given, e.g. ["my_column=9999", "my_column=NR"].

    Returns:
        dict[str, tuple[str, ...]]: column (lower case, as the names are read) -> its codes.

    Raises:
        ValueError: If an item has no "=", no column or no code.
    """
    codes: dict[str, list[str]] = {}
    for item in items:
        column, sep, code = item.partition("=")
        column, code = column.strip().lower(), code.strip()
        if not sep or not column or not code:
            raise ValueError(f"--column-missing-code {item!r}: expected COLUMN=CODE, e.g. my_column=9999")
        codes.setdefault(column, []).append(code)
    return {column: tuple(c) for column, c in codes.items()}


def unknown_code_columns(results: dict[str, FileTypes], columns: Mapping[str, tuple[str, ...]]) -> list[str]:
    """The columns given to --column-missing-code that are in no file read.

    Args:
        results (dict[str, FileTypes]): The types found (see infer_input).
        columns (Mapping[str, tuple[str, ...]]): column -> codes (see parse_column_codes).

    Returns:
        list[str]: The unknown columns, sorted.
    """
    seen = {column for types in results.values() for column in types.columns}
    return sorted(set(columns) - seen)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv (list[str] | None): The arguments (None: sys.argv).

    Returns:
        argparse.Namespace: The options (see the --help).
    """
    parser = argparse.ArgumentParser(
        description="Guess the type of every column of CSV files and write them in a types file (YAML).")
    parser.add_argument("path", help="a CSV file, or a folder (every .csv file of it)")
    parser.add_argument("-o", "--output", required=True, help="the types file to write (YAML)")
    parser.add_argument("--id-prefix", metavar="PREFIX",
                        help="name prefix of the patient id column: it is ignored, and a file without it is ignored")
    parser.add_argument("--ignore-prefix", action="append", default=[], metavar="PREFIX",
                        help="ignore the columns whose name starts with this, e.g. the visit key (repeatable)")
    parser.add_argument("--ignore-file", action="append", default=[], metavar="NAME",
                        help="ignore a whole file without reading it, e.g. visits.csv or 'visit*.csv' (repeatable)")
    parser.add_argument("--keep-existing", action="store_true",
                        help="copy the labels of the type row of a file that already has one (instead of guessing)")
    parser.add_argument("--missing-code", action="append", default=[], metavar="CODE",
                        help="a code that means 'not collected' in your files, e.g. -1 (repeatable); empty cells "
                             "and #NOM? are always missing")
    parser.add_argument("--column-missing-code", action="append", default=[], metavar="COLUMN=CODE",
                        help="a code that means 'not collected' in one column only, e.g. my_column=9999 "
                             "(repeatable); added to the --missing-code codes for that column")
    parser.add_argument("--force", action="store_true", help="overwrite the output file if it exists")
    parser.add_argument("--max-ord-levels", type=int, default=MAX_ORD_LEVELS, metavar="N",
                        help=f"integer columns with up to N distinct values are ord (default {MAX_ORD_LEVELS})")
    parser.add_argument("--max-categories", type=int, default=MAX_CATEGORIES, metavar="N",
                        help=f"text columns with up to N distinct values are cat (default {MAX_CATEGORIES})")
    args = parser.parse_args(argv)
    if args.max_ord_levels < 2 or args.max_categories < 2:
        parser.error("--max-ord-levels and --max-categories must be at least 2")
    try:
        args.column_missing_codes = parse_column_codes(args.column_missing_code)
    except ValueError as e:
        parser.error(str(e))
    return args


def main(argv: list[str] | None = None) -> None:
    """Guess the types, write the types file and print the summary.

    Args:
        argv (list[str] | None): The command-line arguments (None: sys.argv).

    Raises:
        SystemExit: If the output exists (and no --force), an input file cannot be read, or a column of
            --column-missing-code is in no file read.
    """
    args = parse_args(argv)
    if os.path.exists(args.output) and not args.force:
        sys.exit(f"error: {args.output} already exists: it may hold your edits. Use --force to overwrite it.")
    try:
        results = infer_input(
            args.path, tuple(args.ignore_file), id_prefix=args.id_prefix,
            ignore_prefixes=tuple(args.ignore_prefix), keep_existing=args.keep_existing,
            max_ord_levels=args.max_ord_levels, max_categories=args.max_categories,
            missing_codes=tuple(args.missing_code), column_missing_codes=args.column_missing_codes)
        unknown = unknown_code_columns(results, args.column_missing_codes)
        if unknown:
            raise ValueError(f"--column-missing-code: {', '.join(unknown)}: no such column in the files read (names "
                             "are compared in lower case; files left out with --ignore-file or without an "
                             "--id-prefix column are not read). Nothing was written.")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(format_types_file(results))
    except (ValueError, OSError) as e:
        sys.exit(f"error: {e}")
    print(describe_results(results))
    print(f"\nTypes written to {args.output}.")
    print("Check the columns listed under 'to check', then edit the file: delete or comment out the columns you do not use.")


if __name__ == "__main__":
    main()
