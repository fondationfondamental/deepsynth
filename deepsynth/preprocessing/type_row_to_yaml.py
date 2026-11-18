"""deepsynth/preprocessing/type_row_to_yaml.py

Move the type row (row 2) of CSV files that already have one into the types file, so that results
produced with those CSVs are reproduced exactly with the types file.

    python -m deepsynth.preprocessing.type_row_to_yaml data/my_tables --types types.yaml
    python -m deepsynth.preprocessing.type_row_to_yaml data/my_data.csv --types types.yaml

Run deepsynth.preprocessing.infer_data_types first: types.yaml then holds a detected type for every
column. For each CSV that has a type row, this script:
    - writes <name>_duplicate.csv next to it: the same file without the type row (every other line is
      kept byte for byte); the original is not changed;
    - replaces the entry of <name>.csv in types.yaml by an entry for <name>_duplicate.csv, where
        a column typed in row 2 is listed with the type of row 2 (it wins over the detected type:
            that is the type the published results used);
        a column with an empty cell in row 2 is commented out, with its detected type inside the
            comment (visible, not used: uncomment it to use it).
A CSV without a type row (a visit table, for example) is left as it is. A cell of a type row that is not
a type label stops the script before anything is written. In types.yaml only the entries of the moved
CSVs change: every other entry is kept as it is written, comments included.

    find_type_row(path)               the type row of one CSV, and its line number
    duplicate_entry(...)              the lines of the types file for one CSV
    split_entries(text)               the entries of the types file, as written (to keep them unchanged)
    main()                            the command line
"""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass

import yaml

from deepsynth.preprocessing.check_input import HEADER_SCAN_ROWS, guess_format
from deepsynth.preprocessing.data_types_file import IGNORE, VALID_TYPES, looks_like_type_row, read_types_file
from deepsynth.preprocessing.infer_data_types import list_csv_files

DUPLICATE_SUFFIX = "_duplicate"      # demography.csv -> demography_duplicate.csv


@dataclass
class TypeRow:
    """The type row of one CSV."""
    line: int                        # index of the type row among the lines of the file
    types: dict[str, str]            # column name (lower-cased, stripped) -> its cell ("" if empty)


def _cells(line: bytes, encoding: str, sep: str) -> list[str]:
    """The cells of one line of a CSV.

    Args:
        line (bytes): The line, as in the file.
        encoding (str): The encoding of the file.
        sep (str): The separator.

    Returns:
        list[str]: The cells, stripped and lower-cased.
    """
    text = line.decode(encoding, errors="replace")
    return [c.strip().lower() for c in next(csv.reader([text], delimiter=sep), [])]


def find_type_row(path: str) -> TypeRow | None:
    """Find the type row of a CSV: the row right under the names row, if it is a type row.

    The names row is the first row with more than one non-empty cell, as in the pipeline.

    Args:
        path (str): The CSV file.

    Returns:
        TypeRow | None: The type row, or None if the file has none.

    Raises:
        ValueError: If a cell of the type row is not a type label (it says which column and which cell).
    """
    encoding, sep = guess_format(path)
    with open(path, "rb") as f:
        lines = f.read().splitlines(keepends=True)
    for i, line in enumerate(lines[:HEADER_SCAN_ROWS]):
        names = _cells(line, encoding, sep)
        if sum(1 for n in names if n) > 1:
            break
    else:
        return None
    if i + 1 >= len(lines):
        return None
    cells = _cells(lines[i + 1], encoding, sep)
    if not looks_like_type_row(cells):
        return None
    types = {n: c for n, c in zip(names, cells) if n}
    wrong = {n: c for n, c in types.items() if c and c not in VALID_TYPES}
    if wrong:
        raise ValueError(f"{path}: type row with cells that are not a type ({', '.join(VALID_TYPES)}): "
                         + ", ".join(f"'{n}': '{c}'" for n, c in wrong.items()))
    return TypeRow(line=i + 1, types=types)


def duplicate_name(file_name: str) -> str:
    """The name of the copy without the type row.

    Args:
        file_name (str): E.g. "demography.csv".

    Returns:
        str: E.g. "demography_duplicate.csv".
    """
    stem, extension = os.path.splitext(file_name)
    return f"{stem}{DUPLICATE_SUFFIX}{extension}"


def _quote(text: str) -> str:
    """A name as a double-quoted YAML text (so that no, yes or null stay text).

    Args:
        text (str): A file or column name.

    Returns:
        str: The quoted text.
    """
    return json.dumps(text, ensure_ascii=False)


def duplicate_entry(name: str, row: TypeRow, detected: dict[str, str]) -> list[str]:
    """The lines of the types file for the copy of one CSV.

    Args:
        name (str): The name of the copy (e.g. "demography_duplicate.csv").
        row (TypeRow): The type row of the original.
        detected (dict[str, str]): The types detected by infer_data_types for its columns.

    Returns:
        list[str]: The entry: a column typed in row 2 is listed with that type; a column with an empty
            cell is commented out, with its detected type (ignore if none).
    """
    lines = [f"{_quote(name)}:"]
    for column, cell in row.types.items():
        if cell:
            lines.append(f"  {_quote(column)}: {cell}")
        else:
            lines.append(f"  # {_quote(column)}: {detected.get(column, IGNORE)}")
    return lines


def split_entries(text: str) -> tuple[list[str], dict[str, list[str]]]:
    """Split the text of a types file into its leading lines and the lines of each entry, as written.

    An entry starts at a line with a file name at the start of the line, and holds every line after it
    up to the next one (its columns, commented columns and comments included).

    Args:
        text (str): The text of a valid types file.

    Returns:
        tuple[list[str], dict[str, list[str]]]: The lines before the first entry, and file name -> lines.
    """
    head: list[str] = []
    entries: dict[str, list[str]] = {}
    current: list[str] = head
    for line in text.splitlines():
        if line and not line[0].isspace() and not line.startswith("#"):
            name = next(iter(yaml.safe_load(line)))       # e.g. '"demography.csv":' -> demography.csv
            current = entries[name] = []
        current.append(line)
    return head, entries


def _join(lines: list[str]) -> str:
    """The lines of one block, without the blank lines at its end.

    Args:
        lines (list[str]): The lines.

    Returns:
        str: The block as text.
    """
    return "\n".join(lines).rstrip("\n ")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv (list[str] | None): The arguments (None: sys.argv).

    Returns:
        argparse.Namespace: path (str) and types (str).
    """
    parser = argparse.ArgumentParser(
        description="Move the type row of CSV files into the types file (row 2 wins over the detected types).")
    parser.add_argument("path", help="a CSV file, or a folder (every .csv file of it)")
    parser.add_argument("--types", required=True, help="the types file written by infer_data_types (updated)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Write the copies without the type row and update the types file.

    Nothing is written if a file has a problem.

    Args:
        argv (list[str] | None): The command-line arguments (None: sys.argv).

    Raises:
        SystemExit: If the types file or a CSV cannot be read, or a type row has a cell that is not a type.
    """
    args = parse_args(argv)
    try:
        types = read_types_file(args.types)
        with open(args.types, encoding="utf-8-sig") as f:
            head, entries = split_entries(f.read())
        files = [p for p in list_csv_files(args.path)
                 if not os.path.splitext(p)[0].endswith(DUPLICATE_SUFFIX)]
        rows = {path: find_type_row(path) for path in files}
    except ValueError as e:
        sys.exit(f"error: {e}")

    for path, row in rows.items():
        name = os.path.basename(path)
        if row is None:
            print(f"{name}: no type row, left as it is")
            continue
        copy = duplicate_name(name)
        if name not in types and copy in types:
            # already moved by an earlier run: its commented-out detected types are only in the file's
            # comments now, so it is kept as it is instead of being rebuilt without them
            print(f"{name}: already moved to {copy}, left as it is")
            continue
        detected = types.get(name) or {}
        entries.pop(name, None)                     # the original is replaced by its copy
        entries[copy] = duplicate_entry(copy, row, detected)
        with open(path, "rb") as f:
            lines = f.read().splitlines(keepends=True)
        with open(os.path.join(os.path.dirname(path), copy), "wb") as f:
            f.write(b"".join(lines[:row.line] + lines[row.line + 1:]))
        used = [c for c, t in row.types.items() if t]
        changed = [c for c in used if c in detected and detected[c] != row.types[c]]
        print(f"{name} -> {copy}: {len(used)} column(s) used, {len(row.types) - len(used)} commented out, "
              f"{len(changed)} type(s) from row 2 differ from the detected ones")

    blocks = [_join(head)] + [_join(lines) for lines in entries.values()]
    with open(args.types, "w", encoding="utf-8") as f:
        f.write("\n\n".join(b for b in blocks if b) + "\n")
    print(f"\nTypes file updated: {args.types}")


if __name__ == "__main__":
    main()
