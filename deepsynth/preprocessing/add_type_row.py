"""Insert a column-type metadata row into a synthetic CSV, looked up by column
name from BP_processed.csv (row 0 = header, row 1 = types).

Only the first two lines of BP_processed.csv are read (header + type row) to
build a {column_name: type} mapping; the whole file is not loaded. That
mapping is then used to prepend a type row to the synthetic CSV, aligned to
its own column order, so it becomes a MissDiff-style CSV (row 0 = types) that
scripts like evaluation/fidelity.py can read directly.

Usage:
    python add_type_row.py \
        --reference BP_processed.csv \
        --input synthetic_data_full.csv \
        --output synthetic_data_full_typed.csv
"""

import argparse
import csv


def _detect_sep(path):
    """Guess the delimiter from the header line (comma vs semicolon)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        first_line = f.readline()
    return ";" if first_line.count(";") > first_line.count(",") else ","


def load_type_row(path):
    """Read only the header and the first data row of `path`."""
    sep = _detect_sep(path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=sep)
        header = next(reader)
        type_row = next(reader)
    return dict(zip(header, type_row))


def main():
    parser = argparse.ArgumentParser(description="Prepend a type row to a synthetic CSV, looked up by column name")
    parser.add_argument("--reference", default="BP_processed.csv", help="CSV with the type row to copy from (row 0 = header, row 1 = types)")
    parser.add_argument("--input", required=True, help="Synthetic CSV to add the type row to")
    parser.add_argument("--output", required=True, help="Destination path for the typed CSV")
    args = parser.parse_args()

    col_to_type = load_type_row(args.reference)
    input_sep = _detect_sep(args.input)

    # Always write comma-separated output, regardless of the input's
    # delimiter, so downstream scripts (evaluation/fidelity.py etc., which assume
    # comma) get a consistent format.
    with open(args.input, newline="", encoding="utf-8-sig") as f_in, \
         open(args.output, "w", newline="", encoding="utf-8-sig") as f_out:
        reader = csv.reader(f_in, delimiter=input_sep)
        writer = csv.writer(f_out)

        columns = next(reader)
        missing = [c for c in columns if c not in col_to_type]
        if missing:
            print(f"Colonnes absentes de {args.reference} (type laissé vide) : {missing}")

        writer.writerow(columns)
        writer.writerow([col_to_type.get(c, "") for c in columns])
        for row in reader:
            writer.writerow(row)

    print(f"Ligne de types ajoutée -> {args.output}")


if __name__ == "__main__":
    main()
