"""scripts/preprocessing/inspect_input_csv.py

Diagnose why build_dataset_single_csv.py rejects an input CSV, WITHOUT loading
the data: only the first lines are read, and numeric-looking cells (patient
values) are masked in the output, so it is safe to paste the result.

Usage:
    python scripts/preprocessing/inspect_input_csv.py path/to/file.csv
    python scripts/preprocessing/inspect_input_csv.py path/to/file.csv --lines 8
"""

import argparse
import csv
import re
from collections import Counter

VALID_TYPES = {"cat", "ord", "continue", "heure"}   # same as build_dataset_single_csv.py
SAMPLE_BYTES = 200_000                              # only this much is read for encoding detection
NUMERIC_LIKE = re.compile(r"^[-+0-9.,:/\s]*$")      # numbers, dates, times


def detect_encoding(path):
    with open(path, "rb") as fh:
        head = fh.read(SAMPLE_BYTES)
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            # a multi-byte char may be cut at the sample boundary: ignore that last bit
            head.decode(enc) if enc != "utf-8-sig" else head[:-4].decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def detect_separator(first_line):
    counts = {"\t": first_line.count("\t"), ";": first_line.count(";"), ",": first_line.count(",")}
    return max(counts, key=counts.get)


def safe(cell, width=28):
    """Show names/labels, mask anything that looks like a patient value."""
    c = cell.strip()
    if c == "":
        return "<empty>"
    if NUMERIC_LIKE.match(c):
        return "<num>"
    return c if len(c) <= width else c[: width - 1] + "…"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv_path")
    ap.add_argument("--lines", type=int, default=6, help="how many leading lines to examine (default 6)")
    args = ap.parse_args()

    enc = detect_encoding(args.csv_path)
    with open(args.csv_path, encoding=enc, errors="replace", newline="") as fh:
        first_line = fh.readline()
        sep = detect_separator(first_line)
        fh.seek(0)
        rows = []
        for i, row in enumerate(csv.reader(fh, delimiter=sep)):
            rows.append(row)
            if i + 1 >= args.lines:
                break

    print(f"file        : {args.csv_path}")
    print(f"encoding    : {enc}   (BOM present: {first_line.startswith(chr(0xfeff))})")
    print(f"separator   : {sep!r}   (candidates in line 1: tab={first_line.count(chr(9))} ';'={first_line.count(';')} ','={first_line.count(',')})")

    print(f"\n--- first {len(rows)} lines (values that look numeric are masked as <num>) ---")
    for i, row in enumerate(rows):
        non_empty = sum(1 for c in row if c.strip() != "")
        shown = ", ".join(safe(c) for c in row[:8])
        print(f"line {i}: {len(row)} cells, {non_empty} non-empty | {shown}{' ...' if len(row) > 8 else ''}")

    # Same logic as the pipeline: header row = first row with more than 1 non-empty cell,
    # type row = the row right after it.
    print("\n--- what the pipeline will do ---")
    header_idx = next((i for i, r in enumerate(rows) if sum(1 for c in r if c.strip()) > 1), None)
    if header_idx is None:
        print("No header row found in the examined lines.")
        return
    print(f"header row index (names)   : {header_idx}")
    if header_idx + 1 >= len(rows):
        print("No row after the header: the type row is missing. Increase --lines.")
        return
    names = [c.strip().lower() for c in rows[header_idx]]
    types = [c.strip().lower() for c in rows[header_idx + 1]]
    print(f"type row index             : {header_idx + 1}")
    print(f"number of columns (names)  : {len(names)}")

    counts = Counter(t for t in types)
    print("\nvalues found in the type row (count):")
    for val, n in counts.most_common(15):
        label = "<empty>" if val == "" else (val if not NUMERIC_LIKE.match(val) else "<num>")
        mark = "  <- accepted" if val in VALID_TYPES else ""
        print(f"   {label[:40]:40s} {n}{mark}")
    if len(counts) > 15:
        print(f"   ... and {len(counts) - 15} more distinct values")

    n_typed = sum(1 for t in types if t in VALID_TYPES)
    print(f"\ncolumns with an accepted type {sorted(VALID_TYPES)}: {n_typed}")
    ids = [n for n in names if n.startswith("usubjid")]
    print(f"patient-id column (starts with 'usubjid'): {ids if ids else 'NOT FOUND'}")

    if n_typed == 0:
        print("\nDiagnosis: no accepted type found in the row after the names row.")
        numeric_share = sum(1 for t in types if t and NUMERIC_LIKE.match(t)) / max(1, len(types))
        if numeric_share > 0.3:
            print("  The row after the names looks like PATIENT DATA (mostly numeric): the type row is missing.")
            print("  -> add a type row (cat / ord / continue / heure) between the names and the patients.")
        else:
            print("  The row after the names has text labels, but none of them is one of the accepted types.")
            print("  -> either rename the labels in the file, or the script's accepted list needs extending.")


if __name__ == "__main__":
    main()
