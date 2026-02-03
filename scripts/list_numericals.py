"""scripts/list_numericals.py

Intent:
    Convenience utility to list numeric columns from a CSV and write them to a
    newline-separated text file.

Why it exists:
    When preparing a dataset, you often need an explicit list of numeric vs.
    categorical columns to feed into other scripts (e.g. `prepare_csv.py`).

Outputs:
    - `--out` text file containing one column name per line.

Typical usage:
    python scripts/list_numericals.py --csv data/clean.csv --out data/numerical_cols.txt
"""

import argparse
from pathlib import Path
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="List numerical columns from a CSV and write them to a file")
    p.add_argument("--csv", required=True, help="Path to input CSV file")
    p.add_argument("--out", required=True, help="Path to output text file (one column name per line)")
    p.add_argument(
        "--include-types",
        default="number",
        help="Comma-separated pandas dtypes to consider numeric (default: number)",
    )
    p.add_argument(
        "--encoding",
        default=None,
        help="Optional file encoding for reading the CSV (e.g., utf-8, latin-1)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    include_types = [t.strip() for t in args.include_types.split(',') if t.strip()]

    df = pd.read_csv(args.csv, encoding=args.encoding)

    numeric_vars = df.select_dtypes(include=include_types).columns.tolist()
    numeric_vars = sorted(numeric_vars)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(numeric_vars) + ("\n" if numeric_vars else ""))

    print(f"Found {len(numeric_vars)} numerical columns. Written to {out_path}")


if __name__ == "__main__":
    main()
