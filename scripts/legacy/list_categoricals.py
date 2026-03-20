"""scripts/list_categoricals.py

Intent:
    Convenience utility to list categorical columns from a CSV and write them to a
    newline-separated text file.

Why it exists:
    Many datasets do not ship with an explicit schema. This script helps you create
    an explicit categorical-column list to pass into `prepare_csv.py`.

Outputs:
    - `--out` text file containing one column name per line.

Typical usage:
    python scripts/list_categoricals.py --csv data/clean.csv --out data/categorical_cols.txt
"""

import argparse
from pathlib import Path
import pandas as pd

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="List categorical columns from a CSV and write them to a file")
    p.add_argument("--csv", required=True, help="Path to input CSV file")
    p.add_argument("--out", required=True, help="Path to output text file (one column name per line)")
    p.add_argument(
        "--include-types",
        default="object,category",
        help="Comma-separated pandas dtypes to consider categorical (default: object,category)",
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

    categorical_vars = df.select_dtypes(include=include_types).columns.tolist()
    categorical_vars = sorted(categorical_vars)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(categorical_vars) + ("\n" if categorical_vars else ""))

    print(f"Found {len(categorical_vars)} categorical columns. Written to {out_path}")

if __name__ == "__main__":
    main()
