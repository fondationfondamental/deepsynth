"""scripts/clean_csv.py

Intent:
    Clean an input CSV into a more model-friendly form before converting it into
    TabDDPM's numpy artifact format.

Inputs:
    - A raw CSV (often exported from source systems) that may contain missing values,
      sparse rows, constant columns, and/or ID-like columns.

Outputs:
    - A cleaned CSV written to `--out`.

Typical usage:
    python scripts/clean_csv.py --csv data/raw.csv --out data/clean.csv \
        --row-thresh 0.7 --drop-constant-cols --drop-id-cols
"""

import argparse
from pathlib import Path
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for cleaning a raw CSV before dataset preparation."""
    p = argparse.ArgumentParser(description="Clean a CSV: drop very sparse rows, impute numeric with median, fill categorical with placeholder. Optionally drop constant columns and clip extreme numeric values.")
    p.add_argument("--csv", required=True, help="Path to input CSV file")
    p.add_argument("--out", required=True, help="Path to output cleaned CSV file")
    p.add_argument("--row-thresh", type=float, default=0.7, help="Keep rows with at least this fraction of non-NaN values (default: 0.7)")
    p.add_argument("--cat-missing-token", default="__missing__", help="Placeholder token for missing categorical values")
    p.add_argument("--encoding", default=None, help="Optional encoding for reading/writing CSV")
    p.add_argument("--drop-constant-cols", action="store_true", help="Drop columns (numeric or categorical) with a single unique value after imputation/fill")
    p.add_argument("--clip-low", type=float, default=None, help="Optional lower quantile for clipping numeric outliers, e.g., 0.001")
    p.add_argument("--clip-high", type=float, default=None, help="Optional upper quantile for clipping numeric outliers, e.g., 0.999")
    p.add_argument("--drop-id-cols", action="store_true", help="Drop ID-like columns by common name patterns (e.g., id, patient_id, visit_id, visitnum)")
    p.add_argument("--drop-cols", default=None, help="Comma-separated list of column names to drop explicitly")
    p.add_argument("--drop-cols-file", default=None, help="File with column names to drop (one per line or comma-separated)")
    return p.parse_args()


def main() -> None:
    """Load a CSV, apply simple cleaning rules, and write a cleaned CSV."""
    args = parse_args()

    df = pd.read_csv(args.csv, encoding=args.encoding)

    # Optionally drop ID-like columns by name
    if args.drop_id_cols:
        patterns = [
            "id", "patient_id", "patientid", "visit_id", "visitid", "visit_num", "visitnum",
            "record_id", "recordid", "subject_id", "subjectid", "visitnum", "usubjid_patients"
        ]
        to_drop = []
        cols_lower = {c: c.lower() for c in df.columns}
        for c, lc in cols_lower.items():
            for p in patterns:
                if lc == p or lc.endswith("_" + p) or lc.startswith(p + "_") or ("_" + p + "_") in lc:
                    to_drop.append(c)
                    break
        if to_drop:
            df = df.drop(columns=to_drop)
            print(f"Dropped ID-like columns: {to_drop}")

    # Optionally drop explicit columns (list or file)
    explicit_drop = set()
    if args.drop_cols:
        explicit_drop.update([c.strip() for c in args.drop_cols.split(",") if c.strip()])
    if args.drop_cols_file:
        from pathlib import Path as _Path
        fp = _Path(args.drop_cols_file)
        if fp.exists():
            text = fp.read_text()
            parts = [x.strip() for x in text.replace("\n", ",").split(",") if x.strip()]
            explicit_drop.update(parts)
    if explicit_drop:
        missing = [c for c in explicit_drop if c not in df.columns]
        if missing:
            print(f"Warning: some columns to drop not found: {missing}")
        drop_now = [c for c in explicit_drop if c in df.columns]
        if drop_now:
            df = df.drop(columns=drop_now)
            print(f"Dropped explicit columns: {drop_now}")

    # Drop very sparse rows
    # `thresh` is an absolute count of required non-null values.
    thresh = int(len(df.columns) * args.row_thresh)
    df = df.dropna(thresh=thresh)

    # Numeric median imputation
    # Median is robust to outliers and keeps numeric columns numeric.
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Categorical fill with placeholder
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    df[cat_cols] = df[cat_cols].fillna(args.cat_missing_token)

    # Optionally drop constant columns (numeric or categorical)
    if args.drop_constant_cols:
        nunique = df.nunique(dropna=False)
        constant_cols = nunique[nunique <= 1].index.tolist()
        if constant_cols:
            df = df.drop(columns=constant_cols)
            print(f"Dropped {len(constant_cols)} constant columns: {constant_cols[:10]}{' ...' if len(constant_cols) > 10 else ''}")

    # Optionally clip extreme numeric values by quantiles (winsorization)
    if args.clip_low is not None or args.clip_high is not None:
        low = 0.0 if args.clip_low is None else args.clip_low
        high = 1.0 if args.clip_high is None else args.clip_high
        assert 0.0 <= low < high <= 1.0, "clip-low must be < clip-high and both in [0,1]"
        if len(numeric_cols) > 0:
            q_low = df[numeric_cols].quantile(low)
            q_high = df[numeric_cols].quantile(high)
            before_min = df[numeric_cols].min()
            before_max = df[numeric_cols].max()
            df[numeric_cols] = df[numeric_cols].clip(lower=q_low, upper=q_high, axis=1)
            after_min = df[numeric_cols].min()
            after_max = df[numeric_cols].max()
            print("Applied quantile clipping on numeric columns:")
            print(f"  low={low}, high={high}")
            print(f"  Before min (first 5): {before_min.head().to_dict()}")
            print(f"  Before max (first 5): {before_max.head().to_dict()}")
            print(f"  After  min (first 5): {after_min.head().to_dict()}")
            print(f"  After  max (first 5): {after_max.head().to_dict()}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding=args.encoding if args.encoding else None)

    print(f"Cleaned CSV written to: {out_path}")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")


if __name__ == "__main__":
    main()
