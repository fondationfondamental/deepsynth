import argparse
from pathlib import Path
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Clean a CSV: drop very sparse rows, impute numeric with median, fill categorical with placeholder")
    p.add_argument("--csv", required=True, help="Path to input CSV file")
    p.add_argument("--out", required=True, help="Path to output cleaned CSV file")
    p.add_argument("--row-thresh", type=float, default=0.7, help="Keep rows with at least this fraction of non-NaN values (default: 0.7)")
    p.add_argument("--cat-missing-token", default="__missing__", help="Placeholder token for missing categorical values")
    p.add_argument("--encoding", default=None, help="Optional encoding for reading/writing CSV")
    return p.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.csv, encoding=args.encoding)

    # Drop very sparse rows
    thresh = int(len(df.columns) * args.row_thresh)
    df = df.dropna(thresh=thresh)

    # Numeric median imputation
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Categorical fill with placeholder
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    df[cat_cols] = df[cat_cols].fillna(args.cat_missing_token)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding=args.encoding if args.encoding else None)

    print(f"Cleaned CSV written to: {out_path}")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")


if __name__ == "__main__":
    main()
