"""scripts/prepare_csv.py

Intent:
    Convert a (cleaned) CSV into TabDDPM's expected dataset artifact format:
    `X_num_{split}.npy`, `X_cat_{split}.npy` (optional), `y_{split}.npy`, plus
    a small `info.json` describing task type and feature counts.

Inputs:
    - `--csv`: source CSV.
    - `--target`: target column name (unless `--unconditional`).
    - `--cat-features` / `--cat-features-file`: optional schema hint for categorical columns.

Outputs:
    - A folder (`--out-dir`) containing the train/val/test `.npy` files and `info.json`.

Typical usage:
    python scripts/prepare_csv.py --csv data/clean.csv --target target --out-dir data/my_dataset \
        --cat-features-file data/categorical_cols.txt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for converting a CSV into TabDDPM dataset artifacts."""
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to input CSV file")
    p.add_argument("--target", required=False, help="Target column name (omit with --unconditional)")
    p.add_argument(
        "--cat-features",
        default="",
        help="Comma-separated list of categorical feature column names (empty if none)",
    )
    p.add_argument(
        "--cat-features-file",
        default=None,
        help="Path to a file listing categorical columns (one per line or comma-separated)",
    )
    p.add_argument(
        "--out-dir",
        default="data/mydata",
        help="Output directory to write .npy files and info.json",
    )
    p.add_argument("--val-size", type=float, default=0.1, help="Validation fraction")
    p.add_argument("--test-size", type=float, default=0.2, help="Test fraction")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--unconditional",
        action="store_true",
        help="If set, create a dummy constant target column and proceed without a real target",
    )
    p.add_argument(
        "--dummy-value",
        type=float,
        default=0.0,
        help="Dummy constant value for the generated target when --unconditional is set",
    )
    p.add_argument(
        "--task-type",
        choices=["binclass", "multiclass", "regression"],
        default=None,
        help="Override task type; if not set, inferred from target (or defaults to regression with --unconditional)",
    )
    p.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable stratified split for classification",
    )
    return p.parse_args()


def infer_task_type(y: pd.Series) -> str:
    """Infer task type from the target series using simple heuristics."""
    uniq = y.nunique(dropna=False)
    if uniq == 2:
        return "binclass"
    # Heuristic: treat integer-like small-cardinality targets as multiclass
    if pd.api.types.is_integer_dtype(y) and uniq > 2:
        return "multiclass"
    # Fallback on snippet behavior: >2 unique -> multiclass
    if uniq > 2 and not pd.api.types.is_float_dtype(y):
        return "multiclass"
    return "regression"


def main() -> None:
    """Write `X_*.npy` / `y_*.npy` splits + `info.json` from a source CSV."""
    args = parse_args()

    csv_path = Path(args.csv)
    target = args.target
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cat_features = [c.strip() for c in args.cat_features.split(",") if c.strip()]
    # Optionally extend categorical features from file
    if args.cat_features_file:
        txt = Path(args.cat_features_file).read_text()
        from_file = []
        for line in txt.splitlines():
            parts = [p.strip() for p in line.split(',') if p.strip()]
            from_file.extend(parts)
        # merge and de-duplicate while preserving order
        seen = set()
        merged = []
        for name in cat_features + from_file:
            if name not in seen:
                seen.add(name)
                merged.append(name)
        cat_features = merged

    df = pd.read_csv(csv_path)

    # If no categorical features provided, infer them by dtype (non-numeric)
    if not cat_features:
        # This is a best-effort fallback; you can override via --cat-features*.
        inferred_cats = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        cat_features = [c for c in inferred_cats]
        if len(cat_features):
            print(f"[prepare_csv] Inferred categorical columns (dtype-based): {cat_features[:10]}{' ...' if len(cat_features) > 10 else ''}")

    # Handle unconditional mode (no real target)
    if args.unconditional:
        if target:
            print("[prepare_csv] --unconditional set; ignoring provided --target")
        target = "__dummy_y__"
        df[target] = args.dummy_value
        task_type = args.task_type or "regression"
        stratify_series = None
    else:
        if not target:
            raise ValueError("--target is required unless --unconditional is set")
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in CSV")
        task_type = args.task_type or infer_task_type(df[target])
        # Determine stratify option
        stratify_series = None
        if not args.no_stratify and task_type in ("binclass", "multiclass"):
            # Helps keep class balance stable across splits.
            stratify_series = df[target]

    # First split off test set
    # We do test first, then split the remaining data into train/val.
    df_trainval, df_test = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify_series,
    )

    # For val split, recompute stratify on remaining if classification
    stratify_series_trainval = None
    if stratify_series is not None:
        stratify_series_trainval = df_trainval[target]

    # Compute validation fraction relative to remaining data
    rel_val_size = args.val_size / (1.0 - args.test_size) if (1.0 - args.test_size) > 0 else 0.0
    df_train, df_val = train_test_split(
        df_trainval,
        test_size=rel_val_size,
        random_state=args.seed,
        stratify=stratify_series_trainval,
    )

    def split_xy(frame: pd.DataFrame):
        """Split a dataframe into (X_num, X_cat, y) using dtype + cat_features."""
        y = frame[target].to_numpy()
        # Numeric columns strictly by dtype
        num_cols = [c for c in frame.columns if c != target and pd.api.types.is_numeric_dtype(frame[c])]
        # Categorical columns are those in cat_features and present in the frame, excluding target
        cat_cols = [c for c in cat_features if c in frame.columns and c != target]
        X_num = frame[num_cols].to_numpy().astype(float) if len(num_cols) else None
        X_cat = frame[cat_cols].astype(str).to_numpy() if len(cat_cols) else None
        return X_num, X_cat, y

    for name, part in [("train", df_train), ("val", df_val), ("test", df_test)]:
        X_num, X_cat, y = split_xy(part)
        np.save(out_dir / f"y_{name}.npy", y, allow_pickle=True)
        if X_num is not None:
            np.save(out_dir / f"X_num_{name}.npy", X_num, allow_pickle=True)
        if X_cat is not None:
            np.save(out_dir / f"X_cat_{name}.npy", X_cat, allow_pickle=True)

    n_num_features = 0
    n_cat_features = 0
    if (out_dir / "X_num_train.npy").exists():
        n_num_features = int(np.load(out_dir / "X_num_train.npy", allow_pickle=True).shape[1])
    if (out_dir / "X_cat_train.npy").exists():
        n_cat_features = int(np.load(out_dir / "X_cat_train.npy", allow_pickle=True).shape[1])

    n_classes = None
    if task_type != "regression":
        n_classes = int(pd.Series(df[target]).nunique())

    info = {
        "task_type": task_type,
        "n_classes": n_classes,
        "train_size": int(len(df_train)),
        "val_size": int(len(df_val)),
        "test_size": int(len(df_test)),
        "n_num_features": n_num_features,
        "n_cat_features": n_cat_features,
    }

    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    print(f"Wrote dataset artifacts to {out_dir}")


if __name__ == "__main__":
    main()
