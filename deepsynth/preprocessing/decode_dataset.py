"""deepsynth/preprocessing/decode_dataset.py

Inverse of build_dataset.py: turn an encoded dataset (same column layout as
the processed dataset of build_dataset.py — integer codes for cat/ord,
quantile-normalized floats for continuous/heure) back into human-readable
values. Meant for synthetic data produced by a generative model trained on
that processed dataset, so it comes out in the original units/labels.

Requires the two artifacts build_dataset.py saves alongside the encoded CSV:
  - the metadata JSON (column types + cat/ord code -> label legends)
  - the per-column fitted QuantileTransformers (continuous values are
    data-dependent quantile-normalized, not a simple min-max scale, so
    inverting them needs the exact fitted transformer, not just the
    metadata)

Continuous/ordinal decoding is best-effort: the forward pass clips
continuous values to their [2nd, 98th] percentile range and rounds
generated cat/ord codes to the nearest integer, so values outside the
original range or exactly on a category boundary cannot be recovered
exactly.

Usage:
    python -m deepsynth.preprocessing.decode_dataset \
        --input path/to/synthetic_encoded.csv \
        --output path/to/synthetic_decoded.csv
"""

import json
import pickle

import numpy as np
import pandas as pd

from deepsynth.preprocessing.column_rules import OBSERVED_SUFFIX, OBSERVED_YES
from deepsynth.preprocessing.derived_columns import derived_numbers
from deepsynth.preprocessing.text_to_number import write_texts_back

def load_encoded(path, meta):
    """Read an encoded CSV, dropping the metadata/type row if present.

    build_dataset.py's own output carries that row (e.g. df[col].iloc[0] ==
    "continue"); a generative model's raw output usually won't, so this is
    checked rather than assumed.
    """
    df = pd.read_csv(path, low_memory=False)
    if len(df) == 0:
        return df

    type_by_col = {}
    for col in meta["continuous_cols"] + meta["heure_cols"]:
        type_by_col[col] = "continue" if col in meta["continuous_cols"] else "heure"
    for col in meta["cat_cols"]:
        type_by_col[col] = "cat"
    for col in meta["ordinal_cols"]:
        type_by_col[col] = "ord"

    checks = [
        str(df[col].iloc[0]).strip() == expected
        for col, expected in type_by_col.items()
        if col in df.columns
    ]
    if checks and (sum(checks) / len(checks)) > 0.5:
        df = df.iloc[1:].reset_index(drop=True)

    return df


def decode_time_sincos(sin_val, cos_val):
    if pd.isna(sin_val) or pd.isna(cos_val):
        return np.nan
    minutes = (np.arctan2(sin_val, cos_val) / (2 * np.pi)) % 1.0 * 1440
    minutes = int(round(minutes)) % 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def decode_categorical(series, code_to_value, cardinality):
    def _map(code):
        if pd.isna(code):
            return np.nan
        code = int(round(float(code)))
        if code < 0 or code >= cardinality:
            return np.nan  # missing sentinel (-1) or out-of-range generated code
        return code_to_value.get(str(code), np.nan)

    return series.apply(_map)


def inverse_quantile(values, qt):
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    mask = ~np.isnan(values)
    if qt is not None and mask.any():
        # QuantileTransformer.inverse_transform clips to the fitted range,
        # so values outside what training ever saw get pulled back to it.
        out[mask] = qt.inverse_transform(values[mask].reshape(-1, 1)).flatten()
    return out


def write_back(columns: dict[str, object], meta: dict, n_rows: int) -> dict[str, object]:
    """Add the written-back columns and remove the helper columns (preprocessing.column_rules keep_dominant).

    A written-back column without missing cells gets its value on every row. With missing cells, its value
    where its "<name>__observed" helper says yes, and empty elsewhere. The helpers are never in the output.

    Args:
        columns (dict[str, object]): The decoded columns (name -> values); not changed.
        meta (dict): The metadata of build_dataset ("written_back" is absent with drop_dominant).
        n_rows (int): The number of rows.

    Returns:
        dict[str, object]: The output columns.
    """
    out = {name: values for name, values in columns.items() if not name.endswith(OBSERVED_SUFFIX)}
    for col, info in meta.get("written_back", {}).items():
        if info["helper"] is None:
            out[col] = [info["value"]] * n_rows
        else:
            observed = pd.Series(columns[info["helper"]]).astype(str).eq(OBSERVED_YES).to_numpy()
            out[col] = np.where(observed, info["value"], None)
    return out


def decode_dataset(*, input_csv: str, output_csv: str, metadata_json: str, quantile_transformers_pkl: str,
                   derived_totals_csv: str | None = None) -> None:
    """Turn an encoded table back into the original units and labels.

    With decoding.derived_columns (TEMPORARY, metadata "derived_columns"), each total is computed from its decoded
    items and added to the decoded table (see deepsynth/preprocessing/derived_columns.py).

    Args:
        input_csv (str): Encoded CSV (same column layout as the processed dataset).
        output_csv (str): Decoded CSV to write.
        metadata_json (str): Metadata JSON written by build_dataset (types and code -> label legends).
        quantile_transformers_pkl (str): Quantile transformers pickle written by build_dataset.
        derived_totals_csv (str | None): If set and the metadata has totals, also write the totals and their items,
            as numbers, to this CSV (read by the report).

    Raises:
        ValueError: If a decoded item of a total cannot be read as a number (see derived_columns.derived_numbers).
    """

    with open(metadata_json) as f:
        meta = json.load(f)
    with open(quantile_transformers_pkl, "rb") as f:
        quantile_transformers = pickle.load(f)

    df = load_encoded(input_csv, meta)

    continuous_cols = meta["continuous_cols"]
    cat_cols = meta["cat_cols"]
    ord_cols = meta["ordinal_cols"]
    heure_cols = meta["heure_cols"]
    categorical = meta["categorical"]

    columns = {}

    for col in continuous_cols:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        columns[col] = inverse_quantile(values, quantile_transformers.get(col))

    for col in heure_cols:
        sin_col, cos_col = f"{col}_sin", f"{col}_cos"
        if sin_col not in df.columns or cos_col not in df.columns:
            continue
        sin_vals = pd.to_numeric(df[sin_col], errors="coerce").to_numpy(dtype=np.float64)
        cos_vals = pd.to_numeric(df[cos_col], errors="coerce").to_numpy(dtype=np.float64)
        sin_vals = inverse_quantile(sin_vals, quantile_transformers.get(sin_col))
        cos_vals = inverse_quantile(cos_vals, quantile_transformers.get(cos_col))
        columns[col] = [decode_time_sincos(s, c) for s, c in zip(sin_vals, cos_vals)]

    for col in cat_cols + ord_cols:
        if col not in df.columns or col not in categorical:
            continue
        columns[col] = decode_categorical(
            df[col], categorical[col]["code_to_value"], categorical[col]["cardinality"]
        )

    columns = write_back(columns, meta, len(df))
    decoded = pd.concat(
        {name: pd.Series(values, index=df.index) for name, values in columns.items()},
        axis=1,
    )
    # decoding.derived_columns (TEMPORARY): the totals, from the decoded items, before any text is written back
    derived = meta.get("derived_columns", {})
    if derived:
        numbers = derived_numbers(decoded, derived)
        for total in derived:
            decoded[total] = numbers[total]
        if derived_totals_csv:
            numbers.to_csv(derived_totals_csv, index=False)
            print(f"Totals and items -> {derived_totals_csv}")
    # input.text_to_number (TEMPORARY): each number read from a text is written back as that text
    for col, numbers_to_text in meta.get("written_as_text", {}).items():
        if col in decoded.columns:
            decoded[col] = write_texts_back(decoded[col], numbers_to_text)
    decoded.to_csv(output_csv, index=False)
    print(f"Decoded {len(decoded)} rows -> {output_csv}")
