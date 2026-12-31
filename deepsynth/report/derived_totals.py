"""deepsynth/report/derived_totals.py

The metrics of the report section "Totals computed after generation" (decoding.derived_columns, TEMPORARY).

A total is not generated: it is computed from the decoded items (deepsynth/preprocessing/derived_columns.py). Its
metrics are its own and enter no other score of the report. They compare, in original units:
  - the distributions of the real and the synthetic totals (mean, standard deviation, quantiles, missing share);
  - the extremes: the share of patients beyond the real 1st, 5th, 95th and 99th percentiles;
  - the Spearman correlation of the total with each of its items. An extreme total needs several high items in the
    same patient, so this shows whether the links between the items were kept.

    load_derived_totals(metadata, real_csv, synthetic_csv)   the two tables and the formulas, or None
    compare_total(totals, total)                             every metric of one total
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from deepsynth.preprocessing.derived_columns import DerivedColumns

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)   # shown for the real and the synthetic totals
LOW_PERCENTILES = (1, 5)                                # extremes below these real percentiles
HIGH_PERCENTILES = (95, 99)                             # extremes above these real percentiles


@dataclass
class DerivedTotals:
    """The real and the synthetic totals and items, as numbers, and the formulas."""
    real: pd.DataFrame                 # processed/derived_totals_real.csv (build_dataset)
    synthetic: pd.DataFrame            # diffusion/derived_totals_synthetic.csv (decode_synthetic)
    formulas: DerivedColumns           # metadata.json "derived_columns"


def load_derived_totals(metadata: dict, real_csv: str, synthetic_csv: str) -> DerivedTotals | None:
    """The totals of an experiment, or None if it has none.

    Args:
        metadata (dict): processed/metadata.json ("derived_columns" only with decoding.derived_columns).
        real_csv (str): The real totals and items (build_dataset).
        synthetic_csv (str): The synthetic totals and items (decode_synthetic).

    Returns:
        DerivedTotals | None: The two tables and the formulas; None without decoding.derived_columns.

    Raises:
        FileNotFoundError: If the experiment has totals but one of the two files is absent.
    """
    formulas = metadata.get("derived_columns")
    if not formulas:
        return None
    for path, step in ((real_csv, "build_dataset"), (synthetic_csv, "decode_synthetic")):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: it is written by the step {step} (decoding.derived_columns)")
    return DerivedTotals(pd.read_csv(real_csv), pd.read_csv(synthetic_csv), formulas)


def distribution_summary(values: pd.Series) -> dict[str, float]:
    """Mean, standard deviation, quantiles and missing share of one column.

    Args:
        values (pd.Series): The numbers (NaN = missing).

    Returns:
        dict[str, float]: "missing", "mean", "sd" and "q<quantile>" (NaN without an observed value).
    """
    observed = values.dropna().astype(float)
    summary = {"missing": float(values.isna().mean()) if len(values) else float("nan"),
               "mean": float(observed.mean()) if len(observed) else float("nan"),
               "sd": float(observed.std()) if len(observed) > 1 else float("nan")}
    for q in QUANTILES:
        summary[f"q{q:g}"] = float(observed.quantile(q)) if len(observed) else float("nan")
    return summary


def _share_beyond(values: pd.Series, threshold: float, side: str) -> float:
    """The share of the values strictly below (side "below") or above (side "above") a threshold.

    Args:
        values (pd.Series): Observed numbers.
        threshold (float): The threshold.
        side (str): "below" or "above".

    Returns:
        float: The share (NaN without a value).
    """
    if not len(values):
        return float("nan")
    return float((values < threshold).mean() if side == "below" else (values > threshold).mean())


def extreme_shares(real: pd.Series, synthetic: pd.Series) -> list[dict[str, float | str]]:
    """The share of the real and of the synthetic totals beyond each extreme percentile of the real totals.

    Below the 1st and 5th, above the 95th and 99th (strictly). The shares are among the observed totals.

    Args:
        real (pd.Series): The real totals.
        synthetic (pd.Series): The synthetic totals.

    Returns:
        list[dict[str, float | str]]: One {"side", "percentile", "threshold", "real", "synthetic"} per percentile.
    """
    r, s = real.dropna().astype(float), synthetic.dropna().astype(float)
    rows = []
    for side, percentiles in (("below", LOW_PERCENTILES), ("above", HIGH_PERCENTILES)):
        for p in percentiles:
            threshold = float(np.percentile(r, p)) if len(r) else float("nan")
            rows.append({"side": side, "percentile": p, "threshold": threshold,
                         "real": _share_beyond(r, threshold, side),
                         "synthetic": _share_beyond(s, threshold, side)})
    return rows


def _spearman(a: pd.Series, b: pd.Series) -> float:
    """The Spearman correlation on the rows where both are observed (NaN if one is constant or too few rows).

    Args:
        a (pd.Series): One column.
        b (pd.Series): Another column, same rows.

    Returns:
        float: The correlation.
    """
    both = pd.concat([a, b], axis=1).dropna()
    if len(both) < 3 or both.iloc[:, 0].nunique() < 2 or both.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(both.iloc[:, 0].corr(both.iloc[:, 1], method="spearman"))


def item_correlations(totals: DerivedTotals, total: str) -> list[dict[str, float | str]]:
    """The Spearman correlation of a total with each of its items, real against synthetic.

    Args:
        totals (DerivedTotals): The real and synthetic tables.
        total (str): The total.

    Returns:
        list[dict[str, float | str]]: One {"item", "real", "synthetic", "difference"} per item.
    """
    rows = []
    for item in totals.formulas[total]["items"]:
        r = _spearman(totals.real[total], totals.real[item])
        s = _spearman(totals.synthetic[total], totals.synthetic[item])
        rows.append({"item": item, "real": r, "synthetic": s, "difference": abs(r - s)})
    return rows


def compare_total(totals: DerivedTotals, total: str) -> dict[str, object]:
    """Every metric of one total: distributions, extremes, correlations with its items.

    Args:
        totals (DerivedTotals): The real and synthetic tables.
        total (str): The total.

    Returns:
        dict[str, object]: "real" and "synthetic" (distribution_summary), "extremes" (extreme_shares),
            "items" (item_correlations).
    """
    return {"real": distribution_summary(totals.real[total]),
            "synthetic": distribution_summary(totals.synthetic[total]),
            "extremes": extreme_shares(totals.real[total], totals.synthetic[total]),
            "items": item_correlations(totals, total)}
