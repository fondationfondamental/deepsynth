"""How much of each continuous column sits on scikit-learn's +-5.2 bounds? (docs/PREPROCESSING_FIXES_PLAN.md, Fix 1)

A diagnostic, not a pipeline step: it trains nothing and changes no file of the experiment. It only adds
diagnostics/bound_counts.html (sentences, graphs, table) and diagnostics/bound_counts.json.

scikit-learn's QuantileTransformer(output_distribution="normal") can send its lowest and highest training
values to Phi^-1(1e-7) = -5.199 and +5.199. On the float32 values of build_dataset this happens for the
lowest level of few-level columns (Likert items, sum scores: often 10-50 % of the rows), for constant and
two-value columns, and for the clipped minimum of some continuous columns (it depends on float rounding).
Per continuous column it reports:

    observed            rows with a value
    distinct            distinct observed values (unclipped)
    low / high          share of observed rows at -5.199 / +5.199 in the experiment's processed dataset
                        (with its clip)
    no clip             share at +-5.199 if the transformer were fitted on the unclipped values
    mid_rank max |z|    the largest |score| the mid-rank normal score would give, on the clipped values

Only counts and shares are printed and saved (histograms: patients per score interval): no value, no
patient id.

    python -m deepsynth.analysis.bound_counts --config <run config> --experiment experiments/<folder>
"""

import html
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from deepsynth.config import Config  # noqa: E402
from deepsynth.evaluation.fidelity import load_synthetic  # noqa: E402
from deepsynth.evaluation.tails import check_same_patients  # noqa: E402
from deepsynth.experiment import Experiment, run_from_command_line  # noqa: E402
from deepsynth.preprocessing.build_dataset import clip_continuous, load_raw_continuous  # noqa: E402
from deepsynth.preprocessing.normal_score import normal_transformer  # noqa: E402
from deepsynth.report.generate import _ACTIVE, _CSS, _INK, _MUTED, _THIN, _fig_to_base64, _style_axes  # noqa: E402

SKLEARN_BOUND = float(norm.ppf(1 - 1e-7))   # scikit-learn's bound for the normal output: 5.1993...
TOLERANCE = 1e-3                             # a score this close to the bound counts as on it


def bound_shares(scores: np.ndarray) -> tuple[float | None, float | None]:
    """The share of the observed scores at the lower and at the upper scikit-learn bound.

    Args:
        scores (np.ndarray): The scores of one column, shape (n,); NaN = missing.

    Returns:
        tuple[float | None, float | None]: The shares at -5.199 and +5.199 (None without an observed score).
    """
    observed = scores[~np.isnan(scores)]
    if observed.size == 0:
        return None, None
    return (float(np.mean(observed <= -SKLEARN_BOUND + TOLERANCE)),
            float(np.mean(observed >= SKLEARN_BOUND - TOLERANCE)))


def unclipped_bound_share(values: np.ndarray, n_quantiles: int, seed: int) -> float | None:
    """The share at +-5.199 if scikit-learn's transformer were fitted on the unclipped values.

    Args:
        values (np.ndarray): The unclipped values of one column, shape (n,), float32 as in build_dataset
            (scikit-learn's bounds depend on the dtype); NaN = missing.
        n_quantiles (int): preprocessing.quantile_transformer.n_quantiles.
        seed (int): preprocessing.quantile_transformer.seed.

    Returns:
        float | None: The share of observed rows at either bound (None without an observed value).
    """
    observed = values[~np.isnan(values)].reshape(-1, 1)
    if observed.size == 0:
        return None
    scores = normal_transformer("sklearn_quantile", n_quantiles, seed, len(observed)).fit_transform(observed)
    low, high = bound_shares(scores.ravel())
    return low + high


def mid_rank_max(values: np.ndarray) -> float | None:
    """The largest |score| the mid-rank normal score gives to these values.

    Args:
        values (np.ndarray): The (clipped) values of one column, shape (n,); NaN = missing.

    Returns:
        float | None: The largest absolute score (None without an observed value).
    """
    observed = values[~np.isnan(values)].reshape(-1, 1)
    if observed.size == 0:
        return None
    return float(np.max(np.abs(normal_transformer("mid_rank", 2, 0, len(observed)).fit_transform(observed))))


def column_counts(name: str, raw: np.ndarray, clipped: np.ndarray, processed: np.ndarray,
                  n_quantiles: int, seed: int) -> dict[str, object]:
    """The counts of one column.

    Args:
        name (str): The column.
        raw (np.ndarray): Its unclipped values, float32 as in build_dataset (NaN = missing).
        clipped (np.ndarray): Its clipped values, float32.
        processed (np.ndarray): Its scores in the experiment's processed dataset.
        n_quantiles (int): preprocessing.quantile_transformer.n_quantiles.
        seed (int): preprocessing.quantile_transformer.seed.

    Returns:
        dict[str, object]: column, observed, distinct, low, high, no_clip, mid_rank_max (counts and shares).
    """
    low, high = bound_shares(processed)
    observed = raw[~np.isnan(raw)]
    return {"column": name, "observed": int(observed.size), "distinct": int(np.unique(observed).size),
            "low": low, "high": high, "no_clip": unclipped_bound_share(raw, n_quantiles, seed),
            "mid_rank_max": mid_rank_max(clipped)}


def column_arrays(raw: pd.DataFrame, processed: pd.DataFrame,
                  clip: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The unclipped values, the clipped values (float32, as build_dataset) and the experiment's scores.

    Args:
        raw (pd.DataFrame): The unclipped values in original units, one column per variable.
        processed (pd.DataFrame): The experiment's processed scores, same columns and rows.
        clip (tuple[float, float]): preprocessing.clip_percentiles.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Each of shape (patients, columns).

    Raises:
        ValueError: If the two tables do not have the same columns and number of rows.
    """
    if list(raw.columns) != list(processed.columns) or len(raw) != len(processed):
        raise ValueError(f"raw {raw.shape} and processed {processed.shape} must have the same columns and rows")
    raw_values = raw.to_numpy(dtype=np.float32)              # as build_dataset reads them
    clipped = clip_continuous(raw_values.copy(), *clip)
    scores = processed.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return raw_values, clipped, scores


def bound_counts_table(raw: pd.DataFrame, processed: pd.DataFrame, clip: tuple[float, float],
                       n_quantiles: int, seed: int) -> list[dict[str, object]]:
    """The counts of every continuous column.

    Args:
        raw (pd.DataFrame): The unclipped values in original units, one column per variable.
        processed (pd.DataFrame): The experiment's processed scores, same columns and rows.
        clip (tuple[float, float]): preprocessing.clip_percentiles.
        n_quantiles (int): preprocessing.quantile_transformer.n_quantiles.
        seed (int): preprocessing.quantile_transformer.seed.

    Returns:
        list[dict[str, object]]: One entry per column (see column_counts).

    Raises:
        ValueError: If the two tables do not have the same columns and number of rows.
    """
    raw_values, clipped, scores = column_arrays(raw, processed, clip)
    # float32, as build_dataset: scikit-learn's +-5.2 bounds depend on the dtype (exact comparisons)
    return [column_counts(c, raw_values[:, i], clipped[:, i], scores[:, i], n_quantiles, seed)
            for i, c in enumerate(raw.columns)]


def _pct(x: float | None) -> str:
    """A share as a percentage, or "-".

    Args:
        x (float | None): The share.

    Returns:
        str: E.g. "2.3%".
    """
    return "-" if x is None else f"{100 * x:.1f}%"


def on_bound(row: dict[str, object]) -> float:
    """The share of a column's patients at -5.2 or +5.2 (0 without an observed value).

    Args:
        row (dict[str, object]): One entry of bound_counts_table.

    Returns:
        float: The share.
    """
    return 0.0 if row["low"] is None else float(row["low"] + row["high"])


def affected(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The columns with patients at +-5.2, worst first.

    Args:
        rows (list[dict[str, object]]): See bound_counts_table.

    Returns:
        list[dict[str, object]]: The rows with a share above 0, by decreasing share (then name).
    """
    return sorted((r for r in rows if on_bound(r) > 0), key=lambda r: (-on_bound(r), str(r["column"])))


def sentences(rows: list[dict[str, object]], normal_score: str) -> list[str]:
    """What the table says, in plain sentences.

    Args:
        rows (list[dict[str, object]]): See bound_counts_table.
        normal_score (str): preprocessing.normal_score of the experiment.

    Returns:
        list[str]: The sentences.
    """
    hit = affected(rows)
    out = [f"{len(hit)} of {len(rows)} continuous columns have patients at +-5.2 in this experiment "
           f"(normal_score: {normal_score}). On a bell curve, about 1 patient in 10 million would be that far."]
    if hit:
        worst = hit[0]
        count = round(on_bound(worst) * int(worst["observed"]))
        out.append(f"Worst: {worst['column']}, {_pct(on_bound(worst))} of its patients ({count} of "
                   f"{worst['observed']}) sit on that isolated point.")
    best = [float(r["mid_rank_max"]) for r in rows if r["mid_rank_max"] is not None]
    if best:
        out.append(f"With normal_score: mid_rank (Fix 1), no patient of any column would be beyond "
                   f"+-{max(best):.1f}.")
    return out


HIST_EDGES = np.linspace(-5.5, 5.5, 45)      # score intervals of the histograms (width 0.25)
HIST_COLUMNS = 6                             # columns shown as histograms: the worst ones


def score_histogram(scores: np.ndarray) -> list[int]:
    """The number of patients per score interval (HIST_EDGES); missing scores are not counted.

    Args:
        scores (np.ndarray): The scores of one column, shape (n,).

    Returns:
        list[int]: One count per interval.
    """
    observed = scores[~np.isnan(scores)]
    return [int(c) for c in np.histogram(np.clip(observed, HIST_EDGES[0], HIST_EDGES[-1]), HIST_EDGES)[0]]


def histograms(names: list[str], columns: list[str], clipped: np.ndarray,
               scores: np.ndarray) -> dict[str, dict[str, list[int]]]:
    """Patients per score interval, today and with mid_rank, for some columns.

    Args:
        names (list[str]): The columns to show.
        columns (list[str]): All the columns, in the order of the arrays.
        clipped (np.ndarray): The clipped values, shape (patients, columns).
        scores (np.ndarray): The experiment's scores, same shape.

    Returns:
        dict[str, dict[str, list[int]]]: column -> {"experiment": counts, "mid_rank": counts}.
    """
    out = {}
    for name in names:
        i = columns.index(name)
        values = clipped[:, i].astype(np.float64)
        observed = values[~np.isnan(values)].reshape(-1, 1)
        mid = normal_transformer("mid_rank", 2, 0, len(observed)).fit_transform(observed).ravel()
        out[name] = {"experiment": score_histogram(scores[:, i]), "mid_rank": score_histogram(mid)}
    return out


def _share_figure(rows: list[dict[str, object]]) -> str | None:
    """Bar chart: the share of each affected column's patients at -5.2 and at +5.2, worst at the top.

    Args:
        rows (list[dict[str, object]]): See bound_counts_table.

    Returns:
        str | None: The figure as a base64 PNG, None if no column is affected.
    """
    hit = affected(rows)[::-1]                    # barh draws from the bottom: worst at the top
    if not hit:
        return None
    y = np.arange(len(hit))
    low = np.array([100 * float(r["low"]) for r in hit])
    high = np.array([100 * float(r["high"]) for r in hit])
    fig, ax = plt.subplots(figsize=(8, max(2.0, 0.28 * len(hit) + 1)))
    ax.barh(y, low, color=_THIN, height=0.7, label="at -5.2")
    ax.barh(y, high, left=low, color=_ACTIVE, height=0.7, label="at +5.2")
    for yi, total in zip(y, low + high):
        ax.text(total, yi, f" {total:.1f}%", va="center", fontsize=7, color=_INK)
    ax.set_yticks(y, [str(r["column"]) for r in hit], fontsize=7)
    ax.set_xlabel("% of the column's patients sitting on the isolated point", fontsize=8, color=_MUTED)
    ax.set_xlim(0, max(5.0, float((low + high).max()) * 1.15))
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _style_axes(ax)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _histogram_figure(hists: dict[str, dict[str, list[int]]], normal_score: str) -> str | None:
    """For each column: patients per score interval in this experiment (left) and with mid_rank (right).

    Args:
        hists (dict[str, dict[str, list[int]]]): See histograms.
        normal_score (str): preprocessing.normal_score of the experiment.

    Returns:
        str | None: The figure as a base64 PNG, None without a column.
    """
    if not hists:
        return None
    centers = (HIST_EDGES[:-1] + HIST_EDGES[1:]) / 2
    width = HIST_EDGES[1] - HIST_EDGES[0]
    fig, axes = plt.subplots(len(hists), 2, figsize=(9, 1.9 * len(hists)), squeeze=False, sharex=True)
    for (name, counts), row in zip(hists.items(), axes):
        top = max(max(counts["experiment"]), max(counts["mid_rank"])) * 1.1
        for ax, key, color, label in ((row[0], "experiment", _THIN, f"this experiment ({normal_score})"),
                                      (row[1], "mid_rank", _ACTIVE, "with mid_rank (Fix 1)")):
            ax.bar(centers, counts[key], width=width * 0.95, color=color)
            for edge in (-SKLEARN_BOUND, SKLEARN_BOUND):
                ax.axvline(edge, color=_MUTED, lw=0.8, ls="--")
            ax.set_ylim(0, top)
            ax.set_title(f"{name}: {label}", fontsize=8, color=_INK, loc="left")
            _style_axes(ax)
        row[0].set_ylabel("patients", fontsize=7, color=_MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("score given to the patient (dashed: +-5.2)", fontsize=7, color=_MUTED)
    fig.tight_layout()
    return _fig_to_base64(fig)


TABLE_COLUMNS = [   # (key, header, hint)
    ("column", "Column", "the continuous variable"),
    ("observed", "Patients with a value", "rows where this variable is not missing"),
    ("distinct", "Different values", "how many different values exist; few (e.g. 5) = a Likert-like item"),
    ("low", "% at -5.2", "share of these patients given the isolated score -5.2"),
    ("high", "% at +5.2", "share of these patients given the isolated score +5.2"),
    ("no_clip", "% at +-5.2 without the clip", "the same share if the p2/p98 clip were removed: "
                                               "equal to the two columns before = the clip is not the cause"),
    ("mid_rank_max", "Most extreme score with Fix 1", "with normal_score: mid_rank, the largest score "
                                                      "a patient of this column would get"),
]


def _table_html(rows: list[dict[str, object]]) -> str:
    """The table, affected columns first, with a hint on each header.

    Args:
        rows (list[dict[str, object]]): See bound_counts_table.

    Returns:
        str: An HTML table.
    """
    ordered = affected(rows) + sorted((r for r in rows if on_bound(r) == 0), key=lambda r: str(r["column"]))
    head = "".join(f'<th title="{html.escape(hint)}">{html.escape(label)} ⓘ</th>' for _, label, hint in TABLE_COLUMNS)
    body = []
    for r in ordered:
        cells = [html.escape(str(r["column"])), f"{r['observed']:,}", f"{r['distinct']:,}", _pct(r["low"]),
                 _pct(r["high"]), _pct(r["no_clip"]),
                 "-" if r["mid_rank_max"] is None else f"{r['mid_rank_max']:.2f}"]
        style = ' style="color:#B91C1C"' if on_bound(r) > 0 else ""
        body.append(f"<tr{style}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


EXPLANATION = """<p>Before any model sees the data, each continuous column is turned into a <b>score on a bell
curve</b> (mean 0, spread 1): the median patient gets about 0, a patient above 98&nbsp;% of the others about
+2. On a bell curve almost everyone is between -3 and +3.</p>
<p>scikit-learn's transform can give a column's lowest (or highest) patients the score <b>-5.2 (+5.2)</b>:
on the float32 values of the pipeline, this happens when the lowest value is 0 or small (Likert items,
sum scores, counts), to every patient of a constant column, and to both levels of a 0/1 column. If 15&nbsp;%
of the patients have the lowest value, 15&nbsp;% sit on an isolated point that a bell curve would give to
1 patient in 10 million. The models cannot reproduce such a spike and smear it.</p>
<p><b>Fix 1</b> (<code>preprocessing.normal_score: mid_rank</code>) gives tied patients the score of their
middle rank: a 15&nbsp;% floor gets -1.4, next to the others.</p>"""


def write_page(rows: list[dict[str, object]], hists: dict[str, dict[str, list[int]]], normal_score: str,
               path: str, title: str) -> None:
    """The page: sentences, explanation, bar chart, histograms of the worst columns, table.

    Args:
        rows (list[dict[str, object]]): See bound_counts_table.
        hists (dict[str, dict[str, list[int]]]): See histograms.
        normal_score (str): preprocessing.normal_score of the experiment.
        path (str): The HTML file to write.
        title (str): The title of the page.
    """
    parts = ["<ul>" + "".join(f"<li>{html.escape(t)}</li>" for t in sentences(rows, normal_score)) + "</ul>",
             "<h2>What is measured</h2>", EXPLANATION]
    share = _share_figure(rows)
    if share:
        parts += ["<h2>Which columns, and how many patients</h2>", f'<img src="data:image/png;base64,{share}">']
    hist = _histogram_figure(hists, normal_score)
    if hist:
        parts += [f"<h2>The {len(hists)} worst columns: patients per score</h2>",
                  "<p>Left: the scores of this experiment, with the isolated bar at the dashed line. Right: the "
                  "same patients with Fix 1.</p>", f'<img src="data:image/png;base64,{hist}">']
    parts += ["<h2>Every continuous column</h2>", "<p>Hover a header for its meaning. Red rows: patients at "
              "+-5.2.</p>", _table_html(rows)]
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f"<style>{_CSS} main{{max-width:1000px;margin:auto}} img{{max-width:100%}}</style></head><body><main>"
            f"<h1>{html.escape(title)}</h1>{''.join(parts)}</main></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def bound_counts(cfg: Config, experiment: Experiment) -> None:
    """Measure, per continuous column, the share of patients at scikit-learn's +-5.2; write a page and a JSON.

    Args:
        cfg (Config): The run config (input, preprocessing).
        experiment (Experiment): The experiment folder (reads processed/dataset.csv and metadata.json).

    Raises:
        FileNotFoundError: If the processed dataset or its metadata is missing (written by build_dataset).
        ValueError: If the input files do not give the patients and columns of the experiment.
    """
    for path in (experiment.dataset_csv, experiment.metadata_json):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: it is written by the step build_dataset")
    with open(experiment.metadata_json, encoding="utf-8") as f:
        continuous_cols = json.load(f)["continuous_cols"]
    raw = load_raw_continuous(cfg)
    check_same_patients(raw, experiment.dataset_csv, continuous_cols, cfg.input.patient_id_name)
    raw = raw.reset_index(drop=True)
    processed = load_synthetic(experiment.dataset_csv, continuous_cols)
    pre = cfg.preprocessing
    clip = tuple(pre.clip_percentiles)
    rows = bound_counts_table(raw, processed, clip, pre.quantile_transformer.n_quantiles,
                              pre.quantile_transformer.seed)
    _, clipped, scores = column_arrays(raw, processed, clip)
    shown = [str(r["column"]) for r in affected(rows)[:HIST_COLUMNS]]
    hists = histograms(shown, continuous_cols, clipped, scores)

    os.makedirs(experiment.diagnostics_dir, exist_ok=True)
    with open(experiment.bound_counts_json, "w", encoding="utf-8") as f:
        json.dump({"bound": SKLEARN_BOUND, "clip_percentiles": list(pre.clip_percentiles),
                   "normal_score_of_experiment": pre.normal_score, "columns": rows,
                   "histogram_edges": [float(e) for e in HIST_EDGES], "histograms": hists}, f, indent=2)
    write_page(rows, hists, pre.normal_score, experiment.bound_counts_html,
               f"Patients on the +-5.2 point: {experiment.root.name}")
    print("\n".join(f"- {t}" for t in sentences(rows, pre.normal_score)))
    print(f"\nPage with the graphs: {experiment.bound_counts_html}")


if __name__ == "__main__":
    run_from_command_line(bound_counts)
