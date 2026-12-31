"""How much does the continuous decoder lose with the missing-value pattern it gets at generation? (nothing is trained)

A diagnostic, not a pipeline step: it changes no file of the experiment and writes one text file,
diagnostics/decoder_mask_check.log, with averages and counts per column (no patient row, no value, no id).

The continuous VAE is trained with two decoder inputs: the latent vector and the missing-value pattern of the
patient (1 = has a value, 0 = missing). At generation the real pattern is not known, so the decoder gets another
one. This check decodes the latents of the real patients, saved by the training, with the same trained decoder,
once as the pipeline decodes and once with the real pattern. How the pipeline decodes depends on
vae.continuous_training.missing_head_input, read from the checkpoint:

latent (the missing cells first, then the values):
    predicted pattern                      as decode.py and reconstruct.py do: the missing cells are chosen from the
                                           latent (each column keeps its real share), then the decoder gets them
    real pattern                           the decoder gets the real pattern, as in training

latent_and_pattern (as before the setting):
    all present, predicted missing cells   as decode.py and reconstruct.py did: 1 everywhere, then the missing cells
                                           come from the decoder's own presence probabilities
    all present, real missing cells        1 everywhere, then the cells missing in the real data are emptied: only
                                           the values differ from the next line
    real pattern                           the decoder gets the real pattern, as in training

Two more lines give the scale: two random halves of the real patients compared with each other (the best that
can be expected at that sample size), and the final synthetic table if the experiment has one. The real pattern
is one a generator has to produce itself: that line is the most that a corrected decoding can win at this stage,
not a prediction of the final scores.

Two verdicts end the summary:

    missing pattern     for distance and in values: (the pipeline's way - real pattern) <= two halves
    columns remembered  every column has "own, mean" >= 0.7 (our own limit, not a published one); the columns
                        below it, or without a correlation, are named

Every score is computed on the normal scores of the processed dataset, as in evaluation/fidelity.py:

    distance    mean Wasserstein distance over the columns
    in values   the same after converting both tables to original units, so that the synthetic one holds the levels
                the output really has (scored by the mid-ranks of the real values)
    shift       mean over the columns of |mean of the synthetic values - mean of the real values|
    corr        normalised Frobenius distance between the two Spearman matrices (continuous columns)
    tails       tail_mass_error of evaluation/tails.py (0 = every tail has the real mass)
    pattern     mean |difference| between the correlations of the missing-value patterns

Per column, "own" is the Spearman correlation between the decoded value and the patient's own real value, with the
real pattern: "own, mean" for the mean of the mixture, "own, draw" for a drawn value, as the output has. If the first
is high and the second low, the latent knows the value and the draw adds the noise; if both are low, the latent does
not carry the value, and no later step can restore its correlations. "own, output" (latent) is a value drawn as the
pipeline draws it, on the cells that have a value in both tables; "own, today" (latent_and_pattern) is a value drawn
with 1 everywhere.

    python -m deepsynth.analysis.decoder_mask_check --config <run config> --experiment experiments/<folder>
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance

from deepsynth.config import Config
from deepsynth.evaluation.fidelity import load_synthetic, load_typed_real, structural_fidelity
from deepsynth.evaluation.tails import tail_mass_error
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.decode_dataset import inverse_quantile
from deepsynth.preprocessing.normal_score import MidRankNormalTransformer
from deepsynth.utils.seeding import set_seed
from deepsynth.utils.vae_rebuild import check_latent_width, load_state_dict_checked, read_sizes
from deepsynth.utils.vae_runs import checkpoint_of, select_best_run
from deepsynth.vae_continue.model import TabVAE, decode_with_predicted_pattern
from deepsynth.vae_continue.own_correlation import mixture_means, own_correlation

LOG_NAME = "decoder_mask_check.log"
N_DRAWS = 5                       # decodings averaged per way (the decoder draws at random)
STRONG_CORRELATION = 0.3          # pairs listed: |real Spearman correlation| at least this
MAX_PAIRS = 25                    # pairs listed at most, the largest losses first
OWN_CORRELATION_LIMIT = 0.7       # a column is remembered if "own, mean" is at least this (our own limit)
LIMIT_TOLERANCE = 1e-9            # a difference equal to its limit passes despite float rounding
PREDICTED_PATTERN = "predicted pattern"
PREDICTED = "all present, predicted missing cells"
EMPTIED = "all present, real missing cells"
REAL_PATTERN = "real pattern"
HALVES = "two halves of the real patients"
FINAL = "final synthetic table"
SCORES = ("distance", "in values", "shift", "corr", "tails", "pattern")
PATTERN_SCORES = ("distance", "in values")   # the scores of the missing-pattern verdict
SHORT_NAMES = {PREDICTED_PATTERN: "output", PREDICTED: "today", EMPTIED: "all present", REAL_PATTERN: REAL_PATTERN}


def pipeline_way(model: TabVAE) -> str:
    """The way the decoding steps decode this model (see the module docstring).

    Args:
        model (TabVAE): The trained continuous VAE.

    Returns:
        str: PREDICTED_PATTERN for missing_head_input "latent", PREDICTED otherwise (a model saved before the setting
            is read as latent_and_pattern, as in decode.py).
    """
    return PREDICTED_PATTERN if getattr(model, "missing_head_input", "latent_and_pattern") == "latent" else PREDICTED


def draw_cells(outputs: tuple) -> np.ndarray:
    """Draw one value per cell from decoded mixtures: one component per cell, then one value from it.

    Args:
        outputs (tuple): The nine outputs of TabVAE.decode_from_latent.

    Returns:
        np.ndarray: The drawn scores, shape (patients, columns).
    """
    _, pi_logits, mus, log_sigmas, *_ = outputs
    with torch.no_grad():
        n, columns, components = mus.shape
        chosen = torch.multinomial(torch.softmax(pi_logits, dim=-1).view(-1, components), 1).view(n, columns, 1)
        mu = mus.gather(-1, chosen).squeeze(-1)
        sigma = torch.exp(log_sigmas).clamp(1e-4, 1e4).gather(-1, chosen).squeeze(-1)
        return torch.normal(mu, sigma).cpu().numpy()


def draw_values(model: TabVAE, z: torch.Tensor, pattern: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Decode latents with a given missing-value pattern, then draw one value per cell (draw_cells).

    Args:
        model (TabVAE): The trained continuous VAE.
        z (torch.Tensor): The latents, shape (patients, z_dim).
        pattern (torch.Tensor): 1 = has a value, 0 = missing, shape (patients, columns).

    Returns:
        tuple[np.ndarray, np.ndarray]: The drawn scores and the presence probabilities, both (patients, columns).
    """
    with torch.no_grad():
        outputs = model.decode_from_latent(z, pattern)
        return draw_cells(outputs), torch.sigmoid(outputs[6]).cpu().numpy()


def presence_at_rate(probabilities: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """The missing-value rule of the decoding steps: per column, the highest probabilities have a value.

    Args:
        probabilities (np.ndarray): The presence probabilities, shape (patients, columns).
        rates (np.ndarray): The real share of patients with a value, per column.

    Returns:
        np.ndarray: True = has a value, same shape as probabilities.
    """
    limits = [np.quantile(probabilities[:, j], max(0.0, 1.0 - rate)) for j, rate in enumerate(rates)]
    return probabilities > np.array(limits)


def pattern_error(real: pd.DataFrame, other: pd.DataFrame) -> float | None:
    """The mean |difference| between the correlations of two missing-value patterns.

    Args:
        real (pd.DataFrame): The real scores (NaN = missing).
        other (pd.DataFrame): The other scores, same columns.

    Returns:
        float | None: The error over the pairs of columns whose pattern varies in both tables (None without one).
    """
    a, b = real.notna().astype(float).corr().to_numpy(), other.notna().astype(float).corr().to_numpy()
    upper = np.triu_indices(len(a), k=1)
    difference = np.abs(a - b)[upper]
    difference = difference[~np.isnan(difference)]
    return float(difference.mean()) if difference.size else None


def on_output_levels(real: pd.DataFrame, other: pd.DataFrame, transformers: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both tables converted to original units (as decode_dataset does), then scored by the real mid-ranks.

    The scores come from a mid-rank normal score fitted on the converted real values, and not from the saved
    transformer, because scikit-learn's can send a clipped end value to its isolated bound (see normal_score.py).

    Args:
        real (pd.DataFrame): The real scores, one column per variable (NaN = missing), no empty column.
        other (pd.DataFrame): The other scores, same columns.
        transformers (dict): The fitted transformer of each column (quantile_transformers.pkl).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The scores of the real values, and of the values the output really holds.
    """
    pair = ({}, {})
    for column in real.columns:
        real_values, other_values = (inverse_quantile(t[column].to_numpy(dtype=np.float64), transformers[column])
                                     for t in (real, other))
        mid_rank = MidRankNormalTransformer().fit(real_values[~np.isnan(real_values)].reshape(-1, 1))
        for out, values in zip(pair, (real_values, other_values)):
            out[column] = mid_rank.transform(values.reshape(-1, 1)).ravel()
    return pd.DataFrame(pair[0]), pd.DataFrame(pair[1])


def column_scores(real: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """The Wasserstein distance and the signed shift of the mean of each column.

    Args:
        real (pd.DataFrame): The real scores (NaN = missing).
        other (pd.DataFrame): The other scores, same columns.

    Returns:
        pd.DataFrame: distance and shift, one row per column (NaN if a column of either table is empty).
    """
    rows = {}
    for column in real.columns:
        r, o = real[column].dropna().to_numpy(), other[column].dropna().to_numpy()
        usable = len(r) and len(o)
        rows[column] = {"distance": wasserstein_distance(r, o) if usable else np.nan,
                        "shift": float(o.mean() - r.mean()) if usable else np.nan}
    return pd.DataFrame.from_dict(rows, orient="index")


def table_scores(real: pd.DataFrame, other: pd.DataFrame, transformers: dict,
                 tail_levels: list[float]) -> dict[str, float | None]:
    """The scores of one table (see the module docstring).

    Args:
        real (pd.DataFrame): The real scores (NaN = missing).
        other (pd.DataFrame): The other scores, same columns.
        transformers (dict): The fitted transformer of each column.
        tail_levels (list[float]): The tail levels of tail_mass_error.

    Returns:
        dict[str, float | None]: One value per name of SCORES.
    """
    columns = column_scores(real, other)
    filled = [c for c in real.columns if real[c].notna().any() and other[c].notna().any()]
    _, _, structure = structural_fidelity(real, other, list(real.columns), [], [])
    return {"distance": float(columns["distance"].mean()),
            "in values": float(column_scores(*on_output_levels(real, other, transformers))["distance"].mean()),
            "shift": float(columns["shift"].abs().mean()),
            "corr": structure["frobenius_norm_normalized"],
            "tails": tail_mass_error(real[filled], other[filled], tail_levels),
            "pattern": pattern_error(real, other)}


def mean_scores(rows: list[dict[str, float | None]]) -> dict[str, float | None]:
    """The mean of each score over several draws, leaving out the undefined ones.

    Args:
        rows (list[dict[str, float | None]]): One entry per draw (see table_scores).

    Returns:
        dict[str, float | None]: The means (None if a score is never defined).
    """
    out = {}
    for name in SCORES:
        known = [r[name] for r in rows if r[name] is not None]
        out[name] = float(np.mean(known)) if known else None
    return out


def spearman_pairs(continuous: pd.DataFrame, ordinal: pd.DataFrame) -> pd.Series:
    """The Spearman correlation of every pair with at least one continuous column.

    Args:
        continuous (pd.DataFrame): The continuous columns.
        ordinal (pd.DataFrame): The ordinal columns of the same patients.

    Returns:
        pd.Series: (column, column) -> correlation.
    """
    matrix = pd.concat([continuous.reset_index(drop=True), ordinal.reset_index(drop=True)], axis=1).corr(
        method="spearman")
    names = list(matrix.columns)
    return pd.Series({(a, b): matrix.iat[i, j] for i, a in enumerate(continuous.columns)
                      for j, b in enumerate(names) if j > i}, dtype=float)


def load_continuous_vae(experiment: Experiment, n_columns: int) -> tuple[TabVAE, torch.Tensor, int]:
    """The trained continuous VAE every later step uses, and the latents of the real patients.

    Args:
        experiment (Experiment): The experiment folder.
        n_columns (int): The number of continuous columns.

    Returns:
        tuple[TabVAE, torch.Tensor, int]: The model (evaluation mode), the latents (patients, z_dim), the run number.

    Raises:
        FileNotFoundError: If the checkpoint or the latents are missing.
    """
    run, latents_file = select_best_run(experiment.vae_cont_metrics)
    checkpoint = checkpoint_of(run, experiment.vae_cont_models)
    if not os.path.isfile(latents_file):
        raise FileNotFoundError(f"{latents_file} not found: it is written by the step train_continuous_vae")
    latents = np.load(latents_file)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)   # a state dict: tensors only
    sizes = read_sizes(state, n_num=n_columns)
    check_latent_width(latents, sizes["z_dim"], checkpoint)
    model = TabVAE(n_num=n_columns, **sizes)
    load_state_dict_checked(model, state)
    return model.eval(), torch.from_numpy(latents.astype(np.float32)), run


def decode_ways(model: TabVAE, z: torch.Tensor, real: pd.DataFrame,
                n_draws: int = N_DRAWS) -> dict[str, list[pd.DataFrame]]:
    """Decode the latents of the real patients in the ways of the module docstring, as the model's pipeline decodes.

    Args:
        model (TabVAE): The trained continuous VAE.
        z (torch.Tensor): The latents, row i = real patient i.
        real (pd.DataFrame): The real scores (NaN = missing).
        n_draws (int): The number of decodings per way.

    Returns:
        dict[str, list[pd.DataFrame]]: way -> one table of scores per draw. The ways are PREDICTED_PATTERN and
            REAL_PATTERN for missing_head_input "latent", PREDICTED, EMPTIED and REAL_PATTERN otherwise.

    Raises:
        ValueError: If the latents and the real table do not have the same number of patients.
    """
    if len(z) != len(real):
        raise ValueError(f"{len(z)} latents but {len(real)} patients: they are not from the same training")
    observed = real.notna().to_numpy()
    pattern = torch.from_numpy(observed.astype(np.float32))
    if pipeline_way(model) == PREDICTED_PATTERN:
        tables = {PREDICTED_PATTERN: [], REAL_PATTERN: []}
        with torch.no_grad():   # the decoding is deterministic: only the draws change
            outputs, chosen = decode_with_predicted_pattern(model, z, observed.mean(axis=0))
        chosen = chosen.cpu().numpy() > 0
    else:
        tables = {PREDICTED: [], EMPTIED: [], REAL_PATTERN: []}
    for _ in range(n_draws):
        if PREDICTED_PATTERN in tables:
            values = draw_cells(outputs)
            tables[PREDICTED_PATTERN].append(pd.DataFrame(np.where(chosen, values, np.nan), columns=real.columns))
        else:
            values, probabilities = draw_values(model, z, torch.ones_like(pattern))
            predicted = presence_at_rate(probabilities, observed.mean(axis=0))
            tables[PREDICTED].append(pd.DataFrame(np.where(predicted, values, np.nan), columns=real.columns))
            tables[EMPTIED].append(pd.DataFrame(np.where(observed, values, np.nan), columns=real.columns))
        values, _ = draw_values(model, z, pattern)
        tables[REAL_PATTERN].append(pd.DataFrame(np.where(observed, values, np.nan), columns=real.columns))
    return tables


def _is_known(value: float | None) -> bool:
    """True if a score was computed (not None, not NaN).

    Args:
        value (float | None): A score.

    Returns:
        bool: Whether it can be compared.
    """
    return value is not None and not np.isnan(value)


def missing_pattern_verdict(scores: dict[str, dict[str, float | None]], way: str) -> list[str]:
    """The missing-pattern verdict: does the pipeline's way lose more than two halves of the real patients differ?

    For each score of PATTERN_SCORES: (way - REAL_PATTERN) <= HALVES passes.

    Args:
        scores (dict[str, dict[str, float | None]]): line name -> scores (must hold way, REAL_PATTERN and HALVES).
        way (str): The way the pipeline decodes (pipeline_way).

    Returns:
        list[str]: A title line, then one line per score ending with PASS, FAIL or "not computed".
    """
    lines = [f"Missing pattern: {way} - {REAL_PATTERN} <= {HALVES}"]
    for name in PATTERN_SCORES:
        output, best, halves = scores[way][name], scores[REAL_PATTERN][name], scores[HALVES][name]
        if not all(_is_known(v) for v in (output, best, halves)):
            lines.append(f"  {name}: not computed")
            continue
        gap = output - best
        verdict = "PASS" if gap <= halves + LIMIT_TOLERANCE else "FAIL"
        lines.append(f"  {name}: {output:.3f} - {best:.3f} = {gap:.3f}, two halves {halves:.3f}: {verdict}")
    return lines


def remembered_verdict(own_mean: pd.Series, limit: float = OWN_CORRELATION_LIMIT) -> list[str]:
    """The columns-remembered verdict: does every column's decoded mean follow the patient's own value?

    Args:
        own_mean (pd.Series): column -> "own, mean" (NaN = no correlation: fewer than two values or a constant).
        limit (float): The smallest correlation that passes.

    Returns:
        list[str]: One line ending with PASS, or with FAIL and the columns below the limit, the lowest first
            (those without a correlation first of all).
    """
    title = f"Columns remembered: own, mean >= {limit:g}"
    low = own_mean[~(own_mean >= limit - LIMIT_TOLERANCE)].sort_values(na_position="first")
    if low.empty:
        return [f"{title}: PASS, {len(own_mean)} columns"]
    named = ", ".join(f"{c} ({'none' if np.isnan(v) else f'{v:.2f}'})" for c, v in low.items())
    return [f"{title}: FAIL, {len(low)} of {len(own_mean)} columns: {named}"]


def halves_scores(real: pd.DataFrame, transformers: dict, tail_levels: list[float],
                  seed: int) -> dict[str, float | None]:
    """The scores of one random half of the real patients against the other, averaged over N_DRAWS splits.

    Args:
        real (pd.DataFrame): The real scores.
        transformers (dict): The fitted transformer of each column.
        tail_levels (list[float]): The tail levels.
        seed (int): Seed of the splits.

    Returns:
        dict[str, float | None]: See table_scores.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(N_DRAWS):
        order, half = rng.permutation(len(real)), len(real) // 2
        first, second = (real.iloc[i].reset_index(drop=True) for i in (order[:half], order[half:]))
        empty = [c for c in real.columns if not (first[c].notna().any() and second[c].notna().any())]
        rows.append(table_scores(first.drop(columns=empty), second.drop(columns=empty), transformers, tail_levels))
    return mean_scores(rows)


def format_check(scores: dict[str, dict[str, float | None]], columns: pd.DataFrame, pairs: pd.DataFrame, run: int,
                 n_patients: int, tail_levels: list[float], way: str, verdicts: list[str]) -> str:
    """The text of the log file.

    Args:
        scores (dict[str, dict[str, float | None]]): line name -> scores.
        columns (pd.DataFrame): The per-column table.
        pairs (pd.DataFrame): The listed pairs (may be empty).
        run (int): The VAE run used.
        n_patients (int): The number of real patients.
        tail_levels (list[float]): The tail levels.
        way (str): The way the pipeline decodes (pipeline_way).
        verdicts (list[str]): The lines of the two verdicts.

    Returns:
        str: The summary, the verdicts, and the two tables.
    """
    summary = pd.DataFrame.from_dict(scores, orient="index")[list(SCORES)].astype(float)
    lines = ["Continuous decoder as the pipeline decodes it and with the real missing-value pattern: averages and "
             "counts only.",
             f"Continuous VAE run {run}, {n_patients} patients, {len(columns)} columns, {N_DRAWS} draws per way, "
             f"tail levels {tail_levels}. The pipeline decodes this model as: {way}. Lower is better everywhere.", "",
             summary.to_string(float_format="%.3f", na_rep="-"), "",
             *verdicts, "",
             "Per column (shift = synthetic mean - real mean, in normal scores; own = correlation with the patient's "
             "own value), fewest patients first:", "",
             columns.to_string(float_format="%.2f", na_rep="-"), "",
             f"Spearman correlations of the pairs with |real| >= {STRONG_CORRELATION:g} "
             f"(at most {MAX_PAIRS}, largest loss first).",
             "The ordinal columns are the real ones except in the final table:", ""]
    lines.append(pairs.to_string(float_format="%.2f", na_rep="-") if len(pairs) else "none")
    return "\n".join(lines) + "\n"


def pair_table(correlations: dict[str, pd.Series], real: pd.Series) -> pd.DataFrame:
    """The strongly correlated pairs, and their correlation in each table.

    Args:
        correlations (dict[str, pd.Series]): table name -> correlation of each pair.
        real (pd.Series): The real correlations.

    Returns:
        pd.DataFrame: At most MAX_PAIRS rows, the largest loss in the last table first.
    """
    table = pd.DataFrame({"real": real, **correlations})
    table = table[table["real"].abs() >= STRONG_CORRELATION]
    loss = (table["real"] - table[table.columns[-1]]).abs().sort_values(ascending=False, na_position="first")
    table = table.loc[loss.index[:MAX_PAIRS]]
    table.index = [f"{a} x {b}" for a, b in table.index]
    return table


def decoder_mask_check(cfg: Config, experiment: Experiment) -> None:
    """Score the continuous decoder with and without the real missing-value pattern; write a log file.

    Args:
        cfg (Config): The run config (decoding.seed, tails.levels).
        experiment (Experiment): The experiment folder (reads the processed dataset, the trained continuous VAE and
            its latents, the transformers and, if present, the synthetic table; writes the log in diagnostics/).

    Raises:
        FileNotFoundError: If a file is missing (the message names the step that writes it).
        ValueError: If the latents and the processed dataset do not have the same patients.
    """
    for path, step in ((experiment.dataset_csv, "build_dataset"), (experiment.quantile_transformers, "build_dataset"),
                       (experiment.vae_cont_train_config, "train_continuous_vae")):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: it is written by the step {step}")
    with open(experiment.vae_cont_train_config, encoding="utf-8") as f:
        continuous = json.load(f)["continuous_cols"]
    with open(experiment.quantile_transformers, "rb") as f:
        transformers = pickle.load(f)              # the experiment's own file, as decode_dataset loads it
    data, _, ordinal, _ = load_typed_real(experiment.dataset_csv)
    real, real_ordinal = data[continuous], data[ordinal]
    model, z, run = load_continuous_vae(experiment, len(continuous))
    levels = list(cfg.tails.levels)

    set_seed(cfg.decoding.seed)
    way = pipeline_way(model)
    tables = decode_ways(model, z, real)
    scores = {HALVES: halves_scores(real, transformers, levels, cfg.decoding.seed)}
    per_column = {"observed": real.notna().sum()}
    per_column["own, mean"] = own_correlation(real, mixture_means(model, z, real))
    # the per-patient match of the values as the pipeline draws them: with 1 everywhere for an old model (the
    # emptied table holds the same values on the real cells), with the predicted pattern otherwise
    drawn_as_output = EMPTIED if way == PREDICTED else PREDICTED_PATTERN
    for drawn, name in ((REAL_PATTERN, "own, draw"), (drawn_as_output, f"own, {SHORT_NAMES[way]}")):
        per_column[name] = sum(own_correlation(real, t) for t in tables[drawn]) / N_DRAWS
    correlations = {}
    for drawn, draws in tables.items():
        scores[drawn] = mean_scores([table_scores(real, t, transformers, levels) for t in draws])
        each = [column_scores(real, t) for t in draws]
        if drawn != EMPTIED:
            per_column[f"distance, {SHORT_NAMES[drawn]}"] = sum(e["distance"] for e in each) / len(each)
            per_column[f"shift, {SHORT_NAMES[drawn]}"] = sum(e["shift"] for e in each) / len(each)
        if drawn != PREDICTED:
            correlations[SHORT_NAMES[drawn]] = sum(spearman_pairs(t, real_ordinal) for t in draws) / len(draws)
    if os.path.isfile(experiment.synthetic_csv):
        final = load_synthetic(experiment.synthetic_csv, continuous + ordinal, categorical_cols=ordinal)
        values = final[continuous].apply(pd.to_numeric, errors="coerce")
        scores[FINAL] = table_scores(real, values, transformers, levels)
        each = column_scores(real, values)
        per_column["distance, final"], per_column["shift, final"] = each["distance"], each["shift"]
        correlations["final"] = spearman_pairs(values, final[ordinal])

    verdicts = missing_pattern_verdict(scores, way) + remembered_verdict(per_column["own, mean"])
    text = format_check(scores, pd.DataFrame(per_column).sort_values("observed"),
                        pair_table(correlations, spearman_pairs(real, real_ordinal)), run, len(real), levels,
                        way, verdicts)
    os.makedirs(experiment.diagnostics_dir, exist_ok=True)
    path = os.path.join(experiment.diagnostics_dir, LOG_NAME)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Decoder check written to {path}")


if __name__ == "__main__":
    run_from_command_line(decoder_mask_check)
