"""How much does the continuous decoder lose because it is told that no value is missing? (nothing is trained)

A diagnostic, not a pipeline step: it changes no file of the experiment and writes one text file,
diagnostics/decoder_mask_check.log, with averages and counts per column (no patient row, no value, no id).

The continuous VAE is trained with two decoder inputs: the latent vector and the missing-value pattern of the
patient (1 = has a value, 0 = missing). The decoding steps give it 1 everywhere, a pattern that is rare in
training when many cells are missing. This check decodes the latents of the real patients, saved by the
training, with the same trained decoder in three ways:

    all present, predicted missing cells   as decode.py and reconstruct.py do: 1 everywhere, then the missing cells
                                           come from the decoder's own presence probabilities
    all present, real missing cells        1 everywhere, then the cells missing in the real data are emptied: only
                                           the values differ from the next line
    real pattern                           the decoder gets the real pattern, as in training

Two more lines give the scale: two random halves of the real patients compared with each other (the best that
can be expected at that sample size), and the final synthetic table if the experiment has one. The last way uses
the real pattern, which a generator has to produce itself: it is the most that a corrected decoding can win at
this stage, not a prediction of the final scores.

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
not carry the value, and no later step can restore its correlations. "own, today" is a drawn value with 1 everywhere.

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
from deepsynth.vae_continue.model import TabVAE

LOG_NAME = "decoder_mask_check.log"
N_DRAWS = 5                       # decodings averaged per way (the decoder draws at random)
STRONG_CORRELATION = 0.3          # pairs listed: |real Spearman correlation| at least this
MAX_PAIRS = 25                    # pairs listed at most, the largest losses first
PREDICTED = "all present, predicted missing cells"
EMPTIED = "all present, real missing cells"
REAL_PATTERN = "real pattern"
HALVES = "two halves of the real patients"
FINAL = "final synthetic table"
SCORES = ("distance", "in values", "shift", "corr", "tails", "pattern")


def draw_values(model: TabVAE, z: torch.Tensor, pattern: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Decode latents with a given missing-value pattern: one mixture component per cell, then one value from it.

    Args:
        model (TabVAE): The trained continuous VAE.
        z (torch.Tensor): The latents, shape (patients, z_dim).
        pattern (torch.Tensor): 1 = has a value, 0 = missing, shape (patients, columns).

    Returns:
        tuple[np.ndarray, np.ndarray]: The drawn scores and the presence probabilities, both (patients, columns).
    """
    with torch.no_grad():
        _, pi_logits, mus, log_sigmas, _, _, presence_logits, _, _ = model.decode_from_latent(z, pattern)
        n, columns, components = mus.shape
        chosen = torch.multinomial(torch.softmax(pi_logits, dim=-1).view(-1, components), 1).view(n, columns, 1)
        mu = mus.gather(-1, chosen).squeeze(-1)
        sigma = torch.exp(log_sigmas).clamp(1e-4, 1e4).gather(-1, chosen).squeeze(-1)
        return torch.normal(mu, sigma).cpu().numpy(), torch.sigmoid(presence_logits).cpu().numpy()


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


def own_correlation(real: pd.DataFrame, decoded: pd.DataFrame) -> pd.Series:
    """The Spearman correlation of each column with the same patients' real values.

    Args:
        real (pd.DataFrame): The real scores (NaN = missing).
        decoded (pd.DataFrame): The decoded scores of the same patients, same columns.

    Returns:
        pd.Series: One correlation per column (NaN if undefined).
    """
    return pd.Series({c: real[c].corr(decoded[c], method="spearman") for c in real.columns}, dtype=float)


def mixture_means(model: TabVAE, z: torch.Tensor, real: pd.DataFrame) -> pd.DataFrame:
    """The mean of the decoded mixture of every cell, with the real missing-value pattern.

    Args:
        model (TabVAE): The trained continuous VAE.
        z (torch.Tensor): The latents, row i = real patient i.
        real (pd.DataFrame): The real scores (NaN = missing).

    Returns:
        pd.DataFrame: The means, same shape as real (no missing cell).
    """
    pattern = torch.from_numpy(real.notna().to_numpy(np.float32))
    with torch.no_grad():
        _, pi_logits, mus, *_ = model.decode_from_latent(z, pattern)
        means = (torch.softmax(pi_logits, dim=-1) * mus).sum(-1)
    return pd.DataFrame(means.cpu().numpy(), columns=real.columns)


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
    state = torch.load(checkpoint, map_location="cpu")
    sizes = read_sizes(state, n_num=n_columns)
    check_latent_width(latents, sizes["z_dim"], checkpoint)
    model = TabVAE(n_num=n_columns, **sizes)
    load_state_dict_checked(model, state)
    return model.eval(), torch.from_numpy(latents.astype(np.float32)), run


def decode_three_ways(model: TabVAE, z: torch.Tensor, real: pd.DataFrame,
                      n_draws: int = N_DRAWS) -> dict[str, list[pd.DataFrame]]:
    """Decode the latents of the real patients in the three ways of the module docstring.

    Args:
        model (TabVAE): The trained continuous VAE.
        z (torch.Tensor): The latents, row i = real patient i.
        real (pd.DataFrame): The real scores (NaN = missing).
        n_draws (int): The number of decodings per way.

    Returns:
        dict[str, list[pd.DataFrame]]: way -> one table of scores per draw.

    Raises:
        ValueError: If the latents and the real table do not have the same number of patients.
    """
    if len(z) != len(real):
        raise ValueError(f"{len(z)} latents but {len(real)} patients: they are not from the same training")
    observed = real.notna().to_numpy()
    pattern = torch.from_numpy(observed.astype(np.float32))
    tables = {PREDICTED: [], EMPTIED: [], REAL_PATTERN: []}
    for _ in range(n_draws):
        values, probabilities = draw_values(model, z, torch.ones_like(pattern))
        predicted = presence_at_rate(probabilities, observed.mean(axis=0))
        tables[PREDICTED].append(pd.DataFrame(np.where(predicted, values, np.nan), columns=real.columns))
        tables[EMPTIED].append(pd.DataFrame(np.where(observed, values, np.nan), columns=real.columns))
        values, _ = draw_values(model, z, pattern)
        tables[REAL_PATTERN].append(pd.DataFrame(np.where(observed, values, np.nan), columns=real.columns))
    return tables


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
                 n_patients: int, tail_levels: list[float]) -> str:
    """The text of the log file.

    Args:
        scores (dict[str, dict[str, float | None]]): line name -> scores.
        columns (pd.DataFrame): The per-column table.
        pairs (pd.DataFrame): The listed pairs (may be empty).
        run (int): The VAE run used.
        n_patients (int): The number of real patients.
        tail_levels (list[float]): The tail levels.

    Returns:
        str: The three tables.
    """
    summary = pd.DataFrame.from_dict(scores, orient="index")[list(SCORES)].astype(float)
    lines = ["Continuous decoder with and without the real missing-value pattern: averages and counts only.",
             f"Continuous VAE run {run}, {n_patients} patients, {len(columns)} columns, {N_DRAWS} draws per way, "
             f"tail levels {tail_levels}. Lower is better everywhere.", "",
             summary.to_string(float_format="%.3f", na_rep="-"), "",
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
    tables = decode_three_ways(model, z, real)
    scores = {HALVES: halves_scores(real, transformers, levels, cfg.decoding.seed)}
    per_column = {"observed": real.notna().sum()}
    per_column["own, mean"] = own_correlation(real, mixture_means(model, z, real))
    for way, name in ((REAL_PATTERN, "own, draw"), (EMPTIED, "own, today")):
        per_column[name] = sum(own_correlation(real, t) for t in tables[way]) / N_DRAWS
    correlations = {}
    for way, draws in tables.items():
        scores[way] = mean_scores([table_scores(real, t, transformers, levels) for t in draws])
        each = [column_scores(real, t) for t in draws]
        if way != EMPTIED:
            name = "today" if way == PREDICTED else REAL_PATTERN
            per_column[f"distance, {name}"] = sum(e["distance"] for e in each) / len(each)
            per_column[f"shift, {name}"] = sum(e["shift"] for e in each) / len(each)
        if way != PREDICTED:
            name = "all present" if way == EMPTIED else REAL_PATTERN
            correlations[name] = sum(spearman_pairs(t, real_ordinal) for t in draws) / len(draws)
    if os.path.isfile(experiment.synthetic_csv):
        final = load_synthetic(experiment.synthetic_csv, continuous + ordinal, categorical_cols=ordinal)
        values = final[continuous].apply(pd.to_numeric, errors="coerce")
        scores[FINAL] = table_scores(real, values, transformers, levels)
        each = column_scores(real, values)
        per_column["distance, final"], per_column["shift, final"] = each["distance"], each["shift"]
        correlations["final"] = spearman_pairs(values, final[ordinal])

    text = format_check(scores, pd.DataFrame(per_column).sort_values("observed"),
                        pair_table(correlations, spearman_pairs(real, real_ordinal)), run, len(real), levels)
    os.makedirs(experiment.diagnostics_dir, exist_ok=True)
    path = os.path.join(experiment.diagnostics_dir, LOG_NAME)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Decoder check written to {path}")


if __name__ == "__main__":
    run_from_command_line(decoder_mask_check)
