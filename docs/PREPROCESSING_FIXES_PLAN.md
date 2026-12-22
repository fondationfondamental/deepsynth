# Plan: preprocessing and β-controller fixes (before the tail-guiding losses)

Status: plan, not started. Written 2026-12-21 for a coding agent working in this repository.
Owner: Engin. Background: `SCIENCE_NOTES.md` §21 (β controller sign) and §27 (±5.2 artefact),
`docs/TAIL_GUIDING_OBJECTIVES_PLAN.md`, `docs/LATENT_SIZE_PCA_PLAN.md`.

---

## 0. Rules (mandatory, read first)

1. **Never open, read, preview or print a data file** (CSV, NPY, PKL, XLSX...) in `data/` or `experiments/`.
   Any script that needs data prints **only aggregate counts** (number of distinct values, shares, column names),
   never a value, a category label or a patient id, and **Engin runs it**.
2. `CLAUDE.md`: before writing code, explain what, why and how, with examples, and wait for Engin's approval.
   One PR per fix below.
3. PEP8, type hints, docstrings, pytest on fake data (normal + edge + invalid cases).
4. Every new setting goes in `run.config.example.yaml`, `schizo.config.yaml`, `bipolar.config.yaml`,
   `tests/fixtures/pipeline.config.yaml`, all `configs/**` test configs, and is validated in `deepsynth/config.py`.
   **Each default keeps today's behaviour**; `tests/reproducibility/compare_experiments.py` on the reference must show
   no difference.

---

## 1. Why these come first

Screenshots of the SZ reports (2026-12-21) show problems no loss term can repair, because they are in how the data is
represented before any model sees it:

| Seen in the report | Cause | Fix |
|---|---|---|
| Isolated real points at ±5.2 (psqi_, wurstot, ctq33) | scikit-learn maps every min/max value to ±5.199 (§27) | Fix 1: mid-rank normal score |
| `eq5d_` in SZ: real −5.20 ± 0.00, synthetic smeared around it | the column is constant among observed patients; the dominance filter only checks cat/ord columns | Fix 2: dominance rule for continuous columns |
| ctq33 / ctq37: staircase CDF, ~25 % at the floor in real vs ~14 % synthetic | few-level (Likert-like) items typed `continue` | Fix 3: retype few-level columns as `ord` |
| `target_kld` 4.0 never reached by the categorical VAE | its β controller error has the opposite sign of the continuous one (§21) | Fix 4: switchable sign |

---

## 2. Fix 1: mid-rank normal score (replaces scikit-learn's quantile transform, behind a switch)

**New key**: `preprocessing.normal_score: sklearn_quantile | mid_rank` (default `sklearn_quantile` = today).

**New class** `MidRankNormalTransformer` in `deepsynth/preprocessing/normal_score.py`, same interface as the
scikit-learn object it replaces (`fit`, `transform`, `inverse_transform`, picklable), so `decode_dataset.py`
(`inverse_quantile`) and `evaluation/tails.py` (`stage_values`) keep working unchanged.

- **fit(x)** on the non-missing values of one column (after the optional clip): sort the distinct values v_1 < … < v_m
  with counts c_j; n = Σ c_j. Mid-rank probability of each distinct value (ties share their average rank):
  p_j = (Σ_{i<j} c_i + c_j / 2) / n. Normal score z_j = Φ⁻¹(p_j). Store (v_j, z_j).
- **transform(x)**: exact training values → their z_j; values between two training values → linear interpolation
  in z; values outside [v_1, v_m] → z_1 / z_m. Missing stays missing.
- **inverse_transform(z)**: linear interpolation from z back to v; z below z_1 / above z_m → v_1 / v_m (same
  "never leave the observed range" rule as today).
- **Example** (n = 263, all values distinct): max → p = 262.5/263 → z ≈ +2.89; next → +2.53. Today: +5.20 and +2.67.
- **Edge cases**: a single distinct value → p = 0.5, z = 0 for all (no ±5.2); two distinct values → two points.

**Diagnostic script first** (`scripts/diagnostics/bound_counts.py`, Engin runs it on an existing experiment): for each
continuous column of `processed/dataset.csv`, print only the column name and the **share of observed rows at exactly
±5.199** (and the number of distinct values). This measures how much of the data sits on the artefact today, with
the [2, 98] clip and without.

**Tests**: monotonic; inverse(transform(x)) == x for training values; max of n distinct values → Φ⁻¹(1 − 0.5/n);
ties get the same z; constant column → 0; NaN preserved; pickle round-trip; with `sklearn_quantile` the processed
dataset is byte-identical to today.

## 3. Fix 2: dominance rule for continuous columns

`filter_dominant` (`build_dataset.py`) is applied to `cat` and `ord` columns only. A continuous column where one
value is more than `preprocessing.max_dominance` of the observed values (e.g. `eq5d_` in SZ, 100 %) carries only
its missingness pattern.

**New key**: `preprocessing.continuous_dominance: keep | drop` (default `keep` = today). With `drop`, apply the same
rule to `continue` columns, and print the dropped column names with their dominant share (share only, no value).

**Before coding**: ask Engin what `eq5d_` is (index or item) and whether it is expected to be constant in FACE-SZ;
if not, it is a data question for the QA team, not a model question.

**Tests**: a 99 %-one-value continuous column is dropped with `drop`, kept with `keep`; a column with 50/50 is kept.

## 4. Fix 3: few-level continuous columns typed as ordinal

Types come from the human-reviewed types file (`input.types_file`, e.g. `data/SZ/types.yaml`). Do **not** retype
automatically.

1. Engin runs `python -m deepsynth.preprocessing.infer_data_types` on the SZ input (it prints only types and reasons,
   e.g. `check: 5 integer values, maybe ord`). The agent lists, from that output and the current types file, the
   columns typed `continue` that the tool flags as few-level (≤ `--max-ord-levels`, default 10).
2. Engin decides per column (CTQ items, sleep items, etc.) and edits a **copy** of the types file
   (`data/SZ/types_ordfix.yaml`), so the reference stays reproducible.
3. Add a **warning** in `check_input` / `build_dataset`: "continuous column X has only N distinct values; consider
   ord" (count only). No behaviour change.
4. New test config `configs/preprocessing/schizo_ordfix/` pointing to the copied types file.

**Tests**: the warning fires for a 5-level integer column typed `continue`, not for a 40-level one; it prints no value.

## 5. Fix 4: categorical VAE β-controller sign

`deepsynth/vae_cat/model.py:1068` uses `e = target_kld - epoch_kld`; the continuous VAE
(`deepsynth/vae_continue/model.py:930`) uses `e = epoch_kld - target_kld`. With the categorical sign, a KLD below its
target **raises** β, which pushes the KLD further down: the reference run shows KLD 0.3–0.75 against a target of 4.0
while β climbs from 0.05 to ~0.16 (§21).

**New key**: `vae.categorical_training.beta_error_sign: target_minus_kld | kld_minus_target`
(default `target_minus_kld` = today). With `kld_minus_target`, the categorical controller works like the continuous one.

**Re-choose the target**: `target_kld` is **per latent dimension** (KLD is averaged over dimensions). With the fixed
sign and a smaller latent (64), search `target_kld` in e.g. `[0.5, 1.0, 2.0]` (phase 1 of the categorical search)
instead of the single 4.0. Explain to Engin the expected total (per-dim × z_dim) before choosing the grid.

**Tests**: on a toy run, with `kld_minus_target`, a KLD above target makes β rise and a KLD below makes it fall; with
the default the β trajectory is identical to today's.

## 6. Runs (one change each, in `configs/preprocessing/<name>/` with a README like `configs/latent/`)

Base: the best current configuration from the latent experiments (Engin chooses which one).

| Folder | Change |
|---|---|
| `schizo_midrank` | `normal_score: mid_rank` |
| `schizo_contdominance` | `continuous_dominance: drop` |
| `schizo_ordfix` | the reviewed types file |
| `schizo_betasign` | `beta_error_sign: kld_minus_target` + `target_kld` search `[0.5, 1.0, 2.0]` |
| `schizo_preproc_all` | the four together |

**Compare** with the base: tail report (final outer 5 % and 1 %, floor/ceiling shares of the ordinal levels),
fidelity (JSD, Wasserstein, Frobenius, 2-/3-way accuracy gap to the real-vs-real ceiling, **discriminator AUC**:
fixes 1 and 3 should lower it), privacy, and the PCA script. Note: fix 3 moves columns from the continuous to the
categorical side, so per-type means (JSD, Wasserstein) are over different column sets: compare per variable as well.

## 7. Order

1. Diagnostic `bound_counts.py` (Engin runs it) + Fix 1 (PR).
2. Fix 2 (PR, after Engin's answer on `eq5d_`).
3. Fix 3 (types review with Engin, then warning PR).
4. Fix 4 (PR).
5. Runs, results in `docs/results/PREPROCESSING_FIXES_RESULTS.md`, decision with Engin. Then the tail-guiding plan.
