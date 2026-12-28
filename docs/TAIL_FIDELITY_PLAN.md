# Plan: measure and fix the loss of extreme values (distribution tails)

Status (checked in the code 2026-12-22): PR 1 (tail metrics, step `evaluate_tails`, `tails:` config section) done;
PR 2 (switches T3–T6) not done; the rules file of Plan 2 not done. Written 2026-12-17 for a coding agent.
Two testing plans, in order: **Plan 1 (§1–§6)** on the current data; **Plan 2 (§7)** the same tests on the
QA-cleaned data, started only after Plan 1 is finished and decided.
Owner: Engin. Context: `CONTEXT.md` (folder above the repo), `SCIENCE_NOTES.md` §1, §14, §24, §26.

---

## 0. Read this first (mandatory rules)

1. **Never open, read, preview or print a data file** (CSV, Excel, Parquet, NPY, PKL, databases...) under `data/`
   or `experiments/`. Listing file names is fine. HTML reports and `*_scores.json` are fine to read. If you need to
   know a dataset's structure, write a script that prints only column names, types and shape, and ask Engin to run
   it. (`rules.md`, Rule 1.)
2. **`CLAUDE.md`: before writing or changing any code, explain what, why and how (with examples), and wait for
   Engin's approval.** Do this for each PR below.
3. Style: PEP8, type hints, docstrings (summary, Args, Returns, Raises) on every function, pytest only, normal +
   edge + invalid cases, "fix the implementation, not the tests".
4. Every new setting goes in `run.config.example.yaml`, `tests/fixtures/pipeline.config.yaml`, every config file of
   the repository, and is validated in `deepsynth/config.py` (every key required, no
   defaults in code). See `docs/ARCHITECTURE.md` §7 and §10.
5. **Default values must reproduce the reference runs bit for bit.** After each PR, rerun the reference config
   (or the affected steps on a copy of the experiment) and check with
   `python tests/reproducibility/compare_experiments.py <ref> <new>`: only the new files may differ.

---

## 1. Goal and hypothesis

**Problem.** Synthetic continuous variables have thinner tails than the real ones: extreme patients (very high or
very low scores, ages, counts) are under-represented. For clinical research the extremes matter.

**Hypothesis.** The tails are not lost because the diffusion model is Gaussian. All continuous variables are
quantile-transformed to N(0,1) before any model sees them, so the models work on Gaussian marginals by
construction. The tails are most likely cut by these parts of the pipeline, in this order of expected impact:

| # | Where | What it does to the tails |
|---|---|---|
| T1 | `deepsynth/preprocessing/build_dataset.py` (continuous block, `np.clip` with `preprocessing.clip_percentiles`, now `[2, 98]`) | Every value below p2 / above p98 is replaced by p2 / p98 **before training**. The inverse quantile transform can never go beyond that range, so the real extremes are unreachable. |
| T2 | Continuous VAE (`vae_continue/`) | The KL term shrinks unusual patients toward the latent centre; extremes are reconstructed closer to the mean. Latents are random draws from the last epoch (§14, §26). |
| T3 | `deepsynth/diffusion/sample.py`: `np.clip(X_gen, clip_low, clip_high)` (config `[-4, 4]`) | Cuts generated latents. |
| T4 | `deepsynth/diffusion/sample.py`, `_multicond_postprocess`: moment matching (each dimension rescaled to the training mean/std) | Forces the spread; can shrink tails if the generated distribution is heavier-tailed than Gaussian. |
| T5 | `deepsynth/fusion/decode.py` (~l.170–195): block std > 1.5 × training std → scaled down | Shrinks whole blocks. |
| T6 | `deepsynth/vae_continue/decode.py` (~l.540–550): latent std > 1.2 → rescaled to 1 | Shrinks the continuous block. |
| T7 | x0 clamp to [-6, 6] inside the reverse chain (hard-coded) | Probably negligible; leave it, but note it. |

**Plan.** (a) Measure the tails at every stage, against the *unclipped* real values. (b) Make T1, T3–T6 switchable
in the config, with defaults that keep today's behaviour. (c) Run a small ablation matrix and keep what improves
tails without hurting the other scores or privacy.

---

## 2. PR 1: tail metrics (new step `evaluate_tails`)

No change to any existing result. Only new files.

### 2.1 Where

- New module `deepsynth/evaluation/tails.py`, step function `evaluate_tails(cfg, experiment)`, runnable alone with
  `python -m deepsynth.evaluation.tails --config ... --experiment ...` (same pattern as `stages.py`).
- Add it to block 6 of `run_pipeline.py`, after `evaluate_stages`, before `write_report`.
- Output: `diffusion/tail_scores.json` (name it in `deepsynth/experiment.py`).
- Report: a new section "Extreme values (tails)" in `deepsynth/report/` (the report must stop and name the file if
  `tail_scores.json` is missing, like it does for `stage_scores.json`).

### 2.2 The reference must be the UNCLIPPED real data

`processed/dataset.csv` is already clipped at p2/p98, so comparing against it would hide T1. The step must get the
real continuous values **after stripping `<` and converting to numbers, but before clipping**, in original units.

- Refactor `build_dataset.py` so the reading + `<`-stripping + numeric conversion of the continuous columns is a
  function (e.g. `load_raw_continuous(cfg) -> pd.DataFrame`, indexed by patient id) that both `build_dataset` and
  `evaluate_tails` call. `build_dataset`'s output must not change (check with `compare_experiments.py`).
- Do not write this raw table to disk; compute in memory.
- Synthetic side: `diffusion/synthetic_data_decoded.csv` (original units).
- Time-of-day (`heure`) columns: skip them in this step (circular, no tails).

### 2.3 Per-stage view

For each stage table of `stages.py` that contains continuous columns (continuous VAE, no fusion, fusion, final),
take its continuous columns, apply the inverse of `processed/quantile_transformers.pkl`, and compute the same
metrics against the unclipped real data. This shows how much tail is lost at preprocessing (stage tables can never
exceed the clipped range), in the VAE, and in the diffusion.

### 2.4 Metrics, per continuous variable

Let `r` = real unclipped values (non-missing), `s` = synthetic values (non-missing).

1. **Tail mass ratio** at levels `L = [0.01, 0.05]` on each side:
   - upper: `share(s > quantile(r, 1 - L)) / L`;
   - lower: `share(s < quantile(r, L)) / L`.
   1.0 = same tail mass as real; < 1 = thin tails; > 1 = heavy tails.
   *Example*: real p99 of a score = 41. If 0.3 % of synthetic values exceed 41, the upper-1 % ratio is 0.3.
2. **Quantile error** at `q = [0.01, 0.025, 0.05, 0.95, 0.975, 0.99]`:
   `(quantile(s, q) - quantile(r, q)) / IQR(r)` (signed: negative upper error = tail too short).
3. **Tail Wasserstein**: Wasserstein-1 between the values of `r` and `s` beyond the real p95 (and below p5),
   divided by `std(r)`.
4. **Noise floor (bootstrap)**: draw `B` bootstrap samples of the real data of size `len(s)` (seeded), compute the
   tail mass ratios of each against the full real data, and keep the 2.5 / 97.5 percentiles. A variable is
   **"thin-tailed"** when its synthetic ratio is below the lower bound.

Summary scores in the JSON (per stage):
- mean upper / lower tail mass ratio at 1 % and 5 %;
- share of variables inside their bootstrap interval, per side and level;
- number of thin-tailed variables;
- mean |quantile error| at p1/p99 and p5/p95;
- mean tail Wasserstein.

### 2.5 Ordinal extremes

Many clinical scales are `ord` (questionnaire items). For every ordinal column: ratio of synthetic to real share of
the **lowest** and **highest** observed level (on `synthetic_data_full.csv` vs `processed/dataset.csv`, codes are
fine). Report the mean ratio and the columns whose ratio is outside its bootstrap interval. Note the decoding
temperature 1.5 (§12) probably inflates these; that is useful to see.

### 2.6 Privacy constraint on what the report shows

Real extreme quantiles are close to single patients' values. In the report and JSON:
- **never store or show the real minimum or maximum** of a variable;
- store real quantiles only from p1 / p99 inward;
- QQ plots: plot real quantiles on a grid from p1 to p99 only.

### 2.7 Report section

- Table: one row per stage, the summary scores of §2.4.
- Table: the 15 worst variables of the final table (lowest upper or lower 1 % ratio): ratios, quantile errors,
  bootstrap interval.
- Figure: QQ plots (real vs synthetic quantiles, grid p1–p99) for those 15, with the diagonal.
- Figure: per-variable upper-1 % ratio as bars, bootstrap interval as error bars.

### 2.8 Settings (new `tails:` section, all required)

```yaml
tails:
  levels: [0.01, 0.05]          # tail mass ratio levels, each side
  quantiles: [0.01, 0.025, 0.05, 0.95, 0.975, 0.99]
  tail_wasserstein_cut: 0.05    # tail Wasserstein beyond p95 / below p5
  bootstrap: 200                # bootstrap samples for the noise floor
  worst_n: 15                   # variables shown in the report tables and QQ plots
  seed: 0
```

### 2.9 Tests (fake data only, `tests/test_tails.py`)

- Identical real and synthetic: ratios = 1, quantile errors = 0.
- Synthetic = real clipped at p2/p98: upper and lower 1 % ratios = 0, flagged thin-tailed.
- Synthetic with heavier tails (e.g. Student-t vs normal): ratios > 1.
- Missing values ignored; a column with no non-missing value raises a clear error naming it.
- The JSON never contains the real min/max (assert on keys and values).
- `build_dataset` output unchanged after the refactor (existing tests + golden).
- The report section appears with the file, and the report stops naming `tail_scores.json` without it.

---

## 3. PR 2: switches for the tail-cutting steps

Defaults = today's behaviour; `compare_experiments.py` on the reference must show no difference.

| Switch | Config key | Default (= today) | "Off" |
|---|---|---|---|
| T1 preprocessing clip | `preprocessing.clip_percentiles` (exists) | `[2, 98]` | `[0, 100]` (no-op; verify `np.nanpercentile` at 0/100 = min/max) |
| T3 latent clip | `diffusion.clip_low` / `clip_high` (exist) | `-4.0` / `4.0` | allow `null` = no clip (validate in `config.py`) |
| T4 moment matching | new `diffusion.moment_matching: true` | `true` | `false` skips the rescale in `_multicond_postprocess` |
| T5 block std rule | new `decoding.block_std_max_ratio: 1.5` | `1.5` | `null` = rule off |
| T6 continuous std rule | new `decoding.cont_std_max: 1.2` | `1.2` | `null` = rule off |

Also log, in each step's output, whether each rule fired and the scale factor applied (they print today; keep that).

**Resampling without retraining.** T3 and T4 act at generation, inside `run_diffusion`, which also trains for
30,000 steps. Add a small tool (not a pipeline step), e.g. `python -m deepsynth.diffusion.resample --config ...
--experiment <copy of experiment>`, that loads the trained model saved by `run_diffusion` in `diffusion/run/`
(check the exact file name in `run.py` / `train.py`), regenerates the latents with the current `diffusion.*` settings
and the same seed, and writes `diffusion/run/X_num_train.npy`. Test: with default settings it reproduces the saved
`X_num_train.npy` exactly (use a tiny model trained on fake data in the test).

---

## 4. PR 3 (no code): the ablation runs

Run on every dataset the user has a reference run for. Always work on **copies** of the reference experiment folders for A-runs.

### 4.1 A-series: no retraining (cheap)

On a copy of each reference experiment folder (the user gives the paths):

| Run | T5 | T6 | T4 | T3 | Steps to rerun |
|---|---|---|---|---|---|
| A0 | on | on | on | on | `evaluate_tails` only (baseline) |
| A1 | **off** | **off** | on | on | `decode_synthetic` → evaluation block |
| A2 | off | off | **off** | on | `resample` → `decode_synthetic` → evaluation |
| A3 | off | off | off | **off** | same as A2 |

Repeat each with 3 decoding seeds (`decoding.seed`) to see the run-to-run noise of the tail metrics.

### 4.2 B-series: preprocessing clip (needs a full run)

To isolate the effect of the clip, **freeze the hyperparameters** to the reference winners: skip the searches
(`vae.search_phases` and `diffusion.search_phases` empty, with the `*_fallback` blocks set to the reference
`best_vae_config.json` / `best_phase.json` values). Otherwise a changed search would mix two effects.

| Run | `clip_percentiles` | Latent corrections |
|---|---|---|
| B1 | `[0.5, 99.5]` | as today |
| B2 | `[0, 100]` | as today |
| B3 | best of B1/B2 | best A-series setting |

### 4.3 C-series (later, separate ticket): continuous VAE

Only if tails are still thin after A and B: μ latents from the best epoch (§14, §26), lower `target_kld`, and a
check of reconstruction quality on the top/bottom 5 % of patients. After that, and only then, structural options
(heavy-tailed / Student-t diffusion noise, more mixture components).

---

## 5. How to decide (acceptance criteria)

A change is kept when, on **both** cohorts:

1. **Tails improve**: mean upper and lower 1 % tail mass ratios move toward 1, and the share of variables inside
   their bootstrap interval goes up, by more than the spread across the 3 decoding seeds.
2. **Nothing else gets worse beyond noise**: categorical JSD, continuous Wasserstein, correlation Frobenius,
   2-/3-way accuracy (vs the real-vs-real ceiling), MMD, Fréchet.
3. **No sign of copying extremes**: `close_to_real_share` and DCR p5 (synthetic → real) do not drop.
   Caveat: without a patient holdout (§1) this check is weak; flag any change, and note that the holdout story
   should land before any publication claim about tails.

Write the results in `docs/results/TAIL_FIDELITY_RESULTS.md`: one table per cohort (rows = runs, columns = the
tail summary scores + the main fidelity scores + the privacy scores), the decision, and the config to keep.

---

## 6. Order of work (Plan 1)

1. PR 1: `evaluate_tails` + report section + tests. Run on both reference experiments (A0). Send Engin the two
   tables "per stage" before going further: they already tell where the tails go.
2. PR 2: switches + resample tool + tests; reproduce the references bit for bit.
3. A-series, then B-series; results doc; decision with Engin.

---

# Plan 2: the same tests on the QA-cleaned data

**Start only after Plan 1 is finished and its decision is taken with Engin.** Reuse everything built in Plan 1
(`evaluate_tails`, the switches, the resample tool). Same rules as §0: never open the data files.

## 7.1 Why

The current inputs are not the QA-cleaned versions (label corrections, valid intervals...). In raw data many
extreme values are errors (wrong unit, typo, out-of-range score, miscoded label). The 2–98 clip is likely a blunt
guard against them, and it removes true extremes too. On QA data the remaining extremes are much more likely to be
real, so relaxing the clip (B-series) is meaningful there. Plan 2 answers: how much of the "tail problem" is data
noise, and what is the right clipping once the data is clean?

## 7.2 Setup (ask Engin; do not open the files)

1. Ask Engin for the paths of the quality-checked versions of the inputs and for where their rules live (a file, the
   thesauri, code...). Do not guess.
2. New configs `<dataset>_qa.config.yaml` (outside the repository, like every dataset config): copies of the current
   ones with only the input paths (and types file) changed.
3. Write a structure-only script (`scripts/qa/compare_structure.py`) that prints, for raw vs QA input: column names
   present in one and not the other, row counts, number of distinct patient ids, and for each common column its
   declared type. **It must print no values, no category labels, no patient ids.** Engin runs it and shares the
   output.
4. Re-run `infer_data_types` on the QA inputs and have Engin review the types file (QA may change levels or ranges).
5. `python run_pipeline.py --config <dataset>_qa.config.yaml --dry-run` for each dataset.

## 7.3 New metric: rule violations

Clinical validity is not measured by any fidelity score. Add it to `evaluate_tails` (or a sibling step
`evaluate_rules` if cleaner; explain the choice before coding).

**Rules file** (format to confirm with Engin once we know how the QA rules are stored; proposal):

```yaml
ranges:                      # valid ranges written by the user, NOT the observed min/max of the data
  var_a: [0, 100]
  score_total: [0, 40]
levels:                      # allowed codes / labels for cat and ord columns
  var_b: [L1, L2]
logic:                       # row-level rules, evaluated with pandas.eval on the decoded table
  - name: a_before_c
    expr: "var_a <= var_c"
  - name: total_is_sum
    expr: "abs(score_total - (item_1 + item_2 + item_3)) < 0.5"
```

- New key `tails.rules_file` (path or `null` = skip). Validate in `config.py`; refuse unknown columns with a clear
  error naming them.
- Evaluated on `diffusion/synthetic_data_decoded.csv` (original units and labels). Missing values never count as
  violations.
- Output in the JSON and the report: per rule, the share of synthetic rows violating it; the same on the real input
  as reference (expected ≈ 0 on QA data, > 0 on raw data); overall share of synthetic rows with at least one
  violation; the 15 most violated rules.
- Tests (fake data): no violation → 0; known violations counted exactly; missing ignored; bad column → error;
  bad expression → error naming the rule.
- Note: the rules file is user input supplied at run time (`rules.md`, Rule 2); the repository ships no rules
  for any dataset, only the fake-data test fixtures.

## 7.4 Runs

| Run | Data | What |
|---|---|---|
| Q0 | QA | Full pipeline with today's settings **and searches** (new data → new hyperparameters). New reference. |
| QA0 | QA | `evaluate_tails` (+ rules) on Q0. Also run the rules on the Plan 1 reference (raw) runs. |
| QA-A | QA | The A-series of §4.1 on copies of Q0. |
| QA-B | QA | The B-series of §4.2, hyperparameters frozen to Q0's winners. |

Use the best setting found in Plan 1 as an extra row (QA-best-of-Plan-1), to see if it transfers.

## 7.5 How to compare raw vs QA fairly

Absolute numbers are not comparable across datasets: the real data changes, so the real-vs-real ceiling changes.
Compare:
- each run's **gap to its own real-vs-real ceiling** (1-, 2-, 3-way accuracy);
- tail summary scores (ratios, share inside the bootstrap interval, thin-tailed count);
- rule-violation rates of the synthetic data;
- the structure differences of §7.2 step 3 (patients or columns dropped/merged by QA), stated next to the results.

Same acceptance criteria as §5, plus: the synthetic rule-violation rate must not increase when the clip is relaxed.

Results in `docs/results/TAIL_FIDELITY_QA_RESULTS.md`: one table per cohort, raw vs QA side by side, the decision
(which data and which clip setting become the new default) and the configs to keep.

## 7.6 Order of work (Plan 2)

1. Setup §7.2 with Engin (paths, structure script, types review, dry runs).
2. Rule-violation metric (PR) + tests; run it on the Plan 1 references.
3. Q0, then QA0, QA-A, QA-B; results doc; decision with Engin.
