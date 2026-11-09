# Diagnostics cleaning: plan

Branch: `u/ea/cleaning_diagnostics`.

## Starting point

`deepsynth/diagnostics/` held 12 stand-alone scripts (the "tools"), written before the refactor, when the project
had a single VAE:
- none of them was used by the pipeline: nothing in `deepsynth/`, `run_pipeline.py` or `tests/` imported or ran them;
- they read old hard-coded paths and had no command line.

What we decided after analysing them:
- **two methods are useful,** because the pipeline does not have them:
  - **Stage scores:** score each intermediate decoded table, to find which stage loses quality. This was the idea of
    `diagnose_correlations_pipeline.py`.
  - **Latent check:** the spread of each latent dimension of the VAEs, and the dimensions that carry no information
    ("dead" dimensions). This was the idea of `latent_distribution.py` and `vae_latent_distribution_analysis.py`.
- **the other scripts are useless:**
  - `comparaison.py`, `correlation_preservation_analysis.py`, `analyse_vae_improvements.py`,
    `diffusion_reconstruction_diagnostic.py` and `complete_diagnostic.py` repeat what `evaluate_fidelity` and the
    report already compute;
  - `cluster.py`, `correlation.py`, `correlation_latent.py` and `latent_distribution_comparison.py` only explore the
    real data or the latents by hand, and were not kept.
- **each useful method is written again from scratch, inside the pipeline.** No code is taken from the old scripts.

## Done

- [x] **Analysis of the 12 scripts:** what each one does, whether the pipeline uses it (no), and which methods are
  useful (the two above).
- [x] **Stage scores: the step `evaluate_stages`** (`deepsynth/evaluation/stages.py`), right after
  `evaluate_fidelity`. The pipeline now has 21 steps.
  - It scores 5 tables with the functions of `evaluate_fidelity`:
    - the categorical VAE check;
    - the continuous VAE check;
    - both VAEs without fusion;
    - with fusion;
    - the final synthetic data.
  - Output: `diffusion/stage_scores.json`, and the report section "Quality at each stage".
  - 10 new tests; the full test suite passed.
  - Docs updated: `START_HERE.md`, `docs/ARCHITECTURE.md` (21 steps, the new output file).
- [x] **`SCIENCE_NOTES.md` §25 written:** the decoded tables are not all decoded the same way, so some of their
  categorical scores cannot be compared directly.
- [x] **Removal of the useless scripts (option B):**
  - deleted (staged, not committed): the 10 scripts `analyse_vae_improvements.py`, `cluster.py`, `comparaison.py`,
    `complete_diagnostic.py`, `correlation.py`, `correlation_latent.py`, `correlation_preservation_analysis.py`,
    `diagnose_correlations_pipeline.py` (replaced by `evaluate_stages`), `diffusion_reconstruction_diagnostic.py`,
    `latent_distribution_comparison.py`;
  - kept until the latent check is done: `__init__.py`, `latent_distribution.py`,
    `vae_latent_distribution_analysis.py`;
  - `docs/modules/DIAGNOSTIC.md` rewritten: it describes only the two remaining scripts, their limit for the
    continuous VAE, and `evaluate_stages`.

## To do, in order

### 1. Finish the removal
- [x] **`docs/ARCHITECTURE.md:61`** said `diagnostics/    tools to inspect a run (latent distributions,
  correlations, ...)`; the correlation tools are gone. It now says `diagnostics/    two tools to check the latent
  spaces of the VAEs`.
- [x] **Run the tests** (`python -m pytest`, in the activated `.venv`) after the removal: 174 passed.

### 2. Latent check
- [x] **The step `evaluate_latents`** (`deepsynth/evaluation/latents.py`), right after `evaluate_stages`. The pipeline
  now has 22 steps.
  - It rebuilds the chosen run of each VAE from its checkpoint and encodes all the real patients again, so it reads
    μ and σ directly (the continuous VAE saves random draws, not μ).
  - Per dimension: mean and spread of μ, mean σ, KL against N(0, 1) (the formula of the VAE search).
  - Dead if KL < `vae.categorical_score.dead_dim_threshold` / `vae.continuous_score.dead_dim_threshold` (0.05): the
    same key and rule as the VAE search, no new config key.
  - Output: `diffusion/latent_scores.json`, and the report section "Latent spaces of the VAEs" (table + KL bars).
  - Checked on the reference run (read only): the categorical μ re-encoded is identical, bit for bit, to the saved
    file; no dead dimension in either VAE (KL from 0.29 for the categorical VAE, from 0.96 for the continuous VAE).
  - 18 new tests (16 in `tests/test_latents.py`, 2 in `tests/test_evaluation_steps.py`); 193 tests pass, smoke
    tests included.
  - Docs: `START_HERE.md`, `docs/ARCHITECTURE.md`, `docs/modules/DIAGNOSTIC.md`.
- [x] **`SCIENCE_NOTES.md` §26, highlighted at the top:** the continuous latents learned by the fusion and the
  diffusion are random draws, the categorical ones are means.
- [x] **French leftovers translated:** `vae_cat/train.py`, `vae_continue/train.py` ("HORS LIMITES - exclusion",
  "beta inconnu") and one comment in `fusion/cross_attention.py`.
- [x] **Delete the two remaining old scripts and the folder:** `deepsynth/diagnostics/` is gone (staged, not
  committed); nothing in the code, the tests or the docs refers to it.
- [x] **Document the two steps written from scratch:** `docs/modules/DIAGNOSTIC.md` now documents `evaluate_stages` and
  `evaluate_latents` (what, why, how, settings, output files, report sections, how to read them with the reference
  run's numbers, limits, tests). `START_HERE.md` points to it; the `diagnostics/` line of `docs/ARCHITECTURE.md` is
  removed. 193 tests pass.

### 3. Science note §25
- [x] **Continuous side checked in the code:** all five tables draw their continuous values the same way (a mixture
  component by its weight, then a value inside it, no temperature). The continuous rows of the stage table can be
  compared; only the categorical and ordinal rows are affected. §25 updated.
- [x] **The setting `decoding.checks_draw`** (false by default):
  - `false`: the checks pick as before; checked on the reference run: `check_categorical_vae` gives a byte-identical
    table, and the joint checks get exactly the same arguments as before (golden test);
  - `true`: `check_categorical_vae`, `check_baseline` and `check_fusion` pick the categorical and ordinal values with
    the `decoding` settings, as `decode_synthetic` does (`deepsynth/vae_cat/reconstruct.py`, `check_picking` in
    `deepsynth/fusion/decode.py`);
  - added to the 4 configs; 12 new tests (`tests/test_check_picking.py`); 205 tests pass;
  - documented in `docs/modules/DIAGNOSTIC.md` (with the commands to try it) and §25.
- [ ] **Your test:** run the three checks with `--set decoding.checks_draw=true` on a copy of the reference run, then
  `evaluate_stages`, and compare the "Quality at each stage" table (commands in `docs/modules/DIAGNOSTIC.md`).
- [ ] **Your decision** (A) keep `false`, or (B) switch the default to `true`.
- [ ] **Later, separate:** the temperature 1.5 of the final table (rare answers about twice as frequent as learned),
  and an order-aware score for ordinal columns (JSD ignores the order of the levels; possible §27).

### 4. Validation run (you)
- Run schizo again, then compare it with the reference `experiments/2026-10-22_schizo-engin`
  (`tests/reproducibility/compare_experiments.py`).
- **Expected:** every result file is the same, except:
  - `report.html` differs (new section);
  - new files: `stage_scores.json`, plus `fidelity_scores.json` and `privacy_scores.json`, which the reference run
    does not have.

### 5. Commit and PR (you)
