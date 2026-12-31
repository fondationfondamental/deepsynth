# DeepSynth: code architecture

How the code of this repository is organised, how the pipeline runs, and what protects the
reproducibility of the results. Read this before changing the code or adding a step.

---

## 1. The method in one picture

```
raw CSV tables
   │  preprocessing        one row per patient, encoded and typed (cat / ord / continue)
   ▼
processed dataset ────────────────┬─────────────────────────────┐
   │                              │                             │
   ▼                              ▼                             │
categorical/ordinal VAE      continuous VAE                     │
(search → train → check)     (search → train → check)           │
   │  latents                     │  latents                    │
   └──────────────┬───────────────┘                             │
                  ▼                                             │
      cross-attention fusion (+ a no-fusion baseline)           │
                  │  joint latents                              │
                  ▼                                             │
      conditional diffusion (search → train → generate) ◄───────┘ conditioning columns
                  │  generated joint latents
                  ▼
      decode with both VAEs → synthetic table
                  │
                  ▼
      evaluation (fidelity and privacy scores) + HTML report
```

The pipeline runs these as 23 steps, always in the same order. All of them are written out, as
plain Python functions, listed in `run_pipeline.py`.

---

## 2. Repository layout

```
deepsynth/                         (repository root)
├── run_pipeline.py                the entry point: python run_pipeline.py --config my_run.config.yaml
├── run.config.example.yaml        every setting of a run (copy it, fill it in)
├── install.py                     one-command setup: .venv with the pinned packages (the only way to install)
├── requirements.txt / .lock       direct dependencies / every package pinned (what is installed)
├── pytest.ini                     test settings (tests/ folder, repository root on the import path)
├── docs/                          this file, one page per module (docs/modules/), the tail metrics explained
│                                  (TAIL_METRICS.html), the changes of the extremities branch (EXTREMITIES_BRANCH_HISTORY.md)
├── tests/                         pytest suite and the reproducibility comparison tool
└── deepsynth/                     the code, one sub-package per part of the method
    ├── config.py       the run config: read, validate, give every value its type; save it with the results
    ├── experiment.py   every file of an experiment folder, by name (Experiment)
    ├── preprocessing/  raw tables → processed dataset; and back (decode_dataset)
    ├── vae_cat/        the categorical/ordinal VAE: model, search, train, reconstruct, decode
    ├── vae_continue/   the continuous VAE: same files
    ├── fusion/         cross-attention fusion of the two latent spaces; encode/decode joint latents
    ├── diffusion/      conditional diffusion: train, sample, search, final run, conditions
    ├── evaluation/     fidelity, stage, tail, latent, privacy and TSTR/TRTR scores
    ├── report/         the HTML report and its global scores
    ├── analysis/       scripts that make the paper figures, and diagnostics run by hand (written in diagnostics/)
    ├── utils/          small shared helpers (seeding, config blocks, VAE run selection, process.py)
    └── external/       code from other projects (see deepsynth/external/tab_ddpm_lib/README.md)
        └── tab_ddpm_lib/   TabDDPM's helper library (data transforms, loaders), lightly adapted here
```

### Files of each method package

The two VAE packages have the same layout:

| File | Role |
|---|---|
| `model.py` | the network, its loss and its training loop |
| `search.py` | the phased grid search of the settings |
| `train.py` | the final training, several seeds, with the best settings |
| `reconstruct.py` | the check that the VAE can rebuild the real data |
| `decode.py` | turns generated latents back into columns |

`vae_continue/` also has `own_correlation.py`: for each column, the correlation between the decoded value and the
patient's own real value (mixture mean and one draw), printed by the check and kept in the run metrics.

The `fusion/` package:

| File | Role |
|---|---|
| `cross_attention.py` | the fusion network |
| `train.py` | trains the fusion |
| `encode.py` | builds the joint latents, with or without fusion |
| `decode.py` | turns joint latents back into a table, using both VAE decoders |

The `diffusion/` package:

| File | Role |
|---|---|
| `train.py` | trains the diffusion model |
| `sample.py` | generates latents from a trained model |
| `search.py` | the phased search of the training settings |
| `run.py` | the final training and the generation of the synthetic patients |
| `conditions.py` | extracts the conditioning columns |
| `utils.py` | builds the denoiser network and the dataset of latents |
| `tab_ddpm/` | the Gaussian–multinomial diffusion and the denoiser networks, derived from TabDDPM and adapted here |

---

## 3. Import rules

- **Always import the absolute path from the package root:**
  ```python
  from deepsynth.evaluation import fidelity
  from deepsynth.vae_cat.model import TabularDataset
  ```
  - Never use `sys.path.insert` or `PYTHONPATH`, and never import a file by its bare name (`from vae_tabular import ...`).
  - The two VAEs both have a `model.py`. With full module names they can never be confused.
- **Everything runs from the repository root, without any setup.** Python puts the current folder on the path.
  - The project itself is never installed as a package: `install.py` only installs the pinned dependencies.
- **Every `__init__.py` is empty.**
  - Importing `deepsynth.vae_cat` loads nothing else.
  - Each step then loads only the code it uses (see §5).
- **Code derived from TabDDPM (MIT, Kotelnikov et al. 2022)** lives in two places, by ownership:
  - **`deepsynth/diffusion/tab_ddpm/`:** the Gaussian–multinomial diffusion core. This repo rewrote much of it
    (conditioning, classifier-free guidance, `MLPDiffusionMultiCond`), so it is part of the method.
  - **`deepsynth/external/tab_ddpm_lib/`:** TabDDPM's helper library, with small changes.
  - Each has a README stating its origin and what was changed.
  - Its README names the original project, the version and the license.
- **`import zero` is the pip package `libzero==0.0.8`,** pinned in `requirements.lock`. There is no vendored copy.

---

## 4. How the pipeline runs

The whole pipeline is `run_pipeline.py`: the 23 steps called one after the other, in blocks that follow the
method. Each block says which config section it reads and which folder it writes:

```python
    # ---- 1. Preprocessing: raw tables -> one encoded dataset
    #      config: input, preprocessing    writes: processed/
    run_step(build_dataset, cfg, experiment, args.dry_run)

    # ---- 2. Categorical/ordinal VAE: search its settings, train it (several seeds), check it rebuilds the data
    #      config: vae.categorical_*, conditioning    writes: vae_cat/
    run_step(search_categorical_vae, cfg, experiment, args.dry_run)
    run_step(train_categorical_vae, cfg, experiment, args.dry_run)
    run_step(check_categorical_vae, cfg, experiment, args.dry_run)

    ...   # 3. continuous VAE, 4. fusion, 5. diffusion, 6. evaluation and report
```

`run_step(step, cfg, experiment, dry_run)` calls `run_in_fresh_process(step, cfg, experiment, log_path=...)`; with
`--dry-run` it only prints the step. `run_pipeline.py` has three small functions before `main()`: `parse_args`,
`prepare_experiment` (config, input check, verification, folder) and `run_step`.

- **Every step is a function `fn(cfg, experiment)`:**
  - `cfg` is the validated run config (`deepsynth/config.py`);
  - `experiment` (`deepsynth/experiment.py`) names every file of the experiment folder: `experiment.dataset_csv`,
    `experiment.vae_cat_metrics`, and so on.
- **Each step reads what it needs itself, in its first lines,** then does its work.
- **What `run_pipeline.py` does, in order:**
  1. read the config, which stops with every problem listed if it is invalid;
  2. check the input files (`deepsynth/preprocessing/check_input.py`), and print the verification: one `OK` or
     `ERROR` line for the config and for the input. On an `ERROR` it stops (exit code 2) before creating anything;
  3. with `--dry-run`, list the 23 steps and stop;
  4. otherwise, create the experiment folder, save the config used, and run each step.
- **Output** (`deepsynth/utils/output.py`): everything a step prints goes to the terminal and to `logs/<step>.log`,
  with two exceptions:
  - the trainings show a progress bar on the terminal only (`output.progress_bar(...)`, a tqdm bar 2 characters
    narrower than the terminal, so that it never spills onto a new line);
  - their epoch-by-epoch lines go to the log only (`print(..., file=output.log)`).
  So the terminal stays short and the log keeps everything.

```
python run_pipeline.py --config my_run.config.yaml [--set key=value] [--dry-run]
```

### Running one step alone

Every step module ends with `run_from_command_line(<step>)`, so a step can be run alone on an existing
experiment folder, for example to work on it:

```
python -m deepsynth.vae_cat.train --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.fusion.encode encode_baseline --config ... --experiment ...   (a module with several steps)
```

From Python, a step is a normal call: `train_categorical_vae(load_config("x.yaml"), Experiment("experiments/..."))`.

---

## 5. Why every step runs in a fresh process

Each step runs in a new Python interpreter (`multiprocessing` "spawn", `deepsynth/utils/process.py`), never in
the process of the previous step. This is on purpose, and it is what keeps the results reproducible:

1. **No hidden state leaks from one step into the next.** Some code changes global state for the whole process:
   - Importing `tab_ddpm_lib` calls `torch.set_num_threads(1)`. The number of threads changes the order of
     floating-point sums, so the other steps must keep torch's default.
   - `zero.improve_reproducibility`, called by the diffusion training, sets
     `torch.backends.cudnn.deterministic = True` and `benchmark = False`.
   - The steps do not all seed the same generators: some seed NumPy and torch, one also seeds
     Python's `random`, and some seed nothing because they have no randomness.

   In one shared process, every later step would inherit this state. A step's result would then
   depend on which steps ran before it.
2. **The results are exactly those of the original pipeline,** where every step was a separate script.
3. **Memory is released.** The VAE search, the fusion and the diffusion search are heavy.

Two things follow from this:

- **`run_pipeline.py` imports the steps inside `main()`, not at the top of the file.** A spawned process re-reads
  that file, and it must load only the code of its own step. A test checks it.
- **The two VAE decoders called by `fusion/decode.py` keep their own processes too.** The diffusion search, which
  runs with one torch thread, decodes once per candidate, and the decoders must keep torch's default number of
  threads, as they always did. They go through the same `run_in_fresh_process`.

---

## 6. The shape of a step module

```python
def train_categorical_vae(cfg: Config, experiment: Experiment) -> None:
    """Train the categorical/ordinal VAE several times (one seed each) with the best searched settings.

    Args: ...
    """
    processed_csv = experiment.dataset_csv          # the input lines: what the step reads
    best_config = experiment.vae_cat_best_config
    results_csv = experiment.vae_cat_metrics
    output_dir = experiment.vae_cat_models
    cond_cols = list(cfg.conditioning.columns)
    aux_weight = cfg.conditioning.aux_weight
    training = as_dict(cfg.vae.categorical_training)
    score = as_dict(cfg.vae.categorical_score)

    df_processed, metadata = load_preprocessed_data(processed_csv)
    ...                                             # the work


if __name__ == "__main__":
    run_from_command_line(train_categorical_vae)
```

Rules:

- **The input lines come first, with no blank line between them.** They only read `cfg` and `experiment`.
  The test `tests/test_step_inputs.py` runs exactly these lines and checks them.
- **Every file of a run is named in `experiment.py`.** A step can never read a file that is not part of the run.
- **Importing a step module has no side effect.** It does not read `sys.argv`, does not write files and does not
  train anything.
- **A step seeds its random generators inside its function, before its first random draw.**
- **Work shared by several steps stays a plain function with named arguments,** and the steps call it in one line:
  `encode_joint_latents`, `decode_joint_latents`, and the decoders called by `fusion/decode.py`.

## 7. Configuration

- **One YAML file describes a run** (see `run.config.example.yaml`).
  - Every key is required; there are no defaults in the code.
  - Unknown keys are rejected, which catches typos.
  - Any key can be overridden with `--set section.key=value`.
- **What the config holds:** the dataset, the settings you may want to change, and every seed.
- **What stays in the code:** the network structure and numerical safety constants (see `START_HERE.md`).
- **Every run keeps a copy of the config it used** in `experiments/<date>_<run-name>/config.yaml`.
  The file also records the date, the full command, the git commit (flagged if there were uncommitted
  changes) and the Python version. If the config uses a types file (`input.types_file`), it is copied
  next to it as `types.yaml`.

---

## 8. Experiment folder

Everything a run produces lives in one folder; nothing is written elsewhere. The pipeline writes every folder
below except `diagnostics/`, which only the analysis tools run by hand write (`deepsynth/analysis/`).

```
experiments/<date>_<run-name>/
├── config.yaml                  the settings used (after --set), with date, command, git commit
├── types.yaml                   a copy of the types file of the input (only if input.types_file is set)
├── logs/<step>.log              the full output of each step
├── processed/                   dataset.csv, metadata.json, quantile_transformers.pkl, normal_scores.json,
│                                derived_totals_real.csv (only with decoding.derived_columns)
├── vae_cat/                     phased_search_results.csv, best_vae_config.json, run_metrics.csv,
│                                trained_model/, reconstructed_cat.csv
├── vae_continue/                same files for the continuous VAE (reconstructed_cont.csv)
├── joint_latents/               latents_cat/cont/joint.npy, joint_config.json, fusion_checkpoint.pth,
│                                fusion_config.json, reconstructed_joint.csv
├── joint_latents_nocross/       the no-fusion baseline: latents_joint.npy, joint_config.json, reconstructed_nocross.csv
├── diffusion/                   cond.npy, cond_cardinalities.json, search/ (best_phase.json, ...),
│                                run/ (X_num_train.npy: the generated latents, ...),
│                                synthetic_data_full.csv, synthetic_data_decoded.csv,
│                                derived_totals_synthetic.csv (only with decoding.derived_columns),
│                                fidelity_scores.json, stage_scores.json, tail_scores.json, tail_report.html,
│                                latent_scores.json, privacy_scores.json, the correlation matrices, report.html
└── diagnostics/                 only from the analysis tools run by hand, e.g. latent_pca.json/.png,
                                 bound_counts.json/.html
```

**Which VAE run is used.** Each VAE is trained several times with different seeds. Every later step
picks the same run itself, from the metrics file: the lowest score among the runs whose beta converged
(`deepsynth/utils/vae_runs.py`).

---

## 9. Reproducibility

**What makes a run repeatable:**

- **Every seed is in the config:** preprocessing, both VAEs (`first_seed` plus +1, +2, ... per run),
  fusion, diffusion, decoding, report, privacy and tails.
- **Each step runs in a fresh process** (§5).
- **The packages are pinned** in `requirements.lock`, and Python is 3.10 (`.python-version`).
- **The config, command and commit are saved with every run** (§7).

**Seeding per step:**

| Step | Seeding |
|---|---|
| preprocessing | `QuantileTransformer(random_state=preprocessing.quantile_transformer.seed)` for the columns that use sklearn_quantile (`normal_score`: `sklearn_quantile`, or `auto`); mid-rank has no randomness |
| VAE search | before every candidate run: Python `random`, NumPy, torch, CUDA ← `first_seed + run` |
| VAE training | before every run: NumPy, torch, CUDA ← `first_seed + run` (not Python `random`) |
| VAE checks, decoders | NumPy, torch ← `decoding.seed` |
| encode joint latents, conditions | nothing (no randomness: a trained model in eval mode, or plain extraction) |
| fusion training | NumPy, torch ← `fusion.seed` |
| diffusion search, run | `zero.improve_reproducibility(diffusion.seed)`: `random` = seed, NumPy = seed+1, torch = seed+2, CUDA = seed+3; sets the cuDNN flags |
| evaluation: fidelity, stages | fixed local generators (`RandomState(0)`, `PCA(random_state=0)`) |
| evaluation: privacy | local generators ← `privacy.seed` (held-out split, attack splits and classifiers) |
| evaluation: tails | local generators ← `tails.seed` (bootstrap) |
| report | local generators ← `report.seed` |

**Known quirks kept on purpose.** Each of these looks like something to clean up. Changing any of them
would change the results, so they stay exactly as they are:

- **The seeding variants above are not unified.** The VAE training does not seed Python's `random`,
  while the VAE search does, and zero offsets its seeds by +1, +2 and +3.
- **Importing `tab_ddpm_lib` sets `torch.set_num_threads(1)`** and installs icecream's `ic` into
  builtins. Only the diffusion steps import it, so only they run single-threaded.
- **The VAE training reads the final beta by capturing its own printed output.**
- **The categorical decoder adds a type row to its CSV and the continuous one does not;**
  `fusion/decode.py` removes the first one before merging.

**Checking that a change did not move the results:**

- `tests/test_step_inputs.py` proves that every step reads exactly the values, with the same
  types, that the original command-line pipeline gave it.
- `tests/reproducibility/compare_experiments.py <ref> <new>` compares two experiment folders file by file:
  arrays and tables exactly, checkpoints tensor by tensor.
  Use it with the same config, on the same machine, before and after a change.

---

## 10. Adding or changing a step

1. Write the step as a function `fn(cfg, experiment)` (§6), in the package of its part of the method.
   If it needs new files, name them in `deepsynth/experiment.py`.
2. Add a `run_step(step, cfg, experiment, args.dry_run)` line at its place in the blocks of `run_pipeline.py`.
3. If it needs new settings, add them to `run.config.example.yaml` and validate them in `config.py`.
   Every key is required.
4. Run `python run_pipeline.py --config ... --dry-run` (the checks and the list of steps), then `pytest`
   (`tests/test_step_inputs.py` checks what each step reads from `cfg` and `experiment`).

---

## 11. Tests

```
pytest
```

`pytest` is part of the pinned environment that `install.py` builds.

- **No patient data is needed.** The tests use `tests/fixtures/pipeline.config.yaml`, which has dummy paths.
- **What they cover.** `tests/` has one file per part of the code or per setting; the table shows the files that
  protect the structure described on this page:

  | File | What it checks |
  |---|---|
  | `test_pipeline_smoke.py` | the whole pipeline runs start to end on a tiny fake dataset, once with a single CSV and once with tables and visits (marked `slow`) |
  | `test_step_inputs.py` | every step, for 4 config variants, reads exactly (values and types) what the original command-line pipeline gave it (`tests/golden/`) |
  | `test_process.py` | a function run in a fresh process: arguments, no inherited state, output in the log, failures stop the run |
  | `test_imports.py` | the rules: no `subprocess`, no `sys.path` tricks, every step is `fn(cfg, experiment)`, nothing runs at import |
  | `test_compare_experiments.py` | the tool that compares two experiment folders file by file |
- **Reference runs** (§9) are run by hand, because they need real data and take time.
