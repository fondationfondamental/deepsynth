# DeepSynth: code architecture

How the code of this repository is organised, how the pipeline runs, and what protects the
reproducibility of the results. Read this before changing the code or adding a step.

> **Status (October 2026): refactor in progress** ([REFACTOR_PLAN.md](REFACTOR_PLAN.md)).
> - Done: the `deepsynth/` package and the pure-Python pipeline described here.
> - Still to do: the analysis and diagnostic tools (their hard-coded paths), and the documentation
>   pages in `docs/modules/`, `START_HERE.md` and `install.py`.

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
      evaluation (fidelity scores) + HTML report
```

The pipeline runs these as 19 steps, always in the same order. All of them are written out, as
plain Python calls, in `deepsynth/pipeline/method.py`.

---

## 2. Repository layout

```
deepsynth/                         (repository root)
├── run_pipeline.py                the entry point: python run_pipeline.py --config my_run.config.yaml
├── run.config.example.yaml        every setting of a run (copy it, fill it in)
├── install.py                     one-command setup: .venv with the pinned packages (the only way to install)
├── requirements.txt / .lock       direct dependencies / every package pinned (what is installed)
├── pytest.ini                     test settings (tests/ folder, repository root on the import path)
├── docs/                          this file, the refactor plan, one page per module (docs/modules/)
├── tests/                         pytest suite and the reproducibility comparison tool
└── deepsynth/                     the code, one sub-package per part of the method
    ├── pipeline/       the pipeline: command line, the method, how steps are run, config, checks
    ├── preprocessing/  raw tables → processed dataset; and back (decode_dataset)
    ├── vae_cat/        the categorical/ordinal VAE: model, search, train, reconstruct, decode
    ├── vae_continue/   the continuous VAE: same files
    ├── fusion/         cross-attention fusion of the two latent spaces; encode/decode joint latents
    ├── diffusion/      conditional diffusion: train, sample, search, final run, conditions
    ├── evaluation/     fidelity, privacy and TSTR/TRTR scores
    ├── report/         the HTML report and its global scores
    ├── analysis/       scripts that make the paper figures
    ├── diagnostics/    tools to inspect a run (latent distributions, correlations, ...)
    ├── utils/          small shared helpers (seeding, config blocks, VAE run selection, process.py)
    └── external/       code from other projects (see external/README.md)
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

```
run_pipeline.py
  └─ deepsynth.pipeline.cli.main()
       1. read the command line                  --config, --set key=value, --dry-run, --show-calls, --in-process
       2. load and validate the config           config.py      (every key required, unknown keys rejected,
                                                                 every value given its Python type)
       3. check the input files                  preflight.py   (names row, type row, patient id, visit table)
       4. record the method without running it   method.py with RecordedSteps
       5. check every recorded call              preflight.py   (arguments match each function's signature)
       6. --dry-run: show all of it, stop here
       7. create experiments/<date>_<run-name>/, save the config used (+ git commit, Python version)
       8. run the method                         method.py with IsolatedSteps (one fresh process per step)
```

| File of `deepsynth/pipeline/` | Role |
|---|---|
| `cli.py` | the command line you type, and the run flow above (the only argparse of the package) |
| `method.py` | **the method**: the 19 steps as plain Python calls |
| `execution.py` | how a step is executed (the three kinds of `step` below) |
| `paths.py` | where every file of a run lives (`RunFolder`) |
| `config.py` | loads, validates and types the YAML config |
| `preflight.py` | the input-file checks and the check of every call against its function |
| `console.py` | what is printed (summary, checks, steps) and the saved `config.yaml` |

### `method.py`: the method as code

The whole pipeline is one readable file of function calls:

```python
def run_method(cfg, run, step):
    preprocess(cfg, run, step)
    train_vaes(cfg, run, step)
    fuse_latents(cfg, run, step)
    generate(cfg, run, step)
    evaluate(cfg, run, step)


def train_vaes(cfg, run, step):
    ...
    step("vae_cat_train", train_categorical_vae,
         processed_csv=run.dataset_csv,
         best_config=run.vae_cat.best_config,
         results_csv=run.vae_cat.metrics,
         output_dir=run.vae_cat.model_dir,
         cond_cols=list(cfg.conditioning.columns),
         aux_weight=cfg.conditioning.aux_weight,
         training=as_dict(vae.categorical_training),
         score=as_dict(vae.categorical_score))
    ...
```

- `step(name, function, **arguments)` calls `function(**arguments)`; `name` is the name of its log file.
- The arguments are Python values of the right type (`cfg.fusion.lr` is the float `0.0003` even if the YAML says
  `3e-4`). The type checker and the IDE check them against the function's signature; "go to definition" works.
- `cfg` is the validated config. `run` (`paths.py`) names every file of the run.
- There are no command lines anywhere in the pipeline: no argv, no `subprocess`.

### Three ways to execute the same method (`execution.py`)

`method.py` does not know how its steps are executed. `cli.py` gives it one of three `step` objects:

| `step` object | Used by | What it does |
|---|---|---|
| `IsolatedSteps` | a normal run | runs each function in a **fresh Python process**, output to console and `logs/<step>.log` |
| `RecordedSteps` | `--dry-run`, the tests | runs nothing, records each call so it can be checked and printed |
| `InProcessSteps` | `--in-process` | calls each function directly, for debugging with breakpoints only (see below) |

Because the dry run goes through the same `method.py` as the real run, what it checks is exactly what will run.
`--dry-run --show-calls` prints every step as the Python call it is.

### Calling a step from Python, or running it alone

Every step is a documented function (the API), for example:

```python
from deepsynth.vae_cat.train import train_categorical_vae
train_categorical_vae(processed_csv=..., best_config=..., results_csv=..., output_dir=...,
                      cond_cols=["sex", "arm"], aux_weight=2.0, training={...}, score={...})
```

Every step module also keeps a small command line at its end, to run that step alone (the pipeline never uses it):

```
python -m deepsynth.vae_cat.train --help
```

---

## 5. Why every step runs in a fresh process

The steps are plain Python functions, but in a normal run each one runs in a new interpreter
(`multiprocessing` "spawn", `deepsynth/utils/process.py: run_in_fresh_process`). It never runs in the
process of the previous step. This is on purpose, and it is what keeps the results reproducible:

1. **No hidden state leaks from one step into the next.** Some code changes global state for the whole process:
   - Importing `tab_ddpm_lib` calls `torch.set_num_threads(1)`. The number of threads changes the order of
     floating-point sums, so the other steps must keep torch's default.
   - `zero.improve_reproducibility`, called by the diffusion training, sets
     `torch.backends.cudnn.deterministic = True` and `benchmark = False`.
   - The steps do not all seed the same generators: some seed NumPy and torch, one also seeds
     Python's `random`, and some seed nothing because they have no randomness.

   In one shared process, every later step would inherit this state. A step's result would then
   depend on which steps ran before it, and could change if the steps were reordered or one was skipped.
2. **The results are exactly those of the original pipeline,** where every step was a separate script.
3. **Memory is released.** The VAE search, the fusion and the diffusion search are heavy; GPU and CPU
   memory is fully freed when their process ends.
4. **Robustness.** A crash cannot leave a half-initialised state for the next step, each log is complete,
   and Ctrl-C stops cleanly.

Two things follow from this:

- **A step's process loads only the code of its step.** A spawned process re-imports the script that started the
  run (`run_pipeline.py`); that file imports the pipeline only inside `if __name__ == "__main__":`, so the step's
  process loads nothing else. A test checks it.
- **The two VAE decoders called by `fusion/decode.py` keep their own processes too.**
  - The diffusion search, which runs with one torch thread, decodes once per candidate; the decoders must keep
    torch's default number of threads, as they always did, and both reseed the global random generators.
  - They go through the same function, `run_in_fresh_process`.

`--in-process` exists only for debugging (breakpoints, a profiler). It is printed in the console and
written into the saved `config.yaml`. Its results are not guaranteed to match a normal run, so never use it for paper results.

---

## 6. The contract of a step module

Every module that the pipeline calls has one public step function, then its small command line:

```python
def train_categorical_vae(*, processed_csv: str, best_config: str, ..., training: dict, score: dict) -> None:
    """One line saying what the step does (shown by --dry-run).

    Args: ...
    """
    ...                                   # the work; seeding happens here


# ---- Command line, to run this step alone (the pipeline calls train_categorical_vae directly)

def parse_args(argv: list[str] | None = None) -> dict[str, object]:
    """The command line, returned as the keyword arguments of the step function."""


def main(argv: list[str] | None = None) -> None:
    train_categorical_vae(**parse_args(argv))


if __name__ == "__main__":
    main()
```

| Module | Step function |
|---|---|
| `preprocessing/build_dataset.py` | `build_dataset` |
| `vae_cat/search.py`, `vae_continue/search.py` | `search_categorical_vae`, `search_continuous_vae` |
| `vae_cat/train.py`, `vae_continue/train.py` | `train_categorical_vae`, `train_continuous_vae` |
| `vae_cat/reconstruct.py`, `vae_continue/reconstruct.py` | `check_categorical_vae`, `check_continuous_vae` |
| `fusion/encode.py`, `fusion/train.py`, `fusion/decode.py` | `encode_joint_latents`, `train_fusion`, `decode_joint_latents` |
| `diffusion/conditions.py`, `diffusion/search.py`, `diffusion/run.py` | `prepare_conditions`, `search_diffusion`, `run_diffusion` |
| `evaluation/fidelity.py`, `report/generate.py` | `evaluate_fidelity`, `write_report` |
| called by `fusion/decode.py` | `decode_categorical_latents`, `decode_continuous_latents`, `decode_dataset` |

Rules:

- **The step function is keyword-only and typed. Every input and output path is a parameter without default.**
  - A step can never silently read a file that is not part of the run, so there are no hidden default paths.
  - The pipeline checks this before it starts.
- **The parameter names are the names of the command-line options** (`--processed_csv` → `processed_csv`).
- **Paths are `str`.**
- **Importing a step module has no side effect.** It does not read `sys.argv`, does not write files and does not train
  anything. A test imports every step module with a nonsense `sys.argv`.
- **A step seeds its random generators inside its function, before its first random draw.**

## 7. Configuration

- **One YAML file describes a run** (see `run.config.example.yaml`).
  - Every key is required; there are no defaults in the code.
  - Unknown keys are rejected, which catches typos.
  - Any key can be overridden with `--set section.key=value`.
- **What the config holds:** the dataset, the settings you may want to change, and every seed.
- **What stays in the code:** the network structure and numerical safety constants (see `START_HERE.md`).
- **Every run keeps a copy of the config it used** in `experiments/<date>_<run-name>/config.yaml`.
  The file also records the date, the full command, the git commit (flagged if there were uncommitted
  changes) and the Python version.

---

## 8. Experiment folder

Everything a run produces lives in one folder; nothing is written elsewhere.

```
experiments/<date>_<run-name>/
├── config.yaml                  the settings used (after --set), with date, command, git commit
├── logs/<step>.log              the full output of each step
├── processed/                   dataset.csv, metadata.json, quantile_transformers.pkl
├── vae_cat/                     phased_search_results.csv, best_vae_config.json, run_metrics.csv,
│                                trained_model/, reconstructed_cat.csv
├── vae_continue/                same files for the continuous VAE (reconstructed_cont.csv)
├── joint_latents/               latents_cat/cont/joint.npy, joint_config.json, fusion_checkpoint.pth,
│                                reconstructed_joint.csv
├── joint_latents_nocross/       the no-fusion baseline: latents_joint.npy, reconstructed_nocross.csv
└── diffusion/                   cond.npy, cond_cardinalities.json, search/, run/,
                                 synthetic_data_full.csv, synthetic_data_decoded.csv, fidelity scores, report.html
```

**Which VAE run is used.** Each VAE is trained several times with different seeds. Every later step
picks the same run itself, from the metrics file: the lowest score among the runs whose beta converged
(`deepsynth/utils/vae_runs.py`).

---

## 9. Reproducibility

**What makes a run repeatable:**

- **Every seed is in the config:** preprocessing, both VAEs (`first_seed` plus +1, +2, ... per run),
  fusion, diffusion, decoding, and report.
- **Each step runs in a fresh process** (§5).
- **The packages are pinned** in `requirements.lock`, and Python is 3.10 (`.python-version`).
- **The config, command and commit are saved with every run** (§7).

**Seeding per step:**

| Step | Seeding |
|---|---|
| preprocessing | `QuantileTransformer(random_state=preprocessing.quantile_transformer.seed)` |
| VAE search | before every candidate run: Python `random`, NumPy, torch, CUDA ← `first_seed + run` |
| VAE training | before every run: NumPy, torch, CUDA ← `first_seed + run` (not Python `random`) |
| VAE checks, decoders | NumPy, torch ← `decoding.seed` |
| encode joint latents, conditions | nothing (no randomness: a trained model in eval mode, or plain extraction) |
| fusion training | NumPy, torch ← `fusion.seed` |
| diffusion search, run | `zero.improve_reproducibility(diffusion.seed)`: `random` = seed, NumPy = seed+1, torch = seed+2, CUDA = seed+3; sets the cuDNN flags |
| evaluation | fixed local generators (`RandomState(0)`, `PCA(random_state=0)`) |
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

- `tests/test_step_equivalence.py` proves that every step receives exactly the arguments, with the same
  values and types, that the original command-line pipeline gave it.
- `tests/reproducibility/compare_experiments.py <ref> <new>` compares two experiment folders file by file:
  arrays and tables exactly, checkpoints tensor by tensor.
  Use it with the same config, on the same machine, before and after a change.

---

## 10. Adding or changing a step

1. Write the step as a module with its step function, then `parse_args` / `main` (§6), in the package of its part
   of the method.
2. Add one `step("name", step_function, ...)` call at its place in `method.py`.
   If it needs new files, give them a name in `paths.py`.
3. If it needs new settings, add them to `run.config.example.yaml` and validate them in `config.py`.
   Every key is required.
4. Run `python run_pipeline.py --config ... --dry-run` (it checks the call against the signature), then `pytest`.

---

## 11. Tests

```
pytest
```

`pytest` is part of the pinned environment that `install.py` builds.

- **No patient data is needed.** The tests use `tests/fixtures/pipeline.config.yaml`, which has dummy paths.
- **What they cover:**

  | File | What it checks |
  |---|---|
  | `test_step_equivalence.py` | every step, for 4 config variants, receives exactly (values and types) what the original command-line pipeline gave it (`tests/golden/`); every step's command line gives the same arguments as the pipeline |
  | `test_process.py` | a function run in a fresh process: result, no inherited state, output in the log, failures reported |
  | `test_imports.py` | the rules: no `subprocess`, no `sys.path` tricks, `sys.argv` only in `cli.py`, nothing runs at import |
  | `test_compare_experiments.py` | the tool that compares two experiment folders file by file |
- **Reference runs** (§9) are run by hand, because they need real data and take time.
