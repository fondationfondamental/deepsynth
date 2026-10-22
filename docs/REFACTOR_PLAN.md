# DeepSynth refactor plan

> Working document for the refactor of `scripts/` into the `deepsynth` package. It can be deleted once the refactor is merged; the lasting description is [ARCHITECTURE.md](ARCHITECTURE.md).

## Context
This repo backs a paper. Reviewers and other researchers will clone it, read it and run it. Today:
- **`run_pipeline.py` is "fake bash".** [stages.py](../scripts/pipeline/stages.py) turns the config into 19 `Stage(name, script, argv)` entries.
  - Every value is flattened to a string, sometimes as JSON (`--search_grid '{...}'`).
  - [runner.py:180](../scripts/pipeline/runner.py#L180) runs each entry as `subprocess.Popen([sys.executable, "scripts/x/y.py", *argv])`,
    and each script parses the values back with argparse.
- **`scripts/` is really a set of modules, but not a package.** There is no `__init__.py` and it depends on `PYTHONPATH=.`.
  - 10 `sys.path.insert` hacks, e.g. [encode_joint_latents.py:33-35](../scripts/joint_pipeline/encode_joint_latents.py#L33-L35).
  - Bare imports (`from vae_tabular import`, `from fidelity_eval import`, `from sample import`).
  - The same file is loaded under two module names (`train` and `scripts.diffusion.train`).
- **The two VAEs share module names.** Both have `vae_tabular.py`, `phased_search.py` and `run_training.py`.
  - That is why [decode_joint_latents.py:218-317](../scripts/joint_pipeline/decode_joint_latents.py#L218-L317) shells out again,
    with a literal `"python"` and a hand-built `PYTHONPATH`.
- **Three stage scripts run their whole body at import time:** `build_dataset.py` and both `run_training.py`.
- **There is a lot of dead or broken code:** `legacy/`, `smote/`, `zero_vendor/`, broken `tune_ddpm.py`, duplicate
  decoders and conditions files, the TabDDPM benchmark configs.

**Goal:**
- An importable package `deepsynth`, with imports like `from deepsynth.evaluation import fidelity`
  and no sys.path tricks.
- **A pipeline written as plain Python:** a readable file of function calls, with no argv lists and no Stage table.
- Every call still runs in a fresh process.
- Legacy code removed.
- **Results bit-identical to the current pipeline.** This is the overriding constraint.

## Decisions (agreed)
1. **The pipeline is a plain Python file of function calls** (`deepsynth/pipeline/method.py`).
   - Each call is `step("name", module.run, arg=value, ...)`: a real function object with real typed keyword arguments.
   - The type checker and the IDE check every argument against the function's signature (ParamSpec).
   - "Go to definition" works.
2. **Every step runs in a fresh spawned process.** `--in-process` is a debug flag only.
   - The reasons are written in `docs/ARCHITECTURE.md` and in the docstring of `deepsynth/utils/process.py`.
3. **A flat `deepsynth/` package at the repo root, with no package install.**
   - Everything runs from the repo root: `python run_pipeline.py`, `python -m deepsynth.<pkg>.<module>`, `pytest`.
   - There is no `pyproject.toml` and no `pip install -e .`. The environment comes only from `install.py`.
4. **Delete legacy and dead code.** Git history keeps it. Figures and diagnostics are kept and fixed.
5. **Docs go in `docs/`:** `docs/ARCHITECTURE.md` (permanent) and `docs/REFACTOR_PLAN.md` (this plan).
6. **Way of working, from CLAUDE.md.** Before each phase I explain the exact changes and wait for approval.
   - One commit per phase on `u/ea/refactoring`.
   - New and touched pipeline code gets PEP8, type hints and docstrings.
   - Tests use pytest.

## Reproducibility guardrails (apply to every phase)
- **No change to scientific code beyond the following:**
  - moving files (`git mv`, so history is kept);
  - fixing imports;
  - wrapping module-level code into `run()` without reordering statements;
  - replacing CLI-string plumbing with typed arguments.
- **Deliberately untouched.** These are listed in ARCHITECTURE.md under "Known quirks kept on purpose":
  - The seeding variants are not unified. `vae_*/run_training.set_seed` does not seed Python `random`;
    `phased_search._set_seed` does; zero uses seed+1/+2/+3.
  - `lib/__init__.py` calls `torch.set_num_threads(1)` and icecream `install()` at import.
  - zero sets the cuDNN flags.
  - The stdout capture that reads the final beta.
  - `import zero` stays the **pip** `libzero==0.0.8`. `zero_vendor/` is dead and gets deleted.
- **Each step keeps the same import graph in its process.**
  - All `__init__.py` files stay empty.
  - `cli.py` imports `method.py` lazily, because a spawn child re-imports `__main__` (see the code preview).
  - A test enforces this.
- **`run()` parameters have exactly the names of today's argparse `dest`s.** That keeps the equivalence test mechanical.
  - Paths stay `str`, as argparse gave them: the scientific code uses `+`, `json.dump` and f-strings on them.
- **Unchanged:** experiment folder layout, step and log names, and the YAML schema.
- **The environment changes only through `install.py`;** nothing is ever installed by hand.
  - `requirements.lock` as of Phase 0 (with `pytest` added to `requirements.txt`) is the environment of the reference run.
  - It stays as it is until the refactor is finished.
- **From the old code we capture only data, never code.** Every test and tool is written once, at its final location,
  against the final package. The only exception, the comparison tool, imports nothing from the repo.

## Target architecture

```
deepsynth/                         (repo root)
├── run_pipeline.py                entry point (3 lines)
├── run.config.example.yaml
├── install.py                     the only way to set up the environment; no more "export PYTHONPATH=."
├── requirements.txt / .lock       direct dependencies (incl. pytest) / every package pinned
├── pytest.ini                     testpaths = tests, pythonpath = .
├── docs/                          ARCHITECTURE.md · REFACTOR_PLAN.md · modules/*.md
├── tests/                         pytest suite · fixtures/ · golden/ · reproducibility/compare_experiments.py
└── deepsynth/
    ├── pipeline/      cli.py · method.py · execution.py · paths.py · config.py · preflight.py · console.py
    ├── preprocessing/ build_dataset.py · decode_dataset.py · add_type_row.py
    ├── vae_cat/       model.py · search.py · train.py · reconstruct.py · decode.py
    ├── vae_continue/  model.py · search.py · train.py · reconstruct.py · decode.py
    ├── fusion/        cross_attention.py · train.py · encode.py · decode.py
    ├── diffusion/     train.py · sample.py · search.py · run.py · conditions.py · utils.py
    ├── evaluation/    fidelity.py · privacy.py · tstr_trtr.py
    ├── report/        generate.py · global_scores.py
    ├── analysis/      paper figures
    ├── diagnostics/   diagnostic tools
    ├── utils/         seeding · search_grid · score_config · training_config · vae_runs · vae_rebuild · process.py
    └── external/      tab_ddpm_lib/ (← lib/)  + README: adapted from TabDDPM (MIT), changes listed
    (the diffusion core tab_ddpm/ goes to diffusion/tab_ddpm/: this repo rewrote much of it, so it is part of the method)
```

**File mapping for the pipeline (old → new).** Function names inside the files stay the same.

| Old file | New file |
|---|---|
| `vae_X/vae_tabular` | `vae_X/model` |
| `vae_X/phased_search` | `vae_X/search` |
| `vae_X/run_training` | `vae_X/train` |
| `vae_X/decode_latents_VAE` | `vae_X/reconstruct` |
| `diffusion/decode_latents_diffusion_cat` | `vae_cat/decode` |
| `diffusion/decode_latents_diffusion_cont` | `vae_continue/decode` |
| `joint_pipeline/train_fusion` | `fusion/train` |
| `joint_pipeline/encode_joint_latents` | `fusion/encode` |
| `joint_pipeline/decode_joint_latents` | `fusion/decode` |
| `diffusion/phased_diffusion_search` | `diffusion/search` |
| `diffusion/run_diffusion` | `diffusion/run` |
| `diffusion/prepare_conditions_fixed` | `diffusion/conditions` |
| `utils/utils_train` | `diffusion/utils` |
| `eval/fidelity_eval` | `evaluation/fidelity` |
| `eval/privacy_eval_v2` | `evaluation/privacy` |
| `utility/tstr_trtr_benchmark` | `evaluation/tstr_trtr` |
| `analysis/generate_report` | `report/generate` |
| `analysis/global_scores` | `report/global_scores` |
| `pipeline/runner` (the `describe_*` and `save_config` helpers, unchanged) | `pipeline/console` |
| `pipeline/stages.py` | deleted, replaced by `method.py` and `paths.py` |

---

## Code preview

### `run_pipeline.py`
```python
"""Run the full DeepSynth pipeline from a YAML config.

    python run_pipeline.py --config my_run.config.yaml
    python run_pipeline.py --config my_run.config.yaml --set fusion.epochs=100
    python run_pipeline.py --config my_run.config.yaml --dry-run
"""
from deepsynth.pipeline.cli import main

if __name__ == "__main__":
    main()
```

### `deepsynth/pipeline/method.py`: the method, top to bottom
```python
"""The DeepSynth method, step by step, as plain Python calls.

Every `step(name, function, **arguments)` runs `function(**arguments)` in a fresh
Python process and writes its output to logs/<name>.log (see deepsynth/utils/process.py
for why). Reading this file from top to bottom is reading the method:

    raw data -> two VAEs -> cross-attention fusion -> conditional diffusion -> synthetic data -> evaluation
"""
from deepsynth.diffusion import conditions, run as diffusion_run, search as diffusion_search
from deepsynth.evaluation import fidelity
from deepsynth.fusion import decode as joint_decode, encode as joint_encode, train as fusion_train
from deepsynth.pipeline.config import Config, numbers_of, values_of
from deepsynth.pipeline.execution import Step
from deepsynth.pipeline.paths import ExperimentPaths
from deepsynth.preprocessing import build_dataset
from deepsynth.report import generate as report
from deepsynth.vae_cat import reconstruct as cat_reconstruct, search as cat_search, train as cat_train
from deepsynth.vae_continue import reconstruct as cont_reconstruct, search as cont_search, train as cont_train


def run_method(cfg: Config, p: ExperimentPaths, step: Step) -> None:
    """Run every step of the method, in order. The first failure stops the run."""
    preprocess(cfg, p, step)
    train_vaes(cfg, p, step)
    fuse_latents(cfg, p, step)
    generate(cfg, p, step)
    evaluate(cfg, p, step)


def preprocess(cfg: Config, p: ExperimentPaths, step: Step) -> None:
    """Raw tables -> one encoded dataset (processed/)."""
    inp, pre, visit = cfg.input, cfg.preprocessing, cfg.input.visit
    step("prepare_processed", build_dataset.run,
         mode=inp.mode,
         patient_id_prefix=inp.patient_id_prefix,
         patient_id_name=inp.patient_id_name,
         input_csv=inp.csv if inp.mode == "single" else None,
         data_dir=inp.dir if inp.mode == "tables" else None,
         no_visit_filter=inp.mode == "tables" and visit is None,
         visit_table=visit.table if visit else None,
         visit_column=visit.column if visit else None,
         visit_value=visit.value if visit else None,
         visit_key_prefix=visit.key_prefix if visit else None,
         visit_key_name=visit.key_name if visit else None,
         max_missing=pre.max_missing,
         max_dominance=pre.max_dominance,
         clip_lower=pre.clip_percentiles[0],
         clip_upper=pre.clip_percentiles[1],
         qt_n_quantiles=pre.quantile_transformer.n_quantiles,
         qt_seed=pre.quantile_transformer.seed,
         output_csv=p.dataset_csv, output_meta=p.metadata_json, output_qt=p.quantile_transformers)


def train_vaes(cfg: Config, p: ExperimentPaths, step: Step) -> None:
    """One VAE for the categorical/ordinal columns, one for the continuous columns."""
    vae, phases = cfg.vae, list(cfg.vae.search_phases)

    # ---- categorical / ordinal VAE
    step("vae_cat_search", cat_search.run,
         processed_csv=p.dataset_csv, phases=phases,
         results_csv=p.vae_cat.search_results, best_config=p.vae_cat.best_config,
         search_grid=values_of(vae.categorical_search),
         search_fallback=numbers_of(vae.categorical_fallback),
         training=numbers_of(vae.categorical_training),
         score=numbers_of(vae.categorical_score))
    step("vae_cat_train", cat_train.run,
         processed_csv=p.dataset_csv, best_config=p.vae_cat.best_config,
         results_csv=p.vae_cat.metrics, output_dir=p.vae_cat.model_dir,
         cond_cols=list(cfg.conditioning.columns), aux_weight=cfg.conditioning.aux_weight,
         training=numbers_of(vae.categorical_training),
         score=numbers_of(vae.categorical_score))
    step("vae_cat_decode", cat_reconstruct.run,
         metrics_csv=p.vae_cat.metrics, processed=p.dataset_csv,
         output=p.vae_cat.reconstructed, model_dir=p.vae_cat.model_dir,
         train_config=p.vae_cat.train_config, seed=cfg.decoding.seed)

    # ---- continuous VAE
    step("vae_continue_search", cont_search.run, ...)   # same shape as above
    step("vae_continue_train", cont_train.run, ...)
    step("vae_continue_decode", cont_reconstruct.run, ...)


def fuse_latents(cfg: Config, p: ExperimentPaths, step: Step) -> None:
    """Join the two latent spaces: a no-fusion baseline and the cross-attention fusion."""
    fus, seed = cfg.fusion, cfg.decoding.seed
    vaes = p.vae_arguments()   # the 4 arguments that locate both trained VAEs (metrics + model dir)

    step("copy_latents", joint_encode.run,
         data_csv=p.dataset_csv, **vaes, out_dir=p.joint.dir, use_cross_attention=False)
    step("train_fusion", fusion_train.run,
         cat_latents=p.joint.latents_cat, cont_latents=p.joint.latents_cont, output_dir=p.joint.dir,
         hidden_dim=fus.hidden_dim, nhead=fus.nhead, token_dim=fus.token_dim, max_tokens=fus.max_tokens,
         dropout=fus.dropout, epochs=fus.epochs, batch_size=fus.batch_size, lr=fus.lr,
         lr_final_ratio=fus.lr_final_ratio, grad_clip=fus.grad_clip,
         loss_recon_weight=fus.loss_recon_weight, seed=fus.seed,
         **vaes, processed_csv=p.dataset_csv,
         vae_cat_train_config=p.vae_cat.train_config, vae_cont_train_config=p.vae_continue.train_config)

    # baseline: the two latents side by side, no fusion
    step("encode_nocross", joint_encode.run,
         data_csv=p.dataset_csv, **vaes, out_dir=p.nocross.dir, use_cross_attention=False)
    step("reconstruct_nocross", joint_decode.run,
         latents_joint_path=p.nocross.latents_joint, joint_config_path=p.nocross.joint_config,
         out_csv=p.nocross.reconstructed, processed_csv=p.dataset_csv,
         quantile_transformers_pkl=p.quantile_transformers, **p.vae_decoders(), seed=seed)

    # with the trained cross-attention fusion
    step("encode_joint_latents", joint_encode.run,
         data_csv=p.dataset_csv, **vaes, out_dir=p.joint.dir,
         use_cross_attention=True, fusion_checkpoint=p.joint.fusion_checkpoint)
    step("reconstruct_joint_latents", joint_decode.run,
         latents_joint_path=p.joint.latents_joint, joint_config_path=p.joint.joint_config,
         out_csv=p.joint.reconstructed, processed_csv=p.dataset_csv, **p.vae_decoders(), seed=seed)


def generate(cfg: Config, p: ExperimentPaths, step: Step) -> None:
    """Train the conditional diffusion model on the fused latents and generate synthetic patients."""
    diff, dec = cfg.diffusion, cfg.decoding
    recipe = diffusion_recipe(diff)        # training + sampling settings: the SAME for search and final run
    decoding = dict(sample_cats=dec.sample_cats, sample_ords=dec.sample_ords,
                    cat_temp=dec.cat_temp, ord_temp=dec.ord_temp)

    step("prepare_conditions", conditions.run,
         processed_csv=p.dataset_csv, out_npy=p.diffusion.cond_npy, cond_cols=list(cfg.conditioning.columns))
    step("diffusion_search", diffusion_search.run,
         latent_npy=p.joint.latents_joint, parent_root=p.diffusion.search_dir,
         phases=list(diff.search_phases),
         search_grid=values_of(diff.search), search_fallback=diffusion_start(diff.fallback),
         processed_csv=p.dataset_csv, cond_npy=p.diffusion.cond_npy,
         cond_cardinalities_json=p.diffusion.cond_cardinalities, **recipe,
         # candidates are scored on decoded data, decoded exactly like the final table
         joint_config_path=p.joint.joint_config, **p.vae_arguments(), **decoding,
         decode_seed=dec.seed, score_latent_weight=diff.score_latent_weight,
         num_samples=None if diff.num_samples == "real" else diff.num_samples)
    step("diffusion_run", diffusion_run.run,
         latent_npy=p.joint.latents_joint, best_diffusion_json=p.diffusion.best_phase,
         parent_dir=p.diffusion.run_dir, num_samples=diff.num_samples, **recipe,
         cond_npy=p.diffusion.cond_npy, cond_cardinalities_json=p.diffusion.cond_cardinalities)
    step("decode_joint_latents", joint_decode.run,
         processed_csv=p.dataset_csv, latents_joint_path=p.diffusion.generated_latents,
         joint_config_path=p.joint.joint_config, out_csv=p.synthetic_csv, **decoding,
         decoded_out_csv=p.synthetic_decoded_csv, **p.vae_decoders(),
         quantile_transformers_pkl=p.quantile_transformers, metadata_json=p.metadata_json, seed=dec.seed)


def evaluate(cfg: Config, p: ExperimentPaths, step: Step) -> None:
    """Compare the synthetic data with the real data, then write the HTML report."""
    r = cfg.report
    step("evaluate_synthetic", fidelity.run,
         real=p.dataset_csv, synthetic=p.synthetic_csv, out_dir=p.diffusion.dir)
    step("report_synthetic", report.run,
         real=p.dataset_csv, synthetic=p.synthetic_csv, output=p.report_html,
         patient_id_name=cfg.input.patient_id_name,
         corr_threshold=r.corr_threshold, threshold_mode=r.threshold_mode, corr_method=r.corr_method,
         max_pairs=r.max_pairs, accuracy_bins=r.accuracy_bins, accuracy_max_pairs=r.accuracy_max_pairs,
         accuracy_max_triples=r.accuracy_max_triples, discriminator_folds=r.discriminator_folds,
         match_decimals=r.match_decimals, seed=r.seed)


def diffusion_recipe(diff) -> dict[str, object]:
    """The diffusion training and sampling settings, shared by the search and the final run."""
    return dict(batch_size=diff.batch_size, weight_decay=diff.weight_decay, ...)   # same keys as today


def diffusion_start(fallback) -> dict[str, object]:
    """The settings used when a diffusion search phase is skipped."""
    return {"steps": int(fallback.steps), "num_timesteps": int(fallback.num_timesteps),
            "lr": float(fallback.lr), "scheduler": fallback.scheduler}
```
`values_of` and `numbers_of` replace today's `vars(...)` and `_numbers(...)` from `stages.py`.
Their type conversion is identical: numeric text becomes a float, an int stays an int.
`config.py` converts scalar values exactly as the old argparse `type=` did, e.g. `fusion.lr: 3e-4` becomes the float `0.0003`.
The equivalence test checks both, values and types.

### `deepsynth/pipeline/paths.py`
```python
"""Where every file of one run lives, inside experiments/<date>_<run-name>/ (layout unchanged)."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class VaePaths:
    """Files of one VAE (vae_cat/ or vae_continue/)."""
    dir: str

    @property
    def metrics(self) -> str:          # per-run metrics: every later step picks the best run from it
        return os.path.join(self.dir, "run_metrics.csv")

    @property
    def model_dir(self) -> str:
        return os.path.join(self.dir, "trained_model")
    # ... search_results, best_config, train_config, reconstructed


@dataclass(frozen=True)
class ExperimentPaths:
    root: str

    @property
    def dataset_csv(self) -> str:
        return os.path.join(self.root, "processed", "dataset.csv")

    @property
    def vae_cat(self) -> VaePaths:
        return VaePaths(os.path.join(self.root, "vae_cat"))
    # ... vae_continue, joint, nocross, diffusion, synthetic_csv, report_html, ...

    def vae_arguments(self) -> dict[str, str]:
        """The 4 arguments that locate both trained VAEs, shared by the fusion and diffusion steps."""
        return dict(vae_cat_metrics=self.vae_cat.metrics, vae_cont_metrics=self.vae_continue.metrics,
                    vae_cat_model_dir=self.vae_cat.model_dir, vae_cont_model_dir=self.vae_continue.model_dir)
```

### `deepsynth/pipeline/execution.py`: three ways to run the same method
```python
"""How a step is executed. method.py does not know or care which one is used."""
import inspect
from pathlib import Path
from typing import Callable, NamedTuple, ParamSpec, Protocol

from deepsynth.utils.process import run_in_fresh_process

P = ParamSpec("P")


class Step(Protocol):
    """step(name, function, **arguments). The arguments are type-checked against the function."""
    def __call__(self, name: str, fn: Callable[P, None], /, *args: P.args, **kwargs: P.kwargs) -> None: ...


class StepFailed(Exception):
    """A step ended with a non-zero exit code: the run stops here."""


class IsolatedSteps:
    """The normal mode: every step in a fresh Python process, output in logs/<name>.log."""

    def __init__(self, logs_dir: Path) -> None:
        self.logs_dir = logs_dir

    def __call__(self, name, fn, /, *args, **kwargs) -> None:
        print_banner(f"Starting stage: {name}")
        log = self.logs_dir / f"{name}.log"
        code = run_in_fresh_process(fn, kwargs, log_path=log)
        if code != 0:
            raise StepFailed(f"Stage '{name}' FAILED (exit code {code}). See {log} for details.")
        print_done(name)


class InProcessSteps:
    """--in-process: call each function directly, so breakpoints work. FOR DEBUGGING ONLY:
    the state of one step (RNG, cuDNN flags, threads) leaks into the next, so the results
    are not guaranteed to match a normal run. Never use it for paper results."""

    def __call__(self, name, fn, /, *args, **kwargs) -> None:
        print_banner(f"Starting stage: {name} (in-process, debug)")
        fn(**kwargs)


class Call(NamedTuple):
    name: str
    fn: Callable[..., None]
    kwargs: dict[str, object]


class RecordedSteps:
    """--dry-run and the tests: run nothing, record every call. The method is the same code."""

    def __init__(self) -> None:
        self.calls: list[Call] = []

    def __call__(self, name, fn, /, *args, **kwargs) -> None:
        self.calls.append(Call(name, fn, kwargs))
```
In `--dry-run`:
- `preflight.check_calls(recorder.calls)` runs `inspect.signature(fn).bind(**kwargs)` on every call.
  That catches unknown arguments, missing required ones and path defaults the pipeline does not give.
  It replaces today's AST reading of argparse calls.
- The "What it does" column comes from the first line of each `run()` docstring.
- `--commands` prints every call as `deepsynth.vae_cat.train.run(processed_csv='...', ...)`.

### `deepsynth/utils/process.py`: fresh processes, and why
```python
"""Run a function in a fresh Python process.

Why every pipeline step runs in its own process
-----------------------------------------------
The steps are plain Python functions, but each one runs in a new interpreter
("spawn"), never in the process of the previous step. This is on purpose, for
reproducibility:

1. No hidden state leaks from one step into the next:
   - tab_ddpm's training (zero.improve_reproducibility) sets
     torch.backends.cudnn.deterministic / .benchmark for the whole process;
   - importing tab_ddpm_lib calls torch.set_num_threads(1);
   - some steps seed only NumPy and torch, some seed nothing.
   In one shared process, every later step would inherit this state, and a
   step's result would depend on which steps ran before it.
2. The results are exactly those of the original pipeline, where every step was
   a separate script.
3. GPU and CPU memory is fully released after each heavy step (VAE search,
   fusion, diffusion search).
4. A crash cannot leave a half-initialised state for the next step, each log is
   complete, and Ctrl-C stops cleanly.

Use --in-process (debugging only) to run everything in one process.
"""
import multiprocessing
import os
import sys
import time
from typing import Callable

_SPAWN = multiprocessing.get_context("spawn")   # a new interpreter, nothing inherited (also on Linux)


def _child(fn: Callable[..., None], kwargs: dict[str, object], log_path: str | None) -> None:
    """In the new process: send all output (also C-level and sub-processes) to the log, then run."""
    if log_path is not None:
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
    fn(**kwargs)


def run_in_fresh_process(fn: Callable[..., None], kwargs: dict[str, object],
                         log_path: str | os.PathLike | None = None) -> int:
    """Run fn(**kwargs) in a new Python process and return its exit code (0 = success).

    With log_path, the output goes to that file and is echoed live to the console;
    without it, the child writes to the same console/log as the caller.
    """
    os.environ["PYTHONUNBUFFERED"] = "1"        # live output, as today
    proc = _SPAWN.Process(target=_child, args=(fn, kwargs, None if log_path is None else str(log_path)))
    proc.start()
    try:
        if log_path is not None:
            _echo_while_running(proc, str(log_path))
        proc.join()
    except KeyboardInterrupt:
        proc.terminate()
        proc.join()
        raise
    return proc.exitcode


def _echo_while_running(proc, log_path: str) -> None:
    """Copy what the child writes to its log onto the console, until it ends."""
    while not os.path.exists(log_path) and proc.is_alive():
        time.sleep(0.05)
    with open(log_path, "rb") as log:
        while True:
            chunk = log.read(4096)
            if chunk:
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
            elif not proc.is_alive():
                rest = log.read()
                sys.stdout.write(rest.decode("utf-8", errors="replace"))
                break
            else:
                time.sleep(0.1)
```
The child receives `fn` by reference (`deepsynth.vae_cat.train.run`), so it imports only that module.

### `deepsynth/pipeline/cli.py`
```python
"""Command line of the pipeline: python run_pipeline.py --config ... [--set k=v] [--dry-run] [--in-process]."""
import argparse
import sys

from deepsynth.pipeline.config import ConfigError, load_config
from deepsynth.pipeline import console, preflight
# NOTE: method.py (which imports the scientific code) is imported inside main(), not here.
# A spawned child re-imports the __main__ script (run_pipeline.py) and hence this module;
# keeping it light means each child imports only the code of its own step, exactly as
# when every step was a separate script (see deepsynth/utils/process.py).


def main(argv: list[str] | None = None) -> None:
    """Validate the config and the input, then run (or only show) every step."""
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    from deepsynth.pipeline.method import run_method          # lazy on purpose (see above)
    from deepsynth.pipeline.execution import (InProcessSteps, IsolatedSteps, RecordedSteps, StepFailed)
    from deepsynth.pipeline.paths import ExperimentPaths

    cfg = load_or_exit(args.config, args.overrides)                 # exit 2 if the config is invalid
    input_errors, input_warnings = preflight.check_input(cfg)
    exp = console.new_experiment_dir(cfg.run.name)
    paths = ExperimentPaths(str(exp))

    recorder = RecordedSteps()
    run_method(cfg, paths, recorder)                               # the plan: nothing runs
    plan = preflight.check_calls(recorder.calls)

    if args.dry_run:
        console.show_dry_run(cfg, exp, input_errors, input_warnings, plan, recorder.calls, args.commands)
        sys.exit(2 if input_errors or plan.errors else 0)
    console.stop_if_failed(input_errors, input_warnings, plan)

    paths.create_folders()
    console.save_config(cfg, exp, argv, in_process=args.in_process)
    step = InProcessSteps() if args.in_process else IsolatedSteps(exp / "logs")
    try:
        run_method(cfg, paths, step)                               # the real run: same code
    except StepFailed as e:
        print(f"!!! {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n!!! Interrupted.")
        sys.exit(130)
    console.show_success(exp)
```

### A stage module, e.g. `deepsynth/vae_cat/train.py`
```python
"""Train the categorical/ordinal VAE several times (one seed each) with the best searched settings."""
import argparse
import json

from deepsynth.utils.score_config import check_score
from deepsynth.utils.training_config import check_training
from deepsynth.vae_cat.model import TabularDataset, train_vae   # was: from vae_tabular import ...
from deepsynth.vae_cat.search import evaluate_model             # was: from phased_search import ...


def run(*, processed_csv: str, best_config: str, results_csv: str, output_dir: str,
        cond_cols: list[str], aux_weight: float,
        training: dict[str, float], score: dict[str, float]) -> None:
    """Train the categorical VAE (several seeds) with the best searched settings."""
    training = check_training(training, "categorical")
    score = check_score(score)
    df_processed, metadata = load_preprocessed_data(processed_csv)
    ...   # the former module-level code, statement order unchanged, `args.x` -> `x`


def parse_args(argv: list[str] | None = None) -> dict[str, object]:
    """The command line (unchanged), returned as the keyword arguments of run()."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed_csv", type=str, required=True, help=...)
    ...                                                  # same arguments as today
    args = vars(parser.parse_args(argv))
    args["training"], args["score"] = json.loads(args["training"]), json.loads(args["score"])
    return args


def main(argv: list[str] | None = None) -> None:
    """python -m deepsynth.vae_cat.train --help"""
    run(**parse_args(argv))


if __name__ == "__main__":
    main()
```
`check_training` and `check_score` are today's `parse_training` / `parse_score` validation, split from the JSON reading.
The checks are the same and so are the messages.

### The nested decoders in `deepsynth/fusion/decode.py`
```python
from deepsynth.utils.process import run_in_fresh_process
from deepsynth.vae_cat import decode as cat_decode
from deepsynth.vae_continue import decode as cont_decode
...
    # Each decoder runs in its own process, as before: both reseed the global RNG,
    # and the diffusion search calls this function once per candidate.
    run_in_fresh_process(cat_decode.run, dict(latents=temp_cat_latents, checkpoint=vae_cat_checkpoint,
                                              processed_csv=processed_csv, output=temp_cat_csv, ...))
```
This replaces `subprocess.run(["python", "scripts/...py", ...], env={"PYTHONPATH": ...})`.

### The proof: `tests/test_step_equivalence.py`
```python
"""Every step gets exactly what the old command line gave it: same values, same types."""
@pytest.mark.parametrize("call", record(FIXTURE_CONFIG), ids=lambda c: c.name)
def test_same_arguments_as_the_old_pipeline(call: Call) -> None:
    module = importlib.import_module(call.fn.__module__)
    old = module.parse_args(GOLDEN_ARGV[call.name])      # argv frozen from the old stages.py in Phase 0
    new = inspect.signature(call.fn).bind(**call.kwargs)
    new.apply_defaults()
    assert typed(new.arguments) == typed(old)             # typed(): (type, value) pairs, recursively
```

---

## Phases

Every phase ends with the same proof: run `schizo.config.yaml` (settings unchanged), then

```
python tests/reproducibility/compare_experiments.py experiments/2026-10-22_schizo-engin experiments/<new run>
```

must report **every file the same**. Then one commit for the phase.

### Phase 0: Baseline (data only) ✅ done on 2026-10-22
- Docs: `docs/REFACTOR_PLAN.md` (this plan) and `docs/ARCHITECTURE.md`.
- `pytest` is added to `requirements.txt`, and the environment is rebuilt with `install.py --force`.
  `requirements.lock` is now the reference environment.
- `tests/fixtures/pipeline.config.yaml`: a complete config with dummy paths and no patient data.
- `tests/golden/stage_argv.json`: the command line the old `build_stages()` gives each of the 19 stages.
  - It covers 4 variants: tables with a visit filter, tables without one, single CSV, and `num_samples: real`.
  - It is plain data, generated once by a throwaway script (not committed); the commit it came from is recorded inside.
- `tests/reproducibility/compare_experiments.py` and its tests, plus `pytest.ini`.
  - Every file must be byte-identical.
  - The tool skips `logs/`, `.DS_Store` and the `config.yaml` header, and removes the folder name inside text files.
  - It imports nothing from the repo.
- `.gitignore`: exceptions so that `tests/fixtures/*.yaml` and `tests/golden/*.json` are committed.
- **Reference: `experiments/2026-10-22_schizo-engin`.** Determinism is confirmed:
  - The second run, `2026-10-22_schizo-engin_2`, has all 159 files the same.
  - Yesterday's run, made with the old package versions, has all its data and models the same.
    Only its config and `report.html` differ, because the report code changed in between.
  - The report re-run on a copy is byte-identical.

### Phase 1: Delete dead code ✅ done on 2026-10-22
153 tracked files removed with `git rm`. Untracked local files were never touched.

Delete:
- `scripts/legacy/`, `smote/`, `zero_vendor/`, `agg_results.ipynb`;
- `exp/<dataset>/` (the TabDDPM TOMLs) and `CONFIG_DESCRIPTION.md`;
- `.gitmodules`;
- dead duplicates: `eval/decode_dataset.py`, `diffusion/{prepare_conditions,select_best_vae_run,tune_ddpm,debug}.py`,
  `preprocessing/{prepa_dataset,prepa_traitements,prepare_processed,test_normalization}.py`,
  `merge_reconstructed.py`, `eval/privacy_eval.py`.

Check:
- the dry-run passes;
- a throwaway script (not committed) rebuilds the 19 command lines and finds them identical to `stage_argv.json`;
- no pipeline run is needed, since no pipeline file is touched.

### Phase 2: Package layout (moves and imports only) ⏳ code done on 2026-10-22, schizo comparison pending
- Create `deepsynth/` with empty `__init__.py` files.
- `git mv` **every** file of `scripts/` following the mapping, so `scripts/` disappears. Moving the tools here too
  (instead of in Phase 4) means their imports never break and the repo never has two trees.
  - Tools keep their file names:
    - `analysis/` → `deepsynth/analysis/`;
    - `diagnostic/` and the old `evaluation/` → `deepsynth/diagnostics/`;
    - `eval/privacy_eval_v2.py` → `evaluation/privacy.py`;
    - `utility/tstr_trtr_benchmark.py` → `evaluation/tstr_trtr.py`;
    - `eval/add_type_row.py` → `preprocessing/`.
  - The per-folder `*.md` docs → `docs/modules/`. Their content is fixed in Phase 5.
- TabDDPM-derived code is split by ownership. Both parts were modified for DeepSynth, so neither is stored as "unmodified".
  - `tab_ddpm/` → `deepsynth/diffusion/tab_ddpm/`. It is the diffusion core: about 660 lines rewritten, and
    `MLPDiffusionMultiCond` added.
  - `lib/` → `deepsynth/external/tab_ddpm_lib/`, about 18 lines changed.
  - Each gets a README naming TabDDPM (MIT, Kotelnikov et al. 2022) as the origin and listing what this repo changed.
    Their contents, including the non-empty `__init__.py` files, stay as they are.
- Rewrite every import as absolute `deepsynth.*` and remove all `sys.path` use. `decode_joint_latents.py`
  runs its nested decoders with `sys.executable -m ...` instead of `"python" scripts/...`.
- The old runner stays, and only switches to `[sys.executable, "-m", module, *argv]`; it is replaced in Phase 3.
- Fix the comments that still name files deleted in Phase 1. They were left on purpose, so that Phase 1 touched no pipeline file:
  - the `phased_diffusion_search.py` docstring (`tune_ddpm.py` → in the TabDDPM repository);
  - the `prepare_conditions_fixed.py` docstring (it names itself `prepare_conditions.py`);
  - the `run_diffusion.py` help text of `--cond_cardinalities_json`.
  - In Phase 4: the `privacy_eval_v2.py` docstring (`privacy_eval.py`).
- Check:
  - **The import fingerprint.** Before moving, each of the 15 stage scripts is started with `--help` (it prints and
    exits before any work), and the modules it loads are recorded. After the move each stage must load exactly the same
    modules under their new names, so `lib`'s `set_num_threads(1)` still reaches only the diffusion stages.
    This is a throwaway script, not committed.
  - the throwaway command-line check (only the script field changes);
  - the dry-run is OK;
  - a search finds no `sys.path`, `PYTHONPATH` or `scripts.` left;
  - `pytest` passes;
  - a schizo run, compared with the reference: **every file the same**.

### Phase 3: Pure-Python pipeline
- Wrap the module-level bodies of `build_dataset`, `vae_cat/train` and `vae_continue/train` into `run()`.
  - Keep the statement order.
  - Module globals such as `PATIENT_ID` and `DOMINANCE_THRESH` become parameters.
- Every step module gets `run`, `parse_args` and `main`, as in the preview.
- Add `utils/process.py`, `pipeline/{method,execution,paths,cli,console}.py` and `preflight.check_calls`.
  Delete `stages.py` and the AST-based check.
- `fusion/decode.py` calls its decoders through `run_in_fresh_process`.
- First pipeline tests, all importing `deepsynth.*` only:
  - step equivalence with `stage_argv.json`, values and types;
  - `import deepsynth.pipeline.cli` does not load torch;
  - importing any step module has no side effects;
  - an `IsolatedSteps` smoke test on a trivial function: exit codes, log content, a failure propagates.
- Check: a schizo run, compared with the reference: **every file the same**.

### Phase 4: Analysis, diagnostics and evaluation tools
- They were already moved in Phase 2. Here their hardcoded paths (`data/AllSZ_*`, `exp/...`, `figures/`) become CLI arguments.
- If a tool cannot work with the current experiment layout, I show it to you and you decide whether to delete it.

### Phase 5: Documentation and `install.py`
- `install.py`: remove the "export PYTHONPATH=." advice.
- `START_HERE.md`: install, run, and `python -m deepsynth.<pkg>.<module> --help`.
- Move the per-folder `*.md` files to `docs/modules/` and fix their stale commands.
- Update the paths in `SCIENCE_NOTES.md` and `run.config.example.yaml`. Add a `CHANGES.md` entry.
- Finalise `ARCHITECTURE.md`.
- **Final check:** a schizo run, compared with the reference: **every file the same**.

## Verification
- `pytest`: the compare tool, step equivalence (with types), import rules
  (no torch in `deepsynth.pipeline.cli`; a grep test that finds no `sys.path`/`PYTHONPATH`), and process isolation.
- `python run_pipeline.py --config <cfg> --dry-run --commands`: 19 steps, all checks OK, no path fallbacks.
- `python -c "import deepsynth.evaluation.fidelity"` works from the repo root.
- **End-to-end** after Phases 2, 3 and 5: `compare_experiments.py` reports every file the same as
  `experiments/2026-10-22_schizo-engin`.
