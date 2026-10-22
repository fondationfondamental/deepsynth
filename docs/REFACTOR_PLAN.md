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

## The code (reference)

The design is implemented; the code itself is the reference, described in [ARCHITECTURE.md](ARCHITECTURE.md):

| File | What it is |
|---|---|
| `run_pipeline.py` | the entry point; imports the pipeline only inside `if __name__ == "__main__":` |
| `deepsynth/pipeline/method.py` | the method: the 19 steps as plain Python calls `step(name, function, **arguments)` |
| `deepsynth/pipeline/execution.py` | `IsolatedSteps` (normal), `InProcessSteps` (`--in-process`, debug), `RecordedSteps` (`--dry-run`, tests) |
| `deepsynth/utils/process.py` | `run_in_fresh_process`: a function in a fresh Python process, and why |
| `deepsynth/pipeline/cli.py` | the command line you type, and the run flow |
| a step module, e.g. `deepsynth/vae_cat/train.py` | its step function (`train_categorical_vae`), then its own small command line |
| `tests/test_step_equivalence.py` | the proof that every step receives exactly what the original pipeline gave it |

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

### Phase 3: Pure-Python pipeline ⏳ code done on 2026-10-22, schizo comparison pending
- **Captured first** (data only, from the parsers before any change): `tests/golden/stage_kwargs.json`, what each step
  received from the original command lines, with values, types and defaults, for the 4 config variants.
- **Every step module is a typed function** (table in ARCHITECTURE.md §6), followed by its own small command line
  (`parse_args` / `main`), which the pipeline never uses.
  - `build_dataset` and both VAE `train` modules no longer run their body at import. The body moved into the function
    in the same statement order, and was checked line by line against the original.
  - `diffusion/search`: the `args` namespace given to its helpers became a frozen `SearchSettings`.
  - Options the pipeline never set are removed, and their only value is written into the code. Examples: the
    continuous decoder always samples ordinals; `device` is cuda if available, else cpu.
- **The pipeline:** `stages.py`, `runner.py` and the AST check are deleted. They are replaced by `method.py`,
  `execution.py`, `paths.py`, `cli.py`, `console.py` and `preflight.check_calls`.
  - `config.py` gives every value the type the original command line delivered: a number becomes a float, and the VAE
    blocks keep int vs float as written.
  - `fusion/decode.py` runs its decoders with `run_in_fresh_process`.
- **No `subprocess` anywhere in `deepsynth/`.** The git commit in `config.yaml` is read from the `.git/` folder; the
  "(with uncommitted changes)" flag is gone.
- **Checks:**
  - `pytest`: 191 tests, including 76 "pipeline call == original" and 76 "step command line == pipeline call";
  - an import fingerprint of every step process: the same repo files as before, and 1 torch thread only in the two
    diffusion steps;
  - a dry run on schizo.
- **Still to do:** the user runs schizo and `compare_experiments.py` must report every file the same.
  That run also closes Phase 2.
- **Science findings, recorded and not changed:** `SCIENCE_NOTES.md` §14 (the continuous VAE keeps the last-epoch
  model) and §15 (the continuous decoder always samples ordinals).

### Phase 4: Analysis, diagnostics and evaluation tools
- They were already moved in Phase 2. Here their hardcoded paths (`data/AllSZ_*`, `exp/...`, `figures/`) become
  arguments, and the same rules as the steps apply (a function, then its own small command line).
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
