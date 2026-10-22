"""deepsynth/pipeline/runner.py

Runs the pipeline. Started through run_pipeline.py at the repository root.

main() does, in order:
    1. read the command line                    parse_args
    2. read and validate the config             config.load_config   (exit 2 if invalid)
    3. check the input files                    preflight.preflight
    4. build the stages and check their scripts stages.build_stages, preflight.check_stages
    5. --dry-run: print what was checked and what would run, then stop
    6. stop if a check failed (nothing is created)
    7. create experiments/<date>_<run-name>/ and save the config in it
    8. run every stage in order                 run_stage (stops at the first failure)
"""

import argparse
import datetime
import os
import platform
import shlex
import textwrap
import subprocess
import sys
import time
from pathlib import Path

import yaml

from deepsynth.pipeline.config import Config, ConfigError, load_config
from deepsynth.pipeline.preflight import StageReport, check_stages, preflight
from deepsynth.pipeline.stages import RUN_SUBDIRS, Stage, build_stages

EXPERIMENTS_ROOT = "experiments"   # every run gets a folder in here
BAR = "=" * 62                     # separator line in the console output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line (argv defaults to sys.argv[1:])."""
    p = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="Run the full DeepSynth pipeline from a YAML config (see run.config.example.yaml).",
    )
    p.add_argument("--config", required=True, help="YAML run config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                   help="override a setting, e.g. --set fusion.epochs=100 (repeatable)")
    p.add_argument("--dry-run", action="store_true",
                   help="check the config and the input, show what would run, execute nothing")
    p.add_argument("--commands", action="store_true",
                   help="with --dry-run: also print the full command of every stage")
    args = p.parse_args(argv)
    if args.commands and not args.dry_run:
        p.error("--commands only makes sense together with --dry-run")
    return args


def module_of(script: str) -> str:
    """Module name of a stage script, e.g. deepsynth/vae_cat/train.py -> deepsynth.vae_cat.train."""
    return Path(script).with_suffix("").as_posix().replace("/", ".")


def new_experiment_dir(run_name: str) -> Path:
    """experiments/<date>_<run-name>, with a _2, _3... suffix if it already exists."""
    base = f"{datetime.date.today().isoformat()}_{run_name}"
    exp, n = Path(EXPERIMENTS_ROOT) / base, 2
    while exp.exists():
        exp = Path(EXPERIMENTS_ROOT) / f"{base}_{n}"
        n += 1
    return exp


def describe_run(cfg: Config, exp: Path, n_warnings: int) -> str:
    """The settings of the run in a few readable lines."""
    inp = cfg.input
    if inp.mode == "single":
        source = f"single CSV  {inp.csv}"
    else:
        visit = ("no visit filter" if inp.visit is None
                 else f"visit kept: {inp.visit.column} == {inp.visit.value}, listed in {inp.visit.table}")
        source = f"folder of tables  {inp.dir}  ({visit})"
    rows = [
        ("Run", f"{cfg.run.name}  ->  {exp}/"),
        ("Input", f"{source}  (patient id: {inp.patient_id_prefix}*)"),
        ("Check", f"input OK, {n_warnings} warning{'s' if n_warnings != 1 else ''}"),
        ("Conditioning", ", ".join(cfg.conditioning.columns)),
        ("Settings", f"categorical VAE z_dim {cfg.vae.categorical_search.z_dim}, target_kld {cfg.vae.categorical_search.target_kld} | "
                     "VAE run: best score of each VAE"),
        ("", f"fusion {cfg.fusion.epochs} epochs, lr {cfg.fusion.lr} | "
             f"diffusion {cfg.diffusion.num_samples} samples, cfg_scale {cfg.diffusion.cfg_scale}"),
    ]
    return "\n".join(f"{label:<13}: {text}" if label else f"{'':<13}  {text}" for label, text in rows)


def describe_verification(cfg: Config, input_errors: list[str], input_warnings: list[str],
                          plan: StageReport, stages: list[Stage]) -> str:
    """The checks, one line each (OK / WARN / ERROR), with the details under them."""
    lines = ["Verification", "  OK     config      every key is present and valid"]
    if input_errors:
        lines.append(f"  ERROR  input       {len(input_errors)} problem(s):")
        lines += [f"           - {e}" for e in input_errors]
    else:
        lines.append(f"  OK     input       files match the config ({len(input_warnings)} warning(s))")
        lines += [f"           - warning: {w}" for w in input_warnings]
    if plan.errors:
        lines.append(f"  ERROR  stages      {len(plan.errors)} problem(s):")
        lines += [f"           - {e}" for e in plan.errors]
    else:
        lines.append(f"  OK     stages      {plan.n_scripts} scripts found, every argument given exists, "
                     "every required argument is given")
    if plan.fallbacks:
        lines.append(f"  WARN   defaults    {len(plan.fallbacks)} arguments are not given and fall back to a "
                     "default path (explained below)")
    else:
        lines.append("  OK     defaults    no argument falls back to a default path")
    for note in plan.notes:
        lines.append(f"  note   {note}")
    if plan.fallbacks:
        index = {st.name: i for i, st in enumerate(stages)}
        old_file = [f for f in plan.fallbacks if f[3]]
        lines += ["", "Hidden dependencies: arguments the pipeline does not give",
                  "  A reproducible run must depend only on its input data and its config. Below, a script",
                  "  has its own built-in path for an argument the pipeline does not give. If the script reads",
                  "  that path, the run silently depends on a file that is not part of the run.",
                  f"  {len(plan.fallbacks)} found, {len(old_file)} of them point to a file that EXISTS in the repo "
                  "(it would be read without any error).", ""]
        last = None
        for stage, flag, default, exists, help_text in plan.fallbacks:
            if stage != last:
                lines.append(f"  Stage {index[stage]}: {stage}")
                last = stage
            lines.append(f"    {flag}")
            if help_text:
                lines += textwrap.wrap(f"what it is : {help_text}", width=96,
                                       initial_indent="        ", subsequent_indent="                    ")
            lines.append(f"        built-in   : {default}")
            if exists:
                lines.append("        consequence: RISK. This file exists in the repo, so an OLD file would be read "
                             "instead of this run's.")
            else:
                lines.append("        consequence: this file does not exist here. If the script reads it, it fails "
                             "or silently falls back to something else.")
    return "\n".join(lines)


def describe_stages(stages: list[Stage]) -> str:
    """One line per stage: number, name, what it does."""
    width = max(len(s.name) for s in stages)
    lines = [f"{'#':>2}  {'Stage':<{width}}  What it does"]
    lines += [f"{i:>2}  {s.name:<{width}}  {s.purpose}" for i, s in enumerate(stages)]
    return "\n".join(lines)


def _git(*args: str) -> str | None:
    """Output of a git command, or None if git is missing or fails."""
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_config(cfg: Config, exp: Path, argv: list[str]) -> None:
    """Write the settings used (after --set overrides) into the experiment folder."""
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    header = [
        "# Settings used for this run (the config file after any --set override).",
        f"# Date    : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        f"# Command : python run_pipeline.py {shlex.join(argv)}",
        f"# Git     : {commit or 'unknown'}{' (with uncommitted changes)' if dirty else ''}",
        f"# Python  : {platform.python_version()}",
        "",
    ]
    body = yaml.safe_dump(cfg.raw, sort_keys=False, allow_unicode=True)
    (exp / "config.yaml").write_text("\n".join(header) + body, encoding="utf-8")


def run_stage(stage: Stage, exp: Path, env: dict[str, str]) -> None:
    """Run one stage and stop the whole run if it fails.

    The stage's script runs in its own process. Its output goes to the console and
    to logs/<stage>.log. Exit codes: 1 if the stage fails, 130 if interrupted (Ctrl-C).
    """
    log_path = exp / "logs" / f"{stage.name}.log"
    print(f"\n{BAR}\n>>> [{time.strftime('%H:%M:%S')}] Starting stage: {stage.name}\n{BAR}", flush=True)
    cmd = [sys.executable, "-m", module_of(stage.script), *stage.args]   # same Python as the runner
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        try:
            # copy the output to the console and the log while the stage runs
            while True:
                chunk = proc.stdout.read1(4096)     # chunks, so progress bars (\r) show live
                if not chunk:
                    break                           # the stage has closed its output: it is finished
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                log.write(chunk)
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            print(f"\n!!! Interrupted during stage '{stage.name}'.")
            sys.exit(130)
        code = proc.wait()                          # exit code of the stage
    if code != 0:
        print(f"!!! Stage '{stage.name}' FAILED (exit code {code}). See {log_path} for details.")
        sys.exit(1)
    print(f">>> [{time.strftime('%H:%M:%S')}] Stage '{stage.name}' completed OK.")


def main(argv: list[str] | None = None) -> None:
    """Run the pipeline (see the module docstring for the steps)."""
    argv = sys.argv[1:] if argv is None else argv

    # 1. command line
    args = parse_args(argv)

    # 2. config: any problem is printed together and stops here
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        print(f"ERROR: invalid config ({len(e.problems)} problem{'s' if len(e.problems) > 1 else ''}):", file=sys.stderr)
        for problem in e.problems:
            print(f"  - {problem}", file=sys.stderr)
        sys.exit(2)

    # 3. input files against the config   4. the stages and their scripts
    input_errors, input_warnings = preflight(cfg)
    exp = new_experiment_dir(cfg.run.name)
    stages = build_stages(cfg, exp)
    plan = check_stages(stages)

    # 5. dry run: show everything, execute nothing
    if args.dry_run:
        print(describe_run(cfg, exp, len(input_warnings)))
        print(f"\n{describe_verification(cfg, input_errors, input_warnings, plan, stages)}")
        print(f"\n{describe_stages(stages)}")
        if args.commands:
            for s in stages:
                print(f"\n[{s.name}]\n  {shlex.join(['python', '-m', module_of(s.script), *s.args])}")
        else:
            print("\nFull commands: add --commands")
        failed = bool(input_errors or plan.errors)
        print(f"\n{len(stages)} stages. Dry run: nothing was executed, no folder was created."
              + (" The checks above FAILED: a real run would stop." if failed else ""))
        if failed:
            sys.exit(2)
        return

    # 6. stop before creating anything if a check failed
    for w in input_warnings:
        print(f"WARNING: {w}")
    if input_errors or plan.errors:
        problems = input_errors + plan.errors
        print(f"ERROR: the run cannot start ({len(problems)} problem{'s' if len(problems) > 1 else ''}):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        sys.exit(2)
    if plan.fallbacks:
        print(f"WARNING: {len(plan.fallbacks)} script arguments fall back to a default path "
              "(see: python run_pipeline.py --config ... --dry-run)")

    # 7. the experiment folder, with the settings used
    for sub in RUN_SUBDIRS:
        (exp / sub).mkdir(parents=True, exist_ok=True)
    save_config(cfg, exp, argv)
    print(f"Run name   : {cfg.run.name}\nExperiment : {exp}/")

    # 8. the stages, in order (run_stage stops the run at the first failure)
    # `python -m` puts the repo root (the current folder) on the path. Any PYTHONPATH of the
    # shell is removed, so the stages never import anything from outside the repo and .venv.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUNBUFFERED"] = "1"
    for stage in stages:
        run_stage(stage, exp, env)

    print(f"\n{BAR}\nAll stages completed successfully.\nOutputs : {exp}/\nLogs    : {exp / 'logs'}/\n{BAR}")
