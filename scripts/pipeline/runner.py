"""scripts/pipeline/runner.py

Runs the pipeline: reads the config, checks the input, creates the experiment
folder, then runs every stage in order, logging each one. Stops at the first
failure. Started through run_pipeline.py at the repository root.
"""

import argparse
import datetime
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from scripts.pipeline.config import ConfigError, load_config
from scripts.pipeline.preflight import preflight
from scripts.pipeline.stages import RUN_SUBDIRS, build_stages

EXPERIMENTS_ROOT = "experiments"
BAR = "=" * 62


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="Run the full DeepSynth pipeline from a YAML config (see run.config.example.yaml).",
    )
    p.add_argument("--config", required=True, help="YAML run config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                   help="override a setting, e.g. --set vae.z_dim=128 (repeatable)")
    p.add_argument("--dry-run", action="store_true",
                   help="check the config and the input, print every command, run nothing")
    return p.parse_args(argv)


def new_experiment_dir(run_name):
    """experiments/<date>_<run-name>, with a _2, _3... suffix if it already exists."""
    base = f"{datetime.date.today().isoformat()}_{run_name}"
    exp, n = Path(EXPERIMENTS_ROOT) / base, 2
    while exp.exists():
        exp = Path(EXPERIMENTS_ROOT) / f"{base}_{n}"
        n += 1
    return exp


def _git(*args):
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_config(cfg, exp, argv):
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


def run_stage(stage, exp, env):
    """Run one stage, showing its output and writing it to logs/<stage>.log."""
    log_path = exp / "logs" / f"{stage.name}.log"
    print(f"\n{BAR}\n>>> [{time.strftime('%H:%M:%S')}] Starting stage: {stage.name}\n{BAR}", flush=True)
    cmd = [sys.executable, stage.script, *stage.args]
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        try:
            while True:
                chunk = proc.stdout.read1(4096)     # chunks, so progress bars (\r) show live
                if not chunk:
                    break
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                log.write(chunk)
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            print(f"\n!!! Interrupted during stage '{stage.name}'.")
            sys.exit(130)
        code = proc.wait()
    if code != 0:
        print(f"!!! Stage '{stage.name}' FAILED (exit code {code}). See {log_path} for details.")
        sys.exit(1)
    print(f">>> [{time.strftime('%H:%M:%S')}] Stage '{stage.name}' completed OK.")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)

    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        print(f"ERROR: invalid config ({len(e.problems)} problem{'s' if len(e.problems) > 1 else ''}):", file=sys.stderr)
        for problem in e.problems:
            print(f"  - {problem}", file=sys.stderr)
        sys.exit(2)

    errors, warnings = preflight(cfg)
    for w in warnings:
        print(f"WARNING: {w}")
    if errors:
        print(f"ERROR: the input does not match the config ({len(errors)} problem{'s' if len(errors) > 1 else ''}):", file=sys.stderr)
        for problem in errors:
            print(f"  - {problem}", file=sys.stderr)
        sys.exit(2)

    exp = new_experiment_dir(cfg.run.name)
    stages = build_stages(cfg, exp)

    if args.dry_run:
        print(f"Experiment folder (would be created): {exp}/")
        for s in stages:
            print(f"\n[{s.name}]\n  {shlex.join(['python', s.script, *s.args])}")
        print(f"\n{len(stages)} stages. Dry run: nothing was executed.")
        return

    for sub in RUN_SUBDIRS:
        (exp / sub).mkdir(parents=True, exist_ok=True)
    save_config(cfg, exp, argv)
    print(f"Run name   : {cfg.run.name}\nExperiment : {exp}/")

    env = {**os.environ, "PYTHONPATH": ".", "PYTHONUNBUFFERED": "1"}
    for stage in stages:
        run_stage(stage, exp, env)

    print(f"\n{BAR}\nAll stages completed successfully.\nOutputs : {exp}/\nLogs    : {exp / 'logs'}/\n{BAR}")
