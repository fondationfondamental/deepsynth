"""Run the DeepSynth pipeline.

    python run_pipeline.py --config my_run.config.yaml
    python run_pipeline.py --config my_run.config.yaml --set fusion.epochs=100
    python run_pipeline.py --config my_run.config.yaml --dry-run     # check and show the steps, run nothing

Every step is a function fn(cfg, experiment): cfg is the validated config, experiment names every
file of the experiment folder. Each step runs in a fresh Python process (see deepsynth/utils/process.py).
"""

import argparse
import sys
import time
from typing import Callable

from deepsynth.config import Config, load_config, save_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.check_input import check_input, describe_checks
from deepsynth.utils.process import run_in_fresh_process


def parse_args() -> argparse.Namespace:
    """Read the command line.

    Returns:
        argparse.Namespace: config (str), set (list[str]) and dry_run (bool).
    """
    parser = argparse.ArgumentParser(description="Run the DeepSynth pipeline from a YAML config.")
    parser.add_argument("--config", required=True, help="YAML run config (see run.config.example.yaml)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a setting, e.g. --set fusion.epochs=100 (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="check the config and the input, run nothing")
    return parser.parse_args()


def prepare_experiment(args: argparse.Namespace) -> tuple[Config, Experiment]:
    """Load the config, check the input and print the verification, then create the experiment folder.

    On a dry run, the folder is not created.

    Args:
        args (argparse.Namespace): The command line (see parse_args).

    Returns:
        tuple[Config, Experiment]: The validated config and the experiment folder.

    Raises:
        SystemExit: If the config is invalid, or (exit code 2) if the input files do not match it.
    """
    cfg = load_config(args.config, args.set)            # exits with every problem if the config is invalid
    errors, warnings = check_input(cfg)                  # the input files match the config
    experiment = Experiment.new(cfg.run.name)            # experiments/<date>_<name>, _2, _3 if it exists
    print(f"Experiment   : {experiment.root}/" + ("  (not created)" if args.dry_run else ""))
    print(describe_checks(cfg, errors, warnings) + "\n")  # the input and one OK / ERROR line per check
    if errors:
        print("The checks above FAILED: nothing was executed, no folder was created.", file=sys.stderr)
        sys.exit(2)
    if not args.dry_run:
        experiment.create()
        save_config(cfg, experiment, sys.argv[1:])
    return cfg, experiment


# Why each step runs in a fresh Python process: some code changes the state of the whole process
# (importing the diffusion code sets torch to 1 thread, the diffusion training sets the cuDNN flags,
# every step seeds the random generators its own way). In a shared process, a step would inherit
# the state left by the previous ones and its results would change. A fresh process per step keeps
# every result exactly reproducible, and frees the memory after each heavy step.
def run_step(step: Callable[[Config, Experiment], None], cfg: Config, experiment: Experiment,
             dry_run: bool) -> None:
    """Run one step in a fresh Python process, its output in logs/<step>.log (dry run: only show it).

    Args:
        step (Callable[[Config, Experiment], None]): The step function.
        cfg (Config): The validated config.
        experiment (Experiment): The experiment folder.
        dry_run (bool): Only print the step and what it does.

    Raises:
        SystemExit: If the step fails, which stops the pipeline.
    """
    if dry_run:
        print(f"  {step.__name__:<24} {step.__doc__.splitlines()[0]}")
        return
    log_path = experiment.log(step)
    print(f"[{time.strftime('%H:%M:%S')}] {step.__name__}   (log: {log_path})", flush=True)
    run_in_fresh_process(step, cfg, experiment, log_path=log_path)


def main() -> None:
    """Check the config and the input, then run the steps of the pipeline in order."""
    # The steps are imported here, not at the top of the file: each fresh process re-reads this
    # file, and must load only the code of its own step (see deepsynth/utils/process.py).
    from deepsynth.preprocessing.build_dataset import build_dataset
    from deepsynth.vae_cat.search import search_categorical_vae
    from deepsynth.vae_cat.train import train_categorical_vae
    from deepsynth.vae_cat.reconstruct import check_categorical_vae
    from deepsynth.vae_continue.search import search_continuous_vae
    from deepsynth.vae_continue.train import train_continuous_vae
    from deepsynth.vae_continue.reconstruct import check_continuous_vae
    from deepsynth.fusion.encode import copy_latents, encode_baseline, encode_with_fusion
    from deepsynth.fusion.train import train_fusion
    from deepsynth.fusion.decode import check_baseline, check_fusion, decode_synthetic
    from deepsynth.diffusion.conditions import prepare_conditions
    from deepsynth.diffusion.search import search_diffusion
    from deepsynth.diffusion.run import run_diffusion
    from deepsynth.evaluation.fidelity import evaluate_fidelity
    from deepsynth.evaluation.stages import evaluate_stages
    from deepsynth.evaluation.tails import evaluate_tails
    from deepsynth.evaluation.latents import evaluate_latents
    from deepsynth.evaluation.privacy import evaluate_privacy
    from deepsynth.report.generate import write_report

    args = parse_args()
    cfg, experiment = prepare_experiment(args)

    # ---- 1. Preprocessing: raw tables -> one encoded dataset
    #      Keeps one visit per patient, joins the tables, drops near-empty and near-constant columns,
    #      encodes categories as integers and quantile-transforms the continuous values.
    #      config: input, preprocessing    writes: processed/
    run_step(build_dataset, cfg, experiment, args.dry_run)

    # ---- 2. Categorical/ordinal VAE: compresses the categorical and ordinal columns into a latent space
    #      config: vae.categorical_*, conditioning    writes: vae_cat/
    run_step(search_categorical_vae, cfg, experiment, args.dry_run)   # grid search of its settings, phase by phase
    run_step(train_categorical_vae, cfg, experiment, args.dry_run)    # final training, several seeds; the best run is used from here on
    run_step(check_categorical_vae, cfg, experiment, args.dry_run)    # check: decode the latents back to a table

    # ---- 3. Continuous VAE: the same for the continuous columns (a mixture-of-Gaussians decoder)
    #      config: vae.continuous_*    writes: vae_continue/
    run_step(search_continuous_vae, cfg, experiment, args.dry_run)
    run_step(train_continuous_vae, cfg, experiment, args.dry_run)
    run_step(check_continuous_vae, cfg, experiment, args.dry_run)

    # ---- 4. Fusion: a cross-attention lets each latent space be enriched by the other.
    #      A baseline without fusion (the two latent spaces side by side) is built and checked too.
    #      config: fusion, decoding.seed    writes: joint_latents/, joint_latents_nocross/
    run_step(copy_latents, cfg, experiment, args.dry_run)         # the two latent spaces, input of the fusion training
    run_step(train_fusion, cfg, experiment, args.dry_run)         # trains the cross-attention
    run_step(encode_baseline, cfg, experiment, args.dry_run)      # baseline: joint latents without fusion
    run_step(check_baseline, cfg, experiment, args.dry_run)       # check: decode the baseline back to a table
    run_step(encode_with_fusion, cfg, experiment, args.dry_run)   # joint latents with the trained fusion (used by the diffusion)
    run_step(check_fusion, cfg, experiment, args.dry_run)         # check: decode them back to a table

    # ---- 5. Conditional diffusion: learns the distribution of the joint latents, conditioned on
    #      columns such as sex and arm, then generates new latents, decoded into synthetic patients.
    #      config: conditioning, diffusion, decoding    writes: diffusion/
    run_step(prepare_conditions, cfg, experiment, args.dry_run)   # the conditioning columns, row-aligned with the latents
    run_step(search_diffusion, cfg, experiment, args.dry_run)     # search of the training settings, scored on decoded data
    run_step(run_diffusion, cfg, experiment, args.dry_run)        # final training with the best settings, then generation
    run_step(decode_synthetic, cfg, experiment, args.dry_run)     # generated latents -> synthetic table (encoded and readable)

    # ---- 6. Evaluation: how close the synthetic data is to the real data, and how private it is
    #      config: tails, privacy, report
    #      writes: diffusion/fidelity_scores.json, stage_scores.json, tail_scores.json, tail_report.html,
    #              latent_scores.json, privacy_scores.json, report.html
    run_step(evaluate_fidelity, cfg, experiment, args.dry_run)    # marginal, structural and global fidelity scores
    run_step(evaluate_stages, cfg, experiment, args.dry_run)      # the same scores for the table of every stage
    run_step(evaluate_tails, cfg, experiment, args.dry_run)       # extreme values of every stage, against the unclipped real data
    run_step(evaluate_latents, cfg, experiment, args.dry_run)     # active and dead latent dimensions of each VAE
    run_step(evaluate_privacy, cfg, experiment, args.dry_run)     # exact matches, DCR/NNDR against a held-out baseline, membership attack
    run_step(write_report, cfg, experiment, args.dry_run)         # HTML report: fidelity and privacy, distributions, correlations, global scores

    print("\nDry run: nothing was executed, no folder was created." if args.dry_run
          else f"\nDone: {experiment.root}/")


if __name__ == "__main__":
    main()
