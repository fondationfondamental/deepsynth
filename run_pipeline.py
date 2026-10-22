"""Run the DeepSynth pipeline.

    python run_pipeline.py --config my_run.config.yaml
    python run_pipeline.py --config my_run.config.yaml --set fusion.epochs=100
    python run_pipeline.py --config my_run.config.yaml --dry-run     # check and show the steps, run nothing

Every step is a function fn(cfg, experiment): cfg is the validated config, experiment names every
file of the experiment folder. Each step runs in a fresh Python process (see deepsynth/utils/process.py).
"""

import argparse
import sys

from deepsynth.config import load_config, save_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.check_input import check_input
from deepsynth.utils.process import run_in_fresh_process


def main() -> None:
    """Read the command line, check the config and the input, then run the 19 steps in order."""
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
    from deepsynth.report.generate import write_report

    pipeline = [
        build_dataset,                                                          # raw tables -> processed dataset
        search_categorical_vae, train_categorical_vae, check_categorical_vae,  # categorical/ordinal VAE
        search_continuous_vae, train_continuous_vae, check_continuous_vae,     # continuous VAE
        copy_latents, train_fusion,                                             # cross-attention fusion
        encode_baseline, check_baseline,                                        # baseline without fusion
        encode_with_fusion, check_fusion,                                       # joint latents with fusion
        prepare_conditions, search_diffusion, run_diffusion, decode_synthetic,  # conditional diffusion
        evaluate_fidelity, write_report,                                        # evaluation and report
    ]

    parser = argparse.ArgumentParser(description="Run the DeepSynth pipeline from a YAML config.")
    parser.add_argument("--config", required=True, help="YAML run config (see run.config.example.yaml)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a setting, e.g. --set fusion.epochs=100 (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="check the config and the input, run nothing")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)            # exits with every problem if the config is invalid
    errors, warnings = check_input(cfg)                  # the input files match the config
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        sys.exit("ERROR: the input files do not match the config:\n  - " + "\n  - ".join(errors))

    experiment = Experiment.new(cfg.run.name)            # experiments/<date>_<name>, _2, _3 if it exists
    if args.dry_run:
        print(f"Experiment folder: {experiment.root}/  (not created)")
        for i, step in enumerate(pipeline):
            print(f"{i:>2}  {step.__name__:<24} {step.__doc__.splitlines()[0]}")
        return

    experiment.create()
    save_config(cfg, experiment, sys.argv[1:])
    for i, step in enumerate(pipeline):
        print(f"[{i + 1}/{len(pipeline)}] {step.__name__}   (log: {experiment.log(i, step)})", flush=True)
        run_in_fresh_process(step, cfg, experiment, log_path=experiment.log(i, step))
    print(f"Done: {experiment.root}/")


if __name__ == "__main__":
    main()
