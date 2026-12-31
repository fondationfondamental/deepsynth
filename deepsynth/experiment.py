"""deepsynth/experiment.py

Every file of one experiment, by name, inside experiments/<date>_<run-name>/.

The paths are text relative to the repository root, built exactly as the steps always received
them (several steps write them into their output files).

    Experiment.new(name)          a new experiment folder name (nothing is created)
    Experiment(root)              an existing experiment folder
    run_from_command_line(step)   run one step alone, from the command line
"""

import argparse
import datetime
from pathlib import Path
from typing import Callable

EXPERIMENTS = Path("experiments")   # every experiment gets a folder in here


class Experiment:
    """The files of one experiment: experiment.dataset_csv, experiment.vae_cat_metrics, ..."""

    def __init__(self, root: str | Path) -> None:
        """Name every file of the experiment.

        Args:
            root (str | Path): The experiment folder, e.g. experiments/2026-10-22_schizo-engin.
        """
        self.root = Path(root)
        p = lambda *parts: str(self.root.joinpath(*parts))   # noqa: E731

        # copy of the types file of the input (input.types_file), next to config.yaml
        self.types_yaml = p("types.yaml")
        # processed data
        self.dataset_csv = p("processed", "dataset.csv")
        self.metadata_json = p("processed", "metadata.json")
        self.quantile_transformers = p("processed", "quantile_transformers.pkl")
        self.normal_scores_json = p("processed", "normal_scores.json")   # the normal score of each column, and why
        # decoding.derived_columns (TEMPORARY): the real totals and items, as numbers
        self.derived_totals_real_csv = p("processed", "derived_totals_real.csv")
        # categorical/ordinal VAE
        self.vae_cat_search_results = p("vae_cat", "phased_search_results.csv")
        self.vae_cat_best_config = p("vae_cat", "best_vae_config.json")
        self.vae_cat_metrics = p("vae_cat", "run_metrics.csv")
        self.vae_cat_models = p("vae_cat", "trained_model")
        self.vae_cat_train_config = p("vae_cat", "trained_model", "train_config.json")
        self.vae_cat_reconstructed = p("vae_cat", "reconstructed_cat.csv")
        # continuous VAE
        self.vae_cont_search_results = p("vae_continue", "phased_search_results.csv")
        self.vae_cont_best_config = p("vae_continue", "best_vae_config.json")
        self.vae_cont_metrics = p("vae_continue", "run_metrics.csv")
        self.vae_cont_models = p("vae_continue", "trained_model")
        self.vae_cont_train_config = p("vae_continue", "trained_model", "train_config.json")
        self.vae_cont_reconstructed = p("vae_continue", "reconstructed_cont.csv")
        # joint latents with the cross-attention fusion
        self.joint_dir = p("joint_latents")
        self.joint_latents_cat = p("joint_latents", "latents_cat.npy")
        self.joint_latents_cont = p("joint_latents", "latents_cont.npy")
        self.joint_latents = p("joint_latents", "latents_joint.npy")
        self.joint_config = p("joint_latents", "joint_config.json")
        self.fusion_checkpoint = p("joint_latents", "fusion_checkpoint.pth")
        self.joint_reconstructed = p("joint_latents", "reconstructed_joint.csv")
        # baseline without fusion
        self.baseline_dir = p("joint_latents_nocross")
        self.baseline_latents = p("joint_latents_nocross", "latents_joint.npy")
        self.baseline_config = p("joint_latents_nocross", "joint_config.json")
        self.baseline_reconstructed = p("joint_latents_nocross", "reconstructed_nocross.csv")
        # diffusion and synthetic data
        self.diffusion_dir = p("diffusion")
        self.cond_npy = p("diffusion", "cond.npy")
        self.cond_cardinalities = p("diffusion", "cond_cardinalities.json")
        self.diffusion_search_dir = p("diffusion", "search")
        self.diffusion_best = p("diffusion", "search", "best_phase.json")
        self.diffusion_run_dir = p("diffusion", "run")
        self.generated_latents = p("diffusion", "run", "X_num_train.npy")
        self.synthetic_csv = p("diffusion", "synthetic_data_full.csv")
        self.synthetic_decoded_csv = p("diffusion", "synthetic_data_decoded.csv")
        # decoding.derived_columns (TEMPORARY): the totals computed from the decoded items, and the items, as numbers
        self.derived_totals_synthetic_csv = p("diffusion", "derived_totals_synthetic.csv")
        self.report_html = p("diffusion", "report.html")
        # the scores of the evaluation steps, shown by the report
        self.fidelity_scores = p("diffusion", "fidelity_scores.json")
        self.privacy_scores = p("diffusion", "privacy_scores.json")
        self.stage_scores = p("diffusion", "stage_scores.json")
        self.latent_scores = p("diffusion", "latent_scores.json")
        self.tail_scores = p("diffusion", "tail_scores.json")
        self.tail_report_html = p("diffusion", "tail_report.html")   # the tail section of the report, alone
        # diagnostics run by hand, outside the pipeline (deepsynth/analysis/)
        self.diagnostics_dir = p("diagnostics")
        self.latent_pca_json = p("diagnostics", "latent_pca.json")
        self.latent_pca_png = p("diagnostics", "latent_pca.png")
        self.bound_counts_json = p("diagnostics", "bound_counts.json")
        self.bound_counts_html = p("diagnostics", "bound_counts.html")

    @classmethod
    def new(cls, name: str) -> "Experiment":
        """A new experiment folder: experiments/<date>_<name>, with _2, _3... if it exists.

        Args:
            name (str): run.name of the config.

        Returns:
            Experiment: The experiment (its folder is not created yet, see create()).
        """
        base = f"{datetime.date.today().isoformat()}_{name}"
        root, n = EXPERIMENTS / base, 2
        while root.exists():
            root, n = EXPERIMENTS / f"{base}_{n}", n + 1
        return cls(root)

    def create(self) -> None:
        """Create the experiment folder and its sub-folders."""
        for sub in ("logs", "processed", "vae_cat/trained_model", "vae_continue/trained_model",
                    "joint_latents", "joint_latents_nocross", "diffusion/search", "diffusion/run"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def log(self, step: Callable) -> str:
        """The log file of a step, e.g. logs/train_categorical_vae.log.

        Args:
            step (Callable): The step function.

        Returns:
            str: The path of its log file.
        """
        return str(self.root / "logs" / f"{step.__name__}.log")

    def vaes(self) -> dict[str, str]:
        """The four files that locate both trained VAEs (several steps need them).

        Returns:
            dict[str, str]: vae_cat_metrics, vae_cont_metrics, vae_cat_model_dir, vae_cont_model_dir.
        """
        return dict(vae_cat_metrics=self.vae_cat_metrics, vae_cont_metrics=self.vae_cont_metrics,
                    vae_cat_model_dir=self.vae_cat_models, vae_cont_model_dir=self.vae_cont_models)


def run_from_command_line(*steps: Callable) -> None:
    """Run one step alone, on an existing experiment folder.

        python -m deepsynth.vae_cat.train --config my_run.config.yaml --experiment experiments/<folder>
        python -m deepsynth.fusion.encode encode_baseline --config ... --experiment ...   (several steps)

    Args:
        *steps (Callable): The step functions of the module (if several, the command line chooses one).
    """
    from deepsynth.config import load_config

    parser = argparse.ArgumentParser(description=steps[0].__doc__.splitlines()[0] if len(steps) == 1 else None)
    if len(steps) > 1:
        parser.add_argument("step", choices=[s.__name__ for s in steps])
    parser.add_argument("--config", required=True, help="YAML run config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    parser.add_argument("--experiment", required=True,
                        help="the experiment folder, e.g. experiments/2026-10-22_schizo-engin")
    args = parser.parse_args()
    step = steps[0] if len(steps) == 1 else next(s for s in steps if s.__name__ == args.step)
    step(load_config(args.config, args.set), Experiment(args.experiment))
