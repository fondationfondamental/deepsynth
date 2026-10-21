"""scripts/pipeline/stages.py

The pipeline itself: the ordered list of stages. Each stage is a name, a script
and its arguments, all built from the config and the experiment folder. Nothing
dataset-specific is written here: change a setting in the config, not in this file.

Layout of one experiment folder (everything a run produces lives in it):

    experiments/<date>_<run-name>/
        config.yaml          the settings used (written by the runner)
        logs/                one log per stage
        processed/           processed dataset, legend and quantile transformers
        vae_cat/  vae_continue/  joint_latents/  joint_latents_nocross/  diffusion/
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

from scripts.pipeline.config import Config

Arg = str | int | float   # a command-line value (all are turned into text at the end of build_stages)


class Stage(NamedTuple):
    """One step of the pipeline: a script run with its arguments."""
    name: str          # stage name, also the log file name (logs/<name>.log)
    purpose: str       # one line shown in --dry-run
    script: str        # path of the script, from the repository root
    args: list[str]    # command-line arguments of the script

# Folders created up front in every experiment folder.
RUN_SUBDIRS = [
    "logs",
    "processed",
    "vae_cat/trained_model",
    "vae_continue/trained_model",
    "joint_latents",
    "joint_latents_nocross",
    "diffusion/search",
    "diffusion/run",
]


def _preprocess_args(cfg: Config) -> list[Arg]:
    """Arguments of scripts/preprocessing/build_dataset.py that come from the config."""
    inp, pre, qt = cfg.input, cfg.preprocessing, cfg.preprocessing.quantile_transformer
    args = ["--mode", inp.mode, "--patient_id_prefix", inp.patient_id_prefix, "--patient_id_name", inp.patient_id_name]
    if inp.mode == "single":
        args += ["--input_csv", inp.csv]
    else:
        args += ["--data_dir", inp.dir]
        if inp.visit is None:
            args += ["--no_visit_filter"]
        else:
            args += ["--visit_table", inp.visit.table, "--visit_column", inp.visit.column,
                     "--visit_value", inp.visit.value, "--visit_key_prefix", inp.visit.key_prefix,
                     "--visit_key_name", inp.visit.key_name]
    args += ["--max_missing", pre.max_missing, "--max_dominance", pre.max_dominance,
             "--clip_lower", pre.clip_percentiles[0], "--clip_upper", pre.clip_percentiles[1],
             "--qt_n_quantiles", qt.n_quantiles, "--qt_seed", qt.seed]
    return args


def _numbers(block: SimpleNamespace) -> dict[str, int | float]:
    """A config block as a dict of numbers (PyYAML reads '1e-3' as text: turn it into a number)."""
    return {k: float(v) if isinstance(v, str) else v for k, v in vars(block).items()}


def _search_args(search: SimpleNamespace, fallback: SimpleNamespace) -> list[str]:
    """--search_grid / --search_fallback (JSON) of a VAE search, from its two config blocks."""
    return ["--search_grid", json.dumps(vars(search)), "--search_fallback", json.dumps(_numbers(fallback))]


def _diffusion_search_args(search: SimpleNamespace, fallback: SimpleNamespace) -> list[str]:
    """--search_grid / --search_fallback (JSON) of the diffusion search, from its two config blocks."""
    start = {"steps": int(fallback.steps), "num_timesteps": int(fallback.num_timesteps),
             "lr": float(fallback.lr), "scheduler": fallback.scheduler}   # lr may be read as text ('2e-5')
    return ["--search_grid", json.dumps(vars(search)), "--search_fallback", json.dumps(start)]


def _diffusion_recipe_args(diff: SimpleNamespace) -> list[Arg]:
    """The diffusion training and sampling settings. The search and the final run get the same ones."""
    return [
        "--batch_size", diff.batch_size, "--weight_decay", diff.weight_decay,
        "--gaussian_loss_type", diff.gaussian_loss_type,
        "--gaussian_parametrization", diff.gaussian_parametrization,
        *(["--use_min_snr"] if diff.use_min_snr else []), "--snr_gamma", diff.snr_gamma,
        "--correlation_weight", diff.correlation_weight,
        "--cfg_scale", diff.cfg_scale, "--p_uncond", diff.p_uncond,
        "--hidden_layers", *diff.hidden_layers, "--dropout", diff.dropout,
        "--seed", diff.seed,
        "--sample_batch_size", diff.sample_batch_size,
        "--clip_low", diff.clip_low, "--clip_high", diff.clip_high,
        "--val_fraction", diff.val_fraction, "--test_fraction", diff.test_fraction,
    ]


def _score_args(score: SimpleNamespace) -> list[str]:
    """--score (JSON): the settings of the VAE score, from its config block."""
    return ["--score", json.dumps(_numbers(score))]


def _training_args(training: SimpleNamespace) -> list[str]:
    """--training (JSON): the fixed training settings of a VAE, from its config block."""
    return ["--training", json.dumps(_numbers(training))]


def build_stages(cfg: Config, exp_dir: str | Path) -> list[Stage]:
    """Return the ordered list of stages of one run, as Stage(name, purpose, script, [str, ...])."""
    exp = Path(exp_dir)

    def P(*parts: str) -> str:
        """Path of a file or folder inside the experiment folder."""
        return str(exp.joinpath(*parts))

    # processed dataset
    data_csv = P("processed", "dataset.csv")
    data_meta = P("processed", "metadata.json")
    data_qt = P("processed", "quantile_transformers.pkl")

    # trained VAEs: every stage picks the same run itself from the metrics CSVs
    # (scripts/utils/vae_runs.py: lowest score among the runs whose beta converged)
    cat_metrics = P("vae_cat", "run_metrics.csv")
    cont_metrics = P("vae_continue", "run_metrics.csv")
    cat_model_dir = P("vae_cat", "trained_model")
    cont_model_dir = P("vae_continue", "trained_model")

    # joint latents and conditioning
    cond_npy = P("diffusion", "cond.npy")
    cond_card = P("diffusion", "cond_cardinalities.json")
    cond_cols = list(cfg.conditioning.columns)
    vae_phases = ",".join(cfg.vae.search_phases)
    diff, fus, dec = cfg.diffusion, cfg.fusion, cfg.decoding

    stages = [
        # ---- 0. Preprocessing
        Stage("prepare_processed", "raw data -> encoded numbers (processed/)", "scripts/preprocessing/build_dataset.py",
              _preprocess_args(cfg) + ["--output_csv", data_csv, "--output_meta", data_meta, "--output_qt", data_qt]),

        # ---- 1. VAE cat/ord
        Stage("vae_cat_search", "search the settings of the categorical VAE", "scripts/vae_cat/phased_search.py", [
            "--processed_csv", data_csv,
            "--phases", vae_phases,
            "--results_csv", P("vae_cat", "phased_search_results.csv"),
            "--best_config", P("vae_cat", "best_vae_config.json"),
            *_search_args(cfg.vae.categorical_search, cfg.vae.categorical_fallback),
            *_training_args(cfg.vae.categorical_training),
            *_score_args(cfg.vae.categorical_score)]),
        Stage("vae_cat_train", "train the categorical VAE (several seeds)", "scripts/vae_cat/run_training.py", [
            "--processed_csv", data_csv,
            "--best_config", P("vae_cat", "best_vae_config.json"),
            "--results_csv", cat_metrics,
            "--output_dir", cat_model_dir,
            "--cond_cols", *cond_cols,
            "--aux_weight", cfg.conditioning.aux_weight,
            *_training_args(cfg.vae.categorical_training),
            *_score_args(cfg.vae.categorical_score)]),
        Stage("vae_cat_decode", "check that the categorical VAE can rebuild the data", "scripts/vae_cat/decode_latents_VAE.py", [
            "--metrics_csv", cat_metrics,
            "--processed", data_csv,
            "--output", P("vae_cat", "reconstructed_cat.csv"),
            "--model_dir", cat_model_dir,
            "--train_config", P("vae_cat", "trained_model", "train_config.json"),
            "--seed", dec.seed]),

        # ---- 2. VAE continue
        Stage("vae_continue_search", "search the settings of the continuous VAE", "scripts/vae_continue/phased_search.py", [
            "--processed_csv", data_csv,
            "--phases", vae_phases,
            "--results_csv", P("vae_continue", "phased_search_results.csv"),
            "--best_config", P("vae_continue", "best_vae_config.json"),
            *_search_args(cfg.vae.continuous_search, cfg.vae.continuous_fallback),
            *_training_args(cfg.vae.continuous_training),
            *_score_args(cfg.vae.continuous_score)]),
        Stage("vae_continue_train", "train the continuous VAE (several seeds)", "scripts/vae_continue/run_training.py", [
            "--processed_csv", data_csv,
            "--best_config", P("vae_continue", "best_vae_config.json"),
            "--results_csv", cont_metrics,
            "--output_dir", cont_model_dir,
            *_training_args(cfg.vae.continuous_training),
            *_score_args(cfg.vae.continuous_score)]),
        Stage("vae_continue_decode", "check that the continuous VAE can rebuild the data", "scripts/vae_continue/decode_latents_VAE.py", [
            "--metrics_csv", cont_metrics,
            "--processed", data_csv,
            "--output", P("vae_continue", "reconstructed_cont.csv"),
            "--model_dir", cont_model_dir,
            "--seed", dec.seed]),

        # ---- 3. Joint latents / fusion
        Stage("copy_latents", "extract both latent spaces", "scripts/joint_pipeline/encode_joint_latents.py", [
            "--data_csv", data_csv,
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--vae_cat_model_dir", cat_model_dir,
            "--vae_cont_model_dir", cont_model_dir,
            "--out_dir", P("joint_latents"),
            "--no_cross_attention"]),
        Stage("train_fusion", "train the cross-attention fusion", "scripts/joint_pipeline/train_fusion.py", [
            "--cat_latents", P("joint_latents", "latents_cat.npy"),
            "--cont_latents", P("joint_latents", "latents_cont.npy"),
            "--output_dir", P("joint_latents"),
            "--hidden_dim", fus.hidden_dim,
            "--nhead", fus.nhead,
            "--token_dim", fus.token_dim,
            "--max_tokens", fus.max_tokens,
            "--dropout", fus.dropout,
            "--epochs", fus.epochs,
            "--batch_size", fus.batch_size,
            "--lr", fus.lr,
            "--lr_final_ratio", fus.lr_final_ratio,
            "--grad_clip", fus.grad_clip,
            "--loss_recon_weight", fus.loss_recon_weight,
            "--seed", fus.seed,
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--vae_cat_model_dir", cat_model_dir,
            "--vae_cont_model_dir", cont_model_dir,
            "--processed_csv", data_csv,
            "--vae_cat_train_config", P("vae_cat", "trained_model", "train_config.json"),
            "--vae_cont_train_config", P("vae_continue", "trained_model", "train_config.json")]),

        # ---- 3b. No-cross-attention baseline (encode + reconstruct)
        Stage("encode_nocross", "baseline: join the latents without fusion", "scripts/joint_pipeline/encode_joint_latents.py", [
            "--data_csv", data_csv,
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--vae_cat_model_dir", cat_model_dir,
            "--vae_cont_model_dir", cont_model_dir,
            "--out_dir", P("joint_latents_nocross"),
            "--no_cross_attention"]),
        Stage("reconstruct_nocross", "check the baseline: decode it back", "scripts/joint_pipeline/decode_joint_latents.py", [
            "--latents_joint_path", P("joint_latents_nocross", "latents_joint.npy"),
            "--joint_config_path", P("joint_latents_nocross", "joint_config.json"),
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--out_csv", P("joint_latents_nocross", "reconstructed_nocross.csv"),
            "--processed_csv", data_csv,
            "--quantile_transformers_pkl", data_qt,
            "--cat_model_dir", cat_model_dir,
            "--cont_model_dir", cont_model_dir,
            "--seed", dec.seed]),

        # ---- 3c. With fusion (cross-attention)
        Stage("encode_joint_latents", "join the latents with the trained fusion", "scripts/joint_pipeline/encode_joint_latents.py", [
            "--data_csv", data_csv,
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--vae_cat_model_dir", cat_model_dir,
            "--vae_cont_model_dir", cont_model_dir,
            "--out_dir", P("joint_latents"),
            "--use_cross_attention",
            "--fusion_checkpoint", P("joint_latents", "fusion_checkpoint.pth")]),
        Stage("reconstruct_joint_latents", "check the fused latents: decode them back", "scripts/joint_pipeline/decode_joint_latents.py", [
            "--latents_joint_path", P("joint_latents", "latents_joint.npy"),
            "--joint_config_path", P("joint_latents", "joint_config.json"),
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--out_csv", P("joint_latents", "reconstructed_joint.csv"),
            "--processed_csv", data_csv,
            "--cat_model_dir", cat_model_dir,
            "--cont_model_dir", cont_model_dir,
            "--seed", dec.seed]),

        # ---- 4. Diffusion
        Stage("prepare_conditions", "extract the conditioning columns", "scripts/diffusion/prepare_conditions_fixed.py", [
            "--processed_csv", data_csv,
            "--out_npy", cond_npy,
            "--cond_cols", *cond_cols]),
        Stage("diffusion_search", "search the diffusion training settings", "scripts/diffusion/phased_diffusion_search.py", [
            "--latent_npy", P("joint_latents", "latents_joint.npy"),
            "--parent_root", P("diffusion", "search"),
            "--phases", ",".join(diff.search_phases),
            *_diffusion_search_args(diff.search, diff.fallback),
            "--processed_csv", data_csv,
            "--cond_npy", cond_npy,
            "--cond_cardinalities_json", cond_card,
            *_diffusion_recipe_args(diff),
            # candidates are scored on the decoded synthetic data, decoded like the final run decodes it
            "--joint_config_path", P("joint_latents", "joint_config.json"),
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--vae_cat_model_dir", cat_model_dir,
            "--vae_cont_model_dir", cont_model_dir,
            *(["--sample_cats"] if dec.sample_cats else []),
            *(["--sample_ords"] if dec.sample_ords else []),
            "--cat_temp", dec.cat_temp,
            "--ord_temp", dec.ord_temp,
            "--decode_seed", dec.seed,
            "--score_latent_weight", diff.score_latent_weight,
            *(["--num_samples", diff.num_samples] if diff.num_samples != "real" else [])]),
        Stage("diffusion_run", "train the diffusion model, generate "
              + ("as many synthetic patients as real ones" if diff.num_samples == "real"
                 else f"{diff.num_samples} synthetic patients"), "scripts/diffusion/run_diffusion.py", [
            "--latent_npy", P("joint_latents", "latents_joint.npy"),
            "--best_diffusion_json", P("diffusion", "search", "best_phase.json"),
            "--parent_dir", P("diffusion", "run"),
            "--num_samples", diff.num_samples,
            *_diffusion_recipe_args(diff),
            "--cond_npy", cond_npy,
            "--cond_cardinalities_json", cond_card]),
        Stage("decode_joint_latents", "generated latents -> synthetic table", "scripts/joint_pipeline/decode_joint_latents.py", [
            "--processed_csv", data_csv,
            "--latents_joint_path", P("diffusion", "run", "X_num_train.npy"),
            "--joint_config_path", P("joint_latents", "joint_config.json"),
            "--vae_cat_metrics", cat_metrics,
            "--vae_cont_metrics", cont_metrics,
            "--out_csv", P("diffusion", "synthetic_data_full.csv"),
            *(["--sample_cats"] if dec.sample_cats else []),
            *(["--sample_ords"] if dec.sample_ords else []),
            "--cat_temp", dec.cat_temp,
            "--ord_temp", dec.ord_temp,
            "--decoded_out_csv", P("diffusion", "synthetic_data_decoded.csv"),
            "--cat_model_dir", cat_model_dir,
            "--cont_model_dir", cont_model_dir,
            "--quantile_transformers_pkl", data_qt,
            "--metadata", data_meta,
            "--seed", dec.seed]),

        # ---- 5. Evaluation
        Stage("evaluate_synthetic", "compare the synthetic data with the real data", "scripts/eval/fidelity_eval.py", [
            "--real", data_csv,
            "--synthetic", P("diffusion", "synthetic_data_full.csv"),
            "--out_dir", P("diffusion")]),
        Stage("report_synthetic", "HTML report: distributions and correlations, real vs synthetic", "scripts/analysis/generate_report.py", [
            "--real", data_csv,
            "--synthetic", P("diffusion", "synthetic_data_full.csv"),
            "--output", P("diffusion", "report.html"),
            "--patient_id_name", cfg.input.patient_id_name,
            "--corr_threshold", cfg.report.corr_threshold,
            "--threshold_mode", cfg.report.threshold_mode,
            "--corr_method", cfg.report.corr_method,
            "--max_pairs", cfg.report.max_pairs,
            "--accuracy_bins", cfg.report.accuracy_bins,
            "--accuracy_max_pairs", cfg.report.accuracy_max_pairs,
            "--accuracy_max_triples", cfg.report.accuracy_max_triples,
            "--discriminator_folds", cfg.report.discriminator_folds,
            "--match_decimals", cfg.report.match_decimals,
            "--seed", cfg.report.seed]),
    ]
    return [Stage(s.name, s.purpose, s.script, [str(a) for a in s.args]) for s in stages]
