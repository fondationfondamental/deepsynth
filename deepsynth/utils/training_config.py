"""deepsynth/utils/training_config.py

Reads the fixed training settings of a VAE, as given by the pipeline.

The two searches and the two final trainings (deepsynth/vae_cat, deepsynth/vae_continue)
get one JSON object from the run config (vae.categorical_training or
vae.continuous_training) (the training argument). Each step uses the keys it needs
(the searches use search_runs, the final trainings use final_runs, both use
first_seed). Nothing is built into the code: every value comes from the config.
"""


_COMMON = (
    "learning_rate", "weight_decay", "grad_clip",
    "val_ratio", "patience",
    "beta_init", "beta_min", "beta_valid_min",
    "mask_weight", "ssim_mask_threshold", "ssim_alpha", "ssim_min_batch",
    "search_runs", "final_runs", "first_seed",
)

TRAINING_KEYS = {
    "categorical": _COMMON,
    "continuous": _COMMON + ("gmm_components", "mean_anchor_weight", "gumbel_tau"),
}
