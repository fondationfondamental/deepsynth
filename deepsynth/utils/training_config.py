"""deepsynth/utils/training_config.py

The keys of the fixed training settings of each VAE (TRAINING_KEYS), checked by deepsynth/config.py.

The two searches and the two final trainings (deepsynth/vae_cat, deepsynth/vae_continue)
read them from the run config (vae.categorical_training or vae.continuous_training).
Each step uses the keys it needs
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
    "continuous": _COMMON + ("gmm_components", "mean_anchor_weight", "gumbel_tau",
                             "quantile_loss_weight", "quantile_tail_share", "quantile_tail_boost"),
}

# vae.categorical_training.beta_error_sign: the error the β controller of the categorical VAE acts on
# (deepsynth/vae_cat/model.py, update_beta). kld_minus_target raises β when the KL is above its target, as the
# continuous VAE does; target_minus_kld is the opposite sign, the categorical VAE's behaviour before this setting.
BETA_ERROR_SIGNS = ("target_minus_kld", "kld_minus_target")

# vae.continuous_training.missing_head_input: what the head that predicts the missing cells of the continuous VAE
# reads (deepsynth/vae_continue/model.py). latent_and_pattern: the decoder state, built from the latent and the real
# pattern of missing cells, so the head can copy the pattern (the behaviour before this setting). latent: the latent
# only; the decoding then draws the missing cells first and decodes the values with that pattern.
MISSING_HEAD_INPUTS = ("latent_and_pattern", "latent")

# vae.continuous_training.reconstruction_average: how the likelihood term of the continuous VAE averages its cells
# (deepsynth/vae_continue/model.py, vae_loss). cells: one average over all observed cells, so a column with few
# observed cells weighs little (the behaviour before this setting). columns: each column averaged over its own
# observed cells, then the columns averaged, so every column weighs the same.
RECONSTRUCTION_AVERAGES = ("cells", "columns")

# vae.categorical_training.ordinal_expected_level: the number given to an ordinal column where decoded columns are
# compared through correlations (the categorical VAE's correlation loss and the fusion; deepsynth/utils/ordinal_level.py).
# sigmoid_sum: the sum of the sigmoids of the head's scores, which does not follow the level (the behaviour before this
# setting). softmax: the expected level, sum of level x probability over the real levels.
ORDINAL_EXPECTED_LEVELS = ("sigmoid_sum", "softmax")
