"""deepsynth/utils/training_config.py

Reads the fixed training settings of a VAE, as given by the pipeline.

The two searches and the two final trainings (deepsynth/vae_cat, deepsynth/vae_continue)
get one JSON object from the run config (vae.categorical_training or
vae.continuous_training) with --training. Each script uses the keys it needs
(the searches use search_runs, the final trainings use final_runs, both use
first_seed). Nothing is built into the code: every value comes from the config.
"""

import json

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


def parse_training(text, parser, kind):
    """Parse the --training JSON: exactly the keys of this VAE, each a single number."""
    keys = TRAINING_KEYS[kind]
    try:
        training = json.loads(text)
    except json.JSONDecodeError as e:
        parser.error(f"--training is not valid JSON: {e}")
    if not isinstance(training, dict) or set(training) != set(keys):
        parser.error(f"--training must have exactly the keys {list(keys)}")
    for key, value in training.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            parser.error(f"--training: '{key}' must be a single number")
    return training
