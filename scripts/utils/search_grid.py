"""scripts/utils/search_grid.py

Reads the settings of a phased hyper-parameter search, as given by the pipeline.

The three phased searches (scripts/vae_cat, scripts/vae_continue and the diffusion
search scripts/diffusion/phased_diffusion_search.py) get two JSON objects from the run config:
  --search_grid      candidate values per setting (lists): several = searched,
                     one = fixed
  --search_fallback  one value per setting: used for the phases that are skipped
                     (--phases), and in phase 1 for the settings no earlier
                     phase has chosen yet
Nothing is built into the code: every value of the search comes from the config.
"""

import json

# Settings searched by the four phases, for each VAE. The continuous VAE has no
# embedding layer (it has no categorical inputs), so it has no emb_dim.
SEARCH_KEYS = {
    "categorical": (
        "z_dim", "target_kld",                              # phase 1
        "beta_max", "Kp", "Ki", "corr_ssim_weight",         # phase 2
        "emb_dim", "batch_size", "epochs",                  # phase 3
        "hidden_dim",                                       # phase 4
    ),
    "continuous": (
        "z_dim", "target_kld",                              # phase 1
        "beta_max", "Kp", "Ki", "corr_ssim_weight",         # phase 2
        "batch_size", "epochs",                             # phase 3
        "hidden_dim",                                       # phase 4
    ),
    "diffusion": (
        "steps", "num_timesteps",                           # phase 1
        "lr", "scheduler",                                  # phase 3
    ),
}


def parse_search_grid(text, parser, keys):
    """Parse the --search_grid JSON and check it has exactly `keys`, each a non-empty list."""
    try:
        grid = json.loads(text)
    except json.JSONDecodeError as e:
        parser.error(f"--search_grid is not valid JSON: {e}")
    if not isinstance(grid, dict) or set(grid) != set(keys):
        parser.error(f"--search_grid must have exactly the keys {list(keys)}")
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            parser.error(f"--search_grid: '{key}' must be a non-empty list")
    return grid


def parse_search_fallback(text, parser, keys, allow_text=False):
    """Parse the --search_fallback JSON: exactly `keys`, each a single number
    (or a single text such as a scheduler name when allow_text is True)."""
    try:
        fallback = json.loads(text)
    except json.JSONDecodeError as e:
        parser.error(f"--search_fallback is not valid JSON: {e}")
    if not isinstance(fallback, dict) or set(fallback) != set(keys):
        parser.error(f"--search_fallback must have exactly the keys {list(keys)}")
    for key, value in fallback.items():
        ok = isinstance(value, (int, float, str)) if allow_text else isinstance(value, (int, float))
        if isinstance(value, bool) or not ok:
            parser.error(f"--search_fallback: '{key}' must be a single {'value' if allow_text else 'number'}")
    return fallback
