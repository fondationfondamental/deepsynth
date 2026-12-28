"""deepsynth/utils/search_grid.py

The settings of each phased hyper-parameter search (SEARCH_KEYS), checked by deepsynth/config.py.

The three phased searches (deepsynth/vae_cat, deepsynth/vae_continue and the diffusion
search deepsynth/diffusion/search.py) read two blocks of the run config:
  <kind>_search    candidate values per setting (lists): several = searched,
                   one = fixed
  <kind>_fallback  one value per setting: used for the phases that are skipped,
                   and in phase 1 for the settings no earlier phase has chosen yet
Nothing is built into the code: every value of the search comes from the config.
"""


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
