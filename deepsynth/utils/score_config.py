"""deepsynth/utils/score_config.py

The keys of the settings of the VAE score (SCORE_KEYS), checked by deepsynth/config.py.

The score grades a trained VAE (lower = better). It decides which candidate wins the
search and which of the final runs is the VAE used by every later stage. The two searches
and the two final trainings (deepsynth/vae_cat, deepsynth/vae_continue) read them
from the run config (vae.categorical_score or vae.continuous_score).
Nothing is built into the code: every value comes from the config.
"""


SCORE_KEYS = (
    "marginal_distance_weight",     # rebuilt answers vs real answers (JSD for categorical, Wasserstein for continuous)
    "association_weight",           # rebuilt correlations vs real correlations
    "val_loss_weight",              # reconstruction loss on held-out patients
    "kld_gap_weight",               # distance of the KL from its target
    "dead_dims_weight",             # share of latent numbers that carry nothing
    "latent_variance_weight",       # latent numbers that barely vary
    "latent_independence_weight",   # latent numbers that copy each other
    "dead_dim_threshold",           # a latent number with KL below this carries nothing
    "elbo_beta",                    # beta of the ELBO used in val_loss
)

# Settings only the continuous VAE score has (vae.continuous_score)
CONTINUOUS_SCORE_KEYS = (
    "decoded_values",               # values compared with the real ones: the mixture mean or one draw from it
    "tail_weight",                  # weight of the tail mass error (deepsynth/evaluation/tails.py); 0 = off
    "tail_levels",                  # tail levels of that error
)

# What the continuous score compares with the real values: "mean" = the mixture mean,
# "draw" = one value drawn from the mixture, as the final decoding does
DECODED_VALUES = ("mean", "draw")
