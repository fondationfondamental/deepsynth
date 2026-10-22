"""deepsynth/utils/score_config.py

Reads the settings of the VAE score, as given by the pipeline.

The score grades a trained VAE (lower = better). It decides which candidate wins the
search and which of the final runs is the VAE used by every later stage. The two searches
and the two final trainings (deepsynth/vae_cat, deepsynth/vae_continue) get one JSON object
from the run config (vae.categorical_score or vae.continuous_score), the score argument.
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
