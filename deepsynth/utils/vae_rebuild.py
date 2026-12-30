"""deepsynth/utils/vae_rebuild.py

Rebuild a trained VAE from its saved weights, and load the weights into it.

Why the layer sizes are read from the weights file
--------------------------------------------------
A checkpoint (.pth) holds the weights only: matrices of numbers. To use them, a stage
(decoding, fusion training) must first build an EMPTY network with exactly the same layer
sizes, then fill it with the saved numbers. The sizes are not taken from the run config,
for two reasons:
  - the config lists candidates (for example hidden_dim: [128, 256]) and the search picks
    one, so the config does not say which size was really trained;
  - the config can be edited after the training.
The weights file is what was actually trained, and every saved matrix keeps its own shape.
For example `fc_mu` turns hidden_dim numbers into z_dim numbers, so its saved matrix has
z_dim rows and hidden_dim columns: reading that shape gives back the sizes used in training.
It cannot disagree with the weights.

Only sizes that show up in a matrix shape can be read this way (z_dim, hidden_dim, emb_dim,
number of mixture components). Settings that leave no trace in a shape (dropout, ...) do not
matter when decoding.

Loading is strict: any weight that is missing, unexpected or of another shape stops the run.
Decoding with partly random weights would silently write wrong data.
"""

# Training-only layers of the categorical VAE: not needed to decode, so allowed to be absent
# from the rebuilt model.
_TRAINING_ONLY_PREFIX = "aux_heads."


def read_sizes(state, n_num=None):
    """Read the layer sizes of a VAE from its saved weights (state dict).

    Args:
        state (dict): The state dict loaded from a .pth checkpoint.
        n_num (int | None): Number of continuous columns. Only needed for the continuous
            VAE, to turn the width of its mixture head into a number of components.

    Returns:
        dict: keyword arguments for TabVAE(...):
            hidden_dim, z_dim                from `fc_mu.weight` (shape z_dim x hidden_dim);
            emb_dim                          if the VAE has an embedding table
                                             (categorical and/or ordinal columns);
            n_gmm_components                 if the VAE has a mixture head (continuous VAE);
            missing_head_input               "latent" if its missing-cell head reads the latent only
                                             (continuous VAE; absent otherwise, the model's default);
            min_component_std                the smallest width of a mixture component, if it was saved
                                             (continuous VAE trained with a minimum above 0).

    Raises:
        ValueError: if a size cannot be read from the weights.
    """
    if "fc_mu.weight" not in state:
        raise ValueError("Cannot read the VAE sizes: the checkpoint has no 'fc_mu.weight' layer.")
    z_dim, hidden_dim = (int(n) for n in state["fc_mu.weight"].shape)
    sizes = {"hidden_dim": hidden_dim, "z_dim": z_dim}

    # embedding table: one row per answer, emb_dim columns
    emb_key = next((k for k in ("embs.0.weight", "ord_embs.0.weight") if k in state), None)
    if emb_key is not None:
        sizes["emb_dim"] = int(state[emb_key].shape[1])

    # mixture head: n_num columns x n_gmm_components rows
    if "dec_gmm_pi.2.weight" in state:
        if not n_num:
            raise ValueError("Cannot read the number of mixture components: the checkpoint has a "
                             "mixture head but the number of continuous columns is unknown (0).")
        sizes["n_gmm_components"] = int(state["dec_gmm_pi.2.weight"].shape[0]) // n_num

    # missing-cell head of the continuous VAE that reads the latent only (vae.continuous_training.missing_head_input);
    # a model saved before this setting has the head on the decoder state: the default, so nothing is added
    if "dec_mask_latent.0.weight" in state:
        sizes["missing_head_input"] = "latent"

    # smallest width of a mixture component of the continuous VAE (vae.continuous_training.min_component_std):
    # saved only when above 0, so a model saved without it (before the setting, or with 0) gets nothing added
    if "saved_min_component_std" in state:
        sizes["min_component_std"] = float(state["saved_min_component_std"])
    return sizes


def check_latent_width(latents, z_dim, checkpoint_path):
    """Stop if the latents do not have the width of the VAE they are decoded with.

    Each VAE run is a different network with its own latent space, so latents of one run
    must be decoded with the checkpoint of the same run.
    """
    if latents.shape[1] != z_dim:
        raise ValueError(
            f"The latents have {latents.shape[1]} columns but the VAE in {checkpoint_path} has "
            f"z_dim {z_dim}: these latents were not made by this VAE (wrong run?)."
        )


def load_state_dict_checked(model, state_dict):
    """Load a checkpoint into a rebuilt VAE and refuse anything that does not match.

    The only layers allowed to be absent from the rebuilt model are the training-only
    auxiliary heads of the categorical VAE (aux_heads.*). Any other missing layer, extra
    layer or shape difference means the VAE was rebuilt with the wrong architecture, and
    using partly random weights would be silently wrong, so it is an error.
    """
    model_dict = model.state_dict()
    unexpected = [k for k in state_dict if k not in model_dict and not k.startswith(_TRAINING_ONLY_PREFIX)]
    mismatched = [k for k in state_dict if k in model_dict and state_dict[k].shape != model_dict[k].shape]
    absent = [k for k in model_dict if k not in state_dict]
    if unexpected or mismatched or absent:
        raise ValueError(
            "The checkpoint does not match the rebuilt VAE "
            f"({len(unexpected)} unexpected, {len(mismatched)} different shape, {len(absent)} missing layers; "
            f"e.g. {(unexpected + mismatched + absent)[:3]}). The VAE was rebuilt with sizes that are not "
            "the ones it was trained with."
        )
    model.load_state_dict({k: v for k, v in state_dict.items() if k in model_dict})
