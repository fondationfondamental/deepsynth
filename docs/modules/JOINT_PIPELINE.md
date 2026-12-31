# Fusion of the two latent spaces: `deepsynth/fusion/`

The link between the two VAEs and the diffusion model. The latents of the categorical/ordinal VAE and of the
continuous VAE are normalised, **enriched with each other** by a cross-attention module (`LatentFusion`), then
concatenated into one joint latent per patient: the data the diffusion model learns. A baseline without the fusion
(the two latent spaces side by side) is built and checked too. After the diffusion, the generated joint latents are
split and decoded by the two VAEs back into a table.

## Files

```
deepsynth/fusion/
├── cross_attention.py   LatentFusion (the module and its loss), and the decoding used by its loss
├── train.py             the step train_fusion
├── encode.py            encode_joint_latents, and the steps copy_latents, encode_baseline, encode_with_fusion
└── decode.py            decode_joint_latents, and the steps check_baseline, check_fusion, decode_synthetic
```

The fusion module itself (tokens, attention, loss): [CROSS_ATTENTION.md](CROSS_ATTENTION.md).

## Steps, in order

```
copy_latents         ->  joint_latents/          the two VAEs' latents, normalised and concatenated (no fusion)
train_fusion         ->  joint_latents/          fusion_checkpoint.pth, fusion_config.json
encode_baseline      ->  joint_latents_nocross/  the joint latents without fusion (the baseline)
check_baseline       ->  joint_latents_nocross/reconstructed_nocross.csv
encode_with_fusion   ->  joint_latents/          the joint latents with the trained fusion (used by the diffusion)
check_fusion         ->  joint_latents/reconstructed_joint.csv
   [diffusion]
decode_synthetic     ->  diffusion/synthetic_data_full.csv, diffusion/synthetic_data_decoded.csv,
                         diffusion/derived_totals_synthetic.csv (only with decoding.derived_columns)
```

They run in the pipeline (`python run_pipeline.py --config my_run.config.yaml`), or alone on an existing
experiment folder. `train.py` has one step; `encode.py` and `decode.py` have three, so the step is named:

```bash
python -m deepsynth.fusion.train  --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.fusion.encode encode_baseline --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.fusion.decode decode_synthetic --config my_run.config.yaml --experiment experiments/<folder>
```

Settings: `fusion.*` (the module and its training) and `decoding.*` (the decoding of the synthetic data).

## Which VAE run

Every step uses the same run of each VAE: the lowest score among the runs whose β converged (`beta_ok`), read
from `vae_cat/run_metrics.csv` and `vae_continue/run_metrics.csv` (`deepsynth/utils/vae_runs.py`). Its latents
are always decoded with its own checkpoint.

## Encoding (`encode.py`, `encode_joint_latents`)

1. Take the latents of the chosen run of each VAE (copied as `latents_cat.npy` and `latents_cont.npy`).
2. Normalise each to mean 0 and std 1 per dimension. The means and stds are saved in `joint_config.json` (a
   dimension with std below 1e-8 keeps std 1).
3. With the fusion (`encode_with_fusion` only): rebuild `LatentFusion` with the sizes stored in its checkpoint
   (the step stops if one is missing) and apply it to the normalised latents. The enriched latents are not
   normalised again.
4. Concatenate the two blocks: `latents_joint.npy`, of width `z_dim_cat + z_dim_cont`.

`copy_latents` and `encode_baseline` do the same without step 3, in `joint_latents/` and
`joint_latents_nocross/`. `encode_with_fusion` then writes `joint_latents/` again: its `latents_joint.npy` and
`joint_config.json` replace those of `copy_latents`.

Files of a folder:

| File | Shape | Content |
|---|---|---|
| `latents_cat.npy` | (N, z_dim_cat) | the categorical/ordinal VAE's latents |
| `latents_cont.npy` | (N, z_dim_cont) | the continuous VAE's latents |
| `latents_joint.npy` | (N, z_dim_cat + z_dim_cont) | the joint latents (normalised; enriched in `joint_latents/`) |
| `joint_config.json` | | the sizes, the chosen runs, the normalisation statistics, the fusion settings |

## Training the fusion (`train.py`, step `train_fusion`)

1. Load the two latent arrays of `joint_latents/` and normalise them as in the encoding.
2. Load the two VAEs of the chosen runs, frozen (`deepsynth/utils/vae_rebuild.py`, strict loading).
3. Compute `C_real` once, from the raw latents (before the normalisation and without the fusion): decode all real
   latents with the frozen VAEs, then take the correlation between each categorical/ordinal column (rows) and each
   continuous column (columns).
   - The continuous decoder is given a pattern of missing cells, as set by
     `vae.continuous_training.missing_head_input`. With `latent`, it gets each patient's real pattern (the patients
     are real; it is the situation the decoder was trained in). With `latent_and_pattern` (as before the setting),
     it gets no pattern, read as "every cell missing".
   - An ordinal column becomes one number as set by `vae.categorical_training.ordinal_expected_level`:
     `sigmoid_sum` (as before the setting) or `softmax` (the expected level).
   - The fusion loss decodes its batches the same way: same pattern rule, same ordinal rule
     (`decode_cont_features` and `decode_cat_features` in `cross_attention.py`).
4. Train `LatentFusion` (seed `fusion.seed`, shuffled batches of `fusion.batch_size`): Adam with learning rate
   `fusion.lr`, cosine decay to `fusion.lr * fusion.lr_final_ratio` over `fusion.epochs` epochs, gradient norm
   clipped to `fusion.grad_clip`. The loss is in [CROSS_ATTENTION.md](CROSS_ATTENTION.md).
5. Keep the weights of the epoch with the lowest average training loss (there is no validation set), and save
   `fusion_checkpoint.pth` (the weights and every size needed to rebuild the module) and `fusion_config.json`.

| Setting | Role |
|---|---|
| `fusion.token_dim` | width of a token |
| `fusion.max_tokens` | most tokens per side: `n_tok = min(number of columns, max_tokens)` |
| `fusion.nhead` | attention heads (must divide `token_dim` and `hidden_dim`) |
| `fusion.hidden_dim` | width of the feed-forward layer after each attention |
| `fusion.dropout` | dropout in the attention and the feed-forward layer |
| `fusion.epochs`, `fusion.batch_size`, `fusion.lr`, `fusion.lr_final_ratio`, `fusion.grad_clip` | the training |
| `fusion.loss_recon_weight` | weight of the term that keeps the enriched latents close to the originals |
| `fusion.seed` | random seed of the training |

## Decoding (`decode.py`, `decode_joint_latents`)

1. Split the joint latents at `z_dim_cat` (read from `joint_config.json`).
2. Undo the normalisation of each block with the statistics of `joint_config.json`. The fusion is not undone: the
   VAEs decode the enriched latents, as in the fusion's training.
3. **Block rule (`decoding.block_std_max_ratio`, `shrink_block`).** If the std of a whole block, after this, is
   above this ratio times the mean of its training stds per dimension, the block is scaled down around its mean to
   that value. `null` turns it off.
4. Decode the categorical/ordinal block (`decode_categorical_latents`, `deepsynth/vae_cat/decode.py`) and the
   continuous block (`decode_continuous_latents`, `deepsynth/vae_continue/decode.py`), each in its own fresh
   process: both decoders reseed the global random generators, and the diffusion search, which runs with one torch
   thread, calls this decoding once per candidate (`deepsynth/utils/process.py`).
   **Continuous rule (`decoding.cont_std_max`, `shrink_latents`).** Before decoding, if the std of the continuous
   latents is above this number, every latent is divided by that std (scaled around 0). `null` turns it off.
   **Missing cells of the continuous block** (`vae.continuous_training.missing_head_input` of the trained VAE):
   - `latent`: decoded in the order of the training (`decode_with_predicted_pattern` in
     `deepsynth/vae_continue/model.py`). The missing cells are chosen first, from the latent only: in each column,
     the cells with the highest probability of a value are observed, so that each column keeps its real share of
     observed cells (`observed_cells`). The values are then decoded with that pattern, and its missing cells stay
     empty.
   - `latent_and_pattern` (as before the setting): the decoder is given "nothing missing", then the missing cells
     are set by the calibrated mask: in each column, a threshold on the predicted probabilities keeps the real share
     of observed cells.
5. Merge the two tables column by column. Their two parts are kept next to the output (`temp_synth_cat.csv`,
   `temp_synth_cont.csv`).
6. For `decode_synthetic` only: also write the table in the original units and labels
   (`synthetic_data_decoded.csv`, `deepsynth/preprocessing/decode_dataset.py`). With `decoding.derived_columns`
   (**temporary**), the totals are computed there from the decoded items (constant + sum of weight x item) and added
   to `synthetic_data_decoded.csv` only; they are also written, with their items as numbers, in
   `diffusion/derived_totals_synthetic.csv`.

**About the two rules.** They apply to every decoding: the checks of the real patients' latents (`check_baseline`,
`check_fusion`), every candidate of the diffusion search and the final table. Their values (1.2 and 1.5 in the configs
that reproduce earlier runs) are fixed numbers with no recorded justification; the only comment that came with them says
the diffusion tends to generate latents with too much variance. Both measure **one std over all patients and all
dimensions together**, which also counts the differences between the dimensions' means: two dimensions of std 1
centred at +1 and −1 have a global std of 1.41, so the continuous rule fires although each dimension has the right
spread. The rules fire on real latents too (the continuous one did in a run whose real latents had a global std of
1.226), which pulls extreme patients toward the middle before any diffusion. New runs use `null` for
`cont_std_max`. The decoding logs print, for each rule, whether it fired, the global std and the mean per-dimension std.

| Setting | Meaning |
|---|---|
| `decoding.cont_std_max` | a number > 0, or `null` (rule off) |
| `decoding.block_std_max_ratio` | a number > 0, or `null` (rule off) |
| `decoding.checks_draw` | how the checks pick the categorical/ordinal values: `false` (most probable) or `true` (drawn like the final table) |

The two checks (`check_baseline`, `check_fusion`) decode the real patients' joint latents: a reconstruction check
of each folder. How they pick their categorical/ordinal values is set by `decoding.checks_draw` (`check_picking`):
with `false`, without sampling (temperatures 1.0): a categorical value is the most probable class, an ordinal value
the expected level, rounded. With `true`, they use the sampling settings of `decoding.*` (`sample_cats`,
`sample_ords`, `cat_temp`, `ord_temp`), exactly as `decode_synthetic`. The
continuous decoder always draws its values from the mixtures (one component, then a value from its Gaussian), and
draws the ordinal values too (`SCIENCE_NOTES.md`, §15). Seed: `decoding.seed`. `decode_synthetic` decodes the latents generated by the diffusion (`diffusion/run/X_num_train.npy`) with the
sampling settings of `decoding.*` (`sample_cats`, `sample_ords`, `cat_temp`, `ord_temp`, `seed`), and computes the
totals of `decoding.derived_columns` (step 6 above).

## Design choices

- **Cross-attention between token sequences.** Each latent becomes a sequence of tokens with an identity
  embedding, so the attention can relate parts of one latent to parts of the other, instead of mixing two whole
  vectors in one opaque layer.
- **A correlation target.** The fusion is trained to make the decoded cross-correlations match those of the real
  data (`C_real`), not to make them as large as possible: correlations absent from the real data are not pushed up.
- **Output projections initialised to zero.** At the start the module is the identity (`z + 0`), and the
  enrichment is learned from there.
- **Per-dimension normalisation.** The two VAEs' latent spaces have different scales; normalising each dimension
  keeps one from dominating the diffusion model's input, and the statistics let the decoding undo it exactly.
