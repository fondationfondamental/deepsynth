# Diagnostic tools: `deepsynth/diagnostics/`

Stand-alone analysis tools, written during an earlier version of the project, to look for where the quality of the
synthetic data degrades (VAE, latents, diffusion, decoding). **They are not part of the pipeline**, and
`run_pipeline.py` never runs them.

How they work:
- Each tool is a plain script: it runs as soon as it is launched, and has no command line.
- It reads fixed file paths written at its top. These paths come from that earlier version (`data/AllSZ_...csv`,
  `exp/vae/...`, `exp/diffusion/...`, `exp/Face_BP/...`), not from the experiment folders of the current pipeline.
- To use one: edit the paths at its top to the files of an experiment folder, then run it from the repository root,
  in the activated `.venv`:

```bash
python -m deepsynth.diagnostics.<tool>      # e.g. python -m deepsynth.diagnostics.cluster
```

Several tools compare the real data with **"VAE synthetic data"** (`exp/vae/synth_vae_best_encoded.csv`), a table
made by the single VAE of that earlier version. The current pipeline, with its two VAEs, writes no such table, so
these tools cannot be used on a current experiment without being adapted.

## The tools

| Tool | What it analyses | With a current experiment |
|---|---|---|
| `analyse_vae_improvements.py` | real vs "VAE synthetic" vs diffusion synthetic: variance preservation, Wasserstein distance per variable, correlations | needs a "VAE synthetic" table: no current equivalent |
| `complete_diagnostic.py` | the latents of the single VAE and of the diffusion, then the decoded data (Wasserstein, variances, correlations within each multi-item scale) | needs a "VAE synthetic" table and one VAE latent file (there are now two VAEs) |
| `correlation_preservation_analysis.py` | correlation structure: real vs "VAE synthetic" vs diffusion synthetic (strong correlations, largest losses, overall similarity) | needs a "VAE synthetic" table |
| `diffusion_reconstruction_diagnostic.py` | whether the diffusion degrades the decoded data compared with the VAE alone (Wasserstein, correlations, variances) | needs a "VAE synthetic" table |
| `latent_distribution_comparison.py` | generated latents vs VAE latents (mean, variance, percentiles, extreme values) | looks for a file `sampled_latents*.npy` under `exp/diffusion/run`; the current generated latents are `diffusion/run/X_num_train.npy`, and the VAE latents are in two files |
| `vae_latent_distribution_analysis.py` | one latent file against the prior N(0, I): statistics, variance per dimension, skewness, kurtosis, extreme values | works with any latent file, e.g. `vae_cat/trained_model/latents/latents_run<k>.npy`, after editing its path |
| `diagnose_correlations_pipeline.py` | the correlations step by step: real data, the reconstruction of each VAE, both together, the joint latents, the synthetic data | every input exists in an experiment folder (`processed/dataset.csv`, `vae_cat/reconstructed_cat.csv`, `vae_continue/reconstructed_cont.csv`, `joint_latents/latents_joint.npy`, `diffusion/synthetic_data_full.csv`), after editing its 5 paths and its output folder |
| `cluster.py` | groups of strongly correlated variables (Spearman \|r\| > 0.8, as a graph) | `processed/dataset.csv`, after editing its path |
| `correlation.py` | the Spearman correlation heatmap of a processed dataset (interactive, Plotly) | `processed/dataset.csv`, after editing its path |
| `correlation_latent.py` | the correlations between the variables of a processed dataset and the dimensions of a latent file | a processed dataset and a latent file, after editing the two paths |
| `latent_distribution.py` | mean, std and approximate KL of each latent dimension, against N(0, 1) | any latent file, after editing `PATH` and `OUTPUT_DIR` |
| `comparaison.py` | an HTML report, real vs synthetic: descriptive statistics, histograms, statistical tests, correlations, PCA | needs an HTML template `data-tabular.html`, which is not in the repository |

The scores used by the pipeline itself (fidelity, privacy, the HTML report) are not computed by these tools: see the
steps `evaluate_fidelity`, `evaluate_privacy` and `write_report` in `START_HERE.md`.
