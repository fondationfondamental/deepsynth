# Plan: is the latent space too big? (PCA check, then smaller latent runs)

Status: plan, not started. Written 2026-12-21 for a coding agent working in this repository.
Owner: Engin. Background: `losses_metrics_and_tail_hypotheses.md` (project notes), `SCIENCE_NOTES.md` §14, §26,
`docs/TAIL_FIDELITY_PLAN.md`.

---

## 0. Rules (mandatory, read first)

1. **Never open, read, preview or print a data file yourself.** The latent files (`*.npy`) are data files
   (`rules.md`). You write the script; **Engin runs it** (or explicitly approves you running it). The script must
   print and save **only aggregate numbers** (explained-variance curves, counts, means over patients), never a
   row, a patient id or a single patient's value.
2. `CLAUDE.md`: before writing code, explain what, why and how, with examples, and wait for Engin's approval.
3. PEP8, type hints, docstrings (summary, Args, Returns, Raises), pytest on fake data only.
4. Any change to the pipeline keeps today's results by default (check with
   `tests/reproducibility/compare_experiments.py`).

---

## 1. The question, in plain words

Each SZ patient is turned into **512 numbers** (256 from the categorical/ordinal VAE for 101 variables, 256 from the
continuous VAE for **20** variables). The diffusion learns how these 512-number points are spread, from ~1,850
patients. If the patients really vary along far fewer directions (say 40), most of the 512 numbers are redundant
copies or noise: they add no patient detail but make the diffusion's job much harder, and the sparse extremes are
the first thing it smooths away.

PCA answers "how many independent directions does the cloud of patients actually use?". Example: points in 3D that
all lie on a sheet of paper have 3 coordinates but use 2 directions; PCA says 2 directions explain ~100 %.

A second, related question: the continuous VAE saves **one random draw** z = μ + σ·ε per patient instead of its
centre μ (§26). How much of those latents is the random ε rather than patient information?

---

## 2. Part 1: the diagnostic script (no training, no pipeline change)

### 2.1 Where

`scripts/diagnostics/latent_pca.py`, run as
`python scripts/diagnostics/latent_pca.py --config schizo.config.yaml --experiment experiments/<folder>`.
Not a pipeline step. Outputs in `experiments/<folder>/diagnostics/latent_pca.json` and `latent_pca.png`.

### 2.2 Inputs (all already written by the pipeline)

| Set | File | What it is |
|---|---|---|
| Joint | `joint_latents/latents_joint.npy` | the 512-d latent the diffusion trains on (normalised, after fusion) |
| Categorical block | `joint_latents/latents_cat.npy` | 256-d, the categorical VAE's μ |
| Continuous block (draws) | `joint_latents/latents_cont.npy` | 256-d, the continuous VAE's saved draws μ + σ·ε |
| Continuous block (μ and σ) | re-encode the real patients with the chosen continuous VAE run, exactly as `deepsynth/evaluation/latents.py` already does | the encoder's centre μ and spread σ per patient and dimension |
| Diffusion output | `diffusion/run/X_num_train.npy` | the 512-d generated latents |

Reuse the re-encoding code of `latents.py` (import it; do not copy it).

### 2.3 What to compute for each set

Standardise each column (mean 0, std 1), then PCA on all rows.

1. **Cumulative explained variance** at k = 1, 2, 5, 10, 20, 30, 40, 50, 64, 100, 128, 200, 256, 512 (up to the
   set's width).
2. **Components needed** for 80 %, 90 %, 95 %, 99 % of the variance.
3. **Effective dimension** (participation ratio): (Σλ)² / Σλ², λ = PCA eigenvalues. One number: about how many
   directions carry the spread. Example: 512 equal eigenvalues → 512; one big and the rest tiny → about 1.
4. **Noise reference**: the same three numbers for a random Gaussian matrix of the same shape (same N rows, same
   width, seeded). With N = 2,311 and 512 columns, even pure noise does not give equal eigenvalues; this tells which
   part of the curve is just sampling noise.
5. **Continuous block only, noise share of the saved draws**: per dimension,
   noise_share = mean(σ²) / (var(μ) + mean(σ²)), i.e. how much of that dimension's spread in the saved latents is the
   random ε. Report the mean, median and the number of dimensions with noise_share > 0.5.
6. **Shell check (generated vs real)**: Mahalanobis distance of every row to the real joint cloud
   (mean and covariance of `latents_joint.npy`, with a small ridge, e.g. 1e-3·I). Report only the 50th, 90th, 95th,
   99th percentiles for real rows and for generated rows. If generated percentiles at 95/99 are clearly lower, the
   diffusion does not produce the "outer shell" of the cloud, where extreme patients live.

### 2.4 Output

`latent_pca.json` with the numbers above per set; `latent_pca.png` with the cumulative curves of all sets and the
noise reference on one chart (x = number of components, log scale; y = cumulative explained variance).
The script prints a short summary, e.g.
`joint: 95 % at 63 components, effective dimension 31.2 (noise reference 401.5)`.

### 2.5 Tests (`tests/test_latent_pca.py`, fake data)

- Data built from 5 hidden factors + small noise in 100 columns: 95 % reached at ≤ 6 components, effective dimension
  ≈ 5.
- Pure Gaussian noise: effective dimension close to the noise reference.
- noise_share = 0 when σ = 0, ≈ 1 when μ is constant.
- Mahalanobis percentiles: generated rows = real rows → equal percentiles; generated rows shrunk ×0.5 → lower.
- The JSON contains no array with one entry per patient (assert on shapes).

### 2.6 How to read it

| Result for the continuous block | Meaning | Next |
|---|---|---|
| 95 % at ≤ 40 components, effective dimension ≪ 256 | 256 dims are mostly redundant | Part 2 with z = 16, 32 |
| Many dimensions with noise_share > 0.5 | the saved draws are largely noise | Part 2 with μ latents |
| Curve close to the noise reference | the space is filled with noise, not structure | both of the above |
| 95 % needs > 150 components and far from noise | the space is really used | keep the size; look elsewhere (denoiser, mixture prior) |

Same reading for the categorical block (256 dims for 101 variables) and the joint latent. The shell check reads on
its own: generated 95th/99th percentiles below the real ones = the diffusion makes too few atypical latents.

---

## 3. Part 2: runs with a smaller / cleaner continuous latent (only if Part 1 points there)

### 3.1 Code change: one switch

New key `vae.continuous_training.latent_kind: sample | mean` (required; `sample` = today).
With `mean`, `train_continuous_vae` saves μ from the **best-validation epoch's** model (the same model whose
checkpoint is used for decoding), instead of a draw from the last epoch (§14, §26). Default `sample` must reproduce
the reference bit for bit. Test on a tiny fake model: `mean` saves exactly the encoder's μ of the saved checkpoint.

### 3.2 Runs (new config files in `configs/latent/`, one change each vs `schizo.config.yaml`)

| Config | Change |
|---|---|
| `schizo_latent_mean.config.yaml` | `latent_kind: mean`, z unchanged |
| `schizo_latent_z32.config.yaml` | continuous z_dim search values → `[32]` |
| `schizo_latent_z16.config.yaml` | continuous z_dim search values → `[16]` |
| `schizo_latent_z32_mean.config.yaml` | both |

Keep every other search as it is. Each run is a full pipeline run (~30 min).

### 3.3 What to compare (all already in the reports)

- Continuous VAE stage: mean Wasserstein (reconstruction quality must not get clearly worse).
- Tail report: outer-5 % ratios of the final synthetic data (today 0.74 / 0.69), and the tail recall of the VAE stage
  once it exists (see the tail-guiding plan).
- Fidelity: JSD, Wasserstein, Frobenius, 2-/3-way accuracy gap to the real-vs-real ceiling, discriminator AUC.
- Rerun the Part 1 script on each run: effective dimension and shell check.

**Keep** a smaller / μ latent if the final outer-5 % ratios move toward 1 and the other scores hold.
