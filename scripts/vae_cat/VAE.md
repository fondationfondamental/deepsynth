# Documentation for vae folder `scripts/vae`

## 📋 Overview

The `scripts/vae` folder contains the complete implementation of a **Variational Autoencoder** for mixed tabular data (categorical, ordinal, continuous) with missing value handling.

### VAE Architecture

The VAE transforms tabular data into compact latent representations, enabling:
- **Compression** : Dimensionality reduction
- **Generation** : Creation of new synthetic data
- **Denoising** : Robust reconstruction of missing values

---

## 📁 Structure of files

```
scripts/vae/
├── vae_tabular.py          # VAE model + training functions
├── phased_search.py        # Hyperparameter search by phases
├── run_training.py         # Multi-run training + best model selection
└── decode_latents_VAE.py   # Decoding latents → tabular data
```

---

## 🔄 Complete pipeline (execution order)

### **Step 1 : Hyperparameter search** 
**Script** : `phased_search.py`

```bash
python scripts/vae/phased_search.py \
    --processed_csv data/AllSZ_processed_test.csv \
    --phases phase1,phase2,phase3,phase4 \
    --results_csv exp/vae/phased_search_results.csv \
    --best_config exp/vae/best_vae_config.json
```

**Goal** : Find the best hyperparameters for the VAE.

**How it works** :
1. **Phase 1** : Explore the latent space size (`z_dim`) and KLD target (`target_kld`)
2. **Phase 2** : Optimize the PI controller for beta (`Kp`, `Ki`, `beta_max`)
3. **Phase 3** : Adjust embedding size (`emb_dim`), batch size and number of epochs
4. **Phase 4** : Optimize the transformer architecture (`hidden_dim`, `nhead`)

**Outputs** :
- `exp/vae/phased_search_results.csv` : Metrics for each tested configuration
- `exp/vae/best_vae_config.json` : Best configuration (used by `run_training.py`)

**Metrics used** :
- `val_elbo` : Reconstruction loss on validation
- `kld_mean` : Mean KL divergence
- `latent_var` : Variance of the latent space
- `latent_indep` : Independance of the latent dimensions
- `dead_dims` : Number of "dead" dimensions (KLD < 0.05)
- `score` : Composite score (lower is better)

---

### **Step 2 : Multi-runs training**
**Script** : `run_training.py`

```bash
python scripts/vae/run_training.py \
    --processed_csv data/AllSZ_processed_test.csv \
    --best_config exp/vae/best_vae_config.json \
    --out_prefix exp/vae/vae_model \
    --latents_out exp/vae/AllSZ_latents_run{run}.npy \
    --metrics_csv exp/vae/AllSZ_run_metrics.csv \
    --runs 3
```

**Goal** : Train the VAE multiple times with different random seeds and select the best run.

**Functionality** :
1. Load the optimal configuration from `best_vae_config.json`
2. Train the VAE 3 times with different random seeds
3. Evaluate each run on :
   - Reconstruction loss
   - Quality of the latent space (variance, independence, dead dimensions)
   - Convergence of beta
4. Encode the entire dataset with each model → latents `.npy`
5. Select the best run according to the composite score

**Outputs** :
- `exp/vae/vae_model_run1_vae.pth`, `run2`, `run3` : Model checkpoints
- `exp/vae/latents/AllSZ_latents_run1.npy`, `run2`, `run3` : Latent vectors
- `exp/vae/AllSZ_run_metrics.csv` : Comparative metrics of the runs
- `exp/vae/train_config.json` : Training configuration (column lists)

---

### **Step 3 : Latent decoding**
**Script** : `decode_latents_VAE.py`

```bash
python scripts/vae/decode_latents_VAE.py \
    --metrics_csv exp/vae/AllSZ_run_metrics.csv \
    --select_best \
    --processed data/AllSZ_processed_test.csv \
    --output exp/vae/synth_vae_best_encoded.csv
```

**Goal** : Decode the latent vectors into synthetic tabular data.

**Functionality** :
1. Automatically selects the best run from `AllSZ_run_metrics.csv`
2. Loads the `.pth` checkpoint and corresponding `.npy` latents
3. Reconstructs the data :
   - **Categorical** : `argmax(logits)` → encoded integers
   - **Ordinal** : `argmax(logits)` → encoded integers
   - **Continuous** : Continuous values (if used)
   - **Missing values** : Predicted via probabilistic masks
4. Exports to CSV format with metadata line

**Outputs** :
- `exp/vae/synth_vae_best_encoded.csv` : Decoded data (same format as input CSV)

---

## 🧩 Principal components

### **1. `vae_tabular.py` - VAE model**

#### **Main classes**

##### `TabularDataset`
Dataset PyTorch for mixed tabular data.
- Handles missing values: `NaN` for continuous, `-1` for categorical/ordinal
- Creates binary masks for each variable type

##### `TabVAE`
VAE architecture:
```
Encoder: Embeddings → Transformer → MLP → (mu, logvar)
Decoder: z → MLP → Transformer → Prediction heads
```

**Prediction heads**:
- **Categorical**: Softmax on `cardinality + 1` classes (+ missing token)
- **Ordinal**: Softmax on `cardinality + 1` classes
- **Continuous**: Linear regression
- **Masks**: Binary prediction of presence/absence

##### `BetaController`
PI controller for dynamically adjusting beta:
```python
error = target_kld - current_kld
beta = beta + Kp * error + Ki * integral_error
```

Avoids:
- **Posterior collapse** (KLD → 0, latent space ignored)
- **Over-regularization** (KLD >> target, degraded reconstruction)

#### **Main functions**

##### `train_vae()`
Train the VAE with early stopping and beta control.

**Key parameters** :
- `z_dim` : Dimension of the latent space
- `target_kld` : Target KLD for the controller
- `beta_init`, `beta_min`, `beta_max` : Beta bounds
- `Kp`, `Ki` : PI controller gains
- `hidden_dim`, `nhead` : Transformer architecture
- `emb_dim` : Categorical embedding dimension

**Returns** : `(model, beta_final)`

##### `encode_dataset_and_save()`
Encode a complete dataset into latent vectors and save to `.npy`.

##### `vae_loss()`
Calculate the total loss:
```
L = reconstruction_loss + beta * KLD
```

With:
- **Reconstruction** : Cross-entropy (cat/ord) + MSE (continues)
- **KLD** : KL divergence between q(z|x) and N(0, I)

---

### **2. `phased_search.py` - Hyperparameter search**

#### **Dataclass**

##### `SearchConfig`
Configuration complète des hyperparamètres :
```python
@dataclass
class SearchConfig:
    emb_dim: int = 3
    z_dim: int = 32
    batch_size: int = 128
    epochs: int = 40
    hidden_dim: int = 256
    nhead: int = 4
    target_kld: float = 2.0
    beta_init: float = 0.1
    beta_min: float = 0.0
    beta_max: float = 0.5
    Kp: float = 0.01
    Ki: float = 0.001
```

#### **Main functions**

##### `load_dataset()`
Load the preprocessed CSV (already encoded by `test_dataset.py`).
- Reads integers directly
- Calculates cardinalities from data
- **Ignores continuous variables** (for now)

##### `run_phase()`
Run a search phase:
1. Test each configuration 3 times (different seeds)
2. Filter out runs where beta doesn't converge properly
3. Aggregate metrics (mean + coefficient of variation)
4. Cache results in memory

##### `train_and_eval()`
Complete pipeline for a configuration:
1. Train the VAE with `train_vae()`
2. Evaluate on validation with `evaluate_model()`
3. Check beta convergence
4. Return metrics + diagnostics

##### `evaluate_model()`
Evaluate a trained model:
- Split validation (20%)
- Calculate ELBO, KLD, latent diagnostics
- Return composite score

##### `_compute_score()`
Composite score penalizing:
```python
score = 1.0 * val_loss 
      + 0.5 * |kld - target_kld| / target_kld
      + 0.5 * (dead_dims / z_dim)
      + 0.3 * (1 - latent_variance_normalized)
      + 0.3 * (1 - latent_independence)
```

---

### **3. `run_training.py` - Multi-run training**

#### **Main functions**

##### `load_preprocessed_data()`
Load and prepare the data:
1. Read the CSV with metadata
2. Filter by variable type (cat, ord, continue)
3. Convert to numpy arrays
4. Calculate cardinalities
5. **Ignore continuous variables** (empty arrays)

##### `main()`
Complete pipeline:
```python
1. Load the data
2. For each run (1 to N):
   - Train with train_vae()
   - Evaluate with evaluate_model()
   - Encode the dataset → latents.npy
   - Save metrics
3. Select the best run
4. Export train_config.json
```

---

### **4. `decode_latents_VAE.py` - Decoding**

#### **Main functions**

##### `load_metadata()`
Read the CSV and separate metadata (row 1) and data (row 2+).

##### `get_cardinalities()`
Calculate `max(encoded values) + 1` for each cat/ord column.

##### `load_model()`
Instantiate a `TabVAE` and load the weights:
- Infer `hidden_dim` and `emb_dim` from the checkpoint
- Ensure architecture ↔ weights compatibility

##### `decode_latents()`
Complete pipeline:
1. Load training config (column lists)
2. Load metadata and cardinalities
3. Load latents `.npy` and model `.pth`
4. Decode: `z → model.decode() → logits`
5. Post-processing:
   - Argmax for cat/ord
   - Probabilistic masks for missing values
6. Export CSV with metadata

##### `select_best_run()`
Read `AllSZ_run_metrics.csv` and return the index of the run with the lowest score.


---

## History

**Push on 31/03** : 
- ✅ VAE functional for categorical and ordinal variables
- ✅ DVC pipeline complete
- ❌ VAE not functional for continuous variables
- ❌ Diffusion algorithm not functional (missing values problem for continuous variables)