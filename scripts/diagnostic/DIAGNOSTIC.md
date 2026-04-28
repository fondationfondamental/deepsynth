# Diagnostic

This folder contains some diagnostic scripts designed to evaluate the quality of the synthetic data generation pipeline:

**VAE → Latent Diffusion → Decoding → Rescaling**

The scripts focus on identifying where potential degradation may occur:
- in the VAE latent space,
- during diffusion sampling,
- during decoding,
- or in the final synthetic tabular data.

---

# Purpose

These diagnostics help assess:

- Distribution fidelity relative to real data  
- Variance preservation  
- Correlation structure preservation  
- Latent space calibration  
- Reconstruction quality after diffusion  
- Potential bottlenecks in the VAE or diffusion components

The scripts are meant for **analysis and debugging**.

---

# Folder Contents

## 1. `analyse_vae_ameliorations.py`

Compares **real data**, **VAE synthetic data**, and **diffusion synthetic data** to identify where the VAE loses information and where diffusion improves results.

### Includes
- Variance preservation analysis  
- Wasserstein distance comparisons  
- Variables most improved by diffusion  
- Variables already well modeled by VAE  
- Correlation structure preservation diagnostics

### Use when
- Evaluating VAE weaknesses  
- Measuring how much diffusion compensates for them  
- Deciding whether improving the VAE is worth it

---

## 2. `correlation_preservation_analysis.py`

Dedicated analysis of correlation preservation.

### Includes
- Full correlation matrix comparison
- Strong correlation preservation
- Largest pairwise correlation losses
- Global correlation matrix similarity

### Use when
- Validating multivariate dependency preservation
- Checking whether synthetic data keeps variable relationships


---

## 3. `complete_diagnostic.py`

End-to-end diagnostic of:
- latent distributions
- decoded synthetic data
- Wasserstein reconstruction quality
- variable variances
- intra-scale correlations

### Use when
- Performing full pipeline diagnostics
- Looking for degradation after rescaling
- Evaluating overall synthetic data quality


---

## 4. `latent_distribution_comparison.py`

Compares sampled diffusion latents against original VAE latents.

### Includes
- Mean / variance comparisons
- Percentiles
- Extreme value analysis
- Latent variance ratio diagnostics

### Use when
- Debugging diffusion sampling behavior
- Investigating latent variance explosions or collapse


---

## 5. `diffusion_reconstruction_diagnostic.py`

Focused diagnostic of diffusion reconstruction quality.

### Includes
- Variable-level Wasserstein distances
- Multi-item scale correlation preservation
- Variance preservation checks

### Use when
- Evaluating whether diffusion degrades decoded outputs
- Comparing VAE reconstruction vs diffusion reconstruction


---

## 6. `vae_latent_distribution_analysis.py`

Analyzes the structure of the VAE latent space itself.

### Includes
- Global latent distribution statistics
- Per-dimension variance diagnostics
- Skewness / kurtosis
- Extreme latent value detection

### Use when
- Verifying whether latent space matches Gaussian prior assumptions
- Diagnosing whether problems originate in the VAE itself