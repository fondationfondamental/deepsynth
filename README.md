# TabDDPM: Modelling Tabular Data with Diffusion Models
This is the official code for our paper "TabDDPM: Modelling Tabular Data with Diffusion Models" ([paper](https://arxiv.org/abs/2209.15421))

## Setup the environment
1. Install [conda](https://docs.conda.io/en/latest/miniconda.html) (just to manage the env).
2. Run the following commands
    ```bash
    export REPO_DIR=/path/to/the/code
    cd $REPO_DIR

    conda create -n deepsynth310 python=3.9.7
    conda activate deepsynth310

    pip install torch==1.10.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
    pip install -r requirements.txt

    # if the following commands do not succeed, update conda
    conda env config vars set PYTHONPATH=${PYTHONPATH}:${REPO_DIR}
    conda env config vars set PROJECT_DIR=${REPO_DIR}

    conda deactivate
    conda activate deepsynth310
    ```
 

## DVC pipelines (dataset prep → VAE → diffusion)

This repo includes a DVC pipeline that automates dataset preparation, VAE training, diffusion search/training, and decoding.

### 1) Prepare processed dataset
```bash
dvc repro -s prepare_processed
```
Output: `data/AllSZ_processed.csv`

### 2) VAE pipeline
```bash
dvc repro vae_search vae_train decode_latents
```
Outputs:
- `exp/vae/best_vae_config.json`
- `exp/vae/vae_run_metrics.csv`
- `exp/vae/latents/`
- `exp/vae/synth_vae_best_encoded.csv`

### 3) Diffusion pipeline (from best VAE run)
```bash
dvc repro -s diffusion_select_best_vae diffusion_search diffusion_run diffusion_decode
```
Outputs:
- `exp/diffusion/best_vae_run.json`
- `exp/diffusion/search/`
- `exp/diffusion/run/`
- `exp/diffusion/synth_diffusion_best_encoded.csv`

Notes:
- Use `-s` (single-item) if you want to avoid re-running upstream VAE stages when the metrics already exist.
- Ensure `exp/vae/vae_run_metrics.csv` exists before running diffusion stages.