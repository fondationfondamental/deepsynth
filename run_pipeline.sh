#!/usr/bin/env bash
# ==============================================================================
# run_pipeline.sh
# Runs every stage from dvc.yaml sequentially, in dependency order.
# Equivalent to `dvc repro`, but as a plain shell script (no DVC required).
#
# To run this on a different data folder: change RUN_NAME below and, if the
# raw data lives somewhere else, DATA_DIR. Nothing else in this file needs
# to change — every intermediate and output path is derived from RUN_NAME.
# ==============================================================================

set -euo pipefail  # stop on first error, undefined var, or failed pipe

export PYTHONPATH=.

# ==============================================================================
# CONFIGURATION — the only section you should need to edit between runs
# ==============================================================================
RUN_NAME="schizo"                       # <-- change this per dataset/run
DATA_DIR="data/Data_${RUN_NAME}"         # raw input folder for this run

PROCESSED_CSV="data/SZ_processed_${RUN_NAME}.csv"
PROCESSED_META="data/SZ_processed_metadata_${RUN_NAME}.json"
PROCESSED_QT="data/SZ_processed_quantile_transformers_${RUN_NAME}.pkl"
EXP_DIR="exp_${RUN_NAME}"                # every intermediate/output file lives here
Z_DIM=256                                # latent dimension for VAE
TARGET_KLD=4.0      
# -------------------------------------------------
# RUN_NAME="gaspard"                       # <-- change this per dataset/run
# DATA_DIR="data/Data_${RUN_NAME}"         # raw input folder for this run

# PROCESSED_CSV="data/BP_processed_${RUN_NAME}.csv"
# PROCESSED_META="data/BP_processed_metadata_${RUN_NAME}.json"
# PROCESSED_QT="data/BP_processed_quantile_transformers_${RUN_NAME}.pkl"

# EXP_DIR="exp_${RUN_NAME}"                # every intermediate/output file lives here
# Z_DIM=256                                # latent dimension for VAE
# TARGET_KLD=4.0                           # target KLD for VAE
# -------------------------------------------------
# RUN_NAME="lou"                       # <-- change this per dataset/run
# DATA_DIR="data/Data_${RUN_NAME}"         # raw input folder for this run

# PROCESSED_CSV="data/BP_processed_${RUN_NAME}.csv"
# PROCESSED_META="data/BP_processed_metadata_${RUN_NAME}.json"
# PROCESSED_QT="data/BP_processed_quantile_transformers_${RUN_NAME}.pkl"

# EXP_DIR="exp_${RUN_NAME}"                # every intermediate/output file lives here
# Z_DIM=64                                # latent dimension for VAE
# TARGET_KLD=2.0                           # target KLD for VAE
# ==============================================================================

LOG_DIR="logs/pipeline_${RUN_NAME}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
# mkdir -p "$EXP_DIR"

# Create every subfolder the pipeline will write into, up front.
mkdir -p \
    "${EXP_DIR}/vae_cat" \
    "${EXP_DIR}/vae_cat/trained_model" \
    "${EXP_DIR}/vae_continue" \
    "${EXP_DIR}/vae_continue/trained_model" \
    "${EXP_DIR}/joint_latents" \
    "${EXP_DIR}/joint_latents_nocross" \
    "${EXP_DIR}/diffusion" \
    "${EXP_DIR}/diffusion/search" \
    "${EXP_DIR}/diffusion/run"

# ------------------------------------------------------------------------------
# Helper: run a stage, log its output, and stop the whole script on failure
# ------------------------------------------------------------------------------
run_stage () {
    local name="$1"
    shift
    local logfile="${LOG_DIR}/${name}.log"

    echo ""
    echo "=============================================================="
    echo ">>> [$(date +'%H:%M:%S')] Starting stage: ${name}"
    echo "=============================================================="

    if "$@" 2>&1 | tee "$logfile"; then
        echo ">>> [$(date +'%H:%M:%S')] Stage '${name}' completed OK."
    else
        echo "!!! Stage '${name}' FAILED. See ${logfile} for details."
        exit 1
    fi
}

# # ------------------------------------------------------------------------------
# # 0. Preprocessing
# # ------------------------------------------------------------------------------
# run_stage "prepare_processed" \
#     python scripts/preprocessing/build_dataset_single_csv.py \
#         --input_csv "data/Data_schizo/data_SZ_modif.csv" \
#         --output_csv "${PROCESSED_CSV}" \
#         --output_meta "${PROCESSED_META}" \
#         --output_qt "${PROCESSED_QT}"
#         #--data_dir "${DATA_DIR}" \

# # ------------------------------------------------------------------------------
# # 1. VAE cat/ord
# # ------------------------------------------------------------------------------
# run_stage "vae_cat_search" \
#     python scripts/vae_cat/phased_search.py \
#         --processed_csv "${PROCESSED_CSV}" \
#         --phases phase1,phase2,phase3,phase4 \
#         --results_csv "${EXP_DIR}/vae_cat/phased_search_results.csv" \
#         --best_config "${EXP_DIR}/vae_cat/best_vae_config.json" \
#         --z_dim ${Z_DIM} \
#         --target_kld ${TARGET_KLD}

# run_stage "vae_cat_train" \
#     python scripts/vae_cat/run_training.py \
#         --processed_csv "${PROCESSED_CSV}" \
#         --best_config "${EXP_DIR}/vae_cat/best_vae_config.json" \
#         --results_csv "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --output_dir "${EXP_DIR}/vae_cat/trained_model"

# run_stage "vae_cat_decode" \
#     python scripts/vae_cat/decode_latents_VAE.py \
#         --metrics_csv "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --processed "${PROCESSED_CSV}" \
#         --output "${EXP_DIR}/vae_cat/reconstructed_cat.csv" \
#         --model_dir "${EXP_DIR}/vae_cat/trained_model" \
#         --train_config "${EXP_DIR}/vae_cat/trained_model/train_config.json"

# # ------------------------------------------------------------------------------
# # 2. VAE continue
# # ------------------------------------------------------------------------------
# run_stage "vae_continue_search" \
#     python scripts/vae_continue/phased_search.py \
#         --processed_csv "${PROCESSED_CSV}" \
#         --phases phase1,phase2,phase3,phase4 \
#         --results_csv "${EXP_DIR}/vae_continue/phased_search_results.csv" \
#         --best_config "${EXP_DIR}/vae_continue/best_vae_config.json"

# run_stage "vae_continue_train" \
#     python scripts/vae_continue/run_training.py \
#         --processed_csv "${PROCESSED_CSV}" \
#         --best_config "${EXP_DIR}/vae_continue/best_vae_config.json" \
#         --results_csv "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --output_dir "${EXP_DIR}/vae_continue/trained_model"

# run_stage "vae_continue_decode" \
#     python scripts/vae_continue/decode_latents_VAE.py \
#         --metrics_csv "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --processed "${PROCESSED_CSV}" \
#         --output "${EXP_DIR}/vae_continue/reconstructed_cont.csv"

# # ------------------------------------------------------------------------------
# # 3. Joint latents / fusion
# # ------------------------------------------------------------------------------
# run_stage "copy_latents" \
#     python scripts/joint_pipeline/encode_joint_latents.py \
#         --data_csv "${PROCESSED_CSV}" \
#         --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --out_dir "${EXP_DIR}/joint_latents" \
#         --no_cross_attention \
#         --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
#         --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \

# run_stage "train_fusion" \
#     python scripts/joint_pipeline/train_fusion.py \
#         --cat_latents "${EXP_DIR}/joint_latents/latents_cat.npy" \
#         --cont_latents "${EXP_DIR}/joint_latents/latents_cont.npy" \
#         --output_dir "${EXP_DIR}/joint_latents" \
#         --hidden_dim 128 \
#         --dropout 0.1 \
#         --epochs 300 \
#         --batch_size 256 \
#         --lr 3e-4 \
#         --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv"

# # 3b. No-cross-attention baseline (encode + reconstruct)
# run_stage "encode_nocross" \
#     python scripts/joint_pipeline/encode_joint_latents.py \
#         --data_csv "${PROCESSED_CSV}" \
#         --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --out_dir "${EXP_DIR}/joint_latents_nocross" \
#         --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
#         --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
#         --no_cross_attention

# run_stage "reconstruct_nocross" \
#     python scripts/joint_pipeline/decode_joint_latents.py \
#         --latents_joint_path "${EXP_DIR}/joint_latents_nocross/latents_joint.npy" \
#         --joint_config_path "${EXP_DIR}/joint_latents_nocross/joint_config.json" \
#         --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --out_csv "${EXP_DIR}/joint_latents_nocross/reconstructed_nocross.csv" \
#         --processed_csv "${PROCESSED_CSV}" \
#         --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
#         --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
#         --quantile_transformers_pkl "${PROCESSED_QT}" \
#         --cat_model_dir "${EXP_DIR}/vae_cat/trained_model" \
#         --cont_model_dir "${EXP_DIR}/vae_continue/trained_model"

# # 3c. With fusion (cross-attention)
# run_stage "encode_joint_latents" \
#     python scripts/joint_pipeline/encode_joint_latents.py \
#         --data_csv "${PROCESSED_CSV}" \
#         --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --out_dir "${EXP_DIR}/joint_latents" \
#         --use_cross_attention \
#         --fusion_checkpoint "${EXP_DIR}/joint_latents/fusion_checkpoint.pth" \
#         --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
#         --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \

# run_stage "reconstruct_joint_latents" \
#     python scripts/joint_pipeline/decode_joint_latents.py \
#         --latents_joint_path "${EXP_DIR}/joint_latents/latents_joint.npy" \
#         --joint_config_path "${EXP_DIR}/joint_latents/joint_config.json" \
#         --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --out_csv "${EXP_DIR}/joint_latents/reconstructed_joint.csv" \
#         --processed_csv "${PROCESSED_CSV}" \
#         --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
#         --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
#         --cat_model_dir "${EXP_DIR}/vae_cat/trained_model" \
#         --cont_model_dir "${EXP_DIR}/vae_continue/trained_model"

# ------------------------------------------------------------------------------
# 4. Diffusion
# ------------------------------------------------------------------------------
# run_stage "prepare_conditions" \
#     python scripts/diffusion/prepare_conditions_fixed.py \
#         --processed_csv "${PROCESSED_CSV}" \
#         --out_npy "${EXP_DIR}/diffusion/cond.npy" \
#         --cond_cols sex age ymrs_ nboccur_hospitalisation_lt
#         # --cond_cols altman_ fast30 aim_ edulevel age sex
#         # --cond_cols sex arm siteid stprof jobclas lvsbjind hooccur_arret_travail_actuel naisstyp prembrth honeonat mere_structure pere_structure somat_all suncf_cigarettes_lt
        

# run_stage "diffusion_search" \
#     python scripts/diffusion/phased_diffusion_search.py \
#         --latent_npy "${EXP_DIR}/joint_latents/latents_joint.npy" \
#         --parent_root "${EXP_DIR}/diffusion/search" \
#         --phases phase1,phase3 \
#         --processed_csv "${PROCESSED_CSV}" \
#         --cond_npy "${EXP_DIR}/diffusion/cond.npy" \
#         --cond_cardinalities_json "${EXP_DIR}/diffusion/cond_cardinalities.json"

# run_stage "diffusion_run" \
#     python scripts/diffusion/run_diffusion.py \
#         --latent_npy "${EXP_DIR}/joint_latents/latents_joint.npy" \
#         --best_diffusion_json "${EXP_DIR}/diffusion/search/best_phase.json" \
#         --parent_dir "${EXP_DIR}/diffusion/run" \
#         --num_samples 1000 \
#         --use_min_snr \
#         --snr_gamma 5.0 \
#         --correlation_weight 0.0 \
#         --cond_npy "${EXP_DIR}/diffusion/cond.npy" \
#         --cond_cardinalities_json "${EXP_DIR}/diffusion/cond_cardinalities.json" \
#         --cfg_scale 1.5 \
#         --gaussian_parametrization x0

# run_stage "decode_joint_latents" \
#     python scripts/joint_pipeline/decode_joint_latents.py \
#         --processed_csv "${PROCESSED_CSV}" \
#         --latents_joint_path "${EXP_DIR}/diffusion/run/X_num_train.npy" \
#         --joint_config_path "${EXP_DIR}/joint_latents/joint_config.json" \
#         --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
#         --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
#         --out_csv "${EXP_DIR}/diffusion/synthetic_data_full.csv" \
#         --sample_cats \
#         --sample_ords \
#         --cat_temp 1.5 \
#         --ord_temp 1.5 \
#         --decoded_out_csv "${EXP_DIR}/diffusion/synthetic_data_decoded.csv" \
#         --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
#         --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
#         --cat_model_dir "${EXP_DIR}/vae_cat/trained_model" \
#         --cont_model_dir "${EXP_DIR}/vae_continue/trained_model" \
#         --quantile_transformers_pkl  "${PROCESSED_QT}" \
#         --metadata "${PROCESSED_META}"

run_stage "evaluate_synthetic" \
    python scripts/eval/fidelity_eval.py \
        --real "${PROCESSED_CSV}" \
        --synthetic "${EXP_DIR}/diffusion/synthetic_data_full.csv" \
        --out_dir "${EXP_DIR}/diffusion"
echo ""
echo "=============================================================="
echo "All stages completed successfully."
echo "Run name : ${RUN_NAME}"
echo "Outputs  : ${EXP_DIR}/"
echo "Logs     : ${LOG_DIR}/"
echo "=============================================================="
