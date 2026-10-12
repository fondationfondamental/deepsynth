#!/usr/bin/env bash
# ==============================================================================
# run_pipeline.sh
# Runs every pipeline stage sequentially, in dependency order.
#
# Nothing is hardcoded: pass the settings as flags and/or in a config file.
#
#   bash run_pipeline.sh --run-name lou --input-csv data/Data_lou/data.csv \
#                        --z-dim 64 --target-kld 2.0
#   bash run_pipeline.sh --config run.config
#
# Run `bash run_pipeline.sh --help` for details.
# ==============================================================================

set -euo pipefail  # stop on first error, undefined var, or failed pipe

export PYTHONPATH=.

usage () {
    cat <<'USAGE'
Usage:
  bash run_pipeline.sh --run-name NAME --input-csv FILE --z-dim N --target-kld X
  bash run_pipeline.sh --config FILE [any flag below to override the config]

Required settings (no defaults):
  --run-name NAME     Name of this run. Outputs go to experiments/DATE_NAME/, processed data
                      to data/BP_processed_NAME.csv. Letters, digits, _ and - only.
  --input-csv FILE    Raw merged CSV (row 0 = names, row 1 = types, then patients).
  --z-dim N           Latent dimension of the VAEs (positive integer).
  --target-kld X      Target KLD of the VAEs (positive number).

Options:
  --config FILE       File with lines KEY=VALUE using the keys RUN_NAME,
                      INPUT_CSV, Z_DIM, TARGET_KLD. See run.config.example.
                      Flags override values from the config file.
  -h, --help          Show this help.
USAGE
}

die () {
    echo "ERROR: $*" >&2
    echo "Run 'bash run_pipeline.sh --help' for usage." >&2
    exit 2
}

# ------------------------------------------------------------------------------
# Settings: filled from --config and/or flags, validated below
# ------------------------------------------------------------------------------
RUN_NAME=""
INPUT_CSV=""
Z_DIM=""
TARGET_KLD=""
CONFIG=""
CLI_RUN_NAME=""
CLI_INPUT_CSV=""
CLI_Z_DIM=""
CLI_TARGET_KLD=""

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage; exit 0 ;;
        --run-name|--input-csv|--z-dim|--target-kld|--config)
            [ $# -ge 2 ] || die "$1 needs a value."
            case "$1" in
                --run-name)   CLI_RUN_NAME="$2" ;;
                --input-csv)  CLI_INPUT_CSV="$2" ;;
                --z-dim)      CLI_Z_DIM="$2" ;;
                --target-kld) CLI_TARGET_KLD="$2" ;;
                --config)     CONFIG="$2" ;;
            esac
            shift 2 ;;
        *)
            die "Unknown argument: $1" ;;
    esac
done

# Config file first, then flags override it.
if [ -n "$CONFIG" ]; then
    [ -f "$CONFIG" ] || die "Config file not found: $CONFIG"
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"                                            # drop comments
        line="$(printf '%s' "$line" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
        [ -z "$line" ] && continue
        case "$line" in *=*) ;; *) die "$CONFIG: invalid line (expected KEY=VALUE): $line" ;; esac
        key="$(printf '%s' "${line%%=*}" | sed 's/[[:space:]]*$//')"
        val="$(printf '%s' "${line#*=}" | sed 's/^[[:space:]]*//;s/^["'\'']//;s/["'\'']$//')"
        case "$key" in
            RUN_NAME|INPUT_CSV|Z_DIM|TARGET_KLD) printf -v "$key" '%s' "$val" ;;
            *) die "$CONFIG: unknown key '$key' (allowed: RUN_NAME, INPUT_CSV, Z_DIM, TARGET_KLD)" ;;
        esac
    done < "$CONFIG"
fi
[ -n "$CLI_RUN_NAME" ]   && RUN_NAME="$CLI_RUN_NAME"
[ -n "$CLI_INPUT_CSV" ]  && INPUT_CSV="$CLI_INPUT_CSV"
[ -n "$CLI_Z_DIM" ]      && Z_DIM="$CLI_Z_DIM"
[ -n "$CLI_TARGET_KLD" ] && TARGET_KLD="$CLI_TARGET_KLD"

# Validation: report everything that is missing at once.
missing=""
[ -n "$RUN_NAME" ]   || missing="$missing --run-name"
[ -n "$INPUT_CSV" ]  || missing="$missing --input-csv"
[ -n "$Z_DIM" ]      || missing="$missing --z-dim"
[ -n "$TARGET_KLD" ] || missing="$missing --target-kld"
[ -z "$missing" ] || die "Missing required setting(s):$missing"

printf '%s' "$RUN_NAME" | grep -Eq '^[A-Za-z0-9_-]+$' \
    || die "--run-name '$RUN_NAME' is invalid: use only letters, digits, _ and -."
[ -f "$INPUT_CSV" ] \
    || die "--input-csv: file not found: $INPUT_CSV"
printf '%s' "$Z_DIM" | grep -Eq '^[1-9][0-9]*$' \
    || die "--z-dim '$Z_DIM' is invalid: expected a positive integer (e.g. 64)."
printf '%s' "$TARGET_KLD" | grep -Eq '^[0-9]+(\.[0-9]+)?$' \
    || die "--target-kld '$TARGET_KLD' is invalid: expected a number (e.g. 2.0)."

# Everything below is derived from the settings above.
PROCESSED_CSV="data/BP_processed_${RUN_NAME}.csv"
PROCESSED_META="data/BP_processed_metadata_${RUN_NAME}.json"
PROCESSED_QT="data/BP_processed_quantile_transformers_${RUN_NAME}.pkl"
# Every intermediate/output file lives in experiments/<date>_<run-name>/
# (a numeric suffix is added if that folder already exists, so runs never mix).
EXP_DIR="experiments/$(date +%Y-%m-%d)_${RUN_NAME}"
suffix=2
while [ -e "$EXP_DIR" ]; do
    EXP_DIR="experiments/$(date +%Y-%m-%d)_${RUN_NAME}_${suffix}"
    suffix=$((suffix + 1))
done

echo "Run name   : ${RUN_NAME}"
echo "Input CSV  : ${INPUT_CSV}"
echo "Z_DIM      : ${Z_DIM}"
echo "TARGET_KLD : ${TARGET_KLD}"
echo "Experiment : ${EXP_DIR}/"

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

# ------------------------------------------------------------------------------
# 0. Preprocessing
# ------------------------------------------------------------------------------
run_stage "prepare_processed" \
    python scripts/preprocessing/build_dataset_single_csv.py \
        --input_csv "${INPUT_CSV}" \
        --output_csv "${PROCESSED_CSV}" \
        --output_meta "${PROCESSED_META}" \
        --output_qt "${PROCESSED_QT}"

# ------------------------------------------------------------------------------
# 1. VAE cat/ord
# ------------------------------------------------------------------------------
run_stage "vae_cat_search" \
    python scripts/vae_cat/phased_search.py \
        --processed_csv "${PROCESSED_CSV}" \
        --phases phase1,phase2,phase3,phase4 \
        --results_csv "${EXP_DIR}/vae_cat/phased_search_results.csv" \
        --best_config "${EXP_DIR}/vae_cat/best_vae_config.json" \
        --z_dim ${Z_DIM} \
        --target_kld ${TARGET_KLD}

run_stage "vae_cat_train" \
    python scripts/vae_cat/run_training.py \
        --processed_csv "${PROCESSED_CSV}" \
        --best_config "${EXP_DIR}/vae_cat/best_vae_config.json" \
        --results_csv "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --output_dir "${EXP_DIR}/vae_cat/trained_model"

run_stage "vae_cat_decode" \
    python scripts/vae_cat/decode_latents_VAE.py \
        --metrics_csv "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --processed "${PROCESSED_CSV}" \
        --output "${EXP_DIR}/vae_cat/reconstructed_cat.csv" \
        --model_dir "${EXP_DIR}/vae_cat/trained_model" \
        --train_config "${EXP_DIR}/vae_cat/trained_model/train_config.json"

# ------------------------------------------------------------------------------
# 2. VAE continue
# ------------------------------------------------------------------------------
run_stage "vae_continue_search" \
    python scripts/vae_continue/phased_search.py \
        --processed_csv "${PROCESSED_CSV}" \
        --phases phase1,phase2,phase3,phase4 \
        --results_csv "${EXP_DIR}/vae_continue/phased_search_results.csv" \
        --best_config "${EXP_DIR}/vae_continue/best_vae_config.json"

run_stage "vae_continue_train" \
    python scripts/vae_continue/run_training.py \
        --processed_csv "${PROCESSED_CSV}" \
        --best_config "${EXP_DIR}/vae_continue/best_vae_config.json" \
        --results_csv "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --output_dir "${EXP_DIR}/vae_continue/trained_model"

run_stage "vae_continue_decode" \
    python scripts/vae_continue/decode_latents_VAE.py \
        --metrics_csv "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --processed "${PROCESSED_CSV}" \
        --output "${EXP_DIR}/vae_continue/reconstructed_cont.csv" \
        --model_dir "${EXP_DIR}/vae_continue/trained_model" \

# ------------------------------------------------------------------------------
# 3. Joint latents / fusion
# ------------------------------------------------------------------------------
run_stage "copy_latents" \
    python scripts/joint_pipeline/encode_joint_latents.py \
        --data_csv "${PROCESSED_CSV}" \
        --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --out_dir "${EXP_DIR}/joint_latents" \
        --no_cross_attention \
        --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
        --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \

run_stage "train_fusion" \
    python scripts/joint_pipeline/train_fusion.py \
        --cat_latents "${EXP_DIR}/joint_latents/latents_cat.npy" \
        --cont_latents "${EXP_DIR}/joint_latents/latents_cont.npy" \
        --output_dir "${EXP_DIR}/joint_latents" \
        --hidden_dim 128 \
        --dropout 0.1 \
        --epochs 300 \
        --batch_size 256 \
        --lr 3e-4 \
        --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv"

# 3b. No-cross-attention baseline (encode + reconstruct)
run_stage "encode_nocross" \
    python scripts/joint_pipeline/encode_joint_latents.py \
        --data_csv "${PROCESSED_CSV}" \
        --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --out_dir "${EXP_DIR}/joint_latents_nocross" \
        --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
        --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
        --no_cross_attention

run_stage "reconstruct_nocross" \
    python scripts/joint_pipeline/decode_joint_latents.py \
        --latents_joint_path "${EXP_DIR}/joint_latents_nocross/latents_joint.npy" \
        --joint_config_path "${EXP_DIR}/joint_latents_nocross/joint_config.json" \
        --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --out_csv "${EXP_DIR}/joint_latents_nocross/reconstructed_nocross.csv" \
        --processed_csv "${PROCESSED_CSV}" \
        --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
        --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
        --quantile_transformers_pkl "${PROCESSED_QT}" \
        --cat_model_dir "${EXP_DIR}/vae_cat/trained_model" \
        --cont_model_dir "${EXP_DIR}/vae_continue/trained_model"

# 3c. With fusion (cross-attention)
run_stage "encode_joint_latents" \
    python scripts/joint_pipeline/encode_joint_latents.py \
        --data_csv "${PROCESSED_CSV}" \
        --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --out_dir "${EXP_DIR}/joint_latents" \
        --use_cross_attention \
        --fusion_checkpoint "${EXP_DIR}/joint_latents/fusion_checkpoint.pth" \
        --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
        --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \

run_stage "reconstruct_joint_latents" \
    python scripts/joint_pipeline/decode_joint_latents.py \
        --latents_joint_path "${EXP_DIR}/joint_latents/latents_joint.npy" \
        --joint_config_path "${EXP_DIR}/joint_latents/joint_config.json" \
        --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --out_csv "${EXP_DIR}/joint_latents/reconstructed_joint.csv" \
        --processed_csv "${PROCESSED_CSV}" \
        --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
        --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
        --cat_model_dir "${EXP_DIR}/vae_cat/trained_model" \
        --cont_model_dir "${EXP_DIR}/vae_continue/trained_model"

# ------------------------------------------------------------------------------
# 4. Diffusion
# ------------------------------------------------------------------------------
run_stage "prepare_conditions" \
    python scripts/diffusion/prepare_conditions_fixed.py \
        --processed_csv "${PROCESSED_CSV}" \
        --out_npy "${EXP_DIR}/diffusion/cond.npy" \
        --cond_cols sex arm siteid stprof jobclas lvsbjind hooccur_arret_travail_actuel naisstyp prembrth honeonat mere_structure pere_structure somat_all suncf_cigarettes_lt
        # --cond_cols sex age ymrs_ nboccur_hospitalisation_lt
        # --cond_cols altman_ fast30 aim_ edulevel age sex
        

run_stage "diffusion_search" \
    python scripts/diffusion/phased_diffusion_search.py \
        --latent_npy "${EXP_DIR}/joint_latents/latents_joint.npy" \
        --parent_root "${EXP_DIR}/diffusion/search" \
        --phases phase1,phase3 \
        --processed_csv "${PROCESSED_CSV}" \
        --cond_npy "${EXP_DIR}/diffusion/cond.npy" \
        --cond_cardinalities_json "${EXP_DIR}/diffusion/cond_cardinalities.json"

run_stage "diffusion_run" \
    python scripts/diffusion/run_diffusion.py \
        --latent_npy "${EXP_DIR}/joint_latents/latents_joint.npy" \
        --best_diffusion_json "${EXP_DIR}/diffusion/search/best_phase.json" \
        --parent_dir "${EXP_DIR}/diffusion/run" \
        --num_samples 1000 \
        --use_min_snr \
        --snr_gamma 5.0 \
        --correlation_weight 0.0 \
        --cond_npy "${EXP_DIR}/diffusion/cond.npy" \
        --cond_cardinalities_json "${EXP_DIR}/diffusion/cond_cardinalities.json" \
        --cfg_scale 1.5 \
        --gaussian_parametrization x0

run_stage "decode_joint_latents" \
    python scripts/joint_pipeline/decode_joint_latents.py \
        --processed_csv "${PROCESSED_CSV}" \
        --latents_joint_path "${EXP_DIR}/diffusion/run/X_num_train.npy" \
        --joint_config_path "${EXP_DIR}/joint_latents/joint_config.json" \
        --vae_cat_metrics "${EXP_DIR}/vae_cat/BP_run_metrics.csv" \
        --vae_cont_metrics "${EXP_DIR}/vae_continue/BP_run_metrics.csv" \
        --out_csv "${EXP_DIR}/diffusion/synthetic_data_full.csv" \
        --sample_cats \
        --sample_ords \
        --cat_temp 1.5 \
        --ord_temp 1.5 \
        --decoded_out_csv "${EXP_DIR}/diffusion/synthetic_data_decoded.csv" \
        --checkpoint_cat "${EXP_DIR}/vae_cat/trained_model/vae_run3_vae.pth" \
        --checkpoint_cont "${EXP_DIR}/vae_continue/trained_model/vae_run3_vae.pth" \
        --cat_model_dir "${EXP_DIR}/vae_cat/trained_model" \
        --cont_model_dir "${EXP_DIR}/vae_continue/trained_model" \
        --quantile_transformers_pkl  "${PROCESSED_QT}" \
        --metadata "${PROCESSED_META}"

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
