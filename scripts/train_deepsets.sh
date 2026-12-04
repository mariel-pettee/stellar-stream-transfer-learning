#!/bin/bash
#SBATCH -A m4474
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=jianhao.wu@wisc.edu
#
# Trains the DeepSets baseline (src/main.py, hidden width 1024: 1,252,481
# parameters), then runs evaluate_run.sh on it. Run it with bash; it submits
# itself as an array job, one run_<idx>/ per seed (0-2).
#
#   bash scripts/train_deepsets.sh
#
# Output: runs/<task>_3d_x_y_z_<N>/deepsets<MODEL_SUFFIX>/run_<idx>/.
# Data:   data/processed/streams/<task>_3d_x_y_z_<N>/deepsets_dataset.h5.
#
# A run_<idx> that already has a checkpoint is refused, unless:
#   RESUME=1  continue it from checkpoints/checkpoint_latest.pth (e.g. after a timeout)
#   FORCE=1   delete it and train from scratch
#
# Env:
#   TASK          prog_mass (default) | subhalo
#   DATASET_SIZE  default 1000
#   EPOCHS        default 100 (EPOCH_NUM is also read)
#   LR, BATCH_SIZE, HIDDEN_DIM   default 1e-3, 32, 1024
#   MODEL_SUFFIX  appended to the model folder and job name, e.g. _lr5e-4
#   SBATCH_QOS, SBATCH_TIME, SBATCH_ARRAY   override the job defaults
#   LOCAL=1       train in this shell instead of submitting; RUN_IDX picks the run (default 0)
#   DRY_RUN=1     print the commands instead of running them

REPO_ROOT="${STL_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${REPO_ROOT}/scripts/common.sh"

dataset_size=${DATASET_SIZE:-1000}
suffix=${MODEL_SUFFIX:-}
data_name="${task_dir_prefix}${target_columns}_${dataset_size}"
h5_file="$(processed_dir "${data_name}")/deepsets_dataset.h5"
model_dir="${REPO_ROOT}/runs/${data_name}/deepsets${suffix}"

if [[ ! -f "${h5_file}" ]]; then
    echo "Error: ${h5_file} not found; make it with scripts/preprocess_data.sh streams" >&2
    exit 1
fi

# ---- Submit step.
if [[ -z "${STL_IN_JOB:-}" && -z "${LOCAL:-}" ]]; then
    job_limits deepsets "${dataset_size}"
    echo "[submit] ds_3d_xyz${suffix} -> ${model_dir}"
    submit_self "${model_dir}" "${sbatch_limits[@]}" --job-name="ds_3d_xyz${suffix}" \
        "${REPO_ROOT}/scripts/train_deepsets.sh"
    exit
fi

# ---- Job step (or LOCAL=1): train and evaluate one run.
activate_env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ -n "${LOCAL:-}" ]]; then
    idx=${RUN_IDX:-0}
else
    idx=${SLURM_ARRAY_TASK_ID:-0}
fi
run_dir="${model_dir}/run_${idx}"
epochs=${EPOCHS:-${EPOCH_NUM:-100}}
lr=${LR:-1e-3}
echo "run ${run_dir}: epochs ${epochs}, lr ${lr}, hidden_dim ${HIDDEN_DIM:-1024}"

resume_flag=()
if [[ -f "${run_dir}/checkpoints/checkpoint_latest.pth" ]]; then
    if [[ "${RESUME:-}" == 1 && "${FORCE:-}" == 1 ]]; then
        echo "Error: set only one of RESUME=1 and FORCE=1." >&2; exit 1
    elif [[ "${RESUME:-}" == 1 ]]; then
        echo "RESUME=1: continuing run_${idx} from its latest checkpoint."
        resume_flag=(--resume)
    elif [[ "${FORCE:-}" == 1 ]]; then
        echo "FORCE=1: deleting run_${idx} and training from scratch."
        run rm -rf "${run_dir}"
    else
        echo "Error: ${run_dir} already has a checkpoint. Set RESUME=1 to continue it," \
             "FORCE=1 to retrain it, or a MODEL_SUFFIX to write somewhere else." >&2
        exit 1
    fi
fi

run mkdir -p "${run_dir}"
[[ -n "${DRY_RUN:-}" ]] || cd "${run_dir}"
run python "${REPO_ROOT}/src/main.py" \
    --h5_file "${h5_file}" \
    --run_idx "${idx}" \
    --epochs "${epochs}" \
    --batch_size "${BATCH_SIZE:-32}" \
    --input_dim 3 \
    --hidden_dim "${HIDDEN_DIM:-1024}" \
    --lr "${lr}" \
    "${resume_flag[@]}"

bash "${REPO_ROOT}/scripts/evaluate_run.sh" "${run_dir}" \
    || echo "Warning: evaluate_run.sh failed (training is done; rerun: bash scripts/evaluate_run.sh ${run_dir})" >&2
echo "Run completed: ${run_dir}"
