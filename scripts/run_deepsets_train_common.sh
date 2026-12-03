#!/bin/bash

set -euo pipefail

# Index into submit_training_variant.sh's TARGET_COLUMNS list; 3d_x_y_z is the
# only input, so it is always 0.
DATA_IDX=${1:?Error: please provide index 0}
if [[ "$DATA_IDX" != "0" ]]; then
    echo "Error: DATA_IDX must be 0 (3d_x_y_z), got '$DATA_IDX'" >&2
    exit 1
fi

SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
BASE_IDX=${BASE_IDX:-0}
CURRENT_IDX=$((BASE_IDX + SLURM_ARRAY_TASK_ID))

INPUT_DIM=3  # x, y, z
# This runs in the model folder, runs/<dataset>/<model>; the data is data/processed/<dataset>/.
REPO_ROOT="$(cd ../../.. && pwd)"
H5_FILE=${H5_FILE:-${REPO_ROOT}/data/processed/$(basename "$(cd .. && pwd)")/deepsets_dataset.h5}
# EPOCH_NUM is the name the OmniLearned submission scripts use; accept either.
EPOCHS=${EPOCHS:-${EPOCH_NUM:-100}}
BATCH_SIZE=${BATCH_SIZE:-32}
HIDDEN_DIM=${HIDDEN_DIM:-1024}
# main.py's own default; set LR (with a matching MODEL_SUFFIX, e.g. _lr5e-4)
# for an lr variant.
LR=${LR:-1e-3}

echo "Starting Array Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Running experiment with run_idx: ${CURRENT_IDX}"
echo "Using hidden_dim: ${HIDDEN_DIM}"
echo "Using lr: ${LR}"

# An existing checkpoint means this run_N already has results -- either a
# finished run, or one that was cut off. Continuing it silently (the old
# behaviour) would change a finished run in place, and retraining silently
# would overwrite it, so require an explicit choice:
#   RESUME=1  continue from checkpoints/checkpoint_latest.pth (e.g. after a timeout)
#   FORCE=1   delete this run_N and train from scratch
RESUME_FLAG=""
if [[ -f "./run_${CURRENT_IDX}/checkpoints/checkpoint_latest.pth" ]]; then
    if [[ "${RESUME:-}" == 1 && "${FORCE:-}" == 1 ]]; then
        echo "Error: set only one of RESUME=1 and FORCE=1." >&2
        exit 1
    elif [[ "${RESUME:-}" == 1 ]]; then
        echo "RESUME=1: continuing run_${CURRENT_IDX} from its latest checkpoint."
        RESUME_FLAG="--resume"
    elif [[ "${FORCE:-}" == 1 ]]; then
        echo "FORCE=1: deleting run_${CURRENT_IDX} and training from scratch."
        rm -rf "./run_${CURRENT_IDX}"
    else
        echo "Error: run_${CURRENT_IDX} already has a checkpoint ($(pwd)/run_${CURRENT_IDX})." >&2
        echo "Refusing to touch it. Set RESUME=1 to continue it, or FORCE=1 to retrain it," >&2
        echo "or use a different MODEL_SUFFIX / SBATCH_ARRAY to write somewhere else." >&2
        exit 1
    fi
fi

mkdir -p "./run_${CURRENT_IDX}"
cd "./run_${CURRENT_IDX}"

python "${REPO_ROOT}/src/main.py" \
    --h5_file "$H5_FILE" \
    --run_idx "$CURRENT_IDX" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --input_dim "${INPUT_DIM}" \
    --hidden_dim "$HIDDEN_DIM" \
    --lr "$LR" \
    $RESUME_FLAG

echo "Shared-test evaluation and bootstrap"
RUN_DIR="$(pwd)" FORCE=1 bash "${REPO_ROOT}/scripts/eval_shared_test10000.sh" \
    && python "${REPO_ROOT}/src/compute_bootstrap_shared_test.py" --run_dir "$(pwd)" \
    || echo "Warning: shared-test evaluation failed (non-fatal; rerun it with scripts/eval_shared_test10000.sh)" >&2

echo "Job finished for run_${CURRENT_IDX} at $(date)"
