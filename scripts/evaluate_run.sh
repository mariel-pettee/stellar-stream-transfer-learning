#!/bin/bash
# Evaluates trained runs. Run it directly with bash; OmniLearned runs need a GPU
# node, everything else runs on a CPU. The training scripts call it on each
# run when training ends, so it is needed only to redo or catch up.
#
#   bash scripts/evaluate_run.sh <run_dir>...   evaluate these runs (always redone)
#   bash scripts/evaluate_run.sh all            every finished run under runs/ for TASK,
#                                               plus the proxy pretrains; runs already
#                                               evaluated are skipped unless FORCE=1
#   bash scripts/evaluate_run.sh baselines      fit and score the two non-ML baselines,
#                                               average and eigenvalue_regression
#
# A run_dir is runs/<dataset>/<model>/run_<idx>. For each run:
#   OmniLearned  results/loss_history.csv from its own test split (raw units),
#                then a single-process `omnilearned evaluate` on shared_test10000
#   DeepSets     src/eval_deepsets_shared_test.py on the N=10000 test split
#   all models   shared_test10000/bootstrap.csv (src/compute_bootstrap_shared_test.py):
#                the test MSE and its bootstrap std over the shared test streams
# A proxy pretrain gets only the first step.
#
# Env: TASK (all, baselines), DATASET_SIZES (baselines; default "40 100 300 1000"),
# N_BOOT (default 1000), FORCE, DRY_RUN.

REPO_ROOT="${STL_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${REPO_ROOT}/scripts/common.sh"
activate_env

shared="shared_test${eval_dataset_size}"
n_boot=${N_BOOT:-1000}

bootstrap() {
    run python "${REPO_ROOT}/src/compute_bootstrap_shared_test.py" --run_dir "$1" --n_boot "${n_boot}"
}

# The model size an OmniLearned run was trained with (hparams.json; small if missing).
model_size_of() {
    python -c 'import json, sys
try:
    print(json.load(open(sys.argv[1]))["omnilearned_params"]["model_size"]["value"])
except (OSError, KeyError, ValueError):
    print("small")' "$1/hparams.json"
}

# Whether a run has finished training: OmniLearned writes its own-test
# outputs, and DeepSets its loss history, only at the end of the job.
is_finished() {
    case "$1" in
        */deepsets*/run_*) [[ -f "$1/results/loss_history.csv" ]] ;;
        *)                 compgen -G "$1/outputs__streams_*.npz" > /dev/null ;;
    esac
}

evaluate_one() {
    local run_dir model dataset data_dir run_task idx stats_args=()
    run_dir="$(cd "$1" && pwd)"
    model="$(basename "$(dirname "${run_dir}")")"
    dataset="$(basename "$(dirname "$(dirname "${run_dir}")")")"
    data_dir="${REPO_ROOT}/data/processed/${dataset}"
    idx="${run_dir##*/run_}"
    case "${dataset}" in
        prog_mass_*) run_task=prog_mass ;;
        subhalo_*)   run_task=subhalo ;;
        *)           run_task="" ;;   # a proxy pretrain
    esac
    echo "=== ${run_dir#"${REPO_ROOT}/"}"

    case "${model}" in
        average*|eigenvalue_regression*)
            bootstrap "${run_dir}" || return 1
            return ;;
        deepsets*)
            run python "${REPO_ROOT}/src/eval_deepsets_shared_test.py" \
                --repo_root "${REPO_ROOT}" --target_columns "${target_columns}" --task "${run_task}" \
                --dataset_size "${dataset##*_}" --target_model "${model}" --run_idx "${idx}" \
                --eval_dataset_size "${eval_dataset_size}" || return 1
            bootstrap "${run_dir}" || return 1
            return ;;
    esac

    # OmniLearned. Its predictions are of the z-scored target; the summary maps
    # them back to raw units with the train-split stats.
    if [[ -n "${run_task}" ]]; then
        stats_args=(--target_stats "${data_dir}/streams/target_stats.npz")
    fi
    run mkdir -p "${run_dir}/results"
    # Not fatal: the shared-test steps below do not need it.
    run python "${REPO_ROOT}/src/omnilearned_summary.py" \
        --json_path "${run_dir}/training_.json" \
        --npz_glob "${run_dir}/outputs__streams_*.npz" \
        --output_csv "${run_dir}/results/loss_history.csv" \
        "${stats_args[@]}" || echo "Warning: own-test summary failed for ${run_dir}" >&2
    if [[ -z "${run_task}" ]]; then
        return 0
    fi

    if [[ ! -f "${run_dir}/best_model_.pt" ]]; then
        echo "Error: no checkpoint ${run_dir}/best_model_.pt" >&2
        return 1
    fi
    require_downstream_data "${data_dir}" || return 1
    # The shared test split as preprocess_data.sh copied it into this size's
    # folder: inputs normalized with this size's stats, as in training.
    run rm -rf "${run_dir:?}/${shared}"
    run mkdir -p "${run_dir}/${shared}"
    (
        cd "${run_dir}"
        # One process: a single forward pass is not worth 4-GPU DDP. OmniLearned
        # still reads these variables.
        export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost
        export MASTER_PORT=$(( 15000 + ($$ % 15000) ))
        run omnilearned evaluate -i ./ -o "./${shared}/" --save-tag "" \
            --dataset streams --path "${data_dir}/${shared}" --size "$(model_size_of "${run_dir}")" \
            --num-classes 1 --num-feat 3 --num-coord 3 --mode regression --batch 4 \
            --local-interaction --interaction-type astro
    ) || return 1
    run python "${REPO_ROOT}/src/omnilearned_summary.py" \
        --json_path "${run_dir}/training_.json" \
        --npz_glob "${run_dir}/${shared}/outputs__streams_*.npz" \
        --output_csv "${run_dir}/${shared}/loss_history.csv" \
        "${stats_args[@]}" || return 1
    bootstrap "${run_dir}" || return 1
}

evaluate_all() {
    local run_dir done_file failed=0
    shopt -s nullglob
    for run_dir in "${REPO_ROOT}"/runs/"${task_dir_prefix}${target_columns}"_*/*/run_* \
                   "${REPO_ROOT}"/runs/{3d_proxy_,3d_x_y_z_eigenvalues_}*/*/run_*; do
        case "${run_dir}" in
            */average*/*|*/eigenvalue_regression*/*) continue ;;   # see: baselines
        esac
        if ! is_finished "${run_dir}"; then
            echo "[skip] not finished: ${run_dir#"${REPO_ROOT}/"}"
            continue
        fi
        case "${run_dir}" in
            */runs/"${task_dir_prefix}"*) done_file="${run_dir}/${shared}/bootstrap.csv" ;;
            *)                            done_file="${run_dir}/results/loss_history.csv" ;;
        esac
        if [[ -f "${done_file}" && -z "${FORCE:-}" ]]; then
            echo "[done] ${run_dir#"${REPO_ROOT}/"}"
            continue
        fi
        evaluate_one "${run_dir}" || { echo "Error: evaluation failed for ${run_dir}" >&2; failed=1; }
    done
    return "${failed}"
}

evaluate_baselines() {
    local n data_name raw="${REPO_ROOT}/data/raw/streams"
    list_or_default sizes DATASET_SIZES 40 100 300 1000
    for n in "${sizes[@]}"; do
        data_name="${task_dir_prefix}${target_columns}_${n}"
        echo "=== baselines, ${data_name}"
        run python "${REPO_ROOT}/src/run_average.py" --target_columns "${target_columns}" \
            --task "${task}" --dataset_size "${n}" --eval_dataset_size "${eval_dataset_size}"
        run python "${REPO_ROOT}/src/eigenvalue_regression.py" \
            --input_raw "${raw}/${task_raw_prefix}_${n}.h5" \
            --output_dir "${REPO_ROOT}/runs/${data_name}/eigenvalue_regression/run_0" \
            --eval_input_raw "${raw}/${task_raw_prefix}_${eval_dataset_size}.h5" \
            --eval_dataset_size "${eval_dataset_size}"
        bootstrap "${REPO_ROOT}/runs/${data_name}/average/run_0"
        bootstrap "${REPO_ROOT}/runs/${data_name}/eigenvalue_regression/run_0"
    done
}

case "${1:-}" in
    "") sed -n '/^#   bash/p' "${REPO_ROOT}/scripts/evaluate_run.sh" >&2; exit 1 ;;
    all)       evaluate_all ;;
    baselines) evaluate_baselines ;;
    *)
        failed=0
        for run_dir in "$@"; do
            evaluate_one "${run_dir}" || { echo "Error: evaluation failed for ${run_dir}" >&2; failed=1; }
        done
        exit "${failed}" ;;
esac
