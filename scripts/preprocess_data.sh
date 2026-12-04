#!/bin/bash
# Turns the raw data from generate_data.sh into training data in data/processed/.
# Run it directly with bash (no GPU needed).
#
#   bash scripts/preprocess_data.sh streams   real streams, every size, in data/processed/streams/:
#       <task>_3d_x_y_z_<N>/streams/            OmniLearned train/val/test (3:1:1), inputs and
#                                               target z-scored with this size's train split
#       <task>_3d_x_y_z_<N>/shared_test10000/   the N=10000 test split, normalized the same way;
#                                               every model of this size is scored on it
#       <task>_3d_x_y_z_<N>/deepsets_dataset.h5 DeepSets' file (raw x, y, z and target)
#   bash scripts/preprocess_data.sh shapes    pretraining data in data/processed/shapes/: 3d_proxy_<shape>_10000/streams
#       for the six shapes (only the longest axis is kept as the target) and
#       3d_x_y_z_eigenvalues_lambda1_10000/streams (from the prog_mass N=10000 streams)
#   bash scripts/preprocess_data.sh           both
#
# Complete data is skipped. Incomplete or old-format data stops the script:
# delete it and rerun. Each dataset is written to a temporary folder and moved
# into place only after src/prepare_data.py succeeds.
#
# Env: TASK (prog_mass | subhalo), DATASET_SIZES (streams; default
# "40 100 300 1000 10000"), DRY_RUN.

REPO_ROOT="${STL_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${REPO_ROOT}/scripts/common.sh"
activate_env

raw="${REPO_ROOT}/data/raw"

# Runs src/prepare_data.py into <data_dir>.tmp, then moves the named items
# into <data_dir>. Items already in <data_dir> that are not named are kept, so
# the OmniLearned and DeepSets data can share one folder.
#   prepare <data_dir> "<items to move>" <prepare_data.py args...>
prepare() {
    local data_dir=$1 items=$2 item
    shift 2
    local tmp_dir="${data_dir}.tmp"
    run rm -rf "${tmp_dir}"
    run python "${REPO_ROOT}/src/prepare_data.py" --output_dir "${tmp_dir}" "$@"
    run mkdir -p "${data_dir}"
    for item in ${items}; do
        run mv "${tmp_dir}/${item}" "${data_dir}/"
    done
    run rm -rf "${tmp_dir}"
}

preprocess_streams() {
    local n raw_file data_dir
    local shared_test_raw="${raw}/streams/${task_raw_prefix}_${eval_dataset_size}.h5"
    list_or_default sizes DATASET_SIZES 40 100 300 1000 10000
    for n in "${sizes[@]}"; do
        raw_file="${raw}/streams/${task_raw_prefix}_${n}.h5"
        data_dir="$(processed_dir "${task_dir_prefix}${target_columns}_${n}")"
        echo "=== ${task_dir_prefix}${target_columns}_${n}"

        if require_downstream_data "${data_dir}" 2>/dev/null; then
            echo "[skip] OmniLearned data is complete"
        elif [[ -e "${data_dir}/streams" || -e "${data_dir}/shared_test10000" ]]; then
            echo "Error: incomplete or old-format data in ${data_dir};" \
                 "delete ${data_dir}/streams and ${data_dir}/shared_test10000 and rerun" >&2
            exit 1
        else
            prepare "${data_dir}" "streams shared_test10000" \
                --input_raw "${raw_file}" --dataset_size "${n}" --task "${task}" \
                --target_model omnilearned --target_columns "${target_columns}" \
                --shared_test_raw "${shared_test_raw}"
        fi

        if [[ -f "${data_dir}/deepsets_dataset.h5" ]]; then
            echo "[skip] DeepSets data exists"
        else
            prepare "${data_dir}" "deepsets_dataset.h5" \
                --input_raw "${raw_file}" --dataset_size "${n}" --task "${task}" \
                --target_model deepsets --target_columns "${target_columns}"
        fi
    done
}

preprocess_shapes() {
    local proxy column data_dir raw_file
    for proxy in "${all_proxies[@]}"; do
        column="$(proxy_column "${proxy}")"
        data_dir="$(processed_dir "${column}_10000")"
        echo "=== ${column}_10000"
        if require_proxy_data "${data_dir}" 2>/dev/null; then
            echo "[skip] complete"
            continue
        elif [[ -e "${data_dir}/streams" ]]; then
            echo "Error: incomplete data in ${data_dir}/streams; delete it and rerun" >&2
            exit 1
        fi
        if [[ "${proxy}" == eigen_lambda* ]]; then
            # Same streams and split as the prog_mass N=10000 data, with the
            # stream's K-th PCA scale as the target.
            require_downstream_data "$(processed_dir "prog_mass_${target_columns}_10000")"
            run python "${REPO_ROOT}/src/make_eigen_lambda_from_streams.py" --index "${proxy#eigen_lambda}"
            continue
        fi
        raw_file="${raw}/${column}/${column}_10000.h5"
        if [[ ! -f "${raw_file}" ]]; then
            echo "Error: ${raw_file} not found; run scripts/generate_data.sh shapes first" >&2
            exit 1
        fi
        prepare "${data_dir}" "streams" \
            --input_raw "${raw_file}" --dataset_size 10000 \
            --target_model omnilearned --target_columns "${column}"
    done
}

case "${1:-all}" in
    streams) preprocess_streams ;;
    shapes) preprocess_shapes ;;
    all)     preprocess_streams; preprocess_shapes ;;
    *) echo "Usage: bash scripts/preprocess_data.sh [streams|shapes|all]" >&2; exit 1 ;;
esac
