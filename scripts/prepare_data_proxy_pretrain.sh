#!/bin/bash
#SBATCH -A m4474
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --qos=debug
#SBATCH --time=00:30:00
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --job-name=prepare_data_proxy_pretrain
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=jianhao.wu@wisc.edu

# Makes the six synthetic proxies' pretraining data, in two steps per proxy:
#   1) raw:       prepare_data.py --generate_proxy draws the point clouds and targets into
#                 data/raw/<proxy>/<proxy>_<size>.h5 (skipped if the file exists)
#   2) processed: prepare_data.py splits it 3:1:1 and normalizes it into
#                 data/processed/<proxy>_<size>/streams
# The three anisotropic proxies have three targets in their raw file; processing keeps
# only the longest axis (column 0; see PROXY_TARGET_COLUMN in src/prepare_data.py).
# The eigen proxy is not made here: src/make_eigen_lambda_from_streams.py
# builds it from the N=10000 finetune data.

set -euo pipefail

echo "===== Script Content ====="
cat "$0"
echo "===== End of Script ====="

module load conda
mamba activate stream_transfer_learning

export HDF5_USE_FILE_LOCKING=FALSE

target_columns_default=(
    "3d_proxy_cube"
    "3d_proxy_bounded_ball"
    "3d_proxy_gaussian_ball"
    "3d_proxy_box"
    "3d_proxy_bounded_ellipsoid"
    "3d_proxy_gaussian_ellipsoid"
)
dataset_sizes_default=(10000)

if [[ -n "${TARGET_COLUMNS:-}" ]]; then
    read -r -a target_columns <<< "${TARGET_COLUMNS}"
else
    target_columns=("${target_columns_default[@]}")
fi

if [[ -n "${DATASET_SIZES:-}" ]]; then
    read -r -a dataset_sizes <<< "${DATASET_SIZES}"
else
    dataset_sizes=("${dataset_sizes_default[@]}")
fi


# sbatch copies the script to a spool dir, breaking BASH_SOURCE; fall back to SLURM_SUBMIT_DIR.
_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)" || _script_dir=""
if [[ -n "${_script_dir}" && -f "${_script_dir}/../src/prepare_data.py" ]]; then
    script_dir="${_script_dir}"
    repo_dir="$(cd "${script_dir}/.." && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/../src/prepare_data.py" ]]; then
    script_dir="${SLURM_SUBMIT_DIR}"
    repo_dir="$(cd "${script_dir}/.." && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/src/prepare_data.py" ]]; then
    repo_dir="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
    script_dir="${repo_dir}/scripts"
else
    echo "ERROR: cannot locate repo_dir (src/prepare_data.py not found)" >&2
    exit 1
fi

for dataset_size in "${dataset_sizes[@]}"; do
    for target_column in "${target_columns[@]}"; do
        input_raw="${repo_dir}/data/raw/${target_column}/${target_column}_${dataset_size}.h5"
        if [[ ! -f "${input_raw}" ]]; then
            echo "Generating raw proxy ${target_column}, size=${dataset_size}"
            python "${repo_dir}/src/prepare_data.py" \
                --generate_proxy "${target_column}" \
                --dataset_size "${dataset_size}" \
                --output_raw "${input_raw}"
        fi

        data_dir="${repo_dir}/data/processed/${target_column}_${dataset_size}"
        tmp_dir="${data_dir}.tmp"
        # Never write over existing data: a regeneration interrupted halfway
        # would leave new and old splits side by side.
        if [[ -e "${data_dir}/streams" ]]; then
            echo "Error: ${data_dir}/streams already exists; delete it to regenerate" >&2
            exit 1
        fi
        echo "Preparing proxy pretrain data for ${target_column}, size=${dataset_size}"
        # Written to a temporary folder and published with a single rename only
        # once prepare_data.py has succeeded; a temporary folder left by an
        # interrupted run is redone.
        rm -rf "${tmp_dir}"
        python "${repo_dir}/src/prepare_data.py" \
            --input_raw "${input_raw}" \
            --output_dir "${tmp_dir}" \
            --dataset_size "${dataset_size}" \
            --target_model "omnilearned" \
            --target_columns "${target_column}"
        mkdir -p "${data_dir}"
        mv "${tmp_dir}/streams" "${data_dir}/"
        rmdir "${tmp_dir}"
    done
done
