# Shared settings and helpers. Every script in scripts/ sources this file:
#
#   REPO_ROOT="${STL_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
#   source "${REPO_ROOT}/scripts/common.sh"
#
# sbatch runs a copy of the script from a spool folder, so inside a job the
# script cannot find the repo from its own path. submit_self exports
# STL_REPO_ROOT for that reason.
#
# Common env settings:
#   TASK     prog_mass (default) or subhalo. Mirrors TASKS in src/utils.py.
#   DRY_RUN  1 = print each sbatch/torchrun/python command instead of running it.

set -euo pipefail

export REPO_ROOT
export HDF5_USE_FILE_LOCKING=FALSE

task=${TASK:-prog_mass}
case "${task}" in
    prog_mass) task_dir_prefix="prog_mass_"; task_raw_prefix="prog_mass_reg_dataset" ;;
    subhalo)   task_dir_prefix="subhalo_";   task_raw_prefix="subhalo_reg_dataset" ;;
    *) echo "Error: unknown TASK='${task}' (expected prog_mass or subhalo)" >&2; exit 1 ;;
esac

# The real-stream input. It is the only one, so it is not a setting.
target_columns="3d_x_y_z"
# The dataset size whose test split every model is scored on (shared_test10000/).
eval_dataset_size=10000

# The geometry proxies, by short name. eigen_lambda<K> is built from the
# N=10000 streams (src/data.py eigen-proxy); the six shapes are
# drawn by src/data.py prepare --generate_proxy.
geometry_proxies=(cube bounded_ball gaussian_ball gaussian_ellipsoid bounded_ellipsoid box)
# The pretraining datasets of the CosmoBench figure (Figure 2), also drawn by
# src/data.py prepare --generate_proxy (jetclass and shapenet are downloaded
# first). Their clouds are zero-padded to 5000 points and have 2 targets.
cosmo_proxies=(random_points gaussian_iso gaussian_aniso sphere_shell cellular_automata lognormal jetclass shapenet)
all_proxies=("${geometry_proxies[@]}" eigen_lambda1 "${cosmo_proxies[@]}")

# Gives a proxy's dataset name (its data/processed/shapes/ and runs/ folder,
# without the _<size> suffix), e.g. cube -> 3d_proxy_cube.
proxy_column() {
    case "$1" in
        eigen_lambda[123]) echo "3d_x_y_z_eigenvalues_lambda${1#eigen_lambda}" ;;
        *) echo "3d_proxy_$1" ;;
    esac
}

# Gives a dataset's processed-data folder: data/processed/shapes/<name> for a
# pretraining dataset, data/processed/streams/<name> for a real-stream one.
# Mirrors processed_group in src/utils.py.
#   processed_dir 3d_proxy_cube_10000
processed_dir() {
    case "$1" in
        3d_proxy_*|3d_x_y_z_eigenvalues*) echo "${REPO_ROOT}/data/processed/shapes/$1" ;;
        *)                                echo "${REPO_ROOT}/data/processed/streams/$1" ;;
    esac
}

# Gives the number of regression targets of a processed dataset (the width of
# pid in its train split); 1 if the file is not there (e.g. a dry run).
#   num_targets data/processed/shapes/3d_proxy_lognormal_10000
num_targets() {
    local f="$1/streams/train/train_streams.hdf5"
    if [[ -f "${f}" ]]; then
        python -c 'import sys, h5py; p = h5py.File(sys.argv[1], "r")["pid"]; print(p.shape[1] if p.ndim > 1 else 1)' "${f}"
    else
        echo 1
    fi
}

# Reads a space-separated env var into an array, or uses the defaults.
#   list_or_default dataset_sizes DATASET_SIZES 40 100 300 1000
list_or_default() {
    local -n _out=$1
    local env_value="${!2:-}"
    shift 2
    if [[ -n "${env_value}" ]]; then
        read -r -a _out <<< "${env_value}"
    else
        _out=("$@")
    fi
}

activate_env() {
    module load conda
    mamba activate stream_transfer_learning
}

# Runs a command, or prints it with DRY_RUN=1.
run() {
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "[dry run] $(printf '%q ' "$@")"
    else
        "$@"
    fi
}

# Submits a script as a SLURM job from a working folder (sbatch's logs/ are
# relative to it).
#   submit_self <workdir> <sbatch args...> <script> <script args...>
# The job gets STL_IN_JOB=1, which tells the script to do the work instead of
# submitting again. sbatch refuses to submit from inside another job (e.g. a
# Jupyter session) while that job's SLURM_* variables are set, so they are
# removed first.
submit_self() {
    local workdir=$1 v
    shift
    local unset_args=()
    for v in $(compgen -e | grep '^SLURM_' || true); do
        unset_args+=(-u "$v")
    done
    mkdir -p "${workdir}/logs"
    (
        cd "${workdir}"
        run env "${unset_args[@]}" STL_REPO_ROOT="${REPO_ROOT}" STL_IN_JOB=1 sbatch --export=ALL "$@"
    )
}

# Default QOS and time limit for a training job of a dataset size; empty for
# sizes that keep the script's #SBATCH defaults. Explicit SBATCH_QOS and
# SBATCH_TIME always take priority.
#   job_limits <omnilearned|deepsets> <dataset_size>
# OmniLearned (100 epochs, then the shared-test evaluation): about 15 min of
# training at 40 (mostly start-up) and 16 min per 50 epochs at 1000. QOS is
# regular, not debug: debug allows only about 3 jobs per user at a time.
job_limits() {
    local qos="" time=""
    case "$1:$2" in
        omnilearned:40|omnilearned:100) qos=regular; time=00:30:00 ;;
        omnilearned:300)                qos=regular; time=01:00:00 ;;
        omnilearned:1000)               qos=regular; time=01:30:00 ;;
        deepsets:40|deepsets:100|deepsets:300) time=00:30:00 ;;
        deepsets:1000)                  time=01:00:00 ;;
        deepsets:10000)                 time=10:00:00 ;;
    esac
    sbatch_limits=()
    qos=${SBATCH_QOS:-${qos}}
    time=${SBATCH_TIME:-${time}}
    [[ -n "${qos}" ]] && sbatch_limits+=(--qos="${qos}")
    [[ -n "${time}" ]] && sbatch_limits+=(--time="${time}")
    [[ -n "${SBATCH_ARRAY:-}" ]] && sbatch_limits+=(--array="${SBATCH_ARRAY}")
    return 0
}

# Refuses data that is not in the normalized form preprocess_data.sh writes,
# so a missed regeneration step stops a job instead of training on stale data.
# $1: a data/processed/streams/<task>_3d_x_y_z_<size> folder.
require_downstream_data() {
    local data_dir="$1" need
    for need in streams/train/train_streams.hdf5 streams/val/val_streams.hdf5 \
            streams/test/test_streams.hdf5 streams/input_stats.npz streams/target_stats.npz \
            shared_test10000/streams/test/test_streams.hdf5; do
        if [[ ! -f "${data_dir}/${need}" ]]; then
            echo "Error: ${data_dir}/${need} not found; (re)generate the data with scripts/preprocess_data.sh" >&2
            return 1
        fi
    done
    # Data written before the target was z-scored in every split keeps a raw
    # test target, which OmniLearned's evaluation would misread.
    if ! python3 -c 'import sys, numpy as np; sys.exit(0 if "all_splits" in np.load(sys.argv[1]).files else 1)' \
            "${data_dir}/streams/target_stats.npz"; then
        echo "Error: ${data_dir} has a raw test target (no all_splits in streams/target_stats.npz); regenerate it with scripts/preprocess_data.sh" >&2
        return 1
    fi
}

# $1: a proxy's data/processed/shapes/<proxy column>_10000 folder.
require_proxy_data() {
    local data_dir="$1" need
    for need in streams/train/train_streams.hdf5 streams/val/val_streams.hdf5 \
            streams/test/test_streams.hdf5 streams/input_stats.npz; do
        if [[ ! -f "${data_dir}/${need}" ]]; then
            echo "Error: ${data_dir}/${need} not found; prepare it with scripts/preprocess_data.sh shapes" >&2
            return 1
        fi
    done
}
