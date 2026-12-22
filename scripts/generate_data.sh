#!/bin/bash
#SBATCH -A m4474
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Makes the raw data in data/raw/. Run it with bash; it submits its own jobs.
#
#   bash scripts/generate_data.sh streams   simulate the streams with GALA, one
#                                           128-CPU job per size, into
#                                           data/raw/streams/<task>_reg_dataset_<N>.h5
#   bash scripts/generate_data.sh shapes    draw the six geometry proxies and the
#                                           eight CosmoBench pretraining datasets (no job)
#                                           into data/raw/3d_proxy_<shape>/3d_proxy_<shape>_10000.h5;
#                                           jetclass and shapenet download their source
#                                           files into data/raw/downloads/ first
#
# An existing output file is kept; FORCE=1 makes it again.
#
# Env: SHAPES (shapes; default all, e.g. SHAPES="lognormal jetclass"),
# TASK (prog_mass | subhalo), DATASET_SIZES (streams; default
# "40 100 300 1000 10000"), LOCAL=1 (simulate in this shell instead of
# submitting), SBATCH_QOS, SBATCH_TIME, DRY_RUN.

REPO_ROOT="${STL_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${REPO_ROOT}/scripts/common.sh"

raw_dir="${REPO_ROOT}/data/raw/streams"

# Simulates one stream dataset. Workers: SLURM_CPUS_PER_TASK, else all CPUs.
simulate_streams() {
    local n=$1
    activate_env
    # One thread per worker process, so the workers do not over-subscribe the CPUs.
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    echo "Simulating ${n} streams (TASK=${task}) on $(hostname), start $(date)"
    run python "${REPO_ROOT}/src/simulate.py" "${task}" \
        --num_streams "${n}" \
        --output "${raw_dir}/${task_raw_prefix}_${n}.h5"
    echo "End $(date)"
}

if [[ -n "${STL_IN_JOB:-}" ]]; then
    simulate_streams "${1:?}"
    exit
fi

case "${1:-}" in
    streams)
        list_or_default sizes DATASET_SIZES 40 100 300 1000 10000
        for n in "${sizes[@]}"; do
            out="${raw_dir}/${task_raw_prefix}_${n}.h5"
            if [[ -f "${out}" && -z "${FORCE:-}" ]]; then
                echo "[skip] ${out} exists (FORCE=1 to make it again)"
                continue
            fi
            if [[ -n "${LOCAL:-}" ]]; then
                simulate_streams "${n}"
                continue
            fi
            case "${n}" in
                1000)  time=01:00:00 ;;
                10000) time=03:00:00 ;;
                *)     time=00:30:00 ;;
            esac
            args=(--time="${SBATCH_TIME:-${time}}" --job-name="raw_data_${task}_${n}")
            [[ -n "${SBATCH_QOS:-}" ]] && args+=(--qos="${SBATCH_QOS}")
            echo "[submit] TASK=${task} N=${n} (time ${SBATCH_TIME:-${time}})"
            submit_self "${raw_dir}" "${args[@]}" "${REPO_ROOT}/scripts/generate_data.sh" "${n}"
        done
        ;;
    shapes)
        activate_env
        list_or_default shapes SHAPES "${geometry_proxies[@]}" "${cosmo_proxies[@]}"
        for proxy in "${shapes[@]}"; do
            column="$(proxy_column "${proxy}")"
            out="${REPO_ROOT}/data/raw/${column}/${column}_10000.h5"
            if [[ -f "${out}" && -z "${FORCE:-}" ]]; then
                echo "[skip] ${out} exists (FORCE=1 to make it again)"
                continue
            fi
            run python "${REPO_ROOT}/src/data.py" prepare \
                --generate_proxy "${column}" --dataset_size 10000 --output_raw "${out}"
        done
        ;;
    *)
        echo "Usage: bash scripts/generate_data.sh streams|shapes" >&2
        exit 1
        ;;
esac
