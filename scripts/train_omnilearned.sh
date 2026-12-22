#!/bin/bash
#SBATCH -A m4474
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=05:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# Trains OmniLearned on 1 node x 4 GPUs (torchrun), evaluates it on its own
# test split, then runs evaluate_run.sh on it. Run it with bash; it submits
# itself as an array job, one run_<idx>/ per seed (0-2; proxy pretrains 0).
#
#   bash scripts/train_omnilearned.sh scratch                 no pretraining
#   bash scripts/train_omnilearned.sh jet                     finetune OmniLearned's jet pretrain_<s|m|l>
#   bash scripts/train_omnilearned.sh camels                  finetune the OmniCosmos CAMELS checkpoint
#   bash scripts/train_omnilearned.sh quijote                 finetune the OmniCosmos Quijote checkpoint
#   bash scripts/train_omnilearned.sh proxy_pretrain <proxy>  pretrain on a proxy (N=10000)
#   bash scripts/train_omnilearned.sh proxy_finetune <proxy>  finetune that proxy pretrain
#   TARGET=camels DATASET_SIZE=48 bash scripts/train_omnilearned.sh proxy_finetune lognormal
#                                                             finetune on CAMELS-SAM (Figure 2)
#
# <proxy>: cube, bounded_ball, gaussian_ball, gaussian_ellipsoid,
# bounded_ellipsoid, box or eigen_lambda1 (also eigen_lambda2, eigen_lambda3);
# for the CosmoBench figure: random_points, gaussian_iso, gaussian_aniso,
# sphere_shell, cellular_automata, lognormal, jetclass or shapenet.
#
# Output: runs/<task>_3d_x_y_z_<N>/<model><MODEL_SUFFIX>/run_<idx>/, and
# runs/<proxy column>_10000/omnilearned_proxy_pretrain<MODEL_SUFFIX>/run_<idx>/
# for a pretrain. Data: the same name under data/processed/streams/ (a
# pretrain: data/processed/shapes/).
#
# Env:
#   TASK            prog_mass (default) | subhalo
#   DATASET_SIZE    finetune/scratch dataset size (default 10000)
#   EPOCHS          default 100 (EPOCH_NUM is also read)
#   LR, WD, BATCH, LR_FACTOR   default 5e-5, 0.0, 4 (per GPU), 1.0 (finetunes only)
#   MODEL_SIZE      small (default) | medium | large; scratch and jet only, and
#                   non-small needs a MODEL_SUFFIX
#   MODEL_SUFFIX    appended to the model folder and job name, e.g. _lr1e-4, so a
#                   variant does not write into the default folder
#   PRETRAIN_CKPT   proxy_finetune checkpoint (default: run_0 of that proxy's pretrain)
#   CHECKPOINT_SIZE camels/quijote checkpoint size (default 600 / 10000)
#   SBATCH_QOS, SBATCH_TIME, SBATCH_ARRAY   override the job defaults
#   NPROC_PER_NODE  GPUs per run (default 4); MASTER_PORT overrides the torchrun port.
#                   One run on fewer GPUs at batch 4 per GPU changes the global batch.
#   LOCAL=1         train in this shell (e.g. a Jupyter GPU session) instead of
#                   submitting; RUN_IDX picks the run_<idx> (default 0)
#   DRY_RUN=1       print the commands instead of running them
#   TARGET          streams (default) | camels | quijote. camels and quijote
#                   fine-tune on CosmoBench (Figure 2 of the paper) instead of
#                   the streams: CAMELS-SAM galaxies (DATASET_SIZE 48, 100, 300,
#                   600) or Quijote halos (48, 100, 1000, 19651), with the kinds
#                   scratch, jet and proxy_finetune. DATASET_SIZE is the number of
#                   training simulations; validation and test use the full
#                   CosmoBench splits. Epochs, lr, wd, batch, lr factor, k and
#                   iterations per epoch default to far_transfer's configs/
#                   <target>_n<N>.yaml, with its per-model lr; output in
#                   runs/<target>_<N>/<model>/run_<idx>/
#   COSMO_DATA_ROOT folder that holds camels/ and quijote/ with the standardized
#                   CosmoBench train/val/test splits (default
#                   $PSCRATCH/far_transfer/processed, made by far_transfer's
#                   scripts/python/preprocess.py)

REPO_ROOT="${STL_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${REPO_ROOT}/scripts/common.sh"

usage() { sed -n '/^#   bash/p' "${REPO_ROOT}/scripts/train_omnilearned.sh" >&2; exit 1; }
kind=${1:-}
proxy=${2:-}
dataset_size=${DATASET_SIZE:-10000}
epochs=${EPOCHS:-${EPOCH_NUM:-100}}
suffix=${MODEL_SUFFIX:-}
size=${MODEL_SIZE:-small}
lr=${LR:-5e-5}
wd=${WD:-0.0}
batch=${BATCH:-4}
lr_factor=${LR_FACTOR:-1.0}

# Per kind: the model folder, the job name, the pretrain tag (empty = train
# from scratch) and the checkpoint the submit step copies into the model folder
# as best_model_<tag>.pt.
load_tag=""
ckpt=""
data_name="${task_dir_prefix}${target_columns}_${dataset_size}"
case "${kind}" in
    scratch)
        model="omnilearned_scratch"; job="o_sc" ;;
    jet)
        # OmniLearned fetches pretrain_<s|m|l> itself if pretrained_models/ has no copy.
        model="omnilearned_jet_finetune"; job="o_ft"
        load_tag="pretrain_${size:0:1}"
        ckpt="${REPO_ROOT}/pretrained_models/best_model_${load_tag}.pt"
        [[ -f "${ckpt}" ]] || ckpt="" ;;
    camels|quijote)
        [[ "${kind}" == camels ]] && default_ckpt_size=600 || default_ckpt_size=10000
        model="omnicosmos_${kind}_finetune"; job="oc_${kind}_ft"
        load_tag="fine_tune_${kind}_s_${CHECKPOINT_SIZE:-${default_ckpt_size}}"
        ckpt="${REPO_ROOT}/pretrained_models/best_model_${load_tag}.pt" ;;
    proxy_pretrain|proxy_finetune)
        # eigen_lambda2/3 are not among the paper's seven but can be pretrained.
        [[ " ${all_proxies[*]} eigen_lambda2 eigen_lambda3 " == *" ${proxy} "* ]] || usage
        column="$(proxy_column "${proxy}")"
        if [[ "${kind}" == proxy_pretrain ]]; then
            model="omnilearned_proxy_pretrain"; job="o_ppt"
            data_name="${column}_10000"
        else
            model="omnilearned_proxy_${proxy}_finetune"; job="olp_${proxy}_ft"
            load_tag="${proxy}"
            ckpt=${PRETRAIN_CKPT:-${REPO_ROOT}/runs/${column}_10000/omnilearned_proxy_pretrain/run_0/best_model_.pt}
        fi ;;
    *) usage ;;
esac
# ---- CosmoBench targets (Figure 2). The settings per N are far_transfer's
# configs/<target>_n<N>.yaml; the per-model lr is its `overrides:` block.
target=${TARGET:-streams}
omni_dataset=streams
cosmo_args=()
cosmo_train_args=()
if [[ "${target}" != streams ]]; then
    case "${target}:${kind}" in
        camels:scratch|camels:jet|camels:proxy_finetune|quijote:scratch|quijote:jet|quijote:proxy_finetune) ;;
        *) echo "Error: TARGET=${target} works with the kinds scratch, jet and proxy_finetune only" >&2; exit 1 ;;
    esac
    # Model key of the overrides: none (scratch), pretrain_s (jet) or the proxy.
    case "${kind}" in
        scratch) model_key=none ;;
        jet)     model_key=pretrain_s ;;
        *)       model_key=${proxy} ;;
    esac
    # cfg_*: batch per GPU, k, iterations per epoch (-1 = one pass), epochs,
    # fine-tune lr and wd, lr factor, scratch lr and wd.
    case "${target}:${dataset_size}" in
        camels:48)     cfg=(4 10 -1 600 1e-5 1.0 20 2.5e-4 1.0) ;;
        camels:100)    cfg=(4 10 -1 300 1e-5 1.0 20 5e-4 1.0) ;;
        camels:300)    cfg=(4 10 -1 150 1e-5 1.0 20 5e-4 1.0) ;;
        camels:600)    cfg=(4 10 -1 150 1e-5 1.0 20 5e-4 1.0) ;;
        quijote:48)    cfg=(2 20 60 100 1e-5 1.0 20 3e-4 1.0) ;;
        quijote:100)   cfg=(2 20 60 100 1e-5 1.0 20 3e-4 1.0) ;;
        quijote:1000)  cfg=(2 20 -1 100 1e-5 0.1 10 3e-4 1.0) ;;
        quijote:19651) cfg=(2 20 -1 100 1e-5 0.1 10 3e-4 1.0) ;;
        *) echo "Error: TARGET=${target} has no settings for DATASET_SIZE=${dataset_size}" >&2; exit 1 ;;
    esac
    ft_lr=${cfg[4]}
    case "${target}:${dataset_size}:${model_key}" in
        camels:48:pretrain_s|camels:48:gaussian_iso|camels:48:gaussian_aniso|camels:48:lognormal|camels:48:jetclass|camels:48:shapenet) ft_lr=5e-6 ;;
        camels:48:sphere_shell) ft_lr=2e-5 ;;
        quijote:48:pretrain_s|quijote:48:jetclass|quijote:48:random_points|quijote:48:gaussian_iso|quijote:48:lognormal|quijote:48:cellular_automata|quijote:48:shapenet) ft_lr=5e-6 ;;
        quijote:100:pretrain_s|quijote:100:sphere_shell|quijote:100:random_points|quijote:100:gaussian_aniso|quijote:100:lognormal) ft_lr=5e-6 ;;
    esac
    nproc=${NPROC_PER_NODE:-4}
    batch=${BATCH:-$(( cfg[0] * 4 / nproc ))}   # keeps the 4-GPU global batch
    epochs=${EPOCHS:-${EPOCH_NUM:-${cfg[3]}}}
    lr_factor=${LR_FACTOR:-${cfg[6]}}
    if [[ "${kind}" == scratch ]]; then
        lr=${LR:-${cfg[7]}}; wd=${WD:-${cfg[8]}}
    else
        lr=${LR:-${ft_lr}}; wd=${WD:-${cfg[5]}}
    fi
    omni_dataset=${target}
    cosmo_args=(--K "${cfg[1]}")
    cosmo_train_args=(--iterations "${cfg[2]}" --nevts $(( dataset_size / nproc )))
    data_name="${target}_${dataset_size}"
fi

model_dir="${REPO_ROOT}/runs/${data_name}/${model}${suffix}"
if [[ "${target}" == streams ]]; then
    data_dir="$(processed_dir "${data_name}")"
else
    data_dir="${COSMO_DATA_ROOT:-${PSCRATCH:-/pscratch/sd/m/mpettee}/far_transfer/processed}"
fi

case "${size}" in
    small) ;;
    medium|large)
        if [[ "${kind}" != scratch && "${kind}" != jet ]]; then
            echo "Error: MODEL_SIZE=${size} works only for scratch and jet" >&2; exit 1
        fi
        if [[ -z "${suffix}" ]]; then
            echo "Error: MODEL_SIZE=${size} needs a MODEL_SUFFIX (e.g. _m), to keep it out of the small model's folder" >&2; exit 1
        fi ;;
    *) echo "Error: MODEL_SIZE must be small, medium or large, got '${size}'" >&2; exit 1 ;;
esac

check_data() {
    if [[ "${target}" != streams ]]; then
        local split
        for split in train val test; do
            if ! compgen -G "${data_dir}/${target}/${split}/*.h5" > /dev/null; then
                echo "Error: no ${data_dir}/${target}/${split}/*.h5; set COSMO_DATA_ROOT" >&2
                return 1
            fi
        done
    elif [[ "${kind}" == proxy_pretrain ]]; then
        require_proxy_data "${data_dir}"
    else
        require_downstream_data "${data_dir}"
    fi
}

# ---- Submit step: check the inputs, copy the checkpoint into the model
# folder, then submit this script (or, with LOCAL=1, go on in this shell).
if [[ -z "${STL_IN_JOB:-}" ]]; then
    check_data
    if [[ -n "${load_tag}" && "${kind}" != jet && ! -f "${ckpt}" ]]; then
        echo "Error: pretrain checkpoint not found: ${ckpt}" >&2; exit 1
    fi
    run mkdir -p "${model_dir}"
    if [[ -n "${ckpt}" ]]; then
        run cp -f "${ckpt}" "${model_dir}/best_model_${load_tag}.pt"
    fi

    if [[ -z "${LOCAL:-}" ]]; then
        # Shorter limits only for the small downstream models; proxy
        # pretrains and larger models keep the 05:00:00 header default.
        limit_size=${dataset_size}
        [[ "${kind}" == proxy_pretrain || "${size}" != small ]] && limit_size=none
        job_limits omnilearned "${limit_size}"
        if [[ "${kind}" == proxy_pretrain && -z "${SBATCH_ARRAY:-}" ]]; then
            sbatch_limits+=(--array=0-0)
        fi
        echo "[submit] ${job}${suffix} -> ${model_dir}"
        echo "         size ${size}, epochs ${epochs}, lr ${lr}, wd ${wd}, batch ${batch}${load_tag:+, pretrain ${load_tag}}"
        submit_self "${model_dir}" "${sbatch_limits[@]}" --job-name="${job}${suffix}" \
            "${REPO_ROOT}/scripts/train_omnilearned.sh" "$@"
        exit
    fi
fi

# ---- Job step (or LOCAL=1): train and evaluate one run.
activate_env
check_data

if [[ -n "${LOCAL:-}" ]]; then
    idx=${RUN_IDX:-0}
else
    idx=${SLURM_ARRAY_TASK_ID:-0}
fi
run_dir="${model_dir}/run_${idx}"
run mkdir -p "${run_dir}"
[[ -n "${DRY_RUN:-}" ]] || cd "${run_dir}"

# Copy the checkpoint into the run folder every time: an old copy left there
# from an earlier pretraining would otherwise be finetuned from silently.
if [[ -n "${load_tag}" ]]; then
    if [[ -f "${model_dir}/best_model_${load_tag}.pt" ]]; then
        run cp "${model_dir}/best_model_${load_tag}.pt" ./
    elif [[ "${kind}" != jet && -z "${DRY_RUN:-}" ]]; then
        echo "Error: ${model_dir}/best_model_${load_tag}.pt not found" >&2; exit 1
    fi
fi

export MASTER_ADDR=localhost
export MASTER_PORT=${MASTER_PORT:-$(( 15000 + (${SLURM_JOB_ID:-$$} % 15000) ))}

# The options that train and evaluate share. The number of targets is 1 for the
# streams and the geometric shapes, 2 for the CosmoBench pretraining datasets.
# CosmoBench: 2 targets (Omega_m, sigma_8).
if [[ "${target}" == streams ]]; then
    num_classes=$(num_targets "${data_dir}")
else
    num_classes=2
fi
common_args=(--save-tag "" --dataset "${omni_dataset}" --path "${data_dir}" --size "${size}"
             --num-classes "${num_classes}" --num-feat 3 --num-coord 3 --mode regression
             --batch "${batch}" --local-interaction --interaction-type astro "${cosmo_args[@]}")
train_args=(-o ./ "${common_args[@]}" --epoch "${epochs}" --lr "${lr}" --wd "${wd}" "${cosmo_train_args[@]}")
if [[ -n "${load_tag}" ]]; then
    train_args+=(--lr-factor "${lr_factor}" --fine-tune --pretrain-tag "${load_tag}")
fi

# Reproducibility records, written before training so they exist even if it
# fails. A dry run skips them, so that it writes nothing.
if [[ -z "${DRY_RUN:-}" ]]; then
cat > invocation.txt <<EOF
# Recorded: $(date -Iseconds)   Host: $(hostname)   SLURM_JOB_ID: ${SLURM_JOB_ID:-none}
# Re-run (all settings explicit):
TARGET=${target} TASK=${task} DATASET_SIZE=${dataset_size} EPOCHS=${epochs} LR=${lr} WD=${wd} BATCH=${batch} LR_FACTOR=${lr_factor} MODEL_SIZE=${size} MODEL_SUFFIX=${suffix} ${PRETRAIN_CKPT:+PRETRAIN_CKPT=${PRETRAIN_CKPT} }${CHECKPOINT_SIZE:+CHECKPOINT_SIZE=${CHECKPOINT_SIZE} }bash scripts/train_omnilearned.sh $*
# omnilearned train arguments:
$(printf '%q ' "${train_args[@]}")
EOF

HP_DATA_DIR="${data_dir}" HP_SIZE="${size}" HP_EPOCHS="${epochs}" HP_LR="${lr}" HP_WD="${wd}" \
HP_BATCH="${batch}" HP_LOAD_TAG="${load_tag}" HP_LR_FACTOR="${lr_factor}" HP_RUN_IDX="${idx}" \
HP_NUM_CLASSES="${num_classes}" HP_DATASET="${omni_dataset}" \
python3 - <<'PYEOF'
import os, sys
e = os.environ
sys.path.insert(0, os.path.join(e["REPO_ROOT"], "src"))
from model import write_hparams

explicit = {
    "outdir": "./", "save_tag": "", "dataset": e["HP_DATASET"], "path": e["HP_DATA_DIR"],
    "model_size": e["HP_SIZE"], "num_classes": int(e["HP_NUM_CLASSES"]), "num_feat": 3, "num_coord": 3,
    "mode": "regression", "epoch": int(e["HP_EPOCHS"]), "lr": float(e["HP_LR"]),
    "wd": float(e["HP_WD"]), "batch": int(e["HP_BATCH"]), "local_interaction": True,
    "interaction_type": "astro", "fine_tune": bool(e["HP_LOAD_TAG"]),
}
if e["HP_LOAD_TAG"]:
    explicit.update(pretrain_tag=e["HP_LOAD_TAG"], lr_factor=float(e["HP_LR_FACTOR"]))
slurm = {"run_idx": e["HP_RUN_IDX"]}
for key in ("JOB_ID", "ARRAY_JOB_ID", "ARRAY_TASK_ID", "NTASKS", "NODELIST"):
    slurm[key.lower()] = e.get("SLURM_" + key, "")
write_hparams("hparams.json", explicit=explicit, slurm=slurm)
PYEOF
fi

echo "[${kind}${proxy:+ ${proxy}}] run ${run_dir}"
echo "  size ${size}, epochs ${epochs}, lr ${lr}, wd ${wd}, batch ${batch}${load_tag:+, pretrain ${load_tag}, lr_factor ${lr_factor}}"
echo "  data ${data_dir}"

torchrun_args=(--nproc_per_node="${NPROC_PER_NODE:-4}" --nnodes=1 --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}")
run torchrun "${torchrun_args[@]}" "$(command -v omnilearned)" train "${train_args[@]}"
echo "--- Evaluation on this run's own test split"
run torchrun "${torchrun_args[@]}" "$(command -v omnilearned)" evaluate -i ./ -o ./ "${common_args[@]}"

if [[ "${target}" == streams ]]; then
    bash "${REPO_ROOT}/scripts/evaluate_run.sh" "${run_dir}" \
        || echo "Warning: evaluate_run.sh failed (training is done; rerun: bash scripts/evaluate_run.sh ${run_dir})" >&2
else
    # R^2 of Omega_m and sigma_8 on the CosmoBench test split, with bootstrap stds.
    run python "${REPO_ROOT}/src/evaluate.py" cosmo-r2 --run_dir "${run_dir}"
fi
echo "Run completed: ${run_dir}"
