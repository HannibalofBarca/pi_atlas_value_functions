#!/usr/bin/env bash
# Eval-comparison rollouts: one detector over every group of the rollout cache (pi_atlas/tools/rollout_cache.py).
#   value CFG CKPT_STEP_DIR   value / completion-time curves (eval_rollouts_value.py), one GPU
#   robometer [target]        Robometer-4B progress / success, online-style calls (eval_rollouts_robometer.py), one GPU
#   judge guardian|qwen       VLM judge verdicts, online-style calls (eval_rollouts_judge.py), one GPU
# ROLL_GROUPS (comma-separated) overrides the groups. Results: $PI_ATLAS_STORE/eval_comparison_20261203/results/<group>/.
#   pi_atlas/slurm/submit.sh roll-<x> --gres=gpu:1 -c 16 --mem=64G -t 6:00:00 -- bash pi_atlas/slurm/eval_rollouts.sh ...
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
S=$PI_ATLAS_STORE/eval_comparison_20261203
IFS=, read -ra groups <<< "${ROLL_GROUPS:-pi_atlas_full_j22-step49999,serf_final,pi05_baseline_j22_lift-step39999,dynamem_vla_pi05_full_j22-step49999,bumble_vla_pi05_full_j22-step49999}"
kind="${1:?value|robometer|judge}"; shift
gpulog="$PI_ATLAS_STORE/logs/roll_${kind}_${SLURM_JOB_ID:-local}_gpu.csv"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 30 >> "$gpulog" &
smi=$!
trap 'kill $smi 2>/dev/null || true' EXIT
export PI_ATLAS_NUM_WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} - 2 )) PYTHONUNBUFFERED=1
case "$kind" in
value)
    cfg="${1:?cfg}"; ckpt="${2:?checkpoint step dir}"
    for g in "${groups[@]}"; do
        echo "=== $cfg $g"
        "$PI_ATLAS_VENV/bin/python" pi_atlas/tools/eval_rollouts_value.py "$cfg" "$ckpt" "$S/cache" "$g" "$S/results"
    done ;;
robometer)
    F=/scratch/as20424/environments/flora-rewarder-py312
    P=/scratch/as20424/environments/lmis-pusht/lib/python3.12/site-packages  # lerobot 0.6.1 (Robometer), read-only
    for g in "${groups[@]}"; do
        [[ "${1:-}" == target && "$g" != pi_atlas_full_j22-step49999 ]] && continue  # targets are logged for pi_atlas only
        echo "=== robometer ${1:-} $g"
        PYTHONPATH="$(ls -d $F/lib/python3*/site-packages):$P" HF_HUB_OFFLINE=1 \
            "$F/bin/python" pi_atlas/tools/eval_rollouts_robometer.py "$S/cache" "$g" "$S/results" ${1:-}
    done ;;
judge)
    which="${1:?guardian|qwen}"
    case "$which" in
        guardian) py=/scratch/as20424/environments/guardian/bin/python ;;
        qwen) py=/scratch/as20424/environments/ultra-qwen38-vllm/bin/python ;;
    esac
    for g in "${groups[@]}"; do
        echo "=== judge $which $g"
        HF_HUB_OFFLINE=1 "$py" pi_atlas/tools/eval_rollouts_judge.py "$which" "$S/cache" "$g" "$S/results"
    done ;;
*) echo "unknown kind $kind" >&2; exit 1 ;;
esac
