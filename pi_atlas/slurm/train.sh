#!/usr/bin/env bash
# Full training run that survives preemption/requeue: each run resumes from its latest checkpoint if one exists, else
# starts fresh. NSEEDS > 1 packs seeds 0..NSEEDS-1 on the one GPU (only when the user asked for extra seeds on this
# run): exp <EXP>_s<seed>, GPU memory and loader workers split evenly. GPU util/memory every 30 s to
# $PI_ATLAS_STORE/logs/train_<cfg>_<exp>_<job>_gpu.csv.
#   ACCOUNT=torch_pr_52_tandon_priority pi_atlas/slurm/submit.sh train-<x> --requeue --gres=gpu:1 \
#       --constraint="a100|h100|h200" -c 16 --mem=160G -t 24:00:00 -- bash pi_atlas/slurm/train.sh CFG EXP [NSEEDS [train.py args...]]
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
cfg="${1:?config}"; exp="${2:?exp name}"; n="${3:-1}"; shift $(( $# < 3 ? $# : 3 ))
gpulog="$PI_ATLAS_STORE/logs/train_${cfg}_${exp}_${SLURM_JOB_ID:-local}_gpu.csv"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 30 >> "$gpulog" &
smi=$!
pids=()
trap 'kill $smi "${pids[@]}" 2>/dev/null || true' EXIT
workers=$(( (${SLURM_CPUS_PER_TASK:-16} - 2) / n ))
frac=$(python3 -c "print(round(0.9 / $n, 3))")
for ((s = 0; s < n; s++)); do
    e="$exp"; [[ $n -gt 1 ]] && e="${exp}_s$s"
    if compgen -G "$PI_ATLAS_STORE/checkpoints/$cfg/$e/[0-9]*" > /dev/null; then mode=--resume; else mode=--overwrite; fi
    echo "cfg $cfg exp $e seed $s mode $mode workers $workers mem $frac restart ${SLURM_RESTART_COUNT:-0}"
    PYTHONUNBUFFERED=1 PI_ATLAS_NUM_WORKERS=$workers XLA_PYTHON_CLIENT_MEM_FRACTION=$frac "$PI_ATLAS_VENV/bin/python" scripts/train.py "$cfg" \
        --exp-name="$e" --seed=$s $mode --no-wandb-enabled "$@" > "$PI_ATLAS_STORE/logs/train_${cfg}_${e}_${SLURM_JOB_ID:-local}.log" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
