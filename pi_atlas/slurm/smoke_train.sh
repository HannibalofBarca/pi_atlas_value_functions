#!/usr/bin/env bash
# GPU smoke test for a train config: a few hundred steps on one GPU, logging GPU memory/util every 5 s, to decide
# whether two runs fit per GPU. JAX preallocation is off so nvidia-smi shows the real footprint.
#   (h200_public caps a 1-GPU job at 16 CPUs)
#   pi_atlas/slurm/submit.sh smoke --gres=gpu:h200:1 -c 16 --mem=160G -t 2:00:00 \
#       --export=ALL,PI_ATLAS_NUM_WORKERS=14 -- bash pi_atlas/slurm/smoke_train.sh pi05_recap_full_terminal 300 [train.py args...]
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
cfg="${1:?config}"; steps="${2:-300}"; shift $(( $# < 2 ? $# : 2 ))  # rest: extra train.py args
gpulog="$PI_ATLAS_STORE/logs/smoke_${cfg}_${SLURM_JOB_ID:-local}_gpu.csv"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 5 > "$gpulog" &
smi=$!
trap 'kill $smi 2>/dev/null || true' EXIT
echo "gpu log: $gpulog  workers: ${PI_ATLAS_NUM_WORKERS:-default}"
XLA_PYTHON_CLIENT_PREALLOCATE=false "$PI_ATLAS_VENV/bin/python" scripts/train.py "$cfg" \
    --exp-name="smoke_${SLURM_JOB_ID:-local}" --overwrite --no-wandb-enabled \
    --num-train-steps="$steps" --log-interval=10 --save-interval=1000000 "$@"
echo "peak memory.used (MiB): $(cut -d, -f3 "$gpulog" | grep -o '[0-9]*' | sort -n | tail -1)"
