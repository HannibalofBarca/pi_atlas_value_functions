#!/usr/bin/env bash
# Value evals for one checkpoint on the Pi-Atlas-Full VKI holdouts: holdout_old (clean) and holdout_new (clean + wrong
# subtask; 107/114 of its trajectories have >1 subtask vs 3/13 in holdout_old), via pi_atlas/tools/eval_value.py. One GPU.
#   ACCOUNT=torch_pr_52_tandon_advanced pi_atlas/slurm/submit.sh eval-<x> --gres=gpu:1 -c 16 --mem=96G -t 3:00:00 \
#       -- bash pi_atlas/slurm/eval_value.sh CFG CKPT_DIR OUT_DIR
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
cfg="${1:?config}"; ckpt="${2:?checkpoint step dir}"; out="${3:?out dir}"
idx="${INDEX_DIR:-$PI_ATLAS_STORE/atlas_full}"  # INDEX_DIR=$PI_ATLAS_STORE/atlas_spatial with INDEX_PREFIX=sa for pi05_recap_sa_*
gpulog="$PI_ATLAS_STORE/logs/eval_${cfg}_$(basename "$ckpt")_${SLURM_JOB_ID:-local}_gpu.csv"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 30 >> "$gpulog" &
smi=$!
trap 'kill $smi 2>/dev/null || true' EXIT
export PI_ATLAS_NUM_WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} - 2 )) PYTHONUNBUFFERED=1
# INDEX_PREFIX picks the index files (default vki: atlas_full/vki_holdout_*.npz; vki_st for the per-subtask runs).
# EVAL_PY picks the script (eval_pdone.py for the completion-time models). PASSES (comma-separated) picks a subset, e.g. PASSES="new,new wrong"; default runs all three.
IFS=, read -ra passes <<< "${PASSES:-old,new,new wrong}"
for p in "${passes[@]}"; do
    set -- $p
    set -- "$idx/${INDEX_PREFIX:-vki}_holdout_$1.npz" ${2:-}
    echo "=== $cfg $(basename "$ckpt") $*"
    "$PI_ATLAS_VENV/bin/python" "pi_atlas/tools/${EVAL_PY:-eval_value.py}" "$cfg" "$ckpt" "$1" "$out" ${2:-}
done
