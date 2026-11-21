#!/usr/bin/env bash
# Several value evals packed on ONE GPU: runs pi_atlas/slurm/eval_value.sh once per config in parallel, each with an even
# share of GPU memory (XLA_PYTHON_CLIENT_MEM_FRACTION 0.9/n) and of the CPUs (loader workers). Same checkpoint STEP
# for every config: $PI_ATLAS_STORE/checkpoints/<cfg>/<EXP>/<STEP>. INDEX_PREFIX / PASSES pass through to eval_value.sh.
#   ACCOUNT=torch_pr_52_tandon_advanced pi_atlas/slurm/submit.sh eval-pack-x --export=ALL,INDEX_PREFIX=vki_st --requeue \
#       --gres=gpu:1 --constraint=h200 -c 16 --mem=240G -t 8:00:00 -- bash pi_atlas/slurm/eval_value_pack.sh EXP STEP OUT_DIR CFG...
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
exp="${1:?exp}"; step="${2:?step}"; out="${3:?out dir}"; shift 3
n=$#; [[ $n -gt 0 ]] || { echo "no configs" >&2; exit 1; }
frac=$(python3 -c "print(round(0.9 / $n, 3))")
cpus=$(( ${SLURM_CPUS_PER_TASK:-16} / n ))
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
for c in "$@"; do
    echo "eval $c $exp/$step mem $frac cpus $cpus"
    XLA_PYTHON_CLIENT_MEM_FRACTION=$frac SLURM_CPUS_PER_TASK=$cpus \
        bash "$(dirname "$0")/eval_value.sh" "$c" "$PI_ATLAS_STORE/checkpoints/$c/$exp/$step" "$out" \
        > "$PI_ATLAS_STORE/logs/eval_${c}_${step}_${SLURM_JOB_ID:-local}.log" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
