#!/bin/bash
# Qwen3.5-27B step-3 flagger (cvpr_annotations flag_subtasks.py, unchanged) on the Pi-Atlas eggplant laps.
# Same model, env and vLLM settings as cvpr_annotations/models/flora/full_icl/05_flag_qwen job.
set -euo pipefail
FULL=/scratch/as20424/projects/cvpr_annotations/models/flora/full_icl
RUN=/scratch/as20424/projects/cvpr_annotations/runs/flag_atlas_laps
PY=/scratch/as20424/environments/flora-rewarder-py312/bin/python
export HF_HOME=/scratch/as20424/cache/hf HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/as20424/cache/vllm VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=/scratch/as20424/cache/triton XDG_CACHE_HOME=/scratch/as20424/cache/xdg
export CPATH=/scratch/as20424/software/uv-python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}
MODEL=/scratch/as20424/cache/hf/hub/models--Qwen--Qwen3.5-27B/snapshots/fc05daec18b0a78c049392ed2e771dde82bdf654
mkdir -p $RUN/logs
$PY /home/as20424/git/icl_knowledge_insulation/ickl/tools/atlas_laps.py $RUN
$PY $FULL/flag_subtasks.py build --pred $RUN/pred.jsonl --jobs $RUN/jobs.jsonl --tasks $RUN/tasks.json --out $RUN/prompts
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > $RUN/logs/gpu_${SLURM_JOB_ID}.csv &
MON=$!
$PY $FULL/flag_subtasks.py qwen --prompts $RUN/prompts --pred $RUN/pred.jsonl --model $MODEL --out $RUN/qwen27b
kill $MON
