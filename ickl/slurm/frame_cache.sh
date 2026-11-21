#!/usr/bin/env bash
# One array task of the frame cache (ickl/tools/frame_cache.py): episodes TASK::N of REPO into OUT.
#   ickl/slurm/submit.sh atlas-cache --array=0-19 -c 4 --mem=16G -t 1:00:00 -- bash ickl/slurm/frame_cache.sh REPO OUT 20
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
JAX_PLATFORMS=cpu "$ICKL_VENV/bin/python" ickl/tools/frame_cache.py "$1" "$2" "$SLURM_ARRAY_TASK_ID" "$3"
